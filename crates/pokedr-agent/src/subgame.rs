use crate::belief::{BeliefState, combo_index_1326};
use crate::preflop_solver::PreflopBlueprint;
use crate::preflop_vnet::PreflopFlopAvgNet;
use crate::state::{HunlAction, HunlState, Seat};
use pokedr_core::{
    ActionAbstraction, ActionKind, BetSizeSpec, Card, ChanceExpansion, ComboWeight, DepthLimit,
    LeafValueEvaluator, NodeLocalCfrSolver, NodeLocalStrategySnapshot, Player, RaisePolicy,
    RaiseSizeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, SafeSubgameConstraint,
    Street, StreetTemplate, TreeBuilder, TreeTemplate,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SAFE_GADGET_ELIGIBLE: AtomicU64 = AtomicU64::new(0);
static SAFE_GADGET_ACTIVE: AtomicU64 = AtomicU64::new(0);
static SAFE_GADGET_FAILED: AtomicU64 = AtomicU64::new(0);
static SAFE_GADGET_UNCONFIGURED: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Default)]
pub struct SafeGadgetStats {
    pub eligible: u64,
    pub active: u64,
    pub failed: u64,
    pub unconfigured: u64,
}

pub fn reset_safe_gadget_stats() {
    SAFE_GADGET_ELIGIBLE.store(0, Ordering::Relaxed);
    SAFE_GADGET_ACTIVE.store(0, Ordering::Relaxed);
    SAFE_GADGET_FAILED.store(0, Ordering::Relaxed);
    SAFE_GADGET_UNCONFIGURED.store(0, Ordering::Relaxed);
}

pub fn snapshot_safe_gadget_stats() -> SafeGadgetStats {
    SafeGadgetStats {
        eligible: SAFE_GADGET_ELIGIBLE.load(Ordering::Relaxed),
        active: SAFE_GADGET_ACTIVE.load(Ordering::Relaxed),
        failed: SAFE_GADGET_FAILED.load(Ordering::Relaxed),
        unconfigured: SAFE_GADGET_UNCONFIGURED.load(Ordering::Relaxed),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentMode {
    /// Fast mode for multi-thousand hand Slumbot evaluation (~10-40ms/decision).
    FastEval,
    /// Stronger match mode with deeper turn/river exact solving (~100-500ms/decision).
    Match,
}

/// Tournament Malmuth-Harville ICM / FGS / PKO table context attached to a 2-player subgame.
#[derive(Debug, Clone, PartialEq)]
pub struct TournamentIcmSpec {
    /// Stacks of all other live (folded/idle) players at the table (in chips).
    pub other_stacks: Vec<f64>,
    /// Descending prize payouts (e.g. `[0.65, 0.35]` or `[500.0, 300.0, 200.0]`).
    pub payouts: Vec<f64>,
    /// Future Game Simulation lookahead horizon (`0` = static MH-ICM, `1` = FGS-1, `2` = FGS-2).
    pub fgs_depth: u8,
    /// Table blinds / antes for FGS lookahead (chips).
    pub sb: f64,
    pub bb: f64,
    pub ante: f64,
    pub bb_ante: f64,
    /// Optional PKO / Mystery Bounty raw equity bonus awarded when knocking out IP / OOP.
    pub pko_bounty_oop: f64,
    pub pko_bounty_ip: f64,
    /// Optional exact physical table seat order `(full_rem_stacks_in_action_order, oop_seat, ip_seat)`
    /// in `[UTG, ..., BTN, SB, BB]` order for FGS lookahead. When `None` (true HU-with-bystanders),
    /// defaults to `[other_stacks..., ip_stack (SB), oop_stack (BB)]` matching `MttPreflopSpot::new_hu_with_bystanders`.
    pub table_seat_order: Option<(Vec<f64>, usize, usize)>,
}

impl TournamentIcmSpec {
    pub fn new(other_stacks: Vec<f64>, payouts: Vec<f64>) -> Self {
        Self {
            other_stacks,
            payouts,
            fgs_depth: 0,
            sb: 50.0,
            bb: 100.0,
            ante: 0.0,
            bb_ante: 100.0,
            pko_bounty_oop: 0.0,
            pko_bounty_ip: 0.0,
            table_seat_order: None,
        }
    }

    pub fn with_fgs_depth(mut self, depth: u8) -> Self {
        self.fgs_depth = depth;
        self
    }

    pub fn with_blinds(mut self, sb: f64, bb: f64, ante: f64, bb_ante: f64) -> Self {
        self.sb = sb;
        self.bb = bb;
        self.ante = ante;
        self.bb_ante = bb_ante;
        self
    }

    pub fn with_pko_bounties(mut self, bounty_oop: f64, bounty_ip: f64) -> Self {
        self.pko_bounty_oop = bounty_oop.max(0.0);
        self.pko_bounty_ip = bounty_ip.max(0.0);
        self
    }

    /// Attach exact physical action-order stack vector `[UTG, ..., BTN, SB, BB]` and `(oop_seat, ip_seat)`
    /// so FGS blind rotation matches the real table order bit-for-bit across preflop, harvesting,
    /// Critic inference, and postflop solving.
    pub fn with_table_seat_order(
        mut self,
        full_rem_stacks: Vec<f64>,
        oop_seat: usize,
        ip_seat: usize,
    ) -> Self {
        self.table_seat_order = Some((full_rem_stacks, oop_seat, ip_seat));
        self
    }

    /// Build a fully configured `IcmConfig` (including exact seat-ordered FGS-1/2 65-knot curve and PKO bounties!).
    pub fn build_icm_config(
        &self,
        root_pot: u32,
        root_oop_stack: u32,
        root_ip_stack: u32,
    ) -> Result<pokedr_core::IcmConfig, String> {
        let mut icm_cfg = pokedr_core::IcmConfig::new(
            root_pot,
            root_oop_stack,
            root_ip_stack,
            self.other_stacks.clone(),
            self.payouts.clone(),
        )?;
        if self.fgs_depth > 0 {
            let s_pair = root_oop_stack as f64 + root_ip_stack as f64 + root_pot as f64;
            let n_knots = 65usize;
            let mut knots = Vec::with_capacity(n_knots);
            let (base_order, oop_idx, ip_idx) = match &self.table_seat_order {
                Some((full, o_i, i_i))
                    if *o_i < full.len() && *i_i < full.len() && *o_i != *i_i =>
                {
                    (full.clone(), *o_i, *i_i)
                }
                _ => {
                    // Default HU-with-bystanders action order `[other_stacks..., SB (IP), BB (OOP)]`
                    // matching `MttPreflopSpot::new_hu_with_bystanders`!
                    let mut v = self.other_stacks.clone();
                    let i_i = v.len();
                    v.push(root_ip_stack as f64);
                    let o_i = v.len();
                    v.push(root_oop_stack as f64);
                    (v, o_i, i_i)
                }
            };
            let mut stacks = base_order.clone();
            for k in 0..n_knots {
                let so = s_pair * (k as f64) / ((n_knots - 1) as f64);
                let si = (s_pair - so).max(0.0);
                stacks.copy_from_slice(&base_order);
                stacks[oop_idx] = so;
                stacks[ip_idx] = si;
                let eq = crate::fgs::tournament_equities(
                    &stacks,
                    &self.payouts,
                    self.sb,
                    self.bb,
                    self.ante,
                    self.bb_ante,
                    self.fgs_depth,
                )?;
                knots.push((so, eq[oop_idx], eq[ip_idx]));
            }
            icm_cfg = icm_cfg.with_custom_curve(root_pot, knots)?;
        }
        if self.pko_bounty_oop > 0.0 || self.pko_bounty_ip > 0.0 {
            icm_cfg =
                icm_cfg.with_pko_bounties(root_pot, self.pko_bounty_oop, self.pko_bounty_ip)?;
        }
        Ok(icm_cfg)
    }
}

/// Optional postflop Node-Lock specification for exploitative Meta-Battle solving & human rule audits.
#[derive(Debug, Clone)]
pub enum PostflopNodeLockSpec {
    /// Lock exact `(node_index, action_major_probs)` entries directly.
    ExactNodes(Vec<(usize, Vec<f32>)>),
    /// Solve equilibrium first, then shift & freeze `locked_player` (overfold / loose-call / no-raise)
    /// and re-solve Hero's exact Best Response on the identical tree & utility curve!
    ShiftPlayer {
        locked_player: Player,
        fold_delta: f32,
        call_delta: f32,
        suppress_raises: bool,
    },
    /// Solve ChipEV first (ignoring ICM), freeze `locked_player` to their ChipEV strategy, attach
    /// true tournament ICM, and re-solve Hero's exact ICM Best Response against the ChipEV-brain Villain!
    ChipEvOpponent { locked_player: Player },
}

#[derive(Debug, Clone)]
pub struct SubgameConfig {
    pub mode: AgentMode,
    pub flop_iterations: u32,
    pub turn_iterations: u32,
    pub river_iterations: u32,
    pub flop_budget_ms: u64,
    pub turn_budget_ms: u64,
    pub river_budget_ms: u64,
    /// Strict wall-clock per-decision budget across replay + anchored solve + fallback (Astra Round-3 B3).
    pub decision_budget_ms: u64,
    pub flop_depth_limit: DepthLimit,
    pub turn_depth_limit: DepthLimit,
    pub max_range_combos_flop: Option<usize>,
    pub max_range_combos_turn: Option<usize>,
    pub max_range_combos_river: Option<usize>,
    pub min_relative_weight: f32,
    pub enable_safe_resolving: bool,
    pub preflop_blueprint: Option<Arc<PreflopBlueprint>>,
    /// Distilled 1,755-Flop-Integrated Preflop ValueNet (`PDRPFVN1`, ~30 us/leaf) enabling
    /// Real-Time Maxmargin Safe Nested Preflop Subgame Solving for ANY off-tree bet size!
    pub preflop_vnet: Option<Arc<PreflopFlopAvgNet>>,
    pub flop_leaf_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
    pub flop_smooth_eval: Option<Arc<crate::value_net::ValueNetLeafEvaluator>>,
    pub flop_sizing_net: Option<Arc<crate::flop_sizing::FlopSizingNet>>,
    pub use_thick_flop_villain_grid: bool,
    pub turn_leaf_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
    /// Per-Turn-card root ValueNet (`street_tag == 4`) used for Brown & Sandholm (2017)
    /// Safe Continual Re-Solving gadget constraints at the Flop->Turn boundary.
    pub turn_root_safe_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
    /// Per-River-card root ValueNet (`street_tag == 5`) used for Brown & Sandholm (2017)
    /// Safe Continual Re-Solving gadget constraints at the Turn->River boundary.
    pub river_root_safe_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
    /// Pot-fraction safety slack subtracted from neural `v_alt` (`~0.005-0.01`, matching ValueNet
    /// MAE) so minor neural overestimation noise never spuriously causes Villain to drop out of
    /// the subgame while large exploitation gaps remain blocked by the Gadget Game.
    pub safe_resolving_margin: f32,
    /// Starting stack for SB (and BB when `bb_starting_stack` is `None`) in chips (`20_000` = 200 BB).
    pub starting_stack: u32,
    /// Optional asymmetric BB starting stack in chips (defaults to `starting_stack`).
    pub bb_starting_stack: Option<u32>,
    /// Dead SB ante posted into the pot before action (`0` for cash / BB-ante-only tournaments).
    pub sb_ante: u32,
    /// Dead BB ante posted into the pot before action (`100` = 1 BB standard MTT BB-Ante).
    pub bb_ante: u32,
    /// Additional dead chips in the pot from folded multi-way players (`0` for pure HU).
    pub dead_pot: u32,
    /// Cash-game rake specification (`RakeConfig::NONE` for zero-rake games).
    /// Applied automatically to all exact (`DepthLimit::None`) postflop solvers (River, 48-River
    /// Turn→River, and exact short-SPR Flop→River); depth-limited zero-rake neural leaves stay
    /// guarded until a rake-conditioned ValueNet is loaded.
    pub rake: pokedr_core::RakeConfig,
    /// Optional tournament Malmuth-Harville ICM context for exact non-zero-sum postflop solving.
    /// Zero-sum neural leaf evaluators and zero-sum `Maxmargin` safe re-solving are explicitly
    /// guarded when ICM is active.
    pub icm: Option<TournamentIcmSpec>,
    /// Enable stack- & Bubble-Factor-adaptive asymmetric tournament bet/raise sizing
    /// (`0.20p–0.25p` small range-bets, 2/3-street geometric, cover-stack ICM coercion jams).
    /// Automatically active whenever `icm.is_some()`; opt-in for ChipEV tournament spots.
    pub enable_tournament_sizing: bool,
    /// Enable fast online compact-range bet-size screening & pruning (`~10–30ms`) at street roots
    /// to dynamically select the top 2–3 equilibrium sizes from a 5–6 size tournament candidate grid.
    pub enable_online_size_pruning: bool,
    /// Enable strictly frequency-free Asymmetric Minimax Flop Game-Plan optimization (`Pass 1` on
    /// `G`-orbit-preserving compact ranges against fixed high-deterrence Villain grid `T_V^det`).
    pub enable_flop_game_plan: bool,
    /// Hyperparameters for Pass 1 Flop Game-Plan optimization (`K`, fixed `scout_iterations`, `kappa_leaf`).
    pub flop_game_plan_config: crate::game_plan::GamePlanConfig,
    /// Enable Mode B Live Turn Continuous Sizing + Micro-Turn-Lead (`0.12P–0.20P`) Game-Plan
    /// optimization (`Pass 1` against fixed high-deterrence Turn grid `T_V^det+`).
    pub enable_turn_game_plan: bool,
    /// Hyperparameters for Pass 1 Turn Game-Plan optimization (`K`, fixed `scout_iterations`, `kappa_leaf`).
    pub turn_game_plan_config: crate::turn_game_plan::TurnGamePlanConfig,
    /// Optional Phase 3B Mode C Distilled `ACM-DO` Continuous Sizing-Prior / Plan Critic
    /// replacing online Pass-1 scouting (`~300ms Flop / ~60ms Turn`) with `< 0.15ms` inference!
    pub sizing_prior_net: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
    /// Optional dedicated Flop Mode C Plan Critic (overrides `sizing_prior_net` on Flop).
    pub flop_sizing_prior_net: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
    /// Optional dedicated Turn Mode C Plan Critic (overrides `sizing_prior_net` on Turn).
    pub turn_sizing_prior_net: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
    /// When true (default), automatically falls back from Mode C Sizing-Prior to full online
    /// Mode B `ACM-DO` on non-ChipEV (ICM / Capped Rake) utility kinks!
    pub sizing_prior_fallback_non_chipev: bool,
    /// When true, export exact per-action solver CFVs (`action_ev_at_node`) in `AgentDecision::action_evs`
    /// for high-precision Solver-CFV `Q-AIVAT` variance reduction in evaluation arenas (`false` by default).
    pub export_action_evs: bool,
    /// Optional postflop Node-Locking directive for exploitative Meta-Battle evaluation (`None` by default).
    pub postflop_node_lock: Option<PostflopNodeLockSpec>,
    /// Optional per-street convergence target `(flop, turn, river)` as a fraction of the
    /// street-start pot (exact subgame exploitability). When `None`, defaults to mode-appropriate
    /// pot fractions (`Match`: 0.30%/0.25%/0.05%, `FastEval`: 0.60%/0.50%/0.15%).
    pub target_exploitability_pot_frac: Option<(f32, f32, f32)>,
}

impl SubgameConfig {
    /// Construct the root [`HunlState`] for this configuration's stack, blinds, antes, and dead pot.
    pub fn initial_hand_state(&self) -> HunlState {
        HunlState::new_hand_with_antes(
            crate::state::HUNL_SMALL_BLIND,
            crate::state::HUNL_BIG_BLIND,
            self.starting_stack,
            self.bb_starting_stack.unwrap_or(self.starting_stack),
            self.sb_ante,
            self.bb_ante,
            self.dead_pot,
        )
    }

    pub fn for_mode(mode: AgentMode) -> Self {
        match mode {
            AgentMode::FastEval => Self {
                mode,
                flop_iterations: 48,
                turn_iterations: 48,
                river_iterations: 256,
                flop_budget_ms: 160,
                turn_budget_ms: 320,
                river_budget_ms: 200,
                decision_budget_ms: 900,
                flop_depth_limit: DepthLimit::BeforeChance(Street::Flop),
                turn_depth_limit: DepthLimit::None,
                max_range_combos_flop: Some(360),
                max_range_combos_turn: Some(260),
                max_range_combos_river: None,
                min_relative_weight: 0.002,
                enable_safe_resolving: false,
                preflop_blueprint: None,
                preflop_vnet: None,
                flop_leaf_evaluator: None,
                flop_smooth_eval: None,
                flop_sizing_net: None,
                use_thick_flop_villain_grid: false,
                turn_leaf_evaluator: None,
                turn_root_safe_evaluator: None,
                river_root_safe_evaluator: None,
                safe_resolving_margin: 0.008,
                starting_stack: crate::state::HUNL_DEFAULT_STACK,
                bb_starting_stack: None,
                sb_ante: 0,
                bb_ante: 0,
                dead_pot: 0,
                rake: pokedr_core::RakeConfig::NONE,
                icm: None,
                enable_tournament_sizing: false,
                enable_online_size_pruning: false,
                enable_flop_game_plan: false,
                flop_game_plan_config: crate::game_plan::GamePlanConfig::default(),
                enable_turn_game_plan: false,
                turn_game_plan_config: crate::turn_game_plan::TurnGamePlanConfig::default(),
                sizing_prior_net: None,
                flop_sizing_prior_net: None,
                turn_sizing_prior_net: None,
                sizing_prior_fallback_non_chipev: true,
                export_action_evs: false,
                postflop_node_lock: None,
                target_exploitability_pot_frac: None,
            },
            AgentMode::Match => Self {
                mode,
                flop_iterations: 64,
                turn_iterations: 64,
                river_iterations: 1024,
                flop_budget_ms: 450,
                turn_budget_ms: 400,
                river_budget_ms: 300,
                decision_budget_ms: 900,
                flop_depth_limit: DepthLimit::AfterChance(Street::Turn),
                turn_depth_limit: DepthLimit::None,
                // Defaults for no-VNet multi-street chance trees; `build_agent_config` sets
                // `None` (uncompressed full active range!) whenever BeforeChance VNet is loaded.
                max_range_combos_flop: Some(320),
                max_range_combos_turn: Some(260),
                max_range_combos_river: None,
                min_relative_weight: 0.005,
                enable_safe_resolving: true,
                preflop_blueprint: None,
                preflop_vnet: None,
                flop_leaf_evaluator: None,
                flop_smooth_eval: None,
                flop_sizing_net: None,
                use_thick_flop_villain_grid: false,
                turn_leaf_evaluator: None,
                turn_root_safe_evaluator: None,
                river_root_safe_evaluator: None,
                safe_resolving_margin: 0.008,
                starting_stack: crate::state::HUNL_DEFAULT_STACK,
                bb_starting_stack: None,
                sb_ante: 0,
                bb_ante: 0,
                dead_pot: 0,
                rake: pokedr_core::RakeConfig::NONE,
                icm: None,
                enable_tournament_sizing: false,
                enable_online_size_pruning: false,
                enable_flop_game_plan: false,
                flop_game_plan_config: crate::game_plan::GamePlanConfig::default(),
                enable_turn_game_plan: false,
                turn_game_plan_config: crate::turn_game_plan::TurnGamePlanConfig::default(),
                sizing_prior_net: None,
                flop_sizing_prior_net: None,
                turn_sizing_prior_net: None,
                sizing_prior_fallback_non_chipev: true,
                export_action_evs: false,
                postflop_node_lock: None,
                target_exploitability_pot_frac: None,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct SolvedPathStep {
    pub actor: Seat,
    pub actions: Vec<HunlAction>,
    pub combos: Vec<ComboWeight>,
    pub strategy: NodeLocalStrategySnapshot,
    /// Fraction of opponent's street-start reach mass arriving at this node (`1.0` at street root).
    pub opp_reach_mass: f32,
    /// Diagnostic-only exact conditional exploitability at this node (`Z_legal` normalized).
    pub cond_exploitability_bb100: Option<f32>,
    /// Diagnostic-only action-major conditional EVs (chips) per combo at this node.
    pub node_action_evs: Option<Vec<f32>>,
    /// Diagnostic-only OOP/IP combos and reaches arriving at this node.
    pub diag_oop_combos: Vec<ComboWeight>,
    pub diag_ip_combos: Vec<ComboWeight>,
    pub diag_oop_reach: Vec<f32>,
    pub diag_ip_reach: Vec<f32>,
}

impl SolvedPathStep {
    pub fn to_solved_root(
        &self,
        street: Street,
        pot_at_root: u32,
        iterations: u32,
        elapsed_ms: f64,
        exploitability_bb100: Option<f32>,
    ) -> SolvedSubgameRoot {
        SolvedSubgameRoot {
            street,
            actor: self.actor,
            actions: self.actions.clone(),
            combos: self.combos.clone(),
            strategy: self.strategy.clone(),
            oop_combos: self.diag_oop_combos.clone(),
            ip_combos: self.diag_ip_combos.clone(),
            root_oop_cfv: Vec::new(),
            root_ip_cfv: Vec::new(),
            pot_at_root,
            iterations,
            elapsed_ms,
            exploitability_bb100,
            cond_exploitability_bb100: self.cond_exploitability_bb100,
            opp_reach_mass: self.opp_reach_mass,
            is_fallback: false,
            node_action_evs: self.node_action_evs.clone(),
            diag_oop_reach: self.diag_oop_reach.clone(),
            diag_ip_reach: self.diag_ip_reach.clone(),
        }
    }

    pub fn combo_probs_for_observed_action(&self, observed: HunlAction) -> Vec<f32> {
        let tmp = self.to_solved_root(Street::River, 0, 0, 0.0, None);
        tmp.combo_probs_for_observed_action(observed)
    }

    pub fn combo_probs_for_observed_villain_action(
        &self,
        observed: HunlAction,
        state_before: &HunlState,
    ) -> Vec<f32> {
        let tmp = self.to_solved_root(Street::River, 0, 0, 0.0, None);
        tmp.combo_probs_for_observed_villain_action(observed, state_before)
    }

    pub fn combo_probs_for_observed_action_purified(
        &self,
        observed: HunlAction,
        min_prob: f32,
    ) -> Vec<f32> {
        let tmp = self.to_solved_root(Street::River, 0, 0, 0.0, None);
        tmp.combo_probs_for_observed_action_purified(observed, min_prob)
    }
}

#[derive(Debug, Clone)]
pub struct TurnRiverBridge {
    pub solver: Arc<NodeLocalCfrSolver>,
    pub turn_start_state: HunlState,
}

impl TurnRiverBridge {
    /// Walk the solved explicit Turn->River tree along the observed Turn actions to the
    /// Turn-closing `Chance` node and extract Villain's exact River-root-scale conditional
    /// BR-CFV (`[f32; 1326]`) for the concrete dealt `river_card` (~0.1ms, zero neural error!).
    pub fn extract_river_br_u1326(
        &self,
        turn_actions: &[HunlAction],
        river_card: Card,
        vil_player: Player,
    ) -> Option<Vec<f32>> {
        let mut cur_nid = 0usize;
        let mut st = self.turn_start_state.clone();
        for &obs_act in turn_actions {
            let clamped = st.clamp_action(obs_act);
            let node_actions = self.solver.actions_at_node(cur_nid);
            let a_idx = node_actions.iter().position(|&ak| {
                st.clamp_action(HunlAction::from_postflop_action(&st, ak)) == clamped
            })?;
            cur_nid = self.solver.child_at_node(cur_nid, a_idx)?;
            st.apply_action(clamped).ok()?;
        }
        if !self.solver.is_chance_node(cur_nid) {
            return None;
        }
        let cond_vec = self
            .solver
            .chance_child_conditional_br_cfv(cur_nid, river_card, vil_player)
            .ok()?;
        let vil_combos = match vil_player {
            Player::Oop => self.solver.oop_combos(),
            Player::Ip => self.solver.ip_combos(),
        };
        let mut u1326 = vec![0.0f32; crate::belief::NUM_PRIVATE_COMBOS];
        for (cw, &u) in vil_combos.iter().zip(cond_vec.iter()) {
            if let Some(k) = combo_index_1326(cw.first, cw.second) {
                u1326[k] = u;
            }
        }
        Some(u1326)
    }
}

#[derive(Debug, Clone)]
pub struct SolvedStreetTree {
    pub street: Street,
    pub path_steps: Vec<SolvedPathStep>,
    /// 1-step-ahead child decision nodes for every legal action at the final decision node
    /// (`path_steps.last()`). Enables 0ms past-street cache reuse even when Villain closes the
    /// street (e.g. Hero bets -> Villain calls, or Hero checks -> Villain checks back)!
    pub closing_child_steps: Vec<(HunlAction, SolvedPathStep)>,
    /// Optional exact parent-solve Villain conditional BR-CFV (`u_parent_br[1326]`, relative to
    /// street-start commits) at the node immediately preceding the final observed action, used to
    /// drive mathematically sound Brown & Sandholm Safe Nested Re-Solving on low-reach River fallbacks!
    pub parent_safe_br_u1326: Option<(Player, Vec<f32>)>,
    /// Handle to the solved Explicit Turn->River tree (when `street == Turn && DepthLimit::None`)
    /// for zero-neural-error Cross-Street Turn->River Parent BR-CFV Continual Safe Re-Solving!
    pub turn_river_bridge: Option<TurnRiverBridge>,
    pub iterations: u32,
    pub elapsed_ms: f64,
    pub exploitability_bb100: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct SolvedSubgameRoot {
    pub street: Street,
    pub actor: Seat,
    pub actions: Vec<HunlAction>,
    pub combos: Vec<ComboWeight>,
    /// Action-major strategy: `strategy[action_idx * combos.len() + combo_idx]`.
    pub strategy: NodeLocalStrategySnapshot,
    /// Root counterfactual values for OOP and IP combos (used for continual safe re-solving).
    pub oop_combos: Vec<ComboWeight>,
    pub ip_combos: Vec<ComboWeight>,
    pub root_oop_cfv: Vec<f32>,
    pub root_ip_cfv: Vec<f32>,
    pub pot_at_root: u32,
    pub iterations: u32,
    pub elapsed_ms: f64,
    pub exploitability_bb100: Option<f32>,
    pub cond_exploitability_bb100: Option<f32>,
    pub opp_reach_mass: f32,
    pub is_fallback: bool,
    pub node_action_evs: Option<Vec<f32>>,
    pub diag_oop_reach: Vec<f32>,
    pub diag_ip_reach: Vec<f32>,
}

impl SolvedSubgameRoot {
    /// Extract action probability distribution for a specific private hand.
    pub fn action_probs_for_hand(&self, c1: Card, c2: Card) -> Vec<(HunlAction, f32)> {
        self.action_probs_for_hand_on_board(None, c1, c2)
    }

    /// Extract exact per-action solver conditional EVs (in chips) for a specific private hand
    /// when `node_action_evs` was computed (used by Solver-CFV `Q-AIVAT`).
    pub fn action_evs_for_hand(&self, c1: Card, c2: Card) -> Vec<(HunlAction, f32)> {
        let Some(ref aevs) = self.node_action_evs else {
            return Vec::new();
        };
        let target_idx = combo_index_1326(c1, c2);
        let n_combos = self.combos.len();
        let Some(combo_pos) = self
            .combos
            .iter()
            .position(|cw| combo_index_1326(cw.first, cw.second) == target_idx)
        else {
            return Vec::new();
        };
        self.actions
            .iter()
            .enumerate()
            .filter_map(|(a_idx, &act)| {
                let idx = a_idx * n_combos + combo_pos;
                aevs.get(idx).copied().filter(|v| v.is_finite()).map(|v| (act, v))
            })
            .collect()
    }

    /// Suit-signature-aware extraction: when `board` is provided and exact combo isn't in a
    /// compressed public range, NEVER mix flush vs non-flush combos (e.g. `Js3s` vs `Jd3d`!).
    pub fn action_probs_for_hand_on_board(
        &self,
        board: Option<&pokedr_core::Board>,
        c1: Card,
        c2: Card,
    ) -> Vec<(HunlAction, f32)> {
        let target_idx = combo_index_1326(c1, c2);
        let n_combos = self.combos.len();
        if let Some(combo_pos) = self
            .combos
            .iter()
            .position(|cw| combo_index_1326(cw.first, cw.second) == target_idx)
        {
            return self
                .actions
                .iter()
                .enumerate()
                .map(|(a_idx, &act)| {
                    let p = self.strategy.action_major[a_idx * n_combos + combo_pos];
                    (act, p)
                })
                .collect();
        }
        // Public-range fallback: enforce exact board suit signature compatibility first
        // (so Js3s on a 3-diamond board NEVER copies Jd3d's flush raise strategy!).
        let target_cls = crate::preflop_solver::class169_from_cards(c1, c2);
        let t_meta = crate::preflop_solver::class169_from_index(target_cls);
        let t_suit_sig = board
            .filter(|b| b.cards().len() >= 3)
            .map(|b| crate::belief::board_suit_signature(b, c1, c2));
        let board_hit_cat = |a: Card, b: Card| -> (bool, u8, bool, bool) {
            let Some(brd) = board.filter(|brd| brd.cards().len() >= 3) else {
                return (false, 0, false, false);
            };
            let mut max_br = 0u8;
            let mut hit_a = false;
            let mut hit_b = false;
            for bc in brd.cards() {
                let r = bc.rank.index() as u8;
                if r > max_br {
                    max_br = r;
                }
                if bc.rank == a.rank {
                    hit_a = true;
                }
                if bc.rank == b.rank {
                    hit_b = true;
                }
            }
            let is_pair = a.rank == b.rank;
            let is_set = is_pair && hit_a;
            let hits = if is_pair {
                if hit_a { 2 } else { 0 }
            } else {
                (hit_a as u8) + (hit_b as u8)
            };
            let hit_top = (hit_a && a.rank.index() as u8 == max_br)
                || (hit_b && b.rank.index() as u8 == max_br);
            let is_overpair = is_pair && !hit_a && (a.rank.index() as u8) > max_br;
            (is_set, hits, hit_top, is_overpair)
        };
        let t_hit = board_hit_cat(c1, c2);
        let dist_of = |cw: &ComboWeight| -> i32 {
            let m = crate::preflop_solver::class169_from_index(
                crate::preflop_solver::class169_from_cards(cw.first, cw.second),
            );
            let suit_pen = match (t_suit_sig, board) {
                (Some((true, ts)), Some(b)) => {
                    let (_, cs) = crate::belief::board_suit_signature(b, cw.first, cw.second);
                    if ts == cs { 0 } else { 100 }
                }
                _ => 0,
            };
            let c_hit = board_hit_cat(cw.first, cw.second);
            let hit_pen = if t_hit.0 != c_hit.0 {
                500
            } else if t_hit.1 != c_hit.1 {
                250
            } else if t_hit.2 != c_hit.2 {
                120
            } else if t_hit.3 != c_hit.3 {
                120
            } else {
                0
            };
            hit_pen
                + suit_pen
                + (t_meta.high as i32 - m.high as i32).abs() * 2
                + (t_meta.low as i32 - m.low as i32).abs()
                + if t_meta.is_pair() != m.is_pair() { 10 } else { 0 }
                + if t_meta.suited != m.suited { 2 } else { 0 }
        };
        let mut best_dist = i32::MAX;
        for cw in &self.combos {
            let d = dist_of(cw);
            if d < best_dist {
                best_dist = d;
            }
        }
        let mut acc = vec![0.0f32; self.actions.len()];
        let mut w_sum = 0.0f32;
        for (pos, cw) in self.combos.iter().enumerate() {
            if dist_of(cw) == best_dist {
                let w = cw.weight.max(1e-6);
                w_sum += w;
                for a_idx in 0..self.actions.len() {
                    acc[a_idx] += w * self.strategy.action_major[a_idx * n_combos + pos];
                }
            }
        }
        if w_sum > 0.0 {
            let inv = 1.0 / w_sum;
            return self
                .actions
                .iter()
                .enumerate()
                .map(|(a_idx, &act)| (act, acc[a_idx] * inv))
                .collect();
        }
        let p = 1.0 / self.actions.len().max(1) as f32;
        self.actions.iter().map(|&a| (a, p)).collect()
    }

    /// Extract the EXACT executed (purified) per-combo action probability for `observed`,
    /// matching `sample_action_purified(..., min_prob)` so Hero's belief conditioning uses
    /// Hero's exact executed policy (eliminating raw-solver vs purified-execution drift!).
    pub fn combo_probs_for_observed_action_purified(
        &self,
        observed: HunlAction,
        min_prob: f32,
    ) -> Vec<f32> {
        let n_combos = self.combos.len();
        let n_act = self.actions.len();
        let Some(a_idx) = self.actions.iter().position(|&a| a == observed) else {
            return self.combo_probs_for_observed_action(observed);
        };
        if min_prob <= 0.0 || n_act == 0 {
            return self.strategy.action_major[a_idx * n_combos..(a_idx + 1) * n_combos].to_vec();
        }
        let mut out = vec![0.0f32; n_combos];
        for c in 0..n_combos {
            let mut max_p = 0.0f32;
            for a in 0..n_act {
                max_p = max_p.max(self.strategy.action_major[a * n_combos + c].max(0.0));
            }
            let thresh = if max_p >= min_prob { min_prob } else { 0.0 };
            let mut tot = 0.0f32;
            for a in 0..n_act {
                let v = self.strategy.action_major[a * n_combos + c].max(0.0);
                if v >= thresh {
                    tot += v;
                }
            }
            let v_obs = self.strategy.action_major[a_idx * n_combos + c].max(0.0);
            out[c] = if tot > 0.0 {
                if v_obs >= thresh { v_obs / tot } else { 0.0 }
            } else {
                1.0 / n_act as f32
            };
        }
        out
    }

    /// Compute per-combo probability of an observed action (with pseudo-harmonic interpolation for
    /// off-tree bets and ghost-branch pooling when a specific bet/raise size is unused in equilibrium)
    /// to perform robust Bayesian belief updating.
    pub fn combo_probs_for_observed_action(&self, observed: HunlAction) -> Vec<f32> {
        let n_combos = self.combos.len();
        let weighted_mean = |probs: &[f32]| -> f32 {
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for (cw, &p) in self.combos.iter().zip(probs) {
                num += cw.weight * p;
                den += cw.weight;
            }
            if den > 1e-9 { num / den } else { 0.0 }
        };

        let raw_probs: Vec<f32> = if let Some(a_idx) = self.actions.iter().position(|&a| a == observed) {
            self.strategy.action_major[a_idx * n_combos..(a_idx + 1) * n_combos].to_vec()
        } else if let HunlAction::BetTo(target) = observed {
            let mut bet_indices: Vec<(u32, usize)> = self
                .actions
                .iter()
                .enumerate()
                .filter_map(|(i, a)| match *a {
                    HunlAction::BetTo(to) => Some((to, i)),
                    _ => None,
                })
                .collect();
            if bet_indices.is_empty() {
                // No raise/bet action in tree: use non-fold continuing range (1 - P(fold)) if available.
                if let Some(f_idx) = self.actions.iter().position(|&a| a == HunlAction::Fold) {
                    let f_row = &self.strategy.action_major[f_idx * n_combos..(f_idx + 1) * n_combos];
                    return f_row.iter().map(|&pf| (1.0 - pf).clamp(0.0, 1.0)).collect();
                }
                return vec![0.1; n_combos];
            }
            bet_indices.sort_by_key(|(to, _)| *to);
            if target <= bet_indices[0].0 {
                let idx = bet_indices[0].1;
                self.strategy.action_major[idx * n_combos..(idx + 1) * n_combos].to_vec()
            } else if target >= bet_indices.last().unwrap().0 {
                let idx = bet_indices.last().unwrap().1;
                self.strategy.action_major[idx * n_combos..(idx + 1) * n_combos].to_vec()
            } else {
                let mut interp = vec![0.1f32; n_combos];
                for w in bet_indices.windows(2) {
                    let (lo, lo_idx) = w[0];
                    let (hi, hi_idx) = w[1];
                    if target >= lo && target <= hi {
                        // Pseudo-harmonic interpolation weight (Ganzfried & Sandholm)
                        let lo_f = lo as f64;
                        let hi_f = hi as f64;
                        let t_f = target as f64;
                        let w_lo = if hi_f > lo_f && t_f > 0.0 {
                            (((hi_f - t_f) * (1.0 + lo_f)) / ((hi_f - lo_f) * (1.0 + t_f))) as f32
                        } else {
                            0.5
                        }
                        .clamp(0.0, 1.0);
                        let w_hi = 1.0 - w_lo;
                        let lo_row = &self.strategy.action_major[lo_idx * n_combos..(lo_idx + 1) * n_combos];
                        let hi_row = &self.strategy.action_major[hi_idx * n_combos..(hi_idx + 1) * n_combos];
                        for c in 0..n_combos {
                            interp[c] = w_lo * lo_row[c] + w_hi * hi_row[c];
                        }
                        break;
                    }
                }
                interp
            }
        } else {
            return vec![1.0 / self.actions.len().max(1) as f32; n_combos];
        };

        // Ghost-branch guard: if an observed BetTo matched a zero/near-zero frequency branch
        // (< 0.5% total range probability), pool across other BetTo branches weighted by
        // log-size proximity exp(-2.5 * |ln(target/b)|) so a 250% overbet pools primarily with
        // nearby big bets rather than equally with a 20% block bet!
        if let HunlAction::BetTo(target_b) = observed {
            if weighted_mean(&raw_probs) < 0.005 {
                let t_f = (target_b.max(1)) as f32;
                let mut pooled = vec![0.0f32; n_combos];
                let mut w_sum = 0.0f32;
                for (i, a) in self.actions.iter().enumerate() {
                    if let HunlAction::BetTo(b) = *a {
                        let d = (t_f / (b.max(1) as f32)).ln().abs();
                        let kw = (-2.5 * d).exp().max(1e-3);
                        w_sum += kw;
                        let row = &self.strategy.action_major[i * n_combos..(i + 1) * n_combos];
                        for c in 0..n_combos {
                            pooled[c] += kw * row[c];
                        }
                    }
                }
                if w_sum > 0.0 {
                    let inv = 1.0 / w_sum;
                    for p in &mut pooled {
                        *p = (*p * inv).clamp(0.0, 1.0);
                    }
                }
                if weighted_mean(&pooled) >= 0.001 {
                    return pooled;
                }
                if let Some(f_idx) = self.actions.iter().position(|&a| a == HunlAction::Fold) {
                    let f_row = &self.strategy.action_major[f_idx * n_combos..(f_idx + 1) * n_combos];
                    return f_row.iter().map(|&pf| (1.0 - pf).clamp(0.0, 1.0)).collect();
                }
            }
        }
        raw_probs
    }

    /// Sizing-abstraction-robust Bayesian observation likelihood for a Villain postflop action.
    ///
    /// When our subgame tree gives Villain multiple non-AllIn bet sizes (e.g. Flop/Turn `T_V^det`
    /// `[0.50p, 0.75p, 1.35p]`) while an opponent uses a narrower or shifted sizing grid (e.g. a
    /// single `0.50p` c-bet), exact single-branch lookup `p(b_k)` can siphon 65%–99% of Villain's
    /// sets/overpairs/TPTK into `0.75p`/`1.35p` (measured `As8d`: `0.010 @ 0.50p` vs `0.919 @ 1.35p`
    /// on `8h6d4c`!). Pooling neighboring non-AllIn `BetTo` branches via a dimensionless log-size
    /// kernel `w_j = mix * exp(-beta * |ln(target / b_j)|)` preserves:
    /// - ZERO trash injection (pure-check hands with `p(b_j) == 0` for all `j` stay exact `0.0`);
    /// - Exact invariance on single-bet nodes and exact suit-symmetry / chip-scale invariance;
    /// - Sharp polarization on large overbets / AllIn jams (`target < jam_to` excludes `AllIn`).
    pub fn combo_probs_for_observed_villain_action(
        &self,
        observed: HunlAction,
        state_before: &HunlState,
    ) -> Vec<f32> {
        let mut out = self.combo_probs_for_observed_action(observed);
        let HunlAction::BetTo(target) = observed else {
            return out;
        };
        let jam_to = state_before.max_street_commit(state_before.to_act);
        if target >= jam_to || target == 0 {
            return out;
        }
        let nonjam_bets: Vec<(u32, usize)> = self
            .actions
            .iter()
            .enumerate()
            .filter_map(|(i, a)| match *a {
                HunlAction::BetTo(b) if b > 0 && b < jam_to => Some((b, i)),
                _ => None,
            })
            .collect();
        if nonjam_bets.len() < 2 {
            return out;
        }
        let n_combos = self.combos.len();
        let t_f = target as f32;
        const MIX: f32 = 0.55;
        const BETA: f32 = 0.90;
        let mut any_neighbor = false;
        for &(b, idx) in &nonjam_bets {
            if b == target {
                continue;
            }
            let d = (t_f / (b as f32)).ln().abs();
            let kw = MIX * (-BETA * d).exp();
            if kw <= 1e-4 {
                continue;
            }
            any_neighbor = true;
            let row = &self.strategy.action_major[idx * n_combos..(idx + 1) * n_combos];
            for c in 0..n_combos {
                out[c] += kw * row[c];
            }
        }
        if any_neighbor {
            for p in &mut out {
                *p = p.clamp(0.0, 1.0);
            }
        }
        out
    }
}

pub fn postflop_abstraction_for_spot(street: Street, mode: AgentMode, spr: f32) -> ActionAbstraction {
    // SPR-adaptive Geometric + Polarized bet sizing:
    // - At medium/3BP/4BP SPR (1.6 < spr <= 6.5 on Flop, 2.2 < spr <= 8.0 on Turn), include exact
    //   multi-street Geometric sizing so value bets & bluffs smoothly set up River jams.
    // - At deep SRP SPR (> 6.5 Flop, > 8.0 Turn), combine small merged (33%/50%) + polarized (75%/125%).
    // - Only include a direct open AllIn bet when SPR is committed (prevents 30-40x pot
    //   open-shoves that blow up finite-iteration CFR regrets and variance in 200BB deep pots).
    let flop_bets = if spr <= 1.6 {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::Geometric {
                streets: 3,
                max_pot_fraction: 1.00,
            },
            BetSizeSpec::AllIn,
        ]
    } else if spr <= 6.5 {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::Geometric {
                streets: 3,
                max_pot_fraction: 1.00,
            },
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
        ]
    };
    let turn_bets = if spr <= 2.2 {
        vec![
            BetSizeSpec::PotFraction(0.50),
            BetSizeSpec::Geometric {
                streets: 2,
                max_pot_fraction: 1.15,
            },
            BetSizeSpec::AllIn,
        ]
    } else if spr <= 8.0 {
        vec![
            BetSizeSpec::PotFraction(0.50),
            BetSizeSpec::Geometric {
                streets: 2,
                max_pot_fraction: 1.50,
            },
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.50),
            BetSizeSpec::PotFraction(1.25),
        ]
    };
    let river_bets_match = if spr <= 2.2 {
        vec![
            BetSizeSpec::PotFraction(0.25),
            BetSizeSpec::PotFraction(0.55),
            BetSizeSpec::PotFraction(1.00),
            BetSizeSpec::PotFraction(1.50),
            BetSizeSpec::AllIn,
        ]
    } else if spr <= 4.0 {
        vec![
            BetSizeSpec::PotFraction(0.25),
            BetSizeSpec::PotFraction(0.55),
            BetSizeSpec::PotFraction(1.00),
            BetSizeSpec::PotFraction(1.75),
            BetSizeSpec::AllIn,
        ]
    } else {
        // Above SPR 4.0, cover block (0.25p), thin value (0.55p), pot (1.00p), and two
        // polarized overbets (1.75p, 2.75p) while avoiding reckless 12x-pot belief-amplified
        // open-shoves.
        vec![
            BetSizeSpec::PotFraction(0.25),
            BetSizeSpec::PotFraction(0.55),
            BetSizeSpec::PotFraction(1.00),
            BetSizeSpec::PotFraction(1.75),
            BetSizeSpec::PotFraction(2.75),
        ]
    };
    let river_bets_fast = if spr <= 2.2 {
        vec![
            BetSizeSpec::PotFraction(0.35),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.25),
            BetSizeSpec::AllIn,
        ]
    } else if spr <= 3.5 {
        vec![
            BetSizeSpec::PotFraction(0.35),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.50),
            BetSizeSpec::AllIn,
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.35),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.50),
            BetSizeSpec::PotFraction(2.50),
        ]
    };

    match (street, mode) {
        (Street::River, AgentMode::Match) => ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                donk_bet_sizes: Vec::new(),
            },
            turn: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                donk_bet_sizes: Vec::new(),
            },
            river: StreetTemplate {
                first_bet_sizes: river_bets_match.clone(),
                donk_bet_sizes: river_bets_match,
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: if spr <= 2.2 {
                    vec![RaiseSizeSpec::PotFraction(0.50), RaiseSizeSpec::AllIn]
                } else if spr <= 4.5 {
                    vec![
                        RaiseSizeSpec::PotFraction(0.50),
                        RaiseSizeSpec::PotFraction(1.25),
                        RaiseSizeSpec::AllIn,
                    ]
                } else {
                    vec![
                        RaiseSizeSpec::PotFraction(0.50),
                        RaiseSizeSpec::PotFraction(1.15),
                        RaiseSizeSpec::PotFraction(2.25),
                    ]
                },
                max_raises_per_street: 2,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 1.5,
                force_all_in_threshold: 0.15,
                merging_threshold: 0.12,
            },
        },
        (Street::River, AgentMode::FastEval) => ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                donk_bet_sizes: Vec::new(),
            },
            turn: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                donk_bet_sizes: Vec::new(),
            },
            river: StreetTemplate {
                first_bet_sizes: river_bets_fast.clone(),
                donk_bet_sizes: river_bets_fast,
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: if spr <= 3.5 {
                    vec![RaiseSizeSpec::PotFraction(0.50), RaiseSizeSpec::AllIn]
                } else {
                    vec![
                        RaiseSizeSpec::PotFraction(0.50),
                        RaiseSizeSpec::PotFraction(1.25),
                    ]
                },
                max_raises_per_street: 2,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 1.5,
                force_all_in_threshold: 0.18,
                merging_threshold: 0.15,
            },
        },
        (Street::Turn, AgentMode::Match) | (Street::Turn, AgentMode::FastEval) => {
            // Polarized 2-size River continuation inside exact 48-River Turn solving (beats
            // legacy single `[0.75p]` by -118.7 mPot [-26.3%] on 16-spot 44-River Continuum
            // benchmark with `future_max_raises = Some(1)` in Match mode, and -40.9 mPot with
            // `Some(0)` in FastEval!).
            let turn_riv_bets = if spr <= 3.5 {
                vec![
                    BetSizeSpec::PotFraction(0.50),
                    BetSizeSpec::PotFraction(1.25),
                    BetSizeSpec::AllIn,
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.45),
                    BetSizeSpec::PotFraction(1.35),
                ]
            };
            ActionAbstraction {
                min_bet: 100,
                flop: StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: Vec::new(),
                },
                turn: StreetTemplate {
                    first_bet_sizes: turn_bets,
                    donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                },
                river: StreetTemplate {
                    first_bet_sizes: turn_riv_bets,
                    donk_bet_sizes: Vec::new(),
                },
                raise: RaisePolicy {
                    raise_multiplier: 2.5,
                    raise_sizes: vec![RaiseSizeSpec::PreviousBetMultiplier(2.5)],
                    max_raises_per_street: 2,
                    shove_spr_threshold: 0.0,
                    shove_commit_fraction: 1.0,
                    add_all_in_threshold: 2.0,
                    force_all_in_threshold: 0.20,
                    merging_threshold: 0.15,
                },
            }
        }
        _ => ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: flop_bets,
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.33)],
            },
            turn: StreetTemplate {
                first_bet_sizes: turn_bets,
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
            },
            river: StreetTemplate {
                first_bet_sizes: river_bets_fast,
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::PotFraction(1.00)],
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                // PotFraction(0.85) replaces PreviousBetMultiplier(2.5), which produced tiny
                // ~0.35p check-raises vs 0.25p-0.33p Flop c-bets (-27.3% Rich 49x48 Oracle loss!).
                raise_sizes: vec![RaiseSizeSpec::PotFraction(0.85)],
                max_raises_per_street: 1,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 1.5,
                force_all_in_threshold: 0.18,
                merging_threshold: 0.15,
            },
        },
    }
}

/// Solve the current postflop `HunlState` using `pokedr-core`'s `NodeLocalCfrSolver`.
///
/// When `prev_opponent_cfv` is supplied (and `config.enable_safe_resolving` is true),
/// enforces Brown & Sandholm's Gadget Game constraint so re-solving cannot be exploited
/// relative to the previous street/root counterfactual values.
pub fn solve_postflop_subgame(
    state: &HunlState,
    belief: &BeliefState,
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
) -> Result<SolvedSubgameRoot, String> {
    solve_postflop_subgame_with_constraint(
        state,
        belief,
        hero_seat,
        hero_hand,
        config,
        override_iterations,
        None,
    )
}

pub fn solve_postflop_subgame_with_constraint(
    state: &HunlState,
    belief: &BeliefState,
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
    safe_alt_by_combo1326: Option<(Player, &[f32])>,
) -> Result<SolvedSubgameRoot, String> {
    solve_postflop_subgame_with_constraint_and_deadline(
        state,
        belief,
        hero_seat,
        hero_hand,
        config,
        override_iterations,
        safe_alt_by_combo1326,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_postflop_subgame_with_constraint_and_deadline(
    state: &HunlState,
    belief: &BeliefState,
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
    safe_alt_by_combo1326: Option<(Player, &[f32])>,
    deadline: Option<std::time::Instant>,
) -> Result<SolvedSubgameRoot, String> {
    solve_postflop_subgame_inner(
        state,
        belief,
        hero_seat,
        hero_hand,
        config,
        override_iterations,
        safe_alt_by_combo1326,
        None,
        false,
        deadline,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_postflop_subgame_with_plan_and_deadline(
    state: &HunlState,
    belief: &BeliefState,
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
    safe_alt_by_combo1326: Option<(Player, &[f32])>,
    precomputed_flop_plan: Option<&crate::game_plan::FlopGamePlan>,
    compute_exploitability: bool,
    deadline: Option<std::time::Instant>,
) -> Result<SolvedSubgameRoot, String> {
    solve_postflop_subgame_inner(
        state,
        belief,
        hero_seat,
        hero_hand,
        config,
        override_iterations,
        safe_alt_by_combo1326,
        precomputed_flop_plan,
        compute_exploitability,
        deadline,
    )
}

/// Solve the postflop subgame and also compute exact subgame exploitability (`BB/100`)
/// against the active depth-limited / full tree. Used by `eval-exploitability`.
pub fn solve_postflop_subgame_diagnostic(
    state: &HunlState,
    belief: &BeliefState,
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
) -> Result<SolvedSubgameRoot, String> {
    solve_postflop_subgame_inner(
        state,
        belief,
        hero_seat,
        hero_hand,
        config,
        override_iterations,
        None,
        None,
        true,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_postflop_subgame_diagnostic_with_constraint(
    state: &HunlState,
    belief: &BeliefState,
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
    safe_alt_by_combo1326: Option<(Player, &[f32])>,
) -> Result<SolvedSubgameRoot, String> {
    solve_postflop_subgame_inner(
        state,
        belief,
        hero_seat,
        hero_hand,
        config,
        override_iterations,
        safe_alt_by_combo1326,
        None,
        true,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_postflop_subgame_inner(
    state: &HunlState,
    belief: &BeliefState,
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
    safe_alt_by_combo1326: Option<(Player, &[f32])>,
    precomputed_flop_plan: Option<&crate::game_plan::FlopGamePlan>,
    compute_exploitability: bool,
    deadline: Option<std::time::Instant>,
) -> Result<SolvedSubgameRoot, String> {
    let pub_state = state.to_postflop_public_state()?;
    let start_pot = pub_state.pot;
    let street = pub_state.street;
    let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
    let spr = eff_stack as f32 / pub_state.pot.max(1) as f32;

    let (max_combos, depth_limit, base_iters, budget_ms, leaf_eval) = match street {
        Street::Flop => (
            config.max_range_combos_flop,
            config.flop_depth_limit,
            config.flop_iterations,
            config.flop_budget_ms,
            config.flop_leaf_evaluator.clone(),
        ),
        Street::Turn => (
            config.max_range_combos_turn,
            config.turn_depth_limit,
            config.turn_iterations,
            config.turn_budget_ms,
            config.turn_leaf_evaluator.clone(),
        ),
        Street::River => (
            config.max_range_combos_river,
            DepthLimit::None,
            config.river_iterations,
            config.river_budget_ms,
            None,
        ),
    };

    // Astra R4 P0 fix: Public subgame range MUST depend ONLY on public state & public belief,
    // NEVER on Hero's private hand (`must_include = None` always!).
    let _ = (hero_seat, hero_hand);
    let min_rel = if street == Street::River {
        0.0
    } else if max_combos.is_none() {
        // On Flop & Turn, prune ONLY literal preflop/past-street-folded (~0.0) combos (<0.01% of
        // max weight) so FlopVnet and exact 48-River Turn do not burn 2x-3x CPU on ~700 dead
        // 0-weight combos (boosting 3BP Flop iters 35->90+ and Turn iters 36->85+!), while keeping
        // 100% of low-weight sets/overpairs (weight ~0.001-0.004 >> 1e-4) intact!
        1e-4
    } else {
        config.min_relative_weight
    };
    let oop_range = belief.to_range_spec(
        Seat::Bb,
        &pub_state.board,
        min_rel,
        max_combos,
        None,
    );
    let ip_range = belief.to_range_spec(
        Seat::Sb,
        &pub_state.board,
        min_rel,
        max_combos,
        None,
    );

    let mut abstraction = postflop_abstraction_for_spot(street, config.mode, spr);
    abstraction.min_bet = state.big_blind.max(1);
    // When facing a bet or raise (`to_call > 0`), ALWAYS allow at least TWO raise levels from the
    // current root (`hero raise -> villain re-raise/shove`). Without villain's counter-raise
    // branch, an accurate Turn ValueNet lets OOP exploit the truncated tree by raising/3-betting
    // medium hands to shrink SPR with zero risk of getting jammed on!
    let min_raises = if state.to_call() > 0 {
        state.raises_this_street.saturating_add(2)
    } else {
        state.raises_this_street.saturating_add(1)
    };
    abstraction.raise.max_raises_per_street =
        abstraction.raise.max_raises_per_street.max(min_raises);
    if state.raises_this_street >= 1
        && spr <= 2.5
        && !abstraction
            .raise
            .raise_sizes
            .contains(&RaiseSizeSpec::AllIn)
    {
        abstraction.raise.raise_sizes.push(RaiseSizeSpec::AllIn);
    }
    let future_max_raises = if street == Street::Turn && depth_limit == DepthLimit::None {
        if override_iterations.is_some() {
            Some(0)
        } else if config.mode == AgentMode::Match || spr <= 3.5 {
            Some(1)
        } else {
            Some(0)
        }
    } else {
        None
    };
    let template = TreeTemplate {
        action_abstraction: abstraction,
        chance_expansion: ChanceExpansion::Isomorphic,
    };
    let (root_pot, root_oop_stack, root_ip_stack) =
        (pub_state.pot, pub_state.oop_stack, pub_state.ip_stack);
    let mut tb = TreeBuilder::new(template)
        .map_err(|e| format!("TreeBuilder::new failed: {e:?}"))?;
    // A1 fix: preserve Hero's FlopGamePlan inside mid-street Flop safe fallback resolves!
    if street == Street::Flop && depth_limit == DepthLimit::BeforeChance(Street::Flop) {
        if let Some(plan) = precomputed_flop_plan {
            tb = plan.apply_to_tree_builder_with_observed(tb, spr, None, None, None, min_raises);
        }
    }
    let (tree, _) = tb
        .build_from_state_with_forced_path(
            pub_state,
            oop_range.clone(),
            ip_range.clone(),
            depth_limit,
            &[],
            future_max_raises,
        )
        .map_err(|e| format!("TreeBuilder::build_from_state failed: {e:?}"))?;

    let mut solver =
        NodeLocalCfrSolver::new_with_leaf_evaluator(tree, oop_range, ip_range, leaf_eval.clone())?;
    let deferred_icm_cfg = if let Some(ref icm_spec) = config.icm {
        if leaf_eval
            .as_ref()
            .is_some_and(|e| !e.supports_utility_curve())
        {
            return Err(
                "cannot evaluate depth-limited neural leaves under ICM with a zero-sum ChipEV ValueNet; use DepthLimit::None (exact River/Turn) or load a PDRVN015-Tourney ValueNet"
                    .to_string(),
            );
        }
        let icm_cfg = icm_spec.build_icm_config(root_pot, root_oop_stack, root_ip_stack)?;
        if matches!(
            config.postflop_node_lock,
            Some(PostflopNodeLockSpec::ChipEvOpponent { .. })
        ) {
            Some(icm_cfg)
        } else {
            solver.set_icm(icm_cfg)?;
            None
        }
    } else if config.rake.is_raked()
        && leaf_eval
            .as_ref()
            .is_none_or(|e| e.supports_utility_curve())
    {
        solver.set_rake(config.rake)?;
        None
    } else {
        None
    };
    if leaf_eval.is_some()
        && matches!(
            depth_limit,
            DepthLimit::BeforeChance(Street::Flop) | DepthLimit::BeforeChance(Street::Turn)
        )
    {
        let _ = crate::equity_features::prewarm_active_plan(
            &state.board,
            solver.oop_combos(),
            solver.ip_combos(),
        );
    }

    let mut safe_gadget_active = false;
    if let Some((constrained_player, alt_cond_1326)) = safe_alt_by_combo1326 {
        if alt_cond_1326.len() == crate::belief::NUM_PRIVATE_COMBOS {
            let (target_combos, opp_combos) = match constrained_player {
                Player::Oop => (solver.oop_combos(), solver.ip_combos()),
                Player::Ip => (solver.ip_combos(), solver.oop_combos()),
            };
            // Scale conditional post-commit value `u_j^0` to Child's exact legal Hero mass `M_j^{child}`
            // (`A_j = M_j^{child} * u_j^0`, Astra Section 9.3 exact scale conversion!).
            let mut opp_total = 0.0f32;
            let mut opp_card = [0.0f32; 52];
            let mut opp_by_1326 = [0.0f32; crate::belief::NUM_PRIVATE_COMBOS];
            for cw in opp_combos {
                opp_total += cw.weight;
                opp_card[cw.first.index()] += cw.weight;
                opp_card[cw.second.index()] += cw.weight;
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    opp_by_1326[idx] = cw.weight;
                }
            }
            let alt_values: Vec<f32> = target_combos
                .iter()
                .map(|cw| {
                    let idx = combo_index_1326(cw.first, cw.second);
                    let u_j = idx.map(|i| alt_cond_1326[i]).unwrap_or(0.0);
                    let same = idx.map(|i| opp_by_1326[i]).unwrap_or(0.0);
                    let m_child = (opp_total
                        - opp_card[cw.first.index()]
                        - opp_card[cw.second.index()]
                        + same)
                        .max(0.0);
                    (m_child * u_j).max(0.0)
                })
                .collect();
            // Exact River (zero VNet noise in both parent & child): exact Moravcik (2016) Maxmargin
            // guarantees zero fake-air injection and zero-mass safety on extreme 7x/jam raises.
            // Flop/Turn (depth-limited / finite-iter parent): prior-weighted Bounded CFR-D with tiny
            // `min_enter = 0.0005` caps every combo at its true Bayesian prior weight `w_j` (preventing
            // a single noisy nut combo from hijacking 100% of Villain's range and folding AA/AQ!)
            // while keeping fake-air injection negligible (<0.05% vs 2%+ check-raise range).
            let ok = if street == Street::River {
                solver
                    .set_maxmargin_safe_subgame_constraint(SafeSubgameConstraint {
                        constrained_player,
                        alt_values,
                    })
                    .is_ok()
            } else {
                solver
                    .set_bounded_safe_subgame_constraint(
                        SafeSubgameConstraint {
                            constrained_player,
                            alt_values,
                        },
                        0.0005,
                    )
                    .is_ok()
            };
            if ok {
                safe_gadget_active = true;
            }
        }
    }

    let pure_exact_safe_fb =
        safe_gadget_active && street != Street::Turn && !solver.has_leaf_nodes();
    let iterations = if pure_exact_safe_fb {
        override_iterations.unwrap_or(base_iters).max(512)
    } else {
        override_iterations.unwrap_or(base_iters)
    };
    let variant = resolve_postflop_cfr_variant(street, depth_limit);
    let cfr_config = RealCfrConfig {
        iterations,
        variant,
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };
    let target_exp = if safe_alt_by_combo1326.is_some() {
        None
    } else {
        Some(convergence_target_chips(street, config, start_pot))
    };
    let check_interval = if target_exp.is_some() {
        convergence_check_interval_for_street(street, depth_limit)
    } else {
        0
    };
    let min_iters = if pure_exact_safe_fb {
        iterations.min(128)
    } else if override_iterations.is_some() {
        // Past-street replay only needs enough iterations for accurate belief filtering and must
        // never burn through the live decision street's remaining DecisionBudget!
        iterations.min(16)
    } else if street == Street::River {
        iterations.min(64)
    } else if (safe_gadget_active || state.raises_this_street >= 1)
        && street == Street::Flop
        && depth_limit == DepthLimit::BeforeChance(Street::Flop)
    {
        // Flop raise refinement (~6-9 states) needs >=64 iters to wipe out 8-iter spews!
        iterations.min(64)
    } else if street == Street::Turn
        || (street == Street::Flop && depth_limit == DepthLimit::BeforeChance(Street::Flop))
    {
        // Match mode (`budget_ms >= 900` & `iterations >= 256`): enforce a 64-iter convergence
        // floor so deep Flop and Exact 48-River Turn trees never stall at 32-iter hallucinations
        // (eliminating the 12.8 -> 1.9 bb/100 Turn and 11.3 -> 4.8 bb/100 Flop convergence gap).
        if budget_ms >= 900 && iterations >= 256 {
            iterations.min(64)
        } else {
            iterations.min(32)
        }
    } else {
        iterations.min(16)
    };
    let effective_budget_ms = match deadline {
        Some(dl) => {
            let rem_ms = dl
                .saturating_duration_since(std::time::Instant::now())
                .as_millis() as u64;
            budget_ms.min(rem_ms)
        }
        None => budget_ms,
    };
    let summary = match &config.postflop_node_lock {
        None => solver.run_for_budget_with_deadline(
            cfr_config,
            Duration::from_millis(effective_budget_ms),
            min_iters,
            target_exp,
            check_interval,
            deadline,
        )?,
        Some(PostflopNodeLockSpec::ExactNodes(locks)) => {
            solver.apply_node_locks(locks)?;
            solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?
        }
        Some(PostflopNodeLockSpec::ShiftPlayer {
            locked_player,
            fold_delta,
            call_delta,
            suppress_raises,
        }) => {
            // Pass 1: Solve baseline equilibrium on identical tree.
            let _ = solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?;
            let locks = solver.extract_player_strategies_shifted(
                *locked_player,
                *fold_delta,
                *call_delta,
                *suppress_raises,
            );
            // Pass 2: Freeze shifted opponent & solve Hero Best Response under identical utility curve.
            solver.reset_for_nodelock();
            solver.apply_node_locks(&locks)?;
            solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?
        }
        Some(PostflopNodeLockSpec::ChipEvOpponent { locked_player }) => {
            // Pass 1: Solve ChipEV strategy for `locked_player` on identical tree.
            let _ = solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?;
            let locks = solver.extract_player_strategies(*locked_player);
            // Pass 2: Reset, attach true ICM curve, lock Villain to ChipEV strategy, solve Hero BR!
            solver.reset_for_nodelock();
            if let Some(icm_cfg) = deferred_icm_cfg {
                solver.set_icm(icm_cfg)?;
            }
            solver.apply_node_locks(&locks)?;
            solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?
        }
    };
    if std::env::var_os("POKEDR_NODE_CFR_PROFILE").is_some() {
        eprintln!(
            "  PROFILE st={street:?} fb_safe={safe_gadget_active} states={} dec={} it={} ms={:.1} term_calls={} term_ms={:.1} allin_calls={} allin_flop_ms={:.1} allin_turn_ms={:.1}",
            summary.states,
            summary.decision_states,
            summary.iterations,
            summary.elapsed_ms,
            summary.terminal_calls,
            summary.terminal_ns as f64 / 1e6,
            summary.allin_calls,
            summary.allin_flop_ns as f64 / 1e6,
            summary.allin_turn_ns as f64 / 1e6,
        );
    }

    let root_player = solver
        .root_player()
        .ok_or_else(|| "solved subgame root is not a decision node".to_string())?;
    let actor = Seat::from_postflop_player(root_player);
    let actions: Vec<HunlAction> = solver
        .root_actions()
        .iter()
        .map(|&a| state.clamp_action(HunlAction::from_postflop_action(state, a)))
        .collect();
    let combos = match root_player {
        Player::Oop => solver.oop_combos().to_vec(),
        Player::Ip => solver.ip_combos().to_vec(),
    };
    let oop_combos = solver.oop_combos().to_vec();
    let ip_combos = solver.ip_combos().to_vec();
    let (root_oop_cfv, root_ip_cfv) = if config.enable_safe_resolving {
        match solver.root_cfv() {
            Ok((oop_v, ip_v)) => (oop_v, ip_v),
            Err(_) => (Vec::new(), Vec::new()),
        }
    } else {
        (Vec::new(), Vec::new())
    };
    let strategy = solver.root_strategy()?;
    let (exploitability_bb100, cond_exploitability_bb100, node_action_evs, diag_oop_reach, diag_ip_reach) =
        if compute_exploitability {
            let exp = solver.exploitability(1)?.exploitability_bb_per_100;
            let aev = solver.action_ev_at_node(0).ok().map(|a| a.action_major);
            let (oop_r, ip_r) = solver.effective_root_reaches();
            (Some(exp), Some(exp), aev, oop_r, ip_r)
        } else if config.export_action_evs {
            let aev = solver.action_ev_at_node(0).ok().map(|a| a.action_major);
            (None, None, aev, Vec::new(), Vec::new())
        } else {
            (None, None, None, Vec::new(), Vec::new())
        };

    // Verify action list is non-empty and aligns with strategy.
    debug_assert_eq!(actions.len(), strategy.actions);

    Ok(SolvedSubgameRoot {
        street,
        actor,
        actions,
        combos,
        strategy,
        oop_combos,
        ip_combos,
        root_oop_cfv,
        root_ip_cfv,
        pot_at_root: state.pot,
        iterations: summary.iterations,
        elapsed_ms: summary.elapsed_ms,
        exploitability_bb100,
        cond_exploitability_bb100,
        opp_reach_mass: 1.0,
        is_fallback: true,
        node_action_evs,
        diag_oop_reach,
        diag_ip_reach,
    })
}

/// Convert a `HunlAction` into a postflop `ActionKind` relative to `state`.
fn hunl_action_to_postflop_kind(state: &HunlState, act: HunlAction) -> ActionKind {
    let actor = state.to_act;
    let stack = state.stack(actor);
    let tc = state.to_call();
    let max_to = state.max_street_commit(actor);
    match act {
        HunlAction::Fold => ActionKind::Fold,
        HunlAction::Check => ActionKind::Check,
        HunlAction::Call => ActionKind::Call {
            amount: tc.min(stack),
        },
        HunlAction::BetTo(target) => {
            if target >= max_to {
                ActionKind::AllIn { to: max_to }
            } else if tc == 0 {
                ActionKind::Bet { amount: target }
            } else {
                ActionKind::Raise { to: target }
            }
        }
    }
}

/// Solve a postflop subgame anchored at the START of the current street (`street_start_state`),
/// injecting every observed action in `street_actions` into the public tree along the active path.
///
/// This eliminates unsafe mid-street re-solving (Burch et al. 2014 / Brown & Sandholm 2017):
/// when Hero faces a bet or raise on the current street, Villain's betting range is NOT frozen
/// beforehand — Villain's bet/bluff frequencies and Hero's defense are solved jointly in Nash
/// equilibrium, and Hero's equilibrium strategy is read directly at `path_steps[street_actions.len()]`.
#[allow(clippy::too_many_arguments)]
pub fn solve_street_anchored_subgame(
    street_start_state: &HunlState,
    street_start_belief: &BeliefState,
    street_actions: &[HunlAction],
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
    compute_exploitability: bool,
    use_safe_resolving: bool,
) -> Result<SolvedStreetTree, String> {
    solve_street_anchored_subgame_with_deadline(
        street_start_state,
        street_start_belief,
        street_actions,
        hero_seat,
        hero_hand,
        config,
        override_iterations,
        compute_exploitability,
        use_safe_resolving,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_street_anchored_subgame_with_deadline(
    street_start_state: &HunlState,
    street_start_belief: &BeliefState,
    street_actions: &[HunlAction],
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
    compute_exploitability: bool,
    use_safe_resolving: bool,
    deadline: Option<std::time::Instant>,
) -> Result<SolvedStreetTree, String> {
    solve_street_anchored_subgame_with_safe_alt_and_deadline(
        street_start_state,
        street_start_belief,
        street_actions,
        hero_seat,
        hero_hand,
        config,
        override_iterations,
        compute_exploitability,
        use_safe_resolving,
        None,
        deadline,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_street_anchored_subgame_with_safe_alt_and_deadline(
    street_start_state: &HunlState,
    street_start_belief: &BeliefState,
    street_actions: &[HunlAction],
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
    compute_exploitability: bool,
    use_safe_resolving: bool,
    parent_safe_alt_1326: Option<(Player, &[f32], f32)>,
    deadline: Option<std::time::Instant>,
) -> Result<SolvedStreetTree, String> {
    solve_street_anchored_subgame_with_plan_and_deadline(
        street_start_state,
        street_start_belief,
        street_actions,
        hero_seat,
        hero_hand,
        config,
        override_iterations,
        compute_exploitability,
        use_safe_resolving,
        parent_safe_alt_1326,
        None,
        None,
        0,
        deadline,
    )
}

/// Iterations between exact exploitability checks when a subgame solve stops on convergence.
/// Street-adaptive convergence check cadence: calling `self.exploitability(0)` executes 4 full
/// tree traversals (BestResponse x2 + Profile x2), so running it every 16 iterations on heavy
/// Flop (ValueNet) or exact 48-River Turn trees wastes 20-30% of the live 1500ms budget!
fn convergence_check_interval_for_street(street: Street, depth_limit: DepthLimit) -> u32 {
    if let Ok(v) = std::env::var("POKEDR_CHECK_INTERVAL") {
        if let Ok(n) = v.parse::<u32>() {
            return n;
        }
    }
    match street {
        Street::River => 64,
        Street::Turn if depth_limit == DepthLimit::None => 128,
        Street::Flop => 128,
        _ => 64,
    }
}

fn resolve_postflop_cfr_variant(street: Street, _depth_limit: DepthLimit) -> RealCfrVariant {
    let dcfr_alpha: f32 = std::env::var("POKEDR_CFR_ALPHA")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.5);
    let dcfr_gamma: f32 = std::env::var("POKEDR_CFR_GAMMA")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(5.0);
    let street_env = match street {
        Street::Flop => std::env::var("POKEDR_FLOP_CFR").ok(),
        Street::Turn => std::env::var("POKEDR_TURN_CFR").ok(),
        Street::River => std::env::var("POKEDR_RIVER_CFR").ok(),
    };
    let chosen = street_env.or_else(|| std::env::var("POKEDR_CFR_VARIANT").ok());
    // Empirical 14-spot fixed-iteration A/B (T=48 & T=96): DCFR+(alpha=1.5, gamma=5.0)
    // dominates PCFR+ & PDCFR+ across ALL streets (Flop -41%, Turn -58%, River -74%).
    match chosen.as_deref() {
        Some("pdcfr+") | Some("pdcfr-plus") => {
            let alpha: f32 = std::env::var("POKEDR_PDCFR_ALPHA")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(2.3);
            let gamma: f32 = std::env::var("POKEDR_PDCFR_GAMMA")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(5.0);
            RealCfrVariant::PdcfrPlus { alpha, gamma }
        }
        Some("pcfr+") | Some("pcfr-plus") => {
            let pcfr_gamma: f32 = std::env::var("POKEDR_PCFR_GAMMA")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(2.0);
            RealCfrVariant::PcfrPlus { gamma: pcfr_gamma }
        }
        _ => RealCfrVariant::DcfrPlus {
            alpha: dcfr_alpha,
            gamma: dcfr_gamma,
        },
    }
}

/// Convergence target (exact subgame exploitability, chips) as a fraction of the street-start
/// pot. Solves stop as soon as they reach it; the iteration count and `*_budget_ms` are only
/// upper bounds (real-time safety), not the stopping rule. Flop/Turn subgames (and past-street
/// belief replays) need ~0.3% of pot for stable downstream beliefs; River trees are cheap and
/// decide the final action directly, so they target a tighter 0.05%.
fn convergence_target_chips(street: Street, config: &SubgameConfig, pot: u32) -> f32 {
    let (flop_f, turn_f, river_f) = config.target_exploitability_pot_frac.unwrap_or_else(|| {
        if config.mode == AgentMode::Match {
            (0.003, 0.0025, 0.0005)
        } else {
            (0.006, 0.005, 0.0015)
        }
    });
    let frac = match street {
        Street::Flop => flop_f,
        Street::Turn => turn_f,
        Street::River => river_f,
    };
    (pot.max(1) as f32) * frac
}

#[allow(clippy::too_many_arguments)]
pub fn solve_street_anchored_subgame_with_plan_and_deadline(
    street_start_state: &HunlState,
    street_start_belief: &BeliefState,
    street_actions: &[HunlAction],
    hero_seat: Option<Seat>,
    hero_hand: Option<(Card, Card)>,
    config: &SubgameConfig,
    override_iterations: Option<u32>,
    compute_exploitability: bool,
    use_safe_resolving: bool,
    parent_safe_alt_1326: Option<(Player, &[f32], f32)>,
    precomputed_flop_plan: Option<&crate::game_plan::FlopGamePlan>,
    precomputed_turn_plan: Option<&crate::turn_game_plan::TurnGamePlan>,
    budget_deduct_ms: u64,
    deadline: Option<std::time::Instant>,
) -> Result<SolvedStreetTree, String> {
    let pub_state = street_start_state.to_postflop_public_state()?;
    let start_pot = pub_state.pot;
    let street = pub_state.street;
    let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
    let spr = eff_stack as f32 / pub_state.pot.max(1) as f32;

    // Convert observed actions on this street to `ActionKind` and snapshot each intermediate state.
    let mut step_states = Vec::with_capacity(street_actions.len() + 1);
    let mut forced_path = Vec::with_capacity(street_actions.len());
    let mut cur = street_start_state.clone();
    let mut observed_raises: u8 = 0;
    for &act in street_actions {
        let clamped = cur.clamp_action(act);
        step_states.push(cur.clone());
        let ak = hunl_action_to_postflop_kind(&cur, clamped);
        if matches!(ak, ActionKind::Raise { .. } | ActionKind::AllIn { .. }) && cur.to_call() > 0 {
            observed_raises = observed_raises.saturating_add(1);
        }
        forced_path.push(ak);
        let closed = cur.apply_action(clamped)?;
        if closed {
            break;
        }
    }
    if cur.outcome == crate::state::HandOutcome::Ongoing
        && cur.street == street_start_state.street
    {
        step_states.push(cur.clone());
    }

    let (max_combos, depth_limit, base_iters, budget_ms, leaf_eval) = match street {
        Street::Flop => (
            config.max_range_combos_flop,
            config.flop_depth_limit,
            config.flop_iterations,
            config.flop_budget_ms,
            config.flop_leaf_evaluator.clone(),
        ),
        Street::Turn => (
            config.max_range_combos_turn,
            config.turn_depth_limit,
            config.turn_iterations,
            config.turn_budget_ms,
            config.turn_leaf_evaluator.clone(),
        ),
        Street::River => (
            config.max_range_combos_river,
            DepthLimit::None,
            config.river_iterations,
            config.river_budget_ms,
            None,
        ),
    };

    // Astra R4 P0 fix: Public subgame range MUST depend ONLY on public state & public belief,
    // NEVER on Hero's private hand (`must_include = None` always!).
    let _ = hero_hand;
    // For cold-cache past-street belief replays, cap replay combos cleanly (`<=140` on exact
    // 48-River Turn; `<=260` on BeforeChance Flop after OOP `NoDonk` fast-path -> Flop `kk`)
    // so belief replay finishes in ~100-150ms (preserving exact `G`-suit symmetry via
    // `belief::to_range_spec`) and never starves the live Turn/River DecisionBudget.
    let max_combos = if override_iterations.is_some()
        && street == Street::Turn
        && depth_limit == DepthLimit::None
    {
        max_combos.map(|m| m.min(140)).or(Some(140))
    } else if override_iterations.is_some()
        && street == Street::Flop
        && depth_limit == DepthLimit::BeforeChance(Street::Flop)
    {
        max_combos.map(|m| m.min(260)).or(Some(260))
    } else {
        max_combos
    };
    let min_rel = if street == Street::River {
        0.0
    } else if max_combos.is_none() {
        // On Flop & Turn, prune ONLY literal preflop/past-street-folded (~0.0) combos (<0.01% of
        // max weight) so FlopVnet and exact 48-River Turn do not burn 2x-3x CPU on ~700 dead
        // 0-weight combos (boosting 3BP Flop iters 35->90+ and Turn iters 36->85+!), while keeping
        // 100% of low-weight sets/overpairs (weight ~0.001-0.004 >> 1e-4) intact!
        1e-4
    } else {
        config.min_relative_weight
    };
    let oop_range = street_start_belief.to_range_spec(
        Seat::Bb,
        &pub_state.board,
        min_rel,
        max_combos,
        None,
    );
    let ip_range = street_start_belief.to_range_spec(
        Seat::Sb,
        &pub_state.board,
        min_rel,
        max_combos,
        None,
    );

    let mut abstraction = postflop_abstraction_for_spot(street, config.mode, spr);
    abstraction.min_bet = street_start_state.big_blind.max(1);
    // Allow at least one counter-raise past any observed non-all-in raise on this street
    // without blowing up the entire tree with 4+ raise depths on Turn/Flop.
    let last_is_all_in = matches!(forced_path.last(), Some(ActionKind::AllIn { .. }));
    let needed_raises = if last_is_all_in {
        observed_raises.max(abstraction.raise.max_raises_per_street)
    } else if street == Street::Flop && depth_limit == DepthLimit::BeforeChance(Street::Flop) {
        observed_raises.saturating_add(1).max(2).min(3)
    } else if !street_actions.is_empty() {
        observed_raises.saturating_add(1).max(2).min(3)
    } else {
        abstraction.raise.max_raises_per_street
    };
    abstraction.raise.max_raises_per_street =
        abstraction.raise.max_raises_per_street.max(needed_raises);

    let future_max_raises = if street == Street::Turn && depth_limit == DepthLimit::None {
        if override_iterations.is_some() {
            Some(0)
        } else if config.mode == AgentMode::Match || spr <= 3.5 {
            Some(1)
        } else {
            Some(0)
        }
    } else {
        None
    };

    let is_flop_before_chance =
        street == Street::Flop && depth_limit == DepthLimit::BeforeChance(Street::Flop);
    let use_hero_flop_sizing =
        is_flop_before_chance && hero_seat.is_some() && config.flop_sizing_net.is_some();
    let use_thick_flop =
        is_flop_before_chance && hero_seat.is_some() && config.use_thick_flop_villain_grid;

    let base_flop_first_bets = abstraction.flop.first_bet_sizes.clone();
    let base_flop_donk_bets = abstraction.flop.donk_bet_sizes.clone();
    let template = TreeTemplate {
        action_abstraction: abstraction,
        chance_expansion: ChanceExpansion::Isomorphic,
    };
    let mut tb = TreeBuilder::new(template)
        .map_err(|e| format!("TreeBuilder::new failed: {e:?}"))?;
    if !forced_path.is_empty()
        && override_iterations.is_none()
        && std::env::var("POKEDR_DISABLE_COMPACT_SIBLINGS").ok().as_deref() != Some("1")
    {
        tb = tb.with_compact_untaken_siblings(true);
    }
    // A3 fix: parse observed first Villain non-AllIn Raise fraction from `forced_path`
    // (exact inverse of `TreeBuilder` `RaiseSizeSpec::PotFraction`) so off-grid Villain
    // check-raises / 3-bets snap-replace cleanly without spawning twin ghost branches!
    let extract_obs_vil_raise = |vil_p: Player| -> Option<f32> {
        let mut pot = pub_state.pot;
        let mut oop_c = 0u32;
        let mut ip_c = 0u32;
        let mut oop_s = pub_state.oop_stack;
        let mut ip_s = pub_state.ip_stack;
        let mut actor = pub_state.player;
        for &act in &forced_path {
            match act {
                ActionKind::Check => {
                    actor = actor.other();
                }
                ActionKind::Bet { amount } => {
                    let amt = match actor {
                        Player::Oop => {
                            let a = amount.min(oop_s);
                            oop_c += a;
                            oop_s -= a;
                            a
                        }
                        Player::Ip => {
                            let a = amount.min(ip_s);
                            ip_c += a;
                            ip_s -= a;
                            a
                        }
                    };
                    pot += amt;
                    actor = actor.other();
                }
                ActionKind::Raise { to } => {
                    let (ac, oc, st) = match actor {
                        Player::Oop => (oop_c, ip_c, oop_s),
                        Player::Ip => (ip_c, oop_c, ip_s),
                    };
                    let to_call = oc.saturating_sub(ac);
                    let pot_after_call = pot + to_call.min(st);
                    if actor == vil_p && to > oc && pot_after_call > 0 {
                        return Some((to - oc) as f32 / pot_after_call as f32);
                    }
                    let added = to.saturating_sub(ac).min(st);
                    match actor {
                        Player::Oop => {
                            oop_c += added;
                            oop_s -= added;
                        }
                        Player::Ip => {
                            ip_c += added;
                            ip_s -= added;
                        }
                    }
                    pot += added;
                    actor = actor.other();
                }
                ActionKind::Call { .. } => {
                    let added = match actor {
                        Player::Oop => {
                            let a = ip_c.saturating_sub(oop_c).min(oop_s);
                            oop_c += a;
                            oop_s -= a;
                            a
                        }
                        Player::Ip => {
                            let a = oop_c.saturating_sub(ip_c).min(ip_s);
                            ip_c += a;
                            ip_s -= a;
                            a
                        }
                    };
                    pot += added;
                    actor = actor.other();
                }
                ActionKind::AllIn { to } => {
                    let added = match actor {
                        Player::Oop => {
                            let a = to.saturating_sub(oop_c).min(oop_s);
                            oop_c += a;
                            oop_s -= a;
                            a
                        }
                        Player::Ip => {
                            let a = to.saturating_sub(ip_c).min(ip_s);
                            ip_c += a;
                            ip_s -= a;
                            a
                        }
                    };
                    pot += added;
                    actor = actor.other();
                }
                ActionKind::Fold => break,
            }
        }
        None
    };
    if let (true, Some(plan)) = (is_flop_before_chance, precomputed_flop_plan) {
        // Strictly frequency-free Asymmetric Minimax Flop Game-Plan:
        // Applies Hero's optimized Flop plan `T_H*` against Villain's fixed high-deterrence grid
        // `T_V^det`, preserving exact MDF Snap-Replace on observed Villain bets/raises AND
        // preventing ghost branches on externally-observed Hero bets!
        let vil_p = plan.hero.other();
        let obs_first_bet: Option<(Player, f32, bool)> = match forced_path.first() {
            Some(ActionKind::Bet { amount }) => Some((
                Player::Oop,
                *amount as f32 / pub_state.pot.max(1) as f32,
                pub_state.can_donk,
            )),
            Some(ActionKind::Check) => match forced_path.get(1) {
                Some(ActionKind::Bet { amount }) => {
                    Some((Player::Ip, *amount as f32 / pub_state.pot.max(1) as f32, false))
                }
                _ => None,
            },
            _ => None,
        };
        let obs_hero_bet = obs_first_bet
            .filter(|(p, _, _)| *p == plan.hero)
            .map(|(_, f, d)| (f, d));
        let obs_vil_bet = obs_first_bet
            .filter(|(p, _, _)| *p == vil_p)
            .map(|(_, f, d)| (f, d));
        let obs_vil_raise = extract_obs_vil_raise(vil_p);
        tb = plan.apply_to_tree_builder_with_observed(
            tb,
            spr,
            obs_hero_bet,
            obs_vil_bet,
            obs_vil_raise,
            needed_raises,
        );
    } else if let (Street::Turn, Some(tplan)) = (street, precomputed_turn_plan) {
        // Phase 3A Mode B Live Turn Continuous Sizing + Micro-Turn-Lead Game-Plan:
        // Applies Hero's continuous Turn plan `T_H*` (including `0.12P–0.35P` Micro-Turn-Lead
        // when `can_donk == true`) against Villain's fixed high-deterrence Turn grid `T_V^det+`,
        // preserving exact MDF Snap-Replace on observed Turn bets/raises!
        let vil_p = tplan.hero.other();
        let obs_first_bet: Option<(Player, f32, bool)> = match forced_path.first() {
            Some(ActionKind::Bet { amount }) => Some((
                Player::Oop,
                *amount as f32 / pub_state.pot.max(1) as f32,
                pub_state.can_donk,
            )),
            Some(ActionKind::Check) => match forced_path.get(1) {
                Some(ActionKind::Bet { amount }) => Some((
                    Player::Ip,
                    *amount as f32 / pub_state.pot.max(1) as f32,
                    false,
                )),
                _ => None,
            },
            _ => None,
        };
        let obs_hero_bet = obs_first_bet
            .filter(|(p, _, _)| *p == tplan.hero)
            .map(|(_, f, d)| (f, d));
        let obs_vil_bet = obs_first_bet
            .filter(|(p, _, _)| *p == vil_p)
            .map(|(_, f, d)| (f, d));
        let obs_vil_raise = extract_obs_vil_raise(vil_p);
        tb = tplan.apply_to_tree_builder_with_observed(
            tb,
            spr,
            obs_hero_bet,
            obs_vil_bet,
            obs_vil_raise,
            needed_raises,
        );
    } else if use_hero_flop_sizing || use_thick_flop {
        if let Some(hs) = hero_seat {
            let hero_p = hs.postflop_player();
            let vil_p = hero_p.other();
            if use_hero_flop_sizing {
                let sz_net = config.flop_sizing_net.as_ref().unwrap();
                let eff_u = pub_state.oop_stack.min(pub_state.ip_stack);
                let basin = match crate::flop_sizing::extract_flop_sizing_features(
                    &pub_state.board,
                    pub_state.pot,
                    eff_u,
                    pub_state.can_donk,
                    hero_p,
                    oop_range.combos(),
                    ip_range.combos(),
                    config.flop_smooth_eval.as_deref(),
                ) {
                    Ok(feat) => sz_net.propose_basin(&feat).0,
                    Err(_) => crate::flop_sizing::default_flop_basin(spr),
                };
                let mut hero_bets = crate::flop_sizing::flop_hero_basin_bets(basin, spr);
                // If Hero already made an observed first bet on Flop (e.g. external replay / audit),
                // replace the closest basin bet when off-basin so `forced_path` never creates a 3-bet
                // ghost branch that starves Hero's reach in finite-iteration DCFR+.
                let obs_hero_bet = if hero_p == Player::Oop {
                    match forced_path.first() {
                        Some(ActionKind::Bet { amount }) => Some(*amount as f32 / pub_state.pot.max(1) as f32),
                        _ => None,
                    }
                } else if matches!(forced_path.first(), Some(ActionKind::Check)) {
                    match forced_path.get(1) {
                        Some(ActionKind::Bet { amount }) => Some(*amount as f32 / pub_state.pot.max(1) as f32),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(f_obs) = obs_hero_bet {
                    if f_obs > 0.05 {
                        let mut best_idx = 0usize;
                        let mut best_diff = f32::INFINITY;
                        for (idx, b) in hero_bets.iter().enumerate() {
                            let bf = match *b {
                                BetSizeSpec::PotFraction(x) => x,
                                BetSizeSpec::AllIn => spr,
                                BetSizeSpec::Geometric { max_pot_fraction, .. } => max_pot_fraction.min(spr),
                            };
                            let d = (bf.max(0.05) / f_obs).ln().abs();
                            if d < best_diff {
                                best_diff = d;
                                best_idx = idx;
                            }
                        }
                        if best_diff > 0.12 && !matches!(hero_bets[best_idx], BetSizeSpec::AllIn) {
                            hero_bets[best_idx] = BetSizeSpec::PotFraction(f_obs);
                        }
                    }
                }
                tb = tb.with_player_street_bets(Street::Flop, hero_p, hero_bets, false);
            }
            if use_thick_flop {
                let mut vil_bets = crate::flop_sizing::flop_villain_thick_bets(spr);
                let obs_vil_bet = if vil_p == Player::Oop && !pub_state.can_donk {
                    match forced_path.first() {
                        Some(ActionKind::Bet { amount }) => {
                            Some(*amount as f32 / pub_state.pot.max(1) as f32)
                        }
                        _ => None,
                    }
                } else if vil_p == Player::Ip && matches!(forced_path.first(), Some(ActionKind::Check)) {
                    match forced_path.get(1) {
                        Some(ActionKind::Bet { amount }) => {
                            Some(*amount as f32 / pub_state.pot.max(1) as f32)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                // Villain Flop Snap-Replace using exact MDF metric `|1/(1+bf) - 1/(1+f_obs)|`:
                // maps `0.50p` cleanly onto the small merged slot (`[0.50, 0.75]`, preserving
                // Villain's polarized large slot instead of falsely hyper-polarizing `0.50p`!).
                if let Some(f_obs) = obs_vil_bet {
                    if f_obs > 0.05 && !vil_bets.is_empty() {
                        let mdf_obs = 1.0 / (1.0 + f_obs);
                        let mut best_idx = 0usize;
                        let mut best_mdf_diff = f32::INFINITY;
                        let mut best_log_diff = f32::INFINITY;
                        for (idx, b) in vil_bets.iter().enumerate() {
                            let bf = match *b {
                                BetSizeSpec::PotFraction(x) => x,
                                BetSizeSpec::AllIn => spr,
                                BetSizeSpec::Geometric { max_pot_fraction, .. } => max_pot_fraction.min(spr),
                            };
                            let dm = (1.0 / (1.0 + bf.max(0.05)) - mdf_obs).abs();
                            if dm < best_mdf_diff {
                                best_mdf_diff = dm;
                                best_log_diff = (bf.max(0.05) / f_obs).ln().abs();
                                best_idx = idx;
                            }
                        }
                        if best_log_diff > 0.02
                            && best_log_diff < 0.45
                            && !matches!(vil_bets[best_idx], BetSizeSpec::AllIn)
                        {
                            vil_bets[best_idx] = BetSizeSpec::PotFraction(f_obs);
                        }
                    }
                }
                tb = tb.with_player_street_bets(Street::Flop, vil_p, vil_bets, false);
            }
        }
    } else if config.icm.is_some() || config.enable_tournament_sizing {
        let profile = crate::tourney_sizing::TournamentSizingProfile::from_spot(
            pub_state.pot,
            pub_state.oop_stack,
            pub_state.ip_stack,
            config.icm.as_ref(),
        );
        let screened = if config.enable_online_size_pruning
            && forced_path.is_empty()
            && (street == Street::River || leaf_eval.is_some())
        {
            let icm_cfg_opt = config.icm.as_ref().and_then(|s| {
                pokedr_core::IcmConfig::new(
                    pub_state.pot,
                    pub_state.oop_stack,
                    pub_state.ip_stack,
                    s.other_stacks.clone(),
                    s.payouts.clone(),
                )
                .ok()
            });
            crate::tourney_sizing::screen_and_prune_street_bets(
                &pub_state,
                &oop_range,
                &ip_range,
                depth_limit,
                leaf_eval.clone(),
                icm_cfg_opt.as_ref(),
                &profile,
                3,
                16,
            )
            .ok()
        } else {
            None
        };
        tb = crate::tourney_sizing::apply_tournament_sizing_to_tree_builder(
            tb,
            street,
            &profile,
            screened.as_ref(),
        );
    } else if street == Street::Flop {
        // Standard ChipEV Flop Snap-Replace for Villain's observed first bet (e.g. Slumbot 0.50p
        // vs [0.33p, 0.75p]): prevents a value-skewed 3rd middle branch and boosts live DCFR+
        // iteration count by ~30% without ever mutating Hero's own bet grid.
        let hero_p_opt = hero_seat.map(|hs| hs.postflop_player());
        let obs_bet_info: Option<(Player, f32, bool)> = match forced_path.first() {
            Some(ActionKind::Bet { amount }) => Some((
                Player::Oop,
                *amount as f32 / pub_state.pot.max(1) as f32,
                pub_state.can_donk,
            )),
            Some(ActionKind::Check) => match forced_path.get(1) {
                Some(ActionKind::Bet { amount }) => {
                    Some((Player::Ip, *amount as f32 / pub_state.pot.max(1) as f32, false))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((bettor, f_obs, is_donk)) = obs_bet_info {
            let is_villain_bet = hero_p_opt.map_or(true, |hp| bettor != hp);
            let mut bets = if is_donk && !base_flop_donk_bets.is_empty() {
                base_flop_donk_bets
            } else {
                base_flop_first_bets
            };
            if is_villain_bet && f_obs > 0.05 && !bets.is_empty() {
                let mdf_obs = 1.0 / (1.0 + f_obs);
                let mut best_idx = 0usize;
                let mut best_mdf_diff = f32::INFINITY;
                let mut best_log_diff = f32::INFINITY;
                for (idx, b) in bets.iter().enumerate() {
                    let bf = match *b {
                        BetSizeSpec::PotFraction(x) => x,
                        BetSizeSpec::AllIn => spr,
                        BetSizeSpec::Geometric { max_pot_fraction, .. } => max_pot_fraction.min(spr),
                    };
                    let dm = (1.0 / (1.0 + bf.max(0.05)) - mdf_obs).abs();
                    if dm < best_mdf_diff {
                        best_mdf_diff = dm;
                        best_log_diff = (bf.max(0.05) / f_obs).ln().abs();
                        best_idx = idx;
                    }
                }
                if best_log_diff > 0.02
                    && best_log_diff < 0.45
                    && !matches!(bets[best_idx], BetSizeSpec::AllIn)
                {
                    bets[best_idx] = BetSizeSpec::PotFraction(f_obs);
                    tb = tb.with_player_street_bets(Street::Flop, bettor, bets, is_donk);
                }
            }
        }
    }
    let (root_pot, root_oop_stack, root_ip_stack) =
        (pub_state.pot, pub_state.oop_stack, pub_state.ip_stack);
    let (tree, path_nodes) = tb
        .build_from_state_with_forced_path(
            pub_state,
            oop_range.clone(),
            ip_range.clone(),
            depth_limit,
            &forced_path,
            future_max_raises,
        )
        .map_err(|e| format!("TreeBuilder::build_from_state_with_forced_path failed: {e:?}"))?;

    let mut solver =
        NodeLocalCfrSolver::new_with_leaf_evaluator(tree, oop_range, ip_range, leaf_eval.clone())?;
    let deferred_icm_cfg = if let Some(ref icm_spec) = config.icm {
        if leaf_eval
            .as_ref()
            .is_some_and(|e| !e.supports_utility_curve())
        {
            return Err(
                "cannot evaluate depth-limited neural leaves under ICM with a zero-sum ChipEV ValueNet; use DepthLimit::None (exact River/Turn) or load a PDRVN015-Tourney ValueNet"
                    .to_string(),
            );
        }
        let icm_cfg = icm_spec.build_icm_config(root_pot, root_oop_stack, root_ip_stack)?;
        if matches!(
            config.postflop_node_lock,
            Some(PostflopNodeLockSpec::ChipEvOpponent { .. })
        ) {
            Some(icm_cfg)
        } else {
            solver.set_icm(icm_cfg)?;
            None
        }
    } else if config.rake.is_raked()
        && leaf_eval
            .as_ref()
            .is_none_or(|e| e.supports_utility_curve())
    {
        solver.set_rake(config.rake)?;
        None
    } else {
        None
    };
    // Brown & Sandholm (NIPS-17) / DeepStack / ReBeL Exact Per-Card Safe Continual Re-Solving:
    // At a Turn or River street boundary on Hero's actual decision street, evaluate Villain's exact
    // per-chance-card continuation CFV `v_alt(board, pot, eff, ranges)` using the trained root
    // ValueNet (~0.2ms) and attach it directly as the Gadget Game SafeSubgameConstraint (matching
    // `enter_vals` native scale, minus `safe_resolving_margin` pot-fraction slack for neural noise!).
    // Disabled on non-zero-sum ICM spots (Maxmargin gadget relies on zero-sum u_H = -u_V).
    let mut safe_gadget_active = false;
    if use_safe_resolving && config.enable_safe_resolving && config.icm.is_none() {
        if let Some((constrained_player, alt_cond_1326, min_enter)) = parent_safe_alt_1326 {
            if alt_cond_1326.len() == crate::belief::NUM_PRIVATE_COMBOS {
                SAFE_GADGET_ELIGIBLE.fetch_add(1, Ordering::Relaxed);
                let (v_combos, opp_combos) = match constrained_player {
                    Player::Oop => (solver.oop_combos(), solver.ip_combos()),
                    Player::Ip => (solver.ip_combos(), solver.oop_combos()),
                };
                let mut opp_total = 0.0f32;
                let mut opp_card = [0.0f32; 52];
                let mut opp_by_1326 = [0.0f32; crate::belief::NUM_PRIVATE_COMBOS];
                for cw in opp_combos {
                    opp_total += cw.weight;
                    opp_card[cw.first.index()] += cw.weight;
                    opp_card[cw.second.index()] += cw.weight;
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        opp_by_1326[idx] = cw.weight;
                    }
                }
                let alt_values: Vec<f32> = v_combos
                    .iter()
                    .map(|cw| {
                        let idx = combo_index_1326(cw.first, cw.second);
                        let u_j = idx.map(|i| alt_cond_1326[i]).unwrap_or(0.0);
                        let same = idx.map(|i| opp_by_1326[i]).unwrap_or(0.0);
                        let m_child = (opp_total
                            - opp_card[cw.first.index()]
                            - opp_card[cw.second.index()]
                            + same)
                            .max(0.0);
                        (m_child * u_j).max(0.0)
                    })
                    .collect();
                if solver
                    .set_bounded_safe_subgame_constraint(
                        SafeSubgameConstraint {
                            constrained_player,
                            alt_values,
                        },
                        min_enter,
                    )
                    .is_ok()
                {
                    safe_gadget_active = true;
                    SAFE_GADGET_ACTIVE.fetch_add(1, Ordering::Relaxed);
                } else {
                    SAFE_GADGET_FAILED.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else if let Some(hs) = hero_seat {
            let safe_eval = match street {
                Street::Turn => config.turn_root_safe_evaluator.as_ref(),
                Street::River => config.river_root_safe_evaluator.as_ref(),
                Street::Flop => None,
            };
            if street != Street::Flop {
                SAFE_GADGET_ELIGIBLE.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(ev) = safe_eval {
                let villain_player = hs.other().postflop_player();
                let oop_w: Vec<f32> = solver.oop_combos().iter().map(|c| c.weight).collect();
                let ip_w: Vec<f32> = solver.ip_combos().iter().map(|c| c.weight).collect();
                let out_len = match villain_player {
                    Player::Oop => oop_w.len(),
                    Player::Ip => ip_w.len(),
                };
                let mut alt_values = vec![0.0f32; out_len];
                let ctx = pokedr_core::LeafEvalContext {
                    board: &street_start_state.board,
                    pot: street_start_state.pot,
                    oop_total_commit: 0,
                    ip_total_commit: 0,
                    oop_stack: street_start_state.bb_stack,
                    ip_stack: street_start_state.sb_stack,
                    can_donk: street_start_state.can_donk,
                    rake: config.rake,
                    update_player: villain_player,
                    oop_combos: solver.oop_combos(),
                    ip_combos: solver.ip_combos(),
                    oop_reach: &oop_w,
                    ip_reach: &ip_w,
                };
                if ev.evaluate_leaf(&ctx, &mut alt_values).is_ok() {
                    let margin = config.safe_resolving_margin.max(0.0);
                    if margin > 0.0 {
                        let (v_combos, opp_combos) = match villain_player {
                            Player::Oop => (solver.oop_combos(), solver.ip_combos()),
                            Player::Ip => (solver.ip_combos(), solver.oop_combos()),
                        };
                        let mut opp_total = 0.0f32;
                        let mut opp_card = [0.0f32; 52];
                        let mut opp_by_1326 = [0.0f32; crate::belief::NUM_PRIVATE_COMBOS];
                        for cw in opp_combos {
                            opp_total += cw.weight;
                            opp_card[cw.first.index()] += cw.weight;
                            opp_card[cw.second.index()] += cw.weight;
                            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                                opp_by_1326[idx] = cw.weight;
                            }
                        }
                        let pot_margin = margin * street_start_state.pot as f32;
                        for (i, cw) in v_combos.iter().enumerate() {
                            let same = combo_index_1326(cw.first, cw.second)
                                .map(|idx| opp_by_1326[idx])
                                .unwrap_or(0.0);
                            let opp_mass = (opp_total
                                - opp_card[cw.first.index()]
                                - opp_card[cw.second.index()]
                                + same)
                                .max(0.0);
                            alt_values[i] = (alt_values[i] - pot_margin * opp_mass).max(0.0);
                        }
                    }
                    if solver
                        .set_bounded_safe_subgame_constraint(
                            SafeSubgameConstraint {
                                constrained_player: villain_player,
                                alt_values,
                            },
                            0.75,
                        )
                        .is_ok()
                    {
                        safe_gadget_active = true;
                        SAFE_GADGET_ACTIVE.fetch_add(1, Ordering::Relaxed);
                    } else {
                        SAFE_GADGET_FAILED.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    SAFE_GADGET_FAILED.fetch_add(1, Ordering::Relaxed);
                }
            } else if street != Street::Flop {
                SAFE_GADGET_UNCONFIGURED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    if leaf_eval.is_some()
        && matches!(
            depth_limit,
            DepthLimit::BeforeChance(Street::Flop) | DepthLimit::BeforeChance(Street::Turn)
        )
    {
        let _ = crate::equity_features::prewarm_active_plan(
            &street_start_state.board,
            solver.oop_combos(),
            solver.ip_combos(),
        );
    }

    let pure_exact_safe_fb =
        safe_gadget_active && street != Street::Turn && !solver.has_leaf_nodes();
    let iterations = if pure_exact_safe_fb {
        override_iterations.unwrap_or(base_iters).max(512)
    } else {
        override_iterations.unwrap_or(base_iters)
    };
    let variant = resolve_postflop_cfr_variant(street, depth_limit);
    let cfr_config = RealCfrConfig {
        iterations,
        variant,
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };
    // Stop on convergence (exact root exploitability, plus conditional exploitability at the
    // target node when `!street_actions.is_empty()` so low-reach facing-bet branches never stop
    // early behind a diluted street-root exploitability). `iterations` and `effective_budget_ms`
    // remain upper bounds for real-time safety.
    let target_exp = if safe_gadget_active {
        None
    } else {
        Some(convergence_target_chips(street, config, start_pot))
    };
    let check_node_target = if target_exp.is_some() && !street_actions.is_empty() {
        let target_step_idx = street_actions.len().min(path_nodes.len().saturating_sub(1));
        path_nodes
            .get(target_step_idx)
            .copied()
            .filter(|&nid| nid > 0)
            .map(|nid| {
                let node_pot = step_states
                    .get(target_step_idx)
                    .map(|st| st.pot)
                    .unwrap_or(start_pot);
                (nid, convergence_target_chips(street, config, node_pot))
            })
    } else {
        None
    };
    let check_interval = if target_exp.is_some() {
        convergence_check_interval_for_street(street, depth_limit)
    } else {
        0
    };
    let min_iters = if pure_exact_safe_fb {
        if street_actions.is_empty() {
            // Wide street-root River trees (e.g. `Turn kk -> River`, ~800x800 combos x 5-bet/3-raise):
            // keep `min_iters = 96` so River respects `river_budget_ms` (~600ms) instead of stalling
            // past 1100-2059ms; narrow pots still naturally reach 300-1024 iters within budget.
            iterations.min(96)
        } else {
            iterations.min(128)
        }
    } else if override_iterations.is_some() {
        // Past-street replay only needs enough iterations for accurate belief filtering and must
        // never burn through the live decision street's remaining DecisionBudget!
        iterations.min(16)
    } else if street == Street::River {
        iterations.min(64)
    } else if street == Street::Turn
        || (street == Street::Flop && depth_limit == DepthLimit::BeforeChance(Street::Flop))
    {
        // Match mode (`budget_ms >= 900` & `iterations >= 256`): enforce a 64-iter convergence
        // floor so deep Flop and Exact 48-River Turn trees never stall at 32-iter hallucinations
        // (eliminating the 12.8 -> 1.9 bb/100 Turn and 11.3 -> 4.8 bb/100 Flop convergence gap).
        if budget_ms >= 900 && iterations >= 256 {
            iterations.min(64)
        } else {
            iterations.min(32)
        }
    } else {
        iterations.min(16)
    };
    let adjusted_budget_ms = if budget_deduct_ms > 0 && budget_ms < 30_000 {
        budget_ms.saturating_sub(budget_deduct_ms).max(320)
    } else {
        budget_ms
    };
    let effective_budget_ms = match deadline {
        Some(dl) => {
            let rem_ms = dl
                .saturating_duration_since(std::time::Instant::now())
                .as_millis() as u64;
            adjusted_budget_ms.min(rem_ms)
        }
        None => adjusted_budget_ms,
    };
    let summary = match &config.postflop_node_lock {
        None => solver.run_for_budget_with_deadline_and_check_node(
            cfr_config,
            Duration::from_millis(effective_budget_ms),
            min_iters,
            target_exp,
            check_interval,
            deadline,
            check_node_target,
        )?,
        Some(PostflopNodeLockSpec::ExactNodes(locks)) => {
            solver.apply_node_locks(locks)?;
            solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?
        }
        Some(PostflopNodeLockSpec::ShiftPlayer {
            locked_player,
            fold_delta,
            call_delta,
            suppress_raises,
        }) => {
            // Pass 1: Solve baseline equilibrium on identical tree.
            let _ = solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?;
            let locks = solver.extract_player_strategies_shifted(
                *locked_player,
                *fold_delta,
                *call_delta,
                *suppress_raises,
            );
            // Pass 2: Freeze shifted opponent & solve Hero Best Response under identical utility curve.
            solver.reset_for_nodelock();
            solver.apply_node_locks(&locks)?;
            solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?
        }
        Some(PostflopNodeLockSpec::ChipEvOpponent { locked_player }) => {
            // Pass 1: Solve ChipEV strategy for `locked_player` on identical tree.
            let _ = solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?;
            let locks = solver.extract_player_strategies(*locked_player);
            // Pass 2: Reset, attach true ICM curve, lock Villain to ChipEV strategy, solve Hero BR!
            solver.reset_for_nodelock();
            if let Some(icm_cfg) = deferred_icm_cfg {
                solver.set_icm(icm_cfg)?;
            }
            solver.apply_node_locks(&locks)?;
            solver.run_for_budget_with_deadline(
                cfr_config,
                Duration::from_millis(effective_budget_ms),
                min_iters,
                None,
                0,
                deadline,
            )?
        }
    };
    if std::env::var_os("POKEDR_NODE_CFR_PROFILE").is_some() {
        eprintln!(
            "  PROFILE st={street:?} fb_safe={safe_gadget_active} states={} dec={} it={} ms={:.1} term_calls={} term_ms={:.1} allin_calls={} allin_flop_ms={:.1} allin_turn_ms={:.1}",
            summary.states,
            summary.decision_states,
            summary.iterations,
            summary.elapsed_ms,
            summary.terminal_calls,
            summary.terminal_ns as f64 / 1e6,
            summary.allin_calls,
            summary.allin_flop_ns as f64 / 1e6,
            summary.allin_turn_ns as f64 / 1e6,
        );
    }

    let root_oop_w: f32 = solver.oop_combos().iter().map(|c| c.weight).sum();
    let root_ip_w: f32 = solver.ip_combos().iter().map(|c| c.weight).sum();

    let extract_step = |solver: &NodeLocalCfrSolver,
                        node_id: usize,
                        st_snap: &HunlState,
                        with_diag: bool,
                        want_action_evs: bool|
     -> Result<Option<SolvedPathStep>, String> {
        let Some(player) = solver.player_at_node(node_id) else {
            return Ok(None);
        };
        let actor = Seat::from_postflop_player(player);
        let actions: Vec<HunlAction> = solver
            .actions_at_node(node_id)
            .iter()
            .map(|&a| st_snap.clamp_action(HunlAction::from_postflop_action(st_snap, a)))
            .collect();
        let combos = match player {
            Player::Oop => solver.oop_combos().to_vec(),
            Player::Ip => solver.ip_combos().to_vec(),
        };
        let strategy = solver.strategy_at_node(node_id)?;
        let (opp_reach_mass, diag_oop_reach, diag_ip_reach) = if node_id == 0 {
            if with_diag {
                (
                    1.0,
                    solver.oop_combos().iter().map(|c| c.weight).collect(),
                    solver.ip_combos().iter().map(|c| c.weight).collect(),
                )
            } else {
                (1.0, Vec::new(), Vec::new())
            }
        } else if let Ok((oop_r, ip_r)) = solver.reach_at_node(node_id) {
            let orm = match player {
                Player::Oop => {
                    let s: f32 = ip_r.iter().sum();
                    if root_ip_w > 1e-9 { s / root_ip_w } else { 0.0 }
                }
                Player::Ip => {
                    let s: f32 = oop_r.iter().sum();
                    if root_oop_w > 1e-9 { s / root_oop_w } else { 0.0 }
                }
            };
            if with_diag {
                (orm, oop_r, ip_r)
            } else {
                (orm, Vec::new(), Vec::new())
            }
        } else {
            (0.0, Vec::new(), Vec::new())
        };
        let (cond_exploitability_bb100, node_action_evs, diag_oop_combos, diag_ip_combos) =
            if with_diag {
                let cexp = solver.conditional_node_exploitability(node_id).ok();
                let aev = solver.action_ev_at_node(node_id).ok().map(|a| a.action_major);
                (
                    cexp,
                    aev,
                    solver.oop_combos().to_vec(),
                    solver.ip_combos().to_vec(),
                )
            } else if want_action_evs {
                let aev = solver.action_ev_at_node(node_id).ok().map(|a| a.action_major);
                (None, aev, Vec::new(), Vec::new())
            } else {
                (None, None, Vec::new(), Vec::new())
            };
        Ok(Some(SolvedPathStep {
            actor,
            actions,
            combos,
            strategy,
            opp_reach_mass,
            cond_exploitability_bb100,
            node_action_evs,
            diag_oop_combos,
            diag_ip_combos,
            diag_oop_reach,
            diag_ip_reach,
        }))
    };

    let mut path_steps = Vec::with_capacity(path_nodes.len());
    let target_step_idx = street_actions.len();
    for (step_idx, &node_id) in path_nodes.iter().enumerate() {
        let Some(st_snap) = step_states.get(step_idx) else {
            break;
        };
        let with_diag = compute_exploitability && step_idx == target_step_idx;
        let want_aev = config.export_action_evs && step_idx == target_step_idx;
        let Some(step) = extract_step(&solver, node_id, st_snap, with_diag, want_aev)? else {
            break;
        };
        path_steps.push(step);
    }

    // Save 1-step-ahead Villain child decision nodes from the final decision node so when Villain
    // closes the street (Call / Check after Hero's action), the next street reuses this tree in 0ms!
    let mut closing_child_steps = Vec::new();
    if let (Some(&last_node_id), Some(last_step), Some(last_state)) = (
        path_nodes.get(path_steps.len().saturating_sub(1)),
        path_steps.last(),
        step_states.get(path_steps.len().saturating_sub(1)),
    ) {
        for (a_idx, &act) in last_step.actions.iter().enumerate() {
            let Some(child_id) = solver.child_at_node(last_node_id, a_idx) else {
                continue;
            };
            if solver.player_at_node(child_id).is_none() {
                continue;
            }
            let mut child_state = last_state.clone();
            if child_state.apply_action(act).is_ok()
                && child_state.outcome == crate::state::HandOutcome::Ongoing
                && child_state.street == street_start_state.street
            {
                if let Ok(Some(child_step)) = extract_step(&solver, child_id, &child_state, false, false) {
                    closing_child_steps.push((act, child_step));
                }
            }
        }
    }

    // Extract exact parent-solve Villain conditional BR-CFV (`u_parent_br[1326]`) strictly synchronized
    // with `agent.rs` fallback thresholds (`< 0.5%` River, `< 1.5%` Flop/Turn), so EVERY fallback
    // solve enforces Safe Nested Re-Solving while in-tree raises (`>= 1.5%` reach) stay inside the
    // street-anchored equilibrium tree!
    let parent_safe_br_u1326 = if !street_actions.is_empty() {
        let min_reach = if street == Street::River { 0.005 } else { 0.015 };
        let low_target = path_steps
            .get(street_actions.len())
            .is_none_or(|st| st.opp_reach_mass < min_reach);
        if low_target {
            let parent_idx = street_actions.len() - 1;
            if let (Some(&parent_nid), Some(parent_step)) =
                (path_nodes.get(parent_idx), path_steps.get(parent_idx))
            {
                let vil_player = parent_step.actor.postflop_player();
                if let Ok((oop_r, ip_r)) = solver.reach_at_node(parent_nid) {
                    if let Ok(br_cfv) =
                        solver.best_response_cfv_at_node(parent_nid, vil_player, &oop_r, &ip_r)
                    {
                        let (vil_combos, opp_combos, opp_r) = match vil_player {
                            Player::Oop => (solver.oop_combos(), solver.ip_combos(), &ip_r),
                            Player::Ip => (solver.ip_combos(), solver.oop_combos(), &oop_r),
                        };
                        let mut opp_total = 0.0f32;
                        let mut opp_card = [0.0f32; 52];
                        let mut opp_by_1326 = [0.0f32; crate::belief::NUM_PRIVATE_COMBOS];
                        for (cw, &rw) in opp_combos.iter().zip(opp_r.iter()) {
                            opp_total += rw;
                            opp_card[cw.first.index()] += rw;
                            opp_card[cw.second.index()] += rw;
                            if let Some(k) = combo_index_1326(cw.first, cw.second) {
                                opp_by_1326[k] = rw;
                            }
                        }
                        let mut u1326 = vec![0.0f32; crate::belief::NUM_PRIVATE_COMBOS];
                        for (cw, &bv) in vil_combos.iter().zip(br_cfv.iter()) {
                            if let Some(k) = combo_index_1326(cw.first, cw.second) {
                                let same = opp_by_1326[k];
                                let m_parent = (opp_total
                                    - opp_card[cw.first.index()]
                                    - opp_card[cw.second.index()]
                                    + same)
                                    .max(0.0);
                                u1326[k] = if m_parent > 1e-9 { bv / m_parent } else { 0.0 };
                            }
                        }
                        Some((vil_player, u1326))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let exploitability_bb100 = if compute_exploitability {
        Some(solver.exploitability(1)?.exploitability_bb_per_100)
    } else {
        None
    };

    let turn_river_bridge = if street == Street::Turn
        && depth_limit == DepthLimit::None
        && max_combos.is_none()
    {
        Some(TurnRiverBridge {
            solver: Arc::new(solver),
            turn_start_state: street_start_state.clone(),
        })
    } else {
        None
    };

    if std::env::var_os("POKEDR_NODE_CFR_PROFILE").is_some() {
        let tgt_orm = path_steps
            .get(street_actions.len())
            .map(|s| s.opp_reach_mass)
            .unwrap_or(-1.0);
        let plan_nm = precomputed_flop_plan
            .map(|p| p.name.as_str())
            .or_else(|| precomputed_turn_plan.map(|p| p.name.as_str()))
            .unwrap_or("none");
        eprintln!(
            "  PROFILE_ANCHORED plan={plan_nm} tgt_orm={tgt_orm:.5} parent_safe={} steps={}",
            parent_safe_br_u1326.is_some(),
            path_steps.len(),
        );
    }
    Ok(SolvedStreetTree {
        street,
        path_steps,
        closing_child_steps,
        parent_safe_br_u1326,
        turn_river_bridge,
        iterations: summary.iterations,
        elapsed_ms: summary.elapsed_ms,
        exploitability_bb100,
    })
}

/// Helper to check whether an `ActionKind` is aggressive.
#[allow(dead_code)]
pub fn is_aggressive(action: ActionKind) -> bool {
    matches!(
        action,
        ActionKind::Bet { .. } | ActionKind::Raise { .. } | ActionKind::AllIn { .. }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn villain_multisize_kernel_pooling_preserves_nuts_without_check_contamination() {
        let combos = vec![
            ComboWeight {
                first: Card::from_str("As").unwrap(),
                second: Card::from_str("8d").unwrap(),
                weight: 1.0,
            },
            ComboWeight {
                first: Card::from_str("7h").unwrap(),
                second: Card::from_str("2c").unwrap(),
                weight: 1.0,
            },
            ComboWeight {
                first: Card::from_str("Kd").unwrap(),
                second: Card::from_str("Qs").unwrap(),
                weight: 1.0,
            },
        ];
        // Actions: Check, 0.50p (200), 0.75p (300), 1.35p (540), AllIn (19800)
        // Combo 0 (TPTK): 0% Check, 1% b200, 7% b300, 92% b540, 0% Jam
        // Combo 1 (Pure Check): 100% Check, 0% all bets
        // Combo 2 (Jam-only): 0% Check, 0% non-jam bets, 100% Jam
        let action_major = vec![
            0.00, 1.00, 0.00, // Check
            0.02, 0.00, 0.00, // BetTo(200)
            0.07, 0.00, 0.00, // BetTo(300)
            0.91, 0.00, 0.00, // BetTo(540)
            0.00, 0.00, 1.00, // BetTo(19800) AllIn
        ];
        let root = SolvedSubgameRoot {
            street: Street::Flop,
            actor: Seat::Sb,
            actions: vec![
                HunlAction::Check,
                HunlAction::BetTo(200),
                HunlAction::BetTo(300),
                HunlAction::BetTo(540),
                HunlAction::BetTo(19_800),
            ],
            combos,
            strategy: NodeLocalStrategySnapshot {
                player: Player::Ip,
                combos: 3,
                actions: 5,
                action_major,
            },
            oop_combos: Vec::new(),
            ip_combos: Vec::new(),
            root_oop_cfv: Vec::new(),
            root_ip_cfv: Vec::new(),
            pot_at_root: 400,
            iterations: 64,
            elapsed_ms: 1.0,
            exploitability_bb100: None,
            cond_exploitability_bb100: None,
            opp_reach_mass: 1.0,
            is_fallback: false,
            node_action_evs: None,
            diag_oop_reach: Vec::new(),
            diag_ip_reach: Vec::new(),
        };
        let mut st = HunlState::new_slumbot_hand();
        st.apply_action(HunlAction::BetTo(200)).unwrap();
        st.apply_action(HunlAction::Call).unwrap();
        st.set_board(vec![
            Card::from_str("8h").unwrap(),
            Card::from_str("6d").unwrap(),
            Card::from_str("4c").unwrap(),
        ])
        .unwrap();
        st.apply_action(HunlAction::Check).unwrap();

        let p = root.combo_probs_for_observed_villain_action(HunlAction::BetTo(200), &st);
        // Combo 0 (TPTK) lifted ~24x from 0.01 -> ~0.24
        assert!(p[0] > 0.20, "expected TPTK restored > 0.20, got {}", p[0]);
        // Combo 1 (Pure Check) strictly 0.0 (zero trash injection!)
        assert_eq!(p[1], 0.0, "pure-check combo must stay exact 0.0");
        // Combo 2 (AllIn-only) strictly 0.0 (non-jam bet must NOT pool from AllIn!)
        assert_eq!(p[2], 0.0, "AllIn-only combo must not bleed into 0.50p bet");
    }
}
