use crate::belief::{BeliefState, NUM_PRIVATE_COMBOS, all_1326_combos};
use crate::preflop::{PreflopDecision, preflop_strategy_with_blueprint};
use crate::preflop_solver::{
    NUM_CLASSES_169, SolvedPreflopOfftreeNode, class169_from_cards,
    replay_preflop_with_realtime_solver_for_root,
    replay_preflop_with_realtime_solver_for_root_with_live_cache,
};
use crate::state::{HandOutcome, HandStreet, HunlAction, HunlState, Seat, parse_slumbot_action_string};
use crate::subgame::{
    AgentMode, SolvedStreetTree, SolvedSubgameRoot, SubgameConfig, TurnRiverBridge,
    solve_postflop_subgame_with_constraint, solve_postflop_subgame_with_plan_and_deadline,
    solve_street_anchored_subgame_with_plan_and_deadline,
};
use pokedr_core::{Card, ComboWeight};
use std::collections::HashMap;

/// Deterministic fast PRNG (SplitMix64) so agent evaluation and duplicate arenas are 100% reproducible.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            self.0
        };
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

#[derive(Debug, Clone)]
pub enum ExecutedPublicPolicy {
    /// Preflop exact 169-class purified matrix (`probs_169.len() == actions.len() * 169`).
    Preflop169 {
        actions: Vec<HunlAction>,
        probs_169: Vec<f32>,
    },
    /// Postflop exact 1,326-combo purified matrix (`probs_1326.len() == actions.len() * 1326`; board-blocked combos are 0).
    Postflop1326 {
        actions: Vec<HunlAction>,
        probs_1326: Vec<f32>,
    },
}

impl ExecutedPublicPolicy {
    pub fn actions(&self) -> &[HunlAction] {
        match self {
            Self::Preflop169 { actions, .. } => actions,
            Self::Postflop1326 { actions, .. } => actions,
        }
    }

    /// Expand to full action-major `[n_act * 1326]` matrix (Preflop 169 -> 1326 via `class169_from_cards`).
    pub fn to_matrix_1326(&self) -> (Vec<HunlAction>, Vec<f32>) {
        match self {
            Self::Postflop1326 { actions, probs_1326 } => (actions.clone(), probs_1326.clone()),
            Self::Preflop169 { actions, probs_169 } => {
                let all_combos = all_1326_combos();
                let n_act = actions.len();
                let mut out = vec![0.0f32; n_act * NUM_PRIVATE_COMBOS];
                for (idx, &(c1, c2)) in all_combos.iter().enumerate() {
                    let ci = class169_from_cards(c1, c2);
                    for ai in 0..n_act {
                        out[ai * NUM_PRIVATE_COMBOS + idx] =
                            probs_169[ai * NUM_CLASSES_169 + ci];
                    }
                }
                (actions.clone(), out)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct AgentDecision {
    pub action: HunlAction,
    pub distribution: Vec<(HunlAction, f32)>,
    /// Exact post-purification clamped probability distribution from which `action` was sampled
    /// (needed for strictly unbiased Burch et al. AAAI 2018 AIVAT action control variates).
    pub sampling_distribution: Vec<(HunlAction, f32)>,
    /// Optional per-action solver conditional EVs in chips (`Q(h, a)`) for Solver-CFV `Q-AIVAT`.
    pub action_evs: Vec<(HunlAction, f32)>,
    pub street: HandStreet,
    pub solver_iterations: u32,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BeliefCacheKey {
    board_cards: Vec<u8>,
    action_prefix: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StreetTreeCacheKey {
    board_cards: Vec<u8>,
    street_start_prefix: String,
    street_actions_str: String,
    /// Partition cache by caller role (`0=PublicProbe/LBR`, `1=LiveHeroSb`, `2=LiveHeroBb`)
    /// so LBR public probes NEVER contaminate live Hero trees or safe-resolving solves (Astra Round-3 B4).
    solve_purpose: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FlopGamePlanCacheKey {
    board_cards: Vec<u8>,
    street_start_prefix: String,
    hero_seat: Seat,
    /// Isolates hypothetical LBR probe game-plan caches (`true`) from live Hero caches (`false`)
    /// while ensuring cold-cache Flop low-reach probes still retrieve their computed plan!
    is_probe: bool,
}

/// Minimum fraction of opponent's street-start reach mass required to trust the in-tree
/// equilibrium child node directly (below this threshold, opponent took an off-equilibrium
/// zero-reach line so we fall back safely to solving from the mid-street node).
const MIN_ANCHORED_OPP_REACH_MASS: f32 = 0.005;

/// Real-time HUNL 200BB agent combining:
/// 1. 169-hand calibrated preflop blueprint + MDF size-adaptive defense;
/// 2. 1326-combo Bayesian belief tracking across streets;
/// 3. Street-start anchored DCFR+ subgame solving (`pokedr-core::NodeLocalCfrSolver`) with exact
///    off-tree action injection (eliminating unsafe mid-street re-solving) and ValueNet leaves.
pub struct HunlAgent {
    pub config: SubgameConfig,
    rng: SplitMix64,
    /// Per-hand cache of solved street-anchored equilibrium trees.
    street_tree_cache: HashMap<StreetTreeCacheKey, SolvedStreetTree>,
    /// Per-hand cache of Flop-root Game Plans keyed by `(board, street_start_prefix, hero_seat)`
    /// (strictly public-range only, `hero_hand = None` -> zero mid-Flop re-planning & zero leakage).
    flop_game_plan_cache: HashMap<FlopGamePlanCacheKey, crate::game_plan::FlopGamePlan>,
    /// Per-hand cache of Turn-root Game Plans keyed by `(board, street_start_prefix, hero_seat)`
    /// (strictly public-range only, `hero_hand = None` -> zero mid-Turn re-planning & zero leakage).
    turn_game_plan_cache: HashMap<FlopGamePlanCacheKey, crate::turn_game_plan::TurnGamePlan>,
    /// Per-hand cache of mid-street fallback roots keyed by `(board, action_prefix)`.
    solved_cache: HashMap<BeliefCacheKey, SolvedSubgameRoot>,
    /// Executed-policy ledger (Astra Round-2): stores Hero's EXACT executed purified postflop
    /// action probabilities `(combos, probs)` keyed by `(board_cards, prefix_before_action, action)`
    /// so later streets NEVER reconstruct Hero's past actions from a mutated replay tree!
    executed_hero_policy: HashMap<(Vec<u8>, String, HunlAction), (Vec<ComboWeight>, Vec<f32>)>,
    /// Persistent cross-hand cache of Real-Time Safe Nested Preflop Subgame solves keyed by
    /// exact off-tree preflop action prefix (e.g. `"b225b788"`, `"b225b1125"`).
    /// Cold off-tree solve takes ~6 ms; all subsequent hands hit in 0.001 ms!
    preflop_offtree_cache: HashMap<String, SolvedPreflopOfftreeNode>,
    /// Isolated probe-only mirror of `preflop_offtree_cache` so hypothetical LBR probes NEVER
    /// mutate or clear live Hero's preflop off-tree cache (Astra R5 P1-5).
    probe_preflop_offtree_cache: HashMap<String, SolvedPreflopOfftreeNode>,
    /// Persistent cross-hand cache of ICM/FGS HU-with-bystanders preflop equilibrium solutions
    /// (~3ms cold solve via `solve_mtt_preflop`, 0.001ms cached!).
    icm_preflop_cache: HashMap<String, std::sync::Arc<crate::mtt_preflop::MttPreflopSolution>>,
    /// Isolated probe-only mirror of `icm_preflop_cache` (read-only fallback from live cache,
    /// writes isolated here so probes NEVER mutate or clear live `icm_preflop_cache`!).
    probe_icm_preflop_cache: HashMap<String, std::sync::Arc<crate::mtt_preflop::MttPreflopSolution>>,
    /// Optional externally injected postflop starting ranges `(oop_169, ip_169, can_donk)` for
    /// exact multiway-to-HU handoffs (e.g., 3-max/6-max MTT preflop reaching a HU Flop) so
    /// postflop subgame solving preserves the exact preflop aggressor, `can_donk`, and ranges!
    custom_preflop_ranges: Option<([f32; 169], [f32; 169], bool)>,
    /// Last live preflop `(actions, probs_169)` purified policy executed by `act_slumbot`
    /// (strictly public, `hero_hand`-independent) for exact Range-Marginal Burch-AIVAT.
    last_preflop_policy: Option<(Vec<HunlAction>, Vec<f32>)>,
    /// Last live postflop `(state, SolvedSubgameRoot)` executed by `act_slumbot` (strictly public,
    /// `hero_hand`-independent) so zero-leak evaluators can extract the EXACT executed 1326 policy
    /// matrix without re-solving or wall-clock jitter.
    last_postflop_root: Option<(HunlState, SolvedSubgameRoot)>,
    /// Whether the most recent `solve_position_anchored_with_deadline_and_mode` entered the
    /// mid-street low-reach Safe Nested Re-Solving fallback path (used by parity tests).
    last_query_used_fallback: bool,
    /// Cached belief state at the latest seen prefix within a hand.
    last_hand_key: Option<String>,
}

/// Canonical action clamping, merging, and threshold purification shared identically by
/// `HunlAgent::sample_action_purified` and `query_public_strategy_1326_for_seat` (`Gate R2-G6`).
pub fn purify_distribution_for_state(
    dist: &[(HunlAction, f32)],
    state: &HunlState,
    min_prob: f32,
) -> Vec<(HunlAction, f32)> {
    if dist.is_empty() {
        return vec![(state.clamp_action(HunlAction::Check), 1.0)];
    }
    let max_p = dist.iter().map(|(_, p)| p.max(0.0)).fold(0.0f32, f32::max);
    let thresh = if max_p >= min_prob { min_prob } else { 0.0 };
    let total: f32 = dist
        .iter()
        .map(|(_, p)| {
            let v = p.max(0.0);
            if v >= thresh { v } else { 0.0 }
        })
        .sum();
    if total <= 0.0 {
        return vec![(state.clamp_action(dist[0].0), 1.0)];
    }
    let inv = 1.0 / total;
    let mut samp: Vec<(HunlAction, f32)> = Vec::with_capacity(dist.len());
    for &(act, p) in dist {
        let v = p.max(0.0);
        if v >= thresh {
            let ca = state.clamp_action(act);
            if let Some(slot) = samp.iter_mut().find(|(x, _)| *x == ca) {
                slot.1 += v * inv;
            } else {
                samp.push((ca, v * inv));
            }
        }
    }
    samp
}

/// Extract the exact 1,326-combo purified action matrix matching `act_slumbot` bit-for-bit across
/// EVERY legal non-board private hand (both in-range and nearest-neighbor fallback combos!).
pub fn purified_policy_matrix_1326(
    solved: &SolvedSubgameRoot,
    state: &HunlState,
    min_prob: f32,
) -> (Vec<HunlAction>, Vec<f32>) {
    let all_combos = all_1326_combos();
    let mut actions: Vec<HunlAction> = Vec::with_capacity(solved.actions.len());
    for &a in &solved.actions {
        let ca = state.clamp_action(a);
        if !actions.contains(&ca) {
            actions.push(ca);
        }
    }
    if actions.is_empty() {
        actions.push(state.clamp_action(HunlAction::Check));
    }
    let mut per_combo: Vec<(usize, Vec<(HunlAction, f32)>)> = Vec::with_capacity(NUM_PRIVATE_COMBOS);
    for (idx, &(c1, c2)) in all_combos.iter().enumerate() {
        if state.board.contains(c1) || state.board.contains(c2) {
            continue;
        }
        let raw = solved.action_probs_for_hand_on_board(Some(&state.board), c1, c2);
        let pur = purify_distribution_for_state(&raw, state, min_prob);
        for &(a, _) in &pur {
            if !actions.contains(&a) {
                actions.push(a);
            }
        }
        per_combo.push((idx, pur));
    }
    let mut probs = vec![0.0f32; actions.len() * NUM_PRIVATE_COMBOS];
    for (idx, pur) in per_combo {
        for (a, p) in pur {
            if let Some(ai) = actions.iter().position(|&x| x == a) {
                probs[ai * NUM_PRIVATE_COMBOS + idx] += p;
            }
        }
    }
    (actions, probs)
}

impl HunlAgent {
    pub fn new(mode: AgentMode, seed: u64) -> Self {
        Self::with_config(SubgameConfig::for_mode(mode), seed)
    }

    pub fn with_config(config: SubgameConfig, seed: u64) -> Self {
        Self {
            config,
            rng: SplitMix64::new(seed),
            street_tree_cache: HashMap::new(),
            flop_game_plan_cache: HashMap::new(),
            turn_game_plan_cache: HashMap::new(),
            solved_cache: HashMap::new(),
            executed_hero_policy: HashMap::new(),
            preflop_offtree_cache: HashMap::new(),
            probe_preflop_offtree_cache: HashMap::new(),
            icm_preflop_cache: HashMap::new(),
            probe_icm_preflop_cache: HashMap::new(),
            custom_preflop_ranges: None,
            last_preflop_policy: None,
            last_postflop_root: None,
            last_query_used_fallback: false,
            last_hand_key: None,
        }
    }

    /// Inject exact preflop ending ranges `(oop_169, ip_169, can_donk)` for a multiway-to-HU
    /// postflop handoff (used by 3..=9-max tournament arenas and multiway MTT integrations).
    pub fn set_custom_preflop_ranges(
        &mut self,
        oop_169: [f32; 169],
        ip_169: [f32; 169],
        can_donk: bool,
    ) {
        self.custom_preflop_ranges = Some((oop_169, ip_169, can_donk));
    }

    pub fn clear_custom_preflop_ranges(&mut self) {
        self.custom_preflop_ranges = None;
    }

    /// Lazily solve & cache the exact ICM/FGS HU-with-bystanders preflop equilibrium for the
    /// active tournament config (`~3ms` cold, `0.001ms` cached).
    /// When `is_probe == true`, reads live `icm_preflop_cache` read-only first and writes ONLY to
    /// `probe_icm_preflop_cache` so hypothetical probes never mutate or evict live caches!
    fn get_or_solve_icm_preflop(
        &mut self,
        is_probe: bool,
    ) -> Result<Option<std::sync::Arc<crate::mtt_preflop::MttPreflopSolution>>, String> {
        let (Some(icm_spec), Some(pvn)) = (&self.config.icm, &self.config.preflop_vnet) else {
            return Ok(None);
        };
        let sb_stack = self.config.starting_stack;
        let bb_stack = self.config.bb_starting_stack.unwrap_or(sb_stack);
        let key = format!(
            "{}:{}:{}:{}:{}:{}:{:?}:{:?}",
            sb_stack,
            bb_stack,
            self.config.sb_ante,
            self.config.bb_ante,
            self.config.dead_pot,
            icm_spec.fgs_depth,
            icm_spec
                .other_stacks
                .iter()
                .map(|x| x.round() as i64)
                .collect::<Vec<_>>(),
            icm_spec
                .payouts
                .iter()
                .map(|x| (x * 10_000.0).round() as i64)
                .collect::<Vec<_>>(),
        );
        if let Some(hit) = self.icm_preflop_cache.get(&key) {
            return Ok(Some(std::sync::Arc::clone(hit)));
        }
        if is_probe {
            if let Some(hit) = self.probe_icm_preflop_cache.get(&key) {
                return Ok(Some(std::sync::Arc::clone(hit)));
            }
        }
        let spot = crate::mtt_preflop::MttPreflopSpot::new_hu_with_bystanders(
            sb_stack,
            bb_stack,
            crate::state::HUNL_SMALL_BLIND,
            crate::state::HUNL_BIG_BLIND,
            self.config.sb_ante,
            self.config.bb_ante,
            self.config.dead_pot,
            &icm_spec.other_stacks,
            icm_spec.payouts.clone(),
            icm_spec.fgs_depth,
        );
        let sol = std::sync::Arc::new(crate::mtt_preflop::solve_mtt_preflop(
            spot,
            pvn.as_ref(),
            None,
            160,
        )?);
        if is_probe {
            if self.probe_icm_preflop_cache.len() > 256 {
                self.probe_icm_preflop_cache.clear();
            }
            self.probe_icm_preflop_cache.insert(key, std::sync::Arc::clone(&sol));
        } else {
            if self.icm_preflop_cache.len() > 256 {
                self.icm_preflop_cache.clear();
            }
            self.icm_preflop_cache.insert(key, std::sync::Arc::clone(&sol));
        }
        Ok(Some(sol))
    }

    pub fn clear_hand_cache(&mut self) {
        self.street_tree_cache.clear();
        self.flop_game_plan_cache.clear();
        self.turn_game_plan_cache.clear();
        self.solved_cache.clear();
        self.executed_hero_policy.clear();
        self.last_preflop_policy = None;
        self.last_postflop_root = None;
        self.last_query_used_fallback = false;
        self.last_hand_key = None;
    }

    /// Return whether the most recent postflop query entered the mid-street low-reach fallback.
    pub fn last_query_used_fallback(&self) -> bool {
        self.last_query_used_fallback
    }

    /// Return the exact public compact purified policy of the last decision executed by
    /// `act_slumbot` (Preflop 169-class OR Postflop 1,326-combo; strictly `hero_hand`-independent,
    /// zero re-solve drift, bit-exact parity with `AgentDecision::sampling_distribution`).
    pub fn last_executed_public_strategy_compact(&self) -> Option<ExecutedPublicPolicy> {
        if let Some((st, solved)) = self.last_postflop_root.as_ref() {
            let (actions, probs_1326) = purified_policy_matrix_1326(solved, st, 0.05);
            return Some(ExecutedPublicPolicy::Postflop1326 {
                actions,
                probs_1326,
            });
        }
        if let Some((actions, probs_169)) = self.last_preflop_policy.as_ref() {
            return Some(ExecutedPublicPolicy::Preflop169 {
                actions: actions.clone(),
                probs_169: probs_169.clone(),
            });
        }
        None
    }

    /// Return the exact public 1,326-combo purified policy matrix of the last decision (Preflop
    /// or Postflop) executed by `act_slumbot` (strictly public, `hero_hand`-independent, zero re-solve drift).
    pub fn last_executed_public_strategy_1326(&self) -> Option<(Vec<HunlAction>, Vec<f32>)> {
        self.last_executed_public_strategy_compact()
            .map(|p| p.to_matrix_1326())
    }

    /// Inspect the number of cached live Flop Game Plans in the current hand (excludes probes).
    pub fn cached_flop_game_plan_count(&self) -> usize {
        self.flop_game_plan_cache.keys().filter(|k| !k.is_probe).count()
    }

    /// Inspect the number of cached live Turn Game Plans in the current hand (excludes probes).
    pub fn cached_turn_game_plan_count(&self) -> usize {
        self.turn_game_plan_cache.keys().filter(|k| !k.is_probe).count()
    }

    /// Retrieve or compute (once per Flop root `(board, street_start_prefix, hero_seat)`) the
    /// strictly frequency-free Asymmetric Minimax [`crate::game_plan::FlopGamePlan`].
    /// Strictly public-range only (`hero_hand = None`), preserving exact suit symmetry & zero leakage.
    fn get_or_compute_flop_game_plan(
        &mut self,
        state: &HunlState,
        belief: &BeliefState,
        board_key: &[u8],
        street_start_prefix: &str,
        hero_seat: Option<Seat>,
        is_probe: bool,
    ) -> Result<(Option<crate::game_plan::FlopGamePlan>, u64), String> {
        if !self.config.enable_flop_game_plan
            || state.street != HandStreet::Flop
            || self.config.flop_depth_limit
                != pokedr_core::DepthLimit::BeforeChance(pokedr_core::Street::Flop)
        {
            return Ok((None, 0));
        }
        let (Some(hs), Some(leaf_eval)) = (hero_seat, &self.config.flop_leaf_evaluator) else {
            return Ok((None, 0));
        };
        if (self.config.icm.is_some() || self.config.rake.is_raked())
            && !leaf_eval.supports_utility_curve()
        {
            return Ok((None, 0));
        }
        let norm_prefix = street_start_prefix.trim_end_matches('/').to_string();
        let live_key = FlopGamePlanCacheKey {
            board_cards: board_key.to_vec(),
            street_start_prefix: norm_prefix.clone(),
            hero_seat: hs,
            is_probe: false,
        };
        if let Some(hit) = self.flop_game_plan_cache.get(&live_key) {
            return Ok((Some(hit.clone()), 0));
        }
        let gp_key = FlopGamePlanCacheKey {
            board_cards: board_key.to_vec(),
            street_start_prefix: norm_prefix,
            hero_seat: hs,
            is_probe,
        };
        if is_probe {
            if let Some(hit) = self.flop_game_plan_cache.get(&gp_key) {
                return Ok((Some(hit.clone()), 0));
            }
        }
        let pub_st = state.to_postflop_public_state()?;
        let min_rel_gp = if self.config.max_range_combos_flop.is_none() {
            1e-4
        } else {
            self.config.min_relative_weight
        };
        let oop_r = belief.to_range_spec(
            Seat::Bb,
            &pub_st.board,
            min_rel_gp,
            self.config.max_range_combos_flop,
            None,
        );
        let ip_r = belief.to_range_spec(
            Seat::Sb,
            &pub_st.board,
            min_rel_gp,
            self.config.max_range_combos_flop,
            None,
        );
        let icm_cfg_opt = if let Some(ref icm_spec) = self.config.icm {
            Some(icm_spec.build_icm_config(pub_st.pot, pub_st.oop_stack, pub_st.ip_stack)?)
        } else {
            None
        };
        let active_flop_prior = self
            .config
            .flop_sizing_prior_net
            .as_ref()
            .or(self.config.sizing_prior_net.as_ref());
        let use_mode_c_prior = active_flop_prior.is_some_and(|p| {
            p.is_v2_icm_aware()
                || !self.config.sizing_prior_fallback_non_chipev
                || (self.config.icm.is_none() && !self.config.rake.is_raked())
        });
        let plan = if use_mode_c_prior {
            active_flop_prior
                .unwrap()
                .propose_flop_plan(
                    &pub_st,
                    &oop_r,
                    &ip_r,
                    hs.postflop_player(),
                    icm_cfg_opt.as_ref(),
                    self.config.rake,
                    self.config.flop_game_plan_config.max_raises,
                )?
        } else {
            crate::game_plan::plan_flop_game_tree(
                &pub_st,
                &oop_r,
                &ip_r,
                hs.postflop_player(),
                std::sync::Arc::clone(leaf_eval),
                icm_cfg_opt.as_ref(),
                self.config.rake,
                self.config.flop_game_plan_config,
            )?
        };
        let fresh_scout_ms = plan.scout_ms.round() as u64;
        self.flop_game_plan_cache.insert(gp_key, plan.clone());
        Ok((Some(plan), fresh_scout_ms))
    }

    /// Retrieve or compute (once per Turn root `(board4, street_start_prefix, hero_seat)`) the
    /// Mode B continuous [`crate::turn_game_plan::TurnGamePlan`] (including Micro-Turn-Lead
    /// `0.12P–0.35P` discovery). Strictly public-range only (`hero_hand = None`), bit-exact
    /// suit symmetry & zero private-info leakage.
    fn get_or_compute_turn_game_plan(
        &mut self,
        state: &HunlState,
        belief: &BeliefState,
        board_key: &[u8],
        street_start_prefix: &str,
        hero_seat: Option<Seat>,
        is_probe: bool,
    ) -> Result<(Option<crate::turn_game_plan::TurnGamePlan>, u64), String> {
        if !self.config.enable_turn_game_plan || state.street != HandStreet::Turn {
            return Ok((None, 0));
        }
        let Some(hs) = hero_seat else {
            return Ok((None, 0));
        };
        let norm_prefix = street_start_prefix.trim_end_matches('/').to_string();
        let live_key = FlopGamePlanCacheKey {
            board_cards: board_key.to_vec(),
            street_start_prefix: norm_prefix.clone(),
            hero_seat: hs,
            is_probe: false,
        };
        if let Some(hit) = self.turn_game_plan_cache.get(&live_key) {
            return Ok((Some(hit.clone()), 0));
        }
        let gp_key = FlopGamePlanCacheKey {
            board_cards: board_key.to_vec(),
            street_start_prefix: norm_prefix,
            hero_seat: hs,
            is_probe,
        };
        if is_probe {
            if let Some(hit) = self.turn_game_plan_cache.get(&gp_key) {
                return Ok((Some(hit.clone()), 0));
            }
        }
        let pub_st = state.to_postflop_public_state()?;
        let min_rel_gp = if self.config.max_range_combos_turn.is_none() {
            1e-4
        } else {
            self.config.min_relative_weight
        };
        let oop_r = belief.to_range_spec(
            Seat::Bb,
            &pub_st.board,
            min_rel_gp,
            self.config.max_range_combos_turn,
            None,
        );
        let ip_r = belief.to_range_spec(
            Seat::Sb,
            &pub_st.board,
            min_rel_gp,
            self.config.max_range_combos_turn,
            None,
        );
        let icm_cfg_opt = if let Some(ref icm_spec) = self.config.icm {
            Some(icm_spec.build_icm_config(pub_st.pot, pub_st.oop_stack, pub_st.ip_stack)?)
        } else {
            None
        };
        let neural_eval = if self.config.turn_depth_limit
            == pokedr_core::DepthLimit::BeforeChance(pokedr_core::Street::Turn)
        {
            self.config
                .turn_leaf_evaluator
                .as_ref()
                .filter(|ev| {
                    (self.config.icm.is_none() && !self.config.rake.is_raked())
                        || ev.supports_utility_curve()
                })
                .cloned()
        } else {
            None
        };
        let active_turn_prior = self
            .config
            .turn_sizing_prior_net
            .as_ref()
            .or(self.config.sizing_prior_net.as_ref());
        let use_mode_c_prior = active_turn_prior.is_some_and(|p| {
            p.is_v2_icm_aware()
                || !self.config.sizing_prior_fallback_non_chipev
                || (self.config.icm.is_none() && !self.config.rake.is_raked())
        });
        let plan = if use_mode_c_prior {
            active_turn_prior
                .unwrap()
                .propose_turn_plan(
                    &pub_st,
                    &oop_r,
                    &ip_r,
                    hs.postflop_player(),
                    icm_cfg_opt.as_ref(),
                    self.config.rake,
                    self.config.turn_game_plan_config.max_raises,
                )?
        } else {
            crate::turn_game_plan::plan_turn_game_tree(
                &pub_st,
                &oop_r,
                &ip_r,
                hs.postflop_player(),
                neural_eval,
                icm_cfg_opt.as_ref(),
                self.config.rake,
                self.config.turn_game_plan_config,
            )?
        };
        let fresh_scout_ms = plan.scout_ms.round() as u64;
        self.turn_game_plan_cache.insert(gp_key, plan.clone());
        Ok((Some(plan), fresh_scout_ms))
    }

    /// Prune per-hand postflop caches strictly above `max_board_len` cards (e.g. `3` to keep Flop
    /// solves while clearing Turn/River branches between multi-runout LBR rollouts).
    pub(crate) fn prune_hand_cache_above_board_len(&mut self, max_board_len: usize) {
        self.street_tree_cache
            .retain(|k, _| k.board_cards.len() <= max_board_len);
        self.flop_game_plan_cache
            .retain(|k, _| k.board_cards.len() <= max_board_len);
        self.turn_game_plan_cache
            .retain(|k, _| k.board_cards.len() <= max_board_len);
        self.solved_cache
            .retain(|k, _| k.board_cards.len() <= max_board_len);
        self.executed_hero_policy
            .retain(|k, _| k.0.len() <= max_board_len);
    }

    /// Record Hero's EXACT executed purified postflop action distribution in the per-hand ledger
    /// (identical to `act_slumbot`), used by Rao-Blackwellized public-state LBR so later streets
    /// reuse Flop/Turn trees and condition beliefs without replay drift.
    pub(crate) fn record_executed_hero_policy(
        &mut self,
        board_cards: &[Card],
        action_str: &str,
        chosen: HunlAction,
        solved: &SolvedSubgameRoot,
    ) {
        let board_key: Vec<u8> = board_cards.iter().map(|c| c.index() as u8).collect();
        let exec_probs = solved.combo_probs_for_observed_action_purified(chosen, 0.05);
        self.executed_hero_policy.insert(
            (board_key.clone(), action_str.to_string(), chosen),
            (solved.combos.clone(), exec_probs),
        );
        // Invalidate dependent probe trees (`3/4`) and probe game plans at or after this street so
        // newer live executed history ALWAYS takes precedence over stale earlier probes!
        let cur_blen = board_key.len();
        self.street_tree_cache.retain(|k, _| {
            !((k.solve_purpose == 3 || k.solve_purpose == 4) && k.board_cards.len() >= cur_blen)
        });
        self.flop_game_plan_cache
            .retain(|k, _| !(k.is_probe && k.board_cards.len() >= cur_blen));
        self.turn_game_plan_cache
            .retain(|k, _| !(k.is_probe && k.board_cards.len() >= cur_blen));
    }

    fn decision_deadline_from(&self, wall_started: std::time::Instant) -> std::time::Instant {
        let total_budget_ms = if self.config.flop_leaf_evaluator.is_none() {
            self.config.decision_budget_ms.max(2000)
        } else if self.config.turn_depth_limit == pokedr_core::DepthLimit::None {
            self.config.decision_budget_ms.max(1200)
        } else {
            self.config.decision_budget_ms
        };
        wall_started + std::time::Duration::from_millis(total_budget_ms)
    }

    /// Decide an action directly from Slumbot-style inputs.
    pub fn act_slumbot(
        &mut self,
        client_pos: u8,
        hole_cards: (Card, Card),
        board_cards: &[Card],
        action_str: &str,
        hand_id: Option<&str>,
    ) -> Result<AgentDecision, String> {
        let wall_started = std::time::Instant::now();
        let hero_seat = Seat::from_slumbot_pos(client_pos)?;
        // Reset per-hand cache when a new hand starts (or action_str is empty/shorter).
        let reset = match (&self.last_hand_key, hand_id) {
            (Some(prev), Some(curr)) => prev != curr,
            (None, Some(_)) => true,
            _ => action_str.is_empty() || !action_str.contains('/'),
        };
        if reset {
            self.street_tree_cache.clear();
            self.flop_game_plan_cache.clear();
            self.turn_game_plan_cache.clear();
            self.solved_cache.clear();
            self.executed_hero_policy.clear();
            self.last_preflop_policy = None;
            self.last_postflop_root = None;
            self.last_hand_key = hand_id.map(str::to_string);
        }

        let decision_deadline = self.decision_deadline_from(wall_started);
        let (state, solved_opt) = self.solve_position_anchored_with_deadline(
            action_str,
            board_cards,
            Some((hero_seat, hole_cards)),
            false,
            Some(decision_deadline),
        )?;
        if state.outcome != HandOutcome::Ongoing {
            return Err(format!("hand is already finished: {:?}", state.outcome));
        }
        if state.to_act != hero_seat {
            return Err(format!(
                "not hero's turn: hero={hero_seat:?}, to_act={:?}, action={action_str:?}",
                state.to_act
            ));
        }
        if state.street == HandStreet::Preflop {
            let preflop_prefix = action_str.split('/').next().unwrap_or("");
            let icm_live_opt = if let Some(icm_sol) = self.get_or_solve_icm_preflop(false)? {
                let parsed_pf = parse_slumbot_action_string(preflop_prefix)?
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                let (_, _, live) =
                    icm_sol.replay_hu_preflop(&self.config.initial_hand_state(), &parsed_pf);
                live.filter(|(actor, acts)| *actor == hero_seat && !acts.is_empty())
            } else {
                None
            };
            let live_node_opt = if icm_live_opt.is_none() {
                if let Some(ref pvn) = self.config.preflop_vnet {
                    if self.preflop_offtree_cache.len() > 512 {
                        self.preflop_offtree_cache.clear();
                    }
                    let trace = replay_preflop_with_realtime_solver_for_root(
                        self.config.initial_hand_state(),
                        preflop_prefix,
                        self.config.preflop_blueprint.as_deref(),
                        pvn.as_ref(),
                        &mut self.preflop_offtree_cache,
                        Some(hero_seat),
                    )?;
                    trace
                        .live_node
                        .filter(|(actor, acts, _)| *actor == hero_seat && !acts.is_empty())
                } else {
                    None
                }
            } else {
                None
            };

            let all_combos = all_1326_combos();
            let mut seen_class = [false; NUM_CLASSES_169];
            let mut rep_cards = [(Card::deck()[0], Card::deck()[1]); NUM_CLASSES_169];
            for &(c1, c2) in &all_combos {
                let ci = class169_from_cards(c1, c2);
                if !seen_class[ci] {
                    seen_class[ci] = true;
                    rep_cards[ci] = (c1, c2);
                }
            }
            let hero_c_idx = class169_from_cards(hole_cards.0, hole_cards.1);
            let mut hero_raw_decision: Option<PreflopDecision> = None;
            let mut pf_actions: Vec<HunlAction> = Vec::new();
            let mut class_decs: Vec<Vec<(HunlAction, f32)>> = Vec::with_capacity(NUM_CLASSES_169);
            for (ci, &(c1, c2)) in rep_cards.iter().enumerate() {
                let raw_dec = if let Some((_, ref act_probs)) = icm_live_opt {
                    let dist: Vec<(HunlAction, f32)> = act_probs
                        .iter()
                        .map(|(a, p)| (state.clamp_action(*a), p[ci]))
                        .collect();
                    PreflopDecision::normalize(dist)
                } else if let Some((_, ref live_acts, ref strat)) = live_node_opt {
                    let mut dist = Vec::with_capacity(live_acts.len());
                    for (a_idx, &act) in live_acts.iter().enumerate() {
                        dist.push((
                            state.clamp_action(act),
                            strat[a_idx * NUM_CLASSES_169 + ci],
                        ));
                    }
                    PreflopDecision::normalize(dist)
                } else {
                    preflop_strategy_with_blueprint(
                        &state,
                        preflop_prefix,
                        c1,
                        c2,
                        self.config.preflop_blueprint.as_deref(),
                    )
                };
                if ci == hero_c_idx {
                    hero_raw_decision = Some(raw_dec.clone());
                }
                let purified = purify_distribution_for_state(&raw_dec.actions, &state, 0.05);
                for &(a, _) in &purified {
                    if !pf_actions.contains(&a) {
                        pf_actions.push(a);
                    }
                }
                class_decs.push(purified);
            }
            let n_act = pf_actions.len().max(1);
            let mut probs_169 = vec![0.0f32; n_act * NUM_CLASSES_169];
            for (ci, purified) in class_decs.iter().enumerate() {
                for &(a, p) in purified {
                    if let Some(a_idx) = pf_actions.iter().position(|&x| x == a) {
                        probs_169[a_idx * NUM_CLASSES_169 + ci] += p;
                    }
                }
            }
            self.last_postflop_root = None;
            self.last_preflop_policy = Some((pf_actions, probs_169));

            let decision = hero_raw_decision.unwrap_or_else(|| {
                preflop_strategy_with_blueprint(
                    &state,
                    preflop_prefix,
                    hole_cards.0,
                    hole_cards.1,
                    self.config.preflop_blueprint.as_deref(),
                )
            });
            let (chosen, sampling_distribution) =
                self.sample_action_purified(&decision.actions, &state, 0.05);
            return Ok(AgentDecision {
                action: chosen,
                distribution: decision.actions,
                sampling_distribution,
                action_evs: Vec::new(),
                street: HandStreet::Preflop,
                solver_iterations: 0,
                elapsed_ms: wall_started.elapsed().as_secs_f64() * 1000.0,
            });
        }
        let solved = solved_opt
            .ok_or_else(|| "postflop street-anchored solve produced no root".to_string())?;
        let dist = solved.action_probs_for_hand_on_board(Some(&state.board), hole_cards.0, hole_cards.1);
        let action_evs = if self.config.export_action_evs {
            solved.action_evs_for_hand(hole_cards.0, hole_cards.1)
        } else {
            Vec::new()
        };
        let (chosen, sampling_distribution) = self.sample_action_purified(&dist, &state, 0.05);
        // Record Hero's EXACT executed purified policy in the per-hand ledger so later streets
        // condition Hero's belief on this exact distribution (zero replay drift!).
        let board_key: Vec<u8> = state.board.cards().iter().map(|c| c.index() as u8).collect();
        let exec_probs = solved.combo_probs_for_observed_action_purified(chosen, 0.05);
        let cur_blen = board_key.len();
        self.executed_hero_policy.insert(
            (board_key, action_str.to_string(), chosen),
            (solved.combos.clone(), exec_probs),
        );
        // Invalidate dependent probe trees (`3/4`) and probe game plans at or after this street so
        // newer live executed history ALWAYS supersedes any stale pre-execution probes (Astra R5 P1-5)!
        self.street_tree_cache.retain(|k, _| {
            !((k.solve_purpose == 3 || k.solve_purpose == 4) && k.board_cards.len() >= cur_blen)
        });
        self.flop_game_plan_cache
            .retain(|k, _| !(k.is_probe && k.board_cards.len() >= cur_blen));
        self.turn_game_plan_cache
            .retain(|k, _| !(k.is_probe && k.board_cards.len() >= cur_blen));
        self.last_preflop_policy = None;
        self.last_postflop_root = Some((state.clone(), solved.clone()));
        Ok(AgentDecision {
            action: chosen,
            distribution: dist,
            sampling_distribution,
            action_evs,
            street: state.street,
            solver_iterations: solved.iterations,
            elapsed_ms: wall_started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Solve a postflop position using exact street-start anchoring (used by `act_slumbot`,
    /// `query_public_strategy_1326`, and `eval-exploitability`).
    pub fn solve_position_anchored(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
        hero_opt: Option<(Seat, (Card, Card))>,
        compute_exploitability: bool,
    ) -> Result<(HunlState, Option<SolvedSubgameRoot>), String> {
        self.solve_position_anchored_with_deadline(
            action_str,
            board_cards,
            hero_opt,
            compute_exploitability,
            None,
        )
    }

    /// Solve a postflop position using exact street-start anchoring with a unified wall-clock
    /// `DecisionBudget` deadline across replay + solve + safe fallback (Astra Section 10.2).
    pub fn solve_position_anchored_with_deadline(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
        hero_opt: Option<(Seat, (Card, Card))>,
        compute_exploitability: bool,
        deadline: Option<std::time::Instant>,
    ) -> Result<(HunlState, Option<SolvedSubgameRoot>), String> {
        self.solve_position_anchored_with_deadline_and_mode(
            action_str,
            board_cards,
            hero_opt,
            compute_exploitability,
            deadline,
            false,
        )
    }

    fn solve_position_anchored_with_deadline_and_mode(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
        hero_opt: Option<(Seat, (Card, Card))>,
        compute_exploitability: bool,
        mut deadline: Option<std::time::Instant>,
        is_probe: bool,
    ) -> Result<(HunlState, Option<SolvedSubgameRoot>), String> {
        let hero_seat = hero_opt.map(|(s, _)| s);
        let hero_hand = hero_opt.map(|(_, h)| h);
        self.last_query_used_fallback = false;
        let mut state = self.config.initial_hand_state();
        let mut belief = BeliefState::uniform();
        let parsed = parse_slumbot_action_string(action_str)?;
        let mut prefix = String::new();
        let n_streets = parsed.len();
        let mut prev_turn_bridge: Option<(Vec<HunlAction>, TurnRiverBridge)> = None;

        for (street_idx, street_actions) in parsed.iter().enumerate() {
            if street_idx > 0 {
                prefix.push('/');
            }
            let target_board_len = match street_idx {
                0 => 0,
                1 => 3,
                2 => 4,
                3 => 5,
                _ => return Err(format!("too many streets in {action_str:?}")),
            };
            if target_board_len > 0 && board_cards.len() >= target_board_len {
                state.set_board(board_cards[..target_board_len].to_vec())?;
                belief.remove_board_conflicts(&state.board);
            }

            if street_idx == 0 {
                let pf_started = std::time::Instant::now();
                if let Some((oop_169, ip_169, can_donk_ov)) = self.custom_preflop_ranges {
                    belief = BeliefState::from_preflop_reaches_169(&ip_169, &oop_169);
                    for &act in street_actions {
                        prefix.push_str(&act.to_slumbot_incr());
                        state.apply_action(act)?;
                    }
                    state.can_donk = can_donk_ov;
                } else if let Some(icm_sol) = self.get_or_solve_icm_preflop(is_probe)? {
                    let (sb_r, bb_r, _) =
                        icm_sol.replay_hu_preflop(&self.config.initial_hand_state(), street_actions);
                    belief = BeliefState::from_preflop_reaches_169(&sb_r, &bb_r);
                    for &act in street_actions {
                        prefix.push_str(&act.to_slumbot_incr());
                        state.apply_action(act)?;
                    }
                } else if let Some(ref pvn) = self.config.preflop_vnet {
                    let pf_str: String = street_actions
                        .iter()
                        .map(|a| a.to_slumbot_incr())
                        .collect();
                    let trace = if is_probe {
                        if self.probe_preflop_offtree_cache.len() > 512 {
                            self.probe_preflop_offtree_cache.clear();
                        }
                        replay_preflop_with_realtime_solver_for_root_with_live_cache(
                            self.config.initial_hand_state(),
                            &pf_str,
                            self.config.preflop_blueprint.as_deref(),
                            pvn.as_ref(),
                            Some(&self.preflop_offtree_cache),
                            &mut self.probe_preflop_offtree_cache,
                            hero_seat,
                        )?
                    } else {
                        if self.preflop_offtree_cache.len() > 512 {
                            self.preflop_offtree_cache.clear();
                        }
                        replay_preflop_with_realtime_solver_for_root(
                            self.config.initial_hand_state(),
                            &pf_str,
                            self.config.preflop_blueprint.as_deref(),
                            pvn.as_ref(),
                            &mut self.preflop_offtree_cache,
                            hero_seat,
                        )?
                    };
                    belief = BeliefState::from_preflop_reaches_169(&trace.sb_reach, &trace.bb_reach);
                    for &act in street_actions {
                        prefix.push_str(&act.to_slumbot_incr());
                        state.apply_action(act)?;
                    }
                } else {
                    for &act in street_actions {
                        let is_hero = hero_seat == Some(state.to_act);
                        belief.update_preflop_action_with_blueprint_for_role(
                            &state,
                            &prefix,
                            act,
                            self.config.preflop_blueprint.as_deref(),
                            is_hero,
                        );
                        prefix.push_str(&act.to_slumbot_incr());
                        state.apply_action(act)?;
                    }
                }
                // Do not let one-time cross-hand cold off-tree preflop cache population consume
                // the live postflop street's DecisionBudget (which otherwise starved Flop CFR to
                // `hard_floor = 8` iters on the first appearance of an off-tree 3B/4B size!).
                if n_streets > 1 {
                    let pf_elapsed = pf_started.elapsed();
                    deadline = deadline.map(|dl| dl + pf_elapsed);
                }
                continue;
            }

            let is_last_street = street_idx + 1 == n_streets;
            let street_actions_str: String = street_actions
                .iter()
                .map(|a| a.to_slumbot_incr())
                .collect();
            // Isolate hypothetical LBR probe caches (`3/4`) from live Hero caches (`1/2`) so probes
            // NEVER contaminate or mutate live Hero's street-tree cache (Astra Round-2 P1-4).
            let solve_purpose = match (hero_seat, is_probe) {
                (None, _) => 0u8,
                (Some(Seat::Sb), false) => 1u8,
                (Some(Seat::Bb), false) => 2u8,
                (Some(Seat::Sb), true) => 3u8,
                (Some(Seat::Bb), true) => 4u8,
            };
            let board_key: Vec<u8> = state.board.cards().iter().map(|c| c.index() as u8).collect();
            let cache_key = StreetTreeCacheKey {
                board_cards: board_key.clone(),
                street_start_prefix: prefix.clone(),
                street_actions_str: street_actions_str.clone(),
                solve_purpose,
            };
            // Zero-cost past-street cache reuse (both Hero-closing AND Villain-closing streets!):
            // Case A: Street ended with Hero's own action already recorded in `executed_hero_policy`
            //   (e.g. Hero called `kb225c` after solving `kb225`, or checked back `kk` after `k`).
            //   The cached tree for `street_actions[..len-1]` ALREADY contains all `len` path_steps!
            // Case B: Street ended with Hero acting second-to-last (`hero_act` in `executed_hero_policy`)
            //   and Villain closing the street with Call or Check (e.g. Hero bet `b2000` -> Villain called `c`,
            //   or Hero checked `k` -> Villain checked back `k`). The cached tree for `street_actions[..len-2]`
            //   saved Villain's exact 1-step-ahead response node in `closing_child_steps`!
            // Astra Round-4 P1-6: When `is_probe == true` on a past street, ALSO check the live
            // Hero namespace (`1`/`2`) READ-ONLY (exact key, Case A, and Case B) before falling back
            // to a fresh replay so cross-street probes (e.g. `b220c/kk/kb270`) inherit the exact live
            // Flop/Turn belief tree and `TurnRiverBridge` without mutating any live cache entry!
            let lookup_past_street_tree = |purpose: u8| -> Option<SolvedStreetTree> {
                let exact_key = StreetTreeCacheKey {
                    board_cards: board_key.clone(),
                    street_start_prefix: prefix.clone(),
                    street_actions_str: street_actions_str.clone(),
                    solve_purpose: purpose,
                };
                if let Some(hit) = self.street_tree_cache.get(&exact_key) {
                    return Some(hit.clone());
                }
                if street_actions.is_empty() {
                    return None;
                }
                let prev_len = street_actions.len() - 1;
                let prev_str: String = street_actions[..prev_len]
                    .iter()
                    .map(|a| a.to_slumbot_incr())
                    .collect();
                let mut prefix_before_last = prefix.clone();
                prefix_before_last.push_str(&prev_str);
                let last_act = street_actions[prev_len];
                if self.executed_hero_policy.contains_key(&(
                    board_key.clone(),
                    prefix_before_last,
                    last_act,
                )) {
                    let prev_key = StreetTreeCacheKey {
                        board_cards: board_key.clone(),
                        street_start_prefix: prefix.clone(),
                        street_actions_str: prev_str,
                        solve_purpose: purpose,
                    };
                    if let Some(hit) = self
                        .street_tree_cache
                        .get(&prev_key)
                        .filter(|st| st.path_steps.len() >= street_actions.len())
                    {
                        return Some(hit.clone());
                    }
                }
                if street_actions.len() >= 2
                    && matches!(last_act, HunlAction::Call | HunlAction::Check)
                {
                    let prev2_len = street_actions.len() - 2;
                    let prev2_str: String = street_actions[..prev2_len]
                        .iter()
                        .map(|a| a.to_slumbot_incr())
                        .collect();
                    let mut prefix_before_hero = prefix.clone();
                    prefix_before_hero.push_str(&prev2_str);
                    let hero_act = street_actions[prev2_len];
                    if self.executed_hero_policy.contains_key(&(
                        board_key.clone(),
                        prefix_before_hero,
                        hero_act,
                    )) {
                        let prev2_key = StreetTreeCacheKey {
                            board_cards: board_key.clone(),
                            street_start_prefix: prefix.clone(),
                            street_actions_str: prev2_str,
                            solve_purpose: purpose,
                        };
                        if let Some(prev_tree) = self.street_tree_cache.get(&prev2_key) {
                            if prev_tree.path_steps.len() >= street_actions.len() - 1 {
                                if let Some((_, child_step)) = prev_tree
                                    .closing_child_steps
                                    .iter()
                                    .find(|(a, cs)| *a == hero_act && cs.actions.contains(&last_act))
                                {
                                    let mut extended = prev_tree.clone();
                                    extended.path_steps.truncate(street_actions.len() - 1);
                                    extended.path_steps.push(child_step.clone());
                                    extended.closing_child_steps.clear();
                                    return Some(extended);
                                }
                            }
                        }
                    }
                }
                None
            };
            let hero_suffix_cached = if !is_last_street && !compute_exploitability {
                let live_purpose_opt = if is_probe {
                    match hero_seat {
                        Some(Seat::Sb) => Some(1u8),
                        Some(Seat::Bb) => Some(2u8),
                        None => None,
                    }
                } else {
                    None
                };
                if is_probe {
                    // Authoritative live history (`1/2`) ALWAYS takes precedence over any stale
                    // probe entry (`3/4`) — even if `cache_key` already exists in `3/4`!
                    // Fixes Astra R5 P1-5 & Carbon P1-B (`b220c/b270` probe -> live -> `b220c/b270c/...`,
                    // cold `b220c/kk/kb270` -> live Flop -> `b220c/kk/kb300`, and Turn->River bridges!).
                    live_purpose_opt
                        .and_then(lookup_past_street_tree)
                        .or_else(|| {
                            if self.street_tree_cache.contains_key(&cache_key) {
                                None
                            } else {
                                lookup_past_street_tree(solve_purpose)
                            }
                        })
                } else if !self.street_tree_cache.contains_key(&cache_key) {
                    lookup_past_street_tree(solve_purpose)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(reused) = hero_suffix_cached {
                self.street_tree_cache.insert(cache_key.clone(), reused);
            }
            let need_fresh =
                compute_exploitability || !self.street_tree_cache.contains_key(&cache_key);
            let solved_tree = if !need_fresh {
                self.street_tree_cache.get(&cache_key).unwrap().clone()
            } else {
                let replay_iters = if !is_last_street {
                    Some(match state.street {
                        HandStreet::River => 160,
                        HandStreet::Turn => {
                            if self.config.turn_depth_limit
                                == pokedr_core::DepthLimit::BeforeChance(pokedr_core::Street::Turn)
                            {
                                128
                            } else {
                                64
                            }
                        }
                        HandStreet::Flop => {
                            if self.config.flop_leaf_evaluator.is_some()
                                && self.config.flop_depth_limit
                                    == pokedr_core::DepthLimit::AfterChance(pokedr_core::Street::Turn)
                            {
                                16
                            } else {
                                24
                            }
                        }
                        _ => 32,
                    })
                } else {
                    None
                };
                // Strictly non-extending DecisionBudget (Astra Round-3 B3):
                // - Past-street replay reserves >=450ms for the live street whenever budget permits.
                // - Multi-action live street reserves 60ms inside `dl` for potential rare off-equilibrium
                //   mid-street fallback so the fallback never enters with 0ms remaining.
                let step_deadline = deadline.map(|dl| {
                    let now = std::time::Instant::now();
                    let rem = dl.saturating_duration_since(now);
                    if !is_last_street {
                        // Past-street belief replay (e.g. cold Flop `kk` replay after OOP `NoDonk`
                        // fast-path) must stay compact (~100-450ms) so it never starves the live
                        // Turn/River decision's convergence budget. Keep uncapped when tests pass
                        // large diagnostic budgets (>10s).
                        let mut replay_cap = rem
                            .mul_f32(0.30)
                            .min(rem.saturating_sub(std::time::Duration::from_millis(400)));
                        if rem <= std::time::Duration::from_secs(10) {
                            replay_cap = replay_cap.min(std::time::Duration::from_millis(450));
                        }
                        (now + replay_cap).min(dl)
                    } else if street_actions.len() >= 2 {
                        let reserve = std::time::Duration::from_millis(60);
                        if rem > reserve * 2 {
                            dl - reserve
                        } else {
                            dl
                        }
                    } else {
                        dl
                    }
                });
                let river_parent_safe = if is_last_street && state.street == HandStreet::River {
                    if let (Some(hs), Some((turn_acts, bridge)), Some(&r_card)) = (
                        hero_seat,
                        prev_turn_bridge.as_ref(),
                        board_cards.get(4),
                    ) {
                        let vil_player = hs.other().postflop_player();
                        bridge
                            .extract_river_br_u1326(turn_acts, r_card, vil_player)
                            .map(|u| (vil_player, u))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let river_parent_safe_slice = river_parent_safe
                    .as_ref()
                    .map(|(p, v)| (*p, v.as_slice(), 0.75f32));
                let (precomputed_flop_plan, fresh_flop_ms) = self.get_or_compute_flop_game_plan(
                    &state,
                    &belief,
                    &board_key,
                    &prefix,
                    hero_seat,
                    is_probe,
                )?;
                let (precomputed_turn_plan, fresh_turn_ms) = self.get_or_compute_turn_game_plan(
                    &state,
                    &belief,
                    &board_key,
                    &prefix,
                    hero_seat,
                    is_probe,
                )?;
                // Exact zero-approximation fast-path: when `FlopGamePlan` / `TurnGamePlan` prunes
                // OOP donk betting (`hero_bets.is_empty() && hero_apply_on_donk`) at a street root
                // (`street_actions.is_empty()`), `Check` is literally the ONLY legal edge in the
                // street tree for 100% of OOP's range. Skipping the throwaway root solve saves
                // ~950ms on every BB SRP Flop check with bit-for-bit identical strategies, while
                // keeping full solves whenever `compute_exploitability` or `export_action_evs` is on.
                let is_forced_nodonk_root = is_last_street
                    && street_actions.is_empty()
                    && !compute_exploitability
                    && !self.config.export_action_evs
                    && state.can_donk
                    && state.to_act.postflop_player() == pokedr_core::Player::Oop
                    && state.to_call() == 0
                    && ((state.street == HandStreet::Flop
                        && precomputed_flop_plan.as_ref().is_some_and(|p| {
                            p.hero == pokedr_core::Player::Oop
                                && p.hero_apply_on_donk
                                && p.hero_flop_bets.is_empty()
                        }))
                        || (state.street == HandStreet::Turn
                            && precomputed_turn_plan.as_ref().is_some_and(|p| {
                                p.hero == pokedr_core::Player::Oop
                                    && p.hero_apply_on_donk
                                    && p.hero_turn_bets.is_empty()
                            })));
                if is_forced_nodonk_root {
                    let oop_combos = belief
                        .to_range_spec(
                            Seat::Bb,
                            &state.board,
                            self.config.min_relative_weight,
                            None,
                            None,
                        )
                        .combos()
                        .to_vec();
                    let ip_combos = belief
                        .to_range_spec(
                            Seat::Sb,
                            &state.board,
                            self.config.min_relative_weight,
                            None,
                            None,
                        )
                        .combos()
                        .to_vec();
                    let n_oop = oop_combos.len();
                    let n_ip = ip_combos.len();
                    let core_street = match state.street {
                        HandStreet::Flop => pokedr_core::Street::Flop,
                        HandStreet::Turn => pokedr_core::Street::Turn,
                        _ => pokedr_core::Street::River,
                    };
                    let root = SolvedSubgameRoot {
                        street: core_street,
                        actor: state.to_act,
                        actions: vec![HunlAction::Check],
                        combos: oop_combos.clone(),
                        strategy: pokedr_core::NodeLocalStrategySnapshot {
                            player: pokedr_core::Player::Oop,
                            combos: n_oop,
                            actions: 1,
                            action_major: vec![1.0f32; n_oop],
                        },
                        oop_combos,
                        ip_combos,
                        root_oop_cfv: vec![0.0f32; n_oop],
                        root_ip_cfv: vec![0.0f32; n_ip],
                        pot_at_root: state.pot,
                        iterations: 1,
                        elapsed_ms: (fresh_flop_ms.saturating_add(fresh_turn_ms)) as f64,
                        exploitability_bb100: None,
                        cond_exploitability_bb100: None,
                        opp_reach_mass: 1.0,
                        is_fallback: false,
                        node_action_evs: None,
                        diag_oop_reach: Vec::new(),
                        diag_ip_reach: Vec::new(),
                    };
                    return Ok((state, Some(root)));
                }
                let st = solve_street_anchored_subgame_with_plan_and_deadline(
                    &state,
                    &belief,
                    street_actions,
                    hero_seat,
                    hero_hand,
                    &self.config,
                    replay_iters,
                    is_last_street && compute_exploitability,
                    is_last_street && hero_seat.is_some(),
                    river_parent_safe_slice,
                    precomputed_flop_plan.as_ref(),
                    precomputed_turn_plan.as_ref(),
                    fresh_flop_ms.saturating_add(fresh_turn_ms),
                    step_deadline,
                )?;
                if !compute_exploitability {
                    self.street_tree_cache.insert(cache_key.clone(), st.clone());
                }
                st
            };

            // Advance `state` and `belief` across observed actions on this street.
            let mut end_state = state.clone();
            let mut end_belief = belief.clone();
            let mut belief_before_last_act = belief.clone();
            for (step_idx, &act) in street_actions.iter().enumerate() {
                if step_idx + 1 == street_actions.len() {
                    belief_before_last_act = end_belief.clone();
                }
                if let Some(step) = solved_tree.path_steps.get(step_idx) {
                    let is_hero_step = hero_seat == Some(step.actor);
                    if is_hero_step {
                        // Prefer Hero's EXACT recorded executed policy from the per-hand ledger
                        // (eliminating replay drift when villain later plays off-tree sizes!).
                        if let Some((rec_combos, rec_probs)) =
                            self.executed_hero_policy.get(&(board_key.clone(), prefix.clone(), act))
                        {
                            end_belief.update_with_combo_probs_on_board(
                                step.actor,
                                Some(&state.board),
                                rec_combos,
                                rec_probs,
                                0.0,
                            );
                        } else {
                            // Cold external replay (no live `executed_hero_policy` entry):
                            // Use raw solver probabilities with a tiny `1e-3` public floor so
                            // low-frequency Hero combos (`< 5%` purification) are NOT deleted from
                            // mid-street fallback solves (preventing nearest-neighbor suit-blocker
                            // aliasing like `KsQd` copying `KhQd`!) while remaining 100% public
                            // (`hero_hand`-independent, exact suit symmetry preserved).
                            let p = step.combo_probs_for_observed_action(act);
                            end_belief.update_with_combo_probs_on_board(
                                step.actor,
                                Some(&state.board),
                                &step.combos,
                                &p,
                                0.001,
                            );
                        }
                    } else {
                        let p = step.combo_probs_for_observed_villain_action(act, &end_state);
                        let lam = match act {
                            HunlAction::BetTo(_) => 0.015,
                            HunlAction::Call => 0.03,
                            HunlAction::Check => 0.10,
                            HunlAction::Fold => 0.03,
                        };
                        end_belief.update_with_combo_probs_on_board(
                            step.actor,
                            Some(&state.board),
                            &step.combos,
                            &p,
                            lam,
                        );
                    }
                }
                prefix.push_str(&act.to_slumbot_incr());
                end_state.apply_action(act)?;
            }

            if is_last_street && end_state.outcome == HandOutcome::Ongoing {
                // Check if the hand is still on this street (the usual case when acting postflop).
                if end_state.street == state.street {
                    let min_reach = if end_state.street == HandStreet::River {
                        MIN_ANCHORED_OPP_REACH_MASS
                    } else {
                        // Synchronized with `subgame.rs` (`parent_safe_br_u1326`):
                        // In-tree Flop/Turn branches with `>= 1.5%` Villain reach stay inside the
                        // street-anchored equilibrium tree (zero belief-floor contamination);
                        // genuine low-reach / off-tree raises (`< 1.5%`) refine via Safe Nested
                        // Re-Solving with exact `parent_safe_br_u1326`!
                        0.015
                    };
                    if let Some(target_step) = solved_tree.path_steps.get(street_actions.len()) {
                        if target_step.actor == end_state.to_act
                            && (street_actions.is_empty()
                                || target_step.opp_reach_mass >= min_reach)
                        {
                            let root = target_step.to_solved_root(
                                solved_tree.street,
                                end_state.pot,
                                solved_tree.iterations,
                                solved_tree.elapsed_ms,
                                solved_tree.exploitability_bb100,
                            );
                            return Ok((end_state, Some(root)));
                        }
                    }
                    // Rare fallback: opponent took a low-reach (<0.5% River / <1.5% Flop-Turn) off-equilibrium line.
                    // Enforce EXACT Moravcik (2016) Maxmargin Parent-to-Child Safe Nested Re-Solving across
                    // ALL postflop streets (Flop, Turn, and River) using Villain's exact pre-action BR-CFV
                    // (`parent_safe_br_u1326`) shifted by `street_commit(vil)` and Villain's pre-action reach
                    // (`belief_before_last_act`) — eliminating ghost-branch collapse on off-tree shoves!
                    let (fb_belief, fb_safe_alt) =
                        if let Some((vil_player, mut u1326)) = solved_tree.parent_safe_br_u1326.clone() {
                            let vil_seat = Seat::from_postflop_player(vil_player);
                            let commit_shift = end_state.street_commit(vil_seat) as f32;
                            for u in &mut u1326 {
                                *u += commit_shift;
                            }
                            (&belief_before_last_act, Some((vil_player, u1326)))
                        } else {
                            (&end_belief, None)
                        };
                    let fb_safe_slice = fb_safe_alt.as_ref().map(|(p, v)| (*p, v.as_slice()));
                    let fb_deadline = deadline.map(|dl| {
                        let min_fb = std::time::Instant::now()
                            + std::time::Duration::from_millis(match end_state.street {
                                HandStreet::River => 120,
                                HandStreet::Flop => 420,
                                _ => 100,
                            });
                        dl.max(min_fb)
                    });
                    let fb_flop_plan = if end_state.street == HandStreet::Flop {
                        hero_seat.and_then(|hs| {
                            let norm_p = cache_key
                                .street_start_prefix
                                .trim_end_matches('/')
                                .to_string();
                            let live_key = FlopGamePlanCacheKey {
                                board_cards: board_key.clone(),
                                street_start_prefix: norm_p.clone(),
                                hero_seat: hs,
                                is_probe: false,
                            };
                            self.flop_game_plan_cache.get(&live_key).cloned().or_else(|| {
                                if is_probe {
                                    let probe_key = FlopGamePlanCacheKey {
                                        board_cards: board_key.clone(),
                                        street_start_prefix: norm_p,
                                        hero_seat: hs,
                                        is_probe: true,
                                    };
                                    self.flop_game_plan_cache.get(&probe_key).cloned()
                                } else {
                                    None
                                }
                            })
                        })
                    } else {
                        None
                    };
                    let fb = solve_postflop_subgame_with_plan_and_deadline(
                        &end_state,
                        fb_belief,
                        hero_seat,
                        hero_hand,
                        &self.config,
                        None,
                        fb_safe_slice,
                        fb_flop_plan.as_ref(),
                        compute_exploitability,
                        if compute_exploitability { None } else { fb_deadline },
                    )?;
                    self.last_query_used_fallback = true;
                    return Ok((end_state, Some(fb)));
                }
            }

            if state.street == HandStreet::Turn {
                let turn_ok = solved_tree
                    .path_steps
                    .get(street_actions.len())
                    .is_none_or(|st| street_actions.is_empty() || st.opp_reach_mass >= 0.015);
                if turn_ok {
                    if let Some(bridge) = solved_tree.turn_river_bridge.clone() {
                        prev_turn_bridge = Some((street_actions.clone(), bridge));
                    }
                } else {
                    prev_turn_bridge = None;
                }
            }
            state = end_state;
            belief = end_belief;
        }

        // Arrived at the start of a new street with 0 actions so far on that street (e.g. "b225c/").
        let final_cards = match state.street {
            HandStreet::Preflop => 0,
            HandStreet::Flop => board_cards.len().min(3),
            HandStreet::Turn => board_cards.len().min(4),
            HandStreet::River => board_cards.len().min(5),
        };
        if final_cards > 0 {
            state.set_board(board_cards[..final_cards].to_vec())?;
            belief.remove_board_conflicts(&state.board);
        }
        if state.street == HandStreet::Preflop || state.outcome != HandOutcome::Ongoing {
            return Ok((state, None));
        }

        let solve_purpose = match (hero_seat, is_probe) {
            (None, _) => 0u8,
            (Some(Seat::Sb), false) => 1u8,
            (Some(Seat::Bb), false) => 2u8,
            (Some(Seat::Sb), true) => 3u8,
            (Some(Seat::Bb), true) => 4u8,
        };
        let board_key: Vec<u8> = state.board.cards().iter().map(|c| c.index() as u8).collect();
        let cache_key = StreetTreeCacheKey {
            board_cards: board_key.clone(),
            street_start_prefix: prefix.clone(),
            street_actions_str: String::new(),
            solve_purpose,
        };
        let river_parent_safe = if state.street == HandStreet::River {
            if let (Some(hs), Some((turn_acts, bridge)), Some(&r_card)) = (
                hero_seat,
                prev_turn_bridge.as_ref(),
                board_cards.get(4),
            ) {
                let vil_player = hs.other().postflop_player();
                bridge
                    .extract_river_br_u1326(turn_acts, r_card, vil_player)
                    .map(|u| (vil_player, u))
            } else {
                None
            }
        } else {
            None
        };
        let river_parent_safe_slice = river_parent_safe
            .as_ref()
            .map(|(p, v)| (*p, v.as_slice(), 0.75f32));
        let solved_tree = if !compute_exploitability {
            if let Some(cached) = self.street_tree_cache.get(&cache_key) {
                cached.clone()
            } else {
                let (precomputed_flop_plan, fresh_flop_ms) = self.get_or_compute_flop_game_plan(
                    &state,
                    &belief,
                    &board_key,
                    &prefix,
                    hero_seat,
                    is_probe,
                )?;
                let (precomputed_turn_plan, fresh_turn_ms) = self.get_or_compute_turn_game_plan(
                    &state,
                    &belief,
                    &board_key,
                    &prefix,
                    hero_seat,
                    is_probe,
                )?;
                // Exact zero-approximation fast-path at brand-new street root (`&[]`): when
                // `FlopGamePlan` / `TurnGamePlan` prunes OOP donking (`hero_bets.is_empty()`),
                // `Check` is literally the ONLY legal edge in the tree for 100% of OOP's range.
                let is_forced_nodonk_root = !self.config.export_action_evs
                    && state.can_donk
                    && state.to_act.postflop_player() == pokedr_core::Player::Oop
                    && state.to_call() == 0
                    && ((state.street == HandStreet::Flop
                        && precomputed_flop_plan.as_ref().is_some_and(|p| {
                            p.hero == pokedr_core::Player::Oop
                                && p.hero_apply_on_donk
                                && p.hero_flop_bets.is_empty()
                        }))
                        || (state.street == HandStreet::Turn
                            && precomputed_turn_plan.as_ref().is_some_and(|p| {
                                p.hero == pokedr_core::Player::Oop
                                    && p.hero_apply_on_donk
                                    && p.hero_turn_bets.is_empty()
                            })));
                if is_forced_nodonk_root {
                    let oop_combos = belief
                        .to_range_spec(
                            Seat::Bb,
                            &state.board,
                            self.config.min_relative_weight,
                            None,
                            None,
                        )
                        .combos()
                        .to_vec();
                    let ip_combos = belief
                        .to_range_spec(
                            Seat::Sb,
                            &state.board,
                            self.config.min_relative_weight,
                            None,
                            None,
                        )
                        .combos()
                        .to_vec();
                    let n_oop = oop_combos.len();
                    let n_ip = ip_combos.len();
                    let core_street = match state.street {
                        HandStreet::Flop => pokedr_core::Street::Flop,
                        HandStreet::Turn => pokedr_core::Street::Turn,
                        _ => pokedr_core::Street::River,
                    };
                    let root = SolvedSubgameRoot {
                        street: core_street,
                        actor: state.to_act,
                        actions: vec![HunlAction::Check],
                        combos: oop_combos.clone(),
                        strategy: pokedr_core::NodeLocalStrategySnapshot {
                            player: pokedr_core::Player::Oop,
                            combos: n_oop,
                            actions: 1,
                            action_major: vec![1.0f32; n_oop],
                        },
                        oop_combos,
                        ip_combos,
                        root_oop_cfv: vec![0.0f32; n_oop],
                        root_ip_cfv: vec![0.0f32; n_ip],
                        pot_at_root: state.pot,
                        iterations: 1,
                        elapsed_ms: (fresh_flop_ms.saturating_add(fresh_turn_ms)) as f64,
                        exploitability_bb100: None,
                        cond_exploitability_bb100: None,
                        opp_reach_mass: 1.0,
                        is_fallback: false,
                        node_action_evs: None,
                        diag_oop_reach: Vec::new(),
                        diag_ip_reach: Vec::new(),
                    };
                    return Ok((state, Some(root)));
                }
                let st = solve_street_anchored_subgame_with_plan_and_deadline(
                    &state,
                    &belief,
                    &[],
                    hero_seat,
                    hero_hand,
                    &self.config,
                    None,
                    false,
                    hero_seat.is_some(),
                    river_parent_safe_slice,
                    precomputed_flop_plan.as_ref(),
                    precomputed_turn_plan.as_ref(),
                    fresh_flop_ms.saturating_add(fresh_turn_ms),
                    deadline,
                )?;
                self.street_tree_cache.insert(cache_key, st.clone());
                st
            }
        } else {
            let (precomputed_flop_plan, fresh_flop_ms) = self.get_or_compute_flop_game_plan(
                &state,
                &belief,
                &board_key,
                &prefix,
                hero_seat,
                is_probe,
            )?;
            let (precomputed_turn_plan, fresh_turn_ms) = self.get_or_compute_turn_game_plan(
                &state,
                &belief,
                &board_key,
                &prefix,
                hero_seat,
                is_probe,
            )?;
            solve_street_anchored_subgame_with_plan_and_deadline(
                &state,
                &belief,
                &[],
                hero_seat,
                hero_hand,
                &self.config,
                None,
                true,
                hero_seat.is_some(),
                river_parent_safe_slice,
                precomputed_flop_plan.as_ref(),
                precomputed_turn_plan.as_ref(),
                fresh_flop_ms.saturating_add(fresh_turn_ms),
                deadline,
            )?
        };
        let step0 = solved_tree
            .path_steps
            .first()
            .ok_or_else(|| "street-anchored root missing step 0".to_string())?;
        let root = step0.to_solved_root(
            solved_tree.street,
            state.pot,
            solved_tree.iterations,
            solved_tree.elapsed_ms,
            solved_tree.exploitability_bb100,
        );
        Ok((state, Some(root)))
    }

    /// Decide an action given an explicit `HunlState` and tracked `BeliefState` (used by local arena).
    pub fn decide_from_state(
        &mut self,
        state: &HunlState,
        belief: &BeliefState,
        hero_seat: Seat,
        hole_cards: (Card, Card),
        action_key: &str,
    ) -> Result<AgentDecision, String> {
        if state.street == HandStreet::Preflop {
            let preflop_prefix = action_key.split('/').next().unwrap_or("");
            let decision = preflop_strategy_with_blueprint(
                state,
                preflop_prefix,
                hole_cards.0,
                hole_cards.1,
                self.config.preflop_blueprint.as_deref(),
            );
            let (chosen, sampling_distribution) = self.sample_action(&decision.actions, state);
            return Ok(AgentDecision {
                action: chosen,
                distribution: decision.actions,
                sampling_distribution,
                action_evs: Vec::new(),
                street: HandStreet::Preflop,
                solver_iterations: 0,
                elapsed_ms: 0.0,
            });
        }

        let cache_key = BeliefCacheKey {
            board_cards: state.board.cards().iter().map(|c| c.index() as u8).collect(),
            action_prefix: action_key.to_string(),
        };
        let solved = if let Some(cached) = self.solved_cache.get(&cache_key) {
            cached.clone()
        } else {
            let s = solve_postflop_subgame_with_constraint(
                state,
                belief,
                Some(hero_seat),
                Some(hole_cards),
                &self.config,
                None,
                None,
            )?;
            self.solved_cache.insert(cache_key, s.clone());
            s
        };

        let dist = solved.action_probs_for_hand_on_board(Some(&state.board), hole_cards.0, hole_cards.1);
        let action_evs = if self.config.export_action_evs {
            solved.action_evs_for_hand(hole_cards.0, hole_cards.1)
        } else {
            Vec::new()
        };
        let (chosen, sampling_distribution) = self.sample_action_purified(&dist, state, 0.05);
        Ok(AgentDecision {
            action: chosen,
            distribution: dist,
            sampling_distribution,
            action_evs,
            street: state.street,
            solver_iterations: solved.iterations,
            elapsed_ms: solved.elapsed_ms,
        })
    }

    /// Replay a Slumbot action string from the start of the hand, updating both players'
    /// 1326-combo beliefs at every preflop and postflop action.
    pub fn replay_and_track_belief(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
        hero_seat: Seat,
        hero_hand: (Card, Card),
    ) -> Result<(HunlState, BeliefState), String> {
        self.replay_and_track_belief_opt(action_str, board_cards, Some((hero_seat, hero_hand)))
    }

    /// Replay a Slumbot action string with optional hero private hand guarantee.
    pub fn replay_and_track_belief_opt(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
        hero_opt: Option<(Seat, (Card, Card))>,
    ) -> Result<(HunlState, BeliefState), String> {
        let hero_seat = hero_opt.map(|(s, _)| s);
        let hero_hand = hero_opt.map(|(_, h)| h);
        self.last_query_used_fallback = false;
        let mut state = self.config.initial_hand_state();
        let mut belief = BeliefState::uniform();
        let parsed = parse_slumbot_action_string(action_str)?;
        let mut prefix = String::new();

        for (street_idx, street_actions) in parsed.iter().enumerate() {
            if street_idx > 0 {
                prefix.push('/');
            }
            let target_board_len = match street_idx {
                0 => 0,
                1 => 3,
                2 => 4,
                3 => 5,
                _ => return Err(format!("too many streets in {action_str:?}")),
            };
            if target_board_len > 0 && board_cards.len() >= target_board_len {
                state.set_board(board_cards[..target_board_len].to_vec())?;
                belief.remove_board_conflicts(&state.board);
            }

            for &act in street_actions {
                if state.street == HandStreet::Preflop {
                    belief.update_preflop_action_with_blueprint(
                        &state,
                        &prefix,
                        act,
                        self.config.preflop_blueprint.as_deref(),
                    );
                } else {
                    let key = BeliefCacheKey {
                        board_cards: state.board.cards().iter().map(|c| c.index() as u8).collect(),
                        action_prefix: prefix.clone(),
                    };
                    let solved = if let Some(cached) = self.solved_cache.get(&key) {
                        cached.clone()
                    } else {
                        let replay_iters = match state.street {
                            HandStreet::River => 160,
                            HandStreet::Turn => {
                                if state.raises_this_street >= 1 {
                                    64
                                } else {
                                    48
                                }
                            }
                            HandStreet::Flop => {
                                if self.config.flop_leaf_evaluator.is_some()
                                    && self.config.flop_depth_limit
                                        == pokedr_core::DepthLimit::AfterChance(pokedr_core::Street::Turn)
                                {
                                    16
                                } else {
                                    64
                                }
                            }
                            _ => 32,
                        };
                        let s = solve_postflop_subgame_with_constraint(
                            &state,
                            &belief,
                            hero_seat,
                            hero_hand,
                            &self.config,
                            Some(replay_iters),
                            None,
                        )?;
                        self.solved_cache.insert(key, s.clone());
                        s
                    };
                    let probs = solved.combo_probs_for_observed_action(act);
                    let temper_lambda = match act {
                        HunlAction::BetTo(_) => 0.015,
                        HunlAction::Check | HunlAction::Call => 0.12,
                        HunlAction::Fold => 0.03,
                    };
                    belief.update_with_combo_probs(state.to_act, &solved.combos, &probs, temper_lambda);
                }
                prefix.push_str(&act.to_slumbot_incr());
                state.apply_action(act)?;
            }
        }

        let final_cards = match state.street {
            HandStreet::Preflop => 0,
            HandStreet::Flop => board_cards.len().min(3),
            HandStreet::Turn => board_cards.len().min(4),
            HandStreet::River => board_cards.len().min(5),
        };
        if final_cards > 0 {
            state.set_board(board_cards[..final_cards].to_vec())?;
            belief.remove_board_conflicts(&state.board);
        }
        Ok((state, belief))
    }

    /// Return Hero's full 1326-combo strategy `(actions, action_major_probs[n_act * 1326])` at a
    /// public decision node, WITHOUT observing opponent hole cards. Used by Lisý & Bowling LBR
    /// for exact Bayesian range tracking and fold-probability queries.
    pub fn query_public_strategy_1326(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
    ) -> Result<(Vec<HunlAction>, Vec<f32>), String> {
        let (acts, probs, _) = self.query_public_strategy_1326_inner(action_str, board_cards, None)?;
        Ok((acts, probs))
    }

    /// Private-hand-blind public strategy query for a specific `hero_seat` (matches `act_slumbot`'s
    /// exact `SafeGadget`, `FlopSizingNet`, thick Villain grid, and street-tree cache key!).
    pub fn query_public_strategy_1326_for_seat(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
        hero_seat: Seat,
    ) -> Result<(Vec<HunlAction>, Vec<f32>), String> {
        let (acts, probs, _) = self.query_public_strategy_1326_for_seat_with_solved(
            action_str,
            board_cards,
            hero_seat,
        )?;
        Ok((acts, probs))
    }

    /// Like `query_public_strategy_1326_for_seat`, also returning the underlying postflop
    /// `SolvedSubgameRoot` so Rao-Blackwellized LBR can record Hero's exact executed policy into
    /// `executed_hero_policy` without a second lookup.
    pub(crate) fn query_public_strategy_1326_for_seat_with_solved(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
        hero_seat: Seat,
    ) -> Result<(Vec<HunlAction>, Vec<f32>, Option<SolvedSubgameRoot>), String> {
        let deck = Card::deck();
        self.query_public_strategy_1326_inner(
            action_str,
            board_cards,
            Some((hero_seat, (deck[0], deck[1]))),
        )
    }

    fn query_public_strategy_1326_inner(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
        hero_opt: Option<(Seat, (Card, Card))>,
    ) -> Result<(Vec<HunlAction>, Vec<f32>, Option<SolvedSubgameRoot>), String> {
        let deadline = hero_opt.map(|_| self.decision_deadline_from(std::time::Instant::now()));
        let (state, solved_opt) = self.solve_position_anchored_with_deadline_and_mode(
            action_str,
            board_cards,
            hero_opt,
            false,
            deadline,
            true,
        )?;
        if state.outcome != HandOutcome::Ongoing {
            return Err("query_public_strategy_1326 called on terminal state".to_string());
        }
        let all_combos = all_1326_combos();
        if state.street == HandStreet::Preflop {
            let preflop_prefix = action_str.split('/').next().unwrap_or("");
            let hero_seat = hero_opt.map(|(s, _)| s);
            let icm_live_opt = if let Some(icm_sol) = self.get_or_solve_icm_preflop(true)? {
                let parsed_pf = parse_slumbot_action_string(preflop_prefix)?
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                let (_, _, live) =
                    icm_sol.replay_hu_preflop(&self.config.initial_hand_state(), &parsed_pf);
                live.filter(|(actor, acts)| *actor == state.to_act && !acts.is_empty())
            } else {
                None
            };
            let live_node_opt = if icm_live_opt.is_none() {
                if let Some(ref pvn) = self.config.preflop_vnet {
                    if self.probe_preflop_offtree_cache.len() > 512 {
                        self.probe_preflop_offtree_cache.clear();
                    }
                    let trace = replay_preflop_with_realtime_solver_for_root_with_live_cache(
                        self.config.initial_hand_state(),
                        preflop_prefix,
                        self.config.preflop_blueprint.as_deref(),
                        pvn.as_ref(),
                        Some(&self.preflop_offtree_cache),
                        &mut self.probe_preflop_offtree_cache,
                        hero_seat,
                    )?;
                    trace.live_node.filter(|(actor, acts, _)| *actor == state.to_act && !acts.is_empty())
                } else {
                    None
                }
            } else {
                None
            };

            let mut actions: Vec<HunlAction> = Vec::new();
            let mut class_decs: Vec<Vec<(HunlAction, f32)>> = Vec::with_capacity(NUM_CLASSES_169);
            let mut seen_class = [false; NUM_CLASSES_169];
            let mut rep_cards = [(Card::deck()[0], Card::deck()[1]); NUM_CLASSES_169];
            for &(c1, c2) in &all_combos {
                let ci = class169_from_cards(c1, c2);
                if !seen_class[ci] {
                    seen_class[ci] = true;
                    rep_cards[ci] = (c1, c2);
                }
            }
            for (ci, &(c1, c2)) in rep_cards.iter().enumerate() {
                let raw_dec = if let Some((_, ref act_probs)) = icm_live_opt {
                    let dist: Vec<(HunlAction, f32)> = act_probs
                        .iter()
                        .map(|(a, p)| (state.clamp_action(*a), p[ci]))
                        .collect();
                    PreflopDecision::normalize(dist)
                } else if let Some((_, ref live_acts, ref strat)) = live_node_opt {
                    let mut dist = Vec::with_capacity(live_acts.len());
                    for (a_idx, &act) in live_acts.iter().enumerate() {
                        dist.push((
                            state.clamp_action(act),
                            strat[a_idx * NUM_CLASSES_169 + ci],
                        ));
                    }
                    PreflopDecision::normalize(dist)
                } else {
                    preflop_strategy_with_blueprint(
                        &state,
                        preflop_prefix,
                        c1,
                        c2,
                        self.config.preflop_blueprint.as_deref(),
                    )
                };
                // Apply the EXACT same `purify_distribution_for_state(..., 0.05)` as `act_slumbot`!
                let purified = purify_distribution_for_state(&raw_dec.actions, &state, 0.05);
                for &(a, _) in &purified {
                    if !actions.contains(&a) {
                        actions.push(a);
                    }
                }
                class_decs.push(purified);
            }
            let n_act = actions.len().max(1);
            let mut probs = vec![0.0f32; n_act * NUM_PRIVATE_COMBOS];
            for (idx, &(c1, c2)) in all_combos.iter().enumerate() {
                let ci = class169_from_cards(c1, c2);
                for &(a, p) in &class_decs[ci] {
                    if let Some(a_idx) = actions.iter().position(|&x| x == a) {
                        probs[a_idx * NUM_PRIVATE_COMBOS + idx] += p;
                    }
                }
            }
            return Ok((actions, probs, None));
        }

        let solved = solved_opt
            .ok_or_else(|| "postflop query_public_strategy_1326 produced no solved root".to_string())?;
        let (actions, probs) = purified_policy_matrix_1326(&solved, &state, 0.05);
        Ok((actions, probs, Some(solved)))
    }

    fn sample_action(
        &mut self,
        dist: &[(HunlAction, f32)],
        state: &HunlState,
    ) -> (HunlAction, Vec<(HunlAction, f32)>) {
        self.sample_action_purified(dist, state, 0.0)
    }

    /// Pluribus/ReBeL thresholded sampling: zero out unconverged CFR noise tails below
    /// `min_prob` (e.g. 0.05 postflop) and renormalize, preserving genuine mixed strategies
    /// while eliminating rare low-probability regret-noise blunders.
    /// Returns BOTH the sampled action AND the exact normalized clamped distribution used.
    fn sample_action_purified(
        &mut self,
        dist: &[(HunlAction, f32)],
        state: &HunlState,
        min_prob: f32,
    ) -> (HunlAction, Vec<(HunlAction, f32)>) {
        let samp = purify_distribution_for_state(dist, state, min_prob);
        let r = self.rng.next_f32();
        let mut acc = 0.0f32;
        for &(act, p) in &samp {
            acc += p;
            if r <= acc {
                return (act, samp);
            }
        }
        let last = samp.last().map(|x| x.0).unwrap_or_else(|| state.clamp_action(HunlAction::Check));
        (last, samp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::combo_index_1326;
    use std::str::FromStr;

    #[test]
    fn agent_handles_preflop_and_postflop_offtree_slumbot_spots() {
        let mut fast_cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        fast_cfg.flop_budget_ms = 60_000;
        fast_cfg.turn_budget_ms = 60_000;
        fast_cfg.river_budget_ms = 60_000;
        fast_cfg.decision_budget_ms = 180_000;
        let mut agent = HunlAgent::with_config(fast_cfg, 42);
        let hand = (
            Card::from_str("As").unwrap(),
            Card::from_str("Ks").unwrap(),
        );
        // Preflop: SB first to act
        let pre = agent.act_slumbot(1, hand, &[], "", Some("h1")).unwrap();
        assert_eq!(pre.street, HandStreet::Preflop);
        assert!(matches!(pre.action, HunlAction::BetTo(_)));

        // River: off-tree opponent bet b537 facing SB (IP)
        let board = vec![
            Card::from_str("Ah").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("9s").unwrap(),
            Card::from_str("3h").unwrap(),
        ];
        let riv = agent
            .act_slumbot(1, hand, &board, "b250c/kk/kk/b537", Some("h2"))
            .unwrap();
        assert_eq!(riv.street, HandStreet::River);
        assert!(riv.solver_iterations > 0);
        // AK on A-high dry board facing ~pot bet should never fold
        let p_fold = riv
            .distribution
            .iter()
            .find(|(a, _)| *a == HunlAction::Fold)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            p_fold < 0.05,
            "AK top pair top kicker folded too often on river: {:?}",
            riv.distribution
        );

        // Regression test: weak bluff-catcher facing triple-barrel pot-sized bets on double-paired board must fold!
        let c7_6s = (
            Card::from_str("7h").unwrap(),
            Card::from_str("6s").unwrap(),
        );
        let board3 = vec![
            Card::from_str("8d").unwrap(),
            Card::from_str("4d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("4s").unwrap(),
            Card::from_str("2s").unwrap(),
        ];
        let riv3 = agent
            .act_slumbot(1, c7_6s, &board3, "b250c/b250c/b1000c/b3000", Some("h3"))
            .unwrap();
        let p_fold_air = riv3
            .distribution
            .iter()
            .find(|(a, _)| *a == HunlAction::Fold)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            p_fold_air > 0.90,
            "7-high facing triple-barrel pot river bet should fold cleanly: {:?}",
            riv3.distribution
        );

        // Regression test: A-high facing 19,000 turn check-raise all-in must fold!
        let as_jh = (
            Card::from_str("As").unwrap(),
            Card::from_str("Jh").unwrap(),
        );
        let board_h1 = vec![
            Card::from_str("6h").unwrap(),
            Card::from_str("4s").unwrap(),
            Card::from_str("2s").unwrap(),
            Card::from_str("4c").unwrap(),
        ];
        let turn_h1 = agent
            .act_slumbot(1, as_jh, &board_h1, "b250c/kb250b750c/kb3000b19000", Some("h1_reg"))
            .unwrap();
        let p_fold_h1 = turn_h1
            .distribution
            .iter()
            .find(|(a, _)| *a == HunlAction::Fold)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            p_fold_h1 > 0.90,
            "A-high facing 19k turn check-raise shove must fold: {:?}",
            turn_h1.distribution
        );

        // Regression test: bottom pair 9h3h facing 7x river check-raise on paired A-high board must fold!
        let n9_3h = (
            Card::from_str("9h").unwrap(),
            Card::from_str("3h").unwrap(),
        );
        let board_h6 = vec![
            Card::from_str("Td").unwrap(),
            Card::from_str("8d").unwrap(),
            Card::from_str("3c").unwrap(),
            Card::from_str("Th").unwrap(),
            Card::from_str("As").unwrap(),
        ];
        let riv_h6 = agent
            .act_slumbot(1, n9_3h, &board_h6, "b250c/kb250c/kk/kb350b2500", Some("h6_reg"))
            .unwrap();
        let p_call_h6 = riv_h6
            .distribution
            .iter()
            .find(|(a, _)| *a == HunlAction::Call)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            p_call_h6 < 0.05,
            "Bottom pair facing 7x river check-raise must never call (fold or rare blocker 3-bet bluff only): {:?}",
            riv_h6.distribution
        );

        // Regression test (Bug #4): With max_raises_per_street=2, KhKc facing b2400 turn donk
        // after flop C/R calls (respecting 3-bet shove threat) rather than thin-raising b6000;
        // and with AfterChance(Turn) flop solving (Match / flop_vnet), folds >95% to b18800 3-bet shove.
        let kh_kc = (
            Card::from_str("Kh").unwrap(),
            Card::from_str("Kc").unwrap(),
        );
        let board_kk = vec![
            Card::from_str("Qh").unwrap(),
            Card::from_str("6c").unwrap(),
            Card::from_str("5h").unwrap(),
            Card::from_str("8s").unwrap(),
        ];
        let turn_kk_call = agent
            .act_slumbot(
                1,
                kh_kc,
                &board_kk,
                "b225c/kb225b975c/b2400",
                Some("kk_donk_reg"),
            )
            .unwrap();
        let p_raise_kk = turn_kk_call
            .distribution
            .iter()
            .filter(|(a, _)| matches!(a, HunlAction::BetTo(_)))
            .map(|(_, p)| *p)
            .sum::<f32>();
        assert!(
            p_raise_kk < 0.10,
            "Overpair KK facing turn donk after flop C/R should rarely raise into 3-bet shove: {:?}",
            turn_kk_call.distribution
        );

        let mut match_cfg = SubgameConfig::for_mode(AgentMode::Match);
        match_cfg.flop_budget_ms = 60_000;
        match_cfg.turn_budget_ms = 60_000;
        match_cfg.river_budget_ms = 60_000;
        match_cfg.decision_budget_ms = 180_000;
        let mut match_agent = HunlAgent::with_config(match_cfg, 42);
        let turn_kk_3b = match_agent
            .act_slumbot(
                1,
                kh_kc,
                &board_kk,
                "b225c/kb225b975c/b2400b6000b18800",
                Some("kk_3b_reg"),
            )
            .unwrap();
        let p_fold_kk = turn_kk_3b
            .distribution
            .iter()
            .find(|(a, _)| *a == HunlAction::Fold)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            p_fold_kk > 0.60,
            "Overpair KK facing 200BB turn 3-bet shove with AfterChance(Turn) flop beliefs must mostly fold: {:?}",
            turn_kk_3b.distribution
        );

        // Regression test (Bug #9): Street-start anchored River solving prevents unsafe mid-street
        // bluff-catcher calling-station collapse (facing 100% pot River bet, range folds >= 35%
        // and no-diamond 2nd-pair Js3s on KdJh7d8d6h folds > 90%!).
        let js_3s = (Card::from_str("Js").unwrap(), Card::from_str("3s").unwrap());
        let board_js3s = vec![
            Card::from_str("Kd").unwrap(),
            Card::from_str("Jh").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("8d").unwrap(),
            Card::from_str("6h").unwrap(),
        ];
        let (_st_js, solved_js_opt) = agent
            .solve_position_anchored(
                "b225c/kb225c/b750c/b2400",
                &board_js3s,
                Some((Seat::Sb, js_3s)),
                false,
            )
            .unwrap();
        let solved_js = solved_js_opt.unwrap();
        let n_c = solved_js.combos.len();
        let f_idx = solved_js
            .actions
            .iter()
            .position(|&a| a == HunlAction::Fold)
            .unwrap();
        let (mut f_w, mut tot_w) = (0.0f32, 0.0f32);
        for (pos, cw) in solved_js.combos.iter().enumerate() {
            tot_w += cw.weight;
            f_w += cw.weight * solved_js.strategy.action_major[f_idx * n_c + pos];
        }
        let range_fold = f_w / tot_w.max(1e-9);
        assert!(
            range_fold >= 0.35,
            "Bug #9 regression: River facing 100% pot bet must defend near MDF (fold >= 35%), got {:.1}%",
            range_fold * 100.0
        );
        let js_dist = solved_js.action_probs_for_hand(js_3s.0, js_3s.1);
        let p_fold_js = js_dist
            .iter()
            .find(|(a, _)| *a == HunlAction::Fold)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            p_fold_js > 0.65,
            "Bug #9 regression: Js3s (no diamond) facing pot River bet on KdJh7d8d6h must mostly fold: {js_dist:?}"
        );
    }

    #[test]
    fn safe_per_card_resolving_runs_cleanly_and_preserves_sound_river_defense() {
        use crate::value_net::{EquitySetValueNetModel, ValueNetLeafEvaluator};
        use std::sync::Arc;

        let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        cfg.enable_safe_resolving = true;
        cfg.river_root_safe_evaluator = Some(Arc::new(ValueNetLeafEvaluator::new_v2(
            EquitySetValueNetModel::neutral_test_model(5),
        )));
        let mut safe_agent = HunlAgent::with_config(cfg, 42);
        let hand = (Card::from_str("As").unwrap(), Card::from_str("Ks").unwrap());
        let board = vec![
            Card::from_str("Ah").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("9s").unwrap(),
            Card::from_str("3h").unwrap(),
        ];
        let dec = safe_agent
            .act_slumbot(1, hand, &board, "b250c/kk/kk/b537", Some("safe_h1"))
            .unwrap();
        let p_fold = dec
            .distribution
            .iter()
            .find(|(a, _)| *a == HunlAction::Fold)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            p_fold < 0.05,
            "AK top pair top kicker under safe re-solving must never fold: {:?}",
            dec.distribution
        );
    }

    #[test]
    fn executed_hero_policy_ledger_eliminates_replay_drift() {
        // Astra Round-2 Test F2: Hero executes a Flop action -> ledger records exact purified probs
        // -> subsequent off-tree Villain action on the same hand reuses the exact ledger entry!
        let mut agent = HunlAgent::new(AgentMode::FastEval, 77);
        let hand = (Card::from_str("As").unwrap(), Card::from_str("Ks").unwrap());
        let board = vec![
            Card::from_str("Qs").unwrap(),
            Card::from_str("8s").unwrap(),
            Card::from_str("3d").unwrap(),
        ];
        let d1 = agent.act_slumbot(0, hand, &board, "b250c/", Some("ledger_h1")).unwrap();
        let bkey: Vec<u8> = board.iter().map(|c| c.index() as u8).collect();
        let entry = agent
            .executed_hero_policy
            .get(&(bkey.clone(), "b250c/".to_string(), d1.action))
            .cloned();
        assert!(
            entry.is_some(),
            "executed_hero_policy ledger must record Hero's exact executed Flop action"
        );
        // Simulate villain taking an odd off-tree bet/raise after Hero's action on same hand
        let next_str = match d1.action {
            HunlAction::Check => "b250c/kb537".to_string(),
            HunlAction::BetTo(b) => format!("b250c/b{b}b{}", (b * 3).min(20000)),
            _ => "b250c/kb537".to_string(),
        };
        let _d2 = agent.act_slumbot(0, hand, &board, &next_str, Some("ledger_h1")).unwrap();
        // Original ledger entry must remain untouched and exact
        let entry_after = agent
            .executed_hero_policy
            .get(&(bkey.clone(), "b250c/".to_string(), d1.action))
            .unwrap()
            .clone();
        assert_eq!(entry.as_ref().unwrap().1, entry_after.1);

        // Verify exact Bayesian posterior ratio on Hero's ledger-updated range:
        // r'_i / r'_j == (r_i * p_i) / (r_j * p_j) with zero tempering!
        let mut prior = BeliefState::uniform();
        let mut st = HunlState::new_slumbot_hand();
        for &act in &[HunlAction::BetTo(250), HunlAction::Call] {
            prior.update_preflop_action_with_blueprint_for_role(&st, "", act, None, st.to_act == Seat::Bb);
            st.apply_action(act).unwrap();
        }
        let b = pokedr_core::Board::new(board.clone()).unwrap();
        prior.remove_board_conflicts(&b);
        let mut post = prior.clone();
        post.update_with_combo_probs_on_board(Seat::Bb, Some(&b), &entry_after.0, &entry_after.1, 0.0);
        let mut pairs = Vec::new();
        for (k, cw) in entry_after.0.iter().enumerate() {
            let idx = combo_index_1326(cw.first, cw.second).unwrap();
            let r_prior = prior.weights(Seat::Bb)[idx];
            let p_act = entry_after.1[k];
            if r_prior > 1e-6 && p_act > 0.1 {
                pairs.push((r_prior, p_act, post.weights(Seat::Bb)[idx]));
                if pairs.len() >= 2 {
                    break;
                }
            }
        }
        assert!(pairs.len() == 2, "expected at least 2 active Hero combos for exact posterior ratio check");
        let lhs = pairs[0].2 / pairs[1].2;
        let rhs = (pairs[0].0 * pairs[0].1) / (pairs[1].0 * pairs[1].1);
        assert!(
            (lhs - rhs).abs() / rhs.max(1e-6) < 1e-4,
            "Hero exact posterior ratio drifted: lhs={lhs} rhs={rhs}"
        );
    }

    #[test]
    fn lbr_public_probe_does_not_contaminate_live_hero_cache() {
        // Astra Round-3 B4 regression test: calling `query_public_strategy_1326` (solve_purpose=0)
        // must NEVER share or contaminate a live Hero `StreetTreeCacheKey` (solve_purpose=1/2).
        let mut agent = HunlAgent::new(AgentMode::FastEval, 99);
        let hand = (Card::from_str("As").unwrap(), Card::from_str("Ks").unwrap());
        let board = vec![
            Card::from_str("Ah").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("9s").unwrap(),
            Card::from_str("3h").unwrap(),
        ];
        let _pub_strat = agent
            .query_public_strategy_1326("b250c/kk/kk/b537", &board)
            .unwrap();
        assert!(
            agent.street_tree_cache.keys().all(|k| k.solve_purpose == 0),
            "public probe must only write solve_purpose=0 cache entries"
        );
        let pub_keys = agent.street_tree_cache.len();
        let _dec = agent
            .act_slumbot(1, hand, &board, "b250c/kk/kk/b537", Some("iso_h1"))
            .unwrap();
        assert!(
            agent.street_tree_cache.keys().any(|k| k.solve_purpose == 1),
            "live SB Hero decision must populate isolated solve_purpose=1 cache entry"
        );
        // Re-running public probe on the same hand/node must NOT overwrite Hero's entry or miss purpose=0
        let _pub_strat2 = agent
            .query_public_strategy_1326("b250c/kk/kk/b537", &board)
            .unwrap();
        assert!(
            agent.street_tree_cache.keys().filter(|k| k.solve_purpose == 0).count() == pub_keys,
            "public probe must reuse solve_purpose=0 without colliding with Hero cache"
        );
        assert!(
            agent.street_tree_cache.keys().any(|k| k.solve_purpose == 1),
            "live Hero cache entry must remain isolated after public probe"
        );
    }

    #[test]
    fn seat_aware_probe_isolates_live_caches_and_matches_executed_policy_all_1326_combos() {
        // Gate R2-G6 / Astra P1-4:
        // 1. Calling `query_public_strategy_1326_for_seat` must ONLY populate probe namespaces
        //    (`solve_purpose = 3/4`) and must NOT mutate live Hero caches (`1/2`, game plans,
        //    or `executed_hero_policy`).
        // 2. For EVERY legal non-board combo `0..1326` (both in-range and pruned/missing!),
        //    `purified_policy_matrix_1326` must match `purify_distribution_for_state(
        //    solved.action_probs_for_hand_on_board(...), state, 0.05)` to < 1e-6!
        let mut agent = HunlAgent::new(AgentMode::FastEval, 777);
        agent.config.max_range_combos_river = Some(40); // Force routine missing-combo fallback!
        let hand = (Card::from_str("As").unwrap(), Card::from_str("Ks").unwrap());
        let board = vec![
            Card::from_str("Ah").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("9s").unwrap(),
            Card::from_str("3h").unwrap(),
        ];
        // Live SB Hero action populates `solve_purpose = 1` + `executed_hero_policy` + `last_postflop_root`
        let _dec = agent
            .act_slumbot(1, hand, &board, "b250c/kk/kk/k", Some("iso_seat_h1"))
            .unwrap();
        let live_keys_before: std::collections::HashSet<StreetTreeCacheKey> = agent
            .street_tree_cache
            .keys()
            .filter(|k| k.solve_purpose == 1 || k.solve_purpose == 2)
            .cloned()
            .collect();
        let live_fp_before = agent.cached_flop_game_plan_count();
        let live_tp_before = agent.cached_turn_game_plan_count();
        let live_exec_before = agent.executed_hero_policy.len();
        assert!(!live_keys_before.is_empty());

        // Seat-aware hypothetical probe on an off-path action must use `solve_purpose = 3/4` ONLY!
        let (p_acts, p_mat, solved_opt) = agent
            .query_public_strategy_1326_for_seat_with_solved("b250c/kk/kk/b350", &board, Seat::Sb)
            .unwrap();
        let live_keys_after: std::collections::HashSet<StreetTreeCacheKey> = agent
            .street_tree_cache
            .keys()
            .filter(|k| k.solve_purpose == 1 || k.solve_purpose == 2)
            .cloned()
            .collect();
        assert_eq!(live_keys_before, live_keys_after, "seat-aware probe mutated live street_tree_cache!");
        assert_eq!(live_fp_before, agent.cached_flop_game_plan_count(), "probe mutated live flop_game_plan_cache!");
        assert_eq!(live_tp_before, agent.cached_turn_game_plan_count(), "probe mutated live turn_game_plan_cache!");
        assert_eq!(live_exec_before, agent.executed_hero_policy.len(), "probe mutated executed_hero_policy!");
        assert!(
            agent.street_tree_cache.keys().any(|k| k.solve_purpose == 3),
            "seat-aware SB probe must use isolated solve_purpose=3"
        );

        // Bit-exact policy parity across ALL 1,326 combos (including pruned/missing combos!)
        let solved = solved_opt.unwrap();
        let mut st = agent.config.initial_hand_state();
        for a in [HunlAction::BetTo(250), HunlAction::Call] {
            st.apply_action(a).unwrap();
        }
        st.set_board(board[..3].to_vec()).unwrap();
        st.apply_action(HunlAction::Check).unwrap();
        st.apply_action(HunlAction::Check).unwrap();
        st.set_board(board[..4].to_vec()).unwrap();
        st.apply_action(HunlAction::Check).unwrap();
        st.apply_action(HunlAction::Check).unwrap();
        st.set_board(board.clone()).unwrap();
        st.apply_action(HunlAction::BetTo(350)).unwrap();

        let all = all_1326_combos();
        let mut checked = 0usize;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if st.board.contains(c1) || st.board.contains(c2) {
                continue;
            }
            let raw = solved.action_probs_for_hand_on_board(Some(&st.board), c1, c2);
            let expected = purify_distribution_for_state(&raw, &st, 0.05);
            for (ai, &a) in p_acts.iter().enumerate() {
                let got_p = p_mat[ai * NUM_PRIVATE_COMBOS + idx];
                let exp_p = expected
                    .iter()
                    .find(|&&(ea, _)| ea == a)
                    .map(|&(_, ep)| ep)
                    .unwrap_or(0.0);
                assert!(
                    (got_p - exp_p).abs() < 1e-6,
                    "combo {idx} ({c1}{c2}) action {a:?} mismatch: got={got_p} exp={exp_p}"
                );
            }
            checked += 1;
        }
        assert_eq!(checked, 1081, "must verify all C(47,2)=1081 legal non-board combos");

        // Astra Round-3 Finding 6b: Cold-cache Flop low-reach probe must use the EXACT same
        // FlopGamePlan as live execution (`is_probe=true` cache entry) while keeping live
        // `is_probe=false` cache completely untouched!
        let mut cfg_fp = SubgameConfig::for_mode(AgentMode::FastEval);
        cfg_fp.flop_depth_limit = pokedr_core::DepthLimit::BeforeChance(pokedr_core::Street::Flop);
        cfg_fp.flop_leaf_evaluator = Some(std::sync::Arc::new(
            crate::value_net::ValueNetLeafEvaluator::new_v2(
                crate::value_net::EquitySetValueNetModel::neutral_test_model(3),
            ),
        ));
        cfg_fp.enable_flop_game_plan = true;
        cfg_fp.max_range_combos_flop = Some(32);
        cfg_fp.flop_iterations = 8;
        cfg_fp.flop_budget_ms = 60_000;
        cfg_fp.decision_budget_ms = 60_000;
        cfg_fp.flop_game_plan_config = crate::game_plan::GamePlanConfig {
            scout_target_combos: 20,
            scout_iterations: 6,
            kappa_leaf: 0.0012,
            max_raises: 2,
        };
        let flop3 = vec![
            Card::from_str("Qs").unwrap(),
            Card::from_str("8d").unwrap(),
            Card::from_str("3c").unwrap(),
        ];
        let mut ag_probe = HunlAgent::with_config(cfg_fp.clone(), 42);
        let mut ag_live = HunlAgent::with_config(cfg_fp, 42);
        // Cold-cache off-tree huge shove (`b9000` -> forces low-reach mid-street fallback!)
        let (acts_p, mat_p) = ag_probe
            .query_public_strategy_1326_for_seat("b250c/b9000", &flop3, Seat::Sb)
            .unwrap();
        assert_eq!(
            ag_probe.cached_flop_game_plan_count(),
            0,
            "cold-cache Flop probe must NEVER insert into live flop_game_plan_cache!"
        );
        assert!(
            ag_probe.flop_game_plan_cache.keys().any(|k| k.is_probe),
            "cold-cache Flop probe must populate isolated probe game-plan entry for fallback parity!"
        );
        let hand_sb = (Card::from_str("As").unwrap(), Card::from_str("Ah").unwrap());
        let dec_l = ag_live
            .act_slumbot(1, hand_sb, &flop3, "b250c/b9000", Some("cold_fp_h1"))
            .unwrap();
        let (acts_l, mat_l) = ag_live.last_executed_public_strategy_1326().unwrap();
        let _ = dec_l;
        assert!(
            ag_probe.last_query_used_fallback() && ag_live.last_query_used_fallback(),
            "cold-cache Flop low-reach test must genuinely exercise mid-street fallback (probe={}, live={})",
            ag_probe.last_query_used_fallback(),
            ag_live.last_query_used_fallback()
        );
        assert_eq!(acts_p, acts_l, "cold-cache Flop low-reach probe actions must match live execution!");
        let max_diff = mat_p
            .iter()
            .zip(mat_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "cold-cache Flop low-reach probe policy must match live execution bit-for-bit, got max_diff={max_diff:.2e}"
        );
    }

    #[test]
    fn cross_street_turn_probe_reuses_live_flop_tree_without_mutating_live_caches() {
        // Astra Round-4 P1-6 regression:
        // Live BB checks Flop (`flop_iterations = 48`), SB checks back (`b220c/kk/`), live BB
        // checks Turn (`b220c/kk/` -> `k`), then LBR probes BB's hypothetical Turn response to
        // `b220c/kk/kb270` (`solve_purpose = 4`). The probe MUST inherit live BB's 48-iteration
        // Flop tree (NOT re-solve Flop with `replay_iters = 24`!), leave live caches (`1/2`,
        // game plans, `executed_hero_policy`) untouched, and match live BB execution bit-for-bit!
        let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        cfg.starting_stack = 5_000;
        cfg.bb_starting_stack = Some(3_000);
        cfg.bb_ante = 100;
        cfg.flop_depth_limit = pokedr_core::DepthLimit::BeforeChance(pokedr_core::Street::Flop);
        cfg.flop_leaf_evaluator = Some(std::sync::Arc::new(
            crate::value_net::ValueNetLeafEvaluator::new_v2(
                crate::value_net::EquitySetValueNetModel::neutral_test_model(3),
            ),
        ));
        cfg.turn_depth_limit = pokedr_core::DepthLimit::None;
        cfg.turn_leaf_evaluator = None;
        cfg.flop_iterations = 48; // Strictly distinct from hardcoded `replay_iters = 24`!
        cfg.turn_iterations = 24;
        cfg.max_range_combos_flop = Some(40);
        cfg.max_range_combos_turn = Some(40);
        cfg.flop_budget_ms = 300_000;
        cfg.turn_budget_ms = 300_000;
        cfg.decision_budget_ms = 600_000;

        let board4 = vec![
            Card::from_str("As").unwrap(),
            Card::from_str("Kd").unwrap(),
            Card::from_str("7c").unwrap(),
            Card::from_str("2h").unwrap(),
        ];
        let bkey_flop: Vec<u8> = board4[..3].iter().map(|c| c.index() as u8).collect();
        let hand = (Card::from_str("Qs").unwrap(), Card::from_str("Qh").unwrap());

        // --- Case 1: BB Defender (`b220c/` -> `k`, `b220c/kk/` -> `k`, probe `b220c/kk/kb270`) ---
        let mut ag_bb = HunlAgent::with_config(cfg.clone(), 42);
        let d_flop_bb = ag_bb
            .act_slumbot(0, hand, &board4[..3], "b220c/", Some("xstreet_bb"))
            .unwrap();
        // Record exact live Flop Check in ledger (even if sampled action wasn't Check, force-verify Case B!)
        let flop_live_root_key = StreetTreeCacheKey {
            board_cards: bkey_flop.clone(),
            street_start_prefix: "b220c/".to_string(),
            street_actions_str: String::new(),
            solve_purpose: 2,
        };
        assert_eq!(ag_bb.street_tree_cache[&flop_live_root_key].iterations, 48);
        if d_flop_bb.action != HunlAction::Check {
            let solved_f = ag_bb.last_postflop_root.as_ref().unwrap().1.clone();
            ag_bb.record_executed_hero_policy(&board4[..3], "b220c/", HunlAction::Check, &solved_f);
        }
        // Snapshot live caches BEFORE probe (note: BB has NOT even acted on Turn yet, exercising Case B read-only!)
        let live_keys_before: std::collections::HashSet<StreetTreeCacheKey> = ag_bb
            .street_tree_cache
            .keys()
            .filter(|k| k.solve_purpose == 1 || k.solve_purpose == 2)
            .cloned()
            .collect();
        let exec_before = ag_bb.executed_hero_policy.len();

        let (p_acts, p_mat) = ag_bb
            .query_public_strategy_1326_for_seat("b220c/kk/kb270", &board4, Seat::Bb)
            .unwrap();
        let live_keys_after: std::collections::HashSet<StreetTreeCacheKey> = ag_bb
            .street_tree_cache
            .keys()
            .filter(|k| k.solve_purpose == 1 || k.solve_purpose == 2)
            .cloned()
            .collect();
        assert_eq!(live_keys_before, live_keys_after, "cross-street BB probe mutated live cache!");
        assert_eq!(exec_before, ag_bb.executed_hero_policy.len(), "probe mutated executed_hero_policy!");
        let flop_probe_kk_key = StreetTreeCacheKey {
            board_cards: bkey_flop.clone(),
            street_start_prefix: "b220c/".to_string(),
            street_actions_str: "kk".to_string(),
            solve_purpose: 4,
        };
        assert_eq!(
            ag_bb.street_tree_cache[&flop_probe_kk_key].iterations, 48,
            "cross-street BB probe must inherit live 48-iter Flop tree (NOT 24-iter replay!)"
        );

        // Now execute live BB on `b220c/kk/kb270` -> MUST match probe policy bit-for-bit!
        let _d_turn_bb = ag_bb
            .act_slumbot(0, hand, &board4, "b220c/kk/kb270", Some("xstreet_bb"))
            .unwrap();
        let (l_acts, l_mat) = ag_bb.last_executed_public_strategy_1326().unwrap();
        assert_eq!(p_acts, l_acts, "cross-street Turn probe vs live BB actions diverged!");
        let max_diff_bb = p_mat
            .iter()
            .zip(l_mat.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_bb < 1e-5,
            "cross-street Turn probe vs live BB policy diverged: max_diff={max_diff_bb:.2e}"
        );

        // --- Case 2: SB Defender (`b220c/k` -> `k`, probe `b220c/kk/b270` via Case A read-only!) ---
        let mut ag_sb = HunlAgent::with_config(cfg, 43);
        let d_flop_sb = ag_sb
            .act_slumbot(1, hand, &board4[..3], "b220c/k", Some("xstreet_sb"))
            .unwrap();
        if d_flop_sb.action != HunlAction::Check {
            let solved_f = ag_sb.last_postflop_root.as_ref().unwrap().1.clone();
            ag_sb.record_executed_hero_policy(&board4[..3], "b220c/k", HunlAction::Check, &solved_f);
        }
        let sb_live_before: std::collections::HashSet<StreetTreeCacheKey> = ag_sb
            .street_tree_cache
            .keys()
            .filter(|k| k.solve_purpose == 1 || k.solve_purpose == 2)
            .cloned()
            .collect();
        let (sp_acts, sp_mat) = ag_sb
            .query_public_strategy_1326_for_seat("b220c/kk/b270", &board4, Seat::Sb)
            .unwrap();
        let sb_live_after: std::collections::HashSet<StreetTreeCacheKey> = ag_sb
            .street_tree_cache
            .keys()
            .filter(|k| k.solve_purpose == 1 || k.solve_purpose == 2)
            .cloned()
            .collect();
        assert_eq!(sb_live_before, sb_live_after, "cross-street SB probe mutated live cache!");
        let flop_probe_sb_key = StreetTreeCacheKey {
            board_cards: bkey_flop,
            street_start_prefix: "b220c/".to_string(),
            street_actions_str: "kk".to_string(),
            solve_purpose: 3,
        };
        assert_eq!(
            ag_sb.street_tree_cache[&flop_probe_sb_key].iterations, 48,
            "cross-street SB probe must inherit live 48-iter Flop tree via Case A read-only!"
        );
        let _d_turn_sb = ag_sb
            .act_slumbot(1, hand, &board4, "b220c/kk/b270", Some("xstreet_sb"))
            .unwrap();
        let (sl_acts, sl_mat) = ag_sb.last_executed_public_strategy_1326().unwrap();
        assert_eq!(sp_acts, sl_acts, "cross-street Turn probe vs live SB actions diverged!");
        let max_diff_sb = sp_mat
            .iter()
            .zip(sl_mat.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_sb < 1e-5,
            "cross-street Turn probe vs live SB policy diverged: max_diff={max_diff_sb:.2e}"
        );

        // --- Case 3 (Astra R5 P1-5): Stale cold probe (`24`-iter Flop) MUST be superseded by
        //     newer authoritative live Flop (`48`-iter) when probing `b220c/kk/kb300`! ---
        let mut ag_stale = HunlAgent::with_config(ag_bb.config.clone(), 44);
        // Step 1: Cold probe caches 24-iter Flop replay in `purpose=4`.
        let _ = ag_stale
            .query_public_strategy_1326_for_seat("b220c/kk/kb270", &board4, Seat::Bb)
            .unwrap();
        let bkey_flop_s: Vec<u8> = board4[..3].iter().map(|c| c.index() as u8).collect();
        let stale_kk_key = StreetTreeCacheKey {
            board_cards: bkey_flop_s.clone(),
            street_start_prefix: "b220c/".to_string(),
            street_actions_str: "kk".to_string(),
            solve_purpose: 4,
        };
        assert_eq!(ag_stale.street_tree_cache[&stale_kk_key].iterations, 24);
        // Step 2: Live BB actually plays Flop at 48 iterations & records Check.
        let d_live_f = ag_stale
            .act_slumbot(0, hand, &board4[..3], "b220c/", Some("stale_h1"))
            .unwrap();
        if d_live_f.action != HunlAction::Check {
            let solved_f = ag_stale.last_postflop_root.as_ref().unwrap().1.clone();
            ag_stale.record_executed_hero_policy(&board4[..3], "b220c/", HunlAction::Check, &solved_f);
        }
        // Step 3: New Turn probe `b220c/kk/kb300` MUST inherit authoritative 48-iter live Flop tree!
        let (st_p_acts, st_p_mat) = ag_stale
            .query_public_strategy_1326_for_seat("b220c/kk/kb300", &board4, Seat::Bb)
            .unwrap();
        assert_eq!(
            ag_stale.street_tree_cache[&stale_kk_key].iterations, 48,
            "authoritative 48-iter live Flop tree must override stale 24-iter probe entry!"
        );
        let _ = ag_stale
            .act_slumbot(0, hand, &board4, "b220c/kk/kb300", Some("stale_h1"))
            .unwrap();
        let (st_l_acts, st_l_mat) = ag_stale.last_executed_public_strategy_1326().unwrap();
        assert_eq!(st_p_acts, st_l_acts);
        let max_diff_st = st_p_mat
            .iter()
            .zip(st_l_mat.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff_st < 1e-5, "stale-probe override parity mismatch: {max_diff_st:.2e}");

        // --- Case 4 (Carbon P1-B): Flop->Turn `b220c/b270c/b540` with prior Flop probe at different iters! ---
        let mut ag_cb = HunlAgent::with_config(ag_bb.config.clone(), 45);
        ag_cb.config.flop_iterations = 24;
        let _ = ag_cb
            .query_public_strategy_1326_for_seat("b220c/b270", &board4[..3], Seat::Sb)
            .unwrap();
        ag_cb.config.flop_iterations = 48;
        let d_cb_f = ag_cb
            .act_slumbot(1, hand, &board4[..3], "b220c/b270", Some("cb_h1"))
            .unwrap();
        if d_cb_f.action != HunlAction::Call {
            let solved_f = ag_cb.last_postflop_root.as_ref().unwrap().1.clone();
            ag_cb.record_executed_hero_policy(&board4[..3], "b220c/b270", HunlAction::Call, &solved_f);
        }
        let (cb_p_acts, cb_p_mat) = ag_cb
            .query_public_strategy_1326_for_seat("b220c/b270c/b540", &board4, Seat::Sb)
            .unwrap();
        let cb_flop_probe_key = StreetTreeCacheKey {
            board_cards: bkey_flop_s,
            street_start_prefix: "b220c/".to_string(),
            street_actions_str: "b270c".to_string(),
            solve_purpose: 3,
        };
        assert_eq!(
            ag_cb.street_tree_cache[&cb_flop_probe_key].iterations, 48,
            "Turn probe b220c/b270c/b540 must inherit live 48-iter Flop tree over stale 24-iter probe!"
        );
        let _ = ag_cb
            .act_slumbot(1, hand, &board4, "b220c/b270c/b540", Some("cb_h1"))
            .unwrap();
        let (cb_l_acts, cb_l_mat) = ag_cb.last_executed_public_strategy_1326().unwrap();
        assert_eq!(cb_p_acts, cb_l_acts);
        let max_diff_cb = cb_p_mat
            .iter()
            .zip(cb_l_mat.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff_cb < 1e-5, "Carbon P1-B Flop->Turn parity mismatch: {max_diff_cb:.2e}");

        // --- Case 5 (Astra R5 P1-5b): Preflop cache isolation during probes! ---
        let eq_p = crate::preflop_solver::compute_preflop_equity_table(64, 7);
        let pvn_p = std::sync::Arc::new(crate::preflop_vnet::PreflopFlopAvgNet::neutral_test_model(&eq_p));
        let mut cfg_pf_iso = SubgameConfig::for_mode(AgentMode::FastEval);
        cfg_pf_iso.starting_stack = 3_000;
        cfg_pf_iso.bb_starting_stack = Some(2_000);
        cfg_pf_iso.bb_ante = 100;
        cfg_pf_iso.preflop_vnet = Some(pvn_p.clone());
        cfg_pf_iso.icm = Some(crate::subgame::TournamentIcmSpec::new(
            vec![5_000.0],
            vec![0.65, 0.35],
        ));
        let mut ag_pf_iso = HunlAgent::with_config(cfg_pf_iso, 46);
        let _ = ag_pf_iso
            .query_public_strategy_1326_for_seat("", &[], Seat::Sb)
            .unwrap();
        assert!(
            ag_pf_iso.icm_preflop_cache.is_empty(),
            "probe must NEVER populate live icm_preflop_cache!"
        );
        assert!(
            !ag_pf_iso.probe_icm_preflop_cache.is_empty(),
            "probe must populate isolated probe_icm_preflop_cache!"
        );
        assert!(
            ag_pf_iso.preflop_offtree_cache.is_empty(),
            "probe must NEVER mutate live preflop_offtree_cache!"
        );
        // Astra R6 P2-9: Live off-tree preflop cache entry MUST be read-through by probe using
        // canonical cache keys (so probe_preflop_offtree_cache stays empty on live hit!).
        let mut cfg_ot = SubgameConfig::for_mode(AgentMode::FastEval);
        cfg_ot.starting_stack = 20_000;
        cfg_ot.preflop_vnet = Some(pvn_p);
        let mut ag_ot = HunlAgent::with_config(cfg_ot, 461);
        let _ = ag_ot
            .act_slumbot(0, hand, &[], "b275", Some("ot_readthrough"))
            .unwrap();
        let live_ot_before = ag_ot.preflop_offtree_cache.len();
        assert!(live_ot_before >= 1, "expected live off-tree preflop solve to populate live cache");
        let _ = ag_ot
            .query_public_strategy_1326_for_seat("b275", &[], Seat::Bb)
            .unwrap();
        assert_eq!(ag_ot.preflop_offtree_cache.len(), live_ot_before);
        assert!(
            ag_ot.probe_preflop_offtree_cache.is_empty(),
            "probe read-through must hit live canonical key instead of re-solving into probe cache!"
        );

        // --- Case 6 (Astra R5 P1-5 / Carbon P1-B Turn->River TurnRiverBridge stale-probe override): ---
        // Cold River probe (`b220c/kk/b540c/b1080`) caches a truncated cold Turn replay WITHOUT
        // `TurnRiverBridge` in `purpose=3`. Then Live SB actually executes Turn (`b220c/kk/b540` at
        // 16 iters with `max_range_combos_turn = None`, emitting `TurnRiverBridge` in `purpose=1`).
        // A subsequent River probe (`b220c/kk/b540c/b1080`) MUST inherit the live 16-iter Turn tree
        // WITH `TurnRiverBridge` (overriding stale probe!), leave live caches untouched, and match
        // live SB River execution bit-for-bit!
        let board5 = vec![
            Card::from_str("As").unwrap(),
            Card::from_str("Kd").unwrap(),
            Card::from_str("7c").unwrap(),
            Card::from_str("2h").unwrap(),
            Card::from_str("9s").unwrap(),
        ];
        let bkey_turn: Vec<u8> = board5[..4].iter().map(|c| c.index() as u8).collect();
        let mut cfg_tr = ag_bb.config.clone();
        cfg_tr.turn_depth_limit = pokedr_core::DepthLimit::None;
        cfg_tr.turn_leaf_evaluator = None;
        cfg_tr.max_range_combos_turn = None; // Full Turn range -> live Turn emits TurnRiverBridge!
        cfg_tr.turn_iterations = 16; // Strictly distinct from cold Turn replay_iters = 64!
        cfg_tr.river_iterations = 24;
        cfg_tr.turn_budget_ms = 300_000;
        cfg_tr.river_budget_ms = 300_000;
        cfg_tr.decision_budget_ms = 600_000;
        let mut ag_tr = HunlAgent::with_config(cfg_tr, 47);

        // Step 1: Cold River probe caches truncated Turn replay (`turn_river_bridge.is_none()`) in `purpose=3`.
        let _ = ag_tr
            .query_public_strategy_1326_for_seat("b220c/kk/b540c/b1080", &board5, Seat::Sb)
            .unwrap();
        let tr_turn_probe_key = StreetTreeCacheKey {
            board_cards: bkey_turn.clone(),
            street_start_prefix: "b220c/kk/".to_string(),
            street_actions_str: "b540c".to_string(),
            solve_purpose: 3,
        };
        assert!(
            ag_tr.street_tree_cache[&tr_turn_probe_key]
                .turn_river_bridge
                .is_none(),
            "cold Turn replay in stale probe must NOT emit TurnRiverBridge"
        );

        // Step 2: Live SB plays Turn `b220c/kk/b540` (emits TurnRiverBridge in `purpose=1`!) & records Call.
        let d_tr_turn = ag_tr
            .act_slumbot(1, hand, &board5[..4], "b220c/kk/b540", Some("tr_bridge_h1"))
            .unwrap();
        if d_tr_turn.action != HunlAction::Call {
            let solved_t = ag_tr.last_postflop_root.as_ref().unwrap().1.clone();
            ag_tr.record_executed_hero_policy(&board5[..4], "b220c/kk/b540", HunlAction::Call, &solved_t);
        }
        let tr_live_before: std::collections::HashSet<StreetTreeCacheKey> = ag_tr
            .street_tree_cache
            .keys()
            .filter(|k| k.solve_purpose == 1 || k.solve_purpose == 2)
            .cloned()
            .collect();
        let tr_exec_before = ag_tr.executed_hero_policy.len();

        // Step 3: River probe MUST inherit authoritative live Turn tree WITH TurnRiverBridge!
        let (tr_p_acts, tr_p_mat) = ag_tr
            .query_public_strategy_1326_for_seat("b220c/kk/b540c/b1080", &board5, Seat::Sb)
            .unwrap();
        let tr_live_after: std::collections::HashSet<StreetTreeCacheKey> = ag_tr
            .street_tree_cache
            .keys()
            .filter(|k| k.solve_purpose == 1 || k.solve_purpose == 2)
            .cloned()
            .collect();
        assert_eq!(tr_live_before, tr_live_after, "River probe mutated live caches!");
        assert_eq!(tr_exec_before, ag_tr.executed_hero_policy.len());
        let inherited_turn = &ag_tr.street_tree_cache[&tr_turn_probe_key];
        assert_eq!(
            inherited_turn.iterations, 16,
            "River probe must inherit live 16-iter Turn tree over stale cold probe!"
        );
        assert!(
            inherited_turn.turn_river_bridge.is_some(),
            "River probe must inherit authoritative TurnRiverBridge from live Turn tree!"
        );

        // Step 4: Live SB River execution MUST match River probe bit-for-bit!
        let _ = ag_tr
            .act_slumbot(1, hand, &board5, "b220c/kk/b540c/b1080", Some("tr_bridge_h1"))
            .unwrap();
        let (tr_l_acts, tr_l_mat) = ag_tr.last_executed_public_strategy_1326().unwrap();
        assert_eq!(tr_p_acts, tr_l_acts, "Turn->River probe vs live actions diverged!");
        let max_diff_tr = tr_p_mat
            .iter()
            .zip(tr_l_mat.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_tr < 1e-5,
            "Turn->River TurnRiverBridge probe vs live parity mismatch: max_diff={max_diff_tr:.2e}"
        );
    }

    #[test]
    fn hero_suffix_cache_reuse_eliminates_past_street_resolve() {
        // When Hero acts on Flop `"b250c/k"` and checks back `k`, arriving on Turn `"b250c/kk/"`
        // must reuse the cached `"k"` Flop tree (0ms replay) via `executed_hero_policy`!
        let mut agent = HunlAgent::new(AgentMode::FastEval, 123);
        let hand = (Card::from_str("As").unwrap(), Card::from_str("Ks").unwrap());
        let flop = vec![
            Card::from_str("Qh").unwrap(),
            Card::from_str("8d").unwrap(),
            Card::from_str("3c").unwrap(),
        ];
        let d_flop = agent.act_slumbot(1, hand, &flop, "b250c/k", Some("suffix_h1")).unwrap();
        let bkey_flop: Vec<u8> = flop.iter().map(|c| c.index() as u8).collect();
        let prev_key = StreetTreeCacheKey {
            board_cards: bkey_flop.clone(),
            street_start_prefix: "b250c/".to_string(),
            street_actions_str: "k".to_string(),
            solve_purpose: 1,
        };
        assert!(agent.street_tree_cache.contains_key(&prev_key));
        // Force a Hero check record in the ledger and advance to Turn `"b250c/kk/"`
        if d_flop.action == HunlAction::Check {
            let turn = vec![flop[0], flop[1], flop[2], Card::from_str("2s").unwrap()];
            let _d_turn = agent.act_slumbot(1, hand, &turn, "b250c/kk/k", Some("suffix_h1")).unwrap();
            let reused_key = StreetTreeCacheKey {
                board_cards: bkey_flop,
                street_start_prefix: "b250c/".to_string(),
                street_actions_str: "kk".to_string(),
                solve_purpose: 1,
            };
            assert!(
                agent.street_tree_cache.contains_key(&reused_key),
                "Turn transition must populate reused Flop suffix cache key"
            );
            // Reused Flop tree must have identical iterations & elapsed_ms as the cached `"k"` tree (0ms re-solve!)
            let orig = &agent.street_tree_cache[&prev_key];
            let reused = &agent.street_tree_cache[&reused_key];
            assert_eq!(orig.iterations, reused.iterations);
            assert_eq!(orig.elapsed_ms, reused.elapsed_ms);
        }
    }

    #[test]
    fn villain_closing_action_reuses_cached_street_tree() {
        // When BB Hero acts on Flop `"b250c/"` (checks or bets) and Villain closes the street
        // (`kk` or `bXXXc`), arriving on Turn `"b250c/<hero_act><villain_close>/"` must reuse the
        // cached Flop tree + 1-step-ahead `closing_child_steps` in 0ms (zero Turn-entry Flop re-solve!).
        let mut agent = HunlAgent::new(AgentMode::FastEval, 777);
        let hand = (Card::from_str("As").unwrap(), Card::from_str("Kd").unwrap());
        let flop = vec![
            Card::from_str("Ah").unwrap(),
            Card::from_str("8c").unwrap(),
            Card::from_str("3d").unwrap(),
        ];
        let d_flop = agent
            .act_slumbot(0, hand, &flop, "b250c/", Some("vclose_h1"))
            .unwrap();
        let bkey_flop: Vec<u8> = flop.iter().map(|c| c.index() as u8).collect();
        let prev_key = StreetTreeCacheKey {
            board_cards: bkey_flop.clone(),
            street_start_prefix: "b250c/".to_string(),
            street_actions_str: String::new(),
            solve_purpose: 2,
        };
        let orig = agent.street_tree_cache[&prev_key].clone();
        assert!(
            !orig.closing_child_steps.is_empty(),
            "SolvedStreetTree must capture 1-step-ahead closing_child_steps"
        );
        let (villain_close, street_str) = match d_flop.action {
            HunlAction::Check => (HunlAction::Check, "kk".to_string()),
            HunlAction::BetTo(b) => (HunlAction::Call, format!("b{b}c")),
            other => panic!("unexpected flop root action {other:?}"),
        };
        let _ = villain_close;
        let turn = vec![flop[0], flop[1], flop[2], Card::from_str("2s").unwrap()];
        let turn_str = format!("b250c/{street_str}/");
        let _d_turn = agent
            .act_slumbot(0, hand, &turn, &turn_str, Some("vclose_h1"))
            .unwrap();
        let reused_key = StreetTreeCacheKey {
            board_cards: bkey_flop,
            street_start_prefix: "b250c/".to_string(),
            street_actions_str: street_str,
            solve_purpose: 2,
        };
        assert!(
            agent.street_tree_cache.contains_key(&reused_key),
            "Turn transition must reuse Flop tree when Villain closes street"
        );
        let reused = &agent.street_tree_cache[&reused_key];
        assert_eq!(orig.iterations, reused.iterations);
        assert_eq!(orig.elapsed_ms, reused.elapsed_ms);
        assert_eq!(reused.path_steps.len(), 2);
    }

    #[test]
    fn audit_private_info_non_leakage_on_postflop_subgame() {
        // Varying Hero's private hole cards on the exact same public state MUST produce
        // bit-for-bit identical public ranges and public strategy tables (zero private-info leak!).
        let board = vec![
            Card::from_str("Kd").unwrap(),
            Card::from_str("8c").unwrap(),
            Card::from_str("3s").unwrap(),
            Card::from_str("2h").unwrap(),
            Card::from_str("5d").unwrap(),
        ];
        let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        cfg.flop_budget_ms = 60_000;
        cfg.turn_budget_ms = 60_000;
        cfg.river_iterations = 128;
        cfg.river_budget_ms = 60_000;
        cfg.decision_budget_ms = 180_000;
        let mut a1 = HunlAgent::with_config(cfg.clone(), 42);
        let mut a2 = HunlAgent::with_config(cfg, 42);
        let h1 = (Card::from_str("As").unwrap(), Card::from_str("Ah").unwrap());
        let h2 = (Card::from_str("7c").unwrap(), Card::from_str("4h").unwrap());
        let _ = a1.act_slumbot(0, h1, &board, "b200c/kk/kk/kb300", Some("leak1")).unwrap();
        let _ = a2.act_slumbot(0, h2, &board, "b200c/kk/kk/kb300", Some("leak2")).unwrap();
        let bkey: Vec<u8> = board.iter().map(|c| c.index() as u8).collect();
        let key = StreetTreeCacheKey {
            board_cards: bkey,
            street_start_prefix: "b200c/kk/kk/".to_string(),
            street_actions_str: "kb300".to_string(),
            solve_purpose: 2,
        };
        let t1 = &a1.street_tree_cache[&key];
        let t2 = &a2.street_tree_cache[&key];
        assert_eq!(t1.iterations, t2.iterations);
        assert_eq!(t1.path_steps.len(), t2.path_steps.len());
        let s1 = t1.path_steps.last().unwrap();
        let s2 = t2.path_steps.last().unwrap();
        assert_eq!(s1.combos.len(), s2.combos.len());
        for (c1, c2) in s1.combos.iter().zip(s2.combos.iter()) {
            assert_eq!(c1.first, c2.first);
            assert_eq!(c1.second, c2.second);
            assert!((c1.weight - c2.weight).abs() <= 1e-6);
        }
        assert_eq!(s1.strategy.action_major.len(), s2.strategy.action_major.len());
        for (p1, p2) in s1
            .strategy
            .action_major
            .iter()
            .zip(s2.strategy.action_major.iter())
        {
            assert!(
                (p1 - p2).abs() <= 1e-5,
                "public strategy leaked Hero private hand: {p1} vs {p2}"
            );
        }
    }

    #[test]
    fn audit_suit_symmetry_invariance_on_offboard_suits() {
        // On a 4-diamond board (`Jh 4d 3d 8d 2d`), off-board suits `c` and `s` are 100% isomorphic:
        // `Ac Kh` and `As Kh` MUST receive identical River strategy distributions!
        let board = vec![
            Card::from_str("Jh").unwrap(),
            Card::from_str("4d").unwrap(),
            Card::from_str("3d").unwrap(),
            Card::from_str("8d").unwrap(),
            Card::from_str("2d").unwrap(),
        ];
        let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        cfg.flop_budget_ms = 60_000;
        cfg.turn_budget_ms = 60_000;
        cfg.river_iterations = 128;
        cfg.river_budget_ms = 60_000;
        cfg.decision_budget_ms = 180_000;
        let mut a1 = HunlAgent::with_config(cfg.clone(), 42);
        let mut a2 = HunlAgent::with_config(cfg, 42);
        let d1 = a1
            .act_slumbot(
                0,
                (Card::from_str("Ac").unwrap(), Card::from_str("Kh").unwrap()),
                &board,
                "b200c/kk/kk/kb300",
                Some("sym1"),
            )
            .unwrap();
        let d2 = a2
            .act_slumbot(
                0,
                (Card::from_str("As").unwrap(), Card::from_str("Kh").unwrap()),
                &board,
                "b200c/kk/kk/kb300",
                Some("sym2"),
            )
            .unwrap();
        assert_eq!(d1.distribution.len(), d2.distribution.len());
        let l1: f32 = d1
            .distribution
            .iter()
            .zip(d2.distribution.iter())
            .map(|((a, p1), (b, p2))| {
                assert_eq!(a, b);
                (p1 - p2).abs()
            })
            .sum();
        assert!(
            l1 < 1e-3,
            "off-board suit permutation violated symmetry: l1={l1:.6} d1={:?} d2={:?}",
            d1.distribution,
            d2.distribution
        );
    }

    #[test]
    fn audit_cold_turn_replay_never_emits_truncated_turn_river_bridge() {
        // Cold-cache River decision replays Turn with `max_combos = Some(140)` (when Turn has no VNet).
        // That truncated Turn replay MUST NOT emit `TurnRiverBridge` (which would zero-fill ~941 combos).
        let board = vec![
            Card::from_str("Qs").unwrap(),
            Card::from_str("9d").unwrap(),
            Card::from_str("4c").unwrap(),
            Card::from_str("2h").unwrap(),
            Card::from_str("7s").unwrap(),
        ];
        let mut cfg = SubgameConfig::for_mode(AgentMode::Match);
        cfg.turn_leaf_evaluator = None;
        cfg.turn_depth_limit = pokedr_core::DepthLimit::None;
        cfg.max_range_combos_turn = None;
        cfg.river_iterations = 64;
        let mut agent = HunlAgent::with_config(cfg, 7);
        let _ = agent
            .act_slumbot(
                0,
                (Card::from_str("As").unwrap(), Card::from_str("Qh").unwrap()),
                &board,
                "b200c/kk/kk/kb300",
                Some("cold_bridge"),
            )
            .unwrap();
        let turn_bkey: Vec<u8> = board[..4].iter().map(|c| c.index() as u8).collect();
        let turn_trees: Vec<_> = agent
            .street_tree_cache
            .iter()
            .filter(|(k, _)| k.board_cards == turn_bkey)
            .collect();
        assert!(!turn_trees.is_empty(), "expected cached Turn replay tree");
        for (_, st) in turn_trees {
            assert!(
                st.turn_river_bridge.is_none(),
                "truncated cold Turn replay must NEVER emit TurnRiverBridge"
            );
        }
    }

    #[test]
    fn tournament_bb_ante_and_icm_end_to_end_and_guard() {
        // 1. 20BB + 1BB BB-Ante real-time preflop solve uses 19BB effective jam (NOT 200BB!).
        let eq = crate::preflop_solver::compute_preflop_equity_table(64, 7);
        let pvn = std::sync::Arc::new(crate::preflop_vnet::PreflopFlopAvgNet::neutral_test_model(&eq));
        let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        cfg.starting_stack = 2_000;
        cfg.bb_ante = 100;
        cfg.preflop_vnet = Some(pvn);
        let mut agent = HunlAgent::with_config(cfg, 11);
        let dec = agent
            .act_slumbot(
                1,
                (Card::from_str("As").unwrap(), Card::from_str("Ah").unwrap()),
                &[],
                "",
                Some("mtt_20bb_pf"),
            )
            .unwrap();
        assert_eq!(dec.street, HandStreet::Preflop);
        let max_bet = dec
            .distribution
            .iter()
            .filter_map(|(a, _)| match *a {
                HunlAction::BetTo(v) => Some(v),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_bet, 1900,
            "20BB + 1BB BB-Ante SB open tree must cap all-in at 19BB (1900), got {max_bet} in {:?}",
            dec.distribution
        );

        // 2. Exact River ICM runs cleanly through HunlAgent (no neural leaves on River).
        let board = vec![
            Card::from_str("Kd").unwrap(),
            Card::from_str("8c").unwrap(),
            Card::from_str("3s").unwrap(),
            Card::from_str("2h").unwrap(),
            Card::from_str("5d").unwrap(),
        ];
        let mut icm_cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        icm_cfg.starting_stack = 3_000;
        icm_cfg.bb_starting_stack = Some(2_000);
        icm_cfg.bb_ante = 100;
        icm_cfg.river_iterations = 64;
        icm_cfg.icm = Some(crate::subgame::TournamentIcmSpec::new(
            vec![5_000.0],
            vec![0.65, 0.35],
        ));
        let mut icm_agent = HunlAgent::with_config(icm_cfg, 13);
        let riv_dec = icm_agent
            .act_slumbot(
                0,
                (Card::from_str("Ks").unwrap(), Card::from_str("Qh").unwrap()),
                &board,
                "b200c/kk/kk/kb600",
                Some("mtt_icm_riv"),
            )
            .unwrap();
        assert_eq!(riv_dec.street, HandStreet::River);
        assert!(!riv_dec.distribution.is_empty());

        // 3. Safety guard: zero-sum neural Flop leaf evaluator MUST error under ICM!
        #[derive(Debug)]
        struct DummyLeafEval;
        impl pokedr_core::LeafValueEvaluator for DummyLeafEval {
            fn evaluate_leaf(
                &self,
                ctx: &pokedr_core::LeafEvalContext<'_>,
                out: &mut [f32],
            ) -> Result<(), String> {
                let _ = ctx;
                out.fill(0.0);
                Ok(())
            }
        }
        let mut guard_cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        guard_cfg.starting_stack = 3_000;
        guard_cfg.flop_depth_limit = pokedr_core::DepthLimit::BeforeChance(pokedr_core::Street::Flop);
        guard_cfg.flop_leaf_evaluator = Some(std::sync::Arc::new(DummyLeafEval));
        guard_cfg.icm = Some(crate::subgame::TournamentIcmSpec::new(
            vec![5_000.0],
            vec![0.65, 0.35],
        ));
        let mut guard_agent = HunlAgent::with_config(guard_cfg, 17);
        let err = guard_agent
            .act_slumbot(
                0,
                (Card::from_str("Ks").unwrap(), Card::from_str("Qh").unwrap()),
                &board[..3],
                "b200c/",
                Some("mtt_icm_flop_guard"),
            )
            .unwrap_err();
        assert!(
            err.contains("ICM"),
            "expected explicit ICM safety guard error for zero-sum ValueNet, got: {err}"
        );
    }

    #[test]
    fn flop_game_plan_caches_per_root_and_preserves_exact_suit_symmetry() {
        // Deterministic, strictly G-invariant Flop leaf evaluator (pure half-pot + rank-sum signal).
        #[derive(Debug)]
        struct SymFlopEval;
        impl pokedr_core::LeafValueEvaluator for SymFlopEval {
            fn evaluate_leaf(
                &self,
                ctx: &pokedr_core::LeafEvalContext<'_>,
                out: &mut [f32],
            ) -> Result<(), String> {
                let (mine, opp, opp_r) = match ctx.update_player {
                    pokedr_core::Player::Oop => (ctx.oop_combos, ctx.ip_combos, ctx.ip_reach),
                    pokedr_core::Player::Ip => (ctx.ip_combos, ctx.oop_combos, ctx.oop_reach),
                };
                let pot_f = ctx.pot as f32;
                let commit = match ctx.update_player {
                    pokedr_core::Player::Oop => ctx.oop_total_commit as f32,
                    pokedr_core::Player::Ip => ctx.ip_total_commit as f32,
                };
                let mut opp_tot = 0.0f32;
                let mut opp_c = [0.0f32; 52];
                for (j, cw) in opp.iter().enumerate() {
                    let r = if j < opp_r.len() { opp_r[j] } else { cw.weight };
                    opp_tot += r;
                    opp_c[cw.first.index()] += r;
                    opp_c[cw.second.index()] += r;
                }
                for (i, cw) in mine.iter().enumerate() {
                    let m = (opp_tot - opp_c[cw.first.index()] - opp_c[cw.second.index()]).max(0.0);
                    let s = ((cw.first.rank.index() + cw.second.rank.index()) as f32) / 24.0;
                    out[i] = m * ((0.35 + 0.30 * s) * pot_f - commit);
                }
                Ok(())
            }
        }

        let make_agent = || {
            let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
            cfg.flop_depth_limit = pokedr_core::DepthLimit::BeforeChance(pokedr_core::Street::Flop);
            cfg.flop_leaf_evaluator = Some(std::sync::Arc::new(SymFlopEval));
            cfg.max_range_combos_flop = Some(80);
            cfg.flop_iterations = 24;
            cfg.flop_budget_ms = 60_000;
            cfg.decision_budget_ms = 60_000;
            cfg.enable_flop_game_plan = true;
            cfg.flop_game_plan_config = crate::game_plan::GamePlanConfig {
                scout_target_combos: 28,
                scout_iterations: 8,
                kappa_leaf: 0.0012,
                max_raises: 2,
            };
            HunlAgent::with_config(cfg, 101)
        };

        // Two-Tone Flop Jh 4d 3d: c <-> s is an exact off-board symmetry!
        let board = vec![
            Card::from_str("Jh").unwrap(),
            Card::from_str("4d").unwrap(),
            Card::from_str("3d").unwrap(),
        ];
        let mut a1 = make_agent();
        let mut a2 = make_agent();
        let d_root = a1
            .act_slumbot(
                0,
                (Card::from_str("Ac").unwrap(), Card::from_str("Ks").unwrap()),
                &board,
                "b225c/",
                Some("gp_sym_h1"),
            )
            .unwrap();
        assert_eq!(d_root.street, HandStreet::Flop);
        assert_eq!(a1.cached_flop_game_plan_count(), 1);

        // Follow-up action on the same Flop (after OOP checks and IP bets 0.50p) MUST reuse the
        // exact cached FlopGamePlan (count remains 1 -> 0ms re-planning!).
        let d_face_bet_1 = a1
            .act_slumbot(
                0,
                (Card::from_str("Ac").unwrap(), Card::from_str("Ks").unwrap()),
                &board,
                "b225c/kb225",
                Some("gp_sym_h1"),
            )
            .unwrap();
        assert_eq!(a1.cached_flop_game_plan_count(), 1);

        // Separate agent queried with suit-twin hand AsKc MUST produce bit-identical distribution
        // (`xproc_L1 < 1e-5`, proving exact G-symmetry and zero private-hand leakage!).
        let d_face_bet_2 = a2
            .act_slumbot(
                0,
                (Card::from_str("As").unwrap(), Card::from_str("Kc").unwrap()),
                &board,
                "b225c/kb225",
                Some("gp_sym_h2"),
            )
            .unwrap();
        assert_eq!(d_face_bet_1.distribution.len(), d_face_bet_2.distribution.len());
        let l1: f32 = d_face_bet_1
            .distribution
            .iter()
            .zip(d_face_bet_2.distribution.iter())
            .map(|((a, p1), (b, p2))| {
                assert_eq!(a, b);
                (p1 - p2).abs()
            })
            .sum();
        assert!(
            l1 < 1e-5,
            "Flop Game-Plan violated cross-agent off-board suit symmetry / non-leakage: L1={l1:.6}"
        );
    }

    #[test]
    fn turn_game_plan_caches_per_root_and_preserves_exact_suit_symmetry() {
        let make_agent = || {
            let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
            cfg.turn_depth_limit = pokedr_core::DepthLimit::None;
            cfg.max_range_combos_flop = Some(48);
            cfg.max_range_combos_turn = Some(48);
            cfg.flop_iterations = 12;
            cfg.turn_iterations = 16;
            cfg.flop_budget_ms = 60_000;
            cfg.turn_budget_ms = 60_000;
            cfg.decision_budget_ms = 60_000;
            cfg.enable_turn_game_plan = true;
            cfg.turn_game_plan_config = crate::turn_game_plan::TurnGamePlanConfig {
                scout_target_combos: 20,
                scout_iterations: 8,
                kappa_leaf: 0.0010,
                max_raises: 2,
                eval_max_raises: None,
            };
            HunlAgent::with_config(cfg, 202)
        };

        // Turn board Jh 4d 3d 8d: c <-> s is an exact off-board symmetry!
        let board = vec![
            Card::from_str("Jh").unwrap(),
            Card::from_str("4d").unwrap(),
            Card::from_str("3d").unwrap(),
            Card::from_str("8d").unwrap(),
        ];
        let mut a1 = make_agent();
        let mut a2 = make_agent();
        // OOP called Flop C-bet (`b225c/kb225c/`) -> Turn `can_donk = true`!
        let d_root = a1
            .act_slumbot(
                0,
                (Card::from_str("Ac").unwrap(), Card::from_str("Ks").unwrap()),
                &board,
                "b225c/kb225c/",
                Some("tgp_sym_h1"),
            )
            .unwrap();
        assert_eq!(d_root.street, HandStreet::Turn);
        assert_eq!(a1.cached_turn_game_plan_count(), 1);

        // Follow-up Turn action MUST reuse cached TurnGamePlan (count remains 1!).
        let d_face1 = a1
            .act_slumbot(
                0,
                (Card::from_str("Ac").unwrap(), Card::from_str("Ks").unwrap()),
                &board,
                "b225c/kb225c/kb450",
                Some("tgp_sym_h1"),
            )
            .unwrap();
        assert_eq!(a1.cached_turn_game_plan_count(), 1);

        // Separate agent with exact off-board suit twin `AsKc` -> bit-exact parity (`L1 < 1e-5`)!
        let d_face2 = a2
            .act_slumbot(
                0,
                (Card::from_str("As").unwrap(), Card::from_str("Kc").unwrap()),
                &board,
                "b225c/kb225c/kb450",
                Some("tgp_sym_h2"),
            )
            .unwrap();
        assert_eq!(d_face1.distribution.len(), d_face2.distribution.len());
        let l1: f32 = d_face1
            .distribution
            .iter()
            .zip(d_face2.distribution.iter())
            .map(|((a, p1), (b, p2))| {
                assert_eq!(a, b);
                (p1 - p2).abs()
            })
            .sum();
        assert!(
            l1 < 1e-5,
            "Turn Game-Plan violated cross-agent off-board suit symmetry / non-leakage: L1={l1:.6}"
        );
    }

    #[test]
    fn executed_public_strategy_is_hole_card_blind_and_bit_exact_all_streets() {
        let make_agent = || {
            let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
            cfg.flop_iterations = 24;
            cfg.turn_iterations = 24;
            cfg.river_iterations = 40;
            cfg.flop_budget_ms = 60_000;
            cfg.turn_budget_ms = 60_000;
            cfg.river_budget_ms = 60_000;
            cfg.decision_budget_ms = 180_000;
            HunlAgent::with_config(cfg, 777)
        };
        let hand_a = (Card::from_str("As").unwrap(), Card::from_str("Ks").unwrap());
        let hand_b = (Card::from_str("7c").unwrap(), Card::from_str("2d").unwrap());
        let idx_a = combo_index_1326(hand_a.0, hand_a.1).unwrap();
        let idx_b = combo_index_1326(hand_b.0, hand_b.1).unwrap();
        let board5 = vec![
            Card::from_str("Ah").unwrap(),
            Card::from_str("9d").unwrap(),
            Card::from_str("4c").unwrap(),
            Card::from_str("Js").unwrap(),
            Card::from_str("3h").unwrap(),
        ];

        let spots: Vec<(u8, &[Card], &str)> = vec![
            (1, &[], ""),
            (0, &[], "b250"),
            (1, &board5[..3], "b250c/k"),
            (1, &board5[..4], "b250c/kk/k"),
            (1, &board5[..5], "b250c/kk/kk/b400"),
        ];

        for (si, (pos, brd, act_str)) in spots.iter().enumerate() {
            let mut a1 = make_agent();
            let mut a2 = make_agent();
            let d1 = a1
                .act_slumbot(*pos, hand_a, brd, act_str, Some(&format!("sp_{si}_a")))
                .unwrap();
            let (acts1, m1) = a1.last_executed_public_strategy_1326().unwrap();
            let d2 = a2
                .act_slumbot(*pos, hand_b, brd, act_str, Some(&format!("sp_{si}_b")))
                .unwrap();
            let (acts2, m2) = a2.last_executed_public_strategy_1326().unwrap();

            // 1. Strict hole-card non-leakage: entire 1,326-combo policy matrix is bit-identical!
            assert_eq!(acts1, acts2, "spot {si} ({act_str}) action list differed by hero hand");
            assert_eq!(m1.len(), m2.len());
            let max_diff = m1
                .iter()
                .zip(m2.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "spot {si} ({act_str}) leaked hero_hand into public policy matrix: max_diff={max_diff}"
            );

            // 2. Bit-exact parity between exported 1,326 matrix and sampled purified distribution!
            for (label, d, c_idx) in [("hand_a", &d1, idx_a), ("hand_b", &d2, idx_b)] {
                let mut sum_p = 0.0f32;
                for (ai, &act) in acts1.iter().enumerate() {
                    let p_mat = m1[ai * NUM_PRIVATE_COMBOS + c_idx];
                    sum_p += p_mat;
                    let p_samp = d
                        .sampling_distribution
                        .iter()
                        .find(|&&(sa, _)| sa == act)
                        .map(|&(_, p)| p)
                        .unwrap_or(0.0);
                    assert!(
                        (p_mat - p_samp).abs() < 1e-6,
                        "spot {si} {label} act={act:?}: mat={p_mat} != samp={p_samp}"
                    );
                }
                assert!(
                    (sum_p - 1.0).abs() < 1e-5,
                    "spot {si} {label}: row sum={sum_p} != 1.0"
                );
            }
        }
    }
}
