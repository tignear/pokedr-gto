use crate::belief::{BeliefState, combo_index_1326};
use crate::preflop_solver::PreflopBlueprint;
use crate::state::{HunlAction, HunlState, Seat};
use pokedr_core::{
    ActionAbstraction, ActionKind, BetSizeSpec, Card, ChanceExpansion, ComboWeight, DepthLimit,
    LeafValueEvaluator, NodeLocalCfrSolver, NodeLocalStrategySnapshot, Player, RaisePolicy,
    RaiseSizeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, SafeSubgameConstraint,
    Street, StreetTemplate, TreeBuilder, TreeTemplate,
};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentMode {
    /// Fast mode for multi-thousand hand Slumbot evaluation (~10-40ms/decision).
    FastEval,
    /// Stronger match mode with deeper turn/river exact solving (~100-500ms/decision).
    Match,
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
    pub flop_depth_limit: DepthLimit,
    pub turn_depth_limit: DepthLimit,
    pub max_range_combos_flop: Option<usize>,
    pub max_range_combos_turn: Option<usize>,
    pub max_range_combos_river: Option<usize>,
    pub min_relative_weight: f32,
    pub enable_safe_resolving: bool,
    pub preflop_blueprint: Option<Arc<PreflopBlueprint>>,
    pub flop_leaf_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
    pub turn_leaf_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
}

impl SubgameConfig {
    pub fn for_mode(mode: AgentMode) -> Self {
        match mode {
            AgentMode::FastEval => Self {
                mode,
                flop_iterations: 48,
                turn_iterations: 64,
                river_iterations: 160,
                flop_budget_ms: 45,
                turn_budget_ms: 55,
                river_budget_ms: 60,
                flop_depth_limit: DepthLimit::BeforeChance(Street::Flop),
                turn_depth_limit: DepthLimit::BeforeChance(Street::Turn),
                max_range_combos_flop: Some(360),
                max_range_combos_turn: Some(400),
                max_range_combos_river: None,
                min_relative_weight: 0.02,
                enable_safe_resolving: false,
                preflop_blueprint: None,
                flop_leaf_evaluator: None,
                turn_leaf_evaluator: None,
            },
            AgentMode::Match => Self {
                mode,
                flop_iterations: 64,
                turn_iterations: 64,
                river_iterations: 256,
                flop_budget_ms: 250,
                turn_budget_ms: 400,
                river_budget_ms: 180,
                flop_depth_limit: DepthLimit::AfterChance(Street::Turn),
                turn_depth_limit: DepthLimit::None,
                max_range_combos_flop: Some(320),
                max_range_combos_turn: Some(260),
                max_range_combos_river: None,
                min_relative_weight: 0.015,
                enable_safe_resolving: true,
                preflop_blueprint: None,
                flop_leaf_evaluator: None,
                turn_leaf_evaluator: None,
            },
        }
    }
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
}

impl SolvedSubgameRoot {
    /// Extract action probability distribution for a specific private hand.
    pub fn action_probs_for_hand(&self, c1: Card, c2: Card) -> Vec<(HunlAction, f32)> {
        let target_idx = combo_index_1326(c1, c2);
        let Some(combo_pos) = self
            .combos
            .iter()
            .position(|cw| combo_index_1326(cw.first, cw.second) == target_idx)
        else {
            // Fallback uniform over legal actions if hand somehow missing
            let p = 1.0 / self.actions.len().max(1) as f32;
            return self.actions.iter().map(|&a| (a, p)).collect();
        };
        let n_combos = self.combos.len();
        self.actions
            .iter()
            .enumerate()
            .map(|(a_idx, &act)| {
                let p = self.strategy.action_major[a_idx * n_combos + combo_pos];
                (act, p)
            })
            .collect()
    }

    /// Compute per-combo probability of an observed action (with linear interpolation for off-tree bets)
    /// to perform Bayesian belief updating.
    pub fn combo_probs_for_observed_action(&self, observed: HunlAction) -> Vec<f32> {
        let n_combos = self.combos.len();
        // Exact action match
        if let Some(a_idx) = self.actions.iter().position(|&a| a == observed) {
            return self.strategy.action_major[a_idx * n_combos..(a_idx + 1) * n_combos].to_vec();
        }
        // Off-tree BetTo: pseudo-harmonic / linear interpolation between bracketing bet actions
        let HunlAction::BetTo(target) = observed else {
            return vec![1.0 / self.actions.len().max(1) as f32; n_combos];
        };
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
            return vec![0.1; n_combos];
        }
        bet_indices.sort_by_key(|(to, _)| *to);
        if target <= bet_indices[0].0 {
            let idx = bet_indices[0].1;
            return self.strategy.action_major[idx * n_combos..(idx + 1) * n_combos].to_vec();
        }
        if target >= bet_indices.last().unwrap().0 {
            let idx = bet_indices.last().unwrap().1;
            return self.strategy.action_major[idx * n_combos..(idx + 1) * n_combos].to_vec();
        }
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
                let mut out = vec![0.0f32; n_combos];
                let lo_row = &self.strategy.action_major[lo_idx * n_combos..(lo_idx + 1) * n_combos];
                let hi_row = &self.strategy.action_major[hi_idx * n_combos..(hi_idx + 1) * n_combos];
                for c in 0..n_combos {
                    out[c] = w_lo * lo_row[c] + w_hi * hi_row[c];
                }
                return out;
            }
        }
        vec![0.1; n_combos]
    }
}

pub fn postflop_abstraction_for_spot(street: Street, mode: AgentMode, spr: f32) -> ActionAbstraction {
    // Only include a direct open AllIn bet when SPR is committed (prevents 30-40x pot
    // open-shoves that blow up finite-iteration CFR regrets and variance in 200BB deep pots).
    let flop_bets = if spr <= 1.6 {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::AllIn,
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.25),
        ]
    };
    let turn_bets = if spr <= 2.2 {
        vec![
            BetSizeSpec::PotFraction(0.50),
            BetSizeSpec::PotFraction(1.00),
            BetSizeSpec::AllIn,
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.50),
            BetSizeSpec::PotFraction(1.00),
            BetSizeSpec::PotFraction(1.50),
        ]
    };
    let river_bets_match = if spr <= 2.6 {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.25),
            BetSizeSpec::AllIn,
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.50),
        ]
    };
    let river_bets_fast = if spr <= 2.6 {
        vec![
            BetSizeSpec::PotFraction(0.35),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.25),
            BetSizeSpec::AllIn,
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.35),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.50),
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
                first_bet_sizes: river_bets_match,
                donk_bet_sizes: vec![
                    BetSizeSpec::PotFraction(0.50),
                    BetSizeSpec::PotFraction(1.00),
                ],
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: if spr <= 3.0 {
                    vec![RaiseSizeSpec::PreviousBetMultiplier(2.5), RaiseSizeSpec::AllIn]
                } else {
                    vec![RaiseSizeSpec::PreviousBetMultiplier(2.5)]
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
                first_bet_sizes: river_bets_fast,
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::PotFraction(1.00)],
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: vec![RaiseSizeSpec::PreviousBetMultiplier(2.5)],
                max_raises_per_street: 2,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 1.5,
                force_all_in_threshold: 0.18,
                merging_threshold: 0.15,
            },
        },
        (Street::Turn, AgentMode::Match) => ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                donk_bet_sizes: Vec::new(),
            },
            turn: StreetTemplate {
                first_bet_sizes: turn_bets,
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::PotFraction(1.00)],
            },
            river: StreetTemplate {
                first_bet_sizes: if spr <= 2.5 {
                    vec![BetSizeSpec::PotFraction(0.66), BetSizeSpec::AllIn]
                } else {
                    vec![BetSizeSpec::PotFraction(0.66), BetSizeSpec::PotFraction(1.33)]
                },
                donk_bet_sizes: Vec::new(),
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: vec![RaiseSizeSpec::PreviousBetMultiplier(2.5)],
                max_raises_per_street: 1,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 1.5,
                force_all_in_threshold: 0.20,
                merging_threshold: 0.15,
            },
        },
        _ => ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: flop_bets,
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
            },
            turn: StreetTemplate {
                first_bet_sizes: turn_bets,
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::PotFraction(1.00)],
            },
            river: StreetTemplate {
                first_bet_sizes: river_bets_fast,
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::PotFraction(1.00)],
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: vec![RaiseSizeSpec::PreviousBetMultiplier(2.5)],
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
    let pub_state = state.to_postflop_public_state()?;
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

    let oop_must = if hero_seat == Some(Seat::Bb) {
        hero_hand
    } else {
        None
    };
    let ip_must = if hero_seat == Some(Seat::Sb) {
        hero_hand
    } else {
        None
    };

    let oop_range = belief.to_range_spec(
        Seat::Bb,
        &pub_state.board,
        config.min_relative_weight,
        max_combos,
        oop_must,
    );
    let ip_range = belief.to_range_spec(
        Seat::Sb,
        &pub_state.board,
        config.min_relative_weight,
        max_combos,
        ip_must,
    );

    let abstraction = postflop_abstraction_for_spot(street, config.mode, spr);
    let template = TreeTemplate {
        action_abstraction: abstraction,
        chance_expansion: ChanceExpansion::Isomorphic,
    };
    let tree = TreeBuilder::new(template)
        .map_err(|e| format!("TreeBuilder::new failed: {e:?}"))?
        .build_from_state(pub_state, oop_range.clone(), ip_range.clone(), depth_limit)
        .map_err(|e| format!("TreeBuilder::build_from_state failed: {e:?}"))?;

    let mut solver =
        NodeLocalCfrSolver::new_with_leaf_evaluator(tree, oop_range, ip_range, leaf_eval)?;

    if config.enable_safe_resolving {
        if let Some((constrained_player, alt_1326)) = safe_alt_by_combo1326 {
            if alt_1326.len() == crate::belief::NUM_PRIVATE_COMBOS {
                let target_combos = match constrained_player {
                    Player::Oop => solver.oop_combos(),
                    Player::Ip => solver.ip_combos(),
                };
                let alt_values: Vec<f32> = target_combos
                    .iter()
                    .map(|cw| {
                        combo_index_1326(cw.first, cw.second)
                            .map(|idx| alt_1326[idx])
                            .unwrap_or(0.0)
                    })
                    .collect();
                let _ = solver.set_safe_subgame_constraint(SafeSubgameConstraint {
                    constrained_player,
                    alt_values,
                });
            }
        }
    }

    let iterations = override_iterations.unwrap_or(base_iters);
    let cfr_config = RealCfrConfig {
        iterations,
        variant: RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 2.0,
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };
    let target_exp = if street == Street::River {
        Some(if config.mode == AgentMode::Match {
            0.25
        } else {
            0.75
        })
    } else {
        None
    };
    let check_interval = if street == Street::River { 32 } else { 0 };
    let min_iters = iterations.min(16);
    let summary = solver.run_for_budget(
        cfr_config,
        Duration::from_millis(budget_ms),
        min_iters,
        target_exp,
        check_interval,
    )?;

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
