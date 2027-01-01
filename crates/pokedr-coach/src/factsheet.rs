use crate::meta::{
    MetaPayoffMatrix, NodeLockOverride, assemble_postflop_meta_matrix, build_preflop_node_lock,
    compute_preflop_meta_matrix,
};
use crate::preset::{
    OpponentBfEntry, PayoutPreset, bf_to_req_eq_pct, compute_bf_matrix,
};
use crate::runtime::{CachedPostflopSolve, CachedSolve, CoachRuntime};
use crate::simplify::{
    SimplificationCandidate, postflop_simplification_candidates, preflop_bucket_name,
    preflop_simplification_candidates,
};
use crate::spot::{
    CanonicalSpot, PostflopActionInput, Precision, SpotInput, SpotStreet, format_mtt_action,
    format_postflop_action, match_postflop_action_str, match_preflop_action_str,
    neighbor_classes_169, parse_class169_label, parse_hero_hand,
};
use pokedr_agent::{
    AgentMode, BeliefState, FlopDrawTable, HandStreet, HunlAction, HunlState, MttDecisionSummary,
    MttPreflopAction, MttPreflopSolution, MttPreflopStopConfig, MttReachedFlopLeaf,
    NUM_CLASSES_169, NUM_PRIVATE_COMBOS, OpponentRemovalStats, PostflopNodeLockSpec, Seat,
    SubgameConfig, TournamentIcmSpec, cached_flop_draw_table, class169_combo_count, class169_label,
    combo_index_1326, compute_exact_equity_features,
    subgame::solve_street_anchored_subgame_with_plan_and_deadline,
};
use pokedr_core::{Board, Card, Street};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyzeRequest {
    #[serde(default)]
    pub spot_id: Option<String>,
    #[serde(default)]
    pub spot: Option<SpotInput>,
    #[serde(default)]
    pub hero_action: Option<String>,
    #[serde(default)]
    pub precision: Precision,
    #[serde(default = "default_true")]
    pub include_chipev_diff: bool,
    /// `"auto"` (default: include when non-ChipEV & fgs_depth > 0), `"always"`, or `"never"`.
    #[serde(default = "default_auto")]
    pub include_static_icm_diff: String,
    /// Compute the 3-archetype ICM-comprehension Meta Payoff Matrix (`gto_icm`, `overfold_reg`, `chipev_fish`).
    #[serde(default = "default_true")]
    pub include_meta_matrix: bool,
}

fn default_true() -> bool {
    true
}
fn default_auto() -> String {
    "auto".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveMeta {
    pub street: String,
    pub precision: String,
    pub elapsed_ms: f64,
    pub iterations: u32,
    pub exploitability: Option<f64>,
    pub exploitability_unit: String,
    pub confidence_tier: String,
    pub caveats: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableDynamics {
    pub preset: String,
    pub ev_unit: String,
    pub rake_rate: f32,
    pub rake_cap_bb: f32,
    pub no_flop_no_drop: bool,
    pub players: usize,
    pub seat_names: Vec<String>,
    pub stacks_bb: Vec<f64>,
    pub pot_bb: f64,
    pub eff_bb: f64,
    pub spr: Option<f64>,
    pub orbit_cost_bb: f64,
    pub fgs_depth: u8,
    pub hero_seat: String,
    pub hero_stack_role: String,
    pub bf_matrix: Vec<Vec<f64>>,
    pub hero_vs_opponents: Vec<OpponentBfEntry>,
    pub fgs_equity_delta_pt: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActionDecomposition {
    Preflop {
        fold_all_prob: f64,
        immediate_win_gain_pt: f64,
        continue_prob: f64,
        continue_ev_pt: Option<f64>,
        bust_prob: f64,
        bust_loss_pt: f64,
        double_gain_pt: f64,
    },
    Postflop {
        showdown_eq: f64,
        eq6_draw_gap: f64,
        volatility: f64,
        nut_prob: f64,
        p_tie: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionEvalRow {
    pub action: String,
    pub freq: f64,
    pub rp_ev: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rp_std: Option<f64>,
    pub ev_loss_pt: f64,
    pub decomp: ActionDecomposition,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroDecision {
    pub hand: String,
    pub hand_class: String,
    pub chosen_action: Option<String>,
    pub best_action: String,
    pub ev_loss_pt: Option<f64>,
    pub severity: Option<String>,
    pub actions: Vec<ActionEvalRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeighborHandSummary {
    pub class: String,
    pub best_action: String,
    pub freqs: BTreeMap<String, f64>,
    pub ev_gap_top2_pt: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BucketFreqSummary {
    pub bucket: String,
    pub weight_share_pct: f64,
    pub freqs: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostflopHandAnatomy {
    pub bucket: String,
    pub eq: f64,
    pub eq6_draw_gap: f64,
    pub volatility: f64,
    pub nut_prob: f64,
    pub p_tie: f64,
    pub draws: Vec<String>,
    pub blocks_villain_top10_pct: f64,
    pub blocks_villain_fd_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockerDeltaRow {
    pub feature: String,
    pub with_feature_aggressive_freq: f64,
    pub without_feature_aggressive_freq: f64,
    pub delta_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GamePlanCandidateRow {
    pub name: String,
    pub ev_pot: f64,
    pub leaves: usize,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GamePlanSummary {
    pub selected_name: String,
    pub scout_ms: f64,
    pub candidates: Vec<GamePlanCandidateRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RangeContext {
    Preflop {
        node_key: String,
        node_reach_pct: f64,
        overall_freqs: BTreeMap<String, f64>,
        neighbor_hands: Vec<NeighborHandSummary>,
        category_buckets: Vec<BucketFreqSummary>,
    },
    Postflop {
        board: Vec<String>,
        overall_freqs: BTreeMap<String, f64>,
        hero_range_eq: f64,
        villain_range_eq: f64,
        hero_nut_share_pct: f64,
        villain_nut_share_pct: f64,
        hero_buckets: Vec<BucketFreqSummary>,
        villain_bucket_shares_pct: BTreeMap<String, f64>,
        hero_hand_anatomy: PostflopHandAnatomy,
        blocker_deltas: Vec<BlockerDeltaRow>,
        game_plan: Option<GamePlanSummary>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContrastiveDiffEntry {
    pub baseline_label: String,
    pub hero_best_action: String,
    pub hero_freqs: BTreeMap<String, f64>,
    pub hero_freq_deltas: BTreeMap<String, f64>,
    pub overall_range_deltas: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContrastiveDiffs {
    pub vs_chipev: Option<ContrastiveDiffEntry>,
    pub vs_static_icm: Option<ContrastiveDiffEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactSheet {
    pub spot_id: String,
    pub solve_meta: SolveMeta,
    pub table_dynamics: TableDynamics,
    pub hero_decision: HeroDecision,
    pub range_context: RangeContext,
    pub simplification_candidates: Vec<SimplificationCandidate>,
    pub contrastive_diffs: ContrastiveDiffs,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta_payoff_matrix: Option<MetaPayoffMatrix>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectQuery {
    /// `"hand"`, `"class_grid"`, `"bucket_detail"`, `"child_node"`.
    pub kind: String,
    #[serde(default)]
    pub hand: Option<String>,
    #[serde(default)]
    pub bucket: Option<String>,
    #[serde(default)]
    pub node_key: Option<String>,
    #[serde(default)]
    pub action_taken: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompareOverrides {
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub fgs_depth: Option<u8>,
    #[serde(default)]
    pub stacks_bb: Option<Vec<f64>>,
    #[serde(default)]
    pub board: Option<Vec<String>>,
    #[serde(default)]
    pub hero_hand: Option<String>,
    #[serde(default)]
    pub hero_seat: Option<String>,
    #[serde(default)]
    pub allow_any_seat_limp: Option<bool>,
    #[serde(default)]
    pub rake_rate: Option<f32>,
    #[serde(default)]
    pub rake_cap_bb: Option<f32>,
    #[serde(default)]
    pub no_flop_no_drop: Option<bool>,
    #[serde(default)]
    pub max_flop_players: Option<usize>,
    #[serde(default)]
    pub node_lock: Option<NodeLockOverride>,
}

pub fn severity_from_loss_pt(loss_pt: f64, is_chipev: bool) -> &'static str {
    if is_chipev {
        // ChipEV units are in BB or prize-fraction; use tight thresholds
        if loss_pt < 0.01 {
            "optimal"
        } else if loss_pt < 0.05 {
            "indifferent"
        } else if loss_pt < 0.25 {
            "minor"
        } else if loss_pt < 0.65 {
            "mistake"
        } else {
            "blunder"
        }
    } else if loss_pt < 0.02 {
        "optimal"
    } else if loss_pt < 0.15 {
        "indifferent"
    } else if loss_pt < 0.50 {
        "minor"
    } else if loss_pt < 1.20 {
        "mistake"
    } else {
        "blunder"
    }
}

pub fn analyze_spot(rt: &CoachRuntime, req: &AnalyzeRequest) -> Result<FactSheet, String> {
    let canonical = resolve_canonical_spot(rt, req.spot_id.as_deref(), req.spot.as_ref())?;
    let include_static = match req.include_static_icm_diff.trim().to_ascii_lowercase().as_str() {
        "always" | "true" => !canonical.preset.is_chipev && canonical.fgs_depth > 0,
        "never" | "false" => false,
        _ => !canonical.preset.is_chipev && canonical.fgs_depth > 0,
    };

    // Check L2 cache ONLY when hero_action is None AND no RAM cache hit is needed for inspect;
    // when RAM cache misses, we still solve so `coach_inspect` is immediately warm (<1ms).
    let fs = match canonical.street {
        SpotStreet::Preflop => analyze_preflop(
            rt,
            &canonical,
            req.hero_action.as_deref(),
            req.precision,
            req.include_chipev_diff,
            include_static,
            req.include_meta_matrix,
            None,
        )?,
        SpotStreet::Flop | SpotStreet::Turn | SpotStreet::River => analyze_postflop(
            rt,
            &canonical,
            req.hero_action.as_deref(),
            req.precision,
            req.include_chipev_diff,
            req.include_meta_matrix,
            None,
        )?,
    };

    if let Ok(json_str) = serde_json::to_string(&fs) {
        rt.store.put_cached_factsheet(
            &canonical.spot_id,
            &rt.model_fingerprint,
            req.precision.as_str(),
            &json_str,
        );
    }
    Ok(fs)
}

fn resolve_canonical_spot(
    rt: &CoachRuntime,
    spot_id: Option<&str>,
    spot_input: Option<&SpotInput>,
) -> Result<CanonicalSpot, String> {
    if let Some(inp) = spot_input {
        return CanonicalSpot::from_input(inp.clone());
    }
    if let Some(id) = spot_id {
        if let Some(cached) = rt.get_cached_solve(id) {
            return Ok(cached.canonical);
        }
        if let Some(generated) = rt.get_generated_spot(id) {
            return Ok(generated.canonical);
        }
        return Err(format!(
            "spot_id {id:?} not found in active session cache; pass `spot` explicitly or generate a spot via `coach_spot_gen`"
        ));
    }
    Err("either `spot_id` or `spot` must be provided".to_string())
}

pub(crate) fn build_table_dynamics(
    canonical: &CanonicalSpot,
    pot_chips: u32,
    eff_chips: u32,
    spr: Option<f64>,
) -> Result<TableDynamics, String> {
    let n = canonical.stacks.len();
    let stacks_f: Vec<f64> = canonical.stacks.iter().map(|&s| s as f64).collect();
    let payouts = canonical.preset.solver_payouts_for(n);
    let bb_f = canonical.bb as f64;

    let bf_matrix = if canonical.preset.is_chipev {
        vec![vec![1.0; n]; n]
    } else {
        compute_bf_matrix(
            &stacks_f,
            &payouts,
            canonical.sb as f64,
            bb_f,
            canonical.ante as f64,
            canonical.bb_ante as f64,
            canonical.fgs_depth,
        )?
    };
    let bf_matrix_rounded: Vec<Vec<f64>> = bf_matrix
        .iter()
        .map(|row| row.iter().map(|&v| round2(v)).collect())
        .collect();

    let mut hero_vs_opponents = Vec::with_capacity(n.saturating_sub(1));
    for j in 0..n {
        if j == canonical.hero_seat {
            continue;
        }
        let bf = bf_matrix[canonical.hero_seat][j];
        let req_eq = bf_to_req_eq_pct(bf);
        hero_vs_opponents.push(OpponentBfEntry {
            seat: canonical.seat_names[j].clone(),
            seat_index: j,
            stack_bb: round1(canonical.stacks[j] as f64 / bb_f),
            bf: round2(bf),
            req_eq_pct: round1(req_eq),
            shift_vs_chipev_pct: round1(req_eq - 50.0),
        });
    }

    let fgs_equity_delta_pt = if !canonical.preset.is_chipev && canonical.fgs_depth > 0 {
        let eq_fgs = pokedr_agent::fgs::tournament_equities(
            &stacks_f,
            &payouts,
            canonical.sb as f64,
            bb_f,
            canonical.ante as f64,
            canonical.bb_ante as f64,
            canonical.fgs_depth,
        )?;
        let eq_static = pokedr_agent::fgs::tournament_equities(
            &stacks_f,
            &payouts,
            canonical.sb as f64,
            bb_f,
            canonical.ante as f64,
            canonical.bb_ante as f64,
            0,
        )?;
        Some(round3(
            eq_fgs[canonical.hero_seat] - eq_static[canonical.hero_seat],
        ))
    } else {
        None
    };

    let stacks_bb: Vec<f64> = canonical
        .stacks
        .iter()
        .map(|&s| round1(s as f64 / bb_f))
        .collect();
    let orbit_cost_bb = round2(
        (canonical.sb
            + canonical.bb
            + canonical.ante * n as u32
            + canonical.bb_ante) as f64
            / bb_f,
    );

    Ok(TableDynamics {
        preset: canonical.preset.name.clone(),
        ev_unit: canonical.preset.ev_unit.clone(),
        rake_rate: canonical.rake.rate,
        rake_cap_bb: canonical.rake_cap_bb,
        no_flop_no_drop: canonical.rake.no_flop_no_drop,
        players: n,
        seat_names: canonical.seat_names.clone(),
        stacks_bb,
        pot_bb: round2(pot_chips as f64 / bb_f),
        eff_bb: round1(eff_chips as f64 / bb_f),
        spr: spr.map(round2),
        orbit_cost_bb,
        fgs_depth: canonical.fgs_depth,
        hero_seat: canonical.seat_names[canonical.hero_seat].clone(),
        hero_stack_role: canonical.hero_stack_role().to_string(),
        bf_matrix: bf_matrix_rounded,
        hero_vs_opponents,
        fgs_equity_delta_pt,
    })
}

/// Walk `preflop_history` through a solved `MttPreflopSolution`, returning `(node_key, pot_chips_in_sol_units, to_call_chips_in_sol_units)`.
pub fn walk_preflop_history(
    sol: &MttPreflopSolution,
    canonical: &CanonicalSpot,
) -> Result<(String, u32, u32), String> {
    let n = sol.spot.stacks.len();
    let sol_bb = sol.spot.big_blind.max(1);
    let pruned = sol.spot.initial_folded_seats;
    let (mut total_commits, mut live_bets) = sol.spot.posted_commits_and_live();
    let mut key = String::new();

    for (step_idx, step) in canonical
        .input
        .preflop_history
        .iter()
        .enumerate()
        .skip(pruned)
    {
        let dec = sol.decision(&key).ok_or_else(|| {
            format!(
                "preflop_history step {step_idx} ({:?}) reached non-decision key={key:?}",
                step.action
            )
        })?;
        if let Some(ref seat_str) = step.seat {
            let expected = crate::spot::parse_seat_name(seat_str, &canonical.seat_names)?;
            if expected != dec.seat {
                return Err(format!(
                    "preflop_history step {step_idx} specifies seat {} but actor at key={key:?} is {}",
                    canonical.seat_names[expected], dec.seat_name
                ));
            }
        }
        let act_label = if let Some(to_bb) = step.to_bb {
            format!("{}({:.1}BB)", step.action, to_bb)
        } else if let Some(to_chips) = step.to_chips {
            format!("{}({:.1}BB)", step.action, to_chips as f64 / canonical.bb.max(1) as f64)
        } else {
            step.action.clone()
        };
        let a_idx = match_preflop_action_str(&act_label, &dec.actions, sol_bb).ok_or_else(|| {
            let avail: Vec<String> = dec
                .actions
                .iter()
                .map(|&a| format_mtt_action(a, sol_bb))
                .collect();
            format!(
                "preflop_history step {step_idx} action {:?} not matched at {} (available: {:?})",
                step.action, dec.seat_name, avail
            )
        })?;
        let ma = dec.actions[a_idx];
        let seat = dec.seat;
        let max_live = live_bets[seat] + sol.spot.stacks[seat].saturating_sub(total_commits[seat]);
        let highest_live = live_bets.iter().copied().max().unwrap_or(0);
        match ma {
            MttPreflopAction::Fold | MttPreflopAction::Check => {}
            MttPreflopAction::Call => {
                let add = highest_live.saturating_sub(live_bets[seat]).min(
                    sol.spot.stacks[seat].saturating_sub(total_commits[seat]),
                );
                live_bets[seat] += add;
                total_commits[seat] += add;
            }
            MttPreflopAction::Open(to)
            | MttPreflopAction::ThreeBet(to)
            | MttPreflopAction::FourBet(to)
            | MttPreflopAction::AllIn(to) => {
                let clamped = to.min(max_live);
                let add = clamped.saturating_sub(live_bets[seat]);
                live_bets[seat] += add;
                total_commits[seat] += add;
            }
        }
        let tag = ma.short_tag();
        if key.is_empty() {
            key = tag;
        } else {
            key.push('-');
            key.push_str(&tag);
        }
    }

    let pot_chips: u32 = total_commits
        .iter()
        .sum::<u32>()
        .saturating_add(sol.spot.dead_pot);
    let highest_live = live_bets.iter().copied().max().unwrap_or(0);
    let hero_live = live_bets.get(canonical.hero_seat).copied().unwrap_or(0);
    let to_call_chips = highest_live.saturating_sub(hero_live).min(
        sol.spot.stacks[canonical.hero_seat].saturating_sub(total_commits[canonical.hero_seat]),
    );
    let _ = n;
    Ok((key, pot_chips, to_call_chips))
}

#[allow(clippy::too_many_arguments)]
fn analyze_preflop(
    rt: &CoachRuntime,
    canonical: &CanonicalSpot,
    hero_action_raw: Option<&str>,
    precision: Precision,
    include_chipev_diff: bool,
    include_static_icm_diff: bool,
    include_meta_matrix: bool,
    node_lock_override: Option<&NodeLockOverride>,
) -> Result<FactSheet, String> {
    let pvn_3w = rt.pfvn_3w()?;
    let max_flop = canonical.resolved_max_flop_players(pvn_3w.is_some());
    let pf_stop = precision.preflop_stop_config();
    let iters = pf_stop.max_iterations;
    let max_allin = precision.preflop_max_allin().max(max_flop);

    // Reuse cached GTO solve if already converged to target (or solved to max_iterations)
    let base_gto: Arc<MttPreflopSolution> =
        if let Some(cached) = rt.get_cached_solve(&canonical.spot_id) {
            if let Some(s) = cached.preflop_solution {
                let converged = pf_stop
                    .target_exploitability_pct
                    .is_some_and(|t| s.total_exploitability_pct <= t);
                if (converged || s.iterations >= iters)
                    && s.spot.max_allin_players >= max_allin
                    && s.spot.max_flop_players == max_flop
                {
                    s
                } else {
                    rt.solve_or_get_preflop_tree_with_stop(
                        canonical.build_mtt_spot_with_max_flop(
                            None,
                            None,
                            Some(max_allin),
                            max_flop,
                        ),
                        pf_stop,
                    )?
                }
            } else {
                rt.solve_or_get_preflop_tree_with_stop(
                    canonical.build_mtt_spot_with_max_flop(None, None, Some(max_allin), max_flop),
                    pf_stop,
                )?
            }
        } else {
            rt.solve_or_get_preflop_tree_with_stop(
                canonical.build_mtt_spot_with_max_flop(None, None, Some(max_allin), max_flop),
                pf_stop,
            )?
        };

    let sol: Arc<MttPreflopSolution> = if let Some(lk_spec) = node_lock_override {
        let eq_table = rt.eq_table()?;
        let pvn = rt.pfvn()?;
        let lk = build_preflop_node_lock(
            canonical,
            &base_gto,
            lk_spec,
            &pvn,
            pvn_3w.as_deref(),
            &eq_table,
            max_flop,
            iters,
        )?;
        let ws = pokedr_agent::MttPreflopWarmStart::from_solution(&base_gto)
            .with_tremble_iters(4);
        let br_stop = MttPreflopStopConfig::until_converged(
            0.015,
            iters.clamp(35, 80),
            Some(Duration::from_secs(20)),
        );
        Arc::new(pokedr_agent::solve_mtt_preflop_with_stop_and_warm_start(
            canonical.build_mtt_spot_with_max_flop(None, None, Some(max_allin), max_flop),
            &pvn,
            pvn_3w.as_deref(),
            Some(&eq_table),
            br_stop,
            Some(&lk),
            Some(&ws),
        )?)
    } else {
        Arc::clone(&base_gto)
    };

    let sol_bb = sol.spot.big_blind.max(1);
    let sol_scale = sol_bb as f64 / canonical.bb.max(1) as f64;
    let (node_key, pot_chips_sol, _to_call_sol) = walk_preflop_history(&sol, canonical)?;
    let dec = sol.decision(&node_key).ok_or_else(|| {
        format!(
            "target preflop node key={node_key:?} is terminal or unreachable; check preflop_history"
        )
    })?;
    if dec.seat != canonical.hero_seat {
        return Err(format!(
            "at preflop_history end (key={node_key:?}), acting seat is {} (not hero {})",
            dec.seat_name, canonical.seat_names[canonical.hero_seat]
        ));
    }

    // Store warm RAM cache for <1ms `coach_inspect` (only overwrite cache on unlocked GTO solves)
    if node_lock_override.is_none() {
        rt.put_cached_solve(
            canonical.spot_id.clone(),
            CachedSolve {
                canonical: canonical.clone(),
                preflop_solution: Some(Arc::clone(&sol)),
                preflop_node_key: Some(node_key.clone()),
                postflop: None,
                multiway_postflop: None,
            },
        );
    }

    let hero_s = canonical.stacks[canonical.hero_seat];
    let main_opp_idx = canonical
        .stacks
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != canonical.hero_seat)
        .max_by_key(|&(_, &s)| s)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let eff_chips = hero_s.min(canonical.stacks[main_opp_idx]);
    let pot_chips_orig = (pot_chips_sol as f64 / sol_scale).round() as u32;
    let table_dynamics = build_table_dynamics(canonical, pot_chips_orig, eff_chips, None)?;

    // Exact baseline RP quantities for physical decomposition (scaled into `sol.spot` chip units)
    let sol_stacks_f: Vec<f64> = canonical
        .stacks
        .iter()
        .map(|&s| s as f64 * sol_scale)
        .collect();
    let start_u = sol
        .spot
        .eval_equities(&sol_stacks_f)
        .ok()
        .map(|v| v[canonical.hero_seat])
        .unwrap_or(sol.starting_equities[canonical.hero_seat]);
    // Scale factor from preflop solver utility `u` to output EV unit (`pt` for RP, `bb` for Cash/ChipEV).
    let preflop_ev_scale = if canonical.preset.is_chipev {
        sol.spot.total_table_chips() / sol_bb as f64
    } else {
        1.0
    };
    let u_to_out_ev = |u: f64| -> f64 {
        if canonical.preset.is_chipev {
            (u - start_u) * preflop_ev_scale
        } else {
            canonical.preset.preflop_u_to_rp(u)
        }
    };

    let mut win_uncontested_stacks = sol_stacks_f.clone();
    let dead_per_other = pot_chips_sol as f64 / canonical.stacks.len().max(2) as f64;
    for (i, st) in win_uncontested_stacks.iter_mut().enumerate() {
        if i == canonical.hero_seat {
            *st += pot_chips_sol as f64;
        } else {
            *st = (*st - dead_per_other).max(1.0);
        }
    }
    let u_win_uncontested = sol
        .spot
        .eval_terminal_equities(&win_uncontested_stacks)
        .ok()
        .map(|v| v[canonical.hero_seat])
        .unwrap_or(start_u);
    let immediate_win_gain_pt = round3((u_win_uncontested - start_u) * preflop_ev_scale);

    let mut bust_stacks = sol_stacks_f.clone();
    bust_stacks[main_opp_idx] += bust_stacks[canonical.hero_seat];
    bust_stacks[canonical.hero_seat] = 0.0;
    let u_bust = sol
        .spot
        .eval_terminal_equities(&bust_stacks)
        .ok()
        .map(|v| v[canonical.hero_seat])
        .unwrap_or(0.0);
    let bust_loss_pt = round3((u_bust - start_u) * preflop_ev_scale);

    let mut dbl_stacks = sol_stacks_f;
    let clash = dbl_stacks[canonical.hero_seat].min(dbl_stacks[main_opp_idx]);
    dbl_stacks[canonical.hero_seat] += clash;
    dbl_stacks[main_opp_idx] = (dbl_stacks[main_opp_idx] - clash).max(0.0);
    let u_double = sol
        .spot
        .eval_terminal_equities(&dbl_stacks)
        .ok()
        .map(|v| v[canonical.hero_seat])
        .unwrap_or(start_u);
    let double_gain_pt = round3((u_double - start_u) * preflop_ev_scale);

    let c = canonical.hero_class169;
    let n_acts = dec.actions.len();
    let best_u = (0..n_acts)
        .map(|a| dec.action_ev_169[a * NUM_CLASSES_169 + c])
        .fold(f64::NEG_INFINITY, f64::max);
    let best_a_idx = (0..n_acts)
        .max_by(|&a, &b| {
            dec.action_ev_169[a * NUM_CLASSES_169 + c]
                .total_cmp(&dec.action_ev_169[b * NUM_CLASSES_169 + c])
        })
        .unwrap_or(0);

    let mut action_rows = Vec::with_capacity(n_acts);
    let mut hero_freqs_map = BTreeMap::new();
    for a in 0..n_acts {
        let label = format_mtt_action(dec.actions[a], sol_bb);
        let freq = dec.action_probs[a * NUM_CLASSES_169 + c] as f64;
        let u = dec.action_ev_169[a * NUM_CLASSES_169 + c];
        let rp_ev = u_to_out_ev(u);
        let ev_loss = ((best_u - u) * preflop_ev_scale).max(0.0);
        let fold_all = dec.action_fold_all_prob_169[a * NUM_CLASSES_169 + c] as f64;
        let bust_p = dec.action_bust_prob_169[a * NUM_CLASSES_169 + c] as f64;
        let cont_p = (1.0 - fold_all).clamp(0.0, 1.0);
        let cont_ev = if cont_p > 0.02 {
            let rp_win = u_to_out_ev(u_win_uncontested);
            Some(round3((rp_ev - fold_all * rp_win) / cont_p))
        } else {
            None
        };
        let rp_std = dec.action_ev_std_169[a * NUM_CLASSES_169 + c] as f64 * preflop_ev_scale;
        hero_freqs_map.insert(label.clone(), round4(freq));
        action_rows.push(ActionEvalRow {
            action: label,
            freq: round4(freq),
            rp_ev: round3(rp_ev),
            rp_std: Some(round3(rp_std)),
            ev_loss_pt: round3(ev_loss),
            decomp: ActionDecomposition::Preflop {
                fold_all_prob: round4(fold_all),
                immediate_win_gain_pt,
                continue_prob: round4(cont_p),
                continue_ev_pt: cont_ev,
                bust_prob: round4(bust_p),
                bust_loss_pt,
                double_gain_pt,
            },
        });
    }

    let (chosen_action, ev_loss_pt, severity) = if let Some(raw_act) = hero_action_raw {
        let idx = match_preflop_action_str(raw_act, &dec.actions, sol_bb).ok_or_else(|| {
            let avail: Vec<String> = dec
                .actions
                .iter()
                .map(|&a| format_mtt_action(a, sol_bb))
                .collect();
            format!("hero_action {raw_act:?} did not match any legal action ({avail:?})")
        })?;
        let loss = action_rows[idx].ev_loss_pt;
        (
            Some(action_rows[idx].action.clone()),
            Some(loss),
            Some(severity_from_loss_pt(loss, canonical.preset.is_chipev).to_string()),
        )
    } else {
        (None, None, None)
    };

    let hero_decision = HeroDecision {
        hand: format!("{}{}", canonical.hero_cards.0, canonical.hero_cards.1),
        hand_class: class169_label(c),
        chosen_action,
        best_action: format_mtt_action(dec.actions[best_a_idx], sol_bb),
        ev_loss_pt,
        severity,
        actions: action_rows,
    };

    let overall_freqs = preflop_overall_freqs_map(dec, sol_bb);
    let neighbor_hands = build_preflop_neighbors(dec, c, sol_bb, preflop_ev_scale);
    let category_buckets = build_preflop_category_buckets(dec, sol_bb);
    let simplification_candidates = preflop_simplification_candidates(dec, c, sol_bb);

    // Contrastive diffs (compare ICM OR raked cash against unraked ChipEV baseline)
    let diff_iters = iters.min(80);
    let diff_stop = Precision::Fast.preflop_stop_config();
    let diff_max_allin = max_flop;
    let cev_sol_opt = if (include_chipev_diff || include_meta_matrix)
        && (!canonical.preset.is_chipev || canonical.rake.is_raked())
    {
        let cev_preset = PayoutPreset::chipev();
        let cev_spot = canonical.build_mtt_spot_with_max_flop(
            Some(&cev_preset),
            Some(0),
            Some(diff_max_allin),
            max_flop,
        );
        rt.solve_or_get_preflop_tree_with_stop(cev_spot, diff_stop).ok()
    } else {
        None
    };
    let vs_chipev = if include_chipev_diff {
        cev_sol_opt.as_ref().and_then(|cev_sol| {
            cev_sol.decision(&node_key).map(|cd| {
                build_preflop_contrastive_diff(
                    "chipev",
                    dec,
                    cd,
                    c,
                    cev_sol.spot.big_blind.max(1),
                    &hero_freqs_map,
                    &overall_freqs,
                )
            })
        })
    } else {
        None
    };

    let meta_payoff_matrix = if include_meta_matrix && node_lock_override.is_none() && !canonical.preset.is_chipev {
        let eq_table = rt.eq_table()?;
        let pvn = rt.pfvn()?;
        compute_preflop_meta_matrix(
            canonical,
            &sol,
            cev_sol_opt.as_deref(),
            &node_key,
            &pvn,
            pvn_3w.as_deref(),
            &eq_table,
            max_flop,
            diff_iters,
        )
        .ok()
        .flatten()
    } else {
        None
    };

    let vs_static_icm = if include_static_icm_diff && !canonical.preset.is_chipev && canonical.fgs_depth > 0 {
        let static_spot = canonical.build_mtt_spot_with_max_flop(
            None,
            Some(0),
            Some(diff_max_allin),
            max_flop,
        );
        if let Ok(st_sol) = rt.solve_or_get_preflop_tree_with_stop(static_spot, diff_stop) {
            st_sol.decision(&node_key).map(|sd| {
                build_preflop_contrastive_diff(
                    "static_icm_fgs0",
                    dec,
                    sd,
                    c,
                    st_sol.spot.big_blind.max(1),
                    &hero_freqs_map,
                    &overall_freqs,
                )
            })
        } else {
            None
        }
    } else {
        None
    };

    let mut caveats = Vec::new();
    if sol.num_hu_flop_leaves > 0 {
        caveats.push("Non-all-in HU flop leaves evaluated via loaded PreflopFlopAvgNet.".into());
    }
    if sol.num_flop3_leaves > 0 {
        if pvn_3w.is_some() {
            caveats.push(
                "Non-all-in 3-way flop leaves evaluated via loaded MultiwayPreflopFlopAvgNet (max_flop_players=3)."
                    .into(),
            );
        } else {
            caveats.push(
                "3-way preflop model (.pdrpf3w) not loaded; Flop3 leaves evaluated via exact 3-way checkdown anchor."
                    .into(),
            );
        }
    } else if canonical.stacks.len() >= 3 && max_flop == 2 && pvn_3w.is_none() {
        caveats.push(
            "3-way preflop model (.pdrpf3w) not loaded; preflop tree limited to HU flops (max_flop_players=2)."
                .into(),
        );
    }

    let confidence_tier = if sol.num_hu_flop_leaves == 0 && sol.num_flop3_leaves == 0 {
        "exact_push_fold".to_string()
    } else if sol.num_flop3_leaves > 0 && pvn_3w.is_some() {
        "neural_leaf_pfvn_3way".to_string()
    } else {
        "neural_leaf_pfvn".to_string()
    };

    Ok(FactSheet {
        spot_id: canonical.spot_id.clone(),
        solve_meta: SolveMeta {
            street: "preflop".to_string(),
            precision: precision.as_str().to_string(),
            elapsed_ms: round1(sol.elapsed_ms),
            iterations: sol.iterations,
            exploitability: Some(round4(sol.total_exploitability_pct)),
            exploitability_unit: "pct_prize_pool".to_string(),
            confidence_tier,
            caveats,
        },
        table_dynamics,
        hero_decision,
        range_context: RangeContext::Preflop {
            node_key,
            node_reach_pct: round2(dec.reach_prob * 100.0),
            overall_freqs,
            neighbor_hands,
            category_buckets,
        },
        simplification_candidates,
        contrastive_diffs: ContrastiveDiffs {
            vs_chipev,
            vs_static_icm,
        },
        meta_payoff_matrix,
    })
}

fn preflop_overall_freqs_map(dec: &MttDecisionSummary, bb: u32) -> BTreeMap<String, f64> {
    dec.actions
        .iter()
        .zip(&dec.action_freqs)
        .map(|(&a, &f)| (format_mtt_action(a, bb), round4(f)))
        .collect()
}

fn build_preflop_neighbors(
    dec: &MttDecisionSummary,
    hero_class: usize,
    bb: u32,
    ev_scale: f64,
) -> Vec<NeighborHandSummary> {
    let n_acts = dec.actions.len();
    neighbor_classes_169(hero_class)
        .into_iter()
        .map(|nc| {
            let mut freqs = BTreeMap::new();
            let mut evs = Vec::with_capacity(n_acts);
            for a in 0..n_acts {
                let p = dec.action_probs[a * NUM_CLASSES_169 + nc] as f64;
                let ev = dec.action_ev_169[a * NUM_CLASSES_169 + nc];
                freqs.insert(format_mtt_action(dec.actions[a], bb), round4(p));
                evs.push((a, ev));
            }
            evs.sort_by(|x, y| y.1.total_cmp(&x.1));
            let best_a = evs.first().map(|x| x.0).unwrap_or(0);
            let gap = if evs.len() >= 2 {
                ((evs[0].1 - evs[1].1) * ev_scale).max(0.0)
            } else {
                0.0
            };
            NeighborHandSummary {
                class: class169_label(nc),
                best_action: format_mtt_action(dec.actions[best_a], bb),
                freqs,
                ev_gap_top2_pt: round3(gap),
            }
        })
        .collect()
}

fn build_preflop_category_buckets(dec: &MttDecisionSummary, bb: u32) -> Vec<BucketFreqSummary> {
    let n_acts = dec.actions.len();
    let mut tot_w = 0.0f64;
    let mut by_bucket: BTreeMap<&'static str, (f64, Vec<f64>)> = BTreeMap::new();
    for c in 0..NUM_CLASSES_169 {
        let w = class169_combo_count(c) as f64 * dec.seat_reach_169[c] as f64;
        if w <= 1e-8 {
            continue;
        }
        tot_w += w;
        let b = preflop_bucket_name(c);
        let entry = by_bucket
            .entry(b)
            .or_insert_with(|| (0.0, vec![0.0; n_acts]));
        entry.0 += w;
        for a in 0..n_acts {
            entry.1[a] += w * dec.action_probs[a * NUM_CLASSES_169 + c] as f64;
        }
    }
    let denom = tot_w.max(1e-12);
    let mut out: Vec<BucketFreqSummary> = by_bucket
        .into_iter()
        .map(|(bucket, (bw, sums))| {
            let mut freqs = BTreeMap::new();
            for a in 0..n_acts {
                freqs.insert(
                    format_mtt_action(dec.actions[a], bb),
                    round4(sums[a] / bw.max(1e-12)),
                );
            }
            BucketFreqSummary {
                bucket: bucket.to_string(),
                weight_share_pct: round1(100.0 * bw / denom),
                freqs,
            }
        })
        .collect();
    out.sort_by(|a, b| b.weight_share_pct.total_cmp(&a.weight_share_pct));
    out
}

fn build_preflop_contrastive_diff(
    label: &str,
    base_dec: &MttDecisionSummary,
    alt_dec: &MttDecisionSummary,
    hero_class: usize,
    bb: u32,
    base_hero_freqs: &BTreeMap<String, f64>,
    base_overall: &BTreeMap<String, f64>,
) -> ContrastiveDiffEntry {
    let n_acts = alt_dec.actions.len();
    let mut alt_hero_freqs = BTreeMap::new();
    let mut best_a = 0usize;
    let mut best_ev = f64::NEG_INFINITY;
    for a in 0..n_acts {
        let name = format_mtt_action(alt_dec.actions[a], bb);
        let p = alt_dec.action_probs[a * NUM_CLASSES_169 + hero_class] as f64;
        let ev = alt_dec.action_ev_169[a * NUM_CLASSES_169 + hero_class];
        if ev > best_ev {
            best_ev = ev;
            best_a = a;
        }
        alt_hero_freqs.insert(name, round4(p));
    }
    let alt_overall = preflop_overall_freqs_map(alt_dec, bb);
    let mut hero_deltas = BTreeMap::new();
    let mut range_deltas = BTreeMap::new();
    for k in base_hero_freqs.keys().chain(alt_hero_freqs.keys()) {
        let b = base_hero_freqs.get(k).copied().unwrap_or(0.0);
        let a = alt_hero_freqs.get(k).copied().unwrap_or(0.0);
        hero_deltas.insert(k.clone(), round4(b - a));
    }
    for k in base_overall.keys().chain(alt_overall.keys()) {
        let b = base_overall.get(k).copied().unwrap_or(0.0);
        let a = alt_overall.get(k).copied().unwrap_or(0.0);
        range_deltas.insert(k.clone(), round4(b - a));
    }
    let _ = base_dec;
    ContrastiveDiffEntry {
        baseline_label: label.to_string(),
        hero_best_action: format_mtt_action(alt_dec.actions[best_a], bb),
        hero_freqs: alt_hero_freqs,
        hero_freq_deltas: hero_deltas,
        overall_range_deltas: range_deltas,
    }
}

// ---------------------------------------------------------------------------
// Postflop Analysis (HU Flop / Turn / River with Poker Chase ICM / FGS)
// ---------------------------------------------------------------------------

fn analyze_postflop(
    rt: &CoachRuntime,
    canonical: &CanonicalSpot,
    hero_action_raw: Option<&str>,
    precision: Precision,
    include_chipev_diff: bool,
    include_meta_matrix: bool,
    node_lock_override: Option<&NodeLockOverride>,
) -> Result<FactSheet, String> {
    let board = canonical
        .board
        .as_ref()
        .ok_or_else(|| "postflop analysis requires a board".to_string())?;
    let pf_spec = canonical
        .input
        .postflop
        .as_ref()
        .ok_or_else(|| "postflop analysis requires postflop spec".to_string())?;

    // Step 1: Solve (or reuse cached) preflop tree to convergence to obtain HU or 3-way Flop leaf ranges!
    let preflop_looks_3way = canonical.stacks.len() >= 3
        && canonical
            .input
            .preflop_history
            .iter()
            .filter(|s| {
                let a = s.action.trim().to_ascii_lowercase();
                a == "c" || a.starts_with("call") || a.starts_with("limp") || a.starts_with("flat")
            })
            .count()
            >= 2;
    let max_flop = if canonical.max_flop_players.is_some() {
        canonical.resolved_max_flop_players(rt.has_3way_preflop_model())
    } else if preflop_looks_3way {
        3
    } else {
        canonical.resolved_max_flop_players(rt.has_3way_preflop_model())
    };
    let pf_sol = rt.solve_or_get_preflop_tree_with_stop(
        canonical.build_mtt_spot_with_max_flop(None, None, Some(max_flop), max_flop),
        precision.preflop_stop_config(),
    )?;
    let (pf_key, _, _) = walk_preflop_history(&pf_sol, canonical)?;
    if let Some(leaf3) = pf_sol.flop3_leaves.iter().find(|l| l.key == pf_key) {
        return crate::multiway_postflop::analyze_postflop_3way(
            rt,
            canonical,
            &pf_sol,
            pf_key,
            leaf3,
            hero_action_raw,
            precision,
            include_chipev_diff,
            node_lock_override,
        );
    }
    let leaf: &MttReachedFlopLeaf = pf_sol
        .flop_leaves
        .iter()
        .find(|l| l.key == pf_key)
        .ok_or_else(|| {
            let sample_keys: Vec<&str> = pf_sol
                .flop_leaves
                .iter()
                .take(8)
                .map(|l| l.key.as_str())
                .collect();
            let sample_3w: Vec<&str> = pf_sol
                .flop3_leaves
                .iter()
                .take(6)
                .map(|l| l.key.as_str())
                .collect();
            format!(
                "preflop_history (key={pf_key:?}) did not end at a HU or 3-way Flop leaf (sample HU keys: {sample_keys:?}, sample 3-way keys: {sample_3w:?})"
            )
        })?;

    if canonical.hero_seat != leaf.oop_seat && canonical.hero_seat != leaf.ip_seat {
        return Err(format!(
            "hero seat {} is not one of the two postflop contenders ({} OOP vs {} IP)",
            canonical.seat_names[canonical.hero_seat], leaf.oop_name, leaf.ip_name
        ));
    }
    let hero_is_oop = canonical.hero_seat == leaf.oop_seat;
    let hero_hunl_seat = if hero_is_oop { Seat::Bb } else { Seat::Sb };

    // Normalize all postflop chip units to `POSTFLOP_NORM_BB = 100` (matching `pokedr-agent`'s
    // canonical HUNL unit used by `sizing_prior`'s `pot / 1000.0` feature and `subgame.rs`'s
    // `min_bet`), guaranteeing exact scale-invariance across arbitrary stakes (`bb=100`,
    // `$0.50/$1` `bb=200`, tournament `bb=560/2000`, etc.).
    const POSTFLOP_NORM_BB: u32 = 100;
    let leaf_norm_scale = POSTFLOP_NORM_BB as f64 / pf_sol.spot.big_blind.max(1) as f64;
    let norm_scale = POSTFLOP_NORM_BB as f64 / canonical.bb.max(1) as f64;
    let scale_leaf = |chips: u32| -> u32 { (chips as f64 * leaf_norm_scale).round() as u32 };
    let scale_orig = |chips: u32| -> u32 { (chips as f64 * norm_scale).round() as u32 };
    let norm_sb = scale_orig(canonical.sb).max(1);
    let norm_bb = POSTFLOP_NORM_BB;
    let norm_pot = scale_leaf(leaf.pot).max(1);
    let norm_oop_stack = scale_leaf(leaf.oop_stack);
    let norm_ip_stack = scale_leaf(leaf.ip_stack);
    let norm_base_rem_stacks: Vec<f64> = leaf
        .base_rem_stacks
        .iter()
        .map(|&s| s * leaf_norm_scale)
        .collect();
    let norm_rake = if canonical.rake.is_raked() {
        let cap_norm = if canonical.rake_cap_bb.is_infinite() {
            f32::INFINITY
        } else if canonical.rake_cap_bb > 0.0 {
            canonical.rake_cap_bb * POSTFLOP_NORM_BB as f32
        } else {
            (canonical.rake.cap as f64 * norm_scale) as f32
        };
        pokedr_core::RakeConfig::new(canonical.rake.rate, cap_norm)
            .unwrap_or(pokedr_core::RakeConfig::NONE)
            .with_no_flop_no_drop(canonical.rake.no_flop_no_drop)
    } else {
        pokedr_core::RakeConfig::NONE
    };

    // Build Flop root `HunlState` directly from `MttReachedFlopLeaf` (normalized to BB=100 chips)
    let flop_cards = board.cards()[0..3].to_vec();
    let flop_board = Board::new(flop_cards)?;
    let mut state = HunlState {
        small_blind: norm_sb,
        big_blind: norm_bb,
        initial_stack: norm_oop_stack.min(norm_ip_stack),
        street: HandStreet::Flop,
        board: flop_board.clone(),
        pot: norm_pot,
        sb_stack: norm_ip_stack,
        bb_stack: norm_oop_stack,
        sb_street_commit: 0,
        bb_street_commit: 0,
        sb_total_commit: 0,
        bb_total_commit: 0,
        last_raise_size: norm_bb,
        raises_this_street: 0,
        actions_this_street: 0,
        checks_this_street: 0,
        last_aggressor: None,
        can_donk: leaf.can_donk,
        to_act: Seat::Bb,
        outcome: pokedr_agent::HandOutcome::Ongoing,
        history: Vec::new(),
    };

    let mut belief = BeliefState::from_preflop_reaches_169(&leaf.ip_range_169, &leaf.oop_range_169);
    belief.remove_board_conflicts(&flop_board);

    // If Hero's concrete hand had zero equilibrium preflop reach (common in real human hand
    // reviews!), inject an infinitesimal probe weight `1e-5` so equilibrium Villain strategy is
    // unaffected (<0.001%) while Hero still gets exact postflop action EVs and equity anatomy.
    let mut off_range_preflop = false;
    if let Some(hk) = combo_index_1326(canonical.hero_cards.0, canonical.hero_cards.1) {
        let w = belief.weights(hero_hunl_seat)[hk];
        if w <= 2e-4 {
            off_range_preflop = true;
            belief.weights_mut(hero_hunl_seat)[hk] = 2e-4;
        }
    }

    let other_stacks: Vec<f64> = norm_base_rem_stacks
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != leaf.oop_seat && i != leaf.ip_seat && norm_base_rem_stacks[i] > 0.0)
        .map(|(_, &s)| s)
        .collect();
    let icm_spec = if canonical.preset.is_chipev {
        None
    } else {
        Some(
            TournamentIcmSpec::new(
                other_stacks,
                canonical.preset.solver_payouts_for(canonical.stacks.len()),
            )
            .with_fgs_depth(canonical.fgs_depth)
            .with_blinds(
                canonical.sb as f64 * norm_scale,
                norm_bb as f64,
                canonical.ante as f64 * norm_scale,
                canonical.bb_ante as f64 * norm_scale,
            )
            .with_table_seat_order(
                norm_base_rem_stacks,
                leaf.oop_seat,
                leaf.ip_seat,
            ),
        )
    };

    let (flop_iters, turn_iters, river_iters) = precision.postflop_fixed_iters();
    let (flop_budget_ms, turn_budget_ms, river_budget_ms) = precision.postflop_budgets_ms();
    let mut cfg = SubgameConfig::for_mode(match precision {
        Precision::Fast => AgentMode::FastEval,
        Precision::Standard | Precision::Deep => AgentMode::Match,
    });
    cfg.flop_iterations = flop_iters;
    cfg.turn_iterations = turn_iters;
    cfg.river_iterations = river_iters;
    cfg.flop_budget_ms = flop_budget_ms;
    cfg.turn_budget_ms = turn_budget_ms;
    cfg.river_budget_ms = river_budget_ms;
    cfg.decision_budget_ms = flop_budget_ms.max(turn_budget_ms).max(river_budget_ms) * 2;
    cfg.target_exploitability_pot_frac = Some(precision.postflop_target_pot_fracs());
    cfg.rake = norm_rake;
    cfg.flop_leaf_evaluator = rt.flop_vnet()?;
    if cfg.flop_leaf_evaluator.is_some() {
        // Loaded coach flop VNets (`flop_end_*.pdrvn`) are Stage-3 `BeforeChance(Flop)` models;
        // `AgentMode::Match` defaults to `AfterChance(Turn)`, which would expand 49 turn chance cards
        // and starve flop iterations at the 16-iter floor.
        cfg.flop_depth_limit = pokedr_core::DepthLimit::BeforeChance(Street::Flop);
        if !matches!(precision, Precision::Fast) {
            cfg.max_range_combos_flop = None;
            cfg.max_range_combos_turn = None;
        }
    }
    cfg.flop_sizing_prior_net = rt.flop_critic()?;
    cfg.turn_sizing_prior_net = rt.turn_critic()?;
    cfg.turn_root_safe_evaluator = rt.safe_turn_vnet()?;
    cfg.river_root_safe_evaluator = rt.safe_river_vnet()?;
    cfg.icm = icm_spec.clone();
    cfg.enable_tournament_sizing = true;
    cfg.enable_flop_game_plan = cfg.flop_sizing_prior_net.is_some();
    cfg.enable_turn_game_plan = cfg.turn_sizing_prior_net.is_some();
    cfg.export_action_evs = true;
    let villain_player = hero_hunl_seat.other().postflop_player();
    if let Some(lk) = node_lock_override {
        let prof = lk.opponent_profile.trim().to_ascii_lowercase();
        cfg.postflop_node_lock = match prof.as_str() {
            "chipev" | "chipev_fish" | "fish" => Some(PostflopNodeLockSpec::ChipEvOpponent {
                locked_player: villain_player,
            }),
            "overfold" | "overfold_reg" | "survival_reg" | "nit" => {
                Some(PostflopNodeLockSpec::ShiftPlayer {
                    locked_player: villain_player,
                    fold_delta: if lk.fold_delta.abs() > 1e-6 { lk.fold_delta } else { 0.15 },
                    call_delta: lk.call_delta,
                    suppress_raises: lk.suppress_raises,
                })
            }
            _ => {
                if lk.fold_delta.abs() > 1e-6 || lk.call_delta.abs() > 1e-6 || lk.suppress_raises {
                    Some(PostflopNodeLockSpec::ShiftPlayer {
                        locked_player: villain_player,
                        fold_delta: lk.fold_delta,
                        call_delta: lk.call_delta,
                        suppress_raises: lk.suppress_raises,
                    })
                } else {
                    None
                }
            }
        };
    }

    // Partition postflop actions by street
    let mut flop_acts_in = Vec::new();
    let mut turn_acts_in = Vec::new();
    let mut river_acts_in = Vec::new();
    for a in &pf_spec.history {
        match a.street.trim().to_ascii_lowercase().as_str() {
            "flop" | "f" => flop_acts_in.push(a),
            "turn" | "t" => turn_acts_in.push(a),
            "river" | "r" => river_acts_in.push(a),
            other => return Err(format!("invalid postflop action street {other:?}")),
        }
    }

    // Past-street belief replay stops on `cfg.target_exploitability_pot_frac` (or `*_budget_ms`);
    // `replay_max_iters` is only a safety upper bound.
    let replay_max_iters = precision.postflop_replay_max_iters();
    // Advance Flop if target street is Turn or River
    if board.cards().len() >= 4 {
        let flop_hunl = parse_street_actions(&state, &flop_acts_in, canonical.bb)?;
        advance_street_belief(&mut state, &mut belief, &flop_hunl, &cfg, replay_max_iters)?;
        let turn_board = Board::new(board.cards()[0..4].to_vec())?;
        state.set_board(turn_board.cards().to_vec())?;
        belief.remove_board_conflicts(&turn_board);
    }
    // Advance Turn if target street is River
    if board.cards().len() >= 5 {
        let turn_hunl = parse_street_actions(&state, &turn_acts_in, canonical.bb)?;
        advance_street_belief(&mut state, &mut belief, &turn_hunl, &cfg, replay_max_iters)?;
        state.set_board(board.cards().to_vec())?;
        belief.remove_board_conflicts(board);
    }

    let current_street_inputs = match canonical.street {
        SpotStreet::Flop => &flop_acts_in,
        SpotStreet::Turn => &turn_acts_in,
        SpotStreet::River => &river_acts_in,
        SpotStreet::Preflop => unreachable!(),
    };
    let street_start_state = state.clone();
    let street_start_belief = belief.clone();
    let current_street_actions =
        parse_street_actions(&street_start_state, current_street_inputs, canonical.bb)?;

    // Build target state after replaying `current_street_actions`
    let mut target_state = street_start_state.clone();
    for &ha in &current_street_actions {
        target_state.apply_action(ha)?;
    }
    if target_state.to_act != hero_hunl_seat {
        return Err(format!(
            "at end of postflop history, actor is {:?} (not hero {:?})",
            target_state.to_act, hero_hunl_seat
        ));
    }

    let (solved_root, flop_plan, turn_plan, icm_cfg) = solve_postflop_target(
        &street_start_state,
        &street_start_belief,
        &current_street_actions,
        hero_hunl_seat,
        &cfg,
        precision,
    )?;

    let (eq_features, flop_draws) =
        compute_postflop_anatomy_features(&target_state, &solved_root, hero_is_oop, canonical.hero_cards)?;

    // Cache warm solve for `<1ms` `coach_inspect`
    let cached_pf = Arc::new(CachedPostflopSolve {
        solved_root: solved_root.clone(),
        target_state: target_state.clone(),
        oop_seat_idx: leaf.oop_seat,
        ip_seat_idx: leaf.ip_seat,
        hero_is_oop,
        icm_cfg: icm_cfg.clone(),
        eq_features: eq_features.clone(),
        flop_draws: flop_draws.clone(),
        flop_plan: flop_plan.clone(),
        turn_plan: turn_plan.clone(),
    });
    if node_lock_override.is_none() {
        rt.put_cached_solve(
            canonical.spot_id.clone(),
            CachedSolve {
                canonical: canonical.clone(),
                preflop_solution: Some(Arc::clone(&pf_sol)),
                preflop_node_key: Some(pf_key),
                postflop: Some(Arc::clone(&cached_pf)),
                multiway_postflop: None,
            },
        );
    }

    let eff_post = target_state.sb_stack.min(target_state.bb_stack);
    let spr = eff_post as f64 / target_state.pot.max(1) as f64;
    let pot_orig = (target_state.pot as f64 / norm_scale).round() as u32;
    let eff_orig = (eff_post as f64 / norm_scale).round() as u32;
    let table_dynamics = build_table_dynamics(canonical, pot_orig, eff_orig, Some(spr))?;

    let (hero_decision, range_context, simplification_candidates, hero_freqs_map, overall_freqs_map) =
        extract_postflop_facts(
            canonical,
            &cached_pf,
            hero_action_raw,
        )?;

    // Contrastive unraked ChipEV postflop diff (for ICM OR raked cash spots)
    let vs_chipev = if include_chipev_diff && (!canonical.preset.is_chipev || canonical.rake.is_raked()) {
        let mut cev_cfg = cfg.clone();
        cev_cfg.icm = None;
        cev_cfg.rake = pokedr_core::RakeConfig::NONE;
        if let Ok((cev_root, _, _, _)) = solve_postflop_target(
            &street_start_state,
            &street_start_belief,
            &current_street_actions,
            hero_hunl_seat,
            &cev_cfg,
            Precision::Fast,
        ) {
            Some(build_postflop_chipev_diff(
                canonical,
                &target_state,
                &cev_root,
                &hero_freqs_map,
                &overall_freqs_map,
            ))
        } else {
            None
        }
    } else {
        None
    };

    let confidence_tier = match canonical.street {
        SpotStreet::River => "exact_river".to_string(),
        SpotStreet::Turn => "exact_48_river_turn".to_string(),
        SpotStreet::Flop => {
            if spr <= 1.8 {
                "exact_short_spr_flop".to_string()
            } else {
                "neural_leaf_v16_icm".to_string()
            }
        }
        SpotStreet::Preflop => unreachable!(),
    };

    // Postflop 3-archetype ICM Meta Payoff Matrix (using exact Node-Lock on same tree & ICM curve!)
    let meta_payoff_matrix = if include_meta_matrix && node_lock_override.is_none() && !canonical.preset.is_chipev {
        if let Some(ref icm_c) = icm_cfg {
            let base_bl = if hero_is_oop { icm_c.oop_baseline } else { icm_c.ip_baseline };
            let ev_to_rp = |root: &pokedr_agent::SolvedSubgameRoot| -> Vec<f64> {
                let raw = root.action_evs_for_hand(canonical.hero_cards.0, canonical.hero_cards.1);
                raw.into_iter()
                    .map(|(_, e)| canonical.preset.postflop_icm_ev_to_rp(e as f64, icm_c.utility_scale, base_bl))
                    .collect()
            };
            let gto_evs: Vec<f64> = hero_decision.actions.iter().map(|a| a.rp_ev).collect();
            let labels: Vec<String> = hero_decision.actions.iter().map(|a| a.action.clone()).collect();

            let mut cfg_ov = cfg.clone();
            cfg_ov.postflop_node_lock = Some(PostflopNodeLockSpec::ShiftPlayer {
                locked_player: villain_player,
                fold_delta: 0.15,
                call_delta: 0.0,
                suppress_raises: true,
            });
            let ov_evs = solve_postflop_target(
                &street_start_state,
                &street_start_belief,
                &current_street_actions,
                hero_hunl_seat,
                &cfg_ov,
                Precision::Fast,
            )
            .ok()
            .map(|(r, _, _, _)| ev_to_rp(&r))
            .filter(|v| v.len() == gto_evs.len())
            .unwrap_or_else(|| gto_evs.clone());

            let mut cfg_cev = cfg.clone();
            cfg_cev.postflop_node_lock = Some(PostflopNodeLockSpec::ChipEvOpponent {
                locked_player: villain_player,
            });
            let cev_evs = solve_postflop_target(
                &street_start_state,
                &street_start_belief,
                &current_street_actions,
                hero_hunl_seat,
                &cfg_cev,
                Precision::Fast,
            )
            .ok()
            .map(|(r, _, _, _)| ev_to_rp(&r))
            .filter(|v| v.len() == gto_evs.len())
            .unwrap_or_else(|| gto_evs.clone());

            Some(assemble_postflop_meta_matrix(
                hero_decision.hand.clone(),
                &labels,
                &gto_evs,
                &ov_evs,
                &cev_evs,
            ))
        } else {
            None
        }
    } else {
        None
    };

    let mut caveats = Vec::new();
    if off_range_preflop {
        caveats.push(
            "Hero's hand had near-zero equilibrium preflop reach; solved with 2e-4 probe weight to evaluate exact postflop EVs against Villain's equilibrium range."
                .to_string(),
        );
    }

    Ok(FactSheet {
        spot_id: canonical.spot_id.clone(),
        solve_meta: SolveMeta {
            street: canonical.street.as_str().to_string(),
            precision: precision.as_str().to_string(),
            elapsed_ms: round1(solved_root.elapsed_ms),
            iterations: solved_root.iterations,
            exploitability: solved_root.exploitability_bb100.map(|x| round3(x as f64)),
            exploitability_unit: "bb_per_100".to_string(),
            confidence_tier,
            caveats,
        },
        table_dynamics,
        hero_decision,
        range_context,
        simplification_candidates,
        contrastive_diffs: ContrastiveDiffs {
            vs_chipev,
            vs_static_icm: None,
        },
        meta_payoff_matrix,
    })
}

fn solve_postflop_target(
    street_start_state: &HunlState,
    street_start_belief: &BeliefState,
    street_actions: &[HunlAction],
    hero_seat: Seat,
    cfg: &SubgameConfig,
    precision: Precision,
) -> Result<
    (
        pokedr_agent::SolvedSubgameRoot,
        Option<pokedr_agent::FlopGamePlan>,
        Option<pokedr_agent::TurnGamePlan>,
        Option<pokedr_core::IcmConfig>,
    ),
    String,
> {
    let pub_st = street_start_state.to_postflop_public_state()?;
    let icm_cfg = if let Some(ref icm_spec) = cfg.icm {
        Some(icm_spec.build_icm_config(pub_st.pot, pub_st.oop_stack, pub_st.ip_stack)?)
    } else {
        None
    };

    let (oop_r, ip_r) = (
        street_start_belief.to_range_spec(
            Seat::Bb,
            &street_start_state.board,
            cfg.min_relative_weight,
            None,
            None,
        ),
        street_start_belief.to_range_spec(
            Seat::Sb,
            &street_start_state.board,
            cfg.min_relative_weight,
            None,
            None,
        ),
    );

    let flop_plan = if pub_st.street == Street::Flop {
        if let Some(ref critic) = cfg.flop_sizing_prior_net {
            critic
                .propose_flop_plan(
                    &pub_st,
                    &oop_r,
                    &ip_r,
                    hero_seat.postflop_player(),
                    icm_cfg.as_ref(),
                    cfg.rake,
                    cfg.flop_game_plan_config.max_raises,
                )
                .ok()
        } else {
            None
        }
    } else {
        None
    };

    let turn_plan = if pub_st.street == Street::Turn {
        if let Some(ref critic) = cfg.turn_sizing_prior_net {
            critic
                .propose_turn_plan(
                    &pub_st,
                    &oop_r,
                    &ip_r,
                    hero_seat.postflop_player(),
                    icm_cfg.as_ref(),
                    cfg.rake,
                    cfg.turn_game_plan_config.max_raises,
                )
                .ok()
        } else {
            None
        }
    } else {
        None
    };

    let (fi, ti, ri) = precision.postflop_fixed_iters();
    let (fb, tb, rb) = precision.postflop_budgets_ms();
    let mut local_cfg = cfg.clone();
    local_cfg.flop_iterations = fi;
    local_cfg.turn_iterations = ti;
    local_cfg.river_iterations = ri;
    local_cfg.flop_budget_ms = fb;
    local_cfg.turn_budget_ms = tb;
    local_cfg.river_budget_ms = rb;
    local_cfg.decision_budget_ms = fb.max(tb).max(rb) * 2;
    local_cfg.target_exploitability_pot_frac = Some(precision.postflop_target_pot_fracs());

    let solved_tree = solve_street_anchored_subgame_with_plan_and_deadline(
        street_start_state,
        street_start_belief,
        street_actions,
        Some(hero_seat),
        None,
        &local_cfg,
        None,
        false,
        false,
        None,
        flop_plan.as_ref(),
        turn_plan.as_ref(),
        0,
        None,
    )?;

    let step = solved_tree
        .path_steps
        .get(street_actions.len())
        .or_else(|| solved_tree.path_steps.last())
        .ok_or_else(|| "postflop solver returned empty path_steps".to_string())?;
    let mut root = step.to_solved_root(
        solved_tree.street,
        pub_st.pot,
        solved_tree.iterations,
        solved_tree.elapsed_ms,
        solved_tree.exploitability_bb100,
    );

    // Populate exact posterior OOP/IP combos & reaches at the target node even when
    // `compute_exploitability == false` (so equity, draw, and blocker anatomy are always exact!).
    if root.oop_combos.is_empty() || root.ip_combos.is_empty() {
        let mut target_belief = street_start_belief.clone();
        let mut replay_st = street_start_state.clone();
        for (idx, &act) in street_actions.iter().enumerate() {
            if let Some(ps) = solved_tree.path_steps.get(idx) {
                let probs = ps.combo_probs_for_observed_action(act);
                target_belief.update_with_combo_probs_on_board(
                    replay_st.to_act,
                    Some(&replay_st.board),
                    &ps.combos,
                    &probs,
                    0.0,
                );
            }
            let _ = replay_st.apply_action(act);
        }
        let oop_spec = target_belief.to_range_spec(
            Seat::Bb,
            &replay_st.board,
            cfg.min_relative_weight,
            None,
            None,
        );
        let ip_spec = target_belief.to_range_spec(
            Seat::Sb,
            &replay_st.board,
            cfg.min_relative_weight,
            None,
            None,
        );
        root.oop_combos = oop_spec.combos().to_vec();
        root.diag_oop_reach = root.oop_combos.iter().map(|c| c.weight).collect();
        root.ip_combos = ip_spec.combos().to_vec();
        root.diag_ip_reach = root.ip_combos.iter().map(|c| c.weight).collect();
    }

    Ok((root, flop_plan, turn_plan, icm_cfg))
}

fn parse_street_actions(
    start_state: &HunlState,
    inputs: &[&PostflopActionInput],
    orig_bb: u32,
) -> Result<Vec<HunlAction>, String> {
    let norm_bb = start_state.big_blind.max(1);
    let chip_scale = norm_bb as f64 / orig_bb.max(1) as f64;
    let mut st = start_state.clone();
    let mut out = Vec::with_capacity(inputs.len());
    for inp in inputs {
        let s = inp.action.trim().to_ascii_lowercase();
        let act = if s == "k" || s == "x" || s.starts_with("check") {
            HunlAction::Check
        } else if s == "c" || s.starts_with("call") {
            HunlAction::Call
        } else if s == "f" || s.starts_with("fold") {
            HunlAction::Fold
        } else if s.contains("allin") || s.contains("all-in") || s.contains("jam") || s.contains("shove") {
            HunlAction::BetTo(st.max_street_commit(st.to_act))
        } else {
            let amt = if let Some(ch) = inp.amount_chips {
                (ch as f64 * chip_scale).round() as u32
            } else if let Some(b) = inp.amount_bb {
                (b * norm_bb as f64).round() as u32
            } else if let Some(pct) = inp.amount_pct_pot {
                let frac = if pct > 5.0 { pct / 100.0 } else { pct };
                (frac * st.pot as f64).round() as u32
            } else {
                // Default 50% pot bet
                (0.5 * st.pot as f64).round() as u32
            };
            st.clamp_action(HunlAction::BetTo(amt.max(1)))
        };
        st.apply_action(act)?;
        out.push(act);
    }
    Ok(out)
}

fn advance_street_belief(
    state: &mut HunlState,
    belief: &mut BeliefState,
    actions: &[HunlAction],
    cfg: &SubgameConfig,
    iters: u32,
) -> Result<(), String> {
    if actions.is_empty() {
        return Ok(());
    }
    let solved = solve_street_anchored_subgame_with_plan_and_deadline(
        state,
        belief,
        actions,
        None,
        None,
        cfg,
        Some(iters),
        false,
        false,
        None,
        None,
        None,
        0,
        None,
    )?;
    for (idx, &act) in actions.iter().enumerate() {
        if let Some(step) = solved.path_steps.get(idx) {
            let probs = step.combo_probs_for_observed_action(act);
            belief.update_with_combo_probs_on_board(
                state.to_act,
                Some(&state.board),
                &step.combos,
                &probs,
                0.0,
            );
        }
        state.apply_action(act)?;
    }
    Ok(())
}

fn compute_postflop_anatomy_features(
    target_state: &HunlState,
    solved_root: &pokedr_agent::SolvedSubgameRoot,
    hero_is_oop: bool,
    hero_cards: (Card, Card),
) -> Result<(pokedr_agent::ExactEquityFeatures, Option<Arc<FlopDrawTable>>), String> {
    let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
    let oop_sum: f32 = solved_root.diag_oop_reach.iter().sum();
    let ip_sum: f32 = solved_root.diag_ip_reach.iter().sum();
    for (i, cw) in solved_root.oop_combos.iter().enumerate() {
        if let Some(k) = combo_index_1326(cw.first, cw.second) {
            let w = solved_root.diag_oop_reach.get(i).copied().unwrap_or(cw.weight);
            oop_norm[k] = if oop_sum > 1e-9 { w / oop_sum } else { cw.weight };
        }
    }
    for (i, cw) in solved_root.ip_combos.iter().enumerate() {
        if let Some(k) = combo_index_1326(cw.first, cw.second) {
            let w = solved_root.diag_ip_reach.get(i).copied().unwrap_or(cw.weight);
            ip_norm[k] = if ip_sum > 1e-9 { w / ip_sum } else { cw.weight };
        }
    }
    // Always guarantee exact equity evaluation for Hero's concrete hand even if its reach was 0.
    if let Some(hk) = combo_index_1326(hero_cards.0, hero_cards.1) {
        if hero_is_oop {
            if oop_norm[hk] <= 1e-9 {
                oop_norm[hk] = 1e-6;
            }
        } else if ip_norm[hk] <= 1e-9 {
            ip_norm[hk] = 1e-6;
        }
    }
    let eq = compute_exact_equity_features(&target_state.board, &oop_norm, &ip_norm)?;
    let draws = if target_state.board.cards().len() == 3 {
        Some(cached_flop_draw_table(&target_state.board))
    } else {
        None
    };
    Ok((eq, draws))
}

fn extract_postflop_facts(
    canonical: &CanonicalSpot,
    cached: &CachedPostflopSolve,
    hero_action_raw: Option<&str>,
) -> Result<
    (
        HeroDecision,
        RangeContext,
        Vec<SimplificationCandidate>,
        BTreeMap<String, f64>,
        BTreeMap<String, f64>,
    ),
    String,
> {
    let root = &cached.solved_root;
    let st = &cached.target_state;
    let to_call = st.to_call();
    let max_to = st.max_street_commit(st.to_act);
    let n_acts = root.actions.len();
    let n_combos = root.combos.len();

    let postflop_bb = st.big_blind.max(1);
    let action_labels: Vec<String> = root
        .actions
        .iter()
        .map(|&a| format_postflop_action(a, postflop_bb, st.pot, to_call, max_to))
        .collect();

    let convert_ev = |raw_ev: f32| -> f64 {
        if let Some(ref icm) = cached.icm_cfg {
            let base = if cached.hero_is_oop {
                icm.oop_baseline
            } else {
                icm.ip_baseline
            };
            canonical
                .preset
                .postflop_icm_ev_to_rp(raw_ev as f64, icm.utility_scale, base)
        } else {
            raw_ev as f64 / postflop_bb as f64
        }
    };
    let convert_loss = |raw_diff: f32| -> f64 {
        if let Some(ref icm) = cached.icm_cfg {
            canonical
                .preset
                .postflop_icm_loss_to_pt(raw_diff as f64, icm.utility_scale)
        } else {
            (raw_diff as f64 / postflop_bb as f64).max(0.0)
        }
    };

    let hero_probs =
        root.action_probs_for_hand_on_board(Some(&st.board), canonical.hero_cards.0, canonical.hero_cards.1);
    let hero_raw_evs = root.action_evs_for_hand(canonical.hero_cards.0, canonical.hero_cards.1);

    let hero_k = combo_index_1326(canonical.hero_cards.0, canonical.hero_cards.1).unwrap_or(0);
    let hero_eq = if cached.hero_is_oop {
        cached.eq_features.eq_oop[hero_k] as f64
    } else {
        cached.eq_features.eq_ip[hero_k] as f64
    };
    let hero_eq6 = if cached.hero_is_oop {
        cached.eq_features.eq6_oop[hero_k] as f64
    } else {
        cached.eq_features.eq6_ip[hero_k] as f64
    };
    let hero_vol = if cached.hero_is_oop {
        cached.eq_features.std_oop[hero_k] as f64
    } else {
        cached.eq_features.std_ip[hero_k] as f64
    };
    let hero_nut = if cached.hero_is_oop {
        cached.eq_features.nut_oop[hero_k] as f64
    } else {
        cached.eq_features.nut_ip[hero_k] as f64
    };
    let hero_tie = if cached.hero_is_oop {
        cached.eq_features.p_tie_oop[hero_k] as f64
    } else {
        cached.eq_features.p_tie_ip[hero_k] as f64
    };

    let best_raw = hero_raw_evs
        .iter()
        .map(|&(_, e)| e)
        .fold(f32::NEG_INFINITY, f32::max);
    let best_idx = hero_raw_evs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.total_cmp(&b.1.1))
        .map(|(i, _)| i)
        .unwrap_or_else(|| {
            hero_probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.1.total_cmp(&b.1.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        });

    let mut action_rows = Vec::with_capacity(n_acts);
    let mut hero_freqs_map = BTreeMap::new();
    for a in 0..n_acts {
        let p = hero_probs.get(a).map(|x| x.1 as f64).unwrap_or(0.0);
        let raw_e = hero_raw_evs.get(a).map(|x| x.1).unwrap_or(0.0);
        let rp_ev = convert_ev(raw_e);
        let loss = if best_raw.is_finite() {
            convert_loss(best_raw - raw_e)
        } else {
            0.0
        };
        hero_freqs_map.insert(action_labels[a].clone(), round4(p));
        action_rows.push(ActionEvalRow {
            action: action_labels[a].clone(),
            freq: round4(p),
            rp_ev: round3(rp_ev),
            rp_std: None,
            ev_loss_pt: round3(loss),
            decomp: ActionDecomposition::Postflop {
                showdown_eq: round4(hero_eq),
                eq6_draw_gap: round4(hero_eq - hero_eq6),
                volatility: round4(hero_vol),
                nut_prob: round4(hero_nut),
                p_tie: round4(hero_tie),
            },
        });
    }

    let (chosen_action, ev_loss_pt, severity) = if let Some(raw_act) = hero_action_raw {
        let idx = match_postflop_action_str(
            raw_act,
            &root.actions,
            postflop_bb,
            st.pot,
            to_call,
            max_to,
        )
        .ok_or_else(|| {
            format!("hero_action {raw_act:?} did not match any legal action ({action_labels:?})")
        })?;
        let loss = action_rows[idx].ev_loss_pt;
        (
            Some(action_labels[idx].clone()),
            Some(loss),
            Some(severity_from_loss_pt(loss, canonical.preset.is_chipev).to_string()),
        )
    } else {
        (None, None, None)
    };

    let hero_decision = HeroDecision {
        hand: format!("{}{}", canonical.hero_cards.0, canonical.hero_cards.1),
        hand_class: class169_label(canonical.hero_class169),
        chosen_action,
        best_action: action_labels.get(best_idx).cloned().unwrap_or_default(),
        ev_loss_pt,
        severity,
        actions: action_rows,
    };

    // Range & bucket breakdown for Hero and Villain
    let hero_reaches = if cached.hero_is_oop {
        &root.diag_oop_reach
    } else {
        &root.diag_ip_reach
    };
    let villain_combos = if cached.hero_is_oop {
        &root.ip_combos
    } else {
        &root.oop_combos
    };
    let villain_reaches = if cached.hero_is_oop {
        &root.diag_ip_reach
    } else {
        &root.diag_oop_reach
    };

    let mut combo_buckets: Vec<&'static str> = Vec::with_capacity(n_combos);
    let mut combo_w: Vec<f32> = Vec::with_capacity(n_combos);
    let mut overall_sums = vec![0.0f64; n_acts];
    let mut total_hero_w = 0.0f64;
    let mut hero_eq_sum = 0.0f64;
    let mut hero_nut_w = 0.0f64;
    let mut hero_by_bucket: BTreeMap<&'static str, (f64, Vec<f64>)> = BTreeMap::new();

    for (ci, cw) in root.combos.iter().enumerate() {
        let w = hero_reaches.get(ci).copied().unwrap_or(cw.weight).max(0.0);
        let k = combo_index_1326(cw.first, cw.second).unwrap_or(0);
        let b = classify_postflop_hand(&st.board, cw.first, cw.second, cached.flop_draws.as_deref(), k);
        combo_buckets.push(b);
        combo_w.push(w);
        if w <= 1e-8 {
            continue;
        }
        let wf = w as f64;
        total_hero_w += wf;
        let eq_c = if cached.hero_is_oop {
            cached.eq_features.eq_oop[k] as f64
        } else {
            cached.eq_features.eq_ip[k] as f64
        };
        let nut_c = if cached.hero_is_oop {
            cached.eq_features.nut_oop[k] as f64
        } else {
            cached.eq_features.nut_ip[k] as f64
        };
        hero_eq_sum += wf * eq_c;
        if nut_c >= 0.85 {
            hero_nut_w += wf;
        }
        let e = hero_by_bucket
            .entry(b)
            .or_insert_with(|| (0.0, vec![0.0; n_acts]));
        e.0 += wf;
        for a in 0..n_acts {
            let p = root.strategy.action_major[a * n_combos + ci] as f64;
            overall_sums[a] += wf * p;
            e.1[a] += wf * p;
        }
    }

    let overall_freqs: BTreeMap<String, f64> = (0..n_acts)
        .map(|a| {
            (
                action_labels[a].clone(),
                round4(overall_sums[a] / total_hero_w.max(1e-12)),
            )
        })
        .collect();

    let mut hero_buckets: Vec<BucketFreqSummary> = hero_by_bucket
        .into_iter()
        .map(|(b, (bw, sums))| {
            let mut freqs = BTreeMap::new();
            for a in 0..n_acts {
                freqs.insert(action_labels[a].clone(), round4(sums[a] / bw.max(1e-12)));
            }
            BucketFreqSummary {
                bucket: b.to_string(),
                weight_share_pct: round1(100.0 * bw / total_hero_w.max(1e-12)),
                freqs,
            }
        })
        .collect();
    hero_buckets.sort_by(|a, b| b.weight_share_pct.total_cmp(&a.weight_share_pct));

    // Villain range buckets & removal stats
    let mut vil_norm = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut vil_w_sum = 0.0f64;
    let mut vil_eq_sum = 0.0f64;
    let mut vil_nut_w = 0.0f64;
    let mut vil_buckets_raw: BTreeMap<&'static str, f64> = BTreeMap::new();
    for (ci, cw) in villain_combos.iter().enumerate() {
        let w = villain_reaches.get(ci).copied().unwrap_or(cw.weight).max(0.0);
        if w <= 1e-8 {
            continue;
        }
        let k = combo_index_1326(cw.first, cw.second).unwrap_or(0);
        vil_norm[k] = w;
        let wf = w as f64;
        vil_w_sum += wf;
        let eq_v = if cached.hero_is_oop {
            cached.eq_features.eq_ip[k] as f64
        } else {
            cached.eq_features.eq_oop[k] as f64
        };
        let nut_v = if cached.hero_is_oop {
            cached.eq_features.nut_ip[k] as f64
        } else {
            cached.eq_features.nut_oop[k] as f64
        };
        vil_eq_sum += wf * eq_v;
        if nut_v >= 0.85 {
            vil_nut_w += wf;
        }
        let b = classify_postflop_hand(&st.board, cw.first, cw.second, cached.flop_draws.as_deref(), k);
        *vil_buckets_raw.entry(b).or_insert(0.0) += wf;
    }
    if vil_w_sum > 1e-9 {
        for v in &mut vil_norm {
            *v /= vil_w_sum as f32;
        }
    }
    let vil_eq_arr = if cached.hero_is_oop {
        &cached.eq_features.eq_ip
    } else {
        &cached.eq_features.eq_oop
    };
    let vil_removal = if let Some(ref dt) = cached.flop_draws {
        OpponentRemovalStats::from_range_with_draw(
            villain_combos,
            &vil_norm,
            vil_eq_arr,
            &dt.omega_fd,
        )
    } else {
        OpponentRemovalStats::from_range(villain_combos, &vil_norm, vil_eq_arr)
    };
    let c1i = canonical.hero_cards.0.index();
    let c2i = canonical.hero_cards.1.index();
    let blocks_top10 = if vil_removal.tot_top10 > 1e-6 {
        100.0 * (vil_removal.card_top10[c1i] + vil_removal.card_top10[c2i]) as f64
            / vil_removal.tot_top10 as f64
    } else {
        0.0
    };
    let blocks_fd = if vil_removal.tot_fd > 1e-6 {
        100.0 * (vil_removal.card_fd[c1i] + vil_removal.card_fd[c2i]) as f64
            / vil_removal.tot_fd as f64
    } else {
        0.0
    };

    let villain_bucket_shares_pct: BTreeMap<String, f64> = vil_buckets_raw
        .into_iter()
        .map(|(k, v)| (k.to_string(), round1(100.0 * v / vil_w_sum.max(1e-12))))
        .collect();

    let hero_bucket = classify_postflop_hand(
        &st.board,
        canonical.hero_cards.0,
        canonical.hero_cards.1,
        cached.flop_draws.as_deref(),
        hero_k,
    );
    let mut hero_draws = Vec::new();
    if let Some(ref dt) = cached.flop_draws {
        if dt.fd_front_flag[hero_k] > 0.5 {
            hero_draws.push("FlushDraw".to_string());
        } else if dt.bdfd_rank[hero_k] > 0.05 {
            hero_draws.push("BackdoorFlushDraw".to_string());
        }
        if dt.flush_blk_rank[hero_k] > 0.7 {
            hero_draws.push("HighFlushBlocker".to_string());
        }
        if dt.str_outs_norm[hero_k] >= 0.75 {
            hero_draws.push("OESD".to_string());
        } else if dt.str_outs_norm[hero_k] >= 0.35 {
            hero_draws.push("Gutshot".to_string());
        } else if dt.bdsd_norm[hero_k] >= 0.4 {
            hero_draws.push("BackdoorStraightDraw".to_string());
        }
    }

    // Blocker / draw strategy deltas across aggressive actions
    let aggr_acts: Vec<bool> = root
        .actions
        .iter()
        .map(|a| matches!(a, HunlAction::BetTo(_)))
        .collect();
    let mut blocker_deltas = Vec::new();
    if let Some(ref dt) = cached.flop_draws {
        for (feat_name, pred) in [
            ("FlushDraw", &dt.fd_front_flag as &[f32; NUM_PRIVATE_COMBOS]),
            ("BackdoorFD", &dt.bdfd_rank as &[f32; NUM_PRIVATE_COMBOS]),
            ("NutFlushBlocker", &dt.flush_blk_rank as &[f32; NUM_PRIVATE_COMBOS]),
            ("StraightDraw", &dt.str_outs_norm as &[f32; NUM_PRIVATE_COMBOS]),
        ] {
            let (mut w_on, mut ag_on, mut w_off, mut ag_off) = (0.0, 0.0, 0.0, 0.0);
            for (ci, cw) in root.combos.iter().enumerate() {
                let w = combo_w[ci] as f64;
                if w <= 1e-8 {
                    continue;
                }
                let k = combo_index_1326(cw.first, cw.second).unwrap_or(0);
                let ag: f64 = (0..n_acts)
                    .filter(|&a| aggr_acts[a])
                    .map(|a| root.strategy.action_major[a * n_combos + ci] as f64)
                    .sum();
                if pred[k] > 0.35 {
                    w_on += w;
                    ag_on += w * ag;
                } else {
                    w_off += w;
                    ag_off += w * ag;
                }
            }
            if w_on > 1e-6 && w_off > 1e-6 {
                let f_on = ag_on / w_on;
                let f_off = ag_off / w_off;
                blocker_deltas.push(BlockerDeltaRow {
                    feature: feat_name.to_string(),
                    with_feature_aggressive_freq: round4(f_on),
                    without_feature_aggressive_freq: round4(f_off),
                    delta_pct: round1(100.0 * (f_on - f_off)),
                });
            }
        }
    }

    let game_plan = if let Some(ref fp) = cached.flop_plan {
        Some(GamePlanSummary {
            selected_name: fp.name.clone(),
            scout_ms: round2(fp.scout_ms),
            candidates: fp
                .candidate_scores
                .iter()
                .take(5)
                .map(|(name, ev_pot, leaves, score)| GamePlanCandidateRow {
                    name: name.clone(),
                    ev_pot: round4(*ev_pot as f64),
                    leaves: *leaves,
                    score: round4(*score as f64),
                })
                .collect(),
        })
    } else {
        cached.turn_plan.as_ref().map(|tp| GamePlanSummary {
            selected_name: tp.name.clone(),
            scout_ms: round2(tp.scout_ms),
            candidates: tp
                .candidate_scores
                .iter()
                .take(5)
                .map(|(name, ev_pot, leaves, score)| GamePlanCandidateRow {
                    name: name.clone(),
                    ev_pot: round4(*ev_pot as f64),
                    leaves: *leaves,
                    score: round4(*score as f64),
                })
                .collect(),
        })
    };

    let mut ev_pt_action_major = vec![0.0f64; n_acts * n_combos];
    if let Some(ref aevs) = root.node_action_evs {
        for (i, &v) in aevs.iter().enumerate().take(ev_pt_action_major.len()) {
            ev_pt_action_major[i] = convert_ev(v);
        }
    }
    let simplifications = postflop_simplification_candidates(
        &action_labels,
        &combo_buckets,
        &combo_w,
        &root.strategy.action_major,
        &ev_pt_action_major,
        hero_bucket,
    );

    let range_context = RangeContext::Postflop {
        board: st.board.cards().iter().map(|c| c.to_string()).collect(),
        overall_freqs: overall_freqs.clone(),
        hero_range_eq: round4(hero_eq_sum / total_hero_w.max(1e-12)),
        villain_range_eq: round4(vil_eq_sum / vil_w_sum.max(1e-12)),
        hero_nut_share_pct: round1(100.0 * hero_nut_w / total_hero_w.max(1e-12)),
        villain_nut_share_pct: round1(100.0 * vil_nut_w / vil_w_sum.max(1e-12)),
        hero_buckets,
        villain_bucket_shares_pct,
        hero_hand_anatomy: PostflopHandAnatomy {
            bucket: hero_bucket.to_string(),
            eq: round4(hero_eq),
            eq6_draw_gap: round4(hero_eq - hero_eq6),
            volatility: round4(hero_vol),
            nut_prob: round4(hero_nut),
            p_tie: round4(hero_tie),
            draws: hero_draws,
            blocks_villain_top10_pct: round1(blocks_top10),
            blocks_villain_fd_pct: round1(blocks_fd),
        },
        blocker_deltas,
        game_plan,
    };

    Ok((
        hero_decision,
        range_context,
        simplifications,
        hero_freqs_map,
        overall_freqs,
    ))
}

fn build_postflop_chipev_diff(
    canonical: &CanonicalSpot,
    st: &HunlState,
    cev_root: &pokedr_agent::SolvedSubgameRoot,
    base_hero_freqs: &BTreeMap<String, f64>,
    base_overall: &BTreeMap<String, f64>,
) -> ContrastiveDiffEntry {
    let to_call = st.to_call();
    let max_to = st.max_street_commit(st.to_act);
    let labels: Vec<String> = cev_root
        .actions
        .iter()
        .map(|&a| format_postflop_action(a, st.big_blind.max(1), st.pot, to_call, max_to))
        .collect();
    let probs = cev_root.action_probs_for_hand_on_board(
        Some(&st.board),
        canonical.hero_cards.0,
        canonical.hero_cards.1,
    );
    let evs = cev_root.action_evs_for_hand(canonical.hero_cards.0, canonical.hero_cards.1);
    let best_idx = evs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.total_cmp(&b.1.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut alt_hero = BTreeMap::new();
    for (i, label) in labels.iter().enumerate() {
        alt_hero.insert(label.clone(), round4(probs.get(i).map(|x| x.1 as f64).unwrap_or(0.0)));
    }
    let n_combos = cev_root.combos.len();
    let mut alt_overall = BTreeMap::new();
    let w_sum: f64 = cev_root.combos.iter().map(|c| c.weight as f64).sum::<f64>().max(1e-12);
    for (a, label) in labels.iter().enumerate() {
        let s: f64 = cev_root
            .combos
            .iter()
            .enumerate()
            .map(|(ci, cw)| cw.weight as f64 * cev_root.strategy.action_major[a * n_combos + ci] as f64)
            .sum();
        alt_overall.insert(label.clone(), round4(s / w_sum));
    }
    let mut hero_deltas = BTreeMap::new();
    let mut range_deltas = BTreeMap::new();
    for k in base_hero_freqs.keys().chain(alt_hero.keys()) {
        hero_deltas.insert(
            k.clone(),
            round4(base_hero_freqs.get(k).copied().unwrap_or(0.0) - alt_hero.get(k).copied().unwrap_or(0.0)),
        );
    }
    for k in base_overall.keys().chain(alt_overall.keys()) {
        range_deltas.insert(
            k.clone(),
            round4(base_overall.get(k).copied().unwrap_or(0.0) - alt_overall.get(k).copied().unwrap_or(0.0)),
        );
    }
    ContrastiveDiffEntry {
        baseline_label: "chipev".to_string(),
        hero_best_action: labels.get(best_idx).cloned().unwrap_or_default(),
        hero_freqs: alt_hero,
        hero_freq_deltas: hero_deltas,
        overall_range_deltas: range_deltas,
    }
}

/// Classify a concrete 2-card holding on a concrete 3..5-card board into a human-readable category.
pub(crate) fn classify_postflop_hand(
    board: &Board,
    c1: Card,
    c2: Card,
    flop_draws: Option<&FlopDrawTable>,
    combo_k: usize,
) -> &'static str {
    let mut all = Vec::with_capacity(board.cards().len() + 2);
    all.extend_from_slice(board.cards());
    all.push(c1);
    all.push(c2);

    let mut rank_cnt = [0u8; 13];
    let mut suit_cnt = [0u8; 4];
    let mut board_ranks = Vec::with_capacity(board.cards().len());
    for &c in board.cards() {
        board_ranks.push(c.rank.index());
    }
    board_ranks.sort_unstable_by(|a, b| b.cmp(a));
    for &c in &all {
        rank_cnt[c.rank.index()] += 1;
        suit_cnt[c.suit.index()] += 1;
    }

    let is_flush = suit_cnt.iter().any(|&x| x >= 5);
    let is_straight = has_straight(&rank_cnt);
    let mut quads = false;
    let mut trips = 0u8;
    let mut pairs = 0u8;
    let mut pair_ranks = Vec::new();
    for (r, &cnt) in rank_cnt.iter().enumerate() {
        if cnt == 4 {
            quads = true;
        } else if cnt == 3 {
            trips += 1;
        } else if cnt == 2 {
            pairs += 1;
            pair_ranks.push(r);
        }
    }

    // Count only pairs involving Hero's hole cards
    let r1 = c1.rank.index();
    let r2 = c2.rank.index();
    let is_pocket_pair = r1 == r2;
    let hero_hits_board = board_ranks.contains(&r1) || board_ranks.contains(&r2);

    if quads || (trips >= 1 && pairs >= 1) || trips >= 2 || is_flush || is_straight {
        return "Monsters_Straight_Flush_FullHouse";
    }
    if trips == 1 {
        return "Sets_Trips";
    }
    if pairs >= 2 && (hero_hits_board || is_pocket_pair) {
        // Distinguish real two-pair vs board-pair + pocket pair
        let board_has_pair = board_ranks.windows(2).any(|w| w[0] == w[1]);
        if !board_has_pair || (board_ranks.contains(&r1) && board_ranks.contains(&r2)) {
            return "TwoPair";
        }
    }

    let top_board = board_ranks.first().copied().unwrap_or(0);
    let second_board = board_ranks.get(1).copied().unwrap_or(0);
    if is_pocket_pair {
        if r1 > top_board {
            return "Overpair";
        } else if r1 > second_board {
            return "Mid_Pair";
        } else {
            return "Underpair_LowPair";
        }
    }
    if board_ranks.contains(&r1) || board_ranks.contains(&r2) {
        let (hit_r, kicker_r) = if board_ranks.contains(&r1) && !board_ranks.contains(&r2) {
            (r1, r2)
        } else if board_ranks.contains(&r2) && !board_ranks.contains(&r1) {
            (r2, r1)
        } else {
            (r1.max(r2), r1.min(r2))
        };
        if hit_r == top_board {
            if kicker_r >= 9 {
                return "TopPair_Strong";
            } else {
                return "TopPair_Weak";
            }
        } else if hit_r == second_board {
            return "Mid_Pair";
        } else {
            return "Underpair_LowPair";
        }
    }

    // Unpaired draws vs Air
    if let Some(dt) = flop_draws {
        if dt.fd_front_flag[combo_k] > 0.5 || dt.str_outs_norm[combo_k] >= 0.75 {
            return "Strong_Draw";
        }
        if dt.str_outs_norm[combo_k] >= 0.35 || dt.bdfd_rank[combo_k] > 0.05 {
            return "Weak_Backdoor_Draw";
        }
    } else if board.cards().len() == 4 {
        let has_fd = suit_cnt.iter().any(|&x| x == 4);
        if has_fd {
            return "Strong_Draw";
        }
    }
    if r1.max(r2) == 12 {
        "Ace_High_Air"
    } else {
        "Air"
    }
}

fn has_straight(rank_cnt: &[u8; 13]) -> bool {
    let mut run = 0u8;
    for &cnt in rank_cnt {
        if cnt > 0 {
            run += 1;
            if run >= 5 {
                return true;
            }
        } else {
            run = 0;
        }
    }
    // Wheel A-2-3-4-5
    rank_cnt[12] > 0 && rank_cnt[0] > 0 && rank_cnt[1] > 0 && rank_cnt[2] > 0 && rank_cnt[3] > 0
}

// ---------------------------------------------------------------------------
// <1ms Cached Tree Inspection (`coach_inspect`)
// ---------------------------------------------------------------------------

pub fn inspect_cached_spot(
    rt: &CoachRuntime,
    spot_id: &str,
    query: &InspectQuery,
) -> Result<serde_json::Value, String> {
    let cached = rt.get_cached_solve(spot_id).ok_or_else(|| {
        format!("spot_id {spot_id:?} is not in RAM cache; run `coach_analyze` first")
    })?;

    match query.kind.trim().to_ascii_lowercase().as_str() {
        "hand" => {
            let hand_str = query
                .hand
                .as_deref()
                .ok_or_else(|| "`hand` is required when query.kind == 'hand'".to_string())?;
            if let Some(ref mw) = cached.multiway_postflop {
                crate::multiway_postflop::inspect_multiway_postflop_hand(
                    &cached.canonical,
                    mw,
                    spot_id,
                    hand_str,
                )
            } else if let Some(ref pf) = cached.postflop {
                let (c1, c2) = parse_hero_hand(hand_str, Some(&pf.target_state.board))?;
                let st = &pf.target_state;
                let to_call = st.to_call();
                let max_to = st.max_street_commit(st.to_act);
                let probs = pf
                    .solved_root
                    .action_probs_for_hand_on_board(Some(&st.board), c1, c2);
                let raw_evs = pf.solved_root.action_evs_for_hand(c1, c2);
                let postflop_bb = st.big_blind.max(1);
                let mut rows = Vec::new();
                for (i, &act) in pf.solved_root.actions.iter().enumerate() {
                    let label = format_postflop_action(act, postflop_bb, st.pot, to_call, max_to);
                    let rp_ev = raw_evs.get(i).map(|&(_, e)| {
                        if let Some(ref icm) = pf.icm_cfg {
                            let base = if pf.hero_is_oop { icm.oop_baseline } else { icm.ip_baseline };
                            cached.canonical.preset.postflop_icm_ev_to_rp(e as f64, icm.utility_scale, base)
                        } else {
                            e as f64 / postflop_bb as f64
                        }
                    });
                    rows.push(serde_json::json!({
                        "action": label,
                        "freq": round4(probs.get(i).map(|x| x.1 as f64).unwrap_or(0.0)),
                        "rp_ev": rp_ev.map(round3),
                    }));
                }
                Ok(serde_json::json!({
                    "spot_id": spot_id,
                    "street": cached.canonical.street.as_str(),
                    "hand": format!("{c1}{c2}"),
                    "actions": rows,
                }))
            } else if let (Some(sol), Some(key)) = (&cached.preflop_solution, &cached.preflop_node_key) {
                let sol_bb = sol.spot.big_blind.max(1);
                let target_key = query.node_key.as_deref().unwrap_or(key.as_str());
                let dec = sol
                    .decision(target_key)
                    .ok_or_else(|| format!("node_key {target_key:?} not found in cached preflop tree"))?;
                let c = parse_class169_label(hand_str)?;
                let best_u = (0..dec.actions.len())
                    .map(|a| dec.action_ev_169[a * NUM_CLASSES_169 + c])
                    .fold(f64::NEG_INFINITY, f64::max);
                let rows: Vec<_> = (0..dec.actions.len())
                    .map(|a| {
                        let u = dec.action_ev_169[a * NUM_CLASSES_169 + c];
                        serde_json::json!({
                            "action": format_mtt_action(dec.actions[a], sol_bb),
                            "freq": round4(dec.action_probs[a * NUM_CLASSES_169 + c] as f64),
                            "rp_ev": round3(cached.canonical.preset.preflop_u_to_rp(u)),
                            "ev_loss_pt": round3((best_u - u).max(0.0)),
                            "fold_all_prob": round4(dec.action_fold_all_prob_169[a * NUM_CLASSES_169 + c] as f64),
                            "bust_prob": round4(dec.action_bust_prob_169[a * NUM_CLASSES_169 + c] as f64),
                        })
                    })
                    .collect();
                Ok(serde_json::json!({
                    "spot_id": spot_id,
                    "node_key": target_key,
                    "seat": dec.seat_name,
                    "hand_class": class169_label(c),
                    "actions": rows,
                }))
            } else {
                Err("cached solve has no preflop or postflop payload".to_string())
            }
        }
        "class_grid" => {
            let sol = cached
                .preflop_solution
                .as_ref()
                .ok_or_else(|| "class_grid requires a preflop solution".to_string())?;
            let sol_bb = sol.spot.big_blind.max(1);
            let key = query
                .node_key
                .as_deref()
                .or(cached.preflop_node_key.as_deref())
                .unwrap_or("");
            let dec = sol
                .decision(key)
                .ok_or_else(|| format!("node_key {key:?} not found"))?;
            let mut by_action = BTreeMap::new();
            for (a_idx, &ma) in dec.actions.iter().enumerate() {
                let mut pure_or_primary = Vec::new();
                let mut mixed = Vec::new();
                for c in 0..NUM_CLASSES_169 {
                    if dec.seat_reach_169[c] <= 1e-4 {
                        continue;
                    }
                    let p = dec.action_probs[a_idx * NUM_CLASSES_169 + c];
                    if p >= 0.75 {
                        pure_or_primary.push(class169_label(c));
                    } else if p >= 0.20 {
                        mixed.push(format!("{}({:.0}%)", class169_label(c), p * 100.0));
                    }
                }
                by_action.insert(
                    format_mtt_action(ma, sol_bb),
                    serde_json::json!({
                        "overall_freq": round4(dec.action_freqs[a_idx]),
                        "primary_ge_75pct": pure_or_primary,
                        "mixed_20_75pct": mixed,
                    }),
                );
            }
            Ok(serde_json::json!({
                "spot_id": spot_id,
                "node_key": key,
                "seat": dec.seat_name,
                "reach_pct": round2(dec.reach_prob * 100.0),
                "by_action": by_action,
            }))
        }
        "child_node" => {
            let sol = cached
                .preflop_solution
                .as_ref()
                .ok_or_else(|| "child_node inspection requires a preflop solution".to_string())?;
            let sol_bb = sol.spot.big_blind.max(1);
            let target_key = match (query.node_key.as_deref(), query.action_taken.as_deref()) {
                (Some(base_key), Some(act_str)) => {
                    let base_dec = sol
                        .decision(base_key)
                        .ok_or_else(|| format!("base node {base_key:?} missing"))?;
                    let a_idx = match_preflop_action_str(act_str, &base_dec.actions, sol_bb)
                        .ok_or_else(|| format!("action_taken {act_str:?} not matched"))?;
                    let tag = base_dec.actions[a_idx].short_tag();
                    if base_key.is_empty() {
                        tag
                    } else {
                        format!("{base_key}-{tag}")
                    }
                }
                (Some(nk), None) => nk.to_string(),
                (None, Some(act_str)) => {
                    let base_key = cached
                        .preflop_node_key
                        .as_deref()
                        .ok_or_else(|| "cached spot has no preflop_node_key".to_string())?;
                    let base_dec = sol
                        .decision(base_key)
                        .ok_or_else(|| format!("base node {base_key:?} missing"))?;
                    let a_idx = match_preflop_action_str(act_str, &base_dec.actions, sol_bb)
                        .ok_or_else(|| format!("action_taken {act_str:?} not matched"))?;
                    let tag = base_dec.actions[a_idx].short_tag();
                    if base_key.is_empty() {
                        tag
                    } else {
                        format!("{base_key}-{tag}")
                    }
                }
                (None, None) => return Err("provide either `node_key` or `action_taken`".to_string()),
            };
            let dec = sol.decision(&target_key).ok_or_else(|| {
                let sample: Vec<&str> = sol.decisions.iter().take(12).map(|d| d.key.as_str()).collect();
                format!("node_key {target_key:?} is terminal or missing (sample keys: {sample:?})")
            })?;
            Ok(serde_json::json!({
                "spot_id": spot_id,
                "node_key": target_key,
                "seat": dec.seat_name,
                "reach_pct": round2(dec.reach_prob * 100.0),
                "overall_freqs": preflop_overall_freqs_map(dec, sol_bb),
                "category_buckets": build_preflop_category_buckets(dec, sol_bb),
            }))
        }
        "bucket_detail" => {
            let target = query
                .bucket
                .as_deref()
                .ok_or_else(|| "`bucket` is required when query.kind == 'bucket_detail'".to_string())?;
            if let Some(ref mw) = cached.multiway_postflop {
                Ok(crate::multiway_postflop::inspect_multiway_postflop_bucket(
                    mw,
                    spot_id,
                    target,
                ))
            } else if let Some(ref pf) = cached.postflop {
                let root = &pf.solved_root;
                let st = &pf.target_state;
                let to_call = st.to_call();
                let max_to = st.max_street_commit(st.to_act);
                let labels: Vec<String> = root
                    .actions
                    .iter()
                    .map(|&a| format_postflop_action(a, st.big_blind.max(1), st.pot, to_call, max_to))
                    .collect();
                let n_combos = root.combos.len();
                let mut rows = Vec::new();
                for (ci, cw) in root.combos.iter().enumerate() {
                    let k = combo_index_1326(cw.first, cw.second).unwrap_or(0);
                    let b = classify_postflop_hand(&st.board, cw.first, cw.second, pf.flop_draws.as_deref(), k);
                    if !b.eq_ignore_ascii_case(target) {
                        continue;
                    }
                    let mut freqs = BTreeMap::new();
                    for (a, l) in labels.iter().enumerate() {
                        freqs.insert(l.clone(), round4(root.strategy.action_major[a * n_combos + ci] as f64));
                    }
                    rows.push(serde_json::json!({
                        "combo": format!("{}{}", cw.first, cw.second),
                        "freqs": freqs,
                    }));
                    if rows.len() >= 24 {
                        break;
                    }
                }
                Ok(serde_json::json!({
                    "spot_id": spot_id,
                    "bucket": target,
                    "sample_combos": rows,
                }))
            } else if let (Some(sol), Some(key)) = (&cached.preflop_solution, &cached.preflop_node_key) {
                let sol_bb = sol.spot.big_blind.max(1);
                let dec = sol.decision(key).ok_or_else(|| "base preflop node missing".to_string())?;
                let mut rows = Vec::new();
                for c in 0..NUM_CLASSES_169 {
                    if !preflop_bucket_name(c).eq_ignore_ascii_case(target) {
                        continue;
                    }
                    let mut freqs = BTreeMap::new();
                    for (a, &ma) in dec.actions.iter().enumerate() {
                        freqs.insert(
                            format_mtt_action(ma, sol_bb),
                            round4(dec.action_probs[a * NUM_CLASSES_169 + c] as f64),
                        );
                    }
                    rows.push(serde_json::json!({
                        "class": class169_label(c),
                        "reach": round4(dec.seat_reach_169[c] as f64),
                        "freqs": freqs,
                    }));
                }
                Ok(serde_json::json!({
                    "spot_id": spot_id,
                    "bucket": target,
                    "classes": rows,
                }))
            } else {
                Err("cached solve has no payload".to_string())
            }
        }
        other => Err(format!(
            "unknown inspect query kind {other:?} (expected hand, class_grid, bucket_detail, child_node)"
        )),
    }
}

// ---------------------------------------------------------------------------
// What-If Comparison (`coach_compare`)
// ---------------------------------------------------------------------------

pub fn compare_spots(
    rt: &CoachRuntime,
    base_spot_id: &str,
    overrides: &CompareOverrides,
    precision: Precision,
) -> Result<serde_json::Value, String> {
    let base_canonical = resolve_canonical_spot(rt, Some(base_spot_id), None)?;
    let base_fs = analyze_spot(
        rt,
        &AnalyzeRequest {
            spot_id: Some(base_spot_id.to_string()),
            spot: None,
            hero_action: None,
            precision,
            include_chipev_diff: false,
            include_static_icm_diff: "never".to_string(),
            include_meta_matrix: false,
        },
    )?;

    let mut var_input = base_canonical.input.clone();
    if let Some(ref p) = overrides.preset {
        var_input.preset = p.clone();
        var_input.custom_payouts = None;
    }
    if let Some(fgs) = overrides.fgs_depth {
        var_input.table.fgs_depth = Some(fgs);
    }
    if let Some(ref sbb) = overrides.stacks_bb {
        var_input.table.stacks_bb = Some(sbb.clone());
        var_input.table.stacks = None;
    }
    if let Some(limp) = overrides.allow_any_seat_limp {
        var_input.table.allow_any_seat_limp = Some(limp);
    }
    if overrides.max_flop_players.is_some() {
        var_input.table.max_flop_players = overrides.max_flop_players;
    }
    if overrides.rake_rate.is_some() {
        var_input.table.rake_rate = overrides.rake_rate;
    }
    if overrides.rake_cap_bb.is_some() {
        var_input.table.rake_cap_bb = overrides.rake_cap_bb;
    }
    if overrides.no_flop_no_drop.is_some() {
        var_input.table.no_flop_no_drop = overrides.no_flop_no_drop;
    }
    if let Some(ref h) = overrides.hero_hand {
        var_input.hero.hand = h.clone();
    }
    if let Some(ref s) = overrides.hero_seat {
        var_input.hero.seat = s.clone();
    }
    if let Some(ref b) = overrides.board {
        if let Some(ref mut pf) = var_input.postflop {
            pf.board = b.clone();
        } else {
            return Err("cannot override `board` on a preflop spot without postflop history".to_string());
        }
    }

    let var_canon = CanonicalSpot::from_input(var_input)?;
    let var_fs = match var_canon.street {
        SpotStreet::Preflop => analyze_preflop(
            rt,
            &var_canon,
            None,
            precision,
            false,
            false,
            false,
            overrides.node_lock.as_ref(),
        )?,
        SpotStreet::Flop | SpotStreet::Turn | SpotStreet::River => analyze_postflop(
            rt,
            &var_canon,
            None,
            precision,
            false,
            false,
            overrides.node_lock.as_ref(),
        )?,
    };

    let base_map: BTreeMap<String, (f64, f64)> = base_fs
        .hero_decision
        .actions
        .iter()
        .map(|a| (a.action.clone(), (a.freq, a.rp_ev)))
        .collect();
    let var_map: BTreeMap<String, (f64, f64)> = var_fs
        .hero_decision
        .actions
        .iter()
        .map(|a| (a.action.clone(), (a.freq, a.rp_ev)))
        .collect();

    let mut freq_deltas = BTreeMap::new();
    let mut ev_deltas_pt = BTreeMap::new();
    for k in base_map.keys().chain(var_map.keys()) {
        let (bf, be) = base_map.get(k).copied().unwrap_or((0.0, 0.0));
        let (vf, ve) = var_map.get(k).copied().unwrap_or((0.0, 0.0));
        freq_deltas.insert(k.clone(), round4(vf - bf));
        if base_map.contains_key(k) && var_map.contains_key(k) {
            ev_deltas_pt.insert(k.clone(), round3(ve - be));
        }
    }

    Ok(serde_json::json!({
        "base_spot_id": base_fs.spot_id,
        "variant_spot_id": var_fs.spot_id,
        "best_action_changed": base_fs.hero_decision.best_action != var_fs.hero_decision.best_action,
        "base_best_action": base_fs.hero_decision.best_action,
        "variant_best_action": var_fs.hero_decision.best_action,
        "hero_freq_delta_variant_minus_base": freq_deltas,
        "hero_ev_delta_pt_variant_minus_base": ev_deltas_pt,
        "base_hero_vs_opponents_bf": base_fs.table_dynamics.hero_vs_opponents,
        "variant_hero_vs_opponents_bf": var_fs.table_dynamics.hero_vs_opponents,
        "variant_hero_decision": var_fs.hero_decision,
        "variant_range_context": var_fs.range_context,
    }))
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn parse_street_actions_is_invariant_to_original_bb_chip_scale() {
        let board = Board::from_str("5h6h9s").unwrap();
        let norm_state = HunlState {
            small_blind: 50,
            big_blind: 100,
            initial_stack: 9250,
            street: HandStreet::Flop,
            board,
            pot: 1650,
            sb_stack: 9250,
            bb_stack: 9250,
            sb_street_commit: 0,
            bb_street_commit: 0,
            sb_total_commit: 0,
            bb_total_commit: 0,
            last_raise_size: 100,
            raises_this_street: 0,
            actions_this_street: 0,
            checks_this_street: 0,
            last_aggressor: None,
            can_donk: false,
            to_act: Seat::Bb,
            outcome: pokedr_agent::HandOutcome::Ongoing,
            history: Vec::new(),
        };

        let run_for_bb = |orig_bb: u32| {
            let bet_chips = (5.5 * orig_bb as f64).round() as u32;
            let raise_chips = (16.5 * orig_bb as f64).round() as u32;
            let a1 = PostflopActionInput {
                street: "flop".to_string(),
                seat: Some("UTG".to_string()),
                action: "check".to_string(),
                amount_bb: None,
                amount_chips: None,
                amount_pct_pot: None,
            };
            let a2 = PostflopActionInput {
                street: "flop".to_string(),
                seat: Some("CO".to_string()),
                action: "bet".to_string(),
                amount_bb: Some(5.5),
                amount_chips: Some(bet_chips),
                amount_pct_pot: None,
            };
            let a3 = PostflopActionInput {
                street: "flop".to_string(),
                seat: Some("UTG".to_string()),
                action: "raise".to_string(),
                amount_bb: Some(16.5),
                amount_chips: Some(raise_chips),
                amount_pct_pot: None,
            };
            parse_street_actions(&norm_state, &[&a1, &a2, &a3], orig_bb).unwrap()
        };

        let acts_100 = run_for_bb(100);
        let acts_200 = run_for_bb(200);
        let acts_560 = run_for_bb(560);
        let acts_2000 = run_for_bb(2000);
        assert_eq!(acts_100, vec![HunlAction::Check, HunlAction::BetTo(550), HunlAction::BetTo(1650)]);
        assert_eq!(acts_100, acts_200);
        assert_eq!(acts_100, acts_560);
        assert_eq!(acts_100, acts_2000);
    }
}
