use crate::factsheet::{
    ActionDecomposition, ActionEvalRow, BlockerDeltaRow, BucketFreqSummary, ContrastiveDiffEntry,
    ContrastiveDiffs, FactSheet, HeroDecision, PostflopHandAnatomy, RangeContext, SolveMeta,
    build_table_dynamics, classify_postflop_hand, severity_from_loss_pt,
};
use crate::meta::NodeLockOverride;
use crate::runtime::{CachedMultiwayPostflopSolve, CachedSolve, CoachRuntime};
use crate::simplify::postflop_simplification_candidates;
use crate::spot::{CanonicalSpot, PostflopActionInput, Precision, SpotStreet, parse_hero_hand};
use pokedr_agent::fgs::terminal_tournament_equities;
use pokedr_agent::multiway_flop_vnet::cached_flop_3w_anchor_fast_49;
use pokedr_agent::{
    MttPreflopSolution, MttReachedFlop3Leaf, MultiwayFlopEndNet, NUM_CLASSES_169,
    NUM_PRIVATE_COMBOS, V161HuFlopBridge, ValueNetLeafEvaluator, cached_flop_draw_table,
    class169_from_cards, class169_label, combo_index_1326, eval_3way_flop_anchor_48,
};
use pokedr_core::terminal_cfv::PreparedTerminalBoard;
use pokedr_core::{
    Board, Card, MultiwayAction, MultiwayBountyJumps3, MultiwayCfrConfig, MultiwayCfrSolution,
    MultiwayGameTree, MultiwayPayoffModel, MultiwayTreeConfig, MultiwayUtilitySurface3,
    MwNodeKind, NUM_3WAY_SHOWDOWN_OUTCOMES, RakeConfig, board_combos_and_live,
    eval_3way_river_showdown_dual_with_mass, malmuth_harville_equities,
    showdown_rank_groups_3way, solve_multiway_cfr,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

const POSTFLOP_NORM_BB: u32 = 100;

/// Analyze a 3-way postflop spot (Flop, Turn, or River) reached at a `Flop3` preflop leaf.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_postflop_3way(
    rt: &CoachRuntime,
    canonical: &CanonicalSpot,
    pf_sol: &Arc<MttPreflopSolution>,
    pf_key: String,
    leaf: &MttReachedFlop3Leaf,
    hero_action_raw: Option<&str>,
    precision: Precision,
    include_chipev_diff: bool,
    node_lock_override: Option<&NodeLockOverride>,
) -> Result<FactSheet, String> {
    if node_lock_override.is_some() {
        return Err("3-way postflop node-locking is not yet supported".to_string());
    }
    let board = canonical
        .board
        .as_ref()
        .ok_or_else(|| "postflop analysis requires a board".to_string())?;
    let pf_spec = canonical
        .input
        .postflop
        .as_ref()
        .ok_or_else(|| "postflop analysis requires postflop spec".to_string())?;

    let hero_slot = leaf
        .seats
        .iter()
        .position(|&s| s == canonical.hero_seat)
        .ok_or_else(|| {
            format!(
                "hero seat {} is not one of the 3 postflop contenders ({:?})",
                canonical.seat_names[canonical.hero_seat], leaf.seat_names
            )
        })?;

    // Normalize all postflop chip units to `POSTFLOP_NORM_BB = 100` (exact scale-invariance).
    let leaf_norm_scale = POSTFLOP_NORM_BB as f64 / pf_sol.spot.big_blind.max(1) as f64;
    let norm_scale = POSTFLOP_NORM_BB as f64 / canonical.bb.max(1) as f64;
    let scale_leaf = |chips: u32| -> u32 { (chips as f64 * leaf_norm_scale).round() as u32 };
    let mut cur_pot = scale_leaf(leaf.pot).max(1);
    let mut cur_stacks = [
        scale_leaf(leaf.rem_stacks[0]),
        scale_leaf(leaf.rem_stacks[1]),
        scale_leaf(leaf.rem_stacks[2]),
    ];
    let norm_base_rem: Vec<f64> = leaf
        .base_rem_stacks
        .iter()
        .map(|&s| s * leaf_norm_scale)
        .collect();
    let other_stacks: Vec<f64> = norm_base_rem
        .iter()
        .enumerate()
        .filter(|&(i, &s)| !leaf.seats.contains(&i) && s > 0.0)
        .map(|(_, &s)| s)
        .collect();
    let total_table_chips_norm = canonical
        .stacks
        .iter()
        .map(|&s| s as f64 * norm_scale)
        .sum::<f64>()
        .max(1.0);
    let norm_rake = if canonical.rake.is_raked() {
        let cap_norm = if canonical.rake_cap_bb.is_infinite() {
            f32::INFINITY
        } else if canonical.rake_cap_bb > 0.0 {
            canonical.rake_cap_bb * POSTFLOP_NORM_BB as f32
        } else {
            (canonical.rake.cap as f64 * norm_scale) as f32
        };
        RakeConfig::new(canonical.rake.rate, cap_norm)
            .unwrap_or(RakeConfig::NONE)
            .with_no_flop_no_drop(canonical.rake.no_flop_no_drop)
    } else {
        RakeConfig::NONE
    };
    let fgs_blinds = (
        canonical.sb as f64 * norm_scale,
        POSTFLOP_NORM_BB as f64,
        canonical.ante as f64 * norm_scale,
    );

    // Partition postflop actions by street.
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

    // Build initial 3-way Flop ranges from `leaf.ranges_169`.
    let flop_board = Board::new(board.cards()[0..3].to_vec())?;
    let (flop_combos, _) = board_combos_and_live(&flop_board);
    let mut cur_board = flop_board;
    let mut cur_combos = flop_combos;
    let mut cur_reaches = expand_ranges_169_to_board(&cur_combos, &leaf.ranges_169);
    let mut off_range_preflop = ensure_hero_probe_weight(
        &cur_combos,
        canonical.hero_cards,
        &mut cur_reaches[hero_slot],
    );
    let mut cur_folded_mask = 0u8;
    let mut cur_allin_mask = 0u8;
    for p in 0..3 {
        if cur_stacks[p] == 0 {
            cur_allin_mask |= 1u8 << p;
        }
    }

    let v161_opt = rt.flop_vnet_eval()?;
    let mw_flop_net_opt = rt.mw_flop_vnet()?;

    // Replay Flop if target street is Turn or River.
    if board.cards().len() >= 4 {
        let v161 = v161_opt.as_ref().ok_or_else(|| {
            "3-way Flop replay requires Flop-End ValueNet (.pdrvn)".to_string()
        })?;
        let flop_surf = build_3way_surface(
            canonical,
            cur_pot,
            cur_stacks,
            &other_stacks,
            norm_rake,
            fgs_blinds,
            false,
        )?;
        let flop_payoff = build_3way_payoff(
            &flop_surf,
            canonical,
            &other_stacks,
            norm_rake,
            fgs_blinds,
            false,
        );
        let flop_tree = MultiwayGameTree::build_with_masks(
            &cur_board,
            &MultiwayTreeConfig::flop_with_external_leaves(),
            &flop_payoff,
            cur_folded_mask,
            cur_allin_mask,
        )?;
        let bridge = build_flop_bridge(
            Arc::clone(v161),
            mw_flop_net_opt.clone(),
            flop_surf.clone(),
            canonical,
            &other_stacks,
            norm_rake,
            fgs_blinds,
            false,
        );
        bridge.register_flop_root_active(
            &cur_board,
            &flop_tree.root_combos,
            &[&cur_reaches[0], &cur_reaches[1], &cur_reaches[2]],
        );
        let replay_cfg = mw_cfr_config(precision, SpotStreet::Flop, true);
        let flop_sol = solve_multiway_cfr(
            &flop_tree,
            &flop_surf,
            &[&cur_reaches[0], &cur_reaches[1], &cur_reaches[2]],
            &replay_cfg,
            Some(&bridge),
        )?;
        let walked = walk_mw_street_actions(
            &flop_tree,
            &flop_sol,
            &flop_acts_in,
            &leaf.seat_names,
            cur_pot,
            cur_stacks,
            cur_folded_mask,
            cur_allin_mask,
            canonical.bb,
            &cur_reaches,
        )?;
        cur_pot = walked.pot;
        cur_stacks = walked.rem_stacks;
        cur_folded_mask = walked.folded_mask;
        cur_allin_mask = walked.allin_mask;

        let turn_board = Board::new(board.cards()[0..4].to_vec())?;
        let (turn_combos, _) = board_combos_and_live(&turn_board);
        cur_reaches = project_reaches_to_next_board(
            &cur_combos,
            &walked.reaches,
            &turn_combos,
            board.cards()[3],
        );
        if ensure_hero_probe_weight(&turn_combos, canonical.hero_cards, &mut cur_reaches[hero_slot])
        {
            off_range_preflop = true;
        }
        cur_board = turn_board;
        cur_combos = turn_combos;
    }

    // Replay Turn if target street is River.
    if board.cards().len() >= 5 {
        let turn_surf = build_3way_surface(
            canonical,
            cur_pot,
            cur_stacks,
            &other_stacks,
            norm_rake,
            fgs_blinds,
            false,
        )?;
        let turn_payoff = build_3way_payoff(
            &turn_surf,
            canonical,
            &other_stacks,
            norm_rake,
            fgs_blinds,
            false,
        );
        let turn_tree = MultiwayGameTree::build_with_masks(
            &cur_board,
            &MultiwayTreeConfig::turn_river_fast(),
            &turn_payoff,
            cur_folded_mask,
            cur_allin_mask,
        )?;
        let replay_cfg = mw_cfr_config(precision, SpotStreet::Turn, true);
        let turn_sol = solve_multiway_cfr(
            &turn_tree,
            &turn_surf,
            &[&cur_reaches[0], &cur_reaches[1], &cur_reaches[2]],
            &replay_cfg,
            None,
        )?;
        let walked = walk_mw_street_actions(
            &turn_tree,
            &turn_sol,
            &turn_acts_in,
            &leaf.seat_names,
            cur_pot,
            cur_stacks,
            cur_folded_mask,
            cur_allin_mask,
            canonical.bb,
            &cur_reaches,
        )?;
        cur_pot = walked.pot;
        cur_stacks = walked.rem_stacks;
        cur_folded_mask = walked.folded_mask;
        cur_allin_mask = walked.allin_mask;

        let (river_combos, _) = board_combos_and_live(board);
        cur_reaches = project_reaches_to_next_board(
            &cur_combos,
            &walked.reaches,
            &river_combos,
            board.cards()[4],
        );
        if ensure_hero_probe_weight(&river_combos, canonical.hero_cards, &mut cur_reaches[hero_slot])
        {
            off_range_preflop = true;
        }
        cur_board = board.clone();
        cur_combos = river_combos;
    }
    let _ = cur_combos;

    if (cur_folded_mask & (1u8 << hero_slot)) != 0 {
        return Err(format!(
            "hero seat {} already folded before the target {} decision",
            leaf.seat_names[hero_slot],
            canonical.street.as_str()
        ));
    }

    let current_street_inputs = match canonical.street {
        SpotStreet::Flop => &flop_acts_in,
        SpotStreet::Turn => &turn_acts_in,
        SpotStreet::River => &river_acts_in,
        SpotStreet::Preflop => unreachable!(),
    };

    // Solve target street!
    let t0 = Instant::now();
    let target_surf = build_3way_surface(
        canonical,
        cur_pot,
        cur_stacks,
        &other_stacks,
        norm_rake,
        fgs_blinds,
        false,
    )?;
    let target_payoff = build_3way_payoff(
        &target_surf,
        canonical,
        &other_stacks,
        norm_rake,
        fgs_blinds,
        false,
    );
    let tree_cfg = mw_tree_config_for_street(canonical.street);
    let target_tree = MultiwayGameTree::build_with_masks(
        &cur_board,
        &tree_cfg,
        &target_payoff,
        cur_folded_mask,
        cur_allin_mask,
    )?;
    let cfr_cfg = mw_cfr_config(precision, canonical.street, false);
    let target_sol = if canonical.street == SpotStreet::Flop {
        let v161 = v161_opt.as_ref().ok_or_else(|| {
            "3-way Flop analysis requires Flop-End ValueNet (.pdrvn)".to_string()
        })?;
        let bridge = build_flop_bridge(
            Arc::clone(v161),
            mw_flop_net_opt.clone(),
            target_surf.clone(),
            canonical,
            &other_stacks,
            norm_rake,
            fgs_blinds,
            false,
        );
        bridge.register_flop_root_active(
            &cur_board,
            &target_tree.root_combos,
            &[&cur_reaches[0], &cur_reaches[1], &cur_reaches[2]],
        );
        solve_multiway_cfr(
            &target_tree,
            &target_surf,
            &[&cur_reaches[0], &cur_reaches[1], &cur_reaches[2]],
            &cfr_cfg,
            Some(&bridge),
        )?
    } else {
        solve_multiway_cfr(
            &target_tree,
            &target_surf,
            &[&cur_reaches[0], &cur_reaches[1], &cur_reaches[2]],
            &cfr_cfg,
            None,
        )?
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let walked_target = walk_mw_street_actions(
        &target_tree,
        &target_sol,
        current_street_inputs,
        &leaf.seat_names,
        cur_pot,
        cur_stacks,
        cur_folded_mask,
        cur_allin_mask,
        canonical.bb,
        &cur_reaches,
    )?;
    let target_node = target_sol
        .street_decisions
        .iter()
        .find(|n| n.node_id == walked_target.node_id)
        .cloned()
        .ok_or_else(|| {
            format!(
                "3-way postflop history reached terminal node {} instead of a decision",
                walked_target.node_id
            )
        })?;
    if target_node.seat != hero_slot {
        return Err(format!(
            "at end of 3-way postflop history, actor is {} (not hero {})",
            leaf.seat_names[target_node.seat], leaf.seat_names[hero_slot]
        ));
    }

    let to_call = walked_target
        .highest_bet
        .saturating_sub(walked_target.street_bets[hero_slot]);
    let rem_hero = walked_target.rem_stacks[hero_slot];
    let max_to = walked_target.street_bets[hero_slot].saturating_add(rem_hero);
    let max_opp_rem = (0..3)
        .filter(|&p| p != hero_slot && (walked_target.folded_mask & (1u8 << p)) == 0)
        .map(|p| walked_target.rem_stacks[p])
        .max()
        .unwrap_or(0);
    let eff_post = rem_hero.min(max_opp_rem);

    let flop_draws = if cur_board.cards().len() == 3 {
        Some(cached_flop_draw_table(&cur_board))
    } else {
        None
    };

    let cached_mw = Arc::new(CachedMultiwayPostflopSolve {
        board: cur_board.clone(),
        seats: leaf.seats,
        seat_names: leaf.seat_names.clone(),
        hero_slot,
        street_pot: cur_pot,
        target_pot: walked_target.pot,
        norm_bb: POSTFLOP_NORM_BB,
        norm_scale,
        to_call,
        max_to,
        eff_post,
        total_table_chips_norm,
        surface: target_surf.clone(),
        root_combos: target_tree.root_combos.clone(),
        target_node,
        flop_draws,
        iterations: target_sol.iterations_run as u32,
        elapsed_ms,
        nash_conv_max: target_sol.nash_conv_max,
    });

    rt.put_cached_solve(
        canonical.spot_id.clone(),
        CachedSolve {
            canonical: canonical.clone(),
            preflop_solution: Some(Arc::clone(pf_sol)),
            preflop_node_key: Some(pf_key),
            postflop: None,
            multiway_postflop: Some(Arc::clone(&cached_mw)),
        },
    );

    let spr = eff_post as f64 / walked_target.pot.max(1) as f64;
    let pot_orig = (walked_target.pot as f64 / norm_scale).round() as u32;
    let eff_orig = (eff_post as f64 / norm_scale).round() as u32;
    let table_dynamics = build_table_dynamics(canonical, pot_orig, eff_orig, Some(spr))?;

    let (hero_decision, range_context, simplification_candidates, hero_freqs_map, overall_freqs_map) =
        extract_multiway_postflop_facts(
            canonical,
            &cached_mw,
            walked_target.folded_mask,
            hero_action_raw,
        )?;

    // Optional contrastive unraked ChipEV diff (for ICM or raked cash).
    let vs_chipev = if include_chipev_diff && (!canonical.preset.is_chipev || canonical.rake.is_raked()) {
        compute_3way_chipev_diff(
            canonical,
            &cur_board,
            &cur_reaches,
            current_street_inputs,
            &leaf.seat_names,
            cur_pot,
            cur_stacks,
            cur_folded_mask,
            cur_allin_mask,
            hero_slot,
            v161_opt.as_ref(),
            mw_flop_net_opt.as_ref(),
            &hero_freqs_map,
            &overall_freqs_map,
        )
        .ok()
        .flatten()
    } else {
        None
    };

    let mut caveats = Vec::new();
    let live_count = (0..3)
        .filter(|&p| (walked_target.folded_mask & (1u8 << p)) == 0)
        .count();
    caveats.push(format!(
        "3-way multiway postflop solve ({live_count}-live contenders: {:?}; exact frozen-3rd card removal).",
        leaf.seat_names
    ));
    if !rt.has_3way_preflop_model() {
        caveats.push(
            "3-way preflop model (.pdrpf3w) not loaded; preflop 3-way flop ranges solved with built-in 3-way equity fallback."
                .to_string(),
        );
    }
    if canonical.street == SpotStreet::Flop || board.cards().len() >= 4 {
        if mw_flop_net_opt.is_some() {
            caveats.push(
                "3-way Flop-End leaves evaluated via loaded MultiwayFlopEndNet (.pdrmwf) + V16.1 HU bridge."
                    .to_string(),
            );
        } else {
            caveats.push(
                "3-way Flop-End model (.pdrmwf) not loaded; 3-way Flop-End leaves evaluated via 48-runout checkdown anchor + V16.1 HU bridge."
                    .to_string(),
            );
        }
    }
    if off_range_preflop {
        caveats.push(
            "Hero's hand had near-zero equilibrium reaching weight; solved with 2e-4 probe weight."
                .to_string(),
        );
    }

    let confidence_tier = match canonical.street {
        SpotStreet::River => "exact_river_3way".to_string(),
        SpotStreet::Turn => "exact_48_river_turn_3way".to_string(),
        SpotStreet::Flop => {
            if mw_flop_net_opt.is_some() {
                "neural_leaf_v3w_icm".to_string()
            } else {
                "anchor48_flop_3way".to_string()
            }
        }
        SpotStreet::Preflop => unreachable!(),
    };

    Ok(FactSheet {
        spot_id: canonical.spot_id.clone(),
        solve_meta: SolveMeta {
            street: canonical.street.as_str().to_string(),
            precision: precision.as_str().to_string(),
            elapsed_ms: round1(elapsed_ms),
            iterations: target_sol.iterations_run as u32,
            exploitability: Some(round4(target_sol.nash_conv_max * 100.0)),
            exploitability_unit: "pct_pot_norm".to_string(),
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
        meta_payoff_matrix: None,
    })
}

/// Convert normalized `u_tilde` for `slot` into output EV units (`pt` for ICM, `bb` for ChipEV/Rake).
pub(crate) fn mw_u_tilde_to_out_ev(
    canonical: &CanonicalSpot,
    surface: &MultiwayUtilitySurface3,
    slot: usize,
    u_tilde: f64,
    norm_bb: u32,
) -> f64 {
    let u_raw = if surface.flat[slot] {
        surface.u_fold[slot]
    } else {
        surface.u_fold[slot] + surface.d_eff[slot] * u_tilde
    };
    if canonical.preset.is_chipev {
        (u_raw - surface.u_fold[slot]) / norm_bb.max(1) as f64
    } else {
        canonical.preset.preflop_u_to_rp(u_raw)
    }
}

pub(crate) fn format_mw_action(
    act: MultiwayAction,
    bb: u32,
    pot: u32,
    to_call: u32,
    max_to: u32,
) -> String {
    let bb_f = bb.max(1) as f64;
    match act {
        MultiwayAction::Fold => "Fold".to_string(),
        MultiwayAction::Check => "Check".to_string(),
        MultiwayAction::Call => "Call".to_string(),
        MultiwayAction::AllIn(to) => format!("AllIn({:.1}BB)", to as f64 / bb_f),
        MultiwayAction::Bet(to) => {
            if to >= max_to && max_to > 0 {
                format!("AllIn({:.1}BB)", to as f64 / bb_f)
            } else {
                let pct = if pot > 0 {
                    (100.0 * to as f64 / pot as f64).round() as u32
                } else {
                    0
                };
                format!("Bet({pct}%p / {:.1}BB)", to as f64 / bb_f)
            }
        }
        MultiwayAction::Raise(to) => {
            if to >= max_to && max_to > 0 {
                format!("AllIn({:.1}BB)", to as f64 / bb_f)
            } else if to_call == 0 {
                let pct = if pot > 0 {
                    (100.0 * to as f64 / pot as f64).round() as u32
                } else {
                    0
                };
                format!("Bet({pct}%p / {:.1}BB)", to as f64 / bb_f)
            } else {
                format!("RaiseTo({:.1}BB)", to as f64 / bb_f)
            }
        }
    }
}

pub(crate) fn inspect_multiway_postflop_hand(
    canonical: &CanonicalSpot,
    mw: &CachedMultiwayPostflopSolve,
    spot_id: &str,
    hand_str: &str,
) -> Result<serde_json::Value, String> {
    let (c1, c2) = parse_hero_hand(hand_str, Some(&mw.board))?;
    let ci = find_combo_index(&mw.root_combos, c1, c2)
        .ok_or_else(|| format!("combo {c1}{c2} conflicts with board {}", mw.board))?;
    let mut rows = Vec::with_capacity(mw.target_node.actions.len());
    for (a, &act) in mw.target_node.actions.iter().enumerate() {
        let label = format_mw_action(act, mw.norm_bb, mw.target_pot, mw.to_call, mw.max_to);
        let freq = mw.target_node.avg_strategy[a][ci];
        let u_tilde = mw.target_node.action_cond_ev_norm[a][ci];
        let rp_ev = mw_u_tilde_to_out_ev(canonical, &mw.surface, mw.hero_slot, u_tilde, mw.norm_bb);
        rows.push(serde_json::json!({
            "action": label,
            "freq": round4(freq),
            "rp_ev": round3(rp_ev),
        }));
    }
    Ok(serde_json::json!({
        "spot_id": spot_id,
        "street": canonical.street.as_str(),
        "hand": format!("{c1}{c2}"),
        "multiway_seats": mw.seat_names,
        "actions": rows,
    }))
}

pub(crate) fn inspect_multiway_postflop_bucket(
    mw: &CachedMultiwayPostflopSolve,
    spot_id: &str,
    target: &str,
) -> serde_json::Value {
    let deck = Card::deck();
    let labels: Vec<String> = mw
        .target_node
        .actions
        .iter()
        .map(|&a| format_mw_action(a, mw.norm_bb, mw.target_pot, mw.to_call, mw.max_to))
        .collect();
    let mut rows = Vec::new();
    for (ci, &(a_idx, b_idx)) in mw.root_combos.iter().enumerate() {
        if mw.target_node.reaches[mw.hero_slot][ci] <= 1e-8 {
            continue;
        }
        let c1 = deck[a_idx as usize];
        let c2 = deck[b_idx as usize];
        let k = combo_index_1326(c1, c2).unwrap_or(0);
        let b = classify_postflop_hand(&mw.board, c1, c2, mw.flop_draws.as_deref(), k);
        if !b.eq_ignore_ascii_case(target) {
            continue;
        }
        let mut freqs = BTreeMap::new();
        for (a, l) in labels.iter().enumerate() {
            freqs.insert(l.clone(), round4(mw.target_node.avg_strategy[a][ci]));
        }
        rows.push(serde_json::json!({
            "combo": format!("{c1}{c2}"),
            "freqs": freqs,
        }));
        if rows.len() >= 24 {
            break;
        }
    }
    serde_json::json!({
        "spot_id": spot_id,
        "bucket": target,
        "multiway_seats": mw.seat_names,
        "sample_combos": rows,
    })
}

fn mw_tree_config_for_street(street: SpotStreet) -> MultiwayTreeConfig {
    match street {
        SpotStreet::Flop => MultiwayTreeConfig::flop_with_external_leaves(),
        SpotStreet::Turn => MultiwayTreeConfig::turn_river_fast(),
        SpotStreet::River => MultiwayTreeConfig {
            bet_fracs_river: vec![0.33, 0.75],
            raise_fracs_river: vec![0.75],
            max_raises_river: 1,
            allin_spr_threshold: 2.0,
            allin_snap_frac: 0.55,
            expand_next_street: false,
            ..MultiwayTreeConfig::default()
        },
        SpotStreet::Preflop => MultiwayTreeConfig::flop_with_external_leaves(),
    }
}

fn mw_cfr_config(precision: Precision, street: SpotStreet, is_replay: bool) -> MultiwayCfrConfig {
    let (iters, budget_ms) = match (precision, street, is_replay) {
        (Precision::Fast, SpotStreet::Flop, true) => (40, 1_500),
        (Precision::Fast, SpotStreet::Turn, true) => (40, 2_500),
        (Precision::Fast, SpotStreet::Flop, false) => (64, 3_000),
        (Precision::Fast, SpotStreet::Turn, false) => (64, 4_000),
        (Precision::Fast, SpotStreet::River, _) => (120, 1_500),
        (Precision::Standard, SpotStreet::Flop, true) => (64, 4_000),
        (Precision::Standard, SpotStreet::Turn, true) => (64, 6_000),
        (Precision::Standard, SpotStreet::Flop, false) => (100, 8_000),
        (Precision::Standard, SpotStreet::Turn, false) => (100, 12_000),
        (Precision::Standard, SpotStreet::River, _) => (200, 4_000),
        (Precision::Deep, SpotStreet::Flop, true) => (96, 8_000),
        (Precision::Deep, SpotStreet::Turn, true) => (96, 12_000),
        (Precision::Deep, SpotStreet::Flop, false) => (160, 20_000),
        (Precision::Deep, SpotStreet::Turn, false) => (160, 25_000),
        (Precision::Deep, SpotStreet::River, _) => (300, 8_000),
        (_, SpotStreet::Preflop, _) => (64, 3_000),
    };
    MultiwayCfrConfig {
        iterations: iters,
        target_nash_conv_max: 0.008,
        enable_retry: !is_replay && !matches!(precision, Precision::Fast),
        parallel_cards: true,
        export_street_nodes: true,
        max_elapsed_ms: Some(budget_ms),
        ..MultiwayCfrConfig::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_3way_smooth_u(
    stacks3: [f64; 3],
    root_pot: u32,
    root_stacks: [u32; 3],
    other_stacks: &[f64],
    payouts: &[f64],
    is_chipev: bool,
    rake: RakeConfig,
    fgs_depth: u8,
    fgs_blinds: (f64, f64, f64),
) -> [f64; 3] {
    if is_chipev {
        if rake.is_raked() {
            let mut gains = [0.0f64; 3];
            let mut sum_gain = 0.0f64;
            let mut sum_loss = 0.0f64;
            for p in 0..3 {
                let d = stacks3[p] - root_stacks[p] as f64;
                if d > 0.0 {
                    gains[p] = d;
                    sum_gain += d;
                } else {
                    sum_loss += -d;
                }
            }
            if sum_gain > 1e-12 {
                let pot_est = root_pot as f64 + 1.5 * sum_loss;
                let r_tot = ((rake.rate as f64) * pot_est)
                    .min(rake.cap as f64)
                    .min(sum_gain);
                return [
                    stacks3[0] - r_tot * (gains[0] / sum_gain),
                    stacks3[1] - r_tot * (gains[1] / sum_gain),
                    stacks3[2] - r_tot * (gains[2] / sum_gain),
                ];
            }
        }
        return stacks3;
    }

    let n = 3 + other_stacks.len();
    let mut all = Vec::with_capacity(n);
    all.push(stacks3[0].max(0.0));
    all.push(stacks3[1].max(0.0));
    all.push(stacks3[2].max(0.0));
    all.extend_from_slice(other_stacks);
    let eq = if fgs_depth == 0 {
        malmuth_harville_equities(&all, payouts).unwrap_or_else(|_| vec![0.0; n])
    } else {
        let mut start = Vec::with_capacity(n);
        start.push(root_stacks[0] as f64);
        start.push(root_stacks[1] as f64);
        start.push(root_stacks[2] as f64);
        start.extend_from_slice(other_stacks);
        terminal_tournament_equities(
            &all,
            &start,
            payouts,
            fgs_blinds.0,
            fgs_blinds.1,
            fgs_blinds.2,
            0.0,
            fgs_depth,
        )
        .unwrap_or_else(|_| malmuth_harville_equities(&all, payouts).unwrap_or_else(|_| vec![0.0; n]))
    };
    [eq[0], eq[1], eq[2]]
}

fn build_3way_surface(
    canonical: &CanonicalSpot,
    pot: u32,
    stacks: [u32; 3],
    other_stacks: &[f64],
    rake: RakeConfig,
    fgs_blinds: (f64, f64, f64),
    force_chipev: bool,
) -> Result<MultiwayUtilitySurface3, String> {
    let is_chipev = force_chipev || canonical.preset.is_chipev;
    let eff_rake = if force_chipev { RakeConfig::NONE } else { rake };
    if is_chipev && !eff_rake.is_raked() {
        return Ok(MultiwayUtilitySurface3::chipev(pot, stacks));
    }
    let payouts = canonical.preset.solver_payouts_for(canonical.stacks.len());
    let fgs_depth = if is_chipev { 0 } else { canonical.fgs_depth };
    let scale_hint = if is_chipev {
        let tot = pot as f64 + stacks[0] as f64 + stacks[1] as f64 + stacks[2] as f64;
        [tot.max(1.0); 3]
    } else {
        let pool: f64 = payouts.iter().take(3 + other_stacks.len()).sum();
        [pool.max(1e-9); 3]
    };
    let fast_coarse = fgs_depth >= 1;
    Ok(MultiwayUtilitySurface3::from_smooth_utility_fn(
        pot,
        stacks,
        |s| {
            eval_3way_smooth_u(
                s,
                pot,
                stacks,
                other_stacks,
                &payouts,
                is_chipev,
                eff_rake,
                fgs_depth,
                fgs_blinds,
            )
        },
        MultiwayBountyJumps3::default(),
        scale_hint,
        fast_coarse,
    ))
}

fn build_3way_payoff<'a>(
    surface: &'a MultiwayUtilitySurface3,
    canonical: &CanonicalSpot,
    other_stacks: &[f64],
    rake: RakeConfig,
    fgs_blinds: (f64, f64, f64),
    force_chipev: bool,
) -> MultiwayPayoffModel<'a> {
    let is_chipev = force_chipev || canonical.preset.is_chipev;
    let eff_rake = if force_chipev { RakeConfig::NONE } else { rake };
    if is_chipev && !eff_rake.is_raked() {
        return MultiwayPayoffModel::chipev(surface);
    }
    let root_pot = surface.pot;
    let root_stacks = surface.stacks;
    let other_owned = other_stacks.to_vec();
    let payouts = canonical.preset.solver_payouts_for(canonical.stacks.len());
    let fgs_depth = if is_chipev { 0 } else { canonical.fgs_depth };
    MultiwayPayoffModel {
        surface,
        smooth_u: Box::new(move |s| {
            eval_3way_smooth_u(
                s,
                root_pot,
                root_stacks,
                &other_owned,
                &payouts,
                is_chipev,
                eff_rake,
                fgs_depth,
                fgs_blinds,
            )
        }),
        bounties: MultiwayBountyJumps3::default(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_flop_bridge(
    v161: Arc<ValueNetLeafEvaluator>,
    mw_flop_net: Option<Arc<MultiwayFlopEndNet>>,
    root_surface: MultiwayUtilitySurface3,
    canonical: &CanonicalSpot,
    other_stacks: &[f64],
    rake: RakeConfig,
    fgs_blinds: (f64, f64, f64),
    force_chipev: bool,
) -> V161HuFlopBridge {
    let is_chipev = force_chipev || canonical.preset.is_chipev;
    let eff_rake = if force_chipev { RakeConfig::NONE } else { rake };
    let payouts = if is_chipev {
        vec![1.0]
    } else {
        canonical.preset.solver_payouts_for(canonical.stacks.len())
    };
    let fgs_depth = if is_chipev { 0 } else { canonical.fgs_depth };
    V161HuFlopBridge::new(
        v161,
        mw_flop_net,
        root_surface,
        other_stacks.to_vec(),
        payouts,
        MultiwayBountyJumps3::default(),
        is_chipev,
        eff_rake,
        fgs_depth,
        fgs_blinds,
        0,
    )
}

fn expand_ranges_169_to_board(
    combos: &[(u8, u8)],
    ranges_169: &[[f32; NUM_CLASSES_169]; 3],
) -> [Vec<f64>; 3] {
    let deck = Card::deck();
    let n = combos.len();
    let mut out = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    for (i, &(a, b)) in combos.iter().enumerate() {
        let cls = class169_from_cards(deck[a as usize], deck[b as usize]);
        for p in 0..3 {
            out[p][i] = (ranges_169[p][cls] as f64).max(0.0);
        }
    }
    // Guard against degenerate zero-mass range.
    for p in 0..3 {
        if out[p].iter().copied().sum::<f64>() <= 1e-12 {
            out[p].fill(1.0);
        }
    }
    out
}

fn find_combo_index(combos: &[(u8, u8)], c1: Card, c2: Card) -> Option<usize> {
    let a = c1.index().min(c2.index()) as u8;
    let b = c1.index().max(c2.index()) as u8;
    combos
        .iter()
        .position(|&(x, y)| (x == a && y == b) || (x == b && y == a))
}

fn ensure_hero_probe_weight(
    combos: &[(u8, u8)],
    hero_cards: (Card, Card),
    hero_reach: &mut [f64],
) -> bool {
    if let Some(ci) = find_combo_index(combos, hero_cards.0, hero_cards.1) {
        if hero_reach[ci] <= 2e-4 {
            hero_reach[ci] = 2e-4;
            return true;
        }
    }
    false
}

fn project_reaches_to_next_board(
    prev_combos: &[(u8, u8)],
    prev_reaches: &[Vec<f64>; 3],
    next_combos: &[(u8, u8)],
    new_card: Card,
) -> [Vec<f64>; 3] {
    let new_idx = new_card.index() as u8;
    let mut lookup = std::collections::HashMap::with_capacity(prev_combos.len());
    for (i, &(a, b)) in prev_combos.iter().enumerate() {
        if a != new_idx && b != new_idx {
            let key = (a.min(b), a.max(b));
            lookup.insert(key, i);
        }
    }
    let n = next_combos.len();
    let mut next_r = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    for (ni, &(a, b)) in next_combos.iter().enumerate() {
        if let Some(&pi) = lookup.get(&(a.min(b), a.max(b))) {
            for p in 0..3 {
                next_r[p][ni] = prev_reaches[p][pi];
            }
        }
    }
    for p in 0..3 {
        if next_r[p].iter().copied().sum::<f64>() <= 1e-12 {
            next_r[p].fill(1.0);
        }
    }
    next_r
}

struct WalkedMwStreet {
    node_id: usize,
    pot: u32,
    rem_stacks: [u32; 3],
    street_bets: [u32; 3],
    highest_bet: u32,
    folded_mask: u8,
    allin_mask: u8,
    reaches: [Vec<f64>; 3],
}

#[allow(clippy::too_many_arguments)]
fn walk_mw_street_actions(
    tree: &MultiwayGameTree,
    sol: &MultiwayCfrSolution,
    actions_in: &[&PostflopActionInput],
    seat_names: &[String; 3],
    init_pot: u32,
    init_stacks: [u32; 3],
    init_folded_mask: u8,
    init_allin_mask: u8,
    orig_bb: u32,
    init_reaches: &[Vec<f64>; 3],
) -> Result<WalkedMwStreet, String> {
    let mut node_id = 0usize;
    let mut pot = init_pot;
    let mut rem_stacks = init_stacks;
    let mut street_bets = [0u32; 3];
    let mut highest_bet = 0u32;
    let mut folded_mask = init_folded_mask;
    let mut allin_mask = init_allin_mask;
    let mut reaches = [
        init_reaches[0].clone(),
        init_reaches[1].clone(),
        init_reaches[2].clone(),
    ];

    for (step_idx, inp) in actions_in.iter().enumerate() {
        let (seat, actions, children) = match &tree.root_street_tree.nodes[node_id].kind {
            MwNodeKind::Decision {
                seat,
                actions,
                children,
            } => (*seat, actions, children),
            other => {
                return Err(format!(
                    "3-way postflop action #{step_idx} ({:?}) hit non-decision node ({other:?})",
                    inp.action
                ));
            }
        };
        if let Some(ref seat_str) = inp.seat {
            let s_up = seat_str.trim().to_ascii_uppercase();
            if !seat_names[seat].eq_ignore_ascii_case(&s_up) {
                return Err(format!(
                    "3-way postflop action #{step_idx} specifies seat {seat_str:?}, but actor is {}",
                    seat_names[seat]
                ));
            }
        }
        let to_call = highest_bet.saturating_sub(street_bets[seat]);
        let max_to = street_bets[seat].saturating_add(rem_stacks[seat]);
        let act_idx = match_mw_action_input(
            inp,
            actions,
            pot,
            to_call,
            max_to,
            orig_bb,
            POSTFLOP_NORM_BB,
        )
        .ok_or_else(|| {
            let avail: Vec<String> = actions
                .iter()
                .map(|&a| format_mw_action(a, POSTFLOP_NORM_BB, pot, to_call, max_to))
                .collect();
            format!(
                "3-way postflop action #{step_idx} ({:?}) did not match any legal action for {} ({avail:?})",
                inp.action, seat_names[seat]
            )
        })?;

        // Update acting seat's reach using the solved node average strategy.
        if let Some(dec) = sol.street_decisions.iter().find(|n| n.node_id == node_id) {
            let mut sum = 0.0f64;
            for (ci, r) in reaches[seat].iter_mut().enumerate() {
                *r *= dec.avg_strategy[act_idx][ci];
                sum += *r;
            }
            // If an off-equilibrium branch had zero mass, preserve pre-action weights so downstream solving stays finite.
            if sum <= 1e-12 {
                reaches[seat] = dec.reaches[seat].clone();
            }
        }

        let act = actions[act_idx];
        let bit = 1u8 << seat;
        match act {
            MultiwayAction::Fold => {
                folded_mask |= bit;
            }
            MultiwayAction::Check => {}
            MultiwayAction::Call => {
                let pay = to_call.min(rem_stacks[seat]);
                rem_stacks[seat] -= pay;
                street_bets[seat] += pay;
                pot = pot.saturating_add(pay);
                if rem_stacks[seat] == 0 {
                    allin_mask |= bit;
                }
            }
            MultiwayAction::Bet(to) | MultiwayAction::Raise(to) => {
                let target = to.min(max_to);
                let pay = target.saturating_sub(street_bets[seat]).min(rem_stacks[seat]);
                rem_stacks[seat] -= pay;
                street_bets[seat] += pay;
                highest_bet = highest_bet.max(street_bets[seat]);
                pot = pot.saturating_add(pay);
                if rem_stacks[seat] == 0 {
                    allin_mask |= bit;
                }
            }
            MultiwayAction::AllIn(_) => {
                let pay = rem_stacks[seat];
                rem_stacks[seat] = 0;
                street_bets[seat] += pay;
                highest_bet = highest_bet.max(street_bets[seat]);
                pot = pot.saturating_add(pay);
                allin_mask |= bit;
            }
        }
        node_id = children[act_idx];
    }

    Ok(WalkedMwStreet {
        node_id,
        pot,
        rem_stacks,
        street_bets,
        highest_bet,
        folded_mask,
        allin_mask,
        reaches,
    })
}

fn match_mw_action_input(
    inp: &PostflopActionInput,
    actions: &[MultiwayAction],
    pot: u32,
    to_call: u32,
    max_to: u32,
    orig_bb: u32,
    norm_bb: u32,
) -> Option<usize> {
    let s = inp.action.trim().to_ascii_lowercase();
    if s == "f" || s.starts_with("fold") {
        return actions.iter().position(|a| matches!(a, MultiwayAction::Fold));
    }
    if s == "k" || s == "x" || s.starts_with("check") {
        return actions.iter().position(|a| matches!(a, MultiwayAction::Check));
    }
    if s == "c" || s.starts_with("call") {
        if let Some(i) = actions.iter().position(|a| matches!(a, MultiwayAction::Call)) {
            return Some(i);
        }
        // Short-stack all-in call is represented as `AllIn(_)` when facing a bet >= rem.
        return actions
            .iter()
            .position(|a| matches!(a, MultiwayAction::AllIn(_)));
    }
    if s.contains("allin") || s.contains("all-in") || s.contains("jam") || s.contains("shove") {
        return actions
            .iter()
            .position(|a| matches!(a, MultiwayAction::AllIn(_)))
            .or_else(|| {
                actions
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| match *a {
                        MultiwayAction::Bet(t) | MultiwayAction::Raise(t) => Some((i, t)),
                        _ => None,
                    })
                    .max_by_key(|&(_, t)| t)
                    .map(|(i, _)| i)
            });
    }
    let scale = norm_bb as f64 / orig_bb.max(1) as f64;
    let target_norm: Option<u32> = if let Some(pct) = inp.amount_pct_pot {
        let frac = if pct > 5.0 { pct / 100.0 } else { pct };
        let base = if to_call > 0 {
            pot.saturating_add(to_call)
        } else {
            pot
        };
        let sz = (frac * base as f64).round().max(1.0) as u32;
        Some(if to_call > 0 {
            to_call.saturating_add(sz).min(max_to)
        } else {
            sz.min(max_to)
        })
    } else if let Some(bb) = inp.amount_bb {
        Some((bb * norm_bb as f64).round().max(1.0) as u32)
    } else if let Some(ch) = inp.amount_chips {
        Some((ch as f64 * scale).round().max(1.0) as u32)
    } else {
        None
    };

    if let Some(target) = target_norm {
        let mut best: Option<(usize, u32)> = None;
        for (i, &a) in actions.iter().enumerate() {
            let to = match a {
                MultiwayAction::Bet(t) | MultiwayAction::Raise(t) | MultiwayAction::AllIn(t) => t,
                _ => continue,
            };
            let diff = to.abs_diff(target);
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((i, diff));
            }
        }
        if let Some((i, _)) = best {
            return Some(i);
        }
    }
    match_mw_action_str(&inp.action, actions, norm_bb, pot, to_call, max_to)
}

pub(crate) fn match_mw_action_str(
    raw: &str,
    actions: &[MultiwayAction],
    bb: u32,
    pot: u32,
    to_call: u32,
    max_to: u32,
) -> Option<usize> {
    let s = raw.trim().to_ascii_lowercase();
    for (i, &a) in actions.iter().enumerate() {
        if format_mw_action(a, bb, pot, to_call, max_to).to_ascii_lowercase() == s {
            return Some(i);
        }
    }
    if s == "f" || s.starts_with("fold") {
        return actions.iter().position(|a| matches!(a, MultiwayAction::Fold));
    }
    if s == "k" || s == "x" || s.starts_with("check") {
        return actions.iter().position(|a| matches!(a, MultiwayAction::Check));
    }
    if s == "c" || s.starts_with("call") {
        return actions
            .iter()
            .position(|a| matches!(a, MultiwayAction::Call))
            .or_else(|| {
                actions
                    .iter()
                    .position(|a| matches!(a, MultiwayAction::AllIn(_)))
            });
    }
    if s.contains("allin") || s.contains("all-in") || s.contains("jam") || s.contains("shove") {
        return actions
            .iter()
            .position(|a| matches!(a, MultiwayAction::AllIn(_)))
            .or_else(|| {
                actions
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| match *a {
                        MultiwayAction::Bet(t) | MultiwayAction::Raise(t) => Some((i, t)),
                        _ => None,
                    })
                    .max_by_key(|&(_, t)| t)
                    .map(|(i, _)| i)
            });
    }
    let is_pct = s.contains('%') || s.ends_with('p');
    let num_str: String = s
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if let Ok(val) = num_str.parse::<f64>() {
        let target_chips = if is_pct {
            let frac = if val > 5.0 { val / 100.0 } else { val };
            (frac * pot as f64).round() as u32
        } else if s.contains("bb") || val <= 200.0 {
            (val * bb as f64).round() as u32
        } else {
            val.round() as u32
        };
        let mut best: Option<(usize, u32)> = None;
        for (i, &a) in actions.iter().enumerate() {
            let to = match a {
                MultiwayAction::Bet(t) | MultiwayAction::Raise(t) | MultiwayAction::AllIn(t) => t,
                _ => continue,
            };
            let diff = to.abs_diff(target_chips);
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((i, diff));
            }
        }
        return best.map(|(i, _)| i);
    }
    if s.starts_with("bet") || s.starts_with("raise") || s.starts_with('b') {
        return actions.iter().position(|a| {
            matches!(
                a,
                MultiwayAction::Bet(_) | MultiwayAction::Raise(_) | MultiwayAction::AllIn(_)
            )
        });
    }
    None
}

/// Compute 3-way showdown equity per combo `[3][n_combos]` for the current board and reaches,
/// excluding any folded seat from winning the pot while preserving exact 3-way card removal.
fn compute_3way_showdown_equities(
    board: &Board,
    root_combos: &[(u8, u8)],
    reaches: &[Vec<f64>; 3],
    folded_mask: u8,
) -> [Vec<f64>; 3] {
    let n = root_combos.len();
    let mut eq13 = [[0.0f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES];
    for o in 0..NUM_3WAY_SHOWDOWN_OUTCOMES {
        for group in showdown_rank_groups_3way(o) {
            let mut live_winners = [0usize; 3];
            let mut live_cnt = 0usize;
            for &w in *group {
                if (folded_mask & (1u8 << w)) == 0 {
                    live_winners[live_cnt] = w;
                    live_cnt += 1;
                }
            }
            if live_cnt > 0 {
                let sh = 1.0 / live_cnt as f64;
                for &w in &live_winners[..live_cnt] {
                    eq13[o][w] = sh;
                }
                break;
            }
        }
    }

    match board.cards().len() {
        3 => {
            if let Ok(cache) = cached_flop_3w_anchor_fast_49(board) {
                let (_, u_sd3, _) = eval_3way_flop_anchor_48(
                    &cache,
                    &[&reaches[0], &reaches[1], &reaches[2]],
                    &eq13,
                );
                return u_sd3;
            }
        }
        5 => {
            if let Ok(prep) = PreparedTerminalBoard::cached(board) {
                let (_, lc5) = board_combos_and_live(board);
                let deck = Card::deck();
                let nc = prep.combos().len();
                let mut sub_r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                let mut lut = vec![u16::MAX; n];
                for (i, &(a, b)) in root_combos.iter().enumerate() {
                    if let Some(ci) = prep.combo_index(deck[a as usize], deck[b as usize]) {
                        lut[i] = ci as u16;
                        for p in 0..3 {
                            sub_r[p][ci] = reaches[p][i];
                        }
                    }
                }
                let pt = pokedr_core::multiway_cfr::PrecomputedRiverTiers::build(&prep, None);
                let active_mask = [vec![true; nc], vec![true; nc], vec![true; nc]];
                let mut scratch = pokedr_core::multiway_cfr::Showdown3WScratch::new();
                let mut raw_eq = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                let mut raw_u = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                let mut raw_mass = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                eval_3way_river_showdown_dual_with_mass(
                    &pt,
                    &lc5,
                    &[&sub_r[0], &sub_r[1], &sub_r[2]],
                    &eq13,
                    &active_mask,
                    &mut scratch,
                    &mut raw_eq,
                    &mut raw_u,
                    &mut raw_mass,
                );
                let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
                for i in 0..n {
                    let si = lut[i];
                    if si != u16::MAX {
                        let su = si as usize;
                        for p in 0..3 {
                            if raw_mass[p][su] > 1e-18 {
                                out[p][i] = (raw_u[p][su] / raw_mass[p][su]).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
                return out;
            }
        }
        4 => {
            // Exact 48-River average showdown equity on Turn.
            let (_, live_cards) = board_combos_and_live(board);
            let deck = Card::deck();
            let mut acc_u = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
            let mut acc_m = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
            let mut scratch = pokedr_core::multiway_cfr::Showdown3WScratch::new();
            for &ci_card in &live_cards {
                let mut cards5 = board.cards().to_vec();
                cards5.push(deck[ci_card]);
                let Ok(b5) = Board::new(cards5) else { continue };
                let Ok(prep) = PreparedTerminalBoard::cached(&b5) else { continue };
                let (_, lc5) = board_combos_and_live(&b5);
                let nc = prep.combos().len();
                let mut sub_r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                let mut lut = vec![u16::MAX; n];
                for (i, &(a, b)) in root_combos.iter().enumerate() {
                    if a as usize != ci_card && b as usize != ci_card {
                        if let Some(idx5) = prep.combo_index(deck[a as usize], deck[b as usize]) {
                            lut[i] = idx5 as u16;
                            for p in 0..3 {
                                sub_r[p][idx5] = reaches[p][i];
                            }
                        }
                    }
                }
                let pt = pokedr_core::multiway_cfr::PrecomputedRiverTiers::build(&prep, None);
                let active_mask = [vec![true; nc], vec![true; nc], vec![true; nc]];
                let mut raw_eq = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                let mut raw_u = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                let mut raw_mass = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                eval_3way_river_showdown_dual_with_mass(
                    &pt,
                    &lc5,
                    &[&sub_r[0], &sub_r[1], &sub_r[2]],
                    &eq13,
                    &active_mask,
                    &mut scratch,
                    &mut raw_eq,
                    &mut raw_u,
                    &mut raw_mass,
                );
                for i in 0..n {
                    let si = lut[i];
                    if si != u16::MAX {
                        let su = si as usize;
                        for p in 0..3 {
                            acc_u[p][i] += raw_u[p][su];
                            acc_m[p][i] += raw_mass[p][su];
                        }
                    }
                }
            }
            let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
            for p in 0..3 {
                for i in 0..n {
                    if acc_m[p][i] > 1e-18 {
                        out[p][i] = (acc_u[p][i] / acc_m[p][i]).clamp(0.0, 1.0);
                    }
                }
            }
            return out;
        }
        _ => {}
    }
    [vec![1.0 / 3.0; n], vec![1.0 / 3.0; n], vec![1.0 / 3.0; n]]
}

#[allow(clippy::type_complexity)]
fn extract_multiway_postflop_facts(
    canonical: &CanonicalSpot,
    mw: &CachedMultiwayPostflopSolve,
    folded_mask: u8,
    hero_action_raw: Option<&str>,
) -> Result<
    (
        HeroDecision,
        RangeContext,
        Vec<crate::simplify::SimplificationCandidate>,
        BTreeMap<String, f64>,
        BTreeMap<String, f64>,
    ),
    String,
> {
    let deck = Card::deck();
    let node = &mw.target_node;
    let n_acts = node.actions.len();
    let n_combos = mw.root_combos.len();
    let hero_slot = mw.hero_slot;

    let action_labels: Vec<String> = node
        .actions
        .iter()
        .map(|&a| format_mw_action(a, mw.norm_bb, mw.target_pot, mw.to_call, mw.max_to))
        .collect();

    let hero_ci = find_combo_index(&mw.root_combos, canonical.hero_cards.0, canonical.hero_cards.1)
        .ok_or_else(|| {
            format!(
                "hero hand {}{} not found on board {}",
                canonical.hero_cards.0, canonical.hero_cards.1, mw.board
            )
        })?;
    let eq3 = compute_3way_showdown_equities(&mw.board, &mw.root_combos, &node.reaches, folded_mask);
    let hero_eq = eq3[hero_slot][hero_ci];

    let mut hero_out_evs = Vec::with_capacity(n_acts);
    let mut best_ev = f64::NEG_INFINITY;
    let mut best_idx = 0usize;
    for a in 0..n_acts {
        let ev = mw_u_tilde_to_out_ev(
            canonical,
            &mw.surface,
            hero_slot,
            node.action_cond_ev_norm[a][hero_ci],
            mw.norm_bb,
        );
        if ev > best_ev {
            best_ev = ev;
            best_idx = a;
        }
        hero_out_evs.push(ev);
    }

    let mut action_rows = Vec::with_capacity(n_acts);
    let mut hero_freqs_map = BTreeMap::new();
    for a in 0..n_acts {
        let freq = node.avg_strategy[a][hero_ci];
        let rp_ev = hero_out_evs[a];
        let loss = (best_ev - rp_ev).max(0.0);
        hero_freqs_map.insert(action_labels[a].clone(), round4(freq));
        action_rows.push(ActionEvalRow {
            action: action_labels[a].clone(),
            freq: round4(freq),
            rp_ev: round3(rp_ev),
            rp_std: None,
            ev_loss_pt: round3(loss),
            decomp: ActionDecomposition::Postflop {
                showdown_eq: round4(hero_eq),
                eq6_draw_gap: 0.0,
                volatility: 0.0,
                nut_prob: round4(if hero_eq >= 0.70 { hero_eq } else { 0.0 }),
                p_tie: 0.0,
            },
        });
    }

    let (chosen_action, ev_loss_pt, severity) = if let Some(raw_act) = hero_action_raw {
        let idx = match_mw_action_str(
            raw_act,
            &node.actions,
            mw.norm_bb,
            mw.target_pot,
            mw.to_call,
            mw.max_to,
        )
        .ok_or_else(|| {
            format!(
                "hero_action {raw_act:?} did not match any legal 3-way postflop action ({action_labels:?})"
            )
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

    // Hero range & bucket breakdown.
    let mut combo_buckets: Vec<&'static str> = Vec::with_capacity(n_combos);
    let mut combo_w: Vec<f32> = Vec::with_capacity(n_combos);
    let mut overall_sums = vec![0.0f64; n_acts];
    let mut total_hero_w = 0.0f64;
    let mut hero_eq_sum = 0.0f64;
    let mut hero_nut_w = 0.0f64;
    let mut hero_by_bucket: BTreeMap<&'static str, (f64, Vec<f64>)> = BTreeMap::new();
    let mut strategy_flat = vec![0.0f32; n_acts * n_combos];
    let mut ev_flat = vec![0.0f64; n_acts * n_combos];

    for (ci, &(a_card, b_card)) in mw.root_combos.iter().enumerate() {
        let c1 = deck[a_card as usize];
        let c2 = deck[b_card as usize];
        let k = combo_index_1326(c1, c2).unwrap_or(0);
        let b = classify_postflop_hand(&mw.board, c1, c2, mw.flop_draws.as_deref(), k);
        let w = node.reaches[hero_slot][ci].max(0.0);
        combo_buckets.push(b);
        combo_w.push(w as f32);
        for a in 0..n_acts {
            strategy_flat[a * n_combos + ci] = node.avg_strategy[a][ci] as f32;
            ev_flat[a * n_combos + ci] = mw_u_tilde_to_out_ev(
                canonical,
                &mw.surface,
                hero_slot,
                node.action_cond_ev_norm[a][ci],
                mw.norm_bb,
            );
        }
        if w <= 1e-8 {
            continue;
        }
        total_hero_w += w;
        hero_eq_sum += w * eq3[hero_slot][ci];
        if eq3[hero_slot][ci] >= 0.70 {
            hero_nut_w += w;
        }
        let e = hero_by_bucket
            .entry(b)
            .or_insert_with(|| (0.0, vec![0.0; n_acts]));
        e.0 += w;
        for a in 0..n_acts {
            let p = node.avg_strategy[a][ci];
            overall_sums[a] += w * p;
            e.1[a] += w * p;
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

    // Combined live opponents range buckets (averaged across active non-hero seats).
    let mut opp_w_sum = 0.0f64;
    let mut opp_eq_sum = 0.0f64;
    let mut opp_nut_w = 0.0f64;
    let mut opp_buckets_raw: BTreeMap<&'static str, f64> = BTreeMap::new();
    for opp in 0..3 {
        if opp == hero_slot || (folded_mask & (1u8 << opp)) != 0 {
            continue;
        }
        let seat_tot: f64 = node.reaches[opp].iter().copied().sum();
        if seat_tot <= 1e-12 {
            continue;
        }
        for (ci, &(a_card, b_card)) in mw.root_combos.iter().enumerate() {
            let w = node.reaches[opp][ci] / seat_tot;
            if w <= 1e-8 {
                continue;
            }
            let c1 = deck[a_card as usize];
            let c2 = deck[b_card as usize];
            let k = combo_index_1326(c1, c2).unwrap_or(0);
            let b = classify_postflop_hand(&mw.board, c1, c2, mw.flop_draws.as_deref(), k);
            opp_w_sum += w;
            opp_eq_sum += w * eq3[opp][ci];
            if eq3[opp][ci] >= 0.70 {
                opp_nut_w += w;
            }
            *opp_buckets_raw.entry(b).or_insert(0.0) += w;
        }
    }
    let villain_bucket_shares_pct: BTreeMap<String, f64> = opp_buckets_raw
        .into_iter()
        .map(|(k, v)| (k.to_string(), round1(100.0 * v / opp_w_sum.max(1e-12))))
        .collect();

    let hero_k = combo_index_1326(canonical.hero_cards.0, canonical.hero_cards.1).unwrap_or(0);
    let hero_bucket = classify_postflop_hand(
        &mw.board,
        canonical.hero_cards.0,
        canonical.hero_cards.1,
        mw.flop_draws.as_deref(),
        hero_k,
    );
    let mut hero_draws = Vec::new();
    if let Some(ref dt) = mw.flop_draws {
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

    let aggr_acts: Vec<bool> = node
        .actions
        .iter()
        .map(|a| {
            matches!(
                a,
                MultiwayAction::Bet(_) | MultiwayAction::Raise(_) | MultiwayAction::AllIn(_)
            )
        })
        .collect();
    let mut blocker_deltas = Vec::new();
    if let Some(ref dt) = mw.flop_draws {
        for (feat_name, pred) in [
            ("FlushDraw", &dt.fd_front_flag as &[f32; NUM_PRIVATE_COMBOS]),
            ("BackdoorFD", &dt.bdfd_rank as &[f32; NUM_PRIVATE_COMBOS]),
            ("NutFlushBlocker", &dt.flush_blk_rank as &[f32; NUM_PRIVATE_COMBOS]),
            ("StraightDraw", &dt.str_outs_norm as &[f32; NUM_PRIVATE_COMBOS]),
        ] {
            let (mut w_on, mut ag_on, mut w_off, mut ag_off) = (0.0, 0.0, 0.0, 0.0);
            for (ci, &(a_card, b_card)) in mw.root_combos.iter().enumerate() {
                let w = combo_w[ci] as f64;
                if w <= 1e-8 {
                    continue;
                }
                let k = combo_index_1326(deck[a_card as usize], deck[b_card as usize]).unwrap_or(0);
                let ag: f64 = (0..n_acts)
                    .filter(|&a| aggr_acts[a])
                    .map(|a| node.avg_strategy[a][ci])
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

    let simplifications = postflop_simplification_candidates(
        &action_labels,
        &combo_buckets,
        &combo_w,
        &strategy_flat,
        &ev_flat,
        hero_bucket,
    );

    let range_context = RangeContext::Postflop {
        board: mw.board.cards().iter().map(|c| c.to_string()).collect(),
        overall_freqs: overall_freqs.clone(),
        hero_range_eq: round4(hero_eq_sum / total_hero_w.max(1e-12)),
        villain_range_eq: round4(opp_eq_sum / opp_w_sum.max(1e-12)),
        hero_nut_share_pct: round1(100.0 * hero_nut_w / total_hero_w.max(1e-12)),
        villain_nut_share_pct: round1(100.0 * opp_nut_w / opp_w_sum.max(1e-12)),
        hero_buckets,
        villain_bucket_shares_pct,
        hero_hand_anatomy: PostflopHandAnatomy {
            bucket: hero_bucket.to_string(),
            eq: round4(hero_eq),
            eq6_draw_gap: 0.0,
            volatility: 0.0,
            nut_prob: round4(if hero_eq >= 0.70 { hero_eq } else { 0.0 }),
            p_tie: 0.0,
            draws: hero_draws,
            blocks_villain_top10_pct: 0.0,
            blocks_villain_fd_pct: 0.0,
        },
        blocker_deltas,
        game_plan: None,
    };

    Ok((
        hero_decision,
        range_context,
        simplifications,
        hero_freqs_map,
        overall_freqs,
    ))
}

#[allow(clippy::too_many_arguments)]
fn compute_3way_chipev_diff(
    canonical: &CanonicalSpot,
    board: &Board,
    reaches: &[Vec<f64>; 3],
    street_inputs: &[&PostflopActionInput],
    seat_names: &[String; 3],
    cur_pot: u32,
    cur_stacks: [u32; 3],
    cur_folded_mask: u8,
    cur_allin_mask: u8,
    hero_slot: usize,
    v161_opt: Option<&Arc<ValueNetLeafEvaluator>>,
    mw_flop_net_opt: Option<&Arc<MultiwayFlopEndNet>>,
    base_hero_freqs: &BTreeMap<String, f64>,
    base_overall: &BTreeMap<String, f64>,
) -> Result<Option<ContrastiveDiffEntry>, String> {
    let surf = MultiwayUtilitySurface3::chipev(cur_pot, cur_stacks);
    let payoff = MultiwayPayoffModel::chipev(&surf);
    let tree_cfg = mw_tree_config_for_street(canonical.street);
    let tree = MultiwayGameTree::build_with_masks(
        board,
        &tree_cfg,
        &payoff,
        cur_folded_mask,
        cur_allin_mask,
    )?;
    let cfr_cfg = mw_cfr_config(Precision::Fast, canonical.street, true);
    let sol = if canonical.street == SpotStreet::Flop {
        let Some(v161) = v161_opt else { return Ok(None) };
        let bridge = build_flop_bridge(
            Arc::clone(v161),
            mw_flop_net_opt.cloned(),
            surf.clone(),
            canonical,
            &[],
            RakeConfig::NONE,
            (0.0, 0.0, 0.0),
            true,
        );
        bridge.register_flop_root_active(
            board,
            &tree.root_combos,
            &[&reaches[0], &reaches[1], &reaches[2]],
        );
        solve_multiway_cfr(
            &tree,
            &surf,
            &[&reaches[0], &reaches[1], &reaches[2]],
            &cfr_cfg,
            Some(&bridge),
        )?
    } else {
        solve_multiway_cfr(
            &tree,
            &surf,
            &[&reaches[0], &reaches[1], &reaches[2]],
            &cfr_cfg,
            None,
        )?
    };
    let walked = walk_mw_street_actions(
        &tree,
        &sol,
        street_inputs,
        seat_names,
        cur_pot,
        cur_stacks,
        cur_folded_mask,
        cur_allin_mask,
        canonical.bb,
        reaches,
    )?;
    let Some(node) = sol
        .street_decisions
        .iter()
        .find(|n| n.node_id == walked.node_id)
    else {
        return Ok(None);
    };
    let Some(hero_ci) = find_combo_index(
        &tree.root_combos,
        canonical.hero_cards.0,
        canonical.hero_cards.1,
    ) else {
        return Ok(None);
    };
    let to_call = walked
        .highest_bet
        .saturating_sub(walked.street_bets[hero_slot]);
    let max_to = walked.street_bets[hero_slot].saturating_add(walked.rem_stacks[hero_slot]);
    let n_acts = node.actions.len();
    let labels: Vec<String> = node
        .actions
        .iter()
        .map(|&a| format_mw_action(a, POSTFLOP_NORM_BB, walked.pot, to_call, max_to))
        .collect();

    let mut alt_hero = BTreeMap::new();
    let mut best_a = 0usize;
    let mut best_ev = f64::NEG_INFINITY;
    for a in 0..n_acts {
        alt_hero.insert(labels[a].clone(), round4(node.avg_strategy[a][hero_ci]));
        let ev = node.action_cond_ev_norm[a][hero_ci];
        if ev > best_ev {
            best_ev = ev;
            best_a = a;
        }
    }
    let mut overall_sums = vec![0.0f64; n_acts];
    let mut tot_w = 0.0f64;
    for ci in 0..tree.root_combos.len() {
        let w = node.reaches[hero_slot][ci].max(0.0);
        if w <= 1e-8 {
            continue;
        }
        tot_w += w;
        for a in 0..n_acts {
            overall_sums[a] += w * node.avg_strategy[a][ci];
        }
    }
    let alt_overall: BTreeMap<String, f64> = (0..n_acts)
        .map(|a| (labels[a].clone(), round4(overall_sums[a] / tot_w.max(1e-12))))
        .collect();

    let mut hero_deltas = BTreeMap::new();
    for k in base_hero_freqs.keys().chain(alt_hero.keys()) {
        let b = base_hero_freqs.get(k).copied().unwrap_or(0.0);
        let a = alt_hero.get(k).copied().unwrap_or(0.0);
        hero_deltas.insert(k.clone(), round4(b - a));
    }
    let mut range_deltas = BTreeMap::new();
    for k in base_overall.keys().chain(alt_overall.keys()) {
        let b = base_overall.get(k).copied().unwrap_or(0.0);
        let a = alt_overall.get(k).copied().unwrap_or(0.0);
        range_deltas.insert(k.clone(), round4(b - a));
    }

    Ok(Some(ContrastiveDiffEntry {
        baseline_label: "chipev".to_string(),
        hero_best_action: labels.get(best_a).cloned().unwrap_or_default(),
        hero_freqs: alt_hero,
        hero_freq_deltas: hero_deltas,
        overall_range_deltas: range_deltas,
    }))
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

#[cfg(test)]
mod tests {
    use crate::config::CoachConfig;
    use crate::factsheet::{
        AnalyzeRequest, CompareOverrides, InspectQuery, analyze_spot, compare_spots,
        inspect_cached_spot,
    };
    use crate::hand_history::{ImportHhRequest, import_and_review_hh};
    use crate::runtime::CoachRuntime;
    use crate::spot::{
        HeroSpec, PostflopActionInput, PostflopSpec, Precision, PreflopActionInput, SpotInput,
        SpotStreet, TableSpec,
    };
    use crate::store::CoachStore;
    use pokedr_agent::{
        MultiwayFlopEndNet, MultiwayPreflopFlopAvgNet, WeightCodec, compute_preflop_equity_table,
    };
    use std::path::PathBuf;
    use std::sync::Arc;

    struct TempModelFiles {
        pf3w: PathBuf,
        mwf: PathBuf,
    }

    impl TempModelFiles {
        fn create(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "pokedr_coach_3w_test_{tag}_{}",
                std::process::id()
            ));
            let _ = std::fs::create_dir_all(&dir);
            let pf3w = dir.join("preflop_3way_v1.pdrpf3w");
            let mwf = dir.join("mw_flop_end_v1.pdrmwf");

            let eq = compute_preflop_equity_table(64, 42);
            let net_pf3w = MultiwayPreflopFlopAvgNet::neutral_test_model(&eq);
            let mut buf_pf3w = Vec::new();
            net_pf3w.write_to(&mut buf_pf3w, WeightCodec::Bf16).unwrap();
            std::fs::write(&pf3w, &buf_pf3w).unwrap();

            let net_mwf = MultiwayFlopEndNet::neutral_test_model();
            let mut buf_mwf = Vec::new();
            net_mwf.write_to(&mut buf_mwf, WeightCodec::Bf16).unwrap();
            std::fs::write(&mwf, &buf_mwf).unwrap();

            Self { pf3w, mwf }
        }
    }

    impl Drop for TempModelFiles {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.pf3w);
            let _ = std::fs::remove_file(&self.mwf);
            if let Some(p) = self.pf3w.parent() {
                let _ = std::fs::remove_dir(p);
            }
        }
    }

    fn make_3way_runtime(tmp: &TempModelFiles) -> Arc<CoachRuntime> {
        let mut cfg = CoachConfig::default();
        cfg.pfvn_3w_path = Some(tmp.pf3w.clone());
        cfg.mw_flop_vnet_path = Some(tmp.mwf.clone());
        let store = CoachStore::open_in_memory().unwrap();
        CoachRuntime::start(cfg, store)
    }

    #[test]
    fn mw_helpers_cache_key_and_folded_showdown_equity_exact() {
        use super::{compute_3way_showdown_equities, format_mw_action, match_mw_action_str};
        use crate::runtime::preflop_tree_cache_key;
        use pokedr_agent::MttPreflopSpot;
        use pokedr_core::{Board, MultiwayAction, board_combos_and_live};
        use std::str::FromStr;

        // 1. Preflop tree cache key must distinguish max_flop_players (2 vs 3) and has_3way_net
        let sp2 = MttPreflopSpot::new(vec![3000; 3], 50, 100, 0, 0, vec![1.0])
            .with_max_flop_players(2);
        let sp3 = MttPreflopSpot::new(vec![3000; 3], 50, 100, 0, 0, vec![1.0])
            .with_max_flop_players(3);
        assert_ne!(
            preflop_tree_cache_key(&sp2, false),
            preflop_tree_cache_key(&sp3, false)
        );
        assert_ne!(
            preflop_tree_cache_key(&sp3, false),
            preflop_tree_cache_key(&sp3, true)
        );

        // 2. Action formatting & matching roundtrip
        let acts = vec![
            MultiwayAction::Check,
            MultiwayAction::Bet(330),
            MultiwayAction::Bet(750),
            MultiwayAction::AllIn(2000),
        ];
        assert_eq!(format_mw_action(acts[0], 100, 1000, 0, 2000), "Check");
        assert_eq!(match_mw_action_str("check", &acts, 100, 1000, 0, 2000), Some(0));
        assert_eq!(match_mw_action_str("bet 3.3bb", &acts, 100, 1000, 0, 2000), Some(1));
        assert_eq!(match_mw_action_str("bet 75%", &acts, 100, 1000, 0, 2000), Some(2));
        assert_eq!(match_mw_action_str("allin", &acts, 100, 1000, 0, 2000), Some(3));

        // 3. Folded-seat River showdown equity: seat 0 folded with nut hand, seats 1 & 2 split remaining equity to 1.0
        let board = Board::from_str("AsKdQh7c2s").unwrap();
        let (combos, _) = board_combos_and_live(&board);
        let n = combos.len();
        let mut reaches = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for i in 0..n {
            if i % 5 == 0 {
                reaches[0][i] = 1.0;
            }
            if i % 7 == 0 {
                reaches[1][i] = 1.0;
            }
            if i % 11 == 0 {
                reaches[2][i] = 1.0;
            }
        }
        let eq_folded0 = compute_3way_showdown_equities(&board, &combos, &reaches, 1u8 << 0);
        // Folded seat 0 gets 0 equity everywhere, and live seats 1 & 2 have >0 equity.
        assert!(eq_folded0[0].iter().all(|&e| e == 0.0));
        let avg1: f64 = eq_folded0[1].iter().sum::<f64>() / n as f64;
        let avg2: f64 = eq_folded0[2].iter().sum::<f64>() / n as f64;
        assert!(avg1 > 0.35 && avg2 > 0.35, "avg1={avg1}, avg2={avg2}");
        assert!((avg1 + avg2 - 1.0).abs() < 0.05, "avg1+avg2={}", avg1 + avg2);
    }

    #[test]
    fn end_to_end_3way_preflop_postflop_inspect_compare_and_hh() {
        let tmp = TempModelFiles::create("e2e");
        let rt = make_3way_runtime(&tmp);
        assert!(rt.has_3way_preflop_model());
        assert!(rt.has_3way_postflop_model());

        // Require base HU models (`preflop_flop_avg_v3_icm_gen3.pdrpfvn`, `flop_end_v161_gen1_opt.pdrvn`)
        // to be present (embedded or in work/models) for the postflop bridge.
        if rt.flop_vnet_eval().unwrap().is_none() {
            eprintln!("skipping e2e 3-way test: flop_end_v161_gen1_opt.pdrvn not found");
            return;
        }

        let base_table = TableSpec {
            stacks_bb: Some(vec![20.0, 20.0, 20.0]),
            stacks: None,
            level: None,
            sb: Some(50),
            bb: Some(100),
            ante: Some(0),
            bb_ante: None,
            fgs_depth: Some(0),
            allow_any_seat_limp: Some(false),
            max_flop_players: None,
            rake_rate: None,
            rake_cap_bb: None,
            no_flop_no_drop: None,
            open_size_bb: None,
        };

        // 1. 3-way Preflop overcall decision (BTN open, SB call, BB to act) + Meta Matrix + Compare (2 vs 3)
        let pf_spot = SpotInput {
            preset: "legend_base".to_string(),
            custom_payouts: None,
            table: base_table.clone(),
            hero: HeroSpec {
                seat: "BB".to_string(),
                hand: "9s8s".to_string(),
            },
            street: SpotStreet::Preflop,
            preflop_history: vec![
                PreflopActionInput {
                    seat: Some("BTN".to_string()),
                    action: "open".to_string(),
                    to_bb: Some(2.0),
                    to_chips: None,
                },
                PreflopActionInput {
                    seat: Some("SB".to_string()),
                    action: "call".to_string(),
                    to_bb: None,
                    to_chips: None,
                },
            ],
            postflop: None,
        };
        let pf_fs = analyze_spot(
            &rt,
            &AnalyzeRequest {
                spot_id: None,
                spot: Some(pf_spot),
                hero_action: Some("call".to_string()),
                precision: Precision::Fast,
                include_chipev_diff: true,
                include_static_icm_diff: "never".to_string(),
                include_meta_matrix: true,
            },
        )
        .expect("3-way preflop analyze_spot should succeed");
        assert_eq!(pf_fs.solve_meta.confidence_tier, "neural_leaf_pfvn_3way");
        assert!(
            pf_fs
                .hero_decision
                .actions
                .iter()
                .any(|a| a.action.eq_ignore_ascii_case("call")),
            "3-way preflop BB overcall should include legal `Call`, got: {:?}",
            pf_fs.hero_decision.actions
        );
        let pf_freq_sum: f64 = pf_fs.hero_decision.actions.iter().map(|a| a.freq).sum();
        assert!((pf_freq_sum - 1.0).abs() < 1e-2, "pf_freq_sum={pf_freq_sum}");
        assert!(pf_fs.meta_payoff_matrix.is_some());
        assert!(pf_fs.contrastive_diffs.vs_chipev.is_some());

        let cmp = compare_spots(
            &rt,
            &pf_fs.spot_id,
            &CompareOverrides {
                max_flop_players: Some(2),
                ..Default::default()
            },
            Precision::Fast,
        )
        .expect("compare_spots max_flop_players 3 vs 2 should succeed");
        assert_ne!(cmp["base_spot_id"], cmp["variant_spot_id"]);
        let var_actions = cmp["variant_hero_decision"]["actions"].as_array().unwrap();
        assert!(
            !var_actions.iter().any(|a| {
                a["action"]
                    .as_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("call"))
            }),
            "2-way variant should disallow 3-way non-all-in overcall: {var_actions:?}"
        );

        // 2. 3-way Flop non-root decision (SB check, BB check, BTN to act) + ChipEV diff + coach_inspect
        let flop_spot = SpotInput {
            preset: "legend_base".to_string(),
            custom_payouts: None,
            table: base_table.clone(),
            hero: HeroSpec {
                seat: "BTN".to_string(),
                hand: "AsKd".to_string(),
            },
            street: SpotStreet::Flop,
            preflop_history: vec![
                PreflopActionInput {
                    seat: Some("BTN".to_string()),
                    action: "open".to_string(),
                    to_bb: Some(2.0),
                    to_chips: None,
                },
                PreflopActionInput {
                    seat: Some("SB".to_string()),
                    action: "call".to_string(),
                    to_bb: None,
                    to_chips: None,
                },
                PreflopActionInput {
                    seat: Some("BB".to_string()),
                    action: "call".to_string(),
                    to_bb: None,
                    to_chips: None,
                },
            ],
            postflop: Some(PostflopSpec {
                board: vec!["Ts".to_string(), "7s".to_string(), "2d".to_string()],
                history: vec![
                    PostflopActionInput {
                        street: "flop".to_string(),
                        seat: Some("SB".to_string()),
                        action: "check".to_string(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "flop".to_string(),
                        seat: Some("BB".to_string()),
                        action: "check".to_string(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                ],
            }),
        };
        let flop_fs = analyze_spot(
            &rt,
            &AnalyzeRequest {
                spot_id: None,
                spot: Some(flop_spot),
                hero_action: Some("check".to_string()),
                precision: Precision::Fast,
                include_chipev_diff: true,
                include_static_icm_diff: "never".to_string(),
                include_meta_matrix: false,
            },
        )
        .expect("3-way flop analyze_spot should succeed");
        assert_eq!(flop_fs.solve_meta.confidence_tier, "neural_leaf_v3w_icm");
        assert!(flop_fs.hero_decision.actions.len() >= 2);
        let flop_freq_sum: f64 = flop_fs.hero_decision.actions.iter().map(|a| a.freq).sum();
        assert!(
            (flop_freq_sum - 1.0).abs() < 1e-2,
            "flop_freq_sum={flop_freq_sum}"
        );
        for a in &flop_fs.hero_decision.actions {
            assert!(a.rp_ev.is_finite(), "non-finite rp_ev: {a:?}");
        }
        assert!(flop_fs.contrastive_diffs.vs_chipev.is_some());

        // Cached inspection: hand + bucket_detail
        let insp_hand = inspect_cached_spot(
            &rt,
            &flop_fs.spot_id,
            &InspectQuery {
                kind: "hand".to_string(),
                hand: Some("AcAd".to_string()),
                bucket: None,
                node_key: None,
                action_taken: None,
            },
        )
        .expect("3-way hand inspect should succeed");
        assert_eq!(insp_hand["multiway_seats"].as_array().unwrap().len(), 3);
        assert!(!insp_hand["actions"].as_array().unwrap().is_empty());

        let insp_bucket = inspect_cached_spot(
            &rt,
            &flop_fs.spot_id,
            &InspectQuery {
                kind: "bucket_detail".to_string(),
                hand: None,
                bucket: Some("Overpair".to_string()),
                node_key: None,
                action_taken: None,
            },
        )
        .expect("3-way bucket_detail inspect should succeed");
        assert_eq!(insp_bucket["multiway_seats"].as_array().unwrap().len(), 3);
        assert!(!insp_bucket["sample_combos"].as_array().unwrap().is_empty());

        // 3. 3-way Flop -> Turn -> River with SB folding on Flop (tests folded-mask card removal!)
        let river_spot = SpotInput {
            preset: "chipev".to_string(),
            custom_payouts: None,
            table: base_table,
            hero: HeroSpec {
                seat: "BB".to_string(),
                hand: "Tc9c".to_string(),
            },
            street: SpotStreet::River,
            preflop_history: vec![
                PreflopActionInput {
                    seat: Some("BTN".to_string()),
                    action: "open".to_string(),
                    to_bb: Some(2.0),
                    to_chips: None,
                },
                PreflopActionInput {
                    seat: Some("SB".to_string()),
                    action: "call".to_string(),
                    to_bb: None,
                    to_chips: None,
                },
                PreflopActionInput {
                    seat: Some("BB".to_string()),
                    action: "call".to_string(),
                    to_bb: None,
                    to_chips: None,
                },
            ],
            postflop: Some(PostflopSpec {
                board: vec![
                    "Ts".to_string(),
                    "7s".to_string(),
                    "2d".to_string(),
                    "Qh".to_string(),
                    "3c".to_string(),
                ],
                history: vec![
                    PostflopActionInput {
                        street: "flop".to_string(),
                        seat: Some("SB".to_string()),
                        action: "check".to_string(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "flop".to_string(),
                        seat: Some("BB".to_string()),
                        action: "check".to_string(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "flop".to_string(),
                        seat: Some("BTN".to_string()),
                        action: "bet".to_string(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: Some(33.0),
                    },
                    PostflopActionInput {
                        street: "flop".to_string(),
                        seat: Some("SB".to_string()),
                        action: "fold".to_string(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "flop".to_string(),
                        seat: Some("BB".to_string()),
                        action: "call".to_string(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "turn".to_string(),
                        seat: Some("BB".to_string()),
                        action: "check".to_string(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "turn".to_string(),
                        seat: Some("BTN".to_string()),
                        action: "check".to_string(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                ],
            }),
        };
        let river_fs = analyze_spot(
            &rt,
            &AnalyzeRequest {
                spot_id: None,
                spot: Some(river_spot),
                hero_action: Some("check".to_string()),
                precision: Precision::Fast,
                include_chipev_diff: false,
                include_static_icm_diff: "never".to_string(),
                include_meta_matrix: false,
            },
        )
        .expect("3-way river with folded SB should succeed");
        assert_eq!(river_fs.solve_meta.confidence_tier, "exact_river_3way");
        assert!(
            river_fs
                .solve_meta
                .caveats
                .iter()
                .any(|c| c.contains("2-live contenders")),
            "expected 2-live contenders caveat, got: {:?}",
            river_fs.solve_meta.caveats
        );
        let rv_freq_sum: f64 = river_fs.hero_decision.actions.iter().map(|a| a.freq).sum();
        assert!((rv_freq_sum - 1.0).abs() < 1e-2, "rv_freq_sum={rv_freq_sum}");

        // 4. 3-way Hand History review (3-max table -> preflop overcall + 2 flop 3-way decisions all solved!)
        let hh_3way = r#"Poker Hand #RC777001: Hold'em No Limit ($0.25/$0.50) - 2026/12/31 20:00:00
Table 'RushAndCash3W' 3-max Seat #1 is the button
Seat 1: PlayerBTN ($15.00 in chips)
Seat 2: PlayerSB ($15.00 in chips)
Seat 3: Hero ($15.00 in chips)
PlayerSB: posts small blind $0.25
Hero: posts big blind $0.50
*** HOLE CARDS ***
Dealt to Hero [9s 8s]
PlayerBTN: raises $0.50 to $1.00
PlayerSB: calls $0.75
Hero: calls $0.50
*** FLOP *** [Ts 7s 2d]
PlayerSB: checks
Hero: checks
PlayerBTN: bets $1.00
PlayerSB: folds
Hero: calls $1.00
*** SUMMARY ***
Total pot $5.00 | Rake $0.25
"#;
        let hh_res = import_and_review_hh(
            &rt,
            &ImportHhRequest {
                text: Some(hh_3way.to_string()),
                path: None,
                preset: "chipev".to_string(),
                custom_payouts: None,
                rake_rate: None,
                rake_cap_bb: None,
                no_flop_no_drop: None,
                hero_name: None,
                analyze: true,
                precision: Precision::Fast,
                max_decisions: Some(10),
                streets: None,
                min_pot_bb: None,
                record_attempts: false,
            },
        )
        .expect("3-way HH review should succeed");
        assert_eq!(hh_res.decisions_total, 3);
        assert_eq!(hh_res.decisions_analyzed, 3, "hh_res={hh_res:#?}");
        assert_eq!(hh_res.decisions_skipped_multiway, 0);
        for d in &hh_res.hands[0].decisions {
            assert!(d.error.is_none(), "decision error: {d:?}");
            assert!(d.skipped_reason.is_none(), "decision skipped: {d:?}");
            assert!(d.best_action.is_some(), "missing best_action: {d:?}");
        }
    }
}
