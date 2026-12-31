use crate::preset::PayoutPreset;
use crate::spot::{CanonicalSpot, format_mtt_action};
use pokedr_agent::{
    MttDecisionSummary, MttNodeLock, MttPreflopSolution, MttPreflopStopConfig,
    MultiwayPreflopFlopAvgNet, NUM_CLASSES_169, PreflopEquityTable, PreflopFlopAvgNet,
    solve_mtt_preflop_with_stop,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeLockOverride {
    /// Opponent meta profile: `"gto_icm"`, `"overfold_reg"`, `"chipev_fish"`, `"mixed_2600"`, or `"custom"`.
    #[serde(default = "default_profile")]
    pub opponent_profile: String,
    /// Optional specific preflop decision node key to shift (None = all non-Hero decision nodes).
    #[serde(default)]
    pub target_node_key: Option<String>,
    /// Optional additive shift on Fold probability (`+0.15` = +15% overfold, `-0.15` = +15% stickier).
    #[serde(default)]
    pub fold_delta: f32,
    /// Optional additive shift on Call probability (`+0.15` = +15% wider calling station).
    #[serde(default)]
    pub call_delta: f32,
    /// Remove opponent raises / 3-bet shoves facing an open or bet (redirects into Call).
    #[serde(default)]
    pub suppress_raises: bool,
}

fn default_profile() -> String {
    "gto_icm".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaActionPayoffRow {
    pub action: String,
    pub rp_ev_vs_gto_icm: f64,
    pub rp_ev_vs_overfold_reg: f64,
    pub rp_ev_vs_chipev_fish: f64,
    pub rp_std_vs_gto: f64,
    pub worst_case_meta_ev: f64,
    /// Max regret `(best_ev_in_profile - action_ev_in_profile)` across `{gto_icm, overfold_reg, chipev_fish}`.
    pub max_meta_regret_pt: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaPayoffMatrix {
    pub hero_hand: String,
    pub recommended_robust_action: String,
    pub best_action_by_profile: BTreeMap<String, String>,
    pub rows: Vec<MetaActionPayoffRow>,
}

/// Build an amplified survival-fear payout preset (concave power warp `p^0.55`) to synthesize
/// a coherent, hand-ordered "survival-paranoid 2600 reg" strategy whose BF is ~1.5x higher than true base rate.
pub fn overfold_reg_payout_preset(base: &PayoutPreset, n_players: usize) -> PayoutPreset {
    if base.is_chipev {
        return base.clone();
    }
    let raw = base.solver_payouts_for(n_players);
    let max_p = raw.iter().copied().fold(0.0f64, f64::max).max(1e-9);
    let min_p = raw.iter().copied().fold(f64::INFINITY, f64::min);
    let span = (max_p - min_p).max(1e-9);
    let warped: Vec<f64> = raw
        .iter()
        .map(|&p| {
            let norm = ((p - min_p) / span).clamp(0.0, 1.0);
            // Concave warp: staying alive out of last place is heavily rewarded; 1st vs 2nd flattens.
            min_p + span * norm.powf(0.55)
        })
        .collect();
    PayoutPreset {
        name: "overfold_reg_perceived".to_string(),
        raw_rp_payouts: warped.clone(),
        solver_payouts: warped,
        rp_offset: base.rp_offset,
        is_chipev: false,
        default_rake_rate: 0.0,
        default_rake_cap_bb: 0.0,
        default_no_flop_no_drop: true,
        default_ante_bb: base.default_ante_bb,
        default_stack_bb: base.default_stack_bb,
        ev_unit: base.ev_unit.clone(),
    }
}

/// Build a preflop `MttNodeLock` representing non-Hero opponents under the requested `NodeLockOverride`.
#[allow(clippy::too_many_arguments)]
pub fn build_preflop_node_lock(
    canonical: &CanonicalSpot,
    base_gto_sol: &MttPreflopSolution,
    spec: &NodeLockOverride,
    pvn: &PreflopFlopAvgNet,
    pvn_3w: Option<&MultiwayPreflopFlopAvgNet>,
    eq_table: &PreflopEquityTable,
    max_flop_players: usize,
    iters: u32,
) -> Result<MttNodeLock, String> {
    let has_shift = spec.fold_delta.abs() > 1e-6 || spec.call_delta.abs() > 1e-6 || spec.suppress_raises;
    let apply_on = |sol: &MttPreflopSolution| -> MttNodeLock {
        if has_shift {
            MttNodeLock::from_solution_with_shift(
                sol,
                Some(canonical.hero_seat),
                spec.target_node_key.as_deref(),
                spec.fold_delta,
                spec.call_delta,
                spec.suppress_raises,
            )
        } else {
            MttNodeLock::from_solution_excluding_seat(sol, Some(canonical.hero_seat))
        }
    };
    let fast_stop = MttPreflopStopConfig::until_converged(
        0.03,
        iters.min(80),
        Some(Duration::from_secs(15)),
    );
    let max_allin = max_flop_players.clamp(2, 3);
    let profile = spec.opponent_profile.trim().to_ascii_lowercase();
    match profile.as_str() {
        "chipev" | "chipev_fish" | "fish" => {
            let cev = PayoutPreset::chipev();
            let cev_spot = canonical.build_mtt_spot_with_max_flop(
                Some(&cev),
                Some(0),
                Some(max_allin),
                max_flop_players,
            );
            let cev_sol = solve_mtt_preflop_with_stop(
                cev_spot,
                pvn,
                pvn_3w,
                Some(eq_table),
                fast_stop,
                None,
            )?;
            Ok(apply_on(&cev_sol))
        }
        "overfold" | "overfold_reg" | "survival_reg" | "nit" => {
            let warped = overfold_reg_payout_preset(&canonical.preset, canonical.stacks.len());
            let ov_spot = canonical.build_mtt_spot_with_max_flop(
                Some(&warped),
                Some(canonical.fgs_depth),
                Some(max_allin),
                max_flop_players,
            );
            let ov_sol = solve_mtt_preflop_with_stop(
                ov_spot,
                pvn,
                pvn_3w,
                Some(eq_table),
                fast_stop,
                None,
            )?;
            Ok(apply_on(&ov_sol))
        }
        "mixed" | "mixed_2600" => {
            let cev = PayoutPreset::chipev();
            let cev_spot = canonical.build_mtt_spot_with_max_flop(
                Some(&cev),
                Some(0),
                Some(max_allin),
                max_flop_players,
            );
            let cev_sol = solve_mtt_preflop_with_stop(
                cev_spot,
                pvn,
                pvn_3w,
                Some(eq_table),
                fast_stop,
                None,
            )?;
            let lk_gto = apply_on(base_gto_sol);
            let lk_cev = apply_on(&cev_sol);
            Ok(MttNodeLock::blend(&lk_gto, &lk_cev, 0.50))
        }
        _ => Ok(apply_on(base_gto_sol)),
    }
}

/// Compute the 3-archetype Preflop ICM-Comprehension Meta Payoff Matrix for Hero's hand:
/// `{gto_icm, overfold_reg, chipev_fish}` all evaluated under TRUE Poker Chase (`canonical.preset` + FGS)!
#[allow(clippy::too_many_arguments)]
pub fn compute_preflop_meta_matrix(
    canonical: &CanonicalSpot,
    gto_sol: &MttPreflopSolution,
    chipev_sol_opt: Option<&MttPreflopSolution>,
    node_key: &str,
    pvn: &PreflopFlopAvgNet,
    pvn_3w: Option<&MultiwayPreflopFlopAvgNet>,
    eq_table: &PreflopEquityTable,
    max_flop_players: usize,
    fast_iters: u32,
) -> Result<Option<MetaPayoffMatrix>, String> {
    if canonical.preset.is_chipev {
        return Ok(None);
    }
    let Some(gto_dec) = gto_sol.decision(node_key) else {
        return Ok(None);
    };

    let fast_stop = MttPreflopStopConfig::until_converged(
        0.03,
        fast_iters.min(80),
        Some(Duration::from_secs(15)),
    );
    let max_allin = max_flop_players.clamp(2, 3);

    // 1. Obtain opponent strategies under ChipEV (reuse already-computed `vs_chipev` if available!)
    let owned_cev;
    let cev_sol = match chipev_sol_opt {
        Some(s) => s,
        None => {
            let cev = PayoutPreset::chipev();
            let cev_spot = canonical.build_mtt_spot_with_max_flop(
                Some(&cev),
                Some(0),
                Some(max_allin),
                max_flop_players,
            );
            owned_cev = solve_mtt_preflop_with_stop(
                cev_spot,
                pvn,
                pvn_3w,
                Some(eq_table),
                fast_stop,
                None,
            )?;
            &owned_cev
        }
    };
    let lk_cev = MttNodeLock::from_solution_excluding_seat(cev_sol, Some(canonical.hero_seat));

    // 2. Obtain opponent strategies under survival-paranoid 2600 reg (`overfold_reg`)
    let warped = overfold_reg_payout_preset(&canonical.preset, canonical.stacks.len());
    let ov_spot = canonical.build_mtt_spot_with_max_flop(
        Some(&warped),
        Some(canonical.fgs_depth),
        Some(max_allin),
        max_flop_players,
    );
    let ov_sol = solve_mtt_preflop_with_stop(
        ov_spot,
        pvn,
        pvn_3w,
        Some(eq_table),
        fast_stop,
        None,
    )?;
    let lk_ov = MttNodeLock::from_solution_excluding_seat(&ov_sol, Some(canonical.hero_seat));

    // 3. Evaluate Hero's TRUE Poker Chase (`canonical.preset` + FGS) Best Response & per-action RP-EV
    // against each locked opponent meta profile! (Only Hero nodes update -> converges in ~30 iters!)
    let br_stop = MttPreflopStopConfig::until_converged(
        0.02,
        fast_iters.clamp(30, 60),
        Some(Duration::from_secs(15)),
    );
    let true_spot_cev = canonical.build_mtt_spot_with_max_flop(
        None,
        None,
        Some(max_allin),
        max_flop_players,
    );
    let hero_vs_cev = solve_mtt_preflop_with_stop(
        true_spot_cev,
        pvn,
        pvn_3w,
        Some(eq_table),
        br_stop,
        Some(&lk_cev),
    )?;
    let true_spot_ov = canonical.build_mtt_spot_with_max_flop(
        None,
        None,
        Some(max_allin),
        max_flop_players,
    );
    let hero_vs_ov = solve_mtt_preflop_with_stop(
        true_spot_ov,
        pvn,
        pvn_3w,
        Some(eq_table),
        br_stop,
        Some(&lk_ov),
    )?;

    let (Some(dec_cev), Some(dec_ov)) = (hero_vs_cev.decision(node_key), hero_vs_ov.decision(node_key)) else {
        return Ok(None);
    };

    Ok(Some(assemble_preflop_meta_matrix(
        canonical,
        gto_sol.spot.big_blind.max(1),
        gto_dec,
        dec_ov,
        dec_cev,
    )))
}

fn assemble_preflop_meta_matrix(
    canonical: &CanonicalSpot,
    sol_bb: u32,
    gto_dec: &MttDecisionSummary,
    ov_dec: &MttDecisionSummary,
    cev_dec: &MttDecisionSummary,
) -> MetaPayoffMatrix {
    let c = canonical.hero_class169;
    let n_acts = gto_dec.actions.len();

    let ev_for = |dec: &MttDecisionSummary, label: &str| -> f64 {
        for (i, &a) in dec.actions.iter().enumerate() {
            if format_mtt_action(a, sol_bb) == label {
                return canonical.preset.preflop_u_to_rp(dec.action_ev_169[i * NUM_CLASSES_169 + c]);
            }
        }
        canonical.preset.preflop_u_to_rp(dec.action_ev_169[c])
    };

    let mut raw_rows: Vec<(String, f64, f64, f64, f64)> = Vec::with_capacity(n_acts);
    let (mut best_gto, mut best_ov, mut best_cev) =
        (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let (mut best_gto_name, mut best_ov_name, mut best_cev_name) =
        (String::new(), String::new(), String::new());

    for a in 0..n_acts {
        let label = format_mtt_action(gto_dec.actions[a], sol_bb);
        let e_gto = canonical
            .preset
            .preflop_u_to_rp(gto_dec.action_ev_169[a * NUM_CLASSES_169 + c]);
        let e_ov = ev_for(ov_dec, &label);
        let e_cev = ev_for(cev_dec, &label);
        let std_gto = gto_dec.action_ev_std_169[a * NUM_CLASSES_169 + c] as f64;
        if e_gto > best_gto {
            best_gto = e_gto;
            best_gto_name = label.clone();
        }
        if e_ov > best_ov {
            best_ov = e_ov;
            best_ov_name = label.clone();
        }
        if e_cev > best_cev {
            best_cev = e_cev;
            best_cev_name = label.clone();
        }
        raw_rows.push((label, e_gto, e_ov, e_cev, std_gto));
    }

    let mut rows = Vec::with_capacity(n_acts);
    let mut best_robust = (String::new(), f64::INFINITY);
    for (label, e_gto, e_ov, e_cev, std_gto) in raw_rows {
        let reg_gto = (best_gto - e_gto).max(0.0);
        let reg_ov = (best_ov - e_ov).max(0.0);
        let reg_cev = (best_cev - e_cev).max(0.0);
        let max_reg = reg_gto.max(reg_ov).max(reg_cev);
        if max_reg < best_robust.1 {
            best_robust = (label.clone(), max_reg);
        }
        rows.push(MetaActionPayoffRow {
            action: label,
            rp_ev_vs_gto_icm: round3(e_gto),
            rp_ev_vs_overfold_reg: round3(e_ov),
            rp_ev_vs_chipev_fish: round3(e_cev),
            rp_std_vs_gto: round3(std_gto),
            worst_case_meta_ev: round3(e_gto.min(e_ov).min(e_cev)),
            max_meta_regret_pt: round3(max_reg),
        });
    }

    let mut best_action_by_profile = BTreeMap::new();
    best_action_by_profile.insert("gto_icm".to_string(), best_gto_name);
    best_action_by_profile.insert("overfold_reg".to_string(), best_ov_name);
    best_action_by_profile.insert("chipev_fish".to_string(), best_cev_name);

    MetaPayoffMatrix {
        hero_hand: pokedr_agent::class169_label(c),
        recommended_robust_action: best_robust.0,
        best_action_by_profile,
        rows,
    }
}

/// Assemble the 3-archetype Postflop Meta Payoff Matrix from `(gto_evs, overfold_evs, chipev_evs)` in RP points.
pub fn assemble_postflop_meta_matrix(
    hero_hand: String,
    action_labels: &[String],
    ev_gto: &[f64],
    ev_overfold: &[f64],
    ev_chipev: &[f64],
) -> MetaPayoffMatrix {
    let n = action_labels.len();
    let best_of = |v: &[f64]| -> (usize, f64) {
        v.iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0))
    };
    let (ig, bg) = best_of(ev_gto);
    let (io, bo) = best_of(ev_overfold);
    let (ic, bc) = best_of(ev_chipev);

    let mut rows = Vec::with_capacity(n);
    let mut best_robust = (String::new(), f64::INFINITY);
    for a in 0..n {
        let eg = ev_gto.get(a).copied().unwrap_or(0.0);
        let eo = ev_overfold.get(a).copied().unwrap_or(eg);
        let ec = ev_chipev.get(a).copied().unwrap_or(eg);
        let max_reg = (bg - eg).max(0.0).max((bo - eo).max(0.0)).max((bc - ec).max(0.0));
        if max_reg < best_robust.1 {
            best_robust = (action_labels[a].clone(), max_reg);
        }
        rows.push(MetaActionPayoffRow {
            action: action_labels[a].clone(),
            rp_ev_vs_gto_icm: round3(eg),
            rp_ev_vs_overfold_reg: round3(eo),
            rp_ev_vs_chipev_fish: round3(ec),
            rp_std_vs_gto: 0.0,
            worst_case_meta_ev: round3(eg.min(eo).min(ec)),
            max_meta_regret_pt: round3(max_reg),
        });
    }

    let mut best_action_by_profile = BTreeMap::new();
    best_action_by_profile.insert("gto_icm".to_string(), action_labels.get(ig).cloned().unwrap_or_default());
    best_action_by_profile.insert("overfold_reg".to_string(), action_labels.get(io).cloned().unwrap_or_default());
    best_action_by_profile.insert("chipev_fish".to_string(), action_labels.get(ic).cloned().unwrap_or_default());

    MetaPayoffMatrix {
        hero_hand,
        recommended_robust_action: best_robust.0,
        best_action_by_profile,
        rows,
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overfold_reg_preset_strictly_increases_bubble_factor() {
        let base = PayoutPreset::legend_base();
        for n in [3usize, 4, 5, 6] {
            let warped = overfold_reg_payout_preset(&base, n);
            let stacks = vec![20_000.0; n];
            let bf_base = crate::preset::compute_bf_matrix(
                &stacks,
                &base.solver_payouts_for(n),
                0.0,
                0.0,
                0.0,
                0.0,
                0,
            )
            .unwrap()[0][1];
            let bf_warped = crate::preset::compute_bf_matrix(
                &stacks,
                &warped.solver_payouts_for(n),
                0.0,
                0.0,
                0.0,
                0.0,
                0,
            )
            .unwrap()[0][1];
            assert!(
                bf_warped > bf_base + 0.15,
                "n={n}: expected overfold_reg BF ({bf_warped:.3}) > base BF ({bf_base:.3}) + 0.15"
            );
        }
    }

    #[test]
    fn postflop_meta_matrix_selects_minimax_regret_action() {
        let labels = vec!["Check".to_string(), "Bet(50%)".to_string(), "AllIn".to_string()];
        // Check is minimax-regret optimal across the 3 profiles (max regret 0.1 vs 0.6 and 1.2)
        let m = assemble_postflop_meta_matrix(
            "AhKd".to_string(),
            &labels,
            &[1.0, 1.1, 0.9],  // gto
            &[1.1, 1.2, 1.5],  // overfold_reg
            &[1.2, 0.6, 0.0],  // chipev_fish
        );
        assert_eq!(m.best_action_by_profile["gto_icm"], "Bet(50%)");
        assert_eq!(m.best_action_by_profile["overfold_reg"], "AllIn");
        assert_eq!(m.best_action_by_profile["chipev_fish"], "Check");
        assert_eq!(m.recommended_robust_action, "Check");
        assert!((m.rows[0].max_meta_regret_pt - 0.4).abs() < 1e-6);
    }
}
