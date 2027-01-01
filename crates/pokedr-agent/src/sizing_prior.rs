//! Phase 3B: Mode C Distilled `ACM-DO` Continuous Sizing-Prior & Candidate-Scoring Critic.
//!
//! Unified loader (`AcmSizingPriorNet::load_file`) transparently supporting three architectures:
//! 1. **`PDRSP001` (v1 Baseline MLP)**: `84 -> H1 -> H2 -> H3 -> 10` direct regression baseline.
//! 2. **`PDRSP002` (v2 Topology-Conditioned Monotone-Gap MLP)**: `84 -> H1 -> H2 -> H3 -> 14`
//!    with dedicated non-shared sizing heads for `k=1`, `k=2` (`xi_2 = xi_1 + 0.15 + softplus(d2)`),
//!    and `k=3` (`xi_2, xi_3` strictly ordered), eliminating `k=1/2/3` mean-collapse interference!
//! 3. **`PDRCR001` (v3 Two-Tower Candidate-Scoring Critic `Q_theta(s, T_H)`)**:
//!    - State Tower (1x per spot): `84 -> H1 -> H2 -> D` (`h_s[D]`, plus aux `logit_vil_counter`)
//!    - Candidate Tower (batched over `M ~ 18-24` continuous-anchored plans `M(s)`): `16 -> Dc -> D`
//!    - Interaction Head: `[h_s * h_c, h_c] -> Di -> 1` predicting exact relative Bilevel EV score!
//!    - Zero multimodal averaging, 100% EV-regret aligned, `< 0.10 ms` total inference!
//!
//! All three architectures operate strictly on canonicalized, suit-invariant, private-hand-blind
//! public features (`hero_hand = None`, `exact_L1 = xproc_L1 = 0.000000`) and ALWAYS preserve
//! Villain's full Fixed High-Deterrence Grid `T_V^det+`.

use crate::belief::{BeliefState, NUM_PRIVATE_COMBOS, combo_index_1326};
use crate::equity_features::{
    EQV2_GLOBAL_DIM, OpponentRemovalStats, compute_exact_equity_features_for_combos_ex,
    encode_eqv2_global,
};
use crate::game_plan::{
    EvaluatedPlanCandidate, FlopGamePlan, GamePlanConfig, plan_flop_game_tree_v2,
    plan_flop_game_tree_v2_with_menu, villain_deterrence_grid,
};
use crate::preflop_solver::PreflopBlueprint;
use crate::state::{HunlAction, HunlState, Seat};
use crate::turn_game_plan::{
    TurnGamePlan, TurnGamePlanConfig, plan_turn_game_tree, plan_turn_game_tree_with_menu,
    turn_villain_deterrence_grid,
};
use pokedr_core::acm_do::canonicalize_board_and_ranges;
use pokedr_core::acm_do_leaf::geometric_nstreet_bet;
use pokedr_core::{
    BetSizeSpec, Board, Card, ComboWeight, HuUtilityCurve, IcmConfig, KAPPA_CR_DIM,
    LeafValueEvaluator, Player, PublicState, RaiseSizeSpec, RakeConfig, RangeSpec, Street,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub const PDRSP_MAGIC: &[u8; 8] = b"PDRSP001";
pub const PDRSP2_MAGIC: &[u8; 8] = b"PDRSP002";
pub const PDRCR_MAGIC: &[u8; 8] = b"PDRCR001";
pub const PDRCR2_MAGIC: &[u8; 8] = b"PDRCR002";
pub const PDRSPD_MAGIC: &[u8; 8] = b"PDRSPD01";
pub const PDRCRD_MAGIC: &[u8; 8] = b"PDRCRD01";
pub const PDRCRD2_MAGIC: &[u8; 8] = b"PDRCRD02";

pub const SIZING_PRIOR_FEAT_DIM: usize = 84;
pub const SIZING_PRIOR_OUT_DIM: usize = 10;
pub const SIZING_PRIOR_V2_OUT_DIM: usize = 14;
pub const CAND_FEAT_DIM: usize = 16;

/// `PDRCR002` (v3.1 / ICM-ready) State Tower feature dim (`122`):
/// - `[0..78]`: canonicalized public range/equity/joint4x4/SPR/geo features
/// - `[78..88]`: 10-dim board texture & role-ordered flush-draw geometry (B3 fix!)
/// - `[88]`: `has_non_chipev_curve`
/// - `[89..95]`: Hero/Villain 3-anchor local log-BF `ell_BF_call` at `{0.25, 0.75, s}`
/// - `[95..98]`: scale-free rake flags (`is_raked`, `kink_xi`, `cap_in_range` — NO `ln(pot/1000)`!)
/// - `[98..122]`: Hero/Villain 12-dim unbounded `asinh` curve shape `kappa_cr12` + KO/bust steps
pub const CRITIC_V2_STATE_DIM: usize = 122;

/// `PDRCR002` (v3.1 / ICM-ready) Candidate Tower feature dim (`38`):
/// - `[0..16]`: permutation-invariant plan geometry (`AllIn` mapped to exact `spr`)
/// - `[16..18]`: plan action count & estimated leaf complexity
/// - `[18..38]`: 20-dim strictly independently affine-invariant local-BF curve primitives
///   (identically `0.0` in zero-rake ChipEV!)
pub const CRITIC_V2_CAND_DIM: usize = 38;

#[derive(Debug, Clone, Copy)]
pub struct SizingPriorRecord {
    pub feat: [f32; SIZING_PRIOR_FEAT_DIM],
    pub target: [f32; SIZING_PRIOR_OUT_DIM],
    pub mask: [f32; SIZING_PRIOR_OUT_DIM],
}

/// Chip-conserving exact all-in Bubble Factor (fixes dropped `pot_f` bug in v3!).
#[inline]
fn exact_bubble_factor(icm: &IcmConfig, pot: u32, oop_stack: u32, ip_stack: u32, p: Player) -> f32 {
    let curve = HuUtilityCurve::from_icm(icm, pot, oop_stack, ip_stack);
    let is_oop = p == Player::Oop;
    let ell = curve.ell_bf_call(is_oop, curve.spr);
    ell.sinh().exp().clamp(0.25, 20.0) as f32
}

/// Build the unified `HuUtilityCurve` for a public postflop state (ChipEV, ICM, or Capped Rake).
#[inline]
pub fn build_curve_for_state(
    pub_state: &PublicState,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
) -> HuUtilityCurve {
    if let Some(icm_cfg) = icm {
        HuUtilityCurve::from_icm(
            icm_cfg,
            pub_state.pot.max(1),
            pub_state.oop_stack,
            pub_state.ip_stack,
        )
    } else if rake.is_raked() {
        HuUtilityCurve::from_rake(
            rake,
            pub_state.pot.max(1),
            pub_state.oop_stack,
            pub_state.ip_stack,
            0,
            0,
        )
    } else {
        HuUtilityCurve::chipev(
            pub_state.pot.max(1),
            pub_state.oop_stack.min(pub_state.ip_stack),
            0,
            0,
        )
    }
}

/// Extract `122` strictly public, suit-invariant, pot-scale-invariant, independently
/// affine-utility-invariant state features for `PDRCR002` (v3.1 / ICM-ready Plan Critic)!
#[allow(clippy::too_many_arguments)]
pub fn extract_critic_v2_state_features(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    curve: &HuUtilityCurve,
    rake: RakeConfig,
) -> Result<[f32; CRITIC_V2_STATE_DIM], String> {
    extract_critic_v3_state_features(pub_state, oop_range, ip_range, hero, curve, rake)
        .map(|(base, _)| base)
}

/// Extract `122` base features + role-aligned `64`-dim 16-bin `[hero_mass, vil_mass, hero_vol, vil_vol]`
/// profile for `PDRCR003` (`DeepSetsPlanCriticNet`) in a single exact-equity pass!
#[allow(clippy::too_many_arguments)]
pub fn extract_critic_v3_state_features(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    curve: &HuUtilityCurve,
    rake: RakeConfig,
) -> Result<([f32; CRITIC_V2_STATE_DIM], [f32; crate::critic_v3::CRITIC_V3_PROFILE_DIM]), String> {
    let blen = pub_state.board.cards().len();
    if blen != 3 && blen != 4 {
        return Err(format!(
            "extract_critic_v2_state_features requires 3-card Flop or 4-card Turn board (got {blen})"
        ));
    }
    let (canon_board, canon_oop, canon_ip) =
        canonicalize_board_and_ranges(&pub_state.board, oop_range, ip_range)?;
    let oop_combos = canon_oop.combos();
    let ip_combos = canon_ip.combos();

    let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_reach = Vec::with_capacity(oop_combos.len());
    let mut ip_reach = Vec::with_capacity(ip_combos.len());
    let mut o_sum = 0.0f64;
    let mut i_sum = 0.0f64;
    for cw in oop_combos {
        if !canon_board.contains(cw.first) && !canon_board.contains(cw.second) && cw.weight > 0.0 {
            o_sum += cw.weight as f64;
        }
    }
    for cw in ip_combos {
        if !canon_board.contains(cw.first) && !canon_board.contains(cw.second) && cw.weight > 0.0 {
            i_sum += cw.weight as f64;
        }
    }
    if o_sum <= 1e-12 || i_sum <= 1e-12 {
        return Ok((
            [0.0f32; CRITIC_V2_STATE_DIM],
            [0.0f32; crate::critic_v3::CRITIC_V3_PROFILE_DIM],
        ));
    }
    for cw in oop_combos {
        let w = if !canon_board.contains(cw.first)
            && !canon_board.contains(cw.second)
            && cw.weight > 0.0
        {
            (cw.weight as f64 / o_sum) as f32
        } else {
            0.0
        };
        oop_reach.push(w);
        if w > 0.0 {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                oop_norm[idx] = w;
            }
        }
    }
    for cw in ip_combos {
        let w = if !canon_board.contains(cw.first)
            && !canon_board.contains(cw.second)
            && cw.weight > 0.0
        {
            (cw.weight as f64 / i_sum) as f32
        } else {
            0.0
        };
        ip_reach.push(w);
        if w > 0.0 {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                ip_norm[idx] = w;
            }
        }
    }

    let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
    let pot = pub_state.pot.max(1);
    let eq_feat = compute_exact_equity_features_for_combos_ex(
        &canon_board,
        &oop_norm,
        &ip_norm,
        Some((oop_combos, ip_combos)),
        true,
    )?;
    let oop_stats = OpponentRemovalStats::from_range(oop_combos, &oop_norm, &eq_feat.eq_oop);
    let ip_stats = OpponentRemovalStats::from_range(ip_combos, &ip_norm, &eq_feat.eq_ip);
    let (g_in, pm) = encode_eqv2_global(
        blen,
        pot,
        eff_stack,
        oop_combos,
        ip_combos,
        &oop_norm,
        &ip_norm,
        &eq_feat,
        &oop_stats,
        &ip_stats,
    );

    let mut feat = [0.0f32; CRITIC_V2_STATE_DIM];
    feat[..EQV2_GLOBAL_DIM].copy_from_slice(&g_in);
    feat[52] = if blen == 4 { 1.0 } else { 0.0 };
    feat[53] = if pub_state.can_donk { 1.0 } else { 0.0 };
    feat[54] = if hero == Player::Ip { 1.0 } else { 0.0 };

    let mut ip_q_tot = [0.0f64; 4];
    let mut ip_q_card = [[0.0f64; 52]; 4];
    let mut ip_by_idx_q = vec![(0u8, 0.0f64); NUM_PRIVATE_COMBOS];
    for (j, cw) in ip_combos.iter().enumerate() {
        let w = ip_reach[j] as f64;
        if w <= 0.0 {
            continue;
        }
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let eq = eq_feat.eq_ip[idx].clamp(0.0, 0.9999);
            let q = ((eq * 4.0) as usize).min(3);
            ip_q_tot[q] += w;
            ip_q_card[q][cw.first.index()] += w;
            ip_q_card[q][cw.second.index()] += w;
            ip_by_idx_q[idx] = (q as u8, w);
        }
    }
    let mut jn4 = [0.0f64; 16];
    let inv_pm = 1.0 / (pm as f64).max(1e-9);
    for (i, cw) in oop_combos.iter().enumerate() {
        let w = oop_reach[i] as f64;
        if w <= 0.0 {
            continue;
        }
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let eq = eq_feat.eq_oop[idx].clamp(0.0, 0.9999);
            let qo = ((eq * 4.0) as usize).min(3);
            let (same_q, same_w) = ip_by_idx_q[idx];
            for qi in 0..4 {
                let mut m_qi = ip_q_tot[qi]
                    - ip_q_card[qi][cw.first.index()]
                    - ip_q_card[qi][cw.second.index()];
                if same_w > 0.0 && same_q as usize == qi {
                    m_qi += same_w;
                }
                if m_qi > 0.0 {
                    jn4[qo * 4 + qi] += w * m_qi;
                }
            }
        }
    }
    for k in 0..16 {
        feat[55 + k] = (jn4[k] * inv_pm) as f32;
    }

    let spr = (eff_stack as f64 / pot as f64).max(0.0);
    let anchors = [0.5f64, 1.5, 3.5, 8.0, 18.0, 40.0];
    for (k, &c) in anchors.iter().enumerate() {
        feat[71 + k] = (spr / (spr + c)) as f32;
    }
    // Scale-free continuous geometric bet fraction (0.0 pot rounding dependence -> exact pot-scale invariance!)
    let streets_left = if blen == 4 { 2.0f64 } else { 3.0f64 };
    let geo_frac = (0.5 * ((1.0 + 2.0 * spr).powf(1.0 / streets_left) - 1.0))
        .clamp(0.0, spr.min(4.0));
    feat[77] = (1.0 + geo_frac).ln().min(2.5) as f32;

    // [78..88]: 10-dim Board Texture & Role-Ordered Flush-Draw Geometry (B3 fix!)
    let bcards = canon_board.cards();
    let mut b_scnt = [0u8; 4];
    let mut b_rcnt = [0u8; 13];
    let mut branks = Vec::with_capacity(blen);
    for c in bcards {
        b_scnt[c.suit.index()] += 1;
        b_rcnt[c.rank as usize] += 1;
        branks.push(c.rank as u8);
    }
    branks.sort_unstable_by(|a, b| b.cmp(a));
    let max_sc = *b_scnt.iter().max().unwrap_or(&0);
    let max_rc = *b_rcnt.iter().max().unwrap_or(&0);
    feat[78] = if max_sc >= 3 { 1.0 } else { 0.0 }; // is_monotone / 3+ flush
    feat[79] = if max_sc == 2 { 1.0 } else { 0.0 }; // is_twotone
    feat[80] = if max_rc >= 2 { 1.0 } else { 0.0 }; // is_paired
    feat[81] = if max_rc >= 3 { 1.0 } else { 0.0 }; // is_trips_or_quads

    let has_flush_or_fd = |c1: Card, c2: Card| -> bool {
        let s1 = c1.suit.index();
        let s2 = c2.suit.index();
        for s in 0..4 {
            if b_scnt[s] >= 2 {
                let h = (s1 == s) as u8 + (s2 == s) as u8;
                if h >= 1 && b_scnt[s] + h >= 4 {
                    return true;
                }
            }
        }
        false
    };
    let mut oop_fd = 0.0f64;
    for (i, cw) in oop_combos.iter().enumerate() {
        let w = oop_reach[i] as f64;
        if w > 0.0 && has_flush_or_fd(cw.first, cw.second) {
            oop_fd += w;
        }
    }
    let mut ip_fd = 0.0f64;
    for (j, cw) in ip_combos.iter().enumerate() {
        let w = ip_reach[j] as f64;
        if w > 0.0 && has_flush_or_fd(cw.first, cw.second) {
            ip_fd += w;
        }
    }
    let (hero_fd, vil_fd) = if hero == Player::Oop {
        (oop_fd, ip_fd)
    } else {
        (ip_fd, oop_fd)
    };
    feat[82] = hero_fd as f32;
    feat[83] = vil_fd as f32;
    feat[84] = (hero_fd - vil_fd) as f32;
    feat[85] = (branks[0] as f32) / 12.0;
    feat[86] = (branks[1] as f32) / 12.0;
    feat[87] = ((branks[0] - branks[blen - 1]) as f32) / 12.0;

    // [88..95]: Unified HuUtilityCurve local log-BF anchors (ALL identically 0.0 in ChipEV!)
    let hero_is_oop = hero == Player::Oop;
    if !curve.is_chipev {
        feat[88] = 1.0;
        let f1 = 0.25f64.min(curve.spr);
        let f2 = 0.75f64.min(curve.spr);
        let f3 = curve.spr;
        feat[89] = curve.ell_bf_call(hero_is_oop, f1) as f32;
        feat[90] = curve.ell_bf_call(hero_is_oop, f2) as f32;
        feat[91] = curve.ell_bf_call(hero_is_oop, f3) as f32;
        feat[92] = curve.ell_bf_call(!hero_is_oop, f1) as f32;
        feat[93] = curve.ell_bf_call(!hero_is_oop, f2) as f32;
        feat[94] = curve.ell_bf_call(!hero_is_oop, f3) as f32;
    }

    // [95..98]: Scale-free rake flags ONLY (dropped dead `ln(pot/1000)/4` -> bit-exact pot-scale invariance!)
    if rake.is_raked() {
        feat[95] = 1.0;
        if rake.cap.is_finite() && rake.rate > 0.0 {
            let cap_pot = (rake.cap as f64) / (rake.rate as f64);
            let kink_frac = ((cap_pot - pot as f64) * 0.5 / pot as f64).max(0.0);
            if kink_frac > 0.05 && kink_frac < spr {
                feat[96] = (1.0 + kink_frac).ln().min(2.5) as f32;
                feat[97] = 1.0;
            }
        }
    }

    // [98..122]: Hero/Villain 12-dim unbounded `asinh` curve shape `kappa_cr12` (0.0 in ChipEV!)
    if !curve.is_chipev {
        let kh = curve.kappa_cr12(hero_is_oop);
        let kv = curve.kappa_cr12(!hero_is_oop);
        feat[98..98 + KAPPA_CR_DIM].copy_from_slice(&kh);
        feat[98 + KAPPA_CR_DIM..98 + 2 * KAPPA_CR_DIM].copy_from_slice(&kv);
    }

    // Role-aligned 16-bin `[hero_mass, vil_mass, hero_vol, vil_vol]` profile (`64` dims)
    const PB: usize = crate::critic_v3::CRITIC_V3_PROFILE_BINS;
    let mut oop_card_sum = [0.0f64; 52];
    let mut ip_card_sum = [0.0f64; 52];
    for (i, cw) in oop_combos.iter().enumerate() {
        let w = oop_reach[i] as f64;
        if w > 0.0 {
            oop_card_sum[cw.first.index()] += w;
            oop_card_sum[cw.second.index()] += w;
        }
    }
    for (j, cw) in ip_combos.iter().enumerate() {
        let w = ip_reach[j] as f64;
        if w > 0.0 {
            ip_card_sum[cw.first.index()] += w;
            ip_card_sum[cw.second.index()] += w;
        }
    }
    let mut oop_bm = [0.0f64; PB];
    let mut oop_bv = [0.0f64; PB];
    let mut ip_bm = [0.0f64; PB];
    let mut ip_bv = [0.0f64; PB];
    let max_b = (PB - 2) as f64;
    for (i, cw) in oop_combos.iter().enumerate() {
        let r = oop_reach[i] as f64;
        if r <= 0.0 {
            continue;
        }
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_opp = (1.0 - ip_card_sum[cw.first.index()] - ip_card_sum[cw.second.index()]
                + ip_norm[idx] as f64)
                .max(0.0);
            let w = r * m_opp * inv_pm;
            if w <= 0.0 {
                continue;
            }
            let pos = (eq_feat.eq_oop[idx].clamp(0.0, 1.0) as f64) * ((PB - 1) as f64);
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f64).clamp(0.0, 1.0);
            let vol = (((eq_feat.std_oop[idx] - 0.10) / 0.22).clamp(0.0, 1.0)) as f64;
            let w0 = w * (1.0 - fe);
            let w1 = w * fe;
            oop_bm[b0] += w0;
            oop_bm[b0 + 1] += w1;
            oop_bv[b0] += w0 * vol;
            oop_bv[b0 + 1] += w1 * vol;
        }
    }
    for (j, cw) in ip_combos.iter().enumerate() {
        let r = ip_reach[j] as f64;
        if r <= 0.0 {
            continue;
        }
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_opp = (1.0 - oop_card_sum[cw.first.index()] - oop_card_sum[cw.second.index()]
                + oop_norm[idx] as f64)
                .max(0.0);
            let w = r * m_opp * inv_pm;
            if w <= 0.0 {
                continue;
            }
            let pos = (eq_feat.eq_ip[idx].clamp(0.0, 1.0) as f64) * ((PB - 1) as f64);
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f64).clamp(0.0, 1.0);
            let vol = (((eq_feat.std_ip[idx] - 0.10) / 0.22).clamp(0.0, 1.0)) as f64;
            let w0 = w * (1.0 - fe);
            let w1 = w * fe;
            ip_bm[b0] += w0;
            ip_bm[b0 + 1] += w1;
            ip_bv[b0] += w0 * vol;
            ip_bv[b0 + 1] += w1 * vol;
        }
    }
    let (h_bm, h_bv, v_bm, v_bv) = if hero_is_oop {
        (&oop_bm, &oop_bv, &ip_bm, &ip_bv)
    } else {
        (&ip_bm, &ip_bv, &oop_bm, &oop_bv)
    };
    let mut profile = [0.0f32; crate::critic_v3::CRITIC_V3_PROFILE_DIM];
    for b in 0..PB {
        profile[b] = ((h_bm[b] * PB as f64).ln_1p() / 3.0) as f32;
        profile[PB + b] = ((v_bm[b] * PB as f64).ln_1p() / 3.0) as f32;
        profile[2 * PB + b] = if h_bm[b] > 1e-6 { (h_bv[b] / h_bm[b]) as f32 } else { 0.0 };
        profile[3 * PB + b] = if v_bm[b] > 1e-6 { (v_bv[b] / v_bm[b]) as f32 } else { 0.0 };
    }

    Ok((feat, profile))
}

/// Encode Hero candidate action plan into `38`-dim strictly independently affine-invariant
/// continuous + local-BF curve feature vector for `PDRCR002`!
#[allow(clippy::too_many_arguments)]
pub fn encode_critic_v2_candidate_features(
    hero_bets: &[BetSizeSpec],
    hero_raises: &[RaiseSizeSpec],
    apply_on_donk: bool,
    hero: Player,
    spr: f32,
    geo_xi: f32,
    kink_xi: f32,
    curve: &HuUtilityCurve,
) -> [f32; CRITIC_V2_CAND_DIM] {
    let mut c = [0.0f32; CRITIC_V2_CAND_DIM];
    let mut non_ai: Vec<f32> = Vec::with_capacity(4);
    let mut all_fracs: Vec<f64> = Vec::with_capacity(4);
    let mut has_ai = false;
    let s_f64 = (spr as f64).max(0.05);
    for &b in hero_bets {
        match b {
            BetSizeSpec::AllIn => {
                has_ai = true;
                all_fracs.push(s_f64);
            }
            BetSizeSpec::PotFraction(f) => {
                let fc = f.clamp(0.10, 4.0);
                non_ai.push(fc);
                all_fracs.push((fc as f64).min(s_f64));
            }
            BetSizeSpec::Geometric {
                max_pot_fraction, ..
            } => {
                let fc = max_pot_fraction.min(spr).clamp(0.10, 4.0);
                non_ai.push(fc);
                all_fracs.push((fc as f64).min(s_f64));
            }
        }
    }
    all_fracs.sort_by(|a, b| a.total_cmp(b));
    let xis: Vec<f32> = all_fracs.iter().map(|&f| (1.0 + f).ln().min(3.5) as f32).collect();

    c[0] = (non_ai.len() as f32) / 3.0;
    c[1] = if has_ai { 1.0 } else { 0.0 };
    c[2] = if hero_bets.is_empty() { 1.0 } else { 0.0 };
    c[3] = if all_fracs.iter().any(|&f| f <= 0.25) { 1.0 } else { 0.0 };
    c[4] = if all_fracs.iter().any(|&f| f > 0.25 && f <= 0.55) { 1.0 } else { 0.0 };
    c[5] = if all_fracs.iter().any(|&f| f > 0.55 && f <= 1.15) { 1.0 } else { 0.0 };
    c[6] = if has_ai || all_fracs.iter().any(|&f| f > 1.15) { 1.0 } else { 0.0 };

    if !xis.is_empty() {
        let xi_min = xis[0];
        let xi_max = *xis.last().unwrap();
        let xi_mid = if xis.len() >= 3 {
            xis[1]
        } else {
            0.5 * (xi_min + xi_max)
        };
        c[7] = xi_min;
        c[8] = xi_max;
        c[9] = xi_mid;
        c[10] = (xi_max - xi_min).max(0.0);
        c[11] = xis
            .iter()
            .map(|&x| (x - geo_xi).abs())
            .fold(2.0f32, f32::min)
            .min(2.0);
        c[12] = if kink_xi > 0.01 {
            xis.iter()
                .map(|&x| (x - kink_xi).abs())
                .fold(2.0f32, f32::min)
                .min(2.0)
        } else {
            1.0
        };
    } else {
        c[11] = 2.0;
        c[12] = 1.0;
    }

    let r1_opt = hero_raises.iter().find_map(|&r| match r {
        RaiseSizeSpec::PotFraction(f) | RaiseSizeSpec::StreetPotFraction(f) => Some(f as f64),
        RaiseSizeSpec::AllIn => Some(s_f64),
        _ => None,
    });
    let r1 = r1_opt.unwrap_or(0.85) as f32;
    c[13] = (1.0 + r1.clamp(0.40, 3.0)).ln();
    c[14] = (hero_bets.len() as f32) / 4.0;
    c[15] = if apply_on_donk { 1.0 } else { 0.0 };

    // [16..18]: Tree complexity proxies (B6 fix!)
    let n_hero_acts = hero_bets.len() + hero_raises.len();
    let est_leaves = 4.0 + 3.0 * (hero_bets.len() as f32) + 2.0 * (hero_raises.len() as f32);
    c[16] = (n_hero_acts as f32) / 6.0;
    c[17] = est_leaves / 20.0;

    // [18..38]: 20-dim Strictly Independently Affine-Invariant Local-BF Curve Primitives!
    // Identically 0.0 in zero-rake ChipEV -> exact warm-start & zero noise on 200BB Cash!
    if !curve.is_chipev {
        let h_oop = hero == Player::Oop;
        let v_oop = !h_oop;
        if !all_fracs.is_empty() {
            let f_min = all_fracs[0];
            let f_max = *all_fracs.last().unwrap();
            let bf_h_min = curve.ell_bf_call(h_oop, f_min);
            let bf_v_min = curve.ell_bf_call(v_oop, f_min);
            let rp_v_min = curve.calling_risk_premium(v_oop, f_min);
            let ct_h_min = curve.c_tax(h_oop, f_min);

            let bf_h_max = curve.ell_bf_call(h_oop, f_max);
            let bf_v_max = curve.ell_bf_call(v_oop, f_max);
            let rp_v_max = curve.calling_risk_premium(v_oop, f_max);
            let sat_h_max = curve.sigma_sat(h_oop, f_max);
            let ct_h_max = curve.c_tax(h_oop, f_max);

            let mut peak_coercion = f64::NEG_INFINITY;
            for &f in &all_fracs {
                let adv = curve.calling_risk_premium(v_oop, f)
                    - curve.calling_risk_premium(h_oop, f);
                if adv > peak_coercion {
                    peak_coercion = adv;
                }
            }
            if !peak_coercion.is_finite() {
                peak_coercion = 0.0;
            }
            let reaches_ai = if has_ai || f_max >= s_f64 * 0.999 {
                1.0
            } else {
                0.0
            };

            c[18] = bf_h_min as f32;
            c[19] = bf_v_min as f32;
            c[20] = rp_v_min as f32;
            c[21] = ct_h_min as f32;

            c[22] = bf_h_max as f32;
            c[23] = bf_v_max as f32;
            c[24] = rp_v_max as f32;
            c[25] = sat_h_max as f32;
            c[26] = ct_h_max as f32;

            c[27] = (bf_v_max - bf_v_min) as f32;
            c[28] = (bf_h_max - bf_h_min) as f32;
            c[29] = (rp_v_max - rp_v_min) as f32;
            c[30] = peak_coercion as f32;

            c[31] = curve.c_tax(v_oop, f_max) as f32;
            c[32] = (reaches_ai * curve.delta_ko(h_oop)) as f32;
            c[33] = (reaches_ai * curve.delta_bust(h_oop)) as f32;
        }
        if let Some(fr) = r1_opt {
            let fr_c = fr.clamp(0.10_f64.min(s_f64), s_f64);
            c[34] = curve.ell_bf_call(h_oop, fr_c) as f32;
            c[35] = curve.ell_bf_call(v_oop, fr_c) as f32;
            c[36] = curve.calling_risk_premium(v_oop, fr_c) as f32;
            c[37] = curve.sigma_sat(h_oop, fr_c) as f32;
        }
    }
    c
}

/// Extract `84` strictly public, suit-invariant, private-hand-blind features for both
/// 3-card Flop and 4-card Turn roots (canonicalized -> `exact_L1 = xproc_L1 = 0.000000`).
#[allow(clippy::too_many_arguments)]
pub fn extract_sizing_prior_features(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
) -> Result<[f32; SIZING_PRIOR_FEAT_DIM], String> {
    let blen = pub_state.board.cards().len();
    if blen != 3 && blen != 4 {
        return Err(format!(
            "extract_sizing_prior_features requires 3-card Flop or 4-card Turn board (got {blen})"
        ));
    }
    let (canon_board, canon_oop, canon_ip) =
        canonicalize_board_and_ranges(&pub_state.board, oop_range, ip_range)?;
    let oop_combos = canon_oop.combos();
    let ip_combos = canon_ip.combos();

    let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_reach = Vec::with_capacity(oop_combos.len());
    let mut ip_reach = Vec::with_capacity(ip_combos.len());
    let mut o_sum = 0.0f64;
    let mut i_sum = 0.0f64;
    for cw in oop_combos {
        if !canon_board.contains(cw.first) && !canon_board.contains(cw.second) && cw.weight > 0.0 {
            o_sum += cw.weight as f64;
        }
    }
    for cw in ip_combos {
        if !canon_board.contains(cw.first) && !canon_board.contains(cw.second) && cw.weight > 0.0 {
            i_sum += cw.weight as f64;
        }
    }
    if o_sum <= 1e-12 || i_sum <= 1e-12 {
        return Ok([0.0f32; SIZING_PRIOR_FEAT_DIM]);
    }
    for cw in oop_combos {
        let w = if !canon_board.contains(cw.first)
            && !canon_board.contains(cw.second)
            && cw.weight > 0.0
        {
            (cw.weight as f64 / o_sum) as f32
        } else {
            0.0
        };
        oop_reach.push(w);
        if w > 0.0 {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                oop_norm[idx] = w;
            }
        }
    }
    for cw in ip_combos {
        let w = if !canon_board.contains(cw.first)
            && !canon_board.contains(cw.second)
            && cw.weight > 0.0
        {
            (cw.weight as f64 / i_sum) as f32
        } else {
            0.0
        };
        ip_reach.push(w);
        if w > 0.0 {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                ip_norm[idx] = w;
            }
        }
    }

    let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
    let pot = pub_state.pot.max(1);
    let eq_feat = compute_exact_equity_features_for_combos_ex(
        &canon_board,
        &oop_norm,
        &ip_norm,
        Some((oop_combos, ip_combos)),
        true,
    )?;
    let oop_stats = OpponentRemovalStats::from_range(oop_combos, &oop_norm, &eq_feat.eq_oop);
    let ip_stats = OpponentRemovalStats::from_range(ip_combos, &ip_norm, &eq_feat.eq_ip);
    let (g_in, pm) = encode_eqv2_global(
        blen,
        pot,
        eff_stack,
        oop_combos,
        ip_combos,
        &oop_norm,
        &ip_norm,
        &eq_feat,
        &oop_stats,
        &ip_stats,
    );

    let mut feat = [0.0f32; SIZING_PRIOR_FEAT_DIM];
    feat[..EQV2_GLOBAL_DIM].copy_from_slice(&g_in);
    feat[52] = if blen == 4 { 1.0 } else { 0.0 };
    feat[53] = if pub_state.can_donk { 1.0 } else { 0.0 };
    feat[54] = if hero == Player::Ip { 1.0 } else { 0.0 };

    let mut ip_q_tot = [0.0f64; 4];
    let mut ip_q_card = [[0.0f64; 52]; 4];
    let mut ip_by_idx_q = vec![(0u8, 0.0f64); NUM_PRIVATE_COMBOS];
    for (j, cw) in ip_combos.iter().enumerate() {
        let w = ip_reach[j] as f64;
        if w <= 0.0 {
            continue;
        }
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let eq = eq_feat.eq_ip[idx].clamp(0.0, 0.9999);
            let q = ((eq * 4.0) as usize).min(3);
            ip_q_tot[q] += w;
            ip_q_card[q][cw.first.index()] += w;
            ip_q_card[q][cw.second.index()] += w;
            ip_by_idx_q[idx] = (q as u8, w);
        }
    }
    let mut jn4 = [0.0f64; 16];
    let inv_pm = 1.0 / (pm as f64).max(1e-9);
    for (i, cw) in oop_combos.iter().enumerate() {
        let w = oop_reach[i] as f64;
        if w <= 0.0 {
            continue;
        }
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let eq = eq_feat.eq_oop[idx].clamp(0.0, 0.9999);
            let qo = ((eq * 4.0) as usize).min(3);
            let (same_q, same_w) = ip_by_idx_q[idx];
            for qi in 0..4 {
                let mut m_qi = ip_q_tot[qi]
                    - ip_q_card[qi][cw.first.index()]
                    - ip_q_card[qi][cw.second.index()];
                if same_w > 0.0 && same_q as usize == qi {
                    m_qi += same_w;
                }
                if m_qi > 0.0 {
                    jn4[qo * 4 + qi] += w * m_qi;
                }
            }
        }
    }
    for k in 0..16 {
        feat[55 + k] = (jn4[k] * inv_pm) as f32;
    }

    let spr = (eff_stack as f32 / pot as f32).max(0.0);
    let anchors = [0.5f32, 1.5, 3.5, 8.0, 18.0, 40.0];
    for (k, &c) in anchors.iter().enumerate() {
        feat[71 + k] = spr / (spr + c);
    }

    let streets_left = if blen == 4 { 2 } else { 3 };
    let min_bet = (pot / 20).clamp(10, 100);
    let geo_frac = geometric_nstreet_bet(pot, eff_stack, streets_left, min_bet)
        .map(|b| b as f32 / pot as f32)
        .unwrap_or(spr.min(4.0));
    feat[77] = (1.0 + geo_frac).ln().min(2.5);

    if let Some(icm_cfg) = icm {
        feat[78] = 1.0;
        let bf_h = exact_bubble_factor(icm_cfg, pot, pub_state.oop_stack, pub_state.ip_stack, hero);
        let bf_v = exact_bubble_factor(
            icm_cfg,
            pot,
            pub_state.oop_stack,
            pub_state.ip_stack,
            hero.other(),
        );
        feat[79] = ((bf_h - 1.0).clamp(0.0, 4.0)) / 4.0;
        feat[80] = ((bf_v - 1.0).clamp(0.0, 4.0)) / 4.0;
    }
    if rake.is_raked() {
        feat[81] = 1.0;
        if rake.cap.is_finite() && rake.rate > 0.0 {
            let cap_pot = (rake.cap as f64) / (rake.rate as f64);
            let kink_frac = ((cap_pot - pot as f64) * 0.5 / pot as f64).max(0.0) as f32;
            if kink_frac > 0.05 && kink_frac < spr {
                feat[82] = (1.0 + kink_frac).ln().min(2.5);
            }
        }
    }
    feat[83] = ((pot as f32 / 1000.0).ln().clamp(-4.0, 4.0)) / 4.0;

    Ok(feat)
}

/// Encode any Hero candidate action plan `(hero_bets, hero_raises, apply_on_donk)` into a
/// smooth, permutation-invariant 16-dim continuous feature vector for v3 Critic `Q_theta(s, c)`!
pub fn encode_candidate_plan_features(
    hero_bets: &[BetSizeSpec],
    hero_raises: &[RaiseSizeSpec],
    apply_on_donk: bool,
    spr: f32,
    geo_xi: f32,
    kink_xi: f32,
) -> [f32; CAND_FEAT_DIM] {
    let mut non_ai: Vec<f32> = Vec::with_capacity(4);
    let mut all_fracs: Vec<f32> = Vec::with_capacity(4);
    let mut has_ai = false;
    for &b in hero_bets {
        match b {
            BetSizeSpec::AllIn => {
                has_ai = true;
                all_fracs.push(spr.min(6.0));
            }
            BetSizeSpec::PotFraction(f) => {
                let fc = f.clamp(0.10, 4.0);
                non_ai.push(fc);
                all_fracs.push(fc);
            }
            BetSizeSpec::Geometric {
                max_pot_fraction, ..
            } => {
                let fc = max_pot_fraction.min(spr).clamp(0.10, 4.0);
                non_ai.push(fc);
                all_fracs.push(fc);
            }
        }
    }
    all_fracs.sort_by(|a, b| a.total_cmp(b));
    let xis: Vec<f32> = all_fracs.iter().map(|&f| (1.0 + f).ln()).collect();

    let mut c = [0.0f32; CAND_FEAT_DIM];
    c[0] = (non_ai.len() as f32) / 3.0;
    c[1] = if has_ai { 1.0 } else { 0.0 };
    c[2] = if hero_bets.is_empty() { 1.0 } else { 0.0 };
    c[3] = if all_fracs.iter().any(|&f| f <= 0.25) { 1.0 } else { 0.0 };
    c[4] = if all_fracs.iter().any(|&f| f > 0.25 && f <= 0.55) { 1.0 } else { 0.0 };
    c[5] = if all_fracs.iter().any(|&f| f > 0.55 && f <= 1.15) { 1.0 } else { 0.0 };
    c[6] = if has_ai || all_fracs.iter().any(|&f| f > 1.15) { 1.0 } else { 0.0 };

    if !xis.is_empty() {
        let xi_min = xis[0];
        let xi_max = *xis.last().unwrap();
        let xi_mid = if xis.len() >= 3 {
            xis[1]
        } else {
            0.5 * (xi_min + xi_max)
        };
        c[7] = xi_min;
        c[8] = xi_max;
        c[9] = xi_mid;
        c[10] = (xi_max - xi_min).max(0.0);
        c[11] = xis
            .iter()
            .map(|&x| (x - geo_xi).abs())
            .fold(2.0f32, f32::min)
            .min(2.0);
        c[12] = if kink_xi > 0.01 {
            xis.iter()
                .map(|&x| (x - kink_xi).abs())
                .fold(2.0f32, f32::min)
                .min(2.0)
        } else {
            1.0
        };
    } else {
        c[11] = 2.0;
        c[12] = 1.0;
    }

    let r1 = hero_raises
        .iter()
        .find_map(|&r| match r {
            RaiseSizeSpec::PotFraction(f) | RaiseSizeSpec::StreetPotFraction(f) => Some(f),
            RaiseSizeSpec::AllIn => Some(spr.min(4.0)),
            _ => None,
        })
        .unwrap_or(0.85);
    c[13] = (1.0 + r1.clamp(0.40, 3.0)).ln();
    c[14] = (hero_bets.len() as f32) / 4.0;
    c[15] = if apply_on_donk { 1.0 } else { 0.0 };
    c
}

/// Encode a Mode B teacher plan's bets/raises into supervised targets `(target[10], mask[10])`.
pub fn encode_plan_targets(
    hero_bets: &[BetSizeSpec],
    hero_raises: &[RaiseSizeSpec],
    vil_counter_added: bool,
    street: Street,
    is_oop_donk: bool,
    spr: f32,
) -> ([f32; SIZING_PRIOR_OUT_DIM], [f32; SIZING_PRIOR_OUT_DIM]) {
    let mut non_ai: Vec<f32> = Vec::with_capacity(4);
    let mut has_ai = false;
    for &b in hero_bets {
        match b {
            BetSizeSpec::AllIn => has_ai = true,
            BetSizeSpec::PotFraction(f) => non_ai.push(f.clamp(0.10, 3.0)),
            BetSizeSpec::Geometric {
                max_pot_fraction, ..
            } => non_ai.push(max_pot_fraction.min(spr).clamp(0.10, 3.0)),
        }
    }
    non_ai.sort_by(|a, b| a.total_cmp(b));
    let n_non_ai = non_ai.len().min(3);

    let mut raise_frac: Option<f32> = None;
    for &r in hero_raises {
        if let RaiseSizeSpec::PotFraction(f) | RaiseSizeSpec::StreetPotFraction(f) = r {
            raise_frac = Some(f.clamp(0.45, 2.0));
            break;
        }
    }

    let mut target = [0.0f32; SIZING_PRIOR_OUT_DIM];
    let mut mask = [0.0f32; SIZING_PRIOR_OUT_DIM];
    target[0] = n_non_ai as f32;
    mask[0] = 1.0;
    target[1] = if has_ai { 1.0 } else { 0.0 };
    mask[1] = 1.0;
    for k in 0..n_non_ai {
        target[2 + k] = (1.0 + non_ai[k]).ln();
        mask[2 + k] = 1.0;
    }
    if let Some(rf) = raise_frac {
        target[5] = (1.0 + rf).ln();
        mask[5] = 1.0;
    }
    target[6] = if vil_counter_added { 1.0 } else { 0.0 };
    mask[6] = 1.0;
    target[7] = if street == Street::Turn { 1.0 } else { 0.0 };
    target[8] = if is_oop_donk { 1.0 } else { 0.0 };
    target[9] = spr.min(50.0);
    (target, mask)
}

#[derive(Debug, Clone)]
pub struct MlpSizingPriorModel {
    pub in_dim: usize,
    pub h1: usize,
    pub h2: usize,
    pub h3: usize,
    pub out_dim: usize,
    pub feat_mean: Vec<f32>,
    pub feat_inv_std: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
    pub fc3_w: Vec<f32>,
    pub fc3_b: Vec<f32>,
    pub head_w: Vec<f32>,
    pub head_b: Vec<f32>,
}

/// Phase 3B v3 / v3.1 Two-Tower Candidate-Scoring Critic `Q_theta(s, T_H)` (`PDRCR001` | `PDRCR002`).
#[derive(Debug, Clone)]
pub struct PlanCriticModel {
    pub in_dim: usize,
    pub cand_dim: usize,
    pub h1: usize,
    pub h2: usize,
    pub embed_dim: usize,
    pub cand_h: usize,
    pub inter_h: usize,
    /// `false` for legacy `PDRCR001` (`cat([hs*hc, hc])`); `true` for `PDRCR002` (`cat([hs*hc, hs-hc])`, B2 fix!).
    pub use_diff_interaction: bool,
    pub feat_mean: Vec<f32>,
    pub feat_inv_std: Vec<f32>,
    pub s_fc1_w: Vec<f32>,
    pub s_fc1_b: Vec<f32>,
    pub s_fc2_w: Vec<f32>,
    pub s_fc2_b: Vec<f32>,
    pub s_fc3_w: Vec<f32>,
    pub s_fc3_b: Vec<f32>,
    pub vc_head_w: Vec<f32>, // [embed_dim]
    pub vc_head_b: f32,
    pub c_fc1_w: Vec<f32>,
    pub c_fc1_b: Vec<f32>,
    pub c_fc2_w: Vec<f32>,
    pub c_fc2_b: Vec<f32>,
    pub i_fc1_w: Vec<f32>, // [inter_h, 2 * embed_dim]
    pub i_fc1_b: Vec<f32>,
    pub i_out_w: Vec<f32>, // [inter_h]
    pub i_out_b: f32,
}

/// Unified Mode C Sizing-Prior / Critic network (`PDRSP001` | `PDRSP002` | `PDRCR001` | `PDRCR002` | `PDRCR003`).
#[derive(Debug, Clone)]
pub enum AcmSizingPriorNet {
    V1(MlpSizingPriorModel),
    V2(MlpSizingPriorModel),
    V3Critic(PlanCriticModel),
    V31Critic(PlanCriticModel),
    V38DeepSetsCritic(Box<crate::critic_v3::DeepSetsPlanCriticModel>),
}

impl AcmSizingPriorNet {
    /// Returns true if this model uses the unified `PDRCR002`/`PDRCR003` pot-scale & independently
    /// affine-utility-invariant feature encoder (safe across ChipEV, ICM, FGS, Sat, PKO, Rake).
    #[inline]
    pub fn is_v2_icm_aware(&self) -> bool {
        matches!(self, Self::V31Critic(_) | Self::V38DeepSetsCritic(_))
    }
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("read u32: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_vec_le<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)
        .map_err(|e| format!("read f32[{n}]: {e}"))?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn write_u32_le<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes())
        .map_err(|e| format!("write u32: {e}"))
}

fn write_f32_slice_le<W: Write>(w: &mut W, s: &[f32]) -> Result<(), String> {
    for &v in s {
        w.write_all(&v.to_le_bytes())
            .map_err(|e| format!("write f32: {e}"))?;
    }
    Ok(())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

impl MlpSizingPriorModel {
    fn load_body<R: Read>(r: &mut R, expected_out: usize) -> Result<Self, String> {
        let in_dim = read_u32_le(r)? as usize;
        let h1 = read_u32_le(r)? as usize;
        let h2 = read_u32_le(r)? as usize;
        let h3 = read_u32_le(r)? as usize;
        let out_dim = read_u32_le(r)? as usize;
        if in_dim != SIZING_PRIOR_FEAT_DIM
            || out_dim != expected_out
            || h1 == 0
            || h2 == 0
            || h3 == 0
        {
            return Err(format!(
                "invalid MlpSizingPriorModel dims in={in_dim} h=({h1},{h2},{h3}) out={out_dim} (expected {expected_out})"
            ));
        }
        Ok(Self {
            in_dim,
            h1,
            h2,
            h3,
            out_dim,
            feat_mean: read_f32_vec_le(r, in_dim)?,
            feat_inv_std: read_f32_vec_le(r, in_dim)?,
            fc1_w: read_f32_vec_le(r, h1 * in_dim)?,
            fc1_b: read_f32_vec_le(r, h1)?,
            fc2_w: read_f32_vec_le(r, h2 * h1)?,
            fc2_b: read_f32_vec_le(r, h2)?,
            fc3_w: read_f32_vec_le(r, h3 * h2)?,
            fc3_b: read_f32_vec_le(r, h3)?,
            head_w: read_f32_vec_le(r, out_dim * h3)?,
            head_b: read_f32_vec_le(r, out_dim)?,
        })
    }

    fn save_with_magic<W: Write>(&self, w: &mut W, magic: &[u8; 8]) -> Result<(), String> {
        w.write_all(magic)
            .map_err(|e| format!("write magic: {e}"))?;
        write_u32_le(w, self.in_dim as u32)?;
        write_u32_le(w, self.h1 as u32)?;
        write_u32_le(w, self.h2 as u32)?;
        write_u32_le(w, self.h3 as u32)?;
        write_u32_le(w, self.out_dim as u32)?;
        write_f32_slice_le(w, &self.feat_mean)?;
        write_f32_slice_le(w, &self.feat_inv_std)?;
        write_f32_slice_le(w, &self.fc1_w)?;
        write_f32_slice_le(w, &self.fc1_b)?;
        write_f32_slice_le(w, &self.fc2_w)?;
        write_f32_slice_le(w, &self.fc2_b)?;
        write_f32_slice_le(w, &self.fc3_w)?;
        write_f32_slice_le(w, &self.fc3_b)?;
        write_f32_slice_le(w, &self.head_w)?;
        write_f32_slice_le(w, &self.head_b)?;
        Ok(())
    }

    pub fn forward_vec(&self, feat: &[f32; SIZING_PRIOR_FEAT_DIM]) -> Vec<f32> {
        let mut x = [0.0f32; SIZING_PRIOR_FEAT_DIM];
        for i in 0..SIZING_PRIOR_FEAT_DIM {
            x[i] = ((feat[i] - self.feat_mean[i]) * self.feat_inv_std[i]).clamp(-8.0, 8.0);
        }
        let mut z1 = vec![0.0f32; self.h1];
        for o in 0..self.h1 {
            let row = &self.fc1_w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.fc1_b[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            z1[o] = silu(acc);
        }
        let mut z2 = vec![0.0f32; self.h2];
        for o in 0..self.h2 {
            let row = &self.fc2_w[o * self.h1..(o + 1) * self.h1];
            let mut acc = self.fc2_b[o];
            for i in 0..self.h1 {
                acc += row[i] * z1[i];
            }
            let h = silu(acc);
            z2[o] = if self.h2 == self.h1 { h + z1[o] } else { h };
        }
        let mut z3 = vec![0.0f32; self.h3];
        for o in 0..self.h3 {
            let row = &self.fc3_w[o * self.h2..(o + 1) * self.h2];
            let mut acc = self.fc3_b[o];
            for i in 0..self.h2 {
                acc += row[i] * z2[i];
            }
            z3[o] = silu(acc);
        }
        let mut out = vec![0.0f32; self.out_dim];
        for o in 0..self.out_dim {
            let row = &self.head_w[o * self.h3..(o + 1) * self.h3];
            let mut acc = self.head_b[o];
            for i in 0..self.h3 {
                acc += row[i] * z3[i];
            }
            out[o] = acc;
        }
        out
    }
}

impl PlanCriticModel {
    fn load_body<R: Read>(
        r: &mut R,
        expected_in: usize,
        expected_cand: usize,
        use_diff_interaction: bool,
    ) -> Result<Self, String> {
        let in_dim = read_u32_le(r)? as usize;
        let cand_dim = read_u32_le(r)? as usize;
        let h1 = read_u32_le(r)? as usize;
        let h2 = read_u32_le(r)? as usize;
        let embed_dim = read_u32_le(r)? as usize;
        let cand_h = read_u32_le(r)? as usize;
        let inter_h = read_u32_le(r)? as usize;
        if in_dim != expected_in
            || cand_dim != expected_cand
            || h1 == 0
            || h2 == 0
            || embed_dim == 0
            || cand_h == 0
            || inter_h == 0
        {
            return Err(format!(
                "invalid PlanCriticModel dims in={in_dim} (exp {expected_in}) cand={cand_dim} (exp {expected_cand}) h=({h1},{h2},{embed_dim},{cand_h},{inter_h})"
            ));
        }
        let feat_mean = read_f32_vec_le(r, in_dim)?;
        let feat_inv_std = read_f32_vec_le(r, in_dim)?;
        let s_fc1_w = read_f32_vec_le(r, h1 * in_dim)?;
        let s_fc1_b = read_f32_vec_le(r, h1)?;
        let s_fc2_w = read_f32_vec_le(r, h2 * h1)?;
        let s_fc2_b = read_f32_vec_le(r, h2)?;
        let s_fc3_w = read_f32_vec_le(r, embed_dim * h2)?;
        let s_fc3_b = read_f32_vec_le(r, embed_dim)?;
        let vc_head_w = read_f32_vec_le(r, embed_dim)?;
        let vc_head_b = read_f32_vec_le(r, 1)?[0];
        let c_fc1_w = read_f32_vec_le(r, cand_h * cand_dim)?;
        let c_fc1_b = read_f32_vec_le(r, cand_h)?;
        let c_fc2_w = read_f32_vec_le(r, embed_dim * cand_h)?;
        let c_fc2_b = read_f32_vec_le(r, embed_dim)?;
        let i_fc1_w = read_f32_vec_le(r, inter_h * (2 * embed_dim))?;
        let i_fc1_b = read_f32_vec_le(r, inter_h)?;
        let i_out_w = read_f32_vec_le(r, inter_h)?;
        let i_out_b = read_f32_vec_le(r, 1)?[0];
        Ok(Self {
            in_dim,
            cand_dim,
            h1,
            h2,
            embed_dim,
            cand_h,
            inter_h,
            use_diff_interaction,
            feat_mean,
            feat_inv_std,
            s_fc1_w,
            s_fc1_b,
            s_fc2_w,
            s_fc2_b,
            s_fc3_w,
            s_fc3_b,
            vc_head_w,
            vc_head_b,
            c_fc1_w,
            c_fc1_b,
            c_fc2_w,
            c_fc2_b,
            i_fc1_w,
            i_fc1_b,
            i_out_w,
            i_out_b,
        })
    }

    fn save_with_magic<W: Write>(&self, w: &mut W, magic: &[u8; 8]) -> Result<(), String> {
        w.write_all(magic)
            .map_err(|e| format!("write magic: {e}"))?;
        write_u32_le(w, self.in_dim as u32)?;
        write_u32_le(w, self.cand_dim as u32)?;
        write_u32_le(w, self.h1 as u32)?;
        write_u32_le(w, self.h2 as u32)?;
        write_u32_le(w, self.embed_dim as u32)?;
        write_u32_le(w, self.cand_h as u32)?;
        write_u32_le(w, self.inter_h as u32)?;
        write_f32_slice_le(w, &self.feat_mean)?;
        write_f32_slice_le(w, &self.feat_inv_std)?;
        write_f32_slice_le(w, &self.s_fc1_w)?;
        write_f32_slice_le(w, &self.s_fc1_b)?;
        write_f32_slice_le(w, &self.s_fc2_w)?;
        write_f32_slice_le(w, &self.s_fc2_b)?;
        write_f32_slice_le(w, &self.s_fc3_w)?;
        write_f32_slice_le(w, &self.s_fc3_b)?;
        write_f32_slice_le(w, &self.vc_head_w)?;
        write_f32_slice_le(w, &[self.vc_head_b])?;
        write_f32_slice_le(w, &self.c_fc1_w)?;
        write_f32_slice_le(w, &self.c_fc1_b)?;
        write_f32_slice_le(w, &self.c_fc2_w)?;
        write_f32_slice_le(w, &self.c_fc2_b)?;
        write_f32_slice_le(w, &self.i_fc1_w)?;
        write_f32_slice_le(w, &self.i_fc1_b)?;
        write_f32_slice_le(w, &self.i_out_w)?;
        write_f32_slice_le(w, &[self.i_out_b])?;
        Ok(())
    }

    /// Encode state ONCE (`~0.015 ms`) -> `(h_s[embed_dim], p_vil_counter)`.
    pub fn encode_state(&self, feat: &[f32]) -> (Vec<f32>, f32) {
        debug_assert_eq!(feat.len(), self.in_dim);
        let mut x = vec![0.0f32; self.in_dim];
        for i in 0..self.in_dim {
            x[i] = ((feat[i] - self.feat_mean[i]) * self.feat_inv_std[i]).clamp(-8.0, 8.0);
        }
        let mut z1 = vec![0.0f32; self.h1];
        for o in 0..self.h1 {
            let row = &self.s_fc1_w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.s_fc1_b[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            z1[o] = silu(acc);
        }
        let mut z2 = vec![0.0f32; self.h2];
        for o in 0..self.h2 {
            let row = &self.s_fc2_w[o * self.h1..(o + 1) * self.h1];
            let mut acc = self.s_fc2_b[o];
            for i in 0..self.h1 {
                acc += row[i] * z1[i];
            }
            let h = silu(acc);
            z2[o] = if self.h2 == self.h1 { h + z1[o] } else { h };
        }
        let mut hs = vec![0.0f32; self.embed_dim];
        for o in 0..self.embed_dim {
            let row = &self.s_fc3_w[o * self.h2..(o + 1) * self.h2];
            let mut acc = self.s_fc3_b[o];
            for i in 0..self.h2 {
                acc += row[i] * z2[i];
            }
            hs[o] = silu(acc);
        }
        let mut vc_logit = self.vc_head_b;
        for j in 0..self.embed_dim {
            vc_logit += self.vc_head_w[j] * hs[j];
        }
        (hs, sigmoid(vc_logit))
    }

    /// Score one candidate action plan against pre-encoded state `hs` (`~0.003 ms`).
    pub fn score_candidate(&self, hs: &[f32], cand: &[f32]) -> f32 {
        debug_assert_eq!(cand.len(), self.cand_dim);
        let mut c1 = vec![0.0f32; self.cand_h];
        for o in 0..self.cand_h {
            let row = &self.c_fc1_w[o * self.cand_dim..(o + 1) * self.cand_dim];
            let mut acc = self.c_fc1_b[o];
            for i in 0..self.cand_dim {
                acc += row[i] * cand[i];
            }
            c1[o] = silu(acc);
        }
        let mut hc = vec![0.0f32; self.embed_dim];
        for o in 0..self.embed_dim {
            let row = &self.c_fc2_w[o * self.cand_h..(o + 1) * self.cand_h];
            let mut acc = self.c_fc2_b[o];
            for i in 0..self.cand_h {
                acc += row[i] * c1[i];
            }
            hc[o] = silu(acc);
        }
        let d = self.embed_dim;
        let mut inter_in = vec![0.0f32; 2 * d];
        if self.use_diff_interaction {
            // B2 fix: remove unconditioned `hc` bypass so candidate cannot win regardless of state!
            for j in 0..d {
                inter_in[j] = hs[j] * hc[j];
                inter_in[d + j] = hs[j] - hc[j];
            }
        } else {
            for j in 0..d {
                inter_in[j] = hs[j] * hc[j];
                inter_in[d + j] = hc[j];
            }
        }
        let mut q = self.i_out_b;
        for o in 0..self.inter_h {
            let row = &self.i_fc1_w[o * (2 * d)..(o + 1) * (2 * d)];
            let mut acc = self.i_fc1_b[o];
            for j in 0..(2 * d) {
                acc += row[j] * inter_in[j];
            }
            q += self.i_out_w[o] * silu(acc);
        }
        q
    }
}

/// Build the upgraded `PDRCR002` Flop candidate menu `M_Flop(s)` (fixes B1 missing overbet pairs,
/// `Donk1.00`, `XR1.55`, AND adds ICM satellite/coercer/PKO plans when `curve` triggers!).
pub fn build_flop_critic_menu_v2(
    spr: f32,
    hero: Player,
    can_donk: bool,
    geo_frac: f32,
    kink_frac: Option<f32>,
    curve: &HuUtilityCurve,
) -> Vec<(String, Vec<BetSizeSpec>, bool, Vec<RaiseSizeSpec>)> {
    let h_oop = hero == Player::Oop;
    let is_coercer = !curve.is_chipev
        && (curve.ell_bf_call(!h_oop, curve.spr) - curve.ell_bf_call(h_oop, curve.spr) > 0.55
            || curve.delta_ko(h_oop) > 0.25);
    let is_sat_cliff = !curve.is_chipev
        && (curve.ell_bf_call(!h_oop, curve.spr) - curve.ell_bf_call(!h_oop, 0.25f64.min(curve.spr))
            > 0.35
            || curve.sigma_sat(h_oop, 0.5f64.min(curve.spr)) < -0.45);
    // Universal AllIn eligibility (ZERO hardcoded symmetric-BF/SPR bans!): Critic v3.6 learns
    // directly from full-tree equilibrium labels when AllIn is genuinely optimal vs dominated.
    let allow_ai = spr <= 6.5 || (is_coercer && spr <= 10.0);
    let allow_1s_ai = allow_ai;
    let allow_2s_ai = allow_ai;
    let std_r = |rf: f32| -> Vec<RaiseSizeSpec> {
        let mut v = vec![RaiseSizeSpec::PotFraction(rf)];
        if spr <= 4.5 || (is_coercer && spr <= 7.5) {
            v.push(RaiseSizeSpec::AllIn);
        }
        v
    };
    let mut out = Vec::new();
    if hero == Player::Oop && can_donk {
        for rf in [0.50f32, 0.85, 1.25, 1.55] {
            out.push((
                format!("OOP-Q:NoDonk+XR{rf:.2}"),
                Vec::new(),
                true,
                std_r(rf),
            ));
        }
        if spr > 4.5 && spr <= 9.0 {
            out.push((
                "OOP-Q:NoDonk+XR(0.50,1.00)".into(),
                Vec::new(),
                true,
                vec![
                    RaiseSizeSpec::PotFraction(0.50),
                    RaiseSizeSpec::PotFraction(1.00),
                ],
            ));
        }
        if spr > 5.0 {
            out.push((
                "OOP-Q:NoDonk+XR(0.50,1.25)".into(),
                Vec::new(),
                true,
                vec![
                    RaiseSizeSpec::PotFraction(0.50),
                    RaiseSizeSpec::PotFraction(1.25),
                ],
            ));
        }
        for df in [0.18f32, 0.28, 0.45, 0.70, 1.00] {
            if df < spr * 0.92 {
                for rf in [0.55f32, 0.85, 1.25] {
                    out.push((
                        format!("OOP-Q:Donk{df:.2}+XR{rf:.2}"),
                        vec![BetSizeSpec::PotFraction(df)],
                        true,
                        std_r(rf),
                    ));
                }
            }
        }
        if is_sat_cliff && 0.12 < spr * 0.92 {
            out.push((
                "OOP-Q:Donk0.12+XR0.85".into(),
                vec![BetSizeSpec::PotFraction(0.12)],
                true,
                std_r(0.85),
            ));
        }
        return out;
    }

    let tag = if hero == Player::Ip { "IP-Q" } else { "OOP-Q" };
    // Unlock standard 3.0x (`0.50p`) Flop raising alongside polarized `1.00p` / `AllIn` for IP
    // and OOP `!can_donk` (fixing 3BP IP Flop raise starvation where `0.85p` forced 4.4x raises!).
    let r_ip: Vec<RaiseSizeSpec> = if spr <= 4.5 || (is_coercer && spr <= 7.5) {
        vec![RaiseSizeSpec::PotFraction(0.50), RaiseSizeSpec::AllIn]
    } else {
        vec![
            RaiseSizeSpec::PotFraction(0.50),
            RaiseSizeSpec::PotFraction(1.00),
        ]
    };
    let mut push_bets = |bets: Vec<BetSizeSpec>| {
        let cb = dedup_bets(bets, spr);
        if cb.is_empty() {
            return;
        }
        let lbl = cb.iter().map(|&b| fmt_bet(b)).collect::<Vec<_>>().join(",");
        let name = format!("{tag}:{}S({lbl})", cb.len());
        if !out.iter().any(|(n, _, _, _)| n == &name) {
            out.push((name, cb, false, r_ip.clone()));
        }
    };

    if is_sat_cliff && 0.12 < spr * 0.92 {
        push_bets(vec![BetSizeSpec::PotFraction(0.12)]);
    }
    for f in [0.18f32, 0.25, 0.35, 0.50, 0.67, 0.95, 1.35, 1.60] {
        if f < spr * 0.92 {
            push_bets(vec![BetSizeSpec::PotFraction(f)]);
        }
    }
    let g3 = geo_frac.clamp(0.18, 1.65);
    if g3 < spr * 0.92 {
        push_bets(vec![BetSizeSpec::PotFraction(g3)]);
    }
    if let Some(kf) = kink_frac {
        let kc = kf.clamp(0.18, 1.65);
        if kc < spr * 0.92 {
            push_bets(vec![BetSizeSpec::PotFraction(kc)]);
        }
    }
    if allow_1s_ai {
        push_bets(vec![BetSizeSpec::AllIn]);
    }

    // 2-size polarized pairs (B1 fix: adds (0.48,1.65), (0.67,1.50), (0.75,1.60), (g3,1.65*g3)!)
    let g3_hi = (1.65 * g3).min(1.65);
    for (a, b) in [
        (0.18f32, 0.75f32),
        (0.18, 1.35),
        (0.25, 0.75),
        (0.25, g3.max(0.65)),
        (0.25, 1.35),
        (0.33, 1.00),
        (0.33, 1.50),
        (0.48, 1.65),
        (0.50, 1.35),
        (0.67, 1.50),
        (0.75, 1.60),
        (g3.min(0.95), g3_hi),
    ] {
        if a < b * 0.85 && b < spr * 0.92 {
            push_bets(vec![BetSizeSpec::PotFraction(a), BetSizeSpec::PotFraction(b)]);
        }
    }
    if allow_2s_ai {
        let ai_pairs: &[f32] = if is_sat_cliff {
            &[0.12, 0.20, 0.35, 0.55]
        } else {
            &[0.18, 0.28, 0.55]
        };
        for &a in ai_pairs {
            if a < spr * 0.75 {
                push_bets(vec![BetSizeSpec::PotFraction(a), BetSizeSpec::AllIn]);
            }
        }
    }
    out
}

/// Build the rich continuous-anchored Flop candidate menu `M_Flop(s)` (~15-22 plans) for v3 Critic.
fn build_flop_critic_menu(
    spr: f32,
    hero: Player,
    can_donk: bool,
    geo_frac: f32,
    kink_frac: Option<f32>,
) -> Vec<(String, Vec<BetSizeSpec>, bool, Vec<RaiseSizeSpec>)> {
    let allow_ai = spr <= 6.5;
    let allow_1s_ai = allow_ai;
    let allow_2s_ai = allow_ai;
    let std_r = |rf: f32| -> Vec<RaiseSizeSpec> {
        let mut v = vec![RaiseSizeSpec::PotFraction(rf)];
        if spr <= 4.5 {
            v.push(RaiseSizeSpec::AllIn);
        }
        v
    };
    let mut out = Vec::new();
    if hero == Player::Oop && can_donk {
        for rf in [0.50f32, 0.85, 1.25] {
            out.push((
                format!("OOP-Q:NoDonk+XR{rf:.2}"),
                Vec::new(),
                true,
                std_r(rf),
            ));
        }
        for df in [0.18f32, 0.28, 0.45, 0.70] {
            if df < spr * 0.92 {
                for rf in [0.55f32, 0.85, 1.25] {
                    out.push((
                        format!("OOP-Q:Donk{df:.2}+XR{rf:.2}"),
                        vec![BetSizeSpec::PotFraction(df)],
                        true,
                        std_r(rf),
                    ));
                }
            }
        }
        return out;
    }

    let tag = if hero == Player::Ip { "IP-Q" } else { "OOP-Q" };
    let r_ip: Vec<RaiseSizeSpec> = if spr <= 4.5 {
        vec![RaiseSizeSpec::PotFraction(0.50), RaiseSizeSpec::AllIn]
    } else {
        vec![
            RaiseSizeSpec::PotFraction(0.50),
            RaiseSizeSpec::PotFraction(1.00),
        ]
    };
    let mut push_bets = |bets: Vec<BetSizeSpec>| {
        let cb = dedup_bets(bets, spr);
        if cb.is_empty() {
            return;
        }
        let lbl = cb.iter().map(|&b| fmt_bet(b)).collect::<Vec<_>>().join(",");
        let name = format!("{tag}:{}S({lbl})", cb.len());
        if !out.iter().any(|(n, _, _, _)| n == &name) {
            out.push((name, cb, false, r_ip.clone()));
        }
    };

    // 1-size continuous anchors including exact 3-street geometric & rake kink
    for f in [0.18f32, 0.25, 0.35, 0.50, 0.67, 0.95, 1.35, 1.60] {
        if f < spr * 0.92 {
            push_bets(vec![BetSizeSpec::PotFraction(f)]);
        }
    }
    let g3 = geo_frac.clamp(0.18, 1.65);
    if g3 < spr * 0.92 {
        push_bets(vec![BetSizeSpec::PotFraction(g3)]);
    }
    if let Some(kf) = kink_frac {
        let kc = kf.clamp(0.18, 1.65);
        if kc < spr * 0.92 {
            push_bets(vec![BetSizeSpec::PotFraction(kc)]);
        }
    }
    if allow_1s_ai {
        push_bets(vec![BetSizeSpec::AllIn]);
    }

    // 2-size polarized pairs
    for (a, b) in [
        (0.18f32, 0.75f32),
        (0.18, 1.35),
        (0.25, 0.75),
        (0.25, g3.max(0.65)),
        (0.25, 1.35),
        (0.33, 1.00),
        (0.33, 1.50),
        (0.50, 1.35),
    ] {
        if b < spr * 0.92 {
            push_bets(vec![BetSizeSpec::PotFraction(a), BetSizeSpec::PotFraction(b)]);
        }
    }
    if allow_2s_ai {
        for a in [0.18f32, 0.28, 0.55] {
            if a < spr * 0.75 {
                push_bets(vec![BetSizeSpec::PotFraction(a), BetSizeSpec::AllIn]);
            }
        }
    }
    out
}

/// Build the rich continuous-anchored Turn candidate menu `M_Turn(s)` (~18-24 plans) for v3/v3.1 Critic.
fn build_turn_critic_menu(
    spr: f32,
    hero: Player,
    can_donk: bool,
    geo_frac: f32,
    kink_frac: Option<f32>,
    curve: Option<&HuUtilityCurve>,
) -> Vec<(String, Vec<BetSizeSpec>, bool, Vec<RaiseSizeSpec>)> {
    let _ = curve;
    let allow_ai = spr <= 8.0;
    let allow_1s_ai = allow_ai;
    let std_r = |rf: f32| -> Vec<RaiseSizeSpec> {
        let mut v = vec![RaiseSizeSpec::PotFraction(rf)];
        if spr <= 5.5 {
            v.push(RaiseSizeSpec::AllIn);
        }
        v
    };
    let mut out = Vec::new();
    let g2 = geo_frac.clamp(0.55, 1.45);
    if hero == Player::Oop && can_donk {
        for rf in [0.55f32, 0.85, 1.25] {
            out.push((
                format!("OOP-TQ:NoDonk+XR{rf:.2}"),
                Vec::new(),
                true,
                std_r(rf),
            ));
        }
        if spr > 5.0 {
            out.push((
                "OOP-TQ:NoDonk+XR(0.55,1.25)".into(),
                Vec::new(),
                true,
                vec![
                    RaiseSizeSpec::PotFraction(0.55),
                    RaiseSizeSpec::PotFraction(1.25),
                ],
            ));
        }
        for df in [0.12f32, 0.18, 0.28] {
            if df < spr * 0.90 {
                for rf in [0.85f32, 1.25] {
                    out.push((
                        format!("OOP-TQ:Micro{df:.2}+XR{rf:.2}"),
                        vec![BetSizeSpec::PotFraction(df)],
                        true,
                        std_r(rf),
                    ));
                }
            }
        }
        for df in [0.50f32, 0.75, g2, 1.25] {
            if df < spr * 0.90 {
                let name = format!("OOP-TQ:Donk{df:.2}+XR0.85");
                if !out.iter().any(|(n, _, _, _)| n == &name) {
                    out.push((name, vec![BetSizeSpec::PotFraction(df)], true, std_r(0.85)));
                }
            }
        }
        if allow_1s_ai {
            out.push((
                "OOP-TQ:DonkAI+XR0.85".into(),
                vec![BetSizeSpec::AllIn],
                true,
                std_r(0.85),
            ));
        }
        for (a, b) in [(0.14f32, 0.67f32), (0.14, g2), (0.18, 1.25)] {
            if b < spr * 0.90 {
                let cb = dedup_bets(
                    vec![BetSizeSpec::PotFraction(a), BetSizeSpec::PotFraction(b)],
                    spr,
                );
                if cb.len() == 2 {
                    let lbl = cb.iter().map(|&x| fmt_bet(x)).collect::<Vec<_>>().join(",");
                    let name = format!("OOP-TQ:2Donk({lbl})+XR0.85");
                    if !out.iter().any(|(n, _, _, _)| n == &name) {
                        out.push((name, cb, true, std_r(0.85)));
                    }
                }
            }
        }
        if allow_ai && 0.18 < spr * 0.75 {
            out.push((
                "OOP-TQ:2Donk(0.18,AI)+XR0.85".into(),
                vec![BetSizeSpec::PotFraction(0.18), BetSizeSpec::AllIn],
                true,
                std_r(0.85),
            ));
        }
        return out;
    }

    let tag = if hero == Player::Ip { "IP-TQ" } else { "OOP-TQ" };
    let r85 = std_r(0.85);
    let mut push_bets = |bets: Vec<BetSizeSpec>| {
        let cb = dedup_bets(bets, spr);
        if cb.is_empty() {
            return;
        }
        let lbl = cb.iter().map(|&b| fmt_bet(b)).collect::<Vec<_>>().join(",");
        let name = format!("{tag}:{}S({lbl})", cb.len());
        if !out.iter().any(|(n, _, _, _)| n == &name) {
            out.push((name, cb, false, r85.clone()));
        }
    };

    // Geometric anchor (with AllIn at low SPR)
    let g2_spec = if g2 >= spr * 0.90 {
        BetSizeSpec::AllIn
    } else {
        BetSizeSpec::PotFraction(g2)
    };
    push_bets(vec![g2_spec]);
    if spr <= 2.8 && !matches!(g2_spec, BetSizeSpec::AllIn) {
        push_bets(vec![g2_spec, BetSizeSpec::AllIn]);
    }
    // 2-size polarized Turn pairs
    for (a, b) in [
        (0.14f32, g2),
        (0.25, g2),
        (0.40, g2),
        (g2, 1.65),
        (g2, 2.25),
        (0.14, 1.65),
        (0.14, 2.25),
        (0.33, 1.50),
        (0.50, 1.25),
        (0.75, 1.75),
    ] {
        if b < spr * 0.92 {
            push_bets(vec![BetSizeSpec::PotFraction(a), BetSizeSpec::PotFraction(b)]);
        }
    }
    if let Some(kf) = kink_frac {
        let kc = kf.clamp(0.15, 2.25);
        if kc < spr * 0.92 {
            push_bets(vec![BetSizeSpec::PotFraction(kc), g2_spec]);
        }
    }
    if allow_ai {
        for a in [0.14f32, 0.30, 0.55, g2] {
            if a < spr * 0.78 {
                push_bets(vec![BetSizeSpec::PotFraction(a), BetSizeSpec::AllIn]);
            }
        }
    }
    // 3-size full Turn spectrum (`[Micro/Small, Geo, Overbet/AllIn]`)
    for (a, m, b) in [
        (0.14f32, g2, 1.85f32),
        (0.25, g2, 2.00),
        (0.40, g2, 1.85),
    ] {
        if b < spr * 0.92 {
            push_bets(vec![
                BetSizeSpec::PotFraction(a),
                BetSizeSpec::PotFraction(m),
                BetSizeSpec::PotFraction(b),
            ]);
        }
    }
    if allow_ai {
        for (a, m) in [(0.14f32, g2), (0.14, 0.75), (0.33, g2)] {
            if m < spr * 0.78 {
                push_bets(vec![
                    BetSizeSpec::PotFraction(a),
                    BetSizeSpec::PotFraction(m),
                    BetSizeSpec::AllIn,
                ]);
            }
        }
    }
    out
}

impl AcmSizingPriorNet {
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let mut r = BufReader::new(
            File::open(path.as_ref())
                .map_err(|e| format!("open AcmSizingPriorNet {}: {e}", path.as_ref().display()))?,
        );
        Self::load_reader(&mut r)
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = std::io::Cursor::new(bytes);
        Self::load_reader(&mut r)
    }

    pub fn load_reader(r: &mut impl Read) -> Result<Self, String> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read AcmSizingPriorNet magic: {e}"))?;
        if &magic == PDRSP_MAGIC {
            Ok(Self::V1(MlpSizingPriorModel::load_body(
                r,
                SIZING_PRIOR_OUT_DIM,
            )?))
        } else if &magic == PDRSP2_MAGIC {
            Ok(Self::V2(MlpSizingPriorModel::load_body(
                r,
                SIZING_PRIOR_V2_OUT_DIM,
            )?))
        } else if &magic == PDRCR_MAGIC {
            Ok(Self::V3Critic(PlanCriticModel::load_body(
                r,
                SIZING_PRIOR_FEAT_DIM,
                CAND_FEAT_DIM,
                false,
            )?))
        } else if &magic == PDRCR2_MAGIC {
            Ok(Self::V31Critic(PlanCriticModel::load_body(
                r,
                CRITIC_V2_STATE_DIM,
                CRITIC_V2_CAND_DIM,
                true,
            )?))
        } else if &magic == crate::critic_v3::PDRCR3_MAGIC {
            Ok(Self::V38DeepSetsCritic(Box::new(
                crate::critic_v3::DeepSetsPlanCriticModel::load_body(r)?,
            )))
        } else {
            Err(format!("unknown AcmSizingPriorNet magic {magic:?}"))
        }
    }

    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let mut w = BufWriter::new(
            File::create(path.as_ref())
                .map_err(|e| format!("create AcmSizingPriorNet {}: {e}", path.as_ref().display()))?,
        );
        match self {
            Self::V1(m) => m.save_with_magic(&mut w, PDRSP_MAGIC)?,
            Self::V2(m) => m.save_with_magic(&mut w, PDRSP2_MAGIC)?,
            Self::V3Critic(c) => c.save_with_magic(&mut w, PDRCR_MAGIC)?,
            Self::V31Critic(c) => c.save_with_magic(&mut w, PDRCR2_MAGIC)?,
            Self::V38DeepSetsCritic(c) => c.save_with_magic(&mut w)?,
        }
        w.flush().map_err(|e| format!("flush: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_flop_plan(
        &self,
        pub_state: &PublicState,
        oop_range: &RangeSpec,
        ip_range: &RangeSpec,
        hero: Player,
        icm: Option<&IcmConfig>,
        rake: RakeConfig,
        max_raises: u8,
    ) -> Result<FlopGamePlan, String> {
        let t0 = Instant::now();
        let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
        let spr = eff_stack as f32 / pub_state.pot.max(1) as f32;
        let (vil_bets, vil_donks, mut vil_raises, _) =
            villain_deterrence_grid(spr, hero, pub_state.can_donk);
        let is_oop_donk = hero == Player::Oop && pub_state.can_donk;
        let xi_to_frac = |xi: f32, lo: f32, hi: f32| -> f32 {
            (xi.clamp(0.0, 2.0).exp() - 1.0).clamp(lo, hi.min(spr.max(lo)))
        };

        let (mut name, hero_bets, hero_raises, p_vc) = match self {
            Self::V38DeepSetsCritic(critic) => {
                let curve = build_curve_for_state(pub_state, icm, rake);
                let (feat2, profile) = extract_critic_v3_state_features(
                    pub_state, oop_range, ip_range, hero, &curve, rake,
                )?;
                let (hs, p_vc) = critic.encode_state(&feat2, &profile);
                let geo_xi = feat2[77];
                let kink_xi = feat2[96];
                let geo_frac = (geo_xi.exp() - 1.0).max(0.18);
                let kink_frac = if kink_xi > 0.01 {
                    Some(kink_xi.exp() - 1.0)
                } else {
                    None
                };
                let menu = build_flop_critic_menu_v2(
                    spr,
                    hero,
                    pub_state.can_donk,
                    geo_frac,
                    kink_frac,
                    &curve,
                );
                let mut best_idx = 0usize;
                let mut best_q = f32::NEG_INFINITY;
                for (idx, (_, bets, on_donk, raises)) in menu.iter().enumerate() {
                    let cand = crate::critic_v3::encode_critic_v3_candidate(
                        bets, raises, *on_donk, hero, spr, geo_xi, kink_xi, &curve,
                    );
                    let q = critic.score_candidate(&hs, &cand);
                    if q > best_q {
                        best_q = q;
                        best_idx = idx;
                    }
                }
                let (nm, hb, _, hr) = menu.into_iter().nth(best_idx).unwrap();
                // Restore polarized 2-size XR on deep-SPR ChipEV NoDonk OOP Flops (same parity as
                // `V31Critic` so 24-iter scout-labeled critics never starve BB OOP XR frequency).
                let (nm, hr) = if hero == Player::Oop
                    && pub_state.can_donk
                    && hb.is_empty()
                    && spr > 5.0
                    && curve.is_chipev
                    && hr.len() == 1
                    && std::env::var("POKEDR_DISABLE_2XR_UPGRADE").ok().as_deref() != Some("1")
                {
                    let big_r = if spr > 8.0 { 1.25 } else { 1.00 };
                    (
                        format!("OOP-Q3:NoDonk+XR(0.50,{big_r:.2})"),
                        vec![
                            RaiseSizeSpec::PotFraction(0.50),
                            RaiseSizeSpec::PotFraction(big_r),
                        ],
                    )
                } else {
                    (nm, hr)
                };
                (nm, hb, hr, p_vc)
            }
            Self::V31Critic(critic) => {
                let curve = build_curve_for_state(pub_state, icm, rake);
                let feat2 = extract_critic_v2_state_features(
                    pub_state, oop_range, ip_range, hero, &curve, rake,
                )?;
                let (hs, p_vc) = critic.encode_state(&feat2);
                let geo_xi = feat2[77];
                let kink_xi = feat2[96];
                let geo_frac = (geo_xi.exp() - 1.0).max(0.18);
                let kink_frac = if kink_xi > 0.01 {
                    Some(kink_xi.exp() - 1.0)
                } else {
                    None
                };
                let menu = build_flop_critic_menu_v2(
                    spr,
                    hero,
                    pub_state.can_donk,
                    geo_frac,
                    kink_frac,
                    &curve,
                );
                let mut best_idx = 0usize;
                let mut best_q = f32::NEG_INFINITY;
                for (idx, (_, bets, on_donk, raises)) in menu.iter().enumerate() {
                    let cf = encode_critic_v2_candidate_features(
                        bets, raises, *on_donk, hero, spr, geo_xi, kink_xi, &curve,
                    );
                    let q = critic.score_candidate(&hs, &cf);
                    if q > best_q {
                        best_q = q;
                        best_idx = idx;
                    }
                }
                let (nm, hb, _, hr) = menu.into_iter().nth(best_idx).unwrap();
                // PDRCR002's candidate feature `c[13]` only encodes `hero_raises[0]` while
                // `c[16..18]` purely penalize `hero_raises.len() == 2`, making
                // `OOP-Q:NoDonk+XR(0.50,1.25)` structurally unselectable (0/8,891 in live 200BB
                // SRP -> 3.7% BB XR with oversized single 0.85p). On deep-SPR ChipEV `NoDonk` OOP
                // Flops (compact tree with zero donk bets), restore polarized 2-size XR matching
                // online Mode B `FlopGamePlan`.
                let (nm, hr) = if hero == Player::Oop
                    && pub_state.can_donk
                    && hb.is_empty()
                    && spr > 5.0
                    && curve.is_chipev
                    && hr.len() == 1
                    && std::env::var("POKEDR_DISABLE_2XR_UPGRADE").ok().as_deref() != Some("1")
                {
                    let big_r = if spr > 8.0 { 1.25 } else { 1.00 };
                    (
                        format!("OOP-Q:NoDonk+XR(0.50,{big_r:.2})"),
                        vec![
                            RaiseSizeSpec::PotFraction(0.50),
                            RaiseSizeSpec::PotFraction(big_r),
                        ],
                    )
                } else {
                    (nm, hr)
                };
                (nm, hb, hr, p_vc)
            }
            Self::V1(m) => {
                let feat = extract_sizing_prior_features(pub_state, oop_range, ip_range, hero, icm, rake)?;
                let out = m.forward_vec(&feat);
                let p_ai = sigmoid(out[4]);
                let p_vc = sigmoid(out[9]);
                let mut hb = Vec::new();
                if is_oop_donk {
                    if out[1] > out[0] {
                        let d1 = xi_to_frac(out[5], 0.18, 1.00);
                        hb.push(if d1 >= spr * 0.90 && spr <= 6.5 {
                            BetSizeSpec::AllIn
                        } else {
                            BetSizeSpec::PotFraction(d1)
                        });
                    }
                    let r1 = xi_to_frac(out[8], 0.45, 1.55);
                    let mut rl = vec![RaiseSizeSpec::PotFraction(r1)];
                    if spr <= 4.5 {
                        rl.push(RaiseSizeSpec::AllIn);
                    }
                    let nm = if hb.is_empty() {
                        format!("OOP-C1:NoDonk+XR{r1:.2}")
                    } else {
                        format!("OOP-C1:Donk{}+XR{r1:.2}", fmt_bet(hb[0]))
                    };
                    (nm, hb, rl, p_vc)
                } else {
                    let tag = if hero == Player::Ip { "IP-C1" } else { "OOP-C1" };
                    let k = if out[0] > out[1] && out[0] > out[2] && p_ai > 0.5 && spr <= 6.5 {
                        0
                    } else if out[2] > out[1] {
                        2
                    } else {
                        1
                    };
                    if k >= 1 {
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(out[5], 0.18, 1.65)));
                    }
                    if k >= 2 {
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(out[6], 0.18, 1.65)));
                    }
                    if p_ai > 0.5 && spr <= 6.5 {
                        hb.push(BetSizeSpec::AllIn);
                    }
                    hb = dedup_bets(hb, spr);
                    if hb.is_empty() {
                        hb.push(BetSizeSpec::PotFraction(0.33));
                    }
                    let mut rl = vec![RaiseSizeSpec::PotFraction(0.85)];
                    if spr <= 4.5 {
                        rl.push(RaiseSizeSpec::AllIn);
                    }
                    let lbl = hb.iter().map(|&b| fmt_bet(b)).collect::<Vec<_>>().join(",");
                    (format!("{tag}:{}S({lbl})", hb.len()), hb, rl, p_vc)
                }
            }
            Self::V2(m) => {
                // Topology-Conditioned Monotone-Gap Head (`14` outputs, ZERO k=1/2/3 interference!)
                let feat = extract_sizing_prior_features(pub_state, oop_range, ip_range, hero, icm, rake)?;
                let out = m.forward_vec(&feat);
                let p_ai = sigmoid(out[4]);
                let p_vc = sigmoid(out[12]);
                let mut hb = Vec::new();
                if is_oop_donk {
                    if out[1] > out[0] {
                        let d1 = xi_to_frac(out[5], 0.18, 1.00);
                        hb.push(if d1 >= spr * 0.90 && spr <= 6.5 {
                            BetSizeSpec::AllIn
                        } else {
                            BetSizeSpec::PotFraction(d1)
                        });
                    }
                    let r1 = xi_to_frac(out[11], 0.45, 1.55);
                    let mut rl = vec![RaiseSizeSpec::PotFraction(r1)];
                    if spr <= 4.5 {
                        rl.push(RaiseSizeSpec::AllIn);
                    }
                    let nm = if hb.is_empty() {
                        format!("OOP-C2:NoDonk+XR{r1:.2}")
                    } else {
                        format!("OOP-C2:Donk{}+XR{r1:.2}", fmt_bet(hb[0]))
                    };
                    (nm, hb, rl, p_vc)
                } else {
                    let tag = if hero == Player::Ip { "IP-C2" } else { "OOP-C2" };
                    let k = if out[0] > out[1] && out[0] > out[2] && p_ai > 0.5 && spr <= 6.5 {
                        0
                    } else if out[2] > out[1] {
                        2
                    } else {
                        1
                    };
                    if k == 1 {
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(out[5], 0.18, 1.65)));
                    } else if k == 2 {
                        let xi1 = out[6].clamp(0.16, 1.05);
                        let xi2 = xi1 + 0.15 + softplus(out[7]);
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(xi1, 0.18, 1.65)));
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(xi2, 0.18, 1.65)));
                    }
                    if p_ai > 0.5 && spr <= 6.5 {
                        hb.push(BetSizeSpec::AllIn);
                    }
                    hb = dedup_bets(hb, spr);
                    if hb.is_empty() {
                        hb.push(BetSizeSpec::PotFraction(0.33));
                    }
                    let mut rl = vec![RaiseSizeSpec::PotFraction(0.85)];
                    if spr <= 4.5 {
                        rl.push(RaiseSizeSpec::AllIn);
                    }
                    let lbl = hb.iter().map(|&b| fmt_bet(b)).collect::<Vec<_>>().join(",");
                    (format!("{tag}:{}S({lbl})", hb.len()), hb, rl, p_vc)
                }
            }
            Self::V3Critic(critic) => {
                let feat = extract_sizing_prior_features(pub_state, oop_range, ip_range, hero, icm, rake)?;
                let (hs, p_vc) = critic.encode_state(&feat);
                let geo_xi = feat[77];
                let kink_xi = feat[82];
                let geo_frac = (geo_xi.exp() - 1.0).max(0.18);
                let kink_frac = if kink_xi > 0.01 {
                    Some(kink_xi.exp() - 1.0)
                } else {
                    None
                };
                let menu = build_flop_critic_menu(spr, hero, pub_state.can_donk, geo_frac, kink_frac);
                let mut best_idx = 0usize;
                let mut best_q = f32::NEG_INFINITY;
                for (idx, (_, bets, on_donk, raises)) in menu.iter().enumerate() {
                    let cf = encode_candidate_plan_features(
                        bets, raises, *on_donk, spr, geo_xi, kink_xi,
                    );
                    let q = critic.score_candidate(&hs, &cf);
                    if q > best_q {
                        best_q = q;
                        best_idx = idx;
                    }
                }
                let (nm, hb, _, hr) = menu.into_iter().nth(best_idx).unwrap();
                (nm, hb, hr, p_vc)
            }
        };

        let has_small = hero_bets
            .iter()
            .any(|b| matches!(*b, BetSizeSpec::PotFraction(f) if f <= 0.50));
        if has_small && p_vc > 0.35 {
            if !vil_raises
                .iter()
                .any(|r| matches!(*r, RaiseSizeSpec::PotFraction(f) if (f - 1.50).abs() < 0.25))
            {
                vil_raises.push(RaiseSizeSpec::PotFraction(1.50));
                name.push_str("+V1.50");
            }
        }

        Ok(FlopGamePlan {
            name,
            hero,
            hero_flop_bets: hero_bets,
            hero_apply_on_donk: is_oop_donk,
            hero_flop_raises: hero_raises,
            hero_max_raises: max_raises,
            villain_flop_bets: vil_bets,
            villain_donk_bets: vil_donks,
            villain_flop_raises: vil_raises,
            villain_max_raises: max_raises,
            scout_hero_ev_pot: 0.0,
            scout_leaves: 0,
            scout_score: 0.0,
            scout_ms: t0.elapsed().as_secs_f64() * 1000.0,
            candidate_scores: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_turn_plan(
        &self,
        pub_state: &PublicState,
        oop_range: &RangeSpec,
        ip_range: &RangeSpec,
        hero: Player,
        icm: Option<&IcmConfig>,
        rake: RakeConfig,
        max_raises: u8,
    ) -> Result<TurnGamePlan, String> {
        let t0 = Instant::now();
        let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
        let spr = eff_stack as f32 / pub_state.pot.max(1) as f32;

        let (vil_bets, vil_donks, mut vil_raises, _) =
            turn_villain_deterrence_grid(spr, hero, pub_state.can_donk);
        let is_oop_donk = hero == Player::Oop && pub_state.can_donk;
        let xi_to_frac = |xi: f32, lo: f32, hi: f32| -> f32 {
            (xi.clamp(0.0, 2.0).exp() - 1.0).clamp(lo, hi.min(spr.max(lo)))
        };

        let (mut name, hero_bets, hero_raises, p_vc) = match self {
            Self::V38DeepSetsCritic(critic) => {
                let curve = build_curve_for_state(pub_state, icm, rake);
                let (feat2, profile) = extract_critic_v3_state_features(
                    pub_state, oop_range, ip_range, hero, &curve, rake,
                )?;
                let (hs, p_vc) = critic.encode_state(&feat2, &profile);
                let geo_xi = feat2[77];
                let kink_xi = feat2[96];
                let geo_frac = (geo_xi.exp() - 1.0).max(0.15);
                let kink_frac = if kink_xi > 0.01 {
                    Some(kink_xi.exp() - 1.0)
                } else {
                    None
                };
                let menu = build_turn_critic_menu(
                    spr,
                    hero,
                    pub_state.can_donk,
                    geo_frac,
                    kink_frac,
                    Some(&curve),
                );
                let mut best_idx = 0usize;
                let mut best_q = f32::NEG_INFINITY;
                for (idx, (_, bets, on_donk, raises)) in menu.iter().enumerate() {
                    let cand = crate::critic_v3::encode_critic_v3_candidate(
                        bets, raises, *on_donk, hero, spr, geo_xi, kink_xi, &curve,
                    );
                    let q = critic.score_candidate(&hs, &cand);
                    if q > best_q {
                        best_q = q;
                        best_idx = idx;
                    }
                }
                let (nm, hb, _, hr) = menu.into_iter().nth(best_idx).unwrap();
                (nm, hb, hr, p_vc)
            }
            Self::V31Critic(critic) => {
                let curve = build_curve_for_state(pub_state, icm, rake);
                let feat2 = extract_critic_v2_state_features(
                    pub_state, oop_range, ip_range, hero, &curve, rake,
                )?;
                let (hs, p_vc) = critic.encode_state(&feat2);
                let geo_xi = feat2[77];
                let kink_xi = feat2[96];
                let geo_frac = (geo_xi.exp() - 1.0).max(0.15);
                let kink_frac = if kink_xi > 0.01 {
                    Some(kink_xi.exp() - 1.0)
                } else {
                    None
                };
                let menu = build_turn_critic_menu(
                    spr,
                    hero,
                    pub_state.can_donk,
                    geo_frac,
                    kink_frac,
                    Some(&curve),
                );
                let mut best_idx = 0usize;
                let mut best_q = f32::NEG_INFINITY;
                for (idx, (_, bets, on_donk, raises)) in menu.iter().enumerate() {
                    let cf = encode_critic_v2_candidate_features(
                        bets, raises, *on_donk, hero, spr, geo_xi, kink_xi, &curve,
                    );
                    let q = critic.score_candidate(&hs, &cf);
                    if q > best_q {
                        best_q = q;
                        best_idx = idx;
                    }
                }
                let (nm, hb, _, hr) = menu.into_iter().nth(best_idx).unwrap();
                (nm, hb, hr, p_vc)
            }
            Self::V1(m) => {
                let feat = extract_sizing_prior_features(pub_state, oop_range, ip_range, hero, icm, rake)?;
                let out = m.forward_vec(&feat);
                let p_ai = sigmoid(out[4]);
                let p_vc = sigmoid(out[9]);
                let mut hb = Vec::new();
                if is_oop_donk {
                    let mut k_best = 0usize;
                    let mut best_l = out[0];
                    for k in 1..=2 {
                        if out[k] > best_l {
                            best_l = out[k];
                            k_best = k;
                        }
                    }
                    if k_best >= 1 {
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(out[5], 0.12, 1.50)));
                    }
                    if k_best >= 2 {
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(out[6], 0.12, 1.50)));
                    }
                    if p_ai > 0.5 && spr <= 8.0 && k_best >= 1 {
                        hb.push(BetSizeSpec::AllIn);
                    }
                    hb = dedup_bets(hb, spr);
                    let r1 = xi_to_frac(out[8], 0.45, 1.75);
                    let mut rl = vec![RaiseSizeSpec::PotFraction(r1)];
                    if spr <= 5.5 {
                        rl.push(RaiseSizeSpec::AllIn);
                    }
                    let nm = if hb.is_empty() {
                        format!("OOP-TC1:NoDonk+XR{r1:.2}")
                    } else {
                        let lbl = hb.iter().map(|&b| fmt_bet(b)).collect::<Vec<_>>().join(",");
                        format!("OOP-TC1:Donk({lbl})+XR{r1:.2}")
                    };
                    (nm, hb, rl, p_vc)
                } else {
                    let tag = if hero == Player::Ip { "IP-TC1" } else { "OOP-TC1" };
                    let mut k_best = 1usize;
                    let mut best_l = out[1];
                    for k in 2..=3 {
                        if out[k] > best_l {
                            best_l = out[k];
                            k_best = k;
                        }
                    }
                    if out[0] > best_l && p_ai > 0.5 && spr <= 8.0 {
                        k_best = 0;
                    }
                    for k in 0..k_best {
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(out[5 + k], 0.12, 2.50)));
                    }
                    if p_ai > 0.5 && spr <= 8.0 {
                        hb.push(BetSizeSpec::AllIn);
                    }
                    hb = dedup_bets(hb, spr);
                    if hb.is_empty() {
                        hb.push(BetSizeSpec::PotFraction(0.75));
                    }
                    let mut rl = vec![RaiseSizeSpec::PotFraction(0.85)];
                    if spr <= 5.5 {
                        rl.push(RaiseSizeSpec::AllIn);
                    }
                    let lbl = hb.iter().map(|&b| fmt_bet(b)).collect::<Vec<_>>().join(",");
                    (format!("{tag}:{}S({lbl})", hb.len()), hb, rl, p_vc)
                }
            }
            Self::V2(m) => {
                // Topology-Conditioned Monotone-Gap Head (`14` outputs, ZERO k=1/2/3 interference!)
                let feat = extract_sizing_prior_features(pub_state, oop_range, ip_range, hero, icm, rake)?;
                let out = m.forward_vec(&feat);
                let p_ai = sigmoid(out[4]);
                let p_vc = sigmoid(out[12]);
                let mut hb = Vec::new();
                if is_oop_donk {
                    let mut k_best = 0usize;
                    let mut best_l = out[0];
                    for k in 1..=2 {
                        if out[k] > best_l {
                            best_l = out[k];
                            k_best = k;
                        }
                    }
                    if k_best == 1 {
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(out[5], 0.12, 1.50)));
                    } else if k_best == 2 {
                        let xi1 = out[6].clamp(0.11, 0.90);
                        let xi2 = xi1 + 0.15 + softplus(out[7]);
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(xi1, 0.12, 1.50)));
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(xi2, 0.12, 1.50)));
                    }
                    if p_ai > 0.5 && spr <= 8.0 && k_best >= 1 {
                        hb.push(BetSizeSpec::AllIn);
                    }
                    hb = dedup_bets(hb, spr);
                    let r1 = xi_to_frac(out[11], 0.45, 1.75);
                    let mut rl = vec![RaiseSizeSpec::PotFraction(r1)];
                    if spr <= 5.5 {
                        rl.push(RaiseSizeSpec::AllIn);
                    }
                    let nm = if hb.is_empty() {
                        format!("OOP-TC2:NoDonk+XR{r1:.2}")
                    } else {
                        let lbl = hb.iter().map(|&b| fmt_bet(b)).collect::<Vec<_>>().join(",");
                        format!("OOP-TC2:Donk({lbl})+XR{r1:.2}")
                    };
                    (nm, hb, rl, p_vc)
                } else {
                    let tag = if hero == Player::Ip { "IP-TC2" } else { "OOP-TC2" };
                    let mut k_best = 1usize;
                    let mut best_l = out[1];
                    for k in 2..=3 {
                        if out[k] > best_l {
                            best_l = out[k];
                            k_best = k;
                        }
                    }
                    if out[0] > best_l && p_ai > 0.5 && spr <= 8.0 {
                        k_best = 0;
                    }
                    if k_best == 1 {
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(out[5], 0.12, 2.50)));
                    } else if k_best == 2 {
                        let xi1 = out[6].clamp(0.11, 1.25);
                        let xi2 = xi1 + 0.15 + softplus(out[7]);
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(xi1, 0.12, 2.50)));
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(xi2, 0.12, 2.50)));
                    } else if k_best == 3 {
                        let xi1 = out[8].clamp(0.11, 0.85);
                        let xi2 = xi1 + 0.15 + softplus(out[9]);
                        let xi3 = xi2 + 0.15 + softplus(out[10]);
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(xi1, 0.12, 2.50)));
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(xi2, 0.12, 2.50)));
                        hb.push(BetSizeSpec::PotFraction(xi_to_frac(xi3, 0.12, 2.50)));
                    }
                    if p_ai > 0.5 && spr <= 8.0 {
                        hb.push(BetSizeSpec::AllIn);
                    }
                    hb = dedup_bets(hb, spr);
                    if hb.is_empty() {
                        hb.push(BetSizeSpec::PotFraction(0.75));
                    }
                    let mut rl = vec![RaiseSizeSpec::PotFraction(0.85)];
                    if spr <= 5.5 {
                        rl.push(RaiseSizeSpec::AllIn);
                    }
                    let lbl = hb.iter().map(|&b| fmt_bet(b)).collect::<Vec<_>>().join(",");
                    (format!("{tag}:{}S({lbl})", hb.len()), hb, rl, p_vc)
                }
            }
            Self::V3Critic(critic) => {
                let feat = extract_sizing_prior_features(pub_state, oop_range, ip_range, hero, icm, rake)?;
                let (hs, p_vc) = critic.encode_state(&feat);
                let geo_xi = feat[77];
                let kink_xi = feat[82];
                let geo_frac = (geo_xi.exp() - 1.0).max(0.15);
                let kink_frac = if kink_xi > 0.01 {
                    Some(kink_xi.exp() - 1.0)
                } else {
                    None
                };
                let menu = build_turn_critic_menu(
                    spr,
                    hero,
                    pub_state.can_donk,
                    geo_frac,
                    kink_frac,
                    None,
                );
                let mut best_idx = 0usize;
                let mut best_q = f32::NEG_INFINITY;
                for (idx, (_, bets, on_donk, raises)) in menu.iter().enumerate() {
                    let cf = encode_candidate_plan_features(
                        bets, raises, *on_donk, spr, geo_xi, kink_xi,
                    );
                    let q = critic.score_candidate(&hs, &cf);
                    if q > best_q {
                        best_q = q;
                        best_idx = idx;
                    }
                }
                let (nm, hb, _, hr) = menu.into_iter().nth(best_idx).unwrap();
                (nm, hb, hr, p_vc)
            }
        };

        let has_small = hero_bets
            .iter()
            .any(|b| matches!(*b, BetSizeSpec::PotFraction(f) if f <= 0.50));
        if has_small && p_vc > 0.35 {
            if !vil_raises
                .iter()
                .any(|r| matches!(*r, RaiseSizeSpec::PotFraction(f) if (f - 1.25).abs() < 0.25))
            {
                vil_raises.push(RaiseSizeSpec::PotFraction(1.25));
                name.push_str("+V1.25");
            }
        }

        Ok(TurnGamePlan {
            name,
            hero,
            hero_turn_bets: hero_bets,
            hero_apply_on_donk: is_oop_donk,
            hero_turn_raises: hero_raises,
            hero_max_raises: max_raises,
            villain_turn_bets: vil_bets,
            villain_donk_bets: vil_donks,
            villain_turn_raises: vil_raises,
            villain_max_raises: max_raises,
            scout_hero_ev_pot: 0.0,
            scout_leaves: 0,
            scout_score: 0.0,
            scout_ms: t0.elapsed().as_secs_f64() * 1000.0,
            candidate_scores: Vec::new(),
        })
    }
}

fn fmt_bet(b: BetSizeSpec) -> String {
    match b {
        BetSizeSpec::AllIn => "AI".to_string(),
        BetSizeSpec::PotFraction(f) => format!("{f:.2}"),
        BetSizeSpec::Geometric { .. } => "Geo".to_string(),
    }
}

fn dedup_bets(mut bets: Vec<BetSizeSpec>, spr: f32) -> Vec<BetSizeSpec> {
    let eff = |b: BetSizeSpec| match b {
        BetSizeSpec::PotFraction(f) => f.max(0.05),
        BetSizeSpec::AllIn => spr.max(0.05),
        BetSizeSpec::Geometric {
            max_pot_fraction, ..
        } => max_pot_fraction.min(spr).max(0.05),
    };
    bets.sort_by(|a, b| {
        matches!(a, BetSizeSpec::AllIn)
            .cmp(&matches!(b, BetSizeSpec::AllIn))
            .then_with(|| eff(*a).total_cmp(&eff(*b)))
    });
    let mut out: Vec<BetSizeSpec> = Vec::with_capacity(bets.len());
    for b in bets {
        let dup = out.iter().any(|&e| {
            if matches!(e, BetSizeSpec::AllIn) && matches!(b, BetSizeSpec::AllIn) {
                true
            } else {
                ((1.0 + eff(e)) / (1.0 + eff(b))).ln().abs() < 0.10
            }
        });
        if !dup {
            out.push(b);
        }
    }
    out
}

struct SplitMix(u64);
impl SplitMix {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn sample_cards(&mut self, n: usize) -> Board {
        let deck = Card::deck();
        let mut chosen = Vec::with_capacity(n);
        while chosen.len() < n {
            let c = deck[(self.next_u64() as usize) % 52];
            if !chosen.contains(&c) {
                chosen.push(c);
            }
        }
        Board::new(chosen).expect("valid board")
    }
}

fn perturb_turn_range_by_board(
    rng: &mut SplitMix,
    board3: &[Card],
    range: &RangeSpec,
    is_caller: bool,
) -> RangeSpec {
    let b_max = board3.iter().map(|c| c.rank as u8).max().unwrap_or(10);
    let mut s_cnt = [0u8; 4];
    for c in board3 {
        s_cnt[c.suit as usize] += 1;
    }
    let flush_suit = s_cnt.iter().position(|&k| k >= 2);
    let keep_air = if is_caller {
        0.12 + 0.18 * rng.next_f32()
    } else {
        0.25 + 0.25 * rng.next_f32()
    };
    let out: Vec<ComboWeight> = range
        .combos()
        .iter()
        .filter_map(|cw| {
            let hit_pair = board3
                .iter()
                .any(|c| c.rank == cw.first.rank || c.rank == cw.second.rank);
            let pocket = cw.first.rank == cw.second.rank;
            let overcards = (cw.first.rank as u8) > b_max && (cw.second.rank as u8) > b_max;
            let has_fd = flush_suit
                .is_some_and(|fs| cw.first.suit as usize == fs && cw.second.suit as usize == fs);
            let mult = if hit_pair || pocket || has_fd {
                0.75 + 0.25 * rng.next_f32()
            } else if overcards {
                0.35 + 0.30 * rng.next_f32()
            } else {
                keep_air
            };
            let w = cw.weight * mult;
            if w > 1e-5 {
                Some(ComboWeight {
                    first: cw.first,
                    second: cw.second,
                    weight: w,
                })
            } else {
                None
            }
        })
        .collect();
    RangeSpec::new(out).unwrap_or_else(|_| range.clone())
}

fn sample_preflop_ranges(
    rng: &mut SplitMix,
    preflop_bp: Option<&PreflopBlueprint>,
    board: &Board,
) -> (RangeSpec, RangeSpec, f32, bool) {
    let u = rng.next_f32();
    let (line, lo_spr, hi_spr, can_donk): (&[HunlAction], f32, f32, bool) = if u < 0.42 {
        (&[HunlAction::BetTo(250), HunlAction::Call], 6.0, 55.0, true)
    } else if u < 0.72 {
        (
            &[HunlAction::BetTo(250), HunlAction::BetTo(900), HunlAction::Call],
            2.5,
            16.0,
            false,
        )
    } else if u < 0.88 {
        (
            &[
                HunlAction::BetTo(250),
                HunlAction::BetTo(900),
                HunlAction::BetTo(2400),
                HunlAction::Call,
            ],
            1.0,
            6.5,
            true,
        )
    } else {
        (&[HunlAction::Call, HunlAction::Check], 10.0, 65.0, false)
    };
    let mut st = HunlState::new_slumbot_hand();
    let mut belief = BeliefState::uniform();
    let mut prefix = String::new();
    for &act in line {
        if let Some(bp) = preflop_bp {
            belief.update_preflop_action_with_blueprint_for_role(&st, &prefix, act, Some(bp), false);
        } else {
            belief.update_preflop_action(&st, act);
        }
        prefix.push_str(&act.to_slumbot_incr());
        let _ = st.apply_action(act);
    }
    belief.remove_board_conflicts(board);
    let oop = belief.to_range_spec(Seat::Bb, board, 1e-4, Some(260), None);
    let ip = belief.to_range_spec(Seat::Sb, board, 1e-4, Some(260), None);
    let spr = (lo_spr.ln() + rng.next_f32() * (hi_spr.ln() - lo_spr.ln())).exp();
    (oop, ip, spr, can_donk)
}

/// Generate supervised v1/v2 distillation dataset (`PDRSPD01`).
#[allow(clippy::too_many_arguments)]
pub fn generate_sizing_prior_dataset(
    flop_vnet: Arc<dyn LeafValueEvaluator>,
    preflop_bp: Option<Arc<PreflopBlueprint>>,
    num_flop_spots: usize,
    num_turn_spots: usize,
    seed: u64,
    out_path: impl AsRef<Path>,
) -> Result<(), String> {
    let started = Instant::now();
    let supports_curve = flop_vnet.supports_utility_curve();
    let flop_gp_cfg = GamePlanConfig::default();
    let turn_gp_cfg = TurnGamePlanConfig::default();
    let done_flop = AtomicUsize::new(0);
    let done_turn = AtomicUsize::new(0);

    let mut records: Vec<SizingPriorRecord> =
        Vec::with_capacity((num_flop_spots + num_turn_spots) * 2);
    let flop_recs: Vec<SizingPriorRecord> = (0..num_flop_spots)
        .into_par_iter()
        .flat_map(|idx| {
            let mut rng = SplitMix::new(
                seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(idx as u64 + 1),
            );
            let board = rng.sample_cards(3);
            let (oop_r, ip_r, mut spr, can_donk) =
                sample_preflop_ranges(&mut rng, preflop_bp.as_deref(), &board);
            let pot = 1000u32;
            let u_fmt = rng.next_f32();
            let (icm_opt, rake) = if supports_curve && u_fmt < 0.20 {
                spr = (1.2f32.ln() + rng.next_f32() * (7.0f32.ln() - 1.2f32.ln())).exp();
                let eff = ((pot as f32) * spr).round() as u32;
                let s3 = (eff as f64) * (0.4 + 1.4 * rng.next_f32() as f64);
                let s4 = (eff as f64) * (0.6 + 2.0 * rng.next_f32() as f64);
                let icm = IcmConfig::new(pot, eff, eff, vec![s3, s4], vec![50.0, 30.0, 20.0]).ok();
                (icm, RakeConfig::NONE)
            } else if supports_curve && u_fmt < 0.30 {
                (
                    None,
                    RakeConfig {
                        rate: 0.05,
                        cap: 300.0,
                        no_flop_no_drop: true,
                    },
                )
            } else {
                (None, RakeConfig::NONE)
            };
            let eff = ((pot as f32) * spr).round().max(200.0) as u32;
            let pub_st = PublicState {
                street: Street::Flop,
                board,
                pot,
                oop_stack: eff,
                ip_stack: eff,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk,
                player: Player::Oop,
            };
            let mut local = Vec::with_capacity(2);
            for hero in [Player::Oop, Player::Ip] {
                if let (Ok(feat), Ok(plan)) = (
                    extract_sizing_prior_features(
                        &pub_st,
                        &oop_r,
                        &ip_r,
                        hero,
                        icm_opt.as_ref(),
                        rake,
                    ),
                    plan_flop_game_tree_v2(
                        &pub_st,
                        &oop_r,
                        &ip_r,
                        hero,
                        Arc::clone(&flop_vnet),
                        icm_opt.as_ref(),
                        rake,
                        flop_gp_cfg,
                    ),
                ) {
                    let vc = plan.name.contains("+V");
                    let (target, mask) = encode_plan_targets(
                        &plan.hero_flop_bets,
                        &plan.hero_flop_raises,
                        vc,
                        Street::Flop,
                        hero == Player::Oop && pub_st.can_donk,
                        spr,
                    );
                    local.push(SizingPriorRecord { feat, target, mask });
                }
            }
            let c = done_flop.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 100 == 0 || c == num_flop_spots {
                eprintln!(
                    "  [gen-sizing-prior] Flop {c}/{num_flop_spots} elapsed={:.1}s",
                    started.elapsed().as_secs_f64()
                );
            }
            local
        })
        .collect();
    records.extend(flop_recs);

    let turn_recs: Vec<SizingPriorRecord> = (0..num_turn_spots)
        .into_par_iter()
        .flat_map(|idx| {
            let mut rng = SplitMix::new(
                seed.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    .wrapping_add(idx as u64 + 100_000),
            );
            let board = rng.sample_cards(4);
            let (raw_oop, raw_ip, _, _) =
                sample_preflop_ranges(&mut rng, preflop_bp.as_deref(), &board);
            let can_donk = rng.next_f32() < 0.50;
            let oop_r =
                perturb_turn_range_by_board(&mut rng, &board.cards()[..3], &raw_oop, can_donk);
            let ip_r =
                perturb_turn_range_by_board(&mut rng, &board.cards()[..3], &raw_ip, !can_donk);
            let pot = 1000u32;
            let mut spr = (1.0f32.ln() + rng.next_f32() * (14.0f32.ln() - 1.0f32.ln())).exp();
            let u_fmt = rng.next_f32();
            let (icm_opt, rake) = if u_fmt < 0.20 {
                spr = (1.0f32.ln() + rng.next_f32() * (5.5f32.ln() - 1.0f32.ln())).exp();
                let eff = ((pot as f32) * spr).round() as u32;
                let s3 = (eff as f64) * (0.4 + 1.4 * rng.next_f32() as f64);
                let s4 = (eff as f64) * (0.6 + 2.0 * rng.next_f32() as f64);
                let icm = IcmConfig::new(pot, eff, eff, vec![s3, s4], vec![50.0, 30.0, 20.0]).ok();
                (icm, RakeConfig::NONE)
            } else if u_fmt < 0.30 {
                (
                    None,
                    RakeConfig {
                        rate: 0.05,
                        cap: 300.0,
                        no_flop_no_drop: true,
                    },
                )
            } else {
                (None, RakeConfig::NONE)
            };
            let eff = ((pot as f32) * spr).round().max(200.0) as u32;
            let pub_st = PublicState {
                street: Street::Turn,
                board,
                pot,
                oop_stack: eff,
                ip_stack: eff,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk,
                player: Player::Oop,
            };
            let mut local = Vec::with_capacity(2);
            for hero in [Player::Oop, Player::Ip] {
                if let (Ok(feat), Ok(plan)) = (
                    extract_sizing_prior_features(
                        &pub_st,
                        &oop_r,
                        &ip_r,
                        hero,
                        icm_opt.as_ref(),
                        rake,
                    ),
                    plan_turn_game_tree(
                        &pub_st,
                        &oop_r,
                        &ip_r,
                        hero,
                        None,
                        icm_opt.as_ref(),
                        rake,
                        turn_gp_cfg,
                    ),
                ) {
                    let vc = plan.name.contains("+V");
                    let (target, mask) = encode_plan_targets(
                        &plan.hero_turn_bets,
                        &plan.hero_turn_raises,
                        vc,
                        Street::Turn,
                        hero == Player::Oop && pub_st.can_donk,
                        spr,
                    );
                    local.push(SizingPriorRecord { feat, target, mask });
                }
            }
            let c = done_turn.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 100 == 0 || c == num_turn_spots {
                eprintln!(
                    "  [gen-sizing-prior] Turn {c}/{num_turn_spots} elapsed={:.1}s",
                    started.elapsed().as_secs_f64()
                );
            }
            local
        })
        .collect();
    records.extend(turn_recs);

    let mut w = BufWriter::new(
        File::create(out_path.as_ref())
            .map_err(|e| format!("create dataset {}: {e}", out_path.as_ref().display()))?,
    );
    w.write_all(PDRSPD_MAGIC)
        .map_err(|e| format!("write magic: {e}"))?;
    write_u32_le(&mut w, records.len() as u32)?;
    write_u32_le(&mut w, SIZING_PRIOR_FEAT_DIM as u32)?;
    write_u32_le(&mut w, SIZING_PRIOR_OUT_DIM as u32)?;
    for rec in &records {
        write_f32_slice_le(&mut w, &rec.feat)?;
        write_f32_slice_le(&mut w, &rec.target)?;
        write_f32_slice_le(&mut w, &rec.mask)?;
    }
    w.flush().map_err(|e| format!("flush dataset: {e}"))?;
    println!(
        "Wrote {} Mode C distillation records (Flop={}, Turn={}) to {} in {:.1}s",
        records.len(),
        num_flop_spots * 2,
        num_turn_spots * 2,
        out_path.as_ref().display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

struct CriticSpotGroup {
    state_feat: [f32; CRITIC_V2_STATE_DIM],
    street_is_turn: f32,
    vil_counter_flag: f32,
    cands: Vec<([f32; CRITIC_V2_CAND_DIM], f32, f32)>, // (cand_feat, ev_pot, bilevel_score)
}

/// Generate `PDRCRD02` (v3.1 / ICM-ready) Candidate-Scoring Critic dataset evaluating the EXACT
/// inference menu (`build_flop_critic_menu_v2` / `build_turn_critic_menu`) + Mode B continuous
/// discoveries on matched compact ranges (`K=48, it=24` Flop; `K=28, it=20` Turn) with full `+V`
/// re-evaluation across ALL small-bet plans and asymmetric ICM / Satellite / ChipEV / Rake spots!
#[allow(clippy::too_many_arguments)]
pub fn generate_plan_critic_dataset(
    flop_vnet: Arc<dyn LeafValueEvaluator>,
    preflop_bp: Option<Arc<PreflopBlueprint>>,
    num_flop_spots: usize,
    num_turn_spots: usize,
    seed: u64,
    out_path: impl AsRef<Path>,
) -> Result<(), String> {
    let started = Instant::now();
    let supports_curve = flop_vnet.supports_utility_curve();
    let flop_gp_cfg = GamePlanConfig {
        scout_target_combos: 48,
        scout_iterations: 24,
        kappa_leaf: 0.0012,
        max_raises: 2,
    };
    let turn_gp_cfg = TurnGamePlanConfig {
        scout_target_combos: 28,
        scout_iterations: 20,
        kappa_leaf: 0.00025,
        max_raises: TurnGamePlanConfig::default().max_raises,
        // Gate R2-G5 (Astra P1-1): offline Turn Critic labels MUST evaluate true 2-raise trees!
        eval_max_raises: Some(TurnGamePlanConfig::default().max_raises),
    };
    let done_flop = AtomicUsize::new(0);
    let done_turn = AtomicUsize::new(0);

    let encode_evals = |evals: &[EvaluatedPlanCandidate],
                        hero: Player,
                        spr: f32,
                        feat: &[f32; CRITIC_V2_STATE_DIM],
                        curve: &HuUtilityCurve|
     -> Vec<([f32; CRITIC_V2_CAND_DIM], f32, f32)> {
        let geo_xi = feat[77];
        let kink_xi = feat[96];
        evals
            .iter()
            .map(|e| {
                (
                    encode_critic_v2_candidate_features(
                        &e.hero_bets,
                        &e.hero_raises,
                        e.hero_apply_on_donk,
                        hero,
                        spr,
                        geo_xi,
                        kink_xi,
                        curve,
                    ),
                    e.ev_pot,
                    e.score,
                )
            })
            .collect()
    };

    let sample_tourney_icm = |rng: &mut SplitMix, pot: u32, eff: u32| -> (u32, u32, Option<IcmConfig>) {
        let regime = rng.next_f32();
        let (oop_s, ip_s) = if regime < 0.35 {
            // Equal-ish stacks
            (eff, eff)
        } else if regime < 0.68 {
            // Asymmetric big-stack coercer vs covered hostage (`1.5x–4.5x`)
            let mult = 1.5 + 3.0 * rng.next_f32();
            let big = ((eff as f32) * mult).round() as u32;
            if rng.next_f32() < 0.5 {
                (big, eff)
            } else {
                (eff, big)
            }
        } else {
            // Extreme satellite / FT stack disparity (`2.5x–6.0x`)
            let mult = 2.5 + 3.5 * rng.next_f32();
            let big = ((eff as f32) * mult).round() as u32;
            if rng.next_f32() < 0.5 {
                (big, eff)
            } else {
                (eff, big)
            }
        };
        let payouts = if regime >= 0.68 {
            // Flat satellite bubble (4-left, 3 equal seats!)
            vec![1.0, 1.0, 1.0]
        } else if regime >= 0.45 {
            // Steep 4-max bubble (3 paid)
            vec![50.0, 30.0, 20.0]
        } else {
            // 5-max FT bubble (3 paid, 2 bystanders)
            vec![50.0, 30.0, 20.0]
        };
        let s3 = (eff as f64) * (0.4 + 1.6 * rng.next_f32() as f64);
        let s4 = (eff as f64) * (0.5 + 2.2 * rng.next_f32() as f64);
        let others = if regime < 0.45 {
            let s5 = (eff as f64) * (0.3 + 1.2 * rng.next_f32() as f64);
            vec![s3, s4, s5]
        } else {
            vec![s3, s4]
        };
        let icm = IcmConfig::new(pot, oop_s, ip_s, others, payouts).ok();
        (oop_s, ip_s, icm)
    };

    let mut groups: Vec<CriticSpotGroup> = Vec::with_capacity((num_flop_spots + num_turn_spots) * 2);

    let flop_groups: Vec<CriticSpotGroup> = (0..num_flop_spots)
        .into_par_iter()
        .flat_map(|idx| {
            let mut rng = SplitMix::new(
                seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(idx as u64 + 1),
            );
            let board = rng.sample_cards(3);
            let (oop_r, ip_r, mut spr, can_donk) =
                sample_preflop_ranges(&mut rng, preflop_bp.as_deref(), &board);
            let pot = 1000u32;
            let u_fmt = rng.next_f32();
            let supports_hu = flop_vnet.supports_hu_utility_curve();
            let (oop_s, ip_s, icm_opt, rake) = if supports_hu && u_fmt < 0.58 {
                // Full 6-regime PDRVN016-ICM coverage (3..9-max ICM, FGS-1/2, Extreme Satellites, PKO, Rake)!
                spr = (1.1f32.ln() + rng.next_f32() * (8.5f32.ln() - 1.1f32.ln())).exp();
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                crate::tourney_dataset::sample_tourney_icm_or_rake(rng.next_u64(), pot, eff)
            } else if supports_curve && !supports_hu && u_fmt < 0.25 {
                spr = (1.2f32.ln() + rng.next_f32() * (7.5f32.ln() - 1.2f32.ln())).exp();
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                let (os, is, icm) = sample_tourney_icm(&mut rng, pot, eff);
                (os, is, icm, RakeConfig::NONE)
            } else if supports_curve && !supports_hu && u_fmt < 0.35 {
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                (
                    eff,
                    eff,
                    None,
                    RakeConfig {
                        rate: 0.05,
                        cap: 300.0,
                        no_flop_no_drop: true,
                    },
                )
            } else {
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                (eff, eff, None, RakeConfig::NONE)
            };
            let pub_st = PublicState {
                street: Street::Flop,
                board,
                pot,
                oop_stack: oop_s,
                ip_stack: ip_s,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk,
                player: Player::Oop,
            };
            let curve = build_curve_for_state(&pub_st, icm_opt.as_ref(), rake);
            let eff_spr = (oop_s.min(ip_s) as f32) / (pot as f32);
            let mut local = Vec::with_capacity(2);
            for hero in [Player::Oop, Player::Ip] {
                if let Ok(feat) = extract_critic_v2_state_features(
                    &pub_st,
                    &oop_r,
                    &ip_r,
                    hero,
                    &curve,
                    rake,
                ) {
                    let geo_frac = (feat[77].exp() - 1.0).max(0.18);
                    let kink_frac = if feat[96] > 0.01 {
                        Some(feat[96].exp() - 1.0)
                    } else {
                        None
                    };
                    let menu = build_flop_critic_menu_v2(
                        eff_spr,
                        hero,
                        pub_st.can_donk,
                        geo_frac,
                        kink_frac,
                        &curve,
                    );
                    if let Ok((plan, evals)) = plan_flop_game_tree_v2_with_menu(
                        &pub_st,
                        &oop_r,
                        &ip_r,
                        hero,
                        Arc::clone(&flop_vnet),
                        icm_opt.as_ref(),
                        rake,
                        flop_gp_cfg,
                        false,
                        Some(&menu),
                    ) {
                        if evals.len() >= 2 {
                            local.push(CriticSpotGroup {
                                state_feat: feat,
                                street_is_turn: 0.0,
                                vil_counter_flag: if plan.name.contains("+V") { 1.0 } else { 0.0 },
                                cands: encode_evals(&evals, hero, eff_spr, &feat, &curve),
                            });
                        }
                    }
                }
            }
            let c = done_flop.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 100 == 0 || c == num_flop_spots {
                eprintln!(
                    "  [gen-critic-data-v2] Flop {c}/{num_flop_spots} elapsed={:.1}s",
                    started.elapsed().as_secs_f64()
                );
            }
            local
        })
        .collect();
    groups.extend(flop_groups);

    let turn_groups: Vec<CriticSpotGroup> = (0..num_turn_spots)
        .into_par_iter()
        .flat_map(|idx| {
            let mut rng = SplitMix::new(
                seed.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    .wrapping_add(idx as u64 + 100_000),
            );
            let board = rng.sample_cards(4);
            let (raw_oop, raw_ip, _, _) =
                sample_preflop_ranges(&mut rng, preflop_bp.as_deref(), &board);
            let can_donk = rng.next_f32() < 0.50;
            let oop_r =
                perturb_turn_range_by_board(&mut rng, &board.cards()[..3], &raw_oop, can_donk);
            let ip_r =
                perturb_turn_range_by_board(&mut rng, &board.cards()[..3], &raw_ip, !can_donk);
            let pot = 1000u32;
            let mut spr = (1.0f32.ln() + rng.next_f32() * (14.0f32.ln() - 1.0f32.ln())).exp();
            let u_fmt = rng.next_f32();
            let supports_hu = flop_vnet.supports_hu_utility_curve();
            let (oop_s, ip_s, icm_opt, rake) = if supports_hu && u_fmt < 0.55 {
                spr = (1.0f32.ln() + rng.next_f32() * (7.5f32.ln() - 1.0f32.ln())).exp();
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                crate::tourney_dataset::sample_tourney_icm_or_rake(rng.next_u64(), pot, eff)
            } else if u_fmt < 0.25 {
                spr = (1.0f32.ln() + rng.next_f32() * (6.0f32.ln() - 1.0f32.ln())).exp();
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                let (os, is, icm) = sample_tourney_icm(&mut rng, pot, eff);
                (os, is, icm, RakeConfig::NONE)
            } else if u_fmt < 0.35 {
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                (
                    eff,
                    eff,
                    None,
                    RakeConfig {
                        rate: 0.05,
                        cap: 300.0,
                        no_flop_no_drop: true,
                    },
                )
            } else {
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                (eff, eff, None, RakeConfig::NONE)
            };
            let pub_st = PublicState {
                street: Street::Turn,
                board,
                pot,
                oop_stack: oop_s,
                ip_stack: ip_s,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk,
                player: Player::Oop,
            };
            let curve = build_curve_for_state(&pub_st, icm_opt.as_ref(), rake);
            let eff_spr = (oop_s.min(ip_s) as f32) / (pot as f32);
            let mut local = Vec::with_capacity(2);
            for hero in [Player::Oop, Player::Ip] {
                if let Ok(feat) = extract_critic_v2_state_features(
                    &pub_st,
                    &oop_r,
                    &ip_r,
                    hero,
                    &curve,
                    rake,
                ) {
                    let geo_frac = (feat[77].exp() - 1.0).max(0.15);
                    let kink_frac = if feat[96] > 0.01 {
                        Some(feat[96].exp() - 1.0)
                    } else {
                        None
                    };
                    let menu = build_turn_critic_menu(
                        eff_spr,
                        hero,
                        pub_st.can_donk,
                        geo_frac,
                        kink_frac,
                        Some(&curve),
                    );
                    if let Ok((plan, evals)) = plan_turn_game_tree_with_menu(
                        &pub_st,
                        &oop_r,
                        &ip_r,
                        hero,
                        None,
                        icm_opt.as_ref(),
                        rake,
                        turn_gp_cfg,
                        false,
                        Some(&menu),
                    ) {
                        if evals.len() >= 2 {
                            local.push(CriticSpotGroup {
                                state_feat: feat,
                                street_is_turn: 1.0,
                                vil_counter_flag: if plan.name.contains("+V") { 1.0 } else { 0.0 },
                                cands: encode_evals(&evals, hero, eff_spr, &feat, &curve),
                            });
                        }
                    }
                }
            }
            let c = done_turn.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 100 == 0 || c == num_turn_spots {
                eprintln!(
                    "  [gen-critic-data-v2] Turn {c}/{num_turn_spots} elapsed={:.1}s",
                    started.elapsed().as_secs_f64()
                );
            }
            local
        })
        .collect();
    groups.extend(turn_groups);

    let total_cands: usize = groups.iter().map(|g| g.cands.len()).sum();
    let mut w = BufWriter::new(
        File::create(out_path.as_ref())
            .map_err(|e| format!("create critic dataset {}: {e}", out_path.as_ref().display()))?,
    );
    w.write_all(PDRCRD2_MAGIC)
        .map_err(|e| format!("write magic: {e}"))?;
    write_u32_le(&mut w, groups.len() as u32)?;
    write_u32_le(&mut w, CRITIC_V2_STATE_DIM as u32)?;
    write_u32_le(&mut w, CRITIC_V2_CAND_DIM as u32)?;
    for g in &groups {
        write_f32_slice_le(&mut w, &g.state_feat)?;
        write_f32_slice_le(&mut w, &[g.street_is_turn, g.vil_counter_flag])?;
        write_u32_le(&mut w, g.cands.len() as u32)?;
        for (cf, ev, sc) in &g.cands {
            write_f32_slice_le(&mut w, cf)?;
            write_f32_slice_le(&mut w, &[*ev, *sc])?;
        }
    }
    w.flush().map_err(|e| format!("flush critic dataset: {e}"))?;
    println!(
        "Wrote {} PDRCRD02 critic spot groups ({} evaluated candidate plans, avg {:.1}/spot) to {} in {:.1}s",
        groups.len(),
        total_cands,
        total_cands as f64 / groups.len().max(1) as f64,
        out_path.as_ref().display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

struct CriticV3SpotGroup {
    state_base: [f32; CRITIC_V2_STATE_DIM],
    state_prof: [f32; crate::critic_v3::CRITIC_V3_PROFILE_DIM],
    street_is_turn: f32,
    vil_counter_flag: f32,
    cands: Vec<([f32; crate::critic_v3::CRITIC_V3_CAND_FLAT_DIM], f32, f32)>,
}

/// Generate `PDRCRD03` (`DeepSetsPlanCriticNet`) dataset with 16-bin equity/volatility profiles
/// and variable-length DeepSets Bet & Raise element sets (solving full 2-raise trees for both
/// Flop and Turn, with `chipev_only = true` dedicated mode for 200BB ChipEV cash critics!).
#[allow(clippy::too_many_arguments)]
pub fn generate_plan_critic_v3_dataset(
    flop_vnet: Arc<dyn LeafValueEvaluator>,
    preflop_bp: Option<Arc<PreflopBlueprint>>,
    num_flop_spots: usize,
    num_turn_spots: usize,
    chipev_only: bool,
    seed: u64,
    out_path: impl AsRef<Path>,
) -> Result<(), String> {
    let started = Instant::now();
    let supports_curve = flop_vnet.supports_utility_curve();
    let flop_gp_cfg = GamePlanConfig {
        scout_target_combos: 48,
        scout_iterations: 24,
        kappa_leaf: 0.0012,
        max_raises: 2,
    };
    let turn_gp_cfg = TurnGamePlanConfig {
        scout_target_combos: 28,
        scout_iterations: 20,
        kappa_leaf: 0.00025,
        max_raises: TurnGamePlanConfig::default().max_raises,
        eval_max_raises: Some(TurnGamePlanConfig::default().max_raises),
    };
    let done_flop = AtomicUsize::new(0);
    let done_turn = AtomicUsize::new(0);

    let encode_evals_v3 = |evals: &[EvaluatedPlanCandidate],
                           hero: Player,
                           spr: f32,
                           feat: &[f32; CRITIC_V2_STATE_DIM],
                           curve: &HuUtilityCurve|
     -> Vec<([f32; crate::critic_v3::CRITIC_V3_CAND_FLAT_DIM], f32, f32)> {
        let geo_xi = feat[77];
        let kink_xi = feat[96];
        evals
            .iter()
            .map(|e| {
                let c3 = crate::critic_v3::encode_critic_v3_candidate(
                    &e.hero_bets,
                    &e.hero_raises,
                    e.hero_apply_on_donk,
                    hero,
                    spr,
                    geo_xi,
                    kink_xi,
                    curve,
                );
                (c3.to_flat_f32(), e.ev_pot, e.score)
            })
            .collect()
    };

    let mut groups: Vec<CriticV3SpotGroup> = Vec::with_capacity((num_flop_spots + num_turn_spots) * 2);

    let flop_groups: Vec<CriticV3SpotGroup> = (0..num_flop_spots)
        .into_par_iter()
        .flat_map(|idx| {
            let mut rng = SplitMix::new(
                seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(idx as u64 + 1),
            );
            let board = rng.sample_cards(3);
            let (oop_r, ip_r, mut spr, can_donk) =
                sample_preflop_ranges(&mut rng, preflop_bp.as_deref(), &board);
            let pot = 1000u32;
            let u_fmt = rng.next_f32();
            let supports_hu = flop_vnet.supports_hu_utility_curve();
            let (oop_s, ip_s, icm_opt, rake) = if !chipev_only && supports_hu && u_fmt < 0.58 {
                spr = (1.1f32.ln() + rng.next_f32() * (8.5f32.ln() - 1.1f32.ln())).exp();
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                crate::tourney_dataset::sample_tourney_icm_or_rake(rng.next_u64(), pot, eff)
            } else if !chipev_only && supports_curve && !supports_hu && u_fmt < 0.30 {
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                (
                    eff,
                    eff,
                    None,
                    RakeConfig {
                        rate: 0.05,
                        cap: 300.0,
                        no_flop_no_drop: true,
                    },
                )
            } else {
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                (eff, eff, None, RakeConfig::NONE)
            };
            let pub_st = PublicState {
                street: Street::Flop,
                board,
                pot,
                oop_stack: oop_s,
                ip_stack: ip_s,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk,
                player: Player::Oop,
            };
            let curve = build_curve_for_state(&pub_st, icm_opt.as_ref(), rake);
            let eff_spr = (oop_s.min(ip_s) as f32) / (pot as f32);
            let mut local = Vec::with_capacity(2);
            for hero in [Player::Oop, Player::Ip] {
                if let Ok((feat, prof)) = extract_critic_v3_state_features(
                    &pub_st,
                    &oop_r,
                    &ip_r,
                    hero,
                    &curve,
                    rake,
                ) {
                    let geo_frac = (feat[77].exp() - 1.0).max(0.18);
                    let kink_frac = if feat[96] > 0.01 {
                        Some(feat[96].exp() - 1.0)
                    } else {
                        None
                    };
                    let menu = build_flop_critic_menu_v2(
                        eff_spr,
                        hero,
                        pub_st.can_donk,
                        geo_frac,
                        kink_frac,
                        &curve,
                    );
                    if let Ok((plan, evals)) = plan_flop_game_tree_v2_with_menu(
                        &pub_st,
                        &oop_r,
                        &ip_r,
                        hero,
                        Arc::clone(&flop_vnet),
                        icm_opt.as_ref(),
                        rake,
                        flop_gp_cfg,
                        false,
                        Some(&menu),
                    ) {
                        if evals.len() >= 2 {
                            local.push(CriticV3SpotGroup {
                                state_base: feat,
                                state_prof: prof,
                                street_is_turn: 0.0,
                                vil_counter_flag: if plan.name.contains("+V") { 1.0 } else { 0.0 },
                                cands: encode_evals_v3(&evals, hero, eff_spr, &feat, &curve),
                            });
                        }
                    }
                }
            }
            let c = done_flop.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 100 == 0 || c == num_flop_spots {
                eprintln!(
                    "  [gen-critic-data-v3] Flop {c}/{num_flop_spots} elapsed={:.1}s",
                    started.elapsed().as_secs_f64()
                );
            }
            local
        })
        .collect();
    groups.extend(flop_groups);

    let turn_groups: Vec<CriticV3SpotGroup> = (0..num_turn_spots)
        .into_par_iter()
        .flat_map(|idx| {
            let mut rng = SplitMix::new(
                seed.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    .wrapping_add(idx as u64 + 100_000),
            );
            let board = rng.sample_cards(4);
            let (raw_oop, raw_ip, _, _) =
                sample_preflop_ranges(&mut rng, preflop_bp.as_deref(), &board);
            let can_donk = rng.next_f32() < 0.50;
            let oop_r =
                perturb_turn_range_by_board(&mut rng, &board.cards()[..3], &raw_oop, can_donk);
            let ip_r =
                perturb_turn_range_by_board(&mut rng, &board.cards()[..3], &raw_ip, !can_donk);
            let pot = 1000u32;
            let mut spr = (1.0f32.ln() + rng.next_f32() * (14.0f32.ln() - 1.0f32.ln())).exp();
            let u_fmt = rng.next_f32();
            let supports_hu = flop_vnet.supports_hu_utility_curve();
            let (oop_s, ip_s, icm_opt, rake) = if !chipev_only && supports_hu && u_fmt < 0.55 {
                spr = (1.0f32.ln() + rng.next_f32() * (7.5f32.ln() - 1.0f32.ln())).exp();
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                crate::tourney_dataset::sample_tourney_icm_or_rake(rng.next_u64(), pot, eff)
            } else {
                let eff = ((pot as f32) * spr).round().max(200.0) as u32;
                (eff, eff, None, RakeConfig::NONE)
            };
            let pub_st = PublicState {
                street: Street::Turn,
                board,
                pot,
                oop_stack: oop_s,
                ip_stack: ip_s,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk,
                player: Player::Oop,
            };
            let curve = build_curve_for_state(&pub_st, icm_opt.as_ref(), rake);
            let eff_spr = (oop_s.min(ip_s) as f32) / (pot as f32);
            let mut local = Vec::with_capacity(2);
            for hero in [Player::Oop, Player::Ip] {
                if let Ok((feat, prof)) = extract_critic_v3_state_features(
                    &pub_st,
                    &oop_r,
                    &ip_r,
                    hero,
                    &curve,
                    rake,
                ) {
                    let geo_frac = (feat[77].exp() - 1.0).max(0.15);
                    let kink_frac = if feat[96] > 0.01 {
                        Some(feat[96].exp() - 1.0)
                    } else {
                        None
                    };
                    let menu = build_turn_critic_menu(
                        eff_spr,
                        hero,
                        pub_st.can_donk,
                        geo_frac,
                        kink_frac,
                        Some(&curve),
                    );
                    if let Ok((plan, evals)) = plan_turn_game_tree_with_menu(
                        &pub_st,
                        &oop_r,
                        &ip_r,
                        hero,
                        None,
                        icm_opt.as_ref(),
                        rake,
                        turn_gp_cfg,
                        false,
                        Some(&menu),
                    ) {
                        if evals.len() >= 2 {
                            local.push(CriticV3SpotGroup {
                                state_base: feat,
                                state_prof: prof,
                                street_is_turn: 1.0,
                                vil_counter_flag: if plan.name.contains("+V") { 1.0 } else { 0.0 },
                                cands: encode_evals_v3(&evals, hero, eff_spr, &feat, &curve),
                            });
                        }
                    }
                }
            }
            let c = done_turn.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 100 == 0 || c == num_turn_spots {
                eprintln!(
                    "  [gen-critic-data-v3] Turn {c}/{num_turn_spots} elapsed={:.1}s",
                    started.elapsed().as_secs_f64()
                );
            }
            local
        })
        .collect();
    groups.extend(turn_groups);

    let total_cands: usize = groups.iter().map(|g| g.cands.len()).sum();
    if let Some(parent) = out_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
    }
    let mut w = BufWriter::new(
        File::create(out_path.as_ref())
            .map_err(|e| format!("create critic v3 dataset {}: {e}", out_path.as_ref().display()))?,
    );
    w.write_all(crate::critic_v3::PDRCRD3_MAGIC)
        .map_err(|e| format!("write magic: {e}"))?;
    write_u32_le(&mut w, groups.len() as u32)?;
    write_u32_le(&mut w, crate::critic_v3::CRITIC_V3_STATE_DIM as u32)?;
    write_u32_le(&mut w, crate::critic_v3::CRITIC_V3_CAND_FLAT_DIM as u32)?;
    for g in &groups {
        write_f32_slice_le(&mut w, &g.state_base)?;
        write_f32_slice_le(&mut w, &g.state_prof)?;
        write_f32_slice_le(&mut w, &[g.street_is_turn, g.vil_counter_flag])?;
        write_u32_le(&mut w, g.cands.len() as u32)?;
        for (cf, ev, sc) in &g.cands {
            write_f32_slice_le(&mut w, cf)?;
            write_f32_slice_le(&mut w, &[*ev, *sc])?;
        }
    }
    w.flush().map_err(|e| format!("flush critic v3 dataset: {e}"))?;
    println!(
        "Wrote {} PDRCRD03 critic spot groups ({} evaluated candidate plans, avg {:.1}/spot, chipev_only={chipev_only}) to {} in {:.1}s",
        groups.len(),
        total_cands,
        total_cands as f64 / groups.len().max(1) as f64,
        out_path.as_ref().display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn mk_w(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix::new(seed);
        (0..n).map(|_| (rng.next_f32() - 0.5) * 0.2).collect()
    }

    fn dummy_v2() -> AcmSizingPriorNet {
        let (in_dim, h1, h2, h3, out_dim) =
            (SIZING_PRIOR_FEAT_DIM, 32, 32, 16, SIZING_PRIOR_V2_OUT_DIM);
        AcmSizingPriorNet::V2(MlpSizingPriorModel {
            in_dim,
            h1,
            h2,
            h3,
            out_dim,
            feat_mean: vec![0.0; in_dim],
            feat_inv_std: vec![1.0; in_dim],
            fc1_w: mk_w(h1 * in_dim, 1),
            fc1_b: mk_w(h1, 2),
            fc2_w: mk_w(h2 * h1, 3),
            fc2_b: mk_w(h2, 4),
            fc3_w: mk_w(h3 * h2, 5),
            fc3_b: mk_w(h3, 6),
            head_w: mk_w(out_dim * h3, 7),
            head_b: vec![
                -0.2, 0.3, 0.7, 0.2, -0.3, 0.55, 0.20, 0.45, 0.15, 0.35, 0.35, 0.62, -0.5, 0.0,
            ],
        })
    }

    fn dummy_v3_critic() -> AcmSizingPriorNet {
        let (in_dim, cand_dim, h1, h2, embed_dim, cand_h, inter_h) =
            (SIZING_PRIOR_FEAT_DIM, CAND_FEAT_DIM, 32, 32, 16, 16, 16);
        AcmSizingPriorNet::V3Critic(PlanCriticModel {
            in_dim,
            cand_dim,
            h1,
            h2,
            embed_dim,
            cand_h,
            inter_h,
            use_diff_interaction: false,
            feat_mean: vec![0.0; in_dim],
            feat_inv_std: vec![1.0; in_dim],
            s_fc1_w: mk_w(h1 * in_dim, 11),
            s_fc1_b: mk_w(h1, 12),
            s_fc2_w: mk_w(h2 * h1, 13),
            s_fc2_b: mk_w(h2, 14),
            s_fc3_w: mk_w(embed_dim * h2, 15),
            s_fc3_b: mk_w(embed_dim, 16),
            vc_head_w: mk_w(embed_dim, 17),
            vc_head_b: -0.4,
            c_fc1_w: mk_w(cand_h * cand_dim, 18),
            c_fc1_b: mk_w(cand_h, 19),
            c_fc2_w: mk_w(embed_dim * cand_h, 20),
            c_fc2_b: mk_w(embed_dim, 21),
            i_fc1_w: mk_w(inter_h * (2 * embed_dim), 22),
            i_fc1_b: mk_w(inter_h, 23),
            i_out_w: mk_w(inter_h, 24),
            i_out_b: 0.0,
        })
    }

    fn dummy_v31_critic() -> AcmSizingPriorNet {
        let (in_dim, cand_dim, h1, h2, embed_dim, cand_h, inter_h) = (
            CRITIC_V2_STATE_DIM,
            CRITIC_V2_CAND_DIM,
            32,
            32,
            16,
            16,
            16,
        );
        AcmSizingPriorNet::V31Critic(PlanCriticModel {
            in_dim,
            cand_dim,
            h1,
            h2,
            embed_dim,
            cand_h,
            inter_h,
            use_diff_interaction: true,
            feat_mean: vec![0.0; in_dim],
            feat_inv_std: vec![1.0; in_dim],
            s_fc1_w: mk_w(h1 * in_dim, 31),
            s_fc1_b: mk_w(h1, 32),
            s_fc2_w: mk_w(h2 * h1, 33),
            s_fc2_b: mk_w(h2, 34),
            s_fc3_w: mk_w(embed_dim * h2, 35),
            s_fc3_b: mk_w(embed_dim, 36),
            vc_head_w: mk_w(embed_dim, 37),
            vc_head_b: -0.3,
            c_fc1_w: mk_w(cand_h * cand_dim, 38),
            c_fc1_b: mk_w(cand_h, 39),
            c_fc2_w: mk_w(embed_dim * cand_h, 40),
            c_fc2_b: mk_w(embed_dim, 41),
            i_fc1_w: mk_w(inter_h * (2 * embed_dim), 42),
            i_fc1_b: mk_w(inter_h, 43),
            i_out_w: mk_w(inter_h, 44),
            i_out_b: 0.0,
        })
    }

    #[test]
    fn pdrcr002_bit_exact_suit_pot_scale_and_independent_affine_invariance() {
        let net = dummy_v31_critic();
        let AcmSizingPriorNet::V31Critic(ref model) = net else {
            unreachable!();
        };
        // 1. Save/load bit-exact roundtrip
        let tmp = std::env::temp_dir().join("pokedr_test_pdrcr002.bin");
        net.save_file(&tmp).expect("save pdrcr002");
        let loaded = AcmSizingPriorNet::load_file(&tmp).expect("load pdrcr002");
        let _ = std::fs::remove_file(&tmp);
        let AcmSizingPriorNet::V31Critic(ref m2) = loaded else {
            panic!("expected V31Critic");
        };
        let f_probe = [0.15f32; CRITIC_V2_STATE_DIM];
        let c_probe = [0.25f32; CRITIC_V2_CAND_DIM];
        let (h1, v1) = model.encode_state(&f_probe);
        let (h2, v2) = m2.encode_state(&f_probe);
        assert_eq!(v1.to_bits(), v2.to_bits());
        assert_eq!(
            model.score_candidate(&h1, &c_probe).to_bits(),
            m2.score_candidate(&h2, &c_probe).to_bits()
        );

        let oop_s = "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,KQs,KJs,QJs,JTs,T9s,98s,87s";
        let ip_s = "AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,ATs,KQs,KJs,QJs,AKo,AQo,KQo";

        // 2. Bit-exact suit symmetry (Flop & Turn, monotone + two-tone + paired!)
        for (b1s, b2s, street, can_donk) in [
            ("Ks9s3s", "Kd9d3d", Street::Flop, true),
            ("Jh4d3d", "Js4c3c", Street::Flop, true),
            ("9s7d4c6h", "9h7c4s6d", Street::Turn, true),
        ] {
            let b1 = Board::from_str(b1s).unwrap();
            let b2 = Board::from_str(b2s).unwrap();
            let o1 = RangeSpec::from_str(oop_s).unwrap().without_board_conflicts(&b1);
            let i1 = RangeSpec::from_str(ip_s).unwrap().without_board_conflicts(&b1);
            let o2 = RangeSpec::from_str(oop_s).unwrap().without_board_conflicts(&b2);
            let i2 = RangeSpec::from_str(ip_s).unwrap().without_board_conflicts(&b2);
            let st1 = PublicState {
                street,
                board: b1,
                pot: 1000,
                oop_stack: 5000,
                ip_stack: 5000,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk,
                player: Player::Oop,
            };
            let mut st2 = st1.clone();
            st2.board = b2;
            for hero in [Player::Oop, Player::Ip] {
                if street == Street::Flop {
                    let p1 = net.propose_flop_plan(&st1, &o1, &i1, hero, None, RakeConfig::NONE, 2).unwrap();
                    let p2 = net.propose_flop_plan(&st2, &o2, &i2, hero, None, RakeConfig::NONE, 2).unwrap();
                    assert_eq!(p1.name, p2.name);
                    assert_eq!(p1.hero_flop_bets, p2.hero_flop_bets);
                } else {
                    let p1 = net.propose_turn_plan(&st1, &o1, &i1, hero, None, RakeConfig::NONE, 1).unwrap();
                    let p2 = net.propose_turn_plan(&st2, &o2, &i2, hero, None, RakeConfig::NONE, 1).unwrap();
                    assert_eq!(p1.name, p2.name);
                    assert_eq!(p1.hero_turn_bets, p2.hero_turn_bets);
                }
            }
        }

        // 3. Bit-exact POT-SCALE invariance (pot=500 vs pot=1000 vs pot=4000 at fixed SPR=4.0!)
        let bf = Board::from_str("Ks9s3s").unwrap();
        let oop = RangeSpec::from_str(oop_s).unwrap().without_board_conflicts(&bf);
        let ip = RangeSpec::from_str(ip_s).unwrap().without_board_conflicts(&bf);
        let mk_st = |pot: u32| PublicState {
            street: Street::Flop,
            board: bf.clone(),
            pot,
            oop_stack: pot * 4,
            ip_stack: pot * 4,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let f500 = extract_critic_v2_state_features(
            &mk_st(500),
            &oop,
            &ip,
            Player::Ip,
            &HuUtilityCurve::chipev(500, 2000, 0, 0),
            RakeConfig::NONE,
        )
        .unwrap();
        let f4000 = extract_critic_v2_state_features(
            &mk_st(4000),
            &oop,
            &ip,
            Player::Ip,
            &HuUtilityCurve::chipev(4000, 16000, 0, 0),
            RakeConfig::NONE,
        )
        .unwrap();
        assert_eq!(f500, f4000, "PDRCR002 state features must be BIT-EXACT pot-scale invariant!");
        // Verify monotone flush-draw features are actually populated (B3 fix!)
        assert_eq!(f500[78], 1.0, "Ks9s3s must have is_monotone == 1.0");
        assert!(f500[82] > 0.10 && f500[83] > 0.10, "Ks9s3s must have nonzero FD mass");

        // 4. Bit-exact G1 Independent Power-of-2 & Adversarial Affine Utility Invariance on Satellite+PKO!
        let sat = IcmConfig::new(400, 8_800, 1_000, vec![1_000.0, 800.0], vec![1.0, 1.0, 1.0]).unwrap();
        let st_sat = PublicState {
            street: Street::Flop,
            board: bf.clone(),
            pot: 400,
            oop_stack: 8_800,
            ip_stack: 1_000,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let c_base = HuUtilityCurve::from_utility_fn_with_jumps(
            400, 8_800, 1_000,
            |so, si| sat.raw_equities(so, si).unwrap(),
            0.06, 0.0, 0.0, 0.02,
        );
        let (ao_p2, ai_p2) = ((1u64 << 13) as f64, 1.0 / ((1u64 << 9) as f64));
        let c_p2 = HuUtilityCurve::from_utility_fn_with_jumps(
            400, 8_800, 1_000,
            |so, si| { let (uo, ui) = sat.raw_equities(so, si).unwrap(); (ao_p2 * uo, ai_p2 * ui) },
            ao_p2 * 0.06, 0.0, 0.0, ai_p2 * 0.02,
        );
        let (ao, bo, ai, bi) = (7.319f64, 1342.7f64, 0.00137f64, -88.4f64);
        let c_adv = HuUtilityCurve::from_utility_fn_with_jumps(
            400, 8_800, 1_000,
            |so, si| { let (uo, ui) = sat.raw_equities(so, si).unwrap(); (ao * uo + bo, ai * ui + bi) },
            ao * 0.06, 0.0, 0.0, ai * 0.02,
        );
        let sb = extract_critic_v2_state_features(&st_sat, &oop, &ip, Player::Oop, &c_base, RakeConfig::NONE).unwrap();
        let sp = extract_critic_v2_state_features(&st_sat, &oop, &ip, Player::Oop, &c_p2, RakeConfig::NONE).unwrap();
        let sa = extract_critic_v2_state_features(&st_sat, &oop, &ip, Player::Oop, &c_adv, RakeConfig::NONE).unwrap();
        assert_eq!(sb, sp, "G1 power-of-2 state features must be BIT-EXACT 0 ULPs!");
        for (x, y) in sb.iter().zip(sa.iter()) {
            assert!((x - y).abs() < 1e-6, "G1 adversarial state diff {x} vs {y}");
        }
        let cb = encode_critic_v2_candidate_features(
            &[BetSizeSpec::PotFraction(0.20), BetSizeSpec::AllIn],
            &[RaiseSizeSpec::PotFraction(0.85)],
            true,
            Player::Oop,
            2.5,
            sb[77],
            0.0,
            &c_base,
        );
        let cp = encode_critic_v2_candidate_features(
            &[BetSizeSpec::PotFraction(0.20), BetSizeSpec::AllIn],
            &[RaiseSizeSpec::PotFraction(0.85)],
            true,
            Player::Oop,
            2.5,
            sp[77],
            0.0,
            &c_p2,
        );
        let ca = encode_critic_v2_candidate_features(
            &[BetSizeSpec::PotFraction(0.20), BetSizeSpec::AllIn],
            &[RaiseSizeSpec::PotFraction(0.85)],
            true,
            Player::Oop,
            2.5,
            sa[77],
            0.0,
            &c_adv,
        );
        assert_eq!(cb, cp, "G1 power-of-2 candidate features must be BIT-EXACT 0 ULPs!");
        for (x, y) in cb.iter().zip(ca.iter()) {
            assert!((x - y).abs() < 1e-6, "G1 adversarial candidate diff {x} vs {y}");
        }
        let (hb, _) = model.encode_state(&sb);
        let (hp, _) = model.encode_state(&sp);
        let (ha, _) = model.encode_state(&sa);
        assert_eq!(
            model.score_candidate(&hb, &cb).to_bits(),
            model.score_candidate(&hp, &cp).to_bits(),
            "G1 power-of-2 Q_theta must be BIT-EXACT 0 ULPs!"
        );
        assert!(
            (model.score_candidate(&hb, &cb) - model.score_candidate(&ha, &ca)).abs() < 1e-6,
            "G1 adversarial Q_theta diff too large!"
        );
    }

    #[test]
    fn sizing_prior_v2_and_v3_critic_bit_exact_suit_symmetry() {
        let models = [dummy_v2(), dummy_v3_critic()];
        let oop_s = "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,KQs,KJs,QJs,JTs,T9s,98s,87s";
        let ip_s = "AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,ATs,KQs,KJs,QJs,AKo,AQo,KQo";

        for (b1s, b2s, street, can_donk) in [
            ("Jh4d3d", "Js4c3c", Street::Flop, true),
            ("QdQs6h", "QsQd6c", Street::Flop, false),
            ("9s7d4c6h", "9h7c4s6d", Street::Turn, true),
            ("Kh8d5d5s", "Ks8c5c5h", Street::Turn, false),
        ] {
            let b1 = Board::from_str(b1s).unwrap();
            let b2 = Board::from_str(b2s).unwrap();
            let o1 = RangeSpec::from_str(oop_s).unwrap().without_board_conflicts(&b1);
            let i1 = RangeSpec::from_str(ip_s).unwrap().without_board_conflicts(&b1);
            let o2 = RangeSpec::from_str(oop_s).unwrap().without_board_conflicts(&b2);
            let i2 = RangeSpec::from_str(ip_s).unwrap().without_board_conflicts(&b2);
            let st1 = PublicState {
                street,
                board: b1,
                pot: 1000,
                oop_stack: 3500,
                ip_stack: 3500,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk,
                player: Player::Oop,
            };
            let mut st2 = st1.clone();
            st2.board = b2;
            for net in &models {
                for hero in [Player::Oop, Player::Ip] {
                    if street == Street::Flop {
                        let p1 = net
                            .propose_flop_plan(&st1, &o1, &i1, hero, None, RakeConfig::NONE, 2)
                            .unwrap();
                        let p2 = net
                            .propose_flop_plan(&st2, &o2, &i2, hero, None, RakeConfig::NONE, 2)
                            .unwrap();
                        assert_eq!(p1.name, p2.name);
                        assert_eq!(p1.hero_flop_bets, p2.hero_flop_bets);
                    } else {
                        let p1 = net
                            .propose_turn_plan(&st1, &o1, &i1, hero, None, RakeConfig::NONE, 2)
                            .unwrap();
                        let p2 = net
                            .propose_turn_plan(&st2, &o2, &i2, hero, None, RakeConfig::NONE, 2)
                            .unwrap();
                        assert_eq!(p1.name, p2.name);
                        assert_eq!(p1.hero_turn_bets, p2.hero_turn_bets);
                    }
                }
            }
        }
    }

    #[test]
    fn sizing_prior_v2_and_v3_save_load_roundtrip_bit_exact() {
        let feat = [0.25f32; SIZING_PRIOR_FEAT_DIM];
        let cand = [0.40f32; CAND_FEAT_DIM];
        for (idx, net) in [dummy_v2(), dummy_v3_critic()].iter().enumerate() {
            let tmp = std::env::temp_dir().join(format!("pokedr_test_sp_{idx}.bin"));
            net.save_file(&tmp).expect("save");
            let loaded = AcmSizingPriorNet::load_file(&tmp).expect("load");
            let _ = std::fs::remove_file(&tmp);
            match (net, &loaded) {
                (AcmSizingPriorNet::V2(a), AcmSizingPriorNet::V2(b)) => {
                    assert_eq!(a.forward_vec(&feat), b.forward_vec(&feat));
                }
                (AcmSizingPriorNet::V3Critic(a), AcmSizingPriorNet::V3Critic(b)) => {
                    let (ha, va) = a.encode_state(&feat);
                    let (hb, vb) = b.encode_state(&feat);
                    assert_eq!(va.to_bits(), vb.to_bits());
                    assert_eq!(
                        a.score_candidate(&ha, &cand).to_bits(),
                        b.score_candidate(&hb, &cand).to_bits()
                    );
                }
                _ => panic!("mismatched variant on roundtrip"),
            }
        }
    }

    #[test]
    fn pdrcr002_icm_ultra_low_spr_no_panic() {
        let net = dummy_v31_critic();
        let oop_s = "AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,KQs,AKo";
        let ip_s = "AA,KK,QQ,JJ,TT,99,AKs,AQs,KQs,AKo,AQo";
        for (board_s, street) in [("Ks9s3s", Street::Flop), ("9s7d4c6h", Street::Turn)] {
            let board = Board::from_str(board_s).unwrap();
            let oop = RangeSpec::from_str(oop_s).unwrap().without_board_conflicts(&board);
            let ip = RangeSpec::from_str(ip_s).unwrap().without_board_conflicts(&board);
            // Hyper-Turbo SNG ultra-low SPR cases: 100/1500 = 0.0667 (< 0.10!) and 1/1500 = 0.00067
            for eff in [100u32, 1u32] {
                let icm = IcmConfig::new(
                    1500,
                    eff,
                    eff,
                    vec![1000.0],
                    vec![0.65, 0.35],
                )
                .unwrap();
                let st = PublicState {
                    street,
                    board: board.clone(),
                    pot: 1500,
                    oop_stack: eff,
                    ip_stack: eff,
                    oop_street_commit: 0,
                    ip_street_commit: 0,
                    last_raise_size: 0,
                    raises_this_street: 0,
                    checks_this_street: 0,
                    can_donk: true,
                    player: Player::Oop,
                };
                for hero in [Player::Oop, Player::Ip] {
                    if street == Street::Flop {
                        let plan = net
                            .propose_flop_plan(&st, &oop, &ip, hero, Some(&icm), RakeConfig::NONE, 2)
                            .expect("ultra-low SPR flop plan must not panic or err");
                        assert!(!plan.name.is_empty());
                    } else {
                        let plan = net
                            .propose_turn_plan(&st, &oop, &ip, hero, Some(&icm), RakeConfig::NONE, 2)
                            .expect("ultra-low SPR turn plan must not panic or err");
                        assert!(!plan.name.is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn test_full_tree_equilibrium_snapshot_identity_and_subset_monotonicity() {
        use std::str::FromStr;

        // Verify Critic menus retain BOTH 1S(AI) and 2S(_,AI) at symmetric high-BF SPR=4.83
        // (proving ZERO ad-hoc heuristic AllIn bans remain in menu construction!).
        let pot = 3840u32;
        let eff = 18530u32;
        let others = vec![19850.0, 19850.0, 19850.0, 19550.0];
        let payouts = vec![80.0, 55.0, 43.0, 40.0, 22.0, 0.0];
        let icm = IcmConfig::new(pot, eff, eff, others, payouts).unwrap();
        let curve = HuUtilityCurve::from_icm(&icm, pot, eff, eff);
        let spr = eff as f32 / pot as f32;
        let flop_menu = build_flop_critic_menu_v2(spr, Player::Ip, true, 0.65, None, &curve);
        assert!(
            flop_menu.iter().any(|(_, b, _, _)| b.len() == 1 && b[0] == BetSizeSpec::AllIn),
            "Flop v3.6 menu must include 1S(AI) without heuristic ban!"
        );
        assert!(
            flop_menu.iter().any(|(_, b, _, _)| b.len() == 2 && b.contains(&BetSizeSpec::AllIn)),
            "Flop v3.6 menu must include 2S(_,AI) without heuristic ban!"
        );
        let turn_menu = build_turn_critic_menu(spr, Player::Ip, true, 1.0, None, Some(&curve));
        assert!(
            turn_menu.iter().any(|(_, b, _, _)| b.contains(&BetSizeSpec::AllIn)),
            "Turn v3.6 menu must include AllIn without heuristic ban!"
        );

        // Verify mathematical properties of `FullTreeHeroSnapshot` on a compact River ICM tree:
        // (1) Exact full-tree identity (`allowed = all true => V == full_profile_ev`, 0-ULP),
        // (2) Strict subset monotonicity (`P1 ⊆ P2 => V(P1) <= V(P2)`, Braess-free under ICM!).
        let board = Board::from_str("Qs8c3d2h7s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AQo,KQo,88,77,A5s,65s").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AQo,KQo,99,88,A4s,54s").unwrap();
        let st = PublicState {
            street: Street::River,
            board,
            pot,
            oop_stack: eff,
            ip_stack: eff,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: false,
            player: Player::Oop,
        };
        let mut tmpl = crate::game_plan::base_flop_template(spr);
        tmpl.action_abstraction.river.first_bet_sizes = vec![
            BetSizeSpec::PotFraction(0.35),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::AllIn,
        ];
        tmpl.action_abstraction.raise.max_raises_per_street = 1;
        tmpl.action_abstraction.raise.merging_threshold = 0.04;
        let tree = pokedr_core::TreeBuilder::new(tmpl)
            .unwrap()
            .build_from_state(st, oop.clone(), ip.clone(), pokedr_core::DepthLimit::None)
            .unwrap();
        let mut sol = pokedr_core::NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        sol.set_icm(icm).unwrap();
        sol.run_with_progress(
            pokedr_core::RealCfrConfig {
                iterations: 64,
                variant: pokedr_core::RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
                average_strategy: pokedr_core::RealCfrAverageStrategy::ReachWeighted,
            },
            |_| {},
        )
        .unwrap();
        let snap = sol.capture_full_tree_hero_snapshot(Player::Ip).unwrap();
        let r85 = [RaiseSizeSpec::PotFraction(0.85)];
        let mask_full = crate::game_plan::build_candidate_action_mask(
            sol.tree(),
            Player::Ip,
            spr,
            &[BetSizeSpec::PotFraction(0.35), BetSizeSpec::PotFraction(0.75), BetSizeSpec::AllIn],
            &r85,
        );
        let mask_sub2 = crate::game_plan::build_candidate_action_mask(
            sol.tree(),
            Player::Ip,
            spr,
            &[BetSizeSpec::PotFraction(0.35), BetSizeSpec::AllIn],
            &r85,
        );
        let mask_sub1_35 = crate::game_plan::build_candidate_action_mask(
            sol.tree(),
            Player::Ip,
            spr,
            &[BetSizeSpec::PotFraction(0.35)],
            &r85,
        );
        let mask_sub1_ai = crate::game_plan::build_candidate_action_mask(
            sol.tree(),
            Player::Ip,
            spr,
            &[BetSizeSpec::AllIn],
            &r85,
        );
        let mask_chk = crate::game_plan::build_candidate_action_mask(
            sol.tree(),
            Player::Ip,
            spr,
            &[],
            &r85,
        );
        let v_full = sol.eval_restricted_menu_ev(&snap, &mask_full).unwrap();
        let v_sub2 = sol.eval_restricted_menu_ev(&snap, &mask_sub2).unwrap();
        let v_35 = sol.eval_restricted_menu_ev(&snap, &mask_sub1_35).unwrap();
        let v_ai = sol.eval_restricted_menu_ev(&snap, &mask_sub1_ai).unwrap();
        let v_chk = sol.eval_restricted_menu_ev(&snap, &mask_chk).unwrap();
        assert!(
            (v_full - snap.full_profile_ev).abs() < 1e-5,
            "full-tree identity violated: {v_full} vs {}",
            snap.full_profile_ev
        );
        assert!(v_chk <= v_35 + 1e-5 && v_35 <= v_sub2 + 1e-5 && v_sub2 <= v_full + 1e-5,
            "monotonicity violated: chk={v_chk} 35={v_35} sub2={v_sub2} full={v_full}");
        assert!(v_chk <= v_ai + 1e-5 && v_ai <= v_sub2 + 1e-5,
            "monotonicity violated: chk={v_chk} ai={v_ai} sub2={v_sub2}");
    }

    #[test]
    #[ignore]
    fn diag_repro_legend_season_sym_high_bf() {
        use std::str::FromStr;

        // Exact user bug report reproduction:
        // 6-max [20000]*6, sb=300, bb=600, ante=150, fgs_depth=1, payouts=[80,55,43,40,22,0]
        // BTN Open 2.2BB (1320) -> BB Call, pot=3840, oop=ip=18530, SPR=4.826, hero=IP, can_donk=true
        let pot = 3840u32;
        let eff = 18530u32;
        let others = vec![19850.0, 19850.0, 19850.0, 19550.0];
        let payouts = vec![80.0, 55.0, 43.0, 40.0, 22.0, 0.0];
        let mut icm = IcmConfig::new(pot, eff, eff, others.clone(), payouts.clone()).unwrap();
        let tot = 2.0 * eff as f64 + pot as f64;
        let mut knots = Vec::with_capacity(65);
        for k in 0..65 {
            let so = tot * (k as f64 / 64.0);
            let si = (tot - so).max(0.0);
            let st_f = vec![others[0], others[1], others[2], si, others[3], so];
            let eq = crate::tournament_equities(&st_f, &payouts, 300.0, 600.0, 150.0, 0.0, 1).unwrap();
            knots.push((so, eq[5], eq[3]));
        }
        icm = icm.with_custom_curve(pot, knots).unwrap();
        let spr = eff as f32 / pot as f32;
        let bf_o = exact_bubble_factor(&icm, pot, eff, eff, Player::Oop);
        let bf_i = exact_bubble_factor(&icm, pot, eff, eff, Player::Ip);
        println!("Legend Season ICM: SPR={spr:.3}, BF_oop={bf_o:.3}, BF_ip={bf_i:.3}");

        let oop = RangeSpec::from_str("22+,A2s+,K2s+,Q4s+,J6s+,T6s+,96s+,85s+,75s+,64s+,54s,A7o+,K9o+,Q9o+,J9o+,T9o").unwrap();
        let ip = RangeSpec::from_str("22+,A2s+,K5s+,Q7s+,J8s+,T8s+,97s+,87s,76s,65s,A8o+,KTo+,QTo+,JTo").unwrap();

        let root_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let vnet: Arc<dyn LeafValueEvaluator> =
            Arc::new(crate::value_net::ValueNetLeafEvaluator::load_file(root_dir.join("work/models/flop_end_v161_gen1_opt.pdrvn")).unwrap());
        let cr_v36_path = root_dir.join("work/models/flop_critic_v36_icm.pdrcr2");
        let cr_path = if cr_v36_path.exists() {
            cr_v36_path
        } else {
            root_dir.join("work/models/flop_critic_v35_icm.pdrcr2")
        };
        let cr = AcmSizingPriorNet::load_file(&cr_path).unwrap();
        let mut tmpl_solve = crate::game_plan::base_flop_template(spr);
        tmpl_solve.action_abstraction.raise.max_raises_per_street = 2;

        let cfg = GamePlanConfig { scout_target_combos: 48, scout_iterations: 24, kappa_leaf: 0.0012, max_raises: 2 };
        for b_str in ["Qs8c3d", "Js8c3d", "Ks8s3s", "As8d3c", "7s6d5c", "Kh9d4c"] {
            let board = Board::from_str(b_str).unwrap();
            let st = PublicState {
                street: Street::Flop,
                board,
                pot,
                oop_stack: eff,
                ip_stack: eff,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            };
            let p_icm = cr.propose_flop_plan(&st, &oop, &ip, Player::Ip, Some(&icm), RakeConfig::NONE, 2).unwrap();
            let p_ce = cr.propose_flop_plan(&st, &oop, &ip, Player::Ip, None, RakeConfig::NONE, 2).unwrap();

            let curve = build_curve_for_state(&st, Some(&icm), RakeConfig::NONE);
            let feat = extract_critic_v2_state_features(&st, &oop, &ip, Player::Ip, &curve, RakeConfig::NONE).unwrap();
            let geo = (feat[77].exp() - 1.0).max(0.18);
            // Full unrestricted menu natively includes BOTH 1S(AI) and 2S(_,AI) — ZERO heuristic bans!
            let menu = build_flop_critic_menu_v2(spr, Player::Ip, true, geo, None, &curve);
            assert!(menu.iter().any(|(_, b, _, _)| b.len() == 1 && b[0] == BetSizeSpec::AllIn));
            assert!(menu.iter().any(|(_, b, _, _)| b.len() == 2 && b.contains(&BetSizeSpec::AllIn)));

            let (plan, evals) = plan_flop_game_tree_v2_with_menu(
                &st, &oop, &ip, Player::Ip, Arc::clone(&vnet), Some(&icm), RakeConfig::NONE, cfg, false, Some(&menu)
            ).unwrap();
            let ai_row = evals.iter().find(|e| e.hero_bets.len() == 1 && e.hero_bets[0] == BetSizeSpec::AllIn).unwrap();
            let ai2_best = evals.iter().filter(|e| e.hero_bets.len() == 2 && e.hero_bets.contains(&BetSizeSpec::AllIn)).max_by(|a, b| a.score.total_cmp(&b.score)).unwrap();
            let winner = &evals[0];
            println!(
                "  {b_str}: teacher={:<16} (ev={:.5}, lf={}, sc={:.5}) | vs 1S(AI) dSc={:+.2}mP | vs 2S(_,AI) dSc={:+.2}mP | critic_ICM={:<16} critic_CE={:<16}",
                winner.name, winner.ev_pot, winner.n_leaves, winner.score,
                (winner.score - ai_row.score) * 1000.0,
                (winner.score - ai2_best.score) * 1000.0,
                p_icm.name, p_ce.name,
            );
            assert!(!winner.name.contains("AI"), "Principled full-tree teacher must NEVER pick AI on {b_str}, got {}", winner.name);
            assert!(winner.ev_pot > ai_row.ev_pot, "Winner EV must strictly beat 1S(AI) on {b_str}");
            assert!(winner.score > ai2_best.score, "Winner score must strictly beat dead 2S(_,AI) on {b_str}");
            let _ = &plan;
            let _ = &tmpl_solve;
        }

        // Also verify OOP 3BP (!can_donk) on Qs8c3d under legend_season (real unrestricted menu)!
        let st_oop_3bp = PublicState {
            street: Street::Flop, board: Board::from_str("Qs8c3d").unwrap(),
            pot, oop_stack: eff, ip_stack: eff, oop_street_commit: 0, ip_street_commit: 0,
            last_raise_size: 0, raises_this_street: 0, checks_this_street: 0,
            can_donk: false, player: Player::Oop,
        };
        let curve3 = build_curve_for_state(&st_oop_3bp, Some(&icm), RakeConfig::NONE);
        let m3 = build_flop_critic_menu_v2(spr, Player::Oop, false, 0.65, None, &curve3);
        let (p3, e3) = plan_flop_game_tree_v2_with_menu(
            &st_oop_3bp, &ip, &oop, Player::Oop, Arc::clone(&vnet), Some(&icm), RakeConfig::NONE, cfg, false, Some(&m3)
        ).unwrap();
        let ai3 = e3.iter().find(|e| e.hero_bets.len() == 1 && e.hero_bets[0] == BetSizeSpec::AllIn).unwrap();
        println!("  OOP 3BP (!can_donk) Qs8c3d: winner={} (ev={:.5}, sc={:.5}) vs 1S(AI) dSc={:+.2}mP", p3.name, e3[0].ev_pot, e3[0].score, (e3[0].score - ai3.score)*1000.0);
        assert!(!p3.name.contains("AI"), "Full-tree OOP 3BP teacher must NEVER pick AI!");

        // Also verify Asymmetric Coercer (SPR=2.25 Satellite Big Stack): AllIn MUST stay eligible and competitive!
        let icm_co = IcmConfig::new(1000, 2250, 9000, vec![2200.0, 2100.0], vec![1.0, 1.0, 1.0]).unwrap();
        let st_co = PublicState {
            street: Street::Flop, board: Board::from_str("As8d3c").unwrap(),
            pot: 1000, oop_stack: 2250, ip_stack: 9000, oop_street_commit: 0, ip_street_commit: 0,
            last_raise_size: 0, raises_this_street: 0, checks_this_street: 0,
            can_donk: true, player: Player::Oop,
        };
        let curve_co = build_curve_for_state(&st_co, Some(&icm_co), RakeConfig::NONE);
        let m_co = build_flop_critic_menu_v2(2.25, Player::Ip, true, 0.55, None, &curve_co);
        let (p_co, e_co) = plan_flop_game_tree_v2_with_menu(
            &st_co, &oop, &ip, Player::Ip, Arc::clone(&vnet), Some(&icm_co), RakeConfig::NONE, cfg, false, Some(&m_co)
        ).unwrap();
        println!("  Asymmetric Sat Coercer (SPR=2.25) As8d3c: winner={} top3={:?}",
            p_co.name, e_co.iter().take(3).map(|e| (&e.name, format!("{:.4}", e.score))).collect::<Vec<_>>());

        // Also verify Turn exact teacher on Qs8c3d2h legend_season (unrestricted menu including AllIn)!
        let st_t = PublicState {
            street: Street::Turn, board: Board::from_str("Qs8c3d2h").unwrap(),
            pot, oop_stack: eff, ip_stack: eff, oop_street_commit: 0, ip_street_commit: 0,
            last_raise_size: 0, raises_this_street: 0, checks_this_street: 0,
            can_donk: true, player: Player::Oop,
        };
        let t_cfg = TurnGamePlanConfig { scout_target_combos: 28, scout_iterations: 20, kappa_leaf: 0.00025, max_raises: 2, eval_max_raises: Some(2) };
        let mut tm = build_turn_critic_menu(spr, Player::Ip, true, 1.0, None, Some(&curve3));
        tm.push(("IP-TQ:1S(AI)".into(), vec![BetSizeSpec::AllIn], false, vec![RaiseSizeSpec::PotFraction(0.85)]));
        let (pt, et) = plan_turn_game_tree_with_menu(
            &st_t, &oop, &ip, Player::Ip, None, Some(&icm), RakeConfig::NONE, t_cfg, false, Some(&tm)
        ).unwrap();
        let ait = et.iter().find(|e| e.hero_bets.len() == 1 && e.hero_bets[0] == BetSizeSpec::AllIn).unwrap();
        println!("  TURN Qs8c3d2h: winner={} (score={:.5}) vs 1S(AI) score={:.5} (margin={:+.2}mP)",
            pt.name, et[0].score, ait.score, (et[0].score - ait.score)*1000.0);
        assert!(!pt.name.contains("AI"), "Full-tree Turn teacher must NEVER pick AI!");
    }
}
