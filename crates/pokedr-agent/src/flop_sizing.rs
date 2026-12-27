//! Global Flop Bet-Sizing Proposal (`FlopSizingNet`, RBF-K4) and Thick Villain Attack Grid.
//!
//! Architecture (Phase 4B Step 5):
//! - **3 Global Hero Flop Basins**:
//!   - Basin 0 (`SmallMerged`):       `[0.25p, 0.75p]` (+ `AllIn` when `SPR <= 3.5`)
//!   - Basin 1 (`SmallPolarOverbet`): `[0.33p, 1.50p]` (+ `AllIn` when `SPR <= 3.5`)
//!   - Basin 2 (`BigPolarJam`):       `[0.65p, AllIn]` (`[0.65p, 2.00p]` when `SPR > 6.0`)
//! - **Thick Villain Flop Attack Grid**: `[0.25p, 0.50p, 1.00p, 2.00p, AllIn]`, `max_raises = 2`,
//!   protecting Hero's checking & betting ranges simultaneously against all MultiSize LBR attacks.
//! - **0.2ms Online Proposal (`FlopSizingNet`, `PDRFSZ01`, ~15 KB)**:
//!   Uses 80 purely public, suit-invariant, private-hand-blind features (`g_in[53]` + `hero_is_ip`
//!   + `PDRVN011/012` `(V_hero, V_vil, dV_hero/dw, dV_vil/dw)` + exact 4x4 legal-pair equity
//!   dominance `Jn_4x4[16]` + 6 smooth rational SPR anchors) fed into an MLP(80->64->32) +
//!   Gaussian RBF-K4 prototype head predicting the 3 basin EVs in `< 20 us`.

use crate::belief::{BeliefState, NUM_PRIVATE_COMBOS, combo_index_1326};
use crate::equity_features::{
    EQV2_GLOBAL_DIM, OpponentRemovalStats, compute_exact_equity_features_for_combos_ex,
    encode_eqv2_global,
};
use crate::preflop_solver::PreflopBlueprint;
use crate::state::{HunlAction, HunlState, Seat};
use crate::value_net::ValueNetLeafEvaluator;
use pokedr_core::{
    ActionAbstraction, BetSizeSpec, Board, Card, ChanceExpansion, ComboWeight, DepthLimit,
    LeafEvalContext, LeafValueEvaluator, NodeLocalCfrSolver, Player, PublicState, RaisePolicy,
    RaiseSizeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, Street,
    StreetTemplate, TreeBuilder, TreeTemplate,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub const PDRFSZ_MAGIC: &[u8; 8] = b"PDRFSZ01";
pub const PDRFSZD_MAGIC: &[u8; 8] = b"PDRFSZD1";
pub const FLOP_SIZING_FEAT_DIM: usize = 80;
pub const NUM_FLOP_BASINS: usize = 3;
pub const RBF_K: usize = 4;

/// 3 Global Hero Flop Bet Basins (with fixed `SPR <= 3.5` All-In anchor).
pub fn flop_hero_basin_bets(basin: usize, spr: f32) -> Vec<BetSizeSpec> {
    let mut bets = match basin {
        0 => vec![BetSizeSpec::PotFraction(0.25), BetSizeSpec::PotFraction(0.75)],
        1 => vec![BetSizeSpec::PotFraction(0.33), BetSizeSpec::PotFraction(1.50)],
        _ => {
            if spr <= 6.0 {
                vec![BetSizeSpec::PotFraction(0.65), BetSizeSpec::AllIn]
            } else {
                vec![BetSizeSpec::PotFraction(0.65), BetSizeSpec::PotFraction(2.00)]
            }
        }
    };
    if spr <= 3.5 && !bets.contains(&BetSizeSpec::AllIn) {
        bets.push(BetSizeSpec::AllIn);
    }
    bets
}

/// Lean leaf-budget-aware thick Villain Flop attack grid defending Hero against MultiSize LBR.
/// Uses 3 geometrically spaced sizes (`0.33p / 0.75p / 1.50p`, or `AllIn` when `SPR <= 3.5`)
/// while keeping OOP `donk_bet_sizes` at 1 size (`0.33p`) so live 650ms Flop DCFR+ retains
/// ~40-50+ iterations instead of starving at 17-25 iterations.
pub fn flop_villain_thick_bets(spr: f32) -> Vec<BetSizeSpec> {
    if spr <= 3.5 {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::AllIn,
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.50),
        ]
    }
}

/// Default heuristic basin when no trained `FlopSizingNet` file is loaded.
/// Grounded in the 1,000-spot 3-Basin Flop Oracle: Basin 0 (`[0.25, 0.75] + AllIn@SPR<=3.5`)
/// dominates low/mid SPR, while Basin 1 (`[0.33, 1.50]`) shines at deep SPR.
pub fn default_flop_basin(spr: f32) -> usize {
    if spr <= 12.0 {
        0
    } else {
        1
    }
}

/// Extract 80 purely public, suit-invariant, private-hand-blind Flop sizing features.
/// Reuses the thread-local exact-equity cache so marginal online cost is `< 0.3ms`.
#[allow(clippy::too_many_arguments)]
pub fn extract_flop_sizing_features(
    board: &Board,
    pot: u32,
    eff_stack: u32,
    can_donk: bool,
    hero: Player,
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
    smooth_eval: Option<&ValueNetLeafEvaluator>,
) -> Result<[f32; FLOP_SIZING_FEAT_DIM], String> {
    let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_reach = Vec::with_capacity(oop_combos.len());
    let mut ip_reach = Vec::with_capacity(ip_combos.len());
    let mut o_sum = 0.0f32;
    let mut i_sum = 0.0f32;
    for cw in oop_combos {
        if !board.contains(cw.first) && !board.contains(cw.second) && cw.weight > 0.0 {
            o_sum += cw.weight;
        }
    }
    for cw in ip_combos {
        if !board.contains(cw.first) && !board.contains(cw.second) && cw.weight > 0.0 {
            i_sum += cw.weight;
        }
    }
    if o_sum <= 1e-12 || i_sum <= 1e-12 {
        return Ok([0.0f32; FLOP_SIZING_FEAT_DIM]);
    }
    for cw in oop_combos {
        let w = if !board.contains(cw.first) && !board.contains(cw.second) && cw.weight > 0.0 {
            cw.weight / o_sum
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
        let w = if !board.contains(cw.first) && !board.contains(cw.second) && cw.weight > 0.0 {
            cw.weight / i_sum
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

    let eq_feat = compute_exact_equity_features_for_combos_ex(
        board,
        &oop_norm,
        &ip_norm,
        Some((oop_combos, ip_combos)),
        true,
    )?;
    let oop_stats = OpponentRemovalStats::from_range(oop_combos, &oop_norm, &eq_feat.eq_oop);
    let ip_stats = OpponentRemovalStats::from_range(ip_combos, &ip_norm, &eq_feat.eq_ip);
    let (g_in, pm) = encode_eqv2_global(
        board.cards().len(),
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

    let mut feat = [0.0f32; FLOP_SIZING_FEAT_DIM];
    feat[..EQV2_GLOBAL_DIM].copy_from_slice(&g_in);
    feat[52] = if can_donk { 1.0 } else { 0.0 };
    feat[53] = if hero == Player::Ip { 1.0 } else { 0.0 };

    // Optional PDRVN011/012 Flop-root Value & Sobolev SPR sensitivity `dV_hero / d[ln(1+s)]`
    let (vo, vi, dvo_dw, dvi_dw) = if let Some(ev) = smooth_eval {
        let ctx = LeafEvalContext {
            board,
            pot,
            oop_total_commit: 0,
            ip_total_commit: 0,
            oop_stack: eff_stack,
            ip_stack: eff_stack,
            can_donk,
            rake: pokedr_core::RakeConfig::NONE,
            update_player: Player::Oop,
            oop_combos,
            ip_combos,
            oop_reach: &oop_reach,
            ip_reach: &ip_reach,
        };
        match ev.evaluate_leaf_with_spr_deriv(&ctx) {
            Ok((a, b, da, db, _)) => (a, b, da, db),
            Err(_) => (g_in[20], 1.0 - g_in[20], 0.0, 0.0),
        }
    } else {
        (g_in[20], 1.0 - g_in[20], 0.0, 0.0)
    };
    if hero == Player::Oop {
        feat[54] = vo;
        feat[55] = vi;
        feat[56] = dvo_dw;
        feat[57] = dvi_dw;
    } else {
        feat[54] = vi;
        feat[55] = vo;
        feat[56] = dvi_dw;
        feat[57] = dvo_dw;
    }

    // Exact 4x4 legal-pair equity-quartile dominance matrix Jn_4x4[q_o, q_i] in O(N) via inclusion-exclusion!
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
                let mut m_qi =
                    ip_q_tot[qi] - ip_q_card[qi][cw.first.index()] - ip_q_card[qi][cw.second.index()];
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
        feat[58 + k] = (jn4[k] * inv_pm) as f32;
    }

    // 6 smooth rational SPR basis anchors
    let spr = (eff_stack as f32 / (pot as f32).max(1.0)).max(0.0);
    let anchors = [0.5f32, 1.5, 3.5, 8.0, 18.0, 40.0];
    for (k, &c) in anchors.iter().enumerate() {
        feat[74 + k] = spr / (spr + c);
    }

    Ok(feat)
}

#[derive(Debug, Clone)]
pub struct FlopSizingNet {
    pub in_dim: usize,
    pub h1: usize,
    pub h2: usize,
    pub num_rbf: usize,
    pub num_basins: usize,
    pub feat_mean: Vec<f32>,
    pub feat_inv_std: Vec<f32>,
    pub fc1_w: Vec<f32>, // [h1, in_dim]
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>, // [h2, h1]
    pub fc2_b: Vec<f32>,
    pub rbf_centers: Vec<f32>,      // [num_rbf, h2]
    pub rbf_log_inv_sig2: Vec<f32>, // [num_rbf]
    pub rbf_head_w: Vec<f32>,       // [num_rbf, num_basins, h2]
    pub rbf_head_b: Vec<f32>,       // [num_rbf, num_basins]
    pub base_w: Vec<f32>,           // [num_basins, h2]
    pub base_b: Vec<f32>,           // [num_basins]
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("read u32: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_vec_le<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw).map_err(|e| format!("read f32[{n}]: {e}"))?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

impl FlopSizingNet {
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let mut r = BufReader::new(
            File::open(path.as_ref())
                .map_err(|e| format!("open FlopSizingNet {}: {e}", path.as_ref().display()))?,
        );
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read FlopSizingNet magic: {e}"))?;
        if &magic != PDRFSZ_MAGIC {
            return Err(format!("invalid FlopSizingNet magic {magic:?}"));
        }
        let in_dim = read_u32_le(&mut r)? as usize;
        let h1 = read_u32_le(&mut r)? as usize;
        let h2 = read_u32_le(&mut r)? as usize;
        let num_rbf = read_u32_le(&mut r)? as usize;
        let num_basins = read_u32_le(&mut r)? as usize;
        if in_dim != FLOP_SIZING_FEAT_DIM || num_basins != NUM_FLOP_BASINS || num_rbf == 0 || h1 == 0 || h2 == 0 {
            return Err(format!(
                "invalid FlopSizingNet dims in={in_dim} h1={h1} h2={h2} k={num_rbf} b={num_basins}"
            ));
        }
        let feat_mean = read_f32_vec_le(&mut r, in_dim)?;
        let feat_inv_std = read_f32_vec_le(&mut r, in_dim)?;
        let fc1_w = read_f32_vec_le(&mut r, h1 * in_dim)?;
        let fc1_b = read_f32_vec_le(&mut r, h1)?;
        let fc2_w = read_f32_vec_le(&mut r, h2 * h1)?;
        let fc2_b = read_f32_vec_le(&mut r, h2)?;
        let rbf_centers = read_f32_vec_le(&mut r, num_rbf * h2)?;
        let rbf_log_inv_sig2 = read_f32_vec_le(&mut r, num_rbf)?;
        let rbf_head_w = read_f32_vec_le(&mut r, num_rbf * num_basins * h2)?;
        let rbf_head_b = read_f32_vec_le(&mut r, num_rbf * num_basins)?;
        let base_w = read_f32_vec_le(&mut r, num_basins * h2)?;
        let base_b = read_f32_vec_le(&mut r, num_basins)?;
        Ok(Self {
            in_dim,
            h1,
            h2,
            num_rbf,
            num_basins,
            feat_mean,
            feat_inv_std,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            rbf_centers,
            rbf_log_inv_sig2,
            rbf_head_w,
            rbf_head_b,
            base_w,
            base_b,
        })
    }

    /// Predict expected Hero EV (pot units) across all 3 Flop basins and return `(best_basin, pred_evs)` in `< 20 us`.
    pub fn propose_basin(&self, feat: &[f32; FLOP_SIZING_FEAT_DIM]) -> (usize, [f32; NUM_FLOP_BASINS]) {
        let mut x = [0.0f32; FLOP_SIZING_FEAT_DIM];
        for i in 0..FLOP_SIZING_FEAT_DIM {
            x[i] = ((feat[i] - self.feat_mean[i]) * self.feat_inv_std[i]).clamp(-8.0, 8.0);
        }
        let mut z1 = vec![0.0f32; self.h1];
        for o in 0..self.h1 {
            let row = &self.fc1_w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.fc1_b[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            z1[o] = acc / (1.0 + (-acc).exp());
        }
        let mut h = vec![0.0f32; self.h2];
        for o in 0..self.h2 {
            let row = &self.fc2_w[o * self.h1..(o + 1) * self.h1];
            let mut acc = self.fc2_b[o];
            for i in 0..self.h1 {
                acc += row[i] * z1[i];
            }
            h[o] = acc / (1.0 + (-acc).exp());
        }

        // Gaussian RBF-K4 gating weights
        let mut logits = vec![0.0f32; self.num_rbf];
        let mut max_l = f32::NEG_INFINITY;
        for k in 0..self.num_rbf {
            let c = &self.rbf_centers[k * self.h2..(k + 1) * self.h2];
            let mut d2 = 0.0f32;
            for j in 0..self.h2 {
                let diff = h[j] - c[j];
                d2 += diff * diff;
            }
            let inv_sig2 = self.rbf_log_inv_sig2[k].clamp(-6.0, 6.0).exp();
            let l = -0.5 * inv_sig2 * d2;
            logits[k] = l;
            if l > max_l {
                max_l = l;
            }
        }
        let mut w_rbf = vec![0.0f32; self.num_rbf];
        let mut w_sum = 0.0f32;
        for k in 0..self.num_rbf {
            let e = (logits[k] - max_l).exp();
            w_rbf[k] = e;
            w_sum += e;
        }
        for w in &mut w_rbf {
            *w /= w_sum.max(1e-12);
        }

        let mut out = [0.0f32; NUM_FLOP_BASINS];
        for b in 0..NUM_FLOP_BASINS {
            let brow = &self.base_w[b * self.h2..(b + 1) * self.h2];
            let mut v = self.base_b[b];
            for j in 0..self.h2 {
                v += brow[j] * h[j];
            }
            for k in 0..self.num_rbf {
                let hrow = &self.rbf_head_w[(k * NUM_FLOP_BASINS + b) * self.h2..(k * NUM_FLOP_BASINS + b + 1) * self.h2];
                let mut kv = self.rbf_head_b[k * NUM_FLOP_BASINS + b];
                for j in 0..self.h2 {
                    kv += hrow[j] * h[j];
                }
                v += w_rbf[k] * kv;
            }
            out[b] = v;
        }
        let mut best_b = 0usize;
        let mut best_v = out[0];
        for b in 1..NUM_FLOP_BASINS {
            if out[b] > best_v {
                best_v = out[b];
                best_b = b;
            }
        }
        (best_b, out)
    }
}

struct SimpleRng(u64);
impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn sample_flop(&mut self) -> Board {
        let deck = Card::deck();
        let mut chosen = Vec::with_capacity(3);
        while chosen.len() < 3 {
            let c = deck[(self.next_u64() as usize) % 52];
            if !chosen.contains(&c) {
                chosen.push(c);
            }
        }
        Board::new(chosen).expect("valid flop")
    }
}

/// Offline 3-Basin Flop Sizing Oracle dataset generator (uses `PDRVN011`/`PDRVN012` at 250+ iters).
/// Evaluates Hero's exact equilibrium EV under all 3 global basins against the thick 5-size Villain
/// Flop attack grid (`[0.25, 0.50, 1.00, 2.00, AllIn]`, `max_raises = 2`) and writes `PDRFSZD1`.
pub fn generate_flop_sizing_dataset(
    flop_vnet: Arc<ValueNetLeafEvaluator>,
    preflop_bp: Option<Arc<PreflopBlueprint>>,
    num_spots: usize,
    iterations: u32,
    max_combos: usize,
    seed: u64,
    out_path: impl AsRef<Path>,
) -> Result<(), String> {
    let started = Instant::now();
    let progress = AtomicUsize::new(0);
    let leaf_eval: Arc<dyn LeafValueEvaluator> = flop_vnet.clone();

    let records: Vec<([f32; FLOP_SIZING_FEAT_DIM], [f32; NUM_FLOP_BASINS], f32, f32)> = (0..num_spots)
        .into_par_iter()
        .map(|idx| {
            let mut rng = SimpleRng::new(
                seed.wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(idx as u64 + 1),
            );
            let board = rng.sample_flop();
            let u = rng.next_f32();
            let mut st = HunlState::new_slumbot_hand();
            let (line, lo_spr, hi_spr): (&[HunlAction], f32, f32) = if u < 0.40 {
                (&[HunlAction::BetTo(250), HunlAction::Call], 15.0, 50.0)
            } else if u < 0.72 {
                (&[HunlAction::BetTo(250), HunlAction::BetTo(1000), HunlAction::Call], 4.5, 16.0)
            } else if u < 0.90 {
                (
                    &[
                        HunlAction::BetTo(250),
                        HunlAction::BetTo(1000),
                        HunlAction::BetTo(2500),
                        HunlAction::Call,
                    ],
                    1.0,
                    5.5,
                )
            } else {
                (&[HunlAction::Call, HunlAction::Check], 50.0, 99.0)
            };
            let mut belief = BeliefState::uniform();
            let mut prefix = String::new();
            for &act in line {
                if let Some(ref bp) = preflop_bp {
                    belief.update_preflop_action_with_blueprint_for_role(
                        &st,
                        &prefix,
                        act,
                        Some(bp.as_ref()),
                        false,
                    );
                } else {
                    belief.update_preflop_action(&st, act);
                }
                prefix.push_str(&act.to_slumbot_incr());
                let _ = st.apply_action(act);
            }
            belief.remove_board_conflicts(&board);
            let oop_range = belief.to_range_spec(Seat::Bb, &board, 1e-4, Some(max_combos), None);
            let ip_range = belief.to_range_spec(Seat::Sb, &board, 1e-4, Some(max_combos), None);
            let spr = (lo_spr.ln() + rng.next_f32() * (hi_spr.ln() - lo_spr.ln())).exp();
            let pot = st.pot.max(200);
            let eff_stack = ((pot as f32 * spr).round() as u32).clamp(200, 100_000);
            let hero = if idx % 2 == 0 { Player::Oop } else { Player::Ip };
            let vil = hero.other();
            let can_donk = st.can_donk;

            let feat = extract_flop_sizing_features(
                &board,
                pot,
                eff_stack,
                can_donk,
                hero,
                oop_range.combos(),
                ip_range.combos(),
                Some(flop_vnet.as_ref()),
            )?;

            let cfr_cfg = RealCfrConfig {
                iterations,
                variant: RealCfrVariant::DcfrPlus {
                    alpha: 1.5,
                    gamma: 3.5,
                },
                average_strategy: RealCfrAverageStrategy::ReachWeighted,
            };

            let mut evs = [0.0f32; NUM_FLOP_BASINS];
            for basin in 0..NUM_FLOP_BASINS {
                let hero_bets = flop_hero_basin_bets(basin, spr);
                let vil_bets = flop_villain_thick_bets(spr);
                let abs = ActionAbstraction {
                    min_bet: 100,
                    flop: StreetTemplate {
                        first_bet_sizes: hero_bets.clone(),
                        donk_bet_sizes: vec![
                            BetSizeSpec::PotFraction(0.33),
                            BetSizeSpec::PotFraction(1.00),
                        ],
                    },
                    turn: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: Vec::new(),
                    },
                    river: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
                        donk_bet_sizes: Vec::new(),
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
                };
                let root_state = PublicState {
                    street: Street::Flop,
                    board: board.clone(),
                    pot,
                    oop_stack: eff_stack,
                    ip_stack: eff_stack,
                    oop_street_commit: 0,
                    ip_street_commit: 0,
                    last_raise_size: 0,
                    raises_this_street: 0,
                    checks_this_street: 0,
                    can_donk,
                    player: Player::Oop,
                };
                let tree = TreeBuilder::new(TreeTemplate {
                    action_abstraction: abs,
                    chance_expansion: ChanceExpansion::Isomorphic,
                })
                .map_err(|e| format!("TreeBuilder::new failed: {e:?}"))?
                .with_player_street_bets(Street::Flop, hero, hero_bets, false)
                .with_player_street_bets(Street::Flop, vil, vil_bets, false)
                .build_from_state(
                    root_state,
                    oop_range.clone(),
                    ip_range.clone(),
                    DepthLimit::BeforeChance(Street::Flop),
                )
                .map_err(|e| format!("flop sizing tree build failed: {e:?}"))?;

                let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
                    tree,
                    oop_range.clone(),
                    ip_range.clone(),
                    Some(leaf_eval.clone()),
                )?;
                solver.run_with_progress(cfr_cfg, |_| {})?;
                let (vo, vi) = solver.root_cfv()?;
                let or: Vec<f32> = solver.oop_combos().iter().map(|c| c.weight).collect();
                let ir: Vec<f32> = solver.ip_combos().iter().map(|c| c.weight).collect();
                let z = solver.legal_joint_weight(&or, &ir) as f64;
                let hero_ev_chips: f64 = if hero == Player::Oop {
                    or.iter().zip(&vo).map(|(&r, &v)| r as f64 * v as f64).sum()
                } else {
                    ir.iter().zip(&vi).map(|(&r, &v)| r as f64 * v as f64).sum()
                };
                evs[basin] = (hero_ev_chips / (z.max(1e-12) * pot as f64)) as f32;
            }

            let done = progress.fetch_add(1, Ordering::Relaxed) + 1;
            if done % 50 == 0 || done == num_spots {
                let el = started.elapsed().as_secs_f64();
                println!(
                    "flop-sizing-oracle spots={done}/{num_spots} rate={:.1}/s elapsed_s={:.1}",
                    done as f64 / el.max(1e-3),
                    el
                );
                let _ = std::io::stdout().flush();
            }
            Ok::<_, String>((feat, evs, spr, pot as f32))
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Print Oracle ceiling summary (mBB/hand over each fixed basin)
    let mut wins = [0usize; NUM_FLOP_BASINS];
    let mut sum_mbb_vs_b = [0.0f64; NUM_FLOP_BASINS];
    for (_, evs, _, pot_f) in &records {
        let mut best_b = 0usize;
        let mut best_v = evs[0];
        for b in 1..NUM_FLOP_BASINS {
            if evs[b] > best_v {
                best_v = evs[b];
                best_b = b;
            }
        }
        wins[best_b] += 1;
        // 1 BB = 100 chips -> pot_f / 100.0 BB -> * 1000 mBB/BB = pot_f * 10.0 mBB/pot
        let mbb_per_pot = (*pot_f as f64) * 10.0;
        for b in 0..NUM_FLOP_BASINS {
            sum_mbb_vs_b[b] += ((best_v - evs[b]) as f64) * mbb_per_pot;
        }
    }
    let n_f = records.len().max(1) as f64;
    println!(
        "Flop Sizing 3-Basin Oracle Summary (n={}): wins={:?} | Oracle gain vs fixed [B0={:+.1}, B1={:+.1}, B2={:+.1}] mBB/hand",
        records.len(),
        wins,
        sum_mbb_vs_b[0] / n_f,
        sum_mbb_vs_b[1] / n_f,
        sum_mbb_vs_b[2] / n_f,
    );

    if let Some(parent) = out_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
    }
    let mut w = BufWriter::new(
        File::create(out_path.as_ref())
            .map_err(|e| format!("create {}: {e}", out_path.as_ref().display()))?,
    );
    w.write_all(PDRFSZD_MAGIC).map_err(|e| format!("write: {e}"))?;
    w.write_all(&(FLOP_SIZING_FEAT_DIM as u32).to_le_bytes()).map_err(|e| format!("write: {e}"))?;
    w.write_all(&(NUM_FLOP_BASINS as u32).to_le_bytes()).map_err(|e| format!("write: {e}"))?;
    w.write_all(&(records.len() as u64).to_le_bytes()).map_err(|e| format!("write: {e}"))?;
    for (feat, evs, spr, pot_f) in &records {
        for &v in feat {
            w.write_all(&v.to_le_bytes()).map_err(|e| format!("write: {e}"))?;
        }
        for &v in evs {
            w.write_all(&v.to_le_bytes()).map_err(|e| format!("write: {e}"))?;
        }
        w.write_all(&spr.to_le_bytes()).map_err(|e| format!("write: {e}"))?;
        w.write_all(&pot_f.to_le_bytes()).map_err(|e| format!("write: {e}"))?;
    }
    w.flush().map_err(|e| format!("flush: {e}"))?;
    Ok(())
}
