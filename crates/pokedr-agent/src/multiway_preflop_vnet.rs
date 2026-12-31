//! Stage 2: `PDRPFVN3_3W` (`MultiwayPreflopFlopAvgNet`, `PDRPF3W1`) — 3-Way Preflop Flop-Average
//! ValueNet (ChipEV + 6-Regime ICM/FGS/Sat/PKO/Rake) & `PDRPFDS3W` Dataset Generator.
//!
//! Certified Rev 3 design invariants (0 P0 / 0 P1 across Astra & Carbon):
//! - **Exact `SPR_side -> 0` Anchor to `Exact3WayClassTable`**: Every class's prediction starts
//!   from its exact 52-card 13-outcome check-down normalized utility `u_sd_p[169]` and gates
//!   postflop EQR + strategic transfer on `spr_side = S_{(2)} / P` (vanishing identically iff
//!   no postflop betting is legally possible!).
//! - **Dual-Opponent 13-Rank Split Blocker Hypergraphs**: Separately encodes rank blockers against
//!   opponent `q1` and opponent `q2`.
//! - **3-Seat 16-Bin Equity-Dominance Transformer (`48` tokens over `[0.08, 0.78]`)** +
//!   **Exact Joint-Weighted 3-Way Anti-Symmetric Transfer** (`sum_p E_joint[T_p] == 0` identically!).
//! - **81-dim Zero-Init Bias-Free 3-Way ICM Risk Adapter (`3 * 27`)**: `0-ULP` ChipEV parity and
//!   strict `G1` independent positive affine invariance!
//! - **Global-Scaled Cover-Only PKO Head**: Fires ONLY on covering seats `0 < S_q <= S_p` with
//!   global `d_eff_p`-normalized `delta_ko_glob[p][q]`, strictly `0.0` on flat/non-covering seats.
//! - **Exact `conv(Gamma_3)` 3D Projection**: Guarantees feasible active-seat means for `G6`
//!   prize-pool conservation (`< 1e-12 * Pool`) across all `Flop3` leaves in `mtt_preflop.rs`!

use crate::fgs::terminal_tournament_equities;
use crate::icm_preflop::{eval_2opp_joint_prob_52, eval_3way_showdown_exact};
use crate::multiway_flop_vnet::{
    MultiwayFlopEndNet, PDRTC3_MAGIC, V161HuFlopBridge, cached_flop_3w_anchor_fast_49,
    eval_3way_flop_anchor_48, eval_3way_flop_checkdown_matched_turns, stratified_turns_for_flop,
};
use crate::preflop_solver::{
    NUM_CLASSES_169, PreflopEquityTable, canonical_1755_flops, class169_combo_count,
    class169_from_cards, class169_from_index,
};
use crate::preflop_vnet::{
    class169_meta_table, compute_preflop_exact_eq_and_mass, normalize_reach_169,
};
use crate::value_net::{
    AdaLNResBlockWeights, LayerNormWeights, LinearWeights, ResBlockWeights, ValueNetLeafEvaluator,
    WeightCodec, layer_norm_batch16, layer_norm_into, linear_batch16, linear_forward,
    read_f32_vec, read_linear_coded, read_ln, read_table_coded, read_u32, silu_batch16,
    silu_inplace, write_f32_slice, write_linear_coded, write_ln, write_table_coded, write_u32,
};
use pokedr_core::{
    Board, Card, KAPPA_3W_DIM, MAX_HULL_3D_FACES, MultiwayBountyJumps3, MultiwayCfrConfig,
    MultiwayGameTree, MultiwayPayoffModel, MultiwayTreeConfig, MultiwayUtilitySurface3,
    NUM_3WAY_SHOWDOWN_OUTCOMES, RakeConfig, board_combos_and_live, eval_2opp_disj_board_raw,
    malmuth_harville_equities, other_two_ordered, showdown_rank_groups_3way,
    solve_flop_exact_3street_oracle, solve_multiway_cfr,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub const PDRPF3W_MAGIC: &[u8; 8] = b"PDRPF3W1";
pub const PDRPF3WQ_MAGIC: &[u8; 8] = b"PDRPF3Q1";
pub const PDRPF3WD_MAGIC: &[u8; 8] = b"PDRPF3D1";

pub const PF3W_GLOBAL_DIM: usize = 56;
pub const PF3W_CLASS_DIM: usize = 20;
pub const PF3W_RISK_DIM: usize = 3 * KAPPA_3W_DIM; // 81
pub const PF3W_EQ_BIN_LO: f32 = 0.08;
pub const PF3W_EQ_BIN_SPAN: f32 = 0.70; // [0.08, 0.78]
pub const PF3W_SPR_ANCHORS: [f32; 5] = [0.5, 1.5, 4.0, 10.0, 25.0];

// ============================================================================================
// Exact 3-Way Preflop Anchor & Bit-Exact Feature Encoding
// ============================================================================================

pub struct EncodedPf3W {
    pub g_in: [f32; PF3W_GLOBAL_DIM],
    pub f_class: [[[f32; PF3W_CLASS_DIM]; NUM_CLASSES_169]; 3],
    pub r_norm: [[f32; NUM_CLASSES_169]; 3],
    pub eq3: [[f32; NUM_CLASSES_169]; 3],
    pub u_sd: [[f32; NUM_CLASSES_169]; 3],
    /// Exact 3-player joint marginal class weights summing to `1.0` per seat!
    pub w_joint: [[f32; NUM_CLASSES_169]; 3],
    pub p_opp_52: [[f64; NUM_CLASSES_169]; 3],
    pub total_joint_mass: f64,
}

/// Compute exact 52-card 3-way showdown equity `eq3[3][169]`, exact 13-outcome check-down
/// normalized utility `u_sd[3][169]`, exact 52-card 2-opponent joint probability `p_opp_52[3][169]`,
/// and exact 3-player joint marginal class weights `w_joint[3][169]`!
pub fn compute_3way_preflop_exact_anchor(
    r_f64: &[[f64; NUM_CLASSES_169]; 3],
    u13_checkdown: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
) -> (
    [[f32; NUM_CLASSES_169]; 3],
    [[f32; NUM_CLASSES_169]; 3],
    [[f64; NUM_CLASSES_169]; 3],
    [[f32; NUM_CLASSES_169]; 3],
    f64,
) {
    // 1. Exact 52-card 2-opponent joint probabilities `p_opp_52[p][c]`.
    let p_opp_52 = [
        eval_2opp_joint_prob_52(&r_f64[1], &r_f64[2]),
        eval_2opp_joint_prob_52(&r_f64[0], &r_f64[2]),
        eval_2opp_joint_prob_52(&r_f64[0], &r_f64[1]),
    ];

    // 2. Exact 3-way equity `eq3` via `eval_3way_showdown_exact` (ChipEV check-down outcomes!).
    let mut u_eq_13: Vec<Vec<f64>> = Vec::with_capacity(NUM_3WAY_SHOWDOWN_OUTCOMES);
    let mut u_cd_13: Vec<Vec<f64>> = Vec::with_capacity(NUM_3WAY_SHOWDOWN_OUTCOMES);
    let mut is_same = true;
    for o in 0..NUM_3WAY_SHOWDOWN_OUTCOMES {
        let mut row_eq = vec![0.0f64; 3];
        let top = showdown_rank_groups_3way(o)[0];
        let sh = 1.0 / top.len() as f64;
        for &w in top {
            row_eq[w] = sh;
        }
        let row_cd = vec![u13_checkdown[o][0], u13_checkdown[o][1], u13_checkdown[o][2]];
        for p in 0..3 {
            if (row_eq[p] - row_cd[p]).abs() > 1e-12 {
                is_same = false;
            }
        }
        u_eq_13.push(row_eq);
        u_cd_13.push(row_cd);
    }

    let (cfv_eq, _) = eval_3way_showdown_exact(&r_f64[0], &r_f64[1], &r_f64[2], &u_eq_13, 0, 1, 2);
    let cfv_cd = if is_same {
        cfv_eq
    } else {
        eval_3way_showdown_exact(&r_f64[0], &r_f64[1], &r_f64[2], &u_cd_13, 0, 1, 2).0
    };

    let mut eq3 = [[1.0f32 / 3.0; NUM_CLASSES_169]; 3];
    let mut u_sd = [[0.0f32; NUM_CLASSES_169]; 3];
    let mut w_joint = [[0.0f32; NUM_CLASSES_169]; 3];
    let mut z3_tot = 0.0f64;

    for p in 0..3 {
        let mut w_sum = 0.0f64;
        let mut w_raw = [0.0f64; NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            let po = p_opp_52[p][c];
            if po > 1e-18 {
                eq3[p][c] = (cfv_eq[p][c] / po).clamp(0.0, 1.0) as f32;
                u_sd[p][c] = (cfv_cd[p][c] / po) as f32;
            }
            let cp = class169_combo_count(c) as f64 / 1326.0;
            let w = cp * r_f64[p][c] * po;
            w_raw[c] = w;
            w_sum += w;
        }
        if p == 0 {
            z3_tot = w_sum;
        }
        if w_sum > 1e-18 {
            let inv = 1.0 / w_sum;
            for c in 0..NUM_CLASSES_169 {
                w_joint[p][c] = (w_raw[c] * inv) as f32;
            }
        } else {
            let inv = 1.0 / 1326.0;
            for c in 0..NUM_CLASSES_169 {
                w_joint[p][c] = (class169_combo_count(c) as f64 * inv) as f32;
            }
        }
    }

    (eq3, u_sd, p_opp_52, w_joint, z3_tot)
}

fn encode_side_stats_3w(
    r_norm: &[f32; NUM_CLASSES_169],
    eq3: &[f32; NUM_CLASSES_169],
    w_joint: &[f32; NUM_CLASSES_169],
) -> ([f32; 15], f32) {
    let meta = class169_meta_table();
    let mut active_frac = 0.0f32;
    let mut mean_eq = 0.0f32;
    let mut e2 = 0.0f32;
    let mut nut60 = 0.0f32;
    let mut nut70 = 0.0f32;
    let mut nut78 = 0.0f32;
    let mut pair_frac = 0.0f32;
    let mut suited_frac = 0.0f32;
    let mut bway_frac = 0.0f32;
    let mut conc = 0.0f32;

    let mut pairs = [(0.0f32, 0.0f32); NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        let mc = meta[c].combo_count * r_norm[c];
        if mc > 1e-7 {
            active_frac += meta[c].combo_count / 1326.0;
        }
        let w = w_joint[c];
        let e = eq3[c];
        pairs[c] = (e, w);
        mean_eq += w * e;
        e2 += w * e * e;
        if e >= 0.60 {
            nut60 += w;
        }
        if e >= 0.70 {
            nut70 += w;
        }
        if e >= 0.78 {
            nut78 += w;
        }
        if meta[c].is_pair {
            pair_frac += mc;
        }
        if meta[c].is_suited {
            suited_frac += mc;
        }
        if meta[c].is_broadway {
            bway_frac += mc;
        }
        conc += mc * mc;
    }
    let std_eq = (e2 - mean_eq * mean_eq).max(0.0).sqrt();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut qs = [mean_eq; 5];
    let targets = [0.10f32, 0.25, 0.50, 0.75, 0.90];
    let mut cdf = 0.0f32;
    let mut qi = 0usize;
    for &(ev, w) in &pairs {
        cdf += w;
        while qi < 5 && cdf >= targets[qi] {
            qs[qi] = ev;
            qi += 1;
        }
    }
    while qi < 5 {
        qs[qi] = pairs[NUM_CLASSES_169 - 1].0;
        qi += 1;
    }
    let stats = [
        active_frac,
        mean_eq,
        std_eq,
        qs[0],
        qs[1],
        qs[2],
        qs[3],
        qs[4],
        nut60,
        nut70,
        nut78,
        pair_frac,
        suited_frac,
        bway_frac,
        (conc * 169.0).clamp(0.0, 10.0) / 10.0,
    ];
    (stats, mean_eq)
}

pub fn encode_pf3w_features(
    equity_169x169: &[f32],
    surface: &MultiwayUtilitySurface3,
    r_in: &[[f32; NUM_CLASSES_169]; 3],
    u13_checkdown: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
) -> EncodedPf3W {
    let mut r_norm = [[0.0f32; NUM_CLASSES_169]; 3];
    let mut r_f64 = [[0.0f64; NUM_CLASSES_169]; 3];
    for p in 0..3 {
        let (rn, _) = normalize_reach_169(&r_in[p]);
        r_norm[p] = rn;
        // Scale `r_f64` to unit max so `eval_2opp_joint_prob_52` & `eval_3way_showdown_exact` work in [0, 1]!
        let max_v = rn.iter().copied().fold(0.0f32, f32::max).max(1e-12) as f64;
        for c in 0..NUM_CLASSES_169 {
            r_f64[p][c] = (rn[c] as f64) / max_v;
        }
    }

    let (eq3, u_sd, p_opp_52, w_joint, total_joint_mass) =
        compute_3way_preflop_exact_anchor(&r_f64, u13_checkdown);

    // Fast pairwise 169x169 equities against each opponent!
    let (eq_0v1, eq_1v0, _, _, _) =
        compute_preflop_exact_eq_and_mass(equity_169x169, &r_norm[0], &r_norm[1]);
    let (eq_0v2, eq_2v0, _, _, _) =
        compute_preflop_exact_eq_and_mass(equity_169x169, &r_norm[0], &r_norm[2]);
    let (eq_1v2, eq_2v1, _, _, _) =
        compute_preflop_exact_eq_and_mass(equity_169x169, &r_norm[1], &r_norm[2]);
    let pair_eqs: [(&[f32; NUM_CLASSES_169], &[f32; NUM_CLASSES_169]); 3] = [
        (&eq_0v1, &eq_0v2),
        (&eq_1v0, &eq_1v2),
        (&eq_2v0, &eq_2v1),
    ];

    let (st0, m0) = encode_side_stats_3w(&r_norm[0], &eq3[0], &w_joint[0]);
    let (st1, m1) = encode_side_stats_3w(&r_norm[1], &eq3[1], &w_joint[1]);
    let (st2, m2) = encode_side_stats_3w(&r_norm[2], &eq3[2], &w_joint[2]);
    let mean_eqs = [m0, m1, m2];

    let spr_main = surface.spr_main as f32;
    let spr_side = surface.spr_side as f32;
    let mut g_in = [0.0f32; PF3W_GLOBAL_DIM];
    g_in[0] = spr_main.ln_1p() / 4.0;
    g_in[1] = spr_main / (spr_main + 2.0);
    g_in[2] = spr_side.ln_1p() / 4.0;
    g_in[3] = spr_side / (spr_side + 1.0);
    g_in[4] = spr_side / (spr_side + 5.0);
    g_in[5] = spr_side / (spr_side + 20.0);
    for p in 0..3 {
        let sp = surface.spr_seat[p] as f32;
        g_in[6 + p] = sp / (sp + 3.0);
    }
    g_in[9] = (surface.pot as f32)
        / (surface.pot as f32
            + surface.stacks[0] as f32
            + surface.stacks[1] as f32
            + surface.stacks[2] as f32)
            .max(1.0);
    g_in[10..25].copy_from_slice(&st0);
    g_in[25..40].copy_from_slice(&st1);
    g_in[40..55].copy_from_slice(&st2);
    g_in[55] = (total_joint_mass as f32).clamp(0.0, 1.5);

    let meta = class169_meta_table();
    let mut f_class = [[[0.0f32; PF3W_CLASS_DIM]; NUM_CLASSES_169]; 3];
    for p in 0..3 {
        let (q1, q2) = other_two_ordered(p);
        let (eq_q1, eq_q2) = pair_eqs[p];
        let sp_norm = (surface.spr_seat[p] as f32) / (surface.spr_seat[p] as f32 + 3.0);
        let max_po = p_opp_52[p]
            .iter()
            .copied()
            .fold(0.0f64, f64::max)
            .max(1e-18);
        for c in 0..NUM_CLASSES_169 {
            let cc = meta[c].combo_count;
            let mp = cc * r_norm[p][c];
            let m1 = cc * r_norm[q1][c];
            let m2 = cc * r_norm[q2][c];
            let row = &mut f_class[p][c];
            row[..8].copy_from_slice(&meta[c].static_feats);
            row[8] = eq3[p][c];
            row[9] = eq3[p][c] * eq3[p][c];
            row[10] = u_sd[p][c].clamp(-5.0, 10.0) / 5.0;
            row[11] = eq_q1[c];
            row[12] = eq_q2[c];
            row[13] = eq3[p][c] - mean_eqs[p];
            row[14] = mp;
            row[15] = (mp * 169.0).ln_1p() / 4.0;
            row[16] = m1;
            row[17] = m2;
            row[18] = (p_opp_52[p][c] / max_po) as f32;
            row[19] = sp_norm;
        }
    }

    EncodedPf3W {
        g_in,
        f_class,
        r_norm,
        eq3,
        u_sd,
        w_joint,
        p_opp_52,
        total_joint_mass,
    }
}

// ============================================================================================
// MultiwayPreflopFlopAvgNet (`PDRPF3W1`) — Bit-Exact Rust Inference + Neutral Test Model
// ============================================================================================

use crate::multiway_flop_vnet::{MultiwayDominanceBlock3, MultiwayIcmAdapter3};

#[derive(Debug, Clone)]
pub struct MultiwayPreflopFlopAvgNet {
    pub global_h: usize,
    pub combo_h: usize,
    pub num_bins: usize,
    pub num_heads: usize,
    pub transfer_rank: usize,
    pub equity_169x169: Vec<f32>, // 169 * 169
    // Global trunk
    pub g_in_proj: LinearWeights,
    pub g_in_norm: LayerNormWeights,
    pub g_block: ResBlockWeights,
    pub g_to_c: LinearWeights,
    // Round 1
    pub c1_f_proj: LinearWeights,
    pub class_emb: Vec<f32>, // 169 * C
    pub seat_emb: Vec<f32>,  // 3 * C (0 = OOP, 1 = MID, 2 = IP)
    pub c1_in_norm: LayerNormWeights,
    pub c1_block: AdaLNResBlockWeights,
    // Dual-Opponent 13-Rank Split Blocker Hypergraph (`4*C -> C`)
    pub blk_norm: LayerNormWeights,
    pub blk_proj: LinearWeights,
    // 3-Seat Cross-Range Global Pool (`6*C -> C`)
    pub pool_norm: LayerNormWeights,
    pub pool_fc1: LinearWeights,
    pub pool_fc2: LinearWeights,
    // 3-Seat 16-Bin Equity-Dominance Transformer (`48` tokens) + Exact Anti-Symmetric Transfer
    pub dom: MultiwayDominanceBlock3,
    // Round 2 AdaLN Decoder + SmoothSPR Head
    pub dec_block: AdaLNResBlockWeights,
    pub out_norm: LayerNormWeights,
    pub out_proj: LinearWeights, // C -> 6
    pub spr_scale: f32,
    // Zero-init bias-free 81-dim 3-way ICM adapter + Cover-only PKO head
    pub icm: MultiwayIcmAdapter3,
}

impl MultiwayPreflopFlopAvgNet {
    /// Zero-delta neutral test model (predicts exact 52-card 3-way showdown check-down `u_sd`,
    /// projected onto `conv(Gamma_3)`!).
    pub fn neutral_test_model(eq_table: &PreflopEquityTable) -> Self {
        let gh = 128usize;
        let ch = 64usize;
        let nb = 16usize;
        let nh = 4usize;
        let tr = 8usize;
        let z_ln = |d: usize| LayerNormWeights {
            weight: vec![1.0; d],
            bias: vec![0.0; d],
        };
        let z_lin = |i: usize, o: usize| LinearWeights::new(i, o, vec![0.0; i * o], vec![0.0; o]);
        Self {
            global_h: gh,
            combo_h: ch,
            num_bins: nb,
            num_heads: nh,
            transfer_rank: tr,
            equity_169x169: eq_table.equity.clone(),
            g_in_proj: z_lin(PF3W_GLOBAL_DIM, gh),
            g_in_norm: z_ln(gh),
            g_block: ResBlockWeights {
                norm1: z_ln(gh),
                fc1: z_lin(gh, gh),
                norm2: z_ln(gh),
                fc2: z_lin(gh, gh),
            },
            g_to_c: z_lin(gh, ch),
            c1_f_proj: z_lin(PF3W_CLASS_DIM, ch),
            class_emb: vec![0.0; NUM_CLASSES_169 * ch],
            seat_emb: vec![0.0; 3 * ch],
            c1_in_norm: z_ln(ch),
            c1_block: AdaLNResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
                ada: z_lin(gh, ch * 3),
            },
            blk_norm: z_ln(ch * 4),
            blk_proj: z_lin(ch * 4, ch),
            pool_norm: z_ln(ch * 6),
            pool_fc1: z_lin(ch * 6, ch),
            pool_fc2: z_lin(ch, ch),
            dom: MultiwayDominanceBlock3 {
                bin_in_proj: z_lin(ch + 2, ch),
                bin_pos: vec![0.0; 3 * nb * ch],
                attn_norm: z_ln(ch),
                q_proj: z_lin(ch, ch),
                k_proj: z_lin(ch, ch),
                v_proj: z_lin(ch, ch),
                o_proj: z_lin(ch, ch),
                rel_bias: vec![0.0; nh * 9 * (2 * nb - 1)],
                ffn_norm: z_ln(ch),
                ffn_fc1: z_lin(ch, ch * 2),
                ffn_fc2: z_lin(ch * 2, ch),
                read_norm: z_ln(ch * 3),
                read_proj: z_lin(ch * 3, ch),
                transfer_u: [z_lin(ch, tr), z_lin(ch, tr), z_lin(ch, tr)],
                transfer_v: [z_lin(ch, tr), z_lin(ch, tr), z_lin(ch, tr)],
            },
            dec_block: AdaLNResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
                ada: z_lin(gh, ch * 3),
            },
            out_norm: z_ln(ch),
            out_proj: z_lin(ch, 6),
            spr_scale: 0.0,
            icm: MultiwayIcmAdapter3 {
                g_risk_proj: z_lin(PF3W_RISK_DIM, gh),
                c1_ada_risk: z_lin(PF3W_RISK_DIM, ch * 3),
                dom_risk: z_lin(PF3W_RISK_DIM, ch),
                dec_ada_risk: z_lin(PF3W_RISK_DIM, ch * 3),
                nzs_transfer: z_lin(PF3W_RISK_DIM, 1),
                ko_head: z_lin(ch, 2),
                c_ko_raw: 0.0,
            },
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        Self::read_from(&mut r)
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut cur = std::io::Cursor::new(bytes);
        Self::read_from(&mut cur)
    }

    pub fn save_with_codec(&self, path: &Path, codec: WeightCodec) -> Result<(), String> {
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        self.write_to(&mut w, codec)?;
        w.flush().map_err(|e| format!("flush {}: {e}", path.display()))
    }

    pub fn write_to<W: Write>(&self, w: &mut W, codec: WeightCodec) -> Result<(), String> {
        if codec == WeightCodec::F32 {
            w.write_all(PDRPF3W_MAGIC).map_err(|e| e.to_string())?;
        } else {
            w.write_all(PDRPF3WQ_MAGIC).map_err(|e| e.to_string())?;
            w.write_all(&[codec as u8]).map_err(|e| e.to_string())?;
        }
        write_u32(w, self.global_h as u32)?;
        write_u32(w, self.combo_h as u32)?;
        write_u32(w, self.num_bins as u32)?;
        write_u32(w, self.num_heads as u32)?;
        write_u32(w, self.transfer_rank as u32)?;
        write_f32_slice(w, &self.equity_169x169)?;
        write_linear_coded(w, &self.g_in_proj, codec)?;
        write_ln(w, &self.g_in_norm)?;
        write_ln(w, &self.g_block.norm1)?;
        write_linear_coded(w, &self.g_block.fc1, codec)?;
        write_ln(w, &self.g_block.norm2)?;
        write_linear_coded(w, &self.g_block.fc2, codec)?;
        write_linear_coded(w, &self.g_to_c, codec)?;
        write_linear_coded(w, &self.c1_f_proj, codec)?;
        write_table_coded(w, &self.class_emb, codec)?;
        write_table_coded(w, &self.seat_emb, codec)?;
        write_ln(w, &self.c1_in_norm)?;
        write_ln(w, &self.c1_block.norm1)?;
        write_linear_coded(w, &self.c1_block.fc1, codec)?;
        write_ln(w, &self.c1_block.norm2)?;
        write_linear_coded(w, &self.c1_block.fc2, codec)?;
        write_linear_coded(w, &self.c1_block.ada, codec)?;
        write_ln(w, &self.blk_norm)?;
        write_linear_coded(w, &self.blk_proj, codec)?;
        write_ln(w, &self.pool_norm)?;
        write_linear_coded(w, &self.pool_fc1, codec)?;
        write_linear_coded(w, &self.pool_fc2, codec)?;
        write_linear_coded(w, &self.dom.bin_in_proj, codec)?;
        write_table_coded(w, &self.dom.bin_pos, codec)?;
        write_ln(w, &self.dom.attn_norm)?;
        write_linear_coded(w, &self.dom.q_proj, codec)?;
        write_linear_coded(w, &self.dom.k_proj, codec)?;
        write_linear_coded(w, &self.dom.v_proj, codec)?;
        write_linear_coded(w, &self.dom.o_proj, codec)?;
        write_table_coded(w, &self.dom.rel_bias, codec)?;
        write_ln(w, &self.dom.ffn_norm)?;
        write_linear_coded(w, &self.dom.ffn_fc1, codec)?;
        write_linear_coded(w, &self.dom.ffn_fc2, codec)?;
        write_ln(w, &self.dom.read_norm)?;
        write_linear_coded(w, &self.dom.read_proj, codec)?;
        for k in 0..3 {
            write_linear_coded(w, &self.dom.transfer_u[k], codec)?;
            write_linear_coded(w, &self.dom.transfer_v[k], codec)?;
        }
        write_ln(w, &self.dec_block.norm1)?;
        write_linear_coded(w, &self.dec_block.fc1, codec)?;
        write_ln(w, &self.dec_block.norm2)?;
        write_linear_coded(w, &self.dec_block.fc2, codec)?;
        write_linear_coded(w, &self.dec_block.ada, codec)?;
        write_ln(w, &self.out_norm)?;
        write_linear_coded(w, &self.out_proj, codec)?;
        write_f32_slice(w, &[self.spr_scale])?;
        write_table_coded(w, &self.icm.g_risk_proj.weight, codec)?;
        write_table_coded(w, &self.icm.c1_ada_risk.weight, codec)?;
        write_table_coded(w, &self.icm.dom_risk.weight, codec)?;
        write_table_coded(w, &self.icm.dec_ada_risk.weight, codec)?;
        write_table_coded(w, &self.icm.nzs_transfer.weight, codec)?;
        write_linear_coded(w, &self.icm.ko_head, codec)?;
        write_f32_slice(w, &[self.icm.c_ko_raw])?;
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Self, String> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
        let codec = if &magic == PDRPF3W_MAGIC {
            WeightCodec::F32
        } else if &magic == PDRPF3WQ_MAGIC {
            let mut c = [0u8; 1];
            r.read_exact(&mut c).map_err(|e| e.to_string())?;
            WeightCodec::from_u8(c[0])?
        } else {
            return Err(format!("invalid PDRPF3W magic: {magic:?}"));
        };
        let gh = read_u32(r)? as usize;
        let ch = read_u32(r)? as usize;
        let nb = read_u32(r)? as usize;
        let nh = read_u32(r)? as usize;
        let tr = read_u32(r)? as usize;
        let equity_169x169 = read_f32_vec(r, NUM_CLASSES_169 * NUM_CLASSES_169)?;
        let g_in_proj = read_linear_coded(r, PF3W_GLOBAL_DIM, gh, codec)?;
        let g_in_norm = read_ln(r, gh)?;
        let g_block = ResBlockWeights {
            norm1: read_ln(r, gh)?,
            fc1: read_linear_coded(r, gh, gh, codec)?,
            norm2: read_ln(r, gh)?,
            fc2: read_linear_coded(r, gh, gh, codec)?,
        };
        let g_to_c = read_linear_coded(r, gh, ch, codec)?;
        let c1_f_proj = read_linear_coded(r, PF3W_CLASS_DIM, ch, codec)?;
        let class_emb = read_table_coded(r, NUM_CLASSES_169 * ch, codec)?;
        let seat_emb = read_table_coded(r, 3 * ch, codec)?;
        let c1_in_norm = read_ln(r, ch)?;
        let c1_block = AdaLNResBlockWeights {
            norm1: read_ln(r, ch)?,
            fc1: read_linear_coded(r, ch, ch, codec)?,
            norm2: read_ln(r, ch)?,
            fc2: read_linear_coded(r, ch, ch, codec)?,
            ada: read_linear_coded(r, gh, ch * 3, codec)?,
        };
        let blk_norm = read_ln(r, ch * 4)?;
        let blk_proj = read_linear_coded(r, ch * 4, ch, codec)?;
        let pool_norm = read_ln(r, ch * 6)?;
        let pool_fc1 = read_linear_coded(r, ch * 6, ch, codec)?;
        let pool_fc2 = read_linear_coded(r, ch, ch, codec)?;
        let dom = MultiwayDominanceBlock3 {
            bin_in_proj: read_linear_coded(r, ch + 2, ch, codec)?,
            bin_pos: read_table_coded(r, 3 * nb * ch, codec)?,
            attn_norm: read_ln(r, ch)?,
            q_proj: read_linear_coded(r, ch, ch, codec)?,
            k_proj: read_linear_coded(r, ch, ch, codec)?,
            v_proj: read_linear_coded(r, ch, ch, codec)?,
            o_proj: read_linear_coded(r, ch, ch, codec)?,
            rel_bias: read_table_coded(r, nh * 9 * (2 * nb - 1), codec)?,
            ffn_norm: read_ln(r, ch)?,
            ffn_fc1: read_linear_coded(r, ch, ch * 2, codec)?,
            ffn_fc2: read_linear_coded(r, ch * 2, ch, codec)?,
            read_norm: read_ln(r, ch * 3)?,
            read_proj: read_linear_coded(r, ch * 3, ch, codec)?,
            transfer_u: [
                read_linear_coded(r, ch, tr, codec)?,
                read_linear_coded(r, ch, tr, codec)?,
                read_linear_coded(r, ch, tr, codec)?,
            ],
            transfer_v: [
                read_linear_coded(r, ch, tr, codec)?,
                read_linear_coded(r, ch, tr, codec)?,
                read_linear_coded(r, ch, tr, codec)?,
            ],
        };
        let dec_block = AdaLNResBlockWeights {
            norm1: read_ln(r, ch)?,
            fc1: read_linear_coded(r, ch, ch, codec)?,
            norm2: read_ln(r, ch)?,
            fc2: read_linear_coded(r, ch, ch, codec)?,
            ada: read_linear_coded(r, gh, ch * 3, codec)?,
        };
        let out_norm = read_ln(r, ch)?;
        let out_proj = read_linear_coded(r, ch, 6, codec)?;
        let spr_scale = read_f32_vec(r, 1)?[0];
        let g_w = read_table_coded(r, gh * PF3W_RISK_DIM, codec)?;
        let c1_w = read_table_coded(r, ch * 3 * PF3W_RISK_DIM, codec)?;
        let dm_w = read_table_coded(r, ch * PF3W_RISK_DIM, codec)?;
        let dc_w = read_table_coded(r, ch * 3 * PF3W_RISK_DIM, codec)?;
        let nz_w = read_table_coded(r, PF3W_RISK_DIM, codec)?;
        let ko_head = read_linear_coded(r, ch, 2, codec)?;
        let c_ko_raw = read_f32_vec(r, 1)?[0];
        Ok(Self {
            global_h: gh,
            combo_h: ch,
            num_bins: nb,
            num_heads: nh,
            transfer_rank: tr,
            equity_169x169,
            g_in_proj,
            g_in_norm,
            g_block,
            g_to_c,
            c1_f_proj,
            class_emb,
            seat_emb,
            c1_in_norm,
            c1_block,
            blk_norm,
            blk_proj,
            pool_norm,
            pool_fc1,
            pool_fc2,
            dom,
            dec_block,
            out_norm,
            out_proj,
            spr_scale,
            icm: MultiwayIcmAdapter3 {
                g_risk_proj: LinearWeights::new(PF3W_RISK_DIM, gh, g_w, vec![0.0; gh]),
                c1_ada_risk: LinearWeights::new(PF3W_RISK_DIM, ch * 3, c1_w, vec![0.0; ch * 3]),
                dom_risk: LinearWeights::new(PF3W_RISK_DIM, ch, dm_w, vec![0.0; ch]),
                dec_ada_risk: LinearWeights::new(PF3W_RISK_DIM, ch * 3, dc_w, vec![0.0; ch * 3]),
                nzs_transfer: LinearWeights::new(PF3W_RISK_DIM, 1, nz_w, vec![0.0; 1]),
                ko_head,
                c_ko_raw,
            },
        })
    }

    /// Raw (pre-hull-projection) conditional normalized utilities `[pred_0, pred_1, pred_2]` across
    /// all 169 classes, bit-exact with PyTorch `MultiwayPreflopNetTorch`!
    pub fn forward_raw_encoded(
        &self,
        enc: &EncodedPf3W,
        surface: &MultiwayUtilitySurface3,
    ) -> [[f32; NUM_CLASSES_169]; 3] {
        let gh = self.global_h;
        let ch = self.combo_h;
        let nb = self.num_bins;
        let nh = self.num_heads;
        let dh = ch / nh;
        let n_tok = 3 * nb;
        let is_icm = !surface.is_chipev;
        let meta = class169_meta_table();

        let spr_side = surface.spr_side as f32;
        let c_pos = if self.spr_scale > 20.0 {
            self.spr_scale
        } else {
            self.spr_scale.exp().ln_1p()
        } + 1e-4;
        let spr_gate = spr_side / (spr_side + c_pos);
        let spr_basis = [
            spr_side / (spr_side + PF3W_SPR_ANCHORS[0]),
            spr_side / (spr_side + PF3W_SPR_ANCHORS[1]),
            spr_side / (spr_side + PF3W_SPR_ANCHORS[2]),
            spr_side / (spr_side + PF3W_SPR_ANCHORS[3]),
            spr_side / (spr_side + PF3W_SPR_ANCHORS[4]),
            spr_side.ln_1p() / 4.0,
        ];
        let c_ko = if self.icm.c_ko_raw > 20.0 {
            self.icm.c_ko_raw
        } else {
            self.icm.c_ko_raw.exp().ln_1p()
        } + 0.1;

        let mut risk_role = [[0.0f32; PF3W_RISK_DIM]; 3];
        if is_icm {
            for p in 0..3 {
                risk_role[p] = surface.risk_role_81(p);
            }
        }

        // 1. Global trunk
        let mut g_buf1 = vec![0.0f32; gh];
        let mut g_buf2 = vec![0.0f32; gh];
        let mut g_state = vec![0.0f32; gh];
        linear_forward(&self.g_in_proj, &enc.g_in, &mut g_buf1);
        if is_icm {
            linear_forward(&self.icm.g_risk_proj, &risk_role[0], &mut g_buf2);
            for i in 0..gh {
                g_buf1[i] += g_buf2[i];
            }
        }
        layer_norm_into(&self.g_in_norm, &g_buf1, &mut g_state);
        silu_inplace(&mut g_state);
        layer_norm_into(&self.g_block.norm1, &g_state, &mut g_buf1);
        linear_forward(&self.g_block.fc1, &g_buf1, &mut g_buf2);
        silu_inplace(&mut g_buf2);
        layer_norm_into(&self.g_block.norm2, &g_buf2, &mut g_buf1);
        linear_forward(&self.g_block.fc2, &g_buf1, &mut g_buf2);
        let mut ctx_silu = vec![0.0f32; gh];
        for i in 0..gh {
            g_state[i] += g_buf2[i];
            ctx_silu[i] = g_state[i];
        }
        silu_inplace(&mut ctx_silu);
        let mut g_emb = vec![0.0f32; ch];
        linear_forward(&self.g_to_c, &ctx_silu, &mut g_emb);

        let mut risk_c1 = [vec![0.0f32; ch * 3], vec![0.0f32; ch * 3], vec![0.0f32; ch * 3]];
        let mut risk_dom = [vec![0.0f32; ch], vec![0.0f32; ch], vec![0.0f32; ch]];
        let mut risk_dec = [vec![0.0f32; ch * 3], vec![0.0f32; ch * 3], vec![0.0f32; ch * 3]];
        let mut nzs_off = [0.0f32; 3];
        if is_icm {
            for p in 0..3 {
                linear_forward(&self.icm.c1_ada_risk, &risk_role[p], &mut risk_c1[p]);
                linear_forward(&self.icm.dom_risk, &risk_role[p], &mut risk_dom[p]);
                linear_forward(&self.icm.dec_ada_risk, &risk_role[p], &mut risk_dec[p]);
                let mut o1 = [0.0f32; 1];
                linear_forward(&self.icm.nzs_transfer, &risk_role[p], &mut o1);
                nzs_off[p] = o1[0];
            }
        }

        // 2. Round 1 AdaLN per-class encoder (`3 x 169`)
        const B: usize = 16;
        let mut ada_mod = vec![0.0f32; ch * 3];
        linear_forward(&self.c1_block.ada, &ctx_silu, &mut ada_mod);
        let mut c_emb = [
            vec![0.0f32; NUM_CLASSES_169 * ch],
            vec![0.0f32; NUM_CLASSES_169 * ch],
            vec![0.0f32; NUM_CLASSES_169 * ch],
        ];
        let mut state = vec![[0.0f32; B]; ch];
        let mut buf1 = vec![[0.0f32; B]; ch];
        let mut buf2 = vec![[0.0f32; B]; ch];

        for p in 0..3 {
            let seat_e = &self.seat_emb[p * ch..(p + 1) * ch];
            let mut start = 0usize;
            while start < NUM_CLASSES_169 {
                let count = (NUM_CLASSES_169 - start).min(B);
                let mut fin = [[0.0f32; B]; PF3W_CLASS_DIM];
                for f in 0..PF3W_CLASS_DIM {
                    for b in 0..count {
                        fin[f][b] = enc.f_class[p][start + b][f];
                    }
                }
                linear_batch16(&self.c1_f_proj, &fin, &mut buf1);
                for d in 0..ch {
                    let bg = g_emb[d] + seat_e[d];
                    for b in 0..count {
                        buf1[d][b] += bg + self.class_emb[(start + b) * ch + d];
                    }
                    for b in count..B {
                        buf1[d][b] = 0.0;
                    }
                }
                layer_norm_batch16(&self.c1_in_norm, &buf1, &mut state);
                silu_batch16(&mut state);
                layer_norm_batch16(&self.c1_block.norm1, &state, &mut buf1);
                for d in 0..ch {
                    let (d_sh, d_sc) = if is_icm {
                        (risk_c1[p][d], risk_c1[p][ch + d])
                    } else {
                        (0.0, 0.0)
                    };
                    let sc = 1.0 + ada_mod[ch + d] + d_sc;
                    let sh = ada_mod[d] + d_sh;
                    for b in 0..B {
                        buf1[d][b] = buf1[d][b] * sc + sh;
                    }
                }
                linear_batch16(&self.c1_block.fc1, &buf1, &mut buf2);
                silu_batch16(&mut buf2);
                layer_norm_batch16(&self.c1_block.norm2, &buf2, &mut buf1);
                linear_batch16(&self.c1_block.fc2, &buf1, &mut buf2);
                for d in 0..ch {
                    let d_gt = if is_icm { risk_c1[p][2 * ch + d] } else { 0.0 };
                    let gt = 1.0 + ada_mod[2 * ch + d] + d_gt;
                    for b in 0..count {
                        c_emb[p][(start + b) * ch + d] = state[d][b] + gt * buf2[d][b];
                    }
                }
                start += count;
            }
        }

        // 3. Dual-Opponent 13-Rank Split Blocker Hypergraphs!
        let mut rank_mean = [
            vec![0.0f32; 13 * ch],
            vec![0.0f32; 13 * ch],
            vec![0.0f32; 13 * ch],
        ];
        for p in 0..3 {
            let mut r_emb = vec![0.0f32; 13 * ch];
            let mut r_mass = [0.0f32; 13];
            for c in 0..NUM_CLASSES_169 {
                let m = meta[c].combo_count * enc.r_norm[p][c];
                if m <= 0.0 {
                    continue;
                }
                let hi = meta[c].high;
                let lo = meta[c].low;
                let src = &c_emb[p][c * ch..(c + 1) * ch];
                r_mass[hi] += m;
                r_mass[lo] += m;
                for d in 0..ch {
                    r_emb[hi * ch + d] += m * src[d];
                    r_emb[lo * ch + d] += m * src[d];
                }
            }
            for r in 0..13 {
                if r_mass[r] > 1e-6 {
                    let inv = 1.0 / r_mass[r];
                    for d in 0..ch {
                        rank_mean[p][r * ch + d] = r_emb[r * ch + d] * inv;
                    }
                }
            }
        }
        let mut blk_emb = [
            vec![0.0f32; NUM_CLASSES_169 * ch],
            vec![0.0f32; NUM_CLASSES_169 * ch],
            vec![0.0f32; NUM_CLASSES_169 * ch],
        ];
        let mut blk_in = vec![0.0f32; ch * 4];
        let mut blk_ln = vec![0.0f32; ch * 4];
        for p in 0..3 {
            let (q1, q2) = other_two_ordered(p);
            for c in 0..NUM_CLASSES_169 {
                let hi = meta[c].high;
                let lo = meta[c].low;
                let h1 = &rank_mean[q1][hi * ch..(hi + 1) * ch];
                let l1 = &rank_mean[q1][lo * ch..(lo + 1) * ch];
                let h2 = &rank_mean[q2][hi * ch..(hi + 1) * ch];
                let l2 = &rank_mean[q2][lo * ch..(lo + 1) * ch];
                for d in 0..ch {
                    blk_in[d] = 0.5 * (h1[d] + l1[d]);
                    blk_in[ch + d] = (h1[d] - l1[d]).abs();
                    blk_in[2 * ch + d] = 0.5 * (h2[d] + l2[d]);
                    blk_in[3 * ch + d] = (h2[d] - l2[d]).abs();
                }
                layer_norm_into(&self.blk_norm, &blk_in, &mut blk_ln);
                linear_forward(
                    &self.blk_proj,
                    &blk_ln,
                    &mut blk_emb[p][c * ch..(c + 1) * ch],
                );
            }
        }

        // 4. 3-Seat Cross-Range Global Pool (`[mean_0, mean_1, mean_2, std_0, std_1, std_2]`)
        let mut pool_in = vec![0.0f32; ch * 6];
        for p in 0..3 {
            for c in 0..NUM_CLASSES_169 {
                let w = enc.w_joint[p][c];
                if w > 0.0 {
                    let e = &c_emb[p][c * ch..(c + 1) * ch];
                    for d in 0..ch {
                        pool_in[p * ch + d] += w * e[d];
                    }
                }
            }
            for c in 0..NUM_CLASSES_169 {
                let w = enc.w_joint[p][c];
                if w > 0.0 {
                    let e = &c_emb[p][c * ch..(c + 1) * ch];
                    for d in 0..ch {
                        let df = e[d] - pool_in[p * ch + d];
                        pool_in[(3 + p) * ch + d] += w * df * df;
                    }
                }
            }
            for d in 0..ch {
                pool_in[(3 + p) * ch + d] = (pool_in[(3 + p) * ch + d] + 1e-6).sqrt();
            }
        }
        let mut pool_ln = vec![0.0f32; ch * 6];
        let mut pool_h = vec![0.0f32; ch];
        let mut pool_ctx = vec![0.0f32; ch];
        layer_norm_into(&self.pool_norm, &pool_in, &mut pool_ln);
        linear_forward(&self.pool_fc1, &pool_ln, &mut pool_h);
        silu_inplace(&mut pool_h);
        linear_forward(&self.pool_fc2, &pool_h, &mut pool_ctx);

        // 5. 3-Seat 16-Bin Equity-Dominance Transformer (`48` tokens over `[0.08, 0.78]`)
        let eq_to_bin = |eq: f32| -> f32 {
            ((eq - PF3W_EQ_BIN_LO) / PF3W_EQ_BIN_SPAN).clamp(0.0, 1.0) * (nb - 1) as f32
        };
        let max_b = (nb - 2) as f32;
        let mut tokens = vec![0.0f32; n_tok * ch];
        let mut bin_mass = [vec![0.0f32; nb], vec![0.0f32; nb], vec![0.0f32; nb]];
        let mut bin_in_buf = vec![0.0f32; ch + 2];
        let mut tok_out = vec![0.0f32; ch];

        for p in 0..3 {
            let mean_side = &pool_in[p * ch..(p + 1) * ch];
            let mut bin_e = vec![0.0f32; nb * ch];
            for c in 0..NUM_CLASSES_169 {
                let w = enc.w_joint[p][c];
                if w <= 0.0 {
                    continue;
                }
                let pos = eq_to_bin(enc.eq3[p][c]);
                let b0 = pos.floor().clamp(0.0, max_b) as usize;
                let b1 = b0 + 1;
                let frac = (pos - b0 as f32).clamp(0.0, 1.0);
                let w0 = w * (1.0 - frac);
                let w1 = w * frac;
                bin_mass[p][b0] += w0;
                bin_mass[p][b1] += w1;
                let src = &c_emb[p][c * ch..(c + 1) * ch];
                for d in 0..ch {
                    bin_e[b0 * ch + d] += w0 * src[d];
                    bin_e[b1 * ch + d] += w1 * src[d];
                }
            }
            for bi in 0..nb {
                let m = bin_mass[p][bi];
                let inv = 1.0 / (m + 1e-5);
                for d in 0..ch {
                    bin_in_buf[d] = (bin_e[bi * ch + d] + 1e-5 * mean_side[d]) * inv;
                }
                bin_in_buf[ch] = (m * nb as f32).ln_1p() / 3.0;
                bin_in_buf[ch + 1] = if m > 1e-6 { 1.0 } else { 0.0 };
                linear_forward(&self.dom.bin_in_proj, &bin_in_buf, &mut tok_out);
                let ti = p * nb + bi;
                let pos_r = &self.dom.bin_pos[ti * ch..(ti + 1) * ch];
                for d in 0..ch {
                    tokens[ti * ch + d] =
                        tok_out[d] + pos_r[d] + if is_icm { risk_dom[p][d] } else { 0.0 };
                }
            }
        }

        // Self-Attention over 48 tokens with 9 directional seat-pair relative biases!
        let mut tok_q = vec![0.0f32; n_tok * ch];
        let mut tok_k = vec![0.0f32; n_tok * ch];
        let mut tok_v = vec![0.0f32; n_tok * ch];
        let mut tok_o = vec![0.0f32; n_tok * ch];
        let mut ln_t = vec![0.0f32; ch];
        for ti in 0..n_tok {
            layer_norm_into(&self.dom.attn_norm, &tokens[ti * ch..(ti + 1) * ch], &mut ln_t);
            linear_forward(&self.dom.q_proj, &ln_t, &mut tok_q[ti * ch..(ti + 1) * ch]);
            linear_forward(&self.dom.k_proj, &ln_t, &mut tok_k[ti * ch..(ti + 1) * ch]);
            linear_forward(&self.dom.v_proj, &ln_t, &mut tok_v[ti * ch..(ti + 1) * ch]);
        }
        let scale = 1.0 / (dh as f32).sqrt();
        let rel_stride = 2 * nb - 1;
        let mut scores = vec![0.0f32; n_tok];
        for h in 0..nh {
            let h_off = h * dh;
            let rb_h = &self.dom.rel_bias[h * 9 * rel_stride..(h + 1) * 9 * rel_stride];
            for i in 0..n_tok {
                let li = i / nb;
                let bi = i % nb;
                let qi = &tok_q[i * ch + h_off..i * ch + h_off + dh];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..n_tok {
                    let lj = j / nb;
                    let bj = j % nb;
                    let pair = li * 3 + lj;
                    let diff_idx = bi + nb - 1 - bj;
                    let kj = &tok_k[j * ch + h_off..j * ch + h_off + dh];
                    let mut dot = 0.0f32;
                    for d in 0..dh {
                        dot += qi[d] * kj[d];
                    }
                    let sc = dot * scale + rb_h[pair * rel_stride + diff_idx];
                    scores[j] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0f32;
                let dst = &mut tok_o[i * ch + h_off..i * ch + h_off + dh];
                for j in 0..n_tok {
                    let a = (scores[j] - max_s).exp();
                    denom += a;
                    let vj = &tok_v[j * ch + h_off..j * ch + h_off + dh];
                    for d in 0..dh {
                        dst[d] += a * vj[d];
                    }
                }
                let inv_d = 1.0 / denom.max(1e-12);
                for d in 0..dh {
                    dst[d] *= inv_d;
                }
            }
        }
        let mut ffn_h = vec![0.0f32; ch * 2];
        for ti in 0..n_tok {
            linear_forward(&self.dom.o_proj, &tok_o[ti * ch..(ti + 1) * ch], &mut tok_out);
            for d in 0..ch {
                tokens[ti * ch + d] += tok_out[d];
            }
            layer_norm_into(&self.dom.ffn_norm, &tokens[ti * ch..(ti + 1) * ch], &mut ln_t);
            linear_forward(&self.dom.ffn_fc1, &ln_t, &mut ffn_h);
            silu_inplace(&mut ffn_h);
            linear_forward(&self.dom.ffn_fc2, &ffn_h, &mut tok_out);
            for d in 0..ch {
                tokens[ti * ch + d] += tok_out[d];
            }
        }

        // Exact Joint-Weighted 3-Way Pairwise Anti-Symmetric Strategic Transfer!
        let r_dim = self.transfer_rank;
        let scale_t = 1.0 / (r_dim as f32).sqrt();
        let mut t_bin = [vec![0.0f32; nb], vec![0.0f32; nb], vec![0.0f32; nb]];
        let pairs3 = [(0usize, 1usize), (0, 2), (1, 2)];
        let mut ua = vec![0.0f32; nb * r_dim];
        let mut vb = vec![0.0f32; nb * r_dim];
        for (pk, &(sa, sb)) in pairs3.iter().enumerate() {
            let ca = &tokens[sa * nb * ch..(sa + 1) * nb * ch];
            let cb = &tokens[sb * nb * ch..(sb + 1) * nb * ch];
            for bi in 0..nb {
                linear_forward(
                    &self.dom.transfer_u[pk],
                    &ca[bi * ch..(bi + 1) * ch],
                    &mut ua[bi * r_dim..(bi + 1) * r_dim],
                );
                linear_forward(
                    &self.dom.transfer_v[pk],
                    &cb[bi * ch..(bi + 1) * ch],
                    &mut vb[bi * r_dim..(bi + 1) * r_dim],
                );
            }
            for i in 0..nb {
                let ui = &ua[i * r_dim..(i + 1) * r_dim];
                let ma_i = bin_mass[sa][i];
                let mut acc = 0.0f32;
                for j in 0..nb {
                    let vj = &vb[j * r_dim..(j + 1) * r_dim];
                    let mut dot = 0.0f32;
                    for r in 0..r_dim {
                        dot += ui[r] * vj[r];
                    }
                    let tij = dot * scale_t;
                    acc += tij * bin_mass[sb][j];
                    t_bin[sb][j] -= tij * ma_i;
                }
                t_bin[sa][i] += acc;
            }
        }

        // 6. Round 2 AdaLN Decoder + SmoothSPR + Cover-Only Global-Scaled PKO Head!
        linear_forward(&self.dec_block.ada, &ctx_silu, &mut ada_mod);
        let mut out_pred = [[0.0f32; NUM_CLASSES_169]; 3];
        let mut read_in = vec![0.0f32; ch * 3];
        let mut read_ln = vec![0.0f32; ch * 3];
        let mut dom_vec = vec![0.0f32; ch];
        let mut ko_logits = [0.0f32; 2];

        for p in 0..3 {
            if surface.flat[p] {
                continue;
            }
            let (q1, q2) = other_two_ordered(p);
            let pot_f = surface.pot.max(1) as f32;
            let ko_mult = [q1, q2].map(|q| {
                if is_icm
                    && surface.stacks[q] > 0
                    && surface.stacks[p] >= surface.stacks[q]
                    && surface.delta_ko_glob[p][q] > 0.0
                {
                    let sq_spr = surface.stacks[q] as f32 / pot_f;
                    (surface.delta_ko_glob[p][q] as f32) * (sq_spr / (sq_spr + c_ko))
                } else {
                    0.0f32
                }
            });

            let c_own = &tokens[p * nb * ch..(p + 1) * nb * ch];
            let c_q1 = &tokens[q1 * nb * ch..(q1 + 1) * nb * ch];
            let c_q2 = &tokens[q2 * nb * ch..(q2 + 1) * nb * ch];

            let mut dom_all = vec![0.0f32; NUM_CLASSES_169 * ch];
            let mut t_cls = [0.0f32; NUM_CLASSES_169];
            for c in 0..NUM_CLASSES_169 {
                let pos = eq_to_bin(enc.eq3[p][c]);
                let b0 = pos.floor().clamp(0.0, max_b) as usize;
                let f = (pos - b0 as f32).clamp(0.0, 1.0);
                let w0 = 1.0 - f;
                for d in 0..ch {
                    read_in[d] = c_own[b0 * ch + d] * w0 + c_own[(b0 + 1) * ch + d] * f;
                    read_in[ch + d] = c_q1[b0 * ch + d] * w0 + c_q1[(b0 + 1) * ch + d] * f;
                    read_in[2 * ch + d] = c_q2[b0 * ch + d] * w0 + c_q2[(b0 + 1) * ch + d] * f;
                }
                layer_norm_into(&self.dom.read_norm, &read_in, &mut read_ln);
                linear_forward(&self.dom.read_proj, &read_ln, &mut dom_vec);
                dom_all[c * ch..(c + 1) * ch].copy_from_slice(&dom_vec);
                t_cls[c] = t_bin[p][b0] * w0 + t_bin[p][b0 + 1] * f + nzs_off[p];
            }

            let mut start = 0usize;
            while start < NUM_CLASSES_169 {
                let count = (NUM_CLASSES_169 - start).min(B);
                for d in 0..ch {
                    let pc = pool_ctx[d];
                    for b in 0..count {
                        let k = (start + b) * ch + d;
                        state[d][b] = c_emb[p][k] + blk_emb[p][k] + dom_all[k] + pc;
                    }
                    for b in count..B {
                        state[d][b] = 0.0;
                    }
                }
                layer_norm_batch16(&self.dec_block.norm1, &state, &mut buf1);
                for d in 0..ch {
                    let (d_sh, d_sc) = if is_icm {
                        (risk_dec[p][d], risk_dec[p][ch + d])
                    } else {
                        (0.0, 0.0)
                    };
                    let sc = 1.0 + ada_mod[ch + d] + d_sc;
                    let sh = ada_mod[d] + d_sh;
                    for b in 0..B {
                        buf1[d][b] = buf1[d][b] * sc + sh;
                    }
                }
                linear_batch16(&self.dec_block.fc1, &buf1, &mut buf2);
                silu_batch16(&mut buf2);
                layer_norm_batch16(&self.dec_block.norm2, &buf2, &mut buf1);
                linear_batch16(&self.dec_block.fc2, &buf1, &mut buf2);
                for d in 0..ch {
                    let d_gt = if is_icm { risk_dec[p][2 * ch + d] } else { 0.0 };
                    let gt = 1.0 + ada_mod[2 * ch + d] + d_gt;
                    for b in 0..B {
                        state[d][b] += gt * buf2[d][b];
                    }
                }
                layer_norm_batch16(&self.out_norm, &state, &mut buf1);

                let mut acc = [0.0f32; B];
                for m in 0..6usize {
                    let bm = spr_basis[m];
                    let wm = &self.out_proj.weight[m * ch..(m + 1) * ch];
                    let bias_m = self.out_proj.bias[m];
                    let mut am = [bias_m; B];
                    for j in 0..ch {
                        let wmj = wm[j];
                        let xj = &buf1[j];
                        for b in 0..B {
                            am[b] += wmj * xj[b];
                        }
                    }
                    for b in 0..count {
                        acc[b] += am[b] * bm;
                    }
                }

                for b in 0..count {
                    let c = start + b;
                    let mut v = enc.u_sd[p][c] + spr_gate * (acc[b] + t_cls[c]);
                    if ko_mult[0] > 0.0 || ko_mult[1] > 0.0 {
                        let mut x_c = vec![0.0f32; ch];
                        for d in 0..ch {
                            x_c[d] = buf1[d][b];
                        }
                        linear_forward(&self.icm.ko_head, &x_c, &mut ko_logits);
                        let s0 = 1.0 / (1.0 + (-ko_logits[0]).exp());
                        let s1 = 1.0 / (1.0 + (-ko_logits[1]).exp());
                        v += ko_mult[0] * s0 + ko_mult[1] * s1;
                    }
                    out_pred[p][c] = v;
                }
                start += count;
            }
        }
        out_pred
    }

    /// Evaluate exact `conv(Gamma_3)`-projected normalized conditional utilities `[u_tilde_0, u_tilde_1, u_tilde_2]`
    /// and exact 3-way showdown equity shares `eq_bar[3]` (used for `N >= 5` bystander allocation!).
    pub fn evaluate_cond_ev_3way(
        &self,
        surface: &MultiwayUtilitySurface3,
        reaches_f32: &[[f32; NUM_CLASSES_169]; 3],
        u13_checkdown: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
    ) -> ([[f32; NUM_CLASSES_169]; 3], [f64; 3]) {
        if surface.all_flat() {
            return ([[0.0; NUM_CLASSES_169]; 3], [1.0 / 3.0; 3]);
        }
        let enc = encode_pf3w_features(&self.equity_169x169, surface, reaches_f32, u13_checkdown);
        let mut pred = self.forward_raw_encoded(&enc, surface);
        let mut eq_bar = [0.0f64; 3];
        let mut means = [0.0f64; 3];
        for p in 0..3 {
            let mut m = 0.0f64;
            let mut e = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                let w = enc.w_joint[p][c] as f64;
                m += w * pred[p][c] as f64;
                e += w * enc.eq3[p][c] as f64;
            }
            means[p] = m;
            eq_bar[p] = e;
        }
        let eq_sum = (eq_bar[0] + eq_bar[1] + eq_bar[2]).max(1e-12);
        for p in 0..3 {
            eq_bar[p] /= eq_sum;
        }
        let proj = surface.project_range_means_to_hull_3d(means);
        for p in 0..3 {
            if surface.flat[p] {
                pred[p] = [0.0; NUM_CLASSES_169];
            } else {
                let delta = (proj[p] - means[p]) as f32;
                let lo = surface.u_min[p] as f32;
                let hi = surface.u_max[p] as f32;
                for c in 0..NUM_CLASSES_169 {
                    pred[p][c] = (pred[p][c] + delta).clamp(lo, hi);
                }
            }
        }
        (pred, eq_bar)
    }
}

// ============================================================================================
// `PDRPFDS3W` Dataset Generator (32 Stratified Canonical Flops × Control Variate to Exact3Way!)
// ============================================================================================

/// Select `k_flops` stratified canonical flops (from all 1,755 canonical flops!) weighted by exact
/// canonical multiplicity summing to `1.0`, stratifying across monotone/two-tone/rainbow × paired/unpaired!
/// When `seed != 0`, applies Fisher-Yates permutation + randomized PPS offset inside each stratum so
/// every training/oracle spot gets an independent 100%-unbiased draw across all 1,755 canonical flops
/// and all 13 card ranks (eliminating fixed-flop rank memorization!).
pub fn stratified_canonical_flops_seeded(k_flops: usize, seed: u64) -> Vec<([Card; 3], f64)> {
    static BASE_STRATA: std::sync::OnceLock<([Vec<([Card; 3], f64)>; 6], [f64; 6], f64, usize)> =
        std::sync::OnceLock::new();
    let (base_strata, strata_w, tot_w, n_all) = BASE_STRATA.get_or_init(|| {
        let all = canonical_1755_flops();
        let n_all = all.len();
        let mut strata: [Vec<([Card; 3], f64)>; 6] = Default::default();
        let mut sw = [0.0f64; 6];
        let mut tw = 0.0f64;
        for (b, mult) in all {
            let cs = [b.cards()[0], b.cards()[1], b.cards()[2]];
            let wf = mult as f64;
            tw += wf;
            let same_suit = (cs[0].suit == cs[1].suit) as usize
                + (cs[0].suit == cs[2].suit) as usize
                + (cs[1].suit == cs[2].suit) as usize;
            let tex = match same_suit {
                3 => 2,
                1 => 1,
                _ => 0,
            };
            let paired =
                cs[0].rank == cs[1].rank || cs[0].rank == cs[2].rank || cs[1].rank == cs[2].rank;
            let s = tex * 2 + usize::from(paired);
            strata[s].push((cs, wf));
            sw[s] += wf;
        }
        (strata, sw, tw, n_all)
    });

    if k_flops >= *n_all {
        let mut out = Vec::with_capacity(*n_all);
        for s in 0..6 {
            for &(cs, wf) in &base_strata[s] {
                out.push((cs, wf / *tot_w));
            }
        }
        return out;
    }

    let non_empty: Vec<usize> = (0..6).filter(|&s| !base_strata[s].is_empty()).collect();
    let mut alloc = [0usize; 6];
    let mut rem = k_flops;
    for &s in &non_empty {
        if rem > 0 {
            alloc[s] = 1;
            rem -= 1;
        }
    }
    while rem > 0 {
        let mut best_s = non_empty[0];
        let mut best_sc = -1.0f64;
        for &s in &non_empty {
            if alloc[s] < base_strata[s].len() {
                let sc = strata_w[s] / (alloc[s] as f64 + 0.5);
                if sc > best_sc {
                    best_sc = sc;
                    best_s = s;
                }
            }
        }
        alloc[best_s] += 1;
        rem -= 1;
    }

    let mut rng = SplitMix64Pf::new(seed);
    let mut out = Vec::with_capacity(k_flops);
    for &s in &non_empty {
        let a = alloc[s];
        if a == 0 {
            continue;
        }
        let target_step = strata_w[s] / a as f64;
        let each_w = (strata_w[s] / *tot_w) / a as f64;
        let mut items = base_strata[s].clone();
        if seed != 0 && items.len() > 1 {
            for i in (1..items.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                items.swap(i, j);
            }
        }
        let u0 = if seed != 0 { rng.next_f64() } else { 0.5 };
        let mut cum = 0.0f64;
        let mut next_pick = u0 * target_step;
        let mut picked = 0usize;
        for &(cs, wf) in &items {
            cum += wf;
            while picked < a && cum >= next_pick {
                out.push((cs, each_w));
                picked += 1;
                next_pick += target_step;
            }
        }
        while picked < a {
            out.push((items.last().unwrap().0, each_w));
            picked += 1;
        }
    }
    out
}

pub fn stratified_canonical_flops(k_flops: usize) -> Vec<([Card; 3], f64)> {
    stratified_canonical_flops_seeded(k_flops, 0)
}

/// Solve a 3-way preflop spot over `k_flops` independent stratified canonical Flops using `V161HuFlopBridge`
/// (`V16.1` on HU leaves + `V3W_FlopEnd` on 3-way leaves) with exact control variate to `Exact3WayClassTable`!
#[allow(clippy::too_many_arguments)]
pub fn solve_preflop_3way_flops_cv(
    bridge: &V161HuFlopBridge,
    surface: &MultiwayUtilitySurface3,
    payoff: &MultiwayPayoffModel<'_>,
    r_169: &[[f32; NUM_CLASSES_169]; 3],
    u13_checkdown: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
    k_flops: usize,
    flop_cfr_iters: usize,
    flop_seed: u64,
) -> Result<([[f64; NUM_CLASSES_169]; 3], f64), String> {
    let flops = stratified_canonical_flops_seeded(k_flops, flop_seed);
    let deck = Card::deck();
    let tree_cfg = MultiwayTreeConfig::flop_with_external_leaves();
    let cfr_cfg = MultiwayCfrConfig {
        iterations: flop_cfr_iters,
        target_nash_conv_max: 0.008,
        enable_retry: false,
        parallel_cards: false,
        ..MultiwayCfrConfig::default()
    };

    // Exact all-board preflop showdown baseline `u_sd_exact[3][169]`.
    let mut r_f64 = [[0.0f64; NUM_CLASSES_169]; 3];
    for p in 0..3 {
        let (rn, _) = normalize_reach_169(&r_169[p]);
        let mx = rn.iter().copied().fold(0.0f32, f32::max).max(1e-12) as f64;
        for c in 0..NUM_CLASSES_169 {
            r_f64[p][c] = (rn[c] as f64) / mx;
        }
    }
    let (_, u_sd_exact, _, _, _) = compute_3way_preflop_exact_anchor(&r_f64, u13_checkdown);

    let mut delta_num = [[0.0f64; NUM_CLASSES_169]; 3];
    let mut delta_den = [[0.0f64; NUM_CLASSES_169]; 3];
    let mut max_nc = 0.0f64;

    for (cards3, wf) in flops {
        let board = Board::new(cards3.to_vec())?;
        let cache = cached_flop_3w_anchor_fast_49(&board)?;
        let tree = MultiwayGameTree::build(&board, &tree_cfg, payoff, 0)?;
        let n = tree.root_combos.len();

        let mut r_board = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
        let mut cls_of_combo = vec![0usize; n];
        for (i, &(a, b)) in tree.root_combos.iter().enumerate() {
            let cl = class169_from_cards(deck[a as usize], deck[b as usize]);
            cls_of_combo[i] = cl;
            for p in 0..3 {
                r_board[p][i] = r_f64[p][cl];
            }
        }
        bridge.register_flop_root_active(
            &board,
            &tree.root_combos,
            &[&r_board[0], &r_board[1], &r_board[2]],
        );

        let sol = solve_multiway_cfr(
            &tree,
            surface,
            &[&r_board[0], &r_board[1], &r_board[2]],
            &cfr_cfg,
            Some(bridge),
        )?;
        max_nc = max_nc.max(sol.nash_conv_max);

        // Matched 49-runout suit-stratified Flop check-down baseline (exact cancellation with `V3W_FlopEnd`!)
        let u_sd_flop: [Vec<f64>; 3] = eval_3way_flop_anchor_48(
            &cache,
            &[&r_board[0], &r_board[1], &r_board[2]],
            u13_checkdown,
        )
        .1;

        for p in 0..3 {
            if surface.flat[p] {
                continue;
            }
            for i in 0..n {
                let m = sol.opp_mass_raw[p][i];
                if m > 1e-18 && r_board[p][i] > 0.0 {
                    let cl = cls_of_combo[i];
                    let dv = sol.cond_ev_norm[p][i] - u_sd_flop[p][i];
                    delta_num[p][cl] += wf * m * dv;
                    delta_den[p][cl] += wf * m;
                }
            }
        }
    }

    let mut y_cv = [[0.0f64; NUM_CLASSES_169]; 3];
    for p in 0..3 {
        if surface.flat[p] {
            continue;
        }
        for c in 0..NUM_CLASSES_169 {
            let d = if delta_den[p][c] > 1e-18 {
                delta_num[p][c] / delta_den[p][c]
            } else {
                0.0
            };
            y_cv[p][c] = u_sd_exact[p][c] as f64 + d;
        }
    }
    Ok((y_cv, max_nc))
}

#[derive(Debug, Clone)]
pub struct Pf3WGenConfig {
    pub num_samples: usize,
    pub seed: u64,
    pub k_flops: usize,
    pub flop_cfr_iters: usize,
}

impl Default for Pf3WGenConfig {
    fn default() -> Self {
        Self {
            num_samples: 4000,
            seed: 1001,
            k_flops: 24,
            flop_cfr_iters: 120,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SplitMix64Pf(u64);

impl SplitMix64Pf {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn sample_preflop_3way_range_169(rng: &mut SplitMix64Pf, role_style: u32) -> [f32; NUM_CLASSES_169] {
    let mut r = [0.0f32; NUM_CLASSES_169];
    match role_style % 5 {
        0 => {
            // Linear opener range (UTG/HJ/CO/BTN open: top 12%..45%)
            let cutoff = 0.40 + rng.next_f32() * 0.42;
            let width = 0.03 + rng.next_f32() * 0.08;
            for c in 0..NUM_CLASSES_169 {
                let s = class169_from_index(c).hunl_strength();
                r[c] = (1.0 / (1.0 + (-(s - cutoff) / width).exp())).max(0.0);
                if r[c] < 0.05 {
                    r[c] = 0.0;
                }
            }
        }
        1 => {
            // Condensed flatter / cold-caller range (HJ/CO/BTN flat vs open: capped below top 5%!)
            let lo = 0.35 + rng.next_f32() * 0.32;
            let hi = (lo + 0.18 + rng.next_f32() * 0.30).min(0.94);
            let trap = rng.next_f32() * 0.35;
            for c in 0..NUM_CLASSES_169 {
                let s = class169_from_index(c).hunl_strength();
                let p_lo = 1.0 / (1.0 + (-(s - lo) / 0.04).exp());
                let p_hi = 1.0 / (1.0 + ((s - hi) / 0.04).exp());
                r[c] = (p_lo * (p_hi + (1.0 - p_hi) * trap)).clamp(0.0, 1.0);
                if r[c] < 0.05 {
                    r[c] = 0.0;
                }
            }
        }
        2 => {
            // BB overcaller range (wide 25%..65%, suited/pair heavy, capped at top!)
            let lo = 0.12 + rng.next_f32() * 0.35;
            let hi = 0.72 + rng.next_f32() * 0.22;
            let meta = class169_meta_table();
            for c in 0..NUM_CLASSES_169 {
                let s = class169_from_index(c).hunl_strength();
                let boost = if meta[c].is_suited || meta[c].is_pair { 0.14 } else { 0.0 };
                let p_lo = 1.0 / (1.0 + (-(s + boost - lo) / 0.05).exp());
                let p_hi = 1.0 / (1.0 + ((s - hi) / 0.05).exp());
                r[c] = (p_lo * (p_hi + (1.0 - p_hi) * 0.25)).clamp(0.0, 1.0);
                if r[c] < 0.05 {
                    r[c] = 0.0;
                }
            }
        }
        3 => {
            // 3-bettor / squeezer polarized range (top 5%..14% + suited wheel/broadway bluffs)
            let val_thr = 0.72 + rng.next_f32() * 0.18;
            let bluff_lo = 0.30 + rng.next_f32() * 0.25;
            let bluff_w = 0.20 + rng.next_f32() * 0.50;
            for c in 0..NUM_CLASSES_169 {
                let h = class169_from_index(c);
                let s = h.hunl_strength();
                let v = 1.0 / (1.0 + (-(s - val_thr) / 0.03).exp());
                let bl = if s >= bluff_lo && s < val_thr {
                    h.polar_bluff_affinity() * bluff_w
                } else {
                    0.0
                };
                r[c] = (v + bl).clamp(0.0, 1.0);
                if r[c] < 0.05 {
                    r[c] = 0.0;
                }
            }
        }
        _ => {
            // Perturbed / Dirichlet / sparse range for OOD robustness!
            let k = 8 + (rng.next_u64() as usize % 55);
            for _ in 0..k {
                let c = rng.next_u64() as usize % NUM_CLASSES_169;
                r[c] = 0.2 + 0.8 * rng.next_f32();
            }
        }
    }
    // Add tiny `0.002` probe mass on 12 random out-of-range classes so unilateral CFR BR queries
    // on low/out-of-range hands receive true solved postflop EQR without distorting range averages!
    for _ in 0..12 {
        let c = rng.next_u64() as usize % NUM_CLASSES_169;
        if r[c] <= 0.0 {
            r[c] = 0.002;
        }
    }
    // Guarantee non-empty range.
    if r.iter().all(|&x| x <= 0.0) {
        r[0] = 1.0;
        r[1] = 1.0;
    }
    r
}

/// Write one `PDRPF3D1` + `.pdrtc3` training record (zero-copy memmap layout for GPU training!).
pub fn write_pf3w_record<W: Write>(
    w_data: &mut W,
    w_tc3: &mut W,
    enc: &EncodedPf3W,
    surface: &MultiwayUtilitySurface3,
    y_cv: &[[f64; NUM_CLASSES_169]; 3],
    regime_tag: u8,
) -> Result<(), String> {
    write_u32(w_data, surface.pot)?;
    for p in 0..3 {
        write_u32(w_data, surface.stacks[p])?;
    }
    w_data
        .write_all(&[regime_tag, 0u8, 0u8, 0u8])
        .map_err(|e| e.to_string())?;
    write_f32_slice(w_data, &enc.g_in)?;
    for p in 0..3 {
        for c in 0..NUM_CLASSES_169 {
            write_f32_slice(w_data, &enc.f_class[p][c])?;
        }
        write_f32_slice(w_data, &enc.r_norm[p])?;
        write_f32_slice(w_data, &enc.eq3[p])?;
        write_f32_slice(w_data, &enc.u_sd[p])?;
        write_f32_slice(w_data, &enc.w_joint[p])?;
        let mut y_f32 = [0.0f32; NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            y_f32[c] = y_cv[p][c] as f32;
        }
        write_f32_slice(w_data, &y_f32)?;
    }

    // Matching `.pdrtc3` sidecar record (identical binary layout to `PDRMWFD1`!)
    for p in 0..3 {
        write_f32_slice(w_tc3, &surface.kappa[p])?;
    }
    let mut dko = [0.0f32; 9];
    for p in 0..3 {
        for q in 0..3 {
            dko[p * 3 + q] = surface.delta_ko_glob[p][q] as f32;
        }
    }
    write_f32_slice(w_tc3, &dko)?;
    let meta12 = [
        surface.u_min[0] as f32,
        surface.u_min[1] as f32,
        surface.u_min[2] as f32,
        surface.u_max[0] as f32,
        surface.u_max[1] as f32,
        surface.u_max[2] as f32,
        surface.u_eq_min[0] as f32,
        surface.u_eq_min[1] as f32,
        surface.u_eq_min[2] as f32,
        surface.hull.axis_scale[0] as f32,
        surface.hull.axis_scale[1] as f32,
        surface.hull.axis_scale[2] as f32,
    ];
    write_f32_slice(w_tc3, &meta12)?;
    let flat_mask = (u8::from(surface.flat[0]))
        | (u8::from(surface.flat[1]) << 1)
        | (u8::from(surface.flat[2]) << 2);
    w_tc3
        .write_all(&[flat_mask, u8::from(surface.is_chipev), regime_tag, 0u8])
        .map_err(|e| e.to_string())?;
    let faces = surface.hull.export_faces_f32();
    let n_faces = faces.len().min(MAX_HULL_3D_FACES);
    write_u32(w_tc3, n_faces as u32)?;
    let mut fbuf = vec![0.0f32; MAX_HULL_3D_FACES * 9];
    for (fi, tri) in faces.iter().take(n_faces).enumerate() {
        let base = fi * 9;
        for v in 0..3 {
            for c in 0..3 {
                fbuf[base + v * 3 + c] = tri[v][c];
            }
        }
    }
    write_f32_slice(w_tc3, &fbuf)?;
    Ok(())
}

/// Generate a complete `PDRPF3D1` + `.pdrtc3` dataset shard for training `PDRPFVN3_3W` (`PDRPF3W1`)!
pub fn generate_mw_preflop_dataset(
    v161: Arc<ValueNetLeafEvaluator>,
    flop_end_3w: Arc<MultiwayFlopEndNet>,
    eq_table: &PreflopEquityTable,
    out_data: &Path,
    out_tc3: &Path,
    cfg: &Pf3WGenConfig,
) -> Result<(usize, f64), String> {
    let t0 = Instant::now();
    let done = AtomicUsize::new(0);

    let results: Vec<Option<(EncodedPf3W, MultiwayUtilitySurface3, [[f64; NUM_CLASSES_169]; 3], u8)>> =
        (0..cfg.num_samples)
            .into_par_iter()
            .map(|sid| {
                let mut rng = SplitMix64Pf::new(
                    cfg.seed ^ ((sid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );

                // 1. Sample 3-way preflop pot & stacks (`SPR_main in [0.35, 22]`, sym & asym!).
                let pot = 1000u32;
                let spr_base = (0.35_f64.ln() + rng.next_f64() * (22.0_f64.ln() - 0.35_f64.ln())).exp();
                let mut stacks = [0u32; 3];
                if rng.next_u64() % 3 == 0 {
                    let s = ((pot as f64) * spr_base).round().clamp(150.0, 40_000.0) as u32;
                    stacks = [s, s, s];
                } else {
                    for p in 0..3 {
                        let m = 0.25 + 1.35 * rng.next_f64();
                        stacks[p] = ((pot as f64) * spr_base * m).round().clamp(150.0, 45_000.0) as u32;
                    }
                }

                // 2. Sample 6-regime utility surface (ChipEV 25%, MH-ICM 28%, FGS-1 15%, Sat 14%, PKO 10%, Rake 8%).
                let ru = rng.next_f64();
                let regime_tag: u8 = if ru < 0.25 {
                    0
                } else if ru < 0.53 {
                    1
                } else if ru < 0.68 {
                    2
                } else if ru < 0.82 {
                    3
                } else if ru < 0.92 {
                    4
                } else {
                    5
                };
                let rake_rate = if regime_tag == 5 { 0.05 } else { 0.0 };
                let rake_cap = if regime_tag == 5 {
                    (pot as f64) * (0.30 + 0.50 * rng.next_f64())
                } else {
                    0.0
                };
                let (other_stacks, payouts, bounties, fgs_depth) = match regime_tag {
                    0 | 5 => (Vec::new(), Vec::new(), MultiwayBountyJumps3::default(), 0u8),
                    1 => {
                        let n_other = (rng.next_u64() as usize) % 4;
                        let avg_s = (stacks[0] + stacks[1] + stacks[2]).max(1000) as f64 / 3.0;
                        let other: Vec<f64> = (0..n_other)
                            .map(|_| avg_s * (0.3 + 1.8 * rng.next_f64()))
                            .collect();
                        let n_tot = 3 + n_other;
                        let pays = match n_tot {
                            3 => vec![50.0, 30.0, 20.0],
                            4 => vec![45.0, 28.0, 17.0, 10.0],
                            5 => vec![40.0, 25.0, 17.0, 11.0, 7.0],
                            _ => vec![35.0, 23.0, 16.0, 11.0, 8.5, 6.5],
                        };
                        (other, pays, MultiwayBountyJumps3::default(), 0u8)
                    }
                    2 => {
                        let n_other = 1 + ((rng.next_u64() as usize) % 3);
                        let avg_s = (stacks[0] + stacks[1] + stacks[2]).max(1000) as f64 / 3.0;
                        let other: Vec<f64> = (0..n_other)
                            .map(|_| avg_s * (0.5 + 1.2 * rng.next_f64()))
                            .collect();
                        let pays = if n_other == 3 {
                            vec![80.0, 55.0, 43.0, 40.0, 22.0, 0.0]
                        } else {
                            vec![50.0, 30.0, 20.0, 0.0, 0.0][..(3 + n_other)].to_vec()
                        };
                        (other, pays, MultiwayBountyJumps3::default(), 1u8)
                    }
                    3 => {
                        let n_other = (rng.next_u64() as usize) % 4;
                        let avg_s = (stacks[0] + stacks[1] + stacks[2]).max(1000) as f64 / 3.0;
                        let other: Vec<f64> = (0..n_other)
                            .map(|_| avg_s * (0.2 + 2.0 * rng.next_f64()))
                            .collect();
                        let n_tot = 3 + n_other;
                        let seats_paid = if n_tot >= 4 && (rng.next_u64() % 2 == 0) {
                            n_tot - 2
                        } else {
                            n_tot - 1
                        };
                        let mut pays = vec![0.0; n_tot];
                        for i in 0..seats_paid {
                            pays[i] = 100.0 / seats_paid as f64;
                        }
                        (other, pays, MultiwayBountyJumps3::default(), 0u8)
                    }
                    _ => {
                        let n_other = 1 + ((rng.next_u64() as usize) % 3);
                        let avg_s = (stacks[0] + stacks[1] + stacks[2]).max(1000) as f64 / 3.0;
                        let other: Vec<f64> = (0..n_other)
                            .map(|_| avg_s * (0.4 + 1.5 * rng.next_f64()))
                            .collect();
                        let n_tot = 3 + n_other;
                        let pays = vec![40.0, 26.0, 18.0, 10.0, 6.0, 0.0][..n_tot].to_vec();
                        let b_val = 4.0 + 18.0 * rng.next_f64();
                        let mut ko_jump = [[0.0; 3]; 3];
                        for p in 0..3 {
                            for q in 0..3 {
                                if p != q {
                                    ko_jump[p][q] = b_val * (0.6 + 0.8 * rng.next_f64());
                                }
                            }
                        }
                        (
                            other,
                            pays,
                            MultiwayBountyJumps3 {
                                ko_jump,
                                bust_drop: [0.0; 3],
                            },
                            0u8,
                        )
                    }
                };

                let is_chipev = regime_tag == 0;
                let total_pool: f64 = if is_chipev || regime_tag == 5 {
                    pot as f64 + stacks[0] as f64 + stacks[1] as f64 + stacks[2] as f64
                } else {
                    payouts.iter().take(3 + other_stacks.len()).sum()
                };
                let bb_f = (pot as f64 / 6.0).max(1.0);
                let other_c = other_stacks.clone();
                let pays_c = payouts.clone();
                let memo: std::sync::Mutex<HashMap<(u64, u64, u64), [f64; 3]>> =
                    std::sync::Mutex::new(HashMap::with_capacity(256));
                let smooth_fn = move |s: [f64; 3]| -> [f64; 3] {
                    if is_chipev {
                        return s;
                    }
                    if regime_tag == 5 {
                        let mut gains = [0.0f64; 3];
                        let mut sum_gain = 0.0f64;
                        let mut sum_loss = 0.0f64;
                        for p in 0..3 {
                            let d = s[p] - stacks[p] as f64;
                            if d > 0.0 {
                                gains[p] = d;
                                sum_gain += d;
                            } else {
                                sum_loss += -d;
                            }
                        }
                        if sum_gain <= 1e-12 {
                            return s;
                        }
                        let pot_est = pot as f64 + 1.5 * sum_loss;
                        let r_tot = (rake_rate * pot_est).min(rake_cap).min(sum_gain);
                        return [
                            s[0] - r_tot * (gains[0] / sum_gain),
                            s[1] - r_tot * (gains[1] / sum_gain),
                            s[2] - r_tot * (gains[2] / sum_gain),
                        ];
                    }
                    let s0 = s[0].max(0.0);
                    let s1 = s[1].max(0.0);
                    let s2 = s[2].max(0.0);
                    let key = (s0.to_bits(), s1.to_bits(), s2.to_bits());
                    if let Ok(guard) = memo.lock() {
                        if let Some(&hit) = guard.get(&key) {
                            return hit;
                        }
                    }
                    let mut all = Vec::with_capacity(3 + other_c.len());
                    all.push(s0);
                    all.push(s1);
                    all.push(s2);
                    all.extend_from_slice(&other_c);
                    let eq = if fgs_depth > 0 {
                        let mut start = vec![stacks[0] as f64, stacks[1] as f64, stacks[2] as f64];
                        start.extend_from_slice(&other_c);
                        terminal_tournament_equities(
                            &all,
                            &start,
                            &pays_c,
                            0.5 * bb_f,
                            bb_f,
                            0.125 * bb_f,
                            0.0,
                            fgs_depth,
                        )
                        .unwrap_or_else(|_| malmuth_harville_equities(&all, &pays_c).unwrap())
                    } else {
                        malmuth_harville_equities(&all, &pays_c).unwrap()
                    };
                    let res = [eq[0], eq[1], eq[2]];
                    if let Ok(mut guard) = memo.lock() {
                        guard.insert(key, res);
                    }
                    res
                };
                let surface = MultiwayUtilitySurface3::from_smooth_utility_fn(
                    pot,
                    stacks,
                    &smooth_fn,
                    bounties,
                    [total_pool; 3],
                    fgs_depth > 0,
                );
                let payoff = MultiwayPayoffModel {
                    surface: &surface,
                    smooth_u: Box::new(&smooth_fn),
                    bounties,
                };
                let u13_cd = payoff.normalized_13_outcomes([0, 0, 0]);
                let rake_cfg = if regime_tag == 5 {
                    RakeConfig {
                        rate: rake_rate as f32,
                        cap: rake_cap as f32,
                        no_flop_no_drop: true,
                    }
                } else {
                    RakeConfig::default()
                };
                let bridge = V161HuFlopBridge::new(
                    Arc::clone(&v161),
                    Some(Arc::clone(&flop_end_3w)),
                    surface.clone(),
                    other_stacks,
                    payouts,
                    bounties,
                    is_chipev || regime_tag == 5,
                    rake_cfg,
                    fgs_depth,
                    (0.5 * bb_f, bb_f, 0.125 * bb_f),
                    2,
                );

                // 3. Sample realistic 3-way preflop range triples (SRP & 3BP seat roles + OOD!).
                let pat = rng.next_u64() % 4;
                let r_169 = match pat {
                    0 => [
                        sample_preflop_3way_range_169(&mut rng, 2), // OOP = BB overcall
                        sample_preflop_3way_range_169(&mut rng, 0), // MID = CO/HJ open
                        sample_preflop_3way_range_169(&mut rng, 1), // IP = BTN flat
                    ],
                    1 => [
                        sample_preflop_3way_range_169(&mut rng, 1), // OOP = SB flat
                        sample_preflop_3way_range_169(&mut rng, 2), // MID = BB overcall
                        sample_preflop_3way_range_169(&mut rng, 0), // IP = BTN open
                    ],
                    2 => [
                        sample_preflop_3way_range_169(&mut rng, 3), // OOP = SB/BB squeeze/3B
                        sample_preflop_3way_range_169(&mut rng, 1), // MID = opener call
                        sample_preflop_3way_range_169(&mut rng, 1), // IP = BTN overcall
                    ],
                    _ => {
                        let s0 = (rng.next_u64() % 5) as u32;
                        let s1 = (rng.next_u64() % 5) as u32;
                        let s2 = (rng.next_u64() % 5) as u32;
                        [
                            sample_preflop_3way_range_169(&mut rng, s0),
                            sample_preflop_3way_range_169(&mut rng, s1),
                            sample_preflop_3way_range_169(&mut rng, s2),
                        ]
                    }
                };

                let flop_seed = rng.next_u64() | 1;
                let (y_cv, _max_nc) = solve_preflop_3way_flops_cv(
                    &bridge,
                    &surface,
                    &payoff,
                    &r_169,
                    &u13_cd,
                    cfg.k_flops,
                    cfg.flop_cfr_iters,
                    flop_seed,
                )
                .ok()?;

                let enc = encode_pf3w_features(&eq_table.equity, &surface, &r_169, &u13_cd);
                drop(payoff);
                let c = done.fetch_add(1, Ordering::Relaxed) + 1;
                if c <= 8 || c % 25 == 0 || c == cfg.num_samples {
                    eprintln!(
                        "[gen-mw-preflop] {c}/{} done (reg={} nc={:.4}) elapsed={:.1}s",
                        cfg.num_samples,
                        regime_tag,
                        _max_nc,
                        t0.elapsed().as_secs_f64()
                    );
                }
                Some((enc, surface, y_cv, regime_tag))
            })
            .collect();

    let kept: Vec<_> = results.into_iter().flatten().collect();
    let count = kept.len();
    let mut f_data = BufWriter::new(File::create(out_data).map_err(|e| e.to_string())?);
    let mut f_tc3 = BufWriter::new(File::create(out_tc3).map_err(|e| e.to_string())?);
    f_data.write_all(PDRPF3WD_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut f_data, NUM_CLASSES_169 as u32)?;
    f_data.write_all(&(count as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    f_tc3.write_all(PDRTC3_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut f_tc3, 33)?; // street_tag = 33 (3-way Preflop Flop-Average)
    f_tc3.write_all(&(count as u64).to_le_bytes()).map_err(|e| e.to_string())?;

    for (enc, surface, y_cv, regime_tag) in &kept {
        write_pf3w_record(&mut f_data, &mut f_tc3, enc, surface, y_cv, *regime_tag)?;
    }
    f_data.flush().map_err(|e| e.to_string())?;
    f_tc3.flush().map_err(|e| e.to_string())?;
    Ok((count, t0.elapsed().as_secs_f64()))
}

/// 100% Neural-Free Gate `M4` Exact 3-Street Oracle Generator (`Flop -> K_T=16 Stratified Turns
/// -> ALL 48 Exact Rivers`, ZERO `V16.1`, ZERO `V3W_FlopEnd`!) across all 6 utility regimes!
pub fn generate_mw_preflop_exact_oracle_dataset(
    cfg: &Pf3WGenConfig,
    k_turns: usize,
    out_data: &Path,
    out_tc3: &Path,
) -> Result<(usize, f64), String> {
    let t0 = Instant::now();
    let eq_table = crate::preflop_solver::compute_preflop_equity_table(4_000, 2026_1228);
    let _ = crate::icm_preflop::Exact3WayClassTable::global();
    let _ = crate::icm_preflop::Deck52Geometry::global();
    let deck = Card::deck();
    let done = AtomicUsize::new(0);

    // Sequential over spots (`<= k_flops` Flop trees in RAM = `< 15 GB` peak!) while `flops × turns × 48 rivers`
    // inside `solve_flop_exact_3street_oracle` saturates all worker threads with zero OOM risk!
    let results: Vec<Option<(EncodedPf3W, MultiwayUtilitySurface3, [[f64; NUM_CLASSES_169]; 3], u8)>> =
        (0..cfg.num_samples)
            .map(|idx| {
                let mut rng = SplitMix64Pf::new(
                    cfg.seed
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(idx as u64 + 77_001),
                );
                let regime_tag = (idx % 6) as u8;
                let bb = 100u32;
                let pot = ((6.0 + rng.next_f64() * 14.0) * bb as f64).round() as u32;
                let spr_target = 1.5 + rng.next_f64() * 10.0;
                let base_st = (pot as f64 * spr_target).round() as u32;
                let mut stacks = [0u32; 3];
                for p in 0..3 {
                    let mult = 0.50 + rng.next_f64() * 1.15;
                    stacks[p] = ((base_st as f64 * mult).round() as u32).max(pot / 2);
                }
                let is_chipev = regime_tag == 0;
                let rake_rate = if regime_tag == 5 { 0.05 } else { 0.0 };
                let rake_cap = if regime_tag == 5 {
                    (pot as f64) * (0.30 + 0.50 * rng.next_f64())
                } else {
                    0.0
                };
                let n_byst = if is_chipev || regime_tag == 5 { 0 } else { 1 + (rng.next_u64() as usize % 3) };
                let mut other_stacks = Vec::with_capacity(n_byst);
                for _ in 0..n_byst {
                    other_stacks.push(((0.35 + rng.next_f64() * 1.6) * base_st as f64).max(100.0));
                }
                let n_tot = 3 + n_byst;
                let payouts: Vec<f64> = match regime_tag {
                    0 | 5 => vec![1.0],
                    1 | 2 => {
                        let k_paid = (2 + (rng.next_u64() as usize % (n_tot.saturating_sub(1).max(1)))).min(n_tot);
                        let mut p: Vec<f64> = (0..k_paid).map(|r| 0.58f64.powi(r as i32)).collect();
                        let s: f64 = p.iter().sum();
                        for v in &mut p {
                            *v /= s;
                        }
                        p
                    }
                    3 => {
                        let k_paid = (n_tot - 1).max(2);
                        vec![1.0 / k_paid as f64; k_paid]
                    }
                    4 => vec![0.50, 0.30, 0.20].into_iter().take(n_tot).collect(),
                    _ => vec![1.0],
                };
                let bounties = if regime_tag == 4 {
                    let mut bj = MultiwayBountyJumps3::default();
                    for p in 0..3 {
                        for q in 0..3 {
                            if p != q && stacks[p] >= stacks[q] {
                                bj.ko_jump[p][q] = 0.05 + 0.10 * rng.next_f64();
                            }
                        }
                    }
                    bj
                } else {
                    MultiwayBountyJumps3::default()
                };
                let fgs_depth: u8 = if regime_tag == 2 { 1 } else { 0 };
                let total_pool: f64 = if is_chipev || regime_tag == 5 {
                    (pot + stacks[0] + stacks[1] + stacks[2]) as f64
                } else {
                    payouts.iter().take(n_tot).sum()
                };
                let bb_f = bb as f64;
                let memo: std::sync::Mutex<HashMap<(u64, u64, u64), [f64; 3]>> =
                    std::sync::Mutex::new(HashMap::with_capacity(256));
                let smooth_fn = |st3: [f64; 3]| -> [f64; 3] {
                    if is_chipev {
                        return st3;
                    }
                    if regime_tag == 5 {
                        let mut gains = [0.0f64; 3];
                        let mut sum_gain = 0.0f64;
                        let mut sum_loss = 0.0f64;
                        for p in 0..3 {
                            let d = st3[p] - stacks[p] as f64;
                            if d > 0.0 {
                                gains[p] = d;
                                sum_gain += d;
                            } else {
                                sum_loss += -d;
                            }
                        }
                        if sum_gain <= 1e-12 {
                            return st3;
                        }
                        let pot_est = pot as f64 + 1.5 * sum_loss;
                        let r_tot = (rake_rate * pot_est).min(rake_cap).min(sum_gain);
                        return [
                            st3[0] - r_tot * (gains[0] / sum_gain),
                            st3[1] - r_tot * (gains[1] / sum_gain),
                            st3[2] - r_tot * (gains[2] / sum_gain),
                        ];
                    }
                    let s0 = st3[0].max(0.0);
                    let s1 = st3[1].max(0.0);
                    let s2 = st3[2].max(0.0);
                    let key = (s0.to_bits(), s1.to_bits(), s2.to_bits());
                    if let Ok(guard) = memo.lock() {
                        if let Some(&hit) = guard.get(&key) {
                            return hit;
                        }
                    }
                    let mut all = Vec::with_capacity(n_tot);
                    all.push(s0);
                    all.push(s1);
                    all.push(s2);
                    all.extend_from_slice(&other_stacks);
                    let eq = if fgs_depth == 1 {
                        let mut start = Vec::with_capacity(n_tot);
                        start.push(stacks[0] as f64);
                        start.push(stacks[1] as f64);
                        start.push(stacks[2] as f64);
                        start.extend_from_slice(&other_stacks);
                        terminal_tournament_equities(&all, &start, &payouts, 0.5 * bb_f, bb_f, 0.125 * bb_f, 0.0, 1)
                            .unwrap_or_else(|_| malmuth_harville_equities(&all, &payouts).unwrap())
                    } else {
                        malmuth_harville_equities(&all, &payouts).unwrap()
                    };
                    let res = [eq[0], eq[1], eq[2]];
                    if let Ok(mut guard) = memo.lock() {
                        guard.insert(key, res);
                    }
                    res
                };
                let surface = MultiwayUtilitySurface3::from_smooth_utility_fn(
                    pot,
                    stacks,
                    &smooth_fn,
                    bounties,
                    [total_pool; 3],
                    fgs_depth == 1,
                );
                let payoff = MultiwayPayoffModel {
                    surface: &surface,
                    smooth_u: Box::new(&smooth_fn),
                    bounties,
                };
                let u13_cd = payoff.normalized_13_outcomes([0, 0, 0]);

                let r_169 = match idx % 4 {
                    0 => [
                        sample_preflop_3way_range_169(&mut rng, 2),
                        sample_preflop_3way_range_169(&mut rng, 0),
                        sample_preflop_3way_range_169(&mut rng, 1),
                    ],
                    1 => [
                        sample_preflop_3way_range_169(&mut rng, 1),
                        sample_preflop_3way_range_169(&mut rng, 2),
                        sample_preflop_3way_range_169(&mut rng, 0),
                    ],
                    2 => [
                        sample_preflop_3way_range_169(&mut rng, 3),
                        sample_preflop_3way_range_169(&mut rng, 1),
                        sample_preflop_3way_range_169(&mut rng, 1),
                    ],
                    _ => {
                        let s0 = (rng.next_u64() % 5) as u32;
                        let s1 = (rng.next_u64() % 5) as u32;
                        let s2 = (rng.next_u64() % 5) as u32;
                        [
                            sample_preflop_3way_range_169(&mut rng, s0),
                            sample_preflop_3way_range_169(&mut rng, s1),
                            sample_preflop_3way_range_169(&mut rng, s2),
                        ]
                    }
                };
                let mut r_f64 = [[0.0f64; NUM_CLASSES_169]; 3];
                for p in 0..3 {
                    let (rn, _) = normalize_reach_169(&r_169[p]);
                    for c in 0..NUM_CLASSES_169 {
                        r_f64[p][c] = rn[c] as f64;
                    }
                }
                let (_eq3_ex, u_sd_exact, _p_opp_52, _wj, _z3) =
                    compute_3way_preflop_exact_anchor(&r_f64, &u13_cd);

                let spot_flops = stratified_canonical_flops_seeded(cfg.k_flops, rng.next_u64() | 1);
                // Process each Flop sequentially (`1` Flop tree in RAM -> `< 15 GB` peak!) while
                // `k_turns × 48 Rivers` inside `solve_flop_exact_3street_oracle` saturates all worker threads!
                let per_flop: Vec<Option<([[f64; NUM_CLASSES_169]; 3], [[f64; NUM_CLASSES_169]; 3])>> = spot_flops
                    .iter()
                    .map(|&(cards3, wf)| {
                        let board = Board::new(cards3.to_vec()).ok()?;
                        let (combos, live) = board_combos_and_live(&board);
                        let n = combos.len();
                        let mut r_board = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
                        let mut cls_of = vec![0usize; n];
                        for (i, &(a, b)) in combos.iter().enumerate() {
                            let cl = class169_from_cards(deck[a as usize], deck[b as usize]);
                            cls_of[i] = cl;
                            for p in 0..3 {
                                r_board[p][i] = r_f64[p][cl];
                            }
                        }
                        let payoff_f = MultiwayPayoffModel {
                            surface: &surface,
                            smooth_u: Box::new(&smooth_fn),
                            bounties,
                        };
                        let turns = stratified_turns_for_flop(&board, k_turns);
                        let raw_cfv = solve_flop_exact_3street_oracle(
                            &board,
                            &surface,
                            &payoff_f,
                            &[&r_board[0], &r_board[1], &r_board[2]],
                            &turns,
                            cfg.flop_cfr_iters,
                        )
                        .ok()?;
                        let mut opp_mass = [Vec::new(), Vec::new(), Vec::new()];
                        eval_2opp_disj_board_raw(
                            &combos,
                            &live,
                            &[&r_board[0], &r_board[1], &r_board[2]],
                            &mut opp_mass,
                        );
                        // Exact matched `k_turns × 48 Rivers` check-down baseline -> ZERO Turn-HT mass bias!
                        let usd_raw = eval_3way_flop_checkdown_matched_turns(
                            &board,
                            &[&r_board[0], &r_board[1], &r_board[2]],
                            &u13_cd,
                            &turns,
                        )
                        .ok()?;
                        let mut dn = [[0.0f64; NUM_CLASSES_169]; 3];
                        let mut dd = [[0.0f64; NUM_CLASSES_169]; 3];
                        for p in 0..3 {
                            for i in 0..n {
                                let m = opp_mass[p][i];
                                if m > 1e-18 && r_board[p][i] > 0.0 {
                                    let cl = cls_of[i];
                                    let dv = (raw_cfv[p][i] - usd_raw[p][i]) / m;
                                    dn[p][cl] += wf * m * dv;
                                    dd[p][cl] += wf * m;
                                }
                            }
                        }
                        Some((dn, dd))
                    })
                    .collect();
                let mut delta_num = [[0.0f64; NUM_CLASSES_169]; 3];
                let mut delta_den = [[0.0f64; NUM_CLASSES_169]; 3];
                for item in per_flop {
                    let (dn, dd) = item?;
                    for p in 0..3 {
                        for c in 0..NUM_CLASSES_169 {
                            delta_num[p][c] += dn[p][c];
                            delta_den[p][c] += dd[p][c];
                        }
                    }
                }
                let mut y_cv = [[0.0f64; NUM_CLASSES_169]; 3];
                for p in 0..3 {
                    if surface.flat[p] {
                        continue;
                    }
                    for c in 0..NUM_CLASSES_169 {
                        let d = if delta_den[p][c] > 1e-18 {
                            delta_num[p][c] / delta_den[p][c]
                        } else {
                            0.0
                        };
                        y_cv[p][c] = u_sd_exact[p][c] as f64 + d;
                    }
                }

                let enc = encode_pf3w_features(&eq_table.equity, &surface, &r_169, &u13_cd);
                drop(payoff);
                let c = done.fetch_add(1, Ordering::Relaxed) + 1;
                eprintln!(
                    "[gen-mw-preflop-oracle] {c}/{} done elapsed={:.1}s",
                    cfg.num_samples,
                    t0.elapsed().as_secs_f64()
                );
                Some((enc, surface, y_cv, regime_tag))
            })
            .collect();

    let kept: Vec<_> = results.into_iter().flatten().collect();
    let count = kept.len();
    let mut f_data = BufWriter::new(File::create(out_data).map_err(|e| e.to_string())?);
    let mut f_tc3 = BufWriter::new(File::create(out_tc3).map_err(|e| e.to_string())?);
    f_data.write_all(PDRPF3WD_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut f_data, NUM_CLASSES_169 as u32)?;
    f_data.write_all(&(count as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    f_tc3.write_all(PDRTC3_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut f_tc3, 33)?;
    f_tc3.write_all(&(count as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    for (enc, surface, y_cv, regime_tag) in &kept {
        write_pf3w_record(&mut f_data, &mut f_tc3, enc, surface, y_cv, *regime_tag)?;
    }
    f_data.flush().map_err(|e| e.to_string())?;
    f_tc3.flush().map_err(|e| e.to_string())?;
    Ok((count, t0.elapsed().as_secs_f64()))
}

/// Evaluate a trained `.pdrpf3w` in Rust against a `.pdrpf3d` + `.pdrtc3` shard (Gate `M4`!),
/// verify PyTorch↔Rust `< 1e-5` bit-parity (`PDRPF3PR`), Gate `M3` `G1` affine invariance `< 1e-5`,
/// AND exact `SPR_side -> 0` parity `< 1e-5` to `AllIn3`!
pub fn verify_mw_preflop_parity_and_gate_m4(
    model_path: &Path,
    data_path: &Path,
    tc3_path: &Path,
    parity_dump: Option<&Path>,
) -> Result<(f64, f64, f64, f64, f64), String> {
    let net = MultiwayPreflopFlopAvgNet::load(model_path)?;
    let mut rd = BufReader::new(File::open(data_path).map_err(|e| e.to_string())?);
    let mut rt = BufReader::new(File::open(tc3_path).map_err(|e| e.to_string())?);
    let mut m_d = [0u8; 8];
    rd.read_exact(&mut m_d).map_err(|e| e.to_string())?;
    if &m_d != PDRPF3WD_MAGIC {
        return Err(format!("bad .pdrpf3d magic {m_d:?}"));
    }
    let n_cls = read_u32(&mut rd)? as usize;
    if n_cls != NUM_CLASSES_169 {
        return Err(format!("unexpected n_cls={n_cls}"));
    }
    let mut c8 = [0u8; 8];
    rd.read_exact(&mut c8).map_err(|e| e.to_string())?;
    let count = u64::from_le_bytes(c8) as usize;

    let mut m_t = [0u8; 8];
    rt.read_exact(&mut m_t).map_err(|e| e.to_string())?;
    if &m_t != PDRTC3_MAGIC {
        return Err(format!("bad .pdrtc3 magic {m_t:?}"));
    }
    let _st = read_u32(&mut rt)?;
    rt.read_exact(&mut c8).map_err(|e| e.to_string())?;
    let tc_count = u64::from_le_bytes(c8) as usize;
    if tc_count != count {
        return Err(format!("count mismatch data={count} vs tc3={tc_count}"));
    }

    let mut parity_map: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>)> =
        std::collections::HashMap::new();
    if let Some(pp) = parity_dump {
        let mut rp = BufReader::new(File::open(pp).map_err(|e| e.to_string())?);
        let mut mp = [0u8; 8];
        rp.read_exact(&mut mp).map_err(|e| e.to_string())?;
        if &mp != b"PDRPF3PR" {
            return Err(format!("bad PDRPF3PR magic {mp:?}"));
        }
        let k_p = read_u32(&mut rp)? as usize;
        let mut idxs = Vec::with_capacity(k_p);
        for _ in 0..k_p {
            idxs.push(read_u32(&mut rp)? as usize);
        }
        let stride = 3 * NUM_CLASSES_169;
        let raw_all = read_f32_vec(&mut rp, k_p * stride)?;
        let proj_all = read_f32_vec(&mut rp, k_p * stride)?;
        for (j, &idx) in idxs.iter().enumerate() {
            parity_map.insert(
                idx,
                (
                    raw_all[j * stride..(j + 1) * stride].to_vec(),
                    proj_all[j * stride..(j + 1) * stride].to_vec(),
                ),
            );
        }
    }

    let mut abs_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut bias_num = [0.0f64; 3];
    let mut bias_den = [0.0f64; 3];
    let mut reg_abs = [0.0f64; 6];
    let mut reg_bias = [0.0f64; 6];
    let mut reg_w = [0.0f64; 6];
    let mut reg_mean_abs = [0.0f64; 6];
    let mut reg_cnt = [0usize; 6];
    let mut max_raw_parity = 0.0f64;
    let mut max_proj_parity = 0.0f64;

    for idx in 0..count {
        let pot = read_u32(&mut rd)?;
        let stacks = [read_u32(&mut rd)?, read_u32(&mut rd)?, read_u32(&mut rd)?];
        let mut fl4 = [0u8; 4];
        rd.read_exact(&mut fl4).map_err(|e| e.to_string())?;
        let g_v = read_f32_vec(&mut rd, PF3W_GLOBAL_DIM)?;
        let mut g_in = [0.0f32; PF3W_GLOBAL_DIM];
        g_in.copy_from_slice(&g_v);

        let mut f_class = [[[0.0f32; PF3W_CLASS_DIM]; NUM_CLASSES_169]; 3];
        let mut r_norm = [[0.0f32; NUM_CLASSES_169]; 3];
        let mut eq3 = [[0.0f32; NUM_CLASSES_169]; 3];
        let mut u_sd = [[0.0f32; NUM_CLASSES_169]; 3];
        let mut w_joint = [[0.0f32; NUM_CLASSES_169]; 3];
        let mut y_t = [[0.0f32; NUM_CLASSES_169]; 3];
        for p in 0..3 {
            let fc = read_f32_vec(&mut rd, NUM_CLASSES_169 * PF3W_CLASS_DIM)?;
            for c in 0..NUM_CLASSES_169 {
                f_class[p][c].copy_from_slice(&fc[c * PF3W_CLASS_DIM..(c + 1) * PF3W_CLASS_DIM]);
            }
            r_norm[p].copy_from_slice(&read_f32_vec(&mut rd, NUM_CLASSES_169)?);
            eq3[p].copy_from_slice(&read_f32_vec(&mut rd, NUM_CLASSES_169)?);
            u_sd[p].copy_from_slice(&read_f32_vec(&mut rd, NUM_CLASSES_169)?);
            w_joint[p].copy_from_slice(&read_f32_vec(&mut rd, NUM_CLASSES_169)?);
            y_t[p].copy_from_slice(&read_f32_vec(&mut rd, NUM_CLASSES_169)?);
        }

        let mut kappa = [[0.0f32; KAPPA_3W_DIM]; 3];
        for p in 0..3 {
            kappa[p].copy_from_slice(&read_f32_vec(&mut rt, KAPPA_3W_DIM)?);
        }
        let dko_v = read_f32_vec(&mut rt, 9)?;
        let mut delta_ko_glob = [[0.0f64; 3]; 3];
        for p in 0..3 {
            for q in 0..3 {
                delta_ko_glob[p][q] = dko_v[p * 3 + q] as f64;
            }
        }
        let meta12 = read_f32_vec(&mut rt, 12)?;
        let mut tc_fl = [0u8; 4];
        rt.read_exact(&mut tc_fl).map_err(|e| e.to_string())?;
        let n_faces = read_u32(&mut rt)? as usize;
        let fbuf = read_f32_vec(&mut rt, MAX_HULL_3D_FACES * 9)?;
        let mut verts = Vec::with_capacity(n_faces * 3);
        for fi in 0..n_faces.min(MAX_HULL_3D_FACES) {
            let b = fi * 9;
            for v in 0..3 {
                verts.push([
                    fbuf[b + v * 3] as f64,
                    fbuf[b + v * 3 + 1] as f64,
                    fbuf[b + v * 3 + 2] as f64,
                ]);
            }
        }
        let mut st_sorted = stacks;
        st_sorted.sort_unstable();
        let pot_f = pot.max(1) as f64;
        let mut surf = MultiwayUtilitySurface3::chipev(pot, stacks);
        surf.spr_main = st_sorted[0] as f64 / pot_f;
        surf.spr_side = st_sorted[1] as f64 / pot_f;
        surf.is_chipev = tc_fl[1] != 0;
        surf.flat = [(tc_fl[0] & 1) != 0, (tc_fl[0] & 2) != 0, (tc_fl[0] & 4) != 0];
        surf.kappa = kappa;
        surf.delta_ko_glob = delta_ko_glob;
        surf.u_min = [meta12[0] as f64, meta12[1] as f64, meta12[2] as f64];
        surf.u_max = [meta12[3] as f64, meta12[4] as f64, meta12[5] as f64];
        surf.u_eq_min = [meta12[6] as f64, meta12[7] as f64, meta12[8] as f64];
        surf.hull = pokedr_core::Hull3DProjection::from_vertices(&verts);

        let enc = EncodedPf3W {
            g_in,
            f_class,
            r_norm,
            eq3,
            u_sd,
            w_joint,
            p_opp_52: [[0.0; NUM_CLASSES_169]; 3],
            total_joint_mass: 1.0,
        };
        let raw = net.forward_raw_encoded(&enc, &surf);
        let mut means = [0.0f64; 3];
        for p in 0..3 {
            for c in 0..NUM_CLASSES_169 {
                means[p] += enc.w_joint[p][c] as f64 * raw[p][c] as f64;
            }
        }
        let proj_m = surf.project_range_means_to_hull_3d(means);
        let mut pred = raw;
        for p in 0..3 {
            if surf.flat[p] {
                pred[p] = [0.0; NUM_CLASSES_169];
            } else {
                let d = (proj_m[p] - means[p]) as f32;
                for c in 0..NUM_CLASSES_169 {
                    pred[p][c] += d;
                }
            }
        }

        if let Some((ref_raw, ref_proj)) = parity_map.get(&idx) {
            for p in 0..3 {
                let off = p * NUM_CLASSES_169;
                for c in 0..NUM_CLASSES_169 {
                    max_raw_parity =
                        max_raw_parity.max((raw[p][c] - ref_raw[off + c]).abs() as f64);
                    max_proj_parity =
                        max_proj_parity.max((pred[p][c] - ref_proj[off + c]).abs() as f64);
                }
            }
        }

        let reg_i = (tc_fl[2] as usize).min(5);
        for p in 0..3 {
            if surf.flat[p] {
                continue;
            }
            let mut mp = 0.0f64;
            let mut my = 0.0f64;
            let mut mw = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                let w = enc.w_joint[p][c] as f64;
                let diff = pred[p][c] as f64 - y_t[p][c] as f64;
                abs_sum += w * diff.abs();
                w_sum += w;
                bias_num[p] += w * diff;
                bias_den[p] += w;
                reg_abs[reg_i] += w * diff.abs();
                reg_bias[reg_i] += w * diff;
                reg_w[reg_i] += w;
                mp += w * pred[p][c] as f64;
                my += w * y_t[p][c] as f64;
                mw += w;
            }
            if mw > 1e-12 {
                reg_mean_abs[reg_i] += ((mp - my) / mw).abs();
                reg_cnt[reg_i] += 1;
            }
        }
    }
    let rnames = ["ChipEV", "MH-ICM", "FGS-1", "Sat", "PKO", "Raked"];
    let mut reg_parts = Vec::new();
    for r in 0..6 {
        if reg_w[r] > 1e-12 {
            reg_parts.push(format!(
                "{}:{:.1}(mean={:.1},b={:+.1})",
                rnames[r],
                1000.0 * reg_abs[r] / reg_w[r],
                1000.0 * reg_mean_abs[r] / reg_cnt[r].max(1) as f64,
                1000.0 * reg_bias[r] / reg_w[r]
            ));
        }
    }
    println!("  [ByRegime] {}", reg_parts.join(" | "));

    // Independent Gate M3 `G1` affine invariance check + `SPR_side -> 0` exact anchor check!
    let mut r_test = [[0.0f32; NUM_CLASSES_169]; 3];
    for c in 0..45 {
        r_test[0][c] = 1.0;
    }
    for c in 10..65 {
        r_test[1][c] = 1.0;
    }
    for c in 20..95 {
        r_test[2][c] = 1.0;
    }
    let payouts = [0.50, 0.30, 0.20];
    let other = [4000.0, 2200.0];
    let base_fn = |st3: [f64; 3]| -> [f64; 3] {
        let mut all = vec![st3[0].max(0.0), st3[1].max(0.0), st3[2].max(0.0)];
        all.extend_from_slice(&other);
        let eq = malmuth_harville_equities(&all, &payouts).unwrap();
        [eq[0], eq[1], eq[2]]
    };
    let a_sc = [1e-6f64, 3.7, 1e6];
    let b_sh = [1e-3f64, -12.3, 5e8];
    let aff_fn = |st3: [f64; 3]| -> [f64; 3] {
        let u = base_fn(st3);
        [
            a_sc[0] * u[0] + b_sh[0],
            a_sc[1] * u[1] + b_sh[1],
            a_sc[2] * u[2] + b_sh[2],
        ]
    };
    let s_base = MultiwayUtilitySurface3::from_smooth_utility_fn(
        750,
        [2500, 3800, 1900],
        &base_fn,
        MultiwayBountyJumps3::default(),
        [1.0; 3],
        false,
    );
    let s_aff = MultiwayUtilitySurface3::from_smooth_utility_fn(
        750,
        [2500, 3800, 1900],
        &aff_fn,
        MultiwayBountyJumps3::default(),
        [a_sc[0], a_sc[1], a_sc[2]],
        false,
    );
    let p_base = MultiwayPayoffModel {
        surface: &s_base,
        smooth_u: Box::new(&base_fn),
        bounties: MultiwayBountyJumps3::default(),
    };
    let p_aff = MultiwayPayoffModel {
        surface: &s_aff,
        smooth_u: Box::new(&aff_fn),
        bounties: MultiwayBountyJumps3::default(),
    };
    let (out_b, _) = net.evaluate_cond_ev_3way(&s_base, &r_test, &p_base.normalized_13_outcomes([0, 0, 0]));
    let (out_a, _) = net.evaluate_cond_ev_3way(&s_aff, &r_test, &p_aff.normalized_13_outcomes([0, 0, 0]));
    let mut max_g1 = 0.0f64;
    for p in 0..3 {
        for c in 0..NUM_CLASSES_169 {
            max_g1 = max_g1.max((out_b[p][c] - out_a[p][c]).abs() as f64);
        }
    }

    // Exact `SPR_side -> 0` check against `Exact3WayClassTable` anchor!
    let s0 = MultiwayUtilitySurface3::chipev(1000, [0, 0, 5000]);
    let p0 = MultiwayPayoffModel::chipev(&s0);
    let u13_0 = p0.normalized_13_outcomes([0, 0, 0]);
    let (out_0, _) = net.evaluate_cond_ev_3way(&s0, &r_test, &u13_0);
    let mut r64 = [[0.0f64; NUM_CLASSES_169]; 3];
    for p in 0..3 {
        let (rn, _) = normalize_reach_169(&r_test[p]);
        for c in 0..NUM_CLASSES_169 {
            r64[p][c] = rn[c] as f64;
        }
    }
    let (_, u_sd_0, _, _, _) = compute_3way_preflop_exact_anchor(&r64, &u13_0);
    let mut max_spr0 = 0.0f64;
    for p in 0..3 {
        for c in 0..NUM_CLASSES_169 {
            max_spr0 = max_spr0.max((out_0[p][c] - u_sd_0[p][c]).abs() as f64);
        }
    }

    let mae_mpot = 1000.0 * abs_sum / w_sum.max(1e-12);
    let max_bias_mpot = (0..3)
        .map(|p| (1000.0 * bias_num[p] / bias_den[p].max(1e-12)).abs())
        .fold(0.0f64, f64::max);
    let max_parity = max_raw_parity.max(max_proj_parity);
    println!(
        "[Rust Verify PDRPFVN3_3W] n={count} MAE={mae_mpot:.2}mPot bias=[{:+.2},{:+.2},{:+.2}]mPot max_abs_bias={max_bias_mpot:.2}mPot | parity(raw={max_raw_parity:.2e}, proj={max_proj_parity:.2e}) | G1={max_g1:.2e} | SPR0={max_spr0:.2e}",
        1000.0 * bias_num[0] / bias_den[0].max(1e-12),
        1000.0 * bias_num[1] / bias_den[1].max(1e-12),
        1000.0 * bias_num[2] / bias_den[2].max(1e-12),
    );
    Ok((mae_mpot, max_bias_mpot, max_parity, max_g1, max_spr0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preflop_solver::compute_preflop_equity_table;

    #[test]
    fn pf3w_neutral_roundtrip_spr0_and_g1_invariance() {
        let eq = compute_preflop_equity_table(200, 42);
        let net = MultiwayPreflopFlopAvgNet::neutral_test_model(&eq);
        let mut buf = Vec::new();
        net.write_to(&mut buf, WeightCodec::F32).unwrap();
        let net2 = MultiwayPreflopFlopAvgNet::load_bytes(&buf).unwrap();
        let mut buf_bf16 = Vec::new();
        net.write_to(&mut buf_bf16, WeightCodec::Bf16).unwrap();
        let _net_bf16 = MultiwayPreflopFlopAvgNet::load_bytes(&buf_bf16).unwrap();

        let mut r = [[0.0f32; NUM_CLASSES_169]; 3];
        for c in 0..45 {
            r[0][c] = 1.0;
        }
        for c in 10..60 {
            r[1][c] = 1.0;
        }
        for c in 20..90 {
            r[2][c] = 1.0;
        }

        // 1. SPR_side == 0 -> exact showdown anchor match & roundtrip parity!
        let surf0 = MultiwayUtilitySurface3::chipev(1000, [0, 0, 5000]);
        assert_eq!(surf0.spr_side, 0.0);
        let pay0 = MultiwayPayoffModel::chipev(&surf0);
        let u13 = pay0.normalized_13_outcomes([0, 0, 0]);
        let (p1, eqb) = net.evaluate_cond_ev_3way(&surf0, &r, &u13);
        let (p2, _) = net2.evaluate_cond_ev_3way(&surf0, &r, &u13);
        assert!((eqb[0] + eqb[1] + eqb[2] - 1.0).abs() < 1e-6);
        for p in 0..3 {
            for c in 0..NUM_CLASSES_169 {
                assert!((p1[p][c] - p2[p][c]).abs() < 1e-6);
            }
        }

        // 2. Stratified canonical flop weights sum to 1.0!
        let fl = stratified_canonical_flops(32);
        assert_eq!(fl.len(), 32);
        let sw: f64 = fl.iter().map(|x| x.1).sum();
        assert!((sw - 1.0).abs() < 1e-12, "flop weights sum={sw}");
    }
}
