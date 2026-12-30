//! Ultra-fast 1,755-Flop-Integrated Preflop ValueNet (`PreflopFlopAvgNet`, `PDRPFVN1`) and
//! exact 1,755-Flop dataset generator (`PDRPFDS1`) for Real-Time Safe Nested Preflop Subgame Solving.
//!
//! Integrates out all `C(52, 3) = 22,100` (1,755 canonical suit-isomorphic) Flops into a smooth,
//! board-free 169-class function:
//! `V_flop_avg(pot, eff_stack, r_SB[169], r_BB[169]) -> (cond_ev_SB[169], cond_ev_BB[169])`
//! with exact analytical 169x169 all-in showdown equity baseline, exact `SPR -> 0` gate,
//! 13-rank split blocker hypergraph, 16-bin equity-dominance + anti-symmetric strategic transfer,
//! and exact box-constrained zero-sum projection (~30-50 us/leaf on AVX-512F CPU!).

use crate::preflop::preflop_strategy_with_blueprint;
use crate::preflop_solver::{
    FlopVnetTerminalCache, NUM_CLASSES_169, PreflopBlueprint, PreflopEquityTable,
    class169_combo_count, class169_from_cards, class169_from_index, compute_preflop_equity_table,
};
use crate::state::{HUNL_BIG_BLIND, HUNL_DEFAULT_STACK, HUNL_SMALL_BLIND, HunlAction, HunlState, Seat};
use crate::value_net::{
    AdaLNResBlockWeights, LayerNormWeights, LinearWeights, ResBlockWeights, WeightCodec,
    layer_norm_batch16, layer_norm_into, linear_batch16, linear_forward, read_f32_vec,
    read_linear_coded, read_ln, read_table_coded, read_u32, silu_batch16, silu_inplace,
    write_f32_slice, write_linear_coded, write_ln, write_table_coded, write_u32,
};
use pokedr_core::{Card, HuUtilityCurve, KAPPA_V16_DIM, LeafValueEvaluator};
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

pub const PDRPFDS_MAGIC: &[u8; 8] = b"PDRPFDS1";
pub const PDRPFDS2_MAGIC: &[u8; 8] = b"PDRPFDS2";
pub const PDRPFDS3_MAGIC: &[u8; 8] = b"PDRPFDS3";
pub const PDRPFVN_MAGIC: &[u8; 8] = b"PDRPFVN1";
pub const PDRPFVN2_MAGIC: &[u8; 8] = b"PDRPFVN2";
pub const PDRPFVN3_MAGIC: &[u8; 8] = b"PDRPFVN3";
pub const PDRPFQ_MAGIC: &[u8; 8] = b"PDRPFQ01";
pub const PDRPFQ2_MAGIC: &[u8; 8] = b"PDRPFQ02";
pub const PDRPFQ3_MAGIC: &[u8; 8] = b"PDRPFQ03";

pub const PF3_RISK_DIM: usize = 2 * KAPPA_V16_DIM;

pub const PF_GLOBAL_DIM: usize = 39;
pub const PF2_GLOBAL_DIM: usize = 42;
pub const PF_CLASS_DIM: usize = 16;
pub const PF2_SPR_ANCHORS: [f32; 5] = [0.3, 1.0, 3.0, 10.0, 30.0];
pub const PF2_EQ_BIN_LO: f32 = 0.20;
pub const PF2_EQ_BIN_SPAN: f32 = 0.68;

/// Exact integer counts of non-colliding concrete hand pairs `(h in c_a, v in c_b)`.
pub fn preflop_pair_weights_169() -> &'static [f32; NUM_CLASSES_169 * NUM_CLASSES_169] {
    static PW: OnceLock<Box<[f32; NUM_CLASSES_169 * NUM_CLASSES_169]>> = OnceLock::new();
    PW.get_or_init(|| {
        let deck = Card::deck();
        let mut combos = Vec::with_capacity(1326);
        let mut classes = Vec::with_capacity(1326);
        for i in 0..deck.len() {
            for j in (i + 1)..deck.len() {
                combos.push((deck[i], deck[j]));
                classes.push(class169_from_cards(deck[i], deck[j]));
            }
        }
        let mut out = Box::new([0.0f32; NUM_CLASSES_169 * NUM_CLASSES_169]);
        for i in 0..combos.len() {
            let (a1, a2) = combos[i];
            let ca = classes[i];
            let row = ca * NUM_CLASSES_169;
            for j in 0..combos.len() {
                let (b1, b2) = combos[j];
                if a1 == b1 || a1 == b2 || a2 == b1 || a2 == b2 {
                    continue;
                }
                out[row + classes[j]] += 1.0;
            }
        }
        out
    })
}

/// Static intrinsic metadata for each of the 169 canonical preflop classes.
#[derive(Debug, Clone, Copy)]
pub struct Class169Meta {
    pub high: usize,
    pub low: usize,
    pub is_pair: bool,
    pub is_suited: bool,
    pub is_broadway: bool,
    pub is_ace: bool,
    pub combo_count: f32,
    pub static_feats: [f32; 8],
}

pub fn class169_meta_table() -> &'static [Class169Meta; NUM_CLASSES_169] {
    static META: OnceLock<[Class169Meta; NUM_CLASSES_169]> = OnceLock::new();
    META.get_or_init(|| {
        let mut arr = [Class169Meta {
            high: 0,
            low: 0,
            is_pair: false,
            is_suited: false,
            is_broadway: false,
            is_ace: false,
            combo_count: 6.0,
            static_feats: [0.0; 8],
        }; NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            let h = class169_from_index(c);
            let hi = h.high as usize;
            let lo = h.low as usize;
            let is_pair = hi == lo;
            let gap = hi.saturating_sub(lo);
            let is_broadway = hi >= 8 && lo >= 8;
            let is_ace = hi == 12;
            let cc = class169_combo_count(c);
            arr[c] = Class169Meta {
                high: hi,
                low: lo,
                is_pair,
                is_suited: h.suited,
                is_broadway,
                is_ace,
                combo_count: cc,
                static_feats: [
                    if is_pair { 1.0 } else { 0.0 },
                    if h.suited { 1.0 } else { 0.0 },
                    hi as f32 / 12.0,
                    lo as f32 / 12.0,
                    gap as f32 / 12.0,
                    1.0 / (1.0 + gap as f32),
                    if is_broadway { 1.0 } else { 0.0 },
                    h.hunl_strength(),
                ],
            };
        }
        arr
    })
}

/// Compute exact 169-class conditional showdown equities and non-blocking opponent pair masses
/// given normalized reaches (`sum_c w_c r_c == 1.0`).
#[inline]
pub fn compute_preflop_exact_eq_and_mass(
    equity_169x169: &[f32],
    sb_norm: &[f32; NUM_CLASSES_169],
    bb_norm: &[f32; NUM_CLASSES_169],
) -> (
    [f32; NUM_CLASSES_169],
    [f32; NUM_CLASSES_169],
    [f32; NUM_CLASSES_169],
    [f32; NUM_CLASSES_169],
    f32,
) {
    let pw = preflop_pair_weights_169();
    let mut eq_sb = [0.5f32; NUM_CLASSES_169];
    let mut eq_bb = [0.5f32; NUM_CLASSES_169];
    let mut m_bb = [0.0f32; NUM_CLASSES_169];
    let mut m_sb = [0.0f32; NUM_CLASSES_169];

    let mut total_mass = 0.0f32;
    for a in 0..NUM_CLASSES_169 {
        let row = a * NUM_CLASSES_169;
        let mut mass = 0.0f32;
        let mut num = 0.0f32;
        for b in 0..NUM_CLASSES_169 {
            let rb = bb_norm[b];
            if rb > 0.0 {
                let w = pw[row + b] * rb;
                mass += w;
                num += w * equity_169x169[row + b];
            }
        }
        m_bb[a] = mass;
        if mass > 1e-12 {
            eq_sb[a] = (num / mass).clamp(0.0, 1.0);
        }
        total_mass += sb_norm[a] * mass;
    }
    for b in 0..NUM_CLASSES_169 {
        let row = b * NUM_CLASSES_169;
        let mut mass = 0.0f32;
        let mut num = 0.0f32;
        for a in 0..NUM_CLASSES_169 {
            let ra = sb_norm[a];
            if ra > 0.0 {
                let w = pw[row + a] * ra;
                mass += w;
                num += w * equity_169x169[row + a];
            }
        }
        m_sb[b] = mass;
        if mass > 1e-12 {
            eq_bb[b] = (num / mass).clamp(0.0, 1.0);
        }
    }
    (eq_sb, eq_bb, m_bb, m_sb, total_mass)
}

/// Normalize a 169-class reach vector so `sum_c combo_count(c) * norm[c] == 1.0`.
#[inline]
pub fn normalize_reach_169(reach: &[f32; NUM_CLASSES_169]) -> ([f32; NUM_CLASSES_169], f32) {
    let meta = class169_meta_table();
    let mut tot = 0.0f32;
    for c in 0..NUM_CLASSES_169 {
        tot += meta[c].combo_count * reach[c].max(0.0);
    }
    let mut out = [0.0f32; NUM_CLASSES_169];
    if tot > 1e-12 {
        let inv = 1.0 / tot;
        for c in 0..NUM_CLASSES_169 {
            out[c] = reach[c].max(0.0) * inv;
        }
    } else {
        let inv = 1.0 / 1326.0;
        out.fill(inv);
    }
    (out, tot)
}

fn encode_side_stats(
    norm: &[f32; NUM_CLASSES_169],
    eq: &[f32; NUM_CLASSES_169],
    m_opp: &[f32; NUM_CLASSES_169],
) -> ([f32; 15], f32, f32) {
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
    let mut ace_frac = 0.0f32;
    let mut conc = 0.0f32;

    let mut pairs = [(0.0f32, 0.0f32); NUM_CLASSES_169];
    let mut w_tot = 0.0f32;
    for c in 0..NUM_CLASSES_169 {
        let mc = meta[c].combo_count * norm[c];
        if mc > 1e-7 {
            active_frac += meta[c].combo_count / 1326.0;
        }
        let w = norm[c] * m_opp[c];
        w_tot += w;
        pairs[c] = (eq[c], w);
        let e = eq[c];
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
        if meta[c].is_ace {
            ace_frac += mc;
        }
        conc += mc * mc;
    }
    let inv_w = 1.0 / w_tot.max(1e-12);
    mean_eq *= inv_w;
    let std_eq = (e2 * inv_w - mean_eq * mean_eq).max(0.0).sqrt();
    nut60 *= inv_w;
    nut70 *= inv_w;
    nut78 *= inv_w;

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut qs = [mean_eq; 5];
    let targets = [0.10f32, 0.25, 0.50, 0.75, 0.90];
    let mut cdf = 0.0f32;
    let mut qi = 0usize;
    for &(ev, w) in &pairs {
        cdf += w * inv_w;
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
        pair_frac,
        suited_frac,
        bway_frac,
        ace_frac,
        (conc * 169.0).clamp(0.0, 10.0) / 10.0,
    ];
    (stats, mean_eq, nut78)
}

/// Encode global (`42`, first `39` match v1) and per-class (`169 x 16` SB, `169 x 16` BB) features
/// matching PyTorch bit-for-bit.
pub fn encode_preflop_vnet_features(
    pot: u32,
    eff_stack: u32,
    can_donk: bool,
    sb_norm: &[f32; NUM_CLASSES_169],
    bb_norm: &[f32; NUM_CLASSES_169],
    eq_sb: &[f32; NUM_CLASSES_169],
    eq_bb: &[f32; NUM_CLASSES_169],
    m_bb: &[f32; NUM_CLASSES_169],
    m_sb: &[f32; NUM_CLASSES_169],
    total_mass: f32,
) -> (
    [f32; PF2_GLOBAL_DIM],
    [[f32; PF_CLASS_DIM]; NUM_CLASSES_169],
    [[f32; PF_CLASS_DIM]; NUM_CLASSES_169],
) {
    let pot_f = pot.max(1) as f32;
    let eff_f = eff_stack as f32;
    let spr = eff_f / pot_f;

    let (sb_st, mean_sb, sb_nut78) = encode_side_stats(sb_norm, eq_sb, m_bb);
    let (bb_st, mean_bb, bb_nut78) = encode_side_stats(bb_norm, eq_bb, m_sb);

    let mut g = [0.0f32; PF2_GLOBAL_DIM];
    g[0] = spr.ln_1p() / 4.0;
    g[1] = spr / (spr + 1.0);
    g[2] = spr / (spr + 5.0);
    g[3] = spr / (spr + 20.0);
    g[4] = pot_f / (pot_f + 2.0 * eff_f).max(1.0);
    g[5..20].copy_from_slice(&sb_st);
    g[20..35].copy_from_slice(&bb_st);
    g[35] = mean_sb - mean_bb;
    g[36] = sb_st[9] - bb_st[9];
    g[37] = ((sb_st[0] + 0.01) / (bb_st[0] + 0.01)).ln() / 4.0;
    g[38] = total_mass.clamp(0.0, 1.5);
    g[39] = if can_donk { 1.0 } else { 0.0 };
    g[40] = sb_nut78;
    g[41] = bb_nut78;

    let meta = class169_meta_table();
    let mut f_sb = [[0.0f32; PF_CLASS_DIM]; NUM_CLASSES_169];
    let mut f_bb = [[0.0f32; PF_CLASS_DIM]; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        let cc = meta[c].combo_count;
        let msb = cc * sb_norm[c];
        let mbb = cc * bb_norm[c];
        let sf = &meta[c].static_feats;
        let row_s = &mut f_sb[c];
        row_s[..8].copy_from_slice(sf);
        row_s[8] = eq_sb[c];
        row_s[9] = eq_sb[c] * eq_sb[c];
        row_s[10] = eq_bb[c];
        row_s[11] = msb;
        row_s[12] = (msb * 169.0).ln_1p() / 4.0;
        row_s[13] = mbb;
        row_s[14] = (m_bb[c] / cc).clamp(0.0, 1.0);
        row_s[15] = eq_sb[c] - mean_sb;

        let row_b = &mut f_bb[c];
        row_b[..8].copy_from_slice(sf);
        row_b[8] = eq_bb[c];
        row_b[9] = eq_bb[c] * eq_bb[c];
        row_b[10] = eq_sb[c];
        row_b[11] = mbb;
        row_b[12] = (mbb * 169.0).ln_1p() / 4.0;
        row_b[13] = msb;
        row_b[14] = (m_sb[c] / cc).clamp(0.0, 1.0);
        row_b[15] = eq_bb[c] - mean_bb;
    }

    (g, f_sb, f_bb)
}

#[derive(Debug, Clone)]
pub struct PreflopDominanceBlock {
    pub bin_in_proj: LinearWeights, // (C+2) -> C
    pub bin_pos: Vec<f32>,          // (2*B) * C
    pub attn_norm: LayerNormWeights,
    pub q_proj: LinearWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub o_proj: LinearWeights,
    pub rel_bias: Vec<f32>, // num_heads * 4 * (2*B - 1)
    pub ffn_norm: LayerNormWeights,
    pub ffn_fc1: LinearWeights, // C -> 2*C
    pub ffn_fc2: LinearWeights, // 2*C -> C
    pub read_norm: LayerNormWeights,
    pub read_proj: LinearWeights, // 2*C -> C
    pub transfer_u: LinearWeights, // C -> R
    pub transfer_v: LinearWeights, // C -> R
}

/// Self-contained 1,755-Flop-Integrated Preflop Value Network (`PDRPFVN1` / `PDRPFVN2`).
///
/// Embeds the exact `169x169` preflop equity matrix (114 KB) for zero startup delay and
/// bit-exact Rust/PyTorch parity, and runs in ~30-60 us/leaf on AVX-512F CPU!
#[derive(Debug, Clone)]
pub struct PreflopFlopAvgNet {
    /// `1` = legacy `PDRPFVN1` (39 global, `[0,1]` bins, 2-param single-gate head);
    /// `2` = `PDRPFVN2` (42 global w/ `can_donk + nut78`, `[0.20,0.88]` smoothed bins, 6-basis SmoothSPR head).
    pub version: u32,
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
    pub seat_emb: Vec<f32>,  // 2 * C (0 = SB/IP, 1 = BB/OOP)
    pub c1_in_norm: LayerNormWeights,
    pub c1_block: AdaLNResBlockWeights,
    // 13-Rank Split Blocker
    pub blk_norm: LayerNormWeights,
    pub blk_proj: LinearWeights, // 2*C -> C
    // Cross-Range Pool
    pub pool_norm: LayerNormWeights,
    pub pool_fc1: LinearWeights, // 4*C -> C
    pub pool_fc2: LinearWeights, // C -> C
    // 16-Bin Equity Dominance + Anti-Symmetric Transfer
    pub dom: PreflopDominanceBlock,
    // Round 2 AdaLN Decoder + EQR / SmoothSPR Head
    pub dec_block: AdaLNResBlockWeights,
    pub out_norm: LayerNormWeights,
    pub out_proj: LinearWeights, // C -> 2 (v1) or C -> 6 (v2/v3)
    pub spr_scale: f32,
    pub icm_v3: Option<PreflopIcmAdapterV3>,
}

/// Strictly Independently Affine-Invariant `PDRPFVN3-ICM` General-Utility Adapter (~20K params).
///
/// Conditions 1,755-Flop-Integrated `PreflopFlopAvgNet` (`PDRPFVN2`) on ANY `HuUtilityCurve`
/// (ChipEV, 2..9-max MH-ICM, FGS-1/2, Satellites, PKO/Mystery Bounty, or Capped Rake):
/// - Zero-initialized, bias-free risk adapters (`kappa_v16[14]`, zero `w_O - w_I`) -> 0 ULPs ChipEV parity!
/// - Non-zero-sum transfer residual (`nzs_transfer_sb / nzs_transfer_bb`)
/// - Exact-ChipEV-Identity Smooth Ceiling Warp + Coupled PKO Step Head (`ko_head`, `c_ko_raw`)
/// - Exact 2D `conv(Gamma)` projection guaranteeing bystander prize-pool conservation in `mtt_preflop.rs`!
#[derive(Debug, Clone)]
pub struct PreflopIcmAdapterV3 {
    pub g_risk_proj: LinearWeights,
    pub c1_ada_risk: LinearWeights,
    pub dom_risk: LinearWeights,
    pub dec_ada_risk: LinearWeights,
    pub nzs_transfer_sb: LinearWeights,
    pub nzs_transfer_bb: LinearWeights,
    pub ko_head: LinearWeights,
    pub c_ko_raw: f32,
}

impl PreflopIcmAdapterV3 {
    pub fn zero_init(global_h: usize, combo_h: usize) -> Self {
        Self {
            g_risk_proj: LinearWeights::new(
                PF3_RISK_DIM,
                global_h,
                vec![0.0; global_h * PF3_RISK_DIM],
                vec![0.0; global_h],
            ),
            c1_ada_risk: LinearWeights::new(
                PF3_RISK_DIM,
                combo_h * 3,
                vec![0.0; combo_h * 3 * PF3_RISK_DIM],
                vec![0.0; combo_h * 3],
            ),
            dom_risk: LinearWeights::new(
                PF3_RISK_DIM,
                combo_h,
                vec![0.0; combo_h * PF3_RISK_DIM],
                vec![0.0; combo_h],
            ),
            dec_ada_risk: LinearWeights::new(
                PF3_RISK_DIM,
                combo_h * 3,
                vec![0.0; combo_h * 3 * PF3_RISK_DIM],
                vec![0.0; combo_h * 3],
            ),
            nzs_transfer_sb: LinearWeights::new(
                PF3_RISK_DIM,
                1,
                vec![0.0; PF3_RISK_DIM],
                vec![0.0; 1],
            ),
            nzs_transfer_bb: LinearWeights::new(
                PF3_RISK_DIM,
                1,
                vec![0.0; PF3_RISK_DIM],
                vec![0.0; 1],
            ),
            ko_head: LinearWeights::new(combo_h, 1, vec![0.0; combo_h], vec![0.0; 1]),
            c_ko_raw: 0.0,
        }
    }
}

#[derive(Default)]
struct PfVnetScratch {
    g_buf1: Vec<f32>,
    g_buf2: Vec<f32>,
    g_state: Vec<f32>,
    ctx_silu: Vec<f32>,
    g_emb: Vec<f32>,
    ada_mod: Vec<f32>,
    c_sb: Vec<f32>,
    c_bb: Vec<f32>,
    blk_sb: Vec<f32>,
    blk_bb: Vec<f32>,
    dom_sb: Vec<f32>,
    dom_bb: Vec<f32>,
    pool_in: Vec<f32>,
    pool_ln: Vec<f32>,
    pool_h: Vec<f32>,
    pool_ctx: Vec<f32>,
    tokens: Vec<f32>,
    tok_q: Vec<f32>,
    tok_k: Vec<f32>,
    tok_v: Vec<f32>,
    tok_o: Vec<f32>,
    state: Vec<[f32; 16]>,
    buf1: Vec<[f32; 16]>,
    buf2: Vec<[f32; 16]>,
    state2: Vec<[f32; 16]>,
    buf2_1: Vec<[f32; 16]>,
    ffn_buf: Vec<[f32; 16]>,
    // Zero-alloc reusable buffers for PDRPFVN3-ICM risk conditioning
    risk_c1_sb: Vec<f32>,
    risk_c1_bb: Vec<f32>,
    risk_dom_sb: Vec<f32>,
    risk_dom_bb: Vec<f32>,
    risk_dec_sb: Vec<f32>,
    risk_dec_bb: Vec<f32>,
}

thread_local! {
    static PF_VNET_SCRATCH: RefCell<PfVnetScratch> = RefCell::new(PfVnetScratch::default());
}

impl PreflopFlopAvgNet {
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let mut r = BufReader::new(f);
        Self::read_from(&mut r)
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = std::io::Cursor::new(bytes);
        Self::read_from(&mut r)
    }

    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
            }
        }
        let f = File::create(path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
        let mut w = BufWriter::new(f);
        self.write_to(&mut w)?;
        w.flush().map_err(|e| format!("flush failed: {e}"))
    }

    pub fn save_quantized_file(
        &self,
        path: impl AsRef<Path>,
        codec: WeightCodec,
    ) -> Result<(), String> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
            }
        }
        let f = File::create(path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
        let mut w = BufWriter::new(f);
        self.write_quantized_to(&mut w, codec)?;
        w.flush().map_err(|e| format!("flush failed: {e}"))
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<(), String> {
        self.write_to_coded(w, WeightCodec::F32)
    }

    pub fn write_quantized_to<W: Write>(&self, w: &mut W, codec: WeightCodec) -> Result<(), String> {
        if codec == WeightCodec::F32 {
            return self.write_to_coded(w, WeightCodec::F32);
        }
        let qmagic = if self.icm_v3.is_some() {
            PDRPFQ3_MAGIC
        } else if self.version >= 2 {
            PDRPFQ2_MAGIC
        } else {
            PDRPFQ_MAGIC
        };
        w.write_all(qmagic)
            .map_err(|e| format!("write pdrpfq magic failed: {e}"))?;
        w.write_all(&[codec as u8])
            .map_err(|e| format!("write pdrpfq codec failed: {e}"))?;
        self.write_to_coded(w, codec)
    }

    fn write_to_coded<W: Write>(&self, w: &mut W, codec: WeightCodec) -> Result<(), String> {
        if codec == WeightCodec::F32 {
            let magic = if self.icm_v3.is_some() {
                PDRPFVN3_MAGIC
            } else if self.version >= 2 {
                PDRPFVN2_MAGIC
            } else {
                PDRPFVN_MAGIC
            };
            w.write_all(magic)
                .map_err(|e| format!("write magic failed: {e}"))?;
        }
        write_u32(w, self.global_h as u32)?;
        write_u32(w, self.combo_h as u32)?;
        write_u32(w, self.num_bins as u32)?;
        write_u32(w, self.num_heads as u32)?;
        write_u32(w, self.transfer_rank as u32)?;
        if codec == WeightCodec::F32 {
            write_f32_slice(w, &self.equity_169x169)?;
        } else {
            // Exact [0, 1] fixed-point u16 storage (max error < 7.6e-6, 2x smaller: 57 KiB vs 114 KiB)
            let mut bytes = Vec::with_capacity(self.equity_169x169.len() * 2);
            for &v in &self.equity_169x169 {
                let q = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
                bytes.extend_from_slice(&q.to_le_bytes());
            }
            w.write_all(&bytes)
                .map_err(|e| format!("write u16 equity table failed: {e}"))?;
        }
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
        write_linear_coded(w, &self.dom.transfer_u, codec)?;
        write_linear_coded(w, &self.dom.transfer_v, codec)?;
        write_ln(w, &self.dec_block.norm1)?;
        write_linear_coded(w, &self.dec_block.fc1, codec)?;
        write_ln(w, &self.dec_block.norm2)?;
        write_linear_coded(w, &self.dec_block.fc2, codec)?;
        write_linear_coded(w, &self.dec_block.ada, codec)?;
        write_ln(w, &self.out_norm)?;
        write_linear_coded(w, &self.out_proj, codec)?;
        write_f32_slice(w, &[self.spr_scale])?;
        if let Some(ta) = &self.icm_v3 {
            write_table_coded(w, &ta.g_risk_proj.weight, codec)?;
            write_table_coded(w, &ta.c1_ada_risk.weight, codec)?;
            write_table_coded(w, &ta.dom_risk.weight, codec)?;
            write_table_coded(w, &ta.dec_ada_risk.weight, codec)?;
            write_table_coded(w, &ta.nzs_transfer_sb.weight, codec)?;
            write_table_coded(w, &ta.nzs_transfer_bb.weight, codec)?;
            write_linear_coded(w, &ta.ko_head, codec)?;
            write_f32_slice(w, &[ta.c_ko_raw])?;
        }
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Self, String> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("failed to read pdrpfvn magic: {e}"))?;
        let (version, codec) = if &magic == PDRPFVN_MAGIC {
            (1u32, WeightCodec::F32)
        } else if &magic == PDRPFVN2_MAGIC {
            (2u32, WeightCodec::F32)
        } else if &magic == PDRPFVN3_MAGIC {
            (3u32, WeightCodec::F32)
        } else if &magic == PDRPFQ_MAGIC {
            let mut c = [0u8; 1];
            r.read_exact(&mut c)
                .map_err(|e| format!("failed to read pdrpfq codec: {e}"))?;
            (1u32, WeightCodec::from_u8(c[0])?)
        } else if &magic == PDRPFQ2_MAGIC {
            let mut c = [0u8; 1];
            r.read_exact(&mut c)
                .map_err(|e| format!("failed to read pdrpfq2 codec: {e}"))?;
            (2u32, WeightCodec::from_u8(c[0])?)
        } else if &magic == PDRPFQ3_MAGIC {
            let mut c = [0u8; 1];
            r.read_exact(&mut c)
                .map_err(|e| format!("failed to read pdrpfq3 codec: {e}"))?;
            (3u32, WeightCodec::from_u8(c[0])?)
        } else {
            return Err(format!("invalid pdrpfvn magic: {magic:?}"));
        };
        let g_dim = if version >= 2 { PF2_GLOBAL_DIM } else { PF_GLOBAL_DIM };
        let out_dim = if version >= 2 { 6usize } else { 2usize };
        let gh = read_u32(r)? as usize;
        let ch = read_u32(r)? as usize;
        let nb = read_u32(r)? as usize;
        let nh = read_u32(r)? as usize;
        let tr = read_u32(r)? as usize;
        let eq_len = NUM_CLASSES_169 * NUM_CLASSES_169;
        let equity_169x169 = if codec == WeightCodec::F32 {
            read_f32_vec(r, eq_len)?
        } else {
            let mut bytes = vec![0u8; eq_len * 2];
            r.read_exact(&mut bytes)
                .map_err(|e| format!("failed to read u16 equity table: {e}"))?;
            let mut eq = Vec::with_capacity(eq_len);
            for chunk in bytes.chunks_exact(2) {
                eq.push(u16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 65535.0);
            }
            eq
        };
        let g_in_proj = read_linear_coded(r, g_dim, gh, codec)?;
        let g_in_norm = read_ln(r, gh)?;
        let g_block = ResBlockWeights {
            norm1: read_ln(r, gh)?,
            fc1: read_linear_coded(r, gh, gh, codec)?,
            norm2: read_ln(r, gh)?,
            fc2: read_linear_coded(r, gh, gh, codec)?,
        };
        let g_to_c = read_linear_coded(r, gh, ch, codec)?;
        let c1_f_proj = read_linear_coded(r, PF_CLASS_DIM, ch, codec)?;
        let class_emb = read_table_coded(r, NUM_CLASSES_169 * ch, codec)?;
        let seat_emb = read_table_coded(r, 2 * ch, codec)?;
        let c1_in_norm = read_ln(r, ch)?;
        let c1_block = AdaLNResBlockWeights {
            norm1: read_ln(r, ch)?,
            fc1: read_linear_coded(r, ch, ch, codec)?,
            norm2: read_ln(r, ch)?,
            fc2: read_linear_coded(r, ch, ch, codec)?,
            ada: read_linear_coded(r, gh, ch * 3, codec)?,
        };
        let blk_norm = read_ln(r, ch * 2)?;
        let blk_proj = read_linear_coded(r, ch * 2, ch, codec)?;
        let pool_norm = read_ln(r, ch * 4)?;
        let pool_fc1 = read_linear_coded(r, ch * 4, ch, codec)?;
        let pool_fc2 = read_linear_coded(r, ch, ch, codec)?;
        let dom = PreflopDominanceBlock {
            bin_in_proj: read_linear_coded(r, ch + 2, ch, codec)?,
            bin_pos: read_table_coded(r, 2 * nb * ch, codec)?,
            attn_norm: read_ln(r, ch)?,
            q_proj: read_linear_coded(r, ch, ch, codec)?,
            k_proj: read_linear_coded(r, ch, ch, codec)?,
            v_proj: read_linear_coded(r, ch, ch, codec)?,
            o_proj: read_linear_coded(r, ch, ch, codec)?,
            rel_bias: read_table_coded(r, nh * 4 * (2 * nb - 1), codec)?,
            ffn_norm: read_ln(r, ch)?,
            ffn_fc1: read_linear_coded(r, ch, ch * 2, codec)?,
            ffn_fc2: read_linear_coded(r, ch * 2, ch, codec)?,
            read_norm: read_ln(r, ch * 2)?,
            read_proj: read_linear_coded(r, ch * 2, ch, codec)?,
            transfer_u: read_linear_coded(r, ch, tr, codec)?,
            transfer_v: read_linear_coded(r, ch, tr, codec)?,
        };
        let dec_block = AdaLNResBlockWeights {
            norm1: read_ln(r, ch)?,
            fc1: read_linear_coded(r, ch, ch, codec)?,
            norm2: read_ln(r, ch)?,
            fc2: read_linear_coded(r, ch, ch, codec)?,
            ada: read_linear_coded(r, gh, ch * 3, codec)?,
        };
        let out_norm = read_ln(r, ch)?;
        let out_proj = read_linear_coded(r, ch, out_dim, codec)?;
        let spr_scale = read_f32_vec(r, 1)?[0];
        let icm_v3 = if version >= 3 {
            let g_w = read_table_coded(r, gh * PF3_RISK_DIM, codec)?;
            let c1_w = read_table_coded(r, ch * 3 * PF3_RISK_DIM, codec)?;
            let dm_w = read_table_coded(r, ch * PF3_RISK_DIM, codec)?;
            let dc_w = read_table_coded(r, ch * 3 * PF3_RISK_DIM, codec)?;
            let nzs_sb = read_table_coded(r, PF3_RISK_DIM, codec)?;
            let nzs_bb = read_table_coded(r, PF3_RISK_DIM, codec)?;
            let ko_head = read_linear_coded(r, ch, 1, codec)?;
            let c_ko_raw = read_f32_vec(r, 1)?[0];
            Some(PreflopIcmAdapterV3 {
                g_risk_proj: LinearWeights::new(PF3_RISK_DIM, gh, g_w, vec![0.0; gh]),
                c1_ada_risk: LinearWeights::new(PF3_RISK_DIM, ch * 3, c1_w, vec![0.0; ch * 3]),
                dom_risk: LinearWeights::new(PF3_RISK_DIM, ch, dm_w, vec![0.0; ch]),
                dec_ada_risk: LinearWeights::new(PF3_RISK_DIM, ch * 3, dc_w, vec![0.0; ch * 3]),
                nzs_transfer_sb: LinearWeights::new(PF3_RISK_DIM, 1, nzs_sb, vec![0.0; 1]),
                nzs_transfer_bb: LinearWeights::new(PF3_RISK_DIM, 1, nzs_bb, vec![0.0; 1]),
                ko_head,
                c_ko_raw,
            })
        } else {
            None
        };
        Ok(Self {
            version,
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
            icm_v3,
        })
    }

    pub fn supports_hu_utility_curve(&self) -> bool {
        self.icm_v3.is_some()
    }

    /// Construct a zero-delta neutral test network (predicts exact all-in showdown equity).
    pub fn neutral_test_model(eq_table: &PreflopEquityTable) -> Self {
        let gh = 64usize;
        let ch = 32usize;
        let nb = 16usize;
        let nh = 4usize;
        let tr = 8usize;
        let z_ln = |d: usize| LayerNormWeights {
            weight: vec![1.0; d],
            bias: vec![0.0; d],
        };
        let z_lin = |i: usize, o: usize| LinearWeights::new(i, o, vec![0.0; i * o], vec![0.0; o]);
        Self {
            version: 2,
            global_h: gh,
            combo_h: ch,
            num_bins: nb,
            num_heads: nh,
            transfer_rank: tr,
            equity_169x169: eq_table.equity.clone(),
            g_in_proj: z_lin(PF2_GLOBAL_DIM, gh),
            g_in_norm: z_ln(gh),
            g_block: ResBlockWeights {
                norm1: z_ln(gh),
                fc1: z_lin(gh, gh),
                norm2: z_ln(gh),
                fc2: z_lin(gh, gh),
            },
            g_to_c: z_lin(gh, ch),
            c1_f_proj: z_lin(PF_CLASS_DIM, ch),
            class_emb: vec![0.0; NUM_CLASSES_169 * ch],
            seat_emb: vec![0.0; 2 * ch],
            c1_in_norm: z_ln(ch),
            c1_block: AdaLNResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
                ada: z_lin(gh, ch * 3),
            },
            blk_norm: z_ln(ch * 2),
            blk_proj: z_lin(ch * 2, ch),
            pool_norm: z_ln(ch * 4),
            pool_fc1: z_lin(ch * 4, ch),
            pool_fc2: z_lin(ch, ch),
            dom: PreflopDominanceBlock {
                bin_in_proj: z_lin(ch + 2, ch),
                bin_pos: vec![0.0; 2 * nb * ch],
                attn_norm: z_ln(ch),
                q_proj: z_lin(ch, ch),
                k_proj: z_lin(ch, ch),
                v_proj: z_lin(ch, ch),
                o_proj: z_lin(ch, ch),
                rel_bias: vec![0.0; nh * 4 * (2 * nb - 1)],
                ffn_norm: z_ln(ch),
                ffn_fc1: z_lin(ch, ch * 2),
                ffn_fc2: z_lin(ch * 2, ch),
                read_norm: z_ln(ch * 2),
                read_proj: z_lin(ch * 2, ch),
                transfer_u: z_lin(ch, tr),
                transfer_v: z_lin(ch, tr),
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
            icm_v3: None,
        }
    }

    pub fn equity_table(&self) -> PreflopEquityTable {
        PreflopEquityTable {
            equity: self.equity_169x169.clone(),
            tie_prob: Vec::new(),
            pair_weight: preflop_pair_weights_169().to_vec(),
            boards_sampled: 20_000,
        }
    }

    /// Raw (unprojected) conditional pot-fraction EV prediction `(pred_sb, pred_bb)` for exact
    /// PyTorch parity verification.
    pub fn forward_raw_cond_ev(
        &self,
        pot: u32,
        eff_stack: u32,
        can_donk: bool,
        sb_norm: &[f32; NUM_CLASSES_169],
        bb_norm: &[f32; NUM_CLASSES_169],
    ) -> (
        [f32; NUM_CLASSES_169],
        [f32; NUM_CLASSES_169],
        [f32; NUM_CLASSES_169],
        [f32; NUM_CLASSES_169],
        f32,
    ) {
        self.forward_raw_cond_ev_ex(pot, eff_stack, can_donk, sb_norm, bb_norm, None)
    }

    /// Raw (unprojected) conditional utility prediction `(pred_sb [IP], pred_bb [OOP])` with optional
    /// unified `HuUtilityCurve` conditioning (`PDRPFVN3-ICM`).
    pub fn forward_raw_cond_ev_ex(
        &self,
        pot: u32,
        eff_stack: u32,
        can_donk: bool,
        sb_norm: &[f32; NUM_CLASSES_169],
        bb_norm: &[f32; NUM_CLASSES_169],
        hu_curve: Option<&HuUtilityCurve>,
    ) -> (
        [f32; NUM_CLASSES_169],
        [f32; NUM_CLASSES_169],
        [f32; NUM_CLASSES_169],
        [f32; NUM_CLASSES_169],
        f32,
    ) {
        let (eq_sb, eq_bb, m_bb, m_sb, total_mass) =
            compute_preflop_exact_eq_and_mass(&self.equity_169x169, sb_norm, bb_norm);
        if total_mass <= 1e-12 {
            return (eq_sb, eq_bb, m_bb, m_sb, 0.0);
        }
        let (g_in_full, f_sb, f_bb) = encode_preflop_vnet_features(
            pot, eff_stack, can_donk, sb_norm, bb_norm, &eq_sb, &eq_bb, &m_bb, &m_sb, total_mass,
        );
        let g_in: &[f32] = if self.version >= 2 {
            &g_in_full[..PF2_GLOBAL_DIM]
        } else {
            &g_in_full[..PF_GLOBAL_DIM]
        };
        let is_v2 = self.version >= 2;
        let gh = self.global_h;
        let ch = self.combo_h;
        let nb = self.num_bins;
        let nh = self.num_heads;
        let dh = ch / nh;
        let n_tok = 2 * nb;
        let spr = eff_stack as f32 / pot.max(1) as f32;
        let c_pos = if self.spr_scale > 20.0 {
            self.spr_scale
        } else {
            self.spr_scale.exp().ln_1p()
        } + 1e-4;
        let spr_gate = spr / (spr + c_pos);
        let spr_basis = [
            spr / (spr + PF2_SPR_ANCHORS[0]),
            spr / (spr + PF2_SPR_ANCHORS[1]),
            spr / (spr + PF2_SPR_ANCHORS[2]),
            spr / (spr + PF2_SPR_ANCHORS[3]),
            spr / (spr + PF2_SPR_ANCHORS[4]),
            spr.ln_1p() / 4.0,
        ];
        const B: usize = 16;
        let meta = class169_meta_table();
        let eq_to_bin_pos = |eq: f32| -> f32 {
            if is_v2 {
                ((eq - PF2_EQ_BIN_LO) / PF2_EQ_BIN_SPAN).clamp(0.0, 1.0) * (nb - 1) as f32
            } else {
                eq.clamp(0.0, 1.0) * (nb - 1) as f32
            }
        };

        let mut pred_sb = [0.0f32; NUM_CLASSES_169];
        let mut pred_bb = [0.0f32; NUM_CLASSES_169];
        let active_v3 = hu_curve
            .filter(|c| !c.is_chipev)
            .and_then(|hc| {
                self.icm_v3.as_ref().map(|ta| {
                    // Seat convention: SB = IP (is_oop=false), BB = OOP (is_oop=true)!
                    let r_sb = hc.risk_role_28(false);
                    let r_bb = hc.risk_role_28(true);
                    (hc, ta, r_sb, r_bb)
                })
            });

        PF_VNET_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let s = &mut *guard;
            s.g_buf1.resize(gh, 0.0);
            s.g_buf2.resize(gh, 0.0);
            s.g_state.resize(gh, 0.0);
            s.ctx_silu.resize(gh, 0.0);
            s.g_emb.resize(ch, 0.0);
            s.ada_mod.resize(ch * 3, 0.0);
            s.c_sb.resize(NUM_CLASSES_169 * ch, 0.0);
            s.c_bb.resize(NUM_CLASSES_169 * ch, 0.0);
            s.blk_sb.resize(NUM_CLASSES_169 * ch, 0.0);
            s.blk_bb.resize(NUM_CLASSES_169 * ch, 0.0);
            s.dom_sb.resize(NUM_CLASSES_169 * ch, 0.0);
            s.dom_bb.resize(NUM_CLASSES_169 * ch, 0.0);
            s.state.resize(ch, [0.0; B]);
            s.buf1.resize(ch, [0.0; B]);
            s.buf2.resize(ch, [0.0; B]);
            s.state2.resize(ch * 2, [0.0; B]);
            s.buf2_1.resize(ch * 2, [0.0; B]);
            s.ffn_buf.resize(ch * 2, [0.0; B]);

            // 1. Global trunk (+ zero-init PDRPFVN3-ICM risk projection)
            linear_forward(&self.g_in_proj, g_in, &mut s.g_buf1);
            if let Some((_, ta, ref r_sb, ref r_bb)) = active_v3 {
                linear_forward(&ta.g_risk_proj, r_sb, &mut s.g_buf2);
                for i in 0..gh {
                    s.g_buf1[i] += s.g_buf2[i];
                }
                s.risk_c1_sb.resize(ch * 3, 0.0);
                s.risk_c1_bb.resize(ch * 3, 0.0);
                s.risk_dom_sb.resize(ch, 0.0);
                s.risk_dom_bb.resize(ch, 0.0);
                s.risk_dec_sb.resize(ch * 3, 0.0);
                s.risk_dec_bb.resize(ch * 3, 0.0);
                linear_forward(&ta.c1_ada_risk, r_sb, &mut s.risk_c1_sb);
                linear_forward(&ta.c1_ada_risk, r_bb, &mut s.risk_c1_bb);
                linear_forward(&ta.dom_risk, r_sb, &mut s.risk_dom_sb);
                linear_forward(&ta.dom_risk, r_bb, &mut s.risk_dom_bb);
                linear_forward(&ta.dec_ada_risk, r_sb, &mut s.risk_dec_sb);
                linear_forward(&ta.dec_ada_risk, r_bb, &mut s.risk_dec_bb);
            }
            layer_norm_into(&self.g_in_norm, &s.g_buf1, &mut s.g_state);
            silu_inplace(&mut s.g_state);
            layer_norm_into(&self.g_block.norm1, &s.g_state, &mut s.g_buf1);
            linear_forward(&self.g_block.fc1, &s.g_buf1, &mut s.g_buf2);
            silu_inplace(&mut s.g_buf2);
            layer_norm_into(&self.g_block.norm2, &s.g_buf2, &mut s.g_buf1);
            linear_forward(&self.g_block.fc2, &s.g_buf1, &mut s.g_buf2);
            for i in 0..gh {
                s.g_state[i] += s.g_buf2[i];
                s.ctx_silu[i] = s.g_state[i];
            }
            silu_inplace(&mut s.ctx_silu);
            linear_forward(&self.g_to_c, &s.ctx_silu, &mut s.g_emb);

            // 2. Round 1 AdaLN per-class encoder (SB seat=0 [IP], BB seat=1 [OOP])
            linear_forward(&self.c1_block.ada, &s.ctx_silu, &mut s.ada_mod);
            for side in 0..2usize {
                let feats = if side == 0 { &f_sb } else { &f_bb };
                let seat_e = &self.seat_emb[side * ch..(side + 1) * ch];
                let mut fin = [[0.0f32; B]; PF_CLASS_DIM];
                let mut start = 0usize;
                while start < NUM_CLASSES_169 {
                    let count = (NUM_CLASSES_169 - start).min(B);
                    for k in 0..PF_CLASS_DIM {
                        for b in 0..count {
                            fin[k][b] = feats[start + b][k];
                        }
                        for b in count..B {
                            fin[k][b] = 0.0;
                        }
                    }
                    linear_batch16(&self.c1_f_proj, &fin, &mut s.buf1);
                    for d in 0..ch {
                        let base_g = s.g_emb[d] + seat_e[d];
                        for b in 0..count {
                            s.buf1[d][b] += base_g + self.class_emb[(start + b) * ch + d];
                        }
                        for b in count..B {
                            s.buf1[d][b] = 0.0;
                        }
                    }
                    layer_norm_batch16(&self.c1_in_norm, &s.buf1, &mut s.state);
                    silu_batch16(&mut s.state);

                    layer_norm_batch16(&self.c1_block.norm1, &s.state, &mut s.buf1);
                    let r_c1: Option<&[f32]> = if active_v3.is_some() {
                        Some(if side == 0 { &s.risk_c1_sb } else { &s.risk_c1_bb })
                    } else {
                        None
                    };
                    for d in 0..ch {
                        let (d_sh, d_sc) = r_c1.map_or((0.0, 0.0), |rc| (rc[d], rc[ch + d]));
                        let sc = 1.0 + s.ada_mod[ch + d] + d_sc;
                        let sh = s.ada_mod[d] + d_sh;
                        for b in 0..B {
                            s.buf1[d][b] = s.buf1[d][b] * sc + sh;
                        }
                    }
                    linear_batch16(&self.c1_block.fc1, &s.buf1, &mut s.buf2);
                    silu_batch16(&mut s.buf2);
                    layer_norm_batch16(&self.c1_block.norm2, &s.buf2, &mut s.buf1);
                    linear_batch16(&self.c1_block.fc2, &s.buf1, &mut s.buf2);
                    let out_emb = if side == 0 { &mut s.c_sb } else { &mut s.c_bb };
                    for d in 0..ch {
                        let d_gt = r_c1.map_or(0.0, |rc| rc[2 * ch + d]);
                        let gt = 1.0 + s.ada_mod[2 * ch + d] + d_gt;
                        for b in 0..count {
                            out_emb[(start + b) * ch + d] = s.state[d][b] + gt * s.buf2[d][b];
                        }
                    }
                    start += count;
                }
            }

            // 3. 13-Rank Split Blocker Hypergraph (SB blocked by BB, BB blocked by SB)
            let mut rank_emb = vec![0.0f32; 13 * ch];
            let mut rank_mass = [0.0f32; 13];
            for side in 0..2usize {
                rank_emb.fill(0.0);
                rank_mass.fill(0.0);
                let (opp_norm, opp_emb) = if side == 0 {
                    (bb_norm, &s.c_bb)
                } else {
                    (sb_norm, &s.c_sb)
                };
                for c in 0..NUM_CLASSES_169 {
                    let m = meta[c].combo_count * opp_norm[c];
                    if m <= 0.0 {
                        continue;
                    }
                    let hi = meta[c].high;
                    let lo = meta[c].low;
                    let src = &opp_emb[c * ch..(c + 1) * ch];
                    rank_mass[hi] += m;
                    rank_mass[lo] += m;
                    let dh_s = &mut rank_emb[hi * ch..(hi + 1) * ch];
                    for d in 0..ch {
                        dh_s[d] += m * src[d];
                    }
                    let dl_s = &mut rank_emb[lo * ch..(lo + 1) * ch];
                    for d in 0..ch {
                        dl_s[d] += m * src[d];
                    }
                }
                let mut rank_mean = vec![0.0f32; 13 * ch];
                for r in 0..13 {
                    if rank_mass[r] > 1e-6 {
                        let inv = 1.0 / rank_mass[r];
                        for d in 0..ch {
                            rank_mean[r * ch + d] = rank_emb[r * ch + d] * inv;
                        }
                    }
                }
                let mut start = 0usize;
                while start < NUM_CLASSES_169 {
                    let count = (NUM_CLASSES_169 - start).min(B);
                    for d in 0..ch * 2 {
                        s.state2[d] = [0.0; B];
                    }
                    for b in 0..count {
                        let c = start + b;
                        let hi = meta[c].high;
                        let lo = meta[c].low;
                        let eh = &rank_mean[hi * ch..(hi + 1) * ch];
                        let el = &rank_mean[lo * ch..(lo + 1) * ch];
                        for d in 0..ch {
                            s.state2[d][b] = 0.5 * (eh[d] + el[d]);
                            s.state2[ch + d][b] = (eh[d] - el[d]).abs();
                        }
                    }
                    layer_norm_batch16(&self.blk_norm, &s.state2[..ch * 2], &mut s.buf2_1[..ch * 2]);
                    linear_batch16(&self.blk_proj, &s.buf2_1[..ch * 2], &mut s.buf2);
                    let out_blk = if side == 0 { &mut s.blk_sb } else { &mut s.blk_bb };
                    for b in 0..count {
                        let dst = &mut out_blk[(start + b) * ch..(start + b + 1) * ch];
                        for d in 0..ch {
                            dst[d] = s.buf2[d][b];
                        }
                    }
                    start += count;
                }
            }

            // 4. Cross-Range Global Pool [mean_sb, mean_bb, std_sb, std_bb]
            let mut w_sb = [0.0f32; NUM_CLASSES_169];
            let mut w_bb = [0.0f32; NUM_CLASSES_169];
            let inv_tm = 1.0 / total_mass.max(1e-12);
            for c in 0..NUM_CLASSES_169 {
                w_sb[c] = sb_norm[c] * m_bb[c] * inv_tm;
                w_bb[c] = bb_norm[c] * m_sb[c] * inv_tm;
            }
            s.pool_in.clear();
            s.pool_in.resize(ch * 4, 0.0);
            for c in 0..NUM_CLASSES_169 {
                let ws = w_sb[c];
                if ws > 0.0 {
                    let e = &s.c_sb[c * ch..(c + 1) * ch];
                    for d in 0..ch {
                        s.pool_in[d] += ws * e[d];
                    }
                }
                let wb = w_bb[c];
                if wb > 0.0 {
                    let e = &s.c_bb[c * ch..(c + 1) * ch];
                    for d in 0..ch {
                        s.pool_in[ch + d] += wb * e[d];
                    }
                }
            }
            for c in 0..NUM_CLASSES_169 {
                let ws = w_sb[c];
                if ws > 0.0 {
                    let e = &s.c_sb[c * ch..(c + 1) * ch];
                    for d in 0..ch {
                        let df = e[d] - s.pool_in[d];
                        s.pool_in[2 * ch + d] += ws * df * df;
                    }
                }
                let wb = w_bb[c];
                if wb > 0.0 {
                    let e = &s.c_bb[c * ch..(c + 1) * ch];
                    for d in 0..ch {
                        let df = e[d] - s.pool_in[ch + d];
                        s.pool_in[3 * ch + d] += wb * df * df;
                    }
                }
            }
            for d in 0..ch {
                s.pool_in[2 * ch + d] = (s.pool_in[2 * ch + d] + 1e-6).sqrt();
                s.pool_in[3 * ch + d] = (s.pool_in[3 * ch + d] + 1e-6).sqrt();
            }
            s.pool_ln.resize(ch * 4, 0.0);
            s.pool_h.resize(ch, 0.0);
            s.pool_ctx.resize(ch, 0.0);
            layer_norm_into(&self.pool_norm, &s.pool_in, &mut s.pool_ln);
            linear_forward(&self.pool_fc1, &s.pool_ln, &mut s.pool_h);
            silu_inplace(&mut s.pool_h);
            linear_forward(&self.pool_fc2, &s.pool_h, &mut s.pool_ctx);

            // 5. 16-Bin Equity-Dominance Transformer + Exact Anti-Symmetric Strategic Transfer
            s.tokens.resize(n_tok * ch, 0.0);
            let mut bin_mass_sb = vec![0.0f32; nb];
            let mut bin_mass_bb = vec![0.0f32; nb];
            let mut bin_emb = vec![0.0f32; nb * ch];
            let max_b = (nb - 2) as f32;
            for side in 0..2usize {
                let (c_side, eq_side, w_side) = if side == 0 {
                    (&s.c_sb, &eq_sb, &w_sb)
                } else {
                    (&s.c_bb, &eq_bb, &w_bb)
                };
                let bmass = if side == 0 {
                    &mut bin_mass_sb
                } else {
                    &mut bin_mass_bb
                };
                bmass.fill(0.0);
                bin_emb.fill(0.0);
                for c in 0..NUM_CLASSES_169 {
                    let w = w_side[c];
                    if w <= 0.0 {
                        continue;
                    }
                    let pos = eq_to_bin_pos(eq_side[c]);
                    let b0 = pos.floor().clamp(0.0, max_b) as usize;
                    let b1 = b0 + 1;
                    let frac = (pos - b0 as f32).clamp(0.0, 1.0);
                    let w0 = w * (1.0 - frac);
                    let w1 = w * frac;
                    bmass[b0] += w0;
                    bmass[b1] += w1;
                    let src = &c_side[c * ch..(c + 1) * ch];
                    for d in 0..ch {
                        bin_emb[b0 * ch + d] += w0 * src[d];
                        bin_emb[b1 * ch + d] += w1 * src[d];
                    }
                }
                let mean_side = if side == 0 {
                    &s.pool_in[0..ch]
                } else {
                    &s.pool_in[ch..2 * ch]
                };
                let tok_base = side * nb;
                let mut bs = 0usize;
                while bs < nb {
                    let count = (nb - bs).min(B);
                    for d in 0..ch + 2 {
                        s.state2[d] = [0.0; B];
                    }
                    for lane in 0..count {
                        let bi = bs + lane;
                        let m = bmass[bi];
                        if is_v2 {
                            // Safe empty-bin smoothing: prevents isolated empty top-bins (e.g. 0%-reach AA)
                            // from collapsing to an OOD zero vector while preserving exact `valid` & `log_m`!
                            let inv = 1.0 / (m + 1e-5);
                            for d in 0..ch {
                                s.state2[d][lane] = (bin_emb[bi * ch + d] + 1e-5 * mean_side[d]) * inv;
                            }
                            if m > 1e-6 {
                                s.state2[ch + 1][lane] = 1.0;
                            }
                        } else if m > 1e-6 {
                            let inv = 1.0 / m;
                            for d in 0..ch {
                                s.state2[d][lane] = bin_emb[bi * ch + d] * inv;
                            }
                            s.state2[ch + 1][lane] = 1.0;
                        }
                        s.state2[ch][lane] = (m * nb as f32).ln_1p() / 3.0;
                    }
                    linear_batch16(&self.dom.bin_in_proj, &s.state2[..ch + 2], &mut s.buf1);
                    let r_dom: Option<&[f32]> = if active_v3.is_some() {
                        Some(if side == 0 { &s.risk_dom_sb } else { &s.risk_dom_bb })
                    } else {
                        None
                    };
                    for lane in 0..count {
                        let ti = tok_base + bs + lane;
                        let pos_r = &self.dom.bin_pos[ti * ch..(ti + 1) * ch];
                        if let Some(rd) = r_dom {
                            for d in 0..ch {
                                s.tokens[ti * ch + d] = s.buf1[d][lane] + rd[d] + pos_r[d];
                            }
                        } else {
                            for d in 0..ch {
                                s.tokens[ti * ch + d] = s.buf1[d][lane] + pos_r[d];
                            }
                        }
                    }
                    bs += count;
                }
            }

            // Self-Attention over 2*nb tokens
            s.tok_q.resize(n_tok * ch, 0.0);
            s.tok_k.resize(n_tok * ch, 0.0);
            s.tok_v.resize(n_tok * ch, 0.0);
            s.tok_o.clear();
            s.tok_o.resize(n_tok * ch, 0.0);
            let mut st = 0usize;
            while st < n_tok {
                let count = (n_tok - st).min(B);
                for d in 0..ch {
                    for b in 0..count {
                        s.state[d][b] = s.tokens[(st + b) * ch + d];
                    }
                    for b in count..B {
                        s.state[d][b] = 0.0;
                    }
                }
                layer_norm_batch16(&self.dom.attn_norm, &s.state, &mut s.buf1);
                linear_batch16(&self.dom.q_proj, &s.buf1, &mut s.buf2);
                for b in 0..count {
                    for d in 0..ch {
                        s.tok_q[(st + b) * ch + d] = s.buf2[d][b];
                    }
                }
                linear_batch16(&self.dom.k_proj, &s.buf1, &mut s.buf2);
                for b in 0..count {
                    for d in 0..ch {
                        s.tok_k[(st + b) * ch + d] = s.buf2[d][b];
                    }
                }
                linear_batch16(&self.dom.v_proj, &s.buf1, &mut s.buf2);
                for b in 0..count {
                    for d in 0..ch {
                        s.tok_v[(st + b) * ch + d] = s.buf2[d][b];
                    }
                }
                st += count;
            }
            let scale = 1.0 / (dh as f32).sqrt();
            let rel_stride = 2 * nb - 1;
            let mut scores = [0.0f32; 64];
            for h in 0..nh {
                let h_off = h * dh;
                let rb_h = &self.dom.rel_bias[h * 4 * rel_stride..(h + 1) * 4 * rel_stride];
                for i in 0..n_tok {
                    let qi = &s.tok_q[i * ch + h_off..i * ch + h_off + dh];
                    let li = i / nb;
                    let bi = i % nb;
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..n_tok {
                        let kj = &s.tok_k[j * ch + h_off..j * ch + h_off + dh];
                        let lj = j / nb;
                        let bj = j % nb;
                        let pair = li * 2 + lj;
                        let diff_idx = bi + nb - 1 - bj;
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
                    let dst = &mut s.tok_o[i * ch + h_off..i * ch + h_off + dh];
                    for j in 0..n_tok {
                        let a = (scores[j] - max_s).exp();
                        denom += a;
                        let vj = &s.tok_v[j * ch + h_off..j * ch + h_off + dh];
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
            st = 0;
            while st < n_tok {
                let count = (n_tok - st).min(B);
                for d in 0..ch {
                    for b in 0..count {
                        s.state[d][b] = s.tok_o[(st + b) * ch + d];
                    }
                    for b in count..B {
                        s.state[d][b] = 0.0;
                    }
                }
                linear_batch16(&self.dom.o_proj, &s.state, &mut s.buf1);
                for d in 0..ch {
                    for b in 0..count {
                        let v = s.tokens[(st + b) * ch + d] + s.buf1[d][b];
                        s.tokens[(st + b) * ch + d] = v;
                        s.state[d][b] = v;
                    }
                    for b in count..B {
                        s.state[d][b] = 0.0;
                    }
                }
                layer_norm_batch16(&self.dom.ffn_norm, &s.state, &mut s.buf1);
                linear_batch16(&self.dom.ffn_fc1, &s.buf1, &mut s.ffn_buf);
                silu_batch16(&mut s.ffn_buf);
                linear_batch16(&self.dom.ffn_fc2, &s.ffn_buf, &mut s.buf2);
                for b in 0..count {
                    for d in 0..ch {
                        s.tokens[(st + b) * ch + d] += s.buf2[d][b];
                    }
                }
                st += count;
            }

            // Continuous readout + Anti-Symmetric Strategic Transfer
            let curve_sb = &s.tokens[..nb * ch];
            let curve_bb = &s.tokens[nb * ch..];
            for side in 0..2usize {
                let (eq_side, own_c, opp_c) = if side == 0 {
                    (&eq_sb, curve_sb, curve_bb)
                } else {
                    (&eq_bb, curve_bb, curve_sb)
                };
                let mut si = 0usize;
                while si < NUM_CLASSES_169 {
                    let count = (NUM_CLASSES_169 - si).min(B);
                    for d in 0..ch * 2 {
                        s.state2[d] = [0.0; B];
                    }
                    for lane in 0..count {
                        let pos = eq_to_bin_pos(eq_side[si + lane]);
                        let b0 = pos.floor().clamp(0.0, max_b) as usize;
                        let b1 = b0 + 1;
                        let f = (pos - b0 as f32).clamp(0.0, 1.0);
                        let w0 = 1.0 - f;
                        for d in 0..ch {
                            s.state2[d][lane] = own_c[b0 * ch + d] * w0 + own_c[b1 * ch + d] * f;
                            s.state2[ch + d][lane] =
                                opp_c[b0 * ch + d] * w0 + opp_c[b1 * ch + d] * f;
                        }
                    }
                    layer_norm_batch16(&self.dom.read_norm, &s.state2[..ch * 2], &mut s.buf2_1[..ch * 2]);
                    linear_batch16(&self.dom.read_proj, &s.buf2_1[..ch * 2], &mut s.buf2);
                    let out_dom = if side == 0 { &mut s.dom_sb } else { &mut s.dom_bb };
                    for lane in 0..count {
                        for d in 0..ch {
                            out_dom[(si + lane) * ch + d] = s.buf2[d][lane];
                        }
                    }
                    si += count;
                }
            }

            let r_dim = self.transfer_rank;
            let mut uo = vec![0.0f32; nb * r_dim];
            let mut vi = vec![0.0f32; nb * r_dim];
            for bi in 0..nb {
                linear_forward(
                    &self.dom.transfer_u,
                    &curve_sb[bi * ch..(bi + 1) * ch],
                    &mut uo[bi * r_dim..(bi + 1) * r_dim],
                );
                linear_forward(
                    &self.dom.transfer_v,
                    &curve_bb[bi * ch..(bi + 1) * ch],
                    &mut vi[bi * r_dim..(bi + 1) * r_dim],
                );
            }
            let scale_t = 1.0 / (r_dim as f32).sqrt();
            let mut t_bin_sb = vec![0.0f32; nb];
            let mut t_bin_bb = vec![0.0f32; nb];
            for i in 0..nb {
                let ui = &uo[i * r_dim..(i + 1) * r_dim];
                let ms_i = bin_mass_sb[i];
                let mut acc = 0.0f32;
                for j in 0..nb {
                    let vj = &vi[j * r_dim..(j + 1) * r_dim];
                    let mut dot = 0.0f32;
                    for r in 0..r_dim {
                        dot += ui[r] * vj[r];
                    }
                    let tij = dot * scale_t;
                    acc += tij * bin_mass_bb[j];
                    t_bin_bb[j] -= tij * ms_i;
                }
                t_bin_sb[i] = acc;
            }
            let mut t_sb = [0.0f32; NUM_CLASSES_169];
            let mut t_bb = [0.0f32; NUM_CLASSES_169];
            let (nz_sb, nz_bb) = if let Some((_, ta, ref r_sb, ref r_bb)) = active_v3 {
                let mut o1 = [0.0f32; 1];
                let mut o2 = [0.0f32; 1];
                linear_forward(&ta.nzs_transfer_sb, r_sb, &mut o1);
                linear_forward(&ta.nzs_transfer_bb, r_bb, &mut o2);
                (o1[0], o2[0])
            } else {
                (0.0, 0.0)
            };
            for c in 0..NUM_CLASSES_169 {
                let ps = eq_to_bin_pos(eq_sb[c]);
                let b0 = ps.floor().clamp(0.0, max_b) as usize;
                let fs = (ps - b0 as f32).clamp(0.0, 1.0);
                t_sb[c] = t_bin_sb[b0] * (1.0 - fs) + t_bin_sb[b0 + 1] * fs + nz_sb;

                let pb = eq_to_bin_pos(eq_bb[c]);
                let b0 = pb.floor().clamp(0.0, max_b) as usize;
                let fb = (pb - b0 as f32).clamp(0.0, 1.0);
                t_bb[c] = t_bin_bb[b0] * (1.0 - fb) + t_bin_bb[b0 + 1] * fb + nz_bb;
            }

            // 6. Round 2 AdaLN Decoder + EQR / SmoothSPR + Optional PDRPFVN3-ICM Warp & PKO Head
            linear_forward(&self.dec_block.ada, &s.ctx_silu, &mut s.ada_mod);

            for side in 0..2usize {
                let (eq_side, t_side, out_pred) = if side == 0 {
                    (&eq_sb, &t_sb, &mut pred_sb)
                } else {
                    (&eq_bb, &t_bb, &mut pred_bb)
                };
                let r_dec: Option<&[f32]> = if active_v3.is_some() {
                    Some(if side == 0 { &s.risk_dec_sb } else { &s.risk_dec_bb })
                } else {
                    None
                };
                let (ac_side, dko_side, s_ko) = if let Some((hc, ta, _, _)) = &active_v3 {
                    let is_oop = side == 1;
                    let c_ko = if ta.c_ko_raw > 20.0 {
                        ta.c_ko_raw
                    } else {
                        ta.c_ko_raw.exp().ln_1p()
                    } + 0.1;
                    (
                        hc.alpha_ceil(is_oop) as f32,
                        hc.delta_ko_raw(is_oop) as f32,
                        spr / (spr + c_ko),
                    )
                } else {
                    (1.0, 0.0, 0.0)
                };
                let mut start = 0usize;
                while start < NUM_CLASSES_169 {
                    let count = (NUM_CLASSES_169 - start).min(B);
                    let (c_emb, blk, dom) = if side == 0 {
                        (&s.c_sb, &s.blk_sb, &s.dom_sb)
                    } else {
                        (&s.c_bb, &s.blk_bb, &s.dom_bb)
                    };
                    for d in 0..ch {
                        let pc = s.pool_ctx[d];
                        for b in 0..count {
                            let k = (start + b) * ch + d;
                            s.state[d][b] = c_emb[k] + blk[k] + dom[k] + pc;
                        }
                        for b in count..B {
                            s.state[d][b] = 0.0;
                        }
                    }
                    layer_norm_batch16(&self.dec_block.norm1, &s.state, &mut s.buf1);
                    for d in 0..ch {
                        let (d_sh, d_sc) = r_dec.map_or((0.0, 0.0), |rd| (rd[d], rd[ch + d]));
                        let sc = 1.0 + s.ada_mod[ch + d] + d_sc;
                        let sh = s.ada_mod[d] + d_sh;
                        for b in 0..B {
                            s.buf1[d][b] = s.buf1[d][b] * sc + sh;
                        }
                    }
                    linear_batch16(&self.dec_block.fc1, &s.buf1, &mut s.buf2);
                    silu_batch16(&mut s.buf2);
                    layer_norm_batch16(&self.dec_block.norm2, &s.buf2, &mut s.buf1);
                    linear_batch16(&self.dec_block.fc2, &s.buf1, &mut s.buf2);
                    for d in 0..ch {
                        let d_gt = r_dec.map_or(0.0, |rd| rd[2 * ch + d]);
                        let gt = 1.0 + s.ada_mod[2 * ch + d] + d_gt;
                        for b in 0..B {
                            s.state[d][b] += gt * s.buf2[d][b];
                        }
                    }
                    layer_norm_batch16(&self.out_norm, &s.state, &mut s.buf1);
                    let mut ko_p = [0.0f32; B];
                    if dko_side > 0.0 {
                        if let Some((_, ta, _, _)) = &active_v3 {
                            let wk = &ta.ko_head.weight[..ch];
                            let mut zk = [ta.ko_head.bias[0]; B];
                            for j in 0..ch {
                                let wj = wk[j];
                                let xj = &s.buf1[j];
                                for b in 0..B {
                                    zk[b] += wj * xj[b];
                                }
                            }
                            for b in 0..count {
                                ko_p[b] = 1.0 / (1.0 + (-zk[b]).exp());
                            }
                        }
                    }
                    if is_v2 {
                        let mut acc = [0.0f32; B];
                        for m in 0..6usize {
                            let bm = spr_basis[m];
                            let wm = &self.out_proj.weight[m * ch..(m + 1) * ch];
                            let bias_m = self.out_proj.bias[m];
                            let mut am = [bias_m; B];
                            for j in 0..ch {
                                let wmj = wm[j];
                                let xj = &s.buf1[j];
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
                            let x = eq_side[c] + acc[b] + spr_gate * t_side[c];
                            if active_v3.is_some() {
                                let z = 20.0 * (x - 1.0);
                                let sp = if z > 20.0 { z } else { z.exp().ln_1p() } * 0.05;
                                let mut v = x + (ac_side - 1.0) * sp;
                                if dko_side > 0.0 {
                                    v += dko_side * eq_side[c] * ko_p[b] * s_ko;
                                }
                                out_pred[c] = v;
                            } else {
                                out_pred[c] = x;
                            }
                        }
                    } else {
                        let w0 = &self.out_proj.weight[0..ch];
                        let w1 = &self.out_proj.weight[ch..2 * ch];
                        let b0 = self.out_proj.bias[0];
                        let b1 = self.out_proj.bias[1];
                        let mut alpha = [b0; B];
                        let mut beta = [b1; B];
                        for j in 0..ch {
                            let wj0 = w0[j];
                            let wj1 = w1[j];
                            let xj = &s.buf1[j];
                            for b in 0..B {
                                alpha[b] += wj0 * xj[b];
                                beta[b] += wj1 * xj[b];
                            }
                        }
                        for b in 0..count {
                            let c = start + b;
                            let eqv = eq_side[c];
                            out_pred[c] = eqv + spr_gate * (t_side[c] + eqv * alpha[b] + beta[b]);
                        }
                    }
                    start += count;
                }
            }
        });

        (pred_sb, pred_bb, m_bb, m_sb, total_mass)
    }

    /// Evaluate exact `conv(Gamma)`-projected conditional normalized utilities `(cond_sb [IP], cond_bb [OOP])`
    /// under any unified `HuUtilityCurve` (`PDRPFVN3-ICM`).
    ///
    /// - When `curve.is_chipev`: reduces identically to `evaluate_cond_ev_both`!
    /// - Strictly independently affine-invariant AND guarantees `(E[u_OOP], E[u_IP]) in conv(Gamma)`
    ///   so `mtt_preflop.rs` conserves global prize pool to `< 1e-12`!
    pub fn evaluate_cond_ev_both_with_hu_curve(
        &self,
        pot: u32,
        eff_stack: u32,
        can_donk: bool,
        sb_reach: &[f32; NUM_CLASSES_169],
        bb_reach: &[f32; NUM_CLASSES_169],
        curve: &HuUtilityCurve,
    ) -> ([f32; NUM_CLASSES_169], [f32; NUM_CLASSES_169]) {
        if curve.is_flat_oop() && curve.is_flat_ip() {
            return ([0.0; NUM_CLASSES_169], [0.0; NUM_CLASSES_169]);
        }
        if curve.is_chipev || self.icm_v3.is_none() {
            let (mut pred_sb, mut pred_bb) =
                self.evaluate_cond_ev_both(pot, eff_stack, can_donk, sb_reach, bb_reach);
            if curve.is_flat_oop() {
                pred_bb = [0.0; NUM_CLASSES_169];
            }
            if curve.is_flat_ip() {
                pred_sb = [0.0; NUM_CLASSES_169];
            }
            return (pred_sb, pred_bb);
        }
        let (sb_norm, _) = normalize_reach_169(sb_reach);
        let (bb_norm, _) = normalize_reach_169(bb_reach);
        let (mut pred_sb, mut pred_bb, m_bb, m_sb, total_mass) =
            self.forward_raw_cond_ev_ex(pot, eff_stack, can_donk, &sb_norm, &bb_norm, Some(curve));
        if curve.is_flat_oop() {
            pred_bb = [0.0; NUM_CLASSES_169];
        }
        if curve.is_flat_ip() {
            pred_sb = [0.0; NUM_CLASSES_169];
        }
        if total_mass <= 1e-12 {
            return (pred_sb, pred_bb);
        }
        let mut w_sb = [0.0f32; NUM_CLASSES_169];
        let mut w_bb = [0.0f32; NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            w_sb[c] = sb_norm[c] * m_bb[c];
            w_bb[c] = bb_norm[c] * m_sb[c];
        }
        // OOP = BB, IP = SB!
        curve.project_combos_to_conv_gamma(&mut pred_bb, &mut pred_sb, &w_bb, &w_sb, total_mass);
        if curve.is_flat_oop() {
            pred_bb = [0.0; NUM_CLASSES_169];
        }
        if curve.is_flat_ip() {
            pred_sb = [0.0; NUM_CLASSES_169];
        }
        (pred_sb, pred_bb)
    }

    /// Evaluate exact box-constrained zero-sum conditional pot-fraction EVs `(cond_sb, cond_bb)`
    /// in `[0, 1 + spr]`.
    pub fn evaluate_cond_ev_both(
        &self,
        pot: u32,
        eff_stack: u32,
        can_donk: bool,
        sb_reach: &[f32; NUM_CLASSES_169],
        bb_reach: &[f32; NUM_CLASSES_169],
    ) -> ([f32; NUM_CLASSES_169], [f32; NUM_CLASSES_169]) {
        let (sb_norm, _) = normalize_reach_169(sb_reach);
        let (bb_norm, _) = normalize_reach_169(bb_reach);
        let (mut pred_sb, mut pred_bb, m_bb, m_sb, total_mass) =
            self.forward_raw_cond_ev(pot, eff_stack, can_donk, &sb_norm, &bb_norm);
        if total_mass <= 1e-12 {
            return (pred_sb, pred_bb);
        }
        let spr = eff_stack as f32 / pot.max(1) as f32;
        let max_cond = 1.0 + spr;

        // Exact box-constrained zero-sum shift (f64 accumulation for exact 1e-7 precision)
        let mut ev_sum = 0.0f64;
        let mut tm_f64 = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            ev_sum += sb_norm[c] as f64 * m_bb[c] as f64 * pred_sb[c] as f64
                + bb_norm[c] as f64 * m_sb[c] as f64 * pred_bb[c] as f64;
            tm_f64 += sb_norm[c] as f64 * m_bb[c] as f64;
        }
        let mut shift = (0.5 * (ev_sum - tm_f64) / tm_f64.max(1e-12)) as f32;
        let mut any_clipped = false;
        for c in 0..NUM_CLASSES_169 {
            if sb_norm[c] > 0.0 {
                let v = pred_sb[c] - shift;
                if v < 0.0 || v > max_cond {
                    any_clipped = true;
                    break;
                }
            }
            if bb_norm[c] > 0.0 {
                let v = pred_bb[c] - shift;
                if v < 0.0 || v > max_cond {
                    any_clipped = true;
                    break;
                }
            }
        }
        if any_clipped {
            let eval_clamped = |d: f32| -> f32 {
                let mut acc = 0.0f32;
                for c in 0..NUM_CLASSES_169 {
                    if sb_norm[c] > 0.0 {
                        acc += sb_norm[c] * m_bb[c] * (pred_sb[c] - d).clamp(0.0, max_cond);
                    }
                    if bb_norm[c] > 0.0 {
                        acc += bb_norm[c] * m_sb[c] * (pred_bb[c] - d).clamp(0.0, max_cond);
                    }
                }
                acc
            };
            let mut lo = shift - 0.5;
            let mut hi = shift + 0.5;
            for _ in 0..8 {
                if eval_clamped(lo) >= total_mass {
                    break;
                }
                lo -= hi - lo;
            }
            for _ in 0..8 {
                if eval_clamped(hi) <= total_mass {
                    break;
                }
                hi += hi - lo;
            }
            for _ in 0..20 {
                let mid = 0.5 * (lo + hi);
                if eval_clamped(mid) > total_mass {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            shift = 0.5 * (lo + hi);
        }
        for c in 0..NUM_CLASSES_169 {
            pred_sb[c] = (pred_sb[c] - shift).clamp(0.0, max_cond);
            pred_bb[c] = (pred_bb[c] - shift).clamp(0.0, max_cond);
        }
        (pred_sb, pred_bb)
    }

    /// Evaluate exact unnormalized 169-class CFR counterfactual values `(cfv_sb, cfv_bb)` using
    /// precomputed conditional EVs `(cond_sb, cond_bb)` (in pot units) weighted by current opponent
    /// reaches `(sb_reach, bb_reach)`.
    #[inline]
    pub fn cfv_from_cond_ev(
        pot: u32,
        sb_commit: u32,
        bb_commit: u32,
        cond_sb: &[f32; NUM_CLASSES_169],
        cond_bb: &[f32; NUM_CLASSES_169],
        sb_reach: &[f32; NUM_CLASSES_169],
        bb_reach: &[f32; NUM_CLASSES_169],
    ) -> ([f32; NUM_CLASSES_169], [f32; NUM_CLASSES_169]) {
        let pw = preflop_pair_weights_169();
        let pot_f = pot as f32;
        let sb_c = sb_commit as f32;
        let bb_c = bb_commit as f32;
        let mut cfv_sb = [0.0f32; NUM_CLASSES_169];
        let mut cfv_bb = [0.0f32; NUM_CLASSES_169];
        for a in 0..NUM_CLASSES_169 {
            let row = a * NUM_CLASSES_169;
            let mut m_opp = 0.0f32;
            for b in 0..NUM_CLASSES_169 {
                let r = bb_reach[b];
                if r > 0.0 {
                    m_opp += pw[row + b] * r;
                }
            }
            cfv_sb[a] = m_opp * (pot_f * cond_sb[a] - sb_c);
        }
        for b in 0..NUM_CLASSES_169 {
            let row = b * NUM_CLASSES_169;
            let mut m_opp = 0.0f32;
            for a in 0..NUM_CLASSES_169 {
                let r = sb_reach[a];
                if r > 0.0 {
                    m_opp += pw[row + a] * r;
                }
            }
            cfv_bb[b] = m_opp * (pot_f * cond_bb[b] - bb_c);
        }
        (cfv_sb, cfv_bb)
    }

    /// Evaluate exact unnormalized 169-class CFR counterfactual values `(cfv_sb, cfv_bb)` matching
    /// `FlopVnetTerminalCache::eval_flop_terminal_both` and `eval_terminal_cfv` scale identically!
    pub fn evaluate_cfv_both(
        &self,
        pot: u32,
        sb_commit: u32,
        bb_commit: u32,
        eff_stack: u32,
        can_donk: bool,
        sb_reach: &[f32; NUM_CLASSES_169],
        bb_reach: &[f32; NUM_CLASSES_169],
    ) -> ([f32; NUM_CLASSES_169], [f32; NUM_CLASSES_169]) {
        let (cond_sb, cond_bb) =
            self.evaluate_cond_ev_both(pot, eff_stack, can_donk, sb_reach, bb_reach);
        Self::cfv_from_cond_ev(pot, sb_commit, bb_commit, &cond_sb, &cond_bb, sb_reach, bb_reach)
    }
}

#[derive(Debug, Clone, Copy)]
struct SplitMix(u64);

impl SplitMix {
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
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn sample_log_uniform_spr(rng: &mut SplitMix, lo: f32, hi: f32) -> (u32, u32) {
    let spr = (lo.ln() + rng.next_f32() * (hi.ln() - lo.ln())).exp();
    let pot = 1000u32;
    let eff = ((pot as f32) * spr).round().clamp(1.0, 200_000.0) as u32;
    (pot, eff)
}

fn sample_synthetic_poker_range(rng: &mut SplitMix, style: u32) -> [f32; NUM_CLASSES_169] {
    let mut r = [0.0f32; NUM_CLASSES_169];
    match style % 5 {
        0 => {
            // Linear top-p% range with smooth edge
            let cutoff = 0.05 + rng.next_f32() * 0.85;
            let width = 0.03 + rng.next_f32() * 0.12;
            for c in 0..NUM_CLASSES_169 {
                let s = class169_from_index(c).hunl_strength();
                let z = (s - cutoff) / width;
                r[c] = (1.0 / (1.0 + (-z).exp())).max(0.0);
            }
        }
        1 => {
            // Polarized value + blocker/suited bluffs (3-bet / 4-bet / 5-bet style)
            let val_thr = 0.55 + rng.next_f32() * 0.35;
            let bluff_lo = 0.25 + rng.next_f32() * 0.25;
            let bluff_w = 0.15 + rng.next_f32() * 0.65;
            for c in 0..NUM_CLASSES_169 {
                let h = class169_from_index(c);
                let s = h.hunl_strength();
                let v = 1.0 / (1.0 + (-(s - val_thr) / 0.04).exp());
                let bl = if s >= bluff_lo && s < val_thr {
                    h.polar_bluff_affinity() * bluff_w
                } else {
                    0.0
                };
                r[c] = (v + bl).clamp(0.0, 1.0);
            }
        }
        2 => {
            // Capped / condensed calling range (defend vs open or vs 3-bet)
            let lo = 0.12 + rng.next_f32() * 0.45;
            let hi = (lo + 0.15 + rng.next_f32() * 0.45).min(0.96);
            let top_trap = rng.next_f32() * 0.35;
            for c in 0..NUM_CLASSES_169 {
                let s = class169_from_index(c).hunl_strength();
                let p_lo = 1.0 / (1.0 + (-(s - lo) / 0.05).exp());
                let p_hi = 1.0 / (1.0 + ((s - hi) / 0.05).exp());
                r[c] = (p_lo * (p_hi + (1.0 - p_hi) * top_trap)).clamp(0.0, 1.0);
            }
        }
        3 => {
            // Adversarial / Gadget-Game extreme sparse or skewed range
            let mode = rng.next_u64() % 4;
            if mode == 0 {
                // Full ATC
                r.fill(1.0);
            } else if mode == 1 {
                // Sparse subset of 3..35 hands
                let k = 3 + (rng.next_u64() as usize % 33);
                for _ in 0..k {
                    let idx = rng.next_u64() as usize % NUM_CLASSES_169;
                    r[idx] = 0.2 + 0.8 * rng.next_f32();
                }
            } else if mode == 2 {
                // Ultra-polar AA/KK/AK + random rags
                for c in 0..NUM_CLASSES_169 {
                    let s = class169_from_index(c).hunl_strength();
                    if s > 0.86 || (rng.next_f32() < 0.08) {
                        r[c] = 0.3 + 0.7 * rng.next_f32();
                    }
                }
            } else {
                // Pure suited / pairs / connectors
                let kind = rng.next_u64() % 3;
                for c in 0..NUM_CLASSES_169 {
                    let h = class169_from_index(c);
                    let keep = match kind {
                        0 => h.is_pair() || h.suited,
                        1 => h.high >= 8,
                        _ => h.suited && h.high.saturating_sub(h.low) <= 3,
                    };
                    if keep {
                        r[c] = 0.2 + 0.8 * rng.next_f32();
                    }
                }
            }
        }
        _ => {
            // Continuous softmax / Dirichlet-like temperature range
            let temp = 0.35 + rng.next_f32() * 3.0;
            for c in 0..NUM_CLASSES_169 {
                let z = rng.next_normal() * temp;
                r[c] = z.clamp(-6.0, 6.0).exp();
            }
        }
    }
    // Mild random perturbation
    let jitter = rng.next_f32() * 0.35;
    if jitter > 0.05 {
        for v in &mut r {
            let mult = (jitter * rng.next_normal()).clamp(-1.5, 1.5).exp();
            *v = (*v * mult).max(0.0);
        }
    }
    let sum: f32 = r.iter().sum();
    if sum <= 1e-8 {
        r.fill(1.0);
    }
    r
}

fn sample_preflop_tree_spot(
    rng: &mut SplitMix,
    bp: Option<&PreflopBlueprint>,
) -> (u32, u32, bool, [f32; NUM_CLASSES_169], [f32; NUM_CLASSES_169]) {
    let mut state = HunlState::new_hand(HUNL_SMALL_BLIND, HUNL_BIG_BLIND, HUNL_DEFAULT_STACK);
    let mut sb_r = [1.0f32; NUM_CLASSES_169];
    let mut bb_r = [1.0f32; NUM_CLASSES_169];
    let mut prefix = String::new();

    let deck = Card::deck();
    let mut rep = [(deck[0], deck[1]); NUM_CLASSES_169];
    let mut seen = [false; NUM_CLASSES_169];
    for i in 0..deck.len() {
        for j in (i + 1)..deck.len() {
            let ci = class169_from_cards(deck[i], deck[j]);
            if !seen[ci] {
                seen[ci] = true;
                rep[ci] = (deck[i], deck[j]);
            }
        }
    }

    // Walk a random preflop sequence (including off-tree 2.5x/3.5x/5.0x sizings!) until flop call
    let target_raises = match rng.next_u64() % 10 {
        0 => 0,     // Limp
        1..=2 => 1, // SRP
        3..=5 => 2, // 3BP
        6..=7 => 3, // 4BP
        _ => 4,     // 5BP (20% explicit coverage including deep/shallow 5-bets!)
    };

    for step in 0..6 {
        let actor = state.to_act;
        let max_to = state.max_street_commit(actor);
        let min_r = state.min_bet_or_raise_to();
        let opp_c = state.street_commit(actor.other());
        let act = if step == 0 {
            if target_raises == 0 {
                HunlAction::Call
            } else {
                let open_szs = [200u32, 225, 250, 300, 350, 400, 500];
                let sz = open_szs[rng.next_u64() as usize % open_szs.len()];
                state.clamp_action(HunlAction::BetTo(sz))
            }
        } else if step == 1 && target_raises == 0 {
            HunlAction::Check
        } else if (state.raises_this_street as usize) < target_raises && state.stack(actor) > state.to_call() {
            let mult = match state.raises_this_street {
                1 => 2.2 + rng.next_f32() * 3.8, // 2.2x .. 6.0x 3-bets!
                2 => 2.0 + rng.next_f32() * 1.4, // 2.0x .. 3.4x 4-bets!
                _ => 1.8 + rng.next_f32() * 3.8, // 1.8x .. 5.6x 5-bets (covers b4500..b15000)!
            };
            let r_to = ((opp_c as f32 * mult).round() as u32)
                .max(min_r)
                .min(max_to.saturating_sub(200).max(min_r));
            if r_to >= max_to {
                HunlAction::Call
            } else {
                state.clamp_action(HunlAction::BetTo(r_to))
            }
        } else {
            if state.to_call() == 0 {
                HunlAction::Check
            } else {
                HunlAction::Call
            }
        };

        // Update actor's 169-class reach using blueprint/heuristic + noise so intermediate CFR iterates are covered
        let use_bp = bp.filter(|_| rng.next_f32() < 0.70);
        let temper = 0.02 + rng.next_f32() * 0.15;
        let target_r = match actor {
            Seat::Sb => &mut sb_r,
            Seat::Bb => &mut bb_r,
        };
        let mut tot = 0.0f32;
        for c in 0..NUM_CLASSES_169 {
            let (c1, c2) = rep[c];
            let dec = preflop_strategy_with_blueprint(&state, &prefix, c1, c2, use_bp);
            let p = dec.prob_of(act);
            let w = (1.0 - temper) * p + temper;
            target_r[c] *= w;
            tot += target_r[c];
        }
        if tot <= 1e-6 {
            target_r.fill(1.0);
        }
        prefix.push_str(&act.to_slumbot_incr());
        let closed = state.apply_action(act).unwrap_or(true);
        if closed || state.street != crate::state::HandStreet::Preflop {
            break;
        }
    }

    // Mild random perturbation on final ranges (+ optional AA/KK/QQ/AK trap/cap variation)
    if rng.next_f32() < 0.70 {
        let j = 0.15 + rng.next_f32() * 0.45;
        for c in 0..NUM_CLASSES_169 {
            sb_r[c] *= (j * rng.next_normal()).clamp(-1.8, 1.8).exp();
            bb_r[c] *= (j * rng.next_normal()).clamp(-1.8, 1.8).exp();
        }
    }
    let eff = state.sb_stack.min(state.bb_stack).max(50);
    let pot = state.pot.max(200);
    (pot, eff, state.can_donk, sb_r, bb_r)
}

/// Generate `num_samples` EXACT 1,755-Flop-integrated preflop training samples (`PDRPFDS2`) using
/// a trained Stage-3B `Flop-Root` ValueNet (`street_tag == 30`), with exact `can_donk` labels
/// and explicit zero/low-reach `AA/KK/QQ/AK` counterfactual coverage across all 5 SPR strata!
pub fn generate_preflop_flop_avg_dataset(
    flop_root_eval: Arc<dyn LeafValueEvaluator>,
    blueprint: Option<&PreflopBlueprint>,
    num_samples: usize,
    seed: u64,
    out_path: &Path,
    log_interval: usize,
) -> Result<(), String> {
    let started = Instant::now();
    // Exact 20,000-board 169x169 all-in equity table (deterministic across shards!)
    let eq_table = compute_preflop_equity_table(20_000, 2026_1226);
    let cache = FlopVnetTerminalCache::new();
    let all_1755: Vec<usize> = (0..cache.flops.len()).collect();

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file = File::create(out_path)
        .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDRPFDS2_MAGIC)
        .map_err(|e| format!("write magic failed: {e}"))?;
    w.write_all(&2u32.to_le_bytes())
        .map_err(|e| format!("write version failed: {e}"))?;
    w.write_all(&(num_samples as u64).to_le_bytes())
        .map_err(|e| format!("write count failed: {e}"))?;
    write_f32_slice(&mut w, &eq_table.equity)?;

    let mut rng = SplitMix::new(seed);
    let mut max_zs_err = 0.0f32;
    let mut written = 0usize;
    let mut source_groups: Vec<u64> = Vec::with_capacity(num_samples);

    // 5-stratum SPR sampler ensuring dense coverage of 5BP/4BP/3BP/SRP/Limp
    let sample_stratified_spr = |rng: &mut SplitMix, idx: usize| -> (u32, u32) {
        let (lo, hi) = match idx % 5 {
            0 => (0.06f32, 1.50f32),
            1 => (1.50f32, 5.50f32),
            2 => (5.50f32, 16.0f32),
            3 => (16.0f32, 52.0f32),
            _ => (52.0f32, 110.0f32),
        };
        sample_log_uniform_spr(rng, lo, hi)
    };

    while written < num_samples {
        let regime = rng.next_f32();
        let (pot, eff, can_donk_pf, mut sb_raw, mut bb_raw) = if regime < 0.35 {
            sample_preflop_tree_spot(&mut rng, blueprint)
        } else if regime < 0.55 {
            let (p, e) = sample_stratified_spr(&mut rng, written);
            let cd = (rng.next_u64() & 1) == 1;
            let s1 = rng.next_u64() as u32 % 3;
            let s2 = rng.next_u64() as u32 % 3;
            (
                p,
                e,
                cd,
                sample_synthetic_poker_range(&mut rng, s1),
                sample_synthetic_poker_range(&mut rng, s2),
            )
        } else if regime < 0.75 {
            // Explicit Capped / Low-Reach AA/KK/QQ/AK Counterfactual regime (eliminates 0%-reach cliff!)
            let (p, e) = sample_stratified_spr(&mut rng, written);
            let cd = (rng.next_u64() & 1) == 1;
            let s1 = rng.next_u64() as u32 % 3;
            let s2 = rng.next_u64() as u32 % 3;
            let mut r1 = sample_synthetic_poker_range(&mut rng, s1);
            let mut r2 = sample_synthetic_poker_range(&mut rng, s2);
            // Premium classes: AA(12), KK(11), QQ(10), JJ(9), AKs(90), AKo(168)
            let prems = [12usize, 11, 10, 9, 90, 168];
            let cap_side = rng.next_u64() % 3; // 0=SB capped, 1=BB capped, 2=both capped/low-trap
            let scale = if rng.next_f32() < 0.60 { 0.0 } else { 0.005 + 0.04 * rng.next_f32() };
            for &pc in &prems {
                if rng.next_f32() < 0.75 {
                    if cap_side == 0 || cap_side == 2 { r1[pc] *= scale; }
                    if cap_side == 1 || cap_side == 2 { r2[pc] *= scale; }
                }
            }
            (p, e, cd, r1, r2)
        } else if regime < 0.90 {
            let (p, e) = sample_stratified_spr(&mut rng, written);
            let cd = (rng.next_u64() & 1) == 1;
            let s1 = if rng.next_f32() < 0.7 { 3 } else { rng.next_u64() as u32 % 3 };
            let s2 = if rng.next_f32() < 0.7 { 3 } else { rng.next_u64() as u32 % 3 };
            (
                p,
                e,
                cd,
                sample_synthetic_poker_range(&mut rng, s1),
                sample_synthetic_poker_range(&mut rng, s2),
            )
        } else {
            let (p, e) = sample_stratified_spr(&mut rng, written);
            let cd = (rng.next_u64() & 1) == 1;
            (
                p,
                e,
                cd,
                sample_synthetic_poker_range(&mut rng, 4),
                sample_synthetic_poker_range(&mut rng, 4),
            )
        };
        if sb_raw.iter().copied().sum::<f32>() <= 1e-8 { sb_raw.fill(1.0); }
        if bb_raw.iter().copied().sum::<f32>() <= 1e-8 { bb_raw.fill(1.0); }

        let (sb_norm, _) = normalize_reach_169(&sb_raw);
        let (bb_norm, _) = normalize_reach_169(&bb_raw);
        let (eq_sb, eq_bb, m_bb, m_sb, total_mass) =
            compute_preflop_exact_eq_and_mass(&eq_table.equity, &sb_norm, &bb_norm);
        if total_mass <= 1e-6 {
            continue;
        }

        // Normalize pot to 1000 while preserving exact SPR and exact `can_donk_pf`!
        let pot_eval = 1000u32;
        let eff_eval = ((eff as f64 / pot.max(1) as f64) * pot_eval as f64)
            .round()
            .clamp(0.0, 200_000.0) as u32;
        let (sb_cfv, bb_cfv) = cache.eval_flop_terminal_both(
            flop_root_eval.as_ref(),
            pot_eval,
            0,
            0,
            eff_eval,
            can_donk_pf,
            &sb_norm,
            &bb_norm,
            &all_1755,
        )?;

        let spr = eff_eval as f32 / pot_eval as f32;
        let max_cond = 1.0 + spr;
        let mut sb_ev = [0.0f32; NUM_CLASSES_169];
        let mut bb_ev = [0.0f32; NUM_CLASSES_169];
        let mut zs_num = 0.0f32;
        for c in 0..NUM_CLASSES_169 {
            sb_ev[c] = if m_bb[c] > 1e-12 {
                (sb_cfv[c] / (pot_eval as f32 * m_bb[c])).clamp(0.0, max_cond)
            } else {
                eq_sb[c]
            };
            bb_ev[c] = if m_sb[c] > 1e-12 {
                (bb_cfv[c] / (pot_eval as f32 * m_sb[c])).clamp(0.0, max_cond)
            } else {
                eq_bb[c]
            };
            zs_num += sb_norm[c] * m_bb[c] * sb_ev[c] + bb_norm[c] * m_sb[c] * bb_ev[c];
        }
        let zs_err = ((zs_num / total_mass) - 1.0).abs();
        if zs_err > max_zs_err {
            max_zs_err = zs_err;
        }

        w.write_all(&pot_eval.to_le_bytes())
            .map_err(|e| format!("write pot failed: {e}"))?;
        w.write_all(&eff_eval.to_le_bytes())
            .map_err(|e| format!("write eff failed: {e}"))?;
        let cd_hdr = [if can_donk_pf { 1u8 } else { 0u8 }, 0u8, 0u8, 0u8];
        w.write_all(&cd_hdr)
            .map_err(|e| format!("write can_donk failed: {e}"))?;
        write_f32_slice(&mut w, &sb_norm)?;
        write_f32_slice(&mut w, &bb_norm)?;
        write_f32_slice(&mut w, &sb_ev)?;
        write_f32_slice(&mut w, &bb_ev)?;
        write_f32_slice(&mut w, &eq_sb)?;
        write_f32_slice(&mut w, &eq_bb)?;
        // Synthetic per-row provenance ID (MSB bit 63 = 1, matching `.pdrgrp` v3 convention; Astra R8 P1-6 / Carbon R8 P1-1)
        let syn_gid = 0x8000_0000_0000_0000u64
            | (seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(written as u64)
                & 0x7FFF_FFFF_FFFF_FFFFu64);
        source_groups.push(syn_gid);

        written += 1;
        if log_interval > 0 && (written % log_interval == 0 || written == num_samples) {
            let el = started.elapsed().as_secs_f64();
            let rate = written as f64 / el.max(1e-6);
            let eta = (num_samples - written) as f64 / rate.max(1e-6);
            println!(
                "preflop_avg_ds {written}/{num_samples} ({:.1}%) elapsed={el:.1}s rate={rate:.2}/s eta={eta:.0}s max_zs_err={max_zs_err:.5}",
                100.0 * written as f64 / num_samples as f64
            );
        }
    }
    w.flush().map_err(|e| format!("flush failed: {e}"))?;
    drop(w);
    // Emit `.pdrgrp` v3 (with embedded `.pdrpfds` SHA-256) + canonical `<stem>.pdrmanifest.json`
    // so fresh ChipEV preflop shards work natively with strict default training (Astra R8 P1-6 / Carbon R8 P1-1)!
    let primary_sha = crate::tourney_dataset::sha256_file(out_path)?;
    let grp_path = out_path.with_extension("pdrgrp");
    let grp_file = File::create(&grp_path)
        .map_err(|e| format!("failed to create {}: {e}", grp_path.display()))?;
    let mut gw = BufWriter::new(grp_file);
    gw.write_all(b"PDRGRP01")
        .map_err(|e| format!("write pdrgrp magic failed: {e}"))?;
    gw.write_all(&3u32.to_le_bytes())
        .map_err(|e| format!("write pdrgrp version failed: {e}"))?;
    gw.write_all(&(source_groups.len() as u64).to_le_bytes())
        .map_err(|e| format!("write pdrgrp count failed: {e}"))?;
    gw.write_all(&primary_sha)
        .map_err(|e| format!("write pdrgrp primary_sha256 failed: {e}"))?;
    for gid in &source_groups {
        gw.write_all(&gid.to_le_bytes())
            .map_err(|e| format!("write pdrgrp gid failed: {e}"))?;
    }
    gw.flush().map_err(|e| format!("flush pdrgrp failed: {e}"))?;
    drop(gw);
    crate::tourney_dataset::update_shard_manifest(out_path, ".pdrgrp", &grp_path)?;
    Ok(())
}

/// Generate `num_samples` EXACT 1,755-Flop-integrated general-utility preflop training samples
/// (`PDRPFDS2` + sibling `.pdrtc2` `HuUtilityCurve` file!) across ALL 6 regimes (6-max MTT ChipEV,
/// 3..9-max MH-ICM, FGS-1/2, Extreme Satellites, Capped Rake, and PKO/Mystery Bounty) using a
/// trained `Flop-Root PDRVN016-ICM` evaluator (`street_tag == 30`, `supports_hu_utility_curve() == true`)!
pub fn generate_preflop_icm_dataset(
    flop_root_eval: Arc<dyn LeafValueEvaluator>,
    blueprint: Option<&PreflopBlueprint>,
    mtt_seed_pfvn: Option<&PreflopFlopAvgNet>,
    num_samples: usize,
    seed: u64,
    out_path: &Path,
    log_interval: usize,
) -> Result<(), String> {
    if !flop_root_eval.supports_hu_utility_curve() {
        return Err(
            "generate_preflop_icm_dataset requires a Flop-Root PDRVN016-ICM ValueNet (supports_hu_utility_curve() == true)"
                .to_string(),
        );
    }
    let started = Instant::now();
    let eq_table = compute_preflop_equity_table(20_000, 2026_1226);
    let cache = FlopVnetTerminalCache::new();
    let all_1755: Vec<usize> = (0..cache.flops.len()).collect();

    // Hardening H3: Harvest real equilibrium HU Flop leaves directly from 20 diverse 3..8-max
    // MTT preflop spots (3-max Bubble, 4-max Sat, 6-Left/5-Seat Sat, 6-Max FT Asymmetric MH-ICM
    // & FGS-1, 6-Max ChipEV, 8-Max Sat & FT) so PDRPFVN3-ICM Gen-2 trains on true MTT preflop
    // distributions instead of 200BB HUNL + synthetic ranges!
    struct HarvestedMttLeaf {
        source_group_id: u64,
        pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        oop_seat: usize,
        ip_seat: usize,
        can_donk: bool,
        oop_range: [f32; NUM_CLASSES_169],
        ip_range: [f32; NUM_CLASSES_169],
        full_rem_stacks: Vec<f64>,
        other_stacks: Vec<f64>,
        payouts: Vec<f64>,
        fgs_depth: u8,
        sb: f64,
        bb: f64,
        ante: f64,
        bb_ante: f64,
        regime_tag: u32,
    }
    let harvested_leaves: Vec<HarvestedMttLeaf> = if let Some(seed_pvn) = mtt_seed_pfvn {
        use crate::mtt_preflop::{MttPreflopSpot, solve_mtt_preflop};
        let specs: Vec<(u32, MttPreflopSpot)> = vec![
            // 3-max Bubble (canonical HRC reference + asymmetric + FGS-1!)
            (1, MttPreflopSpot::new(vec![5000, 3000, 2000], 50, 100, 0, 100, vec![0.65, 0.35])),
            (2, MttPreflopSpot::new(vec![5000, 3000, 2000], 50, 100, 0, 100, vec![0.65, 0.35]).with_fgs_depth(1)),
            (1, MttPreflopSpot::new(vec![6500, 2500, 1000], 50, 100, 0, 100, vec![0.65, 0.35])),
            (1, MttPreflopSpot::new(vec![4000, 3500, 1500], 50, 100, 0, 100, vec![0.65, 0.35])),
            (1, MttPreflopSpot::new(vec![2500, 2500, 2500], 50, 100, 0, 100, vec![0.65, 0.35])),
            (2, MttPreflopSpot::new(vec![3500, 2000, 1200], 50, 100, 0, 100, vec![0.65, 0.35]).with_fgs_depth(1)),
            // 4-max Satellite & Bubble
            (3, MttPreflopSpot::new(vec![9000, 1200, 1000, 800], 50, 100, 0, 100, vec![1.0, 1.0, 1.0])),
            (3, MttPreflopSpot::new(vec![4500, 1600, 1400, 1000], 50, 100, 0, 100, vec![1.0, 1.0, 1.0])),
            (3, MttPreflopSpot::new(vec![2500, 2500, 2200, 1200], 50, 100, 0, 100, vec![1.0, 1.0, 1.0])),
            (2, MttPreflopSpot::new(vec![4000, 3000, 2000, 1000], 50, 100, 0, 100, vec![0.50, 0.30, 0.20]).with_fgs_depth(1)),
            // 6-max Extreme Satellite (incl. 6-Left/5-Seat canonical!)
            (3, MttPreflopSpot::new(vec![6500, 4000, 2600, 2200, 1800, 900], 50, 100, 0, 100, vec![1.0; 5])),
            (3, MttPreflopSpot::new(vec![5000, 3500, 2800, 2000, 1600, 800], 50, 100, 0, 100, vec![1.0; 5])),
            (3, MttPreflopSpot::new(vec![4500, 3000, 2400, 1800, 1400, 1000], 50, 100, 0, 100, vec![1.0; 4])),
            // 6-max FT & Asymmetric Bubble (MH-ICM & FGS-1!)
            (1, MttPreflopSpot::new(vec![6000, 4500, 3000, 2200, 1500, 800], 50, 100, 0, 100, vec![50.0, 30.0, 20.0])),
            (2, MttPreflopSpot::new(vec![6000, 4500, 3000, 2200, 1500, 800], 50, 100, 0, 100, vec![50.0, 30.0, 20.0]).with_fgs_depth(1)),
            (1, MttPreflopSpot::new(vec![5000, 3500, 2500, 1800, 1400, 1000], 50, 100, 0, 100, vec![0.42, 0.26, 0.19, 0.13])),
            (2, MttPreflopSpot::new(vec![2500, 2000, 1600, 1300, 1000, 600], 50, 100, 0, 100, vec![50.0, 30.0, 20.0]).with_fgs_depth(1)),
            // 6-max ChipEV & Deep FT
            (0, MttPreflopSpot::new(vec![3000; 6], 50, 100, 0, 100, vec![1.0])),
            (1, MttPreflopSpot::new(vec![6000, 4500, 3500, 2500, 2000, 1500], 50, 100, 0, 100, vec![0.38, 0.24, 0.17, 0.12, 0.09])),
            // 8-max Satellite & Deep FT
            (3, MttPreflopSpot::new(vec![5500, 4200, 3200, 2400, 1900, 1500, 1100, 800], 50, 100, 0, 100, vec![1.0; 6])),
            (1, MttPreflopSpot::new(vec![5800, 4600, 3400, 2900, 1850, 1100, 900, 650], 50, 100, 0, 100, vec![35.0, 21.0, 14.0, 10.0, 7.5, 5.5, 4.0, 3.0])),
        ];
        let mut out_leaves = Vec::new();
        let mut solved_spots = 0usize;
        for (spot_idx, (rtag, sp)) in specs.iter().enumerate() {
            let sol = solve_mtt_preflop(sp.clone(), seed_pvn, None, 110).map_err(|e| {
                format!(
                    "preflop ICM harvest spot #{spot_idx} (stacks={:?}, fgs={}) failed: {e}",
                    sp.stacks, sp.fgs_depth
                )
            })?;
            solved_spots += 1;
            for lf in sol.flop_leaves {
                if lf.reach_prob >= 0.001 && lf.pot > 0 && lf.oop_stack.min(lf.ip_stack) >= 150 {
                    // Use exact remaining stacks of folded bystanders after all blinds/antes/commits
                    // AND retain original full table action-order stack vector + `(oop_seat, ip_seat)`
                    // so FGS blind rotation matches the real table bit-for-bit!
                    let others: Vec<f64> = (0..lf.base_rem_stacks.len())
                        .filter(|&s| s != lf.oop_seat && s != lf.ip_seat)
                        .map(|s| lf.base_rem_stacks[s])
                        .filter(|&x| x > 0.0)
                        .collect();
                    out_leaves.push(HarvestedMttLeaf {
                        source_group_id: harvested_source_group_id(spot_idx, sp, &lf.key),
                        pot: lf.pot,
                        oop_stack: lf.oop_stack,
                        ip_stack: lf.ip_stack,
                        oop_seat: lf.oop_seat,
                        ip_seat: lf.ip_seat,
                        can_donk: lf.can_donk,
                        oop_range: lf.oop_range_169,
                        ip_range: lf.ip_range_169,
                        full_rem_stacks: lf.base_rem_stacks,
                        other_stacks: others,
                        payouts: sp.payouts.clone(),
                        fgs_depth: sp.fgs_depth,
                        sb: sp.small_blind as f64,
                        bb: sp.big_blind as f64,
                        ante: sp.ante as f64,
                        bb_ante: sp.bb_ante as f64,
                        regime_tag: *rtag,
                    });
                }
            }
        }
        if solved_spots != specs.len() || out_leaves.is_empty() {
            return Err(format!(
                "preflop ICM harvest incomplete: solved {solved_spots}/{} spots, leaves={}",
                specs.len(),
                out_leaves.len()
            ));
        }
        println!(
            "  Harvested {} real 3..8-max MTT preflop equilibrium HU leaves across {}/{} spots in {:.1}s",
            out_leaves.len(),
            solved_spots,
            specs.len(),
            started.elapsed().as_secs_f64()
        );
        out_leaves
    } else {
        Vec::new()
    };

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file = File::create(out_path)
        .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDRPFDS2_MAGIC)
        .map_err(|e| format!("write magic failed: {e}"))?;
    w.write_all(&2u32.to_le_bytes())
        .map_err(|e| format!("write version failed: {e}"))?;
    w.write_all(&(num_samples as u64).to_le_bytes())
        .map_err(|e| format!("write count failed: {e}"))?;
    write_f32_slice(&mut w, &eq_table.equity)?;

    let mut rng = SplitMix::new(seed);
    let mut curve_records = Vec::with_capacity(num_samples);
    let mut source_groups = Vec::with_capacity(num_samples);
    let mut written = 0usize;
    let mut max_hull_err = 0.0f64;

    let sample_mtt_spr = |rng: &mut SplitMix, idx: usize| -> (u32, u32) {
        let (lo, hi) = match idx % 4 {
            0 => (0.15f32, 1.50f32),
            1 => (1.50f32, 5.00f32),
            2 => (5.00f32, 14.0f32),
            _ => (14.0f32, 36.0f32),
        };
        sample_log_uniform_spr(rng, lo, hi)
    };

    while written < num_samples {
        let regime = rng.next_f32();
        let pot_eval = 1000u32;
        let use_harvested = !harvested_leaves.is_empty() && regime < 0.62;
        let (eff_eval, can_donk_pf, mut sb_raw, mut bb_raw, harvested_curve_opt, src_gid) = if use_harvested {
            let lf = &harvested_leaves[(rng.next_u64() as usize) % harvested_leaves.len()];
            let scale = pot_eval as f64 / lf.pot.max(1) as f64;
            let oop_s = ((lf.oop_stack as f64 * scale).round() as u32).clamp(50, 250_000);
            let ip_s = ((lf.ip_stack as f64 * scale).round() as u32).clamp(50, 250_000);
            let eff_s = oop_s.min(ip_s);
            let mut sb_r = lf.ip_range;
            let mut bb_r = lf.oop_range;
            // 70% tight neighborhood around real MTT equilibrium, 30% broader off-equilibrium perturbation
            let broad = rng.next_f32() < 0.30;
            for c in 0..NUM_CLASSES_169 {
                let m_i = if broad { 0.50 + 1.00 * rng.next_f32() } else { 0.88 + 0.24 * rng.next_f32() };
                let m_o = if broad { 0.50 + 1.00 * rng.next_f32() } else { 0.88 + 0.24 * rng.next_f32() };
                sb_r[c] = (sb_r[c] * m_i).max(0.0);
                bb_r[c] = (bb_r[c] * m_o).max(0.0);
            }
            let scaled_others: Vec<f64> = lf
                .other_stacks
                .iter()
                .map(|&x| (x * scale).max(50.0))
                .collect();
            let mut scaled_full: Vec<f64> = lf
                .full_rem_stacks
                .iter()
                .map(|&x| if x > 0.0 { (x * scale).max(50.0) } else { 0.0 })
                .collect();
            if lf.oop_seat < scaled_full.len() {
                scaled_full[lf.oop_seat] = oop_s as f64;
            }
            if lf.ip_seat < scaled_full.len() {
                scaled_full[lf.ip_seat] = ip_s as f64;
            }
            let (reg_tag, hc) = if lf.regime_tag == 0 || scaled_others.is_empty() || lf.payouts.len() <= 1 {
                (0u32, pokedr_core::HuUtilityCurve::chipev(pot_eval, eff_s, 0, 0))
            } else {
                let add_pko = rng.next_f32() < 0.20;
                let spec = crate::subgame::TournamentIcmSpec::new(scaled_others.clone(), lf.payouts.clone())
                    .with_fgs_depth(if add_pko { 0 } else { lf.fgs_depth })
                    .with_blinds(lf.sb * scale, lf.bb * scale, lf.ante * scale, lf.bb_ante * scale)
                    .with_table_seat_order(scaled_full, lf.oop_seat, lf.ip_seat);
                let mut icm = spec
                    .build_icm_config(pot_eval, oop_s, ip_s)
                    .unwrap_or_else(|_| {
                        pokedr_core::IcmConfig::new(pot_eval, oop_s, ip_s, scaled_others, lf.payouts.clone())
                            .expect("valid harvested ICM")
                    });
                let rt = if add_pko {
                    let pool_sum: f64 = lf.payouts.iter().sum();
                    let n_p = (2 + lf.other_stacks.len()) as f64;
                    let avg_sh = pool_sum / n_p.max(2.0);
                    let bo = avg_sh * (0.15 + 1.35 * rng.next_f32() as f64);
                    let bi = avg_sh * (0.15 + 1.35 * rng.next_f32() as f64);
                    if let Ok(pko_icm) = icm.clone().with_pko_bounties(pot_eval, bo, bi) {
                        icm = pko_icm;
                        5u32
                    } else {
                        lf.regime_tag
                    }
                } else {
                    lf.regime_tag
                };
                (rt, pokedr_core::HuUtilityCurve::from_icm(&icm, pot_eval, oop_s, ip_s))
            };
            // All PKO & range perturbations of this harvested leaf inherit the SAME source_group_id!
            (eff_s, lf.can_donk, sb_r, bb_r, Some((reg_tag, oop_s, ip_s, hc)), lf.source_group_id)
        } else {
            let (pot, eff, can_donk_pf, sb_r, bb_r) = if regime < 0.80 {
                sample_preflop_tree_spot(&mut rng, blueprint)
            } else if regime < 0.90 {
                let (p, e) = sample_mtt_spr(&mut rng, written);
                let cd = (rng.next_u64() & 1) == 1;
                let s1 = rng.next_u64() as u32 % 3;
                let s2 = rng.next_u64() as u32 % 3;
                (
                    p,
                    e,
                    cd,
                    sample_synthetic_poker_range(&mut rng, s1),
                    sample_synthetic_poker_range(&mut rng, s2),
                )
            } else {
                let (p, e) = sample_mtt_spr(&mut rng, written);
                let cd = (rng.next_u64() & 1) == 1;
                let s1 = rng.next_u64() as u32 % 4;
                let s2 = rng.next_u64() as u32 % 4;
                let mut r1 = sample_synthetic_poker_range(&mut rng, s1);
                let mut r2 = sample_synthetic_poker_range(&mut rng, s2);
                let prems = [12usize, 11, 10, 9, 90, 168];
                let scale = if rng.next_f32() < 0.50 { 0.0 } else { 0.02 };
                if rng.next_f32() < 0.5 {
                    for &pc in &prems { r1[pc] *= scale; }
                } else {
                    for &pc in &prems { r2[pc] *= scale; }
                }
                (p, e, cd, r1, r2)
            };
            let eff_s = ((eff as f64 / pot.max(1) as f64) * pot_eval as f64)
                .round()
                .clamp(50.0, 250_000.0) as u32;
            // SplitMix64 finalizer guarantees globally collision-free 63-bit synthetic IDs across
            // distinct `(seed, written)` pairs while strictly setting MSB bit 63 == 1!
            let mut z = seed
                .wrapping_mul(0xD1B5_4A32_D192_ED03)
                ^ (written as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let synth_gid = (1u64 << 63) | (z & ((1u64 << 63) - 1));
            (eff_s, can_donk_pf, sb_r, bb_r, None, synth_gid)
        };
        if sb_raw.iter().copied().sum::<f32>() <= 1e-8 { sb_raw.fill(1.0); }
        if bb_raw.iter().copied().sum::<f32>() <= 1e-8 { bb_raw.fill(1.0); }

        let (sb_norm, _) = normalize_reach_169(&sb_raw);
        let (bb_norm, _) = normalize_reach_169(&bb_raw);
        let (eq_sb, eq_bb, m_bb, m_sb, total_mass) =
            compute_preflop_exact_eq_and_mass(&eq_table.equity, &sb_norm, &bb_norm);
        if total_mass <= 1e-6 {
            continue;
        }

        let (reg_tag, oop_s, ip_s, hc) = match harvested_curve_opt {
            Some(v) => v,
            None => crate::tourney_dataset::sample_hu_curve_regime(rng.next_u64(), pot_eval, eff_eval),
        };

        let (sb_cfv, bb_cfv) = cache.eval_flop_terminal_both_with_hu_curve(
            flop_root_eval.as_ref(),
            pot_eval,
            0,
            0,
            oop_s,
            ip_s,
            can_donk_pf,
            &sb_norm,
            &bb_norm,
            &all_1755,
            &hc,
        )?;

        let umax_o = hc.u_max(true);
        let umax_i = hc.u_max(false);
        let mut sb_ev = [0.0f32; NUM_CLASSES_169];
        let mut bb_ev = [0.0f32; NUM_CLASSES_169];
        let mut mean_o = 0.0f64;
        let mut mean_i = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            sb_ev[c] = if m_bb[c] > 1e-12 {
                if !hc.is_flat_ip() {
                    let cond = sb_cfv[c] as f64 / m_bb[c] as f64;
                    ((cond - hc.u_fold_ip) / hc.d_eff_ip).clamp(0.0, umax_i) as f32
                } else {
                    0.0
                }
            } else {
                eq_sb[c]
            };
            bb_ev[c] = if m_sb[c] > 1e-12 {
                if !hc.is_flat_oop() {
                    let cond = bb_cfv[c] as f64 / m_sb[c] as f64;
                    ((cond - hc.u_fold_oop) / hc.d_eff_oop).clamp(0.0, umax_o) as f32
                } else {
                    0.0
                }
            } else {
                eq_bb[c]
            };
            mean_i += (sb_norm[c] * m_bb[c] / total_mass) as f64 * sb_ev[c] as f64;
            mean_o += (bb_norm[c] * m_sb[c] / total_mass) as f64 * bb_ev[c] as f64;
        }
        let (po, pi) = hc.project_range_means_to_hull(mean_o, mean_i);
        let hd = ((mean_o - po).powi(2) + (mean_i - pi).powi(2)).sqrt();
        if hd > max_hull_err {
            max_hull_err = hd;
        }

        w.write_all(&pot_eval.to_le_bytes())
            .map_err(|e| format!("write pot failed: {e}"))?;
        w.write_all(&eff_eval.to_le_bytes())
            .map_err(|e| format!("write eff failed: {e}"))?;
        let cd_hdr = [if can_donk_pf { 1u8 } else { 0u8 }, 0u8, 0u8, 0u8];
        w.write_all(&cd_hdr)
            .map_err(|e| format!("write can_donk failed: {e}"))?;
        write_f32_slice(&mut w, &sb_norm)?;
        write_f32_slice(&mut w, &bb_norm)?;
        write_f32_slice(&mut w, &sb_ev)?;
        write_f32_slice(&mut w, &bb_ev)?;
        write_f32_slice(&mut w, &eq_sb)?;
        write_f32_slice(&mut w, &eq_bb)?;
        curve_records.push(crate::tourney_dataset::HuTourneyCurveRecord::from_hu_curve(
            &hc, 0.0, reg_tag,
        ));
        source_groups.push(src_gid);

        written += 1;
        if log_interval > 0 && (written % log_interval == 0 || written == num_samples) {
            let el = started.elapsed().as_secs_f64();
            let rate = written as f64 / el.max(1e-6);
            let eta = (num_samples - written) as f64 / rate.max(1e-6);
            println!(
                "preflop_icm_ds {written}/{num_samples} ({:.1}%) elapsed={el:.1}s rate={rate:.2}/s eta={eta:.0}s max_hull_err={max_hull_err:.5}",
                100.0 * written as f64 / num_samples as f64
            );
        }
    }
    w.flush().map_err(|e| format!("flush failed: {e}"))?;
    drop(w);
    let primary_sha = crate::tourney_dataset::sha256_file(&out_path)?;
    let tc2_path = out_path.with_extension("pdrtc2");
    crate::tourney_dataset::write_pdrtc2_file(&tc2_path, 30, &curve_records)?;
    // Write `.pdrgrp` v3 source-provenance group IDs (52-byte header embedding exact primary
    // `.pdrpfds` SHA-256 + MSB bit 63 strictly reserved: `0` = harvested global leaf ID,
    // `1` = synthetic row provenance; Astra R7-6).
    let grp_path = out_path.with_extension("pdrgrp");
    let grp_file = File::create(&grp_path)
        .map_err(|e| format!("failed to create {}: {e}", grp_path.display()))?;
    let mut gw = BufWriter::new(grp_file);
    gw.write_all(b"PDRGRP01")
        .map_err(|e| format!("write pdrgrp magic failed: {e}"))?;
    gw.write_all(&3u32.to_le_bytes())
        .map_err(|e| format!("write pdrgrp version failed: {e}"))?;
    gw.write_all(&(source_groups.len() as u64).to_le_bytes())
        .map_err(|e| format!("write pdrgrp count failed: {e}"))?;
    gw.write_all(&primary_sha)
        .map_err(|e| format!("write pdrgrp primary_sha256 failed: {e}"))?;
    for gid in &source_groups {
        gw.write_all(&gid.to_le_bytes())
            .map_err(|e| format!("write pdrgrp gid failed: {e}"))?;
    }
    gw.flush().map_err(|e| format!("flush pdrgrp failed: {e}"))?;
    drop(gw);
    crate::tourney_dataset::update_shard_manifest(&out_path, ".pdrtc2", &tc2_path)?;
    crate::tourney_dataset::update_shard_manifest(&out_path, ".pdrgrp", &grp_path)?;
    Ok(())
}

/// Deterministic 63-bit global provenance group ID for a harvested MTT equilibrium leaf.
/// MSB bit 63 is ALWAYS `0` (strictly reserving bit 63 = `1` for synthetic per-row IDs in `.pdrgrp` v2).
pub(crate) fn harvested_source_group_id(
    spot_idx: usize,
    sp: &crate::mtt_preflop::MttPreflopSpot,
    leaf_key: &str,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(b"HARVEST");
    mix(&(spot_idx as u64).to_le_bytes());
    for &s in &sp.stacks {
        mix(&s.to_le_bytes());
    }
    for &p in &sp.payouts {
        mix(&p.to_bits().to_le_bytes());
    }
    mix(&sp.small_blind.to_le_bytes());
    mix(&sp.big_blind.to_le_bytes());
    mix(&sp.ante.to_le_bytes());
    mix(&sp.bb_ante.to_le_bytes());
    mix(&[sp.fgs_depth]);
    mix(leaf_key.as_bytes());
    h & ((1u64 << 63) - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdrgrp_v2_reserves_msb_for_synthetic_and_clears_harvested_spot0() {
        // Astra Round-4 P1-3 regression: raw 64-bit FNV-1a for spot #0 `[5000,3000,2000] O220-C-F`
        // was `0xfb4a28f41cdf550e` (MSB=1!), causing Python to misclassify harvested leaves as
        // per-shard synthetic records! `.pdrgrp` v2 MUST clear bit 63 on ALL harvested leaf IDs.
        let sp0 = crate::mtt_preflop::MttPreflopSpot::new(
            vec![5000, 3000, 2000],
            50,
            100,
            0,
            100,
            vec![0.65, 0.35],
        );
        let gid0 = harvested_source_group_id(0, &sp0, "O220-C-F");
        assert_eq!(
            gid0 >> 63,
            0,
            "harvested source group ID must ALWAYS have MSB bit 63 == 0, got {gid0:#018x}"
        );
        assert_eq!(
            gid0, 0x7b4a_28f4_1cdf_550e,
            "deterministic 63-bit FNV-1a hash mismatch for spot #0 O220-C-F"
        );
        for spot_idx in 0..20usize {
            for key in ["O220-C-F", "O220-F-C", "F-O220-C", "F-C-K", "O220-3B650-C"] {
                let g = harvested_source_group_id(spot_idx, &sp0, key);
                assert_eq!(g >> 63, 0, "MSB bit 63 leaked on spot={spot_idx} key={key}: {g:#018x}");
            }
        }
    }

    #[test]
    fn preflop_vnet_roundtrip_and_exact_zero_sum_at_all_sprs() {
        let eq_table = compute_preflop_equity_table(200, 42);
        let model = PreflopFlopAvgNet::neutral_test_model(&eq_table);
        let mut buf = Vec::new();
        model.write_to(&mut buf).unwrap();
        let loaded = PreflopFlopAvgNet::read_from(&mut buf.as_slice()).unwrap();

        let mut sb_r = [0.0f32; NUM_CLASSES_169];
        let mut bb_r = [0.0f32; NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            sb_r[c] = if c % 2 == 0 { 1.0 } else { 0.2 };
            bb_r[c] = if c % 3 == 0 { 1.0 } else { 0.4 };
        }
        let (sb_cfv, bb_cfv) =
            loaded.evaluate_cfv_both(2000, 1000, 1000, 19000, false, &sb_r, &bb_r);
        let mut tot = 0.0f64;
        let mut abs_scale = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            let a = sb_r[c] as f64 * sb_cfv[c] as f64;
            let b = bb_r[c] as f64 * bb_cfv[c] as f64;
            tot += a + b;
            abs_scale += a.abs() + b.abs();
        }
        let rel = tot.abs() / abs_scale.max(1.0);
        assert!(
            rel < 1e-5,
            "PreflopFlopAvgNet CFVs must be strictly zero-sum, got sum={tot} rel={rel}"
        );
        // Exact s = 0 identity check (PDRPFVN2 6-basis SmoothSPR must return exact equity at eff=0!)
        let (sb_n, _) = normalize_reach_169(&sb_r);
        let (bb_n, _) = normalize_reach_169(&bb_r);
        let (eq_sb, eq_bb, _, _, _) =
            compute_preflop_exact_eq_and_mass(&loaded.equity_169x169, &sb_n, &bb_n);
        let (s0_sb, s0_bb, _, _, _) = loaded.forward_raw_cond_ev(2000, 0, true, &sb_n, &bb_n);
        for c in 0..NUM_CLASSES_169 {
            assert!((s0_sb[c] - eq_sb[c]).abs() < 1e-6 && (s0_bb[c] - eq_bb[c]).abs() < 1e-6);
        }
    }

    #[test]
    fn pdrpfvn_matches_pytorch_reference_if_present() {
        for (model_rel, ref_rel, expect_can_donk) in [
            ("../../work/pdrpfvn1_parity_test.pdrpfvn", "../../work/pdrpfvn1_parity_ref.bin", false),
            ("../../work/pdrpfvn2_parity_test.pdrpfvn", "../../work/pdrpfvn2_parity_ref.bin", true),
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(model_rel);
            let ref_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(ref_rel);
            if !path.exists() || !ref_path.exists() {
                continue;
            }
            let model = PreflopFlopAvgNet::load_file(&path).unwrap();
            let mut f = BufReader::new(File::open(&ref_path).unwrap());
            let pot = read_u32(&mut f).unwrap();
            let eff = read_u32(&mut f).unwrap();
            let can_donk = if expect_can_donk { read_u32(&mut f).unwrap() != 0 } else { false };
            let sb_v = read_f32_vec(&mut f, NUM_CLASSES_169).unwrap();
            let bb_v = read_f32_vec(&mut f, NUM_CLASSES_169).unwrap();
            let ref_sb = read_f32_vec(&mut f, NUM_CLASSES_169).unwrap();
            let ref_bb = read_f32_vec(&mut f, NUM_CLASSES_169).unwrap();
            let mut sb = [0.0f32; NUM_CLASSES_169];
            let mut bb = [0.0f32; NUM_CLASSES_169];
            sb.copy_from_slice(&sb_v);
            bb.copy_from_slice(&bb_v);
            let (out_sb, out_bb, _, _, _) =
                model.forward_raw_cond_ev(pot, eff, can_donk, &sb, &bb);
            let mut max_err = 0.0f32;
            for c in 0..NUM_CLASSES_169 {
                max_err = max_err
                    .max((out_sb[c] - ref_sb[c]).abs())
                    .max((out_bb[c] - ref_bb[c]).abs());
            }
            assert!(
                max_err < 3e-3,
                "PDRPFVN v{} PyTorch parity mismatch ({model_rel}): max_err={max_err}",
                model.version
            );
        }
    }

    #[test]
    fn quantized_pdrpfvn_bf16_and_int8_roundtrip_and_parity() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut sb_r = [0.0f32; NUM_CLASSES_169];
        let mut bb_r = [0.0f32; NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            sb_r[c] = if c % 2 == 0 { 1.0 } else { 0.3 };
            bb_r[c] = if c % 3 == 0 { 1.0 } else { 0.25 };
        }
        let (sb_n, _) = normalize_reach_169(&sb_r);
        let (bb_n, _) = normalize_reach_169(&bb_r);

        for (rel, can_donk) in [
            ("work/models/preflop_flop_avg_v2.pdrpfvn", false),
            ("work/models/preflop_flop_avg_v4.pdrpfvn", false),
            ("work/models/preflop_flop_avg_v4.pdrpfvn", true),
        ] {
            let path = root.join(rel);
            if !path.exists() {
                continue;
            }
            let orig_bytes = std::fs::metadata(&path).unwrap().len() as f64;
            let model = PreflopFlopAvgNet::load_file(&path).unwrap();
            let (ref_sb, ref_bb, _, _, _) =
                model.forward_raw_cond_ev(1800, 19100, can_donk, &sb_n, &bb_n);

            for (codec, min_ratio, max_mae) in [
                (WeightCodec::Bf16, 1.90, 0.002f32),
                (WeightCodec::Int8PerRow, 2.80, 0.008f32),
            ] {
                let mut buf = Vec::new();
                model.write_quantized_to(&mut buf, codec).unwrap();
                let ratio = orig_bytes / buf.len() as f64;
                let loaded = PreflopFlopAvgNet::read_from(&mut buf.as_slice()).unwrap();
                let (q_sb, q_bb, _, _, _) =
                    loaded.forward_raw_cond_ev(1800, 19100, can_donk, &sb_n, &bb_n);
                let mae_sb = q_sb
                    .iter()
                    .zip(&ref_sb)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
                    / NUM_CLASSES_169 as f32;
                let mae_bb = q_bb
                    .iter()
                    .zip(&ref_bb)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
                    / NUM_CLASSES_169 as f32;
                assert!(
                    ratio >= min_ratio,
                    "pdrpfvn ({rel}, cd={can_donk}) {codec:?}: ratio {ratio:.2}x < {min_ratio:.2}x"
                );
                assert!(
                    mae_sb < max_mae && mae_bb < max_mae,
                    "pdrpfvn ({rel}, cd={can_donk}) {codec:?}: mae_sb={mae_sb:.6} mae_bb={mae_bb:.6}"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_pdrpfvn_latency_single_thread() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let sb_r = [0.6f32; NUM_CLASSES_169];
        let bb_r = [0.5f32; NUM_CLASSES_169];
        for rel in [
            "work/models/preflop_flop_avg_v2.pdrpfvn",
            "work/models/preflop_flop_avg_v4.pdrpfvn",
        ] {
            let p = root.join(rel);
            if !p.exists() {
                continue;
            }
            let net = PreflopFlopAvgNet::load_file(&p).unwrap();
            for _ in 0..50 {
                let _ = net.evaluate_cond_ev_both(1800, 19100, false, &sb_r, &bb_r);
            }
            let n = 1000usize;
            let t0 = Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..n {
                let (s, b) = net.evaluate_cond_ev_both(1800, 19100, false, &sb_r, &bb_r);
                acc += s[12] + b[12];
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
            println!("{rel}: {us:.2} us/leaf (single-thread, acc={acc:.2})");
        }
    }
}
