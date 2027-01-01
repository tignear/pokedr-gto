use crate::belief::{NUM_PRIVATE_COMBOS, combo_index_1326};
use crate::equity_features::{
    EQV2_COMBO_DIM, EQV2_COMBO_DIM_V14, EQV2_GLOBAL_DIM, EQV2_GLOBAL_DIM_V14, OpponentRemovalStats,
    cached_flop_draw_table, compute_exact_equity_features_for_combos,
    compute_exact_equity_features_for_combos_ex, encode_eqv2_combo, encode_eqv2_combo_v14,
    encode_eqv2_global, minimal_suit_generators,
};
use pokedr_core::{
    Board, ComboWeight, HuUtilityCurve, KAPPA_DIM, KAPPA_V16_DIM, LeafEvalContext,
    LeafUtilityCurve, LeafValueEvaluator, Player, SuitPermutation, all_suit_permutations,
    project_tourney_cons,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

pub const PDRVN_MAGIC: &[u8; 8] = b"PDRVN001";
pub const PDRVN2_MAGIC: &[u8; 8] = b"PDRVN002";
pub const PDRVN3_MAGIC: &[u8; 8] = b"PDRVN003";
pub const PDRVN4_MAGIC: &[u8; 8] = b"PDRVN004";
pub const PDRVN5_MAGIC: &[u8; 8] = b"PDRVN005";
pub const PDRVN6_MAGIC: &[u8; 8] = b"PDRVN006";
pub const PDRVN7_MAGIC: &[u8; 8] = b"PDRVN007";
pub const PDRVN8_MAGIC: &[u8; 8] = b"PDRVN008";
pub const PDRVN9_MAGIC: &[u8; 8] = b"PDRVN009";
pub const PDRVN10_MAGIC: &[u8; 8] = b"PDRVN010";
pub const PDRVN11_MAGIC: &[u8; 8] = b"PDRVN011";
pub const PDRVN12_MAGIC: &[u8; 8] = b"PDRVN012";
pub const PDRVN13_MAGIC: &[u8; 8] = b"PDRVN013";
pub const PDRVN14_MAGIC: &[u8; 8] = b"PDRVN014";
pub const PDRVN15_MAGIC: &[u8; 8] = b"PDRVN015";
pub const PDRVN16_MAGIC: &[u8; 8] = b"PDRVN016";
pub const PDRVNQ_MAGIC: &[u8; 8] = b"PDRVNQ01";

pub const V15_RISK_GLOBAL_DIM: usize = 2 * KAPPA_DIM + 1;
pub const V15_RISK_ROLE_DIM: usize = 2 * KAPPA_DIM;
pub const V15_TAU_HIDDEN_DIM: usize = 64;

pub const V16_RISK_GLOBAL_DIM: usize = 2 * KAPPA_V16_DIM;
pub const V16_RISK_ROLE_DIM: usize = 2 * KAPPA_V16_DIM;

/// Compact storage codec for `.pdrvn` and `.pdrpfvn` ValueNet artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WeightCodec {
    /// Exact IEEE-754 FP32 (4 bytes/param).
    F32 = 0,
    /// IEEE-754 BF16 (2 bytes/param) for Linear weights & conv/embedding tables; FP32 for biases/LN/scalars.
    Bf16 = 1,
    /// Per-row symmetric INT8 (`scale: f32` + `i8` weights) for 2D Linear matrices, BF16 for tables, FP32 for biases/LN/scalars.
    Int8PerRow = 2,
}

impl WeightCodec {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::Bf16),
            2 => Ok(Self::Int8PerRow),
            other => Err(format!("unknown WeightCodec tag: {other}")),
        }
    }

    pub fn parse_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "bf16" => Ok(Self::Bf16),
            "int8" | "i8" | "int8_per_row" => Ok(Self::Int8PerRow),
            other => Err(format!("unknown weight codec {other:?} (expected f32, bf16, or int8)")),
        }
    }
}
pub const VNET_BOARD_DIM: usize = 52;
pub const VNET_META_DIM: usize = 5;
pub const VNET_IN_DIM: usize = VNET_BOARD_DIM + NUM_PRIVATE_COMBOS * 2 + VNET_META_DIM; // 2709
pub const VNET_OUT_DIM: usize = NUM_PRIVATE_COMBOS * 2; // 2652

#[derive(Debug, Clone)]
pub struct LayerNormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[inline(always)]
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    // IEEE round-to-nearest-even FP32 -> BF16
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline(always)]
pub(crate) fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

#[derive(Debug, Clone)]
pub struct Bf16Linear {
    pub in_pad32: usize,
    /// Row-major `[out_dim, in_pad32]` BF16 weights (`zero`-padded past `in_dim`, 2x smaller than FP32).
    pub w_bf16: Vec<u16>,
    /// Row-major `[out_dim, in_pad2 / 2]` packed 2x BF16 weights (`u32`) for `vdpbf16ps` broadcast.
    pub w_bf16_u32: Vec<u32>,
}

impl Bf16Linear {
    pub fn from_fp32(in_dim: usize, out_dim: usize, weight: &[f32]) -> Self {
        let in_pad32 = (in_dim + 31) & !31;
        let in_pad2 = (in_dim + 1) & !1;
        let k2 = in_pad2 / 2;
        let mut w_bf16 = vec![0u16; out_dim * in_pad32];
        let mut w_bf16_u32 = vec![0u32; out_dim * k2];
        for o in 0..out_dim {
            let src = &weight[o * in_dim..(o + 1) * in_dim];
            let dst = &mut w_bf16[o * in_pad32..(o + 1) * in_pad32];
            for j in 0..in_dim {
                dst[j] = f32_to_bf16(src[j]);
            }
            let dst32 = &mut w_bf16_u32[o * k2..(o + 1) * k2];
            for k in 0..k2 {
                let lo = dst[k * 2] as u32;
                let hi = dst[k * 2 + 1] as u32;
                dst32[k] = lo | (hi << 16);
            }
        }
        Self {
            in_pad32,
            w_bf16,
            w_bf16_u32,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LinearWeights {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim, in_dim]`.
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    /// Exact BF16-packed weights matching Blackwell training precision for AVX-512 BF16 (`vdpbf16ps`).
    pub bf16: Bf16Linear,
}

impl LinearWeights {
    pub fn new(in_dim: usize, out_dim: usize, weight: Vec<f32>, bias: Vec<f32>) -> Self {
        let bf16 = Bf16Linear::from_fp32(in_dim, out_dim, &weight);
        Self {
            in_dim,
            out_dim,
            weight,
            bias,
            bf16,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResBlockWeights {
    pub norm1: LayerNormWeights,
    pub fc1: LinearWeights,
    pub norm2: LayerNormWeights,
    pub fc2: LinearWeights,
}

/// Pure-Rust zero-dependency Residual MLP Value Network (`.pdrvn` binary format).
///
/// Designed for heavy training on Blackwell PRO 6000 (PyTorch CUDA BF16) and
/// sub-millisecond inference on Ryzen 7 9800X3D (AVX-512 auto-vectorized dot products).
#[derive(Debug, Clone)]
pub struct ValueNetModel {
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    pub street_tag: u32,
    pub in_proj: LinearWeights,
    /// Pre-transposed `[in_dim, hidden_dim]` copy of `in_proj.weight` for contiguous AVX-512 FMA
    /// sparse input accumulation (`out += col[i] * x[i]`).
    pub in_proj_t: Vec<f32>,
    pub in_norm: LayerNormWeights,
    pub blocks: Vec<ResBlockWeights>,
    pub out_norm: LayerNormWeights,
    pub out_proj: LinearWeights,
}

fn transpose_row_major(weight: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; in_dim * out_dim];
    for o in 0..out_dim {
        let row = &weight[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            t[i * out_dim + o] = row[i];
        }
    }
    t
}

#[derive(Default)]
struct ForwardScratch {
    state: Vec<f32>,
    buf1: Vec<f32>,
    buf2: Vec<f32>,
    nz: Vec<(usize, f32)>,
}

thread_local! {
    static VNET_SCRATCH: RefCell<ForwardScratch> = RefCell::new(ForwardScratch::default());
}

impl ValueNetModel {
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let mut reader = BufReader::new(file);
        Self::read_from(&mut reader)
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut reader = std::io::Cursor::new(bytes);
        Self::read_from(&mut reader)
    }

    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let file = File::create(path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
        let mut writer = BufWriter::new(file);
        self.write_to(&mut writer)?;
        writer
            .flush()
            .map_err(|e| format!("failed to flush {}: {e}", path.as_ref().display()))
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Self, String> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("failed to read pdrvn magic: {e}"))?;
        if &magic != PDRVN_MAGIC {
            return Err(format!("invalid pdrvn magic: {magic:?}"));
        }
        let in_dim = read_u32(r)? as usize;
        let hidden_dim = read_u32(r)? as usize;
        let out_dim = read_u32(r)? as usize;
        let num_blocks = read_u32(r)? as usize;
        let street_tag = read_u32(r)?;
        if in_dim != VNET_IN_DIM || out_dim != VNET_OUT_DIM {
            return Err(format!(
                "unexpected pdrvn dims in={in_dim} out={out_dim} (expected {VNET_IN_DIM}/{VNET_OUT_DIM})"
            ));
        }
        let in_proj = read_linear(r, in_dim, hidden_dim)?;
        let in_norm = read_ln(r, hidden_dim)?;
        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            let norm1 = read_ln(r, hidden_dim)?;
            let fc1 = read_linear(r, hidden_dim, hidden_dim)?;
            let norm2 = read_ln(r, hidden_dim)?;
            let fc2 = read_linear(r, hidden_dim, hidden_dim)?;
            blocks.push(ResBlockWeights {
                norm1,
                fc1,
                norm2,
                fc2,
            });
        }
        let out_norm = read_ln(r, hidden_dim)?;
        let out_proj = read_linear(r, hidden_dim, out_dim)?;
        let in_proj_t = transpose_row_major(&in_proj.weight, hidden_dim, in_dim);
        Ok(Self {
            in_dim,
            hidden_dim,
            out_dim,
            street_tag,
            in_proj,
            in_proj_t,
            in_norm,
            blocks,
            out_norm,
            out_proj,
        })
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<(), String> {
        w.write_all(PDRVN_MAGIC)
            .map_err(|e| format!("failed to write pdrvn magic: {e}"))?;
        write_u32(w, self.in_dim as u32)?;
        write_u32(w, self.hidden_dim as u32)?;
        write_u32(w, self.out_dim as u32)?;
        write_u32(w, self.blocks.len() as u32)?;
        write_u32(w, self.street_tag)?;
        write_linear(w, &self.in_proj)?;
        write_ln(w, &self.in_norm)?;
        for b in &self.blocks {
            write_ln(w, &b.norm1)?;
            write_linear(w, &b.fc1)?;
            write_ln(w, &b.norm2)?;
            write_linear(w, &b.fc2)?;
        }
        write_ln(w, &self.out_norm)?;
        write_linear(w, &self.out_proj)?;
        Ok(())
    }

    /// Create a zero-initialized model (predicts 0.5 pot neutral equity after output bias init)
    /// useful for smoke tests and format verification.
    pub fn neutral_test_model(hidden_dim: usize, num_blocks: usize, street_tag: u32) -> Self {
        let zero_ln = |d: usize| LayerNormWeights {
            weight: vec![1.0; d],
            bias: vec![0.0; d],
        };
        let zero_lin = |i: usize, o: usize, bias_val: f32| {
            LinearWeights::new(i, o, vec![0.0; i * o], vec![bias_val; o])
        };
        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            blocks.push(ResBlockWeights {
                norm1: zero_ln(hidden_dim),
                fc1: zero_lin(hidden_dim, hidden_dim, 0.0),
                norm2: zero_ln(hidden_dim),
                fc2: zero_lin(hidden_dim, hidden_dim, 0.0),
            });
        }
        let in_proj = zero_lin(VNET_IN_DIM, hidden_dim, 0.0);
        let in_proj_t = transpose_row_major(&in_proj.weight, hidden_dim, VNET_IN_DIM);
        Self {
            in_dim: VNET_IN_DIM,
            hidden_dim,
            out_dim: VNET_OUT_DIM,
            street_tag,
            in_proj,
            in_proj_t,
            in_norm: zero_ln(hidden_dim),
            blocks,
            out_norm: zero_ln(hidden_dim),
            out_proj: zero_lin(hidden_dim, VNET_OUT_DIM, 0.5),
        }
    }

    /// Run trunk layers into `hidden_out` (`len == hidden_dim`), reusing thread-local scratch buffers
    /// and contiguous transposed AVX-512 FMA sparse input accumulation.
    pub fn forward_trunk(&self, input: &[f32], hidden_out: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(hidden_out.len(), self.hidden_dim);
        let h = self.hidden_dim;
        VNET_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let ForwardScratch {
                state,
                buf1,
                buf2,
                nz,
            } = &mut *guard;
            state.resize(h, 0.0);
            buf1.resize(h, 0.0);
            buf2.resize(h, 0.0);
            nz.clear();
            for (i, &v) in input.iter().enumerate() {
                if v != 0.0 {
                    nz.push((i, v));
                }
            }

            // Sparse contiguous FMA input projection: buf1 = bias + sum_{i in nz} in_proj_t[i] * x[i]
            buf1.copy_from_slice(&self.in_proj.bias);
            for &(i, v) in nz.iter() {
                let col = &self.in_proj_t[i * h..(i + 1) * h];
                axpy_f32(buf1, col, v);
            }

            layer_norm_into(&self.in_norm, buf1, state);
            silu_inplace(state);

            for block in &self.blocks {
                layer_norm_into(&block.norm1, state, buf1);
                linear_forward(&block.fc1, buf1, buf2);
                silu_inplace(buf2);
                layer_norm_into(&block.norm2, buf2, buf1);
                linear_forward(&block.fc2, buf1, buf2);
                for (s, d) in state.iter_mut().zip(buf2.iter()) {
                    *s += *d;
                }
            }

            layer_norm_into(&self.out_norm, state, hidden_out);
        });
    }

    /// Evaluate a single output row `row_idx` from the trunk representation `hidden`.
    #[inline]
    pub fn project_out_row(&self, hidden: &[f32], row_idx: usize) -> f32 {
        let in_dim = self.out_proj.in_dim;
        let row = &self.out_proj.weight[row_idx * in_dim..(row_idx + 1) * in_dim];
        self.out_proj.bias[row_idx] + dot_f32(row, hidden)
    }

    /// Run a full dense forward pass over `input` (`len == VNET_IN_DIM`), writing `out` (`len == VNET_OUT_DIM`).
    pub fn forward(&self, input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        let mut hidden = vec![0.0f32; self.hidden_dim];
        self.forward_trunk(input, &mut hidden);
        linear_forward(&self.out_proj, &hidden, out);
    }
}

/// Encode Public Belief State inputs identically to `train/model.py`.
pub fn encode_pbs_input(
    board: &Board,
    pot: u32,
    eff_stack: u32,
    oop_norm_1326: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm_1326: &[f32; NUM_PRIVATE_COMBOS],
) -> Vec<f32> {
    let mut input = vec![0.0f32; VNET_IN_DIM];
    for card in board.cards() {
        input[card.index()] = 1.0;
    }
    let oop_off = VNET_BOARD_DIM;
    input[oop_off..oop_off + NUM_PRIVATE_COMBOS].copy_from_slice(oop_norm_1326);
    let ip_off = oop_off + NUM_PRIVATE_COMBOS;
    input[ip_off..ip_off + NUM_PRIVATE_COMBOS].copy_from_slice(ip_norm_1326);

    let meta_off = ip_off + NUM_PRIVATE_COMBOS;
    let pot_f = pot.max(1) as f32;
    let stack_f = eff_stack as f32;
    let spr = stack_f / pot_f;
    input[meta_off] = (1.0 + spr).ln() / 4.0;
    input[meta_off + 1] = pot_f / (pot_f + 2.0 * stack_f).max(1.0);
    let n = board.cards().len();
    input[meta_off + 2] = if n == 3 { 1.0 } else { 0.0 };
    input[meta_off + 3] = if n == 4 { 1.0 } else { 0.0 };
    input[meta_off + 4] = if n == 5 { 1.0 } else { 0.0 };
    input
}

const LEAF_CACHE_SHARDS: usize = 64;
const LEAF_CACHE_MAX_PER_SHARD: usize = 128;

#[derive(Debug, Clone)]
struct CachedLeafPred {
    pred_oop: Vec<f32>,
    pred_ip: Vec<f32>,
    shift: f32,
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn leaf_pbs_hash128(
    board: &Board,
    pot: u32,
    eff_stack: u32,
    can_donk: bool,
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
) -> (u64, u64) {
    let board_mask = board
        .cards()
        .iter()
        .fold(0u64, |acc, c| acc | (1u64 << c.index()));
    let donk_bit = if can_donk { 0x517C_C1B7_2722_0A95u64 } else { 0u64 };
    let mut h1 = mix64(board_mask ^ ((pot as u64) << 32) ^ (eff_stack as u64) ^ donk_bit);
    let mut h2 = mix64(
        board_mask
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(((oop_combos.len() as u64) << 32) | (ip_combos.len() as u64)),
    );
    for cw in oop_combos {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let bits = oop_norm[idx].to_bits() as u64;
            let v = ((idx as u64) << 32) | bits;
            h1 = mix64(h1 ^ v);
            h2 = h2.wrapping_mul(0xD6E8_FEB8_6659_FD93).wrapping_add(v);
        }
    }
    h1 = mix64(h1 ^ 0xA5A5_5A5A_1234_5678);
    for cw in ip_combos {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let bits = ip_norm[idx].to_bits() as u64;
            let v = ((idx as u64) << 32) | bits;
            h1 = mix64(h1 ^ v);
            h2 = h2.wrapping_mul(0xA076_1D64_78BD_642F).wrapping_add(v);
        }
    }
    (h1, h2)
}

/// Next-gen Equity+Blocker-Residual Set DEVN (`PDRVN002`):
/// 100% suit-invariant global range/nut/draw encoder + equivariant per-combo strategic residual decoder
/// with exact showdown-equity skip connection (`pred_ev[h] = eq[h] + delta_h`).
#[derive(Debug, Clone)]
pub struct EquitySetValueNetModel {
    pub global_in: usize,
    pub combo_in: usize,
    pub global_h: usize,
    pub context_dim: usize,
    pub combo_h: usize,
    pub street_tag: u32,
    // Global encoder
    pub g_in_proj: LinearWeights,
    pub g_in_norm: LayerNormWeights,
    pub g_blocks: Vec<ResBlockWeights>,
    pub g_out_norm: LayerNormWeights,
    pub g_out_proj: LinearWeights,
    // Per-combo shared strategic decoder
    pub c_g_proj: LinearWeights,
    pub c_f_proj: LinearWeights,
    pub c_in_norm: LayerNormWeights,
    pub c_blocks: Vec<ResBlockWeights>,
    pub c_out_norm: LayerNormWeights,
    pub c_out_proj: LinearWeights,
}

#[derive(Default)]
struct EqV2Scratch {
    g_state: Vec<f32>,
    g_buf1: Vec<f32>,
    g_buf2: Vec<f32>,
    g_ctx: Vec<f32>,
    g_emb: Vec<f32>,
    c_state: Vec<[f32; 16]>,
    c_buf1: Vec<[f32; 16]>,
    c_buf2: Vec<[f32; 16]>,
    oop_pos: Vec<(usize, usize)>,
    oop_feats: Vec<[f32; EQV2_COMBO_DIM]>,
    ip_pos: Vec<(usize, usize)>,
    ip_feats: Vec<[f32; EQV2_COMBO_DIM]>,
    oop_deltas: Vec<f32>,
    ip_deltas: Vec<f32>,
    c1_oop: Vec<f32>,
    c1_ip: Vec<f32>,
    pool_in: Vec<f32>,
    pool_ln: Vec<f32>,
    pool_h: Vec<f32>,
    pool_ctx: Vec<f32>,
}

#[derive(Default)]
struct V4Scratch {
    c1_oop: Vec<f32>,
    c1_ip: Vec<f32>,
    blk_oop: Vec<f32>,
    blk_ip: Vec<f32>,
    card_emb: Vec<f32>,
    card_mass: Vec<f32>,
    oop_slot: Vec<i32>,
    ip_slot: Vec<i32>,
    wo: Vec<f32>,
    wi: Vec<f32>,
    pma_k: Vec<f32>,
    pma_v: Vec<f32>,
    pma_scores: Vec<f32>,
    pma_tmp: Vec<f32>,
    tokens: Vec<f32>,
    tok_q: Vec<f32>,
    tok_k: Vec<f32>,
    tok_v: Vec<f32>,
    tok_o: Vec<f32>,
    x_kt: Vec<f32>,
    x_vt: Vec<f32>,
    ffn_buf: Vec<[f32; 16]>,
}

#[derive(Default)]
struct V5Scratch {
    c_oop: Vec<f32>,
    c_ip: Vec<f32>,
    blk_oop: Vec<f32>,
    blk_ip: Vec<f32>,
    dom_oop: Vec<f32>,
    dom_ip: Vec<f32>,
    card_emb: Vec<f32>,
    card_mass: Vec<f32>,
    oop_slot: Vec<i32>,
    ip_slot: Vec<i32>,
    wo: Vec<f32>,
    wi: Vec<f32>,
    eq_o: Vec<f32>,
    eq_i: Vec<f32>,
    p_tie_o: Vec<f32>,
    p_tie_i: Vec<f32>,
    vol_o: Vec<f32>,
    vol_i: Vec<f32>,
    m_opp_o: Vec<f32>,
    m_opp_i: Vec<f32>,
    oop_feats_v14: Vec<[f32; EQV2_COMBO_DIM_V14]>,
    ip_feats_v14: Vec<[f32; EQV2_COMBO_DIM_V14]>,
    spec_oop: Vec<[f32; 16]>,
    spec_ip: Vec<[f32; 16]>,
    ctx_silu: Vec<f32>,
    ada_mod: Vec<f32>,
    bin_mass: Vec<f32>,
    bin_mass_o: Vec<f32>,
    bin_mass_i: Vec<f32>,
    jn: Vec<f32>,
    jn_row: Vec<f32>,
    jn_col: Vec<f32>,
    bin_emb: Vec<f32>,
    t_oop: Vec<f32>,
    t_ip: Vec<f32>,
    tokens: Vec<f32>,
    tok_cn: Vec<f32>,
    tok_cv: Vec<f32>,
    tok_q: Vec<f32>,
    tok_k: Vec<f32>,
    tok_v: Vec<f32>,
    tok_o: Vec<f32>,
    state2: Vec<[f32; 16]>,
    buf2_1: Vec<[f32; 16]>,
    ffn_buf: Vec<[f32; 16]>,
    // Zero-alloc reusable buffers for PDRVN015 & PDRVN016 tournament risk adapters & projection
    risk_c1_o: Vec<f32>,
    risk_c1_i: Vec<f32>,
    risk_dom_o: Vec<f32>,
    risk_dom_i: Vec<f32>,
    risk_dec_o: Vec<f32>,
    risk_dec_i: Vec<f32>,
    risk_tau_in: Vec<f32>,
    ko_o: Vec<f32>,
    ko_i: Vec<f32>,
    weight_oop: Vec<f32>,
    weight_ip: Vec<f32>,
}

/// Precomputed exact board-suit orbit decomposition for `EquityGridDominanceV5` leaf inference.
/// Deduplicates per-combo MLP/AdaLN/blocker/readout GEMMs across suit-isomorphic orbit twins
/// (~1.75x fewer combos on Two-Tone/Paired flops, ~3.8x fewer on Monotone/Trips flops) while
/// keeping every 52-card removal aggregation (`card_oct`, `card_emb`, `card_mass`, `Jn`) 100% exact!
pub(crate) struct LeafOrbitPlan {
    pub(crate) is_nontrivial: bool,
    pub(crate) oop_full_pos: Vec<(usize, usize)>,
    pub(crate) ip_full_pos: Vec<(usize, usize)>,
    pub(crate) oop_gen_perms: Vec<Vec<u16>>,
    pub(crate) ip_gen_perms: Vec<Vec<u16>>,
    pub(crate) oop_rep_pos: Vec<(usize, usize)>,
    pub(crate) oop_rep_mult: Vec<f32>,
    pub(crate) oop_to_rep: Vec<u16>,
    pub(crate) ip_rep_pos: Vec<(usize, usize)>,
    pub(crate) ip_rep_mult: Vec<f32>,
    pub(crate) ip_to_rep: Vec<u16>,
}

thread_local! {
    static VNET2_SCRATCH: RefCell<EqV2Scratch> = RefCell::new(EqV2Scratch::default());
    static VNET4_SCRATCH: RefCell<V4Scratch> = RefCell::new(V4Scratch::default());
    static VNET5_SCRATCH: RefCell<V5Scratch> = RefCell::new(V5Scratch::default());
    static LEAF_ORBIT_L1: RefCell<HashMap<(u64, u64, u64), Arc<LeafOrbitPlan>>> =
        RefCell::new(HashMap::with_capacity(32));
}

#[inline]
fn hash_combo_slice(board: &Board, combos: &[ComboWeight], seed: u64) -> u64 {
    let mut h = seed ^ (combos.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for cw in combos {
        if board.contains(cw.first) || board.contains(cw.second) {
            continue;
        }
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            h = h
                .wrapping_mul(0xD6E8_FEB8_6659_FD93)
                .wrapping_add(idx as u64 + 1);
            h ^= h >> 27;
        }
    }
    h
}

fn build_leaf_orbit_plan(
    board: &Board,
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
) -> LeafOrbitPlan {
    let mut oop_full_pos = Vec::with_capacity(oop_combos.len());
    let mut oop_idx_to_k = [-1i32; NUM_PRIVATE_COMBOS];
    for (i, cw) in oop_combos.iter().enumerate() {
        if board.contains(cw.first) || board.contains(cw.second) {
            continue;
        }
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            oop_idx_to_k[idx] = oop_full_pos.len() as i32;
            oop_full_pos.push((i, idx));
        }
    }
    let mut ip_full_pos = Vec::with_capacity(ip_combos.len());
    let mut ip_idx_to_k = [-1i32; NUM_PRIVATE_COMBOS];
    for (j, cw) in ip_combos.iter().enumerate() {
        if board.contains(cw.first) || board.contains(cw.second) {
            continue;
        }
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            ip_idx_to_k[idx] = ip_full_pos.len() as i32;
            ip_full_pos.push((j, idx));
        }
    }

    let valid_perms: Vec<SuitPermutation> = all_suit_permutations()
        .into_iter()
        .filter(|p| board.cards().iter().all(|&c| board.contains(p.apply_card(c))))
        .filter(|p| {
            oop_full_pos.iter().all(|&(i, _)| {
                let cw = oop_combos[i];
                combo_index_1326(p.apply_card(cw.first), p.apply_card(cw.second))
                    .is_some_and(|p_idx| oop_idx_to_k[p_idx] >= 0)
            }) && ip_full_pos.iter().all(|&(j, _)| {
                let cw = ip_combos[j];
                combo_index_1326(p.apply_card(cw.first), p.apply_card(cw.second))
                    .is_some_and(|p_idx| ip_idx_to_k[p_idx] >= 0)
            })
        })
        .collect();

    if valid_perms.len() <= 1 || oop_full_pos.is_empty() || ip_full_pos.is_empty() {
        return LeafOrbitPlan {
            is_nontrivial: false,
            oop_full_pos,
            ip_full_pos,
            oop_gen_perms: Vec::new(),
            ip_gen_perms: Vec::new(),
            oop_rep_pos: Vec::new(),
            oop_rep_mult: Vec::new(),
            oop_to_rep: Vec::new(),
            ip_rep_pos: Vec::new(),
            ip_rep_mult: Vec::new(),
            ip_to_rep: Vec::new(),
        };
    }

    let gens = minimal_suit_generators(&valid_perms);
    let build_side = |combos: &[ComboWeight],
                      full_pos: &[(usize, usize)],
                      idx_to_k: &[i32; NUM_PRIVATE_COMBOS]| {
        let mut gen_perms = Vec::with_capacity(gens.len());
        for &g in &gens {
            let mut map = vec![0u16; full_pos.len()];
            for (k, &(ci, _)) in full_pos.iter().enumerate() {
                let cw = combos[ci];
                let p_idx = combo_index_1326(g.apply_card(cw.first), g.apply_card(cw.second))
                    .expect("valid perm");
                map[k] = idx_to_k[p_idx] as u16;
            }
            gen_perms.push(map);
        }
        let mut vis = vec![false; full_pos.len()];
        let mut rep_pos = Vec::with_capacity(full_pos.len());
        let mut rep_mult = Vec::with_capacity(full_pos.len());
        let mut to_rep = vec![0u16; full_pos.len()];
        for k0 in 0..full_pos.len() {
            if vis[k0] {
                continue;
            }
            let r_idx = rep_pos.len() as u16;
            rep_pos.push(full_pos[k0]);
            let cw = combos[full_pos[k0].0];
            let mut cnt = 0usize;
            for &p in &valid_perms {
                let p_idx = combo_index_1326(p.apply_card(cw.first), p.apply_card(cw.second))
                    .expect("valid perm");
                let pk = idx_to_k[p_idx] as usize;
                if !vis[pk] {
                    vis[pk] = true;
                    to_rep[pk] = r_idx;
                    cnt += 1;
                }
            }
            rep_mult.push(cnt as f32);
        }
        (gen_perms, rep_pos, rep_mult, to_rep)
    };

    let (oop_gen_perms, oop_rep_pos, oop_rep_mult, oop_to_rep) =
        build_side(oop_combos, &oop_full_pos, &oop_idx_to_k);
    let (ip_gen_perms, ip_rep_pos, ip_rep_mult, ip_to_rep) =
        build_side(ip_combos, &ip_full_pos, &ip_idx_to_k);
    let is_nontrivial =
        oop_rep_pos.len() < oop_full_pos.len() || ip_rep_pos.len() < ip_full_pos.len();
    LeafOrbitPlan {
        is_nontrivial,
        oop_full_pos,
        ip_full_pos,
        oop_gen_perms,
        ip_gen_perms,
        oop_rep_pos,
        oop_rep_mult,
        oop_to_rep,
        ip_rep_pos,
        ip_rep_mult,
        ip_to_rep,
    }
}

pub(crate) fn cached_leaf_orbit_plan(
    board: &Board,
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
) -> Arc<LeafOrbitPlan> {
    let board_mask = board
        .cards()
        .iter()
        .fold(0u64, |acc, c| acc | (1u64 << c.index()));
    let h_o = hash_combo_slice(board, oop_combos, 0xA5A5_5A5A_1234_5678);
    let h_i = hash_combo_slice(board, ip_combos, 0xD6E8_FEB8_6659_FD93);
    let key = (board_mask, h_o, h_i);
    if let Some(hit) = LEAF_ORBIT_L1.with(|tl| tl.borrow().get(&key).cloned()) {
        return hit;
    }
    let plan = Arc::new(build_leaf_orbit_plan(board, oop_combos, ip_combos));
    LEAF_ORBIT_L1.with(|tl| {
        let mut map = tl.borrow_mut();
        if map.len() >= 64 {
            map.clear();
        }
        map.insert(key, Arc::clone(&plan));
    });
    plan
}

#[inline]
pub(crate) fn leaf_orbit_matches_norms(
    plan: &LeafOrbitPlan,
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
) -> bool {
    if !plan.is_nontrivial {
        return false;
    }
    let mut max_o = 0.0f32;
    for &(_, idx) in &plan.oop_full_pos {
        let w = oop_norm[idx];
        if w > max_o {
            max_o = w;
        }
    }
    let mut max_i = 0.0f32;
    for &(_, idx) in &plan.ip_full_pos {
        let w = ip_norm[idx];
        if w > max_i {
            max_i = w;
        }
    }
    let tol_o = 2e-5 * max_o.max(1e-8);
    let tol_i = 2e-5 * max_i.max(1e-8);
    for gmap in &plan.oop_gen_perms {
        for (k, &pk_u16) in gmap.iter().enumerate() {
            let pk = pk_u16 as usize;
            if pk <= k {
                continue;
            }
            if (oop_norm[plan.oop_full_pos[k].1] - oop_norm[plan.oop_full_pos[pk].1]).abs() > tol_o
            {
                return false;
            }
        }
    }
    for gmap in &plan.ip_gen_perms {
        for (k, &pk_u16) in gmap.iter().enumerate() {
            let pk = pk_u16 as usize;
            if pk <= k {
                continue;
            }
            if (ip_norm[plan.ip_full_pos[k].1] - ip_norm[plan.ip_full_pos[pk].1]).abs() > tol_i {
                return false;
            }
        }
    }
    true
}

impl EquitySetValueNetModel {
    pub fn read_after_magic<R: Read>(r: &mut R) -> Result<Self, String> {
        let global_in = read_u32(r)? as usize;
        let combo_in = read_u32(r)? as usize;
        let global_h = read_u32(r)? as usize;
        let global_blocks = read_u32(r)? as usize;
        let context_dim = read_u32(r)? as usize;
        let combo_h = read_u32(r)? as usize;
        let combo_blocks = read_u32(r)? as usize;
        let street_tag = read_u32(r)?;
        if global_in != EQV2_GLOBAL_DIM || combo_in != EQV2_COMBO_DIM {
            return Err(format!(
                "unexpected pdrvn2 dims global_in={global_in} combo_in={combo_in} (expected {EQV2_GLOBAL_DIM}/{EQV2_COMBO_DIM})"
            ));
        }
        let g_in_proj = read_linear(r, global_in, global_h)?;
        let g_in_norm = read_ln(r, global_h)?;
        let mut g_blocks = Vec::with_capacity(global_blocks);
        for _ in 0..global_blocks {
            g_blocks.push(ResBlockWeights {
                norm1: read_ln(r, global_h)?,
                fc1: read_linear(r, global_h, global_h)?,
                norm2: read_ln(r, global_h)?,
                fc2: read_linear(r, global_h, global_h)?,
            });
        }
        let g_out_norm = read_ln(r, global_h)?;
        let g_out_proj = read_linear(r, global_h, context_dim)?;

        let c_g_proj = read_linear(r, context_dim, combo_h)?;
        let c_f_proj = read_linear(r, combo_in, combo_h)?;
        let c_in_norm = read_ln(r, combo_h)?;
        let mut c_blocks = Vec::with_capacity(combo_blocks);
        for _ in 0..combo_blocks {
            c_blocks.push(ResBlockWeights {
                norm1: read_ln(r, combo_h)?,
                fc1: read_linear(r, combo_h, combo_h)?,
                norm2: read_ln(r, combo_h)?,
                fc2: read_linear(r, combo_h, combo_h)?,
            });
        }
        let c_out_norm = read_ln(r, combo_h)?;
        let c_out_proj = read_linear(r, combo_h, 1)?;
        Ok(Self {
            global_in,
            combo_in,
            global_h,
            context_dim,
            combo_h,
            street_tag,
            g_in_proj,
            g_in_norm,
            g_blocks,
            g_out_norm,
            g_out_proj,
            c_g_proj,
            c_f_proj,
            c_in_norm,
            c_blocks,
            c_out_norm,
            c_out_proj,
        })
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<(), String> {
        w.write_all(PDRVN2_MAGIC)
            .map_err(|e| format!("write pdrvn2 magic failed: {e}"))?;
        write_u32(w, self.global_in as u32)?;
        write_u32(w, self.combo_in as u32)?;
        write_u32(w, self.global_h as u32)?;
        write_u32(w, self.g_blocks.len() as u32)?;
        write_u32(w, self.context_dim as u32)?;
        write_u32(w, self.combo_h as u32)?;
        write_u32(w, self.c_blocks.len() as u32)?;
        write_u32(w, self.street_tag)?;
        write_linear(w, &self.g_in_proj)?;
        write_ln(w, &self.g_in_norm)?;
        for b in &self.g_blocks {
            write_ln(w, &b.norm1)?;
            write_linear(w, &b.fc1)?;
            write_ln(w, &b.norm2)?;
            write_linear(w, &b.fc2)?;
        }
        write_ln(w, &self.g_out_norm)?;
        write_linear(w, &self.g_out_proj)?;
        write_linear(w, &self.c_g_proj)?;
        write_linear(w, &self.c_f_proj)?;
        write_ln(w, &self.c_in_norm)?;
        for b in &self.c_blocks {
            write_ln(w, &b.norm1)?;
            write_linear(w, &b.fc1)?;
            write_ln(w, &b.norm2)?;
            write_linear(w, &b.fc2)?;
        }
        write_ln(w, &self.c_out_norm)?;
        write_linear(w, &self.c_out_proj)?;
        Ok(())
    }

    pub fn neutral_test_model(street_tag: u32) -> Self {
        let z_ln = |d: usize| LayerNormWeights {
            weight: vec![1.0; d],
            bias: vec![0.0; d],
        };
        let z_lin = |i: usize, o: usize| LinearWeights::new(i, o, vec![0.0; i * o], vec![0.0; o]);
        let gh = 64;
        let cd = 32;
        let ch = 32;
        Self {
            global_in: EQV2_GLOBAL_DIM,
            combo_in: EQV2_COMBO_DIM,
            global_h: gh,
            context_dim: cd,
            combo_h: ch,
            street_tag,
            g_in_proj: z_lin(EQV2_GLOBAL_DIM, gh),
            g_in_norm: z_ln(gh),
            g_blocks: vec![ResBlockWeights {
                norm1: z_ln(gh),
                fc1: z_lin(gh, gh),
                norm2: z_ln(gh),
                fc2: z_lin(gh, gh),
            }],
            g_out_norm: z_ln(gh),
            g_out_proj: z_lin(gh, cd),
            c_g_proj: z_lin(cd, ch),
            c_f_proj: z_lin(EQV2_COMBO_DIM, ch),
            c_in_norm: z_ln(ch),
            c_blocks: vec![ResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
            }],
            c_out_norm: z_ln(ch),
            c_out_proj: z_lin(ch, 1),
        }
    }

    /// Encode global context once per leaf into `g_emb_out` (`len == combo_h`), reusing scratch.
    pub fn forward_global_emb_into(
        &self,
        g_in: &[f32; EQV2_GLOBAL_DIM],
        state: &mut Vec<f32>,
        buf1: &mut Vec<f32>,
        buf2: &mut Vec<f32>,
        ctx: &mut Vec<f32>,
        g_emb_out: &mut Vec<f32>,
    ) {
        let gh = self.global_h;
        state.resize(gh, 0.0);
        buf1.resize(gh, 0.0);
        buf2.resize(gh, 0.0);
        ctx.resize(self.context_dim, 0.0);
        g_emb_out.resize(self.combo_h, 0.0);

        linear_forward(&self.g_in_proj, g_in, buf1);
        layer_norm_into(&self.g_in_norm, buf1, state);
        silu_inplace(state);
        for b in &self.g_blocks {
            layer_norm_into(&b.norm1, state, buf1);
            linear_forward(&b.fc1, buf1, buf2);
            silu_inplace(buf2);
            layer_norm_into(&b.norm2, buf2, buf1);
            linear_forward(&b.fc2, buf1, buf2);
            for (s, &d) in state.iter_mut().zip(buf2.iter()) {
                *s += d;
            }
        }
        layer_norm_into(&self.g_out_norm, state, buf1);
        linear_forward(&self.g_out_proj, buf1, ctx);
        linear_forward(&self.c_g_proj, ctx, g_emb_out);
    }

    /// Encode global context once per leaf -> `g_emb[combo_h]`.
    pub fn forward_global_emb(&self, g_in: &[f32; EQV2_GLOBAL_DIM]) -> Vec<f32> {
        let mut state = Vec::new();
        let mut buf1 = Vec::new();
        let mut buf2 = Vec::new();
        let mut ctx = Vec::new();
        let mut g_emb = Vec::new();
        self.forward_global_emb_into(g_in, &mut state, &mut buf1, &mut buf2, &mut ctx, &mut g_emb);
        g_emb
    }

    /// Evaluate strategic residuals `delta` for a batch of combos (up to 16 at a time in `[H][16]`
    /// SIMD-friendly layout), reusing caller-provided scratch buffers with zero allocations.
    pub fn forward_combos_batched_with_scratch(
        &self,
        g_emb: &[f32],
        feats: &[[f32; EQV2_COMBO_DIM]],
        out_deltas: &mut [f32],
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        debug_assert_eq!(feats.len(), out_deltas.len());
        let ch = self.combo_h;
        const B: usize = 16;

        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);
        let mut fin = [[0.0f32; B]; EQV2_COMBO_DIM];

        let mut start = 0usize;
        while start < feats.len() {
            let count = (feats.len() - start).min(B);
            for k in 0..EQV2_COMBO_DIM {
                for b in 0..count {
                    fin[k][b] = feats[start + b][k];
                }
                for b in count..B {
                    fin[k][b] = 0.0;
                }
            }

            // buf1 = c_f_proj(fin) + g_emb
            for o in 0..ch {
                let row = &self.c_f_proj.weight[o * EQV2_COMBO_DIM..(o + 1) * EQV2_COMBO_DIM];
                let mut acc = [self.c_f_proj.bias[o] + g_emb[o]; B];
                for k in 0..EQV2_COMBO_DIM {
                    let w = row[k];
                    let xk = &fin[k];
                    for b in 0..B {
                        acc[b] += w * xk[b];
                    }
                }
                buf1[o] = acc;
            }

            layer_norm_batch16(&self.c_in_norm, buf1, state);
            silu_batch16(state);

            for blk in &self.c_blocks {
                layer_norm_batch16(&blk.norm1, state, buf1);
                linear_batch16(&blk.fc1, buf1, buf2);
                silu_batch16(buf2);
                layer_norm_batch16(&blk.norm2, buf2, buf1);
                linear_batch16(&blk.fc2, buf1, buf2);
                for o in 0..ch {
                    for b in 0..B {
                        state[o][b] += buf2[o][b];
                    }
                }
            }

            layer_norm_batch16(&self.c_out_norm, state, buf1);
            let mut acc = [self.c_out_proj.bias[0]; B];
            for j in 0..ch {
                let w = self.c_out_proj.weight[j];
                let xj = &buf1[j];
                for b in 0..B {
                    acc[b] += w * xj[b];
                }
            }
            out_deltas[start..start + count].copy_from_slice(&acc[..count]);
            start += count;
        }
    }

    pub fn forward_combos_batched(
        &self,
        g_emb: &[f32],
        feats: &[[f32; EQV2_COMBO_DIM]],
        out_deltas: &mut [f32],
    ) {
        let mut state = Vec::new();
        let mut buf1 = Vec::new();
        let mut buf2 = Vec::new();
        self.forward_combos_batched_with_scratch(
            g_emb,
            feats,
            out_deltas,
            &mut state,
            &mut buf1,
            &mut buf2,
        );
    }

    /// Evaluate strategic residual `delta_h` for one combo using precomputed `g_emb`.
    #[allow(dead_code)]
    #[inline]
    pub fn forward_combo_delta(
        &self,
        g_emb: &[f32],
        f_h: &[f32; EQV2_COMBO_DIM],
        state: &mut [f32],
        buf1: &mut [f32],
        buf2: &mut [f32],
    ) -> f32 {
        linear_forward(&self.c_f_proj, f_h, buf1);
        for (b, &g) in buf1.iter_mut().zip(g_emb) {
            *b += g;
        }
        layer_norm_into(&self.c_in_norm, buf1, state);
        silu_inplace(state);
        for b in &self.c_blocks {
            layer_norm_into(&b.norm1, state, buf1);
            linear_forward(&b.fc1, buf1, buf2);
            silu_inplace(buf2);
            layer_norm_into(&b.norm2, buf2, buf1);
            linear_forward(&b.fc2, buf1, buf2);
            for (s, &d) in state.iter_mut().zip(buf2.iter()) {
                *s += d;
            }
        }
        layer_norm_into(&self.c_out_norm, state, buf1);
        self.c_out_proj.bias[0] + dot_f32(&self.c_out_proj.weight, buf1)
    }
}

/// Next-Gen Two-Round Cross-Range DeepSet Equity+Blocker-Residual DEVN (`PDRVN003`):
/// Round-1 per-combo residual encoder -> exact reach-weighted OOP/IP mean & RMS pooling ->
/// Round-2 cross-range conditioned per-combo decoder with exact showdown-equity skip.
#[derive(Debug, Clone)]
pub struct TwoRoundDeepSetValueNetModel {
    pub global_in: usize,
    pub combo_in: usize,
    pub global_h: usize,
    pub context_dim: usize,
    pub combo_h: usize,
    pub street_tag: u32,
    pub g_in_proj: LinearWeights,
    pub g_in_norm: LayerNormWeights,
    pub g_blocks: Vec<ResBlockWeights>,
    pub g_out_norm: LayerNormWeights,
    pub g_out_proj: LinearWeights,
    pub c1_g_proj: LinearWeights,
    pub c1_f_proj: LinearWeights,
    pub c1_in_norm: LayerNormWeights,
    pub c1_block: ResBlockWeights,
    pub pool_norm: LayerNormWeights,
    pub pool_fc1: LinearWeights,
    pub pool_fc2: LinearWeights,
    pub c2_block: ResBlockWeights,
    pub c2_out_norm: LayerNormWeights,
    pub c2_out_proj: LinearWeights,
}

impl TwoRoundDeepSetValueNetModel {
    pub fn read_after_magic<R: Read>(r: &mut R) -> Result<Self, String> {
        let global_in = read_u32(r)? as usize;
        let combo_in = read_u32(r)? as usize;
        let global_h = read_u32(r)? as usize;
        let global_blocks = read_u32(r)? as usize;
        let context_dim = read_u32(r)? as usize;
        let combo_h = read_u32(r)? as usize;
        let street_tag = read_u32(r)?;
        if global_in != EQV2_GLOBAL_DIM || combo_in != EQV2_COMBO_DIM {
            return Err(format!(
                "unexpected pdrvn3 dims global_in={global_in} combo_in={combo_in} (expected {EQV2_GLOBAL_DIM}/{EQV2_COMBO_DIM})"
            ));
        }
        let g_in_proj = read_linear(r, global_in, global_h)?;
        let g_in_norm = read_ln(r, global_h)?;
        let mut g_blocks = Vec::with_capacity(global_blocks);
        for _ in 0..global_blocks {
            g_blocks.push(ResBlockWeights {
                norm1: read_ln(r, global_h)?,
                fc1: read_linear(r, global_h, global_h)?,
                norm2: read_ln(r, global_h)?,
                fc2: read_linear(r, global_h, global_h)?,
            });
        }
        let g_out_norm = read_ln(r, global_h)?;
        let g_out_proj = read_linear(r, global_h, context_dim)?;

        let c1_g_proj = read_linear(r, context_dim, combo_h)?;
        let c1_f_proj = read_linear(r, combo_in, combo_h)?;
        let c1_in_norm = read_ln(r, combo_h)?;
        let c1_block = ResBlockWeights {
            norm1: read_ln(r, combo_h)?,
            fc1: read_linear(r, combo_h, combo_h)?,
            norm2: read_ln(r, combo_h)?,
            fc2: read_linear(r, combo_h, combo_h)?,
        };

        let pool_norm = read_ln(r, combo_h * 4)?;
        let pool_fc1 = read_linear(r, combo_h * 4, combo_h)?;
        let pool_fc2 = read_linear(r, combo_h, combo_h)?;

        let c2_block = ResBlockWeights {
            norm1: read_ln(r, combo_h)?,
            fc1: read_linear(r, combo_h, combo_h)?,
            norm2: read_ln(r, combo_h)?,
            fc2: read_linear(r, combo_h, combo_h)?,
        };
        let c2_out_norm = read_ln(r, combo_h)?;
        let c2_out_proj = read_linear(r, combo_h, 1)?;
        Ok(Self {
            global_in,
            combo_in,
            global_h,
            context_dim,
            combo_h,
            street_tag,
            g_in_proj,
            g_in_norm,
            g_blocks,
            g_out_norm,
            g_out_proj,
            c1_g_proj,
            c1_f_proj,
            c1_in_norm,
            c1_block,
            pool_norm,
            pool_fc1,
            pool_fc2,
            c2_block,
            c2_out_norm,
            c2_out_proj,
        })
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<(), String> {
        w.write_all(PDRVN3_MAGIC)
            .map_err(|e| format!("write pdrvn3 magic failed: {e}"))?;
        write_u32(w, self.global_in as u32)?;
        write_u32(w, self.combo_in as u32)?;
        write_u32(w, self.global_h as u32)?;
        write_u32(w, self.g_blocks.len() as u32)?;
        write_u32(w, self.context_dim as u32)?;
        write_u32(w, self.combo_h as u32)?;
        write_u32(w, self.street_tag)?;
        write_linear(w, &self.g_in_proj)?;
        write_ln(w, &self.g_in_norm)?;
        for b in &self.g_blocks {
            write_ln(w, &b.norm1)?;
            write_linear(w, &b.fc1)?;
            write_ln(w, &b.norm2)?;
            write_linear(w, &b.fc2)?;
        }
        write_ln(w, &self.g_out_norm)?;
        write_linear(w, &self.g_out_proj)?;
        write_linear(w, &self.c1_g_proj)?;
        write_linear(w, &self.c1_f_proj)?;
        write_ln(w, &self.c1_in_norm)?;
        write_ln(w, &self.c1_block.norm1)?;
        write_linear(w, &self.c1_block.fc1)?;
        write_ln(w, &self.c1_block.norm2)?;
        write_linear(w, &self.c1_block.fc2)?;
        write_ln(w, &self.pool_norm)?;
        write_linear(w, &self.pool_fc1)?;
        write_linear(w, &self.pool_fc2)?;
        write_ln(w, &self.c2_block.norm1)?;
        write_linear(w, &self.c2_block.fc1)?;
        write_ln(w, &self.c2_block.norm2)?;
        write_linear(w, &self.c2_block.fc2)?;
        write_ln(w, &self.c2_out_norm)?;
        write_linear(w, &self.c2_out_proj)?;
        Ok(())
    }

    pub fn neutral_test_model(street_tag: u32) -> Self {
        let z_ln = |d: usize| LayerNormWeights {
            weight: vec![1.0; d],
            bias: vec![0.0; d],
        };
        let z_lin = |i: usize, o: usize| LinearWeights::new(i, o, vec![0.0; i * o], vec![0.0; o]);
        let gh = 64;
        let cd = 32;
        let ch = 32;
        Self {
            global_in: EQV2_GLOBAL_DIM,
            combo_in: EQV2_COMBO_DIM,
            global_h: gh,
            context_dim: cd,
            combo_h: ch,
            street_tag,
            g_in_proj: z_lin(EQV2_GLOBAL_DIM, gh),
            g_in_norm: z_ln(gh),
            g_blocks: vec![ResBlockWeights {
                norm1: z_ln(gh),
                fc1: z_lin(gh, gh),
                norm2: z_ln(gh),
                fc2: z_lin(gh, gh),
            }],
            g_out_norm: z_ln(gh),
            g_out_proj: z_lin(gh, cd),
            c1_g_proj: z_lin(cd, ch),
            c1_f_proj: z_lin(EQV2_COMBO_DIM, ch),
            c1_in_norm: z_ln(ch),
            c1_block: ResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
            },
            pool_norm: z_ln(ch * 4),
            pool_fc1: z_lin(ch * 4, ch),
            pool_fc2: z_lin(ch, ch),
            c2_block: ResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
            },
            c2_out_norm: z_ln(ch),
            c2_out_proj: z_lin(ch, 1),
        }
    }

    pub fn forward_global_emb_into(
        &self,
        g_in: &[f32; EQV2_GLOBAL_DIM],
        state: &mut Vec<f32>,
        buf1: &mut Vec<f32>,
        buf2: &mut Vec<f32>,
        ctx: &mut Vec<f32>,
        g_emb_out: &mut Vec<f32>,
    ) {
        let gh = self.global_h;
        state.resize(gh, 0.0);
        buf1.resize(gh, 0.0);
        buf2.resize(gh, 0.0);
        ctx.resize(self.context_dim, 0.0);
        g_emb_out.resize(self.combo_h, 0.0);

        linear_forward(&self.g_in_proj, g_in, buf1);
        layer_norm_into(&self.g_in_norm, buf1, state);
        silu_inplace(state);
        for b in &self.g_blocks {
            layer_norm_into(&b.norm1, state, buf1);
            linear_forward(&b.fc1, buf1, buf2);
            silu_inplace(buf2);
            layer_norm_into(&b.norm2, buf2, buf1);
            linear_forward(&b.fc2, buf1, buf2);
            for (s, &d) in state.iter_mut().zip(buf2.iter()) {
                *s += d;
            }
        }
        layer_norm_into(&self.g_out_norm, state, buf1);
        linear_forward(&self.g_out_proj, buf1, ctx);
        linear_forward(&self.c1_g_proj, ctx, g_emb_out);
    }

    /// Round 1: encode `feats` into flat `[N, combo_h]` embeddings using 16-wide AVX-512 batching.
    pub fn forward_round1_into(
        &self,
        g_emb: &[f32],
        feats: &[[f32; EQV2_COMBO_DIM]],
        out_emb: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        const B: usize = 16;
        out_emb.resize(feats.len() * ch, 0.0);
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);
        let mut fin = [[0.0f32; B]; EQV2_COMBO_DIM];

        let mut start = 0usize;
        while start < feats.len() {
            let count = (feats.len() - start).min(B);
            for k in 0..EQV2_COMBO_DIM {
                for b in 0..count {
                    fin[k][b] = feats[start + b][k];
                }
                for b in count..B {
                    fin[k][b] = 0.0;
                }
            }
            linear_batch16(&self.c1_f_proj, &fin, buf1);
            for o in 0..ch {
                let g = g_emb[o];
                let row = &mut buf1[o];
                for b in 0..B {
                    row[b] += g;
                }
            }
            layer_norm_batch16(&self.c1_in_norm, buf1, state);
            silu_batch16(state);

            layer_norm_batch16(&self.c1_block.norm1, state, buf1);
            linear_batch16(&self.c1_block.fc1, buf1, buf2);
            silu_batch16(buf2);
            layer_norm_batch16(&self.c1_block.norm2, buf2, buf1);
            linear_batch16(&self.c1_block.fc2, buf1, buf2);
            for o in 0..ch {
                for b in 0..B {
                    state[o][b] += buf2[o][b];
                }
            }
            for b in 0..count {
                let dst = &mut out_emb[(start + b) * ch..(start + b + 1) * ch];
                for o in 0..ch {
                    dst[o] = state[o][b];
                }
            }
            start += count;
        }
    }

    /// Round 2: condition `c1_emb` (`[N, combo_h]`) on cross-range `p_ctx` (`[combo_h]`) -> `out_deltas`.
    pub fn forward_round2_into(
        &self,
        c1_emb: &[f32],
        n_combos: usize,
        p_ctx: &[f32],
        out_deltas: &mut [f32],
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        const B: usize = 16;
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);

        let mut start = 0usize;
        while start < n_combos {
            let count = (n_combos - start).min(B);
            for o in 0..ch {
                let pc = p_ctx[o];
                let row = &mut state[o];
                for b in 0..count {
                    row[b] = c1_emb[(start + b) * ch + o] + pc;
                }
                for b in count..B {
                    row[b] = 0.0;
                }
            }
            layer_norm_batch16(&self.c2_block.norm1, state, buf1);
            linear_batch16(&self.c2_block.fc1, buf1, buf2);
            silu_batch16(buf2);
            layer_norm_batch16(&self.c2_block.norm2, buf2, buf1);
            linear_batch16(&self.c2_block.fc2, buf1, buf2);
            for o in 0..ch {
                for b in 0..B {
                    state[o][b] += buf2[o][b];
                }
            }
            layer_norm_batch16(&self.c2_out_norm, state, buf1);
            let mut acc = [self.c2_out_proj.bias[0]; B];
            for j in 0..ch {
                let w = self.c2_out_proj.weight[j];
                let xj = &buf1[j];
                for b in 0..B {
                    acc[b] += w * xj[b];
                }
            }
            out_deltas[start..start + count].copy_from_slice(&acc[..count]);
            start += count;
        }
    }
}

/// Next-Gen Blocker-Graph Cross-Range Set Transformer ValueNet (`PDRVN004`):
/// Exact 52-card blocker hypergraph message passing + measure-consistent reach-weighted
/// Set Transformer pooling (`K` tokens/side) + `2K x 2K` cross-range MHA/FFN block +
/// per-combo cross-attention readout before Round-2 residual decoding over showdown equity.
#[derive(Debug, Clone)]
pub struct BlockerAttnValueNetModel {
    pub global_in: usize,
    pub combo_in: usize,
    pub global_h: usize,
    pub context_dim: usize,
    pub combo_h: usize,
    pub num_tokens: usize,
    pub num_heads: usize,
    pub street_tag: u32,
    // 1. Global encoder
    pub g_in_proj: LinearWeights,
    pub g_in_norm: LayerNormWeights,
    pub g_blocks: Vec<ResBlockWeights>,
    pub g_out_norm: LayerNormWeights,
    pub g_out_proj: LinearWeights,
    // 2. Round-1 combo encoder
    pub c1_g_proj: LinearWeights,
    pub c1_f_proj: LinearWeights,
    pub c1_in_norm: LayerNormWeights,
    pub c1_block: ResBlockWeights,
    // 3. Blocker hypergraph
    pub blk_norm: LayerNormWeights,
    pub blk_proj: LinearWeights,
    // 4. PMA
    pub pma_norm: LayerNormWeights,
    pub pma_k_proj: LinearWeights,
    pub pma_v_proj: LinearWeights,
    pub pma_q_oop: Vec<f32>, // [num_tokens * combo_h]
    pub pma_q_ip: Vec<f32>,  // [num_tokens * combo_h]
    pub pma_o_proj: LinearWeights,
    // 5. Token Transformer block
    pub tok_attn_norm: LayerNormWeights,
    pub tok_q_proj: LinearWeights,
    pub tok_k_proj: LinearWeights,
    pub tok_v_proj: LinearWeights,
    pub tok_o_proj: LinearWeights,
    pub tok_ffn_norm: LayerNormWeights,
    pub tok_ffn_fc1: LinearWeights,
    pub tok_ffn_fc2: LinearWeights,
    // 6. Per-Combo Cross-Attention Readout
    pub xattn_kv_norm: LayerNormWeights,
    pub xattn_k_proj: LinearWeights,
    pub xattn_v_proj: LinearWeights,
    pub xattn_q_norm: LayerNormWeights,
    pub xattn_q_proj: LinearWeights,
    pub xattn_o_proj: LinearWeights,
    // 7. Round-2 decoder
    pub c2_block: ResBlockWeights,
    pub c2_out_norm: LayerNormWeights,
    pub c2_out_proj: LinearWeights,
}

impl BlockerAttnValueNetModel {
    pub fn read_after_magic<R: Read>(r: &mut R) -> Result<Self, String> {
        let global_in = read_u32(r)? as usize;
        let combo_in = read_u32(r)? as usize;
        let global_h = read_u32(r)? as usize;
        let global_blocks = read_u32(r)? as usize;
        let context_dim = read_u32(r)? as usize;
        let combo_h = read_u32(r)? as usize;
        let num_tokens = read_u32(r)? as usize;
        let num_heads = read_u32(r)? as usize;
        let street_tag = read_u32(r)?;
        if global_in != EQV2_GLOBAL_DIM || combo_in != EQV2_COMBO_DIM {
            return Err(format!(
                "unexpected pdrvn4 dims global_in={global_in} combo_in={combo_in} (expected {EQV2_GLOBAL_DIM}/{EQV2_COMBO_DIM})"
            ));
        }
        if num_heads == 0 || combo_h % num_heads != 0 || num_tokens == 0 {
            return Err(format!(
                "invalid pdrvn4 attention dims combo_h={combo_h} num_tokens={num_tokens} num_heads={num_heads}"
            ));
        }
        let g_in_proj = read_linear(r, global_in, global_h)?;
        let g_in_norm = read_ln(r, global_h)?;
        let mut g_blocks = Vec::with_capacity(global_blocks);
        for _ in 0..global_blocks {
            g_blocks.push(ResBlockWeights {
                norm1: read_ln(r, global_h)?,
                fc1: read_linear(r, global_h, global_h)?,
                norm2: read_ln(r, global_h)?,
                fc2: read_linear(r, global_h, global_h)?,
            });
        }
        let g_out_norm = read_ln(r, global_h)?;
        let g_out_proj = read_linear(r, global_h, context_dim)?;

        let c1_g_proj = read_linear(r, context_dim, combo_h)?;
        let c1_f_proj = read_linear(r, combo_in, combo_h)?;
        let c1_in_norm = read_ln(r, combo_h)?;
        let c1_block = ResBlockWeights {
            norm1: read_ln(r, combo_h)?,
            fc1: read_linear(r, combo_h, combo_h)?,
            norm2: read_ln(r, combo_h)?,
            fc2: read_linear(r, combo_h, combo_h)?,
        };

        let blk_norm = read_ln(r, combo_h)?;
        let blk_proj = read_linear(r, combo_h, combo_h)?;

        let pma_norm = read_ln(r, combo_h)?;
        let pma_k_proj = read_linear(r, combo_h, combo_h)?;
        let pma_v_proj = read_linear(r, combo_h, combo_h)?;
        let pma_q_oop = read_f32_vec(r, num_tokens * combo_h)?;
        let pma_q_ip = read_f32_vec(r, num_tokens * combo_h)?;
        let pma_o_proj = read_linear(r, combo_h, combo_h)?;

        let tok_attn_norm = read_ln(r, combo_h)?;
        let tok_q_proj = read_linear(r, combo_h, combo_h)?;
        let tok_k_proj = read_linear(r, combo_h, combo_h)?;
        let tok_v_proj = read_linear(r, combo_h, combo_h)?;
        let tok_o_proj = read_linear(r, combo_h, combo_h)?;
        let tok_ffn_norm = read_ln(r, combo_h)?;
        let tok_ffn_fc1 = read_linear(r, combo_h, combo_h * 2)?;
        let tok_ffn_fc2 = read_linear(r, combo_h * 2, combo_h)?;

        let xattn_kv_norm = read_ln(r, combo_h)?;
        let xattn_k_proj = read_linear(r, combo_h, combo_h)?;
        let xattn_v_proj = read_linear(r, combo_h, combo_h)?;
        let xattn_q_norm = read_ln(r, combo_h)?;
        let xattn_q_proj = read_linear(r, combo_h, combo_h)?;
        let xattn_o_proj = read_linear(r, combo_h, combo_h)?;

        let c2_block = ResBlockWeights {
            norm1: read_ln(r, combo_h)?,
            fc1: read_linear(r, combo_h, combo_h)?,
            norm2: read_ln(r, combo_h)?,
            fc2: read_linear(r, combo_h, combo_h)?,
        };
        let c2_out_norm = read_ln(r, combo_h)?;
        let c2_out_proj = read_linear(r, combo_h, 1)?;

        Ok(Self {
            global_in,
            combo_in,
            global_h,
            context_dim,
            combo_h,
            num_tokens,
            num_heads,
            street_tag,
            g_in_proj,
            g_in_norm,
            g_blocks,
            g_out_norm,
            g_out_proj,
            c1_g_proj,
            c1_f_proj,
            c1_in_norm,
            c1_block,
            blk_norm,
            blk_proj,
            pma_norm,
            pma_k_proj,
            pma_v_proj,
            pma_q_oop,
            pma_q_ip,
            pma_o_proj,
            tok_attn_norm,
            tok_q_proj,
            tok_k_proj,
            tok_v_proj,
            tok_o_proj,
            tok_ffn_norm,
            tok_ffn_fc1,
            tok_ffn_fc2,
            xattn_kv_norm,
            xattn_k_proj,
            xattn_v_proj,
            xattn_q_norm,
            xattn_q_proj,
            xattn_o_proj,
            c2_block,
            c2_out_norm,
            c2_out_proj,
        })
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<(), String> {
        w.write_all(PDRVN4_MAGIC)
            .map_err(|e| format!("write pdrvn4 magic failed: {e}"))?;
        write_u32(w, self.global_in as u32)?;
        write_u32(w, self.combo_in as u32)?;
        write_u32(w, self.global_h as u32)?;
        write_u32(w, self.g_blocks.len() as u32)?;
        write_u32(w, self.context_dim as u32)?;
        write_u32(w, self.combo_h as u32)?;
        write_u32(w, self.num_tokens as u32)?;
        write_u32(w, self.num_heads as u32)?;
        write_u32(w, self.street_tag)?;

        write_linear(w, &self.g_in_proj)?;
        write_ln(w, &self.g_in_norm)?;
        for b in &self.g_blocks {
            write_ln(w, &b.norm1)?;
            write_linear(w, &b.fc1)?;
            write_ln(w, &b.norm2)?;
            write_linear(w, &b.fc2)?;
        }
        write_ln(w, &self.g_out_norm)?;
        write_linear(w, &self.g_out_proj)?;

        write_linear(w, &self.c1_g_proj)?;
        write_linear(w, &self.c1_f_proj)?;
        write_ln(w, &self.c1_in_norm)?;
        write_ln(w, &self.c1_block.norm1)?;
        write_linear(w, &self.c1_block.fc1)?;
        write_ln(w, &self.c1_block.norm2)?;
        write_linear(w, &self.c1_block.fc2)?;

        write_ln(w, &self.blk_norm)?;
        write_linear(w, &self.blk_proj)?;

        write_ln(w, &self.pma_norm)?;
        write_linear(w, &self.pma_k_proj)?;
        write_linear(w, &self.pma_v_proj)?;
        write_f32_slice(w, &self.pma_q_oop)?;
        write_f32_slice(w, &self.pma_q_ip)?;
        write_linear(w, &self.pma_o_proj)?;

        write_ln(w, &self.tok_attn_norm)?;
        write_linear(w, &self.tok_q_proj)?;
        write_linear(w, &self.tok_k_proj)?;
        write_linear(w, &self.tok_v_proj)?;
        write_linear(w, &self.tok_o_proj)?;
        write_ln(w, &self.tok_ffn_norm)?;
        write_linear(w, &self.tok_ffn_fc1)?;
        write_linear(w, &self.tok_ffn_fc2)?;

        write_ln(w, &self.xattn_kv_norm)?;
        write_linear(w, &self.xattn_k_proj)?;
        write_linear(w, &self.xattn_v_proj)?;
        write_ln(w, &self.xattn_q_norm)?;
        write_linear(w, &self.xattn_q_proj)?;
        write_linear(w, &self.xattn_o_proj)?;

        write_ln(w, &self.c2_block.norm1)?;
        write_linear(w, &self.c2_block.fc1)?;
        write_ln(w, &self.c2_block.norm2)?;
        write_linear(w, &self.c2_block.fc2)?;
        write_ln(w, &self.c2_out_norm)?;
        write_linear(w, &self.c2_out_proj)?;
        Ok(())
    }

    pub fn neutral_test_model(street_tag: u32) -> Self {
        let z_ln = |d: usize| LayerNormWeights {
            weight: vec![1.0; d],
            bias: vec![0.0; d],
        };
        let z_lin = |i: usize, o: usize| LinearWeights::new(i, o, vec![0.0; i * o], vec![0.0; o]);
        let gh = 64;
        let cd = 32;
        let ch = 32;
        let kt = 4;
        let nh = 4;
        Self {
            global_in: EQV2_GLOBAL_DIM,
            combo_in: EQV2_COMBO_DIM,
            global_h: gh,
            context_dim: cd,
            combo_h: ch,
            num_tokens: kt,
            num_heads: nh,
            street_tag,
            g_in_proj: z_lin(EQV2_GLOBAL_DIM, gh),
            g_in_norm: z_ln(gh),
            g_blocks: vec![ResBlockWeights {
                norm1: z_ln(gh),
                fc1: z_lin(gh, gh),
                norm2: z_ln(gh),
                fc2: z_lin(gh, gh),
            }],
            g_out_norm: z_ln(gh),
            g_out_proj: z_lin(gh, cd),
            c1_g_proj: z_lin(cd, ch),
            c1_f_proj: z_lin(EQV2_COMBO_DIM, ch),
            c1_in_norm: z_ln(ch),
            c1_block: ResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
            },
            blk_norm: z_ln(ch),
            blk_proj: z_lin(ch, ch),
            pma_norm: z_ln(ch),
            pma_k_proj: z_lin(ch, ch),
            pma_v_proj: z_lin(ch, ch),
            pma_q_oop: vec![0.0; kt * ch],
            pma_q_ip: vec![0.0; kt * ch],
            pma_o_proj: z_lin(ch, ch),
            tok_attn_norm: z_ln(ch),
            tok_q_proj: z_lin(ch, ch),
            tok_k_proj: z_lin(ch, ch),
            tok_v_proj: z_lin(ch, ch),
            tok_o_proj: z_lin(ch, ch),
            tok_ffn_norm: z_ln(ch),
            tok_ffn_fc1: z_lin(ch, ch * 2),
            tok_ffn_fc2: z_lin(ch * 2, ch),
            xattn_kv_norm: z_ln(ch),
            xattn_k_proj: z_lin(ch, ch),
            xattn_v_proj: z_lin(ch, ch),
            xattn_q_norm: z_ln(ch),
            xattn_q_proj: z_lin(ch, ch),
            xattn_o_proj: z_lin(ch, ch),
            c2_block: ResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
            },
            c2_out_norm: z_ln(ch),
            c2_out_proj: z_lin(ch, 1),
        }
    }

    pub fn forward_global_emb_into(
        &self,
        g_in: &[f32; EQV2_GLOBAL_DIM],
        state: &mut Vec<f32>,
        buf1: &mut Vec<f32>,
        buf2: &mut Vec<f32>,
        ctx: &mut Vec<f32>,
        g_emb_out: &mut Vec<f32>,
    ) {
        let gh = self.global_h;
        state.resize(gh, 0.0);
        buf1.resize(gh, 0.0);
        buf2.resize(gh, 0.0);
        ctx.resize(self.context_dim, 0.0);
        g_emb_out.resize(self.combo_h, 0.0);

        linear_forward(&self.g_in_proj, g_in, buf1);
        layer_norm_into(&self.g_in_norm, buf1, state);
        silu_inplace(state);
        for b in &self.g_blocks {
            layer_norm_into(&b.norm1, state, buf1);
            linear_forward(&b.fc1, buf1, buf2);
            silu_inplace(buf2);
            layer_norm_into(&b.norm2, buf2, buf1);
            linear_forward(&b.fc2, buf1, buf2);
            for (s, &d) in state.iter_mut().zip(buf2.iter()) {
                *s += d;
            }
        }
        layer_norm_into(&self.g_out_norm, state, buf1);
        linear_forward(&self.g_out_proj, buf1, ctx);
        linear_forward(&self.c1_g_proj, ctx, g_emb_out);
    }

    pub fn forward_round1_into(
        &self,
        g_emb: &[f32],
        feats: &[[f32; EQV2_COMBO_DIM]],
        out_emb: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        const B: usize = 16;
        out_emb.resize(feats.len() * ch, 0.0);
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);
        let mut fin = [[0.0f32; B]; EQV2_COMBO_DIM];

        let mut start = 0usize;
        while start < feats.len() {
            let count = (feats.len() - start).min(B);
            for k in 0..EQV2_COMBO_DIM {
                for b in 0..count {
                    fin[k][b] = feats[start + b][k];
                }
                for b in count..B {
                    fin[k][b] = 0.0;
                }
            }
            linear_batch16(&self.c1_f_proj, &fin, buf1);
            for o in 0..ch {
                let g = g_emb[o];
                let row = &mut buf1[o];
                for b in 0..B {
                    row[b] += g;
                }
            }
            layer_norm_batch16(&self.c1_in_norm, buf1, state);
            silu_batch16(state);

            layer_norm_batch16(&self.c1_block.norm1, state, buf1);
            linear_batch16(&self.c1_block.fc1, buf1, buf2);
            silu_batch16(buf2);
            layer_norm_batch16(&self.c1_block.norm2, buf2, buf1);
            linear_batch16(&self.c1_block.fc2, buf1, buf2);
            for o in 0..ch {
                for b in 0..B {
                    state[o][b] += buf2[o][b];
                }
            }
            for b in 0..count {
                let dst = &mut out_emb[(start + b) * ch..(start + b + 1) * ch];
                for o in 0..ch {
                    dst[o] = state[o][b];
                }
            }
            start += count;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_blocker_hypergraph_into(
        &self,
        own_combos: &[ComboWeight],
        own_pos: &[(usize, usize)],
        opp_combos: &[ComboWeight],
        opp_pos: &[(usize, usize)],
        opp_norm: &[f32; NUM_PRIVATE_COMBOS],
        opp_c1: &[f32],
        opp_slot: &mut Vec<i32>,
        card_emb: &mut Vec<f32>,
        card_mass: &mut Vec<f32>,
        out_blk: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        opp_slot.clear();
        opp_slot.resize(NUM_PRIVATE_COMBOS, -1);
        card_emb.clear();
        card_emb.resize(52 * ch, 0.0);
        card_mass.clear();
        card_mass.resize(52, 0.0);

        for (k, &(j, idx)) in opp_pos.iter().enumerate() {
            opp_slot[idx] = k as i32;
            let r = opp_norm[idx];
            if r > 0.0 {
                let cw = opp_combos[j];
                let c0 = cw.first.index();
                let c1 = cw.second.index();
                card_mass[c0] += r;
                card_mass[c1] += r;
                let src = &opp_c1[k * ch..(k + 1) * ch];
                let dst0 = &mut card_emb[c0 * ch..(c0 + 1) * ch];
                for d in 0..ch {
                    dst0[d] += r * src[d];
                }
                let dst1 = &mut card_emb[c1 * ch..(c1 + 1) * ch];
                for d in 0..ch {
                    dst1[d] += r * src[d];
                }
            }
        }

        const B: usize = 16;
        out_blk.resize(own_pos.len() * ch, 0.0);
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);

        let mut start = 0usize;
        while start < own_pos.len() {
            let count = (own_pos.len() - start).min(B);
            for d in 0..ch {
                state[d] = [0.0f32; B];
            }
            for b in 0..count {
                let (i, idx) = own_pos[start + b];
                let cw = own_combos[i];
                let c0 = cw.first.index();
                let c1 = cw.second.index();
                let same_r = opp_norm[idx];
                let b_mass = (card_mass[c0] + card_mass[c1] - same_r).max(0.0);
                if b_mass > 1e-6 {
                    let inv_m = 1.0 / b_mass;
                    let s0 = &card_emb[c0 * ch..(c0 + 1) * ch];
                    let s1 = &card_emb[c1 * ch..(c1 + 1) * ch];
                    let slot = opp_slot[idx];
                    if same_r > 0.0 && slot >= 0 {
                        let same_emb = &opp_c1[(slot as usize) * ch..((slot as usize) + 1) * ch];
                        for d in 0..ch {
                            state[d][b] = (s0[d] + s1[d] - same_r * same_emb[d]) * inv_m;
                        }
                    } else {
                        for d in 0..ch {
                            state[d][b] = (s0[d] + s1[d]) * inv_m;
                        }
                    }
                }
            }
            layer_norm_batch16(&self.blk_norm, state, buf1);
            linear_batch16(&self.blk_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut out_blk[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            start += count;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_pma_side_into(
        &self,
        q_seed: &[f32],
        c1_emb: &[f32],
        w_norm: &[f32],
        out_tokens: &mut [f32],
        pma_k: &mut Vec<f32>,
        pma_v: &mut Vec<f32>,
        scores: &mut Vec<f32>,
        pma_tmp: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        let n = w_norm.len();
        let kt = self.num_tokens;
        let nh = self.num_heads;
        let dh = ch / nh;
        let scale = 1.0 / (dh as f32).sqrt();
        const B: usize = 16;

        pma_k.resize(n * ch, 0.0);
        pma_v.resize(n * ch, 0.0);
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);

        let mut start = 0usize;
        while start < n {
            let count = (n - start).min(B);
            for d in 0..ch {
                let row = &mut state[d];
                for b in 0..count {
                    row[b] = c1_emb[(start + b) * ch + d];
                }
                for b in count..B {
                    row[b] = 0.0;
                }
            }
            layer_norm_batch16(&self.pma_norm, state, buf1);
            linear_batch16(&self.pma_k_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut pma_k[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            linear_batch16(&self.pma_v_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut pma_v[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            start += count;
        }

        scores.resize(n, 0.0);
        pma_tmp.clear();
        pma_tmp.resize(kt * ch, 0.0);

        for h in 0..nh {
            let h_off = h * dh;
            for t in 0..kt {
                let qh = &q_seed[t * ch + h_off..t * ch + h_off + dh];
                let mut max_s = f32::NEG_INFINITY;
                for i in 0..n {
                    if w_norm[i] > 1e-12 {
                        let kh = &pma_k[i * ch + h_off..i * ch + h_off + dh];
                        let mut dot = 0.0f32;
                        for d in 0..dh {
                            dot += qh[d] * kh[d];
                        }
                        let s = dot * scale;
                        scores[i] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                }
                if !max_s.is_finite() {
                    continue;
                }
                let dst = &mut pma_tmp[t * ch + h_off..t * ch + h_off + dh];
                let mut denom = 0.0f32;
                for i in 0..n {
                    let w = w_norm[i];
                    if w > 1e-12 {
                        let a = w * (scores[i] - max_s).clamp(-60.0, 0.0).exp();
                        denom += a;
                        let vh = &pma_v[i * ch + h_off..i * ch + h_off + dh];
                        for d in 0..dh {
                            dst[d] += a * vh[d];
                        }
                    }
                }
                let inv_d = 1.0 / denom.max(1e-12);
                for d in 0..dh {
                    dst[d] *= inv_d;
                }
            }
        }

        // Output projection + residual seed addition
        let mut t_start = 0usize;
        while t_start < kt {
            let count = (kt - t_start).min(B);
            for d in 0..ch {
                let row = &mut state[d];
                for b in 0..count {
                    row[b] = pma_tmp[(t_start + b) * ch + d];
                }
                for b in count..B {
                    row[b] = 0.0;
                }
            }
            linear_batch16(&self.pma_o_proj, state, buf1);
            for b in 0..count {
                let t = t_start + b;
                let dst = &mut out_tokens[t * ch..(t + 1) * ch];
                let q = &q_seed[t * ch..(t + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf1[d][b] + q[d];
                }
            }
            t_start += count;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_transformer_into(
        &self,
        tokens: &mut [f32],
        n_tok: usize,
        tok_q: &mut Vec<f32>,
        tok_k: &mut Vec<f32>,
        tok_v: &mut Vec<f32>,
        tok_o: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
        ffn_buf: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        let nh = self.num_heads;
        let dh = ch / nh;
        let scale = 1.0 / (dh as f32).sqrt();
        const B: usize = 16;

        tok_q.resize(n_tok * ch, 0.0);
        tok_k.resize(n_tok * ch, 0.0);
        tok_v.resize(n_tok * ch, 0.0);
        tok_o.clear();
        tok_o.resize(n_tok * ch, 0.0);
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);

        // 1. Pre-LN + Q/K/V projections
        let mut start = 0usize;
        while start < n_tok {
            let count = (n_tok - start).min(B);
            for d in 0..ch {
                let row = &mut state[d];
                for b in 0..count {
                    row[b] = tokens[(start + b) * ch + d];
                }
                for b in count..B {
                    row[b] = 0.0;
                }
            }
            layer_norm_batch16(&self.tok_attn_norm, state, buf1);
            linear_batch16(&self.tok_q_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut tok_q[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            linear_batch16(&self.tok_k_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut tok_k[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            linear_batch16(&self.tok_v_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut tok_v[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            start += count;
        }

        // 2. Multi-head self/cross-attention across all 2K tokens
        let mut scores = [0.0f32; 64];
        debug_assert!(n_tok <= 64);
        for h in 0..nh {
            let h_off = h * dh;
            for i in 0..n_tok {
                let qi = &tok_q[i * ch + h_off..i * ch + h_off + dh];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..n_tok {
                    let kj = &tok_k[j * ch + h_off..j * ch + h_off + dh];
                    let mut dot = 0.0f32;
                    for d in 0..dh {
                        dot += qi[d] * kj[d];
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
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

        // 3. Output projection + residual, then Pre-LN SiLU FFN + residual
        ffn_buf.resize(ch * 2, [0.0f32; B]);
        start = 0;
        while start < n_tok {
            let count = (n_tok - start).min(B);
            for d in 0..ch {
                let row = &mut state[d];
                for b in 0..count {
                    row[b] = tok_o[(start + b) * ch + d];
                }
                for b in count..B {
                    row[b] = 0.0;
                }
            }
            linear_batch16(&self.tok_o_proj, state, buf1);
            for d in 0..ch {
                let row = &mut state[d];
                for b in 0..count {
                    let v = tokens[(start + b) * ch + d] + buf1[d][b];
                    tokens[(start + b) * ch + d] = v;
                    row[b] = v;
                }
                for b in count..B {
                    row[b] = 0.0;
                }
            }
            layer_norm_batch16(&self.tok_ffn_norm, state, buf1);
            linear_batch16(&self.tok_ffn_fc1, buf1, ffn_buf);
            silu_batch16(ffn_buf);
            linear_batch16(&self.tok_ffn_fc2, ffn_buf, buf2);
            for b in 0..count {
                let dst = &mut tokens[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] += buf2[d][b];
                }
            }
            start += count;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_xattn_kv_into(
        &self,
        tokens: &[f32],
        n_tok: usize,
        x_kt: &mut Vec<f32>,
        x_vt: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        const B: usize = 16;
        x_kt.resize(n_tok * ch, 0.0);
        x_vt.resize(n_tok * ch, 0.0);
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);

        let mut start = 0usize;
        while start < n_tok {
            let count = (n_tok - start).min(B);
            for d in 0..ch {
                let row = &mut state[d];
                for b in 0..count {
                    row[b] = tokens[(start + b) * ch + d];
                }
                for b in count..B {
                    row[b] = 0.0;
                }
            }
            layer_norm_batch16(&self.xattn_kv_norm, state, buf1);
            linear_batch16(&self.xattn_k_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut x_kt[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            linear_batch16(&self.xattn_v_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut x_vt[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            start += count;
        }
    }

    /// Fused Per-Combo Cross-Attention Readout + Blocker Fusion + Round-2 Decoder -> `out_deltas`.
    #[allow(clippy::too_many_arguments)]
    fn forward_xattn_and_round2_into(
        &self,
        c1_emb: &[f32],
        blk_emb: &[f32],
        n_combos: usize,
        n_tok: usize,
        x_kt: &[f32],
        x_vt: &[f32],
        out_deltas: &mut [f32],
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        let nh = self.num_heads;
        let dh = ch / nh;
        let scale = 1.0 / (dh as f32).sqrt();
        const B: usize = 16;
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);

        let mut scores = [0.0f32; 64];
        debug_assert!(n_tok <= 64);

        let mut start = 0usize;
        while start < n_combos {
            let count = (n_combos - start).min(B);
            for d in 0..ch {
                let row = &mut state[d];
                for b in 0..count {
                    row[b] = c1_emb[(start + b) * ch + d];
                }
                for b in count..B {
                    row[b] = 0.0;
                }
            }
            layer_norm_batch16(&self.xattn_q_norm, state, buf1);
            linear_batch16(&self.xattn_q_proj, buf1, buf2); // Q_c in buf2[d][b]

            // Multi-head cross-attention: combo queries -> 2K range tokens (store in buf1[d][b])
            for d in 0..ch {
                buf1[d] = [0.0f32; B];
            }
            for h in 0..nh {
                let h_off = h * dh;
                for b in 0..count {
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..n_tok {
                        let kt_h = &x_kt[t * ch + h_off..t * ch + h_off + dh];
                        let mut dot = 0.0f32;
                        for d in 0..dh {
                            dot += buf2[h_off + d][b] * kt_h[d];
                        }
                        let s = dot * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for t in 0..n_tok {
                        let a = (scores[t] - max_s).exp();
                        denom += a;
                        let vt_h = &x_vt[t * ch + h_off..t * ch + h_off + dh];
                        for d in 0..dh {
                            buf1[h_off + d][b] += a * vt_h[d];
                        }
                    }
                    let inv_d = 1.0 / denom.max(1e-12);
                    for d in 0..dh {
                        buf1[h_off + d][b] *= inv_d;
                    }
                }
            }
            linear_batch16(&self.xattn_o_proj, buf1, buf2); // x_msg in buf2[d][b]

            // Fuse: c2_in = c1 + x_msg + blk_msg
            for d in 0..ch {
                let row = &mut state[d];
                for b in 0..count {
                    row[b] += buf2[d][b] + blk_emb[(start + b) * ch + d];
                }
                for b in count..B {
                    row[b] = 0.0;
                }
            }

            // Round-2 residual decoder
            layer_norm_batch16(&self.c2_block.norm1, state, buf1);
            linear_batch16(&self.c2_block.fc1, buf1, buf2);
            silu_batch16(buf2);
            layer_norm_batch16(&self.c2_block.norm2, buf2, buf1);
            linear_batch16(&self.c2_block.fc2, buf1, buf2);
            for d in 0..ch {
                for b in 0..B {
                    state[d][b] += buf2[d][b];
                }
            }
            layer_norm_batch16(&self.c2_out_norm, state, buf1);
            let mut acc = [self.c2_out_proj.bias[0]; B];
            for j in 0..ch {
                let w = self.c2_out_proj.weight[j];
                let xj = &buf1[j];
                for b in 0..B {
                    acc[b] += w * xj[b];
                }
            }
            out_deltas[start..start + count].copy_from_slice(&acc[..count]);
            start += count;
        }
    }
}

#[derive(Debug, Clone)]
pub struct AdaLNResBlockWeights {
    pub norm1: LayerNormWeights,
    pub fc1: LinearWeights,
    pub norm2: LayerNormWeights,
    pub fc2: LinearWeights,
    pub ada: LinearWeights,
}

#[derive(Debug, Clone)]
pub struct SplitBlockerWeights {
    pub norm: LayerNormWeights,
    pub proj: LinearWeights,
}

#[derive(Debug, Clone, Copy)]
struct Dual {
    v: f32,
    d: f32,
}

impl Dual {
    #[inline(always)]
    fn c(v: f32) -> Self {
        Self { v, d: 0.0 }
    }
    #[inline(always)]
    fn new(v: f32, d: f32) -> Self {
        Self { v, d }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self { v: self.v + o.v, d: self.d + o.d }
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self { v: self.v - o.v, d: self.d - o.d }
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self { v: self.v * o.v, d: self.d * o.v + self.v * o.d }
    }
    #[inline(always)]
    fn scale(self, s: f32) -> Self {
        Self { v: self.v * s, d: self.d * s }
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        let inv = 1.0 / o.v;
        let v = self.v * inv;
        Self { v, d: (self.d - v * o.d) * inv }
    }
    #[inline(always)]
    fn sigmoid(self) -> Self {
        let sig = 1.0 / (1.0 + (-self.v).exp());
        Self { v: sig, d: sig * (1.0 - sig) * self.d }
    }
}

#[derive(Debug, Clone)]
pub struct SmoothComboNlWeights {
    pub hidden: usize,
    pub c_proj: LinearWeights,
    pub s_weight: Vec<f32>,   // [hidden, M] row-major
    pub out_weight: Vec<f32>, // [hidden]
}

#[derive(Debug, Clone)]
pub struct SprStratModWeights {
    pub num_modes: usize,
    pub mix_weight: Vec<f32>, // [num_modes, M] row-major
    pub oop_delta: LinearWeights,
    pub ip_delta: LinearWeights,
}

#[derive(Debug, Clone)]
pub struct DiffGameHeadWeights {
    pub is_legal_raise: bool,
    pub exact_xr_posterior: bool,
    pub is_smooth_spr: bool,
    pub smooth_min_p4: bool,
    pub skew_rank: usize,
    pub skew_u: LinearWeights,
    pub skew_v: LinearWeights,
    pub oop_strat: LinearWeights,
    pub ip_strat: LinearWeights,
    pub call_temp: f32,
    pub game_scale: f32,
    pub spr_strat_mod: Option<SprStratModWeights>,
}

#[derive(Debug, Clone)]
pub struct FusedReadoutWeights {
    pub w0_tilde: LinearWeights,
    pub w1_tilde: LinearWeights,
    pub w2_tilde: Option<LinearWeights>,
    pub w_gamma: Vec<f32>,
    pub b_tilde: Vec<f32>,
}

impl FusedReadoutWeights {
    pub fn from_norm_proj(
        read_norm: &LayerNormWeights,
        read_proj: &LinearWeights,
        combo_h: usize,
        is_polar: bool,
    ) -> Self {
        let ch = combo_h;
        let in_dim = read_proj.in_dim;
        let mut w0 = vec![0.0f32; ch * ch];
        let mut w1 = vec![0.0f32; ch * ch];
        let mut w2 = if is_polar {
            Some(vec![0.0f32; ch * ch])
        } else {
            None
        };
        let mut w_gamma = vec![0.0f32; ch];
        let mut b_tilde = read_proj.bias.clone();
        for o in 0..ch {
            let row = &read_proj.weight[o * in_dim..(o + 1) * in_dim];
            let mut wg = 0.0f32;
            let mut wb = 0.0f32;
            for j in 0..in_dim {
                let w = row[j];
                wg += w * read_norm.weight[j];
                wb += w * read_norm.bias[j];
            }
            w_gamma[o] = wg;
            b_tilde[o] += wb;
            for d in 0..ch {
                w0[o * ch + d] = row[d] * read_norm.weight[d];
                w1[o * ch + d] = row[ch + d] * read_norm.weight[ch + d];
            }
            if let Some(ref mut w2v) = w2 {
                for d in 0..ch {
                    w2v[o * ch + d] = row[2 * ch + d] * read_norm.weight[2 * ch + d];
                }
            }
        }
        Self {
            w0_tilde: LinearWeights::new(ch, ch, w0, vec![0.0f32; ch]),
            w1_tilde: LinearWeights::new(ch, ch, w1, vec![0.0f32; ch]),
            w2_tilde: w2.map(|v| LinearWeights::new(ch, ch, v, vec![0.0f32; ch])),
            w_gamma,
            b_tilde,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EquityDominanceWeights {
    pub bin_in_proj: LinearWeights,
    pub bin_pos: Vec<f32>,
    pub conv_norm: LayerNormWeights,
    pub conv_weight: Vec<f32>,
    pub conv_bias: Vec<f32>,
    pub conv_out: LinearWeights,
    pub attn_norm: LayerNormWeights,
    pub q_proj: LinearWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub o_proj: LinearWeights,
    pub rel_bias: Vec<f32>,
    pub ffn_norm: LayerNormWeights,
    pub ffn_fc1: LinearWeights,
    pub ffn_fc2: LinearWeights,
    pub read_norm: LayerNormWeights,
    pub read_proj: LinearWeights,
    pub fused_readout: FusedReadoutWeights,
    pub transfer_u: Option<LinearWeights>,
    pub transfer_v: Option<LinearWeights>,
}

/// Next-Gen `PDRVN005` / `PDRVN006` (`EquityGridDominanceNet` / `v5_inv`):
/// 32-Bin Equity-Ordered Dominance Transformer (1D grouped conv + 64x64 relative dominance bias)
/// + O(1) continuous bilinear curve readout + Split-Card Blocker Hypergraph `[avg, |e0 - e1|]`
/// + DiT-style AdaLN-Zero SPR conditioning + Dual Multiplicative-EQR / Additive-Bluff output head
/// + optional (`PDRVN006`) Exact Anti-Symmetric `32x32` Strategic Transfer Matrix `T[i, j]` &
/// Exact `SPR -> 0` zero-stack boundary gate (`spr / (spr + softplus(spr_scale))`).
#[derive(Debug, Clone)]
pub struct EquityGridDominanceModel {
    pub global_in: usize,
    pub combo_in: usize,
    pub global_h: usize,
    pub context_dim: usize,
    pub combo_h: usize,
    pub num_bins: usize,
    pub num_heads: usize,
    pub num_rounds: usize,
    pub use_invariants: bool,
    pub is_polar: bool,
    pub is_smooth_spr: bool,
    pub full_spr_backbone: bool,
    pub has_draw_geom: bool,
    pub spr_scale: f32,
    pub spr_basis_raw: Vec<f32>,
    pub street_tag: u32,
    pub g_in_proj: LinearWeights,
    pub g_in_norm: LayerNormWeights,
    pub g_blocks: Vec<ResBlockWeights>,
    pub g_out_norm: LayerNormWeights,
    pub g_out_proj: LinearWeights,
    pub c1_g_proj: LinearWeights,
    pub c1_f_proj: LinearWeights,
    pub c1_spec_proj: Option<LinearWeights>,
    pub c1_in_norm: LayerNormWeights,
    pub c1_block: AdaLNResBlockWeights,
    pub blockers: Vec<SplitBlockerWeights>,
    pub dom_blocks: Vec<EquityDominanceWeights>,
    pub dec_blocks: Vec<AdaLNResBlockWeights>,
    pub out_norm: LayerNormWeights,
    pub out_proj: LinearWeights,
    pub combo_nl: Option<SmoothComboNlWeights>,
    pub diff_game: Option<DiffGameHeadWeights>,
    pub tourney: Option<TourneyAdapterV15>,
    pub tourney_v16: Option<TourneyAdapterV16>,
}

/// Strictly Independently Affine-Invariant `PDRVN016-ICM` General-Utility Adapter.
///
/// Replaces `PDRVN015`'s `w_oop - w_ip` & `tau_fc1/tau_fc2` with:
/// - Unbounded `kappa_v16[14]` (`28`-dim global & role risk inputs, 0 dependence on `w_O/w_I`)
/// - Zero-init non-zero-sum bin transfer residual (`nzs_transfer_o/i[r]`)
/// - Coupled PKO step head (`ko_head`, `c_ko_raw`, identically 0 on all non-PKO games)
/// - Curve-Native `SmoothLegalRaiseGameHead` + Smooth Ceiling Warp + 2D `conv(Gamma)` projection!
#[derive(Debug, Clone)]
pub struct TourneyAdapterV16 {
    pub g_risk_proj: LinearWeights,
    pub c1_ada_risk: LinearWeights,
    pub dec_ada_risk: Vec<LinearWeights>,
    pub dom_risk: Vec<LinearWeights>,
    pub nzs_transfer_o: Vec<LinearWeights>,
    pub nzs_transfer_i: Vec<LinearWeights>,
    pub ko_head: LinearWeights,
    pub c_ko_raw: f32,
}

impl TourneyAdapterV16 {
    pub fn zero_init(
        global_h: usize,
        combo_h: usize,
        num_rounds: usize,
        num_spr_basis: usize,
    ) -> Self {
        Self {
            g_risk_proj: LinearWeights::new(
                V16_RISK_GLOBAL_DIM,
                global_h,
                vec![0.0; global_h * V16_RISK_GLOBAL_DIM],
                vec![0.0; global_h],
            ),
            c1_ada_risk: LinearWeights::new(
                V16_RISK_ROLE_DIM,
                combo_h * 3,
                vec![0.0; combo_h * 3 * V16_RISK_ROLE_DIM],
                vec![0.0; combo_h * 3],
            ),
            dec_ada_risk: (0..num_rounds)
                .map(|_| {
                    LinearWeights::new(
                        V16_RISK_ROLE_DIM,
                        combo_h * 3,
                        vec![0.0; combo_h * 3 * V16_RISK_ROLE_DIM],
                        vec![0.0; combo_h * 3],
                    )
                })
                .collect(),
            dom_risk: (0..num_rounds)
                .map(|_| {
                    LinearWeights::new(
                        V16_RISK_ROLE_DIM,
                        combo_h,
                        vec![0.0; combo_h * V16_RISK_ROLE_DIM],
                        vec![0.0; combo_h],
                    )
                })
                .collect(),
            nzs_transfer_o: (0..num_rounds)
                .map(|_| {
                    LinearWeights::new(
                        V16_RISK_ROLE_DIM,
                        num_spr_basis,
                        vec![0.0; num_spr_basis * V16_RISK_ROLE_DIM],
                        vec![0.0; num_spr_basis],
                    )
                })
                .collect(),
            nzs_transfer_i: (0..num_rounds)
                .map(|_| {
                    LinearWeights::new(
                        V16_RISK_ROLE_DIM,
                        num_spr_basis,
                        vec![0.0; num_spr_basis * V16_RISK_ROLE_DIM],
                        vec![0.0; num_spr_basis],
                    )
                })
                .collect(),
            ko_head: LinearWeights::new(combo_h, 1, vec![0.0; combo_h], vec![0.0; 1]),
            c_ko_raw: 0.0,
        }
    }
}

/// Zero-initialized, bias-free `PDRVN015-Tourney` General-Utility Adapter (~35K params).
///
/// Conditions `EquityGridDominanceModel` (`PDRVN014`) on any `LeafUtilityCurve`
/// (ChipEV / Malmuth-Harville ICM / FGS / Satellite / Cash Rake Cap) with exact `0.000000`
/// zero-curvature identity when `kappa == 0` and `< +1.5%` inference overhead.
#[derive(Debug, Clone)]
pub struct TourneyAdapterV15 {
    pub g_risk_proj: LinearWeights,
    pub c1_ada_risk: LinearWeights,
    pub dec_ada_risk: Vec<LinearWeights>,
    pub dom_risk: Vec<LinearWeights>,
    pub tau_fc1: LinearWeights,
    pub tau_fc2: LinearWeights,
    pub c_tau_raw: f32,
}

impl TourneyAdapterV15 {
    pub fn zero_init(global_h: usize, context_dim: usize, combo_h: usize, num_rounds: usize) -> Self {
        let tau_in = context_dim + 2 * combo_h + V15_RISK_GLOBAL_DIM;
        Self {
            g_risk_proj: LinearWeights::new(
                V15_RISK_GLOBAL_DIM,
                global_h,
                vec![0.0; global_h * V15_RISK_GLOBAL_DIM],
                vec![0.0; global_h],
            ),
            c1_ada_risk: LinearWeights::new(
                V15_RISK_ROLE_DIM,
                combo_h * 3,
                vec![0.0; combo_h * 3 * V15_RISK_ROLE_DIM],
                vec![0.0; combo_h * 3],
            ),
            dec_ada_risk: (0..num_rounds)
                .map(|_| {
                    LinearWeights::new(
                        V15_RISK_ROLE_DIM,
                        combo_h * 3,
                        vec![0.0; combo_h * 3 * V15_RISK_ROLE_DIM],
                        vec![0.0; combo_h * 3],
                    )
                })
                .collect(),
            dom_risk: (0..num_rounds)
                .map(|_| {
                    LinearWeights::new(
                        V15_RISK_ROLE_DIM,
                        combo_h,
                        vec![0.0; combo_h * V15_RISK_ROLE_DIM],
                        vec![0.0; combo_h],
                    )
                })
                .collect(),
            tau_fc1: LinearWeights::new(
                tau_in,
                V15_TAU_HIDDEN_DIM,
                vec![0.0; V15_TAU_HIDDEN_DIM * tau_in],
                vec![0.0; V15_TAU_HIDDEN_DIM],
            ),
            tau_fc2: LinearWeights::new(
                V15_TAU_HIDDEN_DIM,
                1,
                vec![0.0; V15_TAU_HIDDEN_DIM],
                vec![0.0; 1],
            ),
            c_tau_raw: 0.0,
        }
    }
}

pub(crate) fn read_adaln_block_coded<R: Read>(
    r: &mut R,
    dim: usize,
    ctx_dim: usize,
    codec: WeightCodec,
) -> Result<AdaLNResBlockWeights, String> {
    Ok(AdaLNResBlockWeights {
        norm1: read_ln(r, dim)?,
        fc1: read_linear_coded(r, dim, dim, codec)?,
        norm2: read_ln(r, dim)?,
        fc2: read_linear_coded(r, dim, dim, codec)?,
        ada: read_linear_coded(r, ctx_dim, dim * 3, codec)?,
    })
}

pub(crate) fn write_adaln_block_coded<W: Write>(
    w: &mut W,
    b: &AdaLNResBlockWeights,
    codec: WeightCodec,
) -> Result<(), String> {
    write_ln(w, &b.norm1)?;
    write_linear_coded(w, &b.fc1, codec)?;
    write_ln(w, &b.norm2)?;
    write_linear_coded(w, &b.fc2, codec)?;
    write_linear_coded(w, &b.ada, codec)
}

impl EquityGridDominanceModel {
    pub fn read_after_magic<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, false, false, false, false, false, false, false, false, false, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v6<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, false, false, false, false, false, false, false, false, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v7<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, false, false, false, false, false, false, false, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v8<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, true, false, false, false, false, false, false, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v9<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, true, true, false, false, false, false, false, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v10<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, true, true, true, false, false, false, false, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v11<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, false, false, false, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v12<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, false, false, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v13<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, true, false, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v14<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, true, true, false, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v15<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, true, true, true, false, WeightCodec::F32)
    }

    pub fn read_after_magic_v16<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, true, true, false, true, WeightCodec::F32)
    }

    pub fn read_quantized_after_magic<R: Read>(r: &mut R) -> Result<Self, String> {
        let mut hdr = [0u8; 9];
        r.read_exact(&mut hdr)
            .map_err(|e| format!("failed to read pdrvnq header: {e}"))?;
        let codec = WeightCodec::from_u8(hdr[0])?;
        let inner = &hdr[1..9];
        if inner == PDRVN5_MAGIC {
            Self::read_after_magic_versioned_coded(r, false, false, false, false, false, false, false, false, false, false, false, codec)
        } else if inner == PDRVN6_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, false, false, false, false, false, false, false, false, false, false, codec)
        } else if inner == PDRVN7_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, false, false, false, false, false, false, false, false, false, codec)
        } else if inner == PDRVN8_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, true, false, false, false, false, false, false, false, false, codec)
        } else if inner == PDRVN9_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, true, true, false, false, false, false, false, false, false, codec)
        } else if inner == PDRVN10_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, true, true, true, false, false, false, false, false, false, codec)
        } else if inner == PDRVN11_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, false, false, false, false, false, codec)
        } else if inner == PDRVN12_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, false, false, false, false, codec)
        } else if inner == PDRVN13_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, true, false, false, false, codec)
        } else if inner == PDRVN14_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, true, true, false, false, codec)
        } else if inner == PDRVN15_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, true, true, true, false, codec)
        } else if inner == PDRVN16_MAGIC {
            Self::read_after_magic_versioned_coded(r, true, true, true, true, true, true, true, true, true, false, true, codec)
        } else {
            Err(format!("unsupported inner magic inside PDRVNQ01: {inner:?}"))
        }
    }

    #[cfg(test)]
    fn read_after_magic_versioned<R: Read>(
        r: &mut R,
        use_invariants: bool,
        is_polar: bool,
        has_diff_game: bool,
        is_legal_raise: bool,
        exact_xr_posterior: bool,
    ) -> Result<Self, String> {
        Self::read_after_magic_versioned_coded(
            r,
            use_invariants,
            is_polar,
            has_diff_game,
            is_legal_raise,
            exact_xr_posterior,
            false,
            false,
            false,
            false,
            false,
            false,
            WeightCodec::F32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn read_after_magic_versioned_coded<R: Read>(
        r: &mut R,
        use_invariants: bool,
        is_polar: bool,
        has_diff_game: bool,
        is_legal_raise: bool,
        exact_xr_posterior: bool,
        is_smooth_spr: bool,
        is_enhanced_smooth: bool,
        full_spr_backbone: bool,
        has_draw_geom: bool,
        has_tourney_adapter: bool,
        has_tourney_v16_adapter: bool,
        codec: WeightCodec,
    ) -> Result<Self, String> {
        let global_in = read_u32(r)? as usize;
        let combo_in = read_u32(r)? as usize;
        let global_h = read_u32(r)? as usize;
        let global_blocks = read_u32(r)? as usize;
        let context_dim = read_u32(r)? as usize;
        let combo_h = read_u32(r)? as usize;
        let raw_bins = read_u32(r)? as usize;
        let num_bins = if is_polar { raw_bins * 2 } else { raw_bins };
        let num_heads = read_u32(r)? as usize;
        let num_rounds = read_u32(r)? as usize;
        let street_tag = read_u32(r)?;
        let (spr_scale, spr_basis_raw) = if is_smooth_spr {
            let num_basis = read_u32(r)? as usize;
            if num_basis == 0 || num_basis > 16 {
                return Err(format!("invalid pdrvn11 num_spr_basis={num_basis}"));
            }
            let raw = read_f32_vec(r, num_basis)?;
            (-1.25, raw)
        } else if use_invariants {
            (read_f32_vec(r, 1)?[0], Vec::new())
        } else {
            (-1.25, Vec::new())
        };
        if has_draw_geom {
            if global_in != EQV2_GLOBAL_DIM_V14 || combo_in != EQV2_COMBO_DIM_V14 {
                return Err(format!(
                    "unexpected pdrvn14 dims global_in={global_in} combo_in={combo_in} (expected {EQV2_GLOBAL_DIM_V14}/{EQV2_COMBO_DIM_V14})"
                ));
            }
        } else if (global_in != EQV2_GLOBAL_DIM && global_in != EQV2_GLOBAL_DIM + 1)
            || combo_in != EQV2_COMBO_DIM
        {
            return Err(format!(
                "unexpected pdrvn5..13 dims global_in={global_in} combo_in={combo_in}"
            ));
        }
        if num_heads == 0 || combo_h % num_heads != 0 || raw_bins < 2 || num_rounds == 0 {
            return Err(format!(
                "invalid pdrvn5/6/7 config combo_h={combo_h} raw_bins={raw_bins} num_heads={num_heads} num_rounds={num_rounds}"
            ));
        }
        let g_in_proj = read_linear_coded(r, global_in, global_h, codec)?;
        let g_in_norm = read_ln(r, global_h)?;
        let mut g_blocks = Vec::with_capacity(global_blocks);
        for _ in 0..global_blocks {
            g_blocks.push(ResBlockWeights {
                norm1: read_ln(r, global_h)?,
                fc1: read_linear_coded(r, global_h, global_h, codec)?,
                norm2: read_ln(r, global_h)?,
                fc2: read_linear_coded(r, global_h, global_h, codec)?,
            });
        }
        let g_out_norm = read_ln(r, global_h)?;
        let g_out_proj = read_linear_coded(r, global_h, context_dim, codec)?;

        let c1_g_proj = read_linear_coded(r, context_dim, combo_h, codec)?;
        let c1_f_proj = read_linear_coded(r, combo_in, combo_h, codec)?;
        let c1_spec_proj = if is_polar {
            let w = read_table_coded(r, combo_h * 16, codec)?;
            Some(LinearWeights::new(16, combo_h, w, vec![0.0; combo_h]))
        } else {
            None
        };
        let c1_in_norm = read_ln(r, combo_h)?;
        let c1_block = read_adaln_block_coded(r, combo_h, context_dim, codec)?;

        let dh = combo_h / num_heads;
        let read_in_mult = if is_polar { 3 } else { 2 };
        let rel_len = if is_polar {
            num_heads * 16 * (2 * raw_bins - 1)
        } else {
            num_heads * 4 * (2 * num_bins - 1)
        };
        let mut blockers = Vec::with_capacity(num_rounds);
        let mut dom_blocks = Vec::with_capacity(num_rounds);
        let mut dec_blocks = Vec::with_capacity(num_rounds);
        for _ in 0..num_rounds {
            blockers.push(SplitBlockerWeights {
                norm: read_ln(r, combo_h * 2)?,
                proj: read_linear_coded(r, combo_h * 2, combo_h, codec)?,
            });
            let bin_in_proj = read_linear_coded(r, combo_h + 2, combo_h, codec)?;
            let bin_pos = read_table_coded(r, 2 * num_bins * combo_h, codec)?;
            let conv_norm = read_ln(r, combo_h)?;
            let conv_weight = read_table_coded(r, combo_h * dh * 5, codec)?;
            let conv_bias = read_f32_vec(r, combo_h)?;
            let conv_out = read_linear_coded(r, combo_h, combo_h, codec)?;
            let attn_norm = read_ln(r, combo_h)?;
            let q_proj = read_linear_coded(r, combo_h, combo_h, codec)?;
            let k_proj = read_linear_coded(r, combo_h, combo_h, codec)?;
            let v_proj = read_linear_coded(r, combo_h, combo_h, codec)?;
            let o_proj = read_linear_coded(r, combo_h, combo_h, codec)?;
            let rel_bias = read_table_coded(r, rel_len, codec)?;
            let ffn_norm = read_ln(r, combo_h)?;
            let ffn_fc1 = read_linear_coded(r, combo_h, combo_h * 2, codec)?;
            let ffn_fc2 = read_linear_coded(r, combo_h * 2, combo_h, codec)?;
            let read_norm = read_ln(r, combo_h * read_in_mult)?;
            let read_proj = read_linear_coded(r, combo_h * read_in_mult, combo_h, codec)?;
            let (transfer_u, transfer_v) = if is_polar {
                let tr = read_u32(r)? as usize;
                (
                    Some(read_linear_coded(r, combo_h, tr, codec)?),
                    Some(read_linear_coded(r, combo_h, tr, codec)?),
                )
            } else if use_invariants {
                (
                    Some(read_linear_coded(r, combo_h, 16, codec)?),
                    Some(read_linear_coded(r, combo_h, 16, codec)?),
                )
            } else {
                (None, None)
            };
            let fused_readout =
                FusedReadoutWeights::from_norm_proj(&read_norm, &read_proj, combo_h, is_polar);
            dom_blocks.push(EquityDominanceWeights {
                bin_in_proj,
                bin_pos,
                conv_norm,
                conv_weight,
                conv_bias,
                conv_out,
                attn_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                rel_bias,
                ffn_norm,
                ffn_fc1,
                ffn_fc2,
                read_norm,
                read_proj,
                fused_readout,
                transfer_u,
                transfer_v,
            });
            dec_blocks.push(read_adaln_block_coded(r, combo_h, context_dim, codec)?);
        }
        let out_norm = read_ln(r, combo_h)?;
        let out_dim = if is_smooth_spr {
            2 * spr_basis_raw.len()
        } else {
            2
        };
        let out_proj = read_linear_coded(r, combo_h, out_dim, codec)?;
        let diff_game = if has_diff_game {
            let skew_rank = read_u32(r)? as usize;
            let skew_u = read_linear_coded(r, combo_h, skew_rank, codec)?;
            let skew_v = read_linear_coded(r, combo_h, skew_rank, codec)?;
            let strat_dim = if is_legal_raise { 13 } else { 7 };
            let oop_strat = read_linear_coded(r, combo_h, strat_dim, codec)?;
            let ip_strat = read_linear_coded(r, combo_h, strat_dim, codec)?;
            let call_temp = read_f32_vec(r, 1)?[0];
            let game_scale = read_f32_vec(r, 1)?[0];
            Some(DiffGameHeadWeights {
                is_legal_raise,
                exact_xr_posterior,
                is_smooth_spr,
                smooth_min_p4: full_spr_backbone,
                skew_rank,
                skew_u,
                skew_v,
                oop_strat,
                ip_strat,
                call_temp,
                game_scale,
                spr_strat_mod: None,
            })
        } else {
            None
        };
        let mut diff_game = diff_game;
        let combo_nl = if is_enhanced_smooth {
            let m_cnt = spr_basis_raw.len();
            let nl_h = read_u32(r)? as usize;
            if nl_h == 0 || nl_h > 64 {
                return Err(format!("invalid pdrvn12 combo_nl_h={nl_h}"));
            }
            let c_proj = read_linear_coded(r, combo_h, nl_h, codec)?;
            let s_weight = read_f32_vec(r, nl_h * m_cnt)?;
            let out_weight = read_f32_vec(r, nl_h)?;
            let strat_modes = read_u32(r)? as usize;
            if strat_modes == 0 || strat_modes > 16 {
                return Err(format!("invalid pdrvn12 strat_modes={strat_modes}"));
            }
            let mix_weight = read_f32_vec(r, strat_modes * m_cnt)?;
            let oop_delta = read_linear_coded(r, combo_h, 13 * strat_modes, codec)?;
            let ip_delta = read_linear_coded(r, combo_h, 13 * strat_modes, codec)?;
            if let Some(gh) = diff_game.as_mut() {
                gh.spr_strat_mod = Some(SprStratModWeights {
                    num_modes: strat_modes,
                    mix_weight,
                    oop_delta,
                    ip_delta,
                });
            }
            Some(SmoothComboNlWeights {
                hidden: nl_h,
                c_proj,
                s_weight,
                out_weight,
            })
        } else {
            None
        };
        let tourney = if has_tourney_adapter {
            let g_risk_w = read_table_coded(r, global_h * V15_RISK_GLOBAL_DIM, codec)?;
            let g_risk_proj = LinearWeights::new(
                V15_RISK_GLOBAL_DIM,
                global_h,
                g_risk_w,
                vec![0.0; global_h],
            );
            let c1_ada_w = read_table_coded(r, combo_h * 3 * V15_RISK_ROLE_DIM, codec)?;
            let c1_ada_risk = LinearWeights::new(
                V15_RISK_ROLE_DIM,
                combo_h * 3,
                c1_ada_w,
                vec![0.0; combo_h * 3],
            );
            let mut dec_ada_risk = Vec::with_capacity(num_rounds);
            let mut dom_risk = Vec::with_capacity(num_rounds);
            for _ in 0..num_rounds {
                let dw = read_table_coded(r, combo_h * 3 * V15_RISK_ROLE_DIM, codec)?;
                dec_ada_risk.push(LinearWeights::new(
                    V15_RISK_ROLE_DIM,
                    combo_h * 3,
                    dw,
                    vec![0.0; combo_h * 3],
                ));
                let bw = read_table_coded(r, combo_h * V15_RISK_ROLE_DIM, codec)?;
                dom_risk.push(LinearWeights::new(
                    V15_RISK_ROLE_DIM,
                    combo_h,
                    bw,
                    vec![0.0; combo_h],
                ));
            }
            let tau_in = context_dim + 2 * combo_h + V15_RISK_GLOBAL_DIM;
            let tau_fc1 = read_linear_coded(r, tau_in, V15_TAU_HIDDEN_DIM, codec)?;
            let tau_fc2 = read_linear_coded(r, V15_TAU_HIDDEN_DIM, 1, codec)?;
            let c_tau_raw = read_f32_vec(r, 1)?[0];
            Some(TourneyAdapterV15 {
                g_risk_proj,
                c1_ada_risk,
                dec_ada_risk,
                dom_risk,
                tau_fc1,
                tau_fc2,
                c_tau_raw,
            })
        } else {
            None
        };
        let tourney_v16 = if has_tourney_v16_adapter {
            let m_cnt = spr_basis_raw.len();
            let g_risk_w = read_table_coded(r, global_h * V16_RISK_GLOBAL_DIM, codec)?;
            let g_risk_proj = LinearWeights::new(
                V16_RISK_GLOBAL_DIM,
                global_h,
                g_risk_w,
                vec![0.0; global_h],
            );
            let c1_ada_w = read_table_coded(r, combo_h * 3 * V16_RISK_ROLE_DIM, codec)?;
            let c1_ada_risk = LinearWeights::new(
                V16_RISK_ROLE_DIM,
                combo_h * 3,
                c1_ada_w,
                vec![0.0; combo_h * 3],
            );
            let mut dec_ada_risk = Vec::with_capacity(num_rounds);
            let mut dom_risk = Vec::with_capacity(num_rounds);
            let mut nzs_transfer_o = Vec::with_capacity(num_rounds);
            let mut nzs_transfer_i = Vec::with_capacity(num_rounds);
            for _ in 0..num_rounds {
                let dw = read_table_coded(r, combo_h * 3 * V16_RISK_ROLE_DIM, codec)?;
                dec_ada_risk.push(LinearWeights::new(
                    V16_RISK_ROLE_DIM,
                    combo_h * 3,
                    dw,
                    vec![0.0; combo_h * 3],
                ));
                let bw = read_table_coded(r, combo_h * V16_RISK_ROLE_DIM, codec)?;
                dom_risk.push(LinearWeights::new(
                    V16_RISK_ROLE_DIM,
                    combo_h,
                    bw,
                    vec![0.0; combo_h],
                ));
                let nzo_w = read_table_coded(r, m_cnt * V16_RISK_ROLE_DIM, codec)?;
                nzs_transfer_o.push(LinearWeights::new(
                    V16_RISK_ROLE_DIM,
                    m_cnt,
                    nzo_w,
                    vec![0.0; m_cnt],
                ));
                let nzi_w = read_table_coded(r, m_cnt * V16_RISK_ROLE_DIM, codec)?;
                nzs_transfer_i.push(LinearWeights::new(
                    V16_RISK_ROLE_DIM,
                    m_cnt,
                    nzi_w,
                    vec![0.0; m_cnt],
                ));
            }
            let ko_head = read_linear_coded(r, combo_h, 1, codec)?;
            let c_ko_raw = read_f32_vec(r, 1)?[0];
            Some(TourneyAdapterV16 {
                g_risk_proj,
                c1_ada_risk,
                dec_ada_risk,
                dom_risk,
                nzs_transfer_o,
                nzs_transfer_i,
                ko_head,
                c_ko_raw,
            })
        } else {
            None
        };
        Ok(Self {
            global_in,
            combo_in,
            global_h,
            context_dim,
            combo_h,
            num_bins,
            num_heads,
            num_rounds,
            use_invariants,
            is_polar,
            is_smooth_spr,
            full_spr_backbone,
            has_draw_geom,
            spr_scale,
            spr_basis_raw,
            street_tag,
            g_in_proj,
            g_in_norm,
            g_blocks,
            g_out_norm,
            g_out_proj,
            c1_g_proj,
            c1_f_proj,
            c1_spec_proj,
            c1_in_norm,
            c1_block,
            blockers,
            dom_blocks,
            dec_blocks,
            out_norm,
            out_proj,
            combo_nl,
            diff_game,
            tourney,
            tourney_v16,
        })
    }

    pub fn inner_magic(&self) -> &'static [u8; 8] {
        if self.is_smooth_spr {
            if self.tourney_v16.is_some() {
                PDRVN16_MAGIC
            } else if self.tourney.is_some() {
                PDRVN15_MAGIC
            } else if self.has_draw_geom {
                PDRVN14_MAGIC
            } else if self.full_spr_backbone {
                PDRVN13_MAGIC
            } else if self.combo_nl.is_some() {
                PDRVN12_MAGIC
            } else {
                PDRVN11_MAGIC
            }
        } else if let Some(gh) = &self.diff_game {
            if gh.exact_xr_posterior {
                PDRVN10_MAGIC
            } else if gh.is_legal_raise {
                PDRVN9_MAGIC
            } else {
                PDRVN8_MAGIC
            }
        } else if self.is_polar {
            PDRVN7_MAGIC
        } else if self.use_invariants {
            PDRVN6_MAGIC
        } else {
            PDRVN5_MAGIC
        }
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<(), String> {
        self.write_to_coded(w, WeightCodec::F32)
    }

    pub fn write_quantized_to<W: Write>(&self, w: &mut W, codec: WeightCodec) -> Result<(), String> {
        if codec == WeightCodec::F32 {
            return self.write_to_coded(w, WeightCodec::F32);
        }
        w.write_all(PDRVNQ_MAGIC)
            .map_err(|e| format!("write pdrvnq magic failed: {e}"))?;
        w.write_all(&[codec as u8])
            .map_err(|e| format!("write pdrvnq codec failed: {e}"))?;
        self.write_to_coded(w, codec)
    }

    fn write_to_coded<W: Write>(&self, w: &mut W, codec: WeightCodec) -> Result<(), String> {
        w.write_all(self.inner_magic())
            .map_err(|e| format!("write pdrvn5/6/7 magic failed: {e}"))?;
        write_u32(w, self.global_in as u32)?;
        write_u32(w, self.combo_in as u32)?;
        write_u32(w, self.global_h as u32)?;
        write_u32(w, self.g_blocks.len() as u32)?;
        write_u32(w, self.context_dim as u32)?;
        write_u32(w, self.combo_h as u32)?;
        write_u32(w, if self.is_polar { (self.num_bins / 2) as u32 } else { self.num_bins as u32 })?;
        write_u32(w, self.num_heads as u32)?;
        write_u32(w, self.num_rounds as u32)?;
        write_u32(w, self.street_tag)?;
        if self.is_smooth_spr {
            write_u32(w, self.spr_basis_raw.len() as u32)?;
            write_f32_slice(w, &self.spr_basis_raw)?;
        } else if self.use_invariants {
            write_f32_slice(w, &[self.spr_scale])?;
        }

        write_linear_coded(w, &self.g_in_proj, codec)?;
        write_ln(w, &self.g_in_norm)?;
        for b in &self.g_blocks {
            write_ln(w, &b.norm1)?;
            write_linear_coded(w, &b.fc1, codec)?;
            write_ln(w, &b.norm2)?;
            write_linear_coded(w, &b.fc2, codec)?;
        }
        write_ln(w, &self.g_out_norm)?;
        write_linear_coded(w, &self.g_out_proj, codec)?;

        write_linear_coded(w, &self.c1_g_proj, codec)?;
        write_linear_coded(w, &self.c1_f_proj, codec)?;
        if let Some(sp) = &self.c1_spec_proj {
            write_table_coded(w, &sp.weight, codec)?;
        }
        write_ln(w, &self.c1_in_norm)?;
        write_adaln_block_coded(w, &self.c1_block, codec)?;

        for r in 0..self.num_rounds {
            let bl = &self.blockers[r];
            write_ln(w, &bl.norm)?;
            write_linear_coded(w, &bl.proj, codec)?;
            let dm = &self.dom_blocks[r];
            write_linear_coded(w, &dm.bin_in_proj, codec)?;
            write_table_coded(w, &dm.bin_pos, codec)?;
            write_ln(w, &dm.conv_norm)?;
            write_table_coded(w, &dm.conv_weight, codec)?;
            write_f32_slice(w, &dm.conv_bias)?;
            write_linear_coded(w, &dm.conv_out, codec)?;
            write_ln(w, &dm.attn_norm)?;
            write_linear_coded(w, &dm.q_proj, codec)?;
            write_linear_coded(w, &dm.k_proj, codec)?;
            write_linear_coded(w, &dm.v_proj, codec)?;
            write_linear_coded(w, &dm.o_proj, codec)?;
            write_table_coded(w, &dm.rel_bias, codec)?;
            write_ln(w, &dm.ffn_norm)?;
            write_linear_coded(w, &dm.ffn_fc1, codec)?;
            write_linear_coded(w, &dm.ffn_fc2, codec)?;
            write_ln(w, &dm.read_norm)?;
            write_linear_coded(w, &dm.read_proj, codec)?;
            if self.use_invariants {
                if let (Some(tu), Some(tv)) = (&dm.transfer_u, &dm.transfer_v) {
                    if self.is_polar {
                        write_u32(w, tu.out_dim as u32)?;
                    }
                    write_linear_coded(w, tu, codec)?;
                    write_linear_coded(w, tv, codec)?;
                }
            }
            write_adaln_block_coded(w, &self.dec_blocks[r], codec)?;
        }
        write_ln(w, &self.out_norm)?;
        write_linear_coded(w, &self.out_proj, codec)?;
        if let Some(gh) = &self.diff_game {
            write_u32(w, gh.skew_rank as u32)?;
            write_linear_coded(w, &gh.skew_u, codec)?;
            write_linear_coded(w, &gh.skew_v, codec)?;
            write_linear_coded(w, &gh.oop_strat, codec)?;
            write_linear_coded(w, &gh.ip_strat, codec)?;
            write_f32_slice(w, &[gh.call_temp, gh.game_scale])?;
        }
        if let Some(nl) = &self.combo_nl {
            write_u32(w, nl.hidden as u32)?;
            write_linear_coded(w, &nl.c_proj, codec)?;
            write_f32_slice(w, &nl.s_weight)?;
            write_f32_slice(w, &nl.out_weight)?;
            let sm = self
                .diff_game
                .as_ref()
                .and_then(|g| g.spr_strat_mod.as_ref())
                .ok_or_else(|| "PDRVN012 missing spr_strat_mod".to_string())?;
            write_u32(w, sm.num_modes as u32)?;
            write_f32_slice(w, &sm.mix_weight)?;
            write_linear_coded(w, &sm.oop_delta, codec)?;
            write_linear_coded(w, &sm.ip_delta, codec)?;
        }
        if let Some(ta) = &self.tourney {
            write_table_coded(w, &ta.g_risk_proj.weight, codec)?;
            write_table_coded(w, &ta.c1_ada_risk.weight, codec)?;
            for r in 0..self.num_rounds {
                write_table_coded(w, &ta.dec_ada_risk[r].weight, codec)?;
                write_table_coded(w, &ta.dom_risk[r].weight, codec)?;
            }
            write_linear_coded(w, &ta.tau_fc1, codec)?;
            write_linear_coded(w, &ta.tau_fc2, codec)?;
            write_f32_slice(w, &[ta.c_tau_raw])?;
        }
        if let Some(ta16) = &self.tourney_v16 {
            write_table_coded(w, &ta16.g_risk_proj.weight, codec)?;
            write_table_coded(w, &ta16.c1_ada_risk.weight, codec)?;
            for r in 0..self.num_rounds {
                write_table_coded(w, &ta16.dec_ada_risk[r].weight, codec)?;
                write_table_coded(w, &ta16.dom_risk[r].weight, codec)?;
                write_table_coded(w, &ta16.nzs_transfer_o[r].weight, codec)?;
                write_table_coded(w, &ta16.nzs_transfer_i[r].weight, codec)?;
            }
            write_linear_coded(w, &ta16.ko_head, codec)?;
            write_f32_slice(w, &[ta16.c_ko_raw])?;
        }
        Ok(())
    }

    pub fn forward_global_ctx_into(
        &self,
        g_in: &[f32],
        state: &mut Vec<f32>,
        buf1: &mut Vec<f32>,
        buf2: &mut Vec<f32>,
        ctx: &mut Vec<f32>,
        g_emb_out: &mut Vec<f32>,
    ) {
        self.forward_global_ctx_with_risk_slice_into(g_in, None, state, buf1, buf2, ctx, g_emb_out);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_global_ctx_with_risk_slice_into(
        &self,
        g_in: &[f32],
        risk_g: Option<&[f32]>,
        state: &mut Vec<f32>,
        buf1: &mut Vec<f32>,
        buf2: &mut Vec<f32>,
        ctx: &mut Vec<f32>,
        g_emb_out: &mut Vec<f32>,
    ) {
        let gh = self.global_h;
        state.resize(gh, 0.0);
        buf1.resize(gh, 0.0);
        buf2.resize(gh, 0.0);
        ctx.resize(self.context_dim, 0.0);
        g_emb_out.resize(self.combo_h, 0.0);

        linear_forward(&self.g_in_proj, g_in, buf1);
        if let Some(rg) = risk_g {
            if let Some(ta16) = &self.tourney_v16 {
                if rg.len() == V16_RISK_GLOBAL_DIM {
                    linear_forward(&ta16.g_risk_proj, rg, buf2);
                    for (b, &d) in buf1.iter_mut().zip(buf2.iter()) {
                        *b += d;
                    }
                }
            } else if let Some(ta) = &self.tourney {
                if rg.len() == V15_RISK_GLOBAL_DIM {
                    linear_forward(&ta.g_risk_proj, rg, buf2);
                    for (b, &d) in buf1.iter_mut().zip(buf2.iter()) {
                        *b += d;
                    }
                }
            }
        }
        layer_norm_into(&self.g_in_norm, buf1, state);
        silu_inplace(state);
        for b in &self.g_blocks {
            layer_norm_into(&b.norm1, state, buf1);
            linear_forward(&b.fc1, buf1, buf2);
            silu_inplace(buf2);
            layer_norm_into(&b.norm2, buf2, buf1);
            linear_forward(&b.fc2, buf1, buf2);
            for (s, &d) in state.iter_mut().zip(buf2.iter()) {
                *s += d;
            }
        }
        layer_norm_into(&self.g_out_norm, state, buf1);
        linear_forward(&self.g_out_proj, buf1, ctx);
        linear_forward(&self.c1_g_proj, ctx, g_emb_out);
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_blocker_spectrum_into_mapped(
        own_combos: &[ComboWeight],
        own_pos: &[(usize, usize)],
        opp_combos: &[ComboWeight],
        opp_full_pos: &[(usize, usize)],
        opp_to_rep: Option<&[u16]>,
        opp_norm: &[f32; NUM_PRIVATE_COMBOS],
        opp_eq: &[f32],
        opp_slot: &mut Vec<i32>,
        out_spec: &mut Vec<[f32; 16]>,
    ) {
        opp_slot.clear();
        opp_slot.resize(NUM_PRIVATE_COMBOS, -1);
        let mut r_sum = 0.0f32;
        for &(_, idx) in opp_full_pos {
            let r = opp_norm[idx];
            if r > 0.0 {
                r_sum += r;
            }
        }
        let inv_r = 1.0 / r_sum.max(1e-8);
        let mut tot_oct = [0.0f32; 8];
        let mut card_oct = [[0.0f32; 8]; 52];
        for (k, &(j, idx)) in opp_full_pos.iter().enumerate() {
            let rep_k = opp_to_rep.map_or(k, |m| m[k] as usize);
            opp_slot[idx] = rep_k as i32;
            let r = opp_norm[idx] * inv_r;
            if r > 0.0 {
                let pos = opp_eq[rep_k].clamp(0.0, 1.0) * 7.0;
                let q0 = pos.floor().clamp(0.0, 6.0) as usize;
                let frac = (pos - q0 as f32).clamp(0.0, 1.0);
                let w0 = r * (1.0 - frac);
                let w1 = r * frac;
                tot_oct[q0] += w0;
                tot_oct[q0 + 1] += w1;
                let cw = opp_combos[j];
                let c0 = cw.first.index();
                let c1 = cw.second.index();
                card_oct[c0][q0] += w0;
                card_oct[c0][q0 + 1] += w1;
                card_oct[c1][q0] += w0;
                card_oct[c1][q0 + 1] += w1;
            }
        }
        for q in 0..8 {
            tot_oct[q] = tot_oct[q].max(0.02);
        }

        out_spec.clear();
        out_spec.resize(own_pos.len(), [0.0f32; 16]);
        for (k, &(i, idx)) in own_pos.iter().enumerate() {
            let cw = own_combos[i];
            let c0 = cw.first.index();
            let c1 = cw.second.index();
            let mut same_oct = [0.0f32; 8];
            let slot = opp_slot[idx];
            if slot >= 0 {
                let r = opp_norm[idx] * inv_r;
                if r > 0.0 {
                    let pos = opp_eq[slot as usize].clamp(0.0, 1.0) * 7.0;
                    let q0 = pos.floor().clamp(0.0, 6.0) as usize;
                    let frac = (pos - q0 as f32).clamp(0.0, 1.0);
                    same_oct[q0] = r * (1.0 - frac);
                    same_oct[q0 + 1] = r * frac;
                }
            }
            let row = &mut out_spec[k];
            for q in 0..8 {
                let v0 = card_oct[c0][q];
                let v1 = card_oct[c1][q];
                let inv_d = 1.0 / tot_oct[q];
                row[q] = ((v0 + v1 - same_oct[q]).max(0.0) * inv_d).clamp(0.0, 1.5);
                row[8 + q] = ((v0 - v1).abs() * inv_d).clamp(0.0, 1.5);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_blocker_spectrum_into(
        own_combos: &[ComboWeight],
        own_pos: &[(usize, usize)],
        opp_combos: &[ComboWeight],
        opp_pos: &[(usize, usize)],
        opp_norm: &[f32; NUM_PRIVATE_COMBOS],
        opp_eq: &[f32],
        opp_slot: &mut Vec<i32>,
        out_spec: &mut Vec<[f32; 16]>,
    ) {
        Self::compute_blocker_spectrum_into_mapped(
            own_combos, own_pos, opp_combos, opp_pos, None, opp_norm, opp_eq, opp_slot, out_spec,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_round1_adaln_into(
        &self,
        g_emb: &[f32],
        ctx_silu: &[f32],
        feats: &[[f32; EQV2_COMBO_DIM]],
        spec_opt: Option<&[[f32; 16]]>,
        out_emb: &mut Vec<f32>,
        ada_mod: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        self.forward_round1_adaln_const_into::<EQV2_COMBO_DIM>(
            g_emb, ctx_silu, None, feats, spec_opt, out_emb, ada_mod, state, buf1, buf2,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_round1_adaln_v14_into(
        &self,
        g_emb: &[f32],
        ctx_silu: &[f32],
        feats: &[[f32; EQV2_COMBO_DIM_V14]],
        spec_opt: Option<&[[f32; 16]]>,
        out_emb: &mut Vec<f32>,
        ada_mod: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        self.forward_round1_adaln_const_into::<EQV2_COMBO_DIM_V14>(
            g_emb, ctx_silu, None, feats, spec_opt, out_emb, ada_mod, state, buf1, buf2,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_round1_adaln_v14_with_risk_into(
        &self,
        g_emb: &[f32],
        ctx_silu: &[f32],
        ada_risk_delta: Option<&[f32]>,
        feats: &[[f32; EQV2_COMBO_DIM_V14]],
        spec_opt: Option<&[[f32; 16]]>,
        out_emb: &mut Vec<f32>,
        ada_mod: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        self.forward_round1_adaln_const_into::<EQV2_COMBO_DIM_V14>(
            g_emb, ctx_silu, ada_risk_delta, feats, spec_opt, out_emb, ada_mod, state, buf1, buf2,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_round1_adaln_const_into<const D: usize>(
        &self,
        g_emb: &[f32],
        ctx_silu: &[f32],
        ada_risk_delta: Option<&[f32]>,
        feats: &[[f32; D]],
        spec_opt: Option<&[[f32; 16]]>,
        out_emb: &mut Vec<f32>,
        ada_mod: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        const B: usize = 16;
        ada_mod.resize(ch * 3, 0.0);
        linear_forward(&self.c1_block.ada, ctx_silu, ada_mod);
        if let Some(delta) = ada_risk_delta {
            for (a, &d) in ada_mod.iter_mut().zip(delta.iter()) {
                *a += d;
            }
        }
        let shift1 = &ada_mod[0..ch];
        let scale1 = &ada_mod[ch..2 * ch];
        let gate = &ada_mod[2 * ch..3 * ch];

        out_emb.resize(feats.len() * ch, 0.0);
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);
        let mut fin = [[0.0f32; B]; D];
        let mut sin = [[0.0f32; B]; 16];

        let mut start = 0usize;
        while start < feats.len() {
            let count = (feats.len() - start).min(B);
            for k in 0..D {
                for b in 0..count {
                    fin[k][b] = feats[start + b][k];
                }
                for b in count..B {
                    fin[k][b] = 0.0;
                }
            }
            linear_batch16(&self.c1_f_proj, &fin, buf1);
            if let (Some(sp), Some(spec)) = (&self.c1_spec_proj, spec_opt) {
                for k in 0..16 {
                    for b in 0..count {
                        sin[k][b] = spec[start + b][k];
                    }
                    for b in count..B {
                        sin[k][b] = 0.0;
                    }
                }
                linear_batch16(sp, &sin, buf2);
                for o in 0..ch {
                    let g = g_emb[o];
                    for b in 0..B {
                        buf1[o][b] += buf2[o][b] + g;
                    }
                }
            } else {
                for o in 0..ch {
                    let g = g_emb[o];
                    for b in 0..B {
                        buf1[o][b] += g;
                    }
                }
            }
            layer_norm_batch16(&self.c1_in_norm, buf1, state);
            silu_batch16(state);

            layer_norm_batch16(&self.c1_block.norm1, state, buf1);
            for o in 0..ch {
                let sc = 1.0 + scale1[o];
                let sh = shift1[o];
                for b in 0..B {
                    buf1[o][b] = buf1[o][b] * sc + sh;
                }
            }
            linear_batch16(&self.c1_block.fc1, buf1, buf2);
            silu_batch16(buf2);
            layer_norm_batch16(&self.c1_block.norm2, buf2, buf1);
            linear_batch16(&self.c1_block.fc2, buf1, buf2);
            for o in 0..ch {
                let gt = 1.0 + gate[o];
                for b in 0..B {
                    state[o][b] += gt * buf2[o][b];
                }
            }
            for b in 0..count {
                let dst = &mut out_emb[(start + b) * ch..(start + b + 1) * ch];
                for o in 0..ch {
                    dst[o] = state[o][b];
                }
            }
            start += count;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_split_blocker_into(
        &self,
        bl: &SplitBlockerWeights,
        own_combos: &[ComboWeight],
        own_pos: &[(usize, usize)],
        opp_combos: &[ComboWeight],
        opp_pos: &[(usize, usize)],
        opp_norm: &[f32; NUM_PRIVATE_COMBOS],
        opp_emb: &[f32],
        opp_slot: &mut Vec<i32>,
        card_emb: &mut Vec<f32>,
        card_mass: &mut Vec<f32>,
        out_blk: &mut Vec<f32>,
        state2: &mut Vec<[f32; 16]>,
        buf2_1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        self.forward_split_blocker_into_mapped(
            bl, own_combos, own_pos, opp_combos, opp_pos, None, opp_norm, opp_emb, opp_slot,
            card_emb, card_mass, out_blk, state2, buf2_1, buf2,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_split_blocker_into_mapped(
        &self,
        bl: &SplitBlockerWeights,
        own_combos: &[ComboWeight],
        own_pos: &[(usize, usize)],
        opp_combos: &[ComboWeight],
        opp_full_pos: &[(usize, usize)],
        opp_to_rep: Option<&[u16]>,
        opp_norm: &[f32; NUM_PRIVATE_COMBOS],
        opp_emb: &[f32],
        opp_slot: &mut Vec<i32>,
        card_emb: &mut Vec<f32>,
        card_mass: &mut Vec<f32>,
        out_blk: &mut Vec<f32>,
        state2: &mut Vec<[f32; 16]>,
        buf2_1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        opp_slot.clear();
        opp_slot.resize(NUM_PRIVATE_COMBOS, -1);
        card_emb.clear();
        card_emb.resize(52 * ch, 0.0);
        card_mass.clear();
        card_mass.resize(52, 0.0);

        for (k, &(j, idx)) in opp_full_pos.iter().enumerate() {
            let rep_k = opp_to_rep.map_or(k, |m| m[k] as usize);
            opp_slot[idx] = rep_k as i32;
            let r = opp_norm[idx];
            if r > 0.0 {
                let cw = opp_combos[j];
                let c0 = cw.first.index();
                let c1 = cw.second.index();
                card_mass[c0] += r;
                card_mass[c1] += r;
                let src = &opp_emb[rep_k * ch..(rep_k + 1) * ch];
                axpy_f32(&mut card_emb[c0 * ch..(c0 + 1) * ch], src, r);
                axpy_f32(&mut card_emb[c1 * ch..(c1 + 1) * ch], src, r);
            }
        }

        const B: usize = 16;
        out_blk.resize(own_pos.len() * ch, 0.0);
        state2.resize(ch * 2, [0.0f32; B]);
        buf2_1.resize(ch * 2, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);

        let mut start = 0usize;
        while start < own_pos.len() {
            let count = (own_pos.len() - start).min(B);
            if count < B {
                for d in 0..ch * 2 {
                    state2[d] = [0.0f32; B];
                }
            }
            for b in 0..count {
                let (i, idx) = own_pos[start + b];
                let cw = own_combos[i];
                let c0 = cw.first.index();
                let c1 = cw.second.index();
                let same_r = opp_norm[idx];
                let half_r = 0.5 * same_r;
                let m0 = (card_mass[c0] - half_r).max(0.0);
                let m1 = (card_mass[c1] - half_r).max(0.0);
                let b_mass = (card_mass[c0] + card_mass[c1] - same_r).max(0.0);
                let s0 = &card_emb[c0 * ch..(c0 + 1) * ch];
                let s1 = &card_emb[c1 * ch..(c1 + 1) * ch];
                let slot = opp_slot[idx];
                let inv_m0 = if m0 > 1e-6 { 1.0 / m0 } else { 0.0 };
                let inv_m1 = if m1 > 1e-6 { 1.0 / m1 } else { 0.0 };
                let inv_bm = if b_mass > 1e-6 { 1.0 / b_mass } else { 0.0 };
                if same_r > 0.0 && slot >= 0 {
                    let se = &opp_emb[(slot as usize) * ch..((slot as usize) + 1) * ch];
                    for d in 0..ch {
                        let sw = same_r * se[d];
                        let hw = 0.5 * sw;
                        let e0 = (s0[d] - hw) * inv_m0;
                        let e1 = (s1[d] - hw) * inv_m1;
                        let bm = (s0[d] + s1[d] - sw) * inv_bm;
                        unsafe {
                            *state2.get_unchecked_mut(d).get_unchecked_mut(b) = bm;
                            *state2.get_unchecked_mut(ch + d).get_unchecked_mut(b) = (e0 - e1).abs();
                        }
                    }
                } else {
                    for d in 0..ch {
                        let e0 = s0[d] * inv_m0;
                        let e1 = s1[d] * inv_m1;
                        let bm = (s0[d] + s1[d]) * inv_bm;
                        unsafe {
                            *state2.get_unchecked_mut(d).get_unchecked_mut(b) = bm;
                            *state2.get_unchecked_mut(ch + d).get_unchecked_mut(b) = (e0 - e1).abs();
                        }
                    }
                }
            }
            layer_norm_batch16(&bl.norm, state2, buf2_1);
            linear_batch16(&bl.proj, buf2_1, buf2);
            for b in 0..count {
                let dst = &mut out_blk[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            start += count;
        }
    }

    /// Exact `O(52 * nb^2 + N)` inclusion-exclusion `32x32` legal bin-pair density `Jn` +
    /// marginals `(Jn_row, Jn_col)` for `PDRVN009` (`LegalRaiseDiffGameNet`):
    ///     J[k, l] = clamp_min(m_O[k]*m_I[l] - sum_c C_O[c,k]*C_I[c,l] + sum_h A[h,k]*B[h,l], 0)
    #[allow(clippy::too_many_arguments)]
    pub fn compute_legal_bin_pair_mass_into(
        &self,
        oop_combos: &[ComboWeight],
        oop_pos: &[(usize, usize)],
        oop_norm: &[f32; NUM_PRIVATE_COMBOS],
        eq_o: &[f32],
        vol_o: &[f32],
        ip_combos: &[ComboWeight],
        ip_pos: &[(usize, usize)],
        ip_norm: &[f32; NUM_PRIVATE_COMBOS],
        eq_i: &[f32],
        vol_i: &[f32],
        ip_slot: &mut Vec<i32>,
        jn_out: &mut Vec<f32>,
        jn_row_out: &mut Vec<f32>,
        jn_col_out: &mut Vec<f32>,
    ) {
        self.compute_legal_bin_pair_mass_into_mapped(
            oop_combos, oop_pos, None, oop_norm, eq_o, vol_o, ip_combos, ip_pos, None, ip_norm,
            eq_i, vol_i, ip_slot, jn_out, jn_row_out, jn_col_out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_legal_bin_pair_mass_into_mapped(
        &self,
        oop_combos: &[ComboWeight],
        oop_full_pos: &[(usize, usize)],
        oop_to_rep: Option<&[u16]>,
        oop_norm: &[f32; NUM_PRIVATE_COMBOS],
        eq_o: &[f32],
        vol_o: &[f32],
        ip_combos: &[ComboWeight],
        ip_full_pos: &[(usize, usize)],
        ip_to_rep: Option<&[u16]>,
        ip_norm: &[f32; NUM_PRIVATE_COMBOS],
        eq_i: &[f32],
        vol_i: &[f32],
        ip_slot: &mut Vec<i32>,
        jn_out: &mut Vec<f32>,
        jn_row_out: &mut Vec<f32>,
        jn_col_out: &mut Vec<f32>,
    ) {
        let nb = self.num_bins;
        let be = nb / 2;
        let max_b = (be - 2) as f32;
        let mut ro_sum = 0.0f32;
        for &(_, idx) in oop_full_pos {
            ro_sum += oop_norm[idx];
        }
        let mut ri_sum = 0.0f32;
        for &(_, idx) in ip_full_pos {
            ri_sum += ip_norm[idx];
        }
        let inv_ro = 1.0 / ro_sum.max(1e-8);
        let inv_ri = 1.0 / ri_sum.max(1e-8);

        debug_assert!(nb <= 64);
        let mut m_o_buf = [0.0f32; 64];
        let mut m_i_buf = [0.0f32; 64];
        let mut c_o_buf = [0.0f32; 52 * 64];
        let mut c_i_buf = [0.0f32; 52 * 64];
        let m_o = &mut m_o_buf[..nb];
        let m_i = &mut m_i_buf[..nb];
        let c_o = &mut c_o_buf[..52 * nb];
        let c_i = &mut c_i_buf[..52 * nb];

        ip_slot.clear();
        ip_slot.resize(NUM_PRIVATE_COMBOS, -1);
        for (k, &(_, idx)) in ip_full_pos.iter().enumerate() {
            let rep_k = ip_to_rep.map_or(k, |m| m[k] as usize);
            ip_slot[idx] = rep_k as i32;
        }

        // Accumulate m_O, C_O
        for (k, &(i, idx)) in oop_full_pos.iter().enumerate() {
            let r = oop_norm[idx] * inv_ro;
            if r <= 0.0 {
                continue;
            }
            let ko = oop_to_rep.map_or(k, |m| m[k] as usize);
            let pos = eq_o[ko].clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let b1 = b0 + 1;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let fv = vol_o[ko].clamp(0.0, 1.0);
            let ws = [
                (b0, r * (1.0 - fe) * (1.0 - fv)),
                (b1, r * fe * (1.0 - fv)),
                (be + b0, r * (1.0 - fe) * fv),
                (be + b1, r * fe * fv),
            ];
            let cw = oop_combos[i];
            let c0 = cw.first.index() * nb;
            let c1 = cw.second.index() * nb;
            for (bi, w) in ws {
                m_o[bi] += w;
                c_o[c0 + bi] += w;
                c_o[c1 + bi] += w;
            }
        }
        // Accumulate m_I, C_I
        for (k, &(i, idx)) in ip_full_pos.iter().enumerate() {
            let r = ip_norm[idx] * inv_ri;
            if r <= 0.0 {
                continue;
            }
            let ki = ip_to_rep.map_or(k, |m| m[k] as usize);
            let pos = eq_i[ki].clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let b1 = b0 + 1;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let fv = vol_i[ki].clamp(0.0, 1.0);
            let ws = [
                (b0, r * (1.0 - fe) * (1.0 - fv)),
                (b1, r * fe * (1.0 - fv)),
                (be + b0, r * (1.0 - fe) * fv),
                (be + b1, r * fe * fv),
            ];
            let cw = ip_combos[i];
            let c0 = cw.first.index() * nb;
            let c1 = cw.second.index() * nb;
            for (bi, w) in ws {
                m_i[bi] += w;
                c_i[c0 + bi] += w;
                c_i[c1 + bi] += w;
            }
        }

        // J = m_O * m_I^T - C_O^T * C_I + A^T * B
        jn_out.clear();
        jn_out.resize(nb * nb, 0.0);
        for k in 0..nb {
            let mok = m_o[k];
            for l in 0..nb {
                jn_out[k * nb + l] = mok * m_i[l];
            }
        }
        for c in 0..52 {
            let co_row = &c_o[c * nb..(c + 1) * nb];
            let ci_row = &c_i[c * nb..(c + 1) * nb];
            for k in 0..nb {
                let cok = co_row[k];
                if cok == 0.0 {
                    continue;
                }
                let j_row = &mut jn_out[k * nb..(k + 1) * nb];
                for l in 0..nb {
                    j_row[l] -= cok * ci_row[l];
                }
            }
        }
        // Add same-combo double-subtraction correction + sum_h A[h, k] * B[h, l]
        for (k, &(_, idx)) in oop_full_pos.iter().enumerate() {
            let ki = ip_slot[idx];
            if ki < 0 {
                continue;
            }
            let ki = ki as usize;
            let ro = oop_norm[idx] * inv_ro;
            let ri = ip_norm[idx] * inv_ri;
            if ro <= 0.0 || ri <= 0.0 {
                continue;
            }
            let ko = oop_to_rep.map_or(k, |m| m[k] as usize);
            let po = eq_o[ko].clamp(0.0, 1.0) * (be - 1) as f32;
            let bo0 = po.floor().clamp(0.0, max_b) as usize;
            let feo = (po - bo0 as f32).clamp(0.0, 1.0);
            let fvo = vol_o[ko].clamp(0.0, 1.0);
            let ao = [
                (bo0, ro * (1.0 - feo) * (1.0 - fvo)),
                (bo0 + 1, ro * feo * (1.0 - fvo)),
                (be + bo0, ro * (1.0 - feo) * fvo),
                (be + bo0 + 1, ro * feo * fvo),
            ];
            let pi = eq_i[ki].clamp(0.0, 1.0) * (be - 1) as f32;
            let bi0 = pi.floor().clamp(0.0, max_b) as usize;
            let fei = (pi - bi0 as f32).clamp(0.0, 1.0);
            let fvi = vol_i[ki].clamp(0.0, 1.0);
            let bi_arr = [
                (bi0, ri * (1.0 - fei) * (1.0 - fvi)),
                (bi0 + 1, ri * fei * (1.0 - fvi)),
                (be + bi0, ri * (1.0 - fei) * fvi),
                (be + bi0 + 1, ri * fei * fvi),
            ];
            for (kb, wa) in ao {
                for (lb, wb) in bi_arr {
                    jn_out[kb * nb + lb] += wa * wb;
                }
            }
        }

        let mut j_tot = 0.0f32;
        for v in jn_out.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
            j_tot += *v;
        }
        let inv_tot = 1.0 / j_tot.max(1e-8);
        jn_row_out.clear();
        jn_row_out.resize(nb, 0.0);
        jn_col_out.clear();
        jn_col_out.resize(nb, 0.0);
        for k in 0..nb {
            let mut rsum = 0.0f32;
            for l in 0..nb {
                let v = jn_out[k * nb + l] * inv_tot;
                jn_out[k * nb + l] = v;
                rsum += v;
                jn_col_out[l] += v;
            }
            jn_row_out[k] = rsum;
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn forward_dominance_block_into(
        &self,
        dm: &EquityDominanceWeights,
        c_oop: &[f32],
        c_ip: &[f32],
        eq_o: &[f32],
        eq_i: &[f32],
        vol_o: Option<&[f32]>,
        vol_i: Option<&[f32]>,
        wo: &[f32],
        wi: &[f32],
        dom_oop: &mut Vec<f32>,
        dom_ip: &mut Vec<f32>,
        bin_mass: &mut Vec<f32>,
        bin_mass_o: &mut Vec<f32>,
        bin_mass_i: &mut Vec<f32>,
        bin_emb: &mut Vec<f32>,
        t_oop: &mut Vec<f32>,
        t_ip: &mut Vec<f32>,
        tokens: &mut Vec<f32>,
        tok_cn: &mut Vec<f32>,
        tok_cv: &mut Vec<f32>,
        tok_q: &mut Vec<f32>,
        tok_k: &mut Vec<f32>,
        tok_v: &mut Vec<f32>,
        tok_o: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
        state2: &mut Vec<[f32; 16]>,
        _buf2_1: &mut Vec<[f32; 16]>,
        ffn_buf: &mut Vec<[f32; 16]>,
    ) {
        self.forward_dominance_block_with_legal_pair_into(
            dm, c_oop, c_ip, eq_o, eq_i, vol_o, vol_i, wo, wi, None,
            dom_oop, dom_ip, bin_mass, bin_mass_o, bin_mass_i, bin_emb, t_oop, t_ip,
            tokens, tok_cn, tok_cv, tok_q, tok_k, tok_v, tok_o,
            state, buf1, buf2, state2, _buf2_1, ffn_buf,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dominance_block_with_legal_pair_into(
        &self,
        dm: &EquityDominanceWeights,
        c_oop: &[f32],
        c_ip: &[f32],
        eq_o: &[f32],
        eq_i: &[f32],
        vol_o: Option<&[f32]>,
        vol_i: Option<&[f32]>,
        wo: &[f32],
        wi: &[f32],
        legal_pair: Option<(&[f32], &[f32], &[f32])>,
        dom_oop: &mut Vec<f32>,
        dom_ip: &mut Vec<f32>,
        bin_mass: &mut Vec<f32>,
        bin_mass_o: &mut Vec<f32>,
        bin_mass_i: &mut Vec<f32>,
        bin_emb: &mut Vec<f32>,
        t_oop: &mut Vec<f32>,
        t_ip: &mut Vec<f32>,
        tokens: &mut Vec<f32>,
        tok_cn: &mut Vec<f32>,
        tok_cv: &mut Vec<f32>,
        tok_q: &mut Vec<f32>,
        tok_k: &mut Vec<f32>,
        tok_v: &mut Vec<f32>,
        tok_o: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
        state2: &mut Vec<[f32; 16]>,
        buf2_1: &mut Vec<[f32; 16]>,
        ffn_buf: &mut Vec<[f32; 16]>,
    ) {
        self.forward_dominance_block_with_legal_pair_and_risk_into(
            dm, c_oop, c_ip, eq_o, eq_i, vol_o, vol_i, wo, wi, legal_pair, None, None,
            dom_oop, dom_ip, bin_mass, bin_mass_o, bin_mass_i, bin_emb, t_oop, t_ip,
            tokens, tok_cn, tok_cv, tok_q, tok_k, tok_v, tok_o,
            state, buf1, buf2, state2, buf2_1, ffn_buf,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dominance_block_with_legal_pair_and_risk_into(
        &self,
        dm: &EquityDominanceWeights,
        c_oop: &[f32],
        c_ip: &[f32],
        eq_o: &[f32],
        eq_i: &[f32],
        vol_o: Option<&[f32]>,
        vol_i: Option<&[f32]>,
        wo: &[f32],
        wi: &[f32],
        legal_pair: Option<(&[f32], &[f32], &[f32])>,
        dom_risk_o: Option<&[f32]>,
        dom_risk_i: Option<&[f32]>,
        dom_oop: &mut Vec<f32>,
        dom_ip: &mut Vec<f32>,
        bin_mass: &mut Vec<f32>,
        bin_mass_o: &mut Vec<f32>,
        bin_mass_i: &mut Vec<f32>,
        bin_emb: &mut Vec<f32>,
        t_oop: &mut Vec<f32>,
        t_ip: &mut Vec<f32>,
        tokens: &mut Vec<f32>,
        tok_cn: &mut Vec<f32>,
        tok_cv: &mut Vec<f32>,
        tok_q: &mut Vec<f32>,
        tok_k: &mut Vec<f32>,
        tok_v: &mut Vec<f32>,
        tok_o: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
        state2: &mut Vec<[f32; 16]>,
        _buf2_1: &mut Vec<[f32; 16]>,
        ffn_buf: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        let nb = self.num_bins;
        let nh = self.num_heads;
        let dh = ch / nh;
        let n_tok = 2 * nb;
        let scale = 1.0 / (dh as f32).sqrt();
        let is_polar = self.is_polar;
        let be = if is_polar { nb / 2 } else { nb };
        const B: usize = 16;

        tokens.resize(n_tok * ch, 0.0);
        state2.resize(ch + 2, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);

        // Helper: soft-pool one side onto `nb` bins (1D equity OR 2D be x 2 polarity) + bin_in_proj + bin_pos
        for (side, (c_side, eq_side, vol_side, w_side)) in [
            (c_oop, eq_o, vol_o, wo),
            (c_ip, eq_i, vol_i, wi),
        ]
        .iter()
        .enumerate()
        {
            bin_mass.clear();
            bin_mass.resize(nb, 0.0);
            bin_emb.clear();
            bin_emb.resize(nb * ch, 0.0);
            let max_b = (be - 2) as f32;
            if is_polar {
                let vs = vol_side.expect("vol required for PDRVN007");
                for i in 0..w_side.len() {
                    let w = w_side[i];
                    if w <= 0.0 {
                        continue;
                    }
                    let pos = eq_side[i].clamp(0.0, 1.0) * (be - 1) as f32;
                    let b0 = pos.floor().clamp(0.0, max_b) as usize;
                    let b1 = b0 + 1;
                    let fe = (pos - b0 as f32).clamp(0.0, 1.0);
                    let fv = vs[i].clamp(0.0, 1.0);
                    let w00 = w * (1.0 - fe) * (1.0 - fv);
                    let w10 = w * fe * (1.0 - fv);
                    let w01 = w * (1.0 - fe) * fv;
                    let w11 = w * fe * fv;
                    bin_mass[b0] += w00;
                    bin_mass[b1] += w10;
                    bin_mass[be + b0] += w01;
                    bin_mass[be + b1] += w11;
                    let src = &c_side[i * ch..(i + 1) * ch];
                    for &(bi, wb) in &[(b0, w00), (b1, w10), (be + b0, w01), (be + b1, w11)] {
                        if wb > 0.0 {
                            axpy_f32(&mut bin_emb[bi * ch..(bi + 1) * ch], src, wb);
                        }
                    }
                }
            } else {
                for i in 0..w_side.len() {
                    let w = w_side[i];
                    if w <= 0.0 {
                        continue;
                    }
                    let pos = eq_side[i].clamp(0.0, 1.0) * (nb - 1) as f32;
                    let b0 = pos.floor().clamp(0.0, max_b) as usize;
                    let b1 = b0 + 1;
                    let frac = (pos - b0 as f32).clamp(0.0, 1.0);
                    let w0 = w * (1.0 - frac);
                    let w1 = w * frac;
                    bin_mass[b0] += w0;
                    bin_mass[b1] += w1;
                    let src = &c_side[i * ch..(i + 1) * ch];
                    axpy_f32(&mut bin_emb[b0 * ch..(b0 + 1) * ch], src, w0);
                    axpy_f32(&mut bin_emb[b1 * ch..(b1 + 1) * ch], src, w1);
                }
            }
            if side == 0 {
                bin_mass_o.clear();
                bin_mass_o.extend_from_slice(bin_mass);
            } else {
                bin_mass_i.clear();
                bin_mass_i.extend_from_slice(bin_mass);
            }

            let tok_base = side * nb;
            let mut b_start = 0usize;
            while b_start < nb {
                let count = (nb - b_start).min(B);
                for d in 0..ch + 2 {
                    state2[d] = [0.0f32; B];
                }
                for lane in 0..count {
                    let bi = b_start + lane;
                    let m = bin_mass[bi];
                    let valid = if m > 1e-6 { 1.0 } else { 0.0 };
                    if m > 1e-6 {
                        let inv_m = 1.0 / m;
                        let src = &bin_emb[bi * ch..(bi + 1) * ch];
                        for d in 0..ch {
                            state2[d][lane] = src[d] * inv_m;
                        }
                    }
                    state2[ch][lane] = (m * nb as f32).ln_1p() / 3.0;
                    state2[ch + 1][lane] = valid;
                }
                linear_batch16(&dm.bin_in_proj, &state2[..ch + 2], buf1);
                let dr = if side == 0 { dom_risk_o } else { dom_risk_i };
                for lane in 0..count {
                    let ti = tok_base + b_start + lane;
                    let dst = &mut tokens[ti * ch..(ti + 1) * ch];
                    let pos_row = &dm.bin_pos[ti * ch..(ti + 1) * ch];
                    if let Some(dr_s) = dr {
                        for d in 0..ch {
                            dst[d] = buf1[d][lane] + dr_s[d] + pos_row[d];
                        }
                    } else {
                        for d in 0..ch {
                            dst[d] = buf1[d][lane] + pos_row[d];
                        }
                    }
                }
                b_start += count;
            }
        }

        // 1. Pre-LN + Grouped 1D Conv (kernel=5, padding=2, groups=nh) separately per lane
        tok_cn.resize(n_tok * ch, 0.0);
        tok_cv.clear();
        tok_cv.resize(n_tok * ch, 0.0);
        state.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);
        let mut start = 0usize;
        while start < n_tok {
            let count = (n_tok - start).min(B);
            for d in 0..ch {
                for b in 0..count {
                    state[d][b] = tokens[(start + b) * ch + d];
                }
                for b in count..B {
                    state[d][b] = 0.0;
                }
            }
            layer_norm_batch16(&dm.conv_norm, state, buf1);
            for b in 0..count {
                let dst = &mut tok_cn[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf1[d][b];
                }
            }
            start += count;
        }
        let n_lanes = if is_polar { 4usize } else { 2usize };
        for lane_id in 0..n_lanes {
            let base = lane_id * be;
            for bi in 0..be {
                let out_slot = &mut tok_cv[(base + bi) * ch..(base + bi + 1) * ch];
                for h in 0..nh {
                    let h_off = h * dh;
                    for oc_rel in 0..dh {
                        let oc = h_off + oc_rel;
                        let mut acc = dm.conv_bias[oc];
                        let w_oc = &dm.conv_weight[oc * dh * 5..(oc + 1) * dh * 5];
                        for k in 0..5usize {
                            let src_i = bi as isize + k as isize - 2;
                            if src_i >= 0 && (src_i as usize) < be {
                                let in_slot = &tok_cn[(base + src_i as usize) * ch + h_off..];
                                for ic in 0..dh {
                                    acc += w_oc[ic * 5 + k] * in_slot[ic];
                                }
                            }
                        }
                        out_slot[oc] = acc * fast_rcp_f32(1.0 + fast_exp_neg(acc));
                    }
                }
            }
        }
        start = 0;
        while start < n_tok {
            let count = (n_tok - start).min(B);
            for d in 0..ch {
                for b in 0..count {
                    state[d][b] = tok_cv[(start + b) * ch + d];
                }
                for b in count..B {
                    state[d][b] = 0.0;
                }
            }
            linear_batch16(&dm.conv_out, state, buf1);
            for b in 0..count {
                let dst = &mut tokens[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] += buf1[d][b];
                }
            }
            start += count;
        }

        // 2. Full 2B x 2B Relative-Dominance Transformer (1D or 2D Polar)
        tok_q.resize(n_tok * ch, 0.0);
        tok_k.resize(n_tok * ch, 0.0);
        tok_v.resize(n_tok * ch, 0.0);
        tok_o.clear();
        tok_o.resize(n_tok * ch, 0.0);
        start = 0;
        while start < n_tok {
            let count = (n_tok - start).min(B);
            for d in 0..ch {
                for b in 0..count {
                    state[d][b] = tokens[(start + b) * ch + d];
                }
                for b in count..B {
                    state[d][b] = 0.0;
                }
            }
            layer_norm_batch16(&dm.attn_norm, state, buf1);
            linear_batch16(&dm.q_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut tok_q[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            linear_batch16(&dm.k_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut tok_k[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            linear_batch16(&dm.v_proj, buf1, buf2);
            for b in 0..count {
                let dst = &mut tok_v[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] = buf2[d][b];
                }
            }
            start += count;
        }

        let rel_stride = 2 * be - 1;
        let n_pairs = n_lanes * n_lanes;
        debug_assert!(n_tok <= 128);
        let mut q_h = [0.0f32; 128 * 32];
        let mut k_h = [0.0f32; 128 * 32];
        let mut v_h = [0.0f32; 128 * 32];
        let mut o_h = [0.0f32; 128 * 32];
        debug_assert!(dh <= 32);
        for h in 0..nh {
            let h_off = h * dh;
            let rb_h = &dm.rel_bias[h * n_pairs * rel_stride..(h + 1) * n_pairs * rel_stride];
            for t in 0..n_tok {
                let src_base = t * ch + h_off;
                let dst_base = t * dh;
                q_h[dst_base..dst_base + dh].copy_from_slice(&tok_q[src_base..src_base + dh]);
                k_h[dst_base..dst_base + dh].copy_from_slice(&tok_k[src_base..src_base + dh]);
                v_h[dst_base..dst_base + dh].copy_from_slice(&tok_v[src_base..src_base + dh]);
            }
            fast_rel_attn_head(
                &q_h[..n_tok * dh],
                &k_h[..n_tok * dh],
                &v_h[..n_tok * dh],
                &mut o_h[..n_tok * dh],
                rb_h,
                n_tok,
                dh,
                be,
                n_lanes,
                rel_stride,
                scale,
            );
            for t in 0..n_tok {
                let dst_base = t * ch + h_off;
                let src_base = t * dh;
                tok_o[dst_base..dst_base + dh].copy_from_slice(&o_h[src_base..src_base + dh]);
            }
        }

        // 3. o_proj + residual + Pre-LN SiLU FFN + residual
        ffn_buf.resize(ch * 2, [0.0f32; B]);
        start = 0;
        while start < n_tok {
            let count = (n_tok - start).min(B);
            for d in 0..ch {
                for b in 0..count {
                    state[d][b] = tok_o[(start + b) * ch + d];
                }
                for b in count..B {
                    state[d][b] = 0.0;
                }
            }
            linear_batch16(&dm.o_proj, state, buf1);
            for d in 0..ch {
                for b in 0..count {
                    let v = tokens[(start + b) * ch + d] + buf1[d][b];
                    tokens[(start + b) * ch + d] = v;
                    state[d][b] = v;
                }
                for b in count..B {
                    state[d][b] = 0.0;
                }
            }
            layer_norm_batch16(&dm.ffn_norm, state, buf1);
            linear_batch16(&dm.ffn_fc1, buf1, ffn_buf);
            silu_batch16(ffn_buf);
            linear_batch16(&dm.ffn_fc2, ffn_buf, buf2);
            for b in 0..count {
                let dst = &mut tokens[(start + b) * ch..(start + b + 1) * ch];
                for d in 0..ch {
                    dst[d] += buf2[d][b];
                }
            }
            start += count;
        }

        // 4. Exact Algebraic Pre-Projected `Linear(LayerNorm([own, opp]))` Readout (~20x faster!):
        //    W * LN(x) + b = inv_std(x) * (W_tilde * x - mu(x) * w_gamma) + b_tilde
        //    Since x is a linear/bilinear interpolation of only `nb` bin tokens (32 instead of ~2,000
        //    combos), pre-projecting the `nb` tokens once and computing exact cell Gram matrices for
        //    mu(x) & ||x||^2 eliminates 100% of per-combo `144->48` GEMMs & LayerNorms (<1e-6 exact!).
        let curve_o = &tokens[..nb * ch];
        let curve_i = &tokens[nb * ch..];
        let read_dim = if is_polar { ch * 3 } else { ch * 2 };
        let inv_read_dim = 1.0 / read_dim as f32;
        let max_b = (be - 2) as f32;
        let fr = &dm.fused_readout;

        // Pre-project all `nb` own tokens and `be` (or `nb`) opponent tokens ONCE via linear_batch16 (zero heap alloc):
        debug_assert!(nb * ch <= 64 * 128);
        let mut p_own_o_buf = [0.0f32; 64 * 128];
        let mut p_own_i_buf = [0.0f32; 64 * 128];
        let mut p_opp_i_buf = [0.0f32; 64 * 128];
        let mut p_opp_o_buf = [0.0f32; 64 * 128];
        let p_own_o = &mut p_own_o_buf[..nb * ch];
        let p_own_i = &mut p_own_i_buf[..nb * ch];
        let p_opp_i = &mut p_opp_i_buf[..be * ch];
        let p_opp_o = &mut p_opp_o_buf[..be * ch];
        let project_tokens_b16 = |lin: &LinearWeights,
                                  src: &[f32],
                                  dst: &mut [f32],
                                  n_vecs: usize,
                                  add: bool,
                                  st: &mut Vec<[f32; 16]>,
                                  b1: &mut Vec<[f32; 16]>| {
            let mut s0 = 0usize;
            while s0 < n_vecs {
                let cnt = (n_vecs - s0).min(B);
                for d in 0..ch {
                    for lane in 0..cnt {
                        st[d][lane] = src[(s0 + lane) * ch + d];
                    }
                    for lane in cnt..B {
                        st[d][lane] = 0.0;
                    }
                }
                linear_batch16(lin, st, b1);
                if add {
                    for lane in 0..cnt {
                        let row = &mut dst[(s0 + lane) * ch..(s0 + lane + 1) * ch];
                        for d in 0..ch {
                            row[d] += b1[d][lane];
                        }
                    }
                } else {
                    for lane in 0..cnt {
                        let row = &mut dst[(s0 + lane) * ch..(s0 + lane + 1) * ch];
                        for d in 0..ch {
                            row[d] = b1[d][lane];
                        }
                    }
                }
                s0 += cnt;
            }
        };
        project_tokens_b16(&fr.w0_tilde, curve_o, p_own_o, nb, false, state, buf1);
        project_tokens_b16(&fr.w0_tilde, curve_i, p_own_i, nb, false, state, buf1);
        if is_polar {
            let w2 = fr.w2_tilde.as_ref().expect("w2_tilde required for polar");
            project_tokens_b16(&fr.w1_tilde, &curve_i[..be * ch], p_opp_i, be, false, state, buf1);
            project_tokens_b16(w2, &curve_i[be * ch..2 * be * ch], p_opp_i, be, true, state, buf1);
            project_tokens_b16(&fr.w1_tilde, &curve_o[..be * ch], p_opp_o, be, false, state, buf1);
            project_tokens_b16(w2, &curve_o[be * ch..2 * be * ch], p_opp_o, be, true, state, buf1);
        } else {
            project_tokens_b16(&fr.w1_tilde, curve_i, p_opp_i, nb, false, state, buf1);
            project_tokens_b16(&fr.w1_tilde, curve_o, p_opp_o, nb, false, state, buf1);
        }

        // Precompute exact token sums & per-cell Gram products for exact LayerNorm mu(x) & inv_std(x):
        let mut sum_o = [0.0f32; 64];
        let mut sum_i = [0.0f32; 64];
        for b in 0..nb {
            let so = &curve_o[b * ch..(b + 1) * ch];
            let si = &curve_i[b * ch..(b + 1) * ch];
            let mut ao = 0.0f32;
            let mut ai = 0.0f32;
            for d in 0..ch {
                ao += so[d];
                ai += si[d];
            }
            sum_o[b] = ao;
            sum_i[b] = ai;
        }
        let dot_slice = |a: &[f32], b: &[f32]| -> f32 {
            let mut acc = 0.0f32;
            for d in 0..a.len() {
                acc += a[d] * b[d];
            }
            acc
        };
        let n_cells = be - 1;
        for (eq_side, vol_side, own_curve, opp_curve, own_s, opp_s, p_own, p_opp, out_dom) in [
            (eq_o, vol_o, curve_o, curve_i, &sum_o[..nb], &sum_i[..nb], &p_own_o[..], &p_opp_i[..], dom_oop),
            (eq_i, vol_i, curve_i, curve_o, &sum_i[..nb], &sum_o[..nb], &p_own_i[..], &p_opp_o[..], dom_ip),
        ] {
            let n = eq_side.len();
            out_dom.resize(n * ch, 0.0);
            if is_polar {
                let vs = vol_side.expect("vol required for PDRVN007");
                let mut g_own = [[0.0f32; 10]; 32];
                let mut g_opp = [[0.0f32; 3]; 32];
                for c in 0..n_cells {
                    let v0 = &own_curve[c * ch..(c + 1) * ch];
                    let v1 = &own_curve[(c + 1) * ch..(c + 2) * ch];
                    let v2 = &own_curve[(be + c) * ch..(be + c + 1) * ch];
                    let v3 = &own_curve[(be + c + 1) * ch..(be + c + 2) * ch];
                    g_own[c] = [
                        dot_slice(v0, v0),
                        dot_slice(v1, v1),
                        dot_slice(v2, v2),
                        dot_slice(v3, v3),
                        dot_slice(v0, v1),
                        dot_slice(v0, v2),
                        dot_slice(v0, v3),
                        dot_slice(v1, v2),
                        dot_slice(v1, v3),
                        dot_slice(v2, v3),
                    ];
                    let u0 = &opp_curve[c * ch..(c + 1) * ch];
                    let u1 = &opp_curve[(c + 1) * ch..(c + 2) * ch];
                    let u2 = &opp_curve[(be + c) * ch..(be + c + 1) * ch];
                    let u3 = &opp_curve[(be + c + 1) * ch..(be + c + 2) * ch];
                    g_opp[c] = [
                        dot_slice(u0, u0) + dot_slice(u2, u2),
                        dot_slice(u0, u1) + dot_slice(u2, u3),
                        dot_slice(u1, u1) + dot_slice(u3, u3),
                    ];
                }
                for k in 0..n {
                    let pos = eq_side[k].clamp(0.0, 1.0) * (be - 1) as f32;
                    let b0 = pos.floor().clamp(0.0, max_b) as usize;
                    let b1 = b0 + 1;
                    let fe = (pos - b0 as f32).clamp(0.0, 1.0);
                    let m0 = 1.0 - fe;
                    let fv = vs[k].clamp(0.0, 1.0);
                    let mv = 1.0 - fv;
                    let w00 = m0 * mv;
                    let w10 = fe * mv;
                    let w01 = m0 * fv;
                    let w11 = fe * fv;

                    let sum_x = w00 * own_s[b0]
                        + w10 * own_s[b1]
                        + w01 * own_s[be + b0]
                        + w11 * own_s[be + b1]
                        + m0 * (opp_s[b0] + opp_s[be + b0])
                        + fe * (opp_s[b1] + opp_s[be + b1]);
                    let go = &g_own[b0];
                    let own_sq = w00 * w00 * go[0]
                        + w10 * w10 * go[1]
                        + w01 * w01 * go[2]
                        + w11 * w11 * go[3]
                        + 2.0
                            * (w00 * (w10 * go[4] + w01 * go[5] + w11 * go[6])
                                + w10 * (w01 * go[7] + w11 * go[8])
                                + w01 * w11 * go[9]);
                    let gp = &g_opp[b0];
                    let opp_sq = m0 * m0 * gp[0] + 2.0 * m0 * fe * gp[1] + fe * fe * gp[2];
                    let mu = sum_x * inv_read_dim;
                    let var = ((own_sq + opp_sq) * inv_read_dim - mu * mu).max(0.0);
                    let inv_std = 1.0 / (var + 1e-5).sqrt();

                    fuse_polar_readout_row(
                        &mut out_dom[k * ch..(k + 1) * ch],
                        &p_own[b0 * ch..(b0 + 1) * ch],
                        &p_own[b1 * ch..(b1 + 1) * ch],
                        &p_own[(be + b0) * ch..(be + b0 + 1) * ch],
                        &p_own[(be + b1) * ch..(be + b1 + 1) * ch],
                        &p_opp[b0 * ch..(b0 + 1) * ch],
                        &p_opp[b1 * ch..(b1 + 1) * ch],
                        &fr.w_gamma,
                        &fr.b_tilde,
                        inv_std * w00,
                        inv_std * w10,
                        inv_std * w01,
                        inv_std * w11,
                        inv_std * m0,
                        inv_std * fe,
                        -mu * inv_std,
                    );
                }
            } else {
                let mut g_own = [[0.0f32; 3]; 64];
                let mut g_opp = [[0.0f32; 3]; 64];
                for c in 0..n_cells {
                    let v0 = &own_curve[c * ch..(c + 1) * ch];
                    let v1 = &own_curve[(c + 1) * ch..(c + 2) * ch];
                    g_own[c] = [dot_slice(v0, v0), dot_slice(v0, v1), dot_slice(v1, v1)];
                    let u0 = &opp_curve[c * ch..(c + 1) * ch];
                    let u1 = &opp_curve[(c + 1) * ch..(c + 2) * ch];
                    g_opp[c] = [dot_slice(u0, u0), dot_slice(u0, u1), dot_slice(u1, u1)];
                }
                for k in 0..n {
                    let pos = eq_side[k].clamp(0.0, 1.0) * (nb - 1) as f32;
                    let b0 = pos.floor().clamp(0.0, max_b) as usize;
                    let b1 = b0 + 1;
                    let frac = (pos - b0 as f32).clamp(0.0, 1.0);
                    let w0 = 1.0 - frac;
                    let sum_x = w0 * (own_s[b0] + opp_s[b0]) + frac * (own_s[b1] + opp_s[b1]);
                    let go = &g_own[b0];
                    let gp = &g_opp[b0];
                    let sq = w0 * w0 * (go[0] + gp[0])
                        + 2.0 * w0 * frac * (go[1] + gp[1])
                        + frac * frac * (go[2] + gp[2]);
                    let mu = sum_x * inv_read_dim;
                    let var = (sq * inv_read_dim - mu * mu).max(0.0);
                    let inv_std = 1.0 / (var + 1e-5).sqrt();
                    let sw0 = inv_std * w0;
                    let sw1 = inv_std * frac;
                    let smu = -mu * inv_std;
                    let dst = &mut out_dom[k * ch..(k + 1) * ch];
                    let po0 = &p_own[b0 * ch..(b0 + 1) * ch];
                    let po1 = &p_own[b1 * ch..(b1 + 1) * ch];
                    let qo0 = &p_opp[b0 * ch..(b0 + 1) * ch];
                    let qo1 = &p_opp[b1 * ch..(b1 + 1) * ch];
                    for d in 0..ch {
                        dst[d] = fr.b_tilde[d]
                            + smu * fr.w_gamma[d]
                            + sw0 * (po0[d] + qo0[d])
                            + sw1 * (po1[d] + qo1[d]);
                    }
                }
            }
        }

        // 5. Optional Exact Anti-Symmetric Strategic Transfer Matrix T[i, j] (PDRVN006 / PDRVN007):
        // sum_c w_o[c] * t_o[c] + sum_c' w_i[c'] * t_i[c'] == 0 identically!
        if let (Some(tu), Some(tv)) = (&dm.transfer_u, &dm.transfer_v) {
            let r_dim = tu.out_dim;
            debug_assert!(nb <= 64 && r_dim <= 64);
            let mut uo_buf = [0.0f32; 64 * 64];
            let mut vi_buf = [0.0f32; 64 * 64];
            let uo = &mut uo_buf[..nb * r_dim];
            let vi = &mut vi_buf[..nb * r_dim];
            for bi in 0..nb {
                linear_forward(tu, &curve_o[bi * ch..(bi + 1) * ch], &mut uo[bi * r_dim..(bi + 1) * r_dim]);
                linear_forward(tv, &curve_i[bi * ch..(bi + 1) * ch], &mut vi[bi * r_dim..(bi + 1) * r_dim]);
            }
            if self.is_smooth_spr {
                let m_cnt = self.spr_basis_raw.len();
                let r_m = r_dim / m_cnt;
                let scale_m = 1.0 / (r_m as f32).sqrt();
                let (jn, jn_row, jn_col) = legal_pair.expect("legal_pair required for PDRVN011");
                let vo = vol_o.expect("vol_o required for PDRVN011");
                let vi_s = vol_i.expect("vol_i required for PDRVN011");
                let mut t_bin_o_m = [0.0f32; 64];
                let mut t_bin_i_m = [0.0f32; 64];
                for m in 0..m_cnt {
                    t_bin_o_m[..nb].fill(0.0);
                    t_bin_i_m[..nb].fill(0.0);
                    let r0 = m * r_m;
                    for i in 0..nb {
                        let ui = &uo[i * r_dim + r0..i * r_dim + r0 + r_m];
                        let mut acc_o = 0.0f32;
                        for j in 0..nb {
                            let vj = &vi[j * r_dim + r0..j * r_dim + r0 + r_m];
                            let mut dot = 0.0f32;
                            for r in 0..r_m {
                                dot += ui[r] * vj[r];
                            }
                            let jt = jn[i * nb + j] * (dot * scale_m);
                            acc_o += jt;
                            t_bin_i_m[j] -= jt;
                        }
                        t_bin_o_m[i] = if jn_row[i] > 0.0 { acc_o / jn_row[i] } else { 0.0 };
                    }
                    for j in 0..nb {
                        t_bin_i_m[j] = if jn_col[j] > 0.0 { t_bin_i_m[j] / jn_col[j] } else { 0.0 };
                    }
                    for (k, &eqv) in eq_o.iter().enumerate() {
                        let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
                        let b0 = pos.floor().clamp(0.0, max_b) as usize;
                        let fe = (pos - b0 as f32).clamp(0.0, 1.0);
                        let fv = vo[k].clamp(0.0, 1.0);
                        let ts = t_bin_o_m[b0] * (1.0 - fe) + t_bin_o_m[b0 + 1] * fe;
                        let td = t_bin_o_m[be + b0] * (1.0 - fe) + t_bin_o_m[be + b0 + 1] * fe;
                        t_oop[k * m_cnt + m] += ts * (1.0 - fv) + td * fv;
                    }
                    for (k, &eqv) in eq_i.iter().enumerate() {
                        let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
                        let b0 = pos.floor().clamp(0.0, max_b) as usize;
                        let fe = (pos - b0 as f32).clamp(0.0, 1.0);
                        let fv = vi_s[k].clamp(0.0, 1.0);
                        let ts = t_bin_i_m[b0] * (1.0 - fe) + t_bin_i_m[b0 + 1] * fe;
                        let td = t_bin_i_m[be + b0] * (1.0 - fe) + t_bin_i_m[be + b0 + 1] * fe;
                        t_ip[k * m_cnt + m] += ts * (1.0 - fv) + td * fv;
                    }
                }
                return;
            }
            let scale_t = 1.0 / (r_dim as f32).sqrt();
            let mut t_bin_o_buf = [0.0f32; 64];
            let mut t_bin_i_buf = [0.0f32; 64];
            let t_bin_o = &mut t_bin_o_buf[..nb];
            let t_bin_i = &mut t_bin_i_buf[..nb];
            if let Some((jn, jn_row, jn_col)) = legal_pair {
                let exact_masked = self
                    .diff_game
                    .as_ref()
                    .is_some_and(|g| g.exact_xr_posterior);
                for i in 0..nb {
                    let ui = &uo[i * r_dim..(i + 1) * r_dim];
                    let mut acc_o = 0.0f32;
                    for j in 0..nb {
                        let vj = &vi[j * r_dim..(j + 1) * r_dim];
                        let mut dot = 0.0f32;
                        for r in 0..r_dim {
                            dot += ui[r] * vj[r];
                        }
                        let jt = jn[i * nb + j] * (dot * scale_t);
                        acc_o += jt;
                        t_bin_i[j] -= jt;
                    }
                    t_bin_o[i] = if exact_masked {
                        if jn_row[i] > 0.0 {
                            acc_o / jn_row[i]
                        } else {
                            0.0
                        }
                    } else {
                        acc_o / jn_row[i].max(1e-7)
                    };
                }
                for j in 0..nb {
                    if exact_masked {
                        t_bin_i[j] = if jn_col[j] > 0.0 {
                            t_bin_i[j] / jn_col[j]
                        } else {
                            0.0
                        };
                    } else {
                        t_bin_i[j] /= jn_col[j].max(1e-7);
                    }
                }
            } else {
                for i in 0..nb {
                    let ui = &uo[i * r_dim..(i + 1) * r_dim];
                    let mo_i = bin_mass_o[i];
                    let mut acc_o = 0.0f32;
                    for j in 0..nb {
                        let vj = &vi[j * r_dim..(j + 1) * r_dim];
                        let mut dot = 0.0f32;
                        for r in 0..r_dim {
                            dot += ui[r] * vj[r];
                        }
                        let tij = dot * scale_t;
                        acc_o += tij * bin_mass_i[j];
                        t_bin_i[j] -= tij * mo_i;
                    }
                    t_bin_o[i] = acc_o;
                }
            }
            if is_polar {
                let vo = vol_o.expect("vol_o required for PDRVN007");
                let vi_s = vol_i.expect("vol_i required for PDRVN007");
                for (k, &eqv) in eq_o.iter().enumerate() {
                    let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
                    let b0 = pos.floor().clamp(0.0, max_b) as usize;
                    let fe = (pos - b0 as f32).clamp(0.0, 1.0);
                    let fv = vo[k].clamp(0.0, 1.0);
                    let ts = t_bin_o[b0] * (1.0 - fe) + t_bin_o[b0 + 1] * fe;
                    let td = t_bin_o[be + b0] * (1.0 - fe) + t_bin_o[be + b0 + 1] * fe;
                    t_oop[k] += ts * (1.0 - fv) + td * fv;
                }
                for (k, &eqv) in eq_i.iter().enumerate() {
                    let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
                    let b0 = pos.floor().clamp(0.0, max_b) as usize;
                    let fe = (pos - b0 as f32).clamp(0.0, 1.0);
                    let fv = vi_s[k].clamp(0.0, 1.0);
                    let ts = t_bin_i[b0] * (1.0 - fe) + t_bin_i[b0 + 1] * fe;
                    let td = t_bin_i[be + b0] * (1.0 - fe) + t_bin_i[be + b0 + 1] * fe;
                    t_ip[k] += ts * (1.0 - fv) + td * fv;
                }
            } else {
                for (k, &eqv) in eq_o.iter().enumerate() {
                    let pos = eqv.clamp(0.0, 1.0) * (nb - 1) as f32;
                    let b0 = pos.floor().clamp(0.0, max_b) as usize;
                    let frac = (pos - b0 as f32).clamp(0.0, 1.0);
                    t_oop[k] += t_bin_o[b0] * (1.0 - frac) + t_bin_o[b0 + 1] * frac;
                }
                for (k, &eqv) in eq_i.iter().enumerate() {
                    let pos = eqv.clamp(0.0, 1.0) * (nb - 1) as f32;
                    let b0 = pos.floor().clamp(0.0, max_b) as usize;
                    let frac = (pos - b0 as f32).clamp(0.0, 1.0);
                    t_ip[k] += t_bin_i[b0] * (1.0 - frac) + t_bin_i[b0 + 1] * frac;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_diff_game_into(
        &self,
        gh: &DiffGameHeadWeights,
        tokens: &[f32],
        mass_o: &[f32],
        mass_i: &[f32],
        eq_o: &[f32],
        eq_i: &[f32],
        vol_o: &[f32],
        vol_i: &[f32],
        spr_val: f32,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) {
        let ch = self.combo_h;
        let nb = self.num_bins;
        let be = nb / 2;
        let r_dim = gh.skew_rank;
        let curve_o = &tokens[..nb * ch];
        let curve_i = &tokens[nb * ch..];
        let s = spr_val.clamp(0.0, 8.0);
        if s <= 0.0 {
            return;
        }
        let softplus = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());

        // 1. Pairwise showdown win matrix W[k, l] = sigmoid(6*(e_k - e_l) + uo[k].vi[l]/sqrt(R))
        let mut uo = vec![0.0f32; nb * r_dim];
        let mut vi = vec![0.0f32; nb * r_dim];
        let mut lo = vec![[0.0f32; 7]; nb];
        let mut li = vec![[0.0f32; 7]; nb];
        for b in 0..nb {
            linear_forward(&gh.skew_u, &curve_o[b * ch..(b + 1) * ch], &mut uo[b * r_dim..(b + 1) * r_dim]);
            linear_forward(&gh.skew_v, &curve_i[b * ch..(b + 1) * ch], &mut vi[b * r_dim..(b + 1) * r_dim]);
            linear_forward(&gh.oop_strat, &curve_o[b * ch..(b + 1) * ch], &mut lo[b]);
            linear_forward(&gh.ip_strat, &curve_i[b * ch..(b + 1) * ch], &mut li[b]);
        }
        let mut eq_centers = vec![0.0f32; nb];
        let inv_bem1 = 1.0 / (be - 1) as f32;
        for b in 0..nb {
            eq_centers[b] = (b % be) as f32 * inv_bem1;
        }
        let scale_r = 1.0 / (r_dim as f32).sqrt();
        let mut w_mat = vec![0.0f32; nb * nb];
        for k in 0..nb {
            let uk = &uo[k * r_dim..(k + 1) * r_dim];
            let ek = eq_centers[k];
            for l in 0..nb {
                let vl = &vi[l * r_dim..(l + 1) * r_dim];
                let mut dot = 0.0f32;
                for r in 0..r_dim {
                    dot += uk[r] * vl[r];
                }
                w_mat[k * nb + l] = sigmoid(6.0 * (ek - eq_centers[l]) + dot * scale_r);
            }
        }

        // 2. Legal stack-capped bet probabilities (deduplicating capped all-in branches at low SPR)
        let bet_fracs = [0.33f32, 0.75, 1.50];
        let mut b_sizes = [0.0f32; 3];
        for a in 0..3 {
            b_sizes[a] = bet_fracs[a].min(s);
        }
        let deltas = [
            b_sizes[0],
            (b_sizes[1] - b_sizes[0]).max(0.0),
            (b_sizes[2] - b_sizes[1]).max(0.0),
        ];
        let mut m_legal = [0.0f32; 3];
        for a in 0..3 {
            m_legal[a] = deltas[a] / (deltas[a] + 0.02);
        }
        let mut pi_o_chk = vec![0.0f32; nb];
        let mut pi_i_chk = vec![0.0f32; nb];
        let mut pi_o_bets = vec![[0.0f32; 3]; nb];
        let mut pi_i_bets = vec![[0.0f32; 3]; nb];
        for b in 0..nb {
            let mo_max = lo[b][0].max(lo[b][1]).max(lo[b][2]).max(lo[b][3]);
            let eo = [
                (lo[b][0] - mo_max).exp(),
                (lo[b][1] - mo_max).exp(),
                (lo[b][2] - mo_max).exp(),
                (lo[b][3] - mo_max).exp(),
            ];
            let inv_eo = 1.0 / (eo[0] + eo[1] + eo[2] + eo[3]).max(1e-12);
            let mut sum_o = 0.0f32;
            for a in 0..3 {
                let p = eo[a + 1] * inv_eo * m_legal[a];
                pi_o_bets[b][a] = p;
                sum_o += p;
            }
            pi_o_chk[b] = (1.0 - sum_o).clamp(0.0, 1.0);

            let mi_max = li[b][0].max(li[b][1]).max(li[b][2]).max(li[b][3]);
            let ei = [
                (li[b][0] - mi_max).exp(),
                (li[b][1] - mi_max).exp(),
                (li[b][2] - mi_max).exp(),
                (li[b][3] - mi_max).exp(),
            ];
            let inv_ei = 1.0 / (ei[0] + ei[1] + ei[2] + ei[3]).max(1e-12);
            let mut sum_i = 0.0f32;
            for a in 0..3 {
                let p = ei[a + 1] * inv_ei * m_legal[a];
                pi_i_bets[b][a] = p;
                sum_i += p;
            }
            pi_i_chk[b] = (1.0 - sum_i).clamp(0.0, 1.0);
        }

        // 3. Exact extensive-form payoff G[k, l] with exact pot-odds best-response calling
        let beta_call = (softplus(gh.call_temp) + 0.1) * 4.0;
        let g_scale = softplus(gh.game_scale);
        let mut g_mat = vec![0.0f32; nb * nb];
        for k in 0..nb {
            let pok = pi_o_chk[k];
            for l in 0..nb {
                g_mat[k * nb + l] = pok * pi_i_chk[l] * w_mat[k * nb + l];
            }
        }
        let mut ro_a = vec![0.0f32; nb];
        let mut ri_a = vec![0.0f32; nb];
        let mut ci_call = vec![0.0f32; nb];
        let mut co_call = vec![0.0f32; nb];
        for a in 0..3 {
            let ba = b_sizes[a];
            let mult = 1.0 + 2.0 * ba;
            let mut ro_tot = 0.0f32;
            let mut ri_tot = 0.0f32;
            for b in 0..nb {
                ro_a[b] = mass_o[b] * pi_o_bets[b][a];
                ri_a[b] = mass_i[b] * pi_i_bets[b][a];
                ro_tot += ro_a[b];
                ri_tot += ri_a[b];
            }
            let inv_ro = 1.0 / ro_tot.max(1e-6);
            let inv_ri = 1.0 / ri_tot.max(1e-6);
            for l in 0..nb {
                let mut acc = 0.0f32;
                for k in 0..nb {
                    acc += ro_a[k] * (1.0 - w_mat[k * nb + l]);
                }
                let ev_call_i = mult * (acc * inv_ro) - ba;
                ci_call[l] = sigmoid(beta_call * ev_call_i + li[l][4 + a]);
            }
            for k in 0..nb {
                let mut acc = 0.0f32;
                for l in 0..nb {
                    acc += w_mat[k * nb + l] * ri_a[l];
                }
                let ev_call_o = mult * (acc * inv_ri) - ba;
                co_call[k] = sigmoid(beta_call * ev_call_o + lo[k][4 + a]);
            }
            for k in 0..nb {
                let p_ob = pi_o_bets[k][a];
                let p_oc = pi_o_chk[k];
                let c_ok = co_call[k];
                for l in 0..nb {
                    let wkl = w_mat[k * nb + l];
                    let call_ev = mult * wkl - ba;
                    let pay_ob = (1.0 - ci_call[l]) + ci_call[l] * call_ev;
                    let pay_is = c_ok * call_ev;
                    g_mat[k * nb + l] += p_ob * pay_ob + (p_oc * pi_i_bets[l][a]) * pay_is;
                }
            }
        }

        // 4. Exact zero-sum surplus S[k, l] = g_scale * (G[k, l] - W[k, l]) -> 2D bilinear readout
        let mut g_bin_o = [0.0f32; 64];
        let mut g_bin_i = [0.0f32; 64];
        for k in 0..nb {
            let mok = mass_o[k];
            let mut acc_o = 0.0f32;
            for l in 0..nb {
                let skl = g_scale * (g_mat[k * nb + l] - w_mat[k * nb + l]);
                acc_o += skl * mass_i[l];
                g_bin_i[l] -= skl * mok;
            }
            g_bin_o[k] = acc_o;
        }
        let max_b = (be - 2) as f32;
        for (k, &eqv) in eq_o.iter().enumerate() {
            let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let fv = vol_o[k].clamp(0.0, 1.0);
            let gs = g_bin_o[b0] * (1.0 - fe) + g_bin_o[b0 + 1] * fe;
            let gd = g_bin_o[be + b0] * (1.0 - fe) + g_bin_o[be + b0 + 1] * fe;
            out_oop[k] += gs * (1.0 - fv) + gd * fv;
        }
        for (k, &eqv) in eq_i.iter().enumerate() {
            let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let fv = vol_i[k].clamp(0.0, 1.0);
            let gs = g_bin_i[b0] * (1.0 - fe) + g_bin_i[b0 + 1] * fe;
            let gd = g_bin_i[be + b0] * (1.0 - fe) + g_bin_i[be + b0 + 1] * fe;
            out_ip[k] += gs * (1.0 - fv) + gd * fv;
        }
    }

    /// `PDRVN009` Exact Legal-Pair + Single-Raise Extensive-Form Game Head (`Check/Bet -> Fold/Call/Raise -> Fold/Call`).
    #[allow(clippy::too_many_arguments)]
    fn forward_legal_raise_game_into(
        &self,
        gh: &DiffGameHeadWeights,
        tokens: &[f32],
        jn: &[f32],
        jn_row: &[f32],
        jn_col: &[f32],
        eq_o: &[f32],
        eq_i: &[f32],
        vol_o: &[f32],
        vol_i: &[f32],
        spr_val: f32,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) {
        let ch = self.combo_h;
        let nb = self.num_bins;
        let be = nb / 2;
        let r_dim = gh.skew_rank;
        let curve_o = &tokens[..nb * ch];
        let curve_i = &tokens[nb * ch..];
        let s = spr_val.clamp(0.0, 8.0);
        if s <= 0.0 {
            return;
        }
        let softplus = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());

        debug_assert!(nb <= 64 && r_dim <= 64);
        let mut uo_buf = [0.0f32; 64 * 64];
        let mut vi_buf = [0.0f32; 64 * 64];
        let uo = &mut uo_buf[..nb * r_dim];
        let vi = &mut vi_buf[..nb * r_dim];
        let mut lo = [[0.0f32; 13]; 64];
        let mut li = [[0.0f32; 13]; 64];
        for b in 0..nb {
            linear_forward(&gh.skew_u, &curve_o[b * ch..(b + 1) * ch], &mut uo[b * r_dim..(b + 1) * r_dim]);
            linear_forward(&gh.skew_v, &curve_i[b * ch..(b + 1) * ch], &mut vi[b * r_dim..(b + 1) * r_dim]);
            linear_forward(&gh.oop_strat, &curve_o[b * ch..(b + 1) * ch], &mut lo[b]);
            linear_forward(&gh.ip_strat, &curve_i[b * ch..(b + 1) * ch], &mut li[b]);
        }
        let mut eq_centers = [0.0f32; 64];
        let inv_bem1 = 1.0 / (be - 1) as f32;
        for b in 0..nb {
            eq_centers[b] = (b % be) as f32 * inv_bem1;
        }
        let scale_r = 1.0 / (r_dim as f32).sqrt();
        let mut w_mat_buf = [0.0f32; 64 * 64];
        let w_mat = &mut w_mat_buf[..nb * nb];
        for k in 0..nb {
            let uk = &uo[k * r_dim..(k + 1) * r_dim];
            let ek = eq_centers[k];
            for l in 0..nb {
                let vl = &vi[l * r_dim..(l + 1) * r_dim];
                let mut dot = 0.0f32;
                for r in 0..r_dim {
                    dot += uk[r] * vl[r];
                }
                w_mat[k * nb + l] = sigmoid(6.0 * (ek - eq_centers[l]) + dot * scale_r);
            }
        }

        let bet_fracs = [0.33f32, 0.75, 1.50];
        let mut b_sizes = [0.0f32; 3];
        let mut r_sizes = [0.0f32; 3];
        for a in 0..3 {
            b_sizes[a] = bet_fracs[a].min(s);
            r_sizes[a] = (b_sizes[a] * 2.5).min(s);
        }
        let deltas = [
            b_sizes[0],
            (b_sizes[1] - b_sizes[0]).max(0.0),
            (b_sizes[2] - b_sizes[1]).max(0.0),
        ];
        let mut m_legal = [0.0f32; 3];
        let mut mr_legal = [0.0f32; 3];
        for a in 0..3 {
            m_legal[a] = deltas[a] / (deltas[a] + 0.02);
            let dr = (r_sizes[a] - b_sizes[a]).max(0.0);
            mr_legal[a] = dr / (dr + 0.02);
        }

        let mut pi_o_chk = [0.0f32; 64];
        let mut pi_i_chk = [0.0f32; 64];
        let mut pi_o_bets = [[0.0f32; 3]; 64];
        let mut pi_i_bets = [[0.0f32; 3]; 64];
        for b in 0..nb {
            let mo_max = lo[b][0].max(lo[b][1]).max(lo[b][2]).max(lo[b][3]);
            let eo = [
                (lo[b][0] - mo_max).exp(),
                (lo[b][1] - mo_max).exp(),
                (lo[b][2] - mo_max).exp(),
                (lo[b][3] - mo_max).exp(),
            ];
            let inv_eo = 1.0 / (eo[0] + eo[1] + eo[2] + eo[3]).max(1e-12);
            let mut sum_o = 0.0f32;
            for a in 0..3 {
                let p = eo[a + 1] * inv_eo * m_legal[a];
                pi_o_bets[b][a] = p;
                sum_o += p;
            }
            pi_o_chk[b] = (1.0 - sum_o).clamp(0.0, 1.0);

            let mi_max = li[b][0].max(li[b][1]).max(li[b][2]).max(li[b][3]);
            let ei = [
                (li[b][0] - mi_max).exp(),
                (li[b][1] - mi_max).exp(),
                (li[b][2] - mi_max).exp(),
                (li[b][3] - mi_max).exp(),
            ];
            let inv_ei = 1.0 / (ei[0] + ei[1] + ei[2] + ei[3]).max(1e-12);
            let mut sum_i = 0.0f32;
            for a in 0..3 {
                let p = ei[a + 1] * inv_ei * m_legal[a];
                pi_i_bets[b][a] = p;
                sum_i += p;
            }
            pi_i_chk[b] = (1.0 - sum_i).clamp(0.0, 1.0);
        }

        let beta_call = (softplus(gh.call_temp) + 0.1) * 4.0;
        let g_scale = softplus(gh.game_scale);
        let mut g_mat_buf = [0.0f32; 64 * 64];
        let g_mat = &mut g_mat_buf[..nb * nb];
        for k in 0..nb {
            let pok = pi_o_chk[k];
            for l in 0..nb {
                g_mat[k * nb + l] = pok * pi_i_chk[l] * w_mat[k * nb + l];
            }
        }

        let mut p_fold_i = [0.0f32; 64];
        let mut p_call_i = [0.0f32; 64];
        let mut p_raise_i = [0.0f32; 64];
        let mut co_vs_r = [0.0f32; 64];
        let mut p_call_o = [0.0f32; 64];
        let mut p_xr_o = [0.0f32; 64];
        let mut ci_vs_xr = [0.0f32; 64];

        for a in 0..3 {
            let ba = b_sizes[a];
            let ra = r_sizes[a];
            let mra = mr_legal[a];
            let mult_b = 1.0 + 2.0 * ba;
            let mult_r = 1.0 + 2.0 * ra;
            let dr = ra - ba;

            // Branch A: OOP bets ba -> IP Fold/Call/Raise ra -> OOP Fold/Call
            for l in 0..nb {
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for k in 0..nb {
                    let pob = jn[k * nb + l] * pi_o_bets[k][a];
                    den += pob;
                    num += pob * (1.0 - w_mat[k * nb + l]);
                }
                let eq_i = num / den.max(1e-7);
                let c_tot = sigmoid(beta_call * (mult_b * eq_i - ba) + li[l][4 + a]);
                let rho = sigmoid(li[l][7 + a] - 1.5) * mra;
                p_raise_i[l] = c_tot * rho;
                p_call_i[l] = c_tot * (1.0 - rho);
                p_fold_i[l] = 1.0 - c_tot;
            }
            for k in 0..nb {
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for l in 0..nb {
                    let pir = jn[k * nb + l] * p_raise_i[l];
                    den += pir;
                    num += pir * w_mat[k * nb + l];
                }
                let eq_o = num / den.max(1e-7);
                co_vs_r[k] = sigmoid(beta_call * (mult_r * eq_o - dr) + lo[k][10 + a]);
            }

            // Branch B: OOP checks, IP stabs ba -> OOP Fold/Call/Check-Raise ra -> IP Fold/Call
            for k in 0..nb {
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for l in 0..nb {
                    let pis = jn[k * nb + l] * pi_i_bets[l][a];
                    den += pis;
                    num += pis * w_mat[k * nb + l];
                }
                let eq_o = num / den.max(1e-7);
                let c_tot = sigmoid(beta_call * (mult_b * eq_o - ba) + lo[k][4 + a]);
                let rho = sigmoid(lo[k][7 + a] - 1.5) * mra;
                p_xr_o[k] = c_tot * rho;
                p_call_o[k] = c_tot * (1.0 - rho);
            }
            for l in 0..nb {
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for k in 0..nb {
                    let poxr = if gh.exact_xr_posterior {
                        jn[k * nb + l] * pi_o_chk[k] * p_xr_o[k]
                    } else {
                        jn[k * nb + l] * p_xr_o[k]
                    };
                    den += poxr;
                    num += poxr * (1.0 - w_mat[k * nb + l]);
                }
                let eq_i = num / den.max(1e-7);
                ci_vs_xr[l] = sigmoid(beta_call * (mult_r * eq_i - dr) + li[l][10 + a]);
            }

            for k in 0..nb {
                let p_ob = pi_o_bets[k][a];
                let p_oc = pi_o_chk[k];
                let co_r = co_vs_r[k];
                let p_co = p_call_o[k];
                let p_xo = p_xr_o[k];
                for l in 0..nb {
                    let wkl = w_mat[k * nb + l];
                    let call_ev = mult_b * wkl - ba;
                    let raise_call_ev = mult_r * wkl - ra;
                    let pay_o_vs_r = (1.0 - co_r) * (-ba) + co_r * raise_call_ev;
                    let pay_a = p_fold_i[l] + p_call_i[l] * call_ev + p_raise_i[l] * pay_o_vs_r;
                    let pay_xr = (1.0 - ci_vs_xr[l]) * (1.0 + ba) + ci_vs_xr[l] * raise_call_ev;
                    let pay_b = p_co * call_ev + p_xo * pay_xr;
                    g_mat[k * nb + l] += p_ob * pay_a + (p_oc * pi_i_bets[l][a]) * pay_b;
                }
            }
        }

        let mut g_bin_o = [0.0f32; 64];
        let mut g_bin_i = [0.0f32; 64];
        for k in 0..nb {
            let mut acc_o = 0.0f32;
            for l in 0..nb {
                let js = jn[k * nb + l] * g_scale * (g_mat[k * nb + l] - w_mat[k * nb + l]);
                acc_o += js;
                g_bin_i[l] -= js;
            }
            g_bin_o[k] = if gh.exact_xr_posterior {
                if jn_row[k] > 0.0 {
                    acc_o / jn_row[k]
                } else {
                    0.0
                }
            } else {
                acc_o / jn_row[k].max(1e-7)
            };
        }
        for l in 0..nb {
            if gh.exact_xr_posterior {
                g_bin_i[l] = if jn_col[l] > 0.0 {
                    g_bin_i[l] / jn_col[l]
                } else {
                    0.0
                };
            } else {
                g_bin_i[l] /= jn_col[l].max(1e-7);
            }
        }

        let max_b = (be - 2) as f32;
        for (k, &eqv) in eq_o.iter().enumerate() {
            let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let fv = vol_o[k].clamp(0.0, 1.0);
            let gs = g_bin_o[b0] * (1.0 - fe) + g_bin_o[b0 + 1] * fe;
            let gd = g_bin_o[be + b0] * (1.0 - fe) + g_bin_o[be + b0 + 1] * fe;
            out_oop[k] += gs * (1.0 - fv) + gd * fv;
        }
        for (k, &eqv) in eq_i.iter().enumerate() {
            let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let fv = vol_i[k].clamp(0.0, 1.0);
            let gs = g_bin_i[b0] * (1.0 - fe) + g_bin_i[b0 + 1] * fe;
            let gd = g_bin_i[be + b0] * (1.0 - fe) + g_bin_i[be + b0 + 1] * fe;
            out_ip[k] += gs * (1.0 - fv) + gd * fv;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_adaln_dec_inplace(
        &self,
        dec: &AdaLNResBlockWeights,
        ctx_silu: &[f32],
        c_emb: &mut [f32],
        blk: &[f32],
        dom: &[f32],
        n: usize,
        ada_mod: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        self.forward_adaln_dec_with_risk_inplace(
            dec, ctx_silu, None, c_emb, blk, dom, n, ada_mod, state, buf1, buf2,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_adaln_dec_with_risk_inplace(
        &self,
        dec: &AdaLNResBlockWeights,
        ctx_silu: &[f32],
        ada_risk_delta: Option<&[f32]>,
        c_emb: &mut [f32],
        blk: &[f32],
        dom: &[f32],
        n: usize,
        ada_mod: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        const B: usize = 16;
        ada_mod.resize(ch * 3, 0.0);
        linear_forward(&dec.ada, ctx_silu, ada_mod);
        if let Some(delta) = ada_risk_delta {
            for (a, &d) in ada_mod.iter_mut().zip(delta.iter()) {
                *a += d;
            }
        }
        let shift1 = &ada_mod[0..ch];
        let scale1 = &ada_mod[ch..2 * ch];
        let gate = &ada_mod[2 * ch..3 * ch];

        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);

        let mut start = 0usize;
        while start < n {
            let count = (n - start).min(B);
            for d in 0..ch {
                for b in 0..count {
                    let k = (start + b) * ch + d;
                    state[d][b] = c_emb[k] + blk[k] + dom[k];
                }
                for b in count..B {
                    state[d][b] = 0.0;
                }
            }
            layer_norm_batch16(&dec.norm1, state, buf1);
            for d in 0..ch {
                let sc = 1.0 + scale1[d];
                let sh = shift1[d];
                for b in 0..B {
                    buf1[d][b] = buf1[d][b] * sc + sh;
                }
            }
            linear_batch16(&dec.fc1, buf1, buf2);
            silu_batch16(buf2);
            layer_norm_batch16(&dec.norm2, buf2, buf1);
            linear_batch16(&dec.fc2, buf1, buf2);
            for d in 0..ch {
                let gt = 1.0 + gate[d];
                for b in 0..count {
                    c_emb[(start + b) * ch + d] = state[d][b] + gt * buf2[d][b];
                }
            }
            start += count;
        }
    }

    fn forward_eqr_head_into(
        &self,
        c_emb: &[f32],
        eq_side: &[f32],
        t_side: Option<&[f32]>,
        spr_gate: f32,
        out_preds: &mut [f32],
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        let n = eq_side.len();
        const B: usize = 16;
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);
        let w0 = &self.out_proj.weight[0..ch];
        let w1 = &self.out_proj.weight[ch..2 * ch];
        let b0 = self.out_proj.bias[0];
        let b1 = self.out_proj.bias[1];

        let mut start = 0usize;
        while start < n {
            let count = (n - start).min(B);
            for d in 0..ch {
                for b in 0..count {
                    state[d][b] = c_emb[(start + b) * ch + d];
                }
                for b in count..B {
                    state[d][b] = 0.0;
                }
            }
            layer_norm_batch16(&self.out_norm, state, buf1);
            let mut alpha = [b0; B];
            let mut beta = [b1; B];
            for j in 0..ch {
                let wj0 = w0[j];
                let wj1 = w1[j];
                let xj = &buf1[j];
                for b in 0..B {
                    alpha[b] += wj0 * xj[b];
                    beta[b] += wj1 * xj[b];
                }
            }
            if let Some(ts) = t_side {
                for b in 0..count {
                    let k = start + b;
                    let eqv = eq_side[k];
                    out_preds[k] = eqv + spr_gate * (ts[k] + eqv * alpha[b] + beta[b]);
                }
            } else {
                for b in 0..count {
                    let k = start + b;
                    out_preds[k] = eq_side[k] * (1.0 + alpha[b]) + beta[b];
                }
            }
            start += count;
        }
    }

    /// `PDRVN011` Smooth Rational SPR Basis EQR Head (values + optional exact analytical `d/d[ln(1+s)]`).
    #[allow(clippy::too_many_arguments)]
    fn forward_smooth_eqr_head_into(
        &self,
        c_emb: &[f32],
        eq_side: &[f32],
        t_side: &[f32],
        spr_val: f32,
        out_preds: &mut [f32],
        out_dpreds: Option<&mut [f32]>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
    ) {
        self.forward_smooth_eqr_head_ex_into(
            c_emb,
            eq_side,
            t_side,
            spr_val,
            None,
            out_preds,
            out_dpreds,
            None,
            None,
            state,
            buf1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_smooth_eqr_head_ex_into(
        &self,
        c_emb: &[f32],
        eq_side: &[f32],
        t_side: &[f32],
        spr_val: f32,
        tie_baseline: Option<(&[f32], f32)>,
        out_preds: &mut [f32],
        mut out_dpreds: Option<&mut [f32]>,
        ko_head: Option<&LinearWeights>,
        mut out_ko_probs: Option<&mut Vec<f32>>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        let m_cnt = self.spr_basis_raw.len();
        let n = eq_side.len();
        if let Some(kp) = out_ko_probs.as_deref_mut() {
            kp.clear();
            kp.resize(n, 0.0);
        }
        const B: usize = 16;
        let s = spr_val.max(0.0);
        let mut phi = [0.0f32; 16];
        let mut dphi_dw = [0.0f32; 16];
        for m in 0..m_cnt {
            let raw = self.spr_basis_raw[m];
            let c_pos = (if raw > 20.0 { raw } else { raw.exp().ln_1p() }) + 1e-3;
            let sc = s + c_pos;
            phi[m] = s / sc;
            dphi_dw[m] = (1.0 + s) * c_pos / (sc * sc);
        }
        state.resize(ch, [0.0f32; B]);
        buf1.resize(ch, [0.0f32; B]);

        // Precompute leaf-level SPR shift for optional PDRVN012 nonlinear Dual-SiLU combo head
        let mut nl_us = [0.0f32; 64];
        let mut nl_dus = [0.0f32; 64];
        if let Some(nl) = &self.combo_nl {
            for h in 0..nl.hidden {
                let row = &nl.s_weight[h * m_cnt..(h + 1) * m_cnt];
                let mut vs = 0.0f32;
                let mut dvs = 0.0f32;
                for m in 0..m_cnt {
                    vs += row[m] * phi[m];
                    dvs += row[m] * dphi_dw[m];
                }
                nl_us[h] = vs;
                nl_dus[h] = dvs;
            }
        }
        let want_d = out_dpreds.is_some();

        let mut start = 0usize;
        while start < n {
            let count = (n - start).min(B);
            for d in 0..ch {
                for b in 0..count {
                    state[d][b] = c_emb[(start + b) * ch + d];
                }
                for b in count..B {
                    state[d][b] = 0.0;
                }
            }
            layer_norm_batch16(&self.out_norm, state, buf1);
            let mut alpha = [[0.0f32; B]; 16];
            let mut beta = [[0.0f32; B]; 16];
            for m in 0..m_cnt {
                let wa = &self.out_proj.weight[m * ch..(m + 1) * ch];
                let wb = &self.out_proj.weight[(m_cnt + m) * ch..(m_cnt + m + 1) * ch];
                let ba = self.out_proj.bias[m];
                let bb = self.out_proj.bias[m_cnt + m];
                alpha[m] = [ba; B];
                beta[m] = [bb; B];
                for j in 0..ch {
                    let waj = wa[j];
                    let wbj = wb[j];
                    let xj = &buf1[j];
                    for b in 0..B {
                        alpha[m][b] += waj * xj[b];
                        beta[m][b] += wbj * xj[b];
                    }
                }
            }
            let mut nl_val = [0.0f32; B];
            let mut nl_der = [0.0f32; B];
            if let Some(nl) = &self.combo_nl {
                let nh = nl.hidden;
                let phi0 = phi[0];
                let dphi0 = dphi_dw[0];
                for h in 0..nh {
                    let wh = &nl.c_proj.weight[h * ch..(h + 1) * ch];
                    let mut zh = [nl.c_proj.bias[h] + nl_us[h]; B];
                    for j in 0..ch {
                        let wj = wh[j];
                        let xj = &buf1[j];
                        for b in 0..B {
                            zh[b] += wj * xj[b];
                        }
                    }
                    let ow = nl.out_weight[h];
                    let du = nl_dus[h];
                    if want_d {
                        for b in 0..count {
                            let z = zh[b];
                            let sig = 1.0 / (1.0 + (-z).exp());
                            let a = z * sig;
                            let da = sig * (1.0 + z * (1.0 - sig)) * du;
                            nl_val[b] += ow * a;
                            nl_der[b] += ow * da;
                        }
                    } else {
                        for b in 0..count {
                            let z = zh[b];
                            let sig = 1.0 / (1.0 + (-z).exp());
                            nl_val[b] += ow * (z * sig);
                        }
                    }
                }
                for b in 0..count {
                    let rv = nl_val[b];
                    nl_val[b] = phi0 * rv;
                    if want_d {
                        nl_der[b] = dphi0 * rv + phi0 * nl_der[b];
                    }
                }
            }
            for b in 0..count {
                let k = start + b;
                let eqv = eq_side[k];
                // Match `train/model_v16.py` evaluation order:
                //   u0 = eqv + p_tie * (u_tie - 0.5)
                //   v_eqr = u0 + sum_m(phi[m] * base[m]) + nl_val
                let u0 = match tie_baseline {
                    Some((p_tie, shift)) if shift != 0.0 => eqv + p_tie[k] * shift,
                    _ => eqv,
                };
                let mut lin_acc = 0.0f32;
                let mut dv_acc = nl_der[b];
                let t_row = &t_side[k * m_cnt..(k + 1) * m_cnt];
                for m in 0..m_cnt {
                    let base = t_row[m] + eqv * alpha[m][b] + beta[m][b];
                    lin_acc += phi[m] * base;
                    dv_acc += dphi_dw[m] * base;
                }
                out_preds[k] = (u0 + lin_acc) + nl_val[b];
                if let Some(dp) = out_dpreds.as_deref_mut() {
                    dp[k] = dv_acc;
                }
            }
            if let (Some(kh), Some(kp)) = (ko_head, out_ko_probs.as_deref_mut()) {
                let w_ko = &kh.weight[..ch];
                let b_ko = kh.bias[0];
                let mut z_ko = [b_ko; B];
                for j in 0..ch {
                    let wj = w_ko[j];
                    let xj = &buf1[j];
                    for b in 0..B {
                        z_ko[b] += wj * xj[b];
                    }
                }
                for b in 0..count {
                    kp[start + b] = 1.0 / (1.0 + (-z_ko[b]).exp());
                }
            }
            start += count;
        }
    }

    /// `PDRVN011` C^inf Smooth `LegalRaiseGameHead` (fast plain-f32 value path + exact Dual-Number `d/d[ln(1+s)]` path).
    #[allow(clippy::too_many_arguments)]
    fn forward_smooth_legal_raise_game_into(
        &self,
        gh: &DiffGameHeadWeights,
        tokens: &[f32],
        jn: &[f32],
        jn_row: &[f32],
        jn_col: &[f32],
        eq_o: &[f32],
        eq_i: &[f32],
        vol_o: &[f32],
        vol_i: &[f32],
        spr_val: f32,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
        dout_oop: Option<&mut [f32]>,
        dout_ip: Option<&mut [f32]>,
    ) {
        self.forward_smooth_legal_raise_game_ex_into(
            gh, tokens, jn, jn_row, jn_col, eq_o, eq_i, vol_o, vol_i, spr_val, None, out_oop,
            out_ip, dout_oop, dout_ip,
        );
    }

    /// `PDRVN011`..`PDRVN016` Curve-Native C^inf Smooth `LegalRaiseGameHead`.
    /// When `hu_curve` is `Some(hc)` and `!want_deriv`: replaces linear ChipEV calling odds & zero-sum
    /// payoffs with exact `(hc.u_tilde(O, .), hc.u_tilde(I, .))` at every anchor bet & raise size (0 new params!).
    #[allow(clippy::too_many_arguments)]
    fn forward_smooth_legal_raise_game_ex_into(
        &self,
        gh: &DiffGameHeadWeights,
        tokens: &[f32],
        jn: &[f32],
        jn_row: &[f32],
        jn_col: &[f32],
        eq_o: &[f32],
        eq_i: &[f32],
        vol_o: &[f32],
        vol_i: &[f32],
        spr_val: f32,
        hu_curve: Option<&HuUtilityCurve>,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
        mut dout_oop: Option<&mut [f32]>,
        mut dout_ip: Option<&mut [f32]>,
    ) {
        let ch = self.combo_h;
        let nb = self.num_bins;
        let be = nb / 2;
        let r_dim = gh.skew_rank;
        let curve_o = &tokens[..nb * ch];
        let curve_i = &tokens[nb * ch..];
        let s = spr_val.max(0.0);
        let want_deriv = dout_oop.is_some() || dout_ip.is_some();
        if s <= 0.0 && !want_deriv {
            return;
        }
        let softplus = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());

        debug_assert!(nb <= 64 && r_dim <= 64);
        let mut uo_buf = [0.0f32; 64 * 64];
        let mut vi_buf = [0.0f32; 64 * 64];
        let uo = &mut uo_buf[..nb * r_dim];
        let vi = &mut vi_buf[..nb * r_dim];
        let mut lo = [[0.0f32; 13]; 64];
        let mut li = [[0.0f32; 13]; 64];
        let mut dlo_dw = [[0.0f32; 13]; 64];
        let mut dli_dw = [[0.0f32; 13]; 64];
        for b in 0..nb {
            linear_forward(&gh.skew_u, &curve_o[b * ch..(b + 1) * ch], &mut uo[b * r_dim..(b + 1) * r_dim]);
            linear_forward(&gh.skew_v, &curve_i[b * ch..(b + 1) * ch], &mut vi[b * r_dim..(b + 1) * r_dim]);
            linear_forward(&gh.oop_strat, &curve_o[b * ch..(b + 1) * ch], &mut lo[b]);
            linear_forward(&gh.ip_strat, &curve_i[b * ch..(b + 1) * ch], &mut li[b]);
        }
        // Optional PDRVN012 SPR-modulated strategy logits: lo += sum_r psi_r(s) * oop_delta_r(co)
        if let Some(sm) = &gh.spr_strat_mod {
            let m_cnt = self.spr_basis_raw.len();
            let rm = sm.num_modes;
            let mut phi = [0.0f32; 16];
            let mut dphi_dw = [0.0f32; 16];
            for m in 0..m_cnt {
                let raw = self.spr_basis_raw[m];
                let c_pos = (if raw > 20.0 { raw } else { raw.exp().ln_1p() }) + 1e-3;
                let sc = s + c_pos;
                phi[m] = s / sc;
                dphi_dw[m] = (1.0 + s) * c_pos / (sc * sc);
            }
            let mut psi_v = [0.0f32; 16];
            let mut psi_d = [0.0f32; 16];
            for r in 0..rm {
                let row = &sm.mix_weight[r * m_cnt..(r + 1) * m_cnt];
                let mut vv = 0.0f32;
                let mut vd = 0.0f32;
                for m in 0..m_cnt {
                    vv += row[m] * phi[m];
                    vd += row[m] * dphi_dw[m];
                }
                psi_v[r] = vv;
                psi_d[r] = vd;
            }
            let mut tmp_o = [0.0f32; 13 * 16];
            let mut tmp_i = [0.0f32; 13 * 16];
            let out_len = 13 * rm;
            for b in 0..nb {
                linear_forward(&sm.oop_delta, &curve_o[b * ch..(b + 1) * ch], &mut tmp_o[..out_len]);
                linear_forward(&sm.ip_delta, &curve_i[b * ch..(b + 1) * ch], &mut tmp_i[..out_len]);
                for r in 0..rm {
                    let pv = psi_v[r];
                    let pd = psi_d[r];
                    let ro = &tmp_o[r * 13..(r + 1) * 13];
                    let ri = &tmp_i[r * 13..(r + 1) * 13];
                    for j in 0..13 {
                        lo[b][j] += pv * ro[j];
                        li[b][j] += pv * ri[j];
                        if want_deriv {
                            dlo_dw[b][j] += pd * ro[j];
                            dli_dw[b][j] += pd * ri[j];
                        }
                    }
                }
            }
        }
        let mut eq_centers = [0.0f32; 64];
        let inv_bem1 = 1.0 / (be - 1) as f32;
        for b in 0..nb {
            eq_centers[b] = (b % be) as f32 * inv_bem1;
        }
        let scale_r = 1.0 / (r_dim as f32).sqrt();
        let mut w_mat_buf = [0.0f32; 64 * 64];
        let w_mat = &mut w_mat_buf[..nb * nb];
        for k in 0..nb {
            let uk = &uo[k * r_dim..(k + 1) * r_dim];
            let ek = eq_centers[k];
            for l in 0..nb {
                let vl = &vi[l * r_dim..(l + 1) * r_dim];
                let mut dot = 0.0f32;
                for r in 0..r_dim {
                    dot += uk[r] * vl[r];
                }
                w_mat[k * nb + l] = sigmoid(6.0 * (ek - eq_centers[l]) + dot * scale_r);
            }
        }

        let mut pi_o_raw = [[0.0f32; 4]; 64];
        let mut pi_i_raw = [[0.0f32; 4]; 64];
        for b in 0..nb {
            let mo_max = lo[b][0].max(lo[b][1]).max(lo[b][2]).max(lo[b][3]);
            let eo = [
                (lo[b][0] - mo_max).exp(),
                (lo[b][1] - mo_max).exp(),
                (lo[b][2] - mo_max).exp(),
                (lo[b][3] - mo_max).exp(),
            ];
            let inv_eo = 1.0 / (eo[0] + eo[1] + eo[2] + eo[3]).max(1e-12);
            for j in 0..4 {
                pi_o_raw[b][j] = eo[j] * inv_eo;
            }
            let mi_max = li[b][0].max(li[b][1]).max(li[b][2]).max(li[b][3]);
            let ei = [
                (li[b][0] - mi_max).exp(),
                (li[b][1] - mi_max).exp(),
                (li[b][2] - mi_max).exp(),
                (li[b][3] - mi_max).exp(),
            ];
            let inv_ei = 1.0 / (ei[0] + ei[1] + ei[2] + ei[3]).max(1e-12);
            for j in 0..4 {
                pi_i_raw[b][j] = ei[j] * inv_ei;
            }
        }

        let beta_call = (softplus(gh.call_temp) + 0.1) * 4.0;
        let g_scale = softplus(gh.game_scale);
        let bet_fracs = [0.33f32, 0.75, 1.50];

        let mut g_bin_o = [0.0f32; 64];
        let mut g_bin_i = [0.0f32; 64];
        let mut dg_bin_o = [0.0f32; 64];
        let mut dg_bin_i = [0.0f32; 64];

        if !want_deriv {
            let mut b_sizes = [0.0f32; 3];
            let mut dr_sizes = [0.0f32; 3];
            let mut r_sizes = [0.0f32; 3];
            for a in 0..3 {
                let f = bet_fracs[a];
                if gh.smooth_min_p4 {
                    let ub = s / f;
                    let qb = 1.0 + ub * ub * ub * ub;
                    b_sizes[a] = s * qb.powf(-0.25);
                    let fr = 2.5 * f;
                    let ur = s / fr;
                    let qr = 1.0 + ur * ur * ur * ur;
                    r_sizes[a] = s * qr.powf(-0.25);
                    dr_sizes[a] = (r_sizes[a] - b_sizes[a]).max(0.0);
                } else {
                    b_sizes[a] = f * s / (s + f);
                    let f_ext = 1.5 * f;
                    dr_sizes[a] = f_ext * s * s / ((s + f) * (s + f_ext));
                    r_sizes[a] = b_sizes[a] + dr_sizes[a];
                }
            }
            let deltas = [b_sizes[0], b_sizes[1] - b_sizes[0], b_sizes[2] - b_sizes[1]];
            let mut m_legal = [0.0f32; 3];
            let mut mr_legal = [0.0f32; 3];
            for a in 0..3 {
                m_legal[a] = deltas[a] / (deltas[a] + 0.02);
                mr_legal[a] = dr_sizes[a] / (dr_sizes[a] + 0.02);
            }
            let mut pi_o_chk = [0.0f32; 64];
            let mut pi_i_chk = [0.0f32; 64];
            let mut pi_o_bets = [[0.0f32; 3]; 64];
            let mut pi_i_bets = [[0.0f32; 3]; 64];
            for b in 0..nb {
                let mut so = 0.0f32;
                let mut si = 0.0f32;
                for a in 0..3 {
                    let po = pi_o_raw[b][a + 1] * m_legal[a];
                    let pi = pi_i_raw[b][a + 1] * m_legal[a];
                    pi_o_bets[b][a] = po;
                    pi_i_bets[b][a] = pi;
                    so += po;
                    si += pi;
                }
                pi_o_chk[b] = 1.0 - so;
                pi_i_chk[b] = 1.0 - si;
            }
            if let Some(hc) = hu_curve.filter(|c| !c.is_chipev) {
                // Curve-Native non-zero-sum GameHead (`PDRVN016-ICM`, exact mirror of `train/model_v16.py`)!
                let mut g_mat_o_buf = [0.0f32; 64 * 64];
                let mut g_mat_i_buf = [0.0f32; 64 * 64];
                let g_mat_o = &mut g_mat_o_buf[..nb * nb];
                let g_mat_i = &mut g_mat_i_buf[..nb * nb];
                for k in 0..nb {
                    let pok = pi_o_chk[k];
                    for l in 0..nb {
                        let chk_kl = pok * pi_i_chk[l];
                        let wkl = w_mat[k * nb + l];
                        g_mat_o[k * nb + l] = chk_kl * wkl;
                        g_mat_i[k * nb + l] = chk_kl * (1.0 - wkl);
                    }
                }
                let mut p_fold_i = [0.0f32; 64];
                let mut p_call_i = [0.0f32; 64];
                let mut p_raise_i = [0.0f32; 64];
                let mut co_vs_r = [0.0f32; 64];
                let mut p_fold_o = [0.0f32; 64];
                let mut p_call_o = [0.0f32; 64];
                let mut p_xr_o = [0.0f32; 64];
                let mut ci_vs_xr = [0.0f32; 64];
                for a in 0..3 {
                    // Neon P2-4: Match PyTorch `eval_curve_knots_torch` (`f32` `1e-9` endpoint snap)
                    // so extreme low-SPR (`SPR=0.10/0.03`) KO/bust boundaries agree identically!
                    let ba_w = if (1.0f32 + b_sizes[a]) >= (1.0f32 + s - 1e-9) {
                        1.0 + hc.spr
                    } else {
                        1.0 + b_sizes[a] as f64
                    };
                    let ba_l = if (-b_sizes[a]) <= (-s + 1e-9) {
                        -hc.spr
                    } else {
                        -(b_sizes[a] as f64)
                    };
                    let ra_w = if (1.0f32 + r_sizes[a]) >= (1.0f32 + s - 1e-9) {
                        1.0 + hc.spr
                    } else {
                        1.0 + r_sizes[a] as f64
                    };
                    let ra_l = if (-r_sizes[a]) <= (-s + 1e-9) {
                        -hc.spr
                    } else {
                        -(r_sizes[a] as f64)
                    };
                    let mra = mr_legal[a];
                    let uo_bw = hc.u_tilde(true, ba_w) as f32;
                    let uo_bl = hc.u_tilde(true, ba_l) as f32;
                    let ui_bw = hc.u_tilde(false, ba_w) as f32;
                    let ui_bl = hc.u_tilde(false, ba_l) as f32;
                    let uo_rw = hc.u_tilde(true, ra_w) as f32;
                    let uo_rl = hc.u_tilde(true, ra_l) as f32;
                    let ui_rw = hc.u_tilde(false, ra_w) as f32;
                    let ui_rl = hc.u_tilde(false, ra_l) as f32;
                    let du_ob = uo_bw - uo_bl;
                    let du_ib = ui_bw - ui_bl;
                    let du_or = uo_rw - uo_rl;
                    let du_ir = ui_rw - ui_rl;
                    for l in 0..nb {
                        let mut num = 0.0f32;
                        let mut den = 1e-7f32;
                        for k in 0..nb {
                            let pob = jn[k * nb + l] * pi_o_bets[k][a];
                            den += pob;
                            num += pob * (1.0 - w_mat[k * nb + l]);
                        }
                        let eq_i_b = num / den;
                        let ev_call_i = ui_bl + du_ib * eq_i_b;
                        let c_tot = sigmoid(beta_call * ev_call_i + li[l][4 + a]);
                        let rho = sigmoid(li[l][7 + a] - 1.5) * mra;
                        p_raise_i[l] = c_tot * rho;
                        p_call_i[l] = c_tot - p_raise_i[l];
                        p_fold_i[l] = 1.0 - c_tot;
                    }
                    for k in 0..nb {
                        let mut num = 0.0f32;
                        let mut den = 1e-7f32;
                        for l in 0..nb {
                            let pir = jn[k * nb + l] * p_raise_i[l];
                            den += pir;
                            num += pir * w_mat[k * nb + l];
                        }
                        let eq_o_r = num / den;
                        let ev_o_r = (uo_rl + du_or * eq_o_r) - uo_bl;
                        co_vs_r[k] = sigmoid(beta_call * ev_o_r + lo[k][10 + a]);
                    }
                    for k in 0..nb {
                        let mut num = 0.0f32;
                        let mut den = 1e-7f32;
                        for l in 0..nb {
                            let pis = jn[k * nb + l] * pi_i_bets[l][a];
                            den += pis;
                            num += pis * w_mat[k * nb + l];
                        }
                        let eq_o_s = num / den;
                        let ev_call_o = uo_bl + du_ob * eq_o_s;
                        let c_tot = sigmoid(beta_call * ev_call_o + lo[k][4 + a]);
                        let rho = sigmoid(lo[k][7 + a] - 1.5) * mra;
                        p_xr_o[k] = c_tot * rho;
                        p_call_o[k] = c_tot - p_xr_o[k];
                        p_fold_o[k] = 1.0 - c_tot;
                    }
                    for l in 0..nb {
                        let mut num = 0.0f32;
                        let mut den = 1e-7f32;
                        for k in 0..nb {
                            let poxr = jn[k * nb + l] * pi_o_chk[k] * p_xr_o[k];
                            den += poxr;
                            num += poxr * (1.0 - w_mat[k * nb + l]);
                        }
                        let eq_i_xr = num / den;
                        let ev_i_xr = (ui_rl + du_ir * eq_i_xr) - ui_bl;
                        ci_vs_xr[l] = sigmoid(beta_call * ev_i_xr + li[l][10 + a]);
                    }
                    for k in 0..nb {
                        let p_ob = pi_o_bets[k][a];
                        let p_oc = pi_o_chk[k];
                        let co_r = co_vs_r[k];
                        let p_fo = p_fold_o[k];
                        let p_co = p_call_o[k];
                        let p_xo = p_xr_o[k];
                        for l in 0..nb {
                            let wkl = w_mat[k * nb + l];
                            let w_ip = 1.0 - wkl;
                            let pay_o_call = uo_bl + du_ob * wkl;
                            let pay_i_call = ui_bl + du_ib * w_ip;
                            let pay_o_rc = uo_rl + du_or * wkl;
                            let pay_i_rc = ui_rl + du_ir * w_ip;

                            let pay_o_vs_r = (1.0 - co_r) * uo_bl + co_r * pay_o_rc;
                            let pay_i_vs_r = (1.0 - co_r) * ui_bw + co_r * pay_i_rc;
                            let pay_o_a = p_fold_i[l]
                                + p_call_i[l] * pay_o_call
                                + p_raise_i[l] * pay_o_vs_r;
                            let pay_i_a =
                                p_call_i[l] * pay_i_call + p_raise_i[l] * pay_i_vs_r;

                            let ci_r = ci_vs_xr[l];
                            let pay_o_xr = (1.0 - ci_r) * uo_bw + ci_r * pay_o_rc;
                            let pay_i_xr = (1.0 - ci_r) * ui_bl + ci_r * pay_i_rc;
                            let pay_o_b = p_co * pay_o_call + p_xo * pay_o_xr;
                            let pay_i_b = p_fo + p_co * pay_i_call + p_xo * pay_i_xr;

                            let rb = p_oc * pi_i_bets[l][a];
                            g_mat_o[k * nb + l] += p_ob * pay_o_a + rb * pay_o_b;
                            g_mat_i[k * nb + l] += p_ob * pay_i_a + rb * pay_i_b;
                        }
                    }
                }
                for k in 0..nb {
                    let mut acc_o = 0.0f32;
                    for l in 0..nb {
                        let jkl = jn[k * nb + l] * g_scale;
                        let wkl = w_mat[k * nb + l];
                        acc_o += jkl * (g_mat_o[k * nb + l] - wkl);
                        g_bin_i[l] += jkl * (g_mat_i[k * nb + l] - (1.0 - wkl));
                    }
                    g_bin_o[k] = if jn_row[k] > 0.0 { acc_o / jn_row[k] } else { 0.0 };
                }
                for l in 0..nb {
                    g_bin_i[l] = if jn_col[l] > 0.0 { g_bin_i[l] / jn_col[l] } else { 0.0 };
                }
            } else {
            let mut g_mat_buf = [0.0f32; 64 * 64];
            let g_mat = &mut g_mat_buf[..nb * nb];
            for k in 0..nb {
                let pok = pi_o_chk[k];
                for l in 0..nb {
                    g_mat[k * nb + l] = pok * pi_i_chk[l] * w_mat[k * nb + l];
                }
            }
            let mut p_fold_i = [0.0f32; 64];
            let mut p_call_i = [0.0f32; 64];
            let mut p_raise_i = [0.0f32; 64];
            let mut co_vs_r = [0.0f32; 64];
            let mut p_call_o = [0.0f32; 64];
            let mut p_xr_o = [0.0f32; 64];
            let mut ci_vs_xr = [0.0f32; 64];
            for a in 0..3 {
                let ba = b_sizes[a];
                let ra = r_sizes[a];
                let dr = dr_sizes[a];
                let mra = mr_legal[a];
                let mult_b = 1.0 + 2.0 * ba;
                let mult_r = 1.0 + 2.0 * ra;
                for l in 0..nb {
                    let mut num = 0.0f32;
                    let mut den = 1e-7f32;
                    for k in 0..nb {
                        let pob = jn[k * nb + l] * pi_o_bets[k][a];
                        den += pob;
                        num += pob * (1.0 - w_mat[k * nb + l]);
                    }
                    let eq_i_b = num / den;
                    let c_tot = sigmoid(beta_call * (mult_b * eq_i_b - ba) + li[l][4 + a]);
                    let rho = sigmoid(li[l][7 + a] - 1.5) * mra;
                    p_raise_i[l] = c_tot * rho;
                    p_call_i[l] = c_tot - p_raise_i[l];
                    p_fold_i[l] = 1.0 - c_tot;
                }
                for k in 0..nb {
                    let mut num = 0.0f32;
                    let mut den = 1e-7f32;
                    for l in 0..nb {
                        let pir = jn[k * nb + l] * p_raise_i[l];
                        den += pir;
                        num += pir * w_mat[k * nb + l];
                    }
                    let eq_o_r = num / den;
                    co_vs_r[k] = sigmoid(beta_call * (mult_r * eq_o_r - dr) + lo[k][10 + a]);
                }
                for k in 0..nb {
                    let mut num = 0.0f32;
                    let mut den = 1e-7f32;
                    for l in 0..nb {
                        let pis = jn[k * nb + l] * pi_i_bets[l][a];
                        den += pis;
                        num += pis * w_mat[k * nb + l];
                    }
                    let eq_o_s = num / den;
                    let c_tot = sigmoid(beta_call * (mult_b * eq_o_s - ba) + lo[k][4 + a]);
                    let rho = sigmoid(lo[k][7 + a] - 1.5) * mra;
                    p_xr_o[k] = c_tot * rho;
                    p_call_o[k] = c_tot - p_xr_o[k];
                }
                for l in 0..nb {
                    let mut num = 0.0f32;
                    let mut den = 1e-7f32;
                    for k in 0..nb {
                        let poxr = jn[k * nb + l] * pi_o_chk[k] * p_xr_o[k];
                        den += poxr;
                        num += poxr * (1.0 - w_mat[k * nb + l]);
                    }
                    let eq_i_xr = num / den;
                    ci_vs_xr[l] = sigmoid(beta_call * (mult_r * eq_i_xr - dr) + li[l][10 + a]);
                }
                for k in 0..nb {
                    let p_ob = pi_o_bets[k][a];
                    let p_oc = pi_o_chk[k];
                    let co_r = co_vs_r[k];
                    let p_co = p_call_o[k];
                    let p_xo = p_xr_o[k];
                    for l in 0..nb {
                        let wkl = w_mat[k * nb + l];
                        let call_ev = mult_b * wkl - ba;
                        let raise_call_ev = mult_r * wkl - ra;
                        let pay_o_vs_r = (1.0 - co_r) * (-ba) + co_r * raise_call_ev;
                        let pay_a = p_fold_i[l] + p_call_i[l] * call_ev + p_raise_i[l] * pay_o_vs_r;
                        let pay_xr = (1.0 - ci_vs_xr[l]) * (1.0 + ba) + ci_vs_xr[l] * raise_call_ev;
                        let pay_b = p_co * call_ev + p_xo * pay_xr;
                        g_mat[k * nb + l] += p_ob * pay_a + (p_oc * pi_i_bets[l][a]) * pay_b;
                    }
                }
            }
            for k in 0..nb {
                let mut acc_o = 0.0f32;
                for l in 0..nb {
                    let js = jn[k * nb + l] * g_scale * (g_mat[k * nb + l] - w_mat[k * nb + l]);
                    acc_o += js;
                    g_bin_i[l] -= js;
                }
                g_bin_o[k] = if jn_row[k] > 0.0 { acc_o / jn_row[k] } else { 0.0 };
            }
            for l in 0..nb {
                g_bin_i[l] = if jn_col[l] > 0.0 { g_bin_i[l] / jn_col[l] } else { 0.0 };
            }
            }
        } else {
            // Exact Dual-Number forward pass (v, d/dw) with s_dual = (s, 1 + s)
            let sd = Dual::new(s, 1.0 + s);
            let s2 = sd.mul(sd);
            let mut b_d = [Dual::c(0.0); 3];
            let mut dr_d = [Dual::c(0.0); 3];
            let mut r_d = [Dual::c(0.0); 3];
            for a in 0..3 {
                let f = bet_fracs[a];
                b_d[a] = sd.scale(f).div(sd.add(Dual::c(f)));
                let f_ext = 1.5 * f;
                dr_d[a] = s2.scale(f_ext).div(sd.add(Dual::c(f)).mul(sd.add(Dual::c(f_ext))));
                r_d[a] = b_d[a].add(dr_d[a]);
            }
            let d_d = [b_d[0], b_d[1].sub(b_d[0]), b_d[2].sub(b_d[1])];
            let mut m_d = [Dual::c(0.0); 3];
            let mut mr_d = [Dual::c(0.0); 3];
            for a in 0..3 {
                m_d[a] = d_d[a].div(d_d[a].add(Dual::c(0.02)));
                mr_d[a] = dr_d[a].div(dr_d[a].add(Dual::c(0.02)));
            }
            let mut pi_o_chk = [Dual::c(0.0); 64];
            let mut pi_i_chk = [Dual::c(0.0); 64];
            let mut pi_o_bets = [[Dual::c(0.0); 3]; 64];
            let mut pi_i_bets = [[Dual::c(0.0); 3]; 64];
            for b in 0..nb {
                // Exact Dual Softmax for SPR-modulated logits: dp_k = p_k * (dx_k - sum_j p_j dx_j)
                let mut dot_o = 0.0f32;
                let mut dot_i = 0.0f32;
                for j in 0..4 {
                    dot_o += pi_o_raw[b][j] * dlo_dw[b][j];
                    dot_i += pi_i_raw[b][j] * dli_dw[b][j];
                }
                let mut so = Dual::c(0.0);
                let mut si = Dual::c(0.0);
                for a in 0..3 {
                    let po_raw = Dual::new(
                        pi_o_raw[b][a + 1],
                        pi_o_raw[b][a + 1] * (dlo_dw[b][a + 1] - dot_o),
                    );
                    let pi_raw = Dual::new(
                        pi_i_raw[b][a + 1],
                        pi_i_raw[b][a + 1] * (dli_dw[b][a + 1] - dot_i),
                    );
                    let po = po_raw.mul(m_d[a]);
                    let pi = pi_raw.mul(m_d[a]);
                    pi_o_bets[b][a] = po;
                    pi_i_bets[b][a] = pi;
                    so = so.add(po);
                    si = si.add(pi);
                }
                pi_o_chk[b] = Dual::c(1.0).sub(so);
                pi_i_chk[b] = Dual::c(1.0).sub(si);
            }
            let mut g_mat_buf = [Dual::c(0.0); 64 * 64];
            let g_mat = &mut g_mat_buf[..nb * nb];
            for k in 0..nb {
                let pok = pi_o_chk[k];
                for l in 0..nb {
                    g_mat[k * nb + l] = pok.mul(pi_i_chk[l]).scale(w_mat[k * nb + l]);
                }
            }
            let mut p_fold_i = [Dual::c(0.0); 64];
            let mut p_call_i = [Dual::c(0.0); 64];
            let mut p_raise_i = [Dual::c(0.0); 64];
            let mut co_vs_r = [Dual::c(0.0); 64];
            let mut p_call_o = [Dual::c(0.0); 64];
            let mut p_xr_o = [Dual::c(0.0); 64];
            let mut ci_vs_xr = [Dual::c(0.0); 64];
            for a in 0..3 {
                let ba = b_d[a];
                let ra = r_d[a];
                let dr = dr_d[a];
                let mra = mr_d[a];
                let mult_b = Dual::c(1.0).add(ba.scale(2.0));
                let mult_r = Dual::c(1.0).add(ra.scale(2.0));
                let neg_ba = ba.scale(-1.0);
                let one_p_ba = Dual::c(1.0).add(ba);
                for l in 0..nb {
                    let mut num = Dual::c(0.0);
                    let mut den = Dual::c(1e-7);
                    for k in 0..nb {
                        let pob = pi_o_bets[k][a].scale(jn[k * nb + l]);
                        den = den.add(pob);
                        num = num.add(pob.scale(1.0 - w_mat[k * nb + l]));
                    }
                    let eq_i_b = num.div(den);
                    let ev_c = mult_b.mul(eq_i_b).sub(ba);
                    let c_tot = ev_c
                        .scale(beta_call)
                        .add(Dual::new(li[l][4 + a], dli_dw[l][4 + a]))
                        .sigmoid();
                    let rho = Dual::new(li[l][7 + a] - 1.5, dli_dw[l][7 + a])
                        .sigmoid()
                        .mul(mra);
                    p_raise_i[l] = c_tot.mul(rho);
                    p_call_i[l] = c_tot.sub(p_raise_i[l]);
                    p_fold_i[l] = Dual::c(1.0).sub(c_tot);
                }
                for k in 0..nb {
                    let mut num = Dual::c(0.0);
                    let mut den = Dual::c(1e-7);
                    for l in 0..nb {
                        let pir = p_raise_i[l].scale(jn[k * nb + l]);
                        den = den.add(pir);
                        num = num.add(pir.scale(w_mat[k * nb + l]));
                    }
                    let eq_o_r = num.div(den);
                    let ev_r = mult_r.mul(eq_o_r).sub(dr);
                    co_vs_r[k] = ev_r
                        .scale(beta_call)
                        .add(Dual::new(lo[k][10 + a], dlo_dw[k][10 + a]))
                        .sigmoid();
                }
                for k in 0..nb {
                    let mut num = Dual::c(0.0);
                    let mut den = Dual::c(1e-7);
                    for l in 0..nb {
                        let pis = pi_i_bets[l][a].scale(jn[k * nb + l]);
                        den = den.add(pis);
                        num = num.add(pis.scale(w_mat[k * nb + l]));
                    }
                    let eq_o_s = num.div(den);
                    let ev_c = mult_b.mul(eq_o_s).sub(ba);
                    let c_tot = ev_c
                        .scale(beta_call)
                        .add(Dual::new(lo[k][4 + a], dlo_dw[k][4 + a]))
                        .sigmoid();
                    let rho = Dual::new(lo[k][7 + a] - 1.5, dlo_dw[k][7 + a])
                        .sigmoid()
                        .mul(mra);
                    p_xr_o[k] = c_tot.mul(rho);
                    p_call_o[k] = c_tot.sub(p_xr_o[k]);
                }
                for l in 0..nb {
                    let mut num = Dual::c(0.0);
                    let mut den = Dual::c(1e-7);
                    for k in 0..nb {
                        let poxr = pi_o_chk[k].mul(p_xr_o[k]).scale(jn[k * nb + l]);
                        den = den.add(poxr);
                        num = num.add(poxr.scale(1.0 - w_mat[k * nb + l]));
                    }
                    let eq_i_xr = num.div(den);
                    let ev_r = mult_r.mul(eq_i_xr).sub(dr);
                    ci_vs_xr[l] = ev_r
                        .scale(beta_call)
                        .add(Dual::new(li[l][10 + a], dli_dw[l][10 + a]))
                        .sigmoid();
                }
                for k in 0..nb {
                    let p_ob = pi_o_bets[k][a];
                    let p_oc = pi_o_chk[k];
                    let co_r = co_vs_r[k];
                    let one_m_co = Dual::c(1.0).sub(co_r);
                    let p_co = p_call_o[k];
                    let p_xo = p_xr_o[k];
                    for l in 0..nb {
                        let wkl = w_mat[k * nb + l];
                        let call_ev = mult_b.scale(wkl).sub(ba);
                        let rc_ev = mult_r.scale(wkl).sub(ra);
                        let pay_o_vs_r = one_m_co.mul(neg_ba).add(co_r.mul(rc_ev));
                        let pay_a = p_fold_i[l]
                            .add(p_call_i[l].mul(call_ev))
                            .add(p_raise_i[l].mul(pay_o_vs_r));
                        let one_m_ci = Dual::c(1.0).sub(ci_vs_xr[l]);
                        let pay_xr = one_m_ci.mul(one_p_ba).add(ci_vs_xr[l].mul(rc_ev));
                        let pay_b = p_co.mul(call_ev).add(p_xo.mul(pay_xr));
                        let term = p_ob.mul(pay_a).add(p_oc.mul(pi_i_bets[l][a]).mul(pay_b));
                        g_mat[k * nb + l] = g_mat[k * nb + l].add(term);
                    }
                }
            }
            for k in 0..nb {
                let mut acc_v = 0.0f32;
                let mut acc_d = 0.0f32;
                for l in 0..nb {
                    let jg = jn[k * nb + l] * g_scale;
                    let gv = jg * (g_mat[k * nb + l].v - w_mat[k * nb + l]);
                    let gd = jg * g_mat[k * nb + l].d;
                    acc_v += gv;
                    acc_d += gd;
                    g_bin_i[l] -= gv;
                    dg_bin_i[l] -= gd;
                }
                if jn_row[k] > 0.0 {
                    g_bin_o[k] = acc_v / jn_row[k];
                    dg_bin_o[k] = acc_d / jn_row[k];
                }
            }
            for l in 0..nb {
                if jn_col[l] > 0.0 {
                    g_bin_i[l] /= jn_col[l];
                    dg_bin_i[l] /= jn_col[l];
                }
            }
        }

        let max_b = (be - 2) as f32;
        for (k, &eqv) in eq_o.iter().enumerate() {
            let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let fv = vol_o[k].clamp(0.0, 1.0);
            let gs = g_bin_o[b0] * (1.0 - fe) + g_bin_o[b0 + 1] * fe;
            let gd = g_bin_o[be + b0] * (1.0 - fe) + g_bin_o[be + b0 + 1] * fe;
            out_oop[k] += gs * (1.0 - fv) + gd * fv;
            if let Some(dp) = dout_oop.as_deref_mut() {
                let dgs = dg_bin_o[b0] * (1.0 - fe) + dg_bin_o[b0 + 1] * fe;
                let dgd = dg_bin_o[be + b0] * (1.0 - fe) + dg_bin_o[be + b0 + 1] * fe;
                dp[k] += dgs * (1.0 - fv) + dgd * fv;
            }
        }
        for (k, &eqv) in eq_i.iter().enumerate() {
            let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let fv = vol_i[k].clamp(0.0, 1.0);
            let gs = g_bin_i[b0] * (1.0 - fe) + g_bin_i[b0 + 1] * fe;
            let gd = g_bin_i[be + b0] * (1.0 - fe) + g_bin_i[be + b0 + 1] * fe;
            out_ip[k] += gs * (1.0 - fv) + gd * fv;
            if let Some(dp) = dout_ip.as_deref_mut() {
                let dgs = dg_bin_i[b0] * (1.0 - fe) + dg_bin_i[b0 + 1] * fe;
                let dgd = dg_bin_i[be + b0] * (1.0 - fe) + dg_bin_i[be + b0 + 1] * fe;
                dp[k] += dgs * (1.0 - fv) + dgd * fv;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum ValueNetBackend {
    FlatV1(ValueNetModel),
    EquitySetV2(EquitySetValueNetModel),
    TwoRoundDeepSetV3(TwoRoundDeepSetValueNetModel),
    BlockerAttnV4(BlockerAttnValueNetModel),
    EquityGridDominanceV5(EquityGridDominanceModel),
    TokenWideV17(Box<crate::value_net_v17::TokenWideValueNetModel>),
}

/// `pokedr_core::LeafValueEvaluator` backed by a trained `.pdrvn` Value Network (`PDRVN001`..`PDRVN005`)
/// with exact structural zero-sum projection and sharded OOP/IP pair caching (halving forward passes).
#[derive(Debug)]
pub struct ValueNetLeafEvaluator {
    backend: ValueNetBackend,
    cache: Vec<Mutex<HashMap<(u64, u64), CachedLeafPred>>>,
}

impl ValueNetLeafEvaluator {
    pub fn new(model: ValueNetModel) -> Self {
        Self::from_backend(ValueNetBackend::FlatV1(model))
    }

    pub fn new_v2(model: EquitySetValueNetModel) -> Self {
        Self::from_backend(ValueNetBackend::EquitySetV2(model))
    }

    pub fn new_v3(model: TwoRoundDeepSetValueNetModel) -> Self {
        Self::from_backend(ValueNetBackend::TwoRoundDeepSetV3(model))
    }

    pub fn new_v4(model: BlockerAttnValueNetModel) -> Self {
        Self::from_backend(ValueNetBackend::BlockerAttnV4(model))
    }

    pub fn new_v5(model: EquityGridDominanceModel) -> Self {
        Self::from_backend(ValueNetBackend::EquityGridDominanceV5(model))
    }

    pub fn new_v17(model: crate::value_net_v17::TokenWideValueNetModel) -> Self {
        Self::from_backend(ValueNetBackend::TokenWideV17(Box::new(model)))
    }

    pub fn from_backend(backend: ValueNetBackend) -> Self {
        let cache = (0..LEAF_CACHE_SHARDS)
            .map(|_| Mutex::new(HashMap::with_capacity(64)))
            .collect();
        Self { backend, cache }
    }

    pub fn street_tag(&self) -> u32 {
        match &self.backend {
            ValueNetBackend::FlatV1(m) => m.street_tag,
            ValueNetBackend::EquitySetV2(m) => m.street_tag,
            ValueNetBackend::TwoRoundDeepSetV3(m) => m.street_tag,
            ValueNetBackend::BlockerAttnV4(m) => m.street_tag,
            ValueNetBackend::EquityGridDominanceV5(m) => m.street_tag,
            ValueNetBackend::TokenWideV17(m) => m.street_tag,
        }
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let mut reader = BufReader::new(file);
        let mut magic = [0u8; 8];
        reader
            .read_exact(&mut magic)
            .map_err(|e| format!("failed to read pdrvn magic: {e}"))?;
        if &magic == PDRVN_MAGIC {
            drop(reader);
            Ok(Self::new(ValueNetModel::load_file(path)?))
        } else {
            Self::load_after_magic(&magic, &mut reader)
        }
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut reader = std::io::Cursor::new(bytes);
        let mut magic = [0u8; 8];
        reader
            .read_exact(&mut magic)
            .map_err(|e| format!("failed to read pdrvn magic: {e}"))?;
        if &magic == PDRVN_MAGIC {
            Ok(Self::new(ValueNetModel::load_bytes(bytes)?))
        } else {
            Self::load_after_magic(&magic, &mut reader)
        }
    }

    fn load_after_magic(magic: &[u8; 8], reader: &mut impl Read) -> Result<Self, String> {
        if magic == PDRVN2_MAGIC {
            let model = EquitySetValueNetModel::read_after_magic(reader)?;
            Ok(Self::new_v2(model))
        } else if magic == PDRVN3_MAGIC {
            let model = TwoRoundDeepSetValueNetModel::read_after_magic(reader)?;
            Ok(Self::new_v3(model))
        } else if magic == PDRVN4_MAGIC {
            let model = BlockerAttnValueNetModel::read_after_magic(reader)?;
            Ok(Self::new_v4(model))
        } else if magic == PDRVN5_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN6_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v6(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN7_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v7(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN8_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v8(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN9_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v9(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN10_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v10(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN11_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v11(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN12_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v12(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN13_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v13(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN14_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v14(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN15_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v15(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == PDRVN16_MAGIC {
            let model = EquityGridDominanceModel::read_after_magic_v16(reader)?;
            Ok(Self::new_v5(model))
        } else if magic == crate::value_net_v17::PDRVN17_MAGIC {
            let model = crate::value_net_v17::TokenWideValueNetModel::read_after_magic(reader)?;
            Ok(Self::new_v17(model))
        } else if magic == PDRVNQ_MAGIC {
            let mut hdr = [0u8; 9];
            reader
                .read_exact(&mut hdr)
                .map_err(|e| format!("failed to read PDRVNQ01 header: {e}"))?;
            let codec = WeightCodec::from_u8(hdr[0])?;
            let inner = &hdr[1..9];
            if inner == crate::value_net_v17::PDRVN17_MAGIC {
                let model = crate::value_net_v17::TokenWideValueNetModel::read_after_magic_coded(
                    reader, codec,
                )?;
                Ok(Self::new_v17(model))
            } else {
                let mut chained = std::io::Cursor::new(hdr).chain(reader);
                let model = EquityGridDominanceModel::read_quantized_after_magic(&mut chained)?;
                Ok(Self::new_v5(model))
            }
        } else {
            Err(format!("unknown .pdrvn magic: {magic:?}"))
        }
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
        let file = File::create(path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
        let mut writer = BufWriter::new(file);
        match &self.backend {
            ValueNetBackend::EquityGridDominanceV5(model) => {
                model.write_quantized_to(&mut writer, codec)?;
            }
            ValueNetBackend::TokenWideV17(model) => {
                model.write_quantized_to(&mut writer, codec)?;
            }
            _ => {
                return Err(
                    "quantized export (PDRVNQ01) is supported for EquityGridDominanceV5 (PDRVN005..010) models"
                        .to_string(),
                );
            }
        }
        writer
            .flush()
            .map_err(|e| format!("failed to flush {}: {e}", path.as_ref().display()))
    }
}

impl LeafValueEvaluator for ValueNetLeafEvaluator {
    fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String> {
        match ctx.update_player {
            Player::Oop => self.evaluate_leaf_inner(ctx, None, Some(out), None),
            Player::Ip => self.evaluate_leaf_inner(ctx, None, None, Some(out)),
        }
    }

    fn evaluate_leaf_both(
        &self,
        ctx: &LeafEvalContext<'_>,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        self.evaluate_leaf_inner(ctx, None, Some(out_oop), Some(out_ip))
    }

    fn supports_utility_curve(&self) -> bool {
        matches!(
            &self.backend,
            ValueNetBackend::EquityGridDominanceV5(model)
                if model.tourney.is_some() || model.tourney_v16.is_some()
        )
    }

    fn evaluate_leaf_with_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &LeafUtilityCurve,
        out: &mut [f32],
    ) -> Result<(), String> {
        match ctx.update_player {
            Player::Oop => self.evaluate_leaf_inner_both_curves(ctx, Some(curve), None, Some(out), None),
            Player::Ip => self.evaluate_leaf_inner_both_curves(ctx, Some(curve), None, None, Some(out)),
        }
    }

    fn evaluate_leaf_both_with_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &LeafUtilityCurve,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        self.evaluate_leaf_inner_both_curves(ctx, Some(curve), None, Some(out_oop), Some(out_ip))
    }

    fn supports_hu_utility_curve(&self) -> bool {
        matches!(
            &self.backend,
            ValueNetBackend::EquityGridDominanceV5(model) if model.tourney_v16.is_some()
        )
    }

    fn evaluate_leaf_with_hu_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &HuUtilityCurve,
        out: &mut [f32],
    ) -> Result<(), String> {
        match ctx.update_player {
            Player::Oop => self.evaluate_leaf_inner_both_curves(ctx, None, Some(curve), Some(out), None),
            Player::Ip => self.evaluate_leaf_inner_both_curves(ctx, None, Some(curve), None, Some(out)),
        }
    }

    fn evaluate_leaf_both_with_hu_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &HuUtilityCurve,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        self.evaluate_leaf_inner_both_curves(ctx, None, Some(curve), Some(out_oop), Some(out_ip))
    }
}

impl ValueNetLeafEvaluator {
    fn evaluate_leaf_inner(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve_opt: Option<&LeafUtilityCurve>,
        out_oop: Option<&mut [f32]>,
        out_ip: Option<&mut [f32]>,
    ) -> Result<(), String> {
        self.evaluate_leaf_inner_both_curves(ctx, curve_opt, None, out_oop, out_ip)
    }

    fn evaluate_leaf_inner_both_curves(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve_opt: Option<&LeafUtilityCurve>,
        hu_curve_opt: Option<&HuUtilityCurve>,
        out_oop: Option<&mut [f32]>,
        out_ip: Option<&mut [f32]>,
    ) -> Result<(), String> {
        static ISO_DISABLED: OnceLock<bool> = OnceLock::new();
        let allow_iso = !*ISO_DISABLED
            .get_or_init(|| std::env::var_os("POKEDR_DISABLE_ISO_LEAF").is_some());
        self.evaluate_leaf_inner_ex_with_curves(
            ctx,
            curve_opt,
            hu_curve_opt,
            out_oop,
            out_ip,
            allow_iso,
        )
    }

    #[cfg(test)]
    pub(crate) fn evaluate_leaf_inner_ex(
        &self,
        ctx: &LeafEvalContext<'_>,
        out_oop: Option<&mut [f32]>,
        out_ip: Option<&mut [f32]>,
        allow_iso: bool,
    ) -> Result<(), String> {
        self.evaluate_leaf_inner_ex_with_curves(ctx, None, None, out_oop, out_ip, allow_iso)
    }

    pub(crate) fn evaluate_leaf_inner_ex_with_curves(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve_opt: Option<&LeafUtilityCurve>,
        hu_curve_opt: Option<&HuUtilityCurve>,
        mut out_oop: Option<&mut [f32]>,
        mut out_ip: Option<&mut [f32]>,
        allow_iso: bool,
    ) -> Result<(), String> {
        let auto_rake_hu: Option<HuUtilityCurve> =
            if hu_curve_opt.is_none() && curve_opt.is_none() && ctx.rake.is_raked() && self.supports_hu_utility_curve() {
                Some(HuUtilityCurve::from_rake(
                    ctx.rake,
                    ctx.pot,
                    ctx.oop_stack,
                    ctx.ip_stack,
                    ctx.oop_total_commit,
                    ctx.ip_total_commit,
                ))
            } else {
                None
            };
        let auto_rake_curve: Option<LeafUtilityCurve> =
            if hu_curve_opt.is_none() && auto_rake_hu.is_none() && curve_opt.is_none() && ctx.rake.is_raked() {
                if self.supports_utility_curve() {
                    Some(LeafUtilityCurve::from_rake(
                        ctx.rake,
                        ctx.pot,
                        ctx.oop_stack,
                        ctx.ip_stack,
                        ctx.oop_total_commit,
                        ctx.ip_total_commit,
                    ))
                } else {
                    return Err(format!(
                        "ValueNetLeafEvaluator does not support non-zero rake (rate={}, cap={}); use exact DepthLimit::None or a PDRVN015/016-Tourney ValueNet",
                        ctx.rake.rate, ctx.rake.cap
                    ));
                }
            } else {
                None
            };
        let active_hu_curve: Option<&HuUtilityCurve> = hu_curve_opt
            .or(auto_rake_hu.as_ref())
            .filter(|c| !c.is_chipev);
        let active_curve: Option<&LeafUtilityCurve> = if active_hu_curve.is_some() {
            None
        } else {
            curve_opt.or(auto_rake_curve.as_ref()).filter(|c| !c.is_chipev)
        };
        if active_hu_curve.is_some() && !self.supports_hu_utility_curve() {
            return Err(
                "non-ChipEV HuUtilityCurve evaluation requires a PDRVN016-ICM ValueNet".to_string(),
            );
        }
        if active_curve.is_some() && !self.supports_utility_curve() {
            return Err(
                "non-ChipEV LeafUtilityCurve evaluation requires a PDRVN015-Tourney ValueNet"
                    .to_string(),
            );
        }
        if let Some(o) = out_oop.as_deref_mut() {
            o.fill(0.0);
        }
        if let Some(o) = out_ip.as_deref_mut() {
            o.fill(0.0);
        }
        // Handle BestResponse/Profile evaluation where `own_reach` may be empty by falling back to initial weights.
        let oop_slice_len = ctx.oop_combos.len();
        let ip_slice_len = ctx.ip_combos.len();
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut oop_card_sum = [0.0f32; 52];
        let mut ip_card_sum = [0.0f32; 52];

        let mut oop_sum = 0.0f32;
        for (i, cw) in ctx.oop_combos.iter().enumerate() {
            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                continue;
            }
            let r = if ctx.oop_reach.len() == oop_slice_len {
                ctx.oop_reach[i]
            } else {
                cw.weight
            };
            if r > 0.0 {
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    oop_norm[idx] = r;
                    oop_sum += r;
                }
            }
        }
        let mut ip_sum = 0.0f32;
        for (j, cw) in ctx.ip_combos.iter().enumerate() {
            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                continue;
            }
            let r = if ctx.ip_reach.len() == ip_slice_len {
                ctx.ip_reach[j]
            } else {
                cw.weight
            };
            if r > 0.0 {
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    ip_norm[idx] = r;
                    ip_sum += r;
                }
            }
        }

        // Only return 0 CFV when the *opponent* has zero reach to this leaf.
        // If `update_player` has zero reach (an off-equilibrium action branch in DCFR+),
        // CFR STILL requires true counterfactual values against the opponent's live range!
        let write_oop = out_oop.is_some() && ip_sum > 1e-12;
        let write_ip = out_ip.is_some() && oop_sum > 1e-12;
        if !write_oop && !write_ip {
            return Ok(());
        }
        let both_requested = write_oop && write_ip;
        if oop_sum <= 1e-12 {
            for cw in ctx.oop_combos {
                if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                    continue;
                }
                if cw.weight > 0.0 {
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        oop_norm[idx] = cw.weight;
                        oop_sum += cw.weight;
                    }
                }
            }
            if oop_sum <= 1e-12 {
                return Ok(());
            }
        }
        if ip_sum <= 1e-12 {
            for cw in ctx.ip_combos {
                if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                    continue;
                }
                if cw.weight > 0.0 {
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        ip_norm[idx] = cw.weight;
                        ip_sum += cw.weight;
                    }
                }
            }
            if ip_sum <= 1e-12 {
                return Ok(());
            }
        }
        let inv_oop = 1.0 / oop_sum;
        let inv_ip = 1.0 / ip_sum;
        for cw in ctx.oop_combos {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let v = oop_norm[idx] * inv_oop;
                oop_norm[idx] = v;
                if v > 0.0 {
                    oop_card_sum[cw.first.index()] += v;
                    oop_card_sum[cw.second.index()] += v;
                }
            }
        }
        for cw in ctx.ip_combos {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let v = ip_norm[idx] * inv_ip;
                ip_norm[idx] = v;
                if v > 0.0 {
                    ip_card_sum[cw.first.index()] += v;
                    ip_card_sum[cw.second.index()] += v;
                }
            }
        }

        let eff_stack = ctx.oop_stack.min(ctx.ip_stack);
        let pot_f = ctx.pot as f32;
        let spr = eff_stack as f32 / pot_f.max(1.0);
        let use_cache = !both_requested && active_curve.is_none() && active_hu_curve.is_none();
        let cache_key = if !use_cache {
            (0u64, 0u64)
        } else {
            leaf_pbs_hash128(
                ctx.board,
                ctx.pot,
                eff_stack,
                ctx.can_donk,
                ctx.oop_combos,
                ctx.ip_combos,
                &oop_norm,
                &ip_norm,
            )
        };
        let shard_idx = (cache_key.0 as usize) & (LEAF_CACHE_SHARDS - 1);

        // Fast cache hit (used only in single-side / alternating / BestResponse calls;
        // simultaneous `evaluate_leaf_both` & non-ChipEV curve calls skip hashing & Mutex!)
        if use_cache {
            if let Ok(guard) = self.cache[shard_idx].lock() {
                if let Some(hit) = guard.get(&cache_key) {
                    if hit.pred_oop.len() == oop_slice_len && hit.pred_ip.len() == ip_slice_len {
                        if write_oop {
                            if let Some(out) = out_oop.as_deref_mut() {
                                write_projected_cfv_indexed(
                                    ctx.board,
                                    ctx.oop_combos,
                                    &hit.pred_oop,
                                    &ip_norm,
                                    &ip_card_sum,
                                    ip_sum,
                                    pot_f,
                                    spr,
                                    ctx.oop_total_commit as f32,
                                    hit.shift,
                                    out,
                                );
                            }
                        }
                        if write_ip {
                            if let Some(out) = out_ip.as_deref_mut() {
                                write_projected_cfv_indexed(
                                    ctx.board,
                                    ctx.ip_combos,
                                    &hit.pred_ip,
                                    &oop_norm,
                                    &oop_card_sum,
                                    oop_sum,
                                    pot_f,
                                    spr,
                                    ctx.ip_total_commit as f32,
                                    hit.shift,
                                    out,
                                );
                            }
                        }
                        return Ok(());
                    }
                }
            }
        }

        let mut pred_oop = vec![0.0f32; oop_slice_len];
        let mut pred_ip = vec![0.0f32; ip_slice_len];
        let mut total_pair_mass = 0.0f32;
        let mut ev_oop = 0.0f32;
        let mut ev_ip = 0.0f32;
        let mut tourney_target_sum = 0.5f32;

        match &self.backend {
            ValueNetBackend::FlatV1(model) => {
                let input = encode_pbs_input(ctx.board, ctx.pot, eff_stack, &oop_norm, &ip_norm);
                let mut hidden = vec![0.0f32; model.hidden_dim];
                model.forward_trunk(&input, &mut hidden);

                for (i, cw) in ctx.oop_combos.iter().enumerate() {
                    if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                        continue;
                    }
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        let p = model.project_out_row(&hidden, idx);
                        pred_oop[i] = p;
                        let r_h = oop_norm[idx];
                        if r_h > 0.0 {
                            let m_ip = (1.0
                                - ip_card_sum[cw.first.index()]
                                - ip_card_sum[cw.second.index()]
                                + ip_norm[idx])
                                .max(0.0);
                            total_pair_mass += r_h * m_ip;
                            ev_oop += r_h * m_ip * p;
                        }
                    }
                }
                for (j, cw) in ctx.ip_combos.iter().enumerate() {
                    if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                        continue;
                    }
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        let p = model.project_out_row(&hidden, NUM_PRIVATE_COMBOS + idx);
                        pred_ip[j] = p;
                        let r_v = ip_norm[idx];
                        if r_v > 0.0 {
                            let m_oop = (1.0
                                - oop_card_sum[cw.first.index()]
                                - oop_card_sum[cw.second.index()]
                                + oop_norm[idx])
                                .max(0.0);
                            ev_ip += r_v * m_oop * p;
                        }
                    }
                }
            }
            ValueNetBackend::EquitySetV2(model) => {
                let eq_feat = compute_exact_equity_features_for_combos(
                    ctx.board,
                    &oop_norm,
                    &ip_norm,
                    Some((ctx.oop_combos, ctx.ip_combos)),
                )?;
                let oop_stats =
                    OpponentRemovalStats::from_range(ctx.oop_combos, &oop_norm, &eq_feat.eq_oop);
                let ip_stats =
                    OpponentRemovalStats::from_range(ctx.ip_combos, &ip_norm, &eq_feat.eq_ip);
                let (g_in, pm) = encode_eqv2_global(
                    ctx.board.cards().len(),
                    ctx.pot,
                    eff_stack,
                    ctx.oop_combos,
                    ctx.ip_combos,
                    &oop_norm,
                    &ip_norm,
                    &eq_feat,
                    &oop_stats,
                    &ip_stats,
                );
                total_pair_mass = pm;
                if total_pair_mass <= 1e-12 {
                    return Ok(());
                }
                let spr_feat = g_in[47];
                VNET2_SCRATCH.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let EqV2Scratch {
                        g_state,
                        g_buf1,
                        g_buf2,
                        g_ctx,
                        g_emb,
                        c_state,
                        c_buf1,
                        c_buf2,
                        oop_pos,
                        oop_feats,
                        ip_pos,
                        ip_feats,
                        oop_deltas,
                        ip_deltas,
                        ..
                    } = &mut *guard;

                    model.forward_global_emb_into(&g_in, g_state, g_buf1, g_buf2, g_ctx, g_emb);

                    oop_pos.clear();
                    oop_feats.clear();
                    for (i, cw) in ctx.oop_combos.iter().enumerate() {
                        if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                            continue;
                        }
                        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                            oop_pos.push((i, idx));
                            oop_feats.push(encode_eqv2_combo(
                                cw.first,
                                cw.second,
                                idx,
                                false,
                                spr_feat,
                                &oop_norm,
                                &ip_norm,
                                &eq_feat.eq_oop,
                                &eq_feat.eq_ip,
                                &eq_feat.std_oop,
                                &eq_feat.nut_oop,
                                &ip_stats,
                            ));
                        }
                    }

                    ip_pos.clear();
                    ip_feats.clear();
                    for (j, cw) in ctx.ip_combos.iter().enumerate() {
                        if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                            continue;
                        }
                        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                            ip_pos.push((j, idx));
                            ip_feats.push(encode_eqv2_combo(
                                cw.first,
                                cw.second,
                                idx,
                                true,
                                spr_feat,
                                &ip_norm,
                                &oop_norm,
                                &eq_feat.eq_ip,
                                &eq_feat.eq_oop,
                                &eq_feat.std_ip,
                                &eq_feat.nut_ip,
                                &oop_stats,
                            ));
                        }
                    }

                    oop_deltas.resize(oop_feats.len(), 0.0);
                    ip_deltas.resize(ip_feats.len(), 0.0);
                    model.forward_combos_batched_with_scratch(
                        g_emb,
                        oop_feats,
                        oop_deltas,
                        c_state,
                        c_buf1,
                        c_buf2,
                    );
                    model.forward_combos_batched_with_scratch(
                        g_emb,
                        ip_feats,
                        ip_deltas,
                        c_state,
                        c_buf1,
                        c_buf2,
                    );

                    for (k, &(i, idx)) in oop_pos.iter().enumerate() {
                        let p = eq_feat.eq_oop[idx] + oop_deltas[k];
                        pred_oop[i] = p;
                        let r_h = oop_norm[idx];
                        if r_h > 0.0 {
                            let m_ip = oop_feats[k][5];
                            ev_oop += r_h * m_ip * p;
                        }
                    }
                    for (k, &(j, idx)) in ip_pos.iter().enumerate() {
                        let p = eq_feat.eq_ip[idx] + ip_deltas[k];
                        pred_ip[j] = p;
                        let r_v = ip_norm[idx];
                        if r_v > 0.0 {
                            let m_oop = ip_feats[k][5];
                            ev_ip += r_v * m_oop * p;
                        }
                    }
                });
            }
            ValueNetBackend::TwoRoundDeepSetV3(model) => {
                let eq_feat = compute_exact_equity_features_for_combos(
                    ctx.board,
                    &oop_norm,
                    &ip_norm,
                    Some((ctx.oop_combos, ctx.ip_combos)),
                )?;
                let oop_stats =
                    OpponentRemovalStats::from_range(ctx.oop_combos, &oop_norm, &eq_feat.eq_oop);
                let ip_stats =
                    OpponentRemovalStats::from_range(ctx.ip_combos, &ip_norm, &eq_feat.eq_ip);
                let (g_in, pm) = encode_eqv2_global(
                    ctx.board.cards().len(),
                    ctx.pot,
                    eff_stack,
                    ctx.oop_combos,
                    ctx.ip_combos,
                    &oop_norm,
                    &ip_norm,
                    &eq_feat,
                    &oop_stats,
                    &ip_stats,
                );
                total_pair_mass = pm;
                if total_pair_mass <= 1e-12 {
                    return Ok(());
                }
                let spr_feat = g_in[47];
                let ch = model.combo_h;
                VNET2_SCRATCH.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let EqV2Scratch {
                        g_state,
                        g_buf1,
                        g_buf2,
                        g_ctx,
                        g_emb,
                        c_state,
                        c_buf1,
                        c_buf2,
                        oop_pos,
                        oop_feats,
                        ip_pos,
                        ip_feats,
                        oop_deltas,
                        ip_deltas,
                        c1_oop,
                        c1_ip,
                        pool_in,
                        pool_ln,
                        pool_h,
                        pool_ctx,
                    } = &mut *guard;

                    model.forward_global_emb_into(&g_in, g_state, g_buf1, g_buf2, g_ctx, g_emb);

                    oop_pos.clear();
                    oop_feats.clear();
                    for (i, cw) in ctx.oop_combos.iter().enumerate() {
                        if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                            continue;
                        }
                        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                            oop_pos.push((i, idx));
                            oop_feats.push(encode_eqv2_combo(
                                cw.first,
                                cw.second,
                                idx,
                                false,
                                spr_feat,
                                &oop_norm,
                                &ip_norm,
                                &eq_feat.eq_oop,
                                &eq_feat.eq_ip,
                                &eq_feat.std_oop,
                                &eq_feat.nut_oop,
                                &ip_stats,
                            ));
                        }
                    }

                    ip_pos.clear();
                    ip_feats.clear();
                    for (j, cw) in ctx.ip_combos.iter().enumerate() {
                        if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                            continue;
                        }
                        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                            ip_pos.push((j, idx));
                            ip_feats.push(encode_eqv2_combo(
                                cw.first,
                                cw.second,
                                idx,
                                true,
                                spr_feat,
                                &ip_norm,
                                &oop_norm,
                                &eq_feat.eq_ip,
                                &eq_feat.eq_oop,
                                &eq_feat.std_ip,
                                &eq_feat.nut_ip,
                                &oop_stats,
                            ));
                        }
                    }

                    // Round 1 per-combo embeddings
                    model.forward_round1_into(g_emb, oop_feats, c1_oop, c_state, c_buf1, c_buf2);
                    model.forward_round1_into(g_emb, ip_feats, c1_ip, c_state, c_buf1, c_buf2);

                    // Exact reach-weighted Cross-Range DeepSet pooling: [mo, mi, so, si]
                    pool_in.clear();
                    pool_in.resize(ch * 4, 0.0);
                    let mut wo_sum = 0.0f32;
                    for (k, &(_, idx)) in oop_pos.iter().enumerate() {
                        let w = oop_norm[idx] * oop_feats[k][5];
                        if w > 0.0 {
                            wo_sum += w;
                            let emb = &c1_oop[k * ch..(k + 1) * ch];
                            for d in 0..ch {
                                pool_in[d] += w * emb[d];
                            }
                        }
                    }
                    let inv_wo = 1.0 / wo_sum.max(1e-8);
                    for d in 0..ch {
                        pool_in[d] *= inv_wo;
                    }
                    let mut wi_sum = 0.0f32;
                    for (k, &(_, idx)) in ip_pos.iter().enumerate() {
                        let w = ip_norm[idx] * ip_feats[k][5];
                        if w > 0.0 {
                            wi_sum += w;
                            let emb = &c1_ip[k * ch..(k + 1) * ch];
                            for d in 0..ch {
                                pool_in[ch + d] += w * emb[d];
                            }
                        }
                    }
                    let inv_wi = 1.0 / wi_sum.max(1e-8);
                    for d in 0..ch {
                        pool_in[ch + d] *= inv_wi;
                    }
                    for (k, &(_, idx)) in oop_pos.iter().enumerate() {
                        let w = oop_norm[idx] * oop_feats[k][5] * inv_wo;
                        if w > 0.0 {
                            let emb = &c1_oop[k * ch..(k + 1) * ch];
                            for d in 0..ch {
                                let diff = emb[d] - pool_in[d];
                                pool_in[2 * ch + d] += w * diff * diff;
                            }
                        }
                    }
                    for d in 0..ch {
                        pool_in[2 * ch + d] = (pool_in[2 * ch + d] + 1e-6).sqrt();
                    }
                    for (k, &(_, idx)) in ip_pos.iter().enumerate() {
                        let w = ip_norm[idx] * ip_feats[k][5] * inv_wi;
                        if w > 0.0 {
                            let emb = &c1_ip[k * ch..(k + 1) * ch];
                            for d in 0..ch {
                                let diff = emb[d] - pool_in[ch + d];
                                pool_in[3 * ch + d] += w * diff * diff;
                            }
                        }
                    }
                    for d in 0..ch {
                        pool_in[3 * ch + d] = (pool_in[3 * ch + d] + 1e-6).sqrt();
                    }

                    pool_ln.resize(ch * 4, 0.0);
                    pool_h.resize(ch, 0.0);
                    pool_ctx.resize(ch, 0.0);
                    layer_norm_into(&model.pool_norm, pool_in, pool_ln);
                    linear_forward(&model.pool_fc1, pool_ln, pool_h);
                    silu_inplace(pool_h);
                    linear_forward(&model.pool_fc2, pool_h, pool_ctx);

                    // Round 2 cross-range conditioned decoding
                    oop_deltas.resize(oop_feats.len(), 0.0);
                    ip_deltas.resize(ip_feats.len(), 0.0);
                    model.forward_round2_into(
                        c1_oop,
                        oop_feats.len(),
                        pool_ctx,
                        oop_deltas,
                        c_state,
                        c_buf1,
                        c_buf2,
                    );
                    model.forward_round2_into(
                        c1_ip,
                        ip_feats.len(),
                        pool_ctx,
                        ip_deltas,
                        c_state,
                        c_buf1,
                        c_buf2,
                    );

                    for (k, &(i, idx)) in oop_pos.iter().enumerate() {
                        let p = eq_feat.eq_oop[idx] + oop_deltas[k];
                        pred_oop[i] = p;
                        let r_h = oop_norm[idx];
                        if r_h > 0.0 {
                            let m_ip = oop_feats[k][5];
                            ev_oop += r_h * m_ip * p;
                        }
                    }
                    for (k, &(j, idx)) in ip_pos.iter().enumerate() {
                        let p = eq_feat.eq_ip[idx] + ip_deltas[k];
                        pred_ip[j] = p;
                        let r_v = ip_norm[idx];
                        if r_v > 0.0 {
                            let m_oop = ip_feats[k][5];
                            ev_ip += r_v * m_oop * p;
                        }
                    }
                });
            }
            ValueNetBackend::BlockerAttnV4(model) => {
                let eq_feat = compute_exact_equity_features_for_combos(
                    ctx.board,
                    &oop_norm,
                    &ip_norm,
                    Some((ctx.oop_combos, ctx.ip_combos)),
                )?;
                let oop_stats =
                    OpponentRemovalStats::from_range(ctx.oop_combos, &oop_norm, &eq_feat.eq_oop);
                let ip_stats =
                    OpponentRemovalStats::from_range(ctx.ip_combos, &ip_norm, &eq_feat.eq_ip);
                let (g_in, pm) = encode_eqv2_global(
                    ctx.board.cards().len(),
                    ctx.pot,
                    eff_stack,
                    ctx.oop_combos,
                    ctx.ip_combos,
                    &oop_norm,
                    &ip_norm,
                    &eq_feat,
                    &oop_stats,
                    &ip_stats,
                );
                total_pair_mass = pm;
                if total_pair_mass <= 1e-12 {
                    return Ok(());
                }
                let spr_feat = g_in[47];
                let ch = model.combo_h;
                let kt = model.num_tokens;
                let n_tok = kt * 2;
                VNET2_SCRATCH.with(|cell2| {
                    VNET4_SCRATCH.with(|cell4| {
                        let mut g2 = cell2.borrow_mut();
                        let mut g4_guard = cell4.borrow_mut();
                        let g4 = &mut *g4_guard;
                        let EqV2Scratch {
                            g_state,
                            g_buf1,
                            g_buf2,
                            g_ctx,
                            g_emb,
                            c_state,
                            c_buf1,
                            c_buf2,
                            oop_pos,
                            oop_feats,
                            ip_pos,
                            ip_feats,
                            oop_deltas,
                            ip_deltas,
                            ..
                        } = &mut *g2;

                        model.forward_global_emb_into(&g_in, g_state, g_buf1, g_buf2, g_ctx, g_emb);

                        oop_pos.clear();
                        oop_feats.clear();
                        for (i, cw) in ctx.oop_combos.iter().enumerate() {
                            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                                continue;
                            }
                            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                                oop_pos.push((i, idx));
                                oop_feats.push(encode_eqv2_combo(
                                    cw.first,
                                    cw.second,
                                    idx,
                                    false,
                                    spr_feat,
                                    &oop_norm,
                                    &ip_norm,
                                    &eq_feat.eq_oop,
                                    &eq_feat.eq_ip,
                                    &eq_feat.std_oop,
                                    &eq_feat.nut_oop,
                                    &ip_stats,
                                ));
                            }
                        }

                        ip_pos.clear();
                        ip_feats.clear();
                        for (j, cw) in ctx.ip_combos.iter().enumerate() {
                            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                                continue;
                            }
                            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                                ip_pos.push((j, idx));
                                ip_feats.push(encode_eqv2_combo(
                                    cw.first,
                                    cw.second,
                                    idx,
                                    true,
                                    spr_feat,
                                    &ip_norm,
                                    &oop_norm,
                                    &eq_feat.eq_ip,
                                    &eq_feat.eq_oop,
                                    &eq_feat.std_ip,
                                    &eq_feat.nut_ip,
                                    &oop_stats,
                                ));
                            }
                        }

                        // Round-1 per-combo embeddings
                        model.forward_round1_into(
                            g_emb,
                            oop_feats,
                            &mut g4.c1_oop,
                            c_state,
                            c_buf1,
                            c_buf2,
                        );
                        model.forward_round1_into(
                            g_emb,
                            ip_feats,
                            &mut g4.c1_ip,
                            c_state,
                            c_buf1,
                            c_buf2,
                        );

                        // Exact 52-card blocker hypergraph messages
                        model.forward_blocker_hypergraph_into(
                            ctx.oop_combos,
                            oop_pos,
                            ctx.ip_combos,
                            ip_pos,
                            &ip_norm,
                            &g4.c1_ip,
                            &mut g4.ip_slot,
                            &mut g4.card_emb,
                            &mut g4.card_mass,
                            &mut g4.blk_oop,
                            c_state,
                            c_buf1,
                            c_buf2,
                        );
                        model.forward_blocker_hypergraph_into(
                            ctx.ip_combos,
                            ip_pos,
                            ctx.oop_combos,
                            oop_pos,
                            &oop_norm,
                            &g4.c1_oop,
                            &mut g4.oop_slot,
                            &mut g4.card_emb,
                            &mut g4.card_mass,
                            &mut g4.blk_ip,
                            c_state,
                            c_buf1,
                            c_buf2,
                        );

                        // Normalized reach weights for measure-consistent PMA
                        g4.wo.clear();
                        let mut wo_sum = 0.0f32;
                        for (k, &(_, idx)) in oop_pos.iter().enumerate() {
                            let w = oop_norm[idx] * oop_feats[k][5];
                            g4.wo.push(w);
                            wo_sum += w;
                        }
                        let inv_wo = 1.0 / wo_sum.max(1e-8);
                        for w in &mut g4.wo {
                            *w *= inv_wo;
                        }
                        g4.wi.clear();
                        let mut wi_sum = 0.0f32;
                        for (k, &(_, idx)) in ip_pos.iter().enumerate() {
                            let w = ip_norm[idx] * ip_feats[k][5];
                            g4.wi.push(w);
                            wi_sum += w;
                        }
                        let inv_wi = 1.0 / wi_sum.max(1e-8);
                        for w in &mut g4.wi {
                            *w *= inv_wi;
                        }

                        // PMA -> 2K range tokens -> 2K x 2K Cross-Range Transformer
                        g4.tokens.resize(n_tok * ch, 0.0);
                        model.forward_pma_side_into(
                            &model.pma_q_oop,
                            &g4.c1_oop,
                            &g4.wo,
                            &mut g4.tokens[..kt * ch],
                            &mut g4.pma_k,
                            &mut g4.pma_v,
                            &mut g4.pma_scores,
                            &mut g4.pma_tmp,
                            c_state,
                            c_buf1,
                            c_buf2,
                        );
                        model.forward_pma_side_into(
                            &model.pma_q_ip,
                            &g4.c1_ip,
                            &g4.wi,
                            &mut g4.tokens[kt * ch..n_tok * ch],
                            &mut g4.pma_k,
                            &mut g4.pma_v,
                            &mut g4.pma_scores,
                            &mut g4.pma_tmp,
                            c_state,
                            c_buf1,
                            c_buf2,
                        );
                        model.forward_token_transformer_into(
                            &mut g4.tokens,
                            n_tok,
                            &mut g4.tok_q,
                            &mut g4.tok_k,
                            &mut g4.tok_v,
                            &mut g4.tok_o,
                            c_state,
                            c_buf1,
                            c_buf2,
                            &mut g4.ffn_buf,
                        );
                        model.forward_xattn_kv_into(
                            &g4.tokens,
                            n_tok,
                            &mut g4.x_kt,
                            &mut g4.x_vt,
                            c_state,
                            c_buf1,
                            c_buf2,
                        );

                        // Fused Per-Combo Cross-Attention Readout + Blocker Fusion + Round-2 Decoder
                        oop_deltas.resize(oop_feats.len(), 0.0);
                        ip_deltas.resize(ip_feats.len(), 0.0);
                        model.forward_xattn_and_round2_into(
                            &g4.c1_oop,
                            &g4.blk_oop,
                            oop_feats.len(),
                            n_tok,
                            &g4.x_kt,
                            &g4.x_vt,
                            oop_deltas,
                            c_state,
                            c_buf1,
                            c_buf2,
                        );
                        model.forward_xattn_and_round2_into(
                            &g4.c1_ip,
                            &g4.blk_ip,
                            ip_feats.len(),
                            n_tok,
                            &g4.x_kt,
                            &g4.x_vt,
                            ip_deltas,
                            c_state,
                            c_buf1,
                            c_buf2,
                        );

                        for (k, &(i, idx)) in oop_pos.iter().enumerate() {
                            let p = eq_feat.eq_oop[idx] + oop_deltas[k];
                            pred_oop[i] = p;
                            let r_h = oop_norm[idx];
                            if r_h > 0.0 {
                                let m_ip = oop_feats[k][5];
                                ev_oop += r_h * m_ip * p;
                            }
                        }
                        for (k, &(j, idx)) in ip_pos.iter().enumerate() {
                            let p = eq_feat.eq_ip[idx] + ip_deltas[k];
                            pred_ip[j] = p;
                            let r_v = ip_norm[idx];
                            if r_v > 0.0 {
                                let m_oop = ip_feats[k][5];
                                ev_ip += r_v * m_oop * p;
                            }
                        }
                    });
                });
            }
            ValueNetBackend::EquityGridDominanceV5(model) => {
                let eq_feat = compute_exact_equity_features_for_combos_ex(
                    ctx.board,
                    &oop_norm,
                    &ip_norm,
                    Some((ctx.oop_combos, ctx.ip_combos)),
                    allow_iso,
                )?;
                let draw_table_opt = if model.has_draw_geom {
                    Some(cached_flop_draw_table(ctx.board))
                } else {
                    None
                };
                let (oop_stats, ip_stats) = if let Some(ref dt) = draw_table_opt {
                    (
                        OpponentRemovalStats::from_range_with_draw(
                            ctx.oop_combos,
                            &oop_norm,
                            &eq_feat.eq_oop,
                            &dt.omega_fd,
                        ),
                        OpponentRemovalStats::from_range_with_draw(
                            ctx.ip_combos,
                            &ip_norm,
                            &eq_feat.eq_ip,
                            &dt.omega_fd,
                        ),
                    )
                } else {
                    (
                        OpponentRemovalStats::from_range(ctx.oop_combos, &oop_norm, &eq_feat.eq_oop),
                        OpponentRemovalStats::from_range(ctx.ip_combos, &ip_norm, &eq_feat.eq_ip),
                    )
                };
                let (g_in, pm) = encode_eqv2_global(
                    ctx.board.cards().len(),
                    ctx.pot,
                    eff_stack,
                    ctx.oop_combos,
                    ctx.ip_combos,
                    &oop_norm,
                    &ip_norm,
                    &eq_feat,
                    &oop_stats,
                    &ip_stats,
                );
                total_pair_mass = pm;
                if total_pair_mass <= 1e-12 {
                    return Ok(());
                }
                let spr_feat = g_in[47];
                let orbit_plan = if allow_iso {
                    let plan = cached_leaf_orbit_plan(ctx.board, ctx.oop_combos, ctx.ip_combos);
                    if leaf_orbit_matches_norms(&plan, &oop_norm, &ip_norm) {
                        Some(plan)
                    } else {
                        None
                    }
                } else {
                    None
                };
                VNET2_SCRATCH.with(|cell2| {
                    VNET5_SCRATCH.with(|cell5| {
                        let mut g2 = cell2.borrow_mut();
                        let mut g5_guard = cell5.borrow_mut();
                        let g5 = &mut *g5_guard;
                        let EqV2Scratch {
                            g_state,
                            g_buf1,
                            g_buf2,
                            g_ctx,
                            g_emb,
                            c_state,
                            c_buf1,
                            c_buf2,
                            oop_pos,
                            oop_feats,
                            ip_pos,
                            ip_feats,
                            oop_deltas,
                            ip_deltas,
                            ..
                        } = &mut *g2;

                        let mut g_in_ext = [0.0f32; EQV2_GLOBAL_DIM_V14];
                        g_in_ext[..EQV2_GLOBAL_DIM].copy_from_slice(&g_in);
                        g_in_ext[EQV2_GLOBAL_DIM] = if ctx.can_donk { 1.0 } else { 0.0 };
                        if let Some(ref dt) = draw_table_opt {
                            g_in_ext[53] = dt.is_twotone;
                            g_in_ext[54] = dt.is_monotone;
                            g_in_ext[55] = dt.is_paired;
                            g_in_ext[56] = (oop_stats.tot_fd - ip_stats.tot_fd).clamp(-1.0, 1.0);
                        }
                        let combo_spr_feat = if model.is_smooth_spr && !model.full_spr_backbone {
                            g_in_ext[47] = 0.0;
                            g_in_ext[48] = 0.0;
                            0.0
                        } else {
                            spr_feat
                        };
                        let risk_v16 = active_hu_curve.and_then(|hc| {
                            model.tourney_v16.as_ref().map(|ta16| {
                                let r28 = hc.risk_global_28();
                                let ro28 = hc.risk_role_28(true);
                                let ri28 = hc.risk_role_28(false);
                                (hc, ta16, r28, ro28, ri28)
                            })
                        });
                        let risk_bundle = active_curve.and_then(|curve| {
                            model.tourney.as_ref().map(|ta| {
                                let r23 = curve.risk_global_23();
                                let ro22 = curve.risk_role_22(true);
                                let ri22 = curve.risk_role_22(false);
                                (curve, ta, r23, ro22, ri22)
                            })
                        });
                        let risk_g_slice: Option<&[f32]> = if let Some((_, _, ref r28, _, _)) = risk_v16 {
                            Some(r28.as_slice())
                        } else if let Some((_, _, ref r23, _, _)) = risk_bundle {
                            Some(r23.as_slice())
                        } else {
                            None
                        };
                        model.forward_global_ctx_with_risk_slice_into(
                            &g_in_ext[..model.global_in],
                            risk_g_slice,
                            g_state,
                            g_buf1,
                            g_buf2,
                            g_ctx,
                            g_emb,
                        );
                        g5.ctx_silu.clear();
                        g5.ctx_silu.extend_from_slice(g_ctx);
                        silu_inplace(&mut g5.ctx_silu);

                        oop_pos.clear();
                        oop_feats.clear();
                        g5.oop_feats_v14.clear();
                        g5.eq_o.clear();
                        g5.p_tie_o.clear();
                        g5.m_opp_o.clear();
                        ip_pos.clear();
                        ip_feats.clear();
                        g5.ip_feats_v14.clear();
                        g5.eq_i.clear();
                        g5.p_tie_i.clear();
                        g5.m_opp_i.clear();
                        if let Some(ref plan) = orbit_plan {
                            // Exact zero-approximation suit-orbit deduplication: evaluate per-combo
                            // features, MLP, AdaLN, blocker readout, dominance readout, and EQR head
                            // ONLY on canonical orbit representatives (~1.75x fewer on S_2, ~3.8x on S_3)!
                            oop_pos.extend_from_slice(&plan.oop_rep_pos);
                            ip_pos.extend_from_slice(&plan.ip_rep_pos);
                        } else {
                            for (i, cw) in ctx.oop_combos.iter().enumerate() {
                                if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                                    continue;
                                }
                                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                                    oop_pos.push((i, idx));
                                }
                            }
                            for (j, cw) in ctx.ip_combos.iter().enumerate() {
                                if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                                    continue;
                                }
                                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                                    ip_pos.push((j, idx));
                                }
                            }
                        }

                        if let Some(ref dt) = draw_table_opt {
                            for &(i, idx) in oop_pos.iter() {
                                let cw = ctx.oop_combos[i];
                                g5.eq_o.push(eq_feat.eq_oop[idx]);
                                g5.p_tie_o.push(eq_feat.p_tie_oop[idx]);
                                let f = encode_eqv2_combo_v14(
                                    cw.first,
                                    cw.second,
                                    idx,
                                    false,
                                    combo_spr_feat,
                                    &oop_norm,
                                    &ip_norm,
                                    &eq_feat.eq_oop,
                                    &eq_feat.eq_ip,
                                    &eq_feat.eq6_oop,
                                    &eq_feat.std_oop,
                                    &eq_feat.nut_oop,
                                    &ip_stats,
                                    dt,
                                );
                                g5.m_opp_o.push(f[5]);
                                g5.oop_feats_v14.push(f);
                            }
                            for &(j, idx) in ip_pos.iter() {
                                let cw = ctx.ip_combos[j];
                                g5.eq_i.push(eq_feat.eq_ip[idx]);
                                g5.p_tie_i.push(eq_feat.p_tie_ip[idx]);
                                let f = encode_eqv2_combo_v14(
                                    cw.first,
                                    cw.second,
                                    idx,
                                    true,
                                    combo_spr_feat,
                                    &ip_norm,
                                    &oop_norm,
                                    &eq_feat.eq_ip,
                                    &eq_feat.eq_oop,
                                    &eq_feat.eq6_ip,
                                    &eq_feat.std_ip,
                                    &eq_feat.nut_ip,
                                    &oop_stats,
                                    dt,
                                );
                                g5.m_opp_i.push(f[5]);
                                g5.ip_feats_v14.push(f);
                            }
                        } else {
                            for &(i, idx) in oop_pos.iter() {
                                let cw = ctx.oop_combos[i];
                                g5.eq_o.push(eq_feat.eq_oop[idx]);
                                g5.p_tie_o.push(eq_feat.p_tie_oop[idx]);
                                let f = encode_eqv2_combo(
                                    cw.first,
                                    cw.second,
                                    idx,
                                    false,
                                    combo_spr_feat,
                                    &oop_norm,
                                    &ip_norm,
                                    &eq_feat.eq_oop,
                                    &eq_feat.eq_ip,
                                    &eq_feat.std_oop,
                                    &eq_feat.nut_oop,
                                    &ip_stats,
                                );
                                g5.m_opp_o.push(f[5]);
                                oop_feats.push(f);
                            }
                            for &(j, idx) in ip_pos.iter() {
                                let cw = ctx.ip_combos[j];
                                g5.eq_i.push(eq_feat.eq_ip[idx]);
                                g5.p_tie_i.push(eq_feat.p_tie_ip[idx]);
                                let f = encode_eqv2_combo(
                                    cw.first,
                                    cw.second,
                                    idx,
                                    true,
                                    combo_spr_feat,
                                    &ip_norm,
                                    &oop_norm,
                                    &eq_feat.eq_ip,
                                    &eq_feat.eq_oop,
                                    &eq_feat.std_ip,
                                    &eq_feat.nut_ip,
                                    &oop_stats,
                                );
                                g5.m_opp_i.push(f[5]);
                                ip_feats.push(f);
                            }
                        }
                        let n_oop = oop_pos.len();
                        let n_ip = ip_pos.len();

                        g5.wo.clear();
                        let mut wo_sum = 0.0f32;
                        for (k, &(_, idx)) in oop_pos.iter().enumerate() {
                            let mult = orbit_plan.as_ref().map_or(1.0, |p| p.oop_rep_mult[k]);
                            let w = mult * oop_norm[idx] * g5.m_opp_o[k];
                            g5.wo.push(w);
                            wo_sum += w;
                        }
                        let inv_wo = 1.0 / wo_sum.max(1e-8);
                        for w in &mut g5.wo {
                            *w *= inv_wo;
                        }
                        g5.wi.clear();
                        let mut wi_sum = 0.0f32;
                        for (k, &(_, idx)) in ip_pos.iter().enumerate() {
                            let mult = orbit_plan.as_ref().map_or(1.0, |p| p.ip_rep_mult[k]);
                            let w = mult * ip_norm[idx] * g5.m_opp_i[k];
                            g5.wi.push(w);
                            wi_sum += w;
                        }
                        let inv_wi = 1.0 / wi_sum.max(1e-8);
                        for w in &mut g5.wi {
                            *w *= inv_wi;
                        }

                        let oop_full_slice: &[(usize, usize)] = orbit_plan
                            .as_deref()
                            .map_or(oop_pos.as_slice(), |p| p.oop_full_pos.as_slice());
                        let ip_full_slice: &[(usize, usize)] = orbit_plan
                            .as_deref()
                            .map_or(ip_pos.as_slice(), |p| p.ip_full_pos.as_slice());
                        let oop_to_rep_opt: Option<&[u16]> =
                            orbit_plan.as_deref().map(|p| p.oop_to_rep.as_slice());
                        let ip_to_rep_opt: Option<&[u16]> =
                            orbit_plan.as_deref().map(|p| p.ip_to_rep.as_slice());

                        // Optional PDRVN007 exact 52x8 blocker spectra & volatility coords
                        let (spec_o_opt, spec_i_opt, vol_o_opt, vol_i_opt) = if model.is_polar {
                            EquityGridDominanceModel::compute_blocker_spectrum_into_mapped(
                                ctx.oop_combos,
                                oop_pos,
                                ctx.ip_combos,
                                ip_full_slice,
                                ip_to_rep_opt,
                                &ip_norm,
                                &g5.eq_i,
                                &mut g5.ip_slot,
                                &mut g5.spec_oop,
                            );
                            EquityGridDominanceModel::compute_blocker_spectrum_into_mapped(
                                ctx.ip_combos,
                                ip_pos,
                                ctx.oop_combos,
                                oop_full_slice,
                                oop_to_rep_opt,
                                &oop_norm,
                                &g5.eq_o,
                                &mut g5.oop_slot,
                                &mut g5.spec_ip,
                            );
                            g5.vol_o.clear();
                            g5.vol_i.clear();
                            if model.has_draw_geom {
                                for f in g5.oop_feats_v14.iter() {
                                    g5.vol_o.push(((f[3] - 0.10) / 0.22).clamp(0.0, 1.0));
                                }
                                for f in g5.ip_feats_v14.iter() {
                                    g5.vol_i.push(((f[3] - 0.10) / 0.22).clamp(0.0, 1.0));
                                }
                            } else {
                                for f in oop_feats.iter() {
                                    g5.vol_o.push(((f[3] - 0.10) / 0.22).clamp(0.0, 1.0));
                                }
                                for f in ip_feats.iter() {
                                    g5.vol_i.push(((f[3] - 0.10) / 0.22).clamp(0.0, 1.0));
                                }
                            }
                            (
                                Some(g5.spec_oop.as_slice()),
                                Some(g5.spec_ip.as_slice()),
                                Some(g5.vol_o.as_slice()),
                                Some(g5.vol_i.as_slice()),
                            )
                        } else {
                            (None, None, None, None)
                        };

                        // Round-1 AdaLN combo encoder (+ zero-alloc V15/V16 Role-Ordered risk modulation)
                        if model.has_draw_geom {
                            let has_c1_risk = if let Some((_, ta16, _, ro28, ri28)) = &risk_v16 {
                                g5.risk_c1_o.resize(model.combo_h * 3, 0.0);
                                g5.risk_c1_i.resize(model.combo_h * 3, 0.0);
                                linear_forward(&ta16.c1_ada_risk, ro28, &mut g5.risk_c1_o);
                                linear_forward(&ta16.c1_ada_risk, ri28, &mut g5.risk_c1_i);
                                true
                            } else if let Some((_, ta, _, ro22, ri22)) = &risk_bundle {
                                g5.risk_c1_o.resize(model.combo_h * 3, 0.0);
                                g5.risk_c1_i.resize(model.combo_h * 3, 0.0);
                                linear_forward(&ta.c1_ada_risk, ro22, &mut g5.risk_c1_o);
                                linear_forward(&ta.c1_ada_risk, ri22, &mut g5.risk_c1_i);
                                true
                            } else {
                                false
                            };
                            model.forward_round1_adaln_v14_with_risk_into(
                                g_emb,
                                &g5.ctx_silu,
                                has_c1_risk.then_some(g5.risk_c1_o.as_slice()),
                                &g5.oop_feats_v14,
                                spec_o_opt,
                                &mut g5.c_oop,
                                &mut g5.ada_mod,
                                c_state,
                                c_buf1,
                                c_buf2,
                            );
                            model.forward_round1_adaln_v14_with_risk_into(
                                g_emb,
                                &g5.ctx_silu,
                                has_c1_risk.then_some(g5.risk_c1_i.as_slice()),
                                &g5.ip_feats_v14,
                                spec_i_opt,
                                &mut g5.c_ip,
                                &mut g5.ada_mod,
                                c_state,
                                c_buf1,
                                c_buf2,
                            );
                        } else {
                            model.forward_round1_adaln_into(
                                g_emb,
                                &g5.ctx_silu,
                                oop_feats,
                                spec_o_opt,
                                &mut g5.c_oop,
                                &mut g5.ada_mod,
                                c_state,
                                c_buf1,
                                c_buf2,
                            );
                            model.forward_round1_adaln_into(
                                g_emb,
                                &g5.ctx_silu,
                                ip_feats,
                                spec_i_opt,
                                &mut g5.c_ip,
                                &mut g5.ada_mod,
                                c_state,
                                c_buf1,
                                c_buf2,
                            );
                        }

                        // Stacked rounds of (Split-Card Blocker + 32-Bin Equity Dominance + AdaLN Decoder)
                        let t_mult = if model.is_smooth_spr {
                            model.spr_basis_raw.len()
                        } else {
                            1
                        };
                        g5.t_oop.clear();
                        g5.t_oop.resize(n_oop * t_mult, 0.0);
                        g5.t_ip.clear();
                        g5.t_ip.resize(n_ip * t_mult, 0.0);
                        let use_legal_pair = model.diff_game.as_ref().is_some_and(|gh| gh.is_legal_raise);
                        if use_legal_pair {
                            model.compute_legal_bin_pair_mass_into_mapped(
                                ctx.oop_combos,
                                oop_full_slice,
                                oop_to_rep_opt,
                                &oop_norm,
                                &g5.eq_o,
                                &g5.vol_o,
                                ctx.ip_combos,
                                ip_full_slice,
                                ip_to_rep_opt,
                                &ip_norm,
                                &g5.eq_i,
                                &g5.vol_i,
                                &mut g5.ip_slot,
                                &mut g5.jn,
                                &mut g5.jn_row,
                                &mut g5.jn_col,
                            );
                        }
                        let legal_pair_opt = if use_legal_pair {
                            Some((g5.jn.as_slice(), g5.jn_row.as_slice(), g5.jn_col.as_slice()))
                        } else {
                            None
                        };
                        for r in 0..model.num_rounds {
                            model.forward_split_blocker_into_mapped(
                                &model.blockers[r],
                                ctx.oop_combos,
                                oop_pos,
                                ctx.ip_combos,
                                ip_full_slice,
                                ip_to_rep_opt,
                                &ip_norm,
                                &g5.c_ip,
                                &mut g5.ip_slot,
                                &mut g5.card_emb,
                                &mut g5.card_mass,
                                &mut g5.blk_oop,
                                &mut g5.state2,
                                &mut g5.buf2_1,
                                c_buf2,
                            );
                            model.forward_split_blocker_into_mapped(
                                &model.blockers[r],
                                ctx.ip_combos,
                                ip_pos,
                                ctx.oop_combos,
                                oop_full_slice,
                                oop_to_rep_opt,
                                &oop_norm,
                                &g5.c_oop,
                                &mut g5.oop_slot,
                                &mut g5.card_emb,
                                &mut g5.card_mass,
                                &mut g5.blk_ip,
                                &mut g5.state2,
                                &mut g5.buf2_1,
                                c_buf2,
                            );
                            let has_round_risk = if let Some((_, ta16, _, ro28, ri28)) = &risk_v16 {
                                g5.risk_dom_o.resize(model.combo_h, 0.0);
                                g5.risk_dom_i.resize(model.combo_h, 0.0);
                                g5.risk_dec_o.resize(model.combo_h * 3, 0.0);
                                g5.risk_dec_i.resize(model.combo_h * 3, 0.0);
                                linear_forward(&ta16.dom_risk[r], ro28, &mut g5.risk_dom_o);
                                linear_forward(&ta16.dom_risk[r], ri28, &mut g5.risk_dom_i);
                                linear_forward(&ta16.dec_ada_risk[r], ro28, &mut g5.risk_dec_o);
                                linear_forward(&ta16.dec_ada_risk[r], ri28, &mut g5.risk_dec_i);
                                true
                            } else if let Some((_, ta, _, ro22, ri22)) = &risk_bundle {
                                g5.risk_dom_o.resize(model.combo_h, 0.0);
                                g5.risk_dom_i.resize(model.combo_h, 0.0);
                                g5.risk_dec_o.resize(model.combo_h * 3, 0.0);
                                g5.risk_dec_i.resize(model.combo_h * 3, 0.0);
                                linear_forward(&ta.dom_risk[r], ro22, &mut g5.risk_dom_o);
                                linear_forward(&ta.dom_risk[r], ri22, &mut g5.risk_dom_i);
                                linear_forward(&ta.dec_ada_risk[r], ro22, &mut g5.risk_dec_o);
                                linear_forward(&ta.dec_ada_risk[r], ri22, &mut g5.risk_dec_i);
                                true
                            } else {
                                false
                            };
                            model.forward_dominance_block_with_legal_pair_and_risk_into(
                                &model.dom_blocks[r],
                                &g5.c_oop,
                                &g5.c_ip,
                                &g5.eq_o,
                                &g5.eq_i,
                                vol_o_opt,
                                vol_i_opt,
                                &g5.wo,
                                &g5.wi,
                                legal_pair_opt,
                                has_round_risk.then_some(g5.risk_dom_o.as_slice()),
                                has_round_risk.then_some(g5.risk_dom_i.as_slice()),
                                &mut g5.dom_oop,
                                &mut g5.dom_ip,
                                &mut g5.bin_mass,
                                &mut g5.bin_mass_o,
                                &mut g5.bin_mass_i,
                                &mut g5.bin_emb,
                                &mut g5.t_oop,
                                &mut g5.t_ip,
                                &mut g5.tokens,
                                &mut g5.tok_cn,
                                &mut g5.tok_cv,
                                &mut g5.tok_q,
                                &mut g5.tok_k,
                                &mut g5.tok_v,
                                &mut g5.tok_o,
                                c_state,
                                c_buf1,
                                c_buf2,
                                &mut g5.state2,
                                &mut g5.buf2_1,
                                &mut g5.ffn_buf,
                            );
                            // V16 zero-init non-zero-sum bin transfer residual (identically 0 when kappa == 0!)
                            if let Some((_, ta16, _, ro28, ri28)) = &risk_v16 {
                                let m_cnt = model.spr_basis_raw.len();
                                let mut nz_o = [0.0f32; 16];
                                let mut nz_i = [0.0f32; 16];
                                linear_forward(&ta16.nzs_transfer_o[r], ro28, &mut nz_o[..m_cnt]);
                                linear_forward(&ta16.nzs_transfer_i[r], ri28, &mut nz_i[..m_cnt]);
                                for k in 0..n_oop {
                                    let row = &mut g5.t_oop[k * m_cnt..(k + 1) * m_cnt];
                                    for m in 0..m_cnt {
                                        row[m] += nz_o[m];
                                    }
                                }
                                for k in 0..n_ip {
                                    let row = &mut g5.t_ip[k * m_cnt..(k + 1) * m_cnt];
                                    for m in 0..m_cnt {
                                        row[m] += nz_i[m];
                                    }
                                }
                            }
                            model.forward_adaln_dec_with_risk_inplace(
                                &model.dec_blocks[r],
                                &g5.ctx_silu,
                                has_round_risk.then_some(g5.risk_dec_o.as_slice()),
                                &mut g5.c_oop,
                                &g5.blk_oop,
                                &g5.dom_oop,
                                n_oop,
                                &mut g5.ada_mod,
                                c_state,
                                c_buf1,
                                c_buf2,
                            );
                            model.forward_adaln_dec_with_risk_inplace(
                                &model.dec_blocks[r],
                                &g5.ctx_silu,
                                has_round_risk.then_some(g5.risk_dec_i.as_slice()),
                                &mut g5.c_ip,
                                &g5.blk_ip,
                                &g5.dom_ip,
                                n_ip,
                                &mut g5.ada_mod,
                                c_state,
                                c_buf1,
                                c_buf2,
                            );
                        }

                        // Optional PDRVN015 post-attention bystander/rake tax scalar head (zero-alloc)
                        if let Some((curve, ta, r23, _, _)) = &risk_bundle {
                            let ch = model.combo_h;
                            let nb = model.num_bins;
                            let inv_nb = 1.0 / (nb.max(1) as f32);
                            g5.risk_tau_in.clear();
                            g5.risk_tau_in.extend_from_slice(g_ctx);
                            let mean_o_start = g5.risk_tau_in.len();
                            g5.risk_tau_in.resize(mean_o_start + 2 * ch, 0.0);
                            for bi in 0..nb {
                                let row_o = &g5.tokens[bi * ch..(bi + 1) * ch];
                                let row_i = &g5.tokens[(nb + bi) * ch..(nb + bi + 1) * ch];
                                for d in 0..ch {
                                    g5.risk_tau_in[mean_o_start + d] += row_o[d] * inv_nb;
                                    g5.risk_tau_in[mean_o_start + ch + d] += row_i[d] * inv_nb;
                                }
                            }
                            g5.risk_tau_in.extend_from_slice(r23);
                            let mut h_tau = [0.0f32; V15_TAU_HIDDEN_DIM];
                            linear_forward(&ta.tau_fc1, &g5.risk_tau_in, &mut h_tau);
                            silu_inplace(&mut h_tau);
                            let mut raw_tau_arr = [0.0f32; 1];
                            linear_forward(&ta.tau_fc2, &h_tau, &mut raw_tau_arr);
                            let spr_v = ((spr_feat * 4.0).clamp(-2.0, 6.0).exp_m1()).max(0.0);
                            let c_tau = if ta.c_tau_raw > 20.0 {
                                ta.c_tau_raw
                            } else {
                                ta.c_tau_raw.exp().ln_1p()
                            } + 0.1;
                            let s_gate = spr_v / (spr_v + c_tau);
                            let mut mean_eq_o = 0.0f32;
                            for (&w, &e) in g5.wo.iter().zip(g5.eq_o.iter()) {
                                mean_eq_o += w * e;
                            }
                            let mut mean_eq_i = 0.0f32;
                            for (&w, &e) in g5.wi.iter().zip(g5.eq_i.iter()) {
                                mean_eq_i += w * e;
                            }
                            let c_sd = curve.c_sd(mean_eq_o, mean_eq_i);
                            let tau_pred =
                                curve.tau_from_raw(mean_eq_o, mean_eq_i, raw_tau_arr[0], s_gate);
                            tourney_target_sum = c_sd - tau_pred;
                        }

                        // Dual EQR + Bluff output head (+ optional PDRVN006..016 Transfer + Curve-Native GameHead)
                        oop_deltas.resize(n_oop, 0.0);
                        ip_deltas.resize(n_ip, 0.0);
                        if model.is_smooth_spr {
                            let spr_v = ((spr_feat * 4.0).clamp(-2.0, 6.0).exp_m1()).max(0.0);
                            let want_ko_o = risk_v16
                                .as_ref()
                                .is_some_and(|(hc, _, _, _, _)| hc.delta_ko_raw(true) > 0.0);
                            let want_ko_i = risk_v16
                                .as_ref()
                                .is_some_and(|(hc, _, _, _, _)| hc.delta_ko_raw(false) > 0.0);
                            let ko_head_opt = risk_v16.as_ref().map(|(_, ta16, _, _, _)| &ta16.ko_head);
                            let tie_base_o = risk_v16.as_ref().map(|(hc, _, _, _, _)| {
                                (g5.p_tie_o.as_slice(), (hc.u_tilde(true, 0.5) - 0.5) as f32)
                            });
                            let tie_base_i = risk_v16.as_ref().map(|(hc, _, _, _, _)| {
                                (g5.p_tie_i.as_slice(), (hc.u_tilde(false, 0.5) - 0.5) as f32)
                            });
                            model.forward_smooth_eqr_head_ex_into(
                                &g5.c_oop,
                                &g5.eq_o,
                                &g5.t_oop,
                                spr_v,
                                tie_base_o,
                                oop_deltas,
                                None,
                                if want_ko_o { ko_head_opt } else { None },
                                if want_ko_o { Some(&mut g5.ko_o) } else { None },
                                c_state,
                                c_buf1,
                            );
                            model.forward_smooth_eqr_head_ex_into(
                                &g5.c_ip,
                                &g5.eq_i,
                                &g5.t_ip,
                                spr_v,
                                tie_base_i,
                                ip_deltas,
                                None,
                                if want_ko_i { ko_head_opt } else { None },
                                if want_ko_i { Some(&mut g5.ko_i) } else { None },
                                c_state,
                                c_buf1,
                            );
                            if let Some(gh) = &model.diff_game {
                                model.forward_smooth_legal_raise_game_ex_into(
                                    gh,
                                    &g5.tokens,
                                    &g5.jn,
                                    &g5.jn_row,
                                    &g5.jn_col,
                                    &g5.eq_o,
                                    &g5.eq_i,
                                    &g5.vol_o,
                                    &g5.vol_i,
                                    spr_v,
                                    risk_v16.as_ref().map(|(hc, _, _, _, _)| *hc),
                                    oop_deltas,
                                    ip_deltas,
                                    None,
                                    None,
                                );
                            }
                            // PDRVN016 Exact-ChipEV-Identity Smooth Ceiling Warp + Coupled PKO Step Head!
                            // (The `SPR = 0` tie baseline `u0_p = eq_p + p_tie_p * (u_tie_p - 0.5)` is
                            // already applied inside `forward_smooth_eqr_head_ex_into` BEFORE linear/NL
                            // residuals and GameHead, matching `train/model_v16.py` evaluation order!)
                            if let Some((hc, ta16, _, _, _)) = &risk_v16 {
                                let ac_o = hc.alpha_ceil(true) as f32;
                                let ac_i = hc.alpha_ceil(false) as f32;
                                let dko_o = hc.delta_ko_raw(true) as f32;
                                let dko_i = hc.delta_ko_raw(false) as f32;
                                let c_ko = if ta16.c_ko_raw > 20.0 {
                                    ta16.c_ko_raw
                                } else {
                                    ta16.c_ko_raw.exp().ln_1p()
                                } + 0.1;
                                let s_ko = spr_v / (spr_v + c_ko);
                                for k in 0..n_oop {
                                    let x = oop_deltas[k];
                                    let z = 20.0 * (x - 1.0);
                                    let sp = if z > 20.0 { z } else { z.exp().ln_1p() } * 0.05;
                                    let mut v = x + (ac_o - 1.0) * sp;
                                    if want_ko_o {
                                        v += dko_o * g5.eq_o[k] * g5.ko_o[k] * s_ko;
                                    }
                                    oop_deltas[k] = v;
                                }
                                for k in 0..n_ip {
                                    let x = ip_deltas[k];
                                    let z = 20.0 * (x - 1.0);
                                    let sp = if z > 20.0 { z } else { z.exp().ln_1p() } * 0.05;
                                    let mut v = x + (ac_i - 1.0) * sp;
                                    if want_ko_i {
                                        v += dko_i * g5.eq_i[k] * g5.ko_i[k] * s_ko;
                                    }
                                    ip_deltas[k] = v;
                                }
                            }
                        } else {
                            let (t_o_opt, t_i_opt, spr_gate) = if model.use_invariants {
                                let spr_v = ((spr_feat * 4.0).clamp(-2.0, 6.0).exp_m1()).max(0.0);
                                let c_pos = if model.spr_scale > 20.0 {
                                    model.spr_scale
                                } else {
                                    model.spr_scale.exp().ln_1p()
                                } + 1e-4;
                                (Some(g5.t_oop.as_slice()), Some(g5.t_ip.as_slice()), spr_v / (spr_v + c_pos))
                            } else {
                                (None, None, 1.0)
                            };
                            model.forward_eqr_head_into(&g5.c_oop, &g5.eq_o, t_o_opt, spr_gate, oop_deltas, c_state, c_buf1);
                            model.forward_eqr_head_into(&g5.c_ip, &g5.eq_i, t_i_opt, spr_gate, ip_deltas, c_state, c_buf1);
                            if let Some(gh) = &model.diff_game {
                                let spr_v = ((spr_feat * 4.0).clamp(-2.0, 6.0).exp_m1()).max(0.0);
                                if gh.is_legal_raise {
                                    model.forward_legal_raise_game_into(
                                        gh,
                                        &g5.tokens,
                                        &g5.jn,
                                        &g5.jn_row,
                                        &g5.jn_col,
                                        &g5.eq_o,
                                        &g5.eq_i,
                                        &g5.vol_o,
                                        &g5.vol_i,
                                        spr_v,
                                        oop_deltas,
                                        ip_deltas,
                                    );
                                } else {
                                    model.forward_diff_game_into(
                                        gh,
                                        &g5.tokens,
                                        &g5.bin_mass_o,
                                        &g5.bin_mass_i,
                                        &g5.eq_o,
                                        &g5.eq_i,
                                        &g5.vol_o,
                                        &g5.vol_i,
                                        spr_v,
                                        oop_deltas,
                                        ip_deltas,
                                    );
                                }
                            }
                        }

                        if let Some(ref plan) = orbit_plan {
                            for (k, &(i, _)) in plan.oop_full_pos.iter().enumerate() {
                                pred_oop[i] = oop_deltas[plan.oop_to_rep[k] as usize];
                            }
                            for (k, &(j, _)) in plan.ip_full_pos.iter().enumerate() {
                                pred_ip[j] = ip_deltas[plan.ip_to_rep[k] as usize];
                            }
                            for (r, &(_, idx)) in oop_pos.iter().enumerate() {
                                let r_h = oop_norm[idx];
                                if r_h > 0.0 {
                                    ev_oop += plan.oop_rep_mult[r] * r_h * g5.m_opp_o[r] * oop_deltas[r];
                                }
                            }
                            for (r, &(_, idx)) in ip_pos.iter().enumerate() {
                                let r_v = ip_norm[idx];
                                if r_v > 0.0 {
                                    ev_ip += plan.ip_rep_mult[r] * r_v * g5.m_opp_i[r] * ip_deltas[r];
                                }
                            }
                        } else {
                            for (k, &(i, idx)) in oop_pos.iter().enumerate() {
                                let p = oop_deltas[k];
                                pred_oop[i] = p;
                                let r_h = oop_norm[idx];
                                if r_h > 0.0 {
                                    let m_ip = g5.m_opp_o[k];
                                    ev_oop += r_h * m_ip * p;
                                }
                            }
                            for (k, &(j, idx)) in ip_pos.iter().enumerate() {
                                let p = ip_deltas[k];
                                pred_ip[j] = p;
                                let r_v = ip_norm[idx];
                                if r_v > 0.0 {
                                    let m_oop = g5.m_opp_i[k];
                                    ev_ip += r_v * m_oop * p;
                                }
                            }
                        }
                    });
                });
            }
            ValueNetBackend::TokenWideV17(model) => {
                let (pm, eo, ei) = model.predict_raw_into(
                    ctx,
                    &oop_norm,
                    &ip_norm,
                    &oop_card_sum,
                    &ip_card_sum,
                    eff_stack,
                    allow_iso,
                    &mut pred_oop,
                    &mut pred_ip,
                )?;
                total_pair_mass = pm;
                ev_oop = eo;
                ev_ip = ei;
            }
        }

        if total_pair_mass <= 1e-12 {
            return Ok(());
        }
        // Non-ChipEV Tournament / FGS / Satellite / PKO / Rake path (`PDRVN016-ICM`):
        // strictly independently affine-invariant 2D `conv(Gamma)` projection + affine map to solver scale!
        if let Some(hc) = active_hu_curve {
            VNET5_SCRATCH.with(|cell5| {
                let mut g5 = cell5.borrow_mut();
                g5.weight_oop.clear();
                g5.weight_oop.resize(oop_slice_len, 0.0);
                for (i, cw) in ctx.oop_combos.iter().enumerate() {
                    if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                        continue;
                    }
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        let r = oop_norm[idx];
                        if r > 0.0 {
                            let m_opp = (1.0
                                - ip_card_sum[cw.first.index()]
                                - ip_card_sum[cw.second.index()]
                                + ip_norm[idx])
                                .max(0.0);
                            g5.weight_oop[i] = r * m_opp;
                        }
                    }
                }
                g5.weight_ip.clear();
                g5.weight_ip.resize(ip_slice_len, 0.0);
                for (j, cw) in ctx.ip_combos.iter().enumerate() {
                    if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                        continue;
                    }
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        let r = ip_norm[idx];
                        if r > 0.0 {
                            let m_opp = (1.0
                                - oop_card_sum[cw.first.index()]
                                - oop_card_sum[cw.second.index()]
                                + oop_norm[idx])
                                .max(0.0);
                            g5.weight_ip[j] = r * m_opp;
                        }
                    }
                }
                hc.project_combos_to_conv_gamma(
                    &mut pred_oop,
                    &mut pred_ip,
                    &g5.weight_oop,
                    &g5.weight_ip,
                    total_pair_mass,
                );
            });
            if write_oop {
                if let Some(out) = out_oop.as_deref_mut() {
                    for (i, cw) in ctx.oop_combos.iter().enumerate() {
                        if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                            out[i] = 0.0;
                            continue;
                        }
                        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                            let m_opp = (1.0
                                - ip_card_sum[cw.first.index()]
                                - ip_card_sum[cw.second.index()]
                                + ip_norm[idx])
                                .max(0.0);
                            out[i] = hc.to_solver_cfv_oop(pred_oop[i], ip_sum * m_opp);
                        } else {
                            out[i] = 0.0;
                        }
                    }
                }
            }
            if write_ip {
                if let Some(out) = out_ip.as_deref_mut() {
                    for (j, cw) in ctx.ip_combos.iter().enumerate() {
                        if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                            out[j] = 0.0;
                            continue;
                        }
                        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                            let m_opp = (1.0
                                - oop_card_sum[cw.first.index()]
                                - oop_card_sum[cw.second.index()]
                                + oop_norm[idx])
                                .max(0.0);
                            out[j] = hc.to_solver_cfv_ip(pred_ip[j], oop_sum * m_opp);
                        } else {
                            out[j] = 0.0;
                        }
                    }
                }
            }
            return Ok(());
        }
        // Non-ChipEV Tournament / Rake path (`PDRVN015-Tourney`): exact KKT scale-weighted
        // box-clamped bystander conservation projection + affine curve mapping into solver scale!
        if let Some(curve) = active_curve {
            VNET5_SCRATCH.with(|cell5| {
                let mut g5 = cell5.borrow_mut();
                g5.weight_oop.clear();
                g5.weight_oop.resize(oop_slice_len, 0.0);
                for (i, cw) in ctx.oop_combos.iter().enumerate() {
                    if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                        continue;
                    }
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        let r = oop_norm[idx];
                        if r > 0.0 {
                            let m_opp = (1.0
                                - ip_card_sum[cw.first.index()]
                                - ip_card_sum[cw.second.index()]
                                + ip_norm[idx])
                                .max(0.0);
                            g5.weight_oop[i] = r * m_opp;
                        }
                    }
                }
                g5.weight_ip.clear();
                g5.weight_ip.resize(ip_slice_len, 0.0);
                for (j, cw) in ctx.ip_combos.iter().enumerate() {
                    if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                        continue;
                    }
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        let r = ip_norm[idx];
                        if r > 0.0 {
                            let m_opp = (1.0
                                - oop_card_sum[cw.first.index()]
                                - oop_card_sum[cw.second.index()]
                                + oop_norm[idx])
                                .max(0.0);
                            g5.weight_ip[j] = r * m_opp;
                        }
                    }
                }
                project_tourney_cons(
                    &mut pred_oop,
                    &mut pred_ip,
                    &g5.weight_oop,
                    &g5.weight_ip,
                    total_pair_mass,
                    curve,
                    tourney_target_sum,
                );
            });
            if write_oop {
                if let Some(out) = out_oop.as_deref_mut() {
                    for (i, cw) in ctx.oop_combos.iter().enumerate() {
                        if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                            out[i] = 0.0;
                            continue;
                        }
                        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                            let m_opp = (1.0
                                - ip_card_sum[cw.first.index()]
                                - ip_card_sum[cw.second.index()]
                                + ip_norm[idx])
                                .max(0.0);
                            out[i] = curve.to_solver_cfv_oop(pred_oop[i], ip_sum * m_opp);
                        } else {
                            out[i] = 0.0;
                        }
                    }
                }
            }
            if write_ip {
                if let Some(out) = out_ip.as_deref_mut() {
                    for (j, cw) in ctx.ip_combos.iter().enumerate() {
                        if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                            out[j] = 0.0;
                            continue;
                        }
                        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                            let m_opp = (1.0
                                - oop_card_sum[cw.first.index()]
                                - oop_card_sum[cw.second.index()]
                                + oop_norm[idx])
                                .max(0.0);
                            out[j] = curve.to_solver_cfv_ip(pred_ip[j], oop_sum * m_opp);
                        } else {
                            out[j] = 0.0;
                        }
                    }
                }
            }
            return Ok(());
        }
        // Box-constrained exact zero-sum projection in conditional EV space:
        // Find shift delta* such that:
        //   sum_i w_o[i] * clamp(pred_oop[i] - delta*, 0, 1 + spr)
        // + sum_j w_i[j] * clamp(pred_ip[j]  - delta*, 0, 1 + spr) == total_pair_mass.
        // Fast path: closed-form shift when no positive-weight combo clips!
        let max_cond = 1.0 + spr;
        let mut shift = 0.5 * (ev_oop + ev_ip - total_pair_mass) / total_pair_mass;
        let mut any_clipped = false;
        for (i, cw) in ctx.oop_combos.iter().enumerate() {
            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                continue;
            }
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                if oop_norm[idx] > 0.0 {
                    let v = pred_oop[i] - shift;
                    if v < 0.0 || v > max_cond {
                        any_clipped = true;
                        break;
                    }
                }
            }
        }
        if !any_clipped {
            for (j, cw) in ctx.ip_combos.iter().enumerate() {
                if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                    continue;
                }
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    if ip_norm[idx] > 0.0 {
                        let v = pred_ip[j] - shift;
                        if v < 0.0 || v > max_cond {
                            any_clipped = true;
                            break;
                        }
                    }
                }
            }
        }
        if any_clipped {
            let eval_clamped_sum = |d: f32| -> f32 {
                let mut s = 0.0f32;
                for (i, cw) in ctx.oop_combos.iter().enumerate() {
                    if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                        continue;
                    }
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        let r = oop_norm[idx];
                        if r > 0.0 {
                            let m_opp = (1.0 - ip_card_sum[cw.first.index()] - ip_card_sum[cw.second.index()]
                                + ip_norm[idx])
                                .max(0.0);
                            s += r * m_opp * (pred_oop[i] - d).clamp(0.0, max_cond);
                        }
                    }
                }
                for (j, cw) in ctx.ip_combos.iter().enumerate() {
                    if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                        continue;
                    }
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        let r = ip_norm[idx];
                        if r > 0.0 {
                            let m_opp = (1.0 - oop_card_sum[cw.first.index()] - oop_card_sum[cw.second.index()]
                                + oop_norm[idx])
                                .max(0.0);
                            s += r * m_opp * (pred_ip[j] - d).clamp(0.0, max_cond);
                        }
                    }
                }
                s
            };
            // Monotone non-increasing in d: bracket [lo, hi] where f(lo) >= M >= f(hi)
            let mut lo = shift - 0.5;
            let mut hi = shift + 0.5;
            for _ in 0..8 {
                if eval_clamped_sum(lo) >= total_pair_mass {
                    break;
                }
                lo -= hi - lo;
            }
            for _ in 0..8 {
                if eval_clamped_sum(hi) <= total_pair_mass {
                    break;
                }
                hi += hi - lo;
            }
            for _ in 0..20 {
                let mid = 0.5 * (lo + hi);
                if eval_clamped_sum(mid) > total_pair_mass {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            shift = 0.5 * (lo + hi);
        }

        if write_oop {
            if let Some(out) = out_oop.as_deref_mut() {
                write_projected_cfv_indexed(
                    ctx.board,
                    ctx.oop_combos,
                    &pred_oop,
                    &ip_norm,
                    &ip_card_sum,
                    ip_sum,
                    pot_f,
                    spr,
                    ctx.oop_total_commit as f32,
                    shift,
                    out,
                );
            }
        }
        if write_ip {
            if let Some(out) = out_ip.as_deref_mut() {
                write_projected_cfv_indexed(
                    ctx.board,
                    ctx.ip_combos,
                    &pred_ip,
                    &oop_norm,
                    &oop_card_sum,
                    oop_sum,
                    pot_f,
                    spr,
                    ctx.ip_total_commit as f32,
                    shift,
                    out,
                );
            }
        }

        if !both_requested {
            if let Ok(mut guard) = self.cache[shard_idx].lock() {
                if guard.len() >= LEAF_CACHE_MAX_PER_SHARD {
                    guard.clear();
                }
                guard.insert(
                    cache_key,
                    CachedLeafPred {
                        pred_oop,
                        pred_ip,
                        shift,
                    },
                );
            }
        }
        Ok(())
    }

    /// Exact analytical evaluation of a `PDRVN011` (`SmoothSprSobolevNet`) leaf returning BOTH
    /// box-constrained zero-sum projected range EVs `(oop_ev_pot, ip_ev_pot)` AND their exact
    /// 1-pass implicit-diff derivatives `(d_oop_ev_dlog1p_spr, d_ip_ev_dlog1p_spr)` w.r.t.
    /// `w = ln(1 + s)` (sum = 0 identically even when upper/lower box clamps fire!).
    pub fn evaluate_leaf_with_spr_deriv(
        &self,
        ctx: &LeafEvalContext<'_>,
    ) -> Result<(f32, f32, f32, f32, bool), String> {
        if ctx.rake.is_raked() {
            return Err(format!(
                "evaluate_leaf_with_spr_deriv does not support non-zero rake (rate={}, cap={})",
                ctx.rake.rate, ctx.rake.cap
            ));
        }
        let ValueNetBackend::EquityGridDominanceV5(model) = &self.backend else {
            return Err("evaluate_leaf_with_spr_deriv requires a PDRVN011 SmoothSprSobolevNet".to_string());
        };
        if !model.is_smooth_spr {
            return Err("evaluate_leaf_with_spr_deriv requires a PDRVN011 model (is_smooth_spr=true)".to_string());
        }
        let oop_slice_len = ctx.oop_combos.len();
        let ip_slice_len = ctx.ip_combos.len();
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut oop_card_sum = [0.0f32; 52];
        let mut ip_card_sum = [0.0f32; 52];

        let mut oop_sum = 0.0f32;
        for (i, cw) in ctx.oop_combos.iter().enumerate() {
            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                continue;
            }
            let r = if ctx.oop_reach.len() == oop_slice_len { ctx.oop_reach[i] } else { cw.weight };
            if r > 0.0 {
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    oop_norm[idx] = r;
                    oop_sum += r;
                }
            }
        }
        let mut ip_sum = 0.0f32;
        for (j, cw) in ctx.ip_combos.iter().enumerate() {
            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                continue;
            }
            let r = if ctx.ip_reach.len() == ip_slice_len { ctx.ip_reach[j] } else { cw.weight };
            if r > 0.0 {
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    ip_norm[idx] = r;
                    ip_sum += r;
                }
            }
        }
        if oop_sum <= 1e-12 || ip_sum <= 1e-12 {
            return Ok((0.5, 0.5, 0.0, 0.0, false));
        }
        for (i, cw) in ctx.oop_combos.iter().enumerate() {
            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                continue;
            }
            let r = if ctx.oop_reach.len() == oop_slice_len { ctx.oop_reach[i] } else { cw.weight };
            if r > 0.0 {
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    let v = r / oop_sum;
                    oop_norm[idx] = v;
                    oop_card_sum[cw.first.index()] += v;
                    oop_card_sum[cw.second.index()] += v;
                }
            }
        }
        for (j, cw) in ctx.ip_combos.iter().enumerate() {
            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                continue;
            }
            let r = if ctx.ip_reach.len() == ip_slice_len { ctx.ip_reach[j] } else { cw.weight };
            if r > 0.0 {
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    let v = r / ip_sum;
                    ip_norm[idx] = v;
                    ip_card_sum[cw.first.index()] += v;
                    ip_card_sum[cw.second.index()] += v;
                }
            }
        }

        let pot_f = (ctx.pot as f32).max(1.0);
        let eff_stack_u32 = ctx.oop_stack.min(ctx.ip_stack);
        let spr = (eff_stack_u32 as f32 / pot_f).max(0.0);
        let eq_feat = compute_exact_equity_features_for_combos(
            ctx.board,
            &oop_norm,
            &ip_norm,
            Some((ctx.oop_combos, ctx.ip_combos)),
        )?;
        let draw_table_opt = if model.has_draw_geom {
            Some(cached_flop_draw_table(ctx.board))
        } else {
            None
        };
        let (oop_stats, ip_stats) = if let Some(ref dt) = draw_table_opt {
            (
                OpponentRemovalStats::from_range_with_draw(
                    ctx.oop_combos,
                    &oop_norm,
                    &eq_feat.eq_oop,
                    &dt.omega_fd,
                ),
                OpponentRemovalStats::from_range_with_draw(
                    ctx.ip_combos,
                    &ip_norm,
                    &eq_feat.eq_ip,
                    &dt.omega_fd,
                ),
            )
        } else {
            (
                OpponentRemovalStats::from_range(ctx.oop_combos, &oop_norm, &eq_feat.eq_oop),
                OpponentRemovalStats::from_range(ctx.ip_combos, &ip_norm, &eq_feat.eq_ip),
            )
        };
        let (g_in, total_pair_mass) = encode_eqv2_global(
            ctx.board.cards().len(),
            ctx.pot,
            eff_stack_u32,
            ctx.oop_combos,
            ctx.ip_combos,
            &oop_norm,
            &ip_norm,
            &eq_feat,
            &oop_stats,
            &ip_stats,
        );
        if total_pair_mass <= 1e-12 {
            return Ok((0.5, 0.5, 0.0, 0.0, false));
        }

        let mut g_in_ext = [0.0f32; EQV2_GLOBAL_DIM_V14];
        g_in_ext[..EQV2_GLOBAL_DIM].copy_from_slice(&g_in);
        g_in_ext[EQV2_GLOBAL_DIM] = if ctx.can_donk { 1.0 } else { 0.0 };
        if let Some(ref dt) = draw_table_opt {
            g_in_ext[53] = dt.is_twotone;
            g_in_ext[54] = dt.is_monotone;
            g_in_ext[55] = dt.is_paired;
            g_in_ext[56] = (oop_stats.tot_fd - ip_stats.tot_fd).clamp(-1.0, 1.0);
        }

        // PDRVN013/014 (`full_spr_backbone`): compute exact projected EV at `spr` and full-backbone
        // central-FD Sobolev derivative `(V(w + h) - V(w - h)) / (w_hi - w_lo)` reusing exact
        // equity, blocker spectrum, and 32x32 legal-pair mass!
        if model.full_spr_backbone {
            let mut oop_pos = Vec::new();
            let mut oop_base_feats = Vec::new();
            let mut oop_base_feats_v14 = Vec::new();
            let mut eq_o = Vec::new();
            let mut m_opp_o = Vec::new();
            let mut vol_o = Vec::new();
            let mut ip_pos = Vec::new();
            let mut ip_base_feats = Vec::new();
            let mut ip_base_feats_v14 = Vec::new();
            let mut eq_i = Vec::new();
            let mut m_opp_i = Vec::new();
            let mut vol_i = Vec::new();
            for (i, cw) in ctx.oop_combos.iter().enumerate() {
                if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                    continue;
                }
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    oop_pos.push((i, idx));
                    eq_o.push(eq_feat.eq_oop[idx]);
                    if let Some(ref dt) = draw_table_opt {
                        let f = encode_eqv2_combo_v14(
                            cw.first, cw.second, idx, false, 0.0,
                            &oop_norm, &ip_norm, &eq_feat.eq_oop, &eq_feat.eq_ip,
                            &eq_feat.eq6_oop, &eq_feat.std_oop, &eq_feat.nut_oop, &ip_stats, dt,
                        );
                        m_opp_o.push(f[5]);
                        vol_o.push(((f[3] - 0.10) / 0.22).clamp(0.0, 1.0));
                        oop_base_feats_v14.push(f);
                    } else {
                        let f = encode_eqv2_combo(
                            cw.first, cw.second, idx, false, 0.0,
                            &oop_norm, &ip_norm, &eq_feat.eq_oop, &eq_feat.eq_ip,
                            &eq_feat.std_oop, &eq_feat.nut_oop, &ip_stats,
                        );
                        m_opp_o.push(f[5]);
                        vol_o.push(((f[3] - 0.10) / 0.22).clamp(0.0, 1.0));
                        oop_base_feats.push(f);
                    }
                }
            }
            for (j, cw) in ctx.ip_combos.iter().enumerate() {
                if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                    continue;
                }
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    ip_pos.push((j, idx));
                    eq_i.push(eq_feat.eq_ip[idx]);
                    if let Some(ref dt) = draw_table_opt {
                        let f = encode_eqv2_combo_v14(
                            cw.first, cw.second, idx, true, 0.0,
                            &ip_norm, &oop_norm, &eq_feat.eq_ip, &eq_feat.eq_oop,
                            &eq_feat.eq6_ip, &eq_feat.std_ip, &eq_feat.nut_ip, &oop_stats, dt,
                        );
                        m_opp_i.push(f[5]);
                        vol_i.push(((f[3] - 0.10) / 0.22).clamp(0.0, 1.0));
                        ip_base_feats_v14.push(f);
                    } else {
                        let f = encode_eqv2_combo(
                            cw.first, cw.second, idx, true, 0.0,
                            &ip_norm, &oop_norm, &eq_feat.eq_ip, &eq_feat.eq_oop,
                            &eq_feat.std_ip, &eq_feat.nut_ip, &oop_stats,
                        );
                        m_opp_i.push(f[5]);
                        vol_i.push(((f[3] - 0.10) / 0.22).clamp(0.0, 1.0));
                        ip_base_feats.push(f);
                    }
                }
            }
            let n_oop = oop_pos.len();
            let n_ip = ip_pos.len();
            let mut g5 = V5Scratch::default();
            let mut wo_sum = 0.0f32;
            let mut w_o_live = Vec::with_capacity(n_oop);
            for (k, &(_, idx)) in oop_pos.iter().enumerate() {
                let w = oop_norm[idx] * m_opp_o[k];
                w_o_live.push(w as f64);
                g5.wo.push(w);
                wo_sum += w;
            }
            for w in &mut g5.wo { *w /= wo_sum.max(1e-8); }
            let mut wi_sum = 0.0f32;
            let mut w_i_live = Vec::with_capacity(n_ip);
            for (k, &(_, idx)) in ip_pos.iter().enumerate() {
                let w = ip_norm[idx] * m_opp_i[k];
                w_i_live.push(w as f64);
                g5.wi.push(w);
                wi_sum += w;
            }
            for w in &mut g5.wi { *w /= wi_sum.max(1e-8); }
            EquityGridDominanceModel::compute_blocker_spectrum_into(
                ctx.oop_combos, &oop_pos, ctx.ip_combos, &ip_pos, &ip_norm, &eq_i, &mut g5.ip_slot, &mut g5.spec_oop,
            );
            EquityGridDominanceModel::compute_blocker_spectrum_into(
                ctx.ip_combos, &ip_pos, ctx.oop_combos, &oop_pos, &oop_norm, &eq_o, &mut g5.oop_slot, &mut g5.spec_ip,
            );
            model.compute_legal_bin_pair_mass_into(
                ctx.oop_combos, &oop_pos, &oop_norm, &eq_o, &vol_o,
                ctx.ip_combos, &ip_pos, &ip_norm, &eq_i, &vol_i,
                &mut g5.ip_slot, &mut g5.jn, &mut g5.jn_row, &mut g5.jn_col,
            );
            let pm = total_pair_mass as f64;
            let m_cnt = model.spr_basis_raw.len();
            let mut oop_feats = oop_base_feats;
            let mut ip_feats = ip_base_feats;
            let mut oop_feats_v14 = oop_base_feats_v14;
            let mut ip_feats_v14 = ip_base_feats_v14;
            let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
            let mut eval_at_spr = |s_eval: f32| -> (f64, f64, bool) {
                let s_cl = s_eval.max(0.0);
                let wf = s_cl.ln_1p() * 0.25;
                g_in_ext[47] = wf;
                g_in_ext[48] = 1.0 / (1.0 + 2.0 * s_cl);
                model.forward_global_ctx_into(&g_in_ext[..model.global_in], &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
                let mut ctx_silu = gctx.clone();
                silu_inplace(&mut ctx_silu);
                if model.has_draw_geom {
                    for (k, f) in oop_feats_v14.iter_mut().enumerate() {
                        f[13] = eq_o[k] * wf;
                        f[14] = f[3] * wf;
                    }
                    for (k, f) in ip_feats_v14.iter_mut().enumerate() {
                        f[13] = eq_i[k] * wf;
                        f[14] = f[3] * wf;
                    }
                    model.forward_round1_adaln_v14_into(&gemb, &ctx_silu, &oop_feats_v14, Some(&g5.spec_oop), &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
                    model.forward_round1_adaln_v14_into(&gemb, &ctx_silu, &ip_feats_v14, Some(&g5.spec_ip), &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
                } else {
                    for (k, f) in oop_feats.iter_mut().enumerate() {
                        f[13] = eq_o[k] * wf;
                        f[14] = f[3] * wf;
                    }
                    for (k, f) in ip_feats.iter_mut().enumerate() {
                        f[13] = eq_i[k] * wf;
                        f[14] = f[3] * wf;
                    }
                    model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, Some(&g5.spec_oop), &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
                    model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, Some(&g5.spec_ip), &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
                }
                g5.t_oop.clear();
                g5.t_oop.resize(n_oop * m_cnt, 0.0);
                g5.t_ip.clear();
                g5.t_ip.resize(n_ip * m_cnt, 0.0);
                for r in 0..model.num_rounds {
                    model.forward_split_blocker_into(
                        &model.blockers[r], ctx.oop_combos, &oop_pos, ctx.ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
                        &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
                        &mut g5.state2, &mut g5.buf2_1, &mut cb2,
                    );
                    model.forward_split_blocker_into(
                        &model.blockers[r], ctx.ip_combos, &ip_pos, ctx.oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
                        &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
                        &mut g5.state2, &mut g5.buf2_1, &mut cb2,
                    );
                    model.forward_dominance_block_with_legal_pair_into(
                        &model.dom_blocks[r], &g5.c_oop, &g5.c_ip, &eq_o, &eq_i, Some(&vol_o), Some(&vol_i),
                        &g5.wo, &g5.wi, Some((&g5.jn, &g5.jn_row, &g5.jn_col)),
                        &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
                        &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
                        &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
                        &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
                        &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
                    );
                    model.forward_adaln_dec_inplace(
                        &model.dec_blocks[r], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, n_oop,
                        &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
                    );
                    model.forward_adaln_dec_inplace(
                        &model.dec_blocks[r], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, n_ip,
                        &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
                    );
                }
                let mut po_raw = vec![0.0f32; n_oop];
                let mut pi_raw = vec![0.0f32; n_ip];
                model.forward_smooth_eqr_head_into(&g5.c_oop, &eq_o, &g5.t_oop, s_cl, &mut po_raw, None, &mut cs, &mut cb1);
                model.forward_smooth_eqr_head_into(&g5.c_ip, &eq_i, &g5.t_ip, s_cl, &mut pi_raw, None, &mut cs, &mut cb1);
                if let Some(gh) = &model.diff_game {
                    model.forward_smooth_legal_raise_game_into(
                        gh, &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
                        &eq_o, &eq_i, &vol_o, &vol_i, s_cl,
                        &mut po_raw, &mut pi_raw, None, None,
                    );
                }
                let mc = (1.0 + s_cl) as f64;
                let mut ev_o = 0.0f64;
                let mut ev_i = 0.0f64;
                for (k, &w) in w_o_live.iter().enumerate() { ev_o += w * po_raw[k] as f64; }
                for (k, &w) in w_i_live.iter().enumerate() { ev_i += w * pi_raw[k] as f64; }
                let mut shift = 0.5 * (ev_o + ev_i - pm) / pm;
                let mut clipped = false;
                for (k, &w) in w_o_live.iter().enumerate() {
                    if w > 0.0 {
                        let v = po_raw[k] as f64 - shift;
                        if v < 0.0 || v > mc { clipped = true; break; }
                    }
                }
                if !clipped {
                    for (k, &w) in w_i_live.iter().enumerate() {
                        if w > 0.0 {
                            let v = pi_raw[k] as f64 - shift;
                            if v < 0.0 || v > mc { clipped = true; break; }
                        }
                    }
                }
                if clipped {
                    let eval_sum = |d: f64| -> f64 {
                        let mut acc = 0.0f64;
                        for (k, &w) in w_o_live.iter().enumerate() { if w > 0.0 { acc += w * (po_raw[k] as f64 - d).clamp(0.0, mc); } }
                        for (k, &w) in w_i_live.iter().enumerate() { if w > 0.0 { acc += w * (pi_raw[k] as f64 - d).clamp(0.0, mc); } }
                        acc
                    };
                    let mut lo = shift - 0.5;
                    let mut hi = shift + 0.5;
                    for _ in 0..8 { if eval_sum(lo) >= pm { break; } lo -= hi - lo; }
                    for _ in 0..8 { if eval_sum(hi) <= pm { break; } hi += hi - lo; }
                    for _ in 0..32 {
                        let mid = 0.5 * (lo + hi);
                        if eval_sum(mid) > pm { lo = mid; } else { hi = mid; }
                    }
                    shift = 0.5 * (lo + hi);
                }
                let mut po_ev = 0.0f64;
                let mut pi_ev = 0.0f64;
                for (k, &w) in w_o_live.iter().enumerate() { if w > 0.0 { po_ev += w * (po_raw[k] as f64 - shift).clamp(0.0, mc); } }
                for (k, &w) in w_i_live.iter().enumerate() { if w > 0.0 { pi_ev += w * (pi_raw[k] as f64 - shift).clamp(0.0, mc); } }
                (po_ev / pm, pi_ev / pm, clipped)
            };
            let (vo, vi, clipped) = eval_at_spr(spr);
            let w0 = spr.ln_1p();
            let h = 0.01f32;
            let w_hi = w0 + h;
            let w_lo = (w0 - h).max(0.0);
            let dw = ((w_hi - w_lo) as f64).max(1e-6);
            let (vo_hi, vi_hi, _) = eval_at_spr(w_hi.exp_m1());
            let (vo_lo, vi_lo, _) = eval_at_spr(w_lo.exp_m1());
            return Ok((
                vo as f32,
                vi as f32,
                ((vo_hi - vo_lo) / dw) as f32,
                ((vi_hi - vi_lo) / dw) as f32,
                clipped,
            ));
        }

        g_in_ext[47] = 0.0;
        g_in_ext[48] = 0.0;

        let mut gs = Vec::new();
        let mut gb1 = Vec::new();
        let mut gb2 = Vec::new();
        let mut gctx = Vec::new();
        let mut gemb = Vec::new();
        model.forward_global_ctx_into(&g_in_ext[..model.global_in], &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let mut ctx_silu = gctx;
        silu_inplace(&mut ctx_silu);

        let mut oop_pos = Vec::new();
        let mut oop_feats = Vec::new();
        let mut eq_o = Vec::new();
        let mut ip_pos = Vec::new();
        let mut ip_feats = Vec::new();
        let mut eq_i = Vec::new();
        for (i, cw) in ctx.oop_combos.iter().enumerate() {
            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                continue;
            }
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                oop_pos.push((i, idx));
                eq_o.push(eq_feat.eq_oop[idx]);
                oop_feats.push(encode_eqv2_combo(
                    cw.first, cw.second, idx, false, 0.0,
                    &oop_norm, &ip_norm, &eq_feat.eq_oop, &eq_feat.eq_ip,
                    &eq_feat.std_oop, &eq_feat.nut_oop, &ip_stats,
                ));
            }
        }
        for (j, cw) in ctx.ip_combos.iter().enumerate() {
            if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                continue;
            }
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                ip_pos.push((j, idx));
                eq_i.push(eq_feat.eq_ip[idx]);
                ip_feats.push(encode_eqv2_combo(
                    cw.first, cw.second, idx, true, 0.0,
                    &ip_norm, &oop_norm, &eq_feat.eq_ip, &eq_feat.eq_oop,
                    &eq_feat.std_ip, &eq_feat.nut_ip, &oop_stats,
                ));
            }
        }

        let mut g5 = V5Scratch::default();
        let mut wo_sum = 0.0f32;
        for (k, &(_, idx)) in oop_pos.iter().enumerate() {
            let w = oop_norm[idx] * oop_feats[k][5];
            g5.wo.push(w);
            wo_sum += w;
        }
        for w in &mut g5.wo { *w /= wo_sum.max(1e-8); }
        let mut wi_sum = 0.0f32;
        for (k, &(_, idx)) in ip_pos.iter().enumerate() {
            let w = ip_norm[idx] * ip_feats[k][5];
            g5.wi.push(w);
            wi_sum += w;
        }
        for w in &mut g5.wi { *w /= wi_sum.max(1e-8); }

        EquityGridDominanceModel::compute_blocker_spectrum_into(
            ctx.oop_combos, &oop_pos, ctx.ip_combos, &ip_pos, &ip_norm, &eq_i, &mut g5.ip_slot, &mut g5.spec_oop,
        );
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            ctx.ip_combos, &ip_pos, ctx.oop_combos, &oop_pos, &oop_norm, &eq_o, &mut g5.oop_slot, &mut g5.spec_ip,
        );
        let vol_o: Vec<f32> = oop_feats.iter().map(|f| ((f[3] - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        let vol_i: Vec<f32> = ip_feats.iter().map(|f| ((f[3] - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        model.compute_legal_bin_pair_mass_into(
            ctx.oop_combos, &oop_pos, &oop_norm, &eq_o, &vol_o,
            ctx.ip_combos, &ip_pos, &ip_norm, &eq_i, &vol_i,
            &mut g5.ip_slot, &mut g5.jn, &mut g5.jn_row, &mut g5.jn_col,
        );

        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, Some(&g5.spec_oop), &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, Some(&g5.spec_ip), &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);

        let m_cnt = model.spr_basis_raw.len();
        g5.t_oop.resize(oop_feats.len() * m_cnt, 0.0);
        g5.t_ip.resize(ip_feats.len() * m_cnt, 0.0);
        for r in 0..model.num_rounds {
            model.forward_split_blocker_into(
                &model.blockers[r], ctx.oop_combos, &oop_pos, ctx.ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
                &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_split_blocker_into(
                &model.blockers[r], ctx.ip_combos, &ip_pos, ctx.oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
                &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_dominance_block_with_legal_pair_into(
                &model.dom_blocks[r], &g5.c_oop, &g5.c_ip, &eq_o, &eq_i, Some(&vol_o), Some(&vol_i),
                &g5.wo, &g5.wi, Some((&g5.jn, &g5.jn_row, &g5.jn_col)),
                &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
                &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
                &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
                &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
                &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, oop_feats.len(),
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, ip_feats.len(),
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
        }

        let mut po_raw = vec![0.0f32; oop_feats.len()];
        let mut pi_raw = vec![0.0f32; ip_feats.len()];
        let mut dpo_raw = vec![0.0f32; oop_feats.len()];
        let mut dpi_raw = vec![0.0f32; ip_feats.len()];
        model.forward_smooth_eqr_head_into(&g5.c_oop, &eq_o, &g5.t_oop, spr, &mut po_raw, Some(&mut dpo_raw), &mut cs, &mut cb1);
        model.forward_smooth_eqr_head_into(&g5.c_ip, &eq_i, &g5.t_ip, spr, &mut pi_raw, Some(&mut dpi_raw), &mut cs, &mut cb1);
        if let Some(gh) = &model.diff_game {
            model.forward_smooth_legal_raise_game_into(
                gh, &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
                &eq_o, &eq_i, &vol_o, &vol_i, spr,
                &mut po_raw, &mut pi_raw, Some(&mut dpo_raw), Some(&mut dpi_raw),
            );
        }

        // Exact box-constrained zero-sum projection + 1-line implicit-diff shift derivative!
        let max_cond = 1.0 + spr;
        let mut w_o_live = Vec::with_capacity(oop_pos.len());
        let mut w_i_live = Vec::with_capacity(ip_pos.len());
        let mut ev_o = 0.0f64;
        let mut ev_i = 0.0f64;
        for (k, &(_, idx)) in oop_pos.iter().enumerate() {
            let w = (oop_norm[idx] * oop_feats[k][5]) as f64;
            w_o_live.push(w);
            ev_o += w * po_raw[k] as f64;
        }
        for (k, &(_, idx)) in ip_pos.iter().enumerate() {
            let w = (ip_norm[idx] * ip_feats[k][5]) as f64;
            w_i_live.push(w);
            ev_i += w * pi_raw[k] as f64;
        }
        let pm = total_pair_mass as f64;
        let mut shift = 0.5 * (ev_o + ev_i - pm) / pm;
        let mut any_clipped = false;
        for (k, &w) in w_o_live.iter().enumerate() {
            if w > 0.0 {
                let v = po_raw[k] as f64 - shift;
                if v < 0.0 || v > max_cond as f64 {
                    any_clipped = true;
                    break;
                }
            }
        }
        if !any_clipped {
            for (k, &w) in w_i_live.iter().enumerate() {
                if w > 0.0 {
                    let v = pi_raw[k] as f64 - shift;
                    if v < 0.0 || v > max_cond as f64 {
                        any_clipped = true;
                        break;
                    }
                }
            }
        }
        if any_clipped {
            let eval_sum = |d: f64| -> f64 {
                let mut acc = 0.0f64;
                for (k, &w) in w_o_live.iter().enumerate() {
                    if w > 0.0 {
                        acc += w * (po_raw[k] as f64 - d).clamp(0.0, max_cond as f64);
                    }
                }
                for (k, &w) in w_i_live.iter().enumerate() {
                    if w > 0.0 {
                        acc += w * (pi_raw[k] as f64 - d).clamp(0.0, max_cond as f64);
                    }
                }
                acc
            };
            let mut lo = shift - 0.5;
            let mut hi = shift + 0.5;
            for _ in 0..8 {
                if eval_sum(lo) >= pm { break; }
                lo -= hi - lo;
            }
            for _ in 0..8 {
                if eval_sum(hi) <= pm { break; }
                hi += hi - lo;
            }
            for _ in 0..32 {
                let mid = 0.5 * (lo + hi);
                if eval_sum(mid) > pm { lo = mid; } else { hi = mid; }
            }
            shift = 0.5 * (lo + hi);
        }

        // Exact 1-line implicit-diff shift derivative d(delta*)/dw
        let mut free_mass = 0.0f64;
        let mut num_dw = 0.0f64;
        let mc = max_cond as f64;
        for (k, &w) in w_o_live.iter().enumerate() {
            if w <= 0.0 { continue; }
            let v = po_raw[k] as f64 - shift;
            if v > 0.0 && v < mc {
                free_mass += w;
                num_dw += w * dpo_raw[k] as f64;
            } else if v >= mc {
                num_dw += w * mc;
            }
        }
        for (k, &w) in w_i_live.iter().enumerate() {
            if w <= 0.0 { continue; }
            let v = pi_raw[k] as f64 - shift;
            if v > 0.0 && v < mc {
                free_mass += w;
                num_dw += w * dpi_raw[k] as f64;
            } else if v >= mc {
                num_dw += w * mc;
            }
        }
        let d_shift_dw = if free_mass > 1e-12 { num_dw / free_mass } else { 0.0 };

        let mut proj_ev_o = 0.0f64;
        let mut proj_ev_i = 0.0f64;
        let mut proj_dv_o = 0.0f64;
        let mut proj_dv_i = 0.0f64;
        for (k, &w) in w_o_live.iter().enumerate() {
            if w <= 0.0 { continue; }
            let v = po_raw[k] as f64 - shift;
            let vc = v.clamp(0.0, mc);
            let dv = if v > 0.0 && v < mc { dpo_raw[k] as f64 - d_shift_dw } else if v >= mc { mc } else { 0.0 };
            proj_ev_o += w * vc;
            proj_dv_o += w * dv;
        }
        for (k, &w) in w_i_live.iter().enumerate() {
            if w <= 0.0 { continue; }
            let v = pi_raw[k] as f64 - shift;
            let vc = v.clamp(0.0, mc);
            let dv = if v > 0.0 && v < mc { dpi_raw[k] as f64 - d_shift_dw } else if v >= mc { mc } else { 0.0 };
            proj_ev_i += w * vc;
            proj_dv_i += w * dv;
        }

        Ok((
            (proj_ev_o / pm) as f32,
            (proj_ev_i / pm) as f32,
            (proj_dv_o / pm) as f32,
            (proj_dv_i / pm) as f32,
            any_clipped,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn write_projected_cfv_indexed(
    board: &Board,
    own_combos: &[ComboWeight],
    pred_own_active: &[f32],
    opp_norm: &[f32; NUM_PRIVATE_COMBOS],
    opp_card_sum: &[f32; 52],
    opp_sum: f32,
    pot_f: f32,
    spr: f32,
    own_commit: f32,
    shift: f32,
    out: &mut [f32],
) {
    let max_cond = 1.0 + spr;
    for (i, cw) in own_combos.iter().enumerate() {
        if board.contains(cw.first) || board.contains(cw.second) {
            out[i] = 0.0;
            continue;
        }
        let Some(idx) = combo_index_1326(cw.first, cw.second) else {
            out[i] = 0.0;
            continue;
        };
        let m_opp = (1.0 - opp_card_sum[cw.first.index()] - opp_card_sum[cw.second.index()]
            + opp_norm[idx])
            .max(0.0);
        let cond_ev = (pred_own_active[i] - shift).clamp(0.0, max_cond);
        out[i] = opp_sum * m_opp * (pot_f * cond_ev - own_commit);
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum X86SimdLevel {
    Scalar = 1,
    Avx2Fma = 2,
    Avx512F = 3,
    Avx512Bf16 = 4,
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn x86_simd_level() -> X86SimdLevel {
    use std::sync::atomic::{AtomicU8, Ordering};
    static LEVEL: AtomicU8 = AtomicU8::new(0);
    let v = LEVEL.load(Ordering::Relaxed);
    if v != 0 {
        return match v {
            4 => X86SimdLevel::Avx512Bf16,
            3 => X86SimdLevel::Avx512F,
            2 => X86SimdLevel::Avx2Fma,
            _ => X86SimdLevel::Scalar,
        };
    }
    let detected = if std::env::var_os("POKEDR_FORCE_SCALAR_SIMD").is_some() {
        X86SimdLevel::Scalar
    } else if std::env::var_os("POKEDR_USE_BF16_SIMD").is_some()
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512bf16")
    {
        X86SimdLevel::Avx512Bf16
    } else if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("fma")
    {
        X86SimdLevel::Avx512F
    } else if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        X86SimdLevel::Avx2Fma
    } else {
        X86SimdLevel::Scalar
    };
    LEVEL.store(detected as u8, Ordering::Relaxed);
    detected
}

#[inline(always)]
fn fast_rcp_f32(x: f32) -> f32 {
    1.0 / x
}

#[inline(always)]
fn fast_rsqrt_f32(x: f32) -> f32 {
    1.0 / x.sqrt()
}

#[inline(always)]
fn fast_exp_neg(v: f32) -> f32 {
    // Fast branchless degree-5 Chebyshev minimax exp(-v) (`f32` coefficients: max abs poly err
    // ~1.21e-7 on [0, 1]; total `f32` rel err < 5e-6 over [-80, 80], measured 3.84e-6 max across
    // 16M sweep and 2.48e-6 at v=60 from `f32` range-reduction rounding).
    let x = (-v).clamp(-80.0, 80.0);
    let t = x * std::f32::consts::LOG2_E;
    let fi = t.floor();
    let f = t - fi;
    let p = 0.999_999_9
        + f * (0.693_154_5
            + f * (0.240_141_82
                + f * (0.055_860_337 + f * (0.008_949_59 + f * 0.001_893_754))));
    let bits = ((fi as i32 + 127) as u32) << 23;
    p * f32::from_bits(bits)
}

#[inline]
pub(crate) fn silu_inplace(xs: &mut [f32]) {
    for x in xs {
        let v = *x;
        *x = v * fast_rcp_f32(1.0 + fast_exp_neg(v));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn silu_batch16_avx512f(xs: &mut [[f32; 16]]) {
    use std::arch::x86_64::*;
    unsafe {
        let v_neg80 = _mm512_set1_ps(-80.0);
        let v_pos80 = _mm512_set1_ps(80.0);
        let v_log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
        let v_one = _mm512_set1_ps(1.0);
        let v_two = _mm512_set1_ps(2.0);
        let v_c0 = _mm512_set1_ps(0.999_999_9);
        let v_c1 = _mm512_set1_ps(0.693_154_5);
        let v_c2 = _mm512_set1_ps(0.240_141_82);
        let v_c3 = _mm512_set1_ps(0.055_860_337);
        let v_c4 = _mm512_set1_ps(0.008_949_59);
        let v_c5 = _mm512_set1_ps(0.001_893_754);
        let v_127 = _mm512_set1_epi32(127);
        let v_zero = _mm512_setzero_ps();
        for row in xs.iter_mut() {
            let v = _mm512_loadu_ps(row.as_ptr());
            let neg_v = _mm512_sub_ps(v_zero, v);
            let x = _mm512_min_ps(_mm512_max_ps(neg_v, v_neg80), v_pos80);
            let t = _mm512_mul_ps(x, v_log2e);
            let fi = _mm512_roundscale_ps::<0x09>(t); // floor, no exceptions
            let f = _mm512_sub_ps(t, fi);
            let p = _mm512_fmadd_ps(f, v_c5, v_c4);
            let p = _mm512_fmadd_ps(f, p, v_c3);
            let p = _mm512_fmadd_ps(f, p, v_c2);
            let p = _mm512_fmadd_ps(f, p, v_c1);
            let p = _mm512_fmadd_ps(f, p, v_c0);
            let exp_bits =
                _mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_cvttps_epi32(fi), v_127));
            let exp_neg = _mm512_mul_ps(p, _mm512_castsi512_ps(exp_bits));
            let denom = _mm512_add_ps(v_one, exp_neg);
            let r0 = _mm512_rcp14_ps(denom);
            let r1 = _mm512_mul_ps(r0, _mm512_fnmadd_ps(denom, r0, v_two));
            _mm512_storeu_ps(row.as_mut_ptr(), _mm512_mul_ps(v, r1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_batch16_avx2(xs: &mut [[f32; 16]]) {
    use std::arch::x86_64::*;
    unsafe {
        let v_neg80 = _mm256_set1_ps(-80.0);
        let v_pos80 = _mm256_set1_ps(80.0);
        let v_log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let v_one = _mm256_set1_ps(1.0);
        let v_two = _mm256_set1_ps(2.0);
        let v_c0 = _mm256_set1_ps(0.999_999_9);
        let v_c1 = _mm256_set1_ps(0.693_154_5);
        let v_c2 = _mm256_set1_ps(0.240_141_82);
        let v_c3 = _mm256_set1_ps(0.055_860_337);
        let v_c4 = _mm256_set1_ps(0.008_949_59);
        let v_c5 = _mm256_set1_ps(0.001_893_754);
        let v_127 = _mm256_set1_epi32(127);
        let v_zero = _mm256_setzero_ps();
        for row in xs.iter_mut() {
            let ptr = row.as_mut_ptr();
            for off in [0usize, 8usize] {
                let v = _mm256_loadu_ps(ptr.add(off));
                let neg_v = _mm256_sub_ps(v_zero, v);
                let x = _mm256_min_ps(_mm256_max_ps(neg_v, v_neg80), v_pos80);
                let t = _mm256_mul_ps(x, v_log2e);
                let fi = _mm256_floor_ps(t);
                let f = _mm256_sub_ps(t, fi);
                let p = _mm256_fmadd_ps(f, v_c5, v_c4);
                let p = _mm256_fmadd_ps(f, p, v_c3);
                let p = _mm256_fmadd_ps(f, p, v_c2);
                let p = _mm256_fmadd_ps(f, p, v_c1);
                let p = _mm256_fmadd_ps(f, p, v_c0);
                let exp_bits =
                    _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvttps_epi32(fi), v_127));
                let exp_neg = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
                let denom = _mm256_add_ps(v_one, exp_neg);
                let r0 = _mm256_rcp_ps(denom);
                let r1 = _mm256_mul_ps(r0, _mm256_fnmadd_ps(denom, r0, v_two));
                _mm256_storeu_ps(ptr.add(off), _mm256_mul_ps(v, r1));
            }
        }
    }
}

#[inline]
pub(crate) fn silu_batch16(xs: &mut [[f32; 16]]) {
    #[cfg(target_arch = "x86_64")]
    match x86_simd_level() {
        X86SimdLevel::Avx512Bf16 | X86SimdLevel::Avx512F => {
            unsafe {
                silu_batch16_avx512f(xs);
            }
            return;
        }
        X86SimdLevel::Avx2Fma => {
            unsafe {
                silu_batch16_avx2(xs);
            }
            return;
        }
        X86SimdLevel::Scalar => {}
    }
    for row in xs {
        for v in row.iter_mut() {
            let x = *v;
            *v = x / (1.0 + fast_exp_neg(x));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn layer_norm_batch16_avx512f(
    ln: &LayerNormWeights,
    x: &[[f32; 16]],
    out: &mut [[f32; 16]],
) {
    use std::arch::x86_64::*;
    unsafe {
        let len = x.len();
        let inv_n = _mm512_set1_ps(1.0 / len as f32);
        let mut sum = _mm512_setzero_ps();
        for row in x {
            sum = _mm512_add_ps(sum, _mm512_loadu_ps(row.as_ptr()));
        }
        let mean = _mm512_mul_ps(sum, inv_n);
        let mut var = _mm512_setzero_ps();
        for row in x {
            let d = _mm512_sub_ps(_mm512_loadu_ps(row.as_ptr()), mean);
            var = _mm512_fmadd_ps(d, d, var);
        }
        let v_eps = _mm512_set1_ps(1e-5);
        let v_half = _mm512_set1_ps(0.5);
        let v_three = _mm512_set1_ps(3.0);
        let denom = _mm512_fmadd_ps(var, inv_n, v_eps);
        let r0 = _mm512_rsqrt14_ps(denom);
        let r1 = _mm512_mul_ps(
            _mm512_mul_ps(v_half, r0),
            _mm512_fnmadd_ps(denom, _mm512_mul_ps(r0, r0), v_three),
        );
        let w = &ln.weight;
        let b = &ln.bias;
        for i in 0..len {
            let xv = _mm512_loadu_ps(x.get_unchecked(i).as_ptr());
            let sc = _mm512_mul_ps(r1, _mm512_set1_ps(*w.get_unchecked(i)));
            let bv = _mm512_set1_ps(*b.get_unchecked(i));
            let res = _mm512_fmadd_ps(_mm512_sub_ps(xv, mean), sc, bv);
            _mm512_storeu_ps(out.get_unchecked_mut(i).as_mut_ptr(), res);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm_batch16_avx2(ln: &LayerNormWeights, x: &[[f32; 16]], out: &mut [[f32; 16]]) {
    use std::arch::x86_64::*;
    unsafe {
        let len = x.len();
        let inv_n = _mm256_set1_ps(1.0 / len as f32);
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        for row in x {
            let p = row.as_ptr();
            s0 = _mm256_add_ps(s0, _mm256_loadu_ps(p));
            s1 = _mm256_add_ps(s1, _mm256_loadu_ps(p.add(8)));
        }
        let m0 = _mm256_mul_ps(s0, inv_n);
        let m1 = _mm256_mul_ps(s1, inv_n);
        let mut v0 = _mm256_setzero_ps();
        let mut v1 = _mm256_setzero_ps();
        for row in x {
            let p = row.as_ptr();
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(p), m0);
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(p.add(8)), m1);
            v0 = _mm256_fmadd_ps(d0, d0, v0);
            v1 = _mm256_fmadd_ps(d1, d1, v1);
        }
        let v_eps = _mm256_set1_ps(1e-5);
        let v_half = _mm256_set1_ps(0.5);
        let v_three = _mm256_set1_ps(3.0);
        let den0 = _mm256_fmadd_ps(v0, inv_n, v_eps);
        let den1 = _mm256_fmadd_ps(v1, inv_n, v_eps);
        let r0a = _mm256_rsqrt_ps(den0);
        let r1a = _mm256_rsqrt_ps(den1);
        let is0 = _mm256_mul_ps(
            _mm256_mul_ps(v_half, r0a),
            _mm256_fnmadd_ps(den0, _mm256_mul_ps(r0a, r0a), v_three),
        );
        let is1 = _mm256_mul_ps(
            _mm256_mul_ps(v_half, r1a),
            _mm256_fnmadd_ps(den1, _mm256_mul_ps(r1a, r1a), v_three),
        );
        let w = &ln.weight;
        let b = &ln.bias;
        for i in 0..len {
            let xp = x.get_unchecked(i).as_ptr();
            let op = out.get_unchecked_mut(i).as_mut_ptr();
            let wv = _mm256_set1_ps(*w.get_unchecked(i));
            let bv = _mm256_set1_ps(*b.get_unchecked(i));
            let sc0 = _mm256_mul_ps(is0, wv);
            let sc1 = _mm256_mul_ps(is1, wv);
            _mm256_storeu_ps(op, _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(xp), m0), sc0, bv));
            _mm256_storeu_ps(
                op.add(8),
                _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(8)), m1), sc1, bv),
            );
        }
    }
}

pub(crate) fn layer_norm_batch16(ln: &LayerNormWeights, x: &[[f32; 16]], out: &mut [[f32; 16]]) {
    #[cfg(target_arch = "x86_64")]
    match x86_simd_level() {
        X86SimdLevel::Avx512Bf16 | X86SimdLevel::Avx512F => {
            unsafe {
                layer_norm_batch16_avx512f(ln, x, out);
            }
            return;
        }
        X86SimdLevel::Avx2Fma => {
            unsafe {
                layer_norm_batch16_avx2(ln, x, out);
            }
            return;
        }
        X86SimdLevel::Scalar => {}
    }
    let n = x.len() as f32;
    let inv_n = 1.0 / n;
    let mut mean = [0.0f32; 16];
    for row in x {
        for b in 0..16 {
            mean[b] += row[b];
        }
    }
    for b in 0..16 {
        mean[b] *= inv_n;
    }
    let mut var = [0.0f32; 16];
    for row in x {
        for b in 0..16 {
            let d = row[b] - mean[b];
            var[b] += d * d;
        }
    }
    let mut inv_std = [0.0f32; 16];
    for b in 0..16 {
        inv_std[b] = fast_rsqrt_f32(var[b] * inv_n + 1e-5);
    }
    for i in 0..x.len() {
        let w = ln.weight[i];
        let bias = ln.bias[i];
        let xi = &x[i];
        let oi = &mut out[i];
        for b in 0..16 {
            oi[b] = (xi[b] - mean[b]) * inv_std[b] * w + bias;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn linear_batch16_bf16(lin: &LinearWeights, x: &[[f32; 16]], out: &mut [[f32; 16]]) {
    use std::arch::asm;
    use std::arch::x86_64::*;
    unsafe {
        let in_dim = lin.in_dim;
        let out_dim = lin.out_dim;
        let k2 = (in_dim + 1) / 2;

        // Pack pairs of consecutive channels [2k, 2k+1] into BF16 u32 lanes for 16 combos:
        // Zero dynamic range loss — matches Blackwell BF16 training precision natively!
        let mut x_packed = [[0u32; 16]; 256]; // supports up to in_dim = 512
        debug_assert!(k2 <= 256);
        let v_round = _mm512_set1_epi32(0x7FFF);
        let v_one = _mm512_set1_epi32(1);
        let v_zero = _mm512_setzero_si512();
        let v_hi_mask = _mm512_set1_epi32(0xFFFF_0000u32 as i32);
        for k in 0..k2 {
            let j0 = k * 2;
            let b0 = _mm512_castps_si512(_mm512_loadu_ps(x.get_unchecked(j0).as_ptr()));
            let r0 = _mm512_add_epi32(
                b0,
                _mm512_add_epi32(v_round, _mm512_and_si512(_mm512_srli_epi32::<16>(b0), v_one)),
            );
            let lo = _mm512_srli_epi32::<16>(r0);
            let hi = if j0 + 1 < in_dim {
                let b1 = _mm512_castps_si512(_mm512_loadu_ps(x.get_unchecked(j0 + 1).as_ptr()));
                let r1 = _mm512_add_epi32(
                    b1,
                    _mm512_add_epi32(
                        v_round,
                        _mm512_and_si512(_mm512_srli_epi32::<16>(b1), v_one),
                    ),
                );
                _mm512_and_si512(r1, v_hi_mask)
            } else {
                v_zero
            };
            _mm512_storeu_si512(
                x_packed.get_unchecked_mut(k).as_mut_ptr() as *mut __m512i,
                _mm512_or_si512(lo, hi),
            );
        }

        // 8-row output-blocked AVX-512 BF16 GEMM (`vdpbf16ps`): 32 BF16 MACs/instruction in FP32!
        let w32 = &lin.bf16.w_bf16_u32;
        let bias = &lin.bias;
        let mut o = 0usize;
        while o + 8 <= out_dim {
            let mut a0 = _mm512_set1_ps(*bias.get_unchecked(o));
            let mut a1 = _mm512_set1_ps(*bias.get_unchecked(o + 1));
            let mut a2 = _mm512_set1_ps(*bias.get_unchecked(o + 2));
            let mut a3 = _mm512_set1_ps(*bias.get_unchecked(o + 3));
            let mut a4 = _mm512_set1_ps(*bias.get_unchecked(o + 4));
            let mut a5 = _mm512_set1_ps(*bias.get_unchecked(o + 5));
            let mut a6 = _mm512_set1_ps(*bias.get_unchecked(o + 6));
            let mut a7 = _mm512_set1_ps(*bias.get_unchecked(o + 7));

            let base = o * k2;
            for k in 0..k2 {
                let xv = _mm512_loadu_si512(x_packed.get_unchecked(k).as_ptr() as *const __m512i);
                let w0 = _mm512_set1_epi32(*w32.get_unchecked(base + k) as i32);
                let w1 = _mm512_set1_epi32(*w32.get_unchecked(base + k2 + k) as i32);
                let w2 = _mm512_set1_epi32(*w32.get_unchecked(base + 2 * k2 + k) as i32);
                let w3 = _mm512_set1_epi32(*w32.get_unchecked(base + 3 * k2 + k) as i32);
                let w4 = _mm512_set1_epi32(*w32.get_unchecked(base + 4 * k2 + k) as i32);
                let w5 = _mm512_set1_epi32(*w32.get_unchecked(base + 5 * k2 + k) as i32);
                let w6 = _mm512_set1_epi32(*w32.get_unchecked(base + 6 * k2 + k) as i32);
                let w7 = _mm512_set1_epi32(*w32.get_unchecked(base + 7 * k2 + k) as i32);
                asm!(
                    "vdpbf16ps {a0}, {x}, {w0}",
                    "vdpbf16ps {a1}, {x}, {w1}",
                    "vdpbf16ps {a2}, {x}, {w2}",
                    "vdpbf16ps {a3}, {x}, {w3}",
                    "vdpbf16ps {a4}, {x}, {w4}",
                    "vdpbf16ps {a5}, {x}, {w5}",
                    "vdpbf16ps {a6}, {x}, {w6}",
                    "vdpbf16ps {a7}, {x}, {w7}",
                    a0 = inout(zmm_reg) a0,
                    a1 = inout(zmm_reg) a1,
                    a2 = inout(zmm_reg) a2,
                    a3 = inout(zmm_reg) a3,
                    a4 = inout(zmm_reg) a4,
                    a5 = inout(zmm_reg) a5,
                    a6 = inout(zmm_reg) a6,
                    a7 = inout(zmm_reg) a7,
                    x = in(zmm_reg) xv,
                    w0 = in(zmm_reg) w0,
                    w1 = in(zmm_reg) w1,
                    w2 = in(zmm_reg) w2,
                    w3 = in(zmm_reg) w3,
                    w4 = in(zmm_reg) w4,
                    w5 = in(zmm_reg) w5,
                    w6 = in(zmm_reg) w6,
                    w7 = in(zmm_reg) w7,
                    options(pure, nomem, nostack),
                );
            }
            _mm512_storeu_ps(out.get_unchecked_mut(o).as_mut_ptr(), a0);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 1).as_mut_ptr(), a1);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 2).as_mut_ptr(), a2);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 3).as_mut_ptr(), a3);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 4).as_mut_ptr(), a4);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 5).as_mut_ptr(), a5);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 6).as_mut_ptr(), a6);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 7).as_mut_ptr(), a7);
            o += 8;
        }
        while o < out_dim {
            let mut a0 = _mm512_set1_ps(*bias.get_unchecked(o));
            let base = o * k2;
            for k in 0..k2 {
                let xv = _mm512_loadu_si512(x_packed.get_unchecked(k).as_ptr() as *const __m512i);
                let w0 = _mm512_set1_epi32(*w32.get_unchecked(base + k) as i32);
                asm!(
                    "vdpbf16ps {a0}, {x}, {w0}",
                    a0 = inout(zmm_reg) a0,
                    x = in(zmm_reg) xv,
                    w0 = in(zmm_reg) w0,
                    options(pure, nomem, nostack),
                );
            }
            _mm512_storeu_ps(out.get_unchecked_mut(o).as_mut_ptr(), a0);
            o += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn linear_batch16_avx512f(lin: &LinearWeights, x: &[[f32; 16]], out: &mut [[f32; 16]]) {
    use std::arch::x86_64::*;
    unsafe {
        let in_dim = lin.in_dim;
        let out_dim = lin.out_dim;
        let w = &lin.weight;
        let bias = &lin.bias;
        let mut o = 0usize;
        while o + 8 <= out_dim {
            let mut a0 = _mm512_set1_ps(*bias.get_unchecked(o));
            let mut a1 = _mm512_set1_ps(*bias.get_unchecked(o + 1));
            let mut a2 = _mm512_set1_ps(*bias.get_unchecked(o + 2));
            let mut a3 = _mm512_set1_ps(*bias.get_unchecked(o + 3));
            let mut a4 = _mm512_set1_ps(*bias.get_unchecked(o + 4));
            let mut a5 = _mm512_set1_ps(*bias.get_unchecked(o + 5));
            let mut a6 = _mm512_set1_ps(*bias.get_unchecked(o + 6));
            let mut a7 = _mm512_set1_ps(*bias.get_unchecked(o + 7));
            let base = o * in_dim;
            for j in 0..in_dim {
                let xv = _mm512_loadu_ps(x.get_unchecked(j).as_ptr());
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(*w.get_unchecked(base + j)), xv, a0);
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(*w.get_unchecked(base + in_dim + j)), xv, a1);
                a2 = _mm512_fmadd_ps(
                    _mm512_set1_ps(*w.get_unchecked(base + 2 * in_dim + j)),
                    xv,
                    a2,
                );
                a3 = _mm512_fmadd_ps(
                    _mm512_set1_ps(*w.get_unchecked(base + 3 * in_dim + j)),
                    xv,
                    a3,
                );
                a4 = _mm512_fmadd_ps(
                    _mm512_set1_ps(*w.get_unchecked(base + 4 * in_dim + j)),
                    xv,
                    a4,
                );
                a5 = _mm512_fmadd_ps(
                    _mm512_set1_ps(*w.get_unchecked(base + 5 * in_dim + j)),
                    xv,
                    a5,
                );
                a6 = _mm512_fmadd_ps(
                    _mm512_set1_ps(*w.get_unchecked(base + 6 * in_dim + j)),
                    xv,
                    a6,
                );
                a7 = _mm512_fmadd_ps(
                    _mm512_set1_ps(*w.get_unchecked(base + 7 * in_dim + j)),
                    xv,
                    a7,
                );
            }
            _mm512_storeu_ps(out.get_unchecked_mut(o).as_mut_ptr(), a0);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 1).as_mut_ptr(), a1);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 2).as_mut_ptr(), a2);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 3).as_mut_ptr(), a3);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 4).as_mut_ptr(), a4);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 5).as_mut_ptr(), a5);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 6).as_mut_ptr(), a6);
            _mm512_storeu_ps(out.get_unchecked_mut(o + 7).as_mut_ptr(), a7);
            o += 8;
        }
        while o < out_dim {
            let mut a0 = _mm512_set1_ps(*bias.get_unchecked(o));
            let base = o * in_dim;
            for j in 0..in_dim {
                let xv = _mm512_loadu_ps(x.get_unchecked(j).as_ptr());
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(*w.get_unchecked(base + j)), xv, a0);
            }
            _mm512_storeu_ps(out.get_unchecked_mut(o).as_mut_ptr(), a0);
            o += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_batch16_avx2(lin: &LinearWeights, x: &[[f32; 16]], out: &mut [[f32; 16]]) {
    use std::arch::x86_64::*;
    unsafe {
        let in_dim = lin.in_dim;
        let out_dim = lin.out_dim;
        let w = &lin.weight;
        let bias = &lin.bias;
        let mut o = 0usize;
        while o + 4 <= out_dim {
            let mut a0_lo = _mm256_set1_ps(*bias.get_unchecked(o));
            let mut a0_hi = a0_lo;
            let mut a1_lo = _mm256_set1_ps(*bias.get_unchecked(o + 1));
            let mut a1_hi = a1_lo;
            let mut a2_lo = _mm256_set1_ps(*bias.get_unchecked(o + 2));
            let mut a2_hi = a2_lo;
            let mut a3_lo = _mm256_set1_ps(*bias.get_unchecked(o + 3));
            let mut a3_hi = a3_lo;
            let base = o * in_dim;
            for j in 0..in_dim {
                let xp = x.get_unchecked(j).as_ptr();
                let x_lo = _mm256_loadu_ps(xp);
                let x_hi = _mm256_loadu_ps(xp.add(8));
                let w0 = _mm256_set1_ps(*w.get_unchecked(base + j));
                let w1 = _mm256_set1_ps(*w.get_unchecked(base + in_dim + j));
                let w2 = _mm256_set1_ps(*w.get_unchecked(base + 2 * in_dim + j));
                let w3 = _mm256_set1_ps(*w.get_unchecked(base + 3 * in_dim + j));
                a0_lo = _mm256_fmadd_ps(w0, x_lo, a0_lo);
                a0_hi = _mm256_fmadd_ps(w0, x_hi, a0_hi);
                a1_lo = _mm256_fmadd_ps(w1, x_lo, a1_lo);
                a1_hi = _mm256_fmadd_ps(w1, x_hi, a1_hi);
                a2_lo = _mm256_fmadd_ps(w2, x_lo, a2_lo);
                a2_hi = _mm256_fmadd_ps(w2, x_hi, a2_hi);
                a3_lo = _mm256_fmadd_ps(w3, x_lo, a3_lo);
                a3_hi = _mm256_fmadd_ps(w3, x_hi, a3_hi);
            }
            let p0 = out.get_unchecked_mut(o).as_mut_ptr();
            _mm256_storeu_ps(p0, a0_lo);
            _mm256_storeu_ps(p0.add(8), a0_hi);
            let p1 = out.get_unchecked_mut(o + 1).as_mut_ptr();
            _mm256_storeu_ps(p1, a1_lo);
            _mm256_storeu_ps(p1.add(8), a1_hi);
            let p2 = out.get_unchecked_mut(o + 2).as_mut_ptr();
            _mm256_storeu_ps(p2, a2_lo);
            _mm256_storeu_ps(p2.add(8), a2_hi);
            let p3 = out.get_unchecked_mut(o + 3).as_mut_ptr();
            _mm256_storeu_ps(p3, a3_lo);
            _mm256_storeu_ps(p3.add(8), a3_hi);
            o += 4;
        }
        while o < out_dim {
            let mut a0_lo = _mm256_set1_ps(*bias.get_unchecked(o));
            let mut a0_hi = a0_lo;
            let base = o * in_dim;
            for j in 0..in_dim {
                let xp = x.get_unchecked(j).as_ptr();
                let w0 = _mm256_set1_ps(*w.get_unchecked(base + j));
                a0_lo = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), a0_lo);
                a0_hi = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(8)), a0_hi);
            }
            let p0 = out.get_unchecked_mut(o).as_mut_ptr();
            _mm256_storeu_ps(p0, a0_lo);
            _mm256_storeu_ps(p0.add(8), a0_hi);
            o += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fuse_polar_readout_row_avx512f(
    dst: &mut [f32],
    p00: &[f32],
    p10: &[f32],
    p01: &[f32],
    p11: &[f32],
    q0: &[f32],
    q1: &[f32],
    wg: &[f32],
    bt: &[f32],
    sw00: f32,
    sw10: f32,
    sw01: f32,
    sw11: f32,
    sm0: f32,
    sm1: f32,
    smu: f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let n = dst.len();
        let vw00 = _mm512_set1_ps(sw00);
        let vw10 = _mm512_set1_ps(sw10);
        let vw01 = _mm512_set1_ps(sw01);
        let vw11 = _mm512_set1_ps(sw11);
        let vm0 = _mm512_set1_ps(sm0);
        let vm1 = _mm512_set1_ps(sm1);
        let vmu = _mm512_set1_ps(smu);
        let mut i = 0usize;
        while i + 16 <= n {
            let mut acc = _mm512_loadu_ps(bt.as_ptr().add(i));
            acc = _mm512_fmadd_ps(vmu, _mm512_loadu_ps(wg.as_ptr().add(i)), acc);
            acc = _mm512_fmadd_ps(vw00, _mm512_loadu_ps(p00.as_ptr().add(i)), acc);
            acc = _mm512_fmadd_ps(vw10, _mm512_loadu_ps(p10.as_ptr().add(i)), acc);
            acc = _mm512_fmadd_ps(vw01, _mm512_loadu_ps(p01.as_ptr().add(i)), acc);
            acc = _mm512_fmadd_ps(vw11, _mm512_loadu_ps(p11.as_ptr().add(i)), acc);
            acc = _mm512_fmadd_ps(vm0, _mm512_loadu_ps(q0.as_ptr().add(i)), acc);
            acc = _mm512_fmadd_ps(vm1, _mm512_loadu_ps(q1.as_ptr().add(i)), acc);
            _mm512_storeu_ps(dst.as_mut_ptr().add(i), acc);
            i += 16;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = *bt.get_unchecked(i)
                + smu * *wg.get_unchecked(i)
                + sw00 * *p00.get_unchecked(i)
                + sw10 * *p10.get_unchecked(i)
                + sw01 * *p01.get_unchecked(i)
                + sw11 * *p11.get_unchecked(i)
                + sm0 * *q0.get_unchecked(i)
                + sm1 * *q1.get_unchecked(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fuse_polar_readout_row_avx2(
    dst: &mut [f32],
    p00: &[f32],
    p10: &[f32],
    p01: &[f32],
    p11: &[f32],
    q0: &[f32],
    q1: &[f32],
    wg: &[f32],
    bt: &[f32],
    sw00: f32,
    sw10: f32,
    sw01: f32,
    sw11: f32,
    sm0: f32,
    sm1: f32,
    smu: f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let n = dst.len();
        let vw00 = _mm256_set1_ps(sw00);
        let vw10 = _mm256_set1_ps(sw10);
        let vw01 = _mm256_set1_ps(sw01);
        let vw11 = _mm256_set1_ps(sw11);
        let vm0 = _mm256_set1_ps(sm0);
        let vm1 = _mm256_set1_ps(sm1);
        let vmu = _mm256_set1_ps(smu);
        let mut i = 0usize;
        while i + 8 <= n {
            let mut acc = _mm256_loadu_ps(bt.as_ptr().add(i));
            acc = _mm256_fmadd_ps(vmu, _mm256_loadu_ps(wg.as_ptr().add(i)), acc);
            acc = _mm256_fmadd_ps(vw00, _mm256_loadu_ps(p00.as_ptr().add(i)), acc);
            acc = _mm256_fmadd_ps(vw10, _mm256_loadu_ps(p10.as_ptr().add(i)), acc);
            acc = _mm256_fmadd_ps(vw01, _mm256_loadu_ps(p01.as_ptr().add(i)), acc);
            acc = _mm256_fmadd_ps(vw11, _mm256_loadu_ps(p11.as_ptr().add(i)), acc);
            acc = _mm256_fmadd_ps(vm0, _mm256_loadu_ps(q0.as_ptr().add(i)), acc);
            acc = _mm256_fmadd_ps(vm1, _mm256_loadu_ps(q1.as_ptr().add(i)), acc);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), acc);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = *bt.get_unchecked(i)
                + smu * *wg.get_unchecked(i)
                + sw00 * *p00.get_unchecked(i)
                + sw10 * *p10.get_unchecked(i)
                + sw01 * *p01.get_unchecked(i)
                + sw11 * *p11.get_unchecked(i)
                + sm0 * *q0.get_unchecked(i)
                + sm1 * *q1.get_unchecked(i);
            i += 1;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fuse_polar_readout_row(
    dst: &mut [f32],
    p00: &[f32],
    p10: &[f32],
    p01: &[f32],
    p11: &[f32],
    q0: &[f32],
    q1: &[f32],
    wg: &[f32],
    bt: &[f32],
    sw00: f32,
    sw10: f32,
    sw01: f32,
    sw11: f32,
    sm0: f32,
    sm1: f32,
    smu: f32,
) {
    #[cfg(target_arch = "x86_64")]
    match x86_simd_level() {
        X86SimdLevel::Avx512Bf16 | X86SimdLevel::Avx512F => {
            unsafe {
                fuse_polar_readout_row_avx512f(
                    dst, p00, p10, p01, p11, q0, q1, wg, bt, sw00, sw10, sw01, sw11, sm0, sm1, smu,
                );
            }
            return;
        }
        X86SimdLevel::Avx2Fma => {
            unsafe {
                fuse_polar_readout_row_avx2(
                    dst, p00, p10, p01, p11, q0, q1, wg, bt, sw00, sw10, sw01, sw11, sm0, sm1, smu,
                );
            }
            return;
        }
        X86SimdLevel::Scalar => {}
    }
    for d in 0..dst.len() {
        dst[d] = bt[d]
            + smu * wg[d]
            + sw00 * p00[d]
            + sw10 * p10[d]
            + sw01 * p01[d]
            + sw11 * p11[d]
            + sm0 * q0[d]
            + sm1 * q1[d];
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fast_rel_attn_head_impl(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    o_h: &mut [f32],
    rb_h: &[f32],
    n_tok: usize,
    dh: usize,
    be: usize,
    n_lanes: usize,
    rel_stride: usize,
    scale: f32,
) {
    let mut scores = [0.0f32; 128];
    for i in 0..n_tok {
        let qi = &q_h[i * dh..(i + 1) * dh];
        let li = i / be;
        let bi = i % be;
        let mut max_s = f32::NEG_INFINITY;
        for lj in 0..n_lanes {
            let pair_off = (li * n_lanes + lj) * rel_stride + bi + be - 1;
            let j_base = lj * be;
            for bj in 0..be {
                let j = j_base + bj;
                let kj = &k_h[j * dh..(j + 1) * dh];
                let mut dot = 0.0f32;
                for d in 0..dh {
                    dot += qi[d] * kj[d];
                }
                let s = dot * scale + rb_h[pair_off - bj];
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
        }
        let mut denom = 0.0f32;
        for j in 0..n_tok {
            let a = fast_exp_neg(max_s - scores[j]);
            scores[j] = a;
            denom += a;
        }
        let inv_d = 1.0 / denom.max(1e-12);
        let dst = &mut o_h[i * dh..(i + 1) * dh];
        for d in 0..dh {
            dst[d] = 0.0;
        }
        for j in 0..n_tok {
            let a = scores[j] * inv_d;
            let vj = &v_h[j * dh..(j + 1) * dh];
            for d in 0..dh {
                dst[d] += a * vj[d];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fast_rel_attn_head_avx512f(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    o_h: &mut [f32],
    rb_h: &[f32],
    n_tok: usize,
    dh: usize,
    be: usize,
    n_lanes: usize,
    rel_stride: usize,
    scale: f32,
) {
    fast_rel_attn_head_impl(q_h, k_h, v_h, o_h, rb_h, n_tok, dh, be, n_lanes, rel_stride, scale);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fast_rel_attn_head_avx2(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    o_h: &mut [f32],
    rb_h: &[f32],
    n_tok: usize,
    dh: usize,
    be: usize,
    n_lanes: usize,
    rel_stride: usize,
    scale: f32,
) {
    fast_rel_attn_head_impl(q_h, k_h, v_h, o_h, rb_h, n_tok, dh, be, n_lanes, rel_stride, scale);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fast_rel_attn_head(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    o_h: &mut [f32],
    rb_h: &[f32],
    n_tok: usize,
    dh: usize,
    be: usize,
    n_lanes: usize,
    rel_stride: usize,
    scale: f32,
) {
    #[cfg(target_arch = "x86_64")]
    match x86_simd_level() {
        X86SimdLevel::Avx512Bf16 | X86SimdLevel::Avx512F => {
            unsafe {
                fast_rel_attn_head_avx512f(
                    q_h, k_h, v_h, o_h, rb_h, n_tok, dh, be, n_lanes, rel_stride, scale,
                );
            }
            return;
        }
        X86SimdLevel::Avx2Fma => {
            unsafe {
                fast_rel_attn_head_avx2(
                    q_h, k_h, v_h, o_h, rb_h, n_tok, dh, be, n_lanes, rel_stride, scale,
                );
            }
            return;
        }
        X86SimdLevel::Scalar => {}
    }
    fast_rel_attn_head_impl(q_h, k_h, v_h, o_h, rb_h, n_tok, dh, be, n_lanes, rel_stride, scale);
}

pub(crate) fn linear_batch16(lin: &LinearWeights, x: &[[f32; 16]], out: &mut [[f32; 16]]) {
    #[cfg(target_arch = "x86_64")]
    match x86_simd_level() {
        X86SimdLevel::Avx512Bf16 => {
            if lin.in_dim >= 16 && lin.out_dim >= 8 && lin.in_dim <= 512 {
                unsafe {
                    linear_batch16_bf16(lin, x, out);
                }
            } else {
                unsafe {
                    linear_batch16_avx512f(lin, x, out);
                }
            }
            return;
        }
        X86SimdLevel::Avx512F => {
            unsafe {
                linear_batch16_avx512f(lin, x, out);
            }
            return;
        }
        X86SimdLevel::Avx2Fma => {
            unsafe {
                linear_batch16_avx2(lin, x, out);
            }
            return;
        }
        X86SimdLevel::Scalar => {}
    }
    let in_dim = lin.in_dim;
    let out_dim = lin.out_dim;
    let mut o = 0usize;
    while o + 4 <= out_dim {
        let r0 = &lin.weight[o * in_dim..(o + 1) * in_dim];
        let r1 = &lin.weight[(o + 1) * in_dim..(o + 2) * in_dim];
        let r2 = &lin.weight[(o + 2) * in_dim..(o + 3) * in_dim];
        let r3 = &lin.weight[(o + 3) * in_dim..(o + 4) * in_dim];
        let mut a0 = [lin.bias[o]; 16];
        let mut a1 = [lin.bias[o + 1]; 16];
        let mut a2 = [lin.bias[o + 2]; 16];
        let mut a3 = [lin.bias[o + 3]; 16];
        for j in 0..in_dim {
            let w0 = r0[j];
            let w1 = r1[j];
            let w2 = r2[j];
            let w3 = r3[j];
            let xj = &x[j];
            for b in 0..16 {
                let xv = xj[b];
                a0[b] += w0 * xv;
                a1[b] += w1 * xv;
                a2[b] += w2 * xv;
                a3[b] += w3 * xv;
            }
        }
        out[o] = a0;
        out[o + 1] = a1;
        out[o + 2] = a2;
        out[o + 3] = a3;
        o += 4;
    }
    while o < out_dim {
        let row = &lin.weight[o * in_dim..(o + 1) * in_dim];
        let mut acc = [lin.bias[o]; 16];
        for j in 0..in_dim {
            let w = row[j];
            let xj = &x[j];
            for b in 0..16 {
                acc[b] += w * xj[b];
            }
        }
        out[o] = acc;
        o += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn linear_forward_bf16(lin: &LinearWeights, x: &[f32], out: &mut [f32]) {
    use std::arch::asm;
    use std::arch::x86_64::*;
    unsafe {
        let in_dim = lin.in_dim;
        let out_dim = lin.out_dim;
        let in_pad32 = lin.bf16.in_pad32;
        let chunks = in_pad32 / 32;

        let mut x_bf16 = [0u16; 1024]; // supports up to in_dim = 1024
        debug_assert!(in_pad32 <= 1024);
        for j in 0..in_dim {
            *x_bf16.get_unchecked_mut(j) = f32_to_bf16(*x.get_unchecked(j));
        }

        let w_bf16 = &lin.bf16.w_bf16;
        let bias = &lin.bias;
        let xp = x_bf16.as_ptr();

        let mut o = 0usize;
        while o + 4 <= out_dim {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let p0 = w_bf16.as_ptr().add(o * in_pad32);
            let p1 = w_bf16.as_ptr().add((o + 1) * in_pad32);
            let p2 = w_bf16.as_ptr().add((o + 2) * in_pad32);
            let p3 = w_bf16.as_ptr().add((o + 3) * in_pad32);
            for c in 0..chunks {
                let off = c * 32;
                let xv = _mm512_loadu_si512(xp.add(off) as *const __m512i);
                let w0 = _mm512_loadu_si512(p0.add(off) as *const __m512i);
                let w1 = _mm512_loadu_si512(p1.add(off) as *const __m512i);
                let w2 = _mm512_loadu_si512(p2.add(off) as *const __m512i);
                let w3 = _mm512_loadu_si512(p3.add(off) as *const __m512i);
                asm!(
                    "vdpbf16ps {a0}, {x}, {w0}",
                    "vdpbf16ps {a1}, {x}, {w1}",
                    "vdpbf16ps {a2}, {x}, {w2}",
                    "vdpbf16ps {a3}, {x}, {w3}",
                    a0 = inout(zmm_reg) a0,
                    a1 = inout(zmm_reg) a1,
                    a2 = inout(zmm_reg) a2,
                    a3 = inout(zmm_reg) a3,
                    x = in(zmm_reg) xv,
                    w0 = in(zmm_reg) w0,
                    w1 = in(zmm_reg) w1,
                    w2 = in(zmm_reg) w2,
                    w3 = in(zmm_reg) w3,
                    options(pure, nomem, nostack),
                );
            }
            *out.get_unchecked_mut(o) = *bias.get_unchecked(o) + _mm512_reduce_add_ps(a0);
            *out.get_unchecked_mut(o + 1) = *bias.get_unchecked(o + 1) + _mm512_reduce_add_ps(a1);
            *out.get_unchecked_mut(o + 2) = *bias.get_unchecked(o + 2) + _mm512_reduce_add_ps(a2);
            *out.get_unchecked_mut(o + 3) = *bias.get_unchecked(o + 3) + _mm512_reduce_add_ps(a3);
            o += 4;
        }
        while o < out_dim {
            let mut a0 = _mm512_setzero_ps();
            let p0 = w_bf16.as_ptr().add(o * in_pad32);
            for c in 0..chunks {
                let off = c * 32;
                let xv = _mm512_loadu_si512(xp.add(off) as *const __m512i);
                let w0 = _mm512_loadu_si512(p0.add(off) as *const __m512i);
                asm!(
                    "vdpbf16ps {a0}, {x}, {w0}",
                    a0 = inout(zmm_reg) a0,
                    x = in(zmm_reg) xv,
                    w0 = in(zmm_reg) w0,
                    options(pure, nomem, nostack),
                );
            }
            *out.get_unchecked_mut(o) = *bias.get_unchecked(o) + _mm512_reduce_add_ps(a0);
            o += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_f32_avx512f(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let len = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut s0 = _mm512_setzero_ps();
        let mut s1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= len {
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), s0);
            s1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(ap.add(i + 16)),
                _mm512_loadu_ps(bp.add(i + 16)),
                s1,
            );
            i += 32;
        }
        while i + 16 <= len {
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), s0);
            i += 16;
        }
        let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
        while i < len {
            acc += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let len = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= len {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
            s1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                s1,
            );
            i += 16;
        }
        while i + 8 <= len {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
            i += 8;
        }
        let mut acc = hsum256_ps(_mm256_add_ps(s0, s1));
        while i < len {
            acc += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn axpy_f32_avx512f(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    unsafe {
        let len = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let sv = _mm512_set1_ps(scale);
        let mut i = 0usize;
        while i + 16 <= len {
            let dv = _mm512_loadu_ps(dp.add(i));
            let xv = _mm512_loadu_ps(sp.add(i));
            _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(xv, sv, dv));
            i += 16;
        }
        while i < len {
            *dp.add(i) += *sp.add(i) * scale;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    unsafe {
        let len = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let sv = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= len {
            let dv = _mm256_loadu_ps(dp.add(i));
            let xv = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(xv, sv, dv));
            i += 8;
        }
        while i < len {
            *dp.add(i) += *sp.add(i) * scale;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn linear_forward_avx512f(lin: &LinearWeights, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    unsafe {
        let in_dim = lin.in_dim;
        let out_dim = lin.out_dim;
        let wp = lin.weight.as_ptr();
        let xp = x.as_ptr();
        let bp = lin.bias.as_ptr();
        let mut o = 0usize;
        while o + 4 <= out_dim {
            let p0 = wp.add(o * in_dim);
            let p1 = wp.add((o + 1) * in_dim);
            let p2 = wp.add((o + 2) * in_dim);
            let p3 = wp.add((o + 3) * in_dim);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= in_dim {
                let xv = _mm512_loadu_ps(xp.add(j));
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(p0.add(j)), xv, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(p1.add(j)), xv, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(p2.add(j)), xv, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(p3.add(j)), xv, a3);
                j += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            let mut s1 = _mm512_reduce_add_ps(a1);
            let mut s2 = _mm512_reduce_add_ps(a2);
            let mut s3 = _mm512_reduce_add_ps(a3);
            while j < in_dim {
                let xv = *xp.add(j);
                s0 += *p0.add(j) * xv;
                s1 += *p1.add(j) * xv;
                s2 += *p2.add(j) * xv;
                s3 += *p3.add(j) * xv;
                j += 1;
            }
            *out.get_unchecked_mut(o) = *bp.add(o) + s0;
            *out.get_unchecked_mut(o + 1) = *bp.add(o + 1) + s1;
            *out.get_unchecked_mut(o + 2) = *bp.add(o + 2) + s2;
            *out.get_unchecked_mut(o + 3) = *bp.add(o + 3) + s3;
            o += 4;
        }
        while o < out_dim {
            let p0 = wp.add(o * in_dim);
            let mut a0 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= in_dim {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(p0.add(j)), _mm512_loadu_ps(xp.add(j)), a0);
                j += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            while j < in_dim {
                s0 += *p0.add(j) * *xp.add(j);
                j += 1;
            }
            *out.get_unchecked_mut(o) = *bp.add(o) + s0;
            o += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_forward_avx2(lin: &LinearWeights, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    unsafe {
        let in_dim = lin.in_dim;
        let out_dim = lin.out_dim;
        let wp = lin.weight.as_ptr();
        let xp = x.as_ptr();
        let bp = lin.bias.as_ptr();
        let mut o = 0usize;
        while o + 4 <= out_dim {
            let p0 = wp.add(o * in_dim);
            let p1 = wp.add((o + 1) * in_dim);
            let p2 = wp.add((o + 2) * in_dim);
            let p3 = wp.add((o + 3) * in_dim);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 8 <= in_dim {
                let xv = _mm256_loadu_ps(xp.add(j));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(j)), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(j)), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(j)), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(j)), xv, a3);
                j += 8;
            }
            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            let mut s2 = hsum256_ps(a2);
            let mut s3 = hsum256_ps(a3);
            while j < in_dim {
                let xv = *xp.add(j);
                s0 += *p0.add(j) * xv;
                s1 += *p1.add(j) * xv;
                s2 += *p2.add(j) * xv;
                s3 += *p3.add(j) * xv;
                j += 1;
            }
            *out.get_unchecked_mut(o) = *bp.add(o) + s0;
            *out.get_unchecked_mut(o + 1) = *bp.add(o + 1) + s1;
            *out.get_unchecked_mut(o + 2) = *bp.add(o + 2) + s2;
            *out.get_unchecked_mut(o + 3) = *bp.add(o + 3) + s3;
            o += 4;
        }
        while o < out_dim {
            let p0 = wp.add(o * in_dim);
            let mut a0 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 8 <= in_dim {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(j)), _mm256_loadu_ps(xp.add(j)), a0);
                j += 8;
            }
            let mut s0 = hsum256_ps(a0);
            while j < in_dim {
                s0 += *p0.add(j) * *xp.add(j);
                j += 1;
            }
            *out.get_unchecked_mut(o) = *bp.add(o) + s0;
            o += 1;
        }
    }
}

pub(crate) fn layer_norm_into(ln: &LayerNormWeights, x: &[f32], out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().copied().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    for (((o, &v), &w), &b) in out
        .iter_mut()
        .zip(x)
        .zip(&ln.weight)
        .zip(&ln.bias)
    {
        *o = (v - mean) * inv_std * w + b;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    match x86_simd_level() {
        X86SimdLevel::Avx512Bf16 | X86SimdLevel::Avx512F => {
            return unsafe { dot_f32_avx512f(a, b) };
        }
        X86SimdLevel::Avx2Fma => {
            return unsafe { dot_f32_avx2(a, b) };
        }
        X86SimdLevel::Scalar => {}
    }
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let chunks = a.len() / 8;
    let a_ch = &a[..chunks * 8];
    let b_ch = &b[..chunks * 8];
    for (ac, bc) in a_ch.chunks_exact(8).zip(b_ch.chunks_exact(8)) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }
    let mut rem = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for (&x, &y) in a[chunks * 8..].iter().zip(&b[chunks * 8..]) {
        rem += x * y;
    }
    rem
}

#[inline]
fn axpy_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    match x86_simd_level() {
        X86SimdLevel::Avx512Bf16 | X86SimdLevel::Avx512F => {
            unsafe {
                axpy_f32_avx512f(dst, src, scale);
            }
            return;
        }
        X86SimdLevel::Avx2Fma => {
            unsafe {
                axpy_f32_avx2(dst, src, scale);
            }
            return;
        }
        X86SimdLevel::Scalar => {}
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s * scale;
    }
}

pub(crate) fn linear_forward(lin: &LinearWeights, x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    match x86_simd_level() {
        X86SimdLevel::Avx512Bf16 => {
            if lin.in_dim >= 32 && lin.out_dim >= 16 && lin.bf16.in_pad32 <= 1024 {
                unsafe {
                    linear_forward_bf16(lin, x, out);
                }
            } else {
                unsafe {
                    linear_forward_avx512f(lin, x, out);
                }
            }
            return;
        }
        X86SimdLevel::Avx512F => {
            unsafe {
                linear_forward_avx512f(lin, x, out);
            }
            return;
        }
        X86SimdLevel::Avx2Fma => {
            unsafe {
                linear_forward_avx2(lin, x, out);
            }
            return;
        }
        X86SimdLevel::Scalar => {}
    }
    let in_dim = lin.in_dim;
    let out_dim = lin.out_dim;
    let mut o = 0usize;
    while o + 4 <= out_dim {
        let r0 = &lin.weight[o * in_dim..(o + 1) * in_dim];
        let r1 = &lin.weight[(o + 1) * in_dim..(o + 2) * in_dim];
        let r2 = &lin.weight[(o + 2) * in_dim..(o + 3) * in_dim];
        let r3 = &lin.weight[(o + 3) * in_dim..(o + 4) * in_dim];
        out[o] = lin.bias[o] + dot_f32(r0, x);
        out[o + 1] = lin.bias[o + 1] + dot_f32(r1, x);
        out[o + 2] = lin.bias[o + 2] + dot_f32(r2, x);
        out[o + 3] = lin.bias[o + 3] + dot_f32(r3, x);
        o += 4;
    }
    while o < out_dim {
        let row = &lin.weight[o * in_dim..(o + 1) * in_dim];
        out[o] = lin.bias[o] + dot_f32(row, x);
        o += 1;
    }
}

pub(crate) fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("failed to read u32: {e}"))?;
    Ok(u32::from_le_bytes(buf))
}

pub(crate) fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes())
        .map_err(|e| format!("failed to write u32: {e}"))
}

pub(crate) fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; len * 4];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("failed to read f32 vec of len {len}: {e}"))?;
    let mut out = Vec::with_capacity(len);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

pub(crate) fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&bytes)
        .map_err(|e| format!("failed to write f32 slice: {e}"))
}

pub(crate) fn read_ln<R: Read>(r: &mut R, dim: usize) -> Result<LayerNormWeights, String> {
    Ok(LayerNormWeights {
        weight: read_f32_vec(r, dim)?,
        bias: read_f32_vec(r, dim)?,
    })
}

pub(crate) fn write_ln<W: Write>(w: &mut W, ln: &LayerNormWeights) -> Result<(), String> {
    write_f32_slice(w, &ln.weight)?;
    write_f32_slice(w, &ln.bias)
}

pub(crate) fn read_linear<R: Read>(r: &mut R, in_dim: usize, out_dim: usize) -> Result<LinearWeights, String> {
    read_linear_coded(r, in_dim, out_dim, WeightCodec::F32)
}

pub(crate) fn write_linear<W: Write>(w: &mut W, lin: &LinearWeights) -> Result<(), String> {
    write_linear_coded(w, lin, WeightCodec::F32)
}

pub(crate) fn read_bf16_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; len * 2];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("failed to read bf16 vec of len {len}: {e}"))?;
    let mut out = Vec::with_capacity(len);
    for chunk in bytes.chunks_exact(2) {
        out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
    }
    Ok(out)
}

pub(crate) fn write_bf16_slice<W: Write>(w: &mut W, data: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for &v in data {
        bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    w.write_all(&bytes)
        .map_err(|e| format!("failed to write bf16 slice: {e}"))
}

pub(crate) fn read_table_coded<R: Read>(
    r: &mut R,
    len: usize,
    codec: WeightCodec,
) -> Result<Vec<f32>, String> {
    match codec {
        WeightCodec::F32 => read_f32_vec(r, len),
        WeightCodec::Bf16 | WeightCodec::Int8PerRow => read_bf16_vec(r, len),
    }
}

pub(crate) fn write_table_coded<W: Write>(
    w: &mut W,
    data: &[f32],
    codec: WeightCodec,
) -> Result<(), String> {
    match codec {
        WeightCodec::F32 => write_f32_slice(w, data),
        WeightCodec::Bf16 | WeightCodec::Int8PerRow => write_bf16_slice(w, data),
    }
}

pub(crate) fn read_linear_coded<R: Read>(
    r: &mut R,
    in_dim: usize,
    out_dim: usize,
    codec: WeightCodec,
) -> Result<LinearWeights, String> {
    let weight = match codec {
        WeightCodec::F32 => read_f32_vec(r, in_dim * out_dim)?,
        WeightCodec::Bf16 => read_bf16_vec(r, in_dim * out_dim)?,
        WeightCodec::Int8PerRow => {
            let scales = read_f32_vec(r, out_dim)?;
            let mut qbytes = vec![0u8; in_dim * out_dim];
            r.read_exact(&mut qbytes)
                .map_err(|e| format!("failed to read int8 weights ({out_dim}x{in_dim}): {e}"))?;
            let mut w = Vec::with_capacity(in_dim * out_dim);
            for o in 0..out_dim {
                let sc = scales[o];
                let row = &qbytes[o * in_dim..(o + 1) * in_dim];
                for &qb in row {
                    w.push((qb as i8) as f32 * sc);
                }
            }
            w
        }
    };
    let bias = read_f32_vec(r, out_dim)?;
    Ok(LinearWeights::new(in_dim, out_dim, weight, bias))
}

pub(crate) fn write_linear_coded<W: Write>(
    w: &mut W,
    lin: &LinearWeights,
    codec: WeightCodec,
) -> Result<(), String> {
    match codec {
        WeightCodec::F32 => write_f32_slice(w, &lin.weight)?,
        WeightCodec::Bf16 => write_bf16_slice(w, &lin.weight)?,
        WeightCodec::Int8PerRow => {
            let in_dim = lin.in_dim;
            let out_dim = lin.out_dim;
            let mut scales = Vec::with_capacity(out_dim);
            let mut qbytes = Vec::with_capacity(in_dim * out_dim);
            for o in 0..out_dim {
                let row = &lin.weight[o * in_dim..(o + 1) * in_dim];
                let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let sc = if max_abs > 1e-12 { max_abs / 127.0 } else { 0.0 };
                scales.push(sc);
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                for &v in row {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    qbytes.push(q as u8);
                }
            }
            write_f32_slice(w, &scales)?;
            w.write_all(&qbytes)
                .map_err(|e| format!("failed to write int8 weights: {e}"))?;
        }
    }
    write_f32_slice(w, &lin.bias)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pokedr_core::{
        ActionAbstraction, ChanceExpansion, DepthLimit, NodeLocalCfrSolver, RangeSpec,
        RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, Spot, Street, TreeBuilder,
        TreeTemplate,
    };
    use std::str::FromStr;
    use std::sync::Arc;

    #[test]
    fn pdrvn_roundtrip_and_zero_sum_leaf_solver() {
        let model = ValueNetModel::neutral_test_model(64, 2, 3);
        let mut buf = Vec::new();
        model.write_to(&mut buf).unwrap();
        let loaded = ValueNetModel::read_from(&mut buf.as_slice()).unwrap();
        assert_eq!(loaded.hidden_dim, 64);
        assert_eq!(loaded.blocks.len(), 2);

        let eval = Arc::new(ValueNetLeafEvaluator::new(loaded));
        let board = Board::from_str("As7h2c").unwrap();
        let oop = RangeSpec::from_str("AA,KK,TT").unwrap();
        let ip = RangeSpec::from_str("AA,QQ,99").unwrap();
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: ActionAbstraction::conservative_default(),
            chance_expansion: ChanceExpansion::Isomorphic,
        })
        .unwrap()
        .build_with_depth_limit(
            Spot {
                board,
                pot: 650,
                effective_stack: 3000,
                oop_range: oop.clone(),
                ip_range: ip.clone(),
                first_player: Player::Oop,
            },
            DepthLimit::BeforeChance(Street::Flop),
        )
        .unwrap();
        let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(tree, oop, ip, Some(eval))
            .unwrap();
        let config = RealCfrConfig {
            iterations: 128,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(config, |_| {}).unwrap();
        let exp = solver.exploitability(0).unwrap();
        assert!(
            exp.exploitability_bb_per_100 < 1.5,
            "value-net leaf solver should converge cleanly: {}",
            exp.exploitability_bb_per_100
        );

        // Also verify PDRVN002 (EquitySetValueNetModel) roundtrip + exact equity residual solver
        let v2 = EquitySetValueNetModel::neutral_test_model(5);
        let tmp_v2 = std::env::temp_dir().join("pokedr_vnet_v2_test.pdrvn");
        {
            let mut f = File::create(&tmp_v2).unwrap();
            v2.write_to(&mut f).unwrap();
        }
        let eval_v2 = Arc::new(ValueNetLeafEvaluator::load_file(&tmp_v2).unwrap());
        let _ = std::fs::remove_file(&tmp_v2);
        let board_r = Board::from_str("As7h2c9d").unwrap();
        let oop_r = RangeSpec::from_str("AA,KK,TT").unwrap();
        let ip_r = RangeSpec::from_str("AA,QQ,99").unwrap();
        let tree_v2 = TreeBuilder::new(TreeTemplate {
            action_abstraction: ActionAbstraction::conservative_default(),
            chance_expansion: ChanceExpansion::Isomorphic,
        })
        .unwrap()
        .build_with_depth_limit(
            Spot {
                board: board_r,
                pot: 650,
                effective_stack: 3000,
                oop_range: oop_r.clone(),
                ip_range: ip_r.clone(),
                first_player: Player::Oop,
            },
            DepthLimit::BeforeChance(Street::Turn),
        )
        .unwrap();
        let mut solver_v2 =
            NodeLocalCfrSolver::new_with_leaf_evaluator(tree_v2.clone(), oop_r.clone(), ip_r.clone(), Some(eval_v2.clone()))
                .unwrap();
        solver_v2.set_simultaneous_leaf_updates(false);
        let config_v2 = RealCfrConfig {
            iterations: 256,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver_v2.run_with_progress(config_v2, |_| {}).unwrap();
        let exp_v2 = solver_v2.exploitability(0).unwrap();
        assert!(
            exp_v2.exploitability_bb_per_100 < 1.5,
            "PDRVN002 equity-set leaf solver should converge cleanly: {}",
            exp_v2.exploitability_bb_per_100
        );
        // Also verify simultaneous `evaluate_leaf_both` fast path converges cleanly on the same spot
        let mut solver_v2_sim =
            NodeLocalCfrSolver::new_with_leaf_evaluator(tree_v2, oop_r, ip_r, Some(eval_v2))
                .unwrap();
        let config_v2_sim = RealCfrConfig {
            iterations: 512,
            ..config_v2
        };
        solver_v2_sim.run_with_progress(config_v2_sim, |_| {}).unwrap();
        let exp_v2_sim = solver_v2_sim.exploitability(0).unwrap();
        assert!(
            exp_v2_sim.exploitability_bb_per_100 < 3.0,
            "PDRVN002 simultaneous leaf solver should converge cleanly: {}",
            exp_v2_sim.exploitability_bb_per_100
        );
    }

    #[test]
    fn zero_delta_pdrvn2_matches_exact_showdown_leaf_on_flop_after_chance() {
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,KQs,AKo").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,KQs,AKo,AQo").unwrap();
        for &(name, depth, board_s, iso, iters) in &[
            ("Turn BeforeChance", DepthLimit::BeforeChance(Street::Turn), "JsJd2h4s", ChanceExpansion::Enumerate, 16u32),
            ("Flop AfterChance Iso", DepthLimit::AfterChance(Street::Turn), "JsJd2h", ChanceExpansion::Isomorphic, 16u32),
            ("Flop BeforeChance Exact1176", DepthLimit::BeforeChance(Street::Flop), "JsJd2h", ChanceExpansion::Isomorphic, 16u32),
        ] {
            let board = Board::from_str(board_s).unwrap();
            let spot = Spot {
                board: board.clone(),
                pot: 4800,
                effective_stack: 17600,
                oop_range: oop.clone(),
                ip_range: ip.clone(),
                first_player: Player::Oop,
            };
            let template = TreeTemplate {
                action_abstraction: ActionAbstraction::conservative_default(),
                chance_expansion: iso,
            };
            let tree_exact = TreeBuilder::new(template.clone())
                .unwrap()
                .build_with_depth_limit(spot.clone(), depth)
                .unwrap();
            let tree_v2 = TreeBuilder::new(template)
                .unwrap()
                .build_with_depth_limit(spot, depth)
                .unwrap();
            let cfg = RealCfrConfig {
                iterations: iters,
                variant: RealCfrVariant::DcfrPlus {
                    alpha: 1.5,
                    gamma: 2.0,
                },
                average_strategy: RealCfrAverageStrategy::ReachWeighted,
            };
            let mut s_exact =
                NodeLocalCfrSolver::new_with_leaf_evaluator(tree_exact, oop.clone(), ip.clone(), None)
                    .unwrap();
            s_exact.run_with_progress(cfg, |_| {}).unwrap();
            let (oop_e, ip_e) = s_exact.root_cfv().unwrap();

            let eval_v2 = Arc::new(ValueNetLeafEvaluator::new_v2(
                EquitySetValueNetModel::neutral_test_model(4),
            ));
            let mut s_v2 = NodeLocalCfrSolver::new_with_leaf_evaluator(
                tree_v2,
                oop.clone(),
                ip.clone(),
                Some(eval_v2),
            )
            .unwrap();
            // Match s_exact's alternating update schedule for exact iter-16 trajectory parity.
            s_v2.set_simultaneous_leaf_updates(false);
            s_v2.run_with_progress(cfg, |_| {}).unwrap();
            let (oop_v, ip_v) = s_v2.root_cfv().unwrap();

            let max_diff_oop = oop_e.iter().zip(&oop_v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_diff_ip = ip_e.iter().zip(&ip_v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_diff_oop < 2.0 && max_diff_ip < 2.0,
                "{name}: zero-delta PDRVN002 must match exact showdown leaf! max_diff_oop={max_diff_oop}, max_diff_ip={max_diff_ip}"
            );

            // Also verify PDRVN003 roundtrip + exact showdown-leaf parity when delta == 0
            let v3 = TwoRoundDeepSetValueNetModel::neutral_test_model(4);
            let mut buf3 = Vec::new();
            v3.write_to(&mut buf3).unwrap();
            assert_eq!(&buf3[..8], PDRVN3_MAGIC);
            let v3_loaded = TwoRoundDeepSetValueNetModel::read_after_magic(&mut &buf3[8..]).unwrap();
            let eval_v3 = Arc::new(ValueNetLeafEvaluator::new_v3(v3_loaded));
            let tree_v3 = TreeBuilder::new(TreeTemplate {
                action_abstraction: ActionAbstraction::conservative_default(),
                chance_expansion: iso,
            })
            .unwrap()
            .build_with_depth_limit(
                Spot {
                    board,
                    pot: 4800,
                    effective_stack: 17600,
                    oop_range: oop.clone(),
                    ip_range: ip.clone(),
                    first_player: Player::Oop,
                },
                depth,
            )
            .unwrap();
            let mut s_v3 = NodeLocalCfrSolver::new_with_leaf_evaluator(
                tree_v3,
                oop.clone(),
                ip.clone(),
                Some(eval_v3),
            )
            .unwrap();
            s_v3.set_simultaneous_leaf_updates(false);
            s_v3.run_with_progress(cfg, |_| {}).unwrap();
            let (oop_v3, ip_v3) = s_v3.root_cfv().unwrap();
            let max_diff_oop3 = oop_e.iter().zip(&oop_v3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_diff_ip3 = ip_e.iter().zip(&ip_v3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_diff_oop3 < 2.0 && max_diff_ip3 < 2.0,
                "{name}: zero-delta PDRVN003 must match exact showdown leaf! max_diff_oop={max_diff_oop3}, max_diff_ip={max_diff_ip3}"
            );

            // Also verify PDRVN004 roundtrip + exact showdown-leaf parity when delta == 0
            let v4 = BlockerAttnValueNetModel::neutral_test_model(4);
            let mut buf4 = Vec::new();
            v4.write_to(&mut buf4).unwrap();
            assert_eq!(&buf4[..8], PDRVN4_MAGIC);
            let v4_loaded = BlockerAttnValueNetModel::read_after_magic(&mut &buf4[8..]).unwrap();
            let eval_v4 = Arc::new(ValueNetLeafEvaluator::new_v4(v4_loaded));
            let tree_v4 = TreeBuilder::new(TreeTemplate {
                action_abstraction: ActionAbstraction::conservative_default(),
                chance_expansion: iso,
            })
            .unwrap()
            .build_with_depth_limit(
                Spot {
                    board: Board::from_str(board_s).unwrap(),
                    pot: 4800,
                    effective_stack: 17600,
                    oop_range: oop.clone(),
                    ip_range: ip.clone(),
                    first_player: Player::Oop,
                },
                depth,
            )
            .unwrap();
            let mut s_v4 = NodeLocalCfrSolver::new_with_leaf_evaluator(
                tree_v4,
                oop.clone(),
                ip.clone(),
                Some(eval_v4),
            )
            .unwrap();
            s_v4.set_simultaneous_leaf_updates(false);
            s_v4.run_with_progress(cfg, |_| {}).unwrap();
            let (oop_v4, ip_v4) = s_v4.root_cfv().unwrap();
            let max_diff_oop4 = oop_e.iter().zip(&oop_v4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_diff_ip4 = ip_e.iter().zip(&ip_v4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_diff_oop4 < 2.0 && max_diff_ip4 < 2.0,
                "{name}: zero-delta PDRVN004 must match exact showdown leaf! max_diff_oop={max_diff_oop4}, max_diff_ip={max_diff_ip4}"
            );
        }
    }

    #[test]
    fn pdrvn3_matches_pytorch_reference_on_flop_v3_c48() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/models/flop_v3_c48.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN3_MAGIC);
        let model = TwoRoundDeepSetValueNetModel::read_after_magic(&mut f).unwrap();
        let ch = model.combo_h;

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut wo = [0.0f32; 4];
        let mut wi = [0.0f32; 4];
        for k in 0..4 {
            let bo = 0.1 * (k as f32 + 1.0);
            let bi = 0.15 * (k as f32 + 1.0);
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = bo + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
                ip_feats[k][j] = bi + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            wo[k] = 0.1 * (k as f32 + 1.0);
            wi[k] = 0.2 * (4.0 - k as f32);
        }

        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_emb_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        let (mut c1_o, mut c1_i) = (Vec::new(), Vec::new());
        model.forward_round1_into(&gemb, &oop_feats, &mut c1_o, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_into(&gemb, &ip_feats, &mut c1_i, &mut cs, &mut cb1, &mut cb2);

        let mut pool_in = vec![0.0f32; ch * 4];
        let wo_sum: f32 = wo.iter().sum();
        let wi_sum: f32 = wi.iter().sum();
        for k in 0..4 {
            for d in 0..ch {
                pool_in[d] += (wo[k] / wo_sum) * c1_o[k * ch + d];
                pool_in[ch + d] += (wi[k] / wi_sum) * c1_i[k * ch + d];
            }
        }
        for k in 0..4 {
            for d in 0..ch {
                let do_ = c1_o[k * ch + d] - pool_in[d];
                let di_ = c1_i[k * ch + d] - pool_in[ch + d];
                pool_in[2 * ch + d] += (wo[k] / wo_sum) * do_ * do_;
                pool_in[3 * ch + d] += (wi[k] / wi_sum) * di_ * di_;
            }
        }
        for d in 0..ch {
            pool_in[2 * ch + d] = (pool_in[2 * ch + d] + 1e-6).sqrt();
            pool_in[3 * ch + d] = (pool_in[3 * ch + d] + 1e-6).sqrt();
        }
        let mut pool_ln = vec![0.0f32; ch * 4];
        let mut pool_h = vec![0.0f32; ch];
        let mut pool_ctx = vec![0.0f32; ch];
        layer_norm_into(&model.pool_norm, &pool_in, &mut pool_ln);
        linear_forward(&model.pool_fc1, &pool_ln, &mut pool_h);
        silu_inplace(&mut pool_h);
        linear_forward(&model.pool_fc2, &pool_h, &mut pool_ctx);

        let mut do_out = [0.0f32; 4];
        let mut di_out = [0.0f32; 4];
        model.forward_round2_into(&c1_o, 4, &pool_ctx, &mut do_out, &mut cs, &mut cb1, &mut cb2);
        model.forward_round2_into(&c1_i, 4, &pool_ctx, &mut di_out, &mut cs, &mut cb1, &mut cb2);

        let ref_o = [-0.131974f32, 0.176692, 0.37864, 0.506338];
        let ref_i = [0.036834f32, 0.37864, 0.552483, 0.650159];
        for k in 0..4 {
            assert!(
                (do_out[k] - ref_o[k]).abs() < 2.5e-3,
                "OOP delta[{k}] mismatch: rust={} pytorch={}",
                do_out[k],
                ref_o[k]
            );
            assert!(
                (di_out[k] - ref_i[k]).abs() < 2.5e-3,
                "IP delta[{k}] mismatch: rust={} pytorch={}",
                di_out[k],
                ref_i[k]
            );
        }
    }

    #[test]
    fn pdrvn4_matches_pytorch_reference() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/models/pdrvn4_parity_test.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN4_MAGIC);
        let model = BlockerAttnValueNetModel::read_after_magic(&mut f).unwrap();

        let all = crate::belief::all_1326_combos();
        let o_idx = [0usize, 10, 50, 100];
        let i_idx = [0usize, 20, 51, 200];
        let o_rw = [0.15f32, 0.25, 0.35, 0.25];
        let i_rw = [0.30f32, 0.20, 0.10, 0.40];
        let o_ww = [0.10f32, 0.20, 0.30, 0.40];
        let i_ww = [0.40f32, 0.30, 0.20, 0.10];

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_pos = Vec::new();
        let mut ip_pos = Vec::new();
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];

        for (k, &idx) in o_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            oop_combos.push(ComboWeight { first: c1, second: c2, weight: o_rw[k] });
            oop_pos.push((k, idx));
            oop_norm[idx] = o_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = 0.1 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
        }
        for (k, &idx) in i_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            ip_combos.push(ComboWeight { first: c1, second: c2, weight: i_rw[k] });
            ip_pos.push((k, idx));
            ip_norm[idx] = i_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                ip_feats[k][j] = 0.15 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
        }

        let ch = model.combo_h;
        let kt = model.num_tokens;
        let n_tok = kt * 2;
        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_emb_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        let (mut c1_o, mut c1_i) = (Vec::new(), Vec::new());
        model.forward_round1_into(&gemb, &oop_feats, &mut c1_o, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_into(&gemb, &ip_feats, &mut c1_i, &mut cs, &mut cb1, &mut cb2);

        let (mut slot, mut cemb, mut cmass, mut blk_o, mut blk_i) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_blocker_hypergraph_into(
            &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &c1_i,
            &mut slot, &mut cemb, &mut cmass, &mut blk_o, &mut cs, &mut cb1, &mut cb2,
        );
        model.forward_blocker_hypergraph_into(
            &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &c1_o,
            &mut slot, &mut cemb, &mut cmass, &mut blk_i, &mut cs, &mut cb1, &mut cb2,
        );

        let mut tokens = vec![0.0f32; n_tok * ch];
        let (mut pk, mut pv, mut psc, mut ptmp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_pma_side_into(
            &model.pma_q_oop, &c1_o, &o_ww, &mut tokens[..kt * ch],
            &mut pk, &mut pv, &mut psc, &mut ptmp, &mut cs, &mut cb1, &mut cb2,
        );
        model.forward_pma_side_into(
            &model.pma_q_ip, &c1_i, &i_ww, &mut tokens[kt * ch..],
            &mut pk, &mut pv, &mut psc, &mut ptmp, &mut cs, &mut cb1, &mut cb2,
        );
        let (mut tq, mut tk, mut tv, mut to, mut ffn) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_token_transformer_into(
            &mut tokens, n_tok, &mut tq, &mut tk, &mut tv, &mut to,
            &mut cs, &mut cb1, &mut cb2, &mut ffn,
        );
        let (mut xkt, mut xvt) = (Vec::new(), Vec::new());
        model.forward_xattn_kv_into(&tokens, n_tok, &mut xkt, &mut xvt, &mut cs, &mut cb1, &mut cb2);

        let mut do_out = [0.0f32; 4];
        let mut di_out = [0.0f32; 4];
        model.forward_xattn_and_round2_into(
            &c1_o, &blk_o, 4, n_tok, &xkt, &xvt, &mut do_out, &mut cs, &mut cb1, &mut cb2,
        );
        model.forward_xattn_and_round2_into(
            &c1_i, &blk_i, 4, n_tok, &xkt, &xvt, &mut di_out, &mut cs, &mut cb1, &mut cb2,
        );

        let ref_o = [-1.144944f32, -1.217567, -1.255507, -1.284099];
        let ref_i = [-1.154550f32, -1.243266, -1.257548, 0.465808];
        for k in 0..4 {
            assert!(
                (do_out[k] - ref_o[k]).abs() < 6e-3,
                "PDRVN004 OOP delta[{k}] mismatch: rust={} pytorch={}",
                do_out[k],
                ref_o[k]
            );
            assert!(
                (di_out[k] - ref_i[k]).abs() < 6e-3,
                "PDRVN004 IP delta[{k}] mismatch: rust={} pytorch={}",
                di_out[k],
                ref_i[k]
            );
        }
    }

    #[test]
    fn pdrvn5_matches_pytorch_reference() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/models/pdrvn5_parity_test.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN5_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic(&mut f).unwrap();

        // Also test roundtrip write_to -> read_after_magic
        let mut rt_buf = Vec::new();
        model.write_to(&mut rt_buf).unwrap();
        assert_eq!(&rt_buf[..8], PDRVN5_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic(&mut &rt_buf[8..]).unwrap();

        let all = crate::belief::all_1326_combos();
        let o_idx = [0usize, 10, 50, 100];
        let i_idx = [0usize, 20, 51, 200];
        let o_rw = [0.15f32, 0.25, 0.35, 0.25];
        let i_rw = [0.30f32, 0.20, 0.10, 0.40];
        let o_ww = [0.10f32, 0.20, 0.30, 0.40];
        let i_ww = [0.40f32, 0.30, 0.20, 0.10];
        let o_eq = [0.12f32, 0.43, 0.71, 0.94];
        let i_eq = [0.88f32, 0.55, 0.31, 0.09];

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_pos = Vec::new();
        let mut ip_pos = Vec::new();
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];

        for (k, &idx) in o_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            oop_combos.push(ComboWeight { first: c1, second: c2, weight: o_rw[k] });
            oop_pos.push((k, idx));
            oop_norm[idx] = o_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = 0.1 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
        }
        for (k, &idx) in i_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            ip_combos.push(ComboWeight { first: c1, second: c2, weight: i_rw[k] });
            ip_pos.push((k, idx));
            ip_norm[idx] = i_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                ip_feats[k][j] = 0.15 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
        }

        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_ctx_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let mut ctx_silu = gctx.clone();
        silu_inplace(&mut ctx_silu);

        let mut g5 = V5Scratch::default();
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, None, &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, None, &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);

        for r in 0..model.num_rounds {
            model.forward_split_blocker_into(
                &model.blockers[r], &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
                &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_split_blocker_into(
                &model.blockers[r], &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
                &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_dominance_block_into(
                &model.dom_blocks[r], &g5.c_oop, &g5.c_ip, &o_eq, &i_eq, None, None, &o_ww, &i_ww,
                &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
                &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
                &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
                &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
                &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
        }

        let mut po = [0.0f32; 4];
        let mut pi = [0.0f32; 4];
        model.forward_eqr_head_into(&g5.c_oop, &o_eq, None, 1.0, &mut po, &mut cs, &mut cb1);
        model.forward_eqr_head_into(&g5.c_ip, &i_eq, None, 1.0, &mut pi, &mut cs, &mut cb1);

        let ref_o = [1.324521f32, 3.153854, 3.010903, 1.434026];
        let ref_i = [2.501021f32, 3.121855, 2.751283, 0.653607];
        for k in 0..4 {
            assert!(
                (po[k] - ref_o[k]).abs() < 1.5e-2,
                "PDRVN005 OOP pred[{k}] mismatch: rust={} pytorch={}",
                po[k],
                ref_o[k]
            );
            assert!(
                (pi[k] - ref_i[k]).abs() < 1.5e-2,
                "PDRVN005 IP pred[{k}] mismatch: rust={} pytorch={}",
                pi[k],
                ref_i[k]
            );
        }
    }

    #[test]
    fn pdrvn6_matches_pytorch_reference() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/models/pdrvn6_parity_test.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN6_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v6(&mut f).unwrap();

        let mut rt_buf = Vec::new();
        model.write_to(&mut rt_buf).unwrap();
        assert_eq!(&rt_buf[..8], PDRVN6_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v6(&mut &rt_buf[8..]).unwrap();

        let all = crate::belief::all_1326_combos();
        let o_idx = [0usize, 10, 50, 100];
        let i_idx = [0usize, 20, 51, 200];
        let o_rw = [0.15f32, 0.25, 0.35, 0.25];
        let i_rw = [0.30f32, 0.20, 0.10, 0.40];
        let o_ww = [0.10f32, 0.20, 0.30, 0.40];
        let i_ww = [0.40f32, 0.30, 0.20, 0.10];
        let o_eq = [0.12f32, 0.43, 0.71, 0.94];
        let i_eq = [0.88f32, 0.55, 0.31, 0.09];

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        g_in[47] = 0.5; // SPR = expm1(2.0) = 6.389
        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_pos = Vec::new();
        let mut ip_pos = Vec::new();
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        for (k, &idx) in o_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            oop_combos.push(ComboWeight { first: c1, second: c2, weight: o_rw[k] });
            oop_pos.push((k, idx));
            oop_norm[idx] = o_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = 0.1 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
        }
        for (k, &idx) in i_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            ip_combos.push(ComboWeight { first: c1, second: c2, weight: i_rw[k] });
            ip_pos.push((k, idx));
            ip_norm[idx] = i_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                ip_feats[k][j] = 0.15 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
        }

        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_ctx_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let mut ctx_silu = gctx.clone();
        silu_inplace(&mut ctx_silu);

        let mut g5 = V5Scratch::default();
        g5.t_oop.resize(4, 0.0);
        g5.t_ip.resize(4, 0.0);
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, None, &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, None, &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);

        model.forward_split_blocker_into(
            &model.blockers[0], &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
            &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
            &mut g5.state2, &mut g5.buf2_1, &mut cb2,
        );
        model.forward_split_blocker_into(
            &model.blockers[0], &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
            &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
            &mut g5.state2, &mut g5.buf2_1, &mut cb2,
        );
        model.forward_dominance_block_into(
            &model.dom_blocks[0], &g5.c_oop, &g5.c_ip, &o_eq, &i_eq, None, None, &o_ww, &i_ww,
            &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
            &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
            &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
            &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
            &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
        );
        model.forward_adaln_dec_inplace(
            &model.dec_blocks[0], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, 4,
            &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
        );
        model.forward_adaln_dec_inplace(
            &model.dec_blocks[0], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, 4,
            &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
        );

        let spr_v = ((g_in[47] * 4.0).clamp(-2.0, 6.0).exp_m1()).max(0.0);
        let c_pos = model.spr_scale.exp().ln_1p() + 1e-4;
        let spr_gate = spr_v / (spr_v + c_pos);
        let mut po = [0.0f32; 4];
        let mut pi = [0.0f32; 4];
        model.forward_eqr_head_into(&g5.c_oop, &o_eq, Some(&g5.t_oop), spr_gate, &mut po, &mut cs, &mut cb1);
        model.forward_eqr_head_into(&g5.c_ip, &i_eq, Some(&g5.t_ip), spr_gate, &mut pi, &mut cs, &mut cb1);

        let ref_o = [-1.356262f32, -0.513454, -0.719774, -2.061963];
        let ref_i = [1.806031f32, 0.594947, 0.553741, -0.578766];
        for k in 0..4 {
            assert!(
                (po[k] - ref_o[k]).abs() < 1.5e-2,
                "PDRVN006 OOP pred[{k}] mismatch: rust={} pytorch={}",
                po[k],
                ref_o[k]
            );
            assert!(
                (pi[k] - ref_i[k]).abs() < 1.5e-2,
                "PDRVN006 IP pred[{k}] mismatch: rust={} pytorch={}",
                pi[k],
                ref_i[k]
            );
        }
    }

    #[test]
    fn pdrvn7_matches_pytorch_reference() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/pdrvn7_parity_test.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN7_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v7(&mut f).unwrap();

        let mut rt_buf = Vec::new();
        model.write_to(&mut rt_buf).unwrap();
        assert_eq!(&rt_buf[..8], PDRVN7_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v7(&mut &rt_buf[8..]).unwrap();
        assert!(model.is_polar && model.use_invariants && model.num_rounds == 2);

        let all = crate::belief::all_1326_combos();
        let o_idx = [0usize, 10, 50, 100];
        let i_idx = [0usize, 20, 51, 200];
        let o_rw = [0.15f32, 0.25, 0.35, 0.25];
        let i_rw = [0.30f32, 0.20, 0.10, 0.40];
        let o_ww = [0.10f32, 0.20, 0.30, 0.40];
        let i_ww = [0.40f32, 0.30, 0.20, 0.10];
        let o_eq = [0.12f32, 0.43, 0.71, 0.94];
        let i_eq = [0.88f32, 0.55, 0.31, 0.09];
        let o_std = [0.05f32, 0.18, 0.35, 0.11];
        let i_std = [0.38f32, 0.24, 0.08, 0.29];

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        g_in[47] = 0.5;
        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_pos = Vec::new();
        let mut ip_pos = Vec::new();
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        for (k, &idx) in o_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            oop_combos.push(ComboWeight { first: c1, second: c2, weight: o_rw[k] });
            oop_pos.push((k, idx));
            oop_norm[idx] = o_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = 0.1 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            oop_feats[k][3] = o_std[k];
        }
        for (k, &idx) in i_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            ip_combos.push(ComboWeight { first: c1, second: c2, weight: i_rw[k] });
            ip_pos.push((k, idx));
            ip_norm[idx] = i_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                ip_feats[k][j] = 0.15 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            ip_feats[k][3] = i_std[k];
        }

        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_ctx_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let mut ctx_silu = gctx.clone();
        silu_inplace(&mut ctx_silu);

        let mut g5 = V5Scratch::default();
        g5.t_oop.resize(4, 0.0);
        g5.t_ip.resize(4, 0.0);
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &i_eq, &mut g5.ip_slot, &mut g5.spec_oop,
        );
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &o_eq, &mut g5.oop_slot, &mut g5.spec_ip,
        );
        let vol_o: Vec<f32> = o_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        let vol_i: Vec<f32> = i_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, Some(&g5.spec_oop), &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, Some(&g5.spec_ip), &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);

        for r in 0..model.num_rounds {
            model.forward_split_blocker_into(
                &model.blockers[r], &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
                &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_split_blocker_into(
                &model.blockers[r], &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
                &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_dominance_block_into(
                &model.dom_blocks[r], &g5.c_oop, &g5.c_ip, &o_eq, &i_eq, Some(&vol_o), Some(&vol_i), &o_ww, &i_ww,
                &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
                &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
                &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
                &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
                &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
        }

        // Exact 2D bilinear transfer zero-sum check
        let zs_t: f32 = o_ww.iter().zip(g5.t_oop.iter()).map(|(w, t)| w * t).sum::<f32>()
            + i_ww.iter().zip(g5.t_ip.iter()).map(|(w, t)| w * t).sum::<f32>();
        assert!(zs_t.abs() < 1e-5, "PDRVN007 transfer not zero-sum: {zs_t}");

        let spr_v = ((g_in[47] * 4.0).clamp(-2.0, 6.0).exp_m1()).max(0.0);
        let c_pos = model.spr_scale.exp().ln_1p() + 1e-4;
        let spr_gate = spr_v / (spr_v + c_pos);
        let mut po = [0.0f32; 4];
        let mut pi = [0.0f32; 4];
        model.forward_eqr_head_into(&g5.c_oop, &o_eq, Some(&g5.t_oop), spr_gate, &mut po, &mut cs, &mut cb1);
        model.forward_eqr_head_into(&g5.c_ip, &i_eq, Some(&g5.t_ip), spr_gate, &mut pi, &mut cs, &mut cb1);

        let ref_o = [1.4829438f32, 1.6535072, 1.2184846, 1.7923405];
        let ref_i = [1.5008874f32, 0.3128581, 0.9707907, 0.7775799];
        for k in 0..4 {
            assert!(
                (po[k] - ref_o[k]).abs() < 1.5e-2,
                "PDRVN007 OOP pred[{k}] mismatch: rust={} pytorch={}",
                po[k],
                ref_o[k]
            );
            assert!(
                (pi[k] - ref_i[k]).abs() < 1.5e-2,
                "PDRVN007 IP pred[{k}] mismatch: rust={} pytorch={}",
                pi[k],
                ref_i[k]
            );
        }
    }

    #[test]
    fn pdrvn8_matches_pytorch_reference() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/pdrvn8_parity_test.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN8_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v8(&mut f).unwrap();

        let mut rt_buf = Vec::new();
        model.write_to(&mut rt_buf).unwrap();
        assert_eq!(&rt_buf[..8], PDRVN8_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v8(&mut &rt_buf[8..]).unwrap();
        assert!(model.diff_game.is_some() && model.is_polar && model.num_rounds == 2);

        let all = crate::belief::all_1326_combos();
        let o_idx = [0usize, 10, 50, 100];
        let i_idx = [0usize, 20, 51, 200];
        let o_rw = [0.15f32, 0.25, 0.35, 0.25];
        let i_rw = [0.30f32, 0.20, 0.10, 0.40];
        let o_ww = [0.10f32, 0.20, 0.30, 0.40];
        let i_ww = [0.40f32, 0.30, 0.20, 0.10];
        let o_eq = [0.12f32, 0.43, 0.71, 0.94];
        let i_eq = [0.88f32, 0.55, 0.31, 0.09];
        let o_std = [0.05f32, 0.18, 0.35, 0.11];
        let i_std = [0.38f32, 0.24, 0.08, 0.29];

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        g_in[47] = 0.5;
        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_pos = Vec::new();
        let mut ip_pos = Vec::new();
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        for (k, &idx) in o_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            oop_combos.push(ComboWeight { first: c1, second: c2, weight: o_rw[k] });
            oop_pos.push((k, idx));
            oop_norm[idx] = o_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = 0.1 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            oop_feats[k][3] = o_std[k];
        }
        for (k, &idx) in i_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            ip_combos.push(ComboWeight { first: c1, second: c2, weight: i_rw[k] });
            ip_pos.push((k, idx));
            ip_norm[idx] = i_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                ip_feats[k][j] = 0.15 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            ip_feats[k][3] = i_std[k];
        }

        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_ctx_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let mut ctx_silu = gctx.clone();
        silu_inplace(&mut ctx_silu);

        let mut g5 = V5Scratch::default();
        g5.t_oop.resize(4, 0.0);
        g5.t_ip.resize(4, 0.0);
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &i_eq, &mut g5.ip_slot, &mut g5.spec_oop,
        );
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &o_eq, &mut g5.oop_slot, &mut g5.spec_ip,
        );
        let vol_o: Vec<f32> = o_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        let vol_i: Vec<f32> = i_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, Some(&g5.spec_oop), &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, Some(&g5.spec_ip), &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);

        for r in 0..model.num_rounds {
            model.forward_split_blocker_into(
                &model.blockers[r], &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
                &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_split_blocker_into(
                &model.blockers[r], &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
                &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_dominance_block_into(
                &model.dom_blocks[r], &g5.c_oop, &g5.c_ip, &o_eq, &i_eq, Some(&vol_o), Some(&vol_i), &o_ww, &i_ww,
                &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
                &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
                &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
                &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
                &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
        }

        let spr_v = ((g_in[47] * 4.0).clamp(-2.0, 6.0).exp_m1()).max(0.0);
        let c_pos = model.spr_scale.exp().ln_1p() + 1e-4;
        let spr_gate = spr_v / (spr_v + c_pos);
        let mut po = [0.0f32; 4];
        let mut pi = [0.0f32; 4];
        model.forward_eqr_head_into(&g5.c_oop, &o_eq, Some(&g5.t_oop), spr_gate, &mut po, &mut cs, &mut cb1);
        model.forward_eqr_head_into(&g5.c_ip, &i_eq, Some(&g5.t_ip), spr_gate, &mut pi, &mut cs, &mut cb1);
        model.forward_diff_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.bin_mass_o, &g5.bin_mass_i,
            &o_eq, &i_eq, &vol_o, &vol_i, spr_v, &mut po, &mut pi,
        );

        let ref_o = [-0.7584903f32, -0.6637924, -0.7161942, -0.3901346];
        let ref_i = [1.7372249f32, 1.0964298, 0.2498069, -0.0612317];
        for k in 0..4 {
            assert!(
                (po[k] - ref_o[k]).abs() < 1.5e-2,
                "PDRVN008 OOP pred[{k}] mismatch: rust={} pytorch={}",
                po[k],
                ref_o[k]
            );
            assert!(
                (pi[k] - ref_i[k]).abs() < 1.5e-2,
                "PDRVN008 IP pred[{k}] mismatch: rust={} pytorch={}",
                pi[k],
                ref_i[k]
            );
        }
    }

    #[test]
    fn pdrvn9_matches_pytorch_reference() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/pdrvn9_parity_test.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN9_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v9(&mut f).unwrap();

        let mut rt_buf = Vec::new();
        model.write_to(&mut rt_buf).unwrap();
        assert_eq!(&rt_buf[..8], PDRVN9_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v9(&mut &rt_buf[8..]).unwrap();
        assert!(
            model.diff_game.as_ref().is_some_and(|g| g.is_legal_raise)
                && model.is_polar
                && model.num_rounds == 2
        );

        let all = crate::belief::all_1326_combos();
        let o_idx = [0usize, 10, 50, 100];
        let i_idx = [0usize, 20, 51, 200];
        let o_rw = [0.15f32, 0.25, 0.35, 0.25];
        let i_rw = [0.30f32, 0.20, 0.10, 0.40];
        let o_ww = [0.1176471f32, 0.245098, 0.3431373, 0.2941177];
        let i_ww = [0.0f32, 0.0980392, 0.1176471, 0.7843137];
        let o_eq = [0.12f32, 0.43, 0.71, 0.94];
        let i_eq = [0.88f32, 0.55, 0.31, 0.09];
        let o_std = [0.05f32, 0.18, 0.35, 0.11];
        let i_std = [0.38f32, 0.24, 0.08, 0.29];

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        g_in[47] = 0.5;
        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_pos = Vec::new();
        let mut ip_pos = Vec::new();
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        for (k, &idx) in o_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            oop_combos.push(ComboWeight { first: c1, second: c2, weight: o_rw[k] });
            oop_pos.push((k, idx));
            oop_norm[idx] = o_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = 0.1 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            oop_feats[k][3] = o_std[k];
        }
        for (k, &idx) in i_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            ip_combos.push(ComboWeight { first: c1, second: c2, weight: i_rw[k] });
            ip_pos.push((k, idx));
            ip_norm[idx] = i_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                ip_feats[k][j] = 0.15 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            ip_feats[k][3] = i_std[k];
        }

        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_ctx_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let mut ctx_silu = gctx.clone();
        silu_inplace(&mut ctx_silu);

        let mut g5 = V5Scratch::default();
        g5.t_oop.resize(4, 0.0);
        g5.t_ip.resize(4, 0.0);
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &i_eq, &mut g5.ip_slot, &mut g5.spec_oop,
        );
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &o_eq, &mut g5.oop_slot, &mut g5.spec_ip,
        );
        let vol_o: Vec<f32> = o_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        let vol_i: Vec<f32> = i_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        model.compute_legal_bin_pair_mass_into(
            &oop_combos, &oop_pos, &oop_norm, &o_eq, &vol_o,
            &ip_combos, &ip_pos, &ip_norm, &i_eq, &vol_i,
            &mut g5.ip_slot, &mut g5.jn, &mut g5.jn_row, &mut g5.jn_col,
        );
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, Some(&g5.spec_oop), &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, Some(&g5.spec_ip), &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);

        for r in 0..model.num_rounds {
            model.forward_split_blocker_into(
                &model.blockers[r], &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
                &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_split_blocker_into(
                &model.blockers[r], &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
                &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_dominance_block_with_legal_pair_into(
                &model.dom_blocks[r], &g5.c_oop, &g5.c_ip, &o_eq, &i_eq, Some(&vol_o), Some(&vol_i), &o_ww, &i_ww,
                Some((&g5.jn, &g5.jn_row, &g5.jn_col)),
                &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
                &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
                &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
                &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
                &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
        }

        let spr_v = ((g_in[47] * 4.0).clamp(-2.0, 6.0).exp_m1()).max(0.0);
        let c_pos = model.spr_scale.exp().ln_1p() + 1e-4;
        let spr_gate = spr_v / (spr_v + c_pos);
        let mut po = [0.0f32; 4];
        let mut pi = [0.0f32; 4];
        model.forward_eqr_head_into(&g5.c_oop, &o_eq, Some(&g5.t_oop), spr_gate, &mut po, &mut cs, &mut cb1);
        model.forward_eqr_head_into(&g5.c_ip, &i_eq, Some(&g5.t_ip), spr_gate, &mut pi, &mut cs, &mut cb1);
        model.forward_legal_raise_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
            &o_eq, &i_eq, &vol_o, &vol_i, spr_v, &mut po, &mut pi,
        );

        let ref_o = [0.5448068f32, 0.3187461, -0.0480236, -0.2130487];
        let ref_i = [1.0049793f32, 1.6532658, 1.1237158, 0.1181647];
        for k in 0..4 {
            assert!(
                (po[k] - ref_o[k]).abs() < 1.5e-2,
                "PDRVN009 OOP pred[{k}] mismatch: rust={} pytorch={}",
                po[k],
                ref_o[k]
            );
            assert!(
                (pi[k] - ref_i[k]).abs() < 1.5e-2,
                "PDRVN009 IP pred[{k}] mismatch: rust={} pytorch={}",
                pi[k],
                ref_i[k]
            );
        }
    }

    #[test]
    fn pdrvn10_matches_pytorch_reference() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/pdrvn10_parity_test.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN10_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v10(&mut f).unwrap();

        let mut rt_buf = Vec::new();
        model.write_to(&mut rt_buf).unwrap();
        assert_eq!(&rt_buf[..8], PDRVN10_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v10(&mut &rt_buf[8..]).unwrap();
        assert!(
            model
                .diff_game
                .as_ref()
                .is_some_and(|g| g.is_legal_raise && g.exact_xr_posterior)
                && model.is_polar
                && model.num_rounds == 2
        );

        let all = crate::belief::all_1326_combos();
        let o_idx = [0usize, 10, 50, 100];
        let i_idx = [0usize, 20, 51, 200];
        let o_rw = [0.15f32, 0.25, 0.35, 0.25];
        let i_rw = [0.30f32, 0.20, 0.10, 0.40];
        let o_ww = [0.1176471f32, 0.245098, 0.3431373, 0.2941177];
        let i_ww = [0.0f32, 0.0980392, 0.1176471, 0.7843137];
        let o_eq = [0.12f32, 0.43, 0.71, 0.94];
        let i_eq = [0.88f32, 0.55, 0.31, 0.09];
        let o_std = [0.05f32, 0.18, 0.35, 0.11];
        let i_std = [0.38f32, 0.24, 0.08, 0.29];

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        g_in[47] = 0.5;
        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_pos = Vec::new();
        let mut ip_pos = Vec::new();
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        for (k, &idx) in o_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            oop_combos.push(ComboWeight { first: c1, second: c2, weight: o_rw[k] });
            oop_pos.push((k, idx));
            oop_norm[idx] = o_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = 0.1 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            oop_feats[k][3] = o_std[k];
        }
        for (k, &idx) in i_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            ip_combos.push(ComboWeight { first: c1, second: c2, weight: i_rw[k] });
            ip_pos.push((k, idx));
            ip_norm[idx] = i_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                ip_feats[k][j] = 0.15 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            ip_feats[k][3] = i_std[k];
        }

        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_ctx_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let mut ctx_silu = gctx.clone();
        silu_inplace(&mut ctx_silu);

        let mut g5 = V5Scratch::default();
        g5.t_oop.resize(4, 0.0);
        g5.t_ip.resize(4, 0.0);
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &i_eq, &mut g5.ip_slot, &mut g5.spec_oop,
        );
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &o_eq, &mut g5.oop_slot, &mut g5.spec_ip,
        );
        let vol_o: Vec<f32> = o_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        let vol_i: Vec<f32> = i_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        model.compute_legal_bin_pair_mass_into(
            &oop_combos, &oop_pos, &oop_norm, &o_eq, &vol_o,
            &ip_combos, &ip_pos, &ip_norm, &i_eq, &vol_i,
            &mut g5.ip_slot, &mut g5.jn, &mut g5.jn_row, &mut g5.jn_col,
        );
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, Some(&g5.spec_oop), &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, Some(&g5.spec_ip), &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);

        for r in 0..model.num_rounds {
            model.forward_split_blocker_into(
                &model.blockers[r], &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
                &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_split_blocker_into(
                &model.blockers[r], &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
                &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_dominance_block_with_legal_pair_into(
                &model.dom_blocks[r], &g5.c_oop, &g5.c_ip, &o_eq, &i_eq, Some(&vol_o), Some(&vol_i), &o_ww, &i_ww,
                Some((&g5.jn, &g5.jn_row, &g5.jn_col)),
                &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
                &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
                &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
                &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
                &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
        }

        let spr_v = ((g_in[47] * 4.0).clamp(-2.0, 6.0).exp_m1()).max(0.0);
        let c_pos = model.spr_scale.exp().ln_1p() + 1e-4;
        let spr_gate = spr_v / (spr_v + c_pos);
        let mut po = [0.0f32; 4];
        let mut pi = [0.0f32; 4];
        model.forward_eqr_head_into(&g5.c_oop, &o_eq, Some(&g5.t_oop), spr_gate, &mut po, &mut cs, &mut cb1);
        model.forward_eqr_head_into(&g5.c_ip, &i_eq, Some(&g5.t_ip), spr_gate, &mut pi, &mut cs, &mut cb1);
        model.forward_legal_raise_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
            &o_eq, &i_eq, &vol_o, &vol_i, spr_v, &mut po, &mut pi,
        );

        let ref_o = [0.2267679f32, 0.5416433, 0.8284046, 1.0494858];
        let ref_i = [0.88f32, 0.442379, 0.2024077, -0.0241714];
        for k in 0..4 {
            assert!(
                (po[k] - ref_o[k]).abs() < 1.5e-2,
                "PDRVN010 OOP pred[{k}] mismatch: rust={} pytorch={}",
                po[k],
                ref_o[k]
            );
            assert!(
                (pi[k] - ref_i[k]).abs() < 1.5e-2,
                "PDRVN010 IP pred[{k}] mismatch: rust={} pytorch={}",
                pi[k],
                ref_i[k]
            );
        }
        // Exact SPR = 0 boundary invariance check
        let mut po0 = [0.0f32; 4];
        let mut pi0 = [0.0f32; 4];
        model.forward_eqr_head_into(&g5.c_oop, &o_eq, Some(&g5.t_oop), 0.0, &mut po0, &mut cs, &mut cb1);
        model.forward_eqr_head_into(&g5.c_ip, &i_eq, Some(&g5.t_ip), 0.0, &mut pi0, &mut cs, &mut cb1);
        model.forward_legal_raise_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
            &o_eq, &i_eq, &vol_o, &vol_i, 0.0, &mut po0, &mut pi0,
        );
        for k in 0..4 {
            assert!((po0[k] - o_eq[k]).abs() < 1e-6);
            assert!((pi0[k] - i_eq[k]).abs() < 1e-6);
        }
    }

    #[test]
    #[ignore]
    fn bench_vnet_forward_sizes() {
        use std::time::Instant;
        let board = Board::from_str("As7h2c9d3s").unwrap();
        let mut oop = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip = [0.0f32; NUM_PRIVATE_COMBOS];
        for i in 0..350 {
            oop[i * 3] = 1.0 / 350.0;
            ip[i * 3 + 1] = 1.0 / 350.0;
        }
        let input = encode_pbs_input(&board, 1000, 5000, &oop, &ip);
        for &(h, b) in &[(512usize, 4usize), (768, 4), (1024, 6)] {
            let model = ValueNetModel::neutral_test_model(h, b, 5);
            let mut hidden = vec![0.0f32; h];
            let n = 200;
            let t0 = Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..n {
                model.forward_trunk(&input, &mut hidden);
                for k in 0..350 {
                    acc += model.project_out_row(&hidden, k * 3);
                    acc += model.project_out_row(&hidden, NUM_PRIVATE_COMBOS + k * 3 + 1);
                }
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
            println!("hidden={h} blocks={b}: {us:.1} us/eval (acc={acc:.1})");
        }
    }

    #[test]
    #[ignore]
    fn bench_vnet_v3_breakdown() {
        use std::time::Instant;
        for (label, path_str, board_str) in [
            (
                "Flop c64",
                "../../work/models/flop_end_v3_100k_c64_ema.pdrvn",
                "Qd4s4d",
            ),
            (
                "Turn c48",
                "../../work/models/turn_end_v3_100k_c48_ema.pdrvn",
                "Qd4s4d2s",
            ),
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path_str);
            if !path.exists() {
                continue;
            }
            let eval = ValueNetLeafEvaluator::load_file(&path).unwrap();
            let ValueNetBackend::TwoRoundDeepSetV3(ref model) = eval.backend else {
                continue;
            };
            let board = Board::from_str(board_str).unwrap();
            let all = crate::belief::all_1326_combos();
            let mut oop_combos = Vec::new();
            let mut ip_combos = Vec::new();
            let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                if oop_combos.len() < 280 && idx % 3 == 0 {
                    oop_combos.push(ComboWeight { first: c1, second: c2, weight: 1.0 });
                    oop_norm[idx] = 1.0;
                }
                if ip_combos.len() < 280 && idx % 3 == 1 {
                    ip_combos.push(ComboWeight { first: c1, second: c2, weight: 1.0 });
                    ip_norm[idx] = 1.0;
                }
            }
            let os: f32 = oop_norm.iter().sum();
            let is: f32 = ip_norm.iter().sum();
            for v in &mut oop_norm { *v /= os; }
            for v in &mut ip_norm { *v /= is; }
            let _ = crate::equity_features::prewarm_active_plan(&board, &oop_combos, &ip_combos);

            let n = 200usize;
            let t0 = Instant::now();
            let mut eq_feat = crate::equity_features::ExactEquityFeatures::default();
            for _ in 0..n {
                eq_feat = compute_exact_equity_features_for_combos(
                    &board, &oop_norm, &ip_norm, Some((&oop_combos, &ip_combos))
                ).unwrap();
            }
            let us_eq = t0.elapsed().as_secs_f64() * 1e6 / n as f64;

            let t1 = Instant::now();
            let mut g_in = [0.0f32; EQV2_GLOBAL_DIM];
            let mut oop_stats = OpponentRemovalStats::from_range(&oop_combos, &oop_norm, &eq_feat.eq_oop);
            let mut ip_stats = OpponentRemovalStats::from_range(&ip_combos, &ip_norm, &eq_feat.eq_ip);
            for _ in 0..n {
                oop_stats = OpponentRemovalStats::from_range(&oop_combos, &oop_norm, &eq_feat.eq_oop);
                ip_stats = OpponentRemovalStats::from_range(&ip_combos, &ip_norm, &eq_feat.eq_ip);
                let (g, _) = encode_eqv2_global(
                    board.cards().len(), 1000, 10000, &oop_combos, &ip_combos,
                    &oop_norm, &ip_norm, &eq_feat, &oop_stats, &ip_stats
                );
                g_in = g;
            }
            let us_gfeat = t1.elapsed().as_secs_f64() * 1e6 / n as f64;

            let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let t2 = Instant::now();
            for _ in 0..n {
                model.forward_global_emb_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
            }
            let us_gnn = t2.elapsed().as_secs_f64() * 1e6 / n as f64;

            let mut oop_feats = Vec::with_capacity(280);
            let mut ip_feats = Vec::with_capacity(280);
            let t3 = Instant::now();
            for _ in 0..n {
                oop_feats.clear();
                ip_feats.clear();
                for cw in &oop_combos {
                    let idx = combo_index_1326(cw.first, cw.second).unwrap();
                    oop_feats.push(encode_eqv2_combo(
                        cw.first, cw.second, idx, false, g_in[47],
                        &oop_norm, &ip_norm, &eq_feat.eq_oop, &eq_feat.eq_ip,
                        &eq_feat.std_oop, &eq_feat.nut_oop, &ip_stats,
                    ));
                }
                for cw in &ip_combos {
                    let idx = combo_index_1326(cw.first, cw.second).unwrap();
                    ip_feats.push(encode_eqv2_combo(
                        cw.first, cw.second, idx, true, g_in[47],
                        &ip_norm, &oop_norm, &eq_feat.eq_ip, &eq_feat.eq_oop,
                        &eq_feat.std_ip, &eq_feat.nut_ip, &oop_stats,
                    ));
                }
            }
            let us_cfeat = t3.elapsed().as_secs_f64() * 1e6 / n as f64;

            let (mut cs, mut cb1, mut cb2, mut c1_o, mut c1_i) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let t4 = Instant::now();
            for _ in 0..n {
                model.forward_round1_into(&gemb, &oop_feats, &mut c1_o, &mut cs, &mut cb1, &mut cb2);
                model.forward_round1_into(&gemb, &ip_feats, &mut c1_i, &mut cs, &mut cb1, &mut cb2);
            }
            let us_r1 = t4.elapsed().as_secs_f64() * 1e6 / n as f64;

            let p_ctx = vec![0.0f32; model.combo_h];
            let mut d_o = vec![0.0f32; oop_feats.len()];
            let mut d_i = vec![0.0f32; ip_feats.len()];
            let t5 = Instant::now();
            for _ in 0..n {
                model.forward_round2_into(&c1_o, oop_feats.len(), &p_ctx, &mut d_o, &mut cs, &mut cb1, &mut cb2);
                model.forward_round2_into(&c1_i, ip_feats.len(), &p_ctx, &mut d_i, &mut cs, &mut cb1, &mut cb2);
            }
            let us_r2 = t5.elapsed().as_secs_f64() * 1e6 / n as f64;
            let tot = us_eq + us_gfeat + us_gnn + us_cfeat + us_r1 + us_r2;
            println!(
                "{label:8}: TOTAL={tot:6.1}us | eq={us_eq:5.1}us gfeat={us_gfeat:4.1}us gnn={us_gnn:5.1}us cfeat={us_cfeat:4.1}us r1={us_r1:5.1}us r2={us_r2:5.1}us"
            );
        }
    }

    #[test]
    fn can_donk_global_in_53_changes_hash_and_model_output() {
        let board = Board::from_str("AsKd7c").unwrap();
        let oop = vec![ComboWeight {
            first: pokedr_core::Card::from_str("Ah").unwrap(),
            second: pokedr_core::Card::from_str("Qh").unwrap(),
            weight: 1.0,
        }];
        let ip = vec![ComboWeight {
            first: pokedr_core::Card::from_str("Kh").unwrap(),
            second: pokedr_core::Card::from_str("Jh").unwrap(),
            weight: 1.0,
        }];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        oop_norm[combo_index_1326(oop[0].first, oop[0].second).unwrap()] = 1.0;
        ip_norm[combo_index_1326(ip[0].first, ip[0].second).unwrap()] = 1.0;
        let h0 = leaf_pbs_hash128(&board, 1000, 9000, false, &oop, &ip, &oop_norm, &ip_norm);
        let h1 = leaf_pbs_hash128(&board, 1000, 9000, true, &oop, &ip, &oop_norm, &ip_norm);
        assert_ne!(h0, h1, "leaf_pbs_hash128 must distinguish can_donk=false vs true");

        // Build a minimal synthetic EquityGridDominanceModel (global_in=53) where g_in[52] has non-zero weight,
        // and verify binary write + read round-trip preserves global_in=53 and propagates g_in[52]!
        let mut w_g = vec![0.0f32; 8 * 53];
        for r in 0..8 {
            w_g[r * 53 + 52] = if r % 2 == 0 { 2.0 } else { -1.5 };
            w_g[r * 53] = 0.5;
        }
        let lin = |i, o, w: Vec<f32>| LinearWeights::new(i, o, w, vec![0.0; o]);
        let ln = |d| LayerNormWeights {
            weight: vec![1.0; d],
            bias: vec![0.0; d],
        };
        let blk = |d| ResBlockWeights {
            norm1: ln(d),
            fc1: lin(d, d, vec![0.0; d * d]),
            norm2: ln(d),
            fc2: lin(d, d, vec![0.0; d * d]),
        };
        let adaln = |d, c| AdaLNResBlockWeights {
            norm1: ln(d),
            fc1: lin(d, d, vec![0.0; d * d]),
            norm2: ln(d),
            fc2: lin(d, d, vec![0.0; d * d]),
            ada: lin(c, d * 3, vec![0.0; d * 3 * c]),
        };
        let model = EquityGridDominanceModel {
            global_in: 53,
            combo_in: EQV2_COMBO_DIM,
            global_h: 8,
            context_dim: 8,
            combo_h: 4,
            num_bins: 4,
            num_heads: 2,
            num_rounds: 1,
            use_invariants: true,
            is_polar: false,
            is_smooth_spr: false,
            full_spr_backbone: false,
            has_draw_geom: false,
            spr_scale: 0.0,
            spr_basis_raw: Vec::new(),
            street_tag: 3,
            g_in_proj: lin(53, 8, w_g),
            g_in_norm: ln(8),
            g_blocks: vec![blk(8)],
            g_out_norm: ln(8),
            g_out_proj: lin(8, 8, (0..64).map(|k| if k % 9 == 0 { 1.0 } else { 0.1 }).collect()),
            c1_g_proj: lin(8, 4, vec![0.5; 32]),
            c1_f_proj: lin(EQV2_COMBO_DIM, 4, vec![0.0; 4 * EQV2_COMBO_DIM]),
            c1_spec_proj: None,
            c1_in_norm: ln(4),
            c1_block: adaln(4, 8),
            blockers: vec![SplitBlockerWeights {
                norm: ln(8),
                proj: lin(8, 4, vec![0.0; 32]),
            }],
            dom_blocks: vec![EquityDominanceWeights {
                bin_in_proj: lin(6, 4, vec![0.0; 24]),
                bin_pos: vec![0.0; 8 * 4],
                conv_norm: ln(4),
                conv_weight: vec![0.0; 4 * 2 * 5],
                conv_bias: vec![0.0; 4],
                conv_out: lin(4, 4, vec![0.0; 16]),
                attn_norm: ln(4),
                q_proj: lin(4, 4, vec![0.0; 16]),
                k_proj: lin(4, 4, vec![0.0; 16]),
                v_proj: lin(4, 4, vec![0.0; 16]),
                o_proj: lin(4, 4, vec![0.0; 16]),
                rel_bias: vec![0.0; 2 * 4 * 7],
                ffn_norm: ln(4),
                ffn_fc1: lin(4, 8, vec![0.0; 32]),
                ffn_fc2: lin(8, 4, vec![0.0; 32]),
                read_norm: ln(8),
                read_proj: lin(8, 4, vec![0.0; 32]),
                fused_readout: FusedReadoutWeights::from_norm_proj(
                    &ln(8),
                    &lin(8, 4, vec![0.0; 32]),
                    4,
                    false,
                ),
                transfer_u: Some(lin(4, 16, vec![0.0; 64])),
                transfer_v: Some(lin(4, 16, vec![0.0; 64])),
            }],
            dec_blocks: vec![adaln(4, 8)],
            out_norm: ln(4),
            out_proj: lin(4, 2, vec![0.5; 8]),
            combo_nl: None,
            diff_game: None,
            tourney: None,
            tourney_v16: None,
        };
        let mut buf = Vec::new();
        model.write_to(&mut buf).unwrap();
        let mut cursor = std::io::Cursor::new(&buf[8..]);
        let reloaded = EquityGridDominanceModel::read_after_magic_versioned(
            &mut cursor,
            true,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(reloaded.global_in, 53);

        let mut g0 = [0.0f32; 53];
        g0[0] = 1.0;
        let mut g1 = g0;
        g1[52] = 1.0;
        let (mut gs, mut gb1, mut gb2, mut ctx0, mut emb0) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut ctx1, mut emb1) = (Vec::new(), Vec::new());
        reloaded.forward_global_ctx_into(&g0, &mut gs, &mut gb1, &mut gb2, &mut ctx0, &mut emb0);
        reloaded.forward_global_ctx_into(&g1, &mut gs, &mut gb1, &mut gb2, &mut ctx1, &mut emb1);
        let diff: f32 = ctx0
            .iter()
            .zip(&ctx1)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff > 0.1,
            "global_in=53 model must propagate g_in[52]=can_donk into ctx, diff={diff}"
        );
    }

    #[test]
    fn v5_leaf_suit_isomorphism_matches_exact_full_path_on_production_models() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let flop_path = manifest.join("../../work/models/flop_end_v12_c48_r2_g52_ep24.pdrvn");
        let river_path = manifest.join("../../work/models/river_v6_r2_100k_c48.pdrvn");
        if !flop_path.exists() || !river_path.exists() {
            return;
        }
        let flop_eval = ValueNetLeafEvaluator::load_file(&flop_path).unwrap();
        let river_eval = ValueNetLeafEvaluator::load_file(&river_path).unwrap();
        let all = crate::belief::all_1326_combos();

        let cases: &[(&str, &ValueNetLeafEvaluator, &str, bool)] = &[
            ("FlopTwoTone", &flop_eval, "9sQhTh", false),
            ("FlopPairedRainbow", &flop_eval, "9s9cJh", false),
            ("FlopPairedTwoTone", &flop_eval, "6hQsQd", false),
            ("FlopMonotone", &flop_eval, "As8s4s", false),
            ("FlopTrips", &flop_eval, "5h5d5c", false),
            ("FlopRainbow", &flop_eval, "As7h2c", false),
            ("FlopTwoToneAsymmetric", &flop_eval, "9sQhTh", true),
            ("RiverFourFlush", &river_eval, "Jh4d3d8d2d", false),
        ];

        for &(label, eval, board_str, break_sym) in cases {
            let board = Board::from_str(board_str).unwrap();
            let mut oop_combos = Vec::new();
            let mut ip_combos = Vec::new();
            let mut oop_reach = Vec::new();
            let mut ip_reach = Vec::new();
            for &(_idx, (c1, c2)) in all.iter().enumerate().collect::<Vec<_>>().iter() {
                if board.contains(*c1) || board.contains(*c2) {
                    continue;
                }
                let r_sum = (c1.rank.index() + c2.rank.index()) as f32;
                let suited = c1.suit == c2.suit;
                if c1.rank.index() >= 5 || suited {
                    let w = 0.25 + 0.03 * r_sum;
                    oop_combos.push(ComboWeight { first: *c1, second: *c2, weight: w });
                    oop_reach.push(w);
                }
                if c2.rank.index() >= 5 || c1.rank == c2.rank {
                    let w = 0.30 + 0.025 * r_sum;
                    ip_combos.push(ComboWeight { first: *c1, second: *c2, weight: w });
                    ip_reach.push(w);
                }
            }
            if break_sym {
                if let Some(pos) = oop_combos.iter().position(|cw| {
                    (cw.first == pokedr_core::Card::from_str("Ac").unwrap()
                        && cw.second == pokedr_core::Card::from_str("Kd").unwrap())
                        || (cw.second == pokedr_core::Card::from_str("Ac").unwrap()
                            && cw.first == pokedr_core::Card::from_str("Kd").unwrap())
                }) {
                    oop_reach[pos] *= 9.0;
                }
            }
            let ctx = LeafEvalContext {
                board: &board,
                pot: 1800,
                oop_total_commit: 900,
                ip_total_commit: 900,
                oop_stack: 19100,
                ip_stack: 19100,
                can_donk: false,
                rake: pokedr_core::RakeConfig::NONE,
                update_player: Player::Oop,
                oop_combos: &oop_combos,
                ip_combos: &ip_combos,
                oop_reach: &oop_reach,
                ip_reach: &ip_reach,
            };
            let mut fast_o = vec![0.0f32; oop_combos.len()];
            let mut fast_i = vec![0.0f32; ip_combos.len()];
            let mut ref_o = vec![0.0f32; oop_combos.len()];
            let mut ref_i = vec![0.0f32; ip_combos.len()];
            eval.evaluate_leaf_inner_ex(&ctx, Some(&mut fast_o), Some(&mut fast_i), true)
                .unwrap();
            eval.evaluate_leaf_inner_ex(&ctx, Some(&mut ref_o), Some(&mut ref_i), false)
                .unwrap();

            let oop_sum: f32 = oop_reach.iter().sum();
            let ip_sum: f32 = ip_reach.iter().sum();
            // Compare normalized conditional pot-fraction CFVs (`cfv / (opp_sum * pot)`)
            let scale_o = 1.0 / (ip_sum * 1800.0).max(1.0);
            let scale_i = 1.0 / (oop_sum * 1800.0).max(1.0);
            let max_err_o = fast_o
                .iter()
                .zip(&ref_o)
                .map(|(a, b)| (a - b).abs() * scale_o)
                .fold(0.0f32, f32::max);
            let max_err_i = fast_i
                .iter()
                .zip(&ref_i)
                .map(|(a, b)| (a - b).abs() * scale_i)
                .fold(0.0f32, f32::max);
            assert!(
                max_err_o < 5e-4 && max_err_i < 5e-4,
                "{label} ({board_str}): V5 iso fast path diverged! max_err_o={max_err_o:.6} max_err_i={max_err_i:.6}"
            );
        }
    }

    #[test]
    fn quantized_pdrvn_bf16_and_int8_roundtrip_and_parity_on_production_models() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let flop_path = manifest.join("../../work/models/flop_end_v12_c48_r2_g52_ep24.pdrvn");
        let river_path = manifest.join("../../work/models/river_v6_r2_100k_c48.pdrvn");
        if !flop_path.exists() || !river_path.exists() {
            return;
        }
        let all = crate::belief::all_1326_combos();
        for (label, path, board_str) in [
            ("flop_v12", &flop_path, "9sQhTh"),
            ("river_v6", &river_path, "Kd8c3s2h5d"),
        ] {
            let orig_bytes = std::fs::metadata(path).unwrap().len() as f64;
            let eval_f32 = ValueNetLeafEvaluator::load_file(path).unwrap();
            let board = Board::from_str(board_str).unwrap();
            let mut oop_combos = Vec::new();
            let mut ip_combos = Vec::new();
            let mut oop_reach = Vec::new();
            let mut ip_reach = Vec::new();
            for &(c1, c2) in &all {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                if c1.rank.index() >= 7 {
                    oop_combos.push(ComboWeight { first: c1, second: c2, weight: 1.0 });
                    oop_reach.push(1.0);
                }
                if c2.rank.index() >= 6 {
                    ip_combos.push(ComboWeight { first: c1, second: c2, weight: 1.0 });
                    ip_reach.push(1.0);
                }
            }
            let ctx = LeafEvalContext {
                board: &board,
                pot: 1800,
                oop_total_commit: 900,
                ip_total_commit: 900,
                oop_stack: 19100,
                ip_stack: 19100,
                can_donk: false,
                rake: pokedr_core::RakeConfig::NONE,
                update_player: Player::Oop,
                oop_combos: &oop_combos,
                ip_combos: &ip_combos,
                oop_reach: &oop_reach,
                ip_reach: &ip_reach,
            };
            let mut ref_o = vec![0.0f32; oop_combos.len()];
            let mut ref_i = vec![0.0f32; ip_combos.len()];
            eval_f32.evaluate_leaf_both(&ctx, &mut ref_o, &mut ref_i).unwrap();
            let scale_o = 1.0 / (ip_reach.iter().sum::<f32>() * 1800.0);
            let scale_i = 1.0 / (oop_reach.iter().sum::<f32>() * 1800.0);

            for (codec, min_ratio, max_mae) in [
                (WeightCodec::Bf16, 1.90, 0.002f32),
                (WeightCodec::Int8PerRow, 3.20, 0.008f32),
            ] {
                let tmp = std::env::temp_dir().join(format!("pokedr_qtest_{label}_{:?}.pdrvn", codec));
                eval_f32.save_quantized_file(&tmp, codec).unwrap();
                let q_bytes = std::fs::metadata(&tmp).unwrap().len() as f64;
                let ratio = orig_bytes / q_bytes;
                let eval_q = ValueNetLeafEvaluator::load_file(&tmp).unwrap();
                let _ = std::fs::remove_file(&tmp);

                let mut q_o = vec![0.0f32; oop_combos.len()];
                let mut q_i = vec![0.0f32; ip_combos.len()];
                eval_q.evaluate_leaf_both(&ctx, &mut q_o, &mut q_i).unwrap();
                let mae_o = q_o
                    .iter()
                    .zip(&ref_o)
                    .map(|(a, b)| (a - b).abs() * scale_o)
                    .sum::<f32>()
                    / q_o.len() as f32;
                let mae_i = q_i
                    .iter()
                    .zip(&ref_i)
                    .map(|(a, b)| (a - b).abs() * scale_i)
                    .sum::<f32>()
                    / q_i.len() as f32;
                assert!(
                    ratio >= min_ratio,
                    "{label} {codec:?}: compression ratio {ratio:.2}x < {min_ratio:.2}x"
                );
                assert!(
                    mae_o < max_mae && mae_i < max_mae,
                    "{label} {codec:?}: quantized MAE too high! mae_o={mae_o:.6} mae_i={mae_i:.6}"
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore]
    fn bench_flop_iso_exact_cputime_speedup() {
        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: i64,
        }
        unsafe extern "C" {
            fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
        }
        const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
        let thread_cpu_ns = || -> u64 {
            let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
            unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) };
            (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
        };

        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let flop_path = manifest.join("../../work/models/flop_end_v12_c48_r2_g52_ep24.pdrvn");
        if !flop_path.exists() {
            return;
        }
        let flop_eval = ValueNetLeafEvaluator::load_file(&flop_path).unwrap();
        let all = crate::belief::all_1326_combos();
        println!(
            "{:<18} | {:>5} | {:>9} | {:>9} | {:>7} | {:>9} | {:>9} | {:>7}",
            "Texture", "Group", "EqOFF(us)", "EqON(us)", "EqSpdup", "LeafOFF", "LeafON", "LeafSpd"
        );
        for (label, grp, board_str) in [
            ("Rainbow", "S1", "As7h2c"),
            ("TwoTone", "S2", "9sQhTh"),
            ("PairedRainbow", "S2", "9s9cJh"),
            ("PairedTwoTone", "S2", "6hQsQd"),
            ("Monotone", "S3", "As8s4s"),
            ("Trips", "S3", "5h5d5c"),
        ] {
            let board = Board::from_str(board_str).unwrap();
            let mut oop_combos = Vec::new();
            let mut ip_combos = Vec::new();
            let mut oop_reach = Vec::new();
            let mut ip_reach = Vec::new();
            let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                let r_sum = (c1.rank.index() + c2.rank.index()) as f32;
                let suited = c1.suit == c2.suit;
                if c1.rank.index() >= 5 || suited {
                    let w = 0.25 + 0.03 * r_sum;
                    oop_combos.push(ComboWeight { first: c1, second: c2, weight: w });
                    oop_reach.push(w);
                    oop_norm[idx] = w;
                }
                if c2.rank.index() >= 5 || c1.rank == c2.rank {
                    let w = 0.30 + 0.025 * r_sum;
                    ip_combos.push(ComboWeight { first: c1, second: c2, weight: w });
                    ip_reach.push(w);
                    ip_norm[idx] = w;
                }
            }
            let so: f32 = oop_norm.iter().sum();
            let si: f32 = ip_norm.iter().sum();
            for x in &mut oop_norm { *x /= so; }
            for x in &mut ip_norm { *x /= si; }
            let ctx = LeafEvalContext {
                board: &board,
                pot: 1800,
                oop_total_commit: 900,
                ip_total_commit: 900,
                oop_stack: 19100,
                ip_stack: 19100,
                can_donk: false,
                rake: pokedr_core::RakeConfig::NONE,
                update_player: Player::Oop,
                oop_combos: &oop_combos,
                ip_combos: &ip_combos,
                oop_reach: &oop_reach,
                ip_reach: &ip_reach,
            };
            let mut out_o = vec![0.0f32; oop_combos.len()];
            let mut out_i = vec![0.0f32; ip_combos.len()];

            // Warmup caches
            let _ = compute_exact_equity_features_for_combos_ex(&board, &oop_norm, &ip_norm, Some((&oop_combos, &ip_combos)), false);
            let _ = compute_exact_equity_features_for_combos_ex(&board, &oop_norm, &ip_norm, Some((&oop_combos, &ip_combos)), true);
            flop_eval.evaluate_leaf_inner_ex(&ctx, Some(&mut out_o), Some(&mut out_i), false).unwrap();
            flop_eval.evaluate_leaf_inner_ex(&ctx, Some(&mut out_o), Some(&mut out_i), true).unwrap();

            const REPS: u64 = 20;
            let mut eq_off = 0u64;
            let mut eq_on = 0u64;
            let mut lf_off = 0u64;
            let mut lf_on = 0u64;
            for _ in 0..REPS {
                let t0 = thread_cpu_ns();
                let _ = compute_exact_equity_features_for_combos_ex(&board, &oop_norm, &ip_norm, Some((&oop_combos, &ip_combos)), false);
                eq_off += thread_cpu_ns() - t0;
                let t1 = thread_cpu_ns();
                let _ = compute_exact_equity_features_for_combos_ex(&board, &oop_norm, &ip_norm, Some((&oop_combos, &ip_combos)), true);
                eq_on += thread_cpu_ns() - t1;

                let t2 = thread_cpu_ns();
                flop_eval.evaluate_leaf_inner_ex(&ctx, Some(&mut out_o), Some(&mut out_i), false).unwrap();
                lf_off += thread_cpu_ns() - t2;
                let t3 = thread_cpu_ns();
                flop_eval.evaluate_leaf_inner_ex(&ctx, Some(&mut out_o), Some(&mut out_i), true).unwrap();
                lf_on += thread_cpu_ns() - t3;
            }
            let eq_off_us = eq_off as f64 / (REPS as f64 * 1000.0);
            let eq_on_us = eq_on as f64 / (REPS as f64 * 1000.0);
            let lf_off_us = lf_off as f64 / (REPS as f64 * 1000.0);
            let lf_on_us = lf_on as f64 / (REPS as f64 * 1000.0);
            println!(
                "{:<18} | {:>5} | {:>9.1} | {:>9.1} | {:>6.2}x | {:>9.1} | {:>9.1} | {:>6.2}x",
                label,
                grp,
                eq_off_us,
                eq_on_us,
                eq_off_us / eq_on_us.max(1.0),
                lf_off_us,
                lf_on_us,
                lf_off_us / lf_on_us.max(1.0),
            );
        }
    }

    fn make_synthetic_pdrvn11_model() -> EquityGridDominanceModel {
        fn next_f(state: &mut u64, scale: f32) -> f32 {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*state >> 40) as f32) / ((1u64 << 24) as f32);
            (2.0 * u - 1.0) * scale
        }
        fn lin(st: &mut u64, i: usize, o: usize, sc: f32) -> LinearWeights {
            let w: Vec<f32> = (0..i * o).map(|_| next_f(st, sc)).collect();
            let b: Vec<f32> = (0..o).map(|_| next_f(st, sc * 0.2)).collect();
            LinearWeights::new(i, o, w, b)
        }
        fn ln(d: usize) -> LayerNormWeights {
            LayerNormWeights {
                weight: vec![1.0; d],
                bias: vec![0.0; d],
            }
        }
        fn blk(st: &mut u64, d: usize) -> ResBlockWeights {
            ResBlockWeights {
                norm1: ln(d),
                fc1: lin(st, d, d, 0.25),
                norm2: ln(d),
                fc2: lin(st, d, d, 0.25),
            }
        }
        fn adaln(st: &mut u64, d: usize, c: usize) -> AdaLNResBlockWeights {
            AdaLNResBlockWeights {
                norm1: ln(d),
                fc1: lin(st, d, d, 0.25),
                norm2: ln(d),
                fc2: lin(st, d, d, 0.25),
                ada: lin(st, c, d * 3, 0.15),
            }
        }
        let mut st: u64 = 0x11_2026_1227;
        let ch = 8usize;
        let gh = 16usize;
        let ctx = 12usize;
        let raw_bins = 8usize;
        let nb = raw_bins * 2;
        let nh = 2usize;
        let dh = ch / nh;
        let m_cnt = 5usize;
        let tr = m_cnt * 4;
        let read_norm = ln(ch * 3);
        let read_proj = lin(&mut st, ch * 3, ch, 0.2);
        let fused_readout = FusedReadoutWeights::from_norm_proj(&read_norm, &read_proj, ch, true);
        let dom = EquityDominanceWeights {
            bin_in_proj: lin(&mut st, ch + 2, ch, 0.2),
            bin_pos: (0..2 * nb * ch).map(|_| next_f(&mut st, 0.1)).collect(),
            conv_norm: ln(ch),
            conv_weight: (0..ch * dh * 5).map(|_| next_f(&mut st, 0.2)).collect(),
            conv_bias: (0..ch).map(|_| next_f(&mut st, 0.05)).collect(),
            conv_out: lin(&mut st, ch, ch, 0.2),
            attn_norm: ln(ch),
            q_proj: lin(&mut st, ch, ch, 0.2),
            k_proj: lin(&mut st, ch, ch, 0.2),
            v_proj: lin(&mut st, ch, ch, 0.2),
            o_proj: lin(&mut st, ch, ch, 0.2),
            rel_bias: (0..nh * 16 * (2 * raw_bins - 1)).map(|_| next_f(&mut st, 0.1)).collect(),
            ffn_norm: ln(ch),
            ffn_fc1: lin(&mut st, ch, ch * 2, 0.2),
            ffn_fc2: lin(&mut st, ch * 2, ch, 0.2),
            read_norm,
            read_proj,
            fused_readout,
            transfer_u: Some(lin(&mut st, ch, tr, 0.35)),
            transfer_v: Some(lin(&mut st, ch, tr, 0.35)),
        };
        let out_proj = lin(&mut st, ch, 2 * m_cnt, 0.55);
        let diff_game = DiffGameHeadWeights {
            is_legal_raise: true,
            exact_xr_posterior: true,
            is_smooth_spr: true,
            smooth_min_p4: false,
            skew_rank: 4,
            skew_u: lin(&mut st, ch, 4, 0.3),
            skew_v: lin(&mut st, ch, 4, 0.3),
            oop_strat: lin(&mut st, ch, 13, 0.35),
            ip_strat: lin(&mut st, ch, 13, 0.35),
            call_temp: 1.2,
            game_scale: 0.2,
            spr_strat_mod: None,
        };
        EquityGridDominanceModel {
            global_in: EQV2_GLOBAL_DIM + 1,
            combo_in: EQV2_COMBO_DIM,
            global_h: gh,
            context_dim: ctx,
            combo_h: ch,
            num_bins: nb,
            num_heads: nh,
            num_rounds: 1,
            use_invariants: true,
            is_polar: true,
            is_smooth_spr: true,
            full_spr_backbone: false,
            has_draw_geom: false,
            spr_scale: -1.25,
            spr_basis_raw: vec![-0.8732, 0.5403, 2.4139, 5.9965, 14.9990],
            street_tag: 3,
            g_in_proj: lin(&mut st, EQV2_GLOBAL_DIM + 1, gh, 0.25),
            g_in_norm: ln(gh),
            g_blocks: vec![blk(&mut st, gh)],
            g_out_norm: ln(gh),
            g_out_proj: lin(&mut st, gh, ctx, 0.25),
            c1_g_proj: lin(&mut st, ctx, ch, 0.25),
            c1_f_proj: lin(&mut st, EQV2_COMBO_DIM, ch, 0.25),
            c1_spec_proj: Some(lin(&mut st, 16, ch, 0.25)),
            c1_in_norm: ln(ch),
            c1_block: adaln(&mut st, ch, ctx),
            blockers: vec![SplitBlockerWeights {
                norm: ln(ch * 2),
                proj: lin(&mut st, ch * 2, ch, 0.2),
            }],
            dom_blocks: vec![dom],
            dec_blocks: vec![adaln(&mut st, ch, ctx)],
            out_norm: ln(ch),
            out_proj,
            combo_nl: None,
            diff_game: Some(diff_game),
            tourney: None,
            tourney_v16: None,
        }
    }

    #[test]
    fn pdrvn11_smooth_spr_dual_implicit_proj_matches_fd_and_s0_and_quant() {
        use pokedr_core::{Board, RangeSpec};
        use std::str::FromStr;

        let model = make_synthetic_pdrvn11_model();

        // 1. Round-trip F32 + PDRVNQ01 BF16 + INT8 serialization check
        let mut buf_f32 = Vec::new();
        model.write_to(&mut buf_f32).unwrap();
        assert_eq!(&buf_f32[..8], PDRVN11_MAGIC);
        let rt_f32 = EquityGridDominanceModel::read_after_magic_v11(&mut &buf_f32[8..]).unwrap();
        assert!(rt_f32.is_smooth_spr && rt_f32.spr_basis_raw.len() == 5);

        for codec in [WeightCodec::Bf16, WeightCodec::Int8PerRow] {
            let mut buf_q = Vec::new();
            model.write_quantized_to(&mut buf_q, codec).unwrap();
            assert_eq!(&buf_q[..8], PDRVNQ_MAGIC);
            let rt_q = EquityGridDominanceModel::read_quantized_after_magic(&mut &buf_q[8..]).unwrap();
            assert!(rt_q.is_smooth_spr && rt_q.spr_basis_raw.len() == 5);
        }

        let eval = ValueNetLeafEvaluator::new_v5(rt_f32);
        let board = Board::from_str("Kd8c3s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,AKs,A5s,KQs,QJs,98s,76s").unwrap().without_board_conflicts(&board);
        let ip = RangeSpec::from_str("KK:0.5,QQ,JJ,TT,99,AQ,AJ,KJs,QTs,JTs,87s").unwrap().without_board_conflicts(&board);
        let oop_r: Vec<f32> = oop.combos().iter().map(|c| c.weight).collect();
        let ip_r: Vec<f32> = ip.combos().iter().map(|c| c.weight).collect();

        // 2. Exact s = 0 boundary invariance: V(Z, 0) == exact showdown equity (< 1e-6)
        let pot = 100_000u32;
        let ctx0 = LeafEvalContext {
            board: &board,
            pot,
            oop_total_commit: 0,
            ip_total_commit: 0,
            oop_stack: 0,
            ip_stack: 0,
            can_donk: true,
            rake: pokedr_core::RakeConfig::NONE,
            update_player: Player::Oop,
            oop_combos: oop.combos(),
            ip_combos: ip.combos(),
            oop_reach: &oop_r,
            ip_reach: &ip_r,
        };
        let (v0_o, v0_i, _, _, _) = eval.evaluate_leaf_with_spr_deriv(&ctx0).unwrap();
        assert!((v0_o + v0_i - 1.0).abs() < 1e-6, "s=0 zero-sum failed: {v0_o} + {v0_i}");
        let mut out_o0 = vec![0.0f32; oop.combos().len()];
        let mut out_i0 = vec![0.0f32; ip.combos().len()];
        eval.evaluate_leaf_both(&ctx0, &mut out_o0, &mut out_i0).unwrap();

        // 3. Exact analytical Dual + 1-line Implicit-Diff Box-Constrained Zero-Sum Projection vs FD
        // across short (box-clipped!), mid, and deep SPRs!
        for &spr in &[0.15f64, 0.65, 2.5, 9.0, 22.0] {
            let stack0 = (pot as f64 * spr).round() as u32;
            let ctx = LeafEvalContext {
                oop_stack: stack0,
                ip_stack: stack0,
                ..ctx0
            };
            let (vo, vi, dvo_dw, dvi_dw, clipped) = eval.evaluate_leaf_with_spr_deriv(&ctx).unwrap();
            assert!((vo + vi - 1.0).abs() < 1e-5, "zero-sum value failed at spr={spr}");
            assert!(
                (dvo_dw + dvi_dw).abs() < 1e-5,
                "zero-sum derivative failed at spr={spr}: dvo={dvo_dw} dvi={dvi_dw}"
            );

            // Compare against central FD of the exact projected value
            let dw = 2e-3f64;
            let sp = ((1.0 + spr).ln() + dw).exp() - 1.0;
            let sm = (((1.0 + spr).ln() - dw).exp() - 1.0).max(0.0);
            let ctx_p = LeafEvalContext {
                oop_stack: (pot as f64 * sp).round() as u32,
                ip_stack: (pot as f64 * sp).round() as u32,
                ..ctx0
            };
            let ctx_m = LeafEvalContext {
                oop_stack: (pot as f64 * sm).round() as u32,
                ip_stack: (pot as f64 * sm).round() as u32,
                ..ctx0
            };
            let (vp, _, _, _, _) = eval.evaluate_leaf_with_spr_deriv(&ctx_p).unwrap();
            let (vm, _, _, _, _) = eval.evaluate_leaf_with_spr_deriv(&ctx_m).unwrap();
            let sp_act = ctx_p.oop_stack as f64 / pot as f64;
            let sm_act = ctx_m.oop_stack as f64 / pot as f64;
            let fd = (vp as f64 - vm as f64) / ((1.0 + sp_act).ln() - (1.0 + sm_act).ln());
            let err = (fd - dvo_dw as f64).abs();
            println!(
                "PDRVN011 FD check spr={spr:5.2} clipped={clipped:<5} V_O={vo:.5} FD={fd:+.6} Dual={dvo_dw:+.6} |err|={err:.6}"
            );
            assert!(
                err < 2e-4,
                "PDRVN011 Dual+ImplicitProj mismatch at spr={spr} (clipped={clipped}): fd={fd} dual={dvo_dw} err={err}"
            );
        }
    }

    #[test]
    fn pdrvn11_matches_pytorch_reference() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/pdrvn11_parity_test.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN11_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v11(&mut f).unwrap();
        assert!(model.is_smooth_spr && model.spr_basis_raw.len() == 5 && model.num_rounds == 2);

        let all = crate::belief::all_1326_combos();
        let o_idx = [0usize, 10, 50, 100];
        let i_idx = [0usize, 20, 51, 200];
        let o_rw = [0.15f32, 0.25, 0.35, 0.25];
        let i_rw = [0.30f32, 0.20, 0.10, 0.40];
        let o_ww = [0.1176471f32, 0.245098, 0.3431373, 0.2941177];
        let i_ww = [0.0f32, 0.0980392, 0.1176471, 0.7843137];
        let o_eq = [0.12f32, 0.43, 0.71, 0.94];
        let i_eq = [0.88f32, 0.55, 0.31, 0.09];
        let o_std = [0.05f32, 0.18, 0.35, 0.11];
        let i_std = [0.38f32, 0.24, 0.08, 0.29];

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM + 1];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        g_in[47] = 0.0; // SPR-isolated backbone!
        g_in[48] = 0.0;
        g_in[52] = 1.0;

        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_pos = Vec::new();
        let mut ip_pos = Vec::new();
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        for (k, &idx) in o_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            oop_combos.push(ComboWeight { first: c1, second: c2, weight: o_rw[k] });
            oop_pos.push((k, idx));
            oop_norm[idx] = o_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = 0.1 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            oop_feats[k][3] = o_std[k];
            oop_feats[k][13] = 0.0;
            oop_feats[k][14] = 0.0;
        }
        for (k, &idx) in i_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            ip_combos.push(ComboWeight { first: c1, second: c2, weight: i_rw[k] });
            ip_pos.push((k, idx));
            ip_norm[idx] = i_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                ip_feats[k][j] = 0.15 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            ip_feats[k][3] = i_std[k];
            ip_feats[k][13] = 0.0;
            ip_feats[k][14] = 0.0;
        }

        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_ctx_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let mut ctx_silu = gctx.clone();
        silu_inplace(&mut ctx_silu);

        let mut g5 = V5Scratch::default();
        let m_cnt = model.spr_basis_raw.len();
        g5.t_oop.resize(4 * m_cnt, 0.0);
        g5.t_ip.resize(4 * m_cnt, 0.0);
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &i_eq, &mut g5.ip_slot, &mut g5.spec_oop,
        );
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &o_eq, &mut g5.oop_slot, &mut g5.spec_ip,
        );
        let vol_o: Vec<f32> = o_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        let vol_i: Vec<f32> = i_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        model.compute_legal_bin_pair_mass_into(
            &oop_combos, &oop_pos, &oop_norm, &o_eq, &vol_o,
            &ip_combos, &ip_pos, &ip_norm, &i_eq, &vol_i,
            &mut g5.ip_slot, &mut g5.jn, &mut g5.jn_row, &mut g5.jn_col,
        );
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, Some(&g5.spec_oop), &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, Some(&g5.spec_ip), &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);

        for r in 0..model.num_rounds {
            model.forward_split_blocker_into(
                &model.blockers[r], &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
                &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_split_blocker_into(
                &model.blockers[r], &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
                &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_dominance_block_with_legal_pair_into(
                &model.dom_blocks[r], &g5.c_oop, &g5.c_ip, &o_eq, &i_eq, Some(&vol_o), Some(&vol_i), &o_ww, &i_ww,
                Some((&g5.jn, &g5.jn_row, &g5.jn_col)),
                &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
                &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
                &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
                &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
                &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
        }

        let spr_v = (2.0f32).exp_m1();
        let mut po = [0.0f32; 4];
        let mut pi = [0.0f32; 4];
        let mut dpo = [0.0f32; 4];
        let mut dpi = [0.0f32; 4];
        model.forward_smooth_eqr_head_into(&g5.c_oop, &o_eq, &g5.t_oop, spr_v, &mut po, Some(&mut dpo), &mut cs, &mut cb1);
        model.forward_smooth_eqr_head_into(&g5.c_ip, &i_eq, &g5.t_ip, spr_v, &mut pi, Some(&mut dpi), &mut cs, &mut cb1);
        model.forward_smooth_legal_raise_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
            &o_eq, &i_eq, &vol_o, &vol_i, spr_v,
            &mut po, &mut pi, Some(&mut dpo), Some(&mut dpi),
        );
        // Also verify fast value-only path matches dual path bit-for-bit!
        let mut po_fast = [0.0f32; 4];
        let mut pi_fast = [0.0f32; 4];
        model.forward_smooth_eqr_head_into(&g5.c_oop, &o_eq, &g5.t_oop, spr_v, &mut po_fast, None, &mut cs, &mut cb1);
        model.forward_smooth_eqr_head_into(&g5.c_ip, &i_eq, &g5.t_ip, spr_v, &mut pi_fast, None, &mut cs, &mut cb1);
        model.forward_smooth_legal_raise_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
            &o_eq, &i_eq, &vol_o, &vol_i, spr_v,
            &mut po_fast, &mut pi_fast, None, None,
        );

        let ref_o = [0.5379047f32, 1.4402517, 1.2027217, 1.1668065];
        let ref_i = [1.0258802f32, 0.2806585, 0.7041814, 1.3893042];
        let ref_do = [-0.0444854f32, 0.1623148, 0.1831574, -0.005218];
        let ref_di = [-0.4122987f32, -0.6440393, -0.4192955, 0.0980634];
        let mut max_v_err = 0.0f32;
        let mut max_d_err = 0.0f32;
        for k in 0..4 {
            assert!((po[k] - po_fast[k]).abs() < 1e-6, "fast vs dual OOP[{k}] mismatch");
            assert!((pi[k] - pi_fast[k]).abs() < 1e-6, "fast vs dual IP[{k}] mismatch");
            max_v_err = max_v_err.max((po[k] - ref_o[k]).abs()).max((pi[k] - ref_i[k]).abs());
            max_d_err = max_d_err.max((dpo[k] - ref_do[k]).abs()).max((dpi[k] - ref_di[k]).abs());
            // Note: AVX-512 BF16 `vdpbf16ps` GEMM differs from PyTorch FP32 by ~1e-3 (same as pdrvn10 < 1.5e-2).
            assert!((po[k] - ref_o[k]).abs() < 5e-3, "PDRVN011 OOP pred[{k}]: rust={} pt={}", po[k], ref_o[k]);
            assert!((pi[k] - ref_i[k]).abs() < 5e-3, "PDRVN011 IP pred[{k}]: rust={} pt={}", pi[k], ref_i[k]);
            assert!((dpo[k] - ref_do[k]).abs() < 5e-3, "PDRVN011 OOP d/dw[{k}]: rust={} pt={}", dpo[k], ref_do[k]);
            assert!((dpi[k] - ref_di[k]).abs() < 5e-3, "PDRVN011 IP d/dw[{k}]: rust={} pt={}", dpi[k], ref_di[k]);
        }
        // Exact SPR = 0 boundary invariance check
        let mut po0 = [0.0f32; 4];
        let mut pi0 = [0.0f32; 4];
        model.forward_smooth_eqr_head_into(&g5.c_oop, &o_eq, &g5.t_oop, 0.0, &mut po0, None, &mut cs, &mut cb1);
        model.forward_smooth_eqr_head_into(&g5.c_ip, &i_eq, &g5.t_ip, 0.0, &mut pi0, None, &mut cs, &mut cb1);
        model.forward_smooth_legal_raise_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
            &o_eq, &i_eq, &vol_o, &vol_i, 0.0,
            &mut po0, &mut pi0, None, None,
        );
        for k in 0..4 {
            assert!((po0[k] - o_eq[k]).abs() < 1e-6);
            assert!((pi0[k] - i_eq[k]).abs() < 1e-6);
        }
        println!(
            "PDRVN011 PyTorch <-> Rust Parity PASS (max_v_err={max_v_err:.6}, max_d_err={max_d_err:.6}, fast==dual < 1e-6, s=0 < 1e-6)!"
        );
    }

    #[test]
    fn pdrvn12_matches_pytorch_reference_and_quant_roundtrip() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/pdrvn12_parity_test.pdrvn");
        if !path.exists() {
            return;
        }
        let mut f = BufReader::new(File::open(&path).unwrap());
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, PDRVN12_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v12(&mut f).unwrap();
        assert!(
            model.is_smooth_spr
                && model.spr_basis_raw.len() == 8
                && model.combo_nl.is_some()
                && model.diff_game.as_ref().and_then(|g| g.spr_strat_mod.as_ref()).is_some()
        );

        // Verify F32 + BF16 + INT8 round-trip serialization
        let mut buf_f32 = Vec::new();
        model.write_to(&mut buf_f32).unwrap();
        assert_eq!(&buf_f32[..8], PDRVN12_MAGIC);
        let model = EquityGridDominanceModel::read_after_magic_v12(&mut &buf_f32[8..]).unwrap();
        for codec in [WeightCodec::Bf16, WeightCodec::Int8PerRow] {
            let mut buf_q = Vec::new();
            model.write_quantized_to(&mut buf_q, codec).unwrap();
            assert_eq!(&buf_q[..8], PDRVNQ_MAGIC);
            let rt_q = EquityGridDominanceModel::read_quantized_after_magic(&mut &buf_q[8..]).unwrap();
            assert!(rt_q.combo_nl.is_some() && rt_q.spr_basis_raw.len() == 8);
        }

        let all = crate::belief::all_1326_combos();
        let o_idx = [0usize, 10, 50, 100];
        let i_idx = [0usize, 20, 51, 200];
        let o_rw = [0.15f32, 0.25, 0.35, 0.25];
        let i_rw = [0.30f32, 0.20, 0.10, 0.40];
        let o_ww = [0.1176471f32, 0.245098, 0.3431373, 0.2941177];
        let i_ww = [0.0f32, 0.0980392, 0.1176471, 0.7843137];
        let o_eq = [0.12f32, 0.43, 0.71, 0.94];
        let i_eq = [0.88f32, 0.55, 0.31, 0.09];
        let o_std = [0.05f32, 0.18, 0.35, 0.11];
        let i_std = [0.38f32, 0.24, 0.08, 0.29];

        let mut g_in = [0.0f32; EQV2_GLOBAL_DIM + 1];
        for i in 0..EQV2_GLOBAL_DIM {
            g_in[i] = -0.5 + (i as f32) / ((EQV2_GLOBAL_DIM - 1) as f32);
        }
        g_in[47] = 0.0;
        g_in[48] = 0.0;
        g_in[52] = 1.0;

        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_pos = Vec::new();
        let mut ip_pos = Vec::new();
        let mut oop_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut ip_feats = [[0.0f32; EQV2_COMBO_DIM]; 4];
        let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
        for (k, &idx) in o_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            oop_combos.push(ComboWeight { first: c1, second: c2, weight: o_rw[k] });
            oop_pos.push((k, idx));
            oop_norm[idx] = o_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                oop_feats[k][j] = 0.1 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            oop_feats[k][3] = o_std[k];
            oop_feats[k][13] = 0.0;
            oop_feats[k][14] = 0.0;
        }
        for (k, &idx) in i_idx.iter().enumerate() {
            let (c1, c2) = all[idx];
            ip_combos.push(ComboWeight { first: c1, second: c2, weight: i_rw[k] });
            ip_pos.push((k, idx));
            ip_norm[idx] = i_rw[k];
            for j in 0..EQV2_COMBO_DIM {
                ip_feats[k][j] = 0.15 * (k as f32 + 1.0) + 0.75 * (j as f32) / ((EQV2_COMBO_DIM - 1) as f32);
            }
            ip_feats[k][3] = i_std[k];
            ip_feats[k][13] = 0.0;
            ip_feats[k][14] = 0.0;
        }

        let (mut gs, mut gb1, mut gb2, mut gctx, mut gemb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        model.forward_global_ctx_into(&g_in, &mut gs, &mut gb1, &mut gb2, &mut gctx, &mut gemb);
        let mut ctx_silu = gctx.clone();
        silu_inplace(&mut ctx_silu);

        let mut g5 = V5Scratch::default();
        let m_cnt = model.spr_basis_raw.len();
        g5.t_oop.resize(4 * m_cnt, 0.0);
        g5.t_ip.resize(4 * m_cnt, 0.0);
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &i_eq, &mut g5.ip_slot, &mut g5.spec_oop,
        );
        EquityGridDominanceModel::compute_blocker_spectrum_into(
            &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &o_eq, &mut g5.oop_slot, &mut g5.spec_ip,
        );
        let vol_o: Vec<f32> = o_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        let vol_i: Vec<f32> = i_std.iter().map(|&s| ((s - 0.10) / 0.22).clamp(0.0, 1.0)).collect();
        model.compute_legal_bin_pair_mass_into(
            &oop_combos, &oop_pos, &oop_norm, &o_eq, &vol_o,
            &ip_combos, &ip_pos, &ip_norm, &i_eq, &vol_i,
            &mut g5.ip_slot, &mut g5.jn, &mut g5.jn_row, &mut g5.jn_col,
        );
        let (mut cs, mut cb1, mut cb2) = (Vec::new(), Vec::new(), Vec::new());
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &oop_feats, Some(&g5.spec_oop), &mut g5.c_oop, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);
        model.forward_round1_adaln_into(&gemb, &ctx_silu, &ip_feats, Some(&g5.spec_ip), &mut g5.c_ip, &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2);

        for r in 0..model.num_rounds {
            model.forward_split_blocker_into(
                &model.blockers[r], &oop_combos, &oop_pos, &ip_combos, &ip_pos, &ip_norm, &g5.c_ip,
                &mut g5.ip_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_oop,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_split_blocker_into(
                &model.blockers[r], &ip_combos, &ip_pos, &oop_combos, &oop_pos, &oop_norm, &g5.c_oop,
                &mut g5.oop_slot, &mut g5.card_emb, &mut g5.card_mass, &mut g5.blk_ip,
                &mut g5.state2, &mut g5.buf2_1, &mut cb2,
            );
            model.forward_dominance_block_with_legal_pair_into(
                &model.dom_blocks[r], &g5.c_oop, &g5.c_ip, &o_eq, &i_eq, Some(&vol_o), Some(&vol_i), &o_ww, &i_ww,
                Some((&g5.jn, &g5.jn_row, &g5.jn_col)),
                &mut g5.dom_oop, &mut g5.dom_ip, &mut g5.bin_mass, &mut g5.bin_mass_o, &mut g5.bin_mass_i,
                &mut g5.bin_emb, &mut g5.t_oop, &mut g5.t_ip,
                &mut g5.tokens, &mut g5.tok_cn, &mut g5.tok_cv, &mut g5.tok_q, &mut g5.tok_k,
                &mut g5.tok_v, &mut g5.tok_o, &mut cs, &mut cb1, &mut cb2,
                &mut g5.state2, &mut g5.buf2_1, &mut g5.ffn_buf,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_oop, &g5.blk_oop, &g5.dom_oop, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
            model.forward_adaln_dec_inplace(
                &model.dec_blocks[r], &ctx_silu, &mut g5.c_ip, &g5.blk_ip, &g5.dom_ip, 4,
                &mut g5.ada_mod, &mut cs, &mut cb1, &mut cb2,
            );
        }

        let spr_v = (2.0f32).exp_m1();
        let mut po = [0.0f32; 4];
        let mut pi = [0.0f32; 4];
        let mut dpo = [0.0f32; 4];
        let mut dpi = [0.0f32; 4];
        model.forward_smooth_eqr_head_into(&g5.c_oop, &o_eq, &g5.t_oop, spr_v, &mut po, Some(&mut dpo), &mut cs, &mut cb1);
        model.forward_smooth_eqr_head_into(&g5.c_ip, &i_eq, &g5.t_ip, spr_v, &mut pi, Some(&mut dpi), &mut cs, &mut cb1);
        model.forward_smooth_legal_raise_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
            &o_eq, &i_eq, &vol_o, &vol_i, spr_v,
            &mut po, &mut pi, Some(&mut dpo), Some(&mut dpi),
        );
        let mut po_fast = [0.0f32; 4];
        let mut pi_fast = [0.0f32; 4];
        model.forward_smooth_eqr_head_into(&g5.c_oop, &o_eq, &g5.t_oop, spr_v, &mut po_fast, None, &mut cs, &mut cb1);
        model.forward_smooth_eqr_head_into(&g5.c_ip, &i_eq, &g5.t_ip, spr_v, &mut pi_fast, None, &mut cs, &mut cb1);
        model.forward_smooth_legal_raise_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
            &o_eq, &i_eq, &vol_o, &vol_i, spr_v,
            &mut po_fast, &mut pi_fast, None, None,
        );

        let ref_o = [6.5336142f32, 5.5726099, 6.6564236, 4.6672421];
        let ref_i = [3.4858475f32, 3.3397272, 2.8133199, 3.2958353];
        let ref_do = [1.0878184f32, 1.3756677, 1.8005729, 1.7041065];
        let ref_di = [1.123297f32, 1.3515176, 0.9668602, 0.4602086];
        let mut max_v_err = 0.0f32;
        let mut max_d_err = 0.0f32;
        for k in 0..4 {
            assert!((po[k] - po_fast[k]).abs() < 1e-5, "fast vs dual OOP[{k}] mismatch");
            assert!((pi[k] - pi_fast[k]).abs() < 1e-5, "fast vs dual IP[{k}] mismatch");
            max_v_err = max_v_err.max((po[k] - ref_o[k]).abs()).max((pi[k] - ref_i[k]).abs());
            max_d_err = max_d_err.max((dpo[k] - ref_do[k]).abs()).max((dpi[k] - ref_di[k]).abs());
            assert!((po[k] - ref_o[k]).abs() < 1.5e-2, "PDRVN012 OOP pred[{k}]: rust={} pt={}", po[k], ref_o[k]);
            assert!((pi[k] - ref_i[k]).abs() < 1.5e-2, "PDRVN012 IP pred[{k}]: rust={} pt={}", pi[k], ref_i[k]);
            assert!((dpo[k] - ref_do[k]).abs() < 1.5e-2, "PDRVN012 OOP d/dw[{k}]: rust={} pt={}", dpo[k], ref_do[k]);
            assert!((dpi[k] - ref_di[k]).abs() < 1.5e-2, "PDRVN012 IP d/dw[{k}]: rust={} pt={}", dpi[k], ref_di[k]);
        }
        // Exact SPR = 0 boundary invariance check
        let mut po0 = [0.0f32; 4];
        let mut pi0 = [0.0f32; 4];
        model.forward_smooth_eqr_head_into(&g5.c_oop, &o_eq, &g5.t_oop, 0.0, &mut po0, None, &mut cs, &mut cb1);
        model.forward_smooth_eqr_head_into(&g5.c_ip, &i_eq, &g5.t_ip, 0.0, &mut pi0, None, &mut cs, &mut cb1);
        model.forward_smooth_legal_raise_game_into(
            model.diff_game.as_ref().unwrap(),
            &g5.tokens, &g5.jn, &g5.jn_row, &g5.jn_col,
            &o_eq, &i_eq, &vol_o, &vol_i, 0.0,
            &mut po0, &mut pi0, None, None,
        );
        for k in 0..4 {
            assert!((po0[k] - o_eq[k]).abs() < 1e-6);
            assert!((pi0[k] - i_eq[k]).abs() < 1e-6);
        }
        println!(
            "PDRVN012 PyTorch <-> Rust Parity PASS (max_v_err={max_v_err:.6}, max_d_err={max_d_err:.6}, fast==dual < 1e-5, s=0 < 1e-6)!"
        );
    }

    #[test]
    fn pdrvn13_full_spr_s0_quant_roundtrip_and_fd_deriv() {
        use pokedr_core::{Board, RangeSpec};
        use std::str::FromStr;

        let mut model = make_synthetic_pdrvn11_model();
        model.full_spr_backbone = true;
        if let Some(gh) = model.diff_game.as_mut() {
            gh.smooth_min_p4 = true;
            gh.spr_strat_mod = Some(SprStratModWeights {
                num_modes: 2,
                mix_weight: vec![0.2; 2 * model.spr_basis_raw.len()],
                oop_delta: LinearWeights::new(model.combo_h, 26, vec![0.05; 26 * model.combo_h], vec![0.0; 26]),
                ip_delta: LinearWeights::new(model.combo_h, 26, vec![-0.05; 26 * model.combo_h], vec![0.0; 26]),
            });
        }
        model.combo_nl = Some(SmoothComboNlWeights {
            hidden: 8,
            c_proj: LinearWeights::new(model.combo_h, 8, vec![0.1; 8 * model.combo_h], vec![0.0; 8]),
            s_weight: vec![0.1; 8 * model.spr_basis_raw.len()],
            out_weight: vec![0.05; 8],
        });
        assert_eq!(model.inner_magic(), PDRVN13_MAGIC);

        let mut buf = Vec::new();
        model.write_to(&mut buf).unwrap();
        assert_eq!(&buf[..8], PDRVN13_MAGIC);
        let rt_f32 = EquityGridDominanceModel::read_after_magic_v13(&mut &buf[8..]).unwrap();
        assert!(rt_f32.full_spr_backbone && rt_f32.diff_game.as_ref().unwrap().smooth_min_p4);

        for codec in [WeightCodec::Bf16, WeightCodec::Int8PerRow] {
            let mut bq = Vec::new();
            model.write_quantized_to(&mut bq, codec).unwrap();
            let rt_q = EquityGridDominanceModel::read_quantized_after_magic(&mut &bq[8..]).unwrap();
            assert!(rt_q.full_spr_backbone && rt_q.diff_game.as_ref().unwrap().smooth_min_p4);
        }

        let eval = ValueNetLeafEvaluator::new_v5(rt_f32);
        let board = Board::from_str("Kd8c3s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,AKs,A5s,KQs,QJs,98s,76s").unwrap().without_board_conflicts(&board);
        let ip = RangeSpec::from_str("KK:0.5,QQ,JJ,TT,99,AQ,AJ,KJs,QTs,JTs,87s").unwrap().without_board_conflicts(&board);
        let oop_r: Vec<f32> = oop.combos().iter().map(|c| c.weight).collect();
        let ip_r: Vec<f32> = ip.combos().iter().map(|c| c.weight).collect();

        // Exact s = 0 boundary invariance: V(Z, 0) == exact showdown equity (< 1e-6)
        let pot = 100_000u32;
        let ctx0 = LeafEvalContext {
            board: &board,
            pot,
            oop_total_commit: 0,
            ip_total_commit: 0,
            oop_stack: 0,
            ip_stack: 0,
            can_donk: true,
            rake: pokedr_core::RakeConfig::NONE,
            update_player: Player::Oop,
            oop_combos: oop.combos(),
            ip_combos: ip.combos(),
            oop_reach: &oop_r,
            ip_reach: &ip_r,
        };
        let (v0_o, v0_i, _, _, _) = eval.evaluate_leaf_with_spr_deriv(&ctx0).unwrap();
        assert!((v0_o + v0_i - 1.0).abs() < 1e-6);
        let mut out_o0 = vec![0.0f32; oop.combos().len()];
        let mut out_i0 = vec![0.0f32; ip.combos().len()];
        eval.evaluate_leaf_both(&ctx0, &mut out_o0, &mut out_i0).unwrap();

        // Verify `evaluate_leaf_both` matches `evaluate_leaf_with_spr_deriv` AND zero-sum deriv across SPRs!
        for &spr in &[0.35f64, 0.78, 2.5, 9.0] {
            let stack0 = (pot as f64 * spr).round() as u32;
            let ctx = LeafEvalContext { oop_stack: stack0, ip_stack: stack0, ..ctx0 };
            let (vo, vi, dvo_dw, dvi_dw, _) = eval.evaluate_leaf_with_spr_deriv(&ctx).unwrap();
            assert!((vo + vi - 1.0).abs() < 1e-5, "PDRVN013 zero-sum value failed at spr={spr}");
            assert!((dvo_dw + dvi_dw).abs() < 1e-5, "PDRVN013 zero-sum deriv failed at spr={spr}");
            let mut out_o = vec![0.0f32; oop.combos().len()];
            let mut out_i = vec![0.0f32; ip.combos().len()];
            eval.evaluate_leaf_both(&ctx, &mut out_o, &mut out_i).unwrap();
            let z_fast: f64 = out_o.iter().zip(&oop_r).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>()
                + out_i.iter().zip(&ip_r).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>();
            let vo_fast = out_o.iter().zip(&oop_r).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>() / z_fast;
            assert!((vo_fast - vo as f64).abs() < 1e-5, "PDRVN013 evaluate_leaf_both vs with_spr_deriv mismatch at spr={spr}: fast={vo_fast} deriv={vo}");
        }
    }

    #[test]
    fn pdrvn14_draw_geom_s0_quant_roundtrip_iso_and_s4_invariance() {
        use pokedr_core::{Board, RangeSpec};
        use std::str::FromStr;

        let mut model = make_synthetic_pdrvn11_model();
        model.global_in = EQV2_GLOBAL_DIM_V14;
        model.combo_in = EQV2_COMBO_DIM_V14;
        model.full_spr_backbone = true;
        model.has_draw_geom = true;
        let gh = model.global_h;
        let ch = model.combo_h;
        model.g_in_proj = LinearWeights::new(
            EQV2_GLOBAL_DIM_V14,
            gh,
            (0..gh * EQV2_GLOBAL_DIM_V14)
                .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.02)
                .collect(),
            vec![0.01; gh],
        );
        model.c1_f_proj = LinearWeights::new(
            EQV2_COMBO_DIM_V14,
            ch,
            (0..ch * EQV2_COMBO_DIM_V14)
                .map(|i| (((i * 53 + 7) % 31) as f32 - 15.0) * 0.025)
                .collect(),
            vec![-0.01; ch],
        );
        if let Some(gh_head) = model.diff_game.as_mut() {
            gh_head.smooth_min_p4 = true;
            gh_head.spr_strat_mod = Some(SprStratModWeights {
                num_modes: 2,
                mix_weight: vec![0.2; 2 * model.spr_basis_raw.len()],
                oop_delta: LinearWeights::new(ch, 26, vec![0.05; 26 * ch], vec![0.0; 26]),
                ip_delta: LinearWeights::new(ch, 26, vec![-0.05; 26 * ch], vec![0.0; 26]),
            });
        }
        model.combo_nl = Some(SmoothComboNlWeights {
            hidden: 8,
            c_proj: LinearWeights::new(ch, 8, vec![0.1; 8 * ch], vec![0.0; 8]),
            s_weight: vec![0.1; 8 * model.spr_basis_raw.len()],
            out_weight: vec![0.05; 8],
        });
        assert_eq!(model.inner_magic(), PDRVN14_MAGIC);

        let mut buf = Vec::new();
        model.write_to(&mut buf).unwrap();
        assert_eq!(&buf[..8], PDRVN14_MAGIC);
        let rt_f32 = EquityGridDominanceModel::read_after_magic_v14(&mut &buf[8..]).unwrap();
        assert!(rt_f32.has_draw_geom && rt_f32.full_spr_backbone);
        assert_eq!(rt_f32.global_in, EQV2_GLOBAL_DIM_V14);
        assert_eq!(rt_f32.combo_in, EQV2_COMBO_DIM_V14);

        for codec in [WeightCodec::Bf16, WeightCodec::Int8PerRow] {
            let mut bq = Vec::new();
            model.write_quantized_to(&mut bq, codec).unwrap();
            let rt_q = EquityGridDominanceModel::read_quantized_after_magic(&mut &bq[8..]).unwrap();
            assert!(rt_q.has_draw_geom && rt_q.full_spr_backbone);
        }

        let eval = ValueNetLeafEvaluator::new_v5(rt_f32);
        let board = Board::from_str("9sQhTh").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AQs,AJs,KTs,QTs,87s,65s").unwrap().without_board_conflicts(&board);
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99,AKs,AQs,KQs,JTs,98s,76s").unwrap().without_board_conflicts(&board);
        let oop_r: Vec<f32> = oop.combos().iter().map(|c| c.weight).collect();
        let ip_r: Vec<f32> = ip.combos().iter().map(|c| c.weight).collect();

        // 1. Exact s = 0 boundary & fast-iso == exact-noniso == with_spr_deriv parity!
        let pot = 4500u32;
        let ctx0 = LeafEvalContext {
            board: &board,
            pot,
            oop_total_commit: 0,
            ip_total_commit: 0,
            oop_stack: 0,
            ip_stack: 0,
            can_donk: true,
            rake: pokedr_core::RakeConfig::NONE,
            update_player: Player::Oop,
            oop_combos: oop.combos(),
            ip_combos: ip.combos(),
            oop_reach: &oop_r,
            ip_reach: &ip_r,
        };
        let (v0_o, v0_i, _, _, _) = eval.evaluate_leaf_with_spr_deriv(&ctx0).unwrap();
        assert!((v0_o + v0_i - 1.0).abs() < 1e-6);

        let ctx_3bp = LeafEvalContext { oop_stack: 17750, ip_stack: 17750, ..ctx0 };
        let mut iso_o = vec![0.0f32; oop.combos().len()];
        let mut iso_i = vec![0.0f32; ip.combos().len()];
        let mut ref_o = vec![0.0f32; oop.combos().len()];
        let mut ref_i = vec![0.0f32; ip.combos().len()];
        eval.evaluate_leaf_inner_ex(&ctx_3bp, Some(&mut iso_o), Some(&mut iso_i), true).unwrap();
        eval.evaluate_leaf_inner_ex(&ctx_3bp, Some(&mut ref_o), Some(&mut ref_i), false).unwrap();
        let scale_o = 1.0 / (ip_r.iter().sum::<f32>() * pot as f32).max(1.0);
        let scale_i = 1.0 / (oop_r.iter().sum::<f32>() * pot as f32).max(1.0);
        let mut max_iso_diff = 0.0f32;
        for (&a, &b) in iso_o.iter().zip(&ref_o) {
            max_iso_diff = max_iso_diff.max((a - b).abs() * scale_o);
        }
        for (&a, &b) in iso_i.iter().zip(&ref_i) {
            max_iso_diff = max_iso_diff.max((a - b).abs() * scale_i);
        }
        assert!(max_iso_diff < 1e-5, "PDRVN014 iso vs non-iso mismatch (pot): {max_iso_diff:.2e}");

        let (vo, vi, dvo_dw, dvi_dw, _) = eval.evaluate_leaf_with_spr_deriv(&ctx_3bp).unwrap();
        assert!((vo + vi - 1.0).abs() < 1e-5);
        assert!((dvo_dw + dvi_dw).abs() < 1e-5);
        let z_fast: f64 = iso_o.iter().zip(&oop_r).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>()
            + iso_i.iter().zip(&ip_r).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>();
        let vo_fast = iso_o.iter().zip(&oop_r).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>() / z_fast;
        assert!((vo_fast - vo as f64).abs() < 1e-5, "PDRVN014 fast vs deriv EV mismatch: {vo_fast} vs {vo}");

        // 2. Exact S_4 suit-permutation equivariance across all 24 suit permutations!
        for perm in all_suit_permutations() {
            let p_board = Board::new(board.cards().iter().map(|&c| perm.apply_card(c)).collect()).unwrap();
            let p_oop: Vec<ComboWeight> = oop.combos().iter().map(|cw| {
                let mut a = perm.apply_card(cw.first);
                let mut b = perm.apply_card(cw.second);
                if a.index() > b.index() { std::mem::swap(&mut a, &mut b); }
                ComboWeight { first: a, second: b, weight: cw.weight }
            }).collect();
            let p_ip: Vec<ComboWeight> = ip.combos().iter().map(|cw| {
                let mut a = perm.apply_card(cw.first);
                let mut b = perm.apply_card(cw.second);
                if a.index() > b.index() { std::mem::swap(&mut a, &mut b); }
                ComboWeight { first: a, second: b, weight: cw.weight }
            }).collect();
            let p_ctx = LeafEvalContext {
                board: &p_board,
                oop_combos: &p_oop,
                ip_combos: &p_ip,
                ..ctx_3bp
            };
            let mut po = vec![0.0f32; p_oop.len()];
            let mut pi = vec![0.0f32; p_ip.len()];
            eval.evaluate_leaf_both(&p_ctx, &mut po, &mut pi).unwrap();
            let mut max_s4 = 0.0f32;
            for (&a, &b) in iso_o.iter().zip(&po) {
                max_s4 = max_s4.max((a - b).abs() * scale_o);
            }
            for (&a, &b) in iso_i.iter().zip(&pi) {
                max_s4 = max_s4.max((a - b).abs() * scale_i);
            }
            assert!(max_s4 < 1e-5, "PDRVN014 S_4 suit equivariance violated (pot): max_diff={max_s4:.2e}");
        }
    }

    #[test]
    fn pdrvn14_end_to_end_matches_pytorch_reference() {
        let model_path = Path::new("/tmp/pdrvn14_e2e_parity.pdrvn");
        let case_path = Path::new("/tmp/pdrvn14_e2e_parity.bin");
        if !model_path.exists() || !case_path.exists() {
            return;
        }
        let eval = ValueNetLeafEvaluator::load_file(model_path).unwrap();
        let ValueNetBackend::EquityGridDominanceV5(ref model) = eval.backend else {
            panic!("expected V5/V14 backend");
        };
        assert!(model.has_draw_geom && model.full_spr_backbone);

        let mut f = BufReader::new(File::open(case_path).unwrap());
        let n_cases = read_u32(&mut f).unwrap() as usize;
        let deck = pokedr_core::Card::deck();
        let all = crate::belief::all_1326_combos();
        for ci in 0..n_cases {
            let mut hdr = [0u8; 8];
            f.read_exact(&mut hdr).unwrap();
            let blen = hdr[0] as usize;
            let cards: Vec<pokedr_core::Card> = (0..blen).map(|k| deck[hdr[1 + k] as usize]).collect();
            let board = Board::new(cards).unwrap();
            let can_donk = hdr[6] != 0;
            let pot = read_u32(&mut f).unwrap();
            let eff_stack = read_u32(&mut f).unwrap();
            let oop_norm_v = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();
            let ip_norm_v = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();
            let pt_g = read_f32_vec(&mut f, EQV2_GLOBAL_DIM_V14).unwrap();
            let pt_fo = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS * EQV2_COMBO_DIM_V14).unwrap();
            let pt_fi = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS * EQV2_COMBO_DIM_V14).unwrap();
            let pt_po = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();
            let pt_pi = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();

            let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            oop_norm.copy_from_slice(&oop_norm_v);
            ip_norm.copy_from_slice(&ip_norm_v);

            let mut oop_combos = Vec::new();
            let mut ip_combos = Vec::new();
            let mut oop_r = Vec::new();
            let mut ip_r = Vec::new();
            let mut oop_idx_list = Vec::new();
            let mut ip_idx_list = Vec::new();
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                if oop_norm[idx] > 0.0 {
                    oop_combos.push(ComboWeight { first: c1, second: c2, weight: oop_norm[idx] });
                    oop_r.push(oop_norm[idx]);
                    oop_idx_list.push(idx);
                }
                if ip_norm[idx] > 0.0 {
                    ip_combos.push(ComboWeight { first: c1, second: c2, weight: ip_norm[idx] });
                    ip_r.push(ip_norm[idx]);
                    ip_idx_list.push(idx);
                }
            }

            let eq_feat = compute_exact_equity_features_for_combos(
                &board,
                &oop_norm,
                &ip_norm,
                Some((&oop_combos, &ip_combos)),
            )
            .unwrap();
            let dt = cached_flop_draw_table(&board);
            let oop_stats = OpponentRemovalStats::from_range_with_draw(
                &oop_combos,
                &oop_norm,
                &eq_feat.eq_oop,
                &dt.omega_fd,
            );
            let ip_stats = OpponentRemovalStats::from_range_with_draw(
                &ip_combos,
                &ip_norm,
                &eq_feat.eq_ip,
                &dt.omega_fd,
            );
            let (g_base, _pm) = encode_eqv2_global(
                board.cards().len(),
                pot,
                eff_stack,
                &oop_combos,
                &ip_combos,
                &oop_norm,
                &ip_norm,
                &eq_feat,
                &oop_stats,
                &ip_stats,
            );
            let mut g_rs = [0.0f32; EQV2_GLOBAL_DIM_V14];
            g_rs[..EQV2_GLOBAL_DIM].copy_from_slice(&g_base);
            g_rs[52] = if can_donk { 1.0 } else { 0.0 };
            g_rs[53] = dt.is_twotone;
            g_rs[54] = dt.is_monotone;
            g_rs[55] = dt.is_paired;
            g_rs[56] = (oop_stats.tot_fd - ip_stats.tot_fd).clamp(-1.0, 1.0);

            let mut max_g_err = 0.0f32;
            let mut max_g_dim = 0usize;
            for d in 0..EQV2_GLOBAL_DIM_V14 {
                let err = (g_rs[d] - pt_g[d]).abs();
                if err > max_g_err {
                    max_g_err = err;
                    max_g_dim = d;
                }
            }
            assert!(
                max_g_err < 1e-4,
                "case {ci}: g_in mismatch at dim {max_g_dim}: rs={} pt={} err={max_g_err:.2e}",
                g_rs[max_g_dim],
                pt_g[max_g_dim]
            );

            let spr_feat = g_base[47];
            let mut max_f_err = 0.0f32;
            let mut max_f_info = (0usize, 0usize, 0.0f32, 0.0f32);
            for (k, &idx) in oop_idx_list.iter().enumerate() {
                let cw = oop_combos[k];
                let fo = encode_eqv2_combo_v14(
                    cw.first, cw.second, idx, false, spr_feat,
                    &oop_norm, &ip_norm, &eq_feat.eq_oop, &eq_feat.eq_ip,
                    &eq_feat.eq6_oop, &eq_feat.std_oop, &eq_feat.nut_oop, &ip_stats, &dt,
                );
                for d in 0..EQV2_COMBO_DIM_V14 {
                    let eo = (fo[d] - pt_fo[idx * EQV2_COMBO_DIM_V14 + d]).abs();
                    if eo > max_f_err {
                        max_f_err = eo;
                        max_f_info = (idx, d, fo[d], pt_fo[idx * EQV2_COMBO_DIM_V14 + d]);
                    }
                }
            }
            for (k, &idx) in ip_idx_list.iter().enumerate() {
                let cw = ip_combos[k];
                let fi = encode_eqv2_combo_v14(
                    cw.first, cw.second, idx, true, spr_feat,
                    &ip_norm, &oop_norm, &eq_feat.eq_ip, &eq_feat.eq_oop,
                    &eq_feat.eq6_ip, &eq_feat.std_ip, &eq_feat.nut_ip, &oop_stats, &dt,
                );
                for d in 0..EQV2_COMBO_DIM_V14 {
                    let ei = (fi[d] - pt_fi[idx * EQV2_COMBO_DIM_V14 + d]).abs();
                    if ei > max_f_err {
                        max_f_err = ei;
                        max_f_info = (idx, d + 100, fi[d], pt_fi[idx * EQV2_COMBO_DIM_V14 + d]);
                    }
                }
            }
            // Also verify all 7 draw-table dims [17..24] across EVERY non-board combo (even r==0)!
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                let fo = encode_eqv2_combo_v14(
                    c1, c2, idx, false, spr_feat,
                    &oop_norm, &ip_norm, &eq_feat.eq_oop, &eq_feat.eq_ip,
                    &eq_feat.eq6_oop, &eq_feat.std_oop, &eq_feat.nut_oop, &ip_stats, &dt,
                );
                for d in 17..EQV2_COMBO_DIM_V14 {
                    let eo = (fo[d] - pt_fo[idx * EQV2_COMBO_DIM_V14 + d]).abs();
                    if eo > max_f_err {
                        max_f_err = eo;
                        max_f_info = (idx, d + 200, fo[d], pt_fo[idx * EQV2_COMBO_DIM_V14 + d]);
                    }
                }
            }
            assert!(
                max_f_err < 1e-4,
                "case {ci}: f_combo mismatch at combo={} dim={} rs={} pt={} err={max_f_err:.2e}",
                max_f_info.0, max_f_info.1, max_f_info.2, max_f_info.3
            );

            // End-to-end model forward parity (pot units)!
            let ctx = LeafEvalContext {
                board: &board,
                pot,
                oop_total_commit: 0,
                ip_total_commit: 0,
                oop_stack: eff_stack,
                ip_stack: eff_stack,
                can_donk,
                rake: pokedr_core::RakeConfig::NONE,
                update_player: Player::Oop,
                oop_combos: &oop_combos,
                ip_combos: &ip_combos,
                oop_reach: &oop_r,
                ip_reach: &ip_r,
            };
            let mut out_o = vec![0.0f32; oop_combos.len()];
            let mut out_i = vec![0.0f32; ip_combos.len()];
            eval.evaluate_leaf_both(&ctx, &mut out_o, &mut out_i).unwrap();

            // Convert Rust unnormalized CFVs (`pot * m_opp * pred_cond`) -> `pred_cond`
            let mut max_v_err = 0.0f32;
            for (k, &idx) in oop_idx_list.iter().enumerate() {
                let cw = oop_combos[k];
                let m_ip = (1.0 - ip_stats.card_sum[cw.first.index()] - ip_stats.card_sum[cw.second.index()] + ip_norm[idx]).max(0.0);
                if m_ip > 1e-4 {
                    let rs_v = out_o[k] / (pot as f32 * m_ip);
                    max_v_err = max_v_err.max((rs_v - pt_po[idx]).abs());
                }
            }
            for (k, &idx) in ip_idx_list.iter().enumerate() {
                let cw = ip_combos[k];
                let m_oop = (1.0 - oop_stats.card_sum[cw.first.index()] - oop_stats.card_sum[cw.second.index()] + oop_norm[idx]).max(0.0);
                if m_oop > 1e-4 {
                    let rs_v = out_i[k] / (pot as f32 * m_oop);
                    max_v_err = max_v_err.max((rs_v - pt_pi[idx]).abs());
                }
            }
            println!(
                "PDRVN014 E2E parity case {ci} ({board:?}): max_g_err={max_g_err:.2e} max_f_err={max_f_err:.2e} max_v_err={max_v_err:.2e}"
            );
            assert!(
                max_v_err < 5e-3,
                "case {ci}: PDRVN014 end-to-end pred mismatch: max_v_err={max_v_err:.2e}"
            );
        }
    }

    #[test]
    fn pdrvn15_zero_curvature_identity_roundtrip_and_icm_solver_gate() {
        use pokedr_core::{
            ActionAbstraction, Board, DepthLimit, IcmConfig, NodeLocalCfrSolver, PublicState,
            RangeSpec, Street, TreeBuilder, TreeTemplate,
        };
        use std::str::FromStr;

        // 1. Construct synthetic V14 backbone + zero-init V15 adapter and verify 0.000000 identity vs V14!
        let mut base = make_synthetic_pdrvn11_model();
        let gh = base.global_h;
        let ch = base.combo_h;
        let ctx_d = base.context_dim;
        let nr = base.num_rounds;
        base.global_in = EQV2_GLOBAL_DIM_V14;
        base.combo_in = EQV2_COMBO_DIM_V14;
        base.full_spr_backbone = true;
        base.has_draw_geom = true;
        base.g_in_proj = LinearWeights::new(
            EQV2_GLOBAL_DIM_V14,
            gh,
            (0..gh * EQV2_GLOBAL_DIM_V14)
                .map(|k| ((k % 17) as f32 - 8.0) * 0.02)
                .collect(),
            vec![0.01; gh],
        );
        base.c1_f_proj = LinearWeights::new(
            EQV2_COMBO_DIM_V14,
            ch,
            (0..ch * EQV2_COMBO_DIM_V14)
                .map(|k| ((k % 13) as f32 - 6.0) * 0.02)
                .collect(),
            vec![0.0; ch],
        );
        if let Some(sp) = base.c1_spec_proj.as_mut() {
            sp.bias.fill(0.0);
        }
        base.combo_nl = Some(SmoothComboNlWeights {
            hidden: 8,
            c_proj: LinearWeights::new(ch, 8, vec![0.01; 8 * ch], vec![0.0; 8]),
            s_weight: vec![0.02; 8 * base.spr_basis_raw.len()],
            out_weight: vec![0.01; 8],
        });
        if let Some(gh_ref) = base.diff_game.as_mut() {
            gh_ref.smooth_min_p4 = true;
            gh_ref.spr_strat_mod = Some(SprStratModWeights {
                num_modes: 2,
                mix_weight: vec![0.05; 2 * base.spr_basis_raw.len()],
                oop_delta: LinearWeights::new(ch, 26, vec![0.01; 26 * ch], vec![0.0; 26]),
                ip_delta: LinearWeights::new(ch, 26, vec![-0.01; 26 * ch], vec![0.0; 26]),
            });
        }

        let mut v15 = base.clone();
        v15.tourney = Some(TourneyAdapterV15::zero_init(gh, ctx_d, ch, nr));
        assert_eq!(v15.inner_magic(), PDRVN15_MAGIC);

        // Round-trip F32 + PDRVNQ01 BF16 serialization!
        let mut buf_f32 = Vec::new();
        v15.write_to(&mut buf_f32).unwrap();
        assert_eq!(&buf_f32[..8], PDRVN15_MAGIC);
        let v15_rt = EquityGridDominanceModel::read_after_magic_v15(&mut &buf_f32[8..]).unwrap();
        assert!(v15_rt.tourney.is_some());
        let mut buf_bf16 = Vec::new();
        v15.write_quantized_to(&mut buf_bf16, WeightCodec::Bf16).unwrap();
        let v15_q = EquityGridDominanceModel::read_quantized_after_magic(&mut &buf_bf16[8..]).unwrap();
        assert!(v15_q.tourney.is_some());

        let eval_v14 = ValueNetLeafEvaluator::new_v5(base);
        let eval_v15 = ValueNetLeafEvaluator::new_v5(v15_rt);
        assert!(!eval_v14.supports_utility_curve());
        assert!(eval_v15.supports_utility_curve());

        let board = Board::from_str("Ks9d4d").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,AKs,AQs,KQs,QJs,JTs,98s").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AKs,AQs,AJs,KQs,QJs,87s").unwrap();
        let oop_r: Vec<f32> = oop.combos().iter().map(|c| c.weight).collect();
        let ip_r: Vec<f32> = ip.combos().iter().map(|c| c.weight).collect();
        let ctx = LeafEvalContext {
            board: &board,
            pot: 400,
            oop_total_commit: 200,
            ip_total_commit: 200,
            oop_stack: 1800,
            ip_stack: 1800,
            can_donk: true,
            rake: pokedr_core::RakeConfig::NONE,
            update_player: Player::Oop,
            oop_combos: oop.combos(),
            ip_combos: ip.combos(),
            oop_reach: &oop_r,
            ip_reach: &ip_r,
        };
        let mut o14 = vec![0.0f32; oop.combos().len()];
        let mut i14 = vec![0.0f32; ip.combos().len()];
        let mut o15 = vec![0.0f32; oop.combos().len()];
        let mut i15 = vec![0.0f32; ip.combos().len()];
        eval_v14.evaluate_leaf_both(&ctx, &mut o14, &mut i14).unwrap();
        eval_v15.evaluate_leaf_both(&ctx, &mut o15, &mut i15).unwrap();
        let max_err_o = o14.iter().zip(&o15).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_err_i = i14.iter().zip(&i15).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_err_o < 1e-6 && max_err_i < 1e-6,
            "Zero-Curvature Identity Gate failed: max_err_o={max_err_o:.2e} max_err_i={max_err_i:.2e}"
        );

        // 2. End-to-End NodeLocalCfrSolver + PDRVN015-Tourney under 3-max Bubble ICM!
        use pokedr_core::{
            ChanceExpansion, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant,
        };
        let pub_state = PublicState {
            street: Street::Flop,
            board,
            pot: 400,
            oop_stack: 2600,
            ip_stack: 4600,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            player: Player::Oop,
            can_donk: true,
        };
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: ActionAbstraction::postflop_solver_basic(),
            chance_expansion: ChanceExpansion::Isomorphic,
        })
        .unwrap()
        .build_from_state(
            pub_state,
            oop.clone(),
            ip.clone(),
            DepthLimit::BeforeChance(Street::Flop),
        )
        .unwrap();
        let icm = IcmConfig::new(400, 2600, 4600, vec![2000.0], vec![0.65, 0.35]).unwrap();
        let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
            tree,
            oop,
            ip,
            Some(Arc::new(eval_v15)),
        )
        .unwrap()
        .with_icm(icm)
        .unwrap();
        let cfg1 = RealCfrConfig {
            iterations: 32,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        let summary1 = solver.run_with_progress(cfg1, |_| {}).unwrap();
        assert_eq!(summary1.iterations, 32);
        let exp1 = solver.exploitability(0).unwrap();
        let cfg2 = RealCfrConfig {
            iterations: 96,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        let summary2 = solver.run_with_progress(cfg2, |_| {}).unwrap();
        assert_eq!(summary2.iterations, 128);
        let exp2 = solver.exploitability(0).unwrap();
        assert!(
            exp2.profile_oop_value.is_finite()
                && exp2.profile_ip_value.is_finite()
                && exp2.exploitability_chips < exp1.exploitability_chips,
            "ICM + PDRVN015 solver should converge monotonically: exp1={exp1:?} exp2={exp2:?}"
        );
    }

    #[test]
    fn pdrvn15_pytorch_rust_bit_parity_gate() {
        // Optional fixture-driven exact PyTorch <-> Rust parity test for a NON-ZERO random-adapter
        // PDRVN015 model across ChipEV, 3-max Bubble ICM, and 4-max Satellite!
        let Ok(fixture_dir) = std::env::var("POKEDR_V15_PARITY_DIR") else {
            return;
        };
        use pokedr_core::{Board, IcmConfig};
        use std::str::FromStr;

        let dir = Path::new(&fixture_dir);
        let eval = ValueNetLeafEvaluator::load_file(dir.join("v15_rand.pdrvn")).unwrap();
        assert!(eval.supports_utility_curve());

        let mut f = File::open(dir.join("v15_parity.bin")).unwrap();
        let n_cases = read_u32(&mut f).unwrap() as usize;
        for ci in 0..n_cases {
            let mut b_bytes = [0u8; 6];
            f.read_exact(&mut b_bytes).unwrap();
            let b_str = std::str::from_utf8(&b_bytes).unwrap();
            let board = Board::from_str(b_str).unwrap();
            let pot = read_u32(&mut f).unwrap();
            let oop_stack = read_u32(&mut f).unwrap();
            let ip_stack = read_u32(&mut f).unwrap();
            let can_donk = read_u32(&mut f).unwrap() != 0;
            let n_other = read_u32(&mut f).unwrap() as usize;
            let other_stacks: Vec<f64> = read_f32_vec(&mut f, n_other)
                .unwrap()
                .into_iter()
                .map(|x| x as f64)
                .collect();
            let n_pay = read_u32(&mut f).unwrap() as usize;
            let payouts: Vec<f64> = read_f32_vec(&mut f, n_pay)
                .unwrap()
                .into_iter()
                .map(|x| x as f64)
                .collect();
            let oop_r_1326 = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();
            let ip_r_1326 = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();
            let pt_po = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();
            let pt_pi = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();

            let mut oop_combos = Vec::new();
            let mut oop_r = Vec::new();
            let mut oop_idx_list = Vec::new();
            let mut ip_combos = Vec::new();
            let mut ip_r = Vec::new();
            let mut ip_idx_list = Vec::new();
            for (idx, &(c1, c2)) in crate::belief::all_1326_combos().iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                if oop_r_1326[idx] > 0.0 {
                    oop_combos.push(ComboWeight {
                        first: c1,
                        second: c2,
                        weight: oop_r_1326[idx],
                    });
                    oop_r.push(oop_r_1326[idx]);
                    oop_idx_list.push(idx);
                }
                if ip_r_1326[idx] > 0.0 {
                    ip_combos.push(ComboWeight {
                        first: c1,
                        second: c2,
                        weight: ip_r_1326[idx],
                    });
                    ip_r.push(ip_r_1326[idx]);
                    ip_idx_list.push(idx);
                }
            }
            let icm = IcmConfig::new(pot, oop_stack, ip_stack, other_stacks, payouts).unwrap();
            let curve = LeafUtilityCurve::from_icm(&icm, pot, oop_stack, ip_stack);
            let ctx = LeafEvalContext {
                board: &board,
                pot,
                oop_total_commit: 0,
                ip_total_commit: 0,
                oop_stack,
                ip_stack,
                can_donk,
                rake: pokedr_core::RakeConfig::NONE,
                update_player: Player::Oop,
                oop_combos: &oop_combos,
                ip_combos: &ip_combos,
                oop_reach: &oop_r,
                ip_reach: &ip_r,
            };
            let mut out_o = vec![0.0f32; oop_combos.len()];
            let mut out_i = vec![0.0f32; ip_combos.len()];
            eval.evaluate_leaf_both_with_curve(&ctx, &curve, &mut out_o, &mut out_i)
                .unwrap();

            let oop_sum: f32 = oop_r.iter().sum();
            let ip_sum: f32 = ip_r.iter().sum();
            let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut oop_card = [0.0f32; 52];
            let mut ip_card = [0.0f32; 52];
            for (k, &idx) in oop_idx_list.iter().enumerate() {
                let v = oop_r[k] / oop_sum;
                oop_norm[idx] = v;
                oop_card[oop_combos[k].first.index()] += v;
                oop_card[oop_combos[k].second.index()] += v;
            }
            for (k, &idx) in ip_idx_list.iter().enumerate() {
                let v = ip_r[k] / ip_sum;
                ip_norm[idx] = v;
                ip_card[ip_combos[k].first.index()] += v;
                ip_card[ip_combos[k].second.index()] += v;
            }

            let mut max_v_err = 0.0f32;
            for (k, &idx) in oop_idx_list.iter().enumerate() {
                let cw = oop_combos[k];
                let m_ip = (1.0 - ip_card[cw.first.index()] - ip_card[cw.second.index()] + ip_norm[idx]).max(0.0);
                let opp_mass = ip_sum * m_ip;
                if opp_mass > 1e-4 {
                    let rs_u = ((out_o[k] as f64 / opp_mass as f64 - curve.u_fold_oop) / curve.delta_u_pot_oop) as f32;
                    max_v_err = max_v_err.max((rs_u - pt_po[idx]).abs());
                }
            }
            for (k, &idx) in ip_idx_list.iter().enumerate() {
                let cw = ip_combos[k];
                let m_oop = (1.0 - oop_card[cw.first.index()] - oop_card[cw.second.index()] + oop_norm[idx]).max(0.0);
                let opp_mass = oop_sum * m_oop;
                if opp_mass > 1e-4 {
                    let rs_u = ((out_i[k] as f64 / opp_mass as f64 - curve.u_fold_ip) / curve.delta_u_pot_ip) as f32;
                    max_v_err = max_v_err.max((rs_u - pt_pi[idx]).abs());
                }
            }
            println!(
                "PDRVN015 E2E parity case {ci} ({b_str}, is_chipev={}, w_o={:.4}): max_u_err={max_v_err:.2e}",
                curve.is_chipev, curve.w_oop
            );
            assert!(
                max_v_err < 1e-3,
                "case {ci}: PDRVN015 Rust<->PyTorch parity mismatch: max_u_err={max_v_err:.2e}"
            );
        }
    }

    #[test]
    fn pdrvn16_g1_independent_affine_g2_chipev_parity_and_pko_fgs_cfr_convergence() {
        use pokedr_core::{
            ActionAbstraction, Board, ChanceExpansion, DepthLimit, NodeLocalCfrSolver, PublicState,
            RangeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, Street, TreeBuilder,
            TreeTemplate,
        };
        use std::str::FromStr;

        // Build a synthetic PDRVN014 backbone + PDRVN016 adapter (zero-init first for G2, then non-zero for G1!)
        let mut v14 = make_synthetic_pdrvn11_model();
        let mut st = 0x1616_2026u64;
        let mut rng_f32 = |scale: f32| -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };
        v14.global_in = EQV2_GLOBAL_DIM_V14;
        v14.combo_in = EQV2_COMBO_DIM_V14;
        v14.full_spr_backbone = true;
        v14.has_draw_geom = true;
        v14.g_in_proj = LinearWeights::new(
            v14.global_in,
            v14.global_h,
            (0..v14.global_h * v14.global_in).map(|_| rng_f32(0.08)).collect(),
            vec![0.0; v14.global_h],
        );
        v14.c1_f_proj = LinearWeights::new(
            v14.combo_in,
            v14.combo_h,
            (0..v14.combo_h * v14.combo_in).map(|_| rng_f32(0.08)).collect(),
            vec![0.0; v14.combo_h],
        );
        if let Some(sp) = v14.c1_spec_proj.as_mut() {
            sp.bias.fill(0.0);
        }
        v14.combo_nl = Some(SmoothComboNlWeights {
            hidden: 8,
            c_proj: LinearWeights::new(v14.combo_h, 8, vec![0.01; 8 * v14.combo_h], vec![0.0; 8]),
            s_weight: vec![0.02; 8 * v14.spr_basis_raw.len()],
            out_weight: vec![0.01; 8],
        });
        if let Some(gh_ref) = v14.diff_game.as_mut() {
            gh_ref.smooth_min_p4 = true;
            gh_ref.spr_strat_mod = Some(SprStratModWeights {
                num_modes: 2,
                mix_weight: vec![0.05; 2 * v14.spr_basis_raw.len()],
                oop_delta: LinearWeights::new(v14.combo_h, 26, vec![0.01; 26 * v14.combo_h], vec![0.0; 26]),
                ip_delta: LinearWeights::new(v14.combo_h, 26, vec![-0.01; 26 * v14.combo_h], vec![0.0; 26]),
            });
        }
        let mut v16_zero = v14.clone();
        v16_zero.tourney_v16 = Some(TourneyAdapterV16::zero_init(
            v14.global_h,
            v14.combo_h,
            v14.num_rounds,
            v14.spr_basis_raw.len(),
        ));

        // 1. Roundtrip serialization (F32 + BF16 quantized)
        let mut buf_f32 = Vec::new();
        v16_zero.write_to(&mut buf_f32).unwrap();
        assert_eq!(&buf_f32[0..8], PDRVN16_MAGIC);
        let v16_rt = EquityGridDominanceModel::read_after_magic_v16(&mut &buf_f32[8..]).unwrap();
        assert!(v16_rt.tourney_v16.is_some());

        let mut buf_q = Vec::new();
        v16_zero.write_quantized_to(&mut buf_q, WeightCodec::Bf16).unwrap();
        let v16_q = EquityGridDominanceModel::read_quantized_after_magic(&mut &buf_q[8..]).unwrap();
        assert!(v16_q.tourney_v16.is_some());

        let eval_v14 = ValueNetLeafEvaluator::new_v5(v14);
        let eval_v16_zero = ValueNetLeafEvaluator::new_v5(v16_rt);
        assert!(!eval_v14.supports_utility_curve());
        assert!(!eval_v14.supports_hu_utility_curve());
        assert!(eval_v16_zero.supports_utility_curve());
        assert!(eval_v16_zero.supports_hu_utility_curve());

        // 2. G2 ChipEV identity parity (`PDRVN014` vs zero-init `PDRVN016`!)
        let board = Board::from_str("AsKh7d").unwrap();
        let oop_range = RangeSpec::from_str("AA,KK,QQ,AKs,AQo,KQs,87s,76s").unwrap();
        let ip_range = RangeSpec::from_str("AA,KK,JJ,AKs,AJs,KJs,QJs,98s").unwrap();
        let oop_combos = oop_range.combos();
        let ip_combos = ip_range.combos();
        let oop_r: Vec<f32> = oop_combos.iter().map(|c| c.weight).collect();
        let ip_r: Vec<f32> = ip_combos.iter().map(|c| c.weight).collect();
        let ctx = LeafEvalContext {
            board: &board,
            pot: 1_000,
            oop_total_commit: 500,
            ip_total_commit: 500,
            oop_stack: 4_000,
            ip_stack: 4_000,
            can_donk: true,
            rake: pokedr_core::RakeConfig::NONE,
            update_player: Player::Oop,
            oop_combos,
            ip_combos,
            oop_reach: &oop_r,
            ip_reach: &ip_r,
        };
        let mut o14 = vec![0.0f32; oop_combos.len()];
        let mut i14 = vec![0.0f32; ip_combos.len()];
        let mut o16 = vec![0.0f32; oop_combos.len()];
        let mut i16 = vec![0.0f32; ip_combos.len()];
        eval_v14.evaluate_leaf_both(&ctx, &mut o14, &mut i14).unwrap();
        let chipev_hc = HuUtilityCurve::chipev(1_000, 4_000, 500, 500);
        eval_v16_zero
            .evaluate_leaf_both_with_hu_curve(&ctx, &chipev_hc, &mut o16, &mut i16)
            .unwrap();
        let max_g2 = o14
            .iter()
            .zip(o16.iter())
            .chain(i14.iter().zip(i16.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_g2 < 1e-4, "G2 ChipEV parity failed: max_diff={max_g2:.2e}");

        // 3. G1 STRICT INDEPENDENT AFFINE INVARIANCE on NON-ZERO V16 adapter + PKO step!
        let mut v16_nz = v16_zero;
        if let Some(ref mut ta) = v16_nz.tourney_v16 {
            for w in &mut ta.g_risk_proj.weight { *w = rng_f32(0.05); }
            for w in &mut ta.c1_ada_risk.weight { *w = rng_f32(0.05); }
            for r in 0..ta.dec_ada_risk.len() {
                for w in &mut ta.dec_ada_risk[r].weight { *w = rng_f32(0.05); }
                for w in &mut ta.dom_risk[r].weight { *w = rng_f32(0.05); }
                for w in &mut ta.nzs_transfer_o[r].weight { *w = rng_f32(0.05); }
                for w in &mut ta.nzs_transfer_i[r].weight { *w = rng_f32(0.05); }
            }
            for w in &mut ta.ko_head.weight { *w = rng_f32(0.15); }
            ta.ko_head.bias[0] = 0.25;
            ta.c_ko_raw = 0.3;
        }
        let eval_v16 = ValueNetLeafEvaluator::new_v5(v16_nz);
        // Asymmetric 5-max Bubble + PKO step jump!
        let base_fn = |so: f64, si: f64| -> (f64, f64) {
            let eq = pokedr_core::malmuth_harville_equities(
                &[so, si, 1_200.0, 4_500.0, 900.0],
                &[0.50, 0.30, 0.20],
            )
            .unwrap();
            (eq[0], eq[1])
        };
        let hc_base = HuUtilityCurve::from_utility_fn_with_jumps(
            1_000, 6_000, 3_000, base_fn, 0.14, 0.0, 0.02, 0.03,
        );
        // Independent power-of-2 scaling `(a_O = 32.0, a_I = 0.125)` -> MUST BE 0.000000 normalized diff!
        let hc_p2 = HuUtilityCurve::from_utility_fn_with_jumps(
            1_000,
            6_000,
            3_000,
            |so, si| {
                let (uo, ui) = base_fn(so, si);
                (32.0 * uo, 0.125 * ui)
            },
            32.0 * 0.14,
            0.0,
            32.0 * 0.02,
            0.125 * 0.03,
        );
        // Independent adversarial affine `(a_O = 137.5, b_O = -42.1, a_I = 0.0073, b_I = 919.4)`:
        // 1) Verify `HuUtilityCurve` normalized features are invariant to `< 1e-6` even with 10^6 shift/scale ratio!
        let hc_adv_huge_b = HuUtilityCurve::from_utility_fn_with_jumps(
            1_000,
            6_000,
            3_000,
            |so, si| {
                let (uo, ui) = base_fn(so, si);
                (137.5 * uo - 42.1, 0.0073 * ui + 919.4)
            },
            137.5 * 0.14,
            0.0,
            137.5 * 0.02,
            0.0073 * 0.03,
        );
        let k_base = hc_base.risk_global_28();
        let k_huge = hc_adv_huge_b.risk_global_28();
        let max_k_huge = k_base
            .iter()
            .zip(k_huge.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_k_huge < 1e-5,
            "G1 huge-offset curve feature invariance failed: max_k_diff={max_k_huge:.2e}"
        );
        // 2) Full end-to-end `f32` ValueNet output invariance under 18,835x independent scale + non-zero offsets
        //    (offsets sized so `u_fold + d_eff * u_tilde` does not overflow f32's 24-bit mantissa):
        let hc_adv = HuUtilityCurve::from_utility_fn_with_jumps(
            1_000,
            6_000,
            3_000,
            |so, si| {
                let (uo, ui) = base_fn(so, si);
                (137.5 * uo - 1.25, 0.0073 * ui + 0.004)
            },
            137.5 * 0.14,
            0.0,
            137.5 * 0.02,
            0.0073 * 0.03,
        );
        let mut bo = vec![0.0f32; oop_combos.len()];
        let mut bi = vec![0.0f32; ip_combos.len()];
        let mut p2o = vec![0.0f32; oop_combos.len()];
        let mut p2i = vec![0.0f32; ip_combos.len()];
        let mut ao = vec![0.0f32; oop_combos.len()];
        let mut ai = vec![0.0f32; ip_combos.len()];
        eval_v16.evaluate_leaf_both_with_hu_curve(&ctx, &hc_base, &mut bo, &mut bi).unwrap();
        eval_v16.evaluate_leaf_both_with_hu_curve(&ctx, &hc_p2, &mut p2o, &mut p2i).unwrap();
        eval_v16.evaluate_leaf_both_with_hu_curve(&ctx, &hc_adv, &mut ao, &mut ai).unwrap();
        let mut max_p2 = 0.0f64;
        let mut max_adv = 0.0f64;
        for (k, cw) in oop_combos.iter().enumerate() {
            if board.contains(cw.first) || board.contains(cw.second) {
                continue;
            }
            let mut m_opp = 0.0f64;
            for (j, icw) in ip_combos.iter().enumerate() {
                if board.contains(icw.first) || board.contains(icw.second) {
                    continue;
                }
                if cw.first != icw.first && cw.first != icw.second && cw.second != icw.first && cw.second != icw.second {
                    m_opp += ip_r[j] as f64;
                }
            }
            if m_opp > 1e-6 {
                let ub = (bo[k] as f64 / m_opp - hc_base.u_fold_oop) / hc_base.d_eff_oop;
                let up2 = (p2o[k] as f64 / m_opp - hc_p2.u_fold_oop) / hc_p2.d_eff_oop;
                let ua = (ao[k] as f64 / m_opp - hc_adv.u_fold_oop) / hc_adv.d_eff_oop;
                max_p2 = max_p2.max((ub - up2).abs());
                max_adv = max_adv.max((ub - ua).abs());
            }
        }
        for (j, cw) in ip_combos.iter().enumerate() {
            if board.contains(cw.first) || board.contains(cw.second) {
                continue;
            }
            let mut m_opp = 0.0f64;
            for (k, ocw) in oop_combos.iter().enumerate() {
                if board.contains(ocw.first) || board.contains(ocw.second) {
                    continue;
                }
                if cw.first != ocw.first && cw.first != ocw.second && cw.second != ocw.first && cw.second != ocw.second {
                    m_opp += oop_r[k] as f64;
                }
            }
            if m_opp > 1e-6 {
                let ub = (bi[j] as f64 / m_opp - hc_base.u_fold_ip) / hc_base.d_eff_ip;
                let up2 = (p2i[j] as f64 / m_opp - hc_p2.u_fold_ip) / hc_p2.d_eff_ip;
                let ua = (ai[j] as f64 / m_opp - hc_adv.u_fold_ip) / hc_adv.d_eff_ip;
                max_p2 = max_p2.max((ub - up2).abs());
                max_adv = max_adv.max((ub - ua).abs());
            }
        }
        assert!(
            max_p2 < 1e-6,
            "G1 power-of-2 independent affine invariance failed: max_diff={max_p2:.2e}"
        );
        assert!(
            max_adv < 1e-4,
            "G1 adversarial independent affine invariance failed: max_diff={max_adv:.2e}"
        );

        // 3b. Exact `SPR = 0` chop-board (`p_tie = 1.0`) non-linear satellite `u_tie` verification!
        // On a flat satellite bubble where `u_tie_o > 0.65` (far from ChipEV `0.50`), `PDRVN016`
        // MUST predict exact `u_tie_o` on a 100%-chop River (`AsKsQsJsTs`) at `SPR = 0`!
        let chop_board = Board::from_str("AsKsQsJsTs").unwrap();
        let chop_o = RangeSpec::from_str("72o").unwrap().without_board_conflicts(&chop_board);
        let chop_i = RangeSpec::from_str("94o").unwrap().without_board_conflicts(&chop_board);
        let chop_or = vec![1.0f32; chop_o.combos().len()];
        let chop_ir = vec![1.0f32; chop_i.combos().len()];
        let sat_icm = pokedr_core::IcmConfig::new(
            2_000,
            0,
            0,
            vec![1_000.0, 4_000.0, 5_000.0],
            vec![1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
        let sat_hc = HuUtilityCurve::from_icm(&sat_icm, 2_000, 0, 0);
        let u_tie_o_true = sat_hc.u_tilde(true, 0.5);
        assert!(
            u_tie_o_true > 0.65,
            "flat satellite u_tie_o must be strongly concave (>0.65), got {u_tie_o_true:.4}"
        );
        let ctx_chop = LeafEvalContext {
            board: &chop_board,
            pot: 2_000,
            oop_total_commit: 1_000,
            ip_total_commit: 1_000,
            oop_stack: 0,
            ip_stack: 0,
            can_donk: true,
            rake: pokedr_core::RakeConfig::NONE,
            update_player: Player::Oop,
            oop_combos: chop_o.combos(),
            ip_combos: chop_i.combos(),
            oop_reach: &chop_or,
            ip_reach: &chop_ir,
        };
        let mut co_out = vec![0.0f32; chop_o.combos().len()];
        let mut ci_out = vec![0.0f32; chop_i.combos().len()];
        eval_v16
            .evaluate_leaf_both_with_hu_curve(&ctx_chop, &sat_hc, &mut co_out, &mut ci_out)
            .unwrap();
        for (k, cw) in chop_o.combos().iter().enumerate() {
            let m_opp: f64 = chop_i
                .combos()
                .iter()
                .filter(|icw| {
                    cw.first != icw.first
                        && cw.first != icw.second
                        && cw.second != icw.first
                        && cw.second != icw.second
                })
                .map(|icw| icw.weight as f64)
                .sum();
            let pred_u_tilde_o = (co_out[k] as f64 / m_opp - sat_hc.u_fold_oop) / sat_hc.d_eff_oop;
            assert!(
                (pred_u_tilde_o - u_tie_o_true).abs() < 1e-5,
                "SPR=0 chop board combo {k} must equal exact u_tie_o={u_tie_o_true:.6}, got {pred_u_tilde_o:.6}"
            );
        }
        for (j, cw) in chop_i.combos().iter().enumerate() {
            let m_opp: f64 = chop_o
                .combos()
                .iter()
                .filter(|ocw| {
                    cw.first != ocw.first
                        && cw.first != ocw.second
                        && cw.second != ocw.first
                        && cw.second != ocw.second
                })
                .map(|ocw| ocw.weight as f64)
                .sum();
            let pred_u_tilde_i = (ci_out[j] as f64 / m_opp - sat_hc.u_fold_ip) / sat_hc.d_eff_ip;
            assert!(
                (pred_u_tilde_i - sat_hc.u_tilde(false, 0.5)).abs() < 1e-5,
                "SPR=0 chop board IP combo {j} must equal exact u_tie_i={:.6}, got {pred_u_tilde_i:.6}",
                sat_hc.u_tilde(false, 0.5)
            );
        }

        // 4. End-to-End NodeLocalCfrSolver + PDRVN016 + FGS-1 + PKO monotonic convergence!
        let pub_state = PublicState {
            street: Street::Flop,
            board,
            pot: 1_000,
            oop_stack: 4_000,
            ip_stack: 3_000,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            player: Player::Oop,
            can_donk: true,
        };
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: ActionAbstraction::postflop_solver_basic(),
            chance_expansion: ChanceExpansion::Isomorphic,
        })
        .unwrap()
        .build_from_state(
            pub_state,
            oop_range.clone(),
            ip_range.clone(),
            DepthLimit::BeforeChance(Street::Flop),
        )
        .unwrap();
        let icm_spec = crate::subgame::TournamentIcmSpec::new(
            vec![1_200.0, 4_500.0],
            vec![0.50, 0.30, 0.20],
        )
        .with_fgs_depth(1)
        .with_pko_bounties(0.12, 0.0);
        let icm_cfg = icm_spec.build_icm_config(1_000, 4_000, 3_000).unwrap();
        let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
            tree,
            oop_range,
            ip_range,
            Some(Arc::new(eval_v16)),
        )
        .unwrap();
        solver.set_icm(icm_cfg).unwrap();
        let cfg1 = RealCfrConfig {
            iterations: 32,
            variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 2.0 },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(cfg1, |_| {}).unwrap();
        let exp1 = solver.exploitability(0).unwrap();
        let cfg2 = RealCfrConfig {
            iterations: 96,
            variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 2.0 },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(cfg2, |_| {}).unwrap();
        let exp2 = solver.exploitability(0).unwrap();
        assert!(
            exp2.profile_oop_value.is_finite()
                && exp2.profile_ip_value.is_finite()
                && exp2.exploitability_chips < exp1.exploitability_chips,
            "PDRVN016 + FGS-1 + PKO solver should converge monotonically: exp1={exp1:?} exp2={exp2:?}"
        );
    }

    #[test]
    fn pdrvn16_pytorch_rust_bit_parity_gate() {
        // Fixture-driven cross-language PyTorch <-> Rust numerical parity gate (tolerance < 1e-5)
        // for a NON-ZERO random-adapter PDRVN016 model across ChipEV, 5-max Bubble ICM,
        // positive-SPR nonzero-p_tie Satellite / ICM chop boards, and PKO Mystery Bounty!
        let Ok(fixture_dir) = std::env::var("POKEDR_V16_PARITY_DIR") else {
            return;
        };
        use pokedr_core::{Board, IcmConfig};
        use std::str::FromStr;

        let dir = Path::new(&fixture_dir);
        let eval = ValueNetLeafEvaluator::load_file(dir.join("v16_rand.pdrvn")).unwrap();
        assert!(eval.supports_hu_utility_curve());

        let mut f = File::open(dir.join("v16_parity.bin")).unwrap();
        let n_cases = read_u32(&mut f).unwrap() as usize;
        assert!(n_cases >= 4, "parity fixture must contain >= 4 cases, got {n_cases}");
        let mut saw_pos_spr_nonzero_tie_concave = false;
        for ci in 0..n_cases {
            let mut b_bytes = [0u8; 6];
            f.read_exact(&mut b_bytes).unwrap();
            let b_str = std::str::from_utf8(&b_bytes).unwrap();
            let board = Board::from_str(b_str).unwrap();
            let pot = read_u32(&mut f).unwrap();
            let oop_stack = read_u32(&mut f).unwrap();
            let ip_stack = read_u32(&mut f).unwrap();
            let can_donk = read_u32(&mut f).unwrap() != 0;
            let pko_o = read_f32_vec(&mut f, 1).unwrap()[0] as f64;
            let pko_i = read_f32_vec(&mut f, 1).unwrap()[0] as f64;
            let n_other = read_u32(&mut f).unwrap() as usize;
            let other_stacks: Vec<f64> = read_f32_vec(&mut f, n_other)
                .unwrap()
                .into_iter()
                .map(|x| x as f64)
                .collect();
            let n_pay = read_u32(&mut f).unwrap() as usize;
            let payouts: Vec<f64> = read_f32_vec(&mut f, n_pay)
                .unwrap()
                .into_iter()
                .map(|x| x as f64)
                .collect();
            let oop_r_1326 = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();
            let ip_r_1326 = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();
            let pt_po = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();
            let pt_pi = read_f32_vec(&mut f, NUM_PRIVATE_COMBOS).unwrap();

            let mut oop_combos = Vec::new();
            let mut oop_r = Vec::new();
            let mut oop_idx_list = Vec::new();
            let mut ip_combos = Vec::new();
            let mut ip_r = Vec::new();
            let mut ip_idx_list = Vec::new();
            for (idx, &(c1, c2)) in crate::belief::all_1326_combos().iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                if oop_r_1326[idx] > 0.0 {
                    oop_combos.push(ComboWeight { first: c1, second: c2, weight: oop_r_1326[idx] });
                    oop_r.push(oop_r_1326[idx]);
                    oop_idx_list.push(idx);
                }
                if ip_r_1326[idx] > 0.0 {
                    ip_combos.push(ComboWeight { first: c1, second: c2, weight: ip_r_1326[idx] });
                    ip_r.push(ip_r_1326[idx]);
                    ip_idx_list.push(idx);
                }
            }
            let mut icm = IcmConfig::new(pot, oop_stack, ip_stack, other_stacks, payouts).unwrap();
            if pko_o > 0.0 || pko_i > 0.0 {
                icm = icm.with_pko_bounties(pot, pko_o, pko_i).unwrap();
            }
            let hc = HuUtilityCurve::from_icm(&icm, pot, oop_stack, ip_stack);
            let ctx = LeafEvalContext {
                board: &board,
                pot,
                oop_total_commit: 0,
                ip_total_commit: 0,
                oop_stack,
                ip_stack,
                can_donk,
                rake: pokedr_core::RakeConfig::NONE,
                update_player: Player::Oop,
                oop_combos: &oop_combos,
                ip_combos: &ip_combos,
                oop_reach: &oop_r,
                ip_reach: &ip_r,
            };
            let mut out_o = vec![0.0f32; oop_combos.len()];
            let mut out_i = vec![0.0f32; ip_combos.len()];
            eval.evaluate_leaf_both_with_hu_curve(&ctx, &hc, &mut out_o, &mut out_i).unwrap();

            let oop_sum: f32 = oop_r.iter().sum();
            let ip_sum: f32 = ip_r.iter().sum();
            let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut oop_card = [0.0f32; 52];
            let mut ip_card = [0.0f32; 52];
            for (k, &idx) in oop_idx_list.iter().enumerate() {
                let v = oop_r[k] / oop_sum;
                oop_norm[idx] = v;
                oop_card[oop_combos[k].first.index()] += v;
                oop_card[oop_combos[k].second.index()] += v;
            }
            for (k, &idx) in ip_idx_list.iter().enumerate() {
                let v = ip_r[k] / ip_sum;
                ip_norm[idx] = v;
                ip_card[ip_combos[k].first.index()] += v;
                ip_card[ip_combos[k].second.index()] += v;
            }
            let eq_check = crate::equity_features::compute_exact_equity_features(
                &board,
                &oop_norm,
                &ip_norm,
            )
            .unwrap();
            let max_p_tie = eq_check
                .p_tie_oop
                .iter()
                .chain(eq_check.p_tie_ip.iter())
                .copied()
                .fold(0.0f32, f32::max);
            let spr = oop_stack.min(ip_stack) as f64 / pot.max(1) as f64;
            let tie_shift_o = hc.u_tilde(true, 0.5) - 0.5;
            let tie_shift_i = hc.u_tilde(false, 0.5) - 0.5;
            if spr > 0.1 && max_p_tie > 0.05 && (tie_shift_o.abs() > 0.02 || tie_shift_i.abs() > 0.02) {
                saw_pos_spr_nonzero_tie_concave = true;
            }
            let mut max_o_err = 0.0f32;
            let mut max_o_info = (0usize, 0.0f32, 0.0f32);
            let mut max_i_err = 0.0f32;
            for (k, &idx) in oop_idx_list.iter().enumerate() {
                let cw = oop_combos[k];
                let m_ip = (1.0 - ip_card[cw.first.index()] - ip_card[cw.second.index()] + ip_norm[idx]).max(0.0);
                let opp_mass = ip_sum * m_ip;
                if opp_mass > 1e-4 {
                    let rs_u = ((out_o[k] as f64 / opp_mass as f64 - hc.u_fold_oop) / hc.d_eff_oop) as f32;
                    let e = (rs_u - pt_po[idx]).abs();
                    if e > max_o_err {
                        max_o_err = e;
                        max_o_info = (idx, rs_u, pt_po[idx]);
                    }
                }
            }
            for (k, &idx) in ip_idx_list.iter().enumerate() {
                let cw = ip_combos[k];
                let m_oop = (1.0 - oop_card[cw.first.index()] - oop_card[cw.second.index()] + oop_norm[idx]).max(0.0);
                let opp_mass = oop_sum * m_oop;
                if opp_mass > 1e-4 {
                    let rs_u = ((out_i[k] as f64 / opp_mass as f64 - hc.u_fold_ip) / hc.d_eff_ip) as f32;
                    max_i_err = max_i_err.max((rs_u - pt_pi[idx]).abs());
                }
            }
            let max_v_err = max_o_err.max(max_i_err);
            println!(
                "PDRVN016 E2E parity case {ci} ({b_str}, spr={spr:.2}, chipev={}, pko=({:.2},{:.2}), ac=({:.3},{:.3}), u_tie=({:.3},{:.3}), max_p_tie={max_p_tie:.3}): max_o_err={max_o_err:.2e} (idx={} rs={:.6} pt={:.6} d_eff={:.6}) max_i_err={max_i_err:.2e}",
                hc.is_chipev, pko_o, pko_i, hc.alpha_ceil(true), hc.alpha_ceil(false), hc.u_tilde(true, 0.5), hc.u_tilde(false, 0.5),
                max_o_info.0, max_o_info.1, max_o_info.2, hc.d_eff_oop
            );
            assert!(
                max_v_err < 1e-5,
                "case {ci}: PDRVN016 Rust<->PyTorch numerical parity mismatch (tol 1e-5): max_u_err={max_v_err:.2e}"
            );
        }
        assert!(
            saw_pos_spr_nonzero_tie_concave,
            "Parity fixture MUST include at least one positive-SPR (SPR > 0.1), nonzero-p_tie (> 0.05), concave-ICM/Sat (|u_tie-0.5| > 0.02) case!"
        );
    }

    #[test]
    fn pdrvn16_export_parity_inputs() {
        // Env-gated fixture input exporter for cross-language PyTorch (`train/gen_v16_parity_fixture.py`)
        // <-> Rust (`pdrvn16_pytorch_rust_bit_parity_gate`) verification across positive-SPR ChipEV,
        // 5-max Bubble ICM, High-Tie positive-SPR Satellites (`7s7h7d`, `AsKsQs`), and PKO Mystery Bounty!
        let Ok(out_dir_str) = std::env::var("POKEDR_V16_EXPORT_INPUTS_DIR") else {
            return;
        };
        use pokedr_core::{Board, IcmConfig, RangeSpec};
        use std::io::Write;
        use std::str::FromStr;

        let out_dir = Path::new(&out_dir_str);
        std::fs::create_dir_all(out_dir).unwrap();
        let mut f = File::create(out_dir.join("v16_inputs.bin")).unwrap();

        struct CaseSpec {
            board: &'static str,
            pot: u32,
            oop_stack: u32,
            ip_stack: u32,
            can_donk: bool,
            pko_o: f64,
            pko_i: f64,
            other: Vec<f64>,
            payouts: Vec<f64>,
            oop_range: &'static str,
            ip_range: &'static str,
            reg_tag: u32,
        }
        let specs = vec![
            CaseSpec {
                board: "As7d2c",
                pot: 1000,
                oop_stack: 4500,
                ip_stack: 4500,
                can_donk: true,
                pko_o: 0.0,
                pko_i: 0.0,
                other: vec![],
                payouts: vec![1.0],
                oop_range: "77+,ATs+,KTs+,QJs,JTs,AJo+,KQo",
                ip_range: "55+,A8s+,K9s+,Q9s+,JTs,T9s,98s,ATo+,KJo+",
                reg_tag: 0,
            },
            CaseSpec {
                board: "KhQd7s",
                pot: 1200,
                oop_stack: 3000,
                ip_stack: 4200,
                can_donk: false,
                pko_o: 0.0,
                pko_i: 0.0,
                other: vec![5500.0, 1800.0, 900.0],
                payouts: vec![0.50, 0.30, 0.20],
                oop_range: "66+,A9s+,KTs+,QTs+,JTs,T9s,ATo+,KQo",
                ip_range: "44+,A7s+,K9s+,Q9s+,JTs,T9s,98s,87s,A9o+,KTo+",
                reg_tag: 1,
            },
            CaseSpec {
                // Positive-SPR (`SPR = 1.5`) trip board `7s7h7d` -> huge `p_tie` + concave flat satellite!
                board: "7s7h7d",
                pot: 1000,
                oop_stack: 1500,
                ip_stack: 1500,
                can_donk: true,
                pko_o: 0.0,
                pko_i: 0.0,
                other: vec![2800.0, 2600.0, 600.0],
                payouts: vec![1.0, 1.0, 1.0, 1.0],
                oop_range: "88+,A9s+,KTs+,QJs,ATo+,KQo",
                ip_range: "88+,A9s+,KTs+,QJs,ATo+,KQo",
                reg_tag: 3,
            },
            CaseSpec {
                // Positive-SPR (`SPR = 2.0`) monotone royal chop board `AsKsQs` + concave flat satellite!
                board: "AsKsQs",
                pot: 1000,
                oop_stack: 2000,
                ip_stack: 2400,
                can_donk: false,
                pko_o: 0.0,
                pko_i: 0.0,
                other: vec![4000.0, 1000.0, 400.0],
                payouts: vec![1.0, 1.0, 1.0, 1.0],
                oop_range: "99+,ATo+,KTo+,QTo+,JTo,ATs+,KTs+,QTs+,JTs",
                ip_range: "99+,ATo+,KTo+,QTo+,JTo,ATs+,KTs+,QTs+,JTs",
                reg_tag: 3,
            },
            CaseSpec {
                // PKO Mystery Bounty (`SPR = 2.25`, asymmetric covering vs covered!)
                board: "Ts7h4s",
                pot: 800,
                oop_stack: 5400,
                ip_stack: 1800,
                can_donk: true,
                pko_o: 0.25,
                pko_i: 0.08,
                other: vec![4200.0, 2800.0, 1200.0],
                payouts: vec![0.50, 0.30, 0.20],
                oop_range: "55+,A8s+,K9s+,Q9s+,JTs,T9s,98s,87s,ATo+,KJo+",
                ip_range: "66+,A9s+,KTs+,QTs+,JTs,T9s,AJo+,KQo",
                reg_tag: 5,
            },
            CaseSpec {
                // Neon P1-1: Extreme asymmetric 3-max Bubble ICM forcing active boundary projection on clipped `conv(Gamma)`!
                board: "As7d2c",
                pot: 500,
                oop_stack: 5000,
                ip_stack: 3000,
                can_donk: true,
                pko_o: 0.0,
                pko_i: 0.0,
                other: vec![2000.0],
                payouts: vec![0.65, 0.35],
                oop_range: "AA,KK,QQ,77,22",
                ip_range: "98s,86s,65s,54s,43s",
                reg_tag: 1,
            },
            CaseSpec {
                // Neon P1-1 + P2-4: Extreme PKO Mystery Bounty KO-boundary projection & low-SPR (`SPR=0.10`) KO-knot parity!
                board: "Ts7h4s",
                pot: 800,
                oop_stack: 5400,
                ip_stack: 1800,
                can_donk: true,
                pko_o: 0.25,
                pko_i: 0.0,
                other: vec![4200.0, 2800.0, 1200.0],
                payouts: vec![0.50, 0.30, 0.20],
                oop_range: "AA,KK,QQ,TT,77,44",
                ip_range: "65o,63o,53o,32o",
                reg_tag: 5,
            },
            CaseSpec {
                // Neon P2-4: Ultra-low SPR (`SPR = 0.10`) PKO KO-knot boundary parity!
                board: "Kd8h3c",
                pot: 1000,
                oop_stack: 5000,
                ip_stack: 100,
                can_donk: true,
                pko_o: 0.25,
                pko_i: 0.0,
                other: vec![3000.0, 2000.0],
                payouts: vec![0.65, 0.35],
                oop_range: "77+,ATs+,KTs+,QJs,AJo+",
                ip_range: "55+,A8s+,K9s+,Q9s+,ATo+",
                reg_tag: 5,
            },
        ];

        f.write_all(&(specs.len() as u32).to_le_bytes()).unwrap();
        let write_f32s = |w: &mut File, xs: &[f32]| {
            for &x in xs {
                w.write_all(&x.to_le_bytes()).unwrap();
            }
        };
        for sp in &specs {
            let board = Board::from_str(sp.board).unwrap();
            let oop_spec = RangeSpec::from_str(sp.oop_range).unwrap();
            let ip_spec = RangeSpec::from_str(sp.ip_range).unwrap();
            let mut oop_r = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_r = [0.0f32; NUM_PRIVATE_COMBOS];
            for cw in oop_spec.combos() {
                if !board.contains(cw.first) && !board.contains(cw.second) {
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        oop_r[idx] = cw.weight;
                    }
                }
            }
            for cw in ip_spec.combos() {
                if !board.contains(cw.first) && !board.contains(cw.second) {
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        ip_r[idx] = cw.weight;
                    }
                }
            }
            let oop_sum: f32 = oop_r.iter().sum();
            let ip_sum: f32 = ip_r.iter().sum();
            let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
            for i in 0..NUM_PRIVATE_COMBOS {
                oop_norm[i] = oop_r[i] / oop_sum;
                ip_norm[i] = ip_r[i] / ip_sum;
            }
            let eq = crate::equity_features::compute_exact_equity_features(&board, &oop_norm, &ip_norm)
                .unwrap();
            let mut icm = IcmConfig::new(
                sp.pot,
                sp.oop_stack,
                sp.ip_stack,
                sp.other.clone(),
                sp.payouts.clone(),
            )
            .unwrap();
            if sp.pko_o > 0.0 || sp.pko_i > 0.0 {
                icm = icm.with_pko_bounties(sp.pot, sp.pko_o, sp.pko_i).unwrap();
            }
            let hc = HuUtilityCurve::from_icm(&icm, sp.pot, sp.oop_stack, sp.ip_stack);
            let rec = crate::tourney_dataset::HuTourneyCurveRecord::from_hu_curve(&hc, 0.0, sp.reg_tag);

            let b_cards = board.cards();
            let mut b_u8 = [52u8; 6];
            b_u8[0] = b_cards.len() as u8;
            for (k, c) in b_cards.iter().enumerate() {
                b_u8[1 + k] = c.index() as u8;
            }
            f.write_all(sp.board.as_bytes()).unwrap();
            f.write_all(&b_u8).unwrap();
            f.write_all(&sp.pot.to_le_bytes()).unwrap();
            f.write_all(&sp.oop_stack.to_le_bytes()).unwrap();
            f.write_all(&sp.ip_stack.to_le_bytes()).unwrap();
            f.write_all(&(if sp.can_donk { 1u32 } else { 0u32 }).to_le_bytes()).unwrap();
            f.write_all(&(sp.pko_o as f32).to_le_bytes()).unwrap();
            f.write_all(&(sp.pko_i as f32).to_le_bytes()).unwrap();
            f.write_all(&(sp.other.len() as u32).to_le_bytes()).unwrap();
            for &x in &sp.other {
                f.write_all(&(x as f32).to_le_bytes()).unwrap();
            }
            f.write_all(&(sp.payouts.len() as u32).to_le_bytes()).unwrap();
            for &x in &sp.payouts {
                f.write_all(&(x as f32).to_le_bytes()).unwrap();
            }
            write_f32s(&mut f, &oop_r);
            write_f32s(&mut f, &ip_r);
            write_f32s(&mut f, &eq.eq_oop);
            write_f32s(&mut f, &eq.eq_ip);
            write_f32s(&mut f, &eq.std_oop);
            write_f32s(&mut f, &eq.std_ip);
            write_f32s(&mut f, &eq.nut_oop);
            write_f32s(&mut f, &eq.nut_ip);
            write_f32s(&mut f, &eq.eq6_oop);
            write_f32s(&mut f, &eq.eq6_ip);
            write_f32s(&mut f, &eq.p_tie_oop);
            write_f32s(&mut f, &eq.p_tie_ip);
            rec.write_le(&mut f).unwrap();
        }
        f.flush().unwrap();
    }
}
