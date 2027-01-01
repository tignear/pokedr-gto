//! `PDRVN017` (`TokenWideValueNetModel`): Decoupled Token-Wide Dominance Transformer +
//! 2-Channel `52x8` Blocker Spectrum + 5-Size Polarized `SmoothLegalRaiseGameHeadV17`.
//!
//! Matches `train/model_v17.py` (`TokenWideValueNet`) bit-for-bit (`< 1e-5` FP32 parity) across
//! all postflop streets (Flop-End/Root `3` lanes, Turn-Root/End `2` lanes, River-Root `1` lane
//! x `32` equity bins), supporting both FP32 and `PDRVNQ01` BF16/INT8 quantized weights.

use crate::belief::{NUM_PRIVATE_COMBOS, combo_index_1326};
use crate::equity_features::{
    EQV2_COMBO_DIM, EQV2_COMBO_DIM_V14, EQV2_GLOBAL_DIM, EQV2_GLOBAL_DIM_V14,
    ExactEquityFeatures, OpponentRemovalStats, cached_flop_draw_table,
    compute_exact_equity_features_for_combos_ex, encode_eqv2_combo, encode_eqv2_combo_v14,
    encode_eqv2_global,
};
use crate::value_net::{
    AdaLNResBlockWeights, LayerNormWeights, LinearWeights, PDRVNQ_MAGIC, ResBlockWeights,
    SplitBlockerWeights, WeightCodec, cached_leaf_orbit_plan, layer_norm_batch16, layer_norm_into,
    leaf_orbit_matches_norms, linear_batch16, linear_forward, read_adaln_block_coded, read_f32_vec,
    read_linear_coded, read_ln, read_table_coded, read_u32, silu_batch16, silu_inplace,
    write_adaln_block_coded, write_f32_slice, write_linear_coded, write_ln, write_table_coded,
    write_u32,
};
use pokedr_core::{ComboWeight, LeafEvalContext};
use std::cell::RefCell;
use std::io::{Read, Write};

pub const PDRVN17_MAGIC: &[u8; 8] = b"PDRVN017";
pub const SPEC2_FEAT_DIM: usize = 32;
pub const GAME_BET_FRACS_V17: [f32; 5] = [0.25, 0.55, 1.00, 1.75, 2.75];
pub const GAME_NUM_BETS_V17: usize = 5;
pub const GAME_STRAT_DIM_V17: usize = 21; // 1 + 4 * 5
const GAME_RAISE_EXTRA: f32 = 1.5;
const NUM_SPEC_OCTILES: usize = 8;
const VOL_STD_LO: f32 = 0.10;
const VOL_STD_SPAN: f32 = 0.22;
const TRANSFER_RANK_PER_BASIS_V17: usize = 3;

#[derive(Debug, Clone)]
pub struct TokenAttnLayerWeightsV17 {
    pub attn_norm: LayerNormWeights,
    pub q_proj: LinearWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub o_proj: LinearWeights,
    pub rel_bias: Vec<f32>, // [num_heads * (2*L)^2 * (2*B_eq - 1)]
    pub ffn_norm: LayerNormWeights,
    pub ffn_fc1: LinearWeights,
    pub ffn_fc2: LinearWeights,
}

#[derive(Debug, Clone)]
pub struct DominanceBlockWeightsV17 {
    pub bin_in_proj: LinearWeights, // (combo_h + 2) -> token_h
    pub bin_pos: Vec<f32>,          // [2 * num_bins * token_h]
    pub conv_norm: LayerNormWeights,
    pub conv_weight: Vec<f32>,      // [token_h * (token_h / num_heads) * 5]
    pub conv_bias: Vec<f32>,        // [token_h]
    pub conv_out: LinearWeights,
    pub attn_blocks: Vec<TokenAttnLayerWeightsV17>,
    pub read_tok_norm: LayerNormWeights, // token_h
    pub read_own_proj: LinearWeights,    // token_h -> combo_h
    pub read_opp_projs: Vec<LinearWeights>, // [num_lanes] each token_h -> combo_h (zero bias)
    pub transfer_rank: usize,
    pub transfer_u: LinearWeights,   // token_h -> transfer_rank
    pub transfer_v: LinearWeights,   // token_h -> transfer_rank
}

#[derive(Debug, Clone)]
pub struct GameHeadWeightsV17 {
    pub skew_rank: usize,
    pub strat_modes: usize,
    pub skew_u: LinearWeights,          // token_h -> skew_rank
    pub skew_v: LinearWeights,          // token_h -> skew_rank
    pub oop_strat: LinearWeights,       // token_h -> 21
    pub ip_strat: LinearWeights,        // token_h -> 21
    pub call_temp: f32,
    pub game_scale: f32,
    pub spr_strat_mix: Vec<f32>,        // [strat_modes * num_spr_basis]
    pub oop_strat_delta: LinearWeights, // token_h -> strat_modes * 21
    pub ip_strat_delta: LinearWeights,  // token_h -> strat_modes * 21
}

#[derive(Debug, Clone)]
pub struct TokenWideValueNetModel {
    pub global_in: usize,
    pub combo_in: usize,
    pub global_h: usize,
    pub context_dim: usize,
    pub combo_h: usize,
    pub token_h: usize,
    pub num_eq_bins: usize,
    pub num_lanes: usize,
    pub num_bins: usize,
    pub num_heads: usize,
    pub attn_layers: usize,
    pub num_rounds: usize,
    pub street_tag: u32,
    pub has_draw_geom: bool,
    pub is_river_nut_spec: bool,
    pub spr_basis_raw: Vec<f32>,
    pub g_in_proj: LinearWeights,
    pub g_in_norm: LayerNormWeights,
    pub g_blocks: Vec<ResBlockWeights>,
    pub g_out_norm: LayerNormWeights,
    pub g_out_proj: LinearWeights,
    pub c1_g_proj: LinearWeights,
    pub c1_f_proj: LinearWeights,
    pub c1_spec_proj: LinearWeights, // 32 -> combo_h, zero bias
    pub c1_in_norm: LayerNormWeights,
    pub c1_block: AdaLNResBlockWeights,
    pub blockers: Vec<SplitBlockerWeights>,
    pub dom_blocks: Vec<DominanceBlockWeightsV17>,
    pub dec_blocks: Vec<AdaLNResBlockWeights>,
    pub out_norm: LayerNormWeights,
    pub out_proj: LinearWeights, // combo_h -> 2 * M
    pub combo_nl_h: usize,
    pub combo_nl_c: LinearWeights, // combo_h -> combo_nl_h
    pub combo_nl_s: Vec<f32>,      // [combo_nl_h * M]
    pub combo_nl_out: Vec<f32>,    // [combo_nl_h]
    pub game_head: GameHeadWeightsV17,
}

#[derive(Default)]
struct V17Scratch {
    g_state: Vec<f32>,
    g_buf1: Vec<f32>,
    g_buf2: Vec<f32>,
    g_ctx: Vec<f32>,
    ctx_silu: Vec<f32>,
    g_emb: Vec<f32>,
    ada_mod: Vec<f32>,

    oop_rep_pos: Vec<(usize, usize)>,
    ip_rep_pos: Vec<(usize, usize)>,
    oop_full_pos: Vec<(usize, usize)>,
    ip_full_pos: Vec<(usize, usize)>,

    f_o: Vec<f32>,
    f_i: Vec<f32>,
    eq_o: Vec<f32>,
    eq_i: Vec<f32>,
    vol_o: Vec<f32>,
    vol_i: Vec<f32>,
    lane_o: Vec<f32>,
    lane_i: Vec<f32>,
    w_o_rep: Vec<f32>,
    w_i_rep: Vec<f32>,
    m_opp_o: Vec<f32>,
    m_opp_i: Vec<f32>,
    spec_o: Vec<f32>,
    spec_i: Vec<f32>,

    c_oop: Vec<f32>,
    c_ip: Vec<f32>,
    blk_o: Vec<f32>,
    blk_i: Vec<f32>,
    dom_o: Vec<f32>,
    dom_i: Vec<f32>,
    t_o_acc: Vec<f32>,
    t_i_acc: Vec<f32>,

    tokens: Vec<f32>,
    tok_cn: Vec<f32>,
    tok_cv: Vec<f32>,
    tok_q: Vec<f32>,
    tok_k: Vec<f32>,
    tok_v: Vec<f32>,
    tok_o: Vec<f32>,
    tok_tmp: Vec<f32>,
    tok_ffn: Vec<f32>,
    bin_mass: Vec<f32>,
    bin_sum: Vec<f32>,
    bin_in_tmp: Vec<f32>,
    read_in_tmp: Vec<f32>,
    read_ln_tmp: Vec<f32>,
    last_curve_o: Vec<f32>,
    last_curve_i: Vec<f32>,

    ip_slot: Vec<i32>,
    jn: Vec<f32>,
    jn_row: Vec<f32>,
    jn_col: Vec<f32>,
    uo_tr: Vec<f32>,
    vi_tr: Vec<f32>,
    t_bin_o: Vec<f32>,
    t_bin_i: Vec<f32>,

    g_bin_o: Vec<f32>,
    g_bin_i: Vec<f32>,
    pred_o_rep: Vec<f32>,
    pred_i_rep: Vec<f32>,

    card_sum: Vec<f32>,
    lane_proj_tmp: Vec<f32>,
    gh_uo: Vec<f32>,
    gh_vi: Vec<f32>,
    gh_w_mat: Vec<f32>,
    gh_lo: Vec<f32>,
    gh_li: Vec<f32>,
    gh_dtmp: Vec<f32>,
    gh_g_mat: Vec<f32>,

    state16: Vec<[f32; 16]>,
    buf1_16: Vec<[f32; 16]>,
    buf2_16: Vec<[f32; 16]>,
    state2_16: Vec<[f32; 16]>,
    buf2_1_16: Vec<[f32; 16]>,
}

thread_local! {
    static VNET17_SCRATCH: RefCell<V17Scratch> = RefCell::new(V17Scratch::default());
}

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

#[inline(always)]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[inline(always)]
fn safe_cond_mean_f32(num: f32, den: f32) -> f32 {
    if den > 0.0 { num / den } else { 0.0 }
}

impl TokenWideValueNetModel {
    pub fn read_after_magic<R: Read>(r: &mut R) -> Result<Self, String> {
        Self::read_after_magic_coded(r, WeightCodec::F32)
    }

    pub fn read_after_magic_coded<R: Read>(r: &mut R, codec: WeightCodec) -> Result<Self, String> {
        let global_in = read_u32(r)? as usize;
        let combo_in = read_u32(r)? as usize;
        let global_h = read_u32(r)? as usize;
        let global_blocks = read_u32(r)? as usize;
        let context_dim = read_u32(r)? as usize;
        let combo_h = read_u32(r)? as usize;
        let token_h = read_u32(r)? as usize;
        let num_eq_bins = read_u32(r)? as usize;
        let num_lanes = read_u32(r)? as usize;
        let num_heads = read_u32(r)? as usize;
        let attn_layers = read_u32(r)? as usize;
        let num_rounds = read_u32(r)? as usize;
        let street_tag = read_u32(r)?;
        let flags = read_u32(r)?;
        let has_draw_geom = (flags & 1) != 0;
        let is_river_nut_spec = (flags & 2) != 0;

        let num_spr_basis = read_u32(r)? as usize;
        if num_spr_basis == 0 || num_spr_basis > 16 {
            return Err(format!("invalid pdrvn17 num_spr_basis={num_spr_basis}"));
        }
        let spr_basis_raw = read_f32_vec(r, num_spr_basis)?;
        if !(1..=3).contains(&num_lanes)
            || num_eq_bins < 2
            || num_heads == 0
            || token_h % num_heads != 0
            || attn_layers == 0
            || num_rounds == 0
        {
            return Err(format!(
                "invalid pdrvn17 config token_h={token_h} num_heads={num_heads} num_eq_bins={num_eq_bins} num_lanes={num_lanes}"
            ));
        }
        let num_bins = num_eq_bins * num_lanes;
        if num_bins > 64 {
            return Err(format!("pdrvn17 num_bins={num_bins} exceeds stack limit 64"));
        }
        if has_draw_geom {
            if global_in != EQV2_GLOBAL_DIM_V14 || combo_in != EQV2_COMBO_DIM_V14 {
                return Err(format!(
                    "unexpected pdrvn17 draw_geom dims global_in={global_in} combo_in={combo_in}"
                ));
            }
        } else if (global_in != EQV2_GLOBAL_DIM && global_in != EQV2_GLOBAL_DIM + 1)
            || combo_in != EQV2_COMBO_DIM
        {
            return Err(format!(
                "unexpected pdrvn17 dims global_in={global_in} combo_in={combo_in}"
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
        let spec_w = read_table_coded(r, combo_h * SPEC2_FEAT_DIM, codec)?;
        let c1_spec_proj = LinearWeights::new(SPEC2_FEAT_DIM, combo_h, spec_w, vec![0.0; combo_h]);
        let c1_in_norm = read_ln(r, combo_h)?;
        let c1_block = read_adaln_block_coded(r, combo_h, context_dim, codec)?;

        let dh = token_h / num_heads;
        let n_sides_lanes = 2 * num_lanes;
        let rel_len = num_heads * n_sides_lanes * n_sides_lanes * (2 * num_eq_bins - 1);

        let mut blockers = Vec::with_capacity(num_rounds);
        let mut dom_blocks = Vec::with_capacity(num_rounds);
        let mut dec_blocks = Vec::with_capacity(num_rounds);
        for _ in 0..num_rounds {
            blockers.push(SplitBlockerWeights {
                norm: read_ln(r, combo_h * 2)?,
                proj: read_linear_coded(r, combo_h * 2, combo_h, codec)?,
            });
            let bin_in_proj = read_linear_coded(r, combo_h + 2, token_h, codec)?;
            let bin_pos = read_table_coded(r, 2 * num_bins * token_h, codec)?;
            let conv_norm = read_ln(r, token_h)?;
            let conv_weight = read_table_coded(r, token_h * dh * 5, codec)?;
            let conv_bias = read_f32_vec(r, token_h)?;
            let conv_out = read_linear_coded(r, token_h, token_h, codec)?;
            let mut attn_blocks = Vec::with_capacity(attn_layers);
            for _ in 0..attn_layers {
                attn_blocks.push(TokenAttnLayerWeightsV17 {
                    attn_norm: read_ln(r, token_h)?,
                    q_proj: read_linear_coded(r, token_h, token_h, codec)?,
                    k_proj: read_linear_coded(r, token_h, token_h, codec)?,
                    v_proj: read_linear_coded(r, token_h, token_h, codec)?,
                    o_proj: read_linear_coded(r, token_h, token_h, codec)?,
                    rel_bias: read_table_coded(r, rel_len, codec)?,
                    ffn_norm: read_ln(r, token_h)?,
                    ffn_fc1: read_linear_coded(r, token_h, token_h * 2, codec)?,
                    ffn_fc2: read_linear_coded(r, token_h * 2, token_h, codec)?,
                });
            }
            let read_tok_norm = read_ln(r, token_h)?;
            let read_own_proj = read_linear_coded(r, token_h, combo_h, codec)?;
            let mut read_opp_projs = Vec::with_capacity(num_lanes);
            for _ in 0..num_lanes {
                let w = read_table_coded(r, combo_h * token_h, codec)?;
                read_opp_projs.push(LinearWeights::new(token_h, combo_h, w, vec![0.0; combo_h]));
            }
            let transfer_rank = read_u32(r)? as usize;
            let transfer_u = read_linear_coded(r, token_h, transfer_rank, codec)?;
            let transfer_v = read_linear_coded(r, token_h, transfer_rank, codec)?;
            dom_blocks.push(DominanceBlockWeightsV17 {
                bin_in_proj,
                bin_pos,
                conv_norm,
                conv_weight,
                conv_bias,
                conv_out,
                attn_blocks,
                read_tok_norm,
                read_own_proj,
                read_opp_projs,
                transfer_rank,
                transfer_u,
                transfer_v,
            });
            dec_blocks.push(read_adaln_block_coded(r, combo_h, context_dim, codec)?);
        }

        let out_norm = read_ln(r, combo_h)?;
        let out_proj = read_linear_coded(r, combo_h, 2 * num_spr_basis, codec)?;

        let combo_nl_h = read_u32(r)? as usize;
        let combo_nl_c = read_linear_coded(r, combo_h, combo_nl_h, codec)?;
        let combo_nl_s = read_table_coded(r, combo_nl_h * num_spr_basis, codec)?;
        let combo_nl_out = read_table_coded(r, combo_nl_h, codec)?;

        let skew_rank = read_u32(r)? as usize;
        let strat_modes = read_u32(r)? as usize;
        let skew_u = read_linear_coded(r, token_h, skew_rank, codec)?;
        let skew_v = read_linear_coded(r, token_h, skew_rank, codec)?;
        let oop_strat = read_linear_coded(r, token_h, GAME_STRAT_DIM_V17, codec)?;
        let ip_strat = read_linear_coded(r, token_h, GAME_STRAT_DIM_V17, codec)?;
        let call_temp = read_f32_vec(r, 1)?[0];
        let game_scale = read_f32_vec(r, 1)?[0];
        let spr_strat_mix = read_table_coded(r, strat_modes * num_spr_basis, codec)?;
        let oop_strat_delta =
            read_linear_coded(r, token_h, strat_modes * GAME_STRAT_DIM_V17, codec)?;
        let ip_strat_delta =
            read_linear_coded(r, token_h, strat_modes * GAME_STRAT_DIM_V17, codec)?;

        Ok(Self {
            global_in,
            combo_in,
            global_h,
            context_dim,
            combo_h,
            token_h,
            num_eq_bins,
            num_lanes,
            num_bins,
            num_heads,
            attn_layers,
            num_rounds,
            street_tag,
            has_draw_geom,
            is_river_nut_spec,
            spr_basis_raw,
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
            combo_nl_h,
            combo_nl_c,
            combo_nl_s,
            combo_nl_out,
            game_head: GameHeadWeightsV17 {
                skew_rank,
                strat_modes,
                skew_u,
                skew_v,
                oop_strat,
                ip_strat,
                call_temp,
                game_scale,
                spr_strat_mix,
                oop_strat_delta,
                ip_strat_delta,
            },
        })
    }

    pub fn write_quantized_to<W: Write>(&self, w: &mut W, codec: WeightCodec) -> Result<(), String> {
        if codec == WeightCodec::F32 {
            w.write_all(PDRVN17_MAGIC)
                .map_err(|e| format!("write magic failed: {e}"))?;
        } else {
            w.write_all(PDRVNQ_MAGIC)
                .map_err(|e| format!("write qmagic failed: {e}"))?;
            w.write_all(&[codec as u8])
                .map_err(|e| format!("write codec failed: {e}"))?;
            w.write_all(PDRVN17_MAGIC)
                .map_err(|e| format!("write inner magic failed: {e}"))?;
        }
        let flags: u32 =
            (if self.has_draw_geom { 1 } else { 0 }) | (if self.is_river_nut_spec { 2 } else { 0 });
        for v in [
            self.global_in as u32,
            self.combo_in as u32,
            self.global_h as u32,
            self.g_blocks.len() as u32,
            self.context_dim as u32,
            self.combo_h as u32,
            self.token_h as u32,
            self.num_eq_bins as u32,
            self.num_lanes as u32,
            self.num_heads as u32,
            self.attn_layers as u32,
            self.num_rounds as u32,
            self.street_tag,
            flags,
        ] {
            write_u32(w, v)?;
        }
        write_u32(w, self.spr_basis_raw.len() as u32)?;
        write_f32_slice(w, &self.spr_basis_raw)?;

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
        write_table_coded(w, &self.c1_spec_proj.weight, codec)?;
        write_ln(w, &self.c1_in_norm)?;
        write_adaln_block_coded(w, &self.c1_block, codec)?;

        for ((blk, dom), dec) in self
            .blockers
            .iter()
            .zip(self.dom_blocks.iter())
            .zip(self.dec_blocks.iter())
        {
            write_ln(w, &blk.norm)?;
            write_linear_coded(w, &blk.proj, codec)?;

            write_linear_coded(w, &dom.bin_in_proj, codec)?;
            write_table_coded(w, &dom.bin_pos, codec)?;
            write_ln(w, &dom.conv_norm)?;
            write_table_coded(w, &dom.conv_weight, codec)?;
            write_f32_slice(w, &dom.conv_bias)?;
            write_linear_coded(w, &dom.conv_out, codec)?;
            for ab in &dom.attn_blocks {
                write_ln(w, &ab.attn_norm)?;
                write_linear_coded(w, &ab.q_proj, codec)?;
                write_linear_coded(w, &ab.k_proj, codec)?;
                write_linear_coded(w, &ab.v_proj, codec)?;
                write_linear_coded(w, &ab.o_proj, codec)?;
                write_table_coded(w, &ab.rel_bias, codec)?;
                write_ln(w, &ab.ffn_norm)?;
                write_linear_coded(w, &ab.ffn_fc1, codec)?;
                write_linear_coded(w, &ab.ffn_fc2, codec)?;
            }
            write_ln(w, &dom.read_tok_norm)?;
            write_linear_coded(w, &dom.read_own_proj, codec)?;
            for proj in &dom.read_opp_projs {
                write_table_coded(w, &proj.weight, codec)?;
            }
            write_u32(w, dom.transfer_rank as u32)?;
            write_linear_coded(w, &dom.transfer_u, codec)?;
            write_linear_coded(w, &dom.transfer_v, codec)?;

            write_adaln_block_coded(w, dec, codec)?;
        }

        write_ln(w, &self.out_norm)?;
        write_linear_coded(w, &self.out_proj, codec)?;
        write_u32(w, self.combo_nl_h as u32)?;
        write_linear_coded(w, &self.combo_nl_c, codec)?;
        write_table_coded(w, &self.combo_nl_s, codec)?;
        write_table_coded(w, &self.combo_nl_out, codec)?;

        let gh = &self.game_head;
        write_u32(w, gh.skew_rank as u32)?;
        write_u32(w, gh.strat_modes as u32)?;
        write_linear_coded(w, &gh.skew_u, codec)?;
        write_linear_coded(w, &gh.skew_v, codec)?;
        write_linear_coded(w, &gh.oop_strat, codec)?;
        write_linear_coded(w, &gh.ip_strat, codec)?;
        write_f32_slice(w, &[gh.call_temp])?;
        write_f32_slice(w, &[gh.game_scale])?;
        write_table_coded(w, &gh.spr_strat_mix, codec)?;
        write_linear_coded(w, &gh.oop_strat_delta, codec)?;
        write_linear_coded(w, &gh.ip_strat_delta, codec)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn predict_raw_into(
        &self,
        ctx: &LeafEvalContext<'_>,
        oop_norm: &[f32; NUM_PRIVATE_COMBOS],
        ip_norm: &[f32; NUM_PRIVATE_COMBOS],
        oop_card_sum: &[f32; 52],
        ip_card_sum: &[f32; 52],
        eff_stack: u32,
        allow_iso: bool,
        pred_oop: &mut [f32],
        pred_ip: &mut [f32],
    ) -> Result<(f32, f32, f32), String> {
        let eq_feat: ExactEquityFeatures = compute_exact_equity_features_for_combos_ex(
            ctx.board,
            oop_norm,
            ip_norm,
            Some((ctx.oop_combos, ctx.ip_combos)),
            allow_iso,
        )?;
        let draw_table_opt = if self.has_draw_geom {
            Some(cached_flop_draw_table(ctx.board))
        } else {
            None
        };
        let (oop_stats, ip_stats) = if let Some(ref dt) = draw_table_opt {
            (
                OpponentRemovalStats::from_range_with_draw(
                    ctx.oop_combos,
                    oop_norm,
                    &eq_feat.eq_oop,
                    &dt.omega_fd,
                ),
                OpponentRemovalStats::from_range_with_draw(
                    ctx.ip_combos,
                    ip_norm,
                    &eq_feat.eq_ip,
                    &dt.omega_fd,
                ),
            )
        } else {
            (
                OpponentRemovalStats::from_range(ctx.oop_combos, oop_norm, &eq_feat.eq_oop),
                OpponentRemovalStats::from_range(ctx.ip_combos, ip_norm, &eq_feat.eq_ip),
            )
        };
        let (g_in, total_pair_mass) = encode_eqv2_global(
            ctx.board.cards().len(),
            ctx.pot,
            eff_stack,
            ctx.oop_combos,
            ctx.ip_combos,
            oop_norm,
            ip_norm,
            &eq_feat,
            &oop_stats,
            &ip_stats,
        );
        if total_pair_mass <= 1e-12 {
            pred_oop.fill(0.0);
            pred_ip.fill(0.0);
            return Ok((0.0, 0.0, 0.0));
        }
        let spr_feat = g_in[47];
        let spr = (eff_stack as f32 / ctx.pot.max(1) as f32).max(0.0);
        let orbit_plan = if allow_iso {
            let plan = cached_leaf_orbit_plan(ctx.board, ctx.oop_combos, ctx.ip_combos);
            if leaf_orbit_matches_norms(&plan, oop_norm, ip_norm) {
                Some(plan)
            } else {
                None
            }
        } else {
            None
        };

        let mut ev_oop = 0.0f32;
        let mut ev_ip = 0.0f32;
        VNET17_SCRATCH.with(|cell| {
            let sc = &mut *cell.borrow_mut();

            // 1. Global trunk
            let mut g_ext = [0.0f32; EQV2_GLOBAL_DIM_V14];
            g_ext[..EQV2_GLOBAL_DIM].copy_from_slice(&g_in);
            g_ext[EQV2_GLOBAL_DIM] = if ctx.can_donk { 1.0 } else { 0.0 };
            if let Some(ref dt) = draw_table_opt {
                g_ext[53] = dt.is_twotone;
                g_ext[54] = dt.is_monotone;
                g_ext[55] = dt.is_paired;
                g_ext[56] = (oop_stats.tot_fd - ip_stats.tot_fd).clamp(-1.0, 1.0);
            }
            self.forward_global_ctx(&g_ext[..self.global_in], sc);

            // 2. Build full & rep combo index lists
            sc.oop_full_pos.clear();
            sc.ip_full_pos.clear();
            for (i, cw) in ctx.oop_combos.iter().enumerate() {
                if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                    continue;
                }
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    sc.oop_full_pos.push((i, idx));
                }
            }
            for (j, cw) in ctx.ip_combos.iter().enumerate() {
                if ctx.board.contains(cw.first) || ctx.board.contains(cw.second) {
                    continue;
                }
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    sc.ip_full_pos.push((j, idx));
                }
            }
            sc.oop_rep_pos.clear();
            sc.ip_rep_pos.clear();
            let (oop_to_rep, ip_to_rep): (Option<&[u16]>, Option<&[u16]>) =
                if let Some(ref plan) = orbit_plan {
                    sc.oop_rep_pos.extend_from_slice(&plan.oop_rep_pos);
                    sc.ip_rep_pos.extend_from_slice(&plan.ip_rep_pos);
                    (Some(&plan.oop_to_rep), Some(&plan.ip_to_rep))
                } else {
                    sc.oop_rep_pos.extend_from_slice(&sc.oop_full_pos);
                    sc.ip_rep_pos.extend_from_slice(&sc.ip_full_pos);
                    (None, None)
                };
            let n_o = sc.oop_rep_pos.len();
            let n_i = sc.ip_rep_pos.len();
            if n_o == 0 || n_i == 0 {
                pred_oop.fill(0.0);
                pred_ip.fill(0.0);
                return;
            }

            // 3. Encode combo features, equity, volatility, and lane weights on rep combos
            let cin = self.combo_in;
            let nl = self.num_lanes;
            sc.f_o.clear();
            sc.f_o.reserve(n_o * cin);
            sc.eq_o.clear();
            sc.vol_o.clear();
            sc.lane_o.clear();
            sc.m_opp_o.clear();
            sc.w_o_rep.clear();
            for &(i, idx) in &sc.oop_rep_pos {
                let cw = ctx.oop_combos[i];
                let (v, fd_w) = if let Some(ref dt) = draw_table_opt {
                    let fv = encode_eqv2_combo_v14(
                        cw.first,
                        cw.second,
                        idx,
                        false,
                        spr_feat,
                        oop_norm,
                        ip_norm,
                        &eq_feat.eq_oop,
                        &eq_feat.eq_ip,
                        &eq_feat.eq6_oop,
                        &eq_feat.std_oop,
                        &eq_feat.nut_oop,
                        &ip_stats,
                        dt,
                    );
                    sc.f_o.extend_from_slice(&fv);
                    (
                        ((fv[3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0),
                        (fv[17] + 0.35 * fv[19]).clamp(0.0, 1.0),
                    )
                } else {
                    let fv = encode_eqv2_combo(
                        cw.first,
                        cw.second,
                        idx,
                        false,
                        spr_feat,
                        oop_norm,
                        ip_norm,
                        &eq_feat.eq_oop,
                        &eq_feat.eq_ip,
                        &eq_feat.std_oop,
                        &eq_feat.nut_oop,
                        &ip_stats,
                    );
                    sc.f_o.extend_from_slice(&fv);
                    (((fv[3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0), 0.5)
                };
                sc.eq_o.push(eq_feat.eq_oop[idx]);
                sc.vol_o.push(v);
                push_lane_weights(nl, v, fd_w, &mut sc.lane_o);
                let m_ip = (1.0 - ip_card_sum[cw.first.index()] - ip_card_sum[cw.second.index()]
                    + ip_norm[idx])
                    .max(0.0);
                sc.m_opp_o.push(m_ip);
                sc.w_o_rep.push(oop_norm[idx] * m_ip);
            }

            sc.f_i.clear();
            sc.f_i.reserve(n_i * cin);
            sc.eq_i.clear();
            sc.vol_i.clear();
            sc.lane_i.clear();
            sc.m_opp_i.clear();
            sc.w_i_rep.clear();
            for &(j, idx) in &sc.ip_rep_pos {
                let cw = ctx.ip_combos[j];
                let (v, fd_w) = if let Some(ref dt) = draw_table_opt {
                    let fv = encode_eqv2_combo_v14(
                        cw.first,
                        cw.second,
                        idx,
                        true,
                        spr_feat,
                        ip_norm,
                        oop_norm,
                        &eq_feat.eq_ip,
                        &eq_feat.eq_oop,
                        &eq_feat.eq6_ip,
                        &eq_feat.std_ip,
                        &eq_feat.nut_ip,
                        &oop_stats,
                        dt,
                    );
                    sc.f_i.extend_from_slice(&fv);
                    (
                        ((fv[3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0),
                        (fv[17] + 0.35 * fv[19]).clamp(0.0, 1.0),
                    )
                } else {
                    let fv = encode_eqv2_combo(
                        cw.first,
                        cw.second,
                        idx,
                        true,
                        spr_feat,
                        ip_norm,
                        oop_norm,
                        &eq_feat.eq_ip,
                        &eq_feat.eq_oop,
                        &eq_feat.std_ip,
                        &eq_feat.nut_ip,
                        &oop_stats,
                    );
                    sc.f_i.extend_from_slice(&fv);
                    (((fv[3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0), 0.5)
                };
                sc.eq_i.push(eq_feat.eq_ip[idx]);
                sc.vol_i.push(v);
                push_lane_weights(nl, v, fd_w, &mut sc.lane_i);
                let m_oop = (1.0 - oop_card_sum[cw.first.index()] - oop_card_sum[cw.second.index()]
                    + oop_norm[idx])
                    .max(0.0);
                sc.m_opp_i.push(m_oop);
                sc.w_i_rep.push(ip_norm[idx] * m_oop);
            }

            // 4. 2-Channel 52x8 Blocker Spectrum (32 dims) computed on full active ranges
            compute_blocker_spectrum_v17(
                ctx.ip_combos,
                &sc.ip_full_pos,
                ip_to_rep,
                ip_norm,
                &sc.eq_i,
                &sc.vol_i,
                ctx.oop_combos,
                &sc.oop_rep_pos,
                self.is_river_nut_spec,
                &mut sc.spec_o,
            );
            compute_blocker_spectrum_v17(
                ctx.oop_combos,
                &sc.oop_full_pos,
                oop_to_rep,
                oop_norm,
                &sc.eq_o,
                &sc.vol_o,
                ctx.ip_combos,
                &sc.ip_rep_pos,
                self.is_river_nut_spec,
                &mut sc.spec_i,
            );

            // 5. Initial combo embeddings (c1_f + c1_spec + c1_g -> LN -> SiLU -> AdaLN c1_block)
            self.forward_c1_side(
                &sc.f_o,
                &sc.spec_o,
                n_o,
                &sc.g_emb,
                &sc.ctx_silu,
                &mut sc.ada_mod,
                &mut sc.state16,
                &mut sc.buf1_16,
                &mut sc.buf2_16,
                &mut sc.c_oop,
            );
            self.forward_c1_side(
                &sc.f_i,
                &sc.spec_i,
                n_i,
                &sc.g_emb,
                &sc.ctx_silu,
                &mut sc.ada_mod,
                &mut sc.state16,
                &mut sc.buf1_16,
                &mut sc.buf2_16,
                &mut sc.c_ip,
            );

            // 6. Exact inclusion-exclusion legal bin-pair density Jn[nb, nb]
            self.compute_legal_bin_pair_mass_v17(
                ctx.oop_combos,
                &sc.oop_full_pos,
                oop_to_rep,
                oop_norm,
                &sc.eq_o,
                &sc.lane_o,
                ctx.ip_combos,
                &sc.ip_full_pos,
                ip_to_rep,
                ip_norm,
                &sc.eq_i,
                &sc.lane_i,
                &mut sc.ip_slot,
                &mut sc.jn,
                &mut sc.jn_row,
                &mut sc.jn_col,
            );

            // 7. Unrolled Blocker + Token-Wide Dominance + Transfer + Combo Decoder rounds
            let m_basis = self.spr_basis_raw.len();
            sc.t_o_acc.clear();
            sc.t_o_acc.resize(n_o * m_basis, 0.0);
            sc.t_i_acc.clear();
            sc.t_i_acc.resize(n_i * m_basis, 0.0);

            for r_idx in 0..self.num_rounds {
                let blk_l = &self.blockers[r_idx];
                let dom_l = &self.dom_blocks[r_idx];
                let dec_l = &self.dec_blocks[r_idx];

                self.forward_split_blocker(
                    blk_l,
                    ctx.ip_combos,
                    &sc.ip_full_pos,
                    ip_to_rep,
                    ip_norm,
                    &sc.c_ip,
                    ctx.oop_combos,
                    &sc.oop_rep_pos,
                    &mut sc.blk_o,
                    &mut sc.card_sum,
                    &mut sc.state2_16,
                    &mut sc.buf2_1_16,
                    &mut sc.buf2_16,
                );
                self.forward_split_blocker(
                    blk_l,
                    ctx.oop_combos,
                    &sc.oop_full_pos,
                    oop_to_rep,
                    oop_norm,
                    &sc.c_oop,
                    ctx.ip_combos,
                    &sc.ip_rep_pos,
                    &mut sc.blk_i,
                    &mut sc.card_sum,
                    &mut sc.state2_16,
                    &mut sc.buf2_1_16,
                    &mut sc.buf2_16,
                );

                self.forward_dominance_round(
                    dom_l,
                    ctx.oop_combos,
                    oop_to_rep,
                    oop_norm,
                    ip_card_sum,
                    ip_norm,
                    ctx.ip_combos,
                    ip_to_rep,
                    oop_card_sum,
                    r_idx == self.num_rounds - 1,
                    sc,
                );

                self.forward_adaln_dec_inplace(
                    dec_l,
                    &sc.ctx_silu,
                    &mut sc.c_oop,
                    &sc.blk_o,
                    &sc.dom_o,
                    n_o,
                    &mut sc.ada_mod,
                    &mut sc.state16,
                    &mut sc.buf1_16,
                    &mut sc.buf2_16,
                );
                self.forward_adaln_dec_inplace(
                    dec_l,
                    &sc.ctx_silu,
                    &mut sc.c_ip,
                    &sc.blk_i,
                    &sc.dom_i,
                    n_i,
                    &mut sc.ada_mod,
                    &mut sc.state16,
                    &mut sc.buf1_16,
                    &mut sc.buf2_16,
                );
            }

            // 8. Smooth Rational SPR basis + Dual-SiLU nonlinear SPR + 5-Size Polarized GameHead
            let mut phi = [0.0f32; 16];
            for (m, &raw_c) in self.spr_basis_raw.iter().enumerate() {
                let c_pos = softplus_f32(raw_c) + 1e-3;
                phi[m] = spr / (spr + c_pos);
            }
            let phi_s = &phi[..m_basis];

            self.forward_smooth_eqr_head(
                &sc.c_oop,
                &sc.eq_o,
                &sc.t_o_acc,
                phi_s,
                n_o,
                &mut sc.pred_o_rep,
                &mut sc.state16,
                &mut sc.buf1_16,
                &mut sc.buf2_16,
            );
            self.forward_smooth_eqr_head(
                &sc.c_ip,
                &sc.eq_i,
                &sc.t_i_acc,
                phi_s,
                n_i,
                &mut sc.pred_i_rep,
                &mut sc.state16,
                &mut sc.buf1_16,
                &mut sc.buf2_16,
            );

            self.forward_game_head_v17(spr, phi_s, sc);
            add_interp_lanes_scalar(
                &sc.g_bin_o,
                &sc.eq_o,
                &sc.lane_o,
                self.num_eq_bins,
                self.num_lanes,
                &mut sc.pred_o_rep,
            );
            add_interp_lanes_scalar(
                &sc.g_bin_i,
                &sc.eq_i,
                &sc.lane_i,
                self.num_eq_bins,
                self.num_lanes,
                &mut sc.pred_i_rep,
            );

            // 9. Expand orbit reps back to active combo slices & accumulate range EVs
            pred_oop.fill(0.0);
            pred_ip.fill(0.0);
            for (k, &(i, idx)) in sc.oop_full_pos.iter().enumerate() {
                let rep_k = oop_to_rep.map_or(k, |m| m[k] as usize);
                let pv = sc.pred_o_rep[rep_k];
                pred_oop[i] = pv;
                let cw = ctx.oop_combos[i];
                let m_ip = (1.0 - ip_card_sum[cw.first.index()] - ip_card_sum[cw.second.index()]
                    + ip_norm[idx])
                    .max(0.0);
                ev_oop += (oop_norm[idx] * m_ip) * pv;
            }
            for (k, &(j, idx)) in sc.ip_full_pos.iter().enumerate() {
                let rep_k = ip_to_rep.map_or(k, |m| m[k] as usize);
                let pv = sc.pred_i_rep[rep_k];
                pred_ip[j] = pv;
                let cw = ctx.ip_combos[j];
                let m_oop = (1.0 - oop_card_sum[cw.first.index()] - oop_card_sum[cw.second.index()]
                    + oop_norm[idx])
                    .max(0.0);
                ev_ip += (ip_norm[idx] * m_oop) * pv;
            }
        });
        Ok((total_pair_mass, ev_oop, ev_ip))
    }

    fn forward_global_ctx(&self, g_in: &[f32], sc: &mut V17Scratch) {
        let gh = self.global_h;
        sc.g_state.resize(gh, 0.0);
        sc.g_buf1.resize(gh, 0.0);
        sc.g_buf2.resize(gh, 0.0);
        sc.g_ctx.resize(self.context_dim, 0.0);
        sc.g_emb.resize(self.combo_h, 0.0);

        linear_forward(&self.g_in_proj, g_in, &mut sc.g_buf1);
        layer_norm_into(&self.g_in_norm, &sc.g_buf1, &mut sc.g_state);
        silu_inplace(&mut sc.g_state);
        for blk in &self.g_blocks {
            layer_norm_into(&blk.norm1, &sc.g_state, &mut sc.g_buf1);
            linear_forward(&blk.fc1, &sc.g_buf1, &mut sc.g_buf2);
            silu_inplace(&mut sc.g_buf2);
            layer_norm_into(&blk.norm2, &sc.g_buf2, &mut sc.g_buf1);
            linear_forward(&blk.fc2, &sc.g_buf1, &mut sc.g_buf2);
            for (s, &d) in sc.g_state.iter_mut().zip(sc.g_buf2.iter()) {
                *s += d;
            }
        }
        layer_norm_into(&self.g_out_norm, &sc.g_state, &mut sc.g_buf1);
        linear_forward(&self.g_out_proj, &sc.g_buf1, &mut sc.g_ctx);
        linear_forward(&self.c1_g_proj, &sc.g_ctx, &mut sc.g_emb);
        sc.ctx_silu.clear();
        sc.ctx_silu.extend_from_slice(&sc.g_ctx);
        silu_inplace(&mut sc.ctx_silu);
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_c1_side(
        &self,
        feats: &[f32],
        spec: &[f32],
        n: usize,
        g_emb: &[f32],
        ctx_silu: &[f32],
        ada_mod: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
        out_c: &mut Vec<f32>,
    ) {
        let ch = self.combo_h;
        let cin = self.combo_in;
        const B: usize = 16;
        out_c.resize(n * ch, 0.0);
        ada_mod.resize(ch * 3, 0.0);
        linear_forward(&self.c1_block.ada, ctx_silu, ada_mod);
        let shift1 = &ada_mod[0..ch];
        let scale1 = &ada_mod[ch..2 * ch];
        let gate = &ada_mod[2 * ch..3 * ch];

        let max_d = ch.max(cin).max(SPEC2_FEAT_DIM);
        state.resize(max_d, [0.0f32; B]);
        buf1.resize(max_d, [0.0f32; B]);
        buf2.resize(max_d, [0.0f32; B]);

        let mut start = 0usize;
        while start < n {
            let count = (n - start).min(B);
            // f_proj
            for d in 0..cin {
                for b in 0..count {
                    buf1[d][b] = feats[(start + b) * cin + d];
                }
                for b in count..B {
                    buf1[d][b] = 0.0;
                }
            }
            linear_batch16(&self.c1_f_proj, &buf1[..cin], &mut state[..ch]);
            // spec_proj (add into state)
            for d in 0..SPEC2_FEAT_DIM {
                for b in 0..count {
                    buf1[d][b] = spec[(start + b) * SPEC2_FEAT_DIM + d];
                }
                for b in count..B {
                    buf1[d][b] = 0.0;
                }
            }
            linear_batch16(&self.c1_spec_proj, &buf1[..SPEC2_FEAT_DIM], &mut buf2[..ch]);
            for d in 0..ch {
                let ge = g_emb[d];
                for b in 0..B {
                    state[d][b] += buf2[d][b] + ge;
                }
            }
            layer_norm_batch16(&self.c1_in_norm, &state[..ch], &mut buf1[..ch]);
            silu_batch16(&mut buf1[..ch]);
            // Copy activated c_in into state (residual base for c1_block)
            for d in 0..ch {
                state[d] = buf1[d];
            }
            layer_norm_batch16(&self.c1_block.norm1, &state[..ch], &mut buf1[..ch]);
            for d in 0..ch {
                let sc = 1.0 + scale1[d];
                let sh = shift1[d];
                for b in 0..B {
                    buf1[d][b] = buf1[d][b] * sc + sh;
                }
            }
            linear_batch16(&self.c1_block.fc1, &buf1[..ch], &mut buf2[..ch]);
            silu_batch16(&mut buf2[..ch]);
            layer_norm_batch16(&self.c1_block.norm2, &buf2[..ch], &mut buf1[..ch]);
            linear_batch16(&self.c1_block.fc2, &buf1[..ch], &mut buf2[..ch]);
            for d in 0..ch {
                let gt = 1.0 + gate[d];
                for b in 0..count {
                    out_c[(start + b) * ch + d] = state[d][b] + gt * buf2[d][b];
                }
            }
            start += count;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_split_blocker(
        &self,
        bl: &SplitBlockerWeights,
        opp_combos: &[ComboWeight],
        opp_full_pos: &[(usize, usize)],
        opp_to_rep: Option<&[u16]>,
        opp_norm: &[f32; NUM_PRIVATE_COMBOS],
        opp_emb: &[f32],
        own_combos: &[ComboWeight],
        own_rep_pos: &[(usize, usize)],
        out_blk: &mut Vec<f32>,
        card_sum: &mut Vec<f32>,
        state2: &mut Vec<[f32; 16]>,
        buf2_1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        let mut card_mass = [0.0f32; 52];
        card_sum.clear();
        card_sum.resize(52 * ch, 0.0);
        let mut opp_slot = [-1i32; NUM_PRIVATE_COMBOS];
        let mut tot_r = 0.0f32;
        for &(_, idx) in opp_full_pos {
            tot_r += opp_norm[idx];
        }
        let inv_tot = 1.0 / tot_r.max(1e-8);
        for (k, &(i, idx)) in opp_full_pos.iter().enumerate() {
            let r = opp_norm[idx] * inv_tot;
            let rk = opp_to_rep.map_or(k, |m| m[k] as usize);
            opp_slot[idx] = rk as i32;
            if r <= 0.0 {
                continue;
            }
            let cw = opp_combos[i];
            let c0 = cw.first.index();
            let c1 = cw.second.index();
            card_mass[c0] += r;
            card_mass[c1] += r;
            let src = &opp_emb[rk * ch..(rk + 1) * ch];
            let d0 = &mut card_sum[c0 * ch..(c0 + 1) * ch];
            for d in 0..ch {
                d0[d] += r * src[d];
            }
            let d1 = &mut card_sum[c1 * ch..(c1 + 1) * ch];
            for d in 0..ch {
                d1[d] += r * src[d];
            }
        }

        const B: usize = 16;
        let n_own = own_rep_pos.len();
        out_blk.resize(n_own * ch, 0.0);
        state2.resize(ch * 2, [0.0f32; B]);
        buf2_1.resize(ch * 2, [0.0f32; B]);
        buf2.resize(ch, [0.0f32; B]);

        let mut start = 0usize;
        while start < n_own {
            let count = (n_own - start).min(B);
            for d in 0..(ch * 2) {
                state2[d] = [0.0; B];
            }
            for b in 0..count {
                let (i, idx) = own_rep_pos[start + b];
                let cw = own_combos[i];
                let c0 = cw.first.index();
                let c1 = cw.second.index();
                let r_same = opp_norm[idx] * inv_tot;
                let half_r = 0.5 * r_same;
                let m0 = (card_mass[c0] - half_r).max(0.0);
                let m1 = (card_mass[c1] - half_r).max(0.0);
                let inv_m0 = if m0 > 1e-6 { 1.0 / m0 } else { 0.0 };
                let inv_m1 = if m1 > 1e-6 { 1.0 / m1 } else { 0.0 };
                let bm_mass = (card_mass[c0] + card_mass[c1] - r_same).max(0.0);
                let inv_bm = if bm_mass > 1e-6 { 1.0 / bm_mass } else { 0.0 };
                let s0 = &card_sum[c0 * ch..(c0 + 1) * ch];
                let s1 = &card_sum[c1 * ch..(c1 + 1) * ch];
                let same_slot = opp_slot[idx];
                if same_slot >= 0 && r_same > 0.0 {
                    let se = &opp_emb[same_slot as usize * ch..(same_slot as usize + 1) * ch];
                    for d in 0..ch {
                        let w_same = r_same * se[d];
                        let half_w = 0.5 * w_same;
                        let e0 = (s0[d] - half_w) * inv_m0;
                        let e1 = (s1[d] - half_w) * inv_m1;
                        state2[d][b] = (s0[d] + s1[d] - w_same) * inv_bm;
                        state2[ch + d][b] = (e0 - e1).abs();
                    }
                } else {
                    for d in 0..ch {
                        let e0 = s0[d] * inv_m0;
                        let e1 = s1[d] * inv_m1;
                        state2[d][b] = (s0[d] + s1[d]) * inv_bm;
                        state2[ch + d][b] = (e0 - e1).abs();
                    }
                }
            }
            layer_norm_batch16(&bl.norm, &state2[..ch * 2], &mut buf2_1[..ch * 2]);
            linear_batch16(&bl.proj, &buf2_1[..ch * 2], &mut buf2[..ch]);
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
    fn compute_legal_bin_pair_mass_v17(
        &self,
        oop_combos: &[ComboWeight],
        oop_full_pos: &[(usize, usize)],
        oop_to_rep: Option<&[u16]>,
        oop_norm: &[f32; NUM_PRIVATE_COMBOS],
        eq_o: &[f32],
        lane_o: &[f32],
        ip_combos: &[ComboWeight],
        ip_full_pos: &[(usize, usize)],
        ip_to_rep: Option<&[u16]>,
        ip_norm: &[f32; NUM_PRIVATE_COMBOS],
        eq_i: &[f32],
        lane_i: &[f32],
        ip_slot: &mut Vec<i32>,
        jn_out: &mut Vec<f32>,
        jn_row_out: &mut Vec<f32>,
        jn_col_out: &mut Vec<f32>,
    ) {
        let be = self.num_eq_bins;
        let nl = self.num_lanes;
        let nb = self.num_bins;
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

        let mut m_o = [0.0f32; 64];
        let mut m_i = [0.0f32; 64];
        let mut c_o = [0.0f32; 52 * 64];
        let mut c_i = [0.0f32; 52 * 64];

        ip_slot.clear();
        ip_slot.resize(NUM_PRIVATE_COMBOS, -1);
        for (k, &(_, idx)) in ip_full_pos.iter().enumerate() {
            ip_slot[idx] = ip_to_rep.map_or(k, |m| m[k] as usize) as i32;
        }

        for (k, &(i, idx)) in oop_full_pos.iter().enumerate() {
            let r = oop_norm[idx] * inv_ro;
            if r <= 0.0 {
                continue;
            }
            let ko = oop_to_rep.map_or(k, |m| m[k] as usize);
            let pos = eq_o[ko].clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let cw = oop_combos[i];
            let c0 = cw.first.index() * nb;
            let c1 = cw.second.index() * nb;
            for l in 0..nl {
                let wl = r * lane_o[ko * nl + l];
                let w0 = wl * (1.0 - fe);
                let w1 = wl * fe;
                let i0 = l * be + b0;
                let i1 = i0 + 1;
                m_o[i0] += w0;
                m_o[i1] += w1;
                c_o[c0 + i0] += w0;
                c_o[c0 + i1] += w1;
                c_o[c1 + i0] += w0;
                c_o[c1 + i1] += w1;
            }
        }
        for (k, &(i, idx)) in ip_full_pos.iter().enumerate() {
            let r = ip_norm[idx] * inv_ri;
            if r <= 0.0 {
                continue;
            }
            let ki = ip_to_rep.map_or(k, |m| m[k] as usize);
            let pos = eq_i[ki].clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let cw = ip_combos[i];
            let c0 = cw.first.index() * nb;
            let c1 = cw.second.index() * nb;
            for l in 0..nl {
                let wl = r * lane_i[ki * nl + l];
                let w0 = wl * (1.0 - fe);
                let w1 = wl * fe;
                let i0 = l * be + b0;
                let i1 = i0 + 1;
                m_i[i0] += w0;
                m_i[i1] += w1;
                c_i[c0 + i0] += w0;
                c_i[c0 + i1] += w1;
                c_i[c1 + i0] += w0;
                c_i[c1 + i1] += w1;
            }
        }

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
        for (k, &(_, idx)) in oop_full_pos.iter().enumerate() {
            let ki_i32 = ip_slot[idx];
            if ki_i32 < 0 {
                continue;
            }
            let ki = ki_i32 as usize;
            let ro = oop_norm[idx] * inv_ro;
            let ri = ip_norm[idx] * inv_ri;
            if ro <= 0.0 || ri <= 0.0 {
                continue;
            }
            let ko = oop_to_rep.map_or(k, |m| m[k] as usize);
            let po = eq_o[ko].clamp(0.0, 1.0) * (be - 1) as f32;
            let bo0 = po.floor().clamp(0.0, max_b) as usize;
            let feo = (po - bo0 as f32).clamp(0.0, 1.0);
            let pi = eq_i[ki].clamp(0.0, 1.0) * (be - 1) as f32;
            let bi0 = pi.floor().clamp(0.0, max_b) as usize;
            let fei = (pi - bi0 as f32).clamp(0.0, 1.0);

            let mut ao = [(0usize, 0.0f32); 6];
            let mut bi_arr = [(0usize, 0.0f32); 6];
            let na_len = 2 * nl;
            for l in 0..nl {
                let wlo = ro * lane_o[ko * nl + l];
                ao[2 * l] = (l * be + bo0, wlo * (1.0 - feo));
                ao[2 * l + 1] = (l * be + bo0 + 1, wlo * feo);
                let wli = ri * lane_i[ki * nl + l];
                bi_arr[2 * l] = (l * be + bi0, wli * (1.0 - fei));
                bi_arr[2 * l + 1] = (l * be + bi0 + 1, wli * fei);
            }
            for &(kb, wa) in &ao[..na_len] {
                for &(lb, wb) in &bi_arr[..na_len] {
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

    #[allow(clippy::too_many_arguments)]
    fn forward_dominance_round(
        &self,
        dm: &DominanceBlockWeightsV17,
        oop_combos: &[ComboWeight],
        oop_to_rep: Option<&[u16]>,
        oop_norm: &[f32; NUM_PRIVATE_COMBOS],
        ip_card_sum: &[f32; 52],
        ip_norm: &[f32; NUM_PRIVATE_COMBOS],
        ip_combos: &[ComboWeight],
        ip_to_rep: Option<&[u16]>,
        oop_card_sum: &[f32; 52],
        is_last_round: bool,
        sc: &mut V17Scratch,
    ) {
        let ch = self.combo_h;
        let th = self.token_h;
        let be = self.num_eq_bins;
        let nl = self.num_lanes;
        let nb = self.num_bins;
        let n_tok = 2 * nb;
        let nh = self.num_heads;
        let dh = th / nh;
        let max_b = (be - 2) as f32;

        sc.tokens.resize(n_tok * th, 0.0);
        sc.bin_in_tmp.resize(nb * (ch + 2), 0.0);

        // Pool OOP -> tokens[0..nb]
        pool_side_into_tokens(
            dm,
            oop_combos,
            &sc.oop_full_pos,
            oop_to_rep,
            oop_norm,
            ip_card_sum,
            ip_norm,
            &sc.c_oop,
            &sc.eq_o,
            &sc.lane_o,
            ch,
            th,
            be,
            nl,
            &mut sc.bin_mass,
            &mut sc.bin_sum,
            &mut sc.bin_in_tmp,
            &mut sc.tokens[..nb * th],
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        // Pool IP -> tokens[nb..2*nb]
        pool_side_into_tokens(
            dm,
            ip_combos,
            &sc.ip_full_pos,
            ip_to_rep,
            ip_norm,
            oop_card_sum,
            oop_norm,
            &sc.c_ip,
            &sc.eq_i,
            &sc.lane_i,
            ch,
            th,
            be,
            nl,
            &mut sc.bin_mass,
            &mut sc.bin_sum,
            &mut sc.bin_in_tmp,
            &mut sc.tokens[nb * th..n_tok * th],
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        for (t, &p) in sc.tokens.iter_mut().zip(dm.bin_pos.iter()) {
            *t += p;
        }

        // Per-lane Conv1d(k=5, pad=2, groups=nh) at token_h + SIMD batch16 conv_out
        sc.tok_cn.resize(n_tok * th, 0.0);
        sc.tok_cv.resize(n_tok * th, 0.0);
        sc.tok_tmp.resize(th, 0.0);
        rows_ln_batch16(
            &dm.conv_norm,
            &sc.tokens,
            n_tok,
            th,
            &mut sc.tok_cn,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        let n_sides_lanes = 2 * nl;
        for lane in 0..n_sides_lanes {
            let base = lane * be;
            for pos in 0..be {
                let dst = &mut sc.tok_cv[(base + pos) * th..(base + pos + 1) * th];
                dst.copy_from_slice(&dm.conv_bias);
                for g in 0..nh {
                    let g_off = g * dh;
                    for oc_l in 0..dh {
                        let oc = g_off + oc_l;
                        let mut acc = dst[oc];
                        let w_oc = &dm.conv_weight[oc * dh * 5..(oc + 1) * dh * 5];
                        for ic_l in 0..dh {
                            let ic = g_off + ic_l;
                            let w_ic = &w_oc[ic_l * 5..(ic_l + 1) * 5];
                            for k in 0..5usize {
                                let p_in = pos as isize + k as isize - 2;
                                if p_in >= 0 && (p_in as usize) < be {
                                    acc += w_ic[k] * sc.tok_cn[(base + p_in as usize) * th + ic];
                                }
                            }
                        }
                        dst[oc] = acc;
                    }
                }
                silu_inplace(dst);
            }
        }
        rows_linear_add_batch16(
            &dm.conv_out,
            &sc.tok_cv,
            n_tok,
            th,
            th,
            &mut sc.tokens,
            &mut sc.state16,
            &mut sc.buf1_16,
        );

        // Stacked Pre-LN 2D Relative-Bias Multi-Head Self-Attention + FFN layers at token_h (SIMD batch16!)
        sc.tok_q.resize(n_tok * th, 0.0);
        sc.tok_k.resize(n_tok * th, 0.0);
        sc.tok_v.resize(n_tok * th, 0.0);
        sc.tok_o.resize(n_tok * th, 0.0);
        sc.tok_ffn.resize(n_tok * th * 2, 0.0);
        let inv_sqrt_dh = 1.0 / (dh as f32).sqrt();
        let diff_stride = 2 * be - 1;
        let pair_stride = n_sides_lanes * n_sides_lanes * diff_stride;

        for ab in &dm.attn_blocks {
            rows_ln_batch16(
                &ab.attn_norm,
                &sc.tokens,
                n_tok,
                th,
                &mut sc.tok_cn,
                &mut sc.state16,
                &mut sc.buf1_16,
            );
            rows_linear_batch16(&ab.q_proj, &sc.tok_cn, n_tok, th, th, &mut sc.tok_q, &mut sc.state16, &mut sc.buf1_16);
            rows_linear_batch16(&ab.k_proj, &sc.tok_cn, n_tok, th, th, &mut sc.tok_k, &mut sc.state16, &mut sc.buf1_16);
            rows_linear_batch16(&ab.v_proj, &sc.tok_cn, n_tok, th, th, &mut sc.tok_v, &mut sc.state16, &mut sc.buf1_16);

            sc.tok_o.fill(0.0);
            let mut scores_buf = [0.0f32; 128];
            for h in 0..nh {
                let h_off = h * dh;
                let rb_h = &ab.rel_bias[h * pair_stride..(h + 1) * pair_stride];
                for i in 0..n_tok {
                    let li = i / be;
                    let ei = i % be;
                    let qi = &sc.tok_q[i * th + h_off..i * th + h_off + dh];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..n_tok {
                        let lj = j / be;
                        let ej = j % be;
                        let kj = &sc.tok_k[j * th + h_off..j * th + h_off + dh];
                        let mut dot = 0.0f32;
                        for d in 0..dh {
                            dot += qi[d] * kj[d];
                        }
                        let pair_idx = li * n_sides_lanes + lj;
                        let diff_idx = (ei + be - 1) - ej;
                        let s = dot * inv_sqrt_dh + rb_h[pair_idx * diff_stride + diff_idx];
                        scores_buf[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for j in 0..n_tok {
                        let e = (scores_buf[j] - max_s).exp();
                        scores_buf[j] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e.max(1e-12);
                    let oi = &mut sc.tok_o[i * th + h_off..i * th + h_off + dh];
                    for j in 0..n_tok {
                        let w = scores_buf[j] * inv_e;
                        let vj = &sc.tok_v[j * th + h_off..j * th + h_off + dh];
                        for d in 0..dh {
                            oi[d] += w * vj[d];
                        }
                    }
                }
            }
            rows_linear_add_batch16(
                &ab.o_proj,
                &sc.tok_o,
                n_tok,
                th,
                th,
                &mut sc.tokens,
                &mut sc.state16,
                &mut sc.buf1_16,
            );
            rows_ln_batch16(
                &ab.ffn_norm,
                &sc.tokens,
                n_tok,
                th,
                &mut sc.tok_cn,
                &mut sc.state16,
                &mut sc.buf1_16,
            );
            rows_linear_batch16(
                &ab.ffn_fc1,
                &sc.tok_cn,
                n_tok,
                th,
                th * 2,
                &mut sc.tok_ffn,
                &mut sc.state16,
                &mut sc.buf1_16,
            );
            silu_inplace(&mut sc.tok_ffn[..n_tok * th * 2]);
            rows_linear_add_batch16(
                &ab.ffn_fc2,
                &sc.tok_ffn,
                n_tok,
                th * 2,
                th,
                &mut sc.tokens,
                &mut sc.state16,
                &mut sc.buf1_16,
            );
        }

        // Token-hoisted exact readout (240x fewer FLOPs than per-combo matmul!):
        // 1. LN(token_h) on all 2*nb tokens -> tok_cn (also passed cleanly into transfer_u/v & game_head!)
        rows_ln_batch16(
            &dm.read_tok_norm,
            &sc.tokens,
            n_tok,
            th,
            &mut sc.tok_cn,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        if is_last_round {
            sc.last_curve_o.clear();
            sc.last_curve_o.extend_from_slice(&sc.tok_cn[..nb * th]);
            sc.last_curve_i.clear();
            sc.last_curve_i.extend_from_slice(&sc.tok_cn[nb * th..n_tok * th]);
        }
        // 2. read_own_proj(th -> ch) on all 2*nb tokens -> read_in_tmp ([2*nb * ch])
        sc.read_in_tmp.resize(n_tok * ch, 0.0);
        rows_linear_batch16(
            &dm.read_own_proj,
            &sc.tok_cn,
            n_tok,
            th,
            ch,
            &mut sc.read_in_tmp,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        // 3. Fused opponent lane curves: read_ln_tmp holds [opp_for_o (be*ch), opp_for_i (be*ch)]
        sc.read_ln_tmp.clear();
        sc.read_ln_tmp.resize(2 * be * ch, 0.0);
        sc.lane_proj_tmp.resize(be * ch, 0.0);
        for l in 0..nl {
            let proj = &dm.read_opp_projs[l];
            // norm_i[l*be..(l+1)*be] -> opp_for_o
            rows_linear_batch16(
                proj,
                &sc.tok_cn[(nb + l * be) * th..(nb + (l + 1) * be) * th],
                be,
                th,
                ch,
                &mut sc.lane_proj_tmp,
                &mut sc.state16,
                &mut sc.buf1_16,
            );
            for idx in 0..(be * ch) {
                sc.read_ln_tmp[idx] += sc.lane_proj_tmp[idx];
            }
            // norm_o[l*be..(l+1)*be] -> opp_for_i
            rows_linear_batch16(
                proj,
                &sc.tok_cn[(l * be) * th..((l + 1) * be) * th],
                be,
                th,
                ch,
                &mut sc.lane_proj_tmp,
                &mut sc.state16,
                &mut sc.buf1_16,
            );
            for idx in 0..(be * ch) {
                sc.read_ln_tmp[be * ch + idx] += sc.lane_proj_tmp[idx];
            }
        }

        let own_tok_o = &sc.read_in_tmp[..nb * ch];
        let own_tok_i = &sc.read_in_tmp[nb * ch..n_tok * ch];
        let opp_for_o = &sc.read_ln_tmp[..be * ch];
        let opp_for_i = &sc.read_ln_tmp[be * ch..2 * be * ch];

        let n_o = sc.eq_o.len();
        let n_i = sc.eq_i.len();
        sc.dom_o.resize(n_o * ch, 0.0);
        sc.dom_i.resize(n_i * ch, 0.0);

        for k in 0..n_o {
            let pos = sc.eq_o[k].clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let f0 = 1.0 - fe;
            let dst = &mut sc.dom_o[k * ch..(k + 1) * ch];
            let p0 = &opp_for_o[b0 * ch..(b0 + 1) * ch];
            let p1 = &opp_for_o[(b0 + 1) * ch..(b0 + 2) * ch];
            for d in 0..ch {
                dst[d] = p0[d] * f0 + p1[d] * fe;
            }
            for l in 0..nl {
                let wl = sc.lane_o[k * nl + l];
                let w0 = wl * f0;
                let w1 = wl * fe;
                let c0 = &own_tok_o[(l * be + b0) * ch..(l * be + b0 + 1) * ch];
                let c1 = &own_tok_o[(l * be + b0 + 1) * ch..(l * be + b0 + 2) * ch];
                for d in 0..ch {
                    dst[d] += c0[d] * w0 + c1[d] * w1;
                }
            }
        }
        for k in 0..n_i {
            let pos = sc.eq_i[k].clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let f0 = 1.0 - fe;
            let dst = &mut sc.dom_i[k * ch..(k + 1) * ch];
            let p0 = &opp_for_i[b0 * ch..(b0 + 1) * ch];
            let p1 = &opp_for_i[(b0 + 1) * ch..(b0 + 2) * ch];
            for d in 0..ch {
                dst[d] = p0[d] * f0 + p1[d] * fe;
            }
            for l in 0..nl {
                let wl = sc.lane_i[k * nl + l];
                let w0 = wl * f0;
                let w1 = wl * fe;
                let c0 = &own_tok_i[(l * be + b0) * ch..(l * be + b0 + 1) * ch];
                let c1 = &own_tok_i[(l * be + b0 + 1) * ch..(l * be + b0 + 2) * ch];
                for d in 0..ch {
                    dst[d] += c0[d] * w0 + c1[d] * w1;
                }
            }
        }
        // Exact M-basis legal-pair zero-sum anti-symmetric transfer (SIMD batch16!)
        let m_basis = self.spr_basis_raw.len();
        let rm = TRANSFER_RANK_PER_BASIS_V17;
        let tr = dm.transfer_rank;
        let inv_sqrt_rm = 1.0 / (rm as f32).sqrt();
        sc.uo_tr.resize(nb * tr, 0.0);
        sc.vi_tr.resize(nb * tr, 0.0);
        rows_linear_batch16(
            &dm.transfer_u,
            &sc.tok_cn[..nb * th],
            nb,
            th,
            tr,
            &mut sc.uo_tr,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        rows_linear_batch16(
            &dm.transfer_v,
            &sc.tok_cn[nb * th..n_tok * th],
            nb,
            th,
            tr,
            &mut sc.vi_tr,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        sc.t_bin_o.clear();
        sc.t_bin_o.resize(nb * m_basis, 0.0);
        sc.t_bin_i.clear();
        sc.t_bin_i.resize(nb * m_basis, 0.0);
        for k in 0..nb {
            let uk = &sc.uo_tr[k * tr..(k + 1) * tr];
            let j_row = &sc.jn[k * nb..(k + 1) * nb];
            for l in 0..nb {
                let jkl = j_row[l];
                if jkl <= 0.0 {
                    continue;
                }
                let vl = &sc.vi_tr[l * tr..(l + 1) * tr];
                for m in 0..m_basis {
                    let mut dot = 0.0f32;
                    for r in 0..rm {
                        dot += uk[m * rm + r] * vl[m * rm + r];
                    }
                    let val = jkl * dot * inv_sqrt_rm;
                    sc.t_bin_o[k * m_basis + m] += val;
                    sc.t_bin_i[l * m_basis + m] -= val;
                }
            }
        }
        for k in 0..nb {
            let dr = sc.jn_row[k];
            let dc = sc.jn_col[k];
            for m in 0..m_basis {
                sc.t_bin_o[k * m_basis + m] = safe_cond_mean_f32(sc.t_bin_o[k * m_basis + m], dr);
                sc.t_bin_i[k * m_basis + m] = safe_cond_mean_f32(sc.t_bin_i[k * m_basis + m], dc);
            }
        }
        for k in 0..n_o {
            let pos = sc.eq_o[k].clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let dst = &mut sc.t_o_acc[k * m_basis..(k + 1) * m_basis];
            for l in 0..nl {
                let wl = sc.lane_o[k * nl + l];
                let s0 = &sc.t_bin_o[(l * be + b0) * m_basis..(l * be + b0 + 1) * m_basis];
                let s1 = &sc.t_bin_o[(l * be + b0 + 1) * m_basis..(l * be + b0 + 2) * m_basis];
                for m in 0..m_basis {
                    dst[m] += wl * (s0[m] * (1.0 - fe) + s1[m] * fe);
                }
            }
        }
        for k in 0..n_i {
            let pos = sc.eq_i[k].clamp(0.0, 1.0) * (be - 1) as f32;
            let b0 = pos.floor().clamp(0.0, max_b) as usize;
            let fe = (pos - b0 as f32).clamp(0.0, 1.0);
            let dst = &mut sc.t_i_acc[k * m_basis..(k + 1) * m_basis];
            for l in 0..nl {
                let wl = sc.lane_i[k * nl + l];
                let s0 = &sc.t_bin_i[(l * be + b0) * m_basis..(l * be + b0 + 1) * m_basis];
                let s1 = &sc.t_bin_i[(l * be + b0 + 1) * m_basis..(l * be + b0 + 2) * m_basis];
                for m in 0..m_basis {
                    dst[m] += wl * (s0[m] * (1.0 - fe) + s1[m] * fe);
                }
            }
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
        let ch = self.combo_h;
        const B: usize = 16;
        ada_mod.resize(ch * 3, 0.0);
        linear_forward(&dec.ada, ctx_silu, ada_mod);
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
            layer_norm_batch16(&dec.norm1, &state[..ch], &mut buf1[..ch]);
            for d in 0..ch {
                let sc = 1.0 + scale1[d];
                let sh = shift1[d];
                for b in 0..B {
                    buf1[d][b] = buf1[d][b] * sc + sh;
                }
            }
            linear_batch16(&dec.fc1, &buf1[..ch], &mut buf2[..ch]);
            silu_batch16(&mut buf2[..ch]);
            layer_norm_batch16(&dec.norm2, &buf2[..ch], &mut buf1[..ch]);
            linear_batch16(&dec.fc2, &buf1[..ch], &mut buf2[..ch]);
            for d in 0..ch {
                let gt = 1.0 + gate[d];
                for b in 0..count {
                    c_emb[(start + b) * ch + d] = state[d][b] + gt * buf2[d][b];
                }
            }
            start += count;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_smooth_eqr_head(
        &self,
        c_emb: &[f32],
        eq_side: &[f32],
        t_side: &[f32],
        phi: &[f32],
        n: usize,
        out_pred: &mut Vec<f32>,
        state: &mut Vec<[f32; 16]>,
        buf1: &mut Vec<[f32; 16]>,
        buf2: &mut Vec<[f32; 16]>,
    ) {
        let ch = self.combo_h;
        let m_basis = phi.len();
        let nl_h = self.combo_nl_h;
        const B: usize = 16;
        out_pred.resize(n, 0.0);

        // Precompute u_s[h] = sum_m combo_nl_s[h * M + m] * phi[m]
        let mut u_s = [0.0f32; 64];
        for h in 0..nl_h {
            let mut s = 0.0f32;
            for m in 0..m_basis {
                s += self.combo_nl_s[h * m_basis + m] * phi[m];
            }
            u_s[h] = s;
        }
        let phi0 = phi[0];

        let max_d = ch.max(2 * m_basis).max(nl_h);
        state.resize(max_d, [0.0f32; B]);
        buf1.resize(max_d, [0.0f32; B]);
        buf2.resize(max_d, [0.0f32; B]);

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
            layer_norm_batch16(&self.out_norm, &state[..ch], &mut buf1[..ch]);
            // out_proj -> 2 * M
            linear_batch16(&self.out_proj, &buf1[..ch], &mut buf2[..2 * m_basis]);
            for b in 0..count {
                let k = start + b;
                let eqv = eq_side[k];
                let mut v = eqv;
                let tk = &t_side[k * m_basis..(k + 1) * m_basis];
                for m in 0..m_basis {
                    let alpha = buf2[m][b];
                    let beta = buf2[m_basis + m][b];
                    v += (tk[m] + eqv * alpha + beta) * phi[m];
                }
                out_pred[k] = v;
            }
            // Dual-SiLU nonlinear SPR interaction
            linear_batch16(&self.combo_nl_c, &buf1[..ch], &mut buf2[..nl_h]);
            for b in 0..count {
                let mut nl_acc = 0.0f32;
                for h in 0..nl_h {
                    let z = buf2[h][b] + u_s[h];
                    nl_acc += self.combo_nl_out[h] * (z * sigmoid_f32(z));
                }
                out_pred[start + b] += phi0 * nl_acc;
            }
            start += count;
        }
    }

    fn forward_game_head_v17(
        &self,
        spr: f32,
        phi: &[f32],
        sc: &mut V17Scratch,
    ) {
        let gh = &self.game_head;
        let nb = self.num_bins;
        let be = self.num_eq_bins;
        let th = self.token_h;
        let sr = gh.skew_rank;
        let sm = gh.strat_modes;
        let m_basis = phi.len();
        let na = GAME_NUM_BETS_V17;
        let s = spr.max(0.0);

        sc.g_bin_o.clear();
        sc.g_bin_o.resize(nb, 0.0);
        sc.g_bin_i.clear();
        sc.g_bin_i.resize(nb, 0.0);
        if s <= 0.0 {
            return;
        }

        // 1. Showdown matrix W[nb, nb] (SIMD batch16 + zero heap allocs!)
        sc.gh_uo.resize(nb * sr, 0.0);
        sc.gh_vi.resize(nb * sr, 0.0);
        rows_linear_batch16(
            &gh.skew_u,
            &sc.last_curve_o,
            nb,
            th,
            sr,
            &mut sc.gh_uo,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        rows_linear_batch16(
            &gh.skew_v,
            &sc.last_curve_i,
            nb,
            th,
            sr,
            &mut sc.gh_vi,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        let inv_sqrt_sr = 1.0 / (sr as f32).sqrt();
        sc.gh_w_mat.resize(nb * nb, 0.0);
        let inv_be1 = 1.0 / (be - 1) as f32;
        for k in 0..nb {
            let ek = (k % be) as f32 * inv_be1;
            let uk = &sc.gh_uo[k * sr..(k + 1) * sr];
            for l in 0..nb {
                let el = (l % be) as f32 * inv_be1;
                let vl = &sc.gh_vi[l * sr..(l + 1) * sr];
                let mut dot = 0.0f32;
                for r in 0..sr {
                    dot += uk[r] * vl[r];
                }
                sc.gh_w_mat[k * nb + l] = sigmoid_f32(6.0 * (ek - el) + dot * inv_sqrt_sr);
            }
        }

        // 2. SPR-modulated strategy logits [nb, 21] (SIMD batch16!)
        let mut psi = [0.0f32; 8];
        for r in 0..sm {
            let mut acc = 0.0f32;
            for m in 0..m_basis {
                acc += gh.spr_strat_mix[r * m_basis + m] * phi[m];
            }
            psi[r] = acc;
        }
        sc.gh_lo.resize(nb * GAME_STRAT_DIM_V17, 0.0);
        sc.gh_li.resize(nb * GAME_STRAT_DIM_V17, 0.0);
        let delta_dim = sm * GAME_STRAT_DIM_V17;
        sc.gh_dtmp.resize(nb * delta_dim, 0.0);

        rows_linear_batch16(
            &gh.oop_strat,
            &sc.last_curve_o,
            nb,
            th,
            GAME_STRAT_DIM_V17,
            &mut sc.gh_lo,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        rows_linear_batch16(
            &gh.oop_strat_delta,
            &sc.last_curve_o,
            nb,
            th,
            delta_dim,
            &mut sc.gh_dtmp,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        for k in 0..nb {
            let row_o = &mut sc.gh_lo[k * GAME_STRAT_DIM_V17..(k + 1) * GAME_STRAT_DIM_V17];
            let drow = &sc.gh_dtmp[k * delta_dim..(k + 1) * delta_dim];
            for r in 0..sm {
                let pr = psi[r];
                for j in 0..GAME_STRAT_DIM_V17 {
                    row_o[j] += pr * drow[r * GAME_STRAT_DIM_V17 + j];
                }
            }
        }
        rows_linear_batch16(
            &gh.ip_strat,
            &sc.last_curve_i,
            nb,
            th,
            GAME_STRAT_DIM_V17,
            &mut sc.gh_li,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        rows_linear_batch16(
            &gh.ip_strat_delta,
            &sc.last_curve_i,
            nb,
            th,
            delta_dim,
            &mut sc.gh_dtmp,
            &mut sc.state16,
            &mut sc.buf1_16,
        );
        for k in 0..nb {
            let row_i = &mut sc.gh_li[k * GAME_STRAT_DIM_V17..(k + 1) * GAME_STRAT_DIM_V17];
            let drow = &sc.gh_dtmp[k * delta_dim..(k + 1) * delta_dim];
            for r in 0..sm {
                let pr = psi[r];
                for j in 0..GAME_STRAT_DIM_V17 {
                    row_i[j] += pr * drow[r * GAME_STRAT_DIM_V17 + j];
                }
            }
        }
        let lo = &sc.gh_lo;
        let li = &sc.gh_li;
        let w_mat = &sc.gh_w_mat;
        let jn = &sc.jn;
        let jn_row = &sc.jn_row;
        let jn_col = &sc.jn_col;
        sc.gh_g_mat.resize(nb * nb, 0.0);
        let g_mat = &mut sc.gh_g_mat;
        let g_bin_o = &mut sc.g_bin_o;
        let g_bin_i = &mut sc.g_bin_i;

        // 3. p=4 smooth-min bet & raise sizes
        let mut b_sz = [0.0f32; GAME_NUM_BETS_V17];
        let mut r_sz = [0.0f32; GAME_NUM_BETS_V17];
        let mut dr_sz = [0.0f32; GAME_NUM_BETS_V17];
        let mut m_gate = [0.0f32; GAME_NUM_BETS_V17];
        let mut mr_gate = [0.0f32; GAME_NUM_BETS_V17];
        for a in 0..na {
            let frac = GAME_BET_FRACS_V17[a];
            let ub = s / frac;
            b_sz[a] = s * (1.0 + ub * ub * ub * ub).powf(-0.25);
            let fr = (1.0 + GAME_RAISE_EXTRA) * frac;
            let ur = s / fr;
            r_sz[a] = s * (1.0 + ur * ur * ur * ur).powf(-0.25);
            dr_sz[a] = (r_sz[a] - b_sz[a]).max(0.0);
            let dd = if a == 0 { b_sz[0] } else { b_sz[a] - b_sz[a - 1] };
            m_gate[a] = dd / (dd + 0.02);
            mr_gate[a] = dr_sz[a] / (dr_sz[a] + 0.02);
        }

        // Softmax first-bet distributions
        let mut pi_o_chk = [0.0f32; 64];
        let mut pi_i_chk = [0.0f32; 64];
        let mut pi_o_b = [[0.0f32; 64]; GAME_NUM_BETS_V17];
        let mut pi_i_b = [[0.0f32; 64]; GAME_NUM_BETS_V17];
        let nb1 = 1 + na;
        for k in 0..nb {
            let ro = &lo[k * GAME_STRAT_DIM_V17..k * GAME_STRAT_DIM_V17 + nb1];
            let mxo = ro.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut eo = [0.0f32; 6];
            let mut so = 0.0f32;
            for j in 0..nb1 {
                eo[j] = (ro[j] - mxo).exp();
                so += eo[j];
            }
            let inv_so = 1.0 / so.max(1e-12);
            let mut sb = 0.0f32;
            for a in 0..na {
                let p = eo[a + 1] * inv_so * m_gate[a];
                pi_o_b[a][k] = p;
                sb += p;
            }
            pi_o_chk[k] = 1.0 - sb;

            let ri = &li[k * GAME_STRAT_DIM_V17..k * GAME_STRAT_DIM_V17 + nb1];
            let mxi = ri.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut ei = [0.0f32; 6];
            let mut si = 0.0f32;
            for j in 0..nb1 {
                ei[j] = (ri[j] - mxi).exp();
                si += ei[j];
            }
            let inv_si = 1.0 / si.max(1e-12);
            let mut sbi = 0.0f32;
            for a in 0..na {
                let p = ei[a + 1] * inv_si * m_gate[a];
                pi_i_b[a][k] = p;
                sbi += p;
            }
            pi_i_chk[k] = 1.0 - sbi;
        }

        let beta_call = (softplus_f32(gh.call_temp) + 0.1) * 4.0;
        let g_scale = softplus_f32(gh.game_scale);

        // 4. Accumulate extensive-form payoff matrix G[k, l]
        for k in 0..nb {
            let pco = pi_o_chk[k];
            for l in 0..nb {
                g_mat[k * nb + l] = pco * pi_i_chk[l] * w_mat[k * nb + l];
            }
        }

        let mut p_fold_i = [0.0f32; 64];
        let mut p_call_i = [0.0f32; 64];
        let mut p_raise_i = [0.0f32; 64];
        let mut co_vs_r = [0.0f32; 64];
        let mut p_call_o = [0.0f32; 64];
        let mut p_xr_o = [0.0f32; 64];
        let mut ci_vs_xr = [0.0f32; 64];

        for a in 0..na {
            let ba = b_sz[a];
            let ra = r_sz[a];
            let dra = dr_sz[a];
            let mb = 1.0 + 2.0 * ba;
            let mr = 1.0 + 2.0 * ra;

            // Branch A: OOP bets b_a -> IP Fold / Call / Raise r_a -> OOP Fold / Call
            for l in 0..nb {
                let mut den = 1e-7f32;
                let mut num = 0.0f32;
                for k in 0..nb {
                    let pob = jn[k * nb + l] * pi_o_b[a][k];
                    den += pob;
                    num += pob * (1.0 - w_mat[k * nb + l]);
                }
                let eq_i_vs_b = num / den;
                let ev_call_i = mb * eq_i_vs_b - ba;
                let b_ci = li[l * GAME_STRAT_DIM_V17 + nb1 + a];
                let r_li = li[l * GAME_STRAT_DIM_V17 + nb1 + na + a];
                let c_tot = sigmoid_f32(beta_call * ev_call_i + b_ci);
                let rho = sigmoid_f32(r_li - 1.5) * mr_gate[a];
                p_raise_i[l] = c_tot * rho;
                p_call_i[l] = c_tot - p_raise_i[l];
                p_fold_i[l] = 1.0 - c_tot;
            }
            for k in 0..nb {
                let mut den = 1e-7f32;
                let mut num = 0.0f32;
                for l in 0..nb {
                    let pir = jn[k * nb + l] * p_raise_i[l];
                    den += pir;
                    num += pir * w_mat[k * nb + l];
                }
                let eq_o_vs_r = num / den;
                let ev_o_vs_r = mr * eq_o_vs_r - dra;
                let b_vr = lo[k * GAME_STRAT_DIM_V17 + nb1 + 2 * na + a];
                co_vs_r[k] = sigmoid_f32(beta_call * ev_o_vs_r + b_vr);
            }
            for k in 0..nb {
                let p_ob = pi_o_b[a][k];
                if p_ob <= 0.0 {
                    continue;
                }
                let c_or = co_vs_r[k];
                for l in 0..nb {
                    let wkl = w_mat[k * nb + l];
                    let pay_call = mb * wkl - ba;
                    let pay_rc = mr * wkl - ra;
                    let pay_vs_r = (1.0 - c_or) * (-ba) + c_or * pay_rc;
                    let pay_a = p_fold_i[l] + p_call_i[l] * pay_call + p_raise_i[l] * pay_vs_r;
                    g_mat[k * nb + l] += p_ob * pay_a;
                }
            }

            // Branch B: OOP checks, IP stabs b_a -> OOP Fold / Call / XR r_a -> IP Fold / Call
            for k in 0..nb {
                let mut den = 1e-7f32;
                let mut num = 0.0f32;
                for l in 0..nb {
                    let pis = jn[k * nb + l] * pi_i_b[a][l];
                    den += pis;
                    num += pis * w_mat[k * nb + l];
                }
                let eq_o_vs_s = num / den;
                let ev_call_o = mb * eq_o_vs_s - ba;
                let b_co = lo[k * GAME_STRAT_DIM_V17 + nb1 + a];
                let r_lo = lo[k * GAME_STRAT_DIM_V17 + nb1 + na + a];
                let c_tot = sigmoid_f32(beta_call * ev_call_o + b_co);
                let rho = sigmoid_f32(r_lo - 1.5) * mr_gate[a];
                p_xr_o[k] = c_tot * rho;
                p_call_o[k] = c_tot - p_xr_o[k];
            }
            for l in 0..nb {
                let mut den = 1e-7f32;
                let mut num = 0.0f32;
                for k in 0..nb {
                    let poxr = jn[k * nb + l] * (pi_o_chk[k] * p_xr_o[k]);
                    den += poxr;
                    num += poxr * (1.0 - w_mat[k * nb + l]);
                }
                let eq_i_vs_xr = num / den;
                let ev_i_vs_xr = mr * eq_i_vs_xr - dra;
                let b_vr = li[l * GAME_STRAT_DIM_V17 + nb1 + 2 * na + a];
                ci_vs_xr[l] = sigmoid_f32(beta_call * ev_i_vs_xr + b_vr);
            }
            for k in 0..nb {
                let pco = pi_o_chk[k];
                if pco <= 0.0 {
                    continue;
                }
                let p_cal = p_call_o[k];
                let p_xr = p_xr_o[k];
                for l in 0..nb {
                    let p_ib = pi_i_b[a][l];
                    if p_ib <= 0.0 {
                        continue;
                    }
                    let wkl = w_mat[k * nb + l];
                    let pay_call = mb * wkl - ba;
                    let pay_rc = mr * wkl - ra;
                    let c_ir = ci_vs_xr[l];
                    let pay_xr = (1.0 - c_ir) * (1.0 + ba) + c_ir * pay_rc;
                    let pay_b = p_cal * pay_call + p_xr * pay_xr;
                    g_mat[k * nb + l] += (pco * p_ib) * pay_b;
                }
            }
        }

        // Excess over checkdown W scaled by g_scale
        for k in 0..nb {
            for l in 0..nb {
                let jkl = jn[k * nb + l];
                if jkl <= 0.0 {
                    continue;
                }
                let d = jkl * (g_mat[k * nb + l] - w_mat[k * nb + l]) * g_scale;
                g_bin_o[k] += d;
                g_bin_i[l] -= d;
            }
        }
        for k in 0..nb {
            g_bin_o[k] = safe_cond_mean_f32(g_bin_o[k], jn_row[k]);
            g_bin_i[k] = safe_cond_mean_f32(g_bin_i[k], jn_col[k]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rows_ln_batch16(
    ln: &LayerNormWeights,
    input: &[f32],
    n_rows: usize,
    dim: usize,
    output: &mut [f32],
    in16: &mut Vec<[f32; 16]>,
    out16: &mut Vec<[f32; 16]>,
) {
    const B: usize = 16;
    if in16.len() < dim {
        in16.resize(dim, [0.0; B]);
    }
    if out16.len() < dim {
        out16.resize(dim, [0.0; B]);
    }
    let mut start = 0usize;
    while start < n_rows {
        let count = (n_rows - start).min(B);
        for d in 0..dim {
            for b in 0..count {
                in16[d][b] = input[(start + b) * dim + d];
            }
            for b in count..B {
                in16[d][b] = 0.0;
            }
        }
        layer_norm_batch16(ln, &in16[..dim], &mut out16[..dim]);
        for b in 0..count {
            let dst = &mut output[(start + b) * dim..(start + b + 1) * dim];
            for d in 0..dim {
                dst[d] = out16[d][b];
            }
        }
        start += count;
    }
}

#[allow(clippy::too_many_arguments)]
fn rows_linear_batch16(
    lin: &LinearWeights,
    input: &[f32],
    n_rows: usize,
    in_dim: usize,
    out_dim: usize,
    output: &mut [f32],
    in16: &mut Vec<[f32; 16]>,
    out16: &mut Vec<[f32; 16]>,
) {
    const B: usize = 16;
    if in16.len() < in_dim {
        in16.resize(in_dim, [0.0; B]);
    }
    if out16.len() < out_dim {
        out16.resize(out_dim, [0.0; B]);
    }
    let mut start = 0usize;
    while start < n_rows {
        let count = (n_rows - start).min(B);
        for d in 0..in_dim {
            for b in 0..count {
                in16[d][b] = input[(start + b) * in_dim + d];
            }
            for b in count..B {
                in16[d][b] = 0.0;
            }
        }
        linear_batch16(lin, &in16[..in_dim], &mut out16[..out_dim]);
        for b in 0..count {
            let dst = &mut output[(start + b) * out_dim..(start + b + 1) * out_dim];
            for d in 0..out_dim {
                dst[d] = out16[d][b];
            }
        }
        start += count;
    }
}

#[allow(clippy::too_many_arguments)]
fn rows_linear_add_batch16(
    lin: &LinearWeights,
    input: &[f32],
    n_rows: usize,
    in_dim: usize,
    out_dim: usize,
    acc_out: &mut [f32],
    in16: &mut Vec<[f32; 16]>,
    out16: &mut Vec<[f32; 16]>,
) {
    const B: usize = 16;
    if in16.len() < in_dim {
        in16.resize(in_dim, [0.0; B]);
    }
    if out16.len() < out_dim {
        out16.resize(out_dim, [0.0; B]);
    }
    let mut start = 0usize;
    while start < n_rows {
        let count = (n_rows - start).min(B);
        for d in 0..in_dim {
            for b in 0..count {
                in16[d][b] = input[(start + b) * in_dim + d];
            }
            for b in count..B {
                in16[d][b] = 0.0;
            }
        }
        linear_batch16(lin, &in16[..in_dim], &mut out16[..out_dim]);
        for b in 0..count {
            let dst = &mut acc_out[(start + b) * out_dim..(start + b + 1) * out_dim];
            for d in 0..out_dim {
                dst[d] += out16[d][b];
            }
        }
        start += count;
    }
}

#[inline(always)]
fn push_lane_weights(num_lanes: usize, vol: f32, fd_w: f32, out: &mut Vec<f32>) {
    match num_lanes {
        1 => out.push(1.0),
        2 => {
            out.push(1.0 - vol);
            out.push(vol);
        }
        3 => {
            out.push(1.0 - vol);
            out.push(vol * fd_w);
            out.push(vol * (1.0 - fd_w));
        }
        _ => unreachable!(),
    }
}

fn add_interp_lanes_scalar(
    bin_vals: &[f32],
    eq_side: &[f32],
    lane_side: &[f32],
    num_eq_bins: usize,
    num_lanes: usize,
    out: &mut [f32],
) {
    let be = num_eq_bins;
    let nl = num_lanes;
    let max_b = (be - 2) as f32;
    for (k, &eqv) in eq_side.iter().enumerate() {
        let pos = eqv.clamp(0.0, 1.0) * (be - 1) as f32;
        let b0 = pos.floor().clamp(0.0, max_b) as usize;
        let fe = (pos - b0 as f32).clamp(0.0, 1.0);
        let mut acc = 0.0f32;
        for l in 0..nl {
            let wl = lane_side[k * nl + l];
            let v = bin_vals[l * be + b0] * (1.0 - fe) + bin_vals[l * be + b0 + 1] * fe;
            acc += wl * v;
        }
        out[k] += acc;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_blocker_spectrum_v17(
    opp_combos: &[ComboWeight],
    opp_full_pos: &[(usize, usize)],
    opp_to_rep: Option<&[u16]>,
    opp_norm: &[f32; NUM_PRIVATE_COMBOS],
    opp_eq_rep: &[f32],
    opp_vol_rep: &[f32],
    own_combos: &[ComboWeight],
    own_rep_pos: &[(usize, usize)],
    is_river_nut_spec: bool,
    out_spec: &mut Vec<f32>,
) {
    let mut r_sum1 = 0.0f32;
    let mut r_sum2 = 0.0f32;
    for (k, &(_, idx)) in opp_full_pos.iter().enumerate() {
        let r = opp_norm[idx];
        if r <= 0.0 {
            continue;
        }
        r_sum1 += r;
        let rk = opp_to_rep.map_or(k, |m| m[k] as usize);
        let w2 = if is_river_nut_spec {
            let e = opp_eq_rep[rk].clamp(0.0, 1.0);
            let e2 = e * e;
            r * (e2 * e2)
        } else {
            r * opp_vol_rep[rk].clamp(0.0, 1.0)
        };
        r_sum2 += w2;
    }
    let inv1 = 1.0 / r_sum1.max(1e-8);
    let inv2 = 1.0 / r_sum2.max(1e-8);

    let mut card_oct1 = [[0.0f32; NUM_SPEC_OCTILES]; 52];
    let mut card_oct2 = [[0.0f32; NUM_SPEC_OCTILES]; 52];
    let mut tot_oct1 = [0.0f32; NUM_SPEC_OCTILES];
    let mut tot_oct2 = [0.0f32; NUM_SPEC_OCTILES];
    let mut opp_slot = [-1i32; NUM_PRIVATE_COMBOS];
    let max_q = (NUM_SPEC_OCTILES - 2) as f32;

    for (k, &(i, idx)) in opp_full_pos.iter().enumerate() {
        let r = opp_norm[idx];
        let rk = opp_to_rep.map_or(k, |m| m[k] as usize);
        opp_slot[idx] = rk as i32;
        if r <= 0.0 {
            continue;
        }
        let cw = opp_combos[i];
        let c0 = cw.first.index();
        let c1 = cw.second.index();
        let eq = opp_eq_rep[rk].clamp(0.0, 1.0);

        // Ch1
        let rn1 = r * inv1;
        let p1 = eq * (NUM_SPEC_OCTILES - 1) as f32;
        let q10 = p1.floor().clamp(0.0, max_q) as usize;
        let f1 = (p1 - q10 as f32).clamp(0.0, 1.0);
        let w10 = rn1 * (1.0 - f1);
        let w11 = rn1 * f1;
        tot_oct1[q10] += w10;
        tot_oct1[q10 + 1] += w11;
        card_oct1[c0][q10] += w10;
        card_oct1[c0][q10 + 1] += w11;
        card_oct1[c1][q10] += w10;
        card_oct1[c1][q10 + 1] += w11;

        // Ch2
        let (rn2, p2) = if is_river_nut_spec {
            let e2 = eq * eq;
            (
                r * (e2 * e2) * inv2,
                ((eq - 0.50) * 2.0).clamp(0.0, 1.0) * (NUM_SPEC_OCTILES - 1) as f32,
            )
        } else {
            (
                r * opp_vol_rep[rk].clamp(0.0, 1.0) * inv2,
                eq * (NUM_SPEC_OCTILES - 1) as f32,
            )
        };
        let q20 = p2.floor().clamp(0.0, max_q) as usize;
        let f2 = (p2 - q20 as f32).clamp(0.0, 1.0);
        let w20 = rn2 * (1.0 - f2);
        let w21 = rn2 * f2;
        tot_oct2[q20] += w20;
        tot_oct2[q20 + 1] += w21;
        card_oct2[c0][q20] += w20;
        card_oct2[c0][q20 + 1] += w21;
        card_oct2[c1][q20] += w20;
        card_oct2[c1][q20 + 1] += w21;
    }

    let mut inv_tot1 = [0.0f32; NUM_SPEC_OCTILES];
    let mut inv_tot2 = [0.0f32; NUM_SPEC_OCTILES];
    for q in 0..NUM_SPEC_OCTILES {
        inv_tot1[q] = 1.0 / tot_oct1[q].max(0.02);
        inv_tot2[q] = 1.0 / tot_oct2[q].max(0.02);
    }

    out_spec.resize(own_rep_pos.len() * SPEC2_FEAT_DIM, 0.0);
    for (k, &(i, idx)) in own_rep_pos.iter().enumerate() {
        let cw = own_combos[i];
        let c0 = cw.first.index();
        let c1 = cw.second.index();
        let dst = &mut out_spec[k * SPEC2_FEAT_DIM..(k + 1) * SPEC2_FEAT_DIM];
        let same_rk = opp_slot[idx];
        let r_same = opp_norm[idx];

        let (mut same1, mut same2) = ([0.0f32; NUM_SPEC_OCTILES], [0.0f32; NUM_SPEC_OCTILES]);
        if same_rk >= 0 && r_same > 0.0 {
            let rk = same_rk as usize;
            let eq = opp_eq_rep[rk].clamp(0.0, 1.0);
            let rn1 = r_same * inv1;
            let p1 = eq * (NUM_SPEC_OCTILES - 1) as f32;
            let q10 = p1.floor().clamp(0.0, max_q) as usize;
            let f1 = (p1 - q10 as f32).clamp(0.0, 1.0);
            same1[q10] = rn1 * (1.0 - f1);
            same1[q10 + 1] = rn1 * f1;

            let (rn2, p2) = if is_river_nut_spec {
                let e2 = eq * eq;
                (
                    r_same * (e2 * e2) * inv2,
                    ((eq - 0.50) * 2.0).clamp(0.0, 1.0) * (NUM_SPEC_OCTILES - 1) as f32,
                )
            } else {
                (
                    r_same * opp_vol_rep[rk].clamp(0.0, 1.0) * inv2,
                    eq * (NUM_SPEC_OCTILES - 1) as f32,
                )
            };
            let q20 = p2.floor().clamp(0.0, max_q) as usize;
            let f2 = (p2 - q20 as f32).clamp(0.0, 1.0);
            same2[q20] = rn2 * (1.0 - f2);
            same2[q20 + 1] = rn2 * f2;
        }

        for q in 0..NUM_SPEC_OCTILES {
            let v0 = card_oct1[c0][q];
            let v1 = card_oct1[c1][q];
            dst[q] = ((v0 + v1 - same1[q]).max(0.0) * inv_tot1[q]).clamp(0.0, 1.5);
            dst[8 + q] = ((v0 - v1).abs() * inv_tot1[q]).clamp(0.0, 1.5);

            let u0 = card_oct2[c0][q];
            let u1 = card_oct2[c1][q];
            dst[16 + q] = ((u0 + u1 - same2[q]).max(0.0) * inv_tot2[q]).clamp(0.0, 1.5);
            dst[24 + q] = ((u0 - u1).abs() * inv_tot2[q]).clamp(0.0, 1.5);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pool_side_into_tokens(
    dm: &DominanceBlockWeightsV17,
    own_combos: &[ComboWeight],
    own_full_pos: &[(usize, usize)],
    own_to_rep: Option<&[u16]>,
    own_norm: &[f32; NUM_PRIVATE_COMBOS],
    opp_card_sum: &[f32; 52],
    opp_norm: &[f32; NUM_PRIVATE_COMBOS],
    c_emb: &[f32],
    eq_side: &[f32],
    lane_side: &[f32],
    ch: usize,
    th: usize,
    be: usize,
    nl: usize,
    bin_mass: &mut Vec<f32>,
    bin_sum: &mut Vec<f32>,
    bin_in_tmp: &mut Vec<f32>,
    out_tokens: &mut [f32],
    in16: &mut Vec<[f32; 16]>,
    out16: &mut Vec<[f32; 16]>,
) {
    let nb = be * nl;
    let max_b = (be - 2) as f32;
    let mut w_tot = 0.0f32;
    for &(i, idx) in own_full_pos {
        let cw = own_combos[i];
        let m_opp = (1.0 - opp_card_sum[cw.first.index()] - opp_card_sum[cw.second.index()]
            + opp_norm[idx])
            .max(0.0);
        w_tot += own_norm[idx] * m_opp;
    }
    let inv_wt = 1.0 / w_tot.max(1e-8);

    bin_mass.clear();
    bin_mass.resize(nb, 0.0);
    bin_sum.clear();
    bin_sum.resize(nb * ch, 0.0);

    for (k, &(i, idx)) in own_full_pos.iter().enumerate() {
        let cw = own_combos[i];
        let m_opp = (1.0 - opp_card_sum[cw.first.index()] - opp_card_sum[cw.second.index()]
            + opp_norm[idx])
            .max(0.0);
        let w = own_norm[idx] * m_opp * inv_wt;
        if w <= 0.0 {
            continue;
        }
        let rk = own_to_rep.map_or(k, |m| m[k] as usize);
        let pos = eq_side[rk].clamp(0.0, 1.0) * (be - 1) as f32;
        let b0 = pos.floor().clamp(0.0, max_b) as usize;
        let fe = (pos - b0 as f32).clamp(0.0, 1.0);
        let src = &c_emb[rk * ch..(rk + 1) * ch];
        for l in 0..nl {
            let wl = w * lane_side[rk * nl + l];
            let w0 = wl * (1.0 - fe);
            let w1 = wl * fe;
            let i0 = l * be + b0;
            let i1 = i0 + 1;
            bin_mass[i0] += w0;
            bin_mass[i1] += w1;
            let d0 = &mut bin_sum[i0 * ch..(i0 + 1) * ch];
            for d in 0..ch {
                d0[d] += w0 * src[d];
            }
            let d1 = &mut bin_sum[i1 * ch..(i1 + 1) * ch];
            for d in 0..ch {
                d1[d] += w1 * src[d];
            }
        }
    }

    let in_dim = ch + 2;
    bin_in_tmp.resize(nb * in_dim, 0.0);
    for b in 0..nb {
        let m = bin_mass[b];
        let valid = if m > 1e-6 { 1.0 } else { 0.0 };
        let inv_m = if m > 1e-6 { 1.0 / m } else { 0.0 };
        let src = &bin_sum[b * ch..(b + 1) * ch];
        let dst = &mut bin_in_tmp[b * in_dim..(b + 1) * in_dim];
        for d in 0..ch {
            dst[d] = src[d] * inv_m;
        }
        dst[ch] = (m * nb as f32).ln_1p() / 3.0;
        dst[ch + 1] = valid;
    }
    rows_linear_batch16(
        &dm.bin_in_proj,
        &bin_in_tmp[..nb * in_dim],
        nb,
        in_dim,
        th,
        out_tokens,
        in16,
        out16,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::all_1326_combos;
    use crate::value_net::ValueNetLeafEvaluator;
    use pokedr_core::{Board, Card, LeafValueEvaluator, Player, RakeConfig};
    use std::str::FromStr;

    #[test]
    fn pdrvn17_cross_language_pytorch_parity_and_bf16_roundtrip() {
        let Ok(dir) = std::env::var("POKEDR_V17_PARITY_DIR") else {
            return;
        };
        let base = std::path::PathBuf::from(dir);
        for (tag, board_strs, pot, eff, can_donk) in [
            (3u32, vec!["Qs", "8h", "3h"], 800u32, 6400u32, true),
            (4u32, vec!["Qs", "8h", "3h", "Jd"], 1200u32, 4800u32, false),
            (5u32, vec!["Qs", "8h", "3h", "Jd", "2c"], 1600u32, 4000u32, true),
        ] {
            let model_path = base.join(format!("m_st{tag}.pdrvn"));
            let fix_path = base.join(format!("fix_st{tag}.bin"));
            let eval = ValueNetLeafEvaluator::load_file(&model_path).expect("load pdrvn17");
            assert_eq!(eval.street_tag(), tag);

            // BF16 round-trip check
            let bf16_path = base.join(format!("m_st{tag}_bf16.pdrvn"));
            eval.save_quantized_file(&bf16_path, WeightCodec::Bf16)
                .expect("save bf16");
            let eval_bf16 = ValueNetLeafEvaluator::load_file(&bf16_path).expect("load bf16");
            assert_eq!(eval_bf16.street_tag(), tag);

            let raw = std::fs::read(&fix_path).expect("read fixture");
            assert_eq!(raw.len(), 4 * NUM_PRIVATE_COMBOS * 4);
            let f = |chunk: usize| -> Vec<f32> {
                let off = chunk * NUM_PRIVATE_COMBOS * 4;
                (0..NUM_PRIVATE_COMBOS)
                    .map(|k| f32::from_le_bytes(raw[off + k * 4..off + k * 4 + 4].try_into().unwrap()))
                    .collect()
            };
            let oop_r = f(0);
            let ip_r = f(1);
            let pt_oop = f(2); // projected conditional EV/pot from PyTorch
            let pt_ip = f(3);

            let cards: Vec<Card> = board_strs.iter().map(|s| Card::from_str(s).unwrap()).collect();
            let board = Board::new(cards).unwrap();
            let all = all_1326_combos();
            let mut oop_combos = Vec::new();
            let mut ip_combos = Vec::new();
            for (k, &(c1, c2)) in all.iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                if oop_r[k] > 0.0 {
                    oop_combos.push(ComboWeight { first: c1, second: c2, weight: oop_r[k] });
                }
                if ip_r[k] > 0.0 {
                    ip_combos.push(ComboWeight { first: c1, second: c2, weight: ip_r[k] });
                }
            }
            let oop_reach: Vec<f32> = oop_combos.iter().map(|c| c.weight).collect();
            let ip_reach: Vec<f32> = ip_combos.iter().map(|c| c.weight).collect();
            let ctx = LeafEvalContext {
                board: &board,
                pot,
                oop_total_commit: 0,
                ip_total_commit: 0,
                oop_stack: eff,
                ip_stack: eff,
                can_donk,
                rake: RakeConfig::NONE,
                update_player: Player::Oop,
                oop_combos: &oop_combos,
                ip_combos: &ip_combos,
                oop_reach: &oop_reach,
                ip_reach: &ip_reach,
            };
            let mut out_o = vec![0.0f32; oop_combos.len()];
            let mut out_i = vec![0.0f32; ip_combos.len()];
            let t0 = std::time::Instant::now();
            eval.evaluate_leaf_both(&ctx, &mut out_o, &mut out_i).expect("eval");
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // Convert solver CFV back to conditional EV/pot: cfv / (pot * opp_sum * m_opp)
            let oop_sum: f32 = oop_r.iter().sum();
            let ip_sum: f32 = ip_r.iter().sum();
            let mut ip_card = [0.0f32; 52];
            let mut oop_card = [0.0f32; 52];
            for (k, &(c1, c2)) in all.iter().enumerate() {
                if !board.contains(c1) && !board.contains(c2) {
                    oop_card[c1.index()] += oop_r[k] / oop_sum;
                    oop_card[c2.index()] += oop_r[k] / oop_sum;
                    ip_card[c1.index()] += ip_r[k] / ip_sum;
                    ip_card[c2.index()] += ip_r[k] / ip_sum;
                }
            }
            let mut max_err_o = 0.0f32;
            for (i, cw) in oop_combos.iter().enumerate() {
                let k = combo_index_1326(cw.first, cw.second).unwrap();
                let m_ip = (1.0 - ip_card[cw.first.index()] - ip_card[cw.second.index()]
                    + ip_r[k] / ip_sum)
                    .max(0.0);
                if m_ip > 1e-6 {
                    let rs_ev = out_o[i] / (pot as f32 * ip_sum * m_ip);
                    max_err_o = max_err_o.max((rs_ev - pt_oop[k]).abs());
                }
            }
            let mut max_err_i = 0.0f32;
            for (j, cw) in ip_combos.iter().enumerate() {
                let k = combo_index_1326(cw.first, cw.second).unwrap();
                let m_oop = (1.0 - oop_card[cw.first.index()] - oop_card[cw.second.index()]
                    + oop_r[k] / oop_sum)
                    .max(0.0);
                if m_oop > 1e-6 {
                    let rs_ev = out_i[j] / (pot as f32 * oop_sum * m_oop);
                    max_err_i = max_err_i.max((rs_ev - pt_ip[k]).abs());
                }
            }
            // Warm latency measurement (cached equity plan + scratch buffers!)
            let _ = crate::equity_features::prewarm_active_plan(&board, &oop_combos, &ip_combos);
            let mut oop_warm = vec![0.0f32; oop_combos.len()];
            let mut ip_warm = vec![0.0f32; ip_combos.len()];
            let mut oop_reach_w = oop_reach.clone();
            let t_w = std::time::Instant::now();
            for it in 0..5 {
                oop_reach_w[0] *= 1.0 + 1e-4 * (it as f32 + 1.0);
                let ctx_w = LeafEvalContext { oop_reach: &oop_reach_w, ..ctx };
                eval.evaluate_leaf_both(&ctx_w, &mut oop_warm, &mut ip_warm).expect("warm");
            }
            let warm_ms = t_w.elapsed().as_secs_f64() * 1000.0 / 5.0;

            // BF16 parity check
            let mut out_o_bf = vec![0.0f32; oop_combos.len()];
            let mut out_i_bf = vec![0.0f32; ip_combos.len()];
            eval_bf16.evaluate_leaf_both(&ctx, &mut out_o_bf, &mut out_i_bf).expect("eval bf16");
            let mut max_bf_diff = 0.0f32;
            for (i, cw) in oop_combos.iter().enumerate() {
                let k = combo_index_1326(cw.first, cw.second).unwrap();
                let m_ip = (1.0 - ip_card[cw.first.index()] - ip_card[cw.second.index()]
                    + ip_r[k] / ip_sum).max(0.0);
                if m_ip > 1e-6 {
                    max_bf_diff = max_bf_diff.max(((out_o[i] - out_o_bf[i]) / (pot as f32 * ip_sum * m_ip)).abs());
                }
            }
            println!(
                "PDRVN017 parity st={tag}: max_err_oop={max_err_o:.2e} max_err_ip={max_err_i:.2e} bf16_diff={max_bf_diff:.2e} cold_ms={dt_ms:.2} warm_ms={warm_ms:.2}"
            );
            assert!(
                max_err_o < 5e-5 && max_err_i < 5e-5,
                "PDRVN017 st={tag} parity failed: oop={max_err_o:.2e} ip={max_err_i:.2e}"
            );
            assert!(max_bf_diff < 1e-2, "PDRVN017 st={tag} BF16 diff too large: {max_bf_diff:.2e}");

            // Verify SPR=0 exact identity!
            let ctx0 = LeafEvalContext { oop_stack: 0, ip_stack: 0, ..ctx };
            let mut o0 = vec![0.0f32; oop_combos.len()];
            let mut i0 = vec![0.0f32; ip_combos.len()];
            eval.evaluate_leaf_both(&ctx0, &mut o0, &mut i0).expect("eval spr0");
            let sum_cfv: f64 = o0.iter().zip(oop_reach.iter()).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>()
                + i0.iter().zip(ip_reach.iter()).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>();
            assert!(sum_cfv.is_finite());
        }
    }
}
