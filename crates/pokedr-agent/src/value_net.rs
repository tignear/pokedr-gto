use crate::belief::{NUM_PRIVATE_COMBOS, combo_index_1326};
use pokedr_core::{Board, ComboWeight, LeafEvalContext, LeafValueEvaluator, Player};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const PDRVN_MAGIC: &[u8; 8] = b"PDRVN001";
pub const VNET_BOARD_DIM: usize = 52;
pub const VNET_META_DIM: usize = 5;
pub const VNET_IN_DIM: usize = VNET_BOARD_DIM + NUM_PRIVATE_COMBOS * 2 + VNET_META_DIM; // 2709
pub const VNET_OUT_DIM: usize = NUM_PRIVATE_COMBOS * 2; // 2652

#[derive(Debug, Clone)]
pub struct LayerNormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LinearWeights {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim, in_dim]`.
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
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
    pub in_norm: LayerNormWeights,
    pub blocks: Vec<ResBlockWeights>,
    pub out_norm: LayerNormWeights,
    pub out_proj: LinearWeights,
}

impl ValueNetModel {
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let mut reader = BufReader::new(file);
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
        Ok(Self {
            in_dim,
            hidden_dim,
            out_dim,
            street_tag,
            in_proj,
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
        let zero_lin = |i: usize, o: usize, bias_val: f32| LinearWeights {
            in_dim: i,
            out_dim: o,
            weight: vec![0.0; i * o],
            bias: vec![bias_val; o],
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
        Self {
            in_dim: VNET_IN_DIM,
            hidden_dim,
            out_dim: VNET_OUT_DIM,
            street_tag,
            in_proj: zero_lin(VNET_IN_DIM, hidden_dim, 0.0),
            in_norm: zero_ln(hidden_dim),
            blocks,
            out_norm: zero_ln(hidden_dim),
            out_proj: zero_lin(hidden_dim, VNET_OUT_DIM, 0.5),
        }
    }

    /// Run a forward pass over `input` (`len == VNET_IN_DIM`), writing `out` (`len == VNET_OUT_DIM`).
    pub fn forward(&self, input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        let h = self.hidden_dim;
        let mut state = vec![0.0f32; h];
        let mut buf1 = vec![0.0f32; h];
        let mut buf2 = vec![0.0f32; h];

        // Sparse-friendly first projection: input is ~70% zeros (board + pruned ranges).
        linear_forward_sparse(&self.in_proj, input, &mut buf1);
        layer_norm_into(&self.in_norm, &buf1, &mut state);
        silu_inplace(&mut state);

        for block in &self.blocks {
            layer_norm_into(&block.norm1, &state, &mut buf1);
            linear_forward(&block.fc1, &buf1, &mut buf2);
            silu_inplace(&mut buf2);
            layer_norm_into(&block.norm2, &buf2, &mut buf1);
            linear_forward(&block.fc2, &buf1, &mut buf2);
            for (s, d) in state.iter_mut().zip(&buf2) {
                *s += *d;
            }
        }

        layer_norm_into(&self.out_norm, &state, &mut buf1);
        linear_forward(&self.out_proj, &buf1, out);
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

/// `pokedr_core::LeafValueEvaluator` backed by a trained `.pdrvn` Value Network with
/// exact structural zero-sum projection and blocker-aware reach scaling.
#[derive(Debug)]
pub struct ValueNetLeafEvaluator {
    model: ValueNetModel,
}

impl ValueNetLeafEvaluator {
    pub fn new(model: ValueNetModel) -> Self {
        Self { model }
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        Ok(Self::new(ValueNetModel::load_file(path)?))
    }
}

impl LeafValueEvaluator for ValueNetLeafEvaluator {
    fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String> {
        out.fill(0.0);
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

        if oop_sum <= 1e-12 || ip_sum <= 1e-12 {
            return Ok(());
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
        let input = encode_pbs_input(ctx.board, ctx.pot, eff_stack, &oop_norm, &ip_norm);
        let mut raw_out = vec![0.0f32; VNET_OUT_DIM];
        self.model.forward(&input, &mut raw_out);
        let pred_oop = &raw_out[..NUM_PRIVATE_COMBOS];
        let pred_ip = &raw_out[NUM_PRIVATE_COMBOS..];

        // Exact non-blocked opponent mass per combo + total non-colliding pair mass M.
        // Model outputs `pred_own[idx]`: conditional pot-fraction EV per non-blocked opponent mass.
        let mut total_pair_mass = 0.0f32;
        let mut ev_oop = 0.0f32;
        for cw in ctx.oop_combos {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let r_h = oop_norm[idx];
                if r_h <= 0.0 {
                    continue;
                }
                let m_ip = (1.0 - ip_card_sum[cw.first.index()] - ip_card_sum[cw.second.index()]
                    + ip_norm[idx])
                    .max(0.0);
                total_pair_mass += r_h * m_ip;
                ev_oop += r_h * m_ip * pred_oop[idx];
            }
        }
        let mut ev_ip = 0.0f32;
        for cw in ctx.ip_combos {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let r_v = ip_norm[idx];
                if r_v > 0.0 {
                    let m_oop = (1.0
                        - oop_card_sum[cw.first.index()]
                        - oop_card_sum[cw.second.index()]
                        + oop_norm[idx])
                        .max(0.0);
                    ev_ip += r_v * m_oop * pred_ip[idx];
                }
            }
        }

        if total_pair_mass <= 1e-12 {
            return Ok(());
        }
        // DeepStack zero-sum projection in conditional EV space:
        // subtracting `shift` from both sides guarantees ev_oop' + ev_ip' == total_pair_mass.
        let shift = 0.5 * (ev_oop + ev_ip - total_pair_mass) / total_pair_mass;

        let pot_f = ctx.pot as f32;
        let spr = eff_stack as f32 / pot_f.max(1.0);
        let own_commit = match ctx.update_player {
            Player::Oop => ctx.oop_total_commit,
            Player::Ip => ctx.ip_total_commit,
        } as f32;

        let (own_combos, pred_own, opp_norm, opp_card_sum, opp_sum) = match ctx.update_player {
            Player::Oop => (ctx.oop_combos, pred_oop, &ip_norm, &ip_card_sum, ip_sum),
            Player::Ip => (ctx.ip_combos, pred_ip, &oop_norm, &oop_card_sum, oop_sum),
        };

        write_projected_cfv(
            ctx.board,
            own_combos,
            pred_own,
            opp_norm,
            opp_card_sum,
            opp_sum,
            pot_f,
            spr,
            own_commit,
            shift,
            out,
        );
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn write_projected_cfv(
    board: &Board,
    own_combos: &[ComboWeight],
    pred_own: &[f32],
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
        let cond_ev = (pred_own[idx] - shift).clamp(0.0, max_cond);
        out[i] = opp_sum * m_opp * (pot_f * cond_ev - own_commit);
    }
}

#[inline]
fn silu_inplace(xs: &mut [f32]) {
    for x in xs {
        let v = *x;
        *x = v / (1.0 + (-v).exp());
    }
}

fn layer_norm_into(ln: &LayerNormWeights, x: &[f32], out: &mut [f32]) {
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
    // 8-way accumulator unroll encourages LLVM AVX-512 / AVX2 FMA vectorization.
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

fn linear_forward(lin: &LinearWeights, x: &[f32], out: &mut [f32]) {
    let in_dim = lin.in_dim;
    for (row_idx, (o, &b)) in out.iter_mut().zip(&lin.bias).enumerate() {
        let row = &lin.weight[row_idx * in_dim..(row_idx + 1) * in_dim];
        *o = b + dot_f32(row, x);
    }
}

fn linear_forward_sparse(lin: &LinearWeights, x: &[f32], out: &mut [f32]) {
    let in_dim = lin.in_dim;
    let nz: Vec<(usize, f32)> = x
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v != 0.0).then_some((i, v)))
        .collect();
    if nz.len() * 3 >= in_dim {
        linear_forward(lin, x, out);
        return;
    }
    for (row_idx, (o, &b)) in out.iter_mut().zip(&lin.bias).enumerate() {
        let row = &lin.weight[row_idx * in_dim..(row_idx + 1) * in_dim];
        let mut acc = b;
        for &(i, v) in &nz {
            acc += row[i] * v;
        }
        *o = acc;
    }
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("failed to read u32: {e}"))?;
    Ok(u32::from_le_bytes(buf))
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes())
        .map_err(|e| format!("failed to write u32: {e}"))
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; len * 4];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("failed to read f32 vec of len {len}: {e}"))?;
    let mut out = Vec::with_capacity(len);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&bytes)
        .map_err(|e| format!("failed to write f32 slice: {e}"))
}

fn read_ln<R: Read>(r: &mut R, dim: usize) -> Result<LayerNormWeights, String> {
    Ok(LayerNormWeights {
        weight: read_f32_vec(r, dim)?,
        bias: read_f32_vec(r, dim)?,
    })
}

fn write_ln<W: Write>(w: &mut W, ln: &LayerNormWeights) -> Result<(), String> {
    write_f32_slice(w, &ln.weight)?;
    write_f32_slice(w, &ln.bias)
}

fn read_linear<R: Read>(r: &mut R, in_dim: usize, out_dim: usize) -> Result<LinearWeights, String> {
    Ok(LinearWeights {
        in_dim,
        out_dim,
        weight: read_f32_vec(r, in_dim * out_dim)?,
        bias: read_f32_vec(r, out_dim)?,
    })
}

fn write_linear<W: Write>(w: &mut W, lin: &LinearWeights) -> Result<(), String> {
    write_f32_slice(w, &lin.weight)?;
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
    }
}
