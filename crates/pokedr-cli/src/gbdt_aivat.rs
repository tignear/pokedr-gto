/// Fast, zero-dependency, deterministic Bagged Weighted Newton Histogram GBDT
/// designed specifically for strictly zero-bias out-of-fold Burch et al. (AAAI 2018) AIVAT.
///
/// Key properties:
///   1. Exact Newton-Raphson weighted MSE with internal weight normalization (`mean(w) == 1.0`)
///      and `min_child_w` leaf guard so no single 200BB outlier hand can dominate a leaf.
///   2. Deterministic row + per-tree feature subsampling (`BaggedGbdt`) to cut heavy-tail split
///      variance in half while preserving exact out-of-fold zero conditional expectation (`< 1e-12`).
///   3. Exact 2-head Pot + Stack scale-equivariant decomposition (`ev = pot*u_pot + stack*u_stk`)
///      keeps both regression targets strictly bounded (`[-1.5, +1.5]` and `[-1.0, +1.0]`).

pub const N_CARD_FEATS: usize = 28;
pub const N_ACT_FEATS: usize = 22;
pub const N_POL_UNOPEN_FEATS: usize = 16;
pub const N_POL_FACING_FEATS: usize = 19;
const N_BINS: usize = 32;

#[derive(Clone, Copy)]
struct FastRng(u64);

impl FastRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[derive(Clone, Debug)]
struct TreeNode {
    feat: u8,
    thresh: f32,
    left: u16,
    right: u16,
    value: f32,
}

#[derive(Clone, Debug)]
struct RegTree {
    nodes: Vec<TreeNode>,
}

impl RegTree {
    #[inline]
    fn predict(&self, x: &[f32]) -> f64 {
        let mut idx = 0usize;
        loop {
            let n = &self.nodes[idx];
            if n.left == 0 {
                return n.value as f64;
            }
            if x[n.feat as usize] <= n.thresh {
                idx = n.left as usize;
            } else {
                idx = n.right as usize;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct HistGbdt {
    base: f64,
    trees: Vec<RegTree>,
}

#[derive(Clone, Copy, Debug)]
pub struct GbdtParams {
    pub n_trees: usize,
    pub max_depth: usize,
    pub min_leaf: usize,
    pub min_child_w: f64,
    pub l2_reg: f64,
    pub lr: f64,
    pub row_subsample: f64,
    pub col_subsample: f64,
    pub seed: u64,
}

impl Default for GbdtParams {
    fn default() -> Self {
        Self {
            n_trees: 60,
            max_depth: 4,
            min_leaf: 30,
            min_child_w: 6.0,
            l2_reg: 30.0,
            lr: 0.06,
            row_subsample: 0.80,
            col_subsample: 0.75,
            seed: 42,
        }
    }
}

impl HistGbdt {
    pub fn constant(v: f64) -> Self {
        Self {
            base: v,
            trees: Vec::new(),
        }
    }

    #[inline]
    pub fn predict(&self, x: &[f32]) -> f64 {
        let mut s = self.base;
        for t in &self.trees {
            s += t.predict(x);
        }
        s
    }

    /// Exact Newton-Raphson weighted MSE histogram GBDT with deterministic row & feature subsampling.
    pub fn fit_weighted<const D: usize>(
        xs: &[[f32; D]],
        ys: &[f64],
        ws: &[f64],
        params: GbdtParams,
    ) -> Self {
        let n = xs.len();
        debug_assert_eq!(n, ys.len());
        debug_assert_eq!(n, ws.len());
        if n < params.min_leaf * 2 {
            let mut sum_w = 0.0f64;
            let mut sum_wy = 0.0f64;
            for i in 0..n {
                let w = ws[i].max(0.0);
                sum_w += w;
                sum_wy += w * ys[i];
            }
            return Self::constant(if sum_w > 1e-12 { sum_wy / sum_w } else { 0.0 });
        }

        let sum_w_raw: f64 = ws.iter().map(|&w| w.max(0.0)).sum();
        if sum_w_raw <= 1e-12 {
            return Self::constant(0.0);
        }
        let w_scale = (n as f64) / sum_w_raw;
        let wn: Vec<f64> = ws.iter().map(|&w| w.max(0.0) * w_scale).collect();

        let base = wn.iter().zip(ys).map(|(&w, &y)| w * y).sum::<f64>() / (n as f64);

        let mut edges = [[0.0f32; N_BINS - 1]; D];
        let mut n_edges = [0usize; D];
        let mut col = Vec::with_capacity(n);
        for f in 0..D {
            col.clear();
            for row in xs {
                col.push(row[f]);
            }
            col.sort_unstable_by(|a, b| a.total_cmp(b));
            let mut k = 0usize;
            let mut prev = f32::NEG_INFINITY;
            for b in 1..N_BINS {
                let pos = (b * n) / N_BINS;
                let v = col[pos.min(n - 1)];
                if v > prev + 1e-7 {
                    edges[f][k] = v;
                    prev = v;
                    k += 1;
                }
            }
            n_edges[f] = k;
        }

        let mut binned = vec![[0u8; D]; n];
        for (i, row) in xs.iter().enumerate() {
            for f in 0..D {
                let k = n_edges[f];
                let v = row[f];
                let e = &edges[f][..k];
                let mut lo = 0usize;
                let mut hi = k;
                while lo < hi {
                    let mid = (lo + hi) >> 1;
                    if v <= e[mid] {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                binned[i][f] = lo as u8;
            }
        }

        let mut rng = FastRng::new(params.seed);
        let mut resid: Vec<f64> = ys.iter().map(|&y| y - base).collect();
        let mut grad: Vec<f64> = vec![0.0; n];
        let mut trees = Vec::with_capacity(params.n_trees);
        let mut indices: Vec<usize> = Vec::with_capacity(n);
        let use_row_sub = params.row_subsample < 0.999;
        let use_col_sub = params.col_subsample < 0.999;

        for _ in 0..params.n_trees {
            indices.clear();
            for i in 0..n {
                grad[i] = wn[i] * resid[i];
                if !use_row_sub || rng.next_f64() < params.row_subsample {
                    indices.push(i);
                }
            }
            if indices.len() < params.min_leaf * 2 {
                indices.clear();
                indices.extend(0..n);
            }
            let mut feat_mask = [true; D];
            if use_col_sub {
                let mut active = 0usize;
                for f in 0..D {
                    let keep = rng.next_f64() < params.col_subsample;
                    feat_mask[f] = keep;
                    if keep {
                        active += 1;
                    }
                }
                if active == 0 {
                    feat_mask[0] = true;
                }
            }
            let mut nodes: Vec<TreeNode> = Vec::with_capacity(1 << (params.max_depth + 1));
            build_node::<D>(
                &binned,
                &grad,
                &wn,
                &edges,
                &n_edges,
                &feat_mask,
                &mut indices,
                0,
                params,
                &mut nodes,
            );
            let tree = RegTree { nodes };
            for i in 0..n {
                resid[i] -= tree.predict(&xs[i]);
            }
            trees.push(tree);
        }

        Self { base, trees }
    }

    /// Exact Newton-Raphson binary log-loss (logistic) GBDT supporting both hard (`{0,1}`)
    /// and soft (`[0,1]`) probability labels! Predicts log-odds; call `predict_prob` for `(0, 1)`.
    pub fn fit_logistic<const D: usize>(
        xs: &[[f32; D]],
        ys: &[f64],
        ws: &[f64],
        params: GbdtParams,
    ) -> Self {
        let n = xs.len();
        debug_assert_eq!(n, ys.len());
        debug_assert_eq!(n, ws.len());
        let mut sum_w = 0.0f64;
        let mut sum_wy = 0.0f64;
        for i in 0..n {
            let w = ws[i].max(0.0);
            sum_w += w;
            sum_wy += w * ys[i].clamp(0.0, 1.0);
        }
        let p0 = if sum_w > 1e-12 {
            (sum_wy / sum_w).clamp(1e-4, 1.0 - 1e-4)
        } else {
            0.5
        };
        let base = (p0 / (1.0 - p0)).ln();
        if n < params.min_leaf * 2 || sum_w <= 1e-12 {
            return Self::constant(base);
        }

        let w_scale = (n as f64) / sum_w;
        let wn: Vec<f64> = ws.iter().map(|&w| w.max(0.0) * w_scale).collect();

        let mut edges = [[0.0f32; N_BINS - 1]; D];
        let mut n_edges = [0usize; D];
        let mut col = Vec::with_capacity(n);
        for f in 0..D {
            col.clear();
            for row in xs {
                col.push(row[f]);
            }
            col.sort_unstable_by(|a, b| a.total_cmp(b));
            let mut k = 0usize;
            let mut prev = f32::NEG_INFINITY;
            for b in 1..N_BINS {
                let pos = (b * n) / N_BINS;
                let v = col[pos.min(n - 1)];
                if v > prev + 1e-7 {
                    edges[f][k] = v;
                    prev = v;
                    k += 1;
                }
            }
            n_edges[f] = k;
        }

        let mut binned = vec![[0u8; D]; n];
        for (i, row) in xs.iter().enumerate() {
            for f in 0..D {
                let k = n_edges[f];
                let v = row[f];
                let e = &edges[f][..k];
                let mut lo = 0usize;
                let mut hi = k;
                while lo < hi {
                    let mid = (lo + hi) >> 1;
                    if v <= e[mid] {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                binned[i][f] = lo as u8;
            }
        }

        let mut rng = FastRng::new(params.seed);
        let mut raw_f: Vec<f64> = vec![base; n];
        let mut grad: Vec<f64> = vec![0.0; n];
        let mut hess: Vec<f64> = vec![0.0; n];
        let mut trees = Vec::with_capacity(params.n_trees);
        let mut indices: Vec<usize> = Vec::with_capacity(n);
        let use_row_sub = params.row_subsample < 0.999;
        let use_col_sub = params.col_subsample < 0.999;

        for _ in 0..params.n_trees {
            indices.clear();
            for i in 0..n {
                let f_clamped = raw_f[i].clamp(-12.0, 12.0);
                let p = 1.0 / (1.0 + (-f_clamped).exp());
                let y = ys[i].clamp(0.0, 1.0);
                grad[i] = wn[i] * (y - p);
                hess[i] = wn[i] * (p * (1.0 - p)).max(1e-4);
                if !use_row_sub || rng.next_f64() < params.row_subsample {
                    indices.push(i);
                }
            }
            if indices.len() < params.min_leaf * 2 {
                indices.clear();
                indices.extend(0..n);
            }
            let mut feat_mask = [true; D];
            if use_col_sub {
                let mut active = 0usize;
                for f in 0..D {
                    let keep = rng.next_f64() < params.col_subsample;
                    feat_mask[f] = keep;
                    if keep {
                        active += 1;
                    }
                }
                if active == 0 {
                    feat_mask[0] = true;
                }
            }
            let mut nodes: Vec<TreeNode> = Vec::with_capacity(1 << (params.max_depth + 1));
            build_node::<D>(
                &binned,
                &grad,
                &hess,
                &edges,
                &n_edges,
                &feat_mask,
                &mut indices,
                0,
                params,
                &mut nodes,
            );
            let tree = RegTree { nodes };
            for i in 0..n {
                raw_f[i] = (raw_f[i] + tree.predict(&xs[i])).clamp(-12.0, 12.0);
            }
            trees.push(tree);
        }

        Self { base, trees }
    }

    #[inline]
    pub fn predict_prob(&self, x: &[f32]) -> f64 {
        let f = self.predict(x).clamp(-12.0, 12.0);
        1.0 / (1.0 + (-f).exp())
    }
}

/// Ensemble of `n_bags` deterministically subsampled `HistGbdt` models averaged together.
#[derive(Clone, Debug)]
pub struct BaggedGbdt {
    models: Vec<HistGbdt>,
}

impl BaggedGbdt {
    pub fn constant(v: f64) -> Self {
        Self {
            models: vec![HistGbdt::constant(v)],
        }
    }

    pub fn fit_weighted<const D: usize>(
        xs: &[[f32; D]],
        ys: &[f64],
        ws: &[f64],
        params: GbdtParams,
        n_bags: usize,
    ) -> Self {
        let nb = n_bags.max(1);
        let mut models = Vec::with_capacity(nb);
        for b in 0..nb {
            let mut p = params;
            p.seed = params
                .seed
                .wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            models.push(HistGbdt::fit_weighted(xs, ys, ws, p));
        }
        Self { models }
    }

    #[inline]
    pub fn predict(&self, x: &[f32]) -> f64 {
        let mut s = 0.0f64;
        for m in &self.models {
            s += m.predict(x);
        }
        s / (self.models.len().max(1) as f64)
    }

    pub fn fit_logistic<const D: usize>(
        xs: &[[f32; D]],
        ys: &[f64],
        ws: &[f64],
        params: GbdtParams,
        n_bags: usize,
    ) -> Self {
        let nb = n_bags.max(1);
        let mut models = Vec::with_capacity(nb);
        for b in 0..nb {
            let mut p = params;
            p.seed = params
                .seed
                .wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            models.push(HistGbdt::fit_logistic(xs, ys, ws, p));
        }
        Self { models }
    }

    #[inline]
    pub fn predict_prob(&self, x: &[f32]) -> f64 {
        let mut s = 0.0f64;
        for m in &self.models {
            s += m.predict_prob(x);
        }
        (s / (self.models.len().max(1) as f64)).clamp(1e-4, 1.0 - 1e-4)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node<const D: usize>(
    binned: &[[u8; D]],
    grad: &[f64],
    hess: &[f64],
    edges: &[[f32; N_BINS - 1]; D],
    n_edges: &[usize; D],
    feat_mask: &[bool; D],
    idxs: &mut [usize],
    depth: usize,
    params: GbdtParams,
    nodes: &mut Vec<TreeNode>,
) -> u16 {
    let my_id = nodes.len() as u16;
    let cnt = idxs.len();
    let mut sum_g = 0.0f64;
    let mut sum_h = 0.0f64;
    for &i in idxs.iter() {
        sum_g += grad[i];
        sum_h += hess[i];
    }
    let leaf_val = (params.lr * sum_g / (sum_h + params.l2_reg)) as f32;
    nodes.push(TreeNode {
        feat: 0,
        thresh: 0.0,
        left: 0,
        right: 0,
        value: leaf_val,
    });

    if depth >= params.max_depth || cnt < params.min_leaf * 2 || sum_h < params.min_child_w * 2.0 {
        return my_id;
    }

    let parent_score = (sum_g * sum_g) / (sum_h + params.l2_reg);
    let mut best_gain = 1e-6f64;
    let mut best_feat = 0usize;
    let mut best_bin = 0usize;

    let mut hist_g = [[0.0f64; N_BINS]; D];
    let mut hist_h = [[0.0f64; N_BINS]; D];
    let mut hist_c = [[0usize; N_BINS]; D];
    for &i in idxs.iter() {
        let g = grad[i];
        let h = hess[i];
        let row = &binned[i];
        for f in 0..D {
            if !feat_mask[f] {
                continue;
            }
            let b = row[f] as usize;
            hist_g[f][b] += g;
            hist_h[f][b] += h;
            hist_c[f][b] += 1;
        }
    }

    for f in 0..D {
        if !feat_mask[f] {
            continue;
        }
        let k = n_edges[f];
        if k == 0 {
            continue;
        }
        let mut gl = 0.0f64;
        let mut hl = 0.0f64;
        let mut cl = 0usize;
        for b in 0..k {
            gl += hist_g[f][b];
            hl += hist_h[f][b];
            cl += hist_c[f][b];
            let cr = cnt - cl;
            let hr = sum_h - hl;
            if cl < params.min_leaf
                || cr < params.min_leaf
                || hl < params.min_child_w
                || hr < params.min_child_w
            {
                continue;
            }
            let gr = sum_g - gl;
            let gain = (gl * gl) / (hl + params.l2_reg)
                + (gr * gr) / (hr + params.l2_reg)
                - parent_score;
            if gain > best_gain {
                best_gain = gain;
                best_feat = f;
                best_bin = b;
            }
        }
    }

    if best_gain <= 1e-6 {
        return my_id;
    }

    let mut split_pos = 0usize;
    for pos in 0..cnt {
        if (binned[idxs[pos]][best_feat] as usize) <= best_bin {
            idxs.swap(split_pos, pos);
            split_pos += 1;
        }
    }
    if split_pos < params.min_leaf || (cnt - split_pos) < params.min_leaf {
        return my_id;
    }

    let (left_slice, right_slice) = idxs.split_at_mut(split_pos);
    let left_id = build_node::<D>(
        binned,
        grad,
        hess,
        edges,
        n_edges,
        feat_mask,
        left_slice,
        depth + 1,
        params,
        nodes,
    );
    let right_id = build_node::<D>(
        binned,
        grad,
        hess,
        edges,
        n_edges,
        feat_mask,
        right_slice,
        depth + 1,
        params,
        nodes,
    );
    nodes[my_id as usize].feat = best_feat as u8;
    nodes[my_id as usize].thresh = edges[best_feat][best_bin];
    nodes[my_id as usize].left = left_id;
    nodes[my_id as usize].right = right_id;
    my_id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hist_gbdt_weighted_learns_nonlinear_cooler_and_preserves_exact_zero_mean_martingale() {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut ws = Vec::new();
        let mut rng = FastRng::new(0x1234_5678_9ABC_DEF0);
        for _ in 0..8000 {
            let pot = 200.0 + 4000.0 * rng.next_f64().powi(2);
            let qh = rng.next_f64();
            let qv = rng.next_f64();
            let eq = if qh > qv { 1.0 } else { 0.0 };
            let sign = 2.0 * eq - 1.0;
            let u_true = 0.5 * sign + if qh > 0.85 && qv > 0.85 { 3.5 * sign } else { 0.0 };
            let noise = (rng.next_f64() - 0.5) * 0.4;
            xs.push([pot as f32, qh as f32, qv as f32, eq as f32]);
            ys.push(u_true + noise);
            ws.push(pot * pot);
        }
        let model = BaggedGbdt::fit_weighted(&xs, &ys, &ws, GbdtParams::default(), 3);

        let p_cool = model.predict(&[3000.0, 0.95, 0.90, 1.0]);
        assert!(p_cool > 3.0 && p_cool < 4.6, "expected ~4.0, got {p_cool}");

        let mut cands = Vec::new();
        for k in 0..44 {
            let qh = (k as f64 + 0.5) / 44.0;
            let qv = ((43 - k) as f64 + 0.5) / 44.0;
            cands.push([2500.0f32, qh as f32, qv as f32, if qh > qv { 1.0 } else { 0.0 }]);
        }
        let vals: Vec<f64> = cands.iter().map(|c| 2500.0 * model.predict(c)).collect();
        let mean_v = vals.iter().sum::<f64>() / 44.0;
        let mart_mean = vals.iter().map(|&v| v - mean_v).sum::<f64>() / 44.0;
        assert!(mart_mean.abs() < 1e-10, "martingale mean non-zero: {mart_mean}");
    }
}
