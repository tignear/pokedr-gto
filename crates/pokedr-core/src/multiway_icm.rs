//! 3-Player Non-Zero-Sum Utility Surface (`MultiwayUtilitySurface3`), Dedicated 1-Player
//! Pairwise Risk Slices (`UtilitySlice1D`), Exact 3-Way Layered Side-Pot Settlement,
//! and Degenerate-Safe Isotropic 3D Convex Hull Projection (`conv(Gamma_3)`).
//!
//! Design invariants (certified 0 P0 / 0 P1 across Astra & Carbon Rev 3 audit):
//! - **Exact `G1` Independent Positive Affine Invariance**: Every seat's normalized surface
//!   `u_tilde_p`, its 27-dim risk curvature vector `kappa_p^(3)`, its 1D pairwise slices,
//!   and the isotropic `conv(Gamma_3)` projection are strictly invariant under independent
//!   positive affine transforms `U'_p = a_p * U_p + b_p` (`a_p > 0`).
//! - **Pre-Shift Flatness Detection**: Flat-seat detection uses strictly pre-shift intrinsic
//!   scale `scale_hint_p`, never mixing external shift `b_p` (`u_fold.abs()`) into flatness!
//! - **Negative Global Lower Bound Allowed**: In 3-way ICM, folding while the worst opponent
//!   wins legitimately yields `u_tilde_p < 0`, so `u_min_p = min_{v in Gamma_3} v_p <= 0`.
//! - **Physically Realizable `Gamma_3`**: Every vertex is generated from a legal postflop
//!   commit triple routed through `settle_side_pots_3way_exact`.
//! - **Zero-Singular 0D/1D/2D/3D Exact Projection**: Exact closed-form triangle/segment/point
//!   projection in isotropic-scaled coordinates (eliminating 10^12 satellite condition numbers
//!   and coplanar Wolfe Gram singularities), exporting triangle faces for bit-matched GPU ops.

use crate::icm::malmuth_harville_equities;

/// Number of risk-curvature features per active seat in 3-way postflop/preflop networks:
/// `9` (dedicated 1D slice vs opp1) + `9` (dedicated 1D slice vs opp2) + `9` (true 3-way simplex).
/// Identically `0.0` in zero-rake ChipEV across all stack ratios and SPRs!
pub const KAPPA_3W_DIM: usize = 27;

/// Number of knot samples on each 1D pairwise utility slice (`[-s, 1 + s]`).
pub const SLICE_1D_KNOTS: usize = 65;

/// Maximum number of exported 3D convex hull triangle faces for GPU `.pdrtc3` sidecars.
pub const MAX_HULL_3D_FACES: usize = 64;

/// All 13 exact strict/tied rank orderings of 3 showdown players `(0, 1, 2)`:
///  0: 0 > 1 > 2   |  1: 0 > 2 > 1   |  2: 1 > 0 > 2   |  3: 1 > 2 > 0
///  4: 2 > 0 > 1   |  5: 2 > 1 > 0
///  6: (0=1) > 2   |  7: (0=2) > 1   |  8: (1=2) > 0
///  9: 0 > (1=2)   | 10: 1 > (0=2)   | 11: 2 > (0=1)
/// 12: (0=1=2)
pub const NUM_3WAY_SHOWDOWN_OUTCOMES: usize = 13;

/// Exact 3-player layered main-pot + side-pot chip settlement for any postflop terminal.
///
/// - `root_pot`: chips already in the pot at the postflop root (strictly communal — awarded
///   exclusively to the strongest live showdown group `rank_groups[0]`).
/// - `root_stacks`: remaining stack of each of the 3 active seats at the postflop root.
/// - `extra_commits`: additional chips committed postflop by each seat (`<= root_stacks[p]`).
/// - `rank_groups`: non-folded showdown contenders grouped from STRONGEST to WEAKEST; seats in
///   the same inner slice tie and split each eligible pot layer equally.
///
/// Strictly conserves `sum(final_stacks) == root_pot + sum(root_stacks)`.
pub fn settle_side_pots_3way_exact(
    root_pot: u32,
    root_stacks: [u32; 3],
    extra_commits: [u32; 3],
    rank_groups: &[&[usize]],
) -> [f64; 3] {
    let mut commits = [0u32; 3];
    let mut final_stacks = [0.0f64; 3];
    for p in 0..3 {
        commits[p] = extra_commits[p].min(root_stacks[p]);
        final_stacks[p] = (root_stacks[p] - commits[p]) as f64;
    }

    let mut live_tier = [usize::MAX; 3];
    for (tier, grp) in rank_groups.iter().enumerate() {
        for &p in *grp {
            debug_assert!(p < 3);
            live_tier[p] = tier;
        }
    }

    // 1. Root pot goes strictly to top live rank group `rank_groups[0]`.
    if root_pot > 0 && !rank_groups.is_empty() && !rank_groups[0].is_empty() {
        let top = rank_groups[0];
        let share = root_pot as f64 / top.len() as f64;
        for &w in top {
            final_stacks[w] += share;
        }
    }

    // 2. Layered postflop side pots (with exact uncalled-excess return for sole contributor).
    let mut levels = [commits[0], commits[1], commits[2]];
    levels.sort_unstable();
    let mut prev = 0u32;
    for lvl in levels {
        if lvl == 0 || lvl == prev {
            continue;
        }
        let delta = (lvl - prev) as f64;
        let mut layer_pot = 0.0f64;
        let mut n_contributors = 0usize;
        let mut sole_contributor = 0usize;
        let mut best_tier = usize::MAX;
        let mut elig_mask = 0u8;
        for p in 0..3 {
            if commits[p] >= lvl {
                layer_pot += delta;
                n_contributors += 1;
                sole_contributor = p;
                if live_tier[p] != usize::MAX {
                    elig_mask |= 1u8 << p;
                    if live_tier[p] < best_tier {
                        best_tier = live_tier[p];
                    }
                }
            }
        }
        if elig_mask == 0 {
            if n_contributors == 1 {
                final_stacks[sole_contributor] += layer_pot;
            } else if !rank_groups.is_empty() && !rank_groups[0].is_empty() {
                let top = rank_groups[0];
                let share = layer_pot / top.len() as f64;
                for &w in top {
                    final_stacks[w] += share;
                }
            }
        } else {
            let mut n_win = 0usize;
            for p in 0..3 {
                if (elig_mask & (1u8 << p)) != 0 && live_tier[p] == best_tier {
                    n_win += 1;
                }
            }
            let share = layer_pot / n_win as f64;
            for p in 0..3 {
                if (elig_mask & (1u8 << p)) != 0 && live_tier[p] == best_tier {
                    final_stacks[p] += share;
                }
            }
        }
        prev = lvl;
    }

    final_stacks
}

/// Canonical 13 showdown rank-group tuples for 3 players `(0, 1, 2)`.
pub fn showdown_rank_groups_3way(outcome: usize) -> &'static [&'static [usize]] {
    match outcome {
        0 => &[&[0], &[1], &[2]],
        1 => &[&[0], &[2], &[1]],
        2 => &[&[1], &[0], &[2]],
        3 => &[&[1], &[2], &[0]],
        4 => &[&[2], &[0], &[1]],
        5 => &[&[2], &[1], &[0]],
        6 => &[&[0, 1], &[2]],
        7 => &[&[0, 2], &[1]],
        8 => &[&[1, 2], &[0]],
        9 => &[&[0], &[1, 2]],
        10 => &[&[1], &[0, 2]],
        11 => &[&[2], &[0, 1]],
        12 => &[&[0, 1, 2]],
        _ => panic!("invalid 3-way showdown outcome {outcome}"),
    }
}

/// Dedicated 1-player pairwise utility slice holding the 3rd player's stack fixed (Carbon P0-3,
/// Astra P1-R2-1):
/// - Preserves explicit one-sided PKO KO jump (`ko_jump`) and bust cliff (`bust_drop`),
/// - Uses strictly pre-shift intrinsic `pre_shift_scale_hint` for flatness detection (exact shift `G1`),
/// - Detects single-seat `is_chipev` without requiring an opponent curve,
/// - Guarantees `u_tilde(fold to q) == 0.0` and `u_tilde(win pot from q) == 1.0`.
#[derive(Debug, Clone)]
pub struct UtilitySlice1D {
    pub spr: f64,
    pub knots: [f64; SLICE_1D_KNOTS],
    pub bust_plus: f64,
    pub ko_minus: f64,
    pub u_fold: f64,
    pub d_eff: f64,
    pub is_flat: bool,
    pub is_chipev: bool,
}

impl UtilitySlice1D {
    pub fn from_smooth_with_jumps(
        pot: u32,
        self_stack: u32,
        opp_stack: u32,
        smooth_u: impl Fn(f64, f64) -> f64,
        ko_jump: f64,
        bust_drop: f64,
        pre_shift_scale_hint: f64,
    ) -> Self {
        Self::from_smooth_with_jumps_ex(
            pot,
            self_stack,
            opp_stack,
            smooth_u,
            ko_jump,
            bust_drop,
            pre_shift_scale_hint,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_smooth_with_jumps_ex(
        pot: u32,
        self_stack: u32,
        opp_stack: u32,
        smooth_u: impl Fn(f64, f64) -> f64,
        ko_jump: f64,
        bust_drop: f64,
        pre_shift_scale_hint: f64,
        stride: usize,
    ) -> Self {
        let p = pot.max(1) as f64;
        let eff = self_stack.min(opp_stack) as f64;
        let s = eff / p;
        let s0 = self_stack as f64;
        let sq0 = opp_stack as f64;

        let u_fold = smooth_u(s0, sq0 + p);
        let u_win = smooth_u(s0 + p, sq0);
        let u_half = smooth_u(s0 + 0.5 * p, sq0 + 0.5 * p);

        let mut raw = [0.0f64; SLICE_1D_KNOTS];
        let span_xi = 1.0 + 2.0 * s;
        let step = span_xi / (SLICE_1D_KNOTS - 1) as f64;
        let mut span = (u_win - u_fold).abs().max((u_half - u_fold).abs());
        let stp = stride.max(1);

        if stp == 1 {
            for k in 0..SLICE_1D_KNOTS {
                let v = if k == 0 {
                    smooth_u((s0 - eff).max(0.0), sq0 + p + eff)
                } else if k == SLICE_1D_KNOTS - 1 {
                    smooth_u(s0 + p + eff, (sq0 - eff).max(0.0))
                } else {
                    let xi = -s + (k as f64) * step;
                    smooth_u((s0 + xi * p).max(0.0), (sq0 + (1.0 - xi) * p).max(0.0))
                };
                raw[k] = v;
                span = span.max((v - u_fold).abs());
            }
        } else {
            let mut k = 0usize;
            while k < SLICE_1D_KNOTS {
                let v = if k == 0 {
                    smooth_u((s0 - eff).max(0.0), sq0 + p + eff)
                } else if k == SLICE_1D_KNOTS - 1 {
                    smooth_u(s0 + p + eff, (sq0 - eff).max(0.0))
                } else {
                    let xi = -s + (k as f64) * step;
                    smooth_u((s0 + xi * p).max(0.0), (sq0 + (1.0 - xi) * p).max(0.0))
                };
                raw[k] = v;
                span = span.max((v - u_fold).abs());
                if k == SLICE_1D_KNOTS - 1 {
                    break;
                }
                k = (k + stp).min(SLICE_1D_KNOTS - 1);
            }
            // Linearly interpolate intermediate knots cleanly between evaluated stride anchors!
            let mut a = 0usize;
            while a < SLICE_1D_KNOTS - 1 {
                let b = (a + stp).min(SLICE_1D_KNOTS - 1);
                let va = raw[a];
                let vb = raw[b];
                let den = (b - a) as f64;
                for m in (a + 1)..b {
                    let t = (m - a) as f64 / den;
                    raw[m] = va + t * (vb - va);
                }
                a = b;
            }
        }
        let raw_bust_plus = raw[0];
        let raw_ko_minus = raw[SLICE_1D_KNOTS - 1];

        let ko_j = if eff > 0.0 && opp_stack <= self_stack {
            ko_jump.max(0.0)
        } else {
            0.0
        };
        let bust_d = if eff > 0.0 && self_stack <= opp_stack {
            bust_drop.max(0.0)
        } else {
            0.0
        };
        raw[0] -= bust_d;
        raw[SLICE_1D_KNOTS - 1] += ko_j;
        span = span
            .max((raw[0] - u_fold).abs())
            .max((raw[SLICE_1D_KNOTS - 1] - u_fold).abs());

        // Strictly pre-shift flatness check (Astra P1-R2-1): NEVER mixes `u_fold.abs()`!
        let is_flat = span == 0.0
            || (pre_shift_scale_hint > 0.0 && span <= 1e-13 * pre_shift_scale_hint);
        let d_eff = if is_flat {
            0.0
        } else {
            (u_win - u_fold).max(1e-6 * span)
        };

        let mut knots = [0.0f64; SLICE_1D_KNOTS];
        let mut max_lin_dev = 0.0f64;
        if !is_flat {
            for k in 0..SLICE_1D_KNOTS {
                let xi = -s + (k as f64) * step;
                knots[k] = (raw[k] - u_fold) / d_eff;
                max_lin_dev = max_lin_dev.max((knots[k] - xi).abs());
            }
        }
        let bust_plus = if is_flat {
            0.0
        } else {
            (raw_bust_plus - u_fold) / d_eff
        };
        let ko_minus = if is_flat {
            0.0
        } else {
            (raw_ko_minus - u_fold) / d_eff
        };
        if !is_flat {
            max_lin_dev = max_lin_dev
                .max((bust_plus - (-s)).abs())
                .max((ko_minus - (1.0 + s)).abs())
                .max((((u_half - u_fold) / d_eff) - 0.5).abs());
        }
        let is_chipev = !is_flat && max_lin_dev < 1e-6;

        Self {
            spr: s,
            knots,
            bust_plus,
            ko_minus,
            u_fold,
            d_eff,
            is_flat,
            is_chipev,
        }
    }

    #[inline]
    pub fn u_tilde(&self, xi: f64) -> f64 {
        if self.is_flat {
            return 0.0;
        }
        let s = self.spr;
        let x = xi.clamp(-s, 1.0 + s);
        if self.is_chipev {
            return x;
        }
        let span = 1.0 + 2.0 * s;
        if span <= 1e-12 {
            return self.knots[0];
        }
        if x <= -s + 1e-12 {
            return self.knots[0];
        }
        if x >= 1.0 + s - 1e-12 {
            return self.knots[SLICE_1D_KNOTS - 1];
        }
        let pos = ((x + s) / span) * ((SLICE_1D_KNOTS - 1) as f64);
        let idx = (pos.floor() as usize).min(SLICE_1D_KNOTS - 2);
        let t = (pos - idx as f64).clamp(0.0, 1.0);
        let y0 = if idx == 0 { self.bust_plus } else { self.knots[idx] };
        let y1 = if idx + 1 == SLICE_1D_KNOTS - 1 {
            self.ko_minus
        } else {
            self.knots[idx + 1]
        };
        y0 + t * (y1 - y0)
    }

    #[inline]
    pub fn delta_ko(&self) -> f64 {
        if self.is_chipev || self.is_flat {
            return 0.0;
        }
        (self.knots[SLICE_1D_KNOTS - 1] - self.ko_minus).max(0.0).asinh()
    }

    #[inline]
    pub fn delta_bust(&self) -> f64 {
        if self.is_chipev || self.is_flat {
            return 0.0;
        }
        (self.bust_plus - self.knots[0]).max(0.0).asinh()
    }

    #[inline]
    pub fn ell_bf_call(&self, f_raw: f64) -> f64 {
        if self.is_chipev || self.is_flat || self.spr <= 1e-6 || f_raw <= 1e-6 {
            return 0.0;
        }
        let f = f_raw.clamp(1e-4_f64.min(self.spr), self.spr);
        let loss_per_chip = (-self.u_tilde(-f)).max(1e-12) / f;
        let gain_per_chip = self.u_tilde(1.0 + f).max(1e-12) / (1.0 + f);
        let bf = (loss_per_chip / gain_per_chip).clamp(1e-4, 1e4);
        bf.ln().asinh()
    }

    #[inline]
    pub fn calling_risk_premium(&self, f_raw: f64) -> f64 {
        if self.is_chipev || self.is_flat || self.spr <= 1e-6 || f_raw <= 1e-6 {
            return 0.0;
        }
        let f = f_raw.clamp(1e-4_f64.min(self.spr), self.spr);
        let u_win = self.u_tilde(1.0 + f);
        let u_lose = self.u_tilde(-f);
        let denom = (u_win - u_lose).max(1e-12);
        let eq_call = (-u_lose / denom).clamp(0.0, 1.0);
        eq_call - (f / (1.0 + 2.0 * f))
    }

    /// Extract the 9 strictly affine-invariant slice features (identically `0.0` in ChipEV):
    /// `[ell_bf_call(full), ell_bf_call(half), calling_risk_premium(full),
    ///   pot_dev(-0.5), pot_dev(0.5), pot_dev(1.5), delta_ko, delta_bust, u_tilde(0.5) - 0.5]`.
    pub fn features_9(&self) -> [f32; 9] {
        if self.is_chipev || self.is_flat {
            return [0.0; 9];
        }
        let s = self.spr;
        let pot_dev = |a: f64| -> f32 {
            let xi = a.clamp(-s, 1.0 + s);
            let dev = (self.u_tilde(xi) - xi) / xi.abs().max(0.5);
            dev.asinh() as f32
        };
        [
            self.ell_bf_call(s) as f32,
            self.ell_bf_call(0.5 * s) as f32,
            self.calling_risk_premium(s) as f32,
            pot_dev(-0.5),
            pot_dev(0.5),
            pot_dev(1.5),
            self.delta_ko() as f32,
            self.delta_bust() as f32,
            (self.u_tilde(0.5) - 0.5) as f32,
        ]
    }
}

/// Optional explicit boundary jumps for PKO / Mystery Bounty 3-way surfaces (in raw utility scale).
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiwayBountyJumps3 {
    /// `ko_jump[p][q]` = raw equity bonus awarded to seat `p` strictly upon busting seat `q` (`p != q`).
    pub ko_jump: [[f64; 3]; 3],
    /// `bust_drop[p]` = optional raw equity cliff when seat `p` busts (default `0.0` for standard PKO/ICM).
    pub bust_drop: [f64; 3],
}

impl MultiwayBountyJumps3 {
    #[inline]
    pub fn ko_bonus_for_outcome(
        &self,
        init_stacks: [u32; 3],
        final_stacks: [f64; 3],
        rank_groups: &[&[usize]],
    ) -> [f64; 3] {
        let mut bonus = [0.0f64; 3];
        if rank_groups.is_empty() || rank_groups[0].is_empty() {
            return bonus;
        }
        // Any seat that started with > 0 chips and ended at 0 chips was busted;
        // credit bounty split equally among top live winners covering/winning the main pot.
        let top = rank_groups[0];
        let inv_n = 1.0 / top.len() as f64;
        for q in 0..3 {
            if init_stacks[q] > 0 && final_stacks[q] <= 1e-9 {
                for &w in top {
                    if w != q && self.ko_jump[w][q] > 0.0 {
                        bonus[w] += self.ko_jump[w][q] * inv_n;
                    }
                }
                if self.bust_drop[q] > 0.0 {
                    bonus[q] -= self.bust_drop[q];
                }
            }
        }
        bonus
    }
}

/// Dimensional representation of the exact isotropic-conditioned 3D convex hull `conv(Gamma_3)`.
#[derive(Debug, Clone)]
enum Hull3DGeometry {
    /// 0D point (all 3 seats flat or constant).
    Point([f64; 3]),
    /// 1D segment `[a, b]` in original normalized R^3.
    Segment([f64; 3], [f64; 3]),
    /// 2D coplanar convex polygon (ALL ChipEV spots and ALL N=3 tournaments!).
    /// Stores orthonormal basis `(origin, e1, e2)` in scaled space and CCW hull vertices
    /// `(p2d: (f64, f64), orig3d: [f64; 3])`.
    Polygon2D {
        origin_s: [f64; 3],
        e1: [f64; 3],
        e2: [f64; 3],
        verts_2d: Vec<(f64, f64)>,
        verts_orig: Vec<[f64; 3]>,
    },
    /// Strictly 3D convex polytope: list of outward-oriented triangle faces
    /// `(orig_tri: [[f64; 3]; 3], scaled_tri: [[f64; 3]; 3], scaled_normal: [f64; 3])`.
    Polytope3D {
        faces: Vec<([[f64; 3]; 3], [[f64; 3]; 3], [f64; 3])>,
    },
}

/// Exact degenerate-safe, isotropic-conditioned 3D convex hull projector.
#[derive(Debug, Clone)]
pub struct Hull3DProjection {
    /// Per-axis vertex span `L_p = max(span(Gamma_{3,p}), 1.0)` (strictly `G1`-invariant!).
    pub axis_scale: [f64; 3],
    geom: Hull3DGeometry,
}

impl Hull3DProjection {
    pub fn from_vertices(raw_pts: &[[f64; 3]]) -> Self {
        if raw_pts.is_empty() {
            return Self {
                axis_scale: [1.0; 3],
                geom: Hull3DGeometry::Point([0.0; 3]),
            };
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in raw_pts {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mut axis_scale = [1.0f64; 3];
        for k in 0..3 {
            axis_scale[k] = (hi[k] - lo[k]).max(1.0);
        }
        let scale_pt = |p: [f64; 3]| -> [f64; 3] {
            [p[0] / axis_scale[0], p[1] / axis_scale[1], p[2] / axis_scale[2]]
        };

        // Deduplicate vertices in scaled space (1e-12 tol).
        let mut pts_orig: Vec<[f64; 3]> = Vec::with_capacity(raw_pts.len());
        let mut pts_s: Vec<[f64; 3]> = Vec::with_capacity(raw_pts.len());
        for &p in raw_pts {
            let ps = scale_pt(p);
            if !pts_s.iter().any(|q| dist2_3(ps, *q) <= 1e-24) {
                pts_orig.push(p);
                pts_s.push(ps);
            }
        }
        if pts_s.len() == 1 {
            return Self {
                axis_scale,
                geom: Hull3DGeometry::Point(pts_orig[0]),
            };
        }

        // Find maximally separated pair `(i0, i1)` in scaled space.
        let mut i0 = 0usize;
        let mut i1 = 1usize;
        let mut max_d2 = -1.0f64;
        for a in 0..pts_s.len() {
            for b in (a + 1)..pts_s.len() {
                let d2 = dist2_3(pts_s[a], pts_s[b]);
                if d2 > max_d2 {
                    max_d2 = d2;
                    i0 = a;
                    i1 = b;
                }
            }
        }
        if max_d2 <= 1e-24 {
            return Self {
                axis_scale,
                geom: Hull3DGeometry::Point(pts_orig[0]),
            };
        }
        let origin_s = pts_s[i0];
        let e1 = normalize3(sub3(pts_s[i1], origin_s));

        // Find vertex `i2` maximizing orthogonal distance from line `(origin_s, e1)`.
        let mut i2 = 0usize;
        let mut max_line_d2 = -1.0f64;
        for idx in 0..pts_s.len() {
            let d = sub3(pts_s[idx], origin_s);
            let proj = dot3(d, e1);
            let perp = sub3(d, mul3(e1, proj));
            let ld2 = dot3(perp, perp);
            if ld2 > max_line_d2 {
                max_line_d2 = ld2;
                i2 = idx;
            }
        }
        if max_line_d2 <= 1e-20 {
            // Strictly 1D collinear! Find extreme endpoints along `e1`.
            let mut min_t = f64::INFINITY;
            let mut max_t = f64::NEG_INFINITY;
            let mut min_i = i0;
            let mut max_i = i1;
            for idx in 0..pts_s.len() {
                let t = dot3(sub3(pts_s[idx], origin_s), e1);
                if t < min_t {
                    min_t = t;
                    min_i = idx;
                }
                if t > max_t {
                    max_t = t;
                    max_i = idx;
                }
            }
            return Self {
                axis_scale,
                geom: Hull3DGeometry::Segment(pts_orig[min_i], pts_orig[max_i]),
            };
        }

        let d2_vec = sub3(pts_s[i2], origin_s);
        let e2 = normalize3(sub3(d2_vec, mul3(e1, dot3(d2_vec, e1))));
        let n_plane = normalize3(cross3(e1, e2));

        // Check if all vertices are coplanar (ALL ChipEV & ALL N=3 tournaments!).
        let mut i3 = 0usize;
        let mut max_plane_d = 0.0f64;
        for idx in 0..pts_s.len() {
            let pd = dot3(sub3(pts_s[idx], origin_s), n_plane).abs();
            if pd > max_plane_d {
                max_plane_d = pd;
                i3 = idx;
            }
        }
        if max_plane_d <= 1e-10 {
            let (verts_2d, verts_orig) = build_2d_hull_with_orig(&pts_s, &pts_orig, origin_s, e1, e2);
            return Self {
                axis_scale,
                geom: Hull3DGeometry::Polygon2D {
                    origin_s,
                    e1,
                    e2,
                    verts_2d,
                    verts_orig,
                },
            };
        }

        // Strictly 3D polytope: build exact incremental 3D convex hull in scaled space!
        let faces = build_3d_convex_hull_faces(&pts_s, &pts_orig, [i0, i1, i2, i3]);
        if faces.is_empty() {
            let (verts_2d, verts_orig) = build_2d_hull_with_orig(&pts_s, &pts_orig, origin_s, e1, e2);
            return Self {
                axis_scale,
                geom: Hull3DGeometry::Polygon2D {
                    origin_s,
                    e1,
                    e2,
                    verts_2d,
                    verts_orig,
                },
            };
        }
        Self {
            axis_scale,
            geom: Hull3DGeometry::Polytope3D { faces },
        }
    }

    /// Exact Euclidean projection onto `conv(Gamma_3)` in isotropic-scaled normalized space,
    /// returning an exact `f64` convex combination of original `Gamma_3` vertices!
    pub fn project(&self, q: [f64; 3]) -> [f64; 3] {
        let s = self.axis_scale;
        let qs = [q[0] / s[0], q[1] / s[1], q[2] / s[2]];
        match &self.geom {
            Hull3DGeometry::Point(p) => *p,
            Hull3DGeometry::Segment(a, b) => {
                let as_ = [a[0] / s[0], a[1] / s[1], a[2] / s[2]];
                let bs_ = [b[0] / s[0], b[1] / s[1], b[2] / s[2]];
                let ab = sub3(bs_, as_);
                let denom = dot3(ab, ab);
                let t = if denom <= 1e-24 {
                    0.0
                } else {
                    (dot3(sub3(qs, as_), ab) / denom).clamp(0.0, 1.0)
                };
                lerp3(*a, *b, t)
            }
            Hull3DGeometry::Polygon2D {
                origin_s,
                e1,
                e2,
                verts_2d,
                verts_orig,
            } => {
                let d = sub3(qs, *origin_s);
                let p2 = (dot3(d, *e1), dot3(d, *e2));
                project_2d_hull_to_orig3(p2, verts_2d, verts_orig)
            }
            Hull3DGeometry::Polytope3D { faces } => {
                // Inside check: if on interior side of every outward face, return `q` unchanged!
                let mut inside = true;
                for &(_, tri_s, n_s) in faces {
                    if dot3(n_s, sub3(qs, tri_s[0])) > 1e-11 {
                        inside = false;
                        break;
                    }
                }
                if inside {
                    return q;
                }
                // Outside: exact closed-form Ericson point-to-triangle projection over all faces!
                let mut best_d2 = f64::INFINITY;
                let mut best_orig = faces[0].0[0];
                for &(tri_orig, tri_s, _) in faces {
                    let (bary, nearest_s) =
                        closest_point_on_triangle_bary(qs, tri_s[0], tri_s[1], tri_s[2]);
                    let d2 = dist2_3(qs, nearest_s);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_orig = [
                            bary[0] * tri_orig[0][0]
                                + bary[1] * tri_orig[1][0]
                                + bary[2] * tri_orig[2][0],
                            bary[0] * tri_orig[0][1]
                                + bary[1] * tri_orig[1][1]
                                + bary[2] * tri_orig[2][1],
                            bary[0] * tri_orig[0][2]
                                + bary[1] * tri_orig[1][2]
                                + bary[2] * tri_orig[2][2],
                        ];
                    }
                }
                best_orig
            }
        }
    }

    /// Export triangle faces (up to `MAX_HULL_3D_FACES`) in original normalized R^3 for
    /// loop-free closed-form differentiable GPU projection (`.pdrtc3` sidecar).
    pub fn export_faces_f32(&self) -> Vec<[[f32; 3]; 3]> {
        let to_f32 = |p: [f64; 3]| [p[0] as f32, p[1] as f32, p[2] as f32];
        match &self.geom {
            Hull3DGeometry::Point(p) => {
                let pf = to_f32(*p);
                vec![[pf, pf, pf]]
            }
            Hull3DGeometry::Segment(a, b) => {
                let af = to_f32(*a);
                let bf = to_f32(*b);
                vec![[af, bf, bf]]
            }
            Hull3DGeometry::Polygon2D { verts_orig, .. } => {
                if verts_orig.len() < 3 {
                    let a = to_f32(verts_orig[0]);
                    let b = to_f32(*verts_orig.last().unwrap());
                    return vec![[a, b, b]];
                }
                let mut out = Vec::with_capacity((verts_orig.len() - 2).min(MAX_HULL_3D_FACES));
                let v0 = to_f32(verts_orig[0]);
                for i in 1..(verts_orig.len() - 1) {
                    if out.len() >= MAX_HULL_3D_FACES {
                        break;
                    }
                    out.push([v0, to_f32(verts_orig[i]), to_f32(verts_orig[i + 1])]);
                }
                out
            }
            Hull3DGeometry::Polytope3D { faces } => {
                faces
                    .iter()
                    .take(MAX_HULL_3D_FACES)
                    .map(|(tri, _, _)| [to_f32(tri[0]), to_f32(tri[1]), to_f32(tri[2])])
                    .collect()
            }
        }
    }
}

/// Complete 3-Player Non-Zero-Sum Utility Surface (`MultiwayUtilitySurface3`) for `(P0, P1, P2)`.
#[derive(Debug, Clone)]
pub struct MultiwayUtilitySurface3 {
    pub pot: u32,
    pub stacks: [u32; 3],
    pub spr_main: f64,
    pub spr_side: f64,
    pub spr_seat: [f64; 3],
    pub xi_3w_extra: [f64; 3],
    pub u_fold: [f64; 3],
    pub d_eff: [f64; 3],
    pub flat: [bool; 3],
    /// Global vertex min/max over all reachable `Gamma_3` outcomes (includes losing all-in `-SPR_p`).
    pub u_min: [f64; 3],
    pub u_max: [f64; 3],
    /// Exact equilibrium lower bound: minimum utility across all root-fold (`c_p == 0`) outcomes!
    /// Identically `0.0` in zero-rake ChipEV, and strictly negative (e.g. `-0.905`) on 3-way satellites!
    pub u_eq_min: [f64; 3],
    pub is_chipev: bool,
    /// Strictly `G1`-invariant 27-dim risk vector per seat (identically `0.0` in ChipEV!).
    pub kappa: [[f32; KAPPA_3W_DIM]; 3],
    /// Global `d_eff_p`-normalized KO bounty jump when seat `p` busts seat `q` (`0.0` if `flat[p]` or non-coverer).
    pub delta_ko_glob: [[f64; 3]; 3],
    /// Global `d_eff_p`-normalized double-KO bounty jump when seat `p` busts both opponents.
    pub delta_double_ko_glob: [f64; 3],
    /// Exact degenerate-safe, isotropic-conditioned `conv(Gamma_3)` projector.
    pub hull: Hull3DProjection,
    /// Physically realizable normalized vertices of `Gamma_3`.
    pub gamma_3: Vec<[f64; 3]>,
}

impl MultiwayUtilitySurface3 {
    /// Construct a zero-rake ChipEV 3-player utility surface.
    pub fn chipev(pot: u32, stacks: [u32; 3]) -> Self {
        let p_f = pot.max(1) as f64;
        let tot = p_f + stacks[0] as f64 + stacks[1] as f64 + stacks[2] as f64;
        Self::from_smooth_utility_fn(
            pot,
            stacks,
            |s| s,
            MultiwayBountyJumps3::default(),
            [tot; 3],
            false,
        )
    }

    /// Construct from Malmuth-Harville ICM table (`other_stacks` = folded table bystanders,
    /// `payouts` = descending prizes, optional `bounties` in raw prize-pool equity units).
    pub fn from_icm(
        pot: u32,
        stacks: [u32; 3],
        other_stacks: &[f64],
        payouts: &[f64],
        bounties: MultiwayBountyJumps3,
    ) -> Result<Self, String> {
        let n_players = 3 + other_stacks.len();
        let active_pool: f64 = payouts.iter().take(n_players).sum();
        if !active_pool.is_finite() || active_pool <= 0.0 {
            return Err("ICM payouts must have positive finite sum".to_string());
        }
        let scale_hint = [active_pool; 3];
        // Validate once up front.
        let mut init_all = Vec::with_capacity(n_players);
        init_all.extend_from_slice(&[stacks[0] as f64, stacks[1] as f64, stacks[2] as f64]);
        init_all.extend_from_slice(other_stacks);
        malmuth_harville_equities(&init_all, payouts)?;

        Ok(Self::from_smooth_utility_fn(
            pot,
            stacks,
            |s| {
                let mut all = Vec::with_capacity(n_players);
                all.push(s[0].max(0.0));
                all.push(s[1].max(0.0));
                all.push(s[2].max(0.0));
                all.extend_from_slice(other_stacks);
                let eq = malmuth_harville_equities(&all, payouts)
                    .expect("validated MH-ICM evaluation cannot fail");
                [eq[0], eq[1], eq[2]]
            },
            bounties,
            scale_hint,
            false,
        ))
    }

    /// General constructor from ANY smooth 3-player terminal utility callback
    /// `smooth_u([s0, s1, s2]) -> [U0, U1, U2]`, optional PKO/bounty jumps, and strictly
    /// pre-shift intrinsic scale hints `pre_shift_scale_hint[p]`.
    ///
    /// Set `coarse_grid = true` for expensive evaluators (e.g., FGS-1/2 at preflop leaves).
    pub fn from_smooth_utility_fn(
        pot: u32,
        stacks: [u32; 3],
        smooth_u: impl Fn([f64; 3]) -> [f64; 3],
        bounties: MultiwayBountyJumps3,
        pre_shift_scale_hint: [f64; 3],
        coarse_grid: bool,
    ) -> Self {
        let p_f = pot.max(1) as f64;
        let mut sorted = stacks;
        sorted.sort_unstable();
        let spr_main = sorted[0] as f64 / p_f;
        let spr_side = sorted[1] as f64 / p_f;

        let mut spr_seat = [0.0f64; 3];
        let mut xi_3w_extra = [0.0f64; 3];
        for p in 0..3 {
            let (q1, q2) = other_two_ordered(p);
            let max_opp = stacks[q1].max(stacks[q2]);
            spr_seat[p] = stacks[p].min(max_opp) as f64 / p_f;
            xi_3w_extra[p] = (stacks[p].min(stacks[q1]) + stacks[p].min(stacks[q2])) as f64 / p_f;
        }

        let s_f = [stacks[0] as f64, stacks[1] as f64, stacks[2] as f64];

        // 1. Canonical root-fold & uncontested pot-win references (Section 2.2).
        let u_win0 = smooth_u([s_f[0] + p_f, s_f[1], s_f[2]]);
        let u_win1 = smooth_u([s_f[0], s_f[1] + p_f, s_f[2]]);
        let u_win2 = smooth_u([s_f[0], s_f[1], s_f[2] + p_f]);
        let u_wins = [u_win0, u_win1, u_win2];

        let mut u_fold = [0.0f64; 3];
        let mut u_win_self = [0.0f64; 3];
        for p in 0..3 {
            let (q1, q2) = other_two_ordered(p);
            u_fold[p] = 0.5 * (u_wins[q1][p] + u_wins[q2][p]);
            u_win_self[p] = u_wins[p][p];
        }

        // Track which vertices have `commits[p] == 0` to compute exact root-fold equilibrium floor `u_eq_min[p]`.
        let mut raw_vertices: Vec<[f64; 3]> = Vec::with_capacity(96);
        let mut zero_commit_mask: Vec<u8> = Vec::with_capacity(96);
        let push_outcome = |verts: &mut Vec<[f64; 3]>,
                            zmask: &mut Vec<u8>,
                            commits: [u32; 3],
                            rank_groups: &[&[usize]],
                            include_smooth_limit: bool| {
            let fs = settle_side_pots_3way_exact(pot, stacks, commits, rank_groups);
            let base = smooth_u(fs);
            let bns = bounties.ko_bonus_for_outcome(stacks, fs, rank_groups);
            let with_ko = [base[0] + bns[0], base[1] + bns[1], base[2] + bns[2]];
            let mut zm = 0u8;
            for p in 0..3 {
                if commits[p] == 0 {
                    zm |= 1u8 << p;
                }
            }
            verts.push(with_ko);
            zmask.push(zm);
            if include_smooth_limit
                && (bns[0].abs() > 0.0 || bns[1].abs() > 0.0 || bns[2].abs() > 0.0)
            {
                verts.push(base);
                zmask.push(zm);
            }
        };

        // 2a. 3 uncontested wins + 3 pairwise chops + 3-way chop (`commits = [0, 0, 0]`).
        for p in 0..3 {
            push_outcome(&mut raw_vertices, &mut zero_commit_mask, [0, 0, 0], &[&[p]], false);
        }
        push_outcome(&mut raw_vertices, &mut zero_commit_mask, [0, 0, 0], &[&[0, 1]], false);
        push_outcome(&mut raw_vertices, &mut zero_commit_mask, [0, 0, 0], &[&[0, 2]], false);
        push_outcome(&mut raw_vertices, &mut zero_commit_mask, [0, 0, 0], &[&[1, 2]], false);
        push_outcome(&mut raw_vertices, &mut zero_commit_mask, [0, 0, 0], &[&[0, 1, 2]], false);

        // 2b. All 3 pairwise all-ins (win/lose/chop + one-sided smooth limits for PKO).
        for &(a, b) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let eff = stacks[a].min(stacks[b]);
            if eff > 0 {
                let mut cm = [0u32; 3];
                cm[a] = eff;
                cm[b] = eff;
                push_outcome(&mut raw_vertices, &mut zero_commit_mask, cm, &[&[a], &[b]], true);
                push_outcome(&mut raw_vertices, &mut zero_commit_mask, cm, &[&[b], &[a]], true);
                push_outcome(&mut raw_vertices, &mut zero_commit_mask, cm, &[&[a, b]], false);
            }
        }

        // 2c. All 13 3-way all-in side-pot outcomes (`commits = stacks`).
        for o in 0..NUM_3WAY_SHOWDOWN_OUTCOMES {
            push_outcome(
                &mut raw_vertices,
                &mut zero_commit_mask,
                stacks,
                showdown_rank_groups_3way(o),
                true,
            );
        }

        // 2d. Interior legal matched-betting commit grid (100% physically realizable!).
        let fracs: &[f64] = if coarse_grid {
            &[0.5]
        } else {
            &[0.25, 0.5, 0.75]
        };
        for &f in fracs {
            // Pairwise interior clashes `(a vs b)` with 3rd seat folding at 0.
            for &(a, b) in &[(0usize, 1usize), (0, 2), (1, 2)] {
                let eff = stacks[a].min(stacks[b]);
                let c = ((eff as f64 * f).round() as u32).min(eff);
                if c > 0 && c < eff {
                    let mut cm = [0u32; 3];
                    cm[a] = c;
                    cm[b] = c;
                    push_outcome(&mut raw_vertices, &mut zero_commit_mask, cm, &[&[a], &[b]], false);
                    push_outcome(&mut raw_vertices, &mut zero_commit_mask, cm, &[&[b], &[a]], false);
                }
            }
            // 3-way matched interior level `c = min(stacks[p], round(f * S_{(2)}))`.
            let lvl = ((sorted[1] as f64 * f).round() as u32).min(sorted[1]);
            if lvl > 0 {
                let cm = [lvl.min(stacks[0]), lvl.min(stacks[1]), lvl.min(stacks[2])];
                for o in [0usize, 1, 2, 3, 4, 5, 12] {
                    push_outcome(
                        &mut raw_vertices,
                        &mut zero_commit_mask,
                        cm,
                        showdown_rank_groups_3way(o),
                        false,
                    );
                }
            }
        }

        // 3. Strictly pre-shift flatness & global `d_eff[p]` (Astra P0-3 / P1-R2-1, Carbon R10 P1-C).
        let mut span = [0.0f64; 3];
        for v in &raw_vertices {
            for p in 0..3 {
                span[p] = span[p].max((v[p] - u_fold[p]).abs());
            }
        }
        let mut flat = [false; 3];
        let mut d_eff = [0.0f64; 3];
        for p in 0..3 {
            flat[p] = span[p] == 0.0
                || (pre_shift_scale_hint[p] > 0.0 && span[p] <= 1e-13 * pre_shift_scale_hint[p]);
            d_eff[p] = if flat[p] {
                0.0
            } else {
                (u_win_self[p] - u_fold[p]).max(1e-6 * span[p])
            };
        }

        let norm_pt = |raw: [f64; 3]| -> [f64; 3] {
            let mut out = [0.0f64; 3];
            for p in 0..3 {
                if !flat[p] {
                    out[p] = (raw[p] - u_fold[p]) / d_eff[p];
                }
            }
            out
        };

        let gamma_3: Vec<[f64; 3]> = raw_vertices.iter().map(|&v| norm_pt(v)).collect();
        let mut u_min = [f64::INFINITY; 3];
        let mut u_max = [f64::NEG_INFINITY; 3];
        let mut u_eq_min = [0.0f64; 3];
        for (v, &zm) in gamma_3.iter().zip(zero_commit_mask.iter()) {
            for p in 0..3 {
                u_min[p] = u_min[p].min(v[p]);
                u_max[p] = u_max[p].max(v[p]);
                if (zm & (1u8 << p)) != 0 {
                    u_eq_min[p] = u_eq_min[p].min(v[p]);
                }
            }
        }
        for p in 0..3 {
            if flat[p] {
                u_min[p] = 0.0;
                u_max[p] = 0.0;
                u_eq_min[p] = 0.0;
            }
        }

        // 4. Dedicated 1-player slices (`slice_1, slice_2`) + Global 3-way risk vector `kappa[3][27]`.
        let mut kappa = [[0.0f32; KAPPA_3W_DIM]; 3];
        let mut delta_ko_glob = [[0.0f64; 3]; 3];
        let mut delta_double_ko_glob = [0.0f64; 3];
        let mut all_chipev = !flat[0] && !flat[1] && !flat[2];

        for p in 0..3 {
            let (q1, q2) = other_two_ordered(p);
            // Global d_eff_p-normalized KO steps (Astra P1-R2-1!).
            if !flat[p] {
                for &q in &[q1, q2] {
                    if stacks[q] > 0 && stacks[p] >= stacks[q] && bounties.ko_jump[p][q] > 0.0 {
                        delta_ko_glob[p][q] = bounties.ko_jump[p][q] / d_eff[p];
                    }
                }
                if stacks[q1] > 0 && stacks[q2] > 0 && stacks[p] >= stacks[q1] && stacks[p] >= stacks[q2] {
                    let dbl = bounties.ko_jump[p][q1] + bounties.ko_jump[p][q2];
                    if dbl > 0.0 {
                        delta_double_ko_glob[p] = dbl / d_eff[p];
                    }
                }
            }

            // Dedicated 1D slice vs q1 (holding S_{q2} fixed).
            let slice_stride = if coarse_grid { 4 } else { 1 };
            let slice1 = UtilitySlice1D::from_smooth_with_jumps_ex(
                pot,
                stacks[p],
                stacks[q1],
                |sp, sq1| {
                    let mut st = [0.0f64; 3];
                    st[p] = sp;
                    st[q1] = sq1;
                    st[q2] = s_f[q2];
                    smooth_u(st)[p]
                },
                bounties.ko_jump[p][q1],
                bounties.bust_drop[p],
                pre_shift_scale_hint[p],
                slice_stride,
            );
            // Dedicated 1D slice vs q2 (holding S_{q1} fixed).
            let slice2 = UtilitySlice1D::from_smooth_with_jumps_ex(
                pot,
                stacks[p],
                stacks[q2],
                |sp, sq2| {
                    let mut st = [0.0f64; 3];
                    st[p] = sp;
                    st[q1] = s_f[q1];
                    st[q2] = sq2;
                    smooth_u(st)[p]
                },
                bounties.ko_jump[p][q2],
                bounties.bust_drop[p],
                pre_shift_scale_hint[p],
                slice_stride,
            );
            if !slice1.is_chipev || !slice2.is_chipev {
                all_chipev = false;
            }
            let f1 = slice1.features_9();
            let f2 = slice2.features_9();
            kappa[p][0..9].copy_from_slice(&f1);
            kappa[p][9..18].copy_from_slice(&f2);

            if flat[p] {
                continue;
            }

            let eval_u_norm_smooth = |fs: [f64; 3]| -> f64 { (smooth_u(fs)[p] - u_fold[p]) / d_eff[p] };
            let eval_u_norm_outcome = |commits: [u32; 3], rg: &[&[usize]]| -> (f64, f64) {
                let fs = settle_side_pots_3way_exact(pot, stacks, commits, rg);
                let u_sm = (smooth_u(fs)[p] - u_fold[p]) / d_eff[p];
                let bns = bounties.ko_bonus_for_outcome(stacks, fs, rg)[p] / d_eff[p];
                (u_sm, u_sm + bns)
            };

            // 18: Bystander Ladder Windfall when p folds & q1 vs q2 clash all-in
            let e12 = stacks[q1].min(stacks[q2]) as f64;
            let mut st_q1_ko = [0.0f64; 3];
            st_q1_ko[p] = s_f[p];
            st_q1_ko[q1] = s_f[q1] + p_f + e12;
            st_q1_ko[q2] = (s_f[q2] - e12).max(0.0);
            let mut st_q2_ko = [0.0f64; 3];
            st_q2_ko[p] = s_f[p];
            st_q2_ko[q1] = (s_f[q1] - e12).max(0.0);
            st_q2_ko[q2] = s_f[q2] + p_f + e12;
            let u_byst_q1 = eval_u_norm_smooth(st_q1_ko);
            let u_byst_q2 = eval_u_norm_smooth(st_q2_ko);
            let byst_windfall = (0.5 * (u_byst_q1 + u_byst_q2)).asinh();

            // 19: Opponent-winner asymmetry
            let opp_asym = ((u_wins[q1][p] - u_wins[q2][p]) / d_eff[p]).asinh();

            // 20: Bystander asymmetric KO windfall
            let byst_asym = (u_byst_q1 - u_byst_q2).asinh();

            // 21 & 22 & 23: 3-way triple all-in win deviation, 3-way satellite ceiling slope, double-KO jump
            let (u_3w_win_minus, u_3w_win_full) = eval_u_norm_outcome(stacks, &[&[p], &[q1], &[q2]]);
            let xi_3w_win = 1.0 + xi_3w_extra[p];
            let dev_3w_win = ((u_3w_win_full - xi_3w_win) / xi_3w_win.max(0.5)).asinh();
            let alpha_ceil_3w = if xi_3w_extra[p] > 1e-6 {
                (((u_3w_win_minus - 1.0) / xi_3w_extra[p]) - 1.0).asinh()
            } else {
                0.0
            };
            let dbl_ko_feat = delta_double_ko_glob[p].asinh();

            // 24: 3-way side-pot runner-up deviation (avg over q1 > p > q2 and q2 > p > q1)
            let fs_ru1 = settle_side_pots_3way_exact(pot, stacks, stacks, &[&[q1], &[p], &[q2]]);
            let fs_ru2 = settle_side_pots_3way_exact(pot, stacks, stacks, &[&[q2], &[p], &[q1]]);
            let (_, u_ru1) = eval_u_norm_outcome(stacks, &[&[q1], &[p], &[q2]]);
            let (_, u_ru2) = eval_u_norm_outcome(stacks, &[&[q2], &[p], &[q1]]);
            let xi_ru1 = (fs_ru1[p] - s_f[p]) / p_f;
            let xi_ru2 = (fs_ru2[p] - s_f[p]) / p_f;
            let dev_ru = 0.5
                * (((u_ru1 - xi_ru1) / xi_ru1.abs().max(0.5)).asinh()
                    + ((u_ru2 - xi_ru2) / xi_ru2.abs().max(0.5)).asinh());

            // 25: 3-way triple all-in lose deviation (avg over q1 > q2 > p and q2 > q1 > p)
            let fs_ls1 = settle_side_pots_3way_exact(pot, stacks, stacks, &[&[q1], &[q2], &[p]]);
            let fs_ls2 = settle_side_pots_3way_exact(pot, stacks, stacks, &[&[q2], &[q1], &[p]]);
            let (_, u_ls1) = eval_u_norm_outcome(stacks, &[&[q1], &[q2], &[p]]);
            let (_, u_ls2) = eval_u_norm_outcome(stacks, &[&[q2], &[q1], &[p]]);
            let xi_ls1 = (fs_ls1[p] - s_f[p]) / p_f;
            let xi_ls2 = (fs_ls2[p] - s_f[p]) / p_f;
            let dev_ls = 0.5
                * (((u_ls1 - xi_ls1) / xi_ls1.abs().max(0.5)).asinh()
                    + ((u_ls2 - xi_ls2) / xi_ls2.abs().max(0.5)).asinh());

            // 26: 3-way chop deviation
            let (_, u_chop3) = eval_u_norm_outcome([0, 0, 0], &[&[0, 1, 2]]);
            let dev_chop3 = u_chop3 - (1.0 / 3.0);

            let g9 = [
                byst_windfall,
                opp_asym,
                byst_asym,
                dev_3w_win,
                alpha_ceil_3w,
                dbl_ko_feat,
                dev_ru,
                dev_ls,
                dev_chop3,
            ];
            let max_g9 = g9.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            if max_g9 >= 1e-6 {
                all_chipev = false;
            }
            for (i, &val) in g9.iter().enumerate() {
                kappa[p][18 + i] = val as f32;
            }
        }

        // Exact ChipEV zero-out guarantee (`0.0` identically across all 3 * 27 dims!).
        if all_chipev {
            kappa = [[0.0f32; KAPPA_3W_DIM]; 3];
            delta_ko_glob = [[0.0; 3]; 3];
            delta_double_ko_glob = [0.0; 3];
        }

        let hull = Hull3DProjection::from_vertices(&gamma_3);

        Self {
            pot,
            stacks,
            spr_main,
            spr_side,
            spr_seat,
            xi_3w_extra,
            u_fold,
            d_eff,
            flat,
            u_min,
            u_max,
            u_eq_min,
            is_chipev: all_chipev,
            kappa,
            delta_ko_glob,
            delta_double_ko_glob,
            hull,
            gamma_3,
        }
    }

    #[inline]
    pub fn all_flat(&self) -> bool {
        self.flat[0] && self.flat[1] && self.flat[2]
    }

    /// Normalize raw utilities `[U0, U1, U2]` into per-seat normalized space (`0.0` on flat seats).
    #[inline]
    pub fn normalize_raw(&self, raw_u: [f64; 3]) -> [f64; 3] {
        let mut out = [0.0f64; 3];
        for p in 0..3 {
            if !self.flat[p] {
                out[p] = (raw_u[p] - self.u_fold[p]) / self.d_eff[p];
            }
        }
        out
    }

    /// Denormalize per-seat normalized utilities `[u_tilde_0, u_tilde_1, u_tilde_2]` back to raw scale.
    #[inline]
    pub fn denormalize(&self, u_tilde: [f64; 3]) -> [f64; 3] {
        [
            self.u_fold[0] + self.d_eff[0] * u_tilde[0],
            self.u_fold[1] + self.d_eff[1] * u_tilde[1],
            self.u_fold[2] + self.d_eff[2] * u_tilde[2],
        ]
    }

    /// Project 3-player normalized range means onto exact `conv(Gamma_3)` in isotropic-scaled space.
    #[inline]
    pub fn project_range_means_to_hull_3d(&self, m: [f64; 3]) -> [f64; 3] {
        if self.all_flat() {
            return [0.0, 0.0, 0.0];
        }
        let mut q = m;
        for p in 0..3 {
            if self.flat[p] {
                q[p] = 0.0;
            }
        }
        let mut out = self.hull.project(q);
        for p in 0..3 {
            if self.flat[p] {
                out[p] = 0.0;
            } else {
                out[p] = out[p].clamp(self.u_min[p], self.u_max[p]);
            }
        }
        out
    }

    /// Pack role-ordered `81`-dim risk vector `[kappa_own(27), kappa_opp1(27), kappa_opp2(27)]`
    /// where `opp1 < opp2` in postflop seat order. Identically `0.0` in ChipEV!
    #[inline]
    pub fn risk_role_81(&self, seat: usize) -> [f32; 3 * KAPPA_3W_DIM] {
        let mut out = [0.0f32; 3 * KAPPA_3W_DIM];
        if self.is_chipev {
            return out;
        }
        let (q1, q2) = other_two_ordered(seat);
        out[0..KAPPA_3W_DIM].copy_from_slice(&self.kappa[seat]);
        out[KAPPA_3W_DIM..2 * KAPPA_3W_DIM].copy_from_slice(&self.kappa[q1]);
        out[2 * KAPPA_3W_DIM..3 * KAPPA_3W_DIM].copy_from_slice(&self.kappa[q2]);
        out
    }
}

#[inline]
pub fn other_two_ordered(p: usize) -> (usize, usize) {
    match p {
        0 => (1, 2),
        1 => (0, 2),
        2 => (0, 1),
        _ => panic!("invalid 3-player seat {p}"),
    }
}

// ---------- Exact 3D/2D Vector & Convex Hull Helpers ----------

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dist2_3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[inline]
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = dot3(a, a).sqrt();
    if n <= 1e-30 {
        [0.0, 0.0, 0.0]
    } else {
        [a[0] / n, a[1] / n, a[2] / n]
    }
}

#[inline]
fn cross2(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

fn build_2d_hull_with_orig(
    pts_s: &[[f64; 3]],
    pts_orig: &[[f64; 3]],
    origin_s: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
) -> (Vec<(f64, f64)>, Vec<[f64; 3]>) {
    let mut items: Vec<((f64, f64), [f64; 3])> = pts_s
        .iter()
        .zip(pts_orig.iter())
        .map(|(&ps, &po)| {
            let d = sub3(ps, origin_s);
            ((dot3(d, e1), dot3(d, e2)), po)
        })
        .collect();
    items.sort_by(|a, b| a.0 .0.total_cmp(&b.0 .0).then_with(|| a.0 .1.total_cmp(&b.0 .1)));
    items.dedup_by(|a, b| (a.0 .0 - b.0 .0).abs() < 1e-12 && (a.0 .1 - b.0 .1).abs() < 1e-12);
    if items.len() <= 2 {
        return (
            items.iter().map(|x| x.0).collect(),
            items.iter().map(|x| x.1).collect(),
        );
    }
    let mut lower: Vec<((f64, f64), [f64; 3])> = Vec::with_capacity(items.len());
    for &it in &items {
        while lower.len() >= 2
            && cross2(lower[lower.len() - 2].0, lower[lower.len() - 1].0, it.0) <= 1e-12
        {
            lower.pop();
        }
        lower.push(it);
    }
    let mut upper: Vec<((f64, f64), [f64; 3])> = Vec::with_capacity(items.len());
    for &it in items.iter().rev() {
        while upper.len() >= 2
            && cross2(upper[upper.len() - 2].0, upper[upper.len() - 1].0, it.0) <= 1e-12
        {
            upper.pop();
        }
        upper.push(it);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    (
        lower.iter().map(|x| x.0).collect(),
        lower.iter().map(|x| x.1).collect(),
    )
}

fn project_2d_hull_to_orig3(
    p: (f64, f64),
    verts_2d: &[(f64, f64)],
    verts_orig: &[[f64; 3]],
) -> [f64; 3] {
    let m = verts_2d.len();
    if m == 0 {
        return [0.0; 3];
    }
    if m == 1 {
        return verts_orig[0];
    }
    if m == 2 {
        let (a, b) = (verts_2d[0], verts_2d[1]);
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let denom = dx * dx + dy * dy;
        let t = if denom <= 1e-24 {
            0.0
        } else {
            (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / denom).clamp(0.0, 1.0)
        };
        return lerp3(verts_orig[0], verts_orig[1], t);
    }

    // Check if `p` is inside CCW polygon via fan triangles `(0, i, i+1)` -> exact barycentric combo!
    let mut all_inside = true;
    for i in 0..m {
        if cross2(verts_2d[i], verts_2d[(i + 1) % m], p) < -1e-11 {
            all_inside = false;
            break;
        }
    }
    if all_inside {
        let a = verts_2d[0];
        for i in 1..(m - 1) {
            let b = verts_2d[i];
            let c = verts_2d[i + 1];
            let area = cross2(a, b, c);
            if area <= 1e-18 {
                continue;
            }
            let w0 = cross2(b, c, p) / area;
            let w1 = cross2(c, a, p) / area;
            let w2 = cross2(a, b, p) / area;
            if w0 >= -1e-9 && w1 >= -1e-9 && w2 >= -1e-9 {
                let w0c = w0.max(0.0);
                let w1c = w1.max(0.0);
                let w2c = w2.max(0.0);
                let ws = (w0c + w1c + w2c).max(1e-18);
                let (b0, b1, b2) = (w0c / ws, w1c / ws, w2c / ws);
                return [
                    b0 * verts_orig[0][0] + b1 * verts_orig[i][0] + b2 * verts_orig[i + 1][0],
                    b0 * verts_orig[0][1] + b1 * verts_orig[i][1] + b2 * verts_orig[i + 1][1],
                    b0 * verts_orig[0][2] + b1 * verts_orig[i][2] + b2 * verts_orig[i + 1][2],
                ];
            }
        }
    }

    // Outside: exact closest point on CCW polygon boundary edges!
    let mut best_d2 = f64::INFINITY;
    let mut best_orig = verts_orig[0];
    for i in 0..m {
        let j = (i + 1) % m;
        let a = verts_2d[i];
        let b = verts_2d[j];
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let denom = dx * dx + dy * dy;
        let t = if denom <= 1e-24 {
            0.0
        } else {
            (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / denom).clamp(0.0, 1.0)
        };
        let qx = a.0 + t * dx;
        let qy = a.1 + t * dy;
        let d2 = (p.0 - qx) * (p.0 - qx) + (p.1 - qy) * (p.1 - qy);
        if d2 < best_d2 {
            best_d2 = d2;
            best_orig = lerp3(verts_orig[i], verts_orig[j], t);
        }
    }
    best_orig
}

/// Exact Ericson §5.1.5 closed-form closest point on 3D triangle `(a, b, c)` returning
/// exact barycentric weights `(w_a, w_b, w_c)` (`>= 0, sum == 1`) and closest 3D point.
pub fn closest_point_on_triangle_bary(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ([1.0, 0.0, 0.0], a);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ([0.0, 1.0, 0.0], b);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() <= 1e-24 { 0.0 } else { (d1 / denom).clamp(0.0, 1.0) };
        return ([1.0 - v, v, 0.0], add3(a, mul3(ab, v)));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ([0.0, 0.0, 1.0], c);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() <= 1e-24 { 0.0 } else { (d2 / denom).clamp(0.0, 1.0) };
        return ([1.0 - w, 0.0, w], add3(a, mul3(ac, w)));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() <= 1e-24 {
            0.0
        } else {
            ((d4 - d3) / denom).clamp(0.0, 1.0)
        };
        return ([0.0, 1.0 - w, w], add3(b, mul3(sub3(c, b), w)));
    }

    let denom = va + vb + vc;
    if denom.abs() <= 1e-24 {
        return ([1.0, 0.0, 0.0], a);
    }
    let inv = 1.0 / denom;
    let v = (vb * inv).clamp(0.0, 1.0);
    let w = (vc * inv).clamp(0.0, 1.0);
    let u = (1.0 - v - w).max(0.0);
    let s = (u + v + w).max(1e-24);
    let (bu, bv, bw) = (u / s, v / s, w / s);
    let pt = [
        bu * a[0] + bv * b[0] + bw * c[0],
        bu * a[1] + bv * b[1] + bw * c[1],
        bu * a[2] + bv * b[2] + bw * c[2],
    ];
    ([bu, bv, bw], pt)
}

/// Incremental exact 3D convex hull in isotropic-scaled space for small vertex sets (`M <= 128`).
fn build_3d_convex_hull_faces(
    pts_s: &[[f64; 3]],
    pts_orig: &[[f64; 3]],
    tet: [usize; 4],
) -> Vec<([[f64; 3]; 3], [[f64; 3]; 3], [f64; 3])> {
    let [i0, i1, i2, i3] = tet;
    let make_face = |a: usize, b: usize, c: usize, interior: [f64; 3]| -> Option<([usize; 3], [f64; 3])> {
        let mut n = cross3(sub3(pts_s[b], pts_s[a]), sub3(pts_s[c], pts_s[a]));
        let nl = dot3(n, n).sqrt();
        if nl <= 1e-18 {
            return None;
        }
        n = mul3(n, 1.0 / nl);
        if dot3(n, sub3(interior, pts_s[a])) > 0.0 {
            Some(([a, c, b], mul3(n, -1.0)))
        } else {
            Some(([a, b, c], n))
        }
    };

    let center = [
        0.25 * (pts_s[i0][0] + pts_s[i1][0] + pts_s[i2][0] + pts_s[i3][0]),
        0.25 * (pts_s[i0][1] + pts_s[i1][1] + pts_s[i2][1] + pts_s[i3][1]),
        0.25 * (pts_s[i0][2] + pts_s[i1][2] + pts_s[i2][2] + pts_s[i3][2]),
    ];

    let mut faces: Vec<([usize; 3], [f64; 3])> = Vec::with_capacity(64);
    for &(a, b, c) in &[(i0, i1, i2), (i0, i1, i3), (i0, i2, i3), (i1, i2, i3)] {
        if let Some(f) = make_face(a, b, c, center) {
            faces.push(f);
        }
    }
    if faces.len() < 4 {
        return Vec::new();
    }

    for v in 0..pts_s.len() {
        if v == i0 || v == i1 || v == i2 || v == i3 {
            continue;
        }
        let pv = pts_s[v];
        let mut visible = vec![false; faces.len()];
        let mut any_vis = false;
        for (fi, &(tri, n)) in faces.iter().enumerate() {
            if dot3(n, sub3(pv, pts_s[tri[0]])) > 1e-11 {
                visible[fi] = true;
                any_vis = true;
            }
        }
        if !any_vis {
            continue;
        }

        // Horizon directed edges: edges `(u, w)` of visible faces whose twin `(w, u)` is NOT visible.
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for (fi, &(tri, _)) in faces.iter().enumerate() {
            if !visible[fi] {
                continue;
            }
            let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
            for &(u, w) in &edges {
                let twin_vis = faces.iter().enumerate().any(|(fj, &(t2, _))| {
                    visible[fj]
                        && ((t2[0] == w && t2[1] == u)
                            || (t2[1] == w && t2[2] == u)
                            || (t2[2] == w && t2[0] == u))
                });
                if !twin_vis {
                    horizon.push((u, w));
                }
            }
        }

        // Keep non-visible faces and add new cone faces from horizon to `v`.
        let mut next_faces: Vec<([usize; 3], [f64; 3])> = Vec::with_capacity(faces.len() + horizon.len());
        for (fi, f) in faces.into_iter().enumerate() {
            if !visible[fi] {
                next_faces.push(f);
            }
        }
        for (u, w) in horizon {
            if let Some(f) = make_face(u, w, v, center) {
                next_faces.push(f);
            }
        }
        faces = next_faces;
    }

    faces
        .into_iter()
        .map(|(tri, n)| {
            (
                [pts_orig[tri[0]], pts_orig[tri[1]], pts_orig[tri[2]]],
                [pts_s[tri[0]], pts_s[tri[1]], pts_s[tri[2]]],
                n,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settle_side_pots_3way_conserves_chips_all_13_outcomes() {
        let pot = 600u32;
        let stacks = [1200u32, 3500, 5000];
        let commits = [1200u32, 3500, 3500];
        let expected_tot = pot as f64 + stacks.iter().map(|&x| x as f64).sum::<f64>();
        for o in 0..NUM_3WAY_SHOWDOWN_OUTCOMES {
            let fs = settle_side_pots_3way_exact(pot, stacks, commits, showdown_rank_groups_3way(o));
            let sum = fs[0] + fs[1] + fs[2];
            assert!((sum - expected_tot).abs() < 1e-12, "outcome {o}: sum={sum} != {expected_tot}");
        }
        // Outcome 0: P0 > P1 > P2 -> P0 wins main pot (600 + 3*1200 = 4200), P1 wins side pot (2*2300 = 4600), P2 keeps 1500.
        let fs0 = settle_side_pots_3way_exact(pot, stacks, commits, showdown_rank_groups_3way(0));
        assert!((fs0[0] - 4200.0).abs() < 1e-12);
        assert!((fs0[1] - 4600.0).abs() < 1e-12);
        assert!((fs0[2] - 1500.0).abs() < 1e-12);
    }

    #[test]
    fn carbon_satellite_9000_2300_100_slice_and_negative_lower_bound() {
        // Carbon P0-3 & P0-4 concrete counterexample: 3-player 2-seat satellite `[1, 1, 0]`,
        // pot = 600, stacks = [9000, 2300, 100].
        let surf = MultiwayUtilitySurface3::from_icm(
            600,
            [9000, 2300, 100],
            &[],
            &[1.0, 1.0, 0.0],
            MultiwayBountyJumps3::default(),
        )
        .unwrap();
        assert!(!surf.is_chipev);
        // P0 folding while short stack P2 wins pot yields legitimately negative u_tilde_0 (~ -0.905)!
        assert!(
            surf.u_eq_min[0] < -0.5,
            "expected negative u_eq_min[0] on [9000,2300,100] sat, got {}",
            surf.u_eq_min[0]
        );
        // Pairwise slice features vs P1 (`kappa[0][0..9]`) must NOT collapse to BF_call = 1e-4 (`ln = -9.21`)!
        assert!(
            surf.kappa[0][0] > 0.0,
            "expected positive log BF_call vs P1 on dedicated slice, got {}",
            surf.kappa[0][0]
        );
        // Exact N=3 conservation on projected hull means!
        let proj = surf.project_range_means_to_hull_3d([0.2, 0.4, 0.8]);
        let raw = surf.denormalize(proj);
        assert!(
            (raw[0] + raw[1] + raw[2] - 2.0).abs() < 1e-12,
            "N=3 satellite pool conservation failed: sum={}",
            raw[0] + raw[1] + raw[2]
        );
    }

    #[test]
    fn gate_m3_independent_positive_affine_invariance_g1() {
        let payouts = [50.0, 30.0, 20.0, 0.0];
        let other = [4000.0];
        let stacks = [2500u32, 3500, 5000];
        let pot = 600u32;
        let bnt = MultiwayBountyJumps3 {
            ko_jump: [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 8.0, 0.0]],
            bust_drop: [0.0; 3],
        };
        let base = MultiwayUtilitySurface3::from_icm(pot, stacks, &other, &payouts, bnt).unwrap();

        // Independent positive affine transforms: a = (1e-6, 3.7, 1e6), large external shifts b!
        let a = [1e-6f64, 3.7, 1e6];
        let b = [1234.5f64, -9876.5, 4.2e9];
        let bnt_scaled = MultiwayBountyJumps3 {
            ko_jump: [
                [0.0, a[0] * bnt.ko_jump[0][1], a[0] * bnt.ko_jump[0][2]],
                [a[1] * bnt.ko_jump[1][0], 0.0, a[1] * bnt.ko_jump[1][2]],
                [a[2] * bnt.ko_jump[2][0], a[2] * bnt.ko_jump[2][1], 0.0],
            ],
            bust_drop: [0.0; 3],
        };
        let pool = 100.0f64;
        let scaled = MultiwayUtilitySurface3::from_smooth_utility_fn(
            pot,
            stacks,
            |s| {
                let all = [s[0].max(0.0), s[1].max(0.0), s[2].max(0.0), other[0]];
                let eq = malmuth_harville_equities(&all, &payouts).unwrap();
                [a[0] * eq[0] + b[0], a[1] * eq[1] + b[1], a[2] * eq[2] + b[2]]
            },
            bnt_scaled,
            [a[0] * pool, a[1] * pool, a[2] * pool],
            false,
        );

        for p in 0..3 {
            for k in 0..KAPPA_3W_DIM {
                let diff = (base.kappa[p][k] - scaled.kappa[p][k]).abs();
                assert!(
                    diff < 1e-5,
                    "G1 kappa[{p}][{k}] drift: base={} scaled={} diff={diff}",
                    base.kappa[p][k],
                    scaled.kappa[p][k]
                );
            }
            for q in 0..3 {
                let diff = (base.delta_ko_glob[p][q] - scaled.delta_ko_glob[p][q]).abs();
                assert!(diff < 1e-10, "G1 delta_ko_glob[{p}][{q}] drift: {diff}");
            }
        }
        let q_test = [0.65, -0.15, 0.90];
        let p_base = base.project_range_means_to_hull_3d(q_test);
        let p_scaled = scaled.project_range_means_to_hull_3d(q_test);
        for k in 0..3 {
            assert!(
                (p_base[k] - p_scaled[k]).abs() < 1e-9,
                "G1 conv(Gamma_3) projection drift axis {k}: {} vs {}",
                p_base[k],
                p_scaled[k]
            );
        }
    }

    #[test]
    fn chipev_exact_zero_kappa_and_zero_sum_hull() {
        let surf = MultiwayUtilitySurface3::chipev(600, [1500, 4000, 6000]);
        assert!(surf.is_chipev);
        for p in 0..3 {
            assert!(
                (surf.u_eq_min[p]).abs() < 1e-12,
                "ChipEV equilibrium root-fold lower bound must be 0.0, got {}",
                surf.u_eq_min[p]
            );
            assert!(
                (surf.u_min[p] - (-surf.spr_seat[p])).abs() < 1e-9,
                "ChipEV all-in vertex lower bound must be -spr_seat, got {} vs -{}",
                surf.u_min[p],
                surf.spr_seat[p]
            );
            for k in 0..KAPPA_3W_DIM {
                assert_eq!(surf.kappa[p][k], 0.0);
            }
        }
        let proj = surf.project_range_means_to_hull_3d([0.5, 0.5, 0.5]);
        assert!(
            (proj[0] + proj[1] + proj[2] - 1.0).abs() < 1e-13,
            "ChipEV hull sum != 1.0: {:?}",
            proj
        );
    }

    #[test]
    fn flat_payout_exact_zero_and_no_nan() {
        let surf = MultiwayUtilitySurface3::from_icm(
            600,
            [2000, 3000, 4000],
            &[5000.0],
            &[100.0, 100.0, 100.0, 100.0],
            MultiwayBountyJumps3::default(),
        )
        .unwrap();
        assert!(surf.all_flat());
        assert!(!surf.is_chipev);
        let proj = surf.project_range_means_to_hull_3d([0.3, 0.4, 0.5]);
        assert_eq!(proj, [0.0, 0.0, 0.0]);
        let raw = surf.denormalize(proj);
        for p in 0..3 {
            assert!((raw[p] - 100.0).abs() < 1e-12);
        }
    }
}
