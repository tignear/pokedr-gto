//! Exact 3-Player Postflop CFR+ / DCFR+ Solver (`P0 = OOP < P1 = MID < P2 = IP`).
//!
//! Certified Rev 3 design invariants (0 P0 / 0 P1 across Astra & Carbon):
//! - **Exact $O(K \log K + 47 \cdot K)$ 52-Card 3-Way River Showdown Kernel** (`eval_3way_river_showdown_exact`):
//!   All 13 strict/tied orderings, arbitrary layered side pots, arbitrary non-zero-sum utilities,
//!   forward + role-swapped reverse sweeps (`M_{1>2}^{>t}` pairs `E_{2,s}` vs `X_1^{>s}`),
//!   same-tier diagonal auto-exclusion, per-tier `D_t` for `(P0=P1=P2)`, `< 1e-13` vs $O(K^3)$ brute force!
//! - **Exact Frozen-$r_f^{(c_5)}$ HU River Showdown Kernel** (`eval_hu_river_with_folded_3rd_exact`):
//!   Preserves folded 3rd player's `c_5`-filtered range on Turn-fold HU River subtrees (Carbon P0-2),
//!   eliminating mucked-card re-deals and guaranteeing `< 1e-13` telescoping with `1/42.0` chance divisor!
//! - **Unified Convention B**: Every terminal leaf returns raw unnormalized `W_disj(R_{q1}, R_{q2} | h_p) * u_tilde_p`;
//!   Chance nodes divide by exact `43.0` (Flop->Turn) and `42.0` (Turn->River) (or exact Horvitz-Thompson
//!   `w_k / (U - 6)` for stratified sampling), normalizing once at root!
//! - **Per-Seat Normalized DCFR+ & `NashConv_max`**: Solves in strictly `G1`-invariant `u_tilde_p`
//!   space (`flat_p => 0.0`) with deterministic `P0 -> P1 -> P2` alternating updates, first-half decaying
//!   Trembling-Hand floor (`0.0` in 2nd half, zero QRE bias), and exact per-seat `NashConv_max` gating!

use crate::cards::{Board, Card};
use crate::multiway_icm::{
    MultiwayBountyJumps3, MultiwayUtilitySurface3, NUM_3WAY_SHOWDOWN_OUTCOMES, other_two_ordered,
    settle_side_pots_3way_exact, showdown_rank_groups_3way,
};
use crate::terminal_cfv::PreparedTerminalBoard;
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

/// Exact 52-card single-player combo weight summary over a fixed board.
#[derive(Clone)]
pub struct BoardComboSummary {
    pub tot: f64,
    pub card: [f64; 52],
    pub mat: [[f64; 52]; 52],
}

impl BoardComboSummary {
    pub fn zero() -> Self {
        Self {
            tot: 0.0,
            card: [0.0; 52],
            mat: [[0.0; 52]; 52],
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.tot = 0.0;
        self.card = [0.0; 52];
        self.mat = [[0.0; 52]; 52];
    }

    /// Sparse exact reset: zeros ONLY entries touched by `items` (100% bit-exact zeroing,
    /// avoids `21.6 KB` full-matrix `memset(0)` on every hand-strength tier!).
    #[inline(always)]
    pub fn clear_from(&mut self, items: &[(usize, usize, f64)]) {
        self.tot = 0.0;
        for &(a, b, _) in items {
            self.card[a] = 0.0;
            self.card[b] = 0.0;
            self.mat[a][b] = 0.0;
            self.mat[b][a] = 0.0;
        }
    }

    #[inline(always)]
    pub fn clear_entries(&mut self, entries: &[(usize, usize, usize)]) {
        self.tot = 0.0;
        for &(_, a, b) in entries {
            self.card[a] = 0.0;
            self.card[b] = 0.0;
            self.mat[a][b] = 0.0;
            self.mat[b][a] = 0.0;
        }
    }

    #[inline(always)]
    pub fn add_combo(&mut self, a: usize, b: usize, w: f64) {
        self.tot += w;
        self.card[a] += w;
        self.card[b] += w;
        self.mat[a][b] += w;
        self.mat[b][a] += w;
    }

    #[inline(always)]
    pub fn remove_combo(&mut self, a: usize, b: usize, w: f64) {
        self.tot -= w;
        self.card[a] -= w;
        self.card[b] -= w;
        self.mat[a][b] -= w;
        self.mat[b][a] -= w;
    }

    #[inline(always)]
    pub fn disj_mass(&self, p: usize, q: usize) -> f64 {
        (self.tot - self.card[p] - self.card[q] + self.mat[p][q]).max(0.0)
    }
}

/// Pair-measure summary `(tot, card[52], mat[52][52])` over disjoint `(h_a, h_b)` pairs
/// supporting $O(1)$ exact 2-card inclusion-exclusion queries against a 3rd hand `{p, q}`.
#[derive(Clone)]
struct PairMeasure52 {
    tot: f64,
    card: [f64; 52],
    mat: [[f64; 52]; 52],
}

impl PairMeasure52 {
    fn zero() -> Self {
        Self {
            tot: 0.0,
            card: [0.0; 52],
            mat: [[0.0; 52]; 52],
        }
    }

    /// Add all disjoint pairs `(h_a, h_b)` with `h_a = (a, b, w_a)` from `a_list` and `h_b` from `b_sum`.
    /// Note: omits `M.mat[a][b]` and `M.mat[c][d]` (both cards in one hand) because for any query
    /// `h_0 = {p, q}` in a STRICTLY distinct tier (`r_a, r_b < t` or `r_a, r_b > t`), neither `h_a`
    /// nor `h_b` can equal `{p, q}` (Astra Rev 2 verification: exact 0 error!).
    #[inline]
    fn add_pair_set(
        &mut self,
        a_list: &[(usize, usize, f64)],
        b_sum: &BoardComboSummary,
        live_cards: &[usize],
    ) {
        self.add_pair_set_weighted(a_list, b_sum, live_cards, 1.0);
    }

    #[inline]
    fn add_pair_set_weighted(
        &mut self,
        a_list: &[(usize, usize, f64)],
        b_sum: &BoardComboSummary,
        live_cards: &[usize],
        mult: f64,
    ) {
        if a_list.is_empty() || b_sum.tot <= 0.0 || mult == 0.0 {
            return;
        }
        for &(a, b, wa_raw) in a_list {
            if wa_raw <= 0.0 {
                continue;
            }
            let wa = wa_raw * mult;
            let w_disj = b_sum.tot - b_sum.card[a] - b_sum.card[b] + b_sum.mat[a][b];
            if w_disj <= 0.0 {
                continue;
            }
            let ww = wa * w_disj;
            self.tot += ww;
            self.card[a] += ww;
            self.card[b] += ww;
            let b_mat_a = &b_sum.mat[a];
            let b_mat_b = &b_sum.mat[b];
            for &q in live_cards {
                if q == a || q == b {
                    continue;
                }
                let cq = b_sum.card[q] - b_mat_a[q] - b_mat_b[q];
                if cq != 0.0 {
                    let wc = wa * cq;
                    self.card[q] += wc;
                    self.mat[a][q] += wc;
                    self.mat[q][a] += wc;
                    self.mat[b][q] += wc;
                    self.mat[q][b] += wc;
                }
            }
        }
    }

    /// Signed query (no `.max(0.0)` clamp!) for linear utility-difference `PairMeasure52`!
    #[inline(always)]
    fn query_disj_strict_tier_signed(&self, p: usize, q: usize) -> f64 {
        self.tot - self.card[p] - self.card[q] + self.mat[p][q]
    }

    /// Exact $O(1)$ 2-card inclusion-exclusion query for `{p, q}` strictly disjoint in tier from `(h_a, h_b)`.
    #[inline(always)]
    fn query_disj_strict_tier(&self, p: usize, q: usize) -> f64 {
        (self.tot - self.card[p] - self.card[q] + self.mat[p][q]).max(0.0)
    }
}

/// Exact $O(U \cdot K)$ 3-player disjoint opponent-pair raw mass `W_disj(R_{q1}, R_{q2} | h_p)`
/// on ANY board (3-, 4-, or 5-card board with `live_cards` = unseen cards `U = 49/48/47`).
pub fn eval_2opp_disj_board_raw(
    combos: &[(u8, u8)],
    live_cards: &[usize],
    reach: &[&[f64]; 3],
    out_mass: &mut [Vec<f64>; 3],
) {
    eval_2opp_disj_board_raw_ex(combos, live_cards, reach, None, None, out_mass);
}

/// Target-seat & sparse-active-combo specialized `eval_2opp_disj_board_raw`.
pub fn eval_2opp_disj_board_raw_ex(
    combos: &[(u8, u8)],
    live_cards: &[usize],
    reach: &[&[f64]; 3],
    target_seat: Option<usize>,
    active_ids: Option<&[Vec<usize>; 3]>,
    out_mass: &mut [Vec<f64>; 3],
) {
    let n = combos.len();
    let seat_range = match target_seat {
        Some(s) => s..(s + 1),
        None => 0..3,
    };
    let mut need_sum = [false; 3];
    for p in seat_range.clone() {
        let (q1, q2) = other_two_ordered(p);
        need_sum[q1] = true;
        need_sum[q2] = true;
    }

    let mut sums = [
        BoardComboSummary::zero(),
        BoardComboSummary::zero(),
        BoardComboSummary::zero(),
    ];
    let mut prod_sums = [
        BoardComboSummary::zero(), // (1, 2)
        BoardComboSummary::zero(), // (0, 2)
        BoardComboSummary::zero(), // (0, 1)
    ];

    for (i, &(a_u8, b_u8)) in combos.iter().enumerate() {
        let a = a_u8 as usize;
        let b = b_u8 as usize;
        let r0 = reach[0][i];
        let r1 = reach[1][i];
        let r2 = reach[2][i];
        if need_sum[0] && r0 > 0.0 {
            sums[0].add_combo(a, b, r0);
        }
        if need_sum[1] && r1 > 0.0 {
            sums[1].add_combo(a, b, r1);
        }
        if need_sum[2] && r2 > 0.0 {
            sums[2].add_combo(a, b, r2);
        }
        if (target_seat.is_none() || target_seat == Some(0)) && r1 > 0.0 && r2 > 0.0 {
            prod_sums[0].add_combo(a, b, r1 * r2);
        }
        if (target_seat.is_none() || target_seat == Some(1)) && r0 > 0.0 && r2 > 0.0 {
            prod_sums[1].add_combo(a, b, r0 * r2);
        }
        if (target_seat.is_none() || target_seat == Some(2)) && r0 > 0.0 && r1 > 0.0 {
            prod_sums[2].add_combo(a, b, r0 * r1);
        }
    }

    for p in seat_range {
        out_mass[p].resize(n, 0.0);
        let (q1, q2) = other_two_ordered(p);
        let s1 = &sums[q1];
        let s2 = &sums[q2];
        let s12 = &prod_sums[p];
        if s1.tot <= 0.0 || s2.tot <= 0.0 {
            out_mass[p].fill(0.0);
            continue;
        }
        let eval_i = |i: usize| -> f64 {
            let (a_u8, b_u8) = combos[i];
            let a = a_u8 as usize;
            let b = b_u8 as usize;
            let w1 = s1.disj_mass(a, b);
            if w1 <= 0.0 {
                return 0.0;
            }
            let w2 = s2.disj_mass(a, b);
            if w2 <= 0.0 {
                return 0.0;
            }
            let mut ov = 0.0f64;
            let m1a = &s1.mat[a];
            let m1b = &s1.mat[b];
            let m2a = &s2.mat[a];
            let m2b = &s2.mat[b];
            for &x in live_cards {
                if x == a || x == b {
                    continue;
                }
                let c1 = s1.card[x] - m1a[x] - m1b[x];
                let c2 = s2.card[x] - m2a[x] - m2b[x];
                ov += c1 * c2;
            }
            let same = s12.disj_mass(a, b);
            (w1 * w2 - ov + same).max(0.0)
        };
        if let Some(aids) = active_ids {
            out_mass[p].fill(0.0);
            for &i in &aids[p] {
                out_mass[p][i] = eval_i(i);
            }
        } else {
            for i in 0..n {
                out_mass[p][i] = eval_i(i);
            }
        }
    }
}

/// Exact $O(K \log K + 47 \cdot K)$ 52-card 3-player River Showdown Kernel (all 13 rank orderings,
/// arbitrary layered side pots, arbitrary non-zero-sum utilities `u_outcomes[13][3]`).
pub fn eval_3way_river_showdown_exact(
    prepared: &PreparedTerminalBoard,
    live_cards: &[usize],
    reach: &[&[f64]; 3],
    u_outcomes: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
    out_cfv: &mut [Vec<f64>; 3],
) {
    eval_3way_river_showdown_exact_ex(
        prepared,
        live_cards,
        reach,
        u_outcomes,
        None,
        None,
        None,
        out_cfv,
    );
}

/// Precomputed sparse-active tier structure for a single River board (built ONCE per River card
/// before CFR, avoiding per-leaf tier partitioning and skipping all dead 0-reach combos!).
#[derive(Clone)]
pub struct PrecomputedRiverTiers {
    /// Active `(combo_idx, card_a, card_b)` entries sorted ascending by hand strength.
    pub sorted_entries: Vec<(usize, usize, usize)>,
    /// Tier slices `(start, end)` into `sorted_entries`.
    pub tiers: Vec<(usize, usize)>,
}

impl PrecomputedRiverTiers {
    pub fn build(prepared: &PreparedTerminalBoard, union_active_mask: Option<&[bool]>) -> Self {
        let combos = prepared.combos();
        let order = prepared.order();
        let mut sorted_entries = Vec::with_capacity(order.len());
        let mut tiers = Vec::with_capacity(128);
        let mut s_idx = 0usize;
        while s_idx < order.len() {
            let str_t = prepared.strength(order[s_idx]);
            let mut e_idx = s_idx + 1;
            while e_idx < order.len() && prepared.strength(order[e_idx]) == str_t {
                e_idx += 1;
            }
            let t_start = sorted_entries.len();
            for &ci in &order[s_idx..e_idx] {
                if union_active_mask.map_or(true, |mk| mk[ci]) {
                    let c = combos[ci];
                    sorted_entries.push((ci, c.first.index(), c.second.index()));
                }
            }
            if sorted_entries.len() > t_start {
                tiers.push((t_start, sorted_entries.len()));
            }
            s_idx = e_idx;
        }
        Self {
            sorted_entries,
            tiers,
        }
    }

    /// Filter full-board tiers down to ONLY combos where `union_mask[ci]` is true, reusing `out`'s buffers!
    pub fn filter_active_into(&self, union_mask: &[bool], out: &mut PrecomputedRiverTiers) {
        out.sorted_entries.clear();
        out.tiers.clear();
        for &(ts, te) in &self.tiers {
            let start = out.sorted_entries.len();
            for &entry in &self.sorted_entries[ts..te] {
                if union_mask[entry.0] {
                    out.sorted_entries.push(entry);
                }
            }
            if out.sorted_entries.len() > start {
                out.tiers.push((start, out.sorted_entries.len()));
            }
        }
    }
}

/// Reusable zero-allocation scratch buffers for multi-board 3-way check-down anchor evaluation!
pub struct Showdown3WScratch {
    x1_lt: BoardComboSummary,
    x1_gt: BoardComboSummary,
    x2_lt: BoardComboSummary,
    x2_gt: BoardComboSummary,
    d_lt: BoardComboSummary,
    d_gt: BoardComboSummary,
    e1_sum: BoardComboSummary,
    e2_sum: BoardComboSummary,
    d_sum: BoardComboSummary,
    x1_suf: BoardComboSummary,
    x2_suf: BoardComboSummary,
    e1_list: Vec<(usize, usize, f64)>,
    e2_list: Vec<(usize, usize, f64)>,
    d_list: Vec<(usize, usize, f64)>,
}

impl Showdown3WScratch {
    pub fn new() -> Self {
        Self {
            x1_lt: BoardComboSummary::zero(),
            x1_gt: BoardComboSummary::zero(),
            x2_lt: BoardComboSummary::zero(),
            x2_gt: BoardComboSummary::zero(),
            d_lt: BoardComboSummary::zero(),
            d_gt: BoardComboSummary::zero(),
            e1_sum: BoardComboSummary::zero(),
            e2_sum: BoardComboSummary::zero(),
            d_sum: BoardComboSummary::zero(),
            x1_suf: BoardComboSummary::zero(),
            x2_suf: BoardComboSummary::zero(),
            e1_list: Vec::with_capacity(64),
            e2_list: Vec::with_capacity(64),
            d_list: Vec::with_capacity(64),
        }
    }
}

impl Default for Showdown3WScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Target-seat & sparse-active-combo specialized exact 3-way River Showdown Kernel.
///
/// Automatically unlocks the **zero-PairMeasure single-pass fast path** whenever `u_top` or `u_bot`
/// does not depend on opponent tie-breaking order (`top_same` / `bot_same` — 100% of ChipEV & equal-
/// commit showdowns, ~8–10× faster and bit-exact to `< 1e-14`!), while preserving the full 13-ordering
/// forward+reverse sweep whenever asymmetric side-pot or ICM loser-ordering differs!
pub fn eval_3way_river_showdown_exact_ex(
    prepared: &PreparedTerminalBoard,
    live_cards: &[usize],
    reach: &[&[f64]; 3],
    u_outcomes: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
    target_seat: Option<usize>,
    active_mask: Option<&[Vec<bool>; 3]>,
    pre_tiers: Option<&PrecomputedRiverTiers>,
    out_cfv: &mut [Vec<f64>; 3],
) {
    let n = prepared.combos().len();
    let seat_range = match target_seat {
        Some(s) => s..(s + 1),
        None => 0..3,
    };
    for p in seat_range.clone() {
        out_cfv[p].resize(n, 0.0);
        out_cfv[p].fill(0.0);
    }
    let owned_tiers;
    let pt: &PrecomputedRiverTiers = if let Some(t) = pre_tiers {
        t
    } else {
        owned_tiers = PrecomputedRiverTiers::build(prepared, None);
        &owned_tiers
    };
    if pt.tiers.is_empty() {
        return;
    }

    const SEAT_OUTCOME_MAP: [[usize; 13]; 3] = [
        [0, 1, 9, 3, 5, 8, 2, 4, 6, 7, 10, 11, 12],
        [2, 3, 10, 1, 4, 7, 0, 5, 6, 8, 9, 11, 12],
        [4, 5, 11, 0, 2, 6, 1, 3, 7, 8, 9, 10, 12],
    ];

    let mut need_tot = [false; 3];
    for p in seat_range.clone() {
        let (q1, q2) = other_two_ordered(p);
        need_tot[q1] = true;
        need_tot[q2] = true;
    }
    let mut tot_all = [
        BoardComboSummary::zero(),
        BoardComboSummary::zero(),
        BoardComboSummary::zero(),
    ];
    for &(ci, a, b) in &pt.sorted_entries {
        if need_tot[0] && reach[0][ci] > 0.0 {
            tot_all[0].add_combo(a, b, reach[0][ci]);
        }
        if need_tot[1] && reach[1][ci] > 0.0 {
            tot_all[1].add_combo(a, b, reach[1][ci]);
        }
        if need_tot[2] && reach[2][ci] > 0.0 {
            tot_all[2].add_combo(a, b, reach[2][ci]);
        }
    }

    for p in seat_range {
        let (q1, q2) = other_two_ordered(p);
        if tot_all[q1].tot <= 0.0 || tot_all[q2].tot <= 0.0 {
            continue;
        }
        let omap = &SEAT_OUTCOME_MAP[p];
        let u_top_12 = u_outcomes[omap[0]][p];
        let u_top_21 = u_outcomes[omap[1]][p];
        let u_top_eq = u_outcomes[omap[2]][p];
        let u_bot_12 = u_outcomes[omap[3]][p];
        let u_bot_21 = u_outcomes[omap[4]][p];
        let u_bot_eq = u_outcomes[omap[5]][p];
        let u_mid_12 = u_outcomes[omap[6]][p];
        let u_mid_21 = u_outcomes[omap[7]][p];
        let u_tie_p1_gt2 = u_outcomes[omap[8]][p];
        let u_tie_p2_gt1 = u_outcomes[omap[9]][p];
        let u_tie_1_gt_p2 = u_outcomes[omap[10]][p];
        let u_tie_2_gt_p1 = u_outcomes[omap[11]][p];
        let u_tie_all = u_outcomes[omap[12]][p];

        let max_u = (0..13)
            .map(|o| u_outcomes[o][p].abs())
            .fold(0.0f64, f64::max);
        let u_tol = 1e-13 * max_u;
        let top_same =
            (u_top_12 - u_top_21).abs() <= u_tol && (u_top_12 - u_top_eq).abs() <= u_tol;
        let bot_same =
            (u_bot_12 - u_bot_21).abs() <= u_tol && (u_bot_12 - u_bot_eq).abs() <= u_tol;

        let r1 = reach[q1];
        let r2 = reach[q2];
        let p_mask = active_mask.map(|m| m[p].as_slice());

        let mut x1_lt = BoardComboSummary::zero();
        let mut x2_lt = BoardComboSummary::zero();
        let mut x1_gt = tot_all[q1].clone();
        let mut x2_gt = tot_all[q2].clone();

        // Maintain `d_lt` and `d_gt` (same-combo `r1*r2`) only when `top_same` or `bot_same`!
        let mut d_lt = BoardComboSummary::zero();
        let mut d_gt = BoardComboSummary::zero();
        if bot_same {
            for &(ci, a, b) in &pt.sorted_entries {
                let w1 = r1[ci];
                let w2 = r2[ci];
                if w1 > 0.0 && w2 > 0.0 {
                    d_gt.add_combo(a, b, w1 * w2);
                }
            }
        }

        let mut m_1gt2_lt = if !top_same { Some(PairMeasure52::zero()) } else { None };
        let mut m_2gt1_lt = if !top_same { Some(PairMeasure52::zero()) } else { None };
        let mut m_1eq2_lt = if !top_same { Some(PairMeasure52::zero()) } else { None };

        let mut e1_sum = BoardComboSummary::zero();
        let mut e2_sum = BoardComboSummary::zero();
        let mut d_sum = BoardComboSummary::zero();
        let mut e1_list: Vec<(usize, usize, f64)> = Vec::with_capacity(64);
        let mut e2_list: Vec<(usize, usize, f64)> = Vec::with_capacity(64);
        let mut d_list: Vec<(usize, usize, f64)> = Vec::with_capacity(64);

        for &(ts, te) in &pt.tiers {
            e1_sum.clear_from(&e1_list);
            e2_sum.clear_from(&e2_list);
            d_sum.clear_from(&d_list);
            e1_list.clear();
            e2_list.clear();
            d_list.clear();
            let mut any_query = false;
            for &(ci, a, b) in &pt.sorted_entries[ts..te] {
                if p_mask.map_or(true, |mk| mk[ci]) {
                    any_query = true;
                }
                let w1 = r1[ci];
                let w2 = r2[ci];
                if w1 > 0.0 {
                    e1_sum.add_combo(a, b, w1);
                    x1_gt.remove_combo(a, b, w1);
                    e1_list.push((a, b, w1));
                }
                if w2 > 0.0 {
                    e2_sum.add_combo(a, b, w2);
                    x2_gt.remove_combo(a, b, w2);
                    e2_list.push((a, b, w2));
                }
                if w1 > 0.0 && w2 > 0.0 {
                    let prod = w1 * w2;
                    d_sum.add_combo(a, b, prod);
                    d_list.push((a, b, prod));
                    if bot_same {
                        d_gt.remove_combo(a, b, prod);
                    }
                }
            }

            if any_query {
                for &(ci, a, b) in &pt.sorted_entries[ts..te] {
                    if let Some(mk) = p_mask {
                        if !mk[ci] {
                            continue;
                        }
                    }
                    let mut acc = 0.0f64;
                    if !top_same {
                        let w_top_12 = m_1gt2_lt.as_ref().unwrap().query_disj_strict_tier(a, b);
                        let w_top_21 = m_2gt1_lt.as_ref().unwrap().query_disj_strict_tier(a, b);
                        let w_top_eq = m_1eq2_lt.as_ref().unwrap().query_disj_strict_tier(a, b);
                        acc += w_top_12 * u_top_12 + w_top_21 * u_top_21 + w_top_eq * u_top_eq;
                    }

                    let w1_lt = x1_lt.disj_mass(a, b);
                    let w1_gt = x1_gt.disj_mass(a, b);
                    let w1_eq = e1_sum.disj_mass(a, b);
                    let w2_lt = x2_lt.disj_mass(a, b);
                    let w2_gt = x2_gt.disj_mass(a, b);
                    let w2_eq = e2_sum.disj_mass(a, b);

                    let need_top_comb = top_same && w1_lt > 0.0 && w2_lt > 0.0;
                    let need_bot_comb = bot_same && w1_gt > 0.0 && w2_gt > 0.0;
                    let need_mid_12 = w1_gt > 0.0 && w2_lt > 0.0;
                    let need_mid_21 = w1_lt > 0.0 && w2_gt > 0.0;
                    let need_p1_gt2 = w1_eq > 0.0 && w2_lt > 0.0;
                    let need_p2_gt1 = w1_lt > 0.0 && w2_eq > 0.0;
                    let need_1_gt_p2 = w1_gt > 0.0 && w2_eq > 0.0;
                    let need_2_gt_p1 = w1_eq > 0.0 && w2_gt > 0.0;
                    let need_all3 = w1_eq > 0.0 && w2_eq > 0.0;

                    if need_top_comb
                        || need_bot_comb
                        || need_mid_12
                        || need_mid_21
                        || need_p1_gt2
                        || need_p2_gt1
                        || need_1_gt_p2
                        || need_2_gt_p1
                        || need_all3
                    {
                        let mut ov_top = 0.0f64;
                        let mut ov_bot = 0.0f64;
                        let mut ov_mid_12 = 0.0f64;
                        let mut ov_mid_21 = 0.0f64;
                        let mut ov_p1_gt2 = 0.0f64;
                        let mut ov_p2_gt1 = 0.0f64;
                        let mut ov_1_gt_p2 = 0.0f64;
                        let mut ov_2_gt_p1 = 0.0f64;
                        let mut ov_all3 = 0.0f64;

                        for &x in live_cards {
                            if x == a || x == b {
                                continue;
                            }
                            let c1_lt = x1_lt.card[x] - x1_lt.mat[a][x] - x1_lt.mat[b][x];
                            let c1_gt = x1_gt.card[x] - x1_gt.mat[a][x] - x1_gt.mat[b][x];
                            let c1_eq = e1_sum.card[x] - e1_sum.mat[a][x] - e1_sum.mat[b][x];
                            let c2_lt = x2_lt.card[x] - x2_lt.mat[a][x] - x2_lt.mat[b][x];
                            let c2_gt = x2_gt.card[x] - x2_gt.mat[a][x] - x2_gt.mat[b][x];
                            let c2_eq = e2_sum.card[x] - e2_sum.mat[a][x] - e2_sum.mat[b][x];

                            if top_same {
                                ov_top += c1_lt * c2_lt;
                            }
                            if bot_same {
                                ov_bot += c1_gt * c2_gt;
                            }
                            ov_mid_12 += c1_gt * c2_lt;
                            ov_mid_21 += c1_lt * c2_gt;
                            ov_p1_gt2 += c1_eq * c2_lt;
                            ov_p2_gt1 += c1_lt * c2_eq;
                            ov_1_gt_p2 += c1_gt * c2_eq;
                            ov_2_gt_p1 += c1_eq * c2_gt;
                            ov_all3 += c1_eq * c2_eq;
                        }

                        if need_top_comb {
                            acc += (w1_lt * w2_lt - ov_top + d_lt.disj_mass(a, b)).max(0.0)
                                * u_top_12;
                        }
                        if need_bot_comb {
                            acc += (w1_gt * w2_gt - ov_bot + d_gt.disj_mass(a, b)).max(0.0)
                                * u_bot_12;
                        }
                        if need_mid_12 {
                            acc += (w1_gt * w2_lt - ov_mid_12).max(0.0) * u_mid_12;
                        }
                        if need_mid_21 {
                            acc += (w1_lt * w2_gt - ov_mid_21).max(0.0) * u_mid_21;
                        }
                        if need_p1_gt2 {
                            acc += (w1_eq * w2_lt - ov_p1_gt2).max(0.0) * u_tie_p1_gt2;
                        }
                        if need_p2_gt1 {
                            acc += (w1_lt * w2_eq - ov_p2_gt1).max(0.0) * u_tie_p2_gt1;
                        }
                        if need_1_gt_p2 {
                            acc += (w1_gt * w2_eq - ov_1_gt_p2).max(0.0) * u_tie_1_gt_p2;
                        }
                        if need_2_gt_p1 {
                            acc += (w1_eq * w2_gt - ov_2_gt_p1).max(0.0) * u_tie_2_gt_p1;
                        }
                        if need_all3 {
                            let same_all3 = d_sum.disj_mass(a, b);
                            acc += (w1_eq * w2_eq - ov_all3 + same_all3).max(0.0) * u_tie_all;
                        }
                    }
                    out_cfv[p][ci] = acc;
                }
            }

            if !e1_list.is_empty() || !e2_list.is_empty() {
                if !top_same {
                    m_1gt2_lt
                        .as_mut()
                        .unwrap()
                        .add_pair_set(&e1_list, &x2_lt, live_cards);
                    m_2gt1_lt
                        .as_mut()
                        .unwrap()
                        .add_pair_set(&e2_list, &x1_lt, live_cards);
                    m_1eq2_lt
                        .as_mut()
                        .unwrap()
                        .add_pair_set(&e1_list, &e2_sum, live_cards);
                }
                for &(a, b, w1) in &e1_list {
                    x1_lt.add_combo(a, b, w1);
                }
                for &(a, b, w2) in &e2_list {
                    x2_lt.add_combo(a, b, w2);
                }
                if top_same {
                    for &(ci, a, b) in &pt.sorted_entries[ts..te] {
                        let w1 = r1[ci];
                        let w2 = r2[ci];
                        if w1 > 0.0 && w2 > 0.0 {
                            d_lt.add_combo(a, b, w1 * w2);
                        }
                    }
                }
            }
        }

        // --- Pass 2: Reverse sweep ONLY when `!bot_same` (asymmetric side-pot / ICM loser ordering)! ---
        if !bot_same {
            let mut x1_suf = BoardComboSummary::zero();
            let mut x2_suf = BoardComboSummary::zero();
            let mut m_1gt2_gt = PairMeasure52::zero();
            let mut m_2gt1_gt = PairMeasure52::zero();
            let mut m_1eq2_gt = PairMeasure52::zero();

            for &(ts, te) in pt.tiers.iter().rev() {
                for &(ci, a, b) in &pt.sorted_entries[ts..te] {
                    if let Some(mk) = p_mask {
                        if !mk[ci] {
                            continue;
                        }
                    }
                    let w_bot_12 = m_1gt2_gt.query_disj_strict_tier(a, b);
                    let w_bot_21 = m_2gt1_gt.query_disj_strict_tier(a, b);
                    let w_bot_eq = m_1eq2_gt.query_disj_strict_tier(a, b);
                    out_cfv[p][ci] +=
                        w_bot_12 * u_bot_12 + w_bot_21 * u_bot_21 + w_bot_eq * u_bot_eq;
                }

                e1_sum.clear_from(&e1_list);
                e2_sum.clear_from(&e2_list);
                e1_list.clear();
                e2_list.clear();
                for &(ci, a, b) in &pt.sorted_entries[ts..te] {
                    let w1 = r1[ci];
                    let w2 = r2[ci];
                    if w1 > 0.0 {
                        e1_sum.add_combo(a, b, w1);
                        e1_list.push((a, b, w1));
                    }
                    if w2 > 0.0 {
                        e2_sum.add_combo(a, b, w2);
                        e2_list.push((a, b, w2));
                    }
                }

                if !e1_list.is_empty() || !e2_list.is_empty() {
                    m_1gt2_gt.add_pair_set(&e2_list, &x1_suf, live_cards);
                    m_2gt1_gt.add_pair_set(&e1_list, &x2_suf, live_cards);
                    m_1eq2_gt.add_pair_set(&e1_list, &e2_sum, live_cards);
                    for &(a, b, w1) in &e1_list {
                        x1_suf.add_combo(a, b, w1);
                    }
                    for &(a, b, w2) in &e2_list {
                        x2_suf.add_combo(a, b, w2);
                    }
                }
            }
        }
    }
}

/// Single-pass 3-way River check-down kernel computing exact `(eq3, u_sd, opp_mass)` simultaneously
/// across all 3 seats on an already active-filtered `PrecomputedRiverTiers`, reusing `Showdown3WScratch`
/// with sparse `clear_entries` so ZERO `21.6 KB` matrix `memset` occurs between runout boards!
#[allow(clippy::too_many_arguments)]
pub fn eval_3way_river_showdown_dual_with_mass(
    pt: &PrecomputedRiverTiers,
    live_cards: &[usize],
    reach: &[&[f64]; 3],
    u_outcomes: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
    active_mask: &[Vec<bool>; 3],
    scratch: &mut Showdown3WScratch,
    out_eq: &mut [Vec<f64>; 3],
    out_u: &mut [Vec<f64>; 3],
    out_mass: &mut [Vec<f64>; 3],
) {
    if pt.tiers.is_empty() {
        return;
    }
    const SEAT_OUTCOME_MAP: [[usize; 13]; 3] = [
        [0, 1, 9, 3, 5, 8, 2, 4, 6, 7, 10, 11, 12],
        [2, 3, 10, 1, 4, 7, 0, 5, 6, 8, 9, 11, 12],
        [4, 5, 11, 0, 2, 6, 1, 3, 7, 8, 9, 10, 12],
    ];

    for p in 0..3 {
        let (q1, q2) = other_two_ordered(p);
        let r1 = reach[q1];
        let r2 = reach[q2];
        let p_mask = active_mask[p].as_slice();

        let omap = &SEAT_OUTCOME_MAP[p];
        let u_top_12 = u_outcomes[omap[0]][p];
        let u_top_21 = u_outcomes[omap[1]][p];
        let u_top_eq = u_outcomes[omap[2]][p];
        let u_bot_12 = u_outcomes[omap[3]][p];
        let u_bot_21 = u_outcomes[omap[4]][p];
        let u_bot_eq = u_outcomes[omap[5]][p];
        let u_mid_12 = u_outcomes[omap[6]][p];
        let u_mid_21 = u_outcomes[omap[7]][p];
        let u_tie_p1_gt2 = u_outcomes[omap[8]][p];
        let u_tie_p2_gt1 = u_outcomes[omap[9]][p];
        let u_tie_1_gt_p2 = u_outcomes[omap[10]][p];
        let u_tie_2_gt_p1 = u_outcomes[omap[11]][p];
        let u_tie_all = u_outcomes[omap[12]][p];

        let max_u = (0..13)
            .map(|o| u_outcomes[o][p].abs())
            .fold(0.0f64, f64::max);
        let u_tol = 1e-13 * max_u;
        let top_same =
            (u_top_12 - u_top_21).abs() <= u_tol && (u_top_12 - u_top_eq).abs() <= u_tol;
        let bot_same =
            (u_bot_12 - u_bot_21).abs() <= u_tol && (u_bot_12 - u_bot_eq).abs() <= u_tol;

        let mut any_q1 = false;
        let mut any_q2 = false;
        for &(ci, a, b) in &pt.sorted_entries {
            let w1 = r1[ci];
            let w2 = r2[ci];
            if w1 > 0.0 {
                scratch.x1_gt.add_combo(a, b, w1);
                any_q1 = true;
            }
            if w2 > 0.0 {
                scratch.x2_gt.add_combo(a, b, w2);
                any_q2 = true;
            }
            if w1 > 0.0 && w2 > 0.0 {
                scratch.d_gt.add_combo(a, b, w1 * w2);
            }
        }
        if !any_q1 || !any_q2 {
            scratch.x1_gt.clear_entries(&pt.sorted_entries);
            scratch.x2_gt.clear_entries(&pt.sorted_entries);
            scratch.d_gt.clear_entries(&pt.sorted_entries);
            continue;
        }

        let mut m_1gt2_lt = if !top_same { Some(PairMeasure52::zero()) } else { None };
        let mut m_2gt1_lt = if !top_same { Some(PairMeasure52::zero()) } else { None };
        let mut m_1eq2_lt = if !top_same { Some(PairMeasure52::zero()) } else { None };

        for &(ts, te) in &pt.tiers {
            scratch.e1_sum.clear_from(&scratch.e1_list);
            scratch.e2_sum.clear_from(&scratch.e2_list);
            scratch.d_sum.clear_from(&scratch.d_list);
            scratch.e1_list.clear();
            scratch.e2_list.clear();
            scratch.d_list.clear();

            let mut any_query = false;
            for &(ci, a, b) in &pt.sorted_entries[ts..te] {
                if p_mask[ci] {
                    any_query = true;
                }
                let w1 = r1[ci];
                let w2 = r2[ci];
                if w1 > 0.0 {
                    scratch.e1_sum.add_combo(a, b, w1);
                    scratch.x1_gt.remove_combo(a, b, w1);
                    scratch.e1_list.push((a, b, w1));
                }
                if w2 > 0.0 {
                    scratch.e2_sum.add_combo(a, b, w2);
                    scratch.x2_gt.remove_combo(a, b, w2);
                    scratch.e2_list.push((a, b, w2));
                }
                if w1 > 0.0 && w2 > 0.0 {
                    let prod = w1 * w2;
                    scratch.d_sum.add_combo(a, b, prod);
                    scratch.d_list.push((a, b, prod));
                    scratch.d_gt.remove_combo(a, b, prod);
                }
            }

            if any_query {
                for &(ci, a, b) in &pt.sorted_entries[ts..te] {
                    if !p_mask[ci] {
                        continue;
                    }
                    let mut acc_u = 0.0f64;
                    let mut acc_eq = 0.0f64;
                    let mut acc_m = 0.0f64;

                    let w1_lt = scratch.x1_lt.disj_mass(a, b);
                    let w1_gt = scratch.x1_gt.disj_mass(a, b);
                    let w1_eq = scratch.e1_sum.disj_mass(a, b);
                    let w2_lt = scratch.x2_lt.disj_mass(a, b);
                    let w2_gt = scratch.x2_gt.disj_mass(a, b);
                    let w2_eq = scratch.e2_sum.disj_mass(a, b);

                    let need_top = w1_lt > 0.0 && w2_lt > 0.0;
                    let need_bot = w1_gt > 0.0 && w2_gt > 0.0;
                    let need_mid_12 = w1_gt > 0.0 && w2_lt > 0.0;
                    let need_mid_21 = w1_lt > 0.0 && w2_gt > 0.0;
                    let need_p1_gt2 = w1_eq > 0.0 && w2_lt > 0.0;
                    let need_p2_gt1 = w1_lt > 0.0 && w2_eq > 0.0;
                    let need_1_gt_p2 = w1_gt > 0.0 && w2_eq > 0.0;
                    let need_2_gt_p1 = w1_eq > 0.0 && w2_gt > 0.0;
                    let need_all3 = w1_eq > 0.0 && w2_eq > 0.0;

                    if !top_same {
                        let w_top_12 = m_1gt2_lt.as_ref().unwrap().query_disj_strict_tier(a, b);
                        let w_top_21 = m_2gt1_lt.as_ref().unwrap().query_disj_strict_tier(a, b);
                        let w_top_eq = m_1eq2_lt.as_ref().unwrap().query_disj_strict_tier(a, b);
                        let wt = w_top_12 + w_top_21 + w_top_eq;
                        acc_u += w_top_12 * u_top_12 + w_top_21 * u_top_21 + w_top_eq * u_top_eq;
                        acc_eq += wt;
                        acc_m += wt;
                    }

                    if (top_same && need_top)
                        || need_bot
                        || need_mid_12
                        || need_mid_21
                        || need_p1_gt2
                        || need_p2_gt1
                        || need_1_gt_p2
                        || need_2_gt_p1
                        || need_all3
                    {
                        let mut ov_top = 0.0f64;
                        let mut ov_bot = 0.0f64;
                        let mut ov_mid_12 = 0.0f64;
                        let mut ov_mid_21 = 0.0f64;
                        let mut ov_p1_gt2 = 0.0f64;
                        let mut ov_p2_gt1 = 0.0f64;
                        let mut ov_1_gt_p2 = 0.0f64;
                        let mut ov_2_gt_p1 = 0.0f64;
                        let mut ov_all3 = 0.0f64;

                        for &x in live_cards {
                            if x == a || x == b {
                                continue;
                            }
                            let c1_lt = scratch.x1_lt.card[x] - scratch.x1_lt.mat[a][x] - scratch.x1_lt.mat[b][x];
                            let c1_gt = scratch.x1_gt.card[x] - scratch.x1_gt.mat[a][x] - scratch.x1_gt.mat[b][x];
                            let c1_eq = scratch.e1_sum.card[x] - scratch.e1_sum.mat[a][x] - scratch.e1_sum.mat[b][x];
                            let c2_lt = scratch.x2_lt.card[x] - scratch.x2_lt.mat[a][x] - scratch.x2_lt.mat[b][x];
                            let c2_gt = scratch.x2_gt.card[x] - scratch.x2_gt.mat[a][x] - scratch.x2_gt.mat[b][x];
                            let c2_eq = scratch.e2_sum.card[x] - scratch.e2_sum.mat[a][x] - scratch.e2_sum.mat[b][x];

                            if top_same {
                                ov_top += c1_lt * c2_lt;
                            }
                            ov_bot += c1_gt * c2_gt;
                            ov_mid_12 += c1_gt * c2_lt;
                            ov_mid_21 += c1_lt * c2_gt;
                            ov_p1_gt2 += c1_eq * c2_lt;
                            ov_p2_gt1 += c1_lt * c2_eq;
                            ov_1_gt_p2 += c1_gt * c2_eq;
                            ov_2_gt_p1 += c1_eq * c2_gt;
                            ov_all3 += c1_eq * c2_eq;
                        }

                        if top_same && need_top {
                            let w = (w1_lt * w2_lt - ov_top + scratch.d_lt.disj_mass(a, b)).max(0.0);
                            acc_u += w * u_top_12;
                            acc_eq += w;
                            acc_m += w;
                        }
                        if need_bot {
                            let w = (w1_gt * w2_gt - ov_bot + scratch.d_gt.disj_mass(a, b)).max(0.0);
                            acc_u += w * u_bot_12;
                            acc_m += w;
                        }
                        if need_mid_12 {
                            let w = (w1_gt * w2_lt - ov_mid_12).max(0.0);
                            acc_u += w * u_mid_12;
                            acc_m += w;
                        }
                        if need_mid_21 {
                            let w = (w1_lt * w2_gt - ov_mid_21).max(0.0);
                            acc_u += w * u_mid_21;
                            acc_m += w;
                        }
                        if need_p1_gt2 {
                            let w = (w1_eq * w2_lt - ov_p1_gt2).max(0.0);
                            acc_u += w * u_tie_p1_gt2;
                            acc_eq += 0.5 * w;
                            acc_m += w;
                        }
                        if need_p2_gt1 {
                            let w = (w1_lt * w2_eq - ov_p2_gt1).max(0.0);
                            acc_u += w * u_tie_p2_gt1;
                            acc_eq += 0.5 * w;
                            acc_m += w;
                        }
                        if need_1_gt_p2 {
                            let w = (w1_gt * w2_eq - ov_1_gt_p2).max(0.0);
                            acc_u += w * u_tie_1_gt_p2;
                            acc_m += w;
                        }
                        if need_2_gt_p1 {
                            let w = (w1_eq * w2_gt - ov_2_gt_p1).max(0.0);
                            acc_u += w * u_tie_2_gt_p1;
                            acc_m += w;
                        }
                        if need_all3 {
                            let w = (w1_eq * w2_eq - ov_all3 + scratch.d_sum.disj_mass(a, b)).max(0.0);
                            acc_u += w * u_tie_all;
                            acc_eq += (1.0 / 3.0) * w;
                            acc_m += w;
                        }
                    }
                    out_u[p][ci] = acc_u;
                    out_eq[p][ci] = acc_eq;
                    out_mass[p][ci] = acc_m;
                }
            }

            if !scratch.e1_list.is_empty() || !scratch.e2_list.is_empty() {
                if !top_same {
                    m_1gt2_lt
                        .as_mut()
                        .unwrap()
                        .add_pair_set(&scratch.e1_list, &scratch.x2_lt, live_cards);
                    m_2gt1_lt
                        .as_mut()
                        .unwrap()
                        .add_pair_set(&scratch.e2_list, &scratch.x1_lt, live_cards);
                    m_1eq2_lt
                        .as_mut()
                        .unwrap()
                        .add_pair_set(&scratch.e1_list, &scratch.e2_sum, live_cards);
                }
                for &(a, b, w1) in &scratch.e1_list {
                    scratch.x1_lt.add_combo(a, b, w1);
                }
                for &(a, b, w2) in &scratch.e2_list {
                    scratch.x2_lt.add_combo(a, b, w2);
                }
                for &(a, b, prod) in &scratch.d_list {
                    scratch.d_lt.add_combo(a, b, prod);
                }
            }
        }

        // Clear pass-1 scratch buffers sparsely (`O(|active|)`)!
        scratch.x1_lt.clear_entries(&pt.sorted_entries);
        scratch.x1_gt.clear_entries(&pt.sorted_entries);
        scratch.x2_lt.clear_entries(&pt.sorted_entries);
        scratch.x2_gt.clear_entries(&pt.sorted_entries);
        scratch.d_lt.clear_entries(&pt.sorted_entries);
        scratch.d_gt.clear_entries(&pt.sorted_entries);
        scratch.e1_sum.clear_from(&scratch.e1_list);
        scratch.e2_sum.clear_from(&scratch.e2_list);
        scratch.d_sum.clear_from(&scratch.d_list);
        scratch.e1_list.clear();
        scratch.e2_list.clear();
        scratch.d_list.clear();

        if !bot_same {
            // Single shifted linear `PairMeasure52` (`w_bot_total * u_bot_12` already added in Pass 1!):
            // adds ONLY `(u_bot_21 - u_bot_12) * M_{2>1}^{>t} + (u_bot_eq - u_bot_12) * M_{1=2}^{>t}`!
            // Cuts Pass 2 memory + `add_pair_set` work by ~3x with 100% exact `< 1e-14` algebra!
            let d21 = u_bot_21 - u_bot_12;
            let deq = u_bot_eq - u_bot_12;
            let mut m_bot_delta = PairMeasure52::zero();
            for &(ts, te) in pt.tiers.iter().rev() {
                for &(ci, a, b) in &pt.sorted_entries[ts..te] {
                    if !p_mask[ci] {
                        continue;
                    }
                    out_u[p][ci] += m_bot_delta.query_disj_strict_tier_signed(a, b);
                }
                scratch.e1_sum.clear_from(&scratch.e1_list);
                scratch.e2_sum.clear_from(&scratch.e2_list);
                scratch.e1_list.clear();
                scratch.e2_list.clear();
                for &(ci, a, b) in &pt.sorted_entries[ts..te] {
                    let w1 = r1[ci];
                    let w2 = r2[ci];
                    if w1 > 0.0 {
                        scratch.e1_sum.add_combo(a, b, w1);
                        scratch.e1_list.push((a, b, w1));
                    }
                    if w2 > 0.0 {
                        scratch.e2_sum.add_combo(a, b, w2);
                        scratch.e2_list.push((a, b, w2));
                    }
                }
                if !scratch.e1_list.is_empty() || !scratch.e2_list.is_empty() {
                    if d21 != 0.0 {
                        m_bot_delta.add_pair_set_weighted(
                            &scratch.e1_list,
                            &scratch.x2_suf,
                            live_cards,
                            d21,
                        );
                    }
                    if deq != 0.0 {
                        m_bot_delta.add_pair_set_weighted(
                            &scratch.e1_list,
                            &scratch.e2_sum,
                            live_cards,
                            deq,
                        );
                    }
                    for &(a, b, w1) in &scratch.e1_list {
                        scratch.x1_suf.add_combo(a, b, w1);
                    }
                    for &(a, b, w2) in &scratch.e2_list {
                        scratch.x2_suf.add_combo(a, b, w2);
                    }
                }
            }
            scratch.x1_suf.clear_entries(&pt.sorted_entries);
            scratch.x2_suf.clear_entries(&pt.sorted_entries);
            scratch.e1_sum.clear_from(&scratch.e1_list);
            scratch.e2_sum.clear_from(&scratch.e2_list);
            scratch.e1_list.clear();
            scratch.e2_list.clear();
        }
    }
}

/// Exact $O(K \log K + 47 \cdot K)$ 2-live HU River Showdown with a **frozen folded 3rd player `f`**
/// (Carbon P0-2).
pub fn eval_hu_river_with_folded_3rd_exact(
    prepared: &PreparedTerminalBoard,
    live_cards: &[usize],
    reach: &[&[f64]; 3],
    a_seat: usize,
    b_seat: usize,
    f_seat: usize,
    u_a_wins: [f64; 3],
    u_b_wins: [f64; 3],
    u_tie: [f64; 3],
    out_cfv: &mut [Vec<f64>; 3],
) {
    eval_hu_river_with_folded_3rd_exact_ex(
        prepared,
        live_cards,
        reach,
        a_seat,
        b_seat,
        f_seat,
        u_a_wins,
        u_b_wins,
        u_tie,
        None,
        None,
        None,
        out_cfv,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn eval_hu_river_with_folded_3rd_exact_ex(
    prepared: &PreparedTerminalBoard,
    live_cards: &[usize],
    reach: &[&[f64]; 3],
    a_seat: usize,
    b_seat: usize,
    f_seat: usize,
    u_a_wins: [f64; 3],
    u_b_wins: [f64; 3],
    u_tie: [f64; 3],
    target_seat: Option<usize>,
    active_mask: Option<&[Vec<bool>; 3]>,
    pre_tiers: Option<&PrecomputedRiverTiers>,
    out_cfv: &mut [Vec<f64>; 3],
) {
    let n = prepared.combos().len();
    let seat_range = match target_seat {
        Some(s) => s..(s + 1),
        None => 0..3,
    };
    for p in seat_range {
        out_cfv[p].resize(n, 0.0);
        out_cfv[p].fill(0.0);
    }
    let owned_tiers;
    let pt: &PrecomputedRiverTiers = if let Some(t) = pre_tiers {
        t
    } else {
        owned_tiers = PrecomputedRiverTiers::build(prepared, None);
        &owned_tiers
    };
    if pt.tiers.is_empty() {
        return;
    }

    let ra = reach[a_seat];
    let rb = reach[b_seat];
    let rf = reach[f_seat];

    let want_a = target_seat.is_none() || target_seat == Some(a_seat);
    let want_b = target_seat.is_none() || target_seat == Some(b_seat);
    let want_f = target_seat.is_none() || target_seat == Some(f_seat);

    let mut sum_a_all = BoardComboSummary::zero();
    let mut sum_b_all = BoardComboSummary::zero();
    let mut sum_f = BoardComboSummary::zero();
    for &(i, c0, c1) in &pt.sorted_entries {
        if (want_b || want_f) && ra[i] > 0.0 {
            sum_a_all.add_combo(c0, c1, ra[i]);
        }
        if (want_a || want_f) && rb[i] > 0.0 {
            sum_b_all.add_combo(c0, c1, rb[i]);
        }
        if (want_a || want_b) && rf[i] > 0.0 {
            sum_f.add_combo(c0, c1, rf[i]);
        }
    }

    let need_a = want_a && sum_b_all.tot > 0.0 && sum_f.tot > 0.0;
    let need_b = want_b && sum_a_all.tot > 0.0 && sum_f.tot > 0.0;
    let need_f = want_f && sum_a_all.tot > 0.0 && sum_b_all.tot > 0.0;
    if !need_a && !need_b && !need_f {
        return;
    }

    // Fast path for folded seat `f_seat` when `u_a_wins[f] == u_b_wins[f] == u_tie[f]` (100% of ChipEV!):
    // Folded seat's utility does NOT depend on who wins between A and B -> ZERO PairMeasure52 needed!
    let f_scale = u_a_wins[f_seat]
        .abs()
        .max(u_b_wins[f_seat].abs())
        .max(u_tie[f_seat].abs());
    let f_const_outcome = (u_a_wins[f_seat] - u_b_wins[f_seat]).abs() <= 1e-13 * f_scale
        && (u_a_wins[f_seat] - u_tie[f_seat]).abs() <= 1e-13 * f_scale;

    if need_f && f_const_outcome && !need_a && !need_b {
        let uf = u_a_wins[f_seat];
        if uf == 0.0 {
            return;
        }
        let mut d_ab = BoardComboSummary::zero();
        for &(i, c0, c1) in &pt.sorted_entries {
            if ra[i] > 0.0 && rb[i] > 0.0 {
                d_ab.add_combo(c0, c1, ra[i] * rb[i]);
            }
        }
        let mf_opt = active_mask.map(|m| m[f_seat].as_slice());
        for &(i, c0, c1) in &pt.sorted_entries {
            if let Some(mk) = mf_opt {
                if !mk[i] {
                    continue;
                }
            }
            let wa = sum_a_all.disj_mass(c0, c1);
            if wa <= 0.0 {
                continue;
            }
            let wb = sum_b_all.disj_mass(c0, c1);
            if wb <= 0.0 {
                continue;
            }
            let mut ov = 0.0f64;
            for &x in live_cards {
                if x == c0 || x == c1 {
                    continue;
                }
                let ca = sum_a_all.card[x] - sum_a_all.mat[c0][x] - sum_a_all.mat[c1][x];
                let cb = sum_b_all.card[x] - sum_b_all.mat[c0][x] - sum_b_all.mat[c1][x];
                ov += ca * cb;
            }
            let w_tot = (wa * wb - ov + d_ab.disj_mass(c0, c1)).max(0.0);
            out_cfv[f_seat][i] = w_tot * uf;
        }
        return;
    }

    let mut xa_lt = BoardComboSummary::zero();
    let mut xb_lt = BoardComboSummary::zero();
    let mut xa_gt = sum_a_all;
    let mut xb_gt = sum_b_all;

    let mut m_agt_b = if need_f { Some(PairMeasure52::zero()) } else { None };
    let mut m_bgt_a = if need_f { Some(PairMeasure52::zero()) } else { None };
    let mut m_aeq_b = if need_f { Some(PairMeasure52::zero()) } else { None };
    let mut same_agt_b = if need_f { vec![0.0f64; n] } else { Vec::new() };
    let mut same_bgt_a = if need_f { vec![0.0f64; n] } else { Vec::new() };
    let mut same_aeq_b = if need_f { vec![0.0f64; n] } else { Vec::new() };

    let mut ea_sum = BoardComboSummary::zero();
    let mut eb_sum = BoardComboSummary::zero();
    let mut d_af_lt = BoardComboSummary::zero();
    let mut d_bf_lt = BoardComboSummary::zero();
    let mut d_af_gt = BoardComboSummary::zero();
    let mut d_bf_gt = BoardComboSummary::zero();
    let mut d_af_eq = BoardComboSummary::zero();
    let mut d_bf_eq = BoardComboSummary::zero();
    if need_a || need_b {
        for &(i, c0, c1) in &pt.sorted_entries {
            if rf[i] > 0.0 {
                if need_b && ra[i] > 0.0 {
                    d_af_gt.add_combo(c0, c1, ra[i] * rf[i]);
                }
                if need_a && rb[i] > 0.0 {
                    d_bf_gt.add_combo(c0, c1, rb[i] * rf[i]);
                }
            }
        }
    }

    let mut ea_list: Vec<(usize, usize, f64)> = Vec::with_capacity(64);
    let mut eb_list: Vec<(usize, usize, f64)> = Vec::with_capacity(64);
    let mut d_af_list: Vec<(usize, usize, f64)> = Vec::with_capacity(64);
    let mut d_bf_list: Vec<(usize, usize, f64)> = Vec::with_capacity(64);
    let ma_opt = active_mask.map(|m| m[a_seat].as_slice());
    let mb_opt = active_mask.map(|m| m[b_seat].as_slice());
    let mf_opt = active_mask.map(|m| m[f_seat].as_slice());

    for &(ts, te) in &pt.tiers {
        ea_sum.clear_from(&ea_list);
        eb_sum.clear_from(&eb_list);
        if need_b {
            d_af_eq.clear_from(&d_af_list);
            d_af_list.clear();
        }
        if need_a {
            d_bf_eq.clear_from(&d_bf_list);
            d_bf_list.clear();
        }
        ea_list.clear();
        eb_list.clear();
        for &(ci, c0, c1) in &pt.sorted_entries[ts..te] {
            let wa = ra[ci];
            let wb = rb[ci];
            let wf = rf[ci];
            if (need_b || need_f) && wa > 0.0 {
                ea_sum.add_combo(c0, c1, wa);
                xa_gt.remove_combo(c0, c1, wa);
                ea_list.push((c0, c1, wa));
                if need_b && wf > 0.0 {
                    let prod = wa * wf;
                    d_af_eq.add_combo(c0, c1, prod);
                    d_af_list.push((c0, c1, prod));
                    d_af_gt.remove_combo(c0, c1, prod);
                }
            }
            if (need_a || need_f) && wb > 0.0 {
                eb_sum.add_combo(c0, c1, wb);
                xb_gt.remove_combo(c0, c1, wb);
                eb_list.push((c0, c1, wb));
                if need_a && wf > 0.0 {
                    let prod = wb * wf;
                    d_bf_eq.add_combo(c0, c1, prod);
                    d_bf_list.push((c0, c1, prod));
                    d_bf_gt.remove_combo(c0, c1, prod);
                }
            }
        }

        if need_f {
            for &(ci, c0, c1) in &pt.sorted_entries[ts..te] {
                if let Some(mk) = mf_opt {
                    if !mk[ci] {
                        continue;
                    }
                }
                let wa = ra[ci];
                let wb = rb[ci];
                if wa > 0.0 {
                    same_agt_b[ci] += wa * xb_lt.disj_mass(c0, c1);
                    same_bgt_a[ci] += wa * xb_gt.disj_mass(c0, c1);
                    same_aeq_b[ci] += wa * eb_sum.disj_mass(c0, c1);
                }
                if wb > 0.0 {
                    same_agt_b[ci] += wb * xa_gt.disj_mass(c0, c1);
                    same_bgt_a[ci] += wb * xa_lt.disj_mass(c0, c1);
                    same_aeq_b[ci] += wb * ea_sum.disj_mass(c0, c1);
                }
            }
        }

        if need_a || need_b {
            for &(ci, c0, c1) in &pt.sorted_entries[ts..te] {
                let do_a = need_a && ma_opt.map_or(true, |mk| mk[ci]);
                let do_b = need_b && mb_opt.map_or(true, |mk| mk[ci]);
                if !do_a && !do_b {
                    continue;
                }
                let wf_d = sum_f.disj_mass(c0, c1);
                if wf_d <= 0.0 {
                    continue;
                }
                let wb_lt = if do_a { xb_lt.disj_mass(c0, c1) } else { 0.0 };
                let wb_gt = if do_a { xb_gt.disj_mass(c0, c1) } else { 0.0 };
                let wb_eq = if do_a { eb_sum.disj_mass(c0, c1) } else { 0.0 };
                let wa_lt = if do_b { xa_lt.disj_mass(c0, c1) } else { 0.0 };
                let wa_gt = if do_b { xa_gt.disj_mass(c0, c1) } else { 0.0 };
                let wa_eq = if do_b { ea_sum.disj_mass(c0, c1) } else { 0.0 };

                let mut ov_b_lt = 0.0f64;
                let mut ov_b_gt = 0.0f64;
                let mut ov_b_eq = 0.0f64;
                let mut ov_a_lt = 0.0f64;
                let mut ov_a_gt = 0.0f64;
                let mut ov_a_eq = 0.0f64;

                for &x in live_cards {
                    if x == c0 || x == c1 {
                        continue;
                    }
                    let cf = sum_f.card[x] - sum_f.mat[c0][x] - sum_f.mat[c1][x];
                    if cf == 0.0 {
                        continue;
                    }
                    if do_a {
                        ov_b_lt += (xb_lt.card[x] - xb_lt.mat[c0][x] - xb_lt.mat[c1][x]) * cf;
                        ov_b_gt += (xb_gt.card[x] - xb_gt.mat[c0][x] - xb_gt.mat[c1][x]) * cf;
                        ov_b_eq += (eb_sum.card[x] - eb_sum.mat[c0][x] - eb_sum.mat[c1][x]) * cf;
                    }
                    if do_b {
                        ov_a_lt += (xa_lt.card[x] - xa_lt.mat[c0][x] - xa_lt.mat[c1][x]) * cf;
                        ov_a_gt += (xa_gt.card[x] - xa_gt.mat[c0][x] - xa_gt.mat[c1][x]) * cf;
                        ov_a_eq += (ea_sum.card[x] - ea_sum.mat[c0][x] - ea_sum.mat[c1][x]) * cf;
                    }
                }

                if do_a {
                    let w_win = (wb_lt * wf_d - ov_b_lt + d_bf_lt.disj_mass(c0, c1)).max(0.0);
                    let w_los = (wb_gt * wf_d - ov_b_gt + d_bf_gt.disj_mass(c0, c1)).max(0.0);
                    let w_tie = (wb_eq * wf_d - ov_b_eq + d_bf_eq.disj_mass(c0, c1)).max(0.0);
                    out_cfv[a_seat][ci] =
                        w_win * u_a_wins[a_seat] + w_los * u_b_wins[a_seat] + w_tie * u_tie[a_seat];
                }
                if do_b {
                    let w_win = (wa_lt * wf_d - ov_a_lt + d_af_lt.disj_mass(c0, c1)).max(0.0);
                    let w_los = (wa_gt * wf_d - ov_a_gt + d_af_gt.disj_mass(c0, c1)).max(0.0);
                    let w_tie = (wa_eq * wf_d - ov_a_eq + d_af_eq.disj_mass(c0, c1)).max(0.0);
                    out_cfv[b_seat][ci] =
                        w_win * u_b_wins[b_seat] + w_los * u_a_wins[b_seat] + w_tie * u_tie[b_seat];
                }
            }
        }

        if need_f && (!ea_list.is_empty() || !eb_list.is_empty()) {
            m_agt_b.as_mut().unwrap().add_pair_set(&ea_list, &xb_lt, live_cards);
            m_bgt_a.as_mut().unwrap().add_pair_set(&eb_list, &xa_lt, live_cards);
            m_aeq_b.as_mut().unwrap().add_pair_set(&ea_list, &eb_sum, live_cards);
        }

        for &(c0, c1, wa) in &ea_list {
            xa_lt.add_combo(c0, c1, wa);
        }
        for &(c0, c1, wb) in &eb_list {
            xb_lt.add_combo(c0, c1, wb);
        }
        if need_a || need_b {
            for &(ci, c0, c1) in &pt.sorted_entries[ts..te] {
                let wf = rf[ci];
                if wf > 0.0 {
                    if need_b && ra[ci] > 0.0 {
                        d_af_lt.add_combo(c0, c1, ra[ci] * wf);
                    }
                    if need_a && rb[ci] > 0.0 {
                        d_bf_lt.add_combo(c0, c1, rb[ci] * wf);
                    }
                }
            }
        }
    }

    if need_f {
        let m_ab = m_agt_b.as_ref().unwrap();
        let m_ba = m_bgt_a.as_ref().unwrap();
        let m_eq = m_aeq_b.as_ref().unwrap();
        for &(i, c0, c1) in &pt.sorted_entries {
            if let Some(mk) = mf_opt {
                if !mk[i] {
                    continue;
                }
            }
            let w_ab =
                (m_ab.tot - m_ab.card[c0] - m_ab.card[c1] + m_ab.mat[c0][c1] + same_agt_b[i])
                    .max(0.0);
            let w_ba =
                (m_ba.tot - m_ba.card[c0] - m_ba.card[c1] + m_ba.mat[c0][c1] + same_bgt_a[i])
                    .max(0.0);
            let w_eq =
                (m_eq.tot - m_eq.card[c0] - m_eq.card[c1] + m_eq.mat[c0][c1] + same_aeq_b[i])
                    .max(0.0);
            out_cfv[f_seat][i] =
                w_ab * u_a_wins[f_seat] + w_ba * u_b_wins[f_seat] + w_eq * u_tie[f_seat];
        }
    }
}

// ============================================================================================
// 3-Player Postflop Betting Tree & Sparse Active-Combo DCFR+ Solver
// ============================================================================================

/// Postflop action abstraction for 3-player solving.
#[derive(Debug, Clone)]
pub struct MultiwayTreeConfig {
    pub bet_fracs_flop: Vec<f64>,
    pub raise_fracs_flop: Vec<f64>,
    pub max_raises_flop: u8,
    pub bet_fracs_turn: Vec<f64>,
    pub raise_fracs_turn: Vec<f64>,
    pub max_raises_turn: u8,
    pub bet_fracs_river: Vec<f64>,
    pub raise_fracs_river: Vec<f64>,
    pub max_raises_river: u8,
    /// Add All-In shove option whenever `actor_eff_spr <= allin_spr_threshold`.
    pub allin_spr_threshold: f64,
    /// Minimum remaining stack threshold below which a bet/raise snaps to All-In (as fraction of remaining stack).
    pub allin_snap_frac: f64,
    /// If true, expand Flop -> Turn -> River (or Turn -> River); if false, treat end of current street as external leaf!
    pub expand_next_street: bool,
    /// Number of stratified `(Turn, River)` boards for Flop `RunoutAllIn` leaves (`0` = all 1,176 exact boards;
    /// e.g. `48` for fast external-leaf Flop solving with exact per-combo denominator normalization!).
    pub flop_allin_runouts: usize,
}

impl Default for MultiwayTreeConfig {
    fn default() -> Self {
        Self {
            bet_fracs_flop: vec![0.33, 0.75],
            raise_fracs_flop: vec![0.75],
            max_raises_flop: 2,
            bet_fracs_turn: vec![0.66],
            raise_fracs_turn: vec![],
            max_raises_turn: 1,
            bet_fracs_river: vec![0.66],
            raise_fracs_river: vec![],
            max_raises_river: 1,
            allin_spr_threshold: 3.5,
            allin_snap_frac: 0.70,
            expand_next_street: true,
            flop_allin_runouts: 0,
        }
    }
}

impl MultiwayTreeConfig {
    /// Fast Turn + All-48-River data-generation config (Carbon P1-2: 1 bet size + clean snap-to-AI, max_raises=1).
    pub fn turn_river_fast() -> Self {
        Self {
            bet_fracs_turn: vec![0.66],
            raise_fracs_turn: vec![],
            max_raises_turn: 1,
            bet_fracs_river: vec![0.66],
            raise_fracs_river: vec![],
            max_raises_river: 1,
            allin_spr_threshold: 1.45,
            allin_snap_frac: 0.45,
            expand_next_street: true,
            flop_allin_runouts: 0,
            ..Self::default()
        }
    }

    /// 1-street Flop config calling external HU (`V16.1`) and 3-way (`V3W_FlopEnd`) leaf evaluators!
    pub fn flop_with_external_leaves() -> Self {
        Self {
            bet_fracs_flop: vec![0.33, 0.75],
            raise_fracs_flop: vec![0.75],
            max_raises_flop: 1,
            allin_spr_threshold: 1.5,
            allin_snap_frac: 0.50,
            expand_next_street: false,
            flop_allin_runouts: 48,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiwayAction {
    Fold,
    Check,
    Call,
    Bet(u32),
    Raise(u32),
    AllIn(u32),
}

/// Terminal / external leaf metadata for 3-player postflop trees.
#[derive(Debug, Clone)]
pub enum MwLeafKind {
    /// Sole remaining non-folded seat wins uncontested (`u_norm[3]` already normalized in `u_tilde_p`).
    FoldOut {
        winner: usize,
        extra_commits: [u32; 3],
        u_norm: [f64; 3],
    },
    /// River showdown (either 3-live all 13 outcomes, OR 2-live with frozen folded 3rd player!).
    RiverShowdown {
        live_mask: u8,
        extra_commits: [u32; 3],
        /// Full 13-outcome normalized utility table (used when `live_mask == 0b111`).
        u_outcomes_3: [[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
        /// 2-live `(a, b, f)` outcomes (used when `live_mask.count_ones() == 2`).
        hu_seats: (usize, usize, usize),
        u_a_wins: [f64; 3],
        u_b_wins: [f64; 3],
        u_tie: [f64; 3],
    },
    /// All-in runout on Flop or Turn (no more betting legally possible; exact runout across remaining cards).
    RunoutAllIn {
        live_mask: u8,
        extra_commits: [u32; 3],
        u_outcomes_3: [[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
        hu_seats: (usize, usize, usize),
        u_a_wins: [f64; 3],
        u_b_wins: [f64; 3],
        u_tie: [f64; 3],
    },
    /// External Flop-End HU leaf (`live_mask.count_ones() == 2 && allin_mask == 0`):
    /// evaluated via certified `V16.1` (`flop_end_v161_gen1_opt.pdrvn`) + Astra P0-5 fallback!
    ExternalHuFlopEnd {
        oop: usize,
        ip: usize,
        folded: usize,
        leaf_pot: u32,
        extra_commits: [u32; 3],
        rem_stacks: [u32; 3],
    },
    /// External Flop-End 3-Way leaf (`live_mask == 0b111 && can_act >= 2`):
    /// evaluated via certified `V3W_FlopEnd` (or direct exact Turn+48-River oracle!).
    External3WayFlopEnd {
        allin_mask: u8,
        leaf_pot: u32,
        extra_commits: [u32; 3],
        rem_stacks: [u32; 3],
    },
}

#[derive(Debug, Clone)]
pub enum MwNodeKind {
    Decision {
        seat: usize,
        actions: Vec<MultiwayAction>,
        children: Vec<usize>,
    },
    /// Next-street chance node (e.g., Turn -> 48 Rivers or Flop -> stratified Turns).
    /// `child_tree_root` points to a sub-tree index inside `MultiwayGameTree::chance_branches`.
    Chance {
        branch_id: usize,
    },
    Leaf(MwLeafKind),
}

#[derive(Debug, Clone)]
pub struct MwNode {
    pub kind: MwNodeKind,
}

/// A street-level betting tree (all nodes share the same board street).
#[derive(Debug, Clone)]
pub struct MwStreetTree {
    pub nodes: Vec<MwNode>,
}

/// External leaf evaluator trait for 3-player Flop solving (enables reusing `V16.1` on HU leaves
/// and plugging `V3W_FlopEnd` on 3-way leaves cleanly without `pokedr-core` depending on `pokedr-agent`!).
pub trait MultiwayFlopLeafEvaluator: Send + Sync {
    /// Evaluate an `ExternalHuFlopEnd` leaf: receives full-board reaches `[&[f64]; 3]` over
    /// `board_combos` (`live_cards` = 49 unseen cards), writes **raw unnormalized** 3-player CFVs
    /// `out_cfv[3]` in per-seat normalized `u_tilde_p` units (Convention B!).
    fn eval_hu_flop_end(
        &self,
        board: &Board,
        board_combos: &[(u8, u8)],
        live_cards: &[usize],
        oop: usize,
        ip: usize,
        folded: usize,
        leaf_pot: u32,
        extra_commits: [u32; 3],
        rem_stacks: [u32; 3],
        reach: &[&[f64]; 3],
        out_cfv: &mut [Vec<f64>; 3],
    );

    /// Evaluate an `External3WayFlopEnd` leaf: writes **raw unnormalized** 3-player CFVs
    /// `out_cfv[3]` in per-seat normalized `u_tilde_p` units (Convention B!).
    fn eval_3way_flop_end(
        &self,
        board: &Board,
        board_combos: &[(u8, u8)],
        live_cards: &[usize],
        allin_mask: u8,
        leaf_pot: u32,
        extra_commits: [u32; 3],
        rem_stacks: [u32; 3],
        reach: &[&[f64]; 3],
        out_cfv: &mut [Vec<f64>; 3],
    );
}

/// Concrete utility oracle passed to the 3-player postflop solver (supports ChipEV, MH-ICM,
/// FGS, Satellites, PKO, Rake, and synthetic Gate `M3` independent affine tests!).
pub struct MultiwayPayoffModel<'a> {
    pub surface: &'a MultiwayUtilitySurface3,
    /// Raw smooth terminal utility function `[s0, s1, s2] -> [U0, U1, U2]` in original scale.
    pub smooth_u: Box<dyn Fn([f64; 3]) -> [f64; 3] + Send + Sync + 'a>,
    pub bounties: MultiwayBountyJumps3,
}

impl<'a> MultiwayPayoffModel<'a> {
    pub fn chipev(surface: &'a MultiwayUtilitySurface3) -> Self {
        Self {
            surface,
            smooth_u: Box::new(|s| s),
            bounties: MultiwayBountyJumps3::default(),
        }
    }

    pub fn normalized_outcome(
        &self,
        extra_commits: [u32; 3],
        rank_groups: &[&[usize]],
    ) -> [f64; 3] {
        let fs = settle_side_pots_3way_exact(
            self.surface.pot,
            self.surface.stacks,
            extra_commits,
            rank_groups,
        );
        let base = (self.smooth_u)(fs);
        let bns = self
            .bounties
            .ko_bonus_for_outcome(self.surface.stacks, fs, rank_groups);
        self.surface
            .normalize_raw([base[0] + bns[0], base[1] + bns[1], base[2] + bns[2]])
    }

    pub fn normalized_13_outcomes(
        &self,
        extra_commits: [u32; 3],
    ) -> [[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES] {
        let mut out = [[0.0f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES];
        for o in 0..NUM_3WAY_SHOWDOWN_OUTCOMES {
            out[o] = self.normalized_outcome(extra_commits, showdown_rank_groups_3way(o));
        }
        out
    }

    pub fn normalized_hu_outcomes(
        &self,
        extra_commits: [u32; 3],
        a: usize,
        b: usize,
    ) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let ua = self.normalized_outcome(extra_commits, &[&[a], &[b]]);
        let ub = self.normalized_outcome(extra_commits, &[&[b], &[a]]);
        let ut = self.normalized_outcome(extra_commits, &[&[a, b]]);
        (ua, ub, ut)
    }
}

#[derive(Clone)]
struct StreetBuildState {
    street_len: usize, // 3=Flop, 4=Turn, 5=River
    next_seat: usize,
    extra_commits: [u32; 3],
    street_bets: [u32; 3],
    highest_bet: u32,
    last_full_raise_bet: u32,
    last_full_raise_inc: u32,
    cannot_reopen_mask: u8,
    folded_mask: u8,
    allin_mask: u8,
    acted_mask: u8,
    num_raises: u8,
}

/// Complete multi-street 3-player game tree representation (River-only, Turn+48-River, or Flop+Leaves).
pub struct MultiwayGameTree {
    pub root_board: Board,
    pub root_street_tree: MwStreetTree,
    /// For each `Chance { branch_id }` node at the root street (e.g. Turn -> 48 Rivers),
    /// stores the street template for the next street (shared across all 48 cards!).
    pub chance_templates: Vec<MwStreetTree>,
    /// Next-street cards & exact Horvitz-Thompson weights `(card, ht_weight)` for each chance transition.
    /// Convention B: on full Turn->River (48 cards), every card has `ht_weight = 1.0 / 42.0`;
    /// on full Flop->Turn (49 cards), every card has `ht_weight = 1.0 / 43.0`!
    pub chance_cards: Vec<(Card, f64)>,
    /// Precomputed 5-card `PreparedTerminalBoard` for every card in `chance_cards` (when Turn->River)
    /// or for `root_board` itself (when River-only).
    pub river_boards: Vec<Arc<PreparedTerminalBoard>>,
    pub river_live_cards: Vec<Vec<usize>>,
    /// Root board legal combos `(c0, c1)` and unseen cards `live_cards` (`U = 49/48/47`).
    pub root_combos: Vec<(u8, u8)>,
    pub root_live_cards: Vec<usize>,
    /// Exact index mapping from root-board combo index `i` to child-board combo index (`u16::MAX` if blocked by runout card).
    pub root_to_child_combo: Vec<Vec<u16>>,
    /// Precomputed exact 48-River (Turn) or 49x48 (Flop) all-in runout mapping if any `RunoutAllIn` leaf exists.
    pub allin_river_boards: Vec<(Arc<PreparedTerminalBoard>, Vec<usize>, Vec<u16>, f64)>,
    /// True when `allin_river_boards` is a stratified subset (`< 1176`) requiring per-combo denominator normalization.
    pub allin_is_sampled: bool,
    /// True when `root_street_tree` contains external neural Flop-End leaves (`ExternalHuFlopEnd` / `External3WayFlopEnd`).
    pub has_external_leaves: bool,
}

pub fn board_combos_and_live(board: &Board) -> (Vec<(u8, u8)>, Vec<usize>) {
    let mut bmask = 0u64;
    for c in board.cards() {
        bmask |= 1u64 << c.index();
    }
    let mut live_cards = Vec::with_capacity(52 - board.cards().len());
    for ci in 0..52usize {
        if (bmask & (1u64 << ci)) == 0 {
            live_cards.push(ci);
        }
    }
    let mut combos = Vec::with_capacity(live_cards.len() * (live_cards.len() - 1) / 2);
    for ii in 0..live_cards.len() {
        for jj in (ii + 1)..live_cards.len() {
            combos.push((live_cards[ii] as u8, live_cards[jj] as u8));
        }
    }
    (combos, live_cards)
}

fn find_next_postflop_actor(st: &StreetBuildState) -> Option<usize> {
    for step in 0..3 {
        let s = (st.next_seat + step) % 3;
        let bit = 1u8 << s;
        if (st.folded_mask & bit) == 0 && (st.allin_mask & bit) == 0 && (st.acted_mask & bit) == 0 {
            return Some(s);
        }
    }
    None
}

fn build_street_node(
    nodes: &mut Vec<MwNode>,
    chance_templates: &mut Vec<MwStreetTree>,
    cfg: &MultiwayTreeConfig,
    payoff: &MultiwayPayoffModel<'_>,
    st: StreetBuildState,
) -> usize {
    let surf = payoff.surface;
    let live_mask = 0b111u8 & !st.folded_mask;
    let live_count = live_mask.count_ones() as usize;

    // Terminal 1: Sole survivor folds out both opponents!
    if live_count <= 1 {
        let winner = live_mask.trailing_zeros().min(2) as usize;
        let u_norm = payoff.normalized_outcome(st.extra_commits, &[&[winner]]);
        let id = nodes.len();
        nodes.push(MwNode {
            kind: MwNodeKind::Leaf(MwLeafKind::FoldOut {
                winner,
                extra_commits: st.extra_commits,
                u_norm,
            }),
        });
        return id;
    }

    let can_act_mask = live_mask & !st.allin_mask;
    let can_act_count = can_act_mask.count_ones() as usize;
    let next_actor = find_next_postflop_actor(&st);
    let closed = next_actor.is_none()
        || (can_act_count <= 1
            && next_actor
                .map(|s| st.street_bets[s] >= st.highest_bet)
                .unwrap_or(true));

    if closed {
        let make_showdown_data = || {
            if live_count == 3 {
                let u13 = payoff.normalized_13_outcomes(st.extra_commits);
                (u13, (0, 1, 2), [0.0; 3], [0.0; 3], [0.0; 3])
            } else {
                let mut seats = [0usize; 2];
                let mut idx = 0usize;
                let mut f_seat = 0usize;
                for p in 0..3 {
                    if (live_mask & (1u8 << p)) != 0 {
                        seats[idx] = p;
                        idx += 1;
                    } else {
                        f_seat = p;
                    }
                }
                let (ua, ub, ut) = payoff.normalized_hu_outcomes(st.extra_commits, seats[0], seats[1]);
                (
                    [[0.0; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
                    (seats[0], seats[1], f_seat),
                    ua,
                    ub,
                    ut,
                )
            }
        };

        // River showdown OR all-in runout (`can_act_count <= 1`):
        if st.street_len == 5 {
            let (u13, hu_seats, u_a_wins, u_b_wins, u_tie) = make_showdown_data();
            let id = nodes.len();
            nodes.push(MwNode {
                kind: MwNodeKind::Leaf(MwLeafKind::RiverShowdown {
                    live_mask,
                    extra_commits: st.extra_commits,
                    u_outcomes_3: u13,
                    hu_seats,
                    u_a_wins,
                    u_b_wins,
                    u_tie,
                }),
            });
            return id;
        }
        if can_act_count <= 1 {
            let (u13, hu_seats, u_a_wins, u_b_wins, u_tie) = make_showdown_data();
            let id = nodes.len();
            nodes.push(MwNode {
                kind: MwNodeKind::Leaf(MwLeafKind::RunoutAllIn {
                    live_mask,
                    extra_commits: st.extra_commits,
                    u_outcomes_3: u13,
                    hu_seats,
                    u_a_wins,
                    u_b_wins,
                    u_tie,
                }),
            });
            return id;
        }

        // Flop-End with external leaf evaluators (`V16.1` for HU, `V3W_FlopEnd` for 3-way)!
        if st.street_len == 3 && !cfg.expand_next_street {
            let leaf_pot = surf
                .pot
                .saturating_add(st.extra_commits[0])
                .saturating_add(st.extra_commits[1])
                .saturating_add(st.extra_commits[2]);
            let rem_stacks = [
                surf.stacks[0].saturating_sub(st.extra_commits[0]),
                surf.stacks[1].saturating_sub(st.extra_commits[1]),
                surf.stacks[2].saturating_sub(st.extra_commits[2]),
            ];
            let id = nodes.len();
            if live_count == 2 && (st.allin_mask & live_mask) == 0 {
                let mut seats = [0usize; 2];
                let mut idx = 0usize;
                let mut f_seat = 0usize;
                for p in 0..3 {
                    if (live_mask & (1u8 << p)) != 0 {
                        seats[idx] = p;
                        idx += 1;
                    } else {
                        f_seat = p;
                    }
                }
                nodes.push(MwNode {
                    kind: MwNodeKind::Leaf(MwLeafKind::ExternalHuFlopEnd {
                        oop: seats[0],
                        ip: seats[1],
                        folded: f_seat,
                        leaf_pot,
                        extra_commits: st.extra_commits,
                        rem_stacks,
                    }),
                });
            } else {
                nodes.push(MwNode {
                    kind: MwNodeKind::Leaf(MwLeafKind::External3WayFlopEnd {
                        allin_mask: st.allin_mask & live_mask,
                        leaf_pot,
                        extra_commits: st.extra_commits,
                        rem_stacks,
                    }),
                });
            }
            return id;
        }

        // Advance to next street via a Chance node (e.g. Turn -> 48 Rivers)!
        let next_st = StreetBuildState {
            street_len: st.street_len + 1,
            next_seat: 0,
            extra_commits: st.extra_commits,
            street_bets: [0; 3],
            highest_bet: 0,
            last_full_raise_bet: 0,
            last_full_raise_inc: 1,
            cannot_reopen_mask: 0,
            folded_mask: st.folded_mask,
            allin_mask: st.allin_mask,
            acted_mask: 0,
            num_raises: 0,
        };
        let mut sub_nodes = Vec::new();
        let mut dummy_sub_chances = Vec::new();
        build_street_node(&mut sub_nodes, &mut dummy_sub_chances, cfg, payoff, next_st);
        let branch_id = chance_templates.len();
        chance_templates.push(MwStreetTree { nodes: sub_nodes });
        let id = nodes.len();
        nodes.push(MwNode {
            kind: MwNodeKind::Chance { branch_id },
        });
        return id;
    }

    // Active Decision Node!
    let seat = next_actor.unwrap();
    let bit = 1u8 << seat;
    let rem = surf.stacks[seat].saturating_sub(st.extra_commits[seat]);
    let to_call = st.highest_bet.saturating_sub(st.street_bets[seat]);
    let current_pot = surf
        .pot
        .saturating_add(st.extra_commits[0])
        .saturating_add(st.extra_commits[1])
        .saturating_add(st.extra_commits[2]);
    let max_to = st.street_bets[seat].saturating_add(rem);
    let max_opp_to = (0..3)
        .filter(|&p| p != seat && (live_mask & (1u8 << p)) != 0)
        .map(|p| st.street_bets[p] + surf.stacks[p].saturating_sub(st.extra_commits[p]))
        .max()
        .unwrap_or(0);
    let eff_rem = max_to.min(max_opp_to).saturating_sub(st.street_bets[seat]);
    let actor_eff_spr = eff_rem as f64 / current_pot.max(1) as f64;
    let can_raise = (st.cannot_reopen_mask & bit) == 0 && can_act_count > 1 && max_opp_to > st.highest_bet;

    let (bet_fracs, raise_fracs, max_raises) = match st.street_len {
        3 => (&cfg.bet_fracs_flop, &cfg.raise_fracs_flop, cfg.max_raises_flop),
        4 => (&cfg.bet_fracs_turn, &cfg.raise_fracs_turn, cfg.max_raises_turn),
        _ => (&cfg.bet_fracs_river, &cfg.raise_fracs_river, cfg.max_raises_river),
    };

    let mut actions = Vec::with_capacity(5);
    if to_call == 0 {
        actions.push(MultiwayAction::Check);
        if rem > 0 && eff_rem > 0 {
            let mut has_allin = false;
            for &frac in bet_fracs {
                let sz = ((current_pot as f64 * frac).round() as u32).max(1);
                if sz >= rem || (sz as f64) >= (rem as f64) * cfg.allin_snap_frac {
                    if !has_allin {
                        actions.push(MultiwayAction::AllIn(max_to));
                        has_allin = true;
                    }
                } else if sz < max_opp_to {
                    if !actions.contains(&MultiwayAction::Bet(sz)) {
                        actions.push(MultiwayAction::Bet(sz));
                    }
                } else if !has_allin {
                    actions.push(MultiwayAction::AllIn(max_to));
                    has_allin = true;
                }
            }
            if !has_allin && actor_eff_spr <= cfg.allin_spr_threshold {
                actions.push(MultiwayAction::AllIn(max_to));
            }
        }
    } else {
        actions.push(MultiwayAction::Fold);
        if rem <= to_call {
            actions.push(MultiwayAction::AllIn(max_to));
        } else {
            actions.push(MultiwayAction::Call);
            if can_raise && st.num_raises < max_raises && max_to > st.highest_bet {
                let min_raise_to = st
                    .highest_bet
                    .saturating_add(st.last_full_raise_inc.max(1));
                let pot_after_call = current_pot.saturating_add(to_call);
                let mut has_allin = false;
                for &frac in raise_fracs {
                    let raise_amt = ((pot_after_call as f64 * frac).round() as u32).max(1);
                    let to = st.highest_bet.saturating_add(raise_amt).max(min_raise_to);
                    let extra_needed = to.saturating_sub(st.street_bets[seat]);
                    if extra_needed >= rem
                        || (extra_needed as f64) >= (rem as f64) * cfg.allin_snap_frac
                        || to >= max_opp_to
                    {
                        if !has_allin {
                            actions.push(MultiwayAction::AllIn(max_to));
                            has_allin = true;
                        }
                    } else if !actions.contains(&MultiwayAction::Raise(to)) {
                        actions.push(MultiwayAction::Raise(to));
                    }
                }
                if !has_allin && actor_eff_spr <= cfg.allin_spr_threshold {
                    actions.push(MultiwayAction::AllIn(max_to));
                }
            }
        }
    }

    let id = nodes.len();
    nodes.push(MwNode {
        kind: MwNodeKind::Decision {
            seat,
            actions: actions.clone(),
            children: vec![0; actions.len()],
        },
    });

    let mut children = Vec::with_capacity(actions.len());
    for act in &actions {
        let mut ns = st.clone();
        ns.next_seat = (seat + 1) % 3;
        match *act {
            MultiwayAction::Fold => {
                ns.folded_mask |= bit;
                ns.acted_mask |= bit;
                ns.cannot_reopen_mask |= bit;
            }
            MultiwayAction::Check => {
                ns.acted_mask |= bit;
                ns.cannot_reopen_mask |= bit;
            }
            MultiwayAction::Call => {
                let pay = to_call.min(rem);
                ns.extra_commits[seat] += pay;
                ns.street_bets[seat] += pay;
                ns.acted_mask |= bit;
                ns.cannot_reopen_mask |= bit;
                if ns.extra_commits[seat] >= surf.stacks[seat] {
                    ns.allin_mask |= bit;
                }
            }
            MultiwayAction::Bet(to) | MultiwayAction::Raise(to) => {
                let prev_high = st.highest_bet;
                let target = to.min(max_to);
                let pay = target.saturating_sub(st.street_bets[seat]);
                ns.extra_commits[seat] += pay;
                ns.street_bets[seat] = target;
                ns.highest_bet = prev_high.max(target);
                let step_inc = target.saturating_sub(prev_high);
                let cum_inc = target.saturating_sub(ns.last_full_raise_bet);
                if prev_high == 0 || step_inc >= ns.last_full_raise_inc || cum_inc >= ns.last_full_raise_inc {
                    ns.last_full_raise_inc = if prev_high == 0 {
                        step_inc.max(1)
                    } else {
                        ns.last_full_raise_inc.max(step_inc)
                    };
                    ns.last_full_raise_bet = target;
                    ns.cannot_reopen_mask = bit;
                } else {
                    ns.cannot_reopen_mask |= bit;
                }
                ns.num_raises = ns.num_raises.saturating_add(1);
                ns.acted_mask = bit;
                if ns.extra_commits[seat] >= surf.stacks[seat] {
                    ns.allin_mask |= bit;
                }
            }
            MultiwayAction::AllIn(_) => {
                let prev_high = st.highest_bet;
                ns.extra_commits[seat] = surf.stacks[seat];
                ns.street_bets[seat] = max_to;
                ns.allin_mask |= bit;
                if max_to > prev_high {
                    ns.highest_bet = max_to;
                    ns.acted_mask = bit;
                    let step_inc = max_to.saturating_sub(prev_high);
                    let cum_inc = max_to.saturating_sub(ns.last_full_raise_bet);
                    if prev_high == 0 || cum_inc >= ns.last_full_raise_inc {
                        ns.last_full_raise_inc = if prev_high == 0 {
                            step_inc.max(1)
                        } else {
                            ns.last_full_raise_inc.max(step_inc)
                        };
                        ns.last_full_raise_bet = max_to;
                        ns.cannot_reopen_mask = bit;
                        ns.num_raises = ns.num_raises.saturating_add(1);
                    } else {
                        ns.cannot_reopen_mask |= bit;
                    }
                } else {
                    ns.acted_mask |= bit;
                    ns.cannot_reopen_mask |= bit;
                }
            }
        }
        let cid = build_street_node(nodes, chance_templates, cfg, payoff, ns);
        children.push(cid);
    }

    nodes[id].kind = MwNodeKind::Decision {
        seat,
        actions,
        children,
    };
    id
}

impl MultiwayGameTree {
    /// Build a 3-player postflop tree on a River (5-card), Turn (4-card -> all 48 Rivers),
    /// or Flop (3-card -> external leaves or specified Turn cards) board.
    ///
    /// Pass `initial_allin_mask` (default `0`; set bit `p` if seat `p` starts with 0 stack all-in!).
    pub fn build(
        board: &Board,
        cfg: &MultiwayTreeConfig,
        payoff: &MultiwayPayoffModel<'_>,
        initial_allin_mask: u8,
    ) -> Result<Self, String> {
        Self::build_with_masks(board, cfg, payoff, 0, initial_allin_mask)
    }

    /// Build a 3-player postflop tree with explicit initial `folded_mask` and `allin_mask`
    /// (preserving a folded 3rd player's exact card-removal reach when transitioning from a 3-way
    /// Flop/Turn into a 2-live Turn/River street).
    pub fn build_with_masks(
        board: &Board,
        cfg: &MultiwayTreeConfig,
        payoff: &MultiwayPayoffModel<'_>,
        initial_folded_mask: u8,
        initial_allin_mask: u8,
    ) -> Result<Self, String> {
        let blen = board.cards().len();
        if !(3..=5).contains(&blen) {
            return Err(format!("multiway postflop requires 3..=5 board cards, got {blen}"));
        }
        let folded_mask = initial_folded_mask & 0b111;
        let mut allin_mask = (initial_allin_mask & 0b111) & !folded_mask;
        for p in 0..3 {
            if (folded_mask & (1u8 << p)) == 0 && payoff.surface.stacks[p] == 0 {
                allin_mask |= 1u8 << p;
            }
        }
        let init_st = StreetBuildState {
            street_len: blen,
            next_seat: 0,
            extra_commits: [0; 3],
            street_bets: [0; 3],
            highest_bet: 0,
            last_full_raise_bet: 0,
            last_full_raise_inc: 1,
            cannot_reopen_mask: 0,
            folded_mask,
            allin_mask,
            acted_mask: 0,
            num_raises: 0,
        };
        let mut root_nodes = Vec::new();
        let mut chance_templates = Vec::new();
        build_street_node(&mut root_nodes, &mut chance_templates, cfg, payoff, init_st);

        let (root_combos, root_live_cards) = board_combos_and_live(board);
        let deck = Card::deck();
        let mut chance_cards = Vec::new();
        let mut river_boards = Vec::new();
        let mut river_live_cards = Vec::new();
        let mut root_to_child_combo = Vec::new();
        let mut allin_river_boards = Vec::new();

        let has_runout_allin = root_nodes
            .iter()
            .any(|nd| matches!(nd.kind, MwNodeKind::Leaf(MwLeafKind::RunoutAllIn { .. })));
        let has_external_leaves = root_nodes.iter().any(|nd| {
            matches!(
                nd.kind,
                MwNodeKind::Leaf(
                    MwLeafKind::ExternalHuFlopEnd { .. } | MwLeafKind::External3WayFlopEnd { .. }
                )
            )
        });
        let mut allin_is_sampled = false;

        if blen == 5 {
            let prep = PreparedTerminalBoard::cached(board)?;
            let mut lut = vec![u16::MAX; root_combos.len()];
            for (i, &(c0, c1)) in root_combos.iter().enumerate() {
                if let Some(ci) = prep.combo_index(deck[c0 as usize], deck[c1 as usize]) {
                    lut[i] = ci as u16;
                }
            }
            river_boards.push(prep);
            river_live_cards.push(root_live_cards.clone());
            root_to_child_combo.push(lut);
        } else if blen == 4 {
            // Full exact 48-River expansion with Convention B divisor `1 / 42.0`!
            let w_river = 1.0 / 42.0;
            for &ci in &root_live_cards {
                let card = deck[ci];
                let mut cards5 = board.cards().to_vec();
                cards5.push(card);
                let b5 = Board::new(cards5)?;
                let prep = PreparedTerminalBoard::cached(&b5)?;
                let (_, lc5) = board_combos_and_live(&b5);
                let mut lut = vec![u16::MAX; root_combos.len()];
                for (i, &(c0, c1)) in root_combos.iter().enumerate() {
                    if c0 as usize != ci && c1 as usize != ci {
                        if let Some(idx5) = prep.combo_index(deck[c0 as usize], deck[c1 as usize]) {
                            lut[i] = idx5 as u16;
                        }
                    }
                }
                chance_cards.push((card, w_river));
                if has_runout_allin {
                    allin_river_boards.push((Arc::clone(&prep), lc5.clone(), lut.clone(), w_river));
                }
                river_boards.push(prep);
                river_live_cards.push(lc5);
                root_to_child_combo.push(lut);
            }
        } else if blen == 3 && has_runout_allin {
            if cfg.flop_allin_runouts > 0 && cfg.flop_allin_runouts < 1176 {
                // Stratified deterministic `(Turn, River)` runout subset with exact per-combo
                // denominator normalization (0-ULP constant-payoff telescoping & 24x speedup!).
                allin_is_sampled = true;
                let n_live = root_live_cards.len(); // 49
                let k_run = cfg.flop_allin_runouts.min(1176);
                let mut used = std::collections::HashSet::with_capacity(k_run);
                let mut k = 0usize;
                let mut step = 0usize;
                while allin_river_boards.len() < k_run && step < 4096 {
                    let i_t = step % n_live;
                    let stride = 1 + ((k * 7 + 13 + (step / n_live) * 5) % (n_live - 1));
                    let i_r = (i_t + stride) % n_live;
                    let pair = if i_t < i_r { (i_t, i_r) } else { (i_r, i_t) };
                    step += 1;
                    if i_t == i_r || !used.insert(pair) {
                        continue;
                    }
                    k += 1;
                    let t_ci = root_live_cards[pair.0];
                    let r_ci = root_live_cards[pair.1];
                    let mut cards5 = board.cards().to_vec();
                    cards5.push(deck[t_ci]);
                    cards5.push(deck[r_ci]);
                    let b5 = Board::new(cards5)?;
                    let prep = PreparedTerminalBoard::cached(&b5)?;
                    let (_, lc5) = board_combos_and_live(&b5);
                    let mut lut = vec![u16::MAX; root_combos.len()];
                    for (i, &(c0, c1)) in root_combos.iter().enumerate() {
                        if c0 as usize != t_ci
                            && c1 as usize != t_ci
                            && c0 as usize != r_ci
                            && c1 as usize != r_ci
                        {
                            if let Some(idx5) =
                                prep.combo_index(deck[c0 as usize], deck[c1 as usize])
                            {
                                lut[i] = idx5 as u16;
                            }
                        }
                    }
                    allin_river_boards.push((prep, lc5, lut, 1.0));
                }
            } else {
                // Exact 49x48 / 2 unordered (Turn, River) boards with Convention B divisor `2 / (43 * 42)`!
                // Each unordered pair `{t, r}` represents 2 ordered `(t, r)` and `(r, t)` runouts.
                let w_pair = 2.0 / (43.0 * 42.0);
                for ii in 0..root_live_cards.len() {
                    let t_ci = root_live_cards[ii];
                    for jj in (ii + 1)..root_live_cards.len() {
                        let r_ci = root_live_cards[jj];
                        let mut cards5 = board.cards().to_vec();
                        cards5.push(deck[t_ci]);
                        cards5.push(deck[r_ci]);
                        let b5 = Board::new(cards5)?;
                        let prep = PreparedTerminalBoard::cached(&b5)?;
                        let (_, lc5) = board_combos_and_live(&b5);
                        let mut lut = vec![u16::MAX; root_combos.len()];
                        for (i, &(c0, c1)) in root_combos.iter().enumerate() {
                            if c0 as usize != t_ci
                                && c1 as usize != t_ci
                                && c0 as usize != r_ci
                                && c1 as usize != r_ci
                            {
                                if let Some(idx5) =
                                    prep.combo_index(deck[c0 as usize], deck[c1 as usize])
                                {
                                    lut[i] = idx5 as u16;
                                }
                            }
                        }
                        allin_river_boards.push((prep, lc5, lut, w_pair));
                    }
                }
            }
        }

        Ok(Self {
            root_board: board.clone(),
            root_street_tree: MwStreetTree { nodes: root_nodes },
            chance_templates,
            chance_cards,
            river_boards,
            river_live_cards,
            root_combos,
            root_live_cards,
            root_to_child_combo,
            allin_river_boards,
            allin_is_sampled,
            has_external_leaves,
        })
    }
}

/// Solver hyperparameters for deterministic 3-player alternating DCFR+.
#[derive(Debug, Clone)]
pub struct MultiwayCfrConfig {
    pub iterations: usize,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    /// Enable first-half decaying Trembling-Hand forward reach floor (`0.0` in 2nd half, zero QRE bias).
    pub trembling_first_half: bool,
    /// Target per-seat `NashConv_max` (in normalized pot units) for automatic retry ladder.
    pub target_nash_conv_max: f64,
    /// Allow automatic retry (`600 iters gamma=3.5` -> `400 iters Linear CFR`) if `nash_conv_max > target`.
    pub enable_retry: bool,
    /// Parallelize across the 48 River cards via rayon (`true` for single-spot solves; set `false`
    /// when an outer rayon loop already parallelizes across independent spots for max cluster throughput!).
    pub parallel_cards: bool,
    /// Export per-node average strategies, conditional action EVs, and entering reaches for all
    /// decision nodes on `tree.root_street_tree` (used by live coaching / multi-action postflop queries).
    pub export_street_nodes: bool,
    /// Optional wall-clock safety cap in milliseconds (checked after 16 iterations).
    pub max_elapsed_ms: Option<u64>,
}

impl Default for MultiwayCfrConfig {
    fn default() -> Self {
        Self {
            iterations: 250,
            alpha: 1.5,
            beta: 0.0,
            gamma: 2.5,
            trembling_first_half: true,
            target_nash_conv_max: 0.005,
            enable_retry: true,
            parallel_cards: true,
            export_street_nodes: false,
            max_elapsed_ms: None,
        }
    }
}

/// Solved average strategy, conditional action EVs, and entering reaches at one root-street decision node.
#[derive(Debug, Clone)]
pub struct MwDecisionNodeSummary {
    pub node_id: usize,
    pub seat: usize,
    pub actions: Vec<MultiwayAction>,
    pub children: Vec<usize>,
    /// Action-major average strategy `[num_actions][num_root_combos]`.
    pub avg_strategy: Vec<Vec<f64>>,
    /// Action-major conditional normalized EV `E[u_tilde_seat | combo, action]` `[num_actions][num_root_combos]`.
    pub action_cond_ev_norm: Vec<Vec<f64>>,
    /// Entering per-seat reach weights `[3][num_root_combos]` at this decision node.
    pub reaches: [Vec<f64>; 3],
}

/// Output of a 3-player postflop DCFR+ solve.
#[derive(Debug, Clone)]
pub struct MultiwayCfrSolution {
    /// Per-combo **conditional** normalized equilibrium EV `E[u_tilde_p | h_p]` over `tree.root_combos`.
    pub cond_ev_norm: [Vec<f64>; 3],
    /// Per-combo **raw unnormalized** equilibrium CFV over `tree.root_combos` (Convention B).
    pub raw_cfv_norm: [Vec<f64>; 3],
    /// Per-combo raw disjoint opponent mass `W_disj(R_{q1}, R_{q2} | h_p)`.
    pub opp_mass_raw: [Vec<f64>; 3],
    /// Exact 3-player joint range-weighted mean normalized EV per seat.
    pub range_ev_norm: [f64; 3],
    /// Per-seat exact best-response exploitability gap `BR_{u_tilde_p} - u_tilde_p` (`0.0` on flat seats).
    pub nash_gap_seat: [f64; 3],
    /// `max_{p: !flat[p]} nash_gap_seat[p]`.
    pub nash_conv_max: f64,
    /// `sum_p nash_gap_seat[p]`.
    pub nash_conv_sum: f64,
    /// Number of iterations executed (including any retry stage).
    pub iterations_run: usize,
    /// Root decision node average strategy (if root is a Decision node): `[num_actions][num_root_combos]`.
    pub root_avg_strategy: Vec<Vec<f64>>,
    /// All root-street decision node summaries (populated when `cfg.export_street_nodes == true`).
    pub street_decisions: Vec<MwDecisionNodeSummary>,
}

/// Sparse regret & strategy storage for one street tree (`[node_id][act_idx * active_k + local_i]`).
struct StreetStorage {
    /// For each decision node, flat action-major regrets (`n_acts * active_k`).
    regrets: Vec<Vec<f64>>,
    /// Flat action-major average strategy sums (`n_acts * active_k`).
    strat_sum: Vec<Vec<f64>>,
}

impl StreetStorage {
    fn new(tree: &MwStreetTree, active_counts: [usize; 3]) -> Self {
        let mut regrets = Vec::with_capacity(tree.nodes.len());
        let mut strat_sum = Vec::with_capacity(tree.nodes.len());
        for nd in &tree.nodes {
            match &nd.kind {
                MwNodeKind::Decision { seat, actions, .. } => {
                    let len = actions.len() * active_counts[*seat];
                    regrets.push(vec![0.0; len]);
                    strat_sum.push(vec![0.0; len]);
                }
                _ => {
                    regrets.push(Vec::new());
                    strat_sum.push(Vec::new());
                }
            }
        }
        Self { regrets, strat_sum }
    }
}

#[inline]
fn current_strat_for_node(
    regrets: &[f64],
    n_acts: usize,
    k: usize,
    tremble: f64,
    out_probs: &mut [f64],
) {
    let uni = 1.0 / n_acts as f64;
    for i in 0..k {
        let mut s = 0.0f64;
        for a in 0..n_acts {
            s += regrets[a * k + i].max(0.0);
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for a in 0..n_acts {
                let p = regrets[a * k + i].max(0.0) * inv;
                out_probs[a * k + i] = if tremble > 0.0 {
                    (1.0 - tremble) * p + tremble * uni
                } else {
                    p
                };
            }
        } else {
            for a in 0..n_acts {
                out_probs[a * k + i] = uni;
            }
        }
    }
}

#[inline]
fn avg_strat_for_node(strat_sum: &[f64], n_acts: usize, k: usize, out_probs: &mut [f64]) {
    let uni = 1.0 / n_acts as f64;
    for i in 0..k {
        let mut s = 0.0f64;
        for a in 0..n_acts {
            s += strat_sum[a * k + i].max(0.0);
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for a in 0..n_acts {
                out_probs[a * k + i] = strat_sum[a * k + i].max(0.0) * inv;
            }
        } else {
            for a in 0..n_acts {
                out_probs[a * k + i] = uni;
            }
        }
    }
}

/// Evaluate a River street tree (`tree.river_boards[card_idx]`) for one iteration pass,
/// returning raw unnormalized CFVs for `update_seat` (or all 3 seats when `update_seat == None` for eval/BR).
#[allow(clippy::too_many_arguments)]
fn traverse_river_street(
    street: &MwStreetTree,
    storage: &mut StreetStorage,
    prep: &PreparedTerminalBoard,
    pre_tiers: &PrecomputedRiverTiers,
    live_cards: &[usize],
    combos_ab: &[(u8, u8)],
    active_idx: &[Vec<usize>; 3],
    active_mask: &[Vec<bool>; 3],
    reaches_root: &[Vec<f64>; 3],
    update_mask: u8,
    tremble: f64,
    strat_w: f64,
    pos_disc: f64,
    neg_disc: f64,
    use_avg_strat: bool,
    br_seat: Option<usize>,
) -> [Vec<f64>; 3] {
    let n_nodes = street.nodes.len();
    let n_combos = prep.combos().len();
    let single_upd = if update_mask.count_ones() == 1 {
        Some(update_mask.trailing_zeros() as usize)
    } else {
        None
    };
    let target_seat = single_upd.or(br_seat);
    let mut node_reaches: Vec<[Vec<f64>; 3]> = vec![[Vec::new(), Vec::new(), Vec::new()]; n_nodes];
    let mut node_probs: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    node_reaches[0] = [
        reaches_root[0].clone(),
        reaches_root[1].clone(),
        reaches_root[2].clone(),
    ];

    // Forward pass (pre-order because tree builder pushes parent before children).
    for nid in 0..n_nodes {
        if let MwNodeKind::Decision {
            seat,
            actions,
            children,
        } = &street.nodes[nid].kind
        {
            let seat = *seat;
            let n_acts = actions.len();
            let act_ids = &active_idx[seat];
            let k = act_ids.len();
            let mut probs = vec![0.0f64; n_acts * k];
            if use_avg_strat {
                avg_strat_for_node(&storage.strat_sum[nid], n_acts, k, &mut probs);
            } else {
                let tr = if br_seat == Some(seat) { 0.0 } else { tremble };
                current_strat_for_node(&storage.regrets[nid], n_acts, k, tr, &mut probs);
            }

            if !use_avg_strat && (update_mask & (1u8 << seat)) != 0 && strat_w > 0.0 {
                let mut clean_p = vec![0.0f64; n_acts * k];
                current_strat_for_node(&storage.regrets[nid], n_acts, k, 0.0, &mut clean_p);
                let ssum = &mut storage.strat_sum[nid];
                let r_seat = &node_reaches[nid][seat];
                for a in 0..n_acts {
                    let row = a * k;
                    for (li, &ci) in act_ids.iter().enumerate() {
                        ssum[row + li] += strat_w * r_seat[ci] * clean_p[row + li];
                    }
                }
            }

            for (a, &cid) in children.iter().enumerate() {
                let mut child_r = [
                    node_reaches[nid][0].clone(),
                    node_reaches[nid][1].clone(),
                    node_reaches[nid][2].clone(),
                ];
                let row = a * k;
                let rs = &mut child_r[seat];
                for (li, &ci) in act_ids.iter().enumerate() {
                    rs[ci] *= probs[row + li];
                }
                node_reaches[cid] = child_r;
            }
            node_probs[nid] = probs;
        }
    }

    // Leaf evaluation + Backward pass (post-order), specialized to `target_seat`!
    let mut node_vals: Vec<[Vec<f64>; 3]> = vec![[Vec::new(), Vec::new(), Vec::new()]; n_nodes];
    let mut tmp_mass = [Vec::new(), Vec::new(), Vec::new()];
    let mut tmp_cfv = [Vec::new(), Vec::new(), Vec::new()];
    let seat_range = match target_seat {
        Some(s) => s..(s + 1),
        None => 0..3,
    };

    for nid in (0..n_nodes).rev() {
        match &street.nodes[nid].kind {
            MwNodeKind::Leaf(MwLeafKind::FoldOut { u_norm, .. }) => {
                let nr = &node_reaches[nid];
                let n_zero = (0..3)
                    .filter(|&p| active_idx[p].iter().all(|&i| nr[p][i] <= 1e-18))
                    .count();
                let mut v = [Vec::new(), Vec::new(), Vec::new()];
                if n_zero >= 2 {
                    for p in seat_range.clone() {
                        v[p] = vec![0.0; n_combos];
                    }
                    node_vals[nid] = v;
                    continue;
                }
                eval_2opp_disj_board_raw_ex(
                    combos_ab,
                    live_cards,
                    &[&nr[0], &nr[1], &nr[2]],
                    target_seat,
                    Some(active_idx),
                    &mut tmp_mass,
                );
                for p in seat_range.clone() {
                    v[p] = vec![0.0; n_combos];
                    let up = u_norm[p];
                    if up != 0.0 {
                        for &i in &active_idx[p] {
                            v[p][i] = tmp_mass[p][i] * up;
                        }
                    }
                }
                node_vals[nid] = v;
            }
            MwNodeKind::Leaf(MwLeafKind::RiverShowdown {
                live_mask,
                u_outcomes_3,
                hu_seats,
                u_a_wins,
                u_b_wins,
                u_tie,
                ..
            }) => {
                let nr = &node_reaches[nid];
                let n_zero = (0..3)
                    .filter(|&p| active_idx[p].iter().all(|&i| nr[p][i] <= 1e-18))
                    .count();
                if n_zero >= 2 {
                    let mut v = [Vec::new(), Vec::new(), Vec::new()];
                    for p in seat_range.clone() {
                        v[p] = vec![0.0; n_combos];
                    }
                    node_vals[nid] = v;
                    continue;
                }
                if *live_mask == 0b111 {
                    eval_3way_river_showdown_exact_ex(
                        prep,
                        live_cards,
                        &[&nr[0], &nr[1], &nr[2]],
                        u_outcomes_3,
                        target_seat,
                        Some(active_mask),
                        Some(pre_tiers),
                        &mut tmp_cfv,
                    );
                } else {
                    eval_hu_river_with_folded_3rd_exact_ex(
                        prep,
                        live_cards,
                        &[&nr[0], &nr[1], &nr[2]],
                        hu_seats.0,
                        hu_seats.1,
                        hu_seats.2,
                        *u_a_wins,
                        *u_b_wins,
                        *u_tie,
                        target_seat,
                        Some(active_mask),
                        Some(pre_tiers),
                        &mut tmp_cfv,
                    );
                }
                let mut v = [Vec::new(), Vec::new(), Vec::new()];
                for p in seat_range.clone() {
                    v[p] = tmp_cfv[p].clone();
                }
                node_vals[nid] = v;
            }
            MwNodeKind::Decision {
                seat,
                actions,
                children,
            } => {
                let seat = *seat;
                let n_acts = actions.len();
                let act_ids = &active_idx[seat];
                let k = act_ids.len();
                let probs = &node_probs[nid];
                let mut v = [Vec::new(), Vec::new(), Vec::new()];
                for p in seat_range.clone() {
                    v[p] = vec![0.0; n_combos];
                }

                // Non-acting seats simply sum child counterfactual values.
                for p in seat_range.clone() {
                    if p == seat {
                        continue;
                    }
                    for &cid in children {
                        let cv = &node_vals[cid][p];
                        for &i in &active_idx[p] {
                            v[p][i] += cv[i];
                        }
                    }
                }

                // Acting seat: only needed if `target_seat` is `None` or `Some(seat)`!
                if target_seat.is_none() || target_seat == Some(seat) {
                    if br_seat == Some(seat) {
                        for &ci in act_ids {
                            let mut best = f64::NEG_INFINITY;
                            for &cid in children {
                                let val = node_vals[cid][seat][ci];
                                if val > best {
                                    best = val;
                                }
                            }
                            v[seat][ci] = best;
                        }
                    } else {
                        for (a, &cid) in children.iter().enumerate() {
                            let row = a * k;
                            let cv = &node_vals[cid][seat];
                            for (li, &ci) in act_ids.iter().enumerate() {
                                v[seat][ci] += probs[row + li] * cv[ci];
                            }
                        }
                        if !use_avg_strat && (update_mask & (1u8 << seat)) != 0 {
                            let regs = &mut storage.regrets[nid];
                            let mut clean_p = vec![0.0f64; n_acts * k];
                            current_strat_for_node(regs, n_acts, k, 0.0, &mut clean_p);
                            let mut clean_v = vec![0.0f64; k];
                            for (a, &cid) in children.iter().enumerate() {
                                let row = a * k;
                                let cv = &node_vals[cid][seat];
                                for (li, &ci) in act_ids.iter().enumerate() {
                                    clean_v[li] += clean_p[row + li] * cv[ci];
                                }
                            }
                            for (a, &cid) in children.iter().enumerate() {
                                let row = a * k;
                                let cv = &node_vals[cid][seat];
                                for (li, &ci) in act_ids.iter().enumerate() {
                                    let r_old = regs[row + li];
                                    let r_disc = if r_old >= 0.0 {
                                        r_old * pos_disc
                                    } else {
                                        r_old * neg_disc
                                    };
                                    regs[row + li] = (r_disc + (cv[ci] - clean_v[li])).max(0.0);
                                }
                            }
                        }
                    }
                }
                node_vals[nid] = v;
            }
            _ => {}
        }
    }

    std::mem::take(&mut node_vals[0])
}

/// Core 3-player postflop DCFR+ solver supporting River-only, Turn+All-48-River, and Flop+External-Leaves!
pub fn solve_multiway_cfr(
    tree: &MultiwayGameTree,
    surface: &MultiwayUtilitySurface3,
    root_reach: &[&[f64]; 3],
    cfg: &MultiwayCfrConfig,
    flop_eval: Option<&dyn MultiwayFlopLeafEvaluator>,
) -> Result<MultiwayCfrSolution, String> {
    let n_root = tree.root_combos.len();
    for p in 0..3 {
        if root_reach[p].len() != n_root {
            return Err(format!(
                "root_reach[{p}] len {} != root_combos len {n_root}",
                root_reach[p].len()
            ));
        }
    }

    let t_start = Instant::now();
    let mut sol = run_single_cfr_pass(
        tree,
        surface,
        root_reach,
        cfg.iterations,
        cfg.alpha,
        cfg.beta,
        cfg.gamma,
        cfg.trembling_first_half,
        cfg.parallel_cards,
        cfg.export_street_nodes,
        cfg.max_elapsed_ms,
        flop_eval,
    )?;

    let budget_exceeded = cfg
        .max_elapsed_ms
        .is_some_and(|lim| t_start.elapsed().as_millis() as u64 >= lim);
    if cfg.enable_retry && !budget_exceeded && sol.nash_conv_max > cfg.target_nash_conv_max {
        let rem_budget = cfg.max_elapsed_ms.map(|lim| {
            lim.saturating_sub(t_start.elapsed().as_millis() as u64)
        });
        let sol2 = run_single_cfr_pass(
            tree,
            surface,
            root_reach,
            (cfg.iterations * 2).min(400),
            cfg.alpha,
            cfg.beta,
            3.5,
            cfg.trembling_first_half,
            cfg.parallel_cards,
            cfg.export_street_nodes,
            rem_budget,
            flop_eval,
        )?;
        if sol2.nash_conv_max < sol.nash_conv_max {
            sol = sol2;
        }
    }

    Ok(sol)
}

#[allow(clippy::too_many_arguments)]
fn run_single_cfr_pass(
    tree: &MultiwayGameTree,
    surface: &MultiwayUtilitySurface3,
    root_reach: &[&[f64]; 3],
    iterations: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    trembling_first_half: bool,
    parallel_cards: bool,
    export_street_nodes: bool,
    max_elapsed_ms: Option<u64>,
    flop_eval: Option<&dyn MultiwayFlopLeafEvaluator>,
) -> Result<MultiwayCfrSolution, String> {
    let pass_start = Instant::now();
    let n_root = tree.root_combos.len();
    let blen = tree.root_board.cards().len();

    // Active combo index lists & bool masks on root board (sparse representation!).
    let mut root_active: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut root_active_mask: [Vec<bool>; 3] = [
        vec![false; n_root],
        vec![false; n_root],
        vec![false; n_root],
    ];
    for p in 0..3 {
        for i in 0..n_root {
            if root_reach[p][i] > 0.0 {
                root_active[p].push(i);
                root_active_mask[p][i] = true;
            }
        }
    }
    let root_active_counts = [
        root_active[0].len(),
        root_active[1].len(),
        root_active[2].len(),
    ];

    let mut root_storage = StreetStorage::new(&tree.root_street_tree, root_active_counts);

    let n_chances = tree.chance_templates.len();
    let n_cards = tree.chance_cards.len();
    let mut child_combos_ab: Vec<Vec<(u8, u8)>> = Vec::with_capacity(n_cards);
    let mut child_active_idx: Vec<[Vec<usize>; 3]> = Vec::with_capacity(n_cards);
    let mut child_active_mask: Vec<[Vec<bool>; 3]> = Vec::with_capacity(n_cards);
    let mut child_pre_tiers: Vec<PrecomputedRiverTiers> = Vec::with_capacity(n_cards);
    let mut child_storages: Vec<Vec<StreetStorage>> = Vec::with_capacity(n_chances);

    if blen == 4 && n_chances > 0 {
        for ci in 0..n_cards {
            let prep = &tree.river_boards[ci];
            let nc = prep.combos().len();
            let ab: Vec<(u8, u8)> = prep
                .combos()
                .iter()
                .map(|c| (c.first.index() as u8, c.second.index() as u8))
                .collect();
            let lut = &tree.root_to_child_combo[ci];
            let mut act = [Vec::new(), Vec::new(), Vec::new()];
            let mut mk = [vec![false; nc], vec![false; nc], vec![false; nc]];
            let mut union_mk = vec![false; nc];
            for p in 0..3 {
                for &ri in &root_active[p] {
                    let sub_i = lut[ri];
                    if sub_i != u16::MAX {
                        let si = sub_i as usize;
                        act[p].push(si);
                        mk[p][si] = true;
                        union_mk[si] = true;
                    }
                }
            }
            let pt = PrecomputedRiverTiers::build(prep, Some(&union_mk));
            child_combos_ab.push(ab);
            child_active_idx.push(act);
            child_active_mask.push(mk);
            child_pre_tiers.push(pt);
        }
        for b in 0..n_chances {
            let tmpl = &tree.chance_templates[b];
            let mut per_card = Vec::with_capacity(n_cards);
            for ci in 0..n_cards {
                let cnts = [
                    child_active_idx[ci][0].len(),
                    child_active_idx[ci][1].len(),
                    child_active_idx[ci][2].len(),
                ];
                per_card.push(StreetStorage::new(tmpl, cnts));
            }
            child_storages.push(per_card);
        }
    }

    // Precompute sparse-active tiers (+ combo pairs/indices when sampled) for `RunoutAllIn` ONCE before CFR!
    let allin_pre_tiers: Vec<PrecomputedRiverTiers> = tree
        .allin_river_boards
        .iter()
        .map(|(prep, _, lut, _)| {
            let nc = prep.combos().len();
            let mut union_mk = vec![false; nc];
            for p in 0..3 {
                for &ri in &root_active[p] {
                    let si = lut[ri];
                    if si != u16::MAX {
                        union_mk[si as usize] = true;
                    }
                }
            }
            PrecomputedRiverTiers::build(prep, Some(&union_mk))
        })
        .collect();
    let allin_sampled_meta: Vec<(Vec<(u8, u8)>, [Vec<usize>; 3])> = if tree.allin_is_sampled {
        tree.allin_river_boards
            .iter()
            .map(|(prep, _, lut, _)| {
                let ab: Vec<(u8, u8)> = prep
                    .combos()
                    .iter()
                    .map(|c| (c.first.index() as u8, c.second.index() as u8))
                    .collect();
                let mut act = [Vec::new(), Vec::new(), Vec::new()];
                for p in 0..3 {
                    for &ri in &root_active[p] {
                        let si = lut[ri];
                        if si != u16::MAX {
                            act[p].push(si as usize);
                        }
                    }
                }
                (ab, act)
            })
            .collect()
    } else {
        Vec::new()
    };

    // For River-only board, map `root_combos` to `PreparedTerminalBoard` index ordering once.
    let river_only_prep = if blen == 5 {
        let prep = Arc::clone(&tree.river_boards[0]);
        let nc = prep.combos().len();
        let lut = &tree.root_to_child_combo[0];
        let mut mk = [vec![false; nc], vec![false; nc], vec![false; nc]];
        let mut union_mk = vec![false; nc];
        for p in 0..3 {
            for &ri in &root_active[p] {
                let si = lut[ri];
                if si != u16::MAX {
                    mk[p][si as usize] = true;
                    union_mk[si as usize] = true;
                }
            }
        }
        let pt = PrecomputedRiverTiers::build(&prep, Some(&union_mk));
        Some((prep, mk, pt))
    } else {
        None
    };

    let external_leaf_ids: Vec<usize> = tree
        .root_street_tree
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(nid, nd)| match nd.kind {
            MwNodeKind::Leaf(
                MwLeafKind::ExternalHuFlopEnd { .. } | MwLeafKind::External3WayFlopEnd { .. },
            ) => Some(nid),
            _ => None,
        })
        .collect();

    // Helper closure for one full tree traversal (update / avg-eval / best-response).
    // `update_mask`: bitmask of seats to update (`0` = none, `1<<s` = single seat alternating,
    // `non_flat_mask` = simultaneous all seats on 1-street external-leaf Flop trees!).
    let run_pass = |root_st: &mut StreetStorage,
                    ch_st: &mut [Vec<StreetStorage>],
                    update_mask: u8,
                    tremble: f64,
                    strat_w: f64,
                    pos_disc: f64,
                    neg_disc: f64,
                    use_avg_strat: bool,
                    br_seat: Option<usize>,
                    export_nodes_out: Option<&mut Vec<MwDecisionNodeSummary>>|
     -> [Vec<f64>; 3] {
        let root_tree = &tree.root_street_tree;
        let n_nodes = root_tree.nodes.len();
        let single_upd = if update_mask.count_ones() == 1 {
            Some(update_mask.trailing_zeros() as usize)
        } else {
            None
        };
        let target_seat = single_upd.or(br_seat);
        let seat_range = match target_seat {
            Some(s) => s..(s + 1),
            None => 0..3,
        };
        let mut node_reaches: Vec<[Vec<f64>; 3]> =
            vec![[Vec::new(), Vec::new(), Vec::new()]; n_nodes];
        let mut node_probs: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
        node_reaches[0] = [
            root_reach[0].to_vec(),
            root_reach[1].to_vec(),
            root_reach[2].to_vec(),
        ];

        // Forward pass on root street.
        for nid in 0..n_nodes {
            if let MwNodeKind::Decision {
                seat,
                actions,
                children,
            } = &root_tree.nodes[nid].kind
            {
                let seat = *seat;
                let n_acts = actions.len();
                let act_ids = &root_active[seat];
                let k = act_ids.len();
                let mut probs = vec![0.0f64; n_acts * k];
                if use_avg_strat {
                    avg_strat_for_node(&root_st.strat_sum[nid], n_acts, k, &mut probs);
                } else {
                    let tr = if br_seat == Some(seat) { 0.0 } else { tremble };
                    current_strat_for_node(&root_st.regrets[nid], n_acts, k, tr, &mut probs);
                }

                if !use_avg_strat && (update_mask & (1u8 << seat)) != 0 && strat_w > 0.0 {
                    let mut clean_p = vec![0.0f64; n_acts * k];
                    current_strat_for_node(&root_st.regrets[nid], n_acts, k, 0.0, &mut clean_p);
                    let ssum = &mut root_st.strat_sum[nid];
                    let r_seat = &node_reaches[nid][seat];
                    for a in 0..n_acts {
                        let row = a * k;
                        for (li, &ci) in act_ids.iter().enumerate() {
                            ssum[row + li] += strat_w * r_seat[ci] * clean_p[row + li];
                        }
                    }
                }

                for (a, &cid) in children.iter().enumerate() {
                    let mut child_r = [
                        node_reaches[nid][0].clone(),
                        node_reaches[nid][1].clone(),
                        node_reaches[nid][2].clone(),
                    ];
                    let row = a * k;
                    let rs = &mut child_r[seat];
                    for (li, &ci) in act_ids.iter().enumerate() {
                        rs[ci] *= probs[row + li];
                    }
                    node_reaches[cid] = child_r;
                }
                node_probs[nid] = probs;
            }
        }

        // Backward pass on root street, specialized to `target_seat`!
        let mut node_vals: Vec<[Vec<f64>; 3]> =
            vec![[Vec::new(), Vec::new(), Vec::new()]; n_nodes];
        let mut tmp_mass = [Vec::new(), Vec::new(), Vec::new()];
        let mut tmp_cfv = [Vec::new(), Vec::new(), Vec::new()];

        // Parallelize independent External Flop-End neural leaves (`V16.1` HU + `V3W_FlopEnd` 3-way)
        // across rayon workers whenever `parallel_cards` is enabled (bit-for-bit deterministic).
        if parallel_cards && !external_leaf_ids.is_empty() {
            let ev = flop_eval
                .expect("External Flop-End leaf requires MultiwayFlopLeafEvaluator");
            let ra_ref = &root_active;
            let nr_ref = &node_reaches;
            let leaf_vals: Vec<(usize, [Vec<f64>; 3])> = external_leaf_ids
                .par_iter()
                .map(|&nid| {
                    let nr = &nr_ref[nid];
                    let n_zero = (0..3)
                        .filter(|&p| ra_ref[p].iter().all(|&i| nr[p][i] <= 1e-18))
                        .count();
                    let mut v = [vec![0.0; n_root], vec![0.0; n_root], vec![0.0; n_root]];
                    if n_zero < 2 {
                        match &root_tree.nodes[nid].kind {
                            MwNodeKind::Leaf(MwLeafKind::ExternalHuFlopEnd {
                                oop,
                                ip,
                                folded,
                                leaf_pot,
                                extra_commits,
                                rem_stacks,
                            }) => {
                                ev.eval_hu_flop_end(
                                    &tree.root_board,
                                    &tree.root_combos,
                                    &tree.root_live_cards,
                                    *oop,
                                    *ip,
                                    *folded,
                                    *leaf_pot,
                                    *extra_commits,
                                    *rem_stacks,
                                    &[&nr[0], &nr[1], &nr[2]],
                                    &mut v,
                                );
                            }
                            MwNodeKind::Leaf(MwLeafKind::External3WayFlopEnd {
                                allin_mask,
                                leaf_pot,
                                extra_commits,
                                rem_stacks,
                            }) => {
                                ev.eval_3way_flop_end(
                                    &tree.root_board,
                                    &tree.root_combos,
                                    &tree.root_live_cards,
                                    *allin_mask,
                                    *leaf_pot,
                                    *extra_commits,
                                    *rem_stacks,
                                    &[&nr[0], &nr[1], &nr[2]],
                                    &mut v,
                                );
                            }
                            _ => {}
                        }
                    }
                    (nid, v)
                })
                .collect();
            for (nid, v) in leaf_vals {
                node_vals[nid] = v;
            }
        }

        for nid in (0..n_nodes).rev() {
            match &root_tree.nodes[nid].kind {
                MwNodeKind::Leaf(MwLeafKind::FoldOut { u_norm, .. }) => {
                    let nr = &node_reaches[nid];
                    eval_2opp_disj_board_raw_ex(
                        &tree.root_combos,
                        &tree.root_live_cards,
                        &[&nr[0], &nr[1], &nr[2]],
                        target_seat,
                        Some(&root_active),
                        &mut tmp_mass,
                    );
                    let mut v = [Vec::new(), Vec::new(), Vec::new()];
                    for p in seat_range.clone() {
                        v[p] = vec![0.0; n_root];
                        let up = u_norm[p];
                        if up != 0.0 {
                            for &i in &root_active[p] {
                                v[p][i] = tmp_mass[p][i] * up;
                            }
                        }
                    }
                    node_vals[nid] = v;
                }
                MwNodeKind::Leaf(MwLeafKind::RiverShowdown {
                    live_mask,
                    u_outcomes_3,
                    hu_seats,
                    u_a_wins,
                    u_b_wins,
                    u_tie,
                    ..
                }) => {
                    let (prep, mk_sub, pt_sub) = river_only_prep
                        .as_ref()
                        .expect("RiverShowdown requires 5-card board");
                    let lut = &tree.root_to_child_combo[0];
                    let nr = &node_reaches[nid];
                    let nc = prep.combos().len();
                    let mut sub_r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                    for p in 0..3 {
                        for &i in &root_active[p] {
                            let si = lut[i];
                            if si != u16::MAX {
                                sub_r[p][si as usize] = nr[p][i];
                            }
                        }
                    }
                    if *live_mask == 0b111 {
                        eval_3way_river_showdown_exact_ex(
                            prep,
                            &tree.river_live_cards[0],
                            &[&sub_r[0], &sub_r[1], &sub_r[2]],
                            u_outcomes_3,
                            target_seat,
                            Some(mk_sub),
                            Some(pt_sub),
                            &mut tmp_cfv,
                        );
                    } else {
                        eval_hu_river_with_folded_3rd_exact_ex(
                            prep,
                            &tree.river_live_cards[0],
                            &[&sub_r[0], &sub_r[1], &sub_r[2]],
                            hu_seats.0,
                            hu_seats.1,
                            hu_seats.2,
                            *u_a_wins,
                            *u_b_wins,
                            *u_tie,
                            target_seat,
                            Some(mk_sub),
                            Some(pt_sub),
                            &mut tmp_cfv,
                        );
                    }
                    let mut v = [Vec::new(), Vec::new(), Vec::new()];
                    for p in seat_range.clone() {
                        v[p] = vec![0.0; n_root];
                        for &i in &root_active[p] {
                            let si = lut[i];
                            if si != u16::MAX {
                                v[p][i] = tmp_cfv[p][si as usize];
                            }
                        }
                    }
                    node_vals[nid] = v;
                }
                MwNodeKind::Leaf(MwLeafKind::RunoutAllIn {
                    live_mask,
                    u_outcomes_3,
                    hu_seats,
                    u_a_wins,
                    u_b_wins,
                    u_tie,
                    ..
                }) => {
                    let nr = &node_reaches[nid];
                    let n_zero = (0..3)
                        .filter(|&p| root_active[p].iter().all(|&i| nr[p][i] <= 1e-18))
                        .count();
                    if n_zero >= 2 {
                        let mut z = [Vec::new(), Vec::new(), Vec::new()];
                        for p in seat_range.clone() {
                            z[p] = vec![0.0; n_root];
                        }
                        node_vals[nid] = z;
                        continue;
                    }
                    let live_mask = *live_mask;
                    let hu_seats = *hu_seats;
                    let u_a_wins = *u_a_wins;
                    let u_b_wins = *u_b_wins;
                    let u_tie = *u_tie;
                    let sr = seat_range.clone();
                    let ra_ref = &root_active;
                    let is_sampled = tree.allin_is_sampled;
                    let eval_one_allin = |bi: usize,
                                          prep: &Arc<PreparedTerminalBoard>,
                                          lc5: &[usize],
                                          lut: &[u16],
                                          w_card: f64,
                                          local: &mut [Vec<f64>; 3],
                                          local_den: &mut [Vec<f64>; 3]| {
                        let nc = prep.combos().len();
                        let mut sub_r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                        let mut sub_mk = [vec![false; nc], vec![false; nc], vec![false; nc]];
                        for p in 0..3 {
                            for &i in &ra_ref[p] {
                                let si = lut[i];
                                if si != u16::MAX {
                                    let su = si as usize;
                                    sub_r[p][su] = nr[p][i];
                                    sub_mk[p][su] = true;
                                }
                            }
                        }
                        let mut sub_cfv = [Vec::new(), Vec::new(), Vec::new()];
                        if live_mask == 0b111 {
                            eval_3way_river_showdown_exact_ex(
                                prep,
                                lc5,
                                &[&sub_r[0], &sub_r[1], &sub_r[2]],
                                u_outcomes_3,
                                target_seat,
                                Some(&sub_mk),
                                Some(&allin_pre_tiers[bi]),
                                &mut sub_cfv,
                            );
                        } else {
                            eval_hu_river_with_folded_3rd_exact_ex(
                                prep,
                                lc5,
                                &[&sub_r[0], &sub_r[1], &sub_r[2]],
                                hu_seats.0,
                                hu_seats.1,
                                hu_seats.2,
                                u_a_wins,
                                u_b_wins,
                                u_tie,
                                target_seat,
                                Some(&sub_mk),
                                Some(&allin_pre_tiers[bi]),
                                &mut sub_cfv,
                            );
                        }
                        if is_sampled {
                            let mut sub_den = [Vec::new(), Vec::new(), Vec::new()];
                            let (ref ab, ref act) = allin_sampled_meta[bi];
                            eval_2opp_disj_board_raw_ex(
                                ab,
                                lc5,
                                &[&sub_r[0], &sub_r[1], &sub_r[2]],
                                target_seat,
                                Some(act),
                                &mut sub_den,
                            );
                            for p in sr.clone() {
                                for &i in &ra_ref[p] {
                                    let si = lut[i];
                                    if si != u16::MAX {
                                        let su = si as usize;
                                        local[p][i] += sub_cfv[p][su];
                                        local_den[p][i] += sub_den[p][su];
                                    }
                                }
                            }
                        } else {
                            for p in sr.clone() {
                                for &i in &ra_ref[p] {
                                    let si = lut[i];
                                    if si != u16::MAX {
                                        local[p][i] += w_card * sub_cfv[p][si as usize];
                                    }
                                }
                            }
                        }
                    };
                    let (mut acc, acc_den): ([Vec<f64>; 3], [Vec<f64>; 3]) = if parallel_cards {
                        tree.allin_river_boards
                            .par_iter()
                            .enumerate()
                            .fold(
                                || {
                                    let mut loc = [Vec::new(), Vec::new(), Vec::new()];
                                    let mut loc_d = [Vec::new(), Vec::new(), Vec::new()];
                                    for p in sr.clone() {
                                        loc[p] = vec![0.0; n_root];
                                        if is_sampled {
                                            loc_d[p] = vec![0.0; n_root];
                                        }
                                    }
                                    (loc, loc_d)
                                },
                                |(mut local, mut local_d), (bi, (prep, lc5, lut, w_card))| {
                                    eval_one_allin(
                                        bi,
                                        prep,
                                        lc5,
                                        lut,
                                        *w_card,
                                        &mut local,
                                        &mut local_d,
                                    );
                                    (local, local_d)
                                },
                            )
                            .reduce(
                                || {
                                    let mut loc = [Vec::new(), Vec::new(), Vec::new()];
                                    let mut loc_d = [Vec::new(), Vec::new(), Vec::new()];
                                    for p in sr.clone() {
                                        loc[p] = vec![0.0; n_root];
                                        if is_sampled {
                                            loc_d[p] = vec![0.0; n_root];
                                        }
                                    }
                                    (loc, loc_d)
                                },
                                |(mut a, mut ad), (b, bd)| {
                                    for p in sr.clone() {
                                        for &i in &ra_ref[p] {
                                            a[p][i] += b[p][i];
                                            if is_sampled {
                                                ad[p][i] += bd[p][i];
                                            }
                                        }
                                    }
                                    (a, ad)
                                },
                            )
                    } else {
                        let mut loc = [Vec::new(), Vec::new(), Vec::new()];
                        let mut loc_d = [Vec::new(), Vec::new(), Vec::new()];
                        for p in sr.clone() {
                            loc[p] = vec![0.0; n_root];
                            if is_sampled {
                                loc_d[p] = vec![0.0; n_root];
                            }
                        }
                        for (bi, (prep, lc5, lut, w_card)) in
                            tree.allin_river_boards.iter().enumerate()
                        {
                            eval_one_allin(bi, prep, lc5, lut, *w_card, &mut loc, &mut loc_d);
                        }
                        (loc, loc_d)
                    };
                    if is_sampled {
                        eval_2opp_disj_board_raw_ex(
                            &tree.root_combos,
                            &tree.root_live_cards,
                            &[&nr[0], &nr[1], &nr[2]],
                            target_seat,
                            Some(&root_active),
                            &mut tmp_mass,
                        );
                        for p in sr.clone() {
                            for &i in &root_active[p] {
                                let d = acc_den[p][i];
                                acc[p][i] = if d > 1e-18 {
                                    tmp_mass[p][i] * (acc[p][i] / d)
                                } else {
                                    0.0
                                };
                            }
                        }
                    }
                    node_vals[nid] = acc;
                }
                MwNodeKind::Leaf(MwLeafKind::ExternalHuFlopEnd {
                    oop,
                    ip,
                    folded,
                    leaf_pot,
                    extra_commits,
                    rem_stacks,
                }) => {
                    if parallel_cards {
                        continue;
                    }
                    let ev = flop_eval.expect(
                        "ExternalHuFlopEnd leaf requires MultiwayFlopLeafEvaluator",
                    );
                    let nr = &node_reaches[nid];
                    let n_zero = (0..3)
                        .filter(|&p| root_active[p].iter().all(|&i| nr[p][i] <= 1e-18))
                        .count();
                    let mut v = [vec![0.0; n_root], vec![0.0; n_root], vec![0.0; n_root]];
                    if n_zero < 2 {
                        ev.eval_hu_flop_end(
                            &tree.root_board,
                            &tree.root_combos,
                            &tree.root_live_cards,
                            *oop,
                            *ip,
                            *folded,
                            *leaf_pot,
                            *extra_commits,
                            *rem_stacks,
                            &[&nr[0], &nr[1], &nr[2]],
                            &mut v,
                        );
                    }
                    node_vals[nid] = v;
                }
                MwNodeKind::Leaf(MwLeafKind::External3WayFlopEnd {
                    allin_mask,
                    leaf_pot,
                    extra_commits,
                    rem_stacks,
                }) => {
                    if parallel_cards {
                        continue;
                    }
                    let ev = flop_eval.expect(
                        "External3WayFlopEnd leaf requires MultiwayFlopLeafEvaluator",
                    );
                    let nr = &node_reaches[nid];
                    let n_zero = (0..3)
                        .filter(|&p| root_active[p].iter().all(|&i| nr[p][i] <= 1e-18))
                        .count();
                    let mut v = [vec![0.0; n_root], vec![0.0; n_root], vec![0.0; n_root]];
                    if n_zero < 2 {
                        ev.eval_3way_flop_end(
                            &tree.root_board,
                            &tree.root_combos,
                            &tree.root_live_cards,
                            *allin_mask,
                            *leaf_pot,
                            *extra_commits,
                            *rem_stacks,
                            &[&nr[0], &nr[1], &nr[2]],
                            &mut v,
                        );
                    }
                    node_vals[nid] = v;
                }
                MwNodeKind::Chance { branch_id } => {
                    let branch_id = *branch_id;
                    let tmpl = &tree.chance_templates[branch_id];
                    let nr = &node_reaches[nid];
                    let n_zero = (0..3)
                        .filter(|&p| root_active[p].iter().all(|&i| nr[p][i] <= 1e-18))
                        .count();
                    if n_zero >= 2 {
                        let mut z = [Vec::new(), Vec::new(), Vec::new()];
                        for p in seat_range.clone() {
                            z[p] = vec![0.0; n_root];
                        }
                        node_vals[nid] = z;
                        continue;
                    }
                    let card_storages = &mut ch_st[branch_id];
                    let ra_ref = &root_active;
                    let eval_one_card = |(ci, st_card): (usize, &mut StreetStorage)| {
                        let prep = &tree.river_boards[ci];
                        let lut = &tree.root_to_child_combo[ci];
                        let nc = prep.combos().len();
                        let mut sub_r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                        for p in 0..3 {
                            for &i in &ra_ref[p] {
                                let si = lut[i];
                                if si != u16::MAX {
                                    sub_r[p][si as usize] = nr[p][i];
                                }
                            }
                        }
                        traverse_river_street(
                            tmpl,
                            st_card,
                            prep,
                            &child_pre_tiers[ci],
                            &tree.river_live_cards[ci],
                            &child_combos_ab[ci],
                            &child_active_idx[ci],
                            &child_active_mask[ci],
                            &sub_r,
                            update_mask,
                            tremble,
                            strat_w,
                            pos_disc,
                            neg_disc,
                            use_avg_strat,
                            br_seat,
                        )
                    };
                    let card_results: Vec<[Vec<f64>; 3]> = if parallel_cards {
                        card_storages
                            .par_iter_mut()
                            .enumerate()
                            .map(eval_one_card)
                            .collect()
                    } else {
                        card_storages
                            .iter_mut()
                            .enumerate()
                            .map(eval_one_card)
                            .collect()
                    };

                    let mut v = [Vec::new(), Vec::new(), Vec::new()];
                    for p in seat_range.clone() {
                        v[p] = vec![0.0; n_root];
                    }
                    for (ci, sub_v) in card_results.iter().enumerate() {
                        let w_card = tree.chance_cards[ci].1;
                        let lut = &tree.root_to_child_combo[ci];
                        for p in seat_range.clone() {
                            for &i in &root_active[p] {
                                let si = lut[i];
                                if si != u16::MAX {
                                    v[p][i] += w_card * sub_v[p][si as usize];
                                }
                            }
                        }
                    }
                    node_vals[nid] = v;
                }
                MwNodeKind::Decision {
                    seat,
                    actions,
                    children,
                } => {
                    let seat = *seat;
                    let n_acts = actions.len();
                    let act_ids = &root_active[seat];
                    let k = act_ids.len();
                    let probs = &node_probs[nid];
                    let mut v = [Vec::new(), Vec::new(), Vec::new()];
                    for p in seat_range.clone() {
                        v[p] = vec![0.0; n_root];
                    }

                    for p in seat_range.clone() {
                        if p == seat {
                            continue;
                        }
                        for &cid in children {
                            let cv = &node_vals[cid][p];
                            for &i in &root_active[p] {
                                v[p][i] += cv[i];
                            }
                        }
                    }

                    if target_seat.is_none() || target_seat == Some(seat) {
                        if br_seat == Some(seat) {
                            for &ci in act_ids {
                                let mut best = f64::NEG_INFINITY;
                                for &cid in children {
                                    let val = node_vals[cid][seat][ci];
                                    if val > best {
                                        best = val;
                                    }
                                }
                                v[seat][ci] = best;
                            }
                        } else {
                            for (a, &cid) in children.iter().enumerate() {
                                let row = a * k;
                                let cv = &node_vals[cid][seat];
                                for (li, &ci) in act_ids.iter().enumerate() {
                                    v[seat][ci] += probs[row + li] * cv[ci];
                                }
                            }
                            if !use_avg_strat && (update_mask & (1u8 << seat)) != 0 {
                                let regs = &mut root_st.regrets[nid];
                                let mut clean_p = vec![0.0f64; n_acts * k];
                                current_strat_for_node(regs, n_acts, k, 0.0, &mut clean_p);
                                let mut clean_v = vec![0.0f64; k];
                                for (a, &cid) in children.iter().enumerate() {
                                    let row = a * k;
                                    let cv = &node_vals[cid][seat];
                                    for (li, &ci) in act_ids.iter().enumerate() {
                                        clean_v[li] += clean_p[row + li] * cv[ci];
                                    }
                                }
                                for (a, &cid) in children.iter().enumerate() {
                                    let row = a * k;
                                    let cv = &node_vals[cid][seat];
                                    for (li, &ci) in act_ids.iter().enumerate() {
                                        let r_old = regs[row + li];
                                        let r_disc = if r_old >= 0.0 {
                                            r_old * pos_disc
                                        } else {
                                            r_old * neg_disc
                                        };
                                        regs[row + li] =
                                            (r_disc + (cv[ci] - clean_v[li])).max(0.0);
                                    }
                                }
                            }
                        }
                    }
                    node_vals[nid] = v;
                }
            }
        }
        if let Some(out_nodes) = export_nodes_out {
            out_nodes.clear();
            let mut node_opp_mass = [Vec::new(), Vec::new(), Vec::new()];
            for nid in 0..n_nodes {
                if let MwNodeKind::Decision {
                    seat,
                    actions,
                    children,
                } = &root_tree.nodes[nid].kind
                {
                    let seat = *seat;
                    let n_acts = actions.len();
                    let act_ids = &root_active[seat];
                    let k = act_ids.len();
                    let probs = &node_probs[nid];
                    let mut avg_strategy = vec![vec![0.0f64; n_root]; n_acts];
                    for a in 0..n_acts {
                        let row = a * k;
                        for (li, &ci) in act_ids.iter().enumerate() {
                            avg_strategy[a][ci] = probs[row + li];
                        }
                    }
                    let nr = &node_reaches[nid];
                    eval_2opp_disj_board_raw_ex(
                        &tree.root_combos,
                        &tree.root_live_cards,
                        &[&nr[0], &nr[1], &nr[2]],
                        Some(seat),
                        Some(&root_active),
                        &mut node_opp_mass,
                    );
                    let mut action_cond_ev_norm = vec![vec![0.0f64; n_root]; n_acts];
                    for (a, &cid) in children.iter().enumerate() {
                        let cv = &node_vals[cid][seat];
                        if cv.len() == n_root {
                            for &ci in act_ids {
                                let m = node_opp_mass[seat][ci];
                                if m > 1e-18 {
                                    action_cond_ev_norm[a][ci] = cv[ci] / m;
                                }
                            }
                        }
                    }
                    out_nodes.push(MwDecisionNodeSummary {
                        node_id: nid,
                        seat,
                        actions: actions.clone(),
                        children: children.clone(),
                        avg_strategy,
                        action_cond_ev_norm,
                        reaches: [nr[0].clone(), nr[1].clone(), nr[2].clone()],
                    });
                }
            }
        }
        std::mem::take(&mut node_vals[0])
    };

    // Main DCFR+ loop: simultaneous single-pass when solving 1-street Flop trees with external
    // neural leaves (3x fewer neural evals since every leaf already returns all 3 seats!),
    // deterministic alternating `P0 -> P1 -> P2` otherwise!
    let half_iters = iterations / 2;
    let non_flat_mask: u8 = (0..3u8).fold(0u8, |m, s| {
        if surface.flat[s as usize] { m } else { m | (1u8 << s) }
    });
    let use_simultaneous = tree.has_external_leaves && n_chances == 0;
    let mut iters_executed = 0usize;
    for iter in 1..=iterations {
        let t = iter as f64;
        let pos_disc = if alpha > 0.0 {
            let ta = t.powf(alpha);
            ta / (ta + 1.0)
        } else {
            1.0
        };
        let neg_disc = if beta > 0.0 {
            let tb = t.powf(beta);
            tb / (tb + 1.0)
        } else {
            0.0
        };
        let strat_w = t.powf(gamma);
        // First-half decaying Trembling-Hand floor; strictly `0.0` in 2nd half (Carbon P1-3)!
        let tremble = if trembling_first_half && iter <= half_iters {
            0.02 / (1.0 + 0.15 * t)
        } else {
            0.0
        };
        if use_simultaneous {
            if non_flat_mask != 0 {
                let _ = run_pass(
                    &mut root_storage,
                    &mut child_storages,
                    non_flat_mask,
                    tremble,
                    strat_w,
                    pos_disc,
                    neg_disc,
                    false,
                    None,
                    None,
                );
            }
        } else {
            for seat in 0..3 {
                if surface.flat[seat] {
                    continue;
                }
                let _ = run_pass(
                    &mut root_storage,
                    &mut child_storages,
                    1u8 << seat,
                    tremble,
                    strat_w,
                    pos_disc,
                    neg_disc,
                    false,
                    None,
                    None,
                );
            }
        }
        iters_executed = iter;
        if iter >= 16 {
            if let Some(lim_ms) = max_elapsed_ms {
                if pass_start.elapsed().as_millis() as u64 >= lim_ms {
                    break;
                }
            }
        }
    }

    // Exact evaluation of average strategy profile + exact per-seat Best Response (`NashConv_max`)!
    let mut street_decisions = Vec::new();
    let raw_cfv_norm = run_pass(
        &mut root_storage,
        &mut child_storages,
        0,
        0.0,
        0.0,
        1.0,
        1.0,
        true,
        None,
        if export_street_nodes {
            Some(&mut street_decisions)
        } else {
            None
        },
    );

    let mut opp_mass_raw = [Vec::new(), Vec::new(), Vec::new()];
    eval_2opp_disj_board_raw(
        &tree.root_combos,
        &tree.root_live_cards,
        root_reach,
        &mut opp_mass_raw,
    );

    let mut cond_ev_norm = [vec![0.0; n_root], vec![0.0; n_root], vec![0.0; n_root]];
    let mut range_ev_norm = [0.0f64; 3];
    let mut z3_seat = [0.0f64; 3];
    for p in 0..3 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for i in 0..n_root {
            let m = opp_mass_raw[p][i];
            if m > 1e-18 {
                cond_ev_norm[p][i] = raw_cfv_norm[p][i] / m;
            }
            let r = root_reach[p][i];
            if r > 0.0 {
                num += r * raw_cfv_norm[p][i];
                den += r * m;
            }
        }
        z3_seat[p] = den;
        if den > 1e-18 {
            range_ev_norm[p] = num / den;
        }
    }

    let mut nash_gap_seat = [0.0f64; 3];
    for seat in 0..3 {
        if surface.flat[seat] || z3_seat[seat] <= 1e-18 {
            continue;
        }
        let br_vals = run_pass(
            &mut root_storage,
            &mut child_storages,
            0,
            0.0,
            0.0,
            1.0,
            1.0,
            true,
            Some(seat),
            None,
        );
        let mut br_num = 0.0f64;
        for i in 0..n_root {
            if root_reach[seat][i] > 0.0 {
                br_num += root_reach[seat][i] * br_vals[seat][i];
            }
        }
        let br_ev = br_num / z3_seat[seat];
        nash_gap_seat[seat] = (br_ev - range_ev_norm[seat]).max(0.0);
    }
    let nash_conv_max = (0..3)
        .filter(|&p| !surface.flat[p])
        .map(|p| nash_gap_seat[p])
        .fold(0.0f64, f64::max);
    let nash_conv_sum = nash_gap_seat[0] + nash_gap_seat[1] + nash_gap_seat[2];

    let root_avg_strategy = match &tree.root_street_tree.nodes[0].kind {
        MwNodeKind::Decision { seat, actions, .. } => {
            let n_acts = actions.len();
            let act_ids = &root_active[*seat];
            let k = act_ids.len();
            let mut probs = vec![0.0f64; n_acts * k];
            avg_strat_for_node(&root_storage.strat_sum[0], n_acts, k, &mut probs);
            let mut full = vec![vec![0.0f64; n_root]; n_acts];
            for a in 0..n_acts {
                for (li, &ci) in act_ids.iter().enumerate() {
                    full[a][ci] = probs[a * k + li];
                }
            }
            full
        }
        _ => Vec::new(),
    };

    Ok(MultiwayCfrSolution {
        cond_ev_norm,
        raw_cfv_norm,
        opp_mass_raw,
        range_ev_norm,
        nash_gap_seat,
        nash_conv_max,
        nash_conv_sum,
        iterations_run: iters_executed,
        root_avg_strategy,
        street_decisions,
    })
}

/// 100% Neural-Free 3-Street Exact Postflop Oracle (`Flop -> K_T Stratified Turns -> ALL 48 Rivers`)
/// for Gate `M4` non-circular EQR calibration!
///
/// Uses exact Convention B weights (`ht_w_div_43` summing to `49/43` across `turns`, exact `1/42.0`
/// across ALL 48 Rivers), exact frozen-`r_f` HU Turn+River when a player folds on the Flop or Turn,
/// and deterministic alternating `P0 -> P1 -> P2` DCFR+ across all 3 streets jointly.
/// Returns raw unnormalized Convention-B Flop CFVs `[raw_cfv[0..3]]` over `board_combos_and_live(flop_board)`.
pub fn solve_flop_exact_3street_oracle(
    flop_board: &Board,
    surface: &MultiwayUtilitySurface3,
    payoff: &MultiwayPayoffModel<'_>,
    root_reach: &[&[f64]; 3],
    turns: &[(Card, f64)],
    iterations: usize,
) -> Result<[Vec<f64>; 3], String> {
    if flop_board.cards().len() != 3 {
        return Err(format!(
            "solve_flop_exact_3street_oracle requires 3-card flop, got {}",
            flop_board.cards().len()
        ));
    }
    let flop_cfg = MultiwayTreeConfig {
        bet_fracs_flop: vec![0.50],
        raise_fracs_flop: vec![],
        max_raises_flop: 1,
        bet_fracs_turn: vec![0.66],
        raise_fracs_turn: vec![],
        max_raises_turn: 1,
        bet_fracs_river: vec![0.66],
        raise_fracs_river: vec![],
        max_raises_river: 1,
        allin_spr_threshold: 1.5,
        allin_snap_frac: 0.50,
        expand_next_street: false,
        flop_allin_runouts: 48,
    };
    let turn_cfg = MultiwayTreeConfig {
        expand_next_street: true,
        ..flop_cfg.clone()
    };
    let flop_tree = MultiwayGameTree::build(flop_board, &flop_cfg, payoff, 0)?;
    let n_root = flop_tree.root_combos.len();
    let deck = Card::deck();

    let mut root_active: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for p in 0..3 {
        for i in 0..n_root {
            if root_reach[p][i] > 0.0 {
                root_active[p].push(i);
            }
        }
    }
    let root_counts = [root_active[0].len(), root_active[1].len(), root_active[2].len()];
    let mut flop_storage = StreetStorage::new(&flop_tree.root_street_tree, root_counts);

    // Precompute Turn boards + ALL 48 River boards ONCE (shared across all Flop-End leaves!).
    struct TurnEnv {
        ht_w: f64,
        combos: Vec<(u8, u8)>,
        live_cards: Vec<usize>,
        flop_to_turn: Vec<u16>,
        active_idx: [Vec<usize>; 3],
        rivers: Vec<RiverEnv>,
    }
    struct RiverEnv {
        prep: Arc<PreparedTerminalBoard>,
        live_cards: Vec<usize>,
        combos_ab: Vec<(u8, u8)>,
        pre_tiers: PrecomputedRiverTiers,
        turn_to_river: Vec<u16>,
        active_idx: [Vec<usize>; 3],
        active_mask: [Vec<bool>; 3],
    }

    let mut turn_envs = Vec::with_capacity(turns.len());
    for &(t_card, ht_w) in turns {
        let mut cards4 = flop_board.cards().to_vec();
        cards4.push(t_card);
        let b4 = Board::new(cards4)?;
        let (combos4, live4) = board_combos_and_live(&b4);
        let t_ci = t_card.index() as u8;
        let mut map4 = std::collections::HashMap::with_capacity(combos4.len());
        for (i4, &ab) in combos4.iter().enumerate() {
            map4.insert(ab, i4 as u16);
        }
        let mut f2t = vec![u16::MAX; n_root];
        let mut act4 = [Vec::new(), Vec::new(), Vec::new()];
        for (i3, &(a, b)) in flop_tree.root_combos.iter().enumerate() {
            if a != t_ci && b != t_ci {
                if let Some(&i4) = map4.get(&(a, b)) {
                    f2t[i3] = i4;
                }
            }
        }
        for p in 0..3 {
            for &i3 in &root_active[p] {
                let i4 = f2t[i3];
                if i4 != u16::MAX {
                    act4[p].push(i4 as usize);
                }
            }
        }

        let mut rivers = Vec::with_capacity(live4.len());
        for &r_ci in &live4 {
            let mut cards5 = b4.cards().to_vec();
            cards5.push(deck[r_ci]);
            let b5 = Board::new(cards5)?;
            let prep = PreparedTerminalBoard::cached(&b5)?;
            let (_, live5) = board_combos_and_live(&b5);
            let nc = prep.combos().len();
            let ab5: Vec<(u8, u8)> = prep
                .combos()
                .iter()
                .map(|c| (c.first.index() as u8, c.second.index() as u8))
                .collect();
            let mut t2r = vec![u16::MAX; combos4.len()];
            for (i4, &(a, b)) in combos4.iter().enumerate() {
                if a as usize != r_ci && b as usize != r_ci {
                    if let Some(si) = prep.combo_index(deck[a as usize], deck[b as usize]) {
                        t2r[i4] = si as u16;
                    }
                }
            }
            let mut act5 = [Vec::new(), Vec::new(), Vec::new()];
            let mut mk5 = [vec![false; nc], vec![false; nc], vec![false; nc]];
            let mut union_mk = vec![false; nc];
            for p in 0..3 {
                for &i4 in &act4[p] {
                    let si = t2r[i4];
                    if si != u16::MAX {
                        let su = si as usize;
                        act5[p].push(su);
                        mk5[p][su] = true;
                        union_mk[su] = true;
                    }
                }
            }
            let pt5 = PrecomputedRiverTiers::build(&prep, Some(&union_mk));
            rivers.push(RiverEnv {
                prep,
                live_cards: live5,
                combos_ab: ab5,
                pre_tiers: pt5,
                turn_to_river: t2r,
                active_idx: act5,
                active_mask: mk5,
            });
        }
        turn_envs.push(TurnEnv {
            ht_w,
            combos: combos4,
            live_cards: live4,
            flop_to_turn: f2t,
            active_idx: act4,
            rivers,
        });
    }

    // Build Turn+River templates and persistent storages for each Flop-End leaf!
    struct FlopLeafSubgame {
        turn_tree: MwStreetTree,
        river_templates: Vec<MwStreetTree>,
        turn_storages: Vec<StreetStorage>,
        river_storages: Vec<Vec<Vec<StreetStorage>>>, // [t][branch][r]
    }
    let n_nodes = flop_tree.root_street_tree.nodes.len();
    let mut subgames: Vec<Option<FlopLeafSubgame>> = (0..n_nodes).map(|_| None).collect();
    for nid in 0..n_nodes {
        let init_pair = match &flop_tree.root_street_tree.nodes[nid].kind {
            MwNodeKind::Leaf(MwLeafKind::ExternalHuFlopEnd {
                folded,
                extra_commits,
                ..
            }) => Some((1u8 << *folded, 0u8, *extra_commits)),
            MwNodeKind::Leaf(MwLeafKind::External3WayFlopEnd {
                allin_mask,
                extra_commits,
                ..
            }) => Some((0u8, *allin_mask, *extra_commits)),
            _ => None,
        };
        if let Some((f_mask, a_mask, ex_c)) = init_pair {
            let mut a_m = a_mask;
            for p in 0..3 {
                if surface.stacks[p] <= ex_c[p] {
                    a_m |= 1u8 << p;
                }
            }
            let st4 = StreetBuildState {
                street_len: 4,
                next_seat: 0,
                extra_commits: ex_c,
                street_bets: [0; 3],
                highest_bet: 0,
                last_full_raise_bet: 0,
                last_full_raise_inc: 1,
                cannot_reopen_mask: 0,
                folded_mask: f_mask,
                allin_mask: a_m,
                acted_mask: 0,
                num_raises: 0,
            };
            let mut t_nodes = Vec::new();
            let mut r_tmpls = Vec::new();
            build_street_node(&mut t_nodes, &mut r_tmpls, &turn_cfg, payoff, st4);
            let turn_tree = MwStreetTree { nodes: t_nodes };
            let mut t_st = Vec::with_capacity(turn_envs.len());
            let mut r_st = Vec::with_capacity(turn_envs.len());
            for te in &turn_envs {
                let cnt4 = [te.active_idx[0].len(), te.active_idx[1].len(), te.active_idx[2].len()];
                t_st.push(StreetStorage::new(&turn_tree, cnt4));
                let mut per_b = Vec::with_capacity(r_tmpls.len());
                for rt in &r_tmpls {
                    let mut per_r = Vec::with_capacity(te.rivers.len());
                    for re in &te.rivers {
                        let cnt5 = [re.active_idx[0].len(), re.active_idx[1].len(), re.active_idx[2].len()];
                        per_r.push(StreetStorage::new(rt, cnt5));
                    }
                    per_b.push(per_r);
                }
                r_st.push(per_b);
            }
            subgames[nid] = Some(FlopLeafSubgame {
                turn_tree,
                river_templates: r_tmpls,
                turn_storages: t_st,
                river_storages: r_st,
            });
        }
    }

    // Precompute sampled Flop RunoutAllIn metadata
    let allin_pre_tiers: Vec<PrecomputedRiverTiers> = flop_tree
        .allin_river_boards
        .iter()
        .map(|(prep, _, lut, _)| {
            let nc = prep.combos().len();
            let mut union_mk = vec![false; nc];
            for p in 0..3 {
                for &ri in &root_active[p] {
                    let si = lut[ri];
                    if si != u16::MAX {
                        union_mk[si as usize] = true;
                    }
                }
            }
            PrecomputedRiverTiers::build(prep, Some(&union_mk))
        })
        .collect();
    let allin_meta: Vec<(Vec<(u8, u8)>, [Vec<usize>; 3])> = flop_tree
        .allin_river_boards
        .iter()
        .map(|(prep, _, lut, _)| {
            let ab: Vec<(u8, u8)> = prep
                .combos()
                .iter()
                .map(|c| (c.first.index() as u8, c.second.index() as u8))
                .collect();
            let mut act = [Vec::new(), Vec::new(), Vec::new()];
            for p in 0..3 {
                for &ri in &root_active[p] {
                    let si = lut[ri];
                    if si != u16::MAX {
                        act[p].push(si as usize);
                    }
                }
            }
            (ab, act)
        })
        .collect();

    let run_3street_pass = |fl_st: &mut StreetStorage,
                            subs: &mut [Option<FlopLeafSubgame>],
                            update_mask: u8,
                            tremble: f64,
                            strat_w: f64,
                            pos_disc: f64,
                            neg_disc: f64,
                            use_avg_strat: bool|
     -> [Vec<f64>; 3] {
        let root_tree = &flop_tree.root_street_tree;
        let single_upd = if update_mask.count_ones() == 1 {
            Some(update_mask.trailing_zeros() as usize)
        } else {
            None
        };
        let seat_range = match single_upd {
            Some(s) => s..(s + 1),
            None => 0..3,
        };
        let mut node_reaches: Vec<[Vec<f64>; 3]> =
            vec![[Vec::new(), Vec::new(), Vec::new()]; n_nodes];
        let mut node_probs: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
        node_reaches[0] = [
            root_reach[0].to_vec(),
            root_reach[1].to_vec(),
            root_reach[2].to_vec(),
        ];

        for nid in 0..n_nodes {
            if let MwNodeKind::Decision {
                seat,
                actions,
                children,
            } = &root_tree.nodes[nid].kind
            {
                let seat = *seat;
                let n_acts = actions.len();
                let act_ids = &root_active[seat];
                let k = act_ids.len();
                let mut probs = vec![0.0f64; n_acts * k];
                if use_avg_strat {
                    avg_strat_for_node(&fl_st.strat_sum[nid], n_acts, k, &mut probs);
                } else {
                    current_strat_for_node(&fl_st.regrets[nid], n_acts, k, tremble, &mut probs);
                }
                if !use_avg_strat && (update_mask & (1u8 << seat)) != 0 && strat_w > 0.0 {
                    let mut clean_p = vec![0.0f64; n_acts * k];
                    current_strat_for_node(&fl_st.regrets[nid], n_acts, k, 0.0, &mut clean_p);
                    let ssum = &mut fl_st.strat_sum[nid];
                    let r_seat = &node_reaches[nid][seat];
                    for a in 0..n_acts {
                        let row = a * k;
                        for (li, &ci) in act_ids.iter().enumerate() {
                            ssum[row + li] += strat_w * r_seat[ci] * clean_p[row + li];
                        }
                    }
                }
                for (a, &cid) in children.iter().enumerate() {
                    let mut child_r = [
                        node_reaches[nid][0].clone(),
                        node_reaches[nid][1].clone(),
                        node_reaches[nid][2].clone(),
                    ];
                    let row = a * k;
                    for (li, &ci) in act_ids.iter().enumerate() {
                        child_r[seat][ci] *= probs[row + li];
                    }
                    node_reaches[cid] = child_r;
                }
                node_probs[nid] = probs;
            }
        }

        let mut node_vals: Vec<[Vec<f64>; 3]> =
            vec![[Vec::new(), Vec::new(), Vec::new()]; n_nodes];
        let mut tmp_mass = [Vec::new(), Vec::new(), Vec::new()];

        for nid in (0..n_nodes).rev() {
            match &root_tree.nodes[nid].kind {
                MwNodeKind::Leaf(MwLeafKind::FoldOut { u_norm, .. }) => {
                    let nr = &node_reaches[nid];
                    eval_2opp_disj_board_raw_ex(
                        &flop_tree.root_combos,
                        &flop_tree.root_live_cards,
                        &[&nr[0], &nr[1], &nr[2]],
                        single_upd,
                        Some(&root_active),
                        &mut tmp_mass,
                    );
                    let mut v = [Vec::new(), Vec::new(), Vec::new()];
                    for p in seat_range.clone() {
                        v[p] = vec![0.0; n_root];
                        let up = u_norm[p];
                        if up != 0.0 {
                            for &i in &root_active[p] {
                                v[p][i] = tmp_mass[p][i] * up;
                            }
                        }
                    }
                    node_vals[nid] = v;
                }
                MwNodeKind::Leaf(MwLeafKind::RunoutAllIn {
                    live_mask,
                    u_outcomes_3,
                    hu_seats,
                    u_a_wins,
                    u_b_wins,
                    u_tie,
                    ..
                }) => {
                    let nr = &node_reaches[nid];
                    let mut acc = [Vec::new(), Vec::new(), Vec::new()];
                    let mut acc_d = [Vec::new(), Vec::new(), Vec::new()];
                    for p in seat_range.clone() {
                        acc[p] = vec![0.0; n_root];
                        acc_d[p] = vec![0.0; n_root];
                    }
                    for (bi, (prep, lc5, lut, _)) in flop_tree.allin_river_boards.iter().enumerate() {
                        let nc = prep.combos().len();
                        let mut sub_r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                        let mut sub_mk = [vec![false; nc], vec![false; nc], vec![false; nc]];
                        for p in 0..3 {
                            for &i in &root_active[p] {
                                let si = lut[i];
                                if si != u16::MAX {
                                    sub_r[p][si as usize] = nr[p][i];
                                    sub_mk[p][si as usize] = true;
                                }
                            }
                        }
                        let mut sub_cfv = [Vec::new(), Vec::new(), Vec::new()];
                        if *live_mask == 0b111 {
                            eval_3way_river_showdown_exact_ex(
                                prep,
                                lc5,
                                &[&sub_r[0], &sub_r[1], &sub_r[2]],
                                u_outcomes_3,
                                single_upd,
                                Some(&sub_mk),
                                Some(&allin_pre_tiers[bi]),
                                &mut sub_cfv,
                            );
                        } else {
                            eval_hu_river_with_folded_3rd_exact_ex(
                                prep,
                                lc5,
                                &[&sub_r[0], &sub_r[1], &sub_r[2]],
                                hu_seats.0,
                                hu_seats.1,
                                hu_seats.2,
                                *u_a_wins,
                                *u_b_wins,
                                *u_tie,
                                single_upd,
                                Some(&sub_mk),
                                Some(&allin_pre_tiers[bi]),
                                &mut sub_cfv,
                            );
                        }
                        let mut sub_den = [Vec::new(), Vec::new(), Vec::new()];
                        eval_2opp_disj_board_raw_ex(
                            &allin_meta[bi].0,
                            lc5,
                            &[&sub_r[0], &sub_r[1], &sub_r[2]],
                            single_upd,
                            Some(&allin_meta[bi].1),
                            &mut sub_den,
                        );
                        for p in seat_range.clone() {
                            for &i in &root_active[p] {
                                let si = lut[i];
                                if si != u16::MAX {
                                    let su = si as usize;
                                    acc[p][i] += sub_cfv[p][su];
                                    acc_d[p][i] += sub_den[p][su];
                                }
                            }
                        }
                    }
                    eval_2opp_disj_board_raw_ex(
                        &flop_tree.root_combos,
                        &flop_tree.root_live_cards,
                        &[&nr[0], &nr[1], &nr[2]],
                        single_upd,
                        Some(&root_active),
                        &mut tmp_mass,
                    );
                    for p in seat_range.clone() {
                        for &i in &root_active[p] {
                            let d = acc_d[p][i];
                            acc[p][i] = if d > 1e-18 {
                                tmp_mass[p][i] * (acc[p][i] / d)
                            } else {
                                0.0
                            };
                        }
                    }
                    node_vals[nid] = acc;
                }
                MwNodeKind::Leaf(MwLeafKind::ExternalHuFlopEnd { .. })
                | MwNodeKind::Leaf(MwLeafKind::External3WayFlopEnd { .. }) => {
                    let sub = subs[nid].as_mut().unwrap();
                    let nr = &node_reaches[nid];
                    let mut v_fl = [Vec::new(), Vec::new(), Vec::new()];
                    for p in seat_range.clone() {
                        v_fl[p] = vec![0.0; n_root];
                    }
                    let n_zero = (0..3)
                        .filter(|&p| root_active[p].iter().all(|&i| nr[p][i] <= 1e-18))
                        .count();
                    if n_zero >= 2 {
                        node_vals[nid] = v_fl;
                        continue;
                    }
                    let tn_cnt = sub.turn_tree.nodes.len();
                    let per_turn_vals: Vec<(usize, [Vec<f64>; 3])> = turn_envs
                        .par_iter()
                        .enumerate()
                        .zip(sub.turn_storages.par_iter_mut())
                        .zip(sub.river_storages.par_iter_mut())
                        .map(|(((ti, te), tst), r_st_turn)| {
                            let n4 = te.combos.len();
                            let mut r4_root = [vec![0.0; n4], vec![0.0; n4], vec![0.0; n4]];
                            for p in 0..3 {
                                for &i3 in &root_active[p] {
                                    let i4 = te.flop_to_turn[i3];
                                    if i4 != u16::MAX {
                                        r4_root[p][i4 as usize] = nr[p][i3];
                                    }
                                }
                            }
                            let mut t_reaches: Vec<[Vec<f64>; 3]> =
                                vec![[Vec::new(), Vec::new(), Vec::new()]; tn_cnt];
                            let mut t_probs: Vec<Vec<f64>> = vec![Vec::new(); tn_cnt];
                            t_reaches[0] = r4_root;
                            for tnid in 0..tn_cnt {
                                if let MwNodeKind::Decision {
                                    seat,
                                    actions,
                                    children,
                                } = &sub.turn_tree.nodes[tnid].kind
                                {
                                    let seat = *seat;
                                    let na = actions.len();
                                    let aids = &te.active_idx[seat];
                                    let k = aids.len();
                                    let mut pr = vec![0.0f64; na * k];
                                    if use_avg_strat {
                                        avg_strat_for_node(&tst.strat_sum[tnid], na, k, &mut pr);
                                    } else {
                                        current_strat_for_node(
                                            &tst.regrets[tnid],
                                            na,
                                            k,
                                            tremble,
                                            &mut pr,
                                        );
                                    }
                                    if !use_avg_strat
                                        && (update_mask & (1u8 << seat)) != 0
                                        && strat_w > 0.0
                                    {
                                        let mut cp = vec![0.0f64; na * k];
                                        current_strat_for_node(
                                            &tst.regrets[tnid],
                                            na,
                                            k,
                                            0.0,
                                            &mut cp,
                                        );
                                        let ssum = &mut tst.strat_sum[tnid];
                                        let rs = &t_reaches[tnid][seat];
                                        for a in 0..na {
                                            let row = a * k;
                                            for (li, &ci) in aids.iter().enumerate() {
                                                ssum[row + li] +=
                                                    strat_w * rs[ci] * cp[row + li];
                                            }
                                        }
                                    }
                                    for (a, &cid) in children.iter().enumerate() {
                                        let mut cr = [
                                            t_reaches[tnid][0].clone(),
                                            t_reaches[tnid][1].clone(),
                                            t_reaches[tnid][2].clone(),
                                        ];
                                        let row = a * k;
                                        for (li, &ci) in aids.iter().enumerate() {
                                            cr[seat][ci] *= pr[row + li];
                                        }
                                        t_reaches[cid] = cr;
                                    }
                                    t_probs[tnid] = pr;
                                }
                            }

                            let mut t_vals: Vec<[Vec<f64>; 3]> =
                                vec![[Vec::new(), Vec::new(), Vec::new()]; tn_cnt];
                            let mut t_mass = [Vec::new(), Vec::new(), Vec::new()];
                            for tnid in (0..tn_cnt).rev() {
                                match &sub.turn_tree.nodes[tnid].kind {
                                    MwNodeKind::Leaf(MwLeafKind::FoldOut { u_norm, .. }) => {
                                        let tr = &t_reaches[tnid];
                                        eval_2opp_disj_board_raw_ex(
                                            &te.combos,
                                            &te.live_cards,
                                            &[&tr[0], &tr[1], &tr[2]],
                                            single_upd,
                                            Some(&te.active_idx),
                                            &mut t_mass,
                                        );
                                        let mut tv = [Vec::new(), Vec::new(), Vec::new()];
                                        for p in seat_range.clone() {
                                            tv[p] = vec![0.0; n4];
                                            let up = u_norm[p];
                                            if up != 0.0 {
                                                for &i4 in &te.active_idx[p] {
                                                    tv[p][i4] = t_mass[p][i4] * up;
                                                }
                                            }
                                        }
                                        t_vals[tnid] = tv;
                                    }
                                    MwNodeKind::Leaf(MwLeafKind::RunoutAllIn {
                                        live_mask,
                                        u_outcomes_3,
                                        hu_seats,
                                        u_a_wins,
                                        u_b_wins,
                                        u_tie,
                                        ..
                                    }) => {
                                        let tr = &t_reaches[tnid];
                                        let w5 = 1.0 / 42.0;
                                        let river_vals: Vec<[Vec<f64>; 3]> = te
                                            .rivers
                                            .par_iter()
                                            .map(|re| {
                                                let nc = re.prep.combos().len();
                                                let mut sr5 =
                                                    [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                                                for p in 0..3 {
                                                    for &i4 in &te.active_idx[p] {
                                                        let si = re.turn_to_river[i4];
                                                        if si != u16::MAX {
                                                            sr5[p][si as usize] = tr[p][i4];
                                                        }
                                                    }
                                                }
                                                let mut scfv = [Vec::new(), Vec::new(), Vec::new()];
                                                if *live_mask == 0b111 {
                                                    eval_3way_river_showdown_exact_ex(
                                                        &re.prep,
                                                        &re.live_cards,
                                                        &[&sr5[0], &sr5[1], &sr5[2]],
                                                        u_outcomes_3,
                                                        single_upd,
                                                        Some(&re.active_mask),
                                                        Some(&re.pre_tiers),
                                                        &mut scfv,
                                                    );
                                                } else {
                                                    eval_hu_river_with_folded_3rd_exact_ex(
                                                        &re.prep,
                                                        &re.live_cards,
                                                        &[&sr5[0], &sr5[1], &sr5[2]],
                                                        hu_seats.0,
                                                        hu_seats.1,
                                                        hu_seats.2,
                                                        *u_a_wins,
                                                        *u_b_wins,
                                                        *u_tie,
                                                        single_upd,
                                                        Some(&re.active_mask),
                                                        Some(&re.pre_tiers),
                                                        &mut scfv,
                                                    );
                                                }
                                                scfv
                                            })
                                            .collect();
                                        let mut tv = [Vec::new(), Vec::new(), Vec::new()];
                                        for p in seat_range.clone() {
                                            tv[p] = vec![0.0; n4];
                                        }
                                        for (re, scfv) in te.rivers.iter().zip(river_vals.iter()) {
                                            for p in seat_range.clone() {
                                                for &i4 in &te.active_idx[p] {
                                                    let si = re.turn_to_river[i4];
                                                    if si != u16::MAX {
                                                        tv[p][i4] += w5 * scfv[p][si as usize];
                                                    }
                                                }
                                            }
                                        }
                                        t_vals[tnid] = tv;
                                    }
                                    MwNodeKind::Chance { branch_id } => {
                                        let b_id = *branch_id;
                                        let rt = &sub.river_templates[b_id];
                                        let tr = &t_reaches[tnid];
                                        let mut tv = [Vec::new(), Vec::new(), Vec::new()];
                                        for p in seat_range.clone() {
                                            tv[p] = vec![0.0; n4];
                                        }
                                        let tz = (0..3)
                                            .filter(|&p| {
                                                te.active_idx[p]
                                                    .iter()
                                                    .all(|&i4| tr[p][i4] <= 1e-18)
                                            })
                                            .count();
                                        if tz >= 2 {
                                            t_vals[tnid] = tv;
                                            continue;
                                        }
                                        let w5 = 1.0 / 42.0;
                                        let river_vals: Vec<[Vec<f64>; 3]> = te
                                            .rivers
                                            .par_iter()
                                            .zip(r_st_turn[b_id].par_iter_mut())
                                            .map(|(re, r_st)| {
                                                let nc = re.prep.combos().len();
                                                let mut sr5 =
                                                    [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                                                for p in 0..3 {
                                                    for &i4 in &te.active_idx[p] {
                                                        let si = re.turn_to_river[i4];
                                                        if si != u16::MAX {
                                                            sr5[p][si as usize] = tr[p][i4];
                                                        }
                                                    }
                                                }
                                                traverse_river_street(
                                                    rt,
                                                    r_st,
                                                    &re.prep,
                                                    &re.pre_tiers,
                                                    &re.live_cards,
                                                    &re.combos_ab,
                                                    &re.active_idx,
                                                    &re.active_mask,
                                                    &sr5,
                                                    update_mask,
                                                    tremble,
                                                    strat_w,
                                                    pos_disc,
                                                    neg_disc,
                                                    use_avg_strat,
                                                    None,
                                                )
                                            })
                                            .collect();
                                        for (re, rv) in te.rivers.iter().zip(river_vals.iter()) {
                                            for p in seat_range.clone() {
                                                for &i4 in &te.active_idx[p] {
                                                    let si = re.turn_to_river[i4];
                                                    if si != u16::MAX {
                                                        tv[p][i4] += w5 * rv[p][si as usize];
                                                    }
                                                }
                                            }
                                        }
                                        t_vals[tnid] = tv;
                                    }
                                    MwNodeKind::Decision {
                                        seat,
                                        actions,
                                        children,
                                    } => {
                                        let seat = *seat;
                                        let na = actions.len();
                                        let aids = &te.active_idx[seat];
                                        let k = aids.len();
                                        let pr = &t_probs[tnid];
                                        let mut tv = [Vec::new(), Vec::new(), Vec::new()];
                                        for p in seat_range.clone() {
                                            tv[p] = vec![0.0; n4];
                                        }
                                        for p in seat_range.clone() {
                                            if p == seat {
                                                continue;
                                            }
                                            for &cid in children {
                                                let cv = &t_vals[cid][p];
                                                for &i4 in &te.active_idx[p] {
                                                    tv[p][i4] += cv[i4];
                                                }
                                            }
                                        }
                                        if single_upd.is_none() || single_upd == Some(seat) {
                                            for (a, &cid) in children.iter().enumerate() {
                                                let row = a * k;
                                                let cv = &t_vals[cid][seat];
                                                for (li, &ci) in aids.iter().enumerate() {
                                                    tv[seat][ci] += pr[row + li] * cv[ci];
                                                }
                                            }
                                            if !use_avg_strat
                                                && (update_mask & (1u8 << seat)) != 0
                                            {
                                                let regs = &mut tst.regrets[tnid];
                                                let mut cp = vec![0.0f64; na * k];
                                                current_strat_for_node(regs, na, k, 0.0, &mut cp);
                                                let mut clean_v = vec![0.0f64; k];
                                                for (a, &cid) in children.iter().enumerate() {
                                                    let row = a * k;
                                                    let cv = &t_vals[cid][seat];
                                                    for (li, &ci) in aids.iter().enumerate() {
                                                        clean_v[li] += cp[row + li] * cv[ci];
                                                    }
                                                }
                                                for (a, &cid) in children.iter().enumerate() {
                                                    let row = a * k;
                                                    let cv = &t_vals[cid][seat];
                                                    for (li, &ci) in aids.iter().enumerate() {
                                                        let ro = regs[row + li];
                                                        let rd = if ro >= 0.0 {
                                                            ro * pos_disc
                                                        } else {
                                                            ro * neg_disc
                                                        };
                                                        regs[row + li] =
                                                            (rd + (cv[ci] - clean_v[li])).max(0.0);
                                                    }
                                                }
                                            }
                                        }
                                        t_vals[tnid] = tv;
                                    }
                                    _ => {}
                                }
                            }
                            (ti, std::mem::take(&mut t_vals[0]))
                        })
                        .collect();

                    // Accumulate all Turns deterministically into Flop-End leaf with exact Horvitz-Thompson weights!
                    for (ti, tv0) in per_turn_vals {
                        let te = &turn_envs[ti];
                        for p in seat_range.clone() {
                            for &i3 in &root_active[p] {
                                let i4 = te.flop_to_turn[i3];
                                if i4 != u16::MAX {
                                    v_fl[p][i3] += te.ht_w * tv0[p][i4 as usize];
                                }
                            }
                        }
                    }
                    node_vals[nid] = v_fl;
                }
                MwNodeKind::Decision {
                    seat,
                    actions,
                    children,
                } => {
                    let seat = *seat;
                    let na = actions.len();
                    let aids = &root_active[seat];
                    let k = aids.len();
                    let pr = &node_probs[nid];
                    let mut v = [Vec::new(), Vec::new(), Vec::new()];
                    for p in seat_range.clone() {
                        v[p] = vec![0.0; n_root];
                    }
                    for p in seat_range.clone() {
                        if p == seat {
                            continue;
                        }
                        for &cid in children {
                            let cv = &node_vals[cid][p];
                            for &i in &root_active[p] {
                                v[p][i] += cv[i];
                            }
                        }
                    }
                    if single_upd.is_none() || single_upd == Some(seat) {
                        for (a, &cid) in children.iter().enumerate() {
                            let row = a * k;
                            let cv = &node_vals[cid][seat];
                            for (li, &ci) in aids.iter().enumerate() {
                                v[seat][ci] += pr[row + li] * cv[ci];
                            }
                        }
                        if !use_avg_strat && (update_mask & (1u8 << seat)) != 0 {
                            let regs = &mut fl_st.regrets[nid];
                            let mut cp = vec![0.0f64; na * k];
                            current_strat_for_node(regs, na, k, 0.0, &mut cp);
                            let mut clean_v = vec![0.0f64; k];
                            for (a, &cid) in children.iter().enumerate() {
                                let row = a * k;
                                let cv = &node_vals[cid][seat];
                                for (li, &ci) in aids.iter().enumerate() {
                                    clean_v[li] += cp[row + li] * cv[ci];
                                }
                            }
                            for (a, &cid) in children.iter().enumerate() {
                                let row = a * k;
                                let cv = &node_vals[cid][seat];
                                for (li, &ci) in aids.iter().enumerate() {
                                    let ro = regs[row + li];
                                    let rd = if ro >= 0.0 {
                                        ro * pos_disc
                                    } else {
                                        ro * neg_disc
                                    };
                                    regs[row + li] = (rd + (cv[ci] - clean_v[li])).max(0.0);
                                }
                            }
                        }
                    }
                    node_vals[nid] = v;
                }
                _ => {}
            }
        }
        std::mem::take(&mut node_vals[0])
    };

    let iters = iterations.max(1);
    let half = iters / 2;
    let non_flat_mask: u8 = (0..3u8).fold(0u8, |m, s| {
        if surface.flat[s as usize] { m } else { m | (1u8 << s) }
    });
    for iter in 1..=iters {
        let t = iter as f64;
        let pos_disc = t.powf(1.5) / (t.powf(1.5) + 1.0);
        let strat_w = t.powf(2.5);
        let tremble = if iter <= half {
            0.02 / (1.0 + 0.15 * t)
        } else {
            0.0
        };
        if non_flat_mask != 0 {
            let _ = run_3street_pass(
                &mut flop_storage,
                &mut subgames,
                non_flat_mask,
                tremble,
                strat_w,
                pos_disc,
                0.0,
                false,
            );
        }
    }

    Ok(run_3street_pass(
        &mut flop_storage,
        &mut subgames,
        0,
        0.0,
        0.0,
        1.0,
        1.0,
        true,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::icm::malmuth_harville_equities;
    use std::str::FromStr;

    fn parse_board(s: &str) -> Board {
        let cards: Vec<Card> = s
            .split_whitespace()
            .map(|t| Card::from_str(t).unwrap())
            .collect();
        Board::new(cards).unwrap()
    }

    fn outcome_from_u64(s0: u64, s1: u64, s2: u64) -> usize {
        use std::cmp::Ordering::*;
        match (s0.cmp(&s1), s0.cmp(&s2), s1.cmp(&s2)) {
            (Greater, Greater, Greater) => 0,
            (Greater, Greater, Less) => 1,
            (Less, Greater, Greater) => 2,
            (Less, Less, Greater) => 3,
            (Greater, Less, Less) => 4,
            (Less, Less, Less) => 5,
            (Equal, Greater, Greater) => 6,
            (Greater, Equal, Less) => 7,
            (Less, Less, Equal) => 8,
            (Greater, Greater, Equal) => 9,
            (Less, Equal, Greater) => 10,
            (Equal, Less, Less) => 11,
            (Equal, Equal, Equal) => 12,
            _ => unreachable!(),
        }
    }

    #[test]
    fn gate_m1_3way_river_showdown_parity_vs_brute_force_o_k3() {
        // Test across diverse boards including tie-heavy straight/quads boards!
        let boards = [
            "As Ks Qs Js Ts", // Royal flush on board -> 100% 3-way tie!
            "7h 7d 7c 7s 2d", // Quads on board -> heavy kicker ties!
            "Ah Kd 9s 6c 2h", // Rainbow dry
            "Ts 9s 8s 7d 6c", // Straight + flush heavy
            "Qs Qh 8d 8c 4s", // Double-paired board
        ];
        let payouts = [50.0, 30.0, 20.0, 0.0];
        let other = [3000.0];
        let stacks = [1200u32, 3500, 5000];
        let pot = 600u32;
        let surf = MultiwayUtilitySurface3::from_icm(
            pot,
            stacks,
            &other,
            &payouts,
            MultiwayBountyJumps3::default(),
        )
        .unwrap();
        let payoff = MultiwayPayoffModel {
            surface: &surf,
            smooth_u: Box::new(|s| {
                let eq = malmuth_harville_equities(&[s[0], s[1], s[2], other[0]], &payouts).unwrap();
                [eq[0], eq[1], eq[2]]
            }),
            bounties: MultiwayBountyJumps3::default(),
        };
        let u13 = payoff.normalized_13_outcomes(stacks);
        let (ua, ub, ut) = payoff.normalized_hu_outcomes([1200, 1200, 0], 0, 1);

        for (bi, bstr) in boards.iter().enumerate() {
            let board = parse_board(bstr);
            let prep = PreparedTerminalBoard::new(&board).unwrap();
            let (_, live_cards) = board_combos_and_live(&board);
            let n = prep.combos().len();

            // Select ~70 sparse active combos per seat (so brute-force O(K^3) runs fast in test!).
            let mut r = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
            let mut act = [Vec::new(), Vec::new(), Vec::new()];
            for p in 0..3 {
                let mut seed = (bi as u64 + 1) * 10007 + (p as u64 + 1) * 7919;
                for i in 0..n {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if (seed >> 56) < 18 {
                        let w = ((seed >> 32) & 0xFFFF) as f64 / 65535.0 + 0.05;
                        r[p][i] = w;
                        act[p].push(i);
                    }
                }
            }

            // 1. Test 3-way showdown (`eval_3way_river_showdown_exact`) vs brute force!
            let mut fast = [Vec::new(), Vec::new(), Vec::new()];
            eval_3way_river_showdown_exact(&prep, &live_cards, &[&r[0], &r[1], &r[2]], &u13, &mut fast);

            let masks: Vec<u64> = prep
                .combos()
                .iter()
                .map(|c| (1u64 << c.first.index()) | (1u64 << c.second.index()))
                .collect();

            let mut max_rel_err_3w = 0.0f64;
            for p in 0..3 {
                let (q1, q2) = other_two_ordered(p);
                let check_ids: Vec<usize> = act[p]
                    .iter()
                    .copied()
                    .chain((0..n).step_by(53).take(20))
                    .collect();
                for ci in check_ids {
                    let mp = masks[ci];
                    let sp = prep.strength(ci);
                    let mut brute = 0.0f64;
                    let mut brute_abs_sum = 0.0f64;
                    for &c1 in &act[q1] {
                        let m1 = masks[c1];
                        if (mp & m1) != 0 {
                            continue;
                        }
                        let m01 = mp | m1;
                        let s1 = prep.strength(c1);
                        let w1 = r[q1][c1];
                        for &c2 in &act[q2] {
                            if (m01 & masks[c2]) != 0 {
                                continue;
                            }
                            let s2 = prep.strength(c2);
                            let mut st3 = [0u64; 3];
                            st3[p] = sp;
                            st3[q1] = s1;
                            st3[q2] = s2;
                            let o = outcome_from_u64(st3[0], st3[1], st3[2]);
                            let term = w1 * r[q2][c2] * u13[o][p];
                            brute += term;
                            brute_abs_sum += term.abs();
                        }
                    }
                    let rel = (fast[p][ci] - brute).abs() / brute_abs_sum.max(1.0);
                    max_rel_err_3w = max_rel_err_3w.max(rel);
                }
            }
            assert!(
                max_rel_err_3w < 1e-13,
                "Gate M1 3-way showdown parity failed on {bstr}: max_rel_err={max_rel_err_3w:.3e}"
            );

            // 1b. Test `eval_3way_river_showdown_dual_with_mass` parity vs `eval_3way_river_showdown_exact`
            //     AND exact `opp_mass` on BOTH non-zero-sum ICM (`!top_same`/`!bot_same`) AND ChipEV!
            {
                let mut sub_mk = [vec![false; n], vec![false; n], vec![false; n]];
                let mut union_mk = vec![false; n];
                for p in 0..3 {
                    for &ci in &act[p] {
                        sub_mk[p][ci] = true;
                        union_mk[ci] = true;
                    }
                }
                let pt_full = PrecomputedRiverTiers::build(&prep, None);
                let mut pt_act = PrecomputedRiverTiers {
                    sorted_entries: Vec::new(),
                    tiers: Vec::new(),
                };
                pt_full.filter_active_into(&union_mk, &mut pt_act);
                let mut scratch = Showdown3WScratch::new();
                let mut d_eq = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
                let mut d_u = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
                let mut d_m = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
                eval_3way_river_showdown_dual_with_mass(
                    &pt_act,
                    &live_cards,
                    &[&r[0], &r[1], &r[2]],
                    &u13,
                    &sub_mk,
                    &mut scratch,
                    &mut d_eq,
                    &mut d_u,
                    &mut d_m,
                );
                let mut eq13 = [[0.0f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES];
                for o in 0..NUM_3WAY_SHOWDOWN_OUTCOMES {
                    let top = showdown_rank_groups_3way(o)[0];
                    let sh = 1.0 / top.len() as f64;
                    for &w in top {
                        eq13[o][w] = sh;
                    }
                }
                let mut fast_eq = [Vec::new(), Vec::new(), Vec::new()];
                eval_3way_river_showdown_exact(
                    &prep,
                    &live_cards,
                    &[&r[0], &r[1], &r[2]],
                    &eq13,
                    &mut fast_eq,
                );
                let combos_ab: Vec<(u8, u8)> = prep
                    .combos()
                    .iter()
                    .map(|c| (c.first.index() as u8, c.second.index() as u8))
                    .collect();
                let mut om_ref = [Vec::new(), Vec::new(), Vec::new()];
                eval_2opp_disj_board_raw(&combos_ab, &live_cards, &[&r[0], &r[1], &r[2]], &mut om_ref);
                let mut max_err_u = 0.0f64;
                let mut max_err_eq = 0.0f64;
                let mut max_err_m = 0.0f64;
                for p in 0..3 {
                    for &ci in &act[p] {
                        let scale = om_ref[p][ci].max(1.0);
                        max_err_u = max_err_u.max((d_u[p][ci] - fast[p][ci]).abs() / scale);
                        max_err_eq = max_err_eq.max((d_eq[p][ci] - fast_eq[p][ci]).abs() / scale);
                        max_err_m = max_err_m.max((d_m[p][ci] - om_ref[p][ci]).abs() / scale);
                    }
                }
                assert!(
                    max_err_u < 1e-12 && max_err_eq < 1e-12 && max_err_m < 1e-12,
                    "dual_with_mass ICM parity failed on {bstr}: err_u={max_err_u:.3e} err_eq={max_err_eq:.3e} err_m={max_err_m:.3e}"
                );
                // Also test ChipEV (`top_same=true, bot_same=true`) on same scratch!
                for p in 0..3 {
                    d_eq[p].fill(0.0);
                    d_u[p].fill(0.0);
                    d_m[p].fill(0.0);
                }
                eval_3way_river_showdown_dual_with_mass(
                    &pt_act,
                    &live_cards,
                    &[&r[0], &r[1], &r[2]],
                    &eq13,
                    &sub_mk,
                    &mut scratch,
                    &mut d_eq,
                    &mut d_u,
                    &mut d_m,
                );
                let mut max_err_chip = 0.0f64;
                for p in 0..3 {
                    for &ci in &act[p] {
                        let scale = om_ref[p][ci].max(1.0);
                        max_err_chip = max_err_chip
                            .max((d_u[p][ci] - fast_eq[p][ci]).abs() / scale)
                            .max((d_eq[p][ci] - fast_eq[p][ci]).abs() / scale)
                            .max((d_m[p][ci] - om_ref[p][ci]).abs() / scale);
                    }
                }
                assert!(
                    max_err_chip < 1e-12,
                    "dual_with_mass ChipEV parity failed on {bstr}: err={max_err_chip:.3e}"
                );
            }

            // 2. Test frozen-3rd HU River Showdown (`eval_hu_river_with_folded_3rd_exact`) vs brute force!
            let mut fast_hu = [Vec::new(), Vec::new(), Vec::new()];
            eval_hu_river_with_folded_3rd_exact(
                &prep,
                &live_cards,
                &[&r[0], &r[1], &r[2]],
                0,
                1,
                2,
                ua,
                ub,
                ut,
                &mut fast_hu,
            );
            let mut max_rel_err_hu = 0.0f64;
            for p in 0..3 {
                let (q1, q2) = other_two_ordered(p);
                let check_ids: Vec<usize> = act[p]
                    .iter()
                    .copied()
                    .chain(act[0].iter().copied().take(10))
                    .collect();
                for ci in check_ids {
                    let mp = masks[ci];
                    let mut brute = 0.0f64;
                    for &c1 in &act[q1] {
                        if (mp & masks[c1]) != 0 {
                            continue;
                        }
                        let m01 = mp | masks[c1];
                        for &c2 in &act[q2] {
                            if (m01 & masks[c2]) != 0 {
                                continue;
                            }
                            let mut idx3 = [0usize; 3];
                            idx3[p] = ci;
                            idx3[q1] = c1;
                            idx3[q2] = c2;
                            let sa = prep.strength(idx3[0]);
                            let sb = prep.strength(idx3[1]);
                            let u = if sa > sb {
                                ua[p]
                            } else if sb > sa {
                                ub[p]
                            } else {
                                ut[p]
                            };
                            brute += r[q1][c1] * r[q2][c2] * u;
                        }
                    }
                    let rel = (fast_hu[p][ci] - brute).abs() / brute.abs().max(1.0);
                    max_rel_err_hu = max_rel_err_hu.max(rel);
                }
            }
            assert!(
                max_rel_err_hu < 1e-13,
                "Gate M1 frozen-3rd HU River parity failed on {bstr}: max_rel_err={max_rel_err_hu:.3e}"
            );
        }
    }

    #[test]
    fn gate_m2_constant_payoff_telescoping_1_over_42_and_turn_fold_frozen_rf() {
        // Constant utility u === 1.0 across all Turn->River branches (including Turn-fold HU River subtrees!)
        // Must telescope to < 1e-13: Fold EV == Call->Chance(1/42)->Showdown EV!
        let board = parse_board("Ks 9d 4c 2h");
        let surf = MultiwayUtilitySurface3::chipev(600, [1800, 1800, 1800]);
        let const_payoff = MultiwayPayoffModel {
            surface: &surf,
            // Returning u_fold + d_eff * 1.0 makes normalized u_tilde === 1.0 identically on every outcome!
            smooth_u: Box::new(|_| [2400.0, 2400.0, 2400.0]),
            bounties: MultiwayBountyJumps3::default(),
        };
        let cfg = MultiwayTreeConfig::turn_river_fast();
        let tree = MultiwayGameTree::build(&board, &cfg, &const_payoff, 0).unwrap();
        let n = tree.root_combos.len();

        let mut r = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for p in 0..3 {
            for i in (p..n).step_by(9) {
                r[p][i] = 0.3 + 0.1 * ((i + p) % 5) as f64;
            }
        }
        let solve_cfg = MultiwayCfrConfig {
            iterations: 4,
            enable_retry: false,
            ..MultiwayCfrConfig::default()
        };
        let sol = solve_multiway_cfr(&tree, &surf, &[&r[0], &r[1], &r[2]], &solve_cfg, None).unwrap();
        for p in 0..3 {
            for i in 0..n {
                if r[p][i] > 0.0 && sol.opp_mass_raw[p][i] > 1e-12 {
                    let err = (sol.cond_ev_norm[p][i] - 1.0).abs();
                    assert!(
                        err < 1e-12,
                        "Gate M2 Turn->River (1/42) telescoping failed p={p} i={i}: ev={} err={err:.3e}",
                        sol.cond_ev_norm[p][i]
                    );
                }
            }
        }
    }

    #[test]
    fn gate_m2_and_m3_turn_river_chipev_icm_nash_conv_and_g1_invariance() {
        let board = parse_board("Ah Td 6c 2s");
        let pot = 600u32;
        let stacks = [1200u32, 1800, 2400];
        let cfg = MultiwayTreeConfig::turn_river_fast();

        // 1. ChipEV Turn + All-48-River solve: check exact zero-sum V0+V1+V2 == 1.0 and NashConv_max < 0.005!
        let surf_chip = MultiwayUtilitySurface3::chipev(pot, stacks);
        let payoff_chip = MultiwayPayoffModel::chipev(&surf_chip);
        let tree_chip = MultiwayGameTree::build(&board, &cfg, &payoff_chip, 0).unwrap();
        let n = tree_chip.root_combos.len();
        let mut r = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for p in 0..3 {
            for i in (p..n).step_by(11) {
                r[p][i] = 1.0;
            }
        }
        let cfr_cfg = MultiwayCfrConfig {
            iterations: 150,
            target_nash_conv_max: 0.005,
            enable_retry: true,
            ..MultiwayCfrConfig::default()
        };
        let sol_chip =
            solve_multiway_cfr(&tree_chip, &surf_chip, &[&r[0], &r[1], &r[2]], &cfr_cfg, None)
                .unwrap();
        let ev_sum = sol_chip.range_ev_norm[0] + sol_chip.range_ev_norm[1] + sol_chip.range_ev_norm[2];
        assert!(
            (ev_sum - 1.0).abs() < 1e-6,
            "ChipEV 3-way zero-sum failed: sum={ev_sum:.8} ({:?})",
            sol_chip.range_ev_norm
        );
        assert!(
            sol_chip.nash_conv_max < 0.005,
            "Gate M2 ChipEV Turn+48-River NashConv_max too high: {:.5} (gaps={:?})",
            sol_chip.nash_conv_max,
            sol_chip.nash_gap_seat
        );

        // 2. ICM River solve + Gate M3 independent positive affine invariance G1!
        let rboard = parse_board("Ah Td 6c 2s 9h");
        let payouts = [50.0, 30.0, 20.0, 0.0];
        let other = [3000.0];
        let surf_icm = MultiwayUtilitySurface3::from_icm(
            pot,
            stacks,
            &other,
            &payouts,
            MultiwayBountyJumps3::default(),
        )
        .unwrap();
        let payoff_icm = MultiwayPayoffModel {
            surface: &surf_icm,
            smooth_u: Box::new(|s| {
                let eq = malmuth_harville_equities(&[s[0], s[1], s[2], other[0]], &payouts).unwrap();
                [eq[0], eq[1], eq[2]]
            }),
            bounties: MultiwayBountyJumps3::default(),
        };
        let tree_icm = MultiwayGameTree::build(&rboard, &cfg, &payoff_icm, 0).unwrap();
        let nr = tree_icm.root_combos.len();
        let mut rr = [vec![0.0; nr], vec![0.0; nr], vec![0.0; nr]];
        for p in 0..3 {
            for i in (p..nr).step_by(7) {
                rr[p][i] = 1.0;
            }
        }
        let sol_icm =
            solve_multiway_cfr(&tree_icm, &surf_icm, &[&rr[0], &rr[1], &rr[2]], &cfr_cfg, None)
                .unwrap();
        assert!(
            sol_icm.nash_conv_max < 0.005,
            "Gate M2 ICM River NashConv_max too high: {:.5}",
            sol_icm.nash_conv_max
        );

        // Independent affine scaling a = (1e-6, 3.7, 1e6) + shifts b within Gate M3 spec (<= 1e4 * scale_p)!
        let a = [1e-6f64, 3.7, 1e6];
        let b = [0.42f64, -9876.5, 4.2e9];
        let surf_aff = MultiwayUtilitySurface3::from_smooth_utility_fn(
            pot,
            stacks,
            |s| {
                let eq = malmuth_harville_equities(&[s[0], s[1], s[2], other[0]], &payouts).unwrap();
                [a[0] * eq[0] + b[0], a[1] * eq[1] + b[1], a[2] * eq[2] + b[2]]
            },
            MultiwayBountyJumps3::default(),
            [a[0] * 100.0, a[1] * 100.0, a[2] * 100.0],
            false,
        );
        let payoff_aff = MultiwayPayoffModel {
            surface: &surf_aff,
            smooth_u: Box::new(|s| {
                let eq = malmuth_harville_equities(&[s[0], s[1], s[2], other[0]], &payouts).unwrap();
                [a[0] * eq[0] + b[0], a[1] * eq[1] + b[1], a[2] * eq[2] + b[2]]
            }),
            bounties: MultiwayBountyJumps3::default(),
        };
        let tree_aff = MultiwayGameTree::build(&rboard, &cfg, &payoff_aff, 0).unwrap();
        let sol_aff =
            solve_multiway_cfr(&tree_aff, &surf_aff, &[&rr[0], &rr[1], &rr[2]], &cfr_cfg, None)
                .unwrap();

        for p in 0..3 {
            let diff = (sol_icm.range_ev_norm[p] - sol_aff.range_ev_norm[p]).abs();
            assert!(diff < 1e-5, "Gate M3 G1 EV[{p}] drift: {diff:.3e}");
        }
        for (a_row, b_row) in sol_icm
            .root_avg_strategy
            .iter()
            .zip(sol_aff.root_avg_strategy.iter())
        {
            for (&x, &y) in a_row.iter().zip(b_row.iter()) {
                assert!((x - y).abs() < 1e-5, "Gate M3 G1 strategy drift: {} vs {}", x, y);
            }
        }
    }

    #[test]
    fn multiway_cfr_export_street_nodes_and_folded_mask_exact() {
        let rboard = parse_board("Ks 8d 3c 9h 2s");
        let (combos, _) = board_combos_and_live(&rboard);
        let nc = combos.len();
        let mut r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
        for p in 0..3 {
            for i in (p..nc).step_by(23) {
                r[p][i] = 1.0;
            }
        }
        let pot = 600u32;
        let stacks = [1200u32, 1200, 1200];
        let surf = MultiwayUtilitySurface3::chipev(pot, stacks);
        let payoff = MultiwayPayoffModel::chipev(&surf);
        let cfg = MultiwayTreeConfig::turn_river_fast();
        let tree = MultiwayGameTree::build(&rboard, &cfg, &payoff, 0).unwrap();
        let cfr_cfg = MultiwayCfrConfig {
            iterations: 80,
            enable_retry: false,
            parallel_cards: false,
            export_street_nodes: true,
            ..MultiwayCfrConfig::default()
        };
        let sol = solve_multiway_cfr(&tree, &surf, &[&r[0], &r[1], &r[2]], &cfr_cfg, None).unwrap();
        assert!(sol.street_decisions.len() >= 3, "expected multiple root-street decision nodes");
        let root_node = sol.street_decisions.iter().find(|n| n.node_id == 0).unwrap();
        assert_eq!(root_node.seat, 0);
        for ci in 0..nc {
            if r[0][ci] <= 0.0 || sol.opp_mass_raw[0][ci] <= 1e-12 {
                continue;
            }
            let expected_ev: f64 = (0..root_node.actions.len())
                .map(|a| root_node.avg_strategy[a][ci] * root_node.action_cond_ev_norm[a][ci])
                .sum();
            assert!(
                (expected_ev - sol.cond_ev_norm[0][ci]).abs() < 1e-10,
                "root weighted action EV mismatch at combo {ci}: {expected_ev} vs {}",
                sol.cond_ev_norm[0][ci]
            );
        }
        // Check a non-root node (after OOP Check -> MID acts) has valid probabilities & finite EVs
        let check_idx = root_node
            .actions
            .iter()
            .position(|a| *a == MultiwayAction::Check)
            .unwrap();
        let mid_nid = root_node.children[check_idx];
        let mid_node = sol.street_decisions.iter().find(|n| n.node_id == mid_nid).unwrap();
        assert_eq!(mid_node.seat, 1);
        for ci in 0..nc {
            if r[1][ci] > 0.0 {
                let p_sum: f64 = (0..mid_node.actions.len())
                    .map(|a| mid_node.avg_strategy[a][ci])
                    .sum();
                assert!((p_sum - 1.0).abs() < 1e-9);
                for a in 0..mid_node.actions.len() {
                    assert!(mid_node.action_cond_ev_norm[a][ci].is_finite());
                }
            }
        }

        // Verify `build_with_masks` when MID (seat 1) already folded on an earlier street:
        // OOP (0) vs IP (2) play HU with MID's frozen card-removal reach, and ChipEV sums to 1.0!
        let tree_f1 = MultiwayGameTree::build_with_masks(&rboard, &cfg, &payoff, 0b010, 0).unwrap();
        let sol_f1 =
            solve_multiway_cfr(&tree_f1, &surf, &[&r[0], &r[1], &r[2]], &cfr_cfg, None).unwrap();
        assert!(sol_f1.range_ev_norm[1].abs() < 1e-10);
        assert!(
            ((sol_f1.range_ev_norm[0] + sol_f1.range_ev_norm[2]) - 1.0).abs() < 1e-6,
            "folded-3rd ChipEV sum={}",
            sol_f1.range_ev_norm[0] + sol_f1.range_ev_norm[2]
        );
    }
}
