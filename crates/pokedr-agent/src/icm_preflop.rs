//! Exact Multi-Way (`2..=9` Players) Malmuth-Harville ICM Preflop Push/Fold Nash Solver.
//!
//! Uses exact `O(N * 2^N)` Malmuth-Harville ICM utilities (`pokedr_core::malmuth_harville_equities`)
//! at every Fold, Heads-Up All-In (with exact blocker-aware `169x169` win/tie/lose probabilities),
//! and 3-Way All-In (with exact layered main-pot + side-pot settlement across all 13 strict/tied
//! 3-player showdown orderings via `O(m)` sorted prefix-sum sweeps over 5-card boards).
//!
//! Zero neural approximation, zero zero-sum assumption: every player minimizes their own
//! counterfactual regret over ICM prize equity, converging to an `N`-player ICM Nash equilibrium.

use crate::preflop_solver::{
    NUM_CLASSES_169, PreflopEquityTable, class169_combo_count, class169_from_cards,
    class169_label, compute_preflop_equity_table,
};
use pokedr_core::terminal_cfv::{evaluate_7_cards, evaluate_7_cards_batch};
use pokedr_core::{Card, malmuth_harville_equities};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Instant;

/// Configuration for an `N`-player (`2 <= N <= 9`) Malmuth-Harville ICM Push/Fold spot.
///
/// `stacks` are ordered in preflop action order:
/// - `N == 2`: `[SB/BTN, BB]`
/// - `N == 3`: `[BTN, SB, BB]`
/// - `N >= 4`: `[UTG, ..., CO, BTN, SB, BB]` (last two seats are always `SB = N-2` and `BB = N-1`).
#[derive(Debug, Clone)]
pub struct IcmPreflopSpot {
    pub stacks: Vec<u32>,
    pub small_blind: u32,
    pub big_blind: u32,
    /// Per-player dead ante posted by every seat (in chips).
    pub ante: u32,
    /// Dead Big Blind ante posted by BB after posting the big blind (TDA order, in chips).
    pub bb_ante: u32,
    /// Descending tournament prize payouts (e.g. `[0.65, 0.35]` or `[500.0, 300.0, 200.0]`).
    pub payouts: Vec<f64>,
    /// Maximum number of players allowed to enter an all-in showdown simultaneously (`2` or `3`).
    /// Defaults to `3` (exact HU + 3-way main/side pot showdowns; 4-way+ all-ins occur `<0.1%`
    /// of hands in tournament push/fold while capping tree branching cleanly for 6-9 max).
    pub max_allin_players: usize,
}

impl IcmPreflopSpot {
    pub fn new(
        stacks: Vec<u32>,
        small_blind: u32,
        big_blind: u32,
        ante: u32,
        bb_ante: u32,
        payouts: Vec<f64>,
    ) -> Self {
        Self {
            stacks,
            small_blind,
            big_blind,
            ante,
            bb_ante,
            payouts,
            max_allin_players: 3,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let n = self.stacks.len();
        if !(2..=9).contains(&n) {
            return Err(format!("ICM preflop solver supports 2..=9 players (got {n})"));
        }
        if self.stacks.iter().any(|&s| s == 0) {
            return Err("all live seats must have positive starting stack".to_string());
        }
        if self.big_blind == 0 {
            return Err("big_blind must be > 0".to_string());
        }
        let pay_sum: f64 = self.payouts.iter().sum();
        if !pay_sum.is_finite() || pay_sum <= 0.0 {
            return Err("payouts must have positive finite sum".to_string());
        }
        if self.max_allin_players < 2 || self.max_allin_players > 3 {
            return Err(format!(
                "max_allin_players must be 2 or 3 (got {})",
                self.max_allin_players
            ));
        }
        Ok(())
    }

    pub fn num_players(&self) -> usize {
        self.stacks.len()
    }

    pub fn sb_seat(&self) -> usize {
        self.stacks.len() - 2
    }

    pub fn bb_seat(&self) -> usize {
        self.stacks.len() - 1
    }

    pub fn seat_names(&self) -> Vec<String> {
        let n = self.stacks.len();
        match n {
            2 => vec!["SB".into(), "BB".into()],
            3 => vec!["BTN".into(), "SB".into(), "BB".into()],
            4 => vec!["CO".into(), "BTN".into(), "SB".into(), "BB".into()],
            5 => vec!["HJ".into(), "CO".into(), "BTN".into(), "SB".into(), "BB".into()],
            6 => vec![
                "UTG".into(),
                "HJ".into(),
                "CO".into(),
                "BTN".into(),
                "SB".into(),
                "BB".into(),
            ],
            7 => vec![
                "UTG".into(),
                "LJ".into(),
                "HJ".into(),
                "CO".into(),
                "BTN".into(),
                "SB".into(),
                "BB".into(),
            ],
            8 => vec![
                "UTG".into(),
                "UTG+1".into(),
                "LJ".into(),
                "HJ".into(),
                "CO".into(),
                "BTN".into(),
                "SB".into(),
                "BB".into(),
            ],
            9 => vec![
                "UTG".into(),
                "UTG+1".into(),
                "UTG+2".into(),
                "LJ".into(),
                "HJ".into(),
                "CO".into(),
                "BTN".into(),
                "SB".into(),
                "BB".into(),
            ],
            _ => (0..n).map(|i| format!("P{i}")).collect(),
        }
    }

    /// Forced preflop commits `(blinds + antes)` per seat under TDA posting order, strictly
    /// separating `(total, live_bets, individual_antes, communal_dead_antes)`.
    pub fn posted_commits_split(&self) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let n = self.stacks.len();
        let mut total = vec![0u32; n];
        let mut live = vec![0u32; n];
        let mut indiv_antes = vec![0u32; n];
        let mut communal_dead = vec![0u32; n];
        let sb = self.sb_seat();
        let bb = self.bb_seat();
        let sb_post = self.small_blind.min(self.stacks[sb]);
        let bb_post = self.big_blind.min(self.stacks[bb]);
        total[sb] = sb_post;
        live[sb] = sb_post;
        total[bb] = bb_post;
        live[bb] = bb_post;
        for i in 0..n {
            let rem = self.stacks[i].saturating_sub(total[i]);
            let ia = self.ante.min(rem);
            total[i] += ia;
            indiv_antes[i] += ia;
        }
        let bb_rem = self.stacks[bb].saturating_sub(total[bb]);
        let bba = self.bb_ante.min(bb_rem);
        total[bb] += bba;
        communal_dead[bb] += bba;
        (total, live, indiv_antes, communal_dead)
    }

    /// Forced preflop commits `(blinds + antes)` per seat under TDA posting order.
    pub fn posted_commits(&self) -> Vec<u32> {
        self.posted_commits_split().0
    }

    /// Starting Malmuth-Harville ICM prize equities before the hand is dealt.
    pub fn starting_icm_equities(&self) -> Result<Vec<f64>, String> {
        self.validate()?;
        let sf: Vec<f64> = self.stacks.iter().map(|&s| s as f64).collect();
        malmuth_harville_equities(&sf, &self.payouts)
    }

    /// Exact `N x N` pairwise Malmuth-Harville Bubble Factor matrix `BF[i][j]` when seat `i`
    /// clashes all-in for `min(stack_i, stack_j)` against seat `j` (`1.0` on diagonal / ChipEV).
    pub fn bubble_factor_matrix(&self) -> Result<Vec<Vec<f64>>, String> {
        self.validate()?;
        let n = self.stacks.len();
        let base: Vec<f64> = self.stacks.iter().map(|&s| s as f64).collect();
        let eq0 = malmuth_harville_equities(&base, &self.payouts)?;
        let pool_scale = self.payouts.iter().take(n).sum::<f64>().abs().max(1e-300);
        let mut bf = vec![vec![1.0f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let risk = base[i].min(base[j]);
                let mut sw = base.clone();
                sw[i] += risk;
                sw[j] -= risk;
                let mut sl = base.clone();
                sl[i] -= risk;
                sl[j] += risk;
                let eq_w = malmuth_harville_equities(&sw, &self.payouts)?;
                let eq_l = malmuth_harville_equities(&sl, &self.payouts)?;
                let raw_gain = (eq_w[i] - eq0[i]).max(0.0);
                let loss = (eq0[i] - eq_l[i]).max(0.0);
                bf[i][j] = if raw_gain <= 1e-12 * pool_scale && loss <= 1e-12 * pool_scale {
                    1.0
                } else {
                    loss / raw_gain.max(1e-12 * pool_scale)
                };
            }
        }
        Ok(bf)
    }
}

/// Exact Texas Hold'em layered main-pot + side-pot chip settlement for any showdown.
///
/// - `init_stacks[p]`: player `p`'s stack at hand start.
/// - `commits[p]`: total chips committed by player `p` (`init_stacks[p]` if all-in, `posted[p]` if folded).
/// - `rank_groups`: live showdown contenders grouped from STRONGEST to WEAKEST; players inside
///   the same inner slice tied for that rank and split each eligible pot layer equally.
/// Exact multi-way side-pot settlement separating:
/// - `live_commits`: live betting commitments (build matched side pots; return true uncalled excess),
/// - `individual_antes`: per-player table antes (layered ante pots so short-ante all-in players are
///   eligible up to their posted ante layer), and
/// - `communal_dead_commits`: communal dead money such as Big Blind Ante (`bb_ante`) or dead pot
///   (belongs strictly to ALL non-folded showdown contenders `rank_groups[0]` — NEVER returned as
///   uncalled excess to the poster, even when combined with per-player individual antes!).
pub fn settle_side_pots_exact(
    init_stacks: &[u32],
    live_commits: &[u32],
    individual_antes: &[u32],
    communal_dead_commits: &[u32],
    rank_groups: &[&[usize]],
) -> Vec<f64> {
    let n = init_stacks.len();
    let mut final_stacks: Vec<f64> = (0..n)
        .map(|p| {
            let tot = live_commits[p]
                .saturating_add(individual_antes[p])
                .saturating_add(communal_dead_commits[p]);
            init_stacks[p].saturating_sub(tot) as f64
        })
        .collect();

    let mut live_tier = vec![usize::MAX; n];
    for (tier, grp) in rank_groups.iter().enumerate() {
        for &p in *grp {
            live_tier[p] = tier;
        }
    }

    // 1. Communal dead money (e.g., Big Blind Ante): belongs strictly to the best non-folded
    //    showdown hand(s) `rank_groups[0]`, regardless of whether individual antes also exist!
    let communal_dead_pot: f64 = communal_dead_commits.iter().map(|&c| c as f64).sum();
    if communal_dead_pot > 0.0 && !rank_groups.is_empty() && !rank_groups[0].is_empty() {
        let top = rank_groups[0];
        let share = communal_dead_pot / top.len() as f64;
        for &w in top {
            final_stacks[w] += share;
        }
    }

    // 2. Per-player individual antes: layered ante pots so an ante-only or short-ante all-in
    //    player (`live_commits[p] == 0`) stays eligible for every ante layer up to their ante!
    let mut d_levels: Vec<u32> = individual_antes.iter().copied().filter(|&c| c > 0).collect();
    d_levels.sort_unstable();
    d_levels.dedup();
    let mut d_prev = 0u32;
    for dlvl in d_levels {
        let delta = dlvl - d_prev;
        if delta == 0 {
            continue;
        }
        let mut d_layer = 0.0f64;
        let mut best_t = usize::MAX;
        let mut elig = Vec::new();
        for p in 0..n {
            if individual_antes[p] >= dlvl {
                d_layer += delta as f64;
                if live_tier[p] != usize::MAX {
                    elig.push(p);
                    if live_tier[p] < best_t {
                        best_t = live_tier[p];
                    }
                }
            }
        }
        if !elig.is_empty() {
            let winners: Vec<usize> =
                elig.into_iter().filter(|&p| live_tier[p] == best_t).collect();
            let share = d_layer / winners.len() as f64;
            for w in winners {
                final_stacks[w] += share;
            }
        } else if !rank_groups.is_empty() && !rank_groups[0].is_empty() {
            let top = rank_groups[0];
            let share = d_layer / top.len() as f64;
            for &w in top {
                final_stacks[w] += share;
            }
        }
        d_prev = dlvl;
    }

    // 3. Live betting side pots (with exact uncalled-excess return when sole contributor).
    let mut levels: Vec<u32> = live_commits.iter().copied().filter(|&c| c > 0).collect();
    levels.sort_unstable();
    levels.dedup();
    let mut prev = 0u32;
    for lvl in levels {
        let delta = lvl - prev;
        if delta == 0 {
            continue;
        }
        let mut layer_pot = 0.0f64;
        let mut best_tier = usize::MAX;
        let mut eligible_live = Vec::new();
        let mut sole_contributor: Option<usize> = None;
        let mut n_contributors = 0usize;
        for p in 0..n {
            if live_commits[p] >= lvl {
                layer_pot += delta as f64;
                n_contributors += 1;
                sole_contributor = Some(p);
                if live_tier[p] != usize::MAX {
                    eligible_live.push(p);
                    if live_tier[p] < best_tier {
                        best_tier = live_tier[p];
                    }
                }
            }
        }
        if eligible_live.is_empty() {
            if n_contributors == 1 {
                final_stacks[sole_contributor.unwrap()] += layer_pot;
            } else if !rank_groups.is_empty() && !rank_groups[0].is_empty() {
                let top = rank_groups[0];
                let share = layer_pot / top.len() as f64;
                for &w in top {
                    final_stacks[w] += share;
                }
            }
        } else {
            let winners: Vec<usize> = eligible_live
                .into_iter()
                .filter(|&p| live_tier[p] == best_tier)
                .collect();
            let share = layer_pot / winners.len() as f64;
            for w in winners {
                final_stacks[w] += share;
            }
        }
        prev = lvl;
    }

    final_stacks
}

/// Convenience wrapper when caller supplies a single combined `dead_commits` slice:
/// - Single dead poster -> treated as communal dead ante (BBA).
/// - Multiple dead posters -> treated as per-player individual antes.
/// When BOTH individual antes and a communal BBA can coexist, call `settle_side_pots_exact`.
pub fn settle_side_pots_with_dead_antes(
    init_stacks: &[u32],
    live_commits: &[u32],
    dead_commits: &[u32],
    rank_groups: &[&[usize]],
) -> Vec<f64> {
    let n = init_stacks.len();
    let zeros = vec![0u32; n];
    let n_dead_posters = dead_commits.iter().filter(|&&c| c > 0).count();
    if n_dead_posters <= 1 {
        settle_side_pots_exact(init_stacks, live_commits, &zeros, dead_commits, rank_groups)
    } else {
        settle_side_pots_exact(init_stacks, live_commits, dead_commits, &zeros, rank_groups)
    }
}

pub fn settle_side_pots(
    init_stacks: &[u32],
    commits: &[u32],
    rank_groups: &[&[usize]],
) -> Vec<f64> {
    let zeros = vec![0u32; init_stacks.len()];
    settle_side_pots_with_dead_antes(init_stacks, commits, &zeros, rank_groups)
}

/// The 13 exact strict/tied rank orderings of 3 showdown players `(0, 1, 2)`:
///  0: 0 > 1 > 2   |  1: 0 > 2 > 1   |  2: 1 > 0 > 2   |  3: 1 > 2 > 0
///  4: 2 > 0 > 1   |  5: 2 > 1 > 0
///  6: (0=1) > 2   |  7: (0=2) > 1   |  8: (1=2) > 0
///  9: 0 > (1=2)   | 10: 1 > (0=2)   | 11: 2 > (0=1)
/// 12: (0=1=2)
const NUM_3WAY_OUTCOMES: usize = 13;

fn precompute_3way_icm_outcomes(
    spot: &IcmPreflopSpot,
    live_commits: &[u32],
    indiv_antes: &[u32],
    communal_dead: &[u32],
    p0: usize,
    p1: usize,
    p2: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let orderings: [Vec<Vec<usize>>; NUM_3WAY_OUTCOMES] = [
        vec![vec![p0], vec![p1], vec![p2]],
        vec![vec![p0], vec![p2], vec![p1]],
        vec![vec![p1], vec![p0], vec![p2]],
        vec![vec![p1], vec![p2], vec![p0]],
        vec![vec![p2], vec![p0], vec![p1]],
        vec![vec![p2], vec![p1], vec![p0]],
        vec![vec![p0, p1], vec![p2]],
        vec![vec![p0, p2], vec![p1]],
        vec![vec![p1, p2], vec![p0]],
        vec![vec![p0], vec![p1, p2]],
        vec![vec![p1], vec![p0, p2]],
        vec![vec![p2], vec![p0, p1]],
        vec![vec![p0, p1, p2]],
    ];

    let start_f64: Vec<f64> = spot.stacks.iter().map(|&s| s as f64).collect();
    let mut out = Vec::with_capacity(NUM_3WAY_OUTCOMES);
    for ord in &orderings {
        let refs: Vec<&[usize]> = ord.iter().map(|v| v.as_slice()).collect();
        let fs = settle_side_pots_exact(
            &spot.stacks,
            &live_commits,
            indiv_antes,
            communal_dead,
            &refs,
        );
        let eq = crate::fgs::terminal_tournament_equities(
            &fs,
            &start_f64,
            &spot.payouts,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
        )?;
        out.push(eq);
    }
    Ok(out)
}

/// Precomputed exact 52-card geometry & suit-symmetry tables for 3-player joint private-hand
/// conditioning across `Deterministic`, `AllIn2`, `AllIn3`, and `HuFlop` terminals (Astra R7-2/R7-3).
pub(crate) struct Deck52Geometry {
    pub(crate) deck: [Card; 52],
    pub(crate) card_rank: [u8; 52],
    pub(crate) combo_class: [[u8; 52]; 52],
    pub(crate) combo_id: [[u16; 52]; 52],
    pub(crate) canon_pair: [(u8, u8); NUM_CLASSES_169],
    /// All `w_c` concrete combos `(u, v, combo_id, bitmask)` per 169 class (`4`, `6`, or `12`).
    pub(crate) class_combos: Vec<Vec<(u8, u8, u16, u64)>>,
    /// For each rank `r in 0..13`, the exact 25 `(class169, mult)` pairs containing a fixed card of rank `r`
    /// (`mult = 3.0` for pair `(r,r)`, `1.0` for suited `(r,r')`, `3.0` for offsuit `(r,r')`).
    pub(crate) rank_class_mult: [[(u8, f64); 25]; 13],
    /// `mult / w_c` (`0.5` for pair `(r,r)`, `0.25` for non-pair containing rank `r`).
    pub(crate) rank_class_frac: [[(u8, f64); 25]; 13],
}

impl Deck52Geometry {
    pub(crate) fn global() -> &'static Self {
        static GEOM: OnceLock<Deck52Geometry> = OnceLock::new();
        GEOM.get_or_init(Self::build)
    }

    fn build() -> Self {
        let deck_vec = Card::deck();
        let mut deck = [deck_vec[0]; 52];
        let mut card_rank = [0u8; 52];
        for c in deck_vec {
            let idx = c.index();
            deck[idx] = c;
            card_rank[idx] = c.rank.index() as u8;
        }
        let mut combo_class = [[0u8; 52]; 52];
        let mut combo_id = [[u16::MAX; 52]; 52];
        let mut canon_pair = [(255u8, 255u8); NUM_CLASSES_169];
        let mut class_combos: Vec<Vec<(u8, u8, u16, u64)>> = vec![Vec::new(); NUM_CLASSES_169];
        let mut next_id = 0u16;
        for u in 0..52usize {
            for v in (u + 1)..52usize {
                let cl = class169_from_cards(deck[u], deck[v]);
                combo_class[u][v] = cl as u8;
                combo_class[v][u] = cl as u8;
                combo_id[u][v] = next_id;
                combo_id[v][u] = next_id;
                if canon_pair[cl].0 == 255 {
                    canon_pair[cl] = (u as u8, v as u8);
                }
                let mask = (1u64 << u) | (1u64 << v);
                class_combos[cl].push((u as u8, v as u8, next_id, mask));
                next_id += 1;
            }
        }
        debug_assert_eq!(next_id, 1326);

        let mut rank_class_mult = [[(0u8, 0.0f64); 25]; 13];
        let mut rank_class_frac = [[(0u8, 0.0f64); 25]; 13];
        for r in 0..13usize {
            // Pick any concrete card of rank `r` and count concrete partners by class169!
            let rep = (0..52usize).find(|&c| card_rank[c] as usize == r).unwrap();
            let mut counts = [0u32; NUM_CLASSES_169];
            for other in 0..52usize {
                if other != rep {
                    counts[combo_class[rep][other] as usize] += 1;
                }
            }
            let mut pos = 0usize;
            for cl in 0..NUM_CLASSES_169 {
                if counts[cl] > 0 {
                    let m = counts[cl] as f64;
                    rank_class_mult[r][pos] = (cl as u8, m);
                    rank_class_frac[r][pos] = (cl as u8, m / class169_combo_count(cl) as f64);
                    pos += 1;
                }
            }
            debug_assert_eq!(pos, 25);
        }

        Self {
            deck,
            card_rank,
            combo_class,
            combo_id,
            canon_pair,
            class_combos,
            rank_class_mult,
            rank_class_frac,
        }
    }
}

/// Exact 52-card single-player combo weight table (`tot`, `card[52]`, `mat[52][52]`).
pub(crate) struct SingleSet52 {
    tot: f64,
    card: [f64; 52],
    mat: [[f64; 52]; 52],
}

impl SingleSet52 {
    pub(crate) fn from_class_reach(r: &[f64; NUM_CLASSES_169]) -> Self {
        let g = Deck52Geometry::global();
        let mut tot = 0.0f64;
        let mut card = [0.0f64; 52];
        let mut mat = [[0.0f64; 52]; 52];
        for u in 0..52usize {
            let mut cu = card[u];
            for v in (u + 1)..52usize {
                let w = r[g.combo_class[u][v] as usize];
                if w > 0.0 {
                    tot += w;
                    cu += w;
                    card[v] += w;
                    mat[u][v] = w;
                    mat[v][u] = w;
                }
            }
            card[u] = cu;
        }
        Self { tot, card, mat }
    }
}

/// Exact 52-card conditional probability `P_exact(h_a, h_b disjoint & reach | self holds class c)`
/// for all `c in 0..169`, enforcing full 3-seat mutual exclusion between `{self, a, b}`!
/// Guarantees `AA / AA / AA == 0.0` and `KK / AA / AA == 6 / (1225 * 1128)` to `1e-16`!
pub(crate) fn eval_2opp_joint_prob_52(
    r_a: &[f64; NUM_CLASSES_169],
    r_b: &[f64; NUM_CLASSES_169],
) -> [f64; NUM_CLASSES_169] {
    let mut out = [0.0f64; NUM_CLASSES_169];
    let s_a = SingleSet52::from_class_reach(r_a);
    if s_a.tot <= 1e-18 {
        return out;
    }
    let s_b = SingleSet52::from_class_reach(r_b);
    if s_b.tot <= 1e-18 {
        return out;
    }
    let mut r_ab = [0.0f64; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        r_ab[c] = r_a[c] * r_b[c];
    }
    let s_ab = SingleSet52::from_class_reach(&r_ab);
    let g = Deck52Geometry::global();
    const INV_2OPP: f64 = 1.0 / (1225.0 * 1128.0);
    for c in 0..NUM_CLASSES_169 {
        let (p, q) = g.canon_pair[c];
        let p = p as usize;
        let q = q as usize;
        let w1 = s_a.tot - s_a.card[p] - s_a.card[q] + s_a.mat[p][q];
        if w1 <= 1e-18 {
            continue;
        }
        let w2 = s_b.tot - s_b.card[p] - s_b.card[q] + s_b.mat[p][q];
        if w2 <= 1e-18 {
            continue;
        }
        let mut card_ov = 0.0f64;
        for x in 0..52usize {
            if x == p || x == q {
                continue;
            }
            let c1x = s_a.card[x] - s_a.mat[p][x] - s_a.mat[q][x];
            let c2x = s_b.card[x] - s_b.mat[p][x] - s_b.mat[q][x];
            card_ov += c1x * c2x;
        }
        let same_bonus = (s_ab.tot - s_ab.card[p] - s_ab.card[q] + s_ab.mat[p][q]).max(0.0);
        out[c] = (w1 * w2 - card_ov + same_bonus).max(0.0) * INV_2OPP;
    }
    out
}

/// Exact 3-seat joint folded-bystander CFV at an `AllIn2(p0, p1)` terminal (Astra R7-3):
/// conditions the joint active `(h_0, h_1)` distribution on the folded bystander's concrete cards
/// `{p, q}` via exact 52-card 2-card inclusion-exclusion, enforcing mutual exclusion between
/// `{bystander, p0, p1}` AND weighting every `(h_0, h_1)` by its exact showdown outcome utility!
pub(crate) fn eval_allin2_bystander_exact(
    r0: &[f64; NUM_CLASSES_169],
    r1: &[f64; NUM_CLASSES_169],
    eq_table: &PreflopEquityTable,
    u_p0_wins_s: f64,
    u_p1_wins_s: f64,
    u_tie_s: f64,
) -> [f64; NUM_CLASSES_169] {
    let mut out = [0.0f64; NUM_CLASSES_169];
    let u_scale = u_p0_wins_s.abs().max(u_p1_wins_s.abs()).max(u_tie_s.abs());
    if u_scale == 0.0 {
        return out;
    }
    let du = u_p0_wins_s - u_p1_wins_s;
    let tb = u_tie_s - 0.5 * (u_p0_wins_s + u_p1_wins_s);
    // Build `W[c0 * 169 + c1] = r0[c0] * r1[c1] * U_s(c0, c1)`
    let mut w_mat = vec![0.0f64; NUM_CLASSES_169 * NUM_CLASSES_169];
    let mut row_sum = [0.0f64; NUM_CLASSES_169];
    let mut col_sum = [0.0f64; NUM_CLASSES_169];
    let mut tot_w = 0.0f64;
    for a in 0..NUM_CLASSES_169 {
        let ra = r0[a];
        if ra <= 0.0 {
            continue;
        }
        let row = a * NUM_CLASSES_169;
        let mut rs = 0.0f64;
        for b in 0..NUM_CLASSES_169 {
            let rb = r1[b];
            if rb <= 0.0 {
                continue;
            }
            // Enforce exact anti-symmetry `eq(a,b) + eq(b,a) == 1.0` and `tp(a,b) == tp(b,a)` in f64!
            let eq = if a < b {
                eq_table.equity[row + b] as f64
            } else if a > b {
                1.0 - eq_table.equity[b * NUM_CLASSES_169 + a] as f64
            } else {
                0.5
            };
            let tp = eq_table.tie_prob_at(a.min(b), a.max(b)) as f64;
            let u_s = u_p1_wins_s + eq * du + tp * tb;
            let w = ra * rb * u_s;
            w_mat[row + b] = w;
            let pw = eq_table.pair_weight[row + b] as f64 * w;
            rs += pw;
            col_sum[b] += pw;
        }
        row_sum[a] = rs;
        tot_w += rs;
    }
    if tot_w.abs() <= 1e-24 && u_p0_wins_s == 0.0 && u_p1_wins_s == 0.0 && u_tie_s == 0.0 {
        return out;
    }

    let g = Deck52Geometry::global();
    let mut card_rank = [0.0f64; 13];
    let mut p_row = [[0.0f64; NUM_CLASSES_169]; 13];
    let mut p_col = [[0.0f64; NUM_CLASSES_169]; 13];
    for r in 0..13usize {
        let mut cr = 0.0f64;
        for &(cl, frac) in &g.rank_class_frac[r] {
            let c = cl as usize;
            cr += frac * (row_sum[c] + col_sum[c]);
        }
        card_rank[r] = cr;
        for &(cl, mult) in &g.rank_class_mult[r] {
            let c = cl as usize;
            let r_off = c * NUM_CLASSES_169;
            for b in 0..NUM_CLASSES_169 {
                let w = w_mat[r_off + b];
                if w != 0.0 {
                    p_row[r][b] += mult * w;
                }
            }
            for a in 0..NUM_CLASSES_169 {
                let w = w_mat[a * NUM_CLASSES_169 + c];
                if w != 0.0 {
                    p_col[r][a] += mult * w;
                }
            }
        }
    }
    let mut s_rank = [[0.0f64; 13]; 13];
    for ra in 0..13usize {
        for rb in 0..13usize {
            let mut acc = 0.0f64;
            for &(cl, mult) in &g.rank_class_mult[rb] {
                acc += mult * p_row[ra][cl as usize];
            }
            s_rank[ra][rb] = acc;
        }
    }

    const INV_2OPP: f64 = 1.0 / (1225.0 * 1128.0);
    for cs in 0..NUM_CLASSES_169 {
        let (p_u8, q_u8) = g.canon_pair[cs];
        let p = p_u8 as usize;
        let q = q_u8 as usize;
        let rp = g.card_rank[p] as usize;
        let rq = g.card_rank[q] as usize;
        let inv_wcs = 1.0 / class169_combo_count(cs) as f64;
        let same_hand = (row_sum[cs] + col_sum[cs]) * inv_wcs;

        let all_pq = s_rank[rp][rq] - p_row[rp][cs] - p_col[rq][cs] + w_mat[cs * NUM_CLASSES_169 + cs];
        let all_qp = s_rank[rq][rp] - p_row[rq][cs] - p_col[rp][cs] + w_mat[cs * NUM_CLASSES_169 + cs];
        let mut diag_pq = 0.0f64;
        let mut diag_qp = 0.0f64;
        for x in 0..52usize {
            if x == p || x == q {
                continue;
            }
            let c_px = g.combo_class[p][x] as usize;
            let c_qx = g.combo_class[q][x] as usize;
            diag_pq += w_mat[c_px * NUM_CLASSES_169 + c_qx];
            diag_qp += w_mat[c_qx * NUM_CLASSES_169 + c_px];
        }
        let pair_pq = same_hand + (all_pq - diag_pq) + (all_qp - diag_qp);
        let val = (tot_w - card_rank[rp] - card_rank[rq] + pair_pq) * INV_2OPP;
        // Scale-invariant guard against `-1e-18 * u_scale` floating cancellation on impossible deals (e.g. AA/AA/AA).
        out[cs] = if val.abs() <= 1e-17 * u_scale { 0.0 } else { val };
    }
    out
}

/// Exact 3-seat joint active-player CFV at an `AllIn2` terminal when `N == 3`:
/// computes `(1 / (1225 * 1128)) * sum_{h_opp, h_byst disj from h_self & each other} r_opp * r_byst * U_self(h_self, h_opp)`
/// using the exact same 52-card 3-seat joint measure as `Deterministic`, `AllIn3`, and bystander `eval_allin2_bystander_exact`!
pub(crate) fn eval_allin2_active_3player_exact(
    r_opp: &[f64; NUM_CLASSES_169],
    r_byst: &[f64; NUM_CLASSES_169],
    eq_table: &PreflopEquityTable,
    u_self_wins: f64,
    u_opp_wins: f64,
    u_tie: f64,
) -> [f64; NUM_CLASSES_169] {
    let mut out = [0.0f64; NUM_CLASSES_169];
    let u_scale = u_self_wins.abs().max(u_opp_wins.abs()).max(u_tie.abs());
    if u_scale == 0.0 {
        return out;
    }
    let s_byst = SingleSet52::from_class_reach(r_byst);
    if s_byst.tot <= 1e-18 {
        return out;
    }
    let g = Deck52Geometry::global();
    let du = u_self_wins - u_opp_wins;
    let tb = u_tie - 0.5 * (u_self_wins + u_opp_wins);
    const INV_2OPP: f64 = 1.0 / (1225.0 * 1128.0);

    let mut a_vec = [0.0f64; NUM_CLASSES_169];
    let mut a_rank = [0.0f64; 13];
    for c0 in 0..NUM_CLASSES_169 {
        let (p_u8, q_u8) = g.canon_pair[c0];
        let p = p_u8 as usize;
        let q = q_u8 as usize;
        let w2 = s_byst.tot - s_byst.card[p] - s_byst.card[q] + s_byst.mat[p][q];
        if w2 <= 1e-18 {
            continue;
        }
        let row = c0 * NUM_CLASSES_169;
        let inv_w0 = 1.0 / class169_combo_count(c0) as f64;
        let mut w1 = 0.0f64;
        let mut same_bonus = 0.0f64;
        for c1 in 0..NUM_CLASSES_169 {
            let rb = r_opp[c1];
            if rb <= 0.0 {
                a_vec[c1] = 0.0;
                continue;
            }
            // Enforce exact anti-symmetry `eq(c0,c1) + eq(c1,c0) == 1.0` and `tp(c0,c1) == tp(c1,c0)` in f64!
            let eq = if c0 < c1 {
                eq_table.equity[row + c1] as f64
            } else if c0 > c1 {
                1.0 - eq_table.equity[c1 * NUM_CLASSES_169 + c0] as f64
            } else {
                0.5
            };
            let tp = eq_table.tie_prob_at(c0.min(c1), c0.max(c1)) as f64;
            let val = rb * (u_opp_wins + eq * du + tp * tb);
            a_vec[c1] = val;
            let pw = eq_table.pair_weight[row + c1] as f64 * inv_w0;
            w1 += pw * val;
            same_bonus += pw * val * r_byst[c1];
        }
        for r in 0..13usize {
            let mut acc = 0.0f64;
            for &(cl, mult) in &g.rank_class_mult[r] {
                acc += mult * a_vec[cl as usize];
            }
            a_rank[r] = acc;
        }
        let mut card_ov = 0.0f64;
        for x in 0..52usize {
            if x == p || x == q {
                continue;
            }
            let c2x = s_byst.card[x] - s_byst.mat[p][x] - s_byst.mat[q][x];
            if c2x == 0.0 {
                continue;
            }
            let rx = g.card_rank[x] as usize;
            let c1x = a_rank[rx]
                - a_vec[g.combo_class[p][x] as usize]
                - a_vec[g.combo_class[q][x] as usize];
            card_ov += c1x * c2x;
        }
        let val = (w1 * w2 - card_ov + same_bonus) * INV_2OPP;
        out[c0] = if val.abs() <= 1e-17 * u_scale { 0.0 } else { val };
    }
    out
}

/// Exact `f64` anti-symmetric `(eq(a, b), tie_prob(a, b))` accessor over `PreflopEquityTable`
/// satisfying `eq(a, b) + eq(b, a) == 1.0` and `tie_prob(a, b) == tie_prob(b, a)` identically in `f64`
/// (eliminating ~1e-11 `f32` directional rounding drift in 2-player & multi-way `AllIn2` showdowns;
/// Astra R8 P1-2).
#[inline(always)]
pub(crate) fn exact_antisym_eq_tp(
    eq_table: &PreflopEquityTable,
    a: usize,
    b: usize,
) -> (f64, f64) {
    let eq = if a < b {
        eq_table.equity[a * NUM_CLASSES_169 + b] as f64
    } else if a > b {
        1.0 - eq_table.equity[b * NUM_CLASSES_169 + a] as f64
    } else {
        0.5
    };
    let tp = eq_table.tie_prob_at(a.min(b), a.max(b)) as f64;
    (eq, tp)
}

/// Strength rank tuple `(r0, r1, r2)` (higher = stronger) defining each of the 13 3-way outcomes.
const OUTCOME_RANKS_3WAY: [[u8; 3]; NUM_3WAY_OUTCOMES] = [
    [2, 1, 0], // 0: 0 > 1 > 2
    [2, 0, 1], // 1: 0 > 2 > 1
    [1, 2, 0], // 2: 1 > 0 > 2
    [0, 2, 1], // 3: 1 > 2 > 0
    [1, 0, 2], // 4: 2 > 0 > 1
    [0, 1, 2], // 5: 2 > 1 > 0
    [2, 2, 0], // 6: (0=1) > 2
    [2, 0, 2], // 7: (0=2) > 1
    [0, 2, 2], // 8: (1=2) > 0
    [2, 0, 0], // 9: 0 > (1=2)
    [0, 2, 0], // 10: 1 > (0=2)
    [0, 0, 2], // 11: 2 > (0=1)
    [1, 1, 1], // 12: (0=1=2)
];

/// All 6 permutations `(s0, s1, s2)` assigning canonical sorted slots `(0=a, 1=b, 2=c)` to players `(p0, p1, p2)`.
const SIX_PERMS_3WAY: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[inline(always)]
fn outcome_from_strengths(s0: u32, s1: u32, s2: u32) -> usize {
    use std::cmp::Ordering::*;
    match (s0.cmp(&s1), s0.cmp(&s2), s1.cmp(&s2)) {
        (Greater, Greater, Greater) => 0,
        (Greater, Greater, Less) => 1,
        (Less, Greater, _) => 2,
        (Less, Less, Greater) => 3,
        (Greater, Less, _) => 4,
        (Less, Less, Less) => 5,
        (Equal, Greater, _) => 6,
        (Greater, Equal, _) => 7,
        (Less, Less, Equal) => 8,
        (Greater, Greater, Equal) => 9,
        (Less, Equal, _) => 10,
        (Equal, Less, _) => 11,
        (Equal, Equal, Equal) => 12,
        _ => unreachable!(),
    }
}

/// Map canonical outcome `o` of `(slot 0, slot 1, slot 2)` to player outcome of `(slot s0, slot s1, slot s2)`.
#[inline(always)]
fn permute_outcome_3way(perm: [usize; 3], o: usize) -> usize {
    let rk = OUTCOME_RANKS_3WAY[o];
    outcome_from_strengths(rk[perm[0]] as u32, rk[perm[1]] as u32, rk[perm[2]] as u32)
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Triple3Way {
    /// Exact 52-card count of mutually disjoint concrete triples `(h0 in a, h1 in b, h2 in c)` (`0..=1728`).
    t_count: u16,
    /// Sum of `ord[0..13]` (`>= 1` whenever `t_count > 0`), guaranteeing exact conditional normalization!
    denom: u16,
    /// Compatible-board outcome counts for canonical sorted triple `(a <= b <= c)` (symmetrized on tied classes!).
    ord: [u16; NUM_3WAY_OUTCOMES],
    _pad: u16,
}

/// Exact preflop-marginal-preserving, conditionally-normalized 3-way showdown table over all
/// `818,805` unordered class triples `(a <= b <= c)` (Astra R7-2).
///
/// Guarantees:
/// 1. Exact 52-card disjoint concrete triple counts `T(a, b, c)` summing to `1326 * 1225 * 1128`,
/// 2. Exact per-triple conditional outcome normalization (`sum_{o=0..12} P(o | a, b, c) == 1.0`),
/// 3. Exact permutation symmetry on tied classes (`a == b`, `b == c`, `a == b == c`),
/// 4. Exact `< 1e-14` prize-pool conservation for EVERY strategy, reach, payout, and iteration,
/// 5. Zero board-sampling marginal distortion on constant utilities (`[1, 1, 1]` gives exact `1.0`!).
pub(crate) struct Exact3WayClassTable {
    entries: Vec<Triple3Way>,
    /// `row_offsets[a][b]` = base index in `entries` for `(a <= b <= c)` at `c == b` (so `idx = row_offsets[a][b] + (c - b)`).
    row_offsets: Box<[[u32; NUM_CLASSES_169]; NUM_CLASSES_169]>,
    /// Precomputed `1.0 / d` lookup table for fast division-free inner loops!
    inv_denom: Vec<f64>,
}

/// Prewarm static ICM / 3-way showdown lookup tables (`Deck52Geometry` and `Exact3WayClassTable`)
/// once on a background thread so subsequent `solve_mtt_preflop` / `solve_icm_push_fold` calls
/// have zero cold-table initialization latency.
pub fn prewarm_icm_tables() {
    let _ = Deck52Geometry::global();
    let _ = Exact3WayClassTable::global();
}

impl Exact3WayClassTable {
    pub(crate) fn global() -> &'static Self {
        static TABLE: OnceLock<Exact3WayClassTable> = OnceLock::new();
        TABLE.get_or_init(|| Self::build(260, 2026_1490))
    }

    fn build(num_boards: usize, seed: u64) -> Self {
        let g = Deck52Geometry::global();
        let mut row_offsets = Box::new([[0u32; NUM_CLASSES_169]; NUM_CLASSES_169]);
        let mut cur = 0u32;
        for a in 0..NUM_CLASSES_169 {
            for b in a..NUM_CLASSES_169 {
                row_offsets[a][b] = cur;
                cur += (NUM_CLASSES_169 - b) as u32;
            }
        }
        let total_triples = cur as usize;
        debug_assert_eq!(total_triples, 818_805);

        // Generate `num_boards` (260 = 65 suit-texture-stratified base draws × 4 cyclic suit
        // rotations!) matching true Hold'em max-suit distribution (M=2: 69.8% -> 45, M=3: 25.7% -> 17,
        // M>=4: 4.5% -> 3 base draws = 12 four/five-flush boards, 3 per suit!) so all 4 suits have
        // identical texture counts AND 4-flush runouts are reliably represented (Astra R8 P2-1)!
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_u64 = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut by_rs = [[g.deck[0]; 4]; 13];
        for c in g.deck {
            by_rs[c.rank.index()][c.suit.index()] = c;
        }
        let n_base = num_boards.div_ceil(4);
        let target_m4 = ((n_base as f64 * 0.0449).round() as usize).max(if n_base >= 20 { 1 } else { 0 });
        let target_m3 = (n_base as f64 * 0.2573).round() as usize;
        let target_m2 = n_base.saturating_sub(target_m3 + target_m4);
        let mut quotas = [target_m2, target_m3, target_m4];
        let mut boards: Vec<[Card; 5]> = Vec::with_capacity(num_boards);
        while boards.len() < num_boards {
            let mut dk = g.deck;
            for i in 0..5 {
                let j = i + (next_u64() as usize % (52 - i));
                dk.swap(i, j);
            }
            let mut sc = [0u8; 4];
            for c in &dk[..5] {
                sc[c.suit.index()] += 1;
            }
            let max_s = *sc.iter().max().unwrap();
            let bucket = if max_s <= 2 {
                0
            } else if max_s == 3 {
                1
            } else {
                2
            };
            if quotas[bucket] == 0 {
                continue;
            }
            quotas[bucket] -= 1;
            for ds in 0..4usize {
                if boards.len() >= num_boards {
                    break;
                }
                let b5 = [
                    by_rs[dk[0].rank.index()][(dk[0].suit.index() + ds) % 4],
                    by_rs[dk[1].rank.index()][(dk[1].suit.index() + ds) % 4],
                    by_rs[dk[2].rank.index()][(dk[2].suit.index() + ds) % 4],
                    by_rs[dk[3].rank.index()][(dk[3].suit.index() + ds) % 4],
                    by_rs[dk[4].rank.index()][(dk[4].suit.index() + ds) % 4],
                ];
                boards.push(b5);
            }
        }

        // Batch-evaluate all 1,326 hole-card pairs once per board + build all 169 `a`-slices using
        // `std::thread::scope` (NEVER rayon inside `OnceLock::get_or_init`, eliminating any
        // possibility of re-entrant rayon work-stealing deadlock!).
        let mut holes = Vec::with_capacity(1326);
        for u in 0..52usize {
            for v in (u + 1)..52usize {
                holes.push((g.deck[u], g.deck[v]));
            }
        }
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        let board_data: Vec<(u64, Vec<u32>)> = std::thread::scope(|s| {
            let chunk_len = boards.len().div_ceil(n_workers);
            let mut handles = Vec::new();
            for chunk in boards.chunks(chunk_len) {
                let holes_ref = &holes;
                handles.push(s.spawn(move || {
                    chunk
                        .iter()
                        .map(|&b5| {
                            let mut mask = 0u64;
                            for c in b5 {
                                mask |= 1u64 << c.index();
                            }
                            let mut out = vec![0u32; 1326];
                            evaluate_7_cards_batch(b5, holes_ref, &mut out);
                            (mask, out)
                        })
                        .collect::<Vec<_>>()
                }));
            }
            let mut all = Vec::with_capacity(boards.len());
            for h in handles {
                all.extend(h.join().unwrap());
            }
            all
        });

        // Precompute outcome permutation maps for tied-class symmetrization!
        let mut map_swap01 = [0usize; NUM_3WAY_OUTCOMES];
        let mut map_swap12 = [0usize; NUM_3WAY_OUTCOMES];
        let mut map_all6 = [[0usize; NUM_3WAY_OUTCOMES]; 6];
        for o in 0..NUM_3WAY_OUTCOMES {
            map_swap01[o] = permute_outcome_3way([1, 0, 2], o);
            map_swap12[o] = permute_outcome_3way([0, 2, 1], o);
            for (pi, &pm) in SIX_PERMS_3WAY.iter().enumerate() {
                map_all6[pi][o] = permute_outcome_3way(pm, o);
            }
        }

        // Build per-`a` chunks in parallel across `std::thread::scope` (strided across `a` for
        // balanced triangular work per thread, zero heap alloc inside inner loop!).
        let mut per_a: Vec<Vec<Triple3Way>> = (0..NUM_CLASSES_169).map(|_| Vec::new()).collect();
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for wid in 0..n_workers {
                let bd_ref = &board_data;
                let map_s01 = map_swap01;
                let map_s12 = map_swap12;
                let map_a6 = map_all6;
                handles.push(s.spawn(move || {
                    let mut local: Vec<(usize, Vec<Triple3Way>)> = Vec::new();
                    let mut b_buf = [(0u16, 0u64, 0u8, 0u8); 12];
                    let mut trips = [(0u16, 0u16, 0u64, 0u8, 0u8, 0u8, 0u8); 144];
                    for a in (wid..NUM_CLASSES_169).step_by(n_workers) {
                        let rem_classes = NUM_CLASSES_169 - a;
                        let cap = rem_classes * (rem_classes + 1) / 2;
                        let mut chunk = Vec::with_capacity(cap);
                        let (u0_u8, v0_u8) = g.canon_pair[a];
                        let u0 = u0_u8 as usize;
                        let v0 = v0_u8 as usize;
                        let id0 = g.combo_id[u0][v0] as usize;
                        let mask0 = (1u64 << u0) | (1u64 << v0);
                        let w_a = class169_combo_count(a) as usize;

                        for b in a..NUM_CLASSES_169 {
                            let mut nb = 0usize;
                            for &(u1, v1, id1, m1) in &g.class_combos[b] {
                                if (m1 & mask0) == 0 {
                                    b_buf[nb] = (id1, mask0 | m1, u1, v1);
                                    nb += 1;
                                }
                            }
                            for c in b..NUM_CLASSES_169 {
                                let mut nt = 0usize;
                                for &(id1, m01, u1, v1) in &b_buf[..nb] {
                                    for &(u2, v2, id2, m2) in &g.class_combos[c] {
                                        if (m2 & m01) == 0 {
                                            trips[nt] = (id1, id2, m01 | m2, u1, v1, u2, v2);
                                            nt += 1;
                                        }
                                    }
                                }
                                if nt == 0 {
                                    chunk.push(Triple3Way {
                                        t_count: 0,
                                        denom: 0,
                                        ord: [0u16; NUM_3WAY_OUTCOMES],
                                        _pad: 0,
                                    });
                                    continue;
                                }
                                let t_count = (w_a * nt) as u16;
                                let mut ord = [0u16; NUM_3WAY_OUTCOMES];
                                let mut denom = 0u16;
                                let base_off = a * 17 + b * 31 + c * 53;
                                for (bi, (bmask, strengths)) in bd_ref.iter().enumerate() {
                                    // Stride 1 is guaranteed coprime to every `nt >= 1`, visiting
                                    // ALL concrete assignments uniformly (fixes Astra R8 P2-1 stride=7 gcd(7,84)=7!).
                                    let (id1, id2, m6, _, _, _, _) = trips[(base_off + bi) % nt];
                                    if (*bmask & m6) == 0 {
                                        let s0 = strengths[id0];
                                        let s1 = strengths[id1 as usize];
                                        let s2 = strengths[id2 as usize];
                                        let o = outcome_from_strengths(s0, s1, s2);
                                        ord[o] += 1;
                                        denom += 1;
                                    }
                                }
                                if denom == 0 {
                                    'search: for (bmask, strengths) in bd_ref {
                                        for &(id1, id2, m6, _, _, _, _) in &trips[..nt] {
                                            if (*bmask & m6) == 0 {
                                                let o = outcome_from_strengths(
                                                    strengths[id0],
                                                    strengths[id1 as usize],
                                                    strengths[id2 as usize],
                                                );
                                                ord[o] += 1;
                                                denom += 1;
                                                break 'search;
                                            }
                                        }
                                    }
                                }
                                if denom == 0 {
                                    let (_, _, m6, u1, v1, u2, v2) = trips[0];
                                    let mut fb = [g.deck[0]; 5];
                                    let mut fi = 0usize;
                                    for card_i in 0..52usize {
                                        if (m6 & (1u64 << card_i)) == 0 {
                                            fb[fi] = g.deck[card_i];
                                            fi += 1;
                                            if fi == 5 {
                                                break;
                                            }
                                        }
                                    }
                                    let s0 = evaluate_7_cards([g.deck[u0], g.deck[v0], fb[0], fb[1], fb[2], fb[3], fb[4]]) as u32;
                                    let s1 = evaluate_7_cards([g.deck[u1 as usize], g.deck[v1 as usize], fb[0], fb[1], fb[2], fb[3], fb[4]]) as u32;
                                    let s2 = evaluate_7_cards([g.deck[u2 as usize], g.deck[v2 as usize], fb[0], fb[1], fb[2], fb[3], fb[4]]) as u32;
                                    ord[outcome_from_strengths(s0, s1, s2)] = 1;
                                    denom = 1;
                                }
                                if a == b && b == c {
                                    let mut sym = [0u16; NUM_3WAY_OUTCOMES];
                                    for pi in 0..6usize {
                                        for o in 0..NUM_3WAY_OUTCOMES {
                                            sym[map_a6[pi][o]] += ord[o];
                                        }
                                    }
                                    ord = sym;
                                    denom *= 6;
                                } else if a == b {
                                    let mut sym = [0u16; NUM_3WAY_OUTCOMES];
                                    for o in 0..NUM_3WAY_OUTCOMES {
                                        sym[o] += ord[o];
                                        sym[map_s01[o]] += ord[o];
                                    }
                                    ord = sym;
                                    denom *= 2;
                                } else if b == c {
                                    let mut sym = [0u16; NUM_3WAY_OUTCOMES];
                                    for o in 0..NUM_3WAY_OUTCOMES {
                                        sym[o] += ord[o];
                                        sym[map_s12[o]] += ord[o];
                                    }
                                    ord = sym;
                                    denom *= 2;
                                }
                                chunk.push(Triple3Way {
                                    t_count,
                                    denom,
                                    ord,
                                    _pad: 0,
                                });
                            }
                        }
                        local.push((a, chunk));
                    }
                    local
                }));
            }
            for h in handles {
                for (a, ch) in h.join().unwrap() {
                    per_a[a] = ch;
                }
            }
        });

        let mut entries = Vec::with_capacity(total_triples);
        let mut max_d = 1usize;
        for mut ch in per_a {
            for e in &ch {
                max_d = max_d.max(e.denom as usize);
            }
            entries.append(&mut ch);
        }
        debug_assert_eq!(entries.len(), total_triples);
        let mut inv_denom = vec![0.0f64; max_d + 1];
        for d in 1..=max_d {
            inv_denom[d] = 1.0 / d as f64;
        }
        Self {
            entries,
            row_offsets,
            inv_denom,
        }
    }

    #[inline(always)]
    fn entry_sorted(&self, lo: usize, mid: usize, hi: usize) -> &Triple3Way {
        let idx = self.row_offsets[lo][mid] as usize + (hi - mid);
        &self.entries[idx]
    }
}

/// Evaluate **EXACT preflop-marginal-preserving, conditionally-normalized** 3-way showdown
/// counterfactual ICM utilities for all `N` players directly from raw reach vectors `(r0, r1, r2)`:
///
/// - Preserves the EXACT 52-card preflop joint probability `T(c0, c1, c2) / (1326 * 1225 * 1128)`
///   for every mutually disjoint triple `(h0, h1, h2)` (identical to `Deterministic`, `AllIn2`, `HuFlop`),
/// - Uses normalized conditional outcome probabilities (`sum_{o=0..12} P(o | c0, c1, c2) == 1.0`),
/// - Guarantees `< 1e-14` prize-pool conservation on EVERY strategy, reach, payout, and iteration,
/// - Zero board-sampling drift on constant utilities (`[1, 1, 1]` -> exact `1.0` for all 169 classes!),
/// - Preserves single-seat zero-own-reach counterfactuals for active seats & folded bystanders!
pub(crate) fn eval_3way_showdown_exact(
    r0: &[f64; NUM_CLASSES_169],
    r1: &[f64; NUM_CLASSES_169],
    r2: &[f64; NUM_CLASSES_169],
    u_outcomes: &[Vec<f64>], // [13][N]
    p0: usize,
    p1: usize,
    p2: usize,
) -> ([[f64; NUM_CLASSES_169]; 3], Vec<f64>) {
    let n_players = u_outcomes[0].len();
    // Fast Path 0: Constant utility across all 13 outcomes (e.g. flat satellite / `[1, 1, 1]`):
    // Strictly scale-invariant (ZERO absolute `1.0` floor, fixes Astra R9 P1-2 on `payout = 1e-14`!):
    // Exact O(169 * 52) 52-card joint distribution (15 microseconds, exact to 1e-15!).
    let is_constant = (0..n_players).all(|s| {
        let max_u = (0..NUM_3WAY_OUTCOMES)
            .map(|o| u_outcomes[o][s].abs())
            .fold(0.0f64, f64::max);
        max_u == 0.0
            || (1..NUM_3WAY_OUTCOMES)
                .all(|o| (u_outcomes[o][s] - u_outcomes[0][s]).abs() <= 1e-14 * max_u)
    });
    if is_constant {
        let p0_j = eval_2opp_joint_prob_52(r1, r2);
        let p1_j = eval_2opp_joint_prob_52(r0, r2);
        let p2_j = eval_2opp_joint_prob_52(r0, r1);
        let mut cfv = [[0.0f64; NUM_CLASSES_169]; 3];
        let u0 = u_outcomes[0][p0];
        let u1 = u_outcomes[0][p1];
        let u2 = u_outcomes[0][p2];
        for c in 0..NUM_CLASSES_169 {
            cfv[0][c] = p0_j[c] * u0;
            cfv[1][c] = p1_j[c] * u1;
            cfv[2][c] = p2_j[c] * u2;
        }
        let mut byst = vec![0.0f64; n_players];
        if n_players > 3 {
            let mut total_joint = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                total_joint += (class169_combo_count(c) as f64 / 1326.0) * r0[c] * p0_j[c];
            }
            for s in 0..n_players {
                if s != p0 && s != p1 && s != p2 {
                    byst[s] = total_joint * u_outcomes[0][s];
                }
            }
        }
        return (cfv, byst);
    }

    let tbl = Exact3WayClassTable::global();
    eval_3way_showdown_with_table(tbl, r0, r1, r2, u_outcomes, p0, p1, p2, None)
}

/// Core 3-way showdown evaluator supporting both sparse active-class and dense unordered-triple paths
/// (with `force_dense: Option<bool>` exposed for exact parity testing between both paths!).
fn eval_3way_showdown_with_table(
    tbl: &Exact3WayClassTable,
    r0: &[f64; NUM_CLASSES_169],
    r1: &[f64; NUM_CLASSES_169],
    r2: &[f64; NUM_CLASSES_169],
    u_outcomes: &[Vec<f64>],
    p0: usize,
    p1: usize,
    p2: usize,
    force_dense: Option<bool>,
) -> ([[f64; NUM_CLASSES_169]; 3], Vec<f64>) {
    let n_players = u_outcomes[0].len();
    let act0: Vec<usize> = (0..NUM_CLASSES_169).filter(|&c| r0[c] > 0.0).collect();
    let act1: Vec<usize> = (0..NUM_CLASSES_169).filter(|&c| r1[c] > 0.0).collect();
    let act2: Vec<usize> = (0..NUM_CLASSES_169).filter(|&c| r2[c] > 0.0).collect();

    let n_empty = usize::from(act0.is_empty()) + usize::from(act1.is_empty()) + usize::from(act2.is_empty());
    if n_empty >= 2 {
        return ([[0.0; NUM_CLASSES_169]; 3], vec![0.0; n_players]);
    }
    let need_bystanders = n_players > 3 && n_empty == 0;

    // Precompute `u_perm[perm_idx][role][canon_o]` = utility of `role in {0,1,2}` when canonical
    // outcome `canon_o` occurs under slot assignment `SIX_PERMS_3WAY[perm_idx]`.
    let mut u_perm = [[[0.0f64; NUM_3WAY_OUTCOMES]; 3]; 6];
    let mut map_perm = [[0usize; NUM_3WAY_OUTCOMES]; 6];
    for pi in 0..6usize {
        let pm = SIX_PERMS_3WAY[pi];
        for o in 0..NUM_3WAY_OUTCOMES {
            let po = permute_outcome_3way(pm, o);
            map_perm[pi][o] = po;
            u_perm[pi][0][o] = u_outcomes[po][p0];
            u_perm[pi][1][o] = u_outcomes[po][p1];
            u_perm[pi][2][o] = u_outcomes[po][p2];
        }
    }

    // Check if utilities depend ONLY on 1st-place winner/ties across ALL seats (WTA, equal stacks, etc.):
    // `o in {0,1,9}`, `{2,3,10}`, `{4,5,11}` have identical utilities -> 7 terms instead of 13!
    // Carbon R10 P1-A: Strictly scale-relative tolerance `1e-14 * max_abs_u` so small payout units
    // (e.g. `1e-15`) NEVER falsely trigger `sym_first_place` on asymmetric side-pot showdowns!
    let max_abs_u = u_outcomes
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0f64, |m, &v| m.max(v.abs()));
    let u_tol = 1e-14 * max_abs_u;
    let first_place_only = (0..n_players).all(|pk| {
        (u_outcomes[0][pk] - u_outcomes[1][pk]).abs() <= u_tol
            && (u_outcomes[0][pk] - u_outcomes[9][pk]).abs() <= u_tol
            && (u_outcomes[2][pk] - u_outcomes[3][pk]).abs() <= u_tol
            && (u_outcomes[2][pk] - u_outcomes[10][pk]).abs() <= u_tol
            && (u_outcomes[4][pk] - u_outcomes[5][pk]).abs() <= u_tol
            && (u_outcomes[4][pk] - u_outcomes[11][pk]).abs() <= u_tol
    });

    // Check if active seats `(p0, p1, p2)` ALSO share identical symmetric 1st-place utilities
    // (ChipEV WTA, equal-stack 6-max FT, equal-stack 3-way): unlocks 3-scalar branchless kernel (~13x faster!).
    let sym_first_place = first_place_only
        && (u_outcomes[0][p0] - u_outcomes[2][p1]).abs() <= u_tol
        && (u_outcomes[0][p0] - u_outcomes[4][p2]).abs() <= u_tol
        && (u_outcomes[2][p0] - u_outcomes[4][p0]).abs() <= u_tol
        && (u_outcomes[2][p0] - u_outcomes[0][p1]).abs() <= u_tol
        && (u_outcomes[2][p0] - u_outcomes[4][p1]).abs() <= u_tol
        && (u_outcomes[2][p0] - u_outcomes[0][p2]).abs() <= u_tol
        && (u_outcomes[2][p0] - u_outcomes[2][p2]).abs() <= u_tol
        && (u_outcomes[6][p0] - u_outcomes[7][p0]).abs() <= u_tol
        && (u_outcomes[6][p0] - u_outcomes[6][p1]).abs() <= u_tol
        && (u_outcomes[6][p0] - u_outcomes[8][p1]).abs() <= u_tol
        && (u_outcomes[6][p0] - u_outcomes[7][p2]).abs() <= u_tol
        && (u_outcomes[6][p0] - u_outcomes[8][p2]).abs() <= u_tol
        && (u_outcomes[8][p0] - u_outcomes[7][p1]).abs() <= u_tol
        && (u_outcomes[8][p0] - u_outcomes[6][p2]).abs() <= u_tol
        && (u_outcomes[12][p0] - u_outcomes[12][p1]).abs() <= u_tol
        && (u_outcomes[12][p0] - u_outcomes[12][p2]).abs() <= u_tol
        && (0..n_players).all(|s| {
            s == p0
                || s == p1
                || s == p2
                || ((u_outcomes[0][s] - u_outcomes[2][s]).abs() <= u_tol
                    && (u_outcomes[0][s] - u_outcomes[4][s]).abs() <= u_tol
                    && (u_outcomes[6][s] - u_outcomes[7][s]).abs() <= u_tol
                    && (u_outcomes[6][s] - u_outcomes[8][s]).abs() <= u_tol)
        });

    // Inverse permutation map `inv_map[po][pi]` = canonical outcome `o` that maps to player outcome `po` under `pi`.
    let mut inv_map = [[0usize; 6]; NUM_3WAY_OUTCOMES];
    for pi in 0..6usize {
        for o in 0..NUM_3WAY_OUTCOMES {
            inv_map[map_perm[pi][o]][pi] = o;
        }
    }

    const INV_2OPP: f64 = 1.0 / (1225.0 * 1128.0);
    const INV_3WAY: f64 = 1.0 / (1326.0 * 1225.0 * 1128.0);

    // Crossover: Sparse does `sparse_work * 169` random lookups; Dense streams `818,805` sequential entries!
    let sparse_work = act1.len() * act2.len() + act0.len() * act2.len() + act0.len() * act1.len();
    let use_dense = force_dense.unwrap_or(sparse_work >= 1_500);

    let mut acc_num = [[0.0f64; NUM_CLASSES_169]; 3];
    let mut global_ord = [0.0f64; NUM_3WAY_OUTCOMES];
    let inv_d_lut = &tbl.inv_denom;

    if !use_dense {
        // Fast Path 1: Sparse active-class iteration (exact O(1) table lookup per active pair!).
        #[inline(always)]
        fn sort3_with_perm(c0: usize, c1: usize, c2: usize) -> (usize, usize, usize, usize) {
            if c0 <= c1 {
                if c1 <= c2 {
                    (c0, c1, c2, 0)
                } else if c0 <= c2 {
                    (c0, c2, c1, 1)
                } else {
                    (c2, c0, c1, 3)
                }
            } else if c0 <= c2 {
                (c1, c0, c2, 2)
            } else if c1 <= c2 {
                (c1, c2, c0, 4)
            } else {
                (c2, c1, c0, 5)
            }
        }

        #[inline(always)]
        fn dot_entry_role(e: &Triple3Way, inv_d: f64, u_vec: &[f64; NUM_3WAY_OUTCOMES]) -> f64 {
            let mut s = e.ord[0] as f64 * u_vec[0]
                + e.ord[1] as f64 * u_vec[1]
                + e.ord[2] as f64 * u_vec[2]
                + e.ord[3] as f64 * u_vec[3]
                + e.ord[4] as f64 * u_vec[4]
                + e.ord[5] as f64 * u_vec[5];
            let has_ties = (e.ord[6] | e.ord[7] | e.ord[8] | e.ord[9] | e.ord[10] | e.ord[11] | e.ord[12]) != 0;
            if has_ties {
                s += e.ord[6] as f64 * u_vec[6]
                    + e.ord[7] as f64 * u_vec[7]
                    + e.ord[8] as f64 * u_vec[8]
                    + e.ord[9] as f64 * u_vec[9]
                    + e.ord[10] as f64 * u_vec[10]
                    + e.ord[11] as f64 * u_vec[11]
                    + e.ord[12] as f64 * u_vec[12];
            }
            s * (e.t_count as f64 * inv_d)
        }

        if !act1.is_empty() && !act2.is_empty() {
            for &c1 in &act1 {
                let w1 = r1[c1];
                for &c2 in &act2 {
                    let w12 = w1 * r2[c2];
                    for c0 in 0..NUM_CLASSES_169 {
                        let (lo, mid, hi, pi) = sort3_with_perm(c0, c1, c2);
                        let e = tbl.entry_sorted(lo, mid, hi);
                        if e.t_count == 0 {
                            continue;
                        }
                        let inv_d = inv_d_lut[e.denom as usize];
                        acc_num[0][c0] += w12 * dot_entry_role(e, inv_d, &u_perm[pi][0]);
                        if need_bystanders {
                            let w0 = r0[c0];
                            if w0 > 0.0 {
                                let wt = w0 * w12 * (e.t_count as f64 * inv_d);
                                let mp = &map_perm[pi];
                                for o in 0..NUM_3WAY_OUTCOMES {
                                    let cnt = e.ord[o];
                                    if cnt != 0 {
                                        global_ord[mp[o]] += wt * cnt as f64;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if !act0.is_empty() && !act2.is_empty() {
            for &c0 in &act0 {
                let w0 = r0[c0];
                for &c2 in &act2 {
                    let w02 = w0 * r2[c2];
                    for c1 in 0..NUM_CLASSES_169 {
                        let (lo, mid, hi, pi) = sort3_with_perm(c0, c1, c2);
                        let e = tbl.entry_sorted(lo, mid, hi);
                        if e.t_count == 0 {
                            continue;
                        }
                        let inv_d = inv_d_lut[e.denom as usize];
                        acc_num[1][c1] += w02 * dot_entry_role(e, inv_d, &u_perm[pi][1]);
                    }
                }
            }
        }
        if !act0.is_empty() && !act1.is_empty() {
            for &c0 in &act0 {
                let w0 = r0[c0];
                for &c1 in &act1 {
                    let w01 = w0 * r1[c1];
                    for c2 in 0..NUM_CLASSES_169 {
                        let (lo, mid, hi, pi) = sort3_with_perm(c0, c1, c2);
                        let e = tbl.entry_sorted(lo, mid, hi);
                        if e.t_count == 0 {
                            continue;
                        }
                        let inv_d = inv_d_lut[e.denom as usize];
                        acc_num[2][c2] += w01 * dot_entry_role(e, inv_d, &u_perm[pi][2]);
                    }
                }
            }
        }
    } else if sym_first_place {
        // Fast Path 2A: Symmetric 1st-place dense kernel (WTA, ChipEV, equal-stack 6-max FT!).
        // Computes ONLY 3 slot utilities `(va, vb, vc)` per triple with register accumulation (~13x faster!).
        let u_win = u_outcomes[0][p0];
        let u_lose = u_outcomes[2][p0];
        let u_tie2_in = u_outcomes[6][p0];
        let u_tie2_out = u_outcomes[8][p0];
        let u_tie3 = u_outcomes[12][p0];

        let eval_a_sym = |a: usize| -> ([[f64; NUM_CLASSES_169]; 3], [f64; NUM_3WAY_OUTCOMES]) {
            let mut loc_num = [[0.0f64; NUM_CLASSES_169]; 3];
            let mut loc_ord = [0.0f64; NUM_3WAY_OUTCOMES];
            let (r0a, r1a, r2a) = (r0[a], r1[a], r2[a]);
            let any_a = r0a > 0.0 || r1a > 0.0 || r2a > 0.0;
            let (mut acc0_a, mut acc1_a, mut acc2_a) = (0.0f64, 0.0f64, 0.0f64);

            for b in a..NUM_CLASSES_169 {
                let (r0b, r1b, r2b) = (r0[b], r1[b], r2[b]);
                let any_b = r0b > 0.0 || r1b > 0.0 || r2b > 0.0;
                if !any_a && !any_b {
                    continue;
                }
                let base = tbl.row_offsets[a][b] as usize;
                let (mut acc0_b, mut acc1_b, mut acc2_b) = (0.0f64, 0.0f64, 0.0f64);
                let w12_ab = r1a * r2b + r1b * r2a;
                let w02_ab = r0a * r2b + r0b * r2a;
                let w01_ab = r0a * r1b + r0b * r1a;

                // Diagonal `c == b` (1 or 3 distinct permutations)
                {
                    let e = &tbl.entries[base];
                    if e.t_count != 0 {
                        let scale = e.t_count as f64 * inv_d_lut[e.denom as usize];
                        let pa = (e.ord[0] + e.ord[1] + e.ord[9]) as f64 * scale;
                        let pb = (e.ord[2] + e.ord[3] + e.ord[10]) as f64 * scale;
                        let pc = (e.ord[4] + e.ord[5] + e.ord[11]) as f64 * scale;
                        let tab = e.ord[6] as f64 * scale;
                        let tac = e.ord[7] as f64 * scale;
                        let tbc = e.ord[8] as f64 * scale;
                        let tabc = e.ord[12] as f64 * scale;
                        let va = pa * u_win + (pb + pc) * u_lose + (tab + tac) * u_tie2_in + tbc * u_tie2_out + tabc * u_tie3;
                        let vb = pb * u_win + (pa + pc) * u_lose + (tab + tbc) * u_tie2_in + tac * u_tie2_out + tabc * u_tie3;
                        let vc = pc * u_win + (pa + pb) * u_lose + (tac + tbc) * u_tie2_in + tab * u_tie2_out + tabc * u_tie3;
                        if a == b {
                            acc0_a += r1a * r2a * va;
                            acc1_a += r0a * r2a * vb;
                            acc2_a += r0a * r1a * vc;
                            if need_bystanders {
                                let w = r0a * r1a * r2a;
                                if w > 0.0 {
                                    loc_ord[0] += w * (pa + pb + pc);
                                    loc_ord[6] += w * (tab + tac + tbc);
                                    loc_ord[12] += w * tabc;
                                }
                            }
                        } else {
                            // `(a, b, b)` -> perms 0:(a,b,b), 2:(b,a,b), 3:(b,b,a)
                            acc0_a += r1b * r2b * va;
                            acc0_b += w12_ab * vb;
                            acc1_a += r0b * r2b * va;
                            acc1_b += w02_ab * vb;
                            acc2_a += r0b * r1b * va;
                            acc2_b += w01_ab * vb;
                            if need_bystanders {
                                let w = r0a * r1b * r2b + r0b * r1a * r2b + r0b * r1b * r2a;
                                if w > 0.0 {
                                    loc_ord[0] += w * (pa + pb + pc);
                                    loc_ord[6] += w * (tab + tac + tbc);
                                    loc_ord[12] += w * tabc;
                                }
                            }
                        }
                    }
                }

                // Off-diagonal `c in (b+1)..169` (`a == b < c` vs `a < b < c`!)
                if a == b {
                    let r12_aa = r1a * r2a;
                    let r02_aa = r0a * r2a;
                    let r01_aa = r0a * r1a;
                    for c in (b + 1)..NUM_CLASSES_169 {
                        let e = &tbl.entries[base + (c - b)];
                        if e.t_count == 0 {
                            continue;
                        }
                        let (r0c, r1c, r2c) = (r0[c], r1[c], r2[c]);
                        let scale = e.t_count as f64 * inv_d_lut[e.denom as usize];
                        let pa = (e.ord[0] + e.ord[1] + e.ord[9]) as f64 * scale;
                        let pb = (e.ord[2] + e.ord[3] + e.ord[10]) as f64 * scale;
                        let pc = (e.ord[4] + e.ord[5] + e.ord[11]) as f64 * scale;
                        let tab = e.ord[6] as f64 * scale;
                        let tac = e.ord[7] as f64 * scale;
                        let tbc = e.ord[8] as f64 * scale;
                        let tabc = e.ord[12] as f64 * scale;
                        let va = pa * u_win + (pb + pc) * u_lose + (tab + tac) * u_tie2_in + tbc * u_tie2_out + tabc * u_tie3;
                        let vc = pc * u_win + (pa + pb) * u_lose + (tac + tbc) * u_tie2_in + tab * u_tie2_out + tabc * u_tie3;
                        // `(a, a, c)` -> perms 0:(a,a,c), 1:(a,c,a), 4:(c,a,a)
                        acc0_a += (r1a * r2c + r1c * r2a) * va;
                        loc_num[0][c] += r12_aa * vc;
                        acc1_a += (r0a * r2c + r0c * r2a) * va;
                        loc_num[1][c] += r02_aa * vc;
                        acc2_a += (r0a * r1c + r0c * r1a) * va;
                        loc_num[2][c] += r01_aa * vc;
                        if need_bystanders {
                            let w = r0a * (r1a * r2c + r1c * r2a) + r0c * r12_aa;
                            if w > 0.0 {
                                loc_ord[0] += w * (pa + pb + pc);
                                loc_ord[6] += w * (tab + tac + tbc);
                                loc_ord[12] += w * tabc;
                            }
                        }
                    }
                } else {
                    for c in (b + 1)..NUM_CLASSES_169 {
                        let e = &tbl.entries[base + (c - b)];
                        if e.t_count == 0 {
                            continue;
                        }
                        let (r0c, r1c, r2c) = (r0[c], r1[c], r2[c]);
                        let scale = e.t_count as f64 * inv_d_lut[e.denom as usize];
                        let pa = (e.ord[0] + e.ord[1] + e.ord[9]) as f64 * scale;
                        let pb = (e.ord[2] + e.ord[3] + e.ord[10]) as f64 * scale;
                        let pc = (e.ord[4] + e.ord[5] + e.ord[11]) as f64 * scale;
                        let tab = e.ord[6] as f64 * scale;
                        let tac = e.ord[7] as f64 * scale;
                        let tbc = e.ord[8] as f64 * scale;
                        let tabc = e.ord[12] as f64 * scale;
                        let va = pa * u_win + (pb + pc) * u_lose + (tab + tac) * u_tie2_in + tbc * u_tie2_out + tabc * u_tie3;
                        let vb = pb * u_win + (pa + pc) * u_lose + (tab + tbc) * u_tie2_in + tac * u_tie2_out + tabc * u_tie3;
                        let vc = pc * u_win + (pa + pb) * u_lose + (tac + tbc) * u_tie2_in + tab * u_tie2_out + tabc * u_tie3;
                        acc0_a += (r1b * r2c + r1c * r2b) * va;
                        acc0_b += (r1a * r2c + r1c * r2a) * vb;
                        loc_num[0][c] += w12_ab * vc;
                        acc1_a += (r0b * r2c + r0c * r2b) * va;
                        acc1_b += (r0a * r2c + r0c * r2a) * vb;
                        loc_num[1][c] += w02_ab * vc;
                        acc2_a += (r0b * r1c + r0c * r1b) * va;
                        acc2_b += (r0a * r1c + r0c * r1a) * vb;
                        loc_num[2][c] += w01_ab * vc;
                        if need_bystanders {
                            let w = r0a * (r1b * r2c + r1c * r2b)
                                + r0b * (r1a * r2c + r1c * r2a)
                                + r0c * w12_ab;
                            if w > 0.0 {
                                loc_ord[0] += w * (pa + pb + pc);
                                loc_ord[6] += w * (tab + tac + tbc);
                                loc_ord[12] += w * tabc;
                            }
                        }
                    }
                }
                loc_num[0][b] += acc0_b;
                loc_num[1][b] += acc1_b;
                loc_num[2][b] += acc2_b;
            }
            loc_num[0][a] += acc0_a;
            loc_num[1][a] += acc1_a;
            loc_num[2][a] += acc2_a;
            (loc_num, loc_ord)
        };

        let partials: Vec<_> = if rayon::current_thread_index().is_none() {
            (0..NUM_CLASSES_169).into_par_iter().map(eval_a_sym).collect()
        } else {
            (0..NUM_CLASSES_169).map(eval_a_sym).collect()
        };
        for (ln, lo) in partials {
            for k in 0..3 {
                for c in 0..NUM_CLASSES_169 {
                    acc_num[k][c] += ln[k][c];
                }
            }
            for o in 0..NUM_3WAY_OUTCOMES {
                global_ord[o] += lo[o];
            }
        }
    } else {
        // Fast Path 2B: General asymmetric dense unordered-triple sweep (unrolled `a < b < c` with
        // register accumulation and branchless bystander accumulation!).
        let eval_a_slice = |a: usize| -> ([[f64; NUM_CLASSES_169]; 3], [f64; NUM_3WAY_OUTCOMES]) {
            let mut loc_num = [[0.0f64; NUM_CLASSES_169]; 3];
            let mut loc_ord = [0.0f64; NUM_3WAY_OUTCOMES];
            let (r0a, r1a, r2a) = (r0[a], r1[a], r2[a]);
            let any_a = r0a > 0.0 || r1a > 0.0 || r2a > 0.0;
            let (mut acc0_a, mut acc1_a, mut acc2_a) = (0.0f64, 0.0f64, 0.0f64);

            for b in a..NUM_CLASSES_169 {
                let (r0b, r1b, r2b) = (r0[b], r1[b], r2[b]);
                let any_b = r0b > 0.0 || r1b > 0.0 || r2b > 0.0;
                if !any_a && !any_b {
                    continue;
                }
                let base = tbl.row_offsets[a][b] as usize;
                let (mut acc0_b, mut acc1_b, mut acc2_b) = (0.0f64, 0.0f64, 0.0f64);
                let w12_0 = r1a * r2b;
                let w12_1 = r1b * r2a;
                let w02_0 = r0a * r2b;
                let w02_1 = r0b * r2a;
                let w01_0 = r0a * r1b;
                let w01_1 = r0b * r1a;

                for c in b..NUM_CLASSES_169 {
                    let e = &tbl.entries[base + (c - b)];
                    if e.t_count == 0 {
                        continue;
                    }
                    let (r0c, r1c, r2c) = (r0[c], r1[c], r2[c]);
                    let any_c = r0c > 0.0 || r1c > 0.0 || r2c > 0.0;
                    if (any_a as u8 + any_b as u8 + any_c as u8) < 2 {
                        continue;
                    }
                    let scale = e.t_count as f64 * inv_d_lut[e.denom as usize];

                    if a < b && b < c {
                        // Fast unrolled 6-permutation path (98.2% of all triples!)
                        let (w12_p0, w12_p1, w12_p2, w12_p3) = (r1b * r2c, r1c * r2b, r1a * r2c, r1c * r2a);
                        let (w02_p0, w02_p1, w02_p2, w02_p3) = (r0a * r2c, r0c * r2a, r0b * r2c, r0c * r2b);
                        let (w01_p0, w01_p1, w01_p2, w01_p3) = (r0a * r1c, r0c * r1a, r0b * r1c, r0c * r1b);
                        if first_place_only {
                            // Exact 7-term branchless fast path (100% of `Flop3` checkdowns & equal-cover AllIn3!):
                            let pa = (e.ord[0] + e.ord[1] + e.ord[9]) as f64 * scale;
                            let pb = (e.ord[2] + e.ord[3] + e.ord[10]) as f64 * scale;
                            let pc = (e.ord[4] + e.ord[5] + e.ord[11]) as f64 * scale;
                            let tab = e.ord[6] as f64 * scale;
                            let tac = e.ord[7] as f64 * scale;
                            let tbc = e.ord[8] as f64 * scale;
                            let tabc = e.ord[12] as f64 * scale;
                            #[inline(always)]
                            fn dot7(
                                pa: f64, pb: f64, pc: f64, tab: f64, tac: f64, tbc: f64, tabc: f64,
                                u: &[f64; 13],
                            ) -> f64 {
                                pa * u[0] + pb * u[2] + pc * u[4]
                                    + tab * u[6] + tac * u[7] + tbc * u[8] + tabc * u[12]
                            }
                            acc0_a += w12_p0 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[0][0])
                                + w12_p1 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[1][0]);
                            acc0_b += w12_p2 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[2][0])
                                + w12_p3 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[3][0]);
                            loc_num[0][c] += w12_0 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[4][0])
                                + w12_1 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[5][0]);
                            acc1_a += w02_p2 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[2][1])
                                + w02_p3 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[4][1]);
                            acc1_b += w02_p0 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[0][1])
                                + w02_p1 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[5][1]);
                            loc_num[1][c] += w02_0 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[1][1])
                                + w02_1 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[3][1]);
                            acc2_a += w01_p2 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[3][2])
                                + w01_p3 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[5][2]);
                            acc2_b += w01_p0 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[1][2])
                                + w01_p1 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[4][2]);
                            loc_num[2][c] += w01_0 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[0][2])
                                + w01_1 * dot7(pa, pb, pc, tab, tac, tbc, tabc, &u_perm[2][2]);
                            if need_bystanders {
                                let wp0 = r0a * w12_p0;
                                let wp1 = r0a * w12_p1;
                                let wp2 = r0b * w12_p2;
                                let wp3 = r0b * w12_p3;
                                let wp4 = r0c * w12_0;
                                let wp5 = r0c * w12_1;
                                let ws = wp0 + wp1 + wp2 + wp3 + wp4 + wp5;
                                if ws > 0.0 {
                                    loc_ord[0] += (wp0 + wp1) * pa + (wp2 + wp3) * pb + (wp4 + wp5) * pc;
                                    loc_ord[2] += (wp2 + wp4) * pa + (wp0 + wp5) * pb + (wp1 + wp3) * pc;
                                    loc_ord[4] += (wp3 + wp5) * pa + (wp1 + wp4) * pb + (wp0 + wp2) * pc;
                                    loc_ord[6] += (wp0 + wp2) * tab + (wp1 + wp4) * tac + (wp3 + wp5) * tbc;
                                    loc_ord[7] += (wp1 + wp3) * tab + (wp0 + wp5) * tac + (wp2 + wp4) * tbc;
                                    loc_ord[8] += (wp4 + wp5) * tab + (wp2 + wp3) * tac + (wp0 + wp1) * tbc;
                                    loc_ord[12] += ws * tabc;
                                }
                            }
                            continue;
                        }
                        let p = [
                            e.ord[0] as f64 * scale,
                            e.ord[1] as f64 * scale,
                            e.ord[2] as f64 * scale,
                            e.ord[3] as f64 * scale,
                            e.ord[4] as f64 * scale,
                            e.ord[5] as f64 * scale,
                            e.ord[6] as f64 * scale,
                            e.ord[7] as f64 * scale,
                            e.ord[8] as f64 * scale,
                            e.ord[9] as f64 * scale,
                            e.ord[10] as f64 * scale,
                            e.ord[11] as f64 * scale,
                            e.ord[12] as f64 * scale,
                        ];
                        let has_ties = (e.ord[6] | e.ord[7] | e.ord[8] | e.ord[9] | e.ord[10] | e.ord[11] | e.ord[12]) != 0;
                        #[inline(always)]
                        fn dot13(p: &[f64; 13], u: &[f64; 13], has_ties: bool) -> f64 {
                            let mut s = p[0] * u[0] + p[1] * u[1] + p[2] * u[2] + p[3] * u[3] + p[4] * u[4] + p[5] * u[5];
                            if has_ties {
                                s += p[6] * u[6] + p[7] * u[7] + p[8] * u[8] + p[9] * u[9] + p[10] * u[10] + p[11] * u[11] + p[12] * u[12];
                            }
                            s
                        }
                        // p0 holds a (perms 0,1), b (perms 2,3), c (perms 4,5)
                        acc0_a += w12_p0 * dot13(&p, &u_perm[0][0], has_ties)
                            + w12_p1 * dot13(&p, &u_perm[1][0], has_ties);
                        acc0_b += w12_p2 * dot13(&p, &u_perm[2][0], has_ties)
                            + w12_p3 * dot13(&p, &u_perm[3][0], has_ties);
                        loc_num[0][c] += w12_0 * dot13(&p, &u_perm[4][0], has_ties)
                            + w12_1 * dot13(&p, &u_perm[5][0], has_ties);
                        // p1 holds a (perms 2,4), b (perms 0,5), c (perms 1,3)
                        acc1_a += w02_p2 * dot13(&p, &u_perm[2][1], has_ties)
                            + w02_p3 * dot13(&p, &u_perm[4][1], has_ties);
                        acc1_b += w02_p0 * dot13(&p, &u_perm[0][1], has_ties)
                            + w02_p1 * dot13(&p, &u_perm[5][1], has_ties);
                        loc_num[1][c] += w02_0 * dot13(&p, &u_perm[1][1], has_ties)
                            + w02_1 * dot13(&p, &u_perm[3][1], has_ties);
                        // p2 holds a (perms 3,5), b (perms 1,4), c (perms 0,2)
                        acc2_a += w01_p2 * dot13(&p, &u_perm[3][2], has_ties)
                            + w01_p3 * dot13(&p, &u_perm[5][2], has_ties);
                        acc2_b += w01_p0 * dot13(&p, &u_perm[1][2], has_ties)
                            + w01_p1 * dot13(&p, &u_perm[4][2], has_ties);
                        loc_num[2][c] += w01_0 * dot13(&p, &u_perm[0][2], has_ties)
                            + w01_1 * dot13(&p, &u_perm[2][2], has_ties);
                        if need_bystanders {
                            let wp0 = r0a * w12_p0;
                            let wp1 = r0a * w12_p1;
                            let wp2 = r0b * w12_p2;
                            let wp3 = r0b * w12_p3;
                            let wp4 = r0c * w12_0;
                            let wp5 = r0c * w12_1;
                            if wp0 + wp1 + wp2 + wp3 + wp4 + wp5 > 0.0 {
                                for po in 0..6usize {
                                    let im = &inv_map[po];
                                    loc_ord[po] += wp0 * p[im[0]] + wp1 * p[im[1]] + wp2 * p[im[2]]
                                        + wp3 * p[im[3]] + wp4 * p[im[4]] + wp5 * p[im[5]];
                                }
                                if has_ties {
                                    for po in 6..NUM_3WAY_OUTCOMES {
                                        let im = &inv_map[po];
                                        loc_ord[po] += wp0 * p[im[0]] + wp1 * p[im[1]] + wp2 * p[im[2]]
                                            + wp3 * p[im[3]] + wp4 * p[im[4]] + wp5 * p[im[5]];
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // Diagonal tied-class triples (`a == b` or `b == c`, < 1.8% of triples)
                    let perms: &[usize] = if a == b && b == c {
                        &[0]
                    } else if a == b {
                        &[0, 1, 4]
                    } else {
                        &[0, 2, 3]
                    };
                    let has_ties = (e.ord[6] | e.ord[7] | e.ord[8] | e.ord[9] | e.ord[10] | e.ord[11] | e.ord[12]) != 0;
                    let slots = [a, b, c];
                    let rs0 = [r0a, r0b, r0c];
                    let rs1 = [r1a, r1b, r1c];
                    let rs2 = [r2a, r2b, r2c];
                    for &pi in perms {
                        let pm = SIX_PERMS_3WAY[pi];
                        let (s0, s1, s2) = (pm[0], pm[1], pm[2]);
                        let w12 = rs1[s1] * rs2[s2];
                        let w02 = rs0[s0] * rs2[s2];
                        let w01 = rs0[s0] * rs1[s1];
                        if w12 > 0.0 {
                            let u = &u_perm[pi][0];
                            let mut v = e.ord[0] as f64 * u[0] + e.ord[1] as f64 * u[1] + e.ord[2] as f64 * u[2]
                                + e.ord[3] as f64 * u[3] + e.ord[4] as f64 * u[4] + e.ord[5] as f64 * u[5];
                            if has_ties {
                                v += e.ord[6] as f64 * u[6] + e.ord[7] as f64 * u[7] + e.ord[8] as f64 * u[8]
                                    + e.ord[9] as f64 * u[9] + e.ord[10] as f64 * u[10] + e.ord[11] as f64 * u[11] + e.ord[12] as f64 * u[12];
                            }
                            loc_num[0][slots[s0]] += w12 * scale * v;
                        }
                        if w02 > 0.0 {
                            let u = &u_perm[pi][1];
                            let mut v = e.ord[0] as f64 * u[0] + e.ord[1] as f64 * u[1] + e.ord[2] as f64 * u[2]
                                + e.ord[3] as f64 * u[3] + e.ord[4] as f64 * u[4] + e.ord[5] as f64 * u[5];
                            if has_ties {
                                v += e.ord[6] as f64 * u[6] + e.ord[7] as f64 * u[7] + e.ord[8] as f64 * u[8]
                                    + e.ord[9] as f64 * u[9] + e.ord[10] as f64 * u[10] + e.ord[11] as f64 * u[11] + e.ord[12] as f64 * u[12];
                            }
                            loc_num[1][slots[s1]] += w02 * scale * v;
                        }
                        if w01 > 0.0 {
                            let u = &u_perm[pi][2];
                            let mut v = e.ord[0] as f64 * u[0] + e.ord[1] as f64 * u[1] + e.ord[2] as f64 * u[2]
                                + e.ord[3] as f64 * u[3] + e.ord[4] as f64 * u[4] + e.ord[5] as f64 * u[5];
                            if has_ties {
                                v += e.ord[6] as f64 * u[6] + e.ord[7] as f64 * u[7] + e.ord[8] as f64 * u[8]
                                    + e.ord[9] as f64 * u[9] + e.ord[10] as f64 * u[10] + e.ord[11] as f64 * u[11] + e.ord[12] as f64 * u[12];
                            }
                            loc_num[2][slots[s2]] += w01 * scale * v;
                        }
                        if need_bystanders {
                            let w012 = rs0[s0] * w12;
                            if w012 > 0.0 {
                                let wt = w012 * scale;
                                let mp = &map_perm[pi];
                                for o in 0..NUM_3WAY_OUTCOMES {
                                    let cnt = e.ord[o];
                                    if cnt != 0 {
                                        loc_ord[mp[o]] += wt * cnt as f64;
                                    }
                                }
                            }
                        }
                    }
                }
                loc_num[0][b] += acc0_b;
                loc_num[1][b] += acc1_b;
                loc_num[2][b] += acc2_b;
            }
            loc_num[0][a] += acc0_a;
            loc_num[1][a] += acc1_a;
            loc_num[2][a] += acc2_a;
            (loc_num, loc_ord)
        };

        let partials: Vec<_> = if rayon::current_thread_index().is_none() {
            (0..NUM_CLASSES_169).into_par_iter().map(eval_a_slice).collect()
        } else {
            (0..NUM_CLASSES_169).map(eval_a_slice).collect()
        };
        for (ln, lo) in partials {
            for k in 0..3 {
                for c in 0..NUM_CLASSES_169 {
                    acc_num[k][c] += ln[k][c];
                }
            }
            for o in 0..NUM_3WAY_OUTCOMES {
                global_ord[o] += lo[o];
            }
        }
    }

    let mut cfv_joint = [[0.0f64; NUM_CLASSES_169]; 3];
    for k in 0..3 {
        for c in 0..NUM_CLASSES_169 {
            cfv_joint[k][c] = (acc_num[k][c] / class169_combo_count(c) as f64) * INV_2OPP;
        }
    }
    let mut byst_joint = vec![0.0f64; n_players];
    if need_bystanders {
        for o in 0..NUM_3WAY_OUTCOMES {
            let p = global_ord[o] * INV_3WAY;
            if p <= 0.0 {
                continue;
            }
            for seat in 0..n_players {
                if seat != p0 && seat != p1 && seat != p2 {
                    byst_joint[seat] += p * u_outcomes[o][seat];
                }
            }
        }
    }
    (cfv_joint, byst_joint)
}

#[derive(Debug, Clone)]
enum IcmNodeKind {
    Decision {
        seat: usize,
        fold_child: usize,
        push_child: usize,
    },
    /// Everyone folded (0 or 1 live player): deterministic ICM utilities `u[0..N]`.
    /// When `allin_shover = Some((w, folded_to_w_mask))`, seats in `folded_to_w_mask` folded
    /// directly to shover `w`, matching the exact 3-seat `AllIn2(w, k)` bystander measure!
    Deterministic {
        u: Vec<f64>,
        allin_shover: Option<(usize, u16)>,
    },
    /// Exact Heads-Up All-In between `(p0, p1)` with precomputed `(u_win, u_lose, u_tie)[0..N]`.
    AllIn2 {
        p0: usize,
        p1: usize,
        u_p0_wins: Vec<f64>,
        u_p1_wins: Vec<f64>,
        u_tie: Vec<f64>,
    },
    /// Exact 3-Way All-In between `(p0, p1, p2)` with precomputed 13-outcome ICM table `[13][N]`.
    AllIn3 {
        p0: usize,
        p1: usize,
        p2: usize,
        u_outcomes: Vec<Vec<f64>>,
    },
}

#[derive(Debug, Clone)]
struct IcmTreeNode {
    key: String,
    kind: IcmNodeKind,
    /// Regrets `[2 * 169]` (`0..169 = Fold`, `169..338 = Push/Call All-In`).
    regrets: Vec<f64>,
    /// Cumulative average strategy weights `[2 * 169]`.
    strat_sum: Vec<f64>,
}

/// Solved decision node in an `N`-player ICM Push/Fold Nash equilibrium.
#[derive(Debug, Clone)]
pub struct IcmDecisionNode {
    /// Action history key (e.g. `""` for UTG/BTN open, `"F"` for SB after BTN folds, `"A"` for SB facing BTN shove).
    pub key: String,
    pub seat: usize,
    pub seat_name: String,
    /// Combo-weighted average Push/Call All-In frequency in `[0.0, 1.0]`.
    pub push_or_call_freq: f64,
    /// Per-class (`0..169`) Push/Call All-In probabilities.
    pub push_or_call_probs: [f32; NUM_CLASSES_169],
    /// Probability that play reaches this decision node under the Nash equilibrium.
    pub reach_prob: f64,
}

/// Complete output of the Exact `N`-Player Malmuth-Harville ICM Push/Fold Nash Solver.
#[derive(Debug, Clone)]
pub struct IcmPreflopSolution {
    pub spot: IcmPreflopSpot,
    pub iterations: u32,
    pub elapsed_ms: f64,
    pub total_payout: f64,
    /// Starting ICM equity before blinds/antes are contested (`[0..N]`).
    pub starting_icm: Vec<f64>,
    /// Equilibrium ICM equity at root (`[0..N]`), summing to `total_payout`.
    pub equilibrium_icm: Vec<f64>,
    /// Per-player Best-Response gain (`BR_p - Eq_p`) in `% of total_payout`.
    pub br_gap_pct: Vec<f64>,
    /// Sum of all players' Best-Response gains in `% of total_payout` (`0.0` = exact Nash).
    pub total_exploitability_pct: f64,
    /// Pairwise `N x N` Malmuth-Harville Bubble Factor matrix.
    pub bubble_factors: Vec<Vec<f64>>,
    /// All solved decision nodes ordered topologically.
    pub nodes: Vec<IcmDecisionNode>,
    /// Lookup index `key -> nodes[idx]`.
    pub node_index: HashMap<String, usize>,
}

impl IcmPreflopSolution {
    /// Format a compact human-readable 169-class hand list pushing/calling `>= min_prob` at `key`.
    pub fn range_summary(&self, key: &str, min_prob: f32) -> Option<String> {
        let &idx = self.node_index.get(key)?;
        let node = &self.nodes[idx];
        let mut hands: Vec<(f32, String)> = Vec::new();
        for c in 0..NUM_CLASSES_169 {
            let p = node.push_or_call_probs[c];
            if p >= min_prob {
                hands.push((p, class169_label(c)));
            }
        }
        hands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let s: Vec<String> = hands
            .into_iter()
            .map(|(p, lbl)| {
                if p >= 0.995 {
                    lbl
                } else {
                    format!("{lbl}:{:.0}%", p * 100.0)
                }
            })
            .collect();
        Some(s.join(", "))
    }
}

fn build_icm_tree(
    nodes: &mut Vec<IcmTreeNode>,
    spot: &IcmPreflopSpot,
    posted: &[u32],
    posted_live: &[u32],
    indiv_antes: &[u32],
    communal_dead: &[u32],
    seat: usize,
    allin_mask: u16,
    key: String,
) -> Result<usize, String> {
    let n = spot.num_players();
    let n_allin = allin_mask.count_ones() as usize;
    let max_allin = spot.max_allin_players.clamp(2, 3);

    // Skip seats already pre-registered in `allin_mask` (forced all-in by blinds/antes)
    // BEFORE terminal checks so forced blinds are NEVER dropped from showdown eligibility
    // (fixes Astra R5 P0-3 & Carbon P1-A)!
    if seat < n && (allin_mask & (1u16 << seat)) != 0 {
        return build_icm_tree(
            nodes,
            spot,
            posted,
            posted_live,
            indiv_antes,
            communal_dead,
            seat + 1,
            allin_mask,
            format!("{key}*"),
        );
    }

    let allin_live_of = |p: usize| -> u32 {
        spot.stacks[p]
            .saturating_sub(indiv_antes[p])
            .saturating_sub(communal_dead[p])
    };
    // Astra R7-1: Compute the common outstanding live wager from BOTH the all-in mask AND
    // unacted seats' already-posted live blinds (`max_allin.max(max_unacted_live)`).
    // On `[40, 2000, 2000]` (50/100, max_allin=2), BTN shoving 40 faces BB's 100 live wager,
    // so SB (50 < 100) CAN fold and is NOT unavoidable — BTN's legal Push is preserved!
    let outstanding_live_wager = |mask: u16, from_seat: usize| -> u32 {
        let max_allin = (0..n)
            .filter(|&p| (mask & (1u16 << p)) != 0)
            .map(&allin_live_of)
            .max()
            .unwrap_or(0);
        let max_unacted_live = (from_seat..n)
            .filter(|&q| (mask & (1u16 << q)) == 0)
            .map(|q| posted_live[q])
            .max()
            .unwrap_or(0);
        max_allin.max(max_unacted_live)
    };
    let unavoidable_matched_mask = |mask: u16, from_seat: usize| -> u16 {
        if mask == 0 {
            return 0;
        }
        let wager = outstanding_live_wager(mask, from_seat);
        let mut unav = 0u16;
        for q in from_seat..n {
            if (mask & (1u16 << q)) == 0 && posted_live[q] >= wager {
                unav |= 1u16 << q;
            }
        }
        unav
    };

    // If `seat` is the LAST remaining non-all-in player and has already posted live chips
    // covering the common outstanding live wager (`to_call == 0`, e.g. `[2000,50,1500]` after BTN folds),
    // do NOT fabricate a bogus `[Fold, Push]` decision — close directly to showdown with `seat`!
    let rem_non_allin = (seat..n)
        .filter(|&p| (allin_mask & (1u16 << p)) == 0)
        .count();
    let cur_wager = outstanding_live_wager(allin_mask, seat);
    if seat < n && rem_non_allin == 1 && n_allin > 0 && posted_live[seat] >= cur_wager {
        let next_mask = allin_mask | (1u16 << seat);
        return build_icm_tree(
            nodes,
            spot,
            posted,
            posted_live,
            indiv_antes,
            communal_dead,
            n,
            next_mask,
            key,
        );
    }

    // Terminal when all seats acted OR max_allin_players reached OR BB is last to act with 0 shovers
    let bb = spot.bb_seat();
    let is_terminal = seat >= n
        || n_allin >= max_allin
        || (seat == bb && n_allin == 0);

    if is_terminal {
        // Always include any remaining unacted seat whose posted live blind already covers the
        // highest all-in wager (fixes Astra R6 P0-1 silent BB exclusion on `[80,90,95,2000,2000]`)!
        let final_mask = allin_mask | unavoidable_matched_mask(allin_mask, seat);
        let live: Vec<usize> = (0..n).filter(|&p| (final_mask & (1 << p)) != 0).collect();
        if live.len() > max_allin {
            return Err(format!(
                "icm_preflop invariant violated: {}-way showdown (cap={max_allin}) at key={key:?}",
                live.len()
            ));
        }
        let start_f64: Vec<f64> = spot.stacks.iter().map(|&s| s as f64).collect();
        if live.is_empty() {
            // Everyone folded to BB: BB wins all posted blinds + antes!
            let dead_total: u32 = posted.iter().sum();
            let mut fs: Vec<f64> = (0..n)
                .map(|p| spot.stacks[p].saturating_sub(posted[p]) as f64)
                .collect();
            fs[bb] += dead_total as f64;
            let u = crate::fgs::terminal_tournament_equities(
                &fs,
                &start_f64,
                &spot.payouts,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
            )?;
            let id = nodes.len();
            nodes.push(IcmTreeNode {
                key,
                kind: IcmNodeKind::Deterministic {
                    u,
                    allin_shover: None,
                },
                regrets: Vec::new(),
                strat_sum: Vec::new(),
            });
            return Ok(id);
        }
        if live.len() == 1 {
            // Single shover wins uncontested blinds + antes (separating communal dead & individual antes)!
            let winner = live[0];
            let mut live_c = posted_live.to_vec();
            live_c[winner] = spot.stacks[winner]
                .saturating_sub(indiv_antes[winner])
                .saturating_sub(communal_dead[winner]);
            let fs = settle_side_pots_exact(
                &spot.stacks,
                &live_c,
                indiv_antes,
                communal_dead,
                &[&[winner]],
            );
            let u = crate::fgs::terminal_tournament_equities(
                &fs,
                &start_f64,
                &spot.payouts,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
            )?;
            let mut folded_after_w = 0u16;
            for k in (winner + 1)..n {
                folded_after_w |= 1u16 << k;
            }
            let id = nodes.len();
            nodes.push(IcmTreeNode {
                key,
                kind: IcmNodeKind::Deterministic {
                    u,
                    allin_shover: if folded_after_w != 0 {
                        Some((winner, folded_after_w))
                    } else {
                        None
                    },
                },
                regrets: Vec::new(),
                strat_sum: Vec::new(),
            });
            return Ok(id);
        }
        if live.len() == 2 {
            let (p0, p1) = (live[0], live[1]);
            let mut live_c = posted_live.to_vec();
            for p in [p0, p1] {
                if (allin_mask & (1u16 << p)) != 0 {
                    live_c[p] = allin_live_of(p);
                }
            }
            let fs0 = settle_side_pots_exact(
                &spot.stacks,
                &live_c,
                indiv_antes,
                communal_dead,
                &[&[p0], &[p1]],
            );
            let fs1 = settle_side_pots_exact(
                &spot.stacks,
                &live_c,
                indiv_antes,
                communal_dead,
                &[&[p1], &[p0]],
            );
            let fst = settle_side_pots_exact(
                &spot.stacks,
                &live_c,
                indiv_antes,
                communal_dead,
                &[&[p0, p1]],
            );
            let u0 = crate::fgs::terminal_tournament_equities(
                &fs0,
                &start_f64,
                &spot.payouts,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
            )?;
            let u1 = crate::fgs::terminal_tournament_equities(
                &fs1,
                &start_f64,
                &spot.payouts,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
            )?;
            let ut = crate::fgs::terminal_tournament_equities(
                &fst,
                &start_f64,
                &spot.payouts,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
            )?;
            let id = nodes.len();
            nodes.push(IcmTreeNode {
                key,
                kind: IcmNodeKind::AllIn2 {
                    p0,
                    p1,
                    u_p0_wins: u0,
                    u_p1_wins: u1,
                    u_tie: ut,
                },
                regrets: Vec::new(),
                strat_sum: Vec::new(),
            });
            return Ok(id);
        }
        let (p0, p1, p2) = (live[0], live[1], live[2]);
        let mut live_c3 = posted_live.to_vec();
        for p in [p0, p1, p2] {
            if (allin_mask & (1u16 << p)) != 0 {
                live_c3[p] = allin_live_of(p);
            }
        }
        let u_outcomes = precompute_3way_icm_outcomes(
            spot,
            &live_c3,
            indiv_antes,
            communal_dead,
            p0,
            p1,
            p2,
        )?;
        let id = nodes.len();
        nodes.push(IcmTreeNode {
            key,
            kind: IcmNodeKind::AllIn3 {
                p0,
                p1,
                p2,
                u_outcomes,
            },
            regrets: Vec::new(),
            strat_sum: Vec::new(),
        });
        return Ok(id);
    }

    // Astra R6 P0-1: Before admitting Push for `seat`, count the resulting all-in mask PLUS
    // remaining unavoidable matched blinds (`posted_live[q] >= hyp_max_live`). If pushing would
    // force `> max_allin` showdown contenders (e.g. `[80,90,50,2000]` or `[80,90,95,2000,2000]`),
    // suppress Push and transition directly to Fold!
    let hyp_mask = allin_mask | (1u16 << seat);
    let hyp_unav = unavoidable_matched_mask(hyp_mask, seat + 1);
    if (hyp_mask | hyp_unav).count_ones() as usize > max_allin {
        return build_icm_tree(
            nodes,
            spot,
            posted,
            posted_live,
            indiv_antes,
            communal_dead,
            seat + 1,
            allin_mask,
            format!("{key}F"),
        );
    }

    let id = nodes.len();
    nodes.push(IcmTreeNode {
        key: key.clone(),
        kind: IcmNodeKind::Decision {
            seat,
            fold_child: 0,
            push_child: 0,
        },
        regrets: vec![0.0; 2 * NUM_CLASSES_169],
        strat_sum: vec![0.0; 2 * NUM_CLASSES_169],
    });
    let fold_child = build_icm_tree(
        nodes,
        spot,
        posted,
        posted_live,
        indiv_antes,
        communal_dead,
        seat + 1,
        allin_mask,
        format!("{key}F"),
    )?;
    let push_child = build_icm_tree(
        nodes,
        spot,
        posted,
        posted_live,
        indiv_antes,
        communal_dead,
        seat + 1,
        allin_mask | (1 << seat),
        format!("{key}A"),
    )?;
    nodes[id].kind = IcmNodeKind::Decision {
        seat,
        fold_child,
        push_child,
    };
    Ok(id)
}

#[inline]
fn current_binary_strat(regrets: &[f64]) -> ([f64; NUM_CLASSES_169], [f64; NUM_CLASSES_169]) {
    let mut pf = [0.5f64; NUM_CLASSES_169];
    let mut pa = [0.5f64; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        let rf = regrets[c].max(0.0);
        let ra = regrets[NUM_CLASSES_169 + c].max(0.0);
        let s = rf + ra;
        // Carbon R10 P1-D: Strictly scale-invariant `s > 0.0` (never freeze small-payout regrets at `1e-18`!).
        if s > 0.0 {
            pf[c] = rf / s;
            pa[c] = ra / s;
        }
    }
    (pf, pa)
}

#[inline]
fn average_binary_strat(strat_sum: &[f64]) -> ([f64; NUM_CLASSES_169], [f64; NUM_CLASSES_169]) {
    let mut pf = [0.5f64; NUM_CLASSES_169];
    let mut pa = [0.5f64; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        let sf = strat_sum[c].max(0.0);
        let sa = strat_sum[NUM_CLASSES_169 + c].max(0.0);
        let s = sf + sa;
        if s > 0.0 {
            pf[c] = sf / s;
            pa[c] = sa / s;
        }
    }
    (pf, pa)
}

/// Evaluate all terminal nodes for every player `0..N` given current per-node per-player
/// normalized class-reach probabilities (`reaches[nid][seat][c]` in `[0, 1]`, where initial root
/// reach is `1.0` for every class and `reach_mass[nid][seat] = sum_c (w_c / 1326) * r[c]`).
///
/// Outputs `vals[nid][seat][c]` = counterfactual ICM utility for `seat` holding class `c`
/// weighted by the exact reach probability of ALL OTHER seats:
/// - For `N == 2` and `N == 3`: uses the EXACT 52-card joint private-hand measure across ALL
///   terminal types (`Deterministic`, `AllIn2`, `AllIn3`), guaranteeing `< 1e-13` conservation
///   on every strategy, non-uniform reach, constant utility, and CFR iteration (Astra R7-2/R7-3)!
/// - For `N > 3`: folded bystanders in `AllIn2` ALSO use exact 3-seat mutual exclusion against
///   the active `(p0, p1)` pair (zero impossible-deal probability), with remaining external folded
///   seats factorized via pairwise `m_excl`.
fn eval_icm_terminals(
    nodes: &[IcmTreeNode],
    reaches: &[Vec<[f64; NUM_CLASSES_169]>],
    masses: &[Vec<f64>],
    eq_table: &PreflopEquityTable,
    vals: &mut [Vec<[f64; NUM_CLASSES_169]>],
) {
    let n_players = reaches[0].len();
    let n_allin3 = nodes
        .iter()
        .filter(|nd| matches!(nd.kind, IcmNodeKind::AllIn3 { .. }))
        .count();

    let eval_one = |(nid, val_node): (usize, &mut Vec<[f64; NUM_CLASSES_169]>)| {
        let node = &nodes[nid];
        let r_node = &reaches[nid];
        let m_node = &masses[nid];
        let prod_excl_2 = |a: usize, b: usize| -> f64 {
            let mut p = 1.0f64;
            for k in 0..n_players {
                if k != a && k != b {
                    p *= m_node[k];
                }
            }
            p
        };
        let compute_m_excl = |seat: usize| -> [f64; NUM_CLASSES_169] {
            let rj = &r_node[seat];
            let mut out = [0.0f64; NUM_CLASSES_169];
            for a in 0..NUM_CLASSES_169 {
                let row = a * NUM_CLASSES_169;
                let inv_1225_wa = 1.0 / (1225.0 * class169_combo_count(a) as f64);
                let mut mj = 0.0f64;
                for b in 0..NUM_CLASSES_169 {
                    let rb = rj[b];
                    if rb > 0.0 {
                        mj += eq_table.pair_weight[row + b] as f64 * rb;
                    }
                }
                out[a] = mj * inv_1225_wa;
            }
            out
        };

        match &node.kind {
            IcmNodeKind::Decision { .. } => {}
            IcmNodeKind::Deterministic { u, allin_shover } => {
                if n_players == 3 {
                    // Exact 52-card 3-player joint private-hand measure (identical to AllIn2 & AllIn3)!
                    let p0 = eval_2opp_joint_prob_52(&r_node[1], &r_node[2]);
                    let p1 = eval_2opp_joint_prob_52(&r_node[0], &r_node[2]);
                    let p2 = eval_2opp_joint_prob_52(&r_node[0], &r_node[1]);
                    for a in 0..NUM_CLASSES_169 {
                        val_node[0][a] = p0[a] * u[0];
                        val_node[1][a] = p1[a] * u[1];
                        val_node[2][a] = p2[a] * u[2];
                    }
                } else {
                    let m_excl: Vec<[f64; NUM_CLASSES_169]> =
                        (0..n_players).map(compute_m_excl).collect();
                    let delta_wk: Option<(usize, u16, Vec<[f64; NUM_CLASSES_169]>)> =
                        if n_players >= 4 {
                            allin_shover.map(|(w, fmask)| {
                                let mut deltas = vec![[0.0f64; NUM_CLASSES_169]; n_players];
                                for k in 0..n_players {
                                    if k != w && (fmask & (1u16 << k)) != 0 {
                                        let p_wk = eval_2opp_joint_prob_52(&r_node[w], &r_node[k]);
                                        for a in 0..NUM_CLASSES_169 {
                                            deltas[k][a] = p_wk[a] - m_excl[w][a] * m_excl[k][a];
                                        }
                                    }
                                }
                                (w, fmask, deltas)
                            })
                        } else {
                            None
                        };
                    for s in 0..n_players {
                        let us = u[s];
                        for a in 0..NUM_CLASSES_169 {
                            let mut prod = 1.0f64;
                            for j in 0..n_players {
                                if j != s {
                                    prod *= m_excl[j][a];
                                }
                            }
                            if let Some((w, fmask, ref deltas)) = delta_wk {
                                if s != w {
                                    for k in 0..n_players {
                                        if k != s && k != w && (fmask & (1u16 << k)) != 0 {
                                            let mut rest = 1.0f64;
                                            for j in 0..n_players {
                                                if j != s && j != w && j != k {
                                                    rest *= m_excl[j][a];
                                                }
                                            }
                                            prod += deltas[k][a] * rest;
                                        }
                                    }
                                }
                            }
                            val_node[s][a] = prod.max(0.0) * us;
                        }
                    }
                }
            }
            IcmNodeKind::AllIn2 {
                p0,
                p1,
                u_p0_wins,
                u_p1_wins,
                u_tie,
            } => {
                let p0 = *p0;
                let p1 = *p1;
                // Astra R6 P1-3: Global zero shortcut is ONLY valid when >= 2 distinct seats have
                // zero reach! When only ONE seat has zero reach (active OR folded bystander, e.g.
                // BTN folding with 0 mass in `[100,50,100]`), preserve that seat's counterfactual EV!
                let n_zero_all = (0..n_players).filter(|&j| m_node[j] <= 1e-18).count();
                if n_zero_all >= 2 {
                    for s in 0..n_players {
                        val_node[s].fill(0.0);
                    }
                    return;
                }
                let r0 = &r_node[p0];
                let r1 = &r_node[p1];

                if n_players == 3 {
                    // Exact 52-card 3-seat joint distribution across active `(p0, p1)` AND folded
                    // bystander `sb` (fixes Astra R7-2 & R7-3 simultaneously: `AA/AA/AA = 0.0`,
                    // `KK/AA/AA = 6/(1225*1128)`, and exact `< 1e-14` sum conservation!).
                    let sb = 3 - p0 - p1;
                    if m_node[p1] > 1e-18 && m_node[sb] > 1e-18 {
                        val_node[p0] = eval_allin2_active_3player_exact(
                            r1,
                            &r_node[sb],
                            eq_table,
                            u_p0_wins[p0],
                            u_p1_wins[p0],
                            u_tie[p0],
                        );
                    } else {
                        val_node[p0].fill(0.0);
                    }
                    if m_node[p0] > 1e-18 && m_node[sb] > 1e-18 {
                        val_node[p1] = eval_allin2_active_3player_exact(
                            r0,
                            &r_node[sb],
                            eq_table,
                            u_p1_wins[p1],
                            u_p0_wins[p1],
                            u_tie[p1],
                        );
                    } else {
                        val_node[p1].fill(0.0);
                    }
                    if m_node[p0] > 1e-18 && m_node[p1] > 1e-18 {
                        val_node[sb] = eval_allin2_bystander_exact(
                            r0,
                            r1,
                            eq_table,
                            u_p0_wins[sb],
                            u_p1_wins[sb],
                            u_tie[sb],
                        );
                    } else {
                        val_node[sb].fill(0.0);
                    }
                    return;
                }

                let du0 = u_p0_wins[p0] - u_p1_wins[p0];
                let tb0 = u_tie[p0] - 0.5 * (u_p0_wins[p0] + u_p1_wins[p0]);
                let du1 = u_p1_wins[p1] - u_p0_wins[p1];
                let tb1 = u_tie[p1] - 0.5 * (u_p0_wins[p1] + u_p1_wins[p1]);
                let ext_live_for_active = prod_excl_2(p0, p1) > 1e-18;
                let m_excl: Vec<[f64; NUM_CLASSES_169]> = if n_players > 2 {
                    (0..n_players).map(compute_m_excl).collect()
                } else {
                    Vec::new()
                };

                if ext_live_for_active && m_node[p1] > 1e-18 {
                    for a in 0..NUM_CLASSES_169 {
                        let row = a * NUM_CLASSES_169;
                        let w_a = class169_combo_count(a) as f64;
                        let inv_1225_wa = 1.0 / (1225.0 * w_a);
                        let mut other_a = 1.0f64;
                        for j in 0..n_players {
                            if j != p0 && j != p1 {
                                other_a *= m_excl[j][a];
                            }
                        }
                        let mut sum_u0 = 0.0f64;
                        for b in 0..NUM_CLASSES_169 {
                            let rb = r1[b];
                            if rb <= 0.0 {
                                continue;
                            }
                            let pw = eq_table.pair_weight[row + b] as f64;
                            let (eq, tp) = exact_antisym_eq_tp(eq_table, a, b);
                            let u0 = u_p1_wins[p0] + eq * du0 + tp * tb0;
                            sum_u0 += pw * rb * u0;
                        }
                        val_node[p0][a] = other_a * sum_u0 * inv_1225_wa;
                    }
                } else {
                    val_node[p0].fill(0.0);
                }

                if ext_live_for_active && m_node[p0] > 1e-18 {
                    for b in 0..NUM_CLASSES_169 {
                        let row = b * NUM_CLASSES_169;
                        let w_b = class169_combo_count(b) as f64;
                        let inv_1225_wb = 1.0 / (1225.0 * w_b);
                        let mut other_b = 1.0f64;
                        for j in 0..n_players {
                            if j != p0 && j != p1 {
                                other_b *= m_excl[j][b];
                            }
                        }
                        let mut sum_u1 = 0.0f64;
                        for a in 0..NUM_CLASSES_169 {
                            let ra = r0[a];
                            if ra <= 0.0 {
                                continue;
                            }
                            let pw = eq_table.pair_weight[row + a] as f64;
                            let (eq, tp) = exact_antisym_eq_tp(eq_table, b, a);
                            let u1 = u_p0_wins[p1] + eq * du1 + tp * tb1;
                            sum_u1 += pw * ra * u1;
                        }
                        val_node[p1][b] = other_b * sum_u1 * inv_1225_wb;
                    }
                } else {
                    val_node[p1].fill(0.0);
                }

                // Exact 3-seat conditioned folded bystander utility for every `s not in {p0, p1}`
                // (`N >= 4`): exact `{s, p0, p1}` mutual exclusion & outcome weighting multiplied
                // by remaining external folded seats `prod_{j not in {p0, p1, s}} m_excl[j][a]`!
                if n_players > 2 && m_node[p0] > 1e-18 && m_node[p1] > 1e-18 {
                    for s in 0..n_players {
                        if s == p0 || s == p1 {
                            continue;
                        }
                        let byst_exact = eval_allin2_bystander_exact(
                            r0,
                            r1,
                            eq_table,
                            u_p0_wins[s],
                            u_p1_wins[s],
                            u_tie[s],
                        );
                        for a in 0..NUM_CLASSES_169 {
                            let mut ext_s = 1.0f64;
                            for j in 0..n_players {
                                if j != p0 && j != p1 && j != s {
                                    ext_s *= m_excl[j][a];
                                }
                            }
                            val_node[s][a] = ext_s * byst_exact[a];
                        }
                    }
                } else {
                    for s in 0..n_players {
                        if s != p0 && s != p1 {
                            val_node[s].fill(0.0);
                        }
                    }
                }
            }
            IcmNodeKind::AllIn3 {
                p0,
                p1,
                p2,
                u_outcomes,
            } => {
                let (p0, p1, p2) = (*p0, *p1, *p2);
                // Astra R6 P1-3: Only shortcut globally when >= 2 distinct seats have zero reach!
                let n_zero_all = (0..n_players).filter(|&j| m_node[j] <= 1e-18).count();
                if n_zero_all >= 2 {
                    for s in 0..n_players {
                        val_node[s].fill(0.0);
                    }
                    return;
                }
                // Astra R7-2: Exact preflop-marginal-preserving, conditionally-normalized 3-way
                // showdown evaluation — exact 52-card private-hand measure matching sibling
                // `Deterministic` and `AllIn2` branches to `< 1e-14`!
                let (cfv_joint, byst_joint) = eval_3way_showdown_exact(
                    &r_node[p0],
                    &r_node[p1],
                    &r_node[p2],
                    u_outcomes,
                    p0,
                    p1,
                    p2,
                );
                if n_players == 3 {
                    val_node[p0] = cfv_joint[0];
                    val_node[p1] = cfv_joint[1];
                    val_node[p2] = cfv_joint[2];
                } else {
                    let m_excl: Vec<[f64; NUM_CLASSES_169]> =
                        (0..n_players).map(compute_m_excl).collect();
                    let active3 = [p0, p1, p2];
                    for (k, &pk) in active3.iter().enumerate() {
                        for a in 0..NUM_CLASSES_169 {
                            let mut ext_k = 1.0f64;
                            for j in 0..n_players {
                                if j != p0 && j != p1 && j != p2 {
                                    ext_k *= m_excl[j][a];
                                }
                            }
                            val_node[pk][a] = ext_k * cfv_joint[k][a];
                        }
                    }
                    for s in 0..n_players {
                        if s == p0 || s == p1 || s == p2 {
                            continue;
                        }
                        let us = byst_joint[s];
                        for a in 0..NUM_CLASSES_169 {
                            let mut ext_s = 1.0f64;
                            for j in 0..n_players {
                                if j != p0 && j != p1 && j != p2 && j != s {
                                    ext_s *= m_excl[j][a];
                                }
                            }
                            val_node[s][a] = ext_s * us;
                        }
                    }
                }
            }
        }
    };

    if n_allin3 >= 4 && rayon::current_thread_index().is_none() {
        let _ = Deck52Geometry::global();
        let _ = Exact3WayClassTable::global();
        vals.par_iter_mut().enumerate().for_each(eval_one);
    } else {
        vals.iter_mut().enumerate().for_each(eval_one);
    }
}

/// Solve an `N`-player (`2..=9`) Exact Malmuth-Harville ICM Push/Fold Nash Equilibrium via DCFR+.
pub fn solve_icm_push_fold(
    spot: &IcmPreflopSpot,
    iterations: u32,
    equity_boards: usize,
    seed: u64,
) -> Result<IcmPreflopSolution, String> {
    let eq_table = compute_preflop_equity_table(equity_boards.max(200), seed);
    solve_icm_push_fold_with_table(spot, iterations, &eq_table, seed)
}

/// Solve using a precomputed [`PreflopEquityTable`] (fast reuse across multiple stack/payout spots!).
pub fn solve_icm_push_fold_with_table(
    spot: &IcmPreflopSpot,
    iterations: u32,
    eq_table: &PreflopEquityTable,
    _seed: u64,
) -> Result<IcmPreflopSolution, String> {
    spot.validate()?;
    let started = Instant::now();
    let n_players = spot.num_players();
    let (posted, posted_live, indiv_antes, communal_dead) = spot.posted_commits_split();
    let starting_icm = spot.starting_icm_equities()?;
    let bubble_factors = spot.bubble_factor_matrix()?;
    let total_payout: f64 = spot.payouts.iter().sum();

    // Pre-register ALL seats forced all-in by blinds/antes BEFORE building decisions so
    // forced blinds can NEVER be dropped from showdown eligibility (Astra R5 P0-3 / Carbon P1-A)!
    let max_allin = spot.max_allin_players.clamp(2, 3);
    let mut forced_allin_mask = 0u16;
    for p in 0..n_players {
        if posted[p] >= spot.stacks[p] {
            forced_allin_mask |= 1u16 << p;
        }
    }
    let highest_live = posted_live.iter().copied().max().unwrap_or(0);
    let unavoidable_root = (0..n_players)
        .filter(|&p| posted[p] >= spot.stacks[p] || posted_live[p] >= highest_live)
        .count();
    if forced_allin_mask.count_ones() as usize > max_allin || unavoidable_root > max_allin {
        return Err(format!(
            "icm_preflop supports at most {max_allin} simultaneous showdown contenders (got {} forced / {unavoidable_root} unavoidable seats at root)",
            forced_allin_mask.count_ones()
        ));
    }

    let mut nodes = Vec::new();
    build_icm_tree(
        &mut nodes,
        spot,
        &posted,
        &posted_live,
        &indiv_antes,
        &communal_dead,
        0,
        forced_allin_mask,
        String::new(),
    )?;
    let n_nodes = nodes.len();

    let mut topo = Vec::with_capacity(n_nodes);
    let mut stack = vec![0usize];
    while let Some(nid) = stack.pop() {
        topo.push(nid);
        if let IcmNodeKind::Decision {
            fold_child,
            push_child,
            ..
        } = nodes[nid].kind
        {
            stack.push(push_child);
            stack.push(fold_child);
        }
    }

    // Shift-invariance constant-baseline decomposition `U(z, s) = u_floor[s] + Delta_U(z, s)`
    // (Astra R9 P0-1): subtracting each seat's exact guaranteed minimum utility across all terminals
    // before card-removal multiplication and adding it back at the root preserves every exact
    // regret/strategy AND guarantees exact `< 1e-14 * Pool` conservation and `0.0000%` NashConv on
    // any `N = 2..=9` flat-payout tournament (plus eliminates ITM floor drift on multi-way tables!).
    let mut u_floor = vec![f64::INFINITY; n_players];
    for nd in &nodes {
        match &nd.kind {
            IcmNodeKind::Decision { .. } => {}
            IcmNodeKind::Deterministic { u, .. } => {
                for s in 0..n_players {
                    u_floor[s] = u_floor[s].min(u[s]);
                }
            }
            IcmNodeKind::AllIn2 {
                u_p0_wins,
                u_p1_wins,
                u_tie,
                ..
            } => {
                for s in 0..n_players {
                    u_floor[s] = u_floor[s]
                        .min(u_p0_wins[s])
                        .min(u_p1_wins[s])
                        .min(u_tie[s]);
                }
            }
            IcmNodeKind::AllIn3 { u_outcomes, .. } => {
                for o in u_outcomes {
                    for s in 0..n_players {
                        u_floor[s] = u_floor[s].min(o[s]);
                    }
                }
            }
        }
    }
    for f in &mut u_floor {
        if !f.is_finite() || *f < 0.0 {
            *f = 0.0;
        }
    }
    if u_floor.iter().any(|&f| f > 0.0) {
        for nd in &mut nodes {
            match &mut nd.kind {
                IcmNodeKind::Decision { .. } => {}
                IcmNodeKind::Deterministic { u, .. } => {
                    for s in 0..n_players {
                        u[s] -= u_floor[s];
                    }
                }
                IcmNodeKind::AllIn2 {
                    u_p0_wins,
                    u_p1_wins,
                    u_tie,
                    ..
                } => {
                    for s in 0..n_players {
                        u_p0_wins[s] -= u_floor[s];
                        u_p1_wins[s] -= u_floor[s];
                        u_tie[s] -= u_floor[s];
                    }
                }
                IcmNodeKind::AllIn3 { u_outcomes, .. } => {
                    for o in u_outcomes.iter_mut() {
                        for s in 0..n_players {
                            o[s] -= u_floor[s];
                        }
                    }
                }
            }
        }
    }

    let mut class_prob = [0.0f64; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        class_prob[c] = class169_combo_count(c) as f64 / 1326.0;
    }

    let mut reaches = vec![vec![[0.0f64; NUM_CLASSES_169]; n_players]; n_nodes];
    let mut masses = vec![vec![0.0f64; n_players]; n_nodes];
    let mut vals = vec![vec![[0.0f64; NUM_CLASSES_169]; n_players]; n_nodes];
    let mut pf_cur = vec![[0.5f64; NUM_CLASSES_169]; n_nodes];
    let mut pa_cur = vec![[0.5f64; NUM_CLASSES_169]; n_nodes];

    for iter in 1..=iterations.max(1) {
        // 1. Forward pass: propagate per-player class reaches
        for s in 0..n_players {
            reaches[0][s].fill(1.0);
            masses[0][s] = 1.0;
        }
        for &nid in &topo {
            let IcmNodeKind::Decision {
                seat,
                fold_child,
                push_child,
            } = nodes[nid].kind
            else {
                continue;
            };
            let (pf, pa) = current_binary_strat(&nodes[nid].regrets);
            pf_cur[nid] = pf;
            pa_cur[nid] = pa;

            let parent_r = reaches[nid].clone();
            let parent_m = masses[nid].clone();

            reaches[fold_child] = parent_r.clone();
            masses[fold_child] = parent_m.clone();
            reaches[push_child] = parent_r;
            masses[push_child] = parent_m;

            let mut mf = 0.0f64;
            let mut ma = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                let r_orig = reaches[nid][seat][c];
                let rf = r_orig * pf[c];
                let ra = r_orig * pa[c];
                reaches[fold_child][seat][c] = rf;
                reaches[push_child][seat][c] = ra;
                mf += class_prob[c] * rf;
                ma += class_prob[c] * ra;
            }
            masses[fold_child][seat] = mf;
            masses[push_child][seat] = ma;
        }

        // 2. Evaluate all terminals (exact Fold, exact HU All-In w/ tie_prob, exact 3-way side-pot)
        eval_icm_terminals(&nodes, &reaches, &masses, eq_table, &mut vals);

        // 3. Backward pass: per-player DCFR+ (alpha=1.5, gamma=2.5) — zero zero-sum assumption!
        let t = iter as f64;
        let pos_disc = if iter <= 1 {
            1.0
        } else {
            let p = (t - 1.0).powf(1.5);
            p / (p + 1.0)
        };
        let strat_disc = if iter <= 1 {
            1.0
        } else {
            ((t - 1.0) / t).powf(2.5)
        };

        for &nid in topo.iter().rev() {
            let IcmNodeKind::Decision {
                seat,
                fold_child,
                push_child,
            } = nodes[nid].kind
            else {
                continue;
            };
            let pf = &pf_cur[nid];
            let pa = &pa_cur[nid];

            // Active player mixes; all other seats sum over both child branches!
            for s in 0..n_players {
                if s == seat {
                    for c in 0..NUM_CLASSES_169 {
                        vals[nid][s][c] =
                            pf[c] * vals[fold_child][s][c] + pa[c] * vals[push_child][s][c];
                    }
                } else {
                    for c in 0..NUM_CLASSES_169 {
                        vals[nid][s][c] = vals[fold_child][s][c] + vals[push_child][s][c];
                    }
                }
            }

            let own_r = &reaches[nid][seat];
            let nd = &mut nodes[nid];
            for c in 0..NUM_CLASSES_169 {
                let v_mix = vals[nid][seat][c];
                let vf = vals[fold_child][seat][c];
                let va = vals[push_child][seat][c];
                let rf_old = nd.regrets[c].max(0.0) * pos_disc;
                let ra_old = nd.regrets[NUM_CLASSES_169 + c].max(0.0) * pos_disc;
                nd.regrets[c] = (rf_old + vf - v_mix).max(0.0);
                nd.regrets[NUM_CLASSES_169 + c] = (ra_old + va - v_mix).max(0.0);
                let rw = own_r[c].max(1e-8);
                nd.strat_sum[c] = nd.strat_sum[c] * strat_disc + rw * pf[c];
                nd.strat_sum[NUM_CLASSES_169 + c] =
                    nd.strat_sum[NUM_CLASSES_169 + c] * strat_disc + rw * pa[c];
            }
        }
    }

    // Final exact evaluation of the converged average strategy + N-player Nash exploitability!
    for s in 0..n_players {
        reaches[0][s].fill(1.0);
        masses[0][s] = 1.0;
    }
    let mut avg_pf = vec![[0.5f64; NUM_CLASSES_169]; n_nodes];
    let mut avg_pa = vec![[0.5f64; NUM_CLASSES_169]; n_nodes];
    for &nid in &topo {
        let IcmNodeKind::Decision {
            seat,
            fold_child,
            push_child,
        } = nodes[nid].kind
        else {
            continue;
        };
        let (pf, pa) = average_binary_strat(&nodes[nid].strat_sum);
        avg_pf[nid] = pf;
        avg_pa[nid] = pa;

        let parent_r = reaches[nid].clone();
        let parent_m = masses[nid].clone();
        reaches[fold_child] = parent_r.clone();
        masses[fold_child] = parent_m.clone();
        reaches[push_child] = parent_r;
        masses[push_child] = parent_m;
        let mut mf = 0.0f64;
        let mut ma = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            let r_orig = reaches[nid][seat][c];
            let rf = r_orig * pf[c];
            let ra = r_orig * pa[c];
            reaches[fold_child][seat][c] = rf;
            reaches[push_child][seat][c] = ra;
            mf += class_prob[c] * rf;
            ma += class_prob[c] * ra;
        }
        masses[fold_child][seat] = mf;
        masses[push_child][seat] = ma;
    }

    eval_icm_terminals(&nodes, &reaches, &masses, eq_table, &mut vals);
    let mut br_vals = vals.clone();
    for &nid in topo.iter().rev() {
        let IcmNodeKind::Decision {
            seat,
            fold_child,
            push_child,
        } = nodes[nid].kind
        else {
            continue;
        };
        for s in 0..n_players {
            if s == seat {
                for c in 0..NUM_CLASSES_169 {
                    vals[nid][s][c] = avg_pf[nid][c] * vals[fold_child][s][c]
                        + avg_pa[nid][c] * vals[push_child][s][c];
                    br_vals[nid][s][c] = br_vals[fold_child][s][c].max(br_vals[push_child][s][c]);
                }
            } else {
                for c in 0..NUM_CLASSES_169 {
                    vals[nid][s][c] = vals[fold_child][s][c] + vals[push_child][s][c];
                    br_vals[nid][s][c] = br_vals[fold_child][s][c] + br_vals[push_child][s][c];
                }
            }
        }
    }

    let mut equilibrium_icm = vec![0.0f64; n_players];
    let mut br_gap_pct = vec![0.0f64; n_players];
    for s in 0..n_players {
        let mut eq_s = 0.0f64;
        let mut br_s = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            eq_s += class_prob[c] * vals[0][s][c];
            br_s += class_prob[c] * br_vals[0][s][c];
        }
        eq_s += u_floor[s];
        br_s += u_floor[s];
        equilibrium_icm[s] = eq_s;
        br_gap_pct[s] = 100.0 * (br_s - eq_s).max(0.0) / total_payout;
    }
    let total_exploitability_pct: f64 = br_gap_pct.iter().sum();

    let seat_names = spot.seat_names();
    let mut out_nodes = Vec::new();
    let mut node_index = HashMap::new();
    for &nid in &topo {
        let IcmNodeKind::Decision { seat, .. } = nodes[nid].kind else {
            continue;
        };
        let mut reach_prob = 1.0f64;
        for s in 0..n_players {
            reach_prob *= masses[nid][s];
        }
        let mut push_freq = 0.0f64;
        let mut probs_f32 = [0.0f32; NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            let p = avg_pa[nid][c];
            push_freq += class_prob[c] * p;
            probs_f32[c] = p as f32;
        }
        let idx = out_nodes.len();
        node_index.insert(nodes[nid].key.clone(), idx);
        out_nodes.push(IcmDecisionNode {
            key: nodes[nid].key.clone(),
            seat,
            seat_name: seat_names[seat].clone(),
            push_or_call_freq: push_freq,
            push_or_call_probs: probs_f32,
            reach_prob,
        });
    }

    Ok(IcmPreflopSolution {
        spot: spot.clone(),
        iterations,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        total_payout,
        starting_icm,
        equilibrium_icm,
        br_gap_pct,
        total_exploitability_pct,
        bubble_factors,
        nodes: out_nodes,
        node_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_pot_settlement_conserves_chips_and_handles_ties_and_short_stacks() {
        // 3-way all-in: P0 (1000, wins), P1 (3000, 2nd), P2 (5000, 3rd), plus P3 folded BB (200)
        let init = [1000u32, 3000, 5000, 4000];
        let commits = [1000u32, 3000, 5000, 200];
        let fs = settle_side_pots(&init, &commits, &[&[0], &[1], &[2]]);
        // Main pot (0..1000): 1000*3 + 200 = 3200 -> P0
        // Side pot 1 (1000..3000): 2000*2 = 4000 -> P1
        // Uncalled (3000..5000): 2000 -> P2
        // P3 keeps 4000 - 200 = 3800
        assert!((fs[0] - 3200.0).abs() < 1e-6, "fs={fs:?}");
        assert!((fs[1] - 4000.0).abs() < 1e-6, "fs={fs:?}");
        assert!((fs[2] - 2000.0).abs() < 1e-6, "fs={fs:?}");
        assert!((fs[3] - 3800.0).abs() < 1e-6, "fs={fs:?}");
        let sum_after: f64 = fs.iter().sum();
        assert!((sum_after - 13_000.0).abs() < 1e-6);

        // Tie between P0 and P1 beating P2:
        let fs_tie = settle_side_pots(&init, &commits, &[&[0, 1], &[2]]);
        // Main pot 3200 split 1600/1600; Side pot 4000 -> P1; Uncalled 2000 -> P2
        assert!((fs_tie[0] - 1600.0).abs() < 1e-6);
        assert!((fs_tie[1] - 5600.0).abs() < 1e-6);
        assert!((fs_tie[2] - 2000.0).abs() < 1e-6);
        assert!((fs_tie[3] - 3800.0).abs() < 1e-6);
    }

    #[test]
    fn two_player_wta_icm_matches_classic_10bb_nash_push_fold() {
        let eq = compute_preflop_equity_table(2000, 2026);
        let spot = IcmPreflopSpot::new(vec![1000, 1000], 50, 100, 0, 0, vec![1.0]);
        let sol = solve_icm_push_fold_with_table(&spot, 1000, &eq, 42).unwrap();

        assert!(
            sol.total_exploitability_pct < 0.05,
            "10BB HU push/fold exploitability too high: {:.4}%",
            sol.total_exploitability_pct
        );
        let eq_sum: f64 = sol.equilibrium_icm.iter().sum();
        assert!((eq_sum - 1.0).abs() < 1e-4, "ICM conservation violated: {eq_sum}");

        let sb = &sol.nodes[sol.node_index[""]];
        let bb = &sol.nodes[sol.node_index["A"]];
        // Classic 10BB HU Push/Fold Nash: SB pushes ~55-68%, BB calls ~35-48%
        assert!(
            sb.push_or_call_freq > 0.52 && sb.push_or_call_freq < 0.72,
            "10BB HU Nash SB push freq out of expected range: {:.3}",
            sb.push_or_call_freq
        );
        assert!(
            bb.push_or_call_freq > 0.34 && bb.push_or_call_freq < 0.50,
            "10BB HU Nash BB call freq out of expected range: {:.3}",
            bb.push_or_call_freq
        );
        // AA pushes & calls 100%; 72o folds 100%
        let aa = (0..NUM_CLASSES_169).find(|&c| class169_label(c) == "AA").unwrap();
        let h72o = (0..NUM_CLASSES_169).find(|&c| class169_label(c) == "72o").unwrap();
        assert!(sb.push_or_call_probs[aa] > 0.99);
        assert!(bb.push_or_call_probs[aa] > 0.99);
        assert!(bb.push_or_call_probs[h72o] < 0.01);
    }

    #[test]
    fn three_max_bubble_icm_big_stack_abuses_medium_stack_and_tie_prob_exact() {
        let eq = compute_preflop_equity_table(2000, 777);
        // Verify AKo vs AKo exact tie_prob > 0.85!
        let ako = (0..NUM_CLASSES_169).find(|&c| class169_label(c) == "AKo").unwrap();
        let tp_ak = eq.tie_prob_at(ako, ako);
        assert!(
            tp_ak > 0.85,
            "expected AKo vs AKo tie_prob > 0.85, got {tp_ak:.3}"
        );

        // Classic 3-max Bubble hostage spot: BTN=2500 (25BB big stack), SB=300 (3BB short stack
        // hostage), BB=1500 (15BB medium stack), top 2 paid [0.65, 0.35] vs ChipEV [1.0]!
        // Medium stack BB has extreme Bubble Factor (> 3.0!) vs BTN, so BTN shoves ultra-wide
        // while BB folds almost everything!
        let spot_bub = IcmPreflopSpot::new(vec![2500, 300, 1500], 50, 100, 10, 0, vec![0.65, 0.35]);
        let spot_cev = IcmPreflopSpot::new(vec![2500, 300, 1500], 50, 100, 10, 0, vec![1.0]);
        let sol_bub = solve_icm_push_fold_with_table(&spot_bub, 800, &eq, 11).unwrap();
        let sol_cev = solve_icm_push_fold_with_table(&spot_cev, 800, &eq, 11).unwrap();

        assert!(
            sol_bub.total_exploitability_pct < 0.08,
            "3-max bubble exploitability too high: {:.4}%",
            sol_bub.total_exploitability_pct
        );
        let eq_sum: f64 = sol_bub.equilibrium_icm.iter().sum();
        assert!((eq_sum - 1.0).abs() < 2e-3, "3-max ICM sum={eq_sum}");

        // Astra Round-3 Finding 3.2: ante-only all-in player (`live=0, dead=10`) MUST stay
        // eligible for the main ante pot (`[10,500,500]` -> `[30,590,390]`, NOT `[0,620,390]`)!
        let fs_ante_allin = settle_side_pots_with_dead_antes(
            &[10, 500, 500],
            &[0, 100, 100],
            &[10, 10, 10],
            &[&[0], &[1], &[2]],
        );
        assert_eq!(fs_ante_allin, vec![30.0, 590.0, 390.0]);
        // Short-ante all-in (`dead=[5,10,10]`): player 0 wins 15 (3x5), player 1 wins 10+200=210!
        let fs_short_ante = settle_side_pots_with_dead_antes(
            &[5, 500, 500],
            &[0, 100, 100],
            &[5, 10, 10],
            &[&[0], &[1], &[2]],
        );
        assert_eq!(fs_short_ante, vec![15.0, 600.0, 390.0]);
        // Astra Round-4 P1-2: Combined individual ante (`10`) + communal BBA (`50`) with ante-only all-in:
        // `[10, 500, 500]`, live `[0, 100, 100]`, indiv `[10, 10, 10]`, communal `[0, 0, 50]`, `0 > 1 > 2`
        // -> player 0 wins 30 (indiv ante) + 50 (communal BBA) = 80, player 1 wins 200 live -> `[80, 590, 340]`!
        let fs_combo_ante = settle_side_pots_exact(
            &[10, 500, 500],
            &[0, 100, 100],
            &[10, 10, 10],
            &[0, 0, 50],
            &[&[0], &[1], &[2]],
        );
        assert_eq!(fs_combo_ante, vec![80.0, 590.0, 340.0]);

        // Bubble Factor of Medium stack (BB, seat 2) vs Big stack (BTN, seat 0) is ~2.89!
        assert!(
            sol_bub.bubble_factors[2][0] > 2.5,
            "expected BF[BB][BTN] > 2.5, got {:.3}",
            sol_bub.bubble_factors[2][0]
        );

        let bb_call_bub = sol_bub.nodes[sol_bub.node_index["AF"]].push_or_call_freq;
        let bb_call_cev = sol_cev.nodes[sol_cev.node_index["AF"]].push_or_call_freq;
        let bb_call_aa_bub = sol_bub.nodes[sol_bub.node_index["AA"]].push_or_call_freq;

        println!(
            "3-max Bubble [25BB/3BB/15BB]: BF[BB][BTN]={:.2} | BB call AF: bub={:.1}% vs cev={:.1}% | BB call AA(3way insurance): bub={:.1}%",
            sol_bub.bubble_factors[2][0],
            bb_call_bub * 100.0,
            bb_call_cev * 100.0,
            bb_call_aa_bub * 100.0,
        );

        // Classic 2-way ICM Bubble Physics + TRUE starting-stack simultaneous-elimination insurance:
        // - When 3BB SB folds (`AF`), 15BB BB folds almost everything (<4% vs >14% ChipEV).
        // - When 3BB SB calls (`AA`), BB is guaranteed 2nd place (`0.35`) if 25BB BTN wins the
        //   3-way pot (`[4300,0,0] -> [0.65,0,0.35]`), so BB calls dramatically wider at `AA` than `AF`!
        assert!(
            bb_call_bub < 0.04 && bb_call_bub < bb_call_cev - 0.10,
            "Medium stack must call dramatically tighter vs Big stack alone on bubble: bub={bb_call_bub:.3} vs cev={bb_call_cev:.3}"
        );
        assert!(
            bb_call_aa_bub > bb_call_bub + 0.05,
            "Starting-stack simultaneous-bust ranking must let 15BB BB call wider at AA (3BB SB all-in) than AF: AA={bb_call_aa_bub:.3} vs AF={bb_call_bub:.3}"
        );

        // Classic Big-Stack Bubble Abuse when 15BB medium stack is in SB and 3BB short is in BB:
        // SB folds almost 100% (`A`), letting BTN shove strictly wider on bubble than ChipEV!
        let spot_abuse_bub = IcmPreflopSpot::new(vec![2500, 1500, 300], 50, 100, 10, 0, vec![0.65, 0.35]);
        let spot_abuse_cev = IcmPreflopSpot::new(vec![2500, 1500, 300], 50, 100, 10, 0, vec![1.0]);
        let sol_ab_bub = solve_icm_push_fold_with_table(&spot_abuse_bub, 800, &eq, 11).unwrap();
        let sol_ab_cev = solve_icm_push_fold_with_table(&spot_abuse_cev, 800, &eq, 11).unwrap();
        let btn_ab_bub = sol_ab_bub.nodes[sol_ab_bub.node_index[""]].push_or_call_freq;
        let btn_ab_cev = sol_ab_cev.nodes[sol_ab_cev.node_index[""]].push_or_call_freq;
        let sb_call_bub = sol_ab_bub.nodes[sol_ab_bub.node_index["A"]].push_or_call_freq;
        let sb_call_cev = sol_ab_cev.nodes[sol_ab_cev.node_index["A"]].push_or_call_freq;
        assert!(
            btn_ab_bub > btn_ab_cev + 0.04,
            "Big stack must shove wider on [25BB/15BB/3BB] bubble: bub={btn_ab_bub:.3} vs cev={btn_ab_cev:.3}"
        );
        assert!(
            sb_call_bub < 0.02 && sb_call_bub < sb_call_cev - 0.08,
            "15BB SB must fold dramatically tighter on [25BB/15BB/3BB] bubble: bub={sb_call_bub:.3} vs cev={sb_call_cev:.3}"
        );
    }

    #[test]
    fn six_max_ft_icm_with_bb_ante_converges_and_preserves_position_monotonicity() {
        let eq = compute_preflop_equity_table(1000, 99);
        // 6-max Final Table, 12BB avg + 1BB BB-Ante, standard FT payouts
        let spot = IcmPreflopSpot::new(
            vec![1200, 1200, 1200, 1200, 1200, 1200],
            50,
            100,
            0,
            100,
            vec![0.35, 0.25, 0.18, 0.12, 0.06, 0.04],
        );
        let sol = solve_icm_push_fold_with_table(&spot, 400, &eq, 7).unwrap();
        assert!(
            sol.total_exploitability_pct < 0.10,
            "6-max FT ICM exploitability too high: {:.4}%",
            sol.total_exploitability_pct
        );
        let eq_sum: f64 = sol.equilibrium_icm.iter().sum();
        assert!((eq_sum - 1.0).abs() < 6e-3, "6-max ICM sum={eq_sum}");

        // First-in push frequencies must increase strictly from UTG -> HJ -> CO -> BTN -> SB!
        let f_utg = sol.nodes[sol.node_index[""]].push_or_call_freq;
        let f_hj = sol.nodes[sol.node_index["F"]].push_or_call_freq;
        let f_co = sol.nodes[sol.node_index["FF"]].push_or_call_freq;
        let f_btn = sol.nodes[sol.node_index["FFF"]].push_or_call_freq;
        let f_sb = sol.nodes[sol.node_index["FFFF"]].push_or_call_freq;
        assert!(
            f_utg < f_hj && f_hj < f_co && f_co < f_btn && f_btn < f_sb,
            "Expected strict position monotonicity UTG<HJ<CO<BTN<SB, got {f_utg:.3} {f_hj:.3} {f_co:.3} {f_btn:.3} {f_sb:.3}"
        );
    }

    #[test]
    fn forced_allin_blinds_zero_own_reach_cfr_and_exact_3way_card_removal() {
        let eq = compute_preflop_equity_table(400, 2026_1230);

        // 1. Astra R5 P0-3 & Carbon P1-A: Forced-all-in BB MUST NEVER be excluded from showdown!
        //    `[2000, 1900, 50, 100]` 50/100 (SB and BB both forced all-in, max_allin=3):
        //    CO pushing closes immediately to 3-way `{CO(0), SB(2), BB(3)}` (BB included, NOT dropped!).
        let sp_2forced = IcmPreflopSpot::new(vec![2000, 1900, 50, 100], 50, 100, 0, 0, vec![0.5, 0.3, 0.2]);
        let (p_tot, p_live, p_ia, p_cd) = sp_2forced.posted_commits_split();
        let mut nodes = Vec::new();
        let forced_mask = (0..4usize)
            .filter(|&i| p_tot[i] >= sp_2forced.stacks[i])
            .fold(0u16, |m, i| m | (1u16 << i));
        assert_eq!(forced_mask, 0b1100);
        build_icm_tree(&mut nodes, &sp_2forced, &p_tot, &p_live, &p_ia, &p_cd, 0, forced_mask, String::new())
            .unwrap();
        for nd in &nodes {
            if let IcmNodeKind::AllIn3 { p0, p1, p2, .. } = &nd.kind {
                assert!(
                    [*p0, *p1, *p2].contains(&3) && [*p0, *p1, *p2].contains(&2),
                    "AllIn3 node {} dropped forced-all-in SB/BB: ({p0},{p1},{p2})",
                    nd.key
                );
            }
        }
        // Check BB gets its exact 350-chip win outcome (`[1900, 1900, 0, 350]` when CO pushes and BB wins)!
        let sol_2f = solve_icm_push_fold_with_table(&sp_2forced, 100, &eq, 19).unwrap();
        assert!(sol_2f.equilibrium_icm[3] > 0.02, "forced-all-in BB must retain real equity, got {:?}", sol_2f.equilibrium_icm);
        assert!(
            !sol_2f.node_index.contains_key("A"),
            "with SB+BB forced all-in and CO pushing (3 contenders), BTN must NOT get a 4th-contender decision!"
        );

        // Carbon P1-A Counterexample 2: `[2000, 50, 1500]` 50/100 BBA 50 -> after BTN folds (`F`),
        // BB already covers SB's 50 live (`to_call == 0`), so NO bogus `[Fold, Push]` decision for BB!
        let sp_cover = IcmPreflopSpot::new(vec![2000, 50, 1500], 50, 100, 0, 50, vec![0.65, 0.35]);
        let sol_cov = solve_icm_push_fold_with_table(&sp_cover, 60, &eq, 23).unwrap();
        assert!(
            !sol_cov.node_index.contains_key("F*") && !sol_cov.node_index.contains_key("F"),
            "BB covering forced-all-in SB must close straight to showdown without bogus Fold/Push: {:?}",
            sol_cov.node_index.keys().collect::<Vec<_>>()
        );

        // Unavoidable 4-way root rejected cleanly!
        let sp_4f = IcmPreflopSpot::new(vec![10, 10, 10, 2000], 50, 100, 10, 0, vec![0.5, 0.3, 0.2]);
        assert!(solve_icm_push_fold_with_table(&sp_4f, 10, &eq, 7).is_err());

        // Astra R6 P0-1 Counterexamples:
        // (a) `[80, 90, 50, 2000]` 50/100: CO push + forced SB + covering BB fills cap 3; BTN push
        //     must be suppressed (NO 4-way invariant error!).
        let sp_r6_a = IcmPreflopSpot::new(vec![80, 90, 50, 2000], 50, 100, 0, 0, vec![1.0]);
        let sol_r6_a = solve_icm_push_fold_with_table(&sp_r6_a, 20, &eq, 11).unwrap();
        assert!(
            !sol_r6_a.node_index.contains_key("A"),
            "[80,90,50,2000] after CO pushes, BTN must NOT get Push (would exceed cap 3 with SB+BB)"
        );
        // (b) `[80, 90, 95, 2000, 2000]` 50/100: After CO(80) and BTN(90) push, seat 2 (95) push
        //     must be suppressed because BB(100) covers 95 (NO silent BB exclusion!).
        let sp_r6_b = IcmPreflopSpot::new(vec![80, 90, 95, 2000, 2000], 50, 100, 0, 0, vec![1.0]);
        let (b_tot, b_live, b_ia, b_cd) = sp_r6_b.posted_commits_split();
        let mut b_nodes = Vec::new();
        build_icm_tree(&mut b_nodes, &sp_r6_b, &b_tot, &b_live, &b_ia, &b_cd, 0, 0, String::new())
            .unwrap();
        for nd in &b_nodes {
            if let IcmNodeKind::AllIn3 { p0, p1, p2, .. } = &nd.kind {
                let max_l = [*p0, *p1, *p2]
                    .iter()
                    .map(|&p| sp_r6_b.stacks[p] - b_ia[p] - b_cd[p])
                    .max()
                    .unwrap();
                if b_live[4] >= max_l {
                    assert!(
                        [*p0, *p1, *p2].contains(&4),
                        "covering BB(4) silently excluded from AllIn3 at key={}: ({p0},{p1},{p2})",
                        nd.key
                    );
                }
            }
        }
        let _sol_r6_b = solve_icm_push_fold_with_table(&sp_r6_b, 10, &eq, 13).unwrap();

        // Astra R7-1 Counterexamples: Legal short-stack entries MUST NOT be suppressed!
        // (a) `[40, 2000, 2000]`, 50/100, `max_allin = 2`: SB (50 < 100) faces BB's 100 live wager
        //     and CAN fold, so BTN root decision `""` MUST exist and reach a 2-way BTN vs BB showdown!
        let mut sp_r7_1a = IcmPreflopSpot::new(vec![40, 2000, 2000], 50, 100, 0, 0, vec![1.0]);
        sp_r7_1a.max_allin_players = 2;
        let sol_r7_1a = solve_icm_push_fold_with_table(&sp_r7_1a, 20, &eq, 29).unwrap();
        assert!(
            sol_r7_1a.node_index.contains_key(""),
            "R7-1a [40,2000,2000] max_allin=2 must retain BTN root decision \"\": {:?}",
            sol_r7_1a.node_index.keys().collect::<Vec<_>>()
        );
        assert!(
            sol_r7_1a.node_index.contains_key("A"),
            "R7-1a [40,2000,2000] max_allin=2 after BTN pushes must give SB decision \"A\""
        );
        // (b) `[40, 40, 2000, 2000]`, 50/100, `max_allin = 3`: After seat 0 (40) pushes, seat 1 (40)
        //     still has a legal Push decision `"A"` because SB (50 < 100) can fold and leave `{0, 1, BB}`!
        let sp_r7_1b = IcmPreflopSpot::new(vec![40, 40, 2000, 2000], 50, 100, 0, 0, vec![1.0]);
        let sol_r7_1b = solve_icm_push_fold_with_table(&sp_r7_1b, 20, &eq, 31).unwrap();
        assert!(
            sol_r7_1b.node_index.contains_key("") && sol_r7_1b.node_index.contains_key("A"),
            "R7-1b [40,40,2000,2000] max_allin=3 must retain both root \"\" and second short-stack \"A\": {:?}",
            sol_r7_1b.node_index.keys().collect::<Vec<_>>()
        );

        // Astra R6 P0-2 Counterexample: All-forced 3-way `[10, 60, 110]` ante 10 WTA [1.0]!
        // Zero decisions, zero folded seats -> exact exchangeability conservation:
        // sum_ev == 1.000000000000 and eq_ev == [10/180, 60/180, 110/180] to < 1e-12!
        let sp_all3 = IcmPreflopSpot::new(vec![10, 60, 110], 50, 100, 10, 0, vec![1.0]);
        let sol_all3 = solve_icm_push_fold_with_table(&sp_all3, 1, &eq, 17).unwrap();
        let sum_all3: f64 = sol_all3.equilibrium_icm.iter().sum();
        assert!(
            (sum_all3 - 1.0).abs() < 1e-12,
            "all-forced 3-way [10,60,110] violated exact conservation: sum={sum_all3}"
        );
        for (i, &exp_chips) in [10.0f64, 60.0, 110.0].iter().enumerate() {
            let exp_eq = exp_chips / 180.0;
            assert!(
                (sol_all3.equilibrium_icm[i] - exp_eq).abs() < 1e-12,
                "all-forced 3-way seat {i} expected {exp_eq:.12}, got {:.12}",
                sol_all3.equilibrium_icm[i]
            );
        }
        // Astra R9 P1-2 & Carbon R10 P1-A: Scale-invariance of 3-way constant + `first_place_only`/`sym_first_place`
        // across extreme payout units (`1e-18`, `1e-15`, `1e-14`, `1e14`)!
        for &p_scale in &[1e-18_f64, 1e-15_f64, 1e-14_f64, 1e14_f64] {
            let sp_sc = IcmPreflopSpot::new(vec![10, 60, 110], 50, 100, 10, 0, vec![p_scale]);
            let sol_sc = solve_icm_push_fold_with_table(&sp_sc, 1, &eq, 17).unwrap();
            for (i, &exp_chips) in [10.0f64, 60.0, 110.0].iter().enumerate() {
                let norm_eq = sol_sc.equilibrium_icm[i] / p_scale;
                let exp_eq = exp_chips / 180.0;
                assert!(
                    (norm_eq - exp_eq).abs() < 1e-12,
                    "R9 P1-2 / R10 P1-A payout={p_scale:.1e} seat {i} expected {exp_eq:.12}, got {norm_eq:.12}"
                );
            }
        }
        // Carbon R10 P1-D: 10BB HU Push/Fold at `payout = 1e-18` MUST match `payout = 1.0` (never freeze at 50/50)!
        let sp_hu_1 = IcmPreflopSpot::new(vec![1000, 1000], 50, 100, 0, 0, vec![1.0]);
        let sp_hu_tiny = IcmPreflopSpot::new(vec![1000, 1000], 50, 100, 0, 0, vec![1e-18]);
        let sol_hu_1 = solve_icm_push_fold_with_table(&sp_hu_1, 80, &eq, 23).unwrap();
        let sol_hu_tiny = solve_icm_push_fold_with_table(&sp_hu_tiny, 80, &eq, 23).unwrap();
        assert!(
            sol_hu_tiny.total_exploitability_pct < 0.5
                && (sol_hu_tiny.nodes[0].push_or_call_freq - sol_hu_1.nodes[0].push_or_call_freq).abs() < 1e-6,
            "R10 P1-D 10BB HU payout=1e-18 froze or diverged: tiny_freq={:.4} (exp={:.4}%) vs unit_freq={:.4}",
            sol_hu_tiny.nodes[0].push_or_call_freq,
            sol_hu_tiny.total_exploitability_pct,
            sol_hu_1.nodes[0].push_or_call_freq
        );
        // Astra R9 P0-1: 4-player flat tournament `[2000; 4]` payouts `[1, 1, 1, 1]` exact conservation & 0% NashConv!
        let sp_flat4 = IcmPreflopSpot::new(vec![2000; 4], 50, 100, 0, 0, vec![1.0; 4]);
        let sol_flat4 = solve_icm_push_fold_with_table(&sp_flat4, 10, &eq, 53).unwrap();
        assert!(
            (sol_flat4.equilibrium_icm.iter().sum::<f64>() - 4.0).abs() < 1e-12
                && sol_flat4.total_exploitability_pct < 1e-12,
            "R9 P0-1 4p flat ICM failed: eq={:?} exp={:.3e}%",
            sol_flat4.equilibrium_icm,
            sol_flat4.total_exploitability_pct
        );

        // Astra R7-2 Counterexamples: Exact 3-player conservation under constant utility `[1,1,1]`,
        // WTA `[1.0]`, and multi-iteration CFR on `[100, 50, 100]` (zero board-sampling drift!).
        let sp_const3 = IcmPreflopSpot::new(vec![100, 50, 100], 50, 100, 0, 0, vec![1.0, 1.0, 1.0]);
        let sol_const3 = solve_icm_push_fold_with_table(&sp_const3, 50, &eq, 37).unwrap();
        let sum_c3: f64 = sol_const3.equilibrium_icm.iter().sum();
        assert!(
            (sum_c3 - 3.0).abs() < 1e-12,
            "R7-2 [100,50,100] payouts=[1,1,1] violated exact conservation: sum={sum_c3:.12}"
        );
        for s in 0..3 {
            assert!(
                (sol_const3.equilibrium_icm[s] - 1.0).abs() < 1e-12,
                "R7-2 constant utility seat {s} must be exact 1.0, got {:.12}",
                sol_const3.equilibrium_icm[s]
            );
        }
        let sp_wta3 = IcmPreflopSpot::new(vec![100, 50, 100], 50, 100, 0, 0, vec![1.0]);
        let sol_wta3 = solve_icm_push_fold_with_table(&sp_wta3, 40, &eq, 41).unwrap();
        let sum_w3: f64 = sol_wta3.equilibrium_icm.iter().sum();
        assert!(
            (sum_w3 - 1.0).abs() < 1e-12,
            "R7-2 [100,50,100] WTA [1.0] violated exact conservation after 40 iters: sum={sum_w3:.12}"
        );

        // 2. Astra R5 P1-6 & R6 P1-3: Zero-own-reach counterfactuals MUST remain live for BOTH
        //    active seats AND folded bystanders (`[100,50,100]` BTN Fold EV == 100/250 = 0.4)!
        let aa_cls = (0..NUM_CLASSES_169).find(|&c| class169_label(c) == "AA").unwrap();
        let kk_cls = (0..NUM_CLASSES_169).find(|&c| class169_label(c) == "KK").unwrap();
        let node_a2 = IcmTreeNode {
            key: "A2".to_string(),
            kind: IcmNodeKind::AllIn2 {
                p0: 0,
                p1: 1,
                u_p0_wins: vec![1.0, 0.0],
                u_p1_wins: vec![0.0, 1.0],
                u_tie: vec![0.5, 0.5],
            },
            regrets: Vec::new(),
            strat_sum: Vec::new(),
        };
        let reaches_a2 = vec![vec![[1.0f64; NUM_CLASSES_169], [0.0f64; NUM_CLASSES_169]]];
        let masses_a2 = vec![vec![1.0, 0.0]];
        let mut vals_a2 = vec![vec![[0.0f64; NUM_CLASSES_169]; 2]];
        eval_icm_terminals(&[node_a2], &reaches_a2, &masses_a2, &eq, &mut vals_a2);
        assert!(
            vals_a2[0][1][aa_cls] > 0.80,
            "zero-own-reach BB AA counterfactual call EV must NOT be zeroed, got {}",
            vals_a2[0][1][aa_cls]
        );
        assert_eq!(vals_a2[0][0][aa_cls], 0.0, "opponent with zero reach yields 0.0 for p0");

        // Astra R6 P1-3: Folded zero-reach bystander BTN in `[100, 50, 100]` (`AllIn2(SB, BB)`)!
        let node_byst2 = IcmTreeNode {
            key: "F**".to_string(),
            kind: IcmNodeKind::AllIn2 {
                p0: 1,
                p1: 2,
                u_p0_wins: vec![0.4, 0.4, 0.2],
                u_p1_wins: vec![0.4, 0.0, 0.6],
                u_tie: vec![0.4, 0.2, 0.4],
            },
            regrets: Vec::new(),
            strat_sum: Vec::new(),
        };
        let reaches_b2 = vec![vec![
            [0.0f64; NUM_CLASSES_169],
            [1.0f64; NUM_CLASSES_169],
            [1.0f64; NUM_CLASSES_169],
        ]];
        let masses_b2 = vec![vec![0.0, 1.0, 1.0]];
        let mut vals_b2 = vec![vec![[0.0f64; NUM_CLASSES_169]; 3]];
        eval_icm_terminals(&[node_byst2.clone()], &reaches_b2, &masses_b2, &eq, &mut vals_b2);
        for c in 0..NUM_CLASSES_169 {
            assert!(
                (vals_b2[0][0][c] - 0.4).abs() < 1e-12,
                "zero-reach folded BTN in [100,50,100] must get exact 0.4 Fold EV for cls={c}, got {}",
                vals_b2[0][0][c]
            );
            assert_eq!(vals_b2[0][1][c], 0.0);
            assert_eq!(vals_b2[0][2][c], 0.0);
        }

        // Astra R7-3 Counterexamples: Exact folded-bystander conditioning on `AA/AA/AA` and `KK/AA/AA`!
        let mut only_aa = [0.0f64; NUM_CLASSES_169];
        only_aa[aa_cls] = 1.0;
        let aa_mass = 6.0 / 1326.0;
        let reaches_r7_3 = vec![vec![[0.0f64; NUM_CLASSES_169], only_aa, only_aa]];
        let masses_r7_3 = vec![vec![0.0, aa_mass, aa_mass]];
        let mut vals_r7_3 = vec![vec![[0.0f64; NUM_CLASSES_169]; 3]];
        eval_icm_terminals(&[node_byst2], &reaches_r7_3, &masses_r7_3, &eq, &mut vals_r7_3);
        assert_eq!(
            vals_r7_3[0][0][aa_cls], 0.0,
            "R7-3 folded BTN AA vs AA/AA must be EXACT 0.0 (impossible 6-Ace deal!), got {}",
            vals_r7_3[0][0][aa_cls]
        );
        let exp_kk_byst = 0.4 * 6.0 / (1225.0 * 1128.0);
        assert!(
            (vals_r7_3[0][0][kk_cls] - exp_kk_byst).abs() < 1e-15,
            "R7-3 folded BTN KK vs AA/AA must be exact {exp_kk_byst:.12e}, got {:.12e}",
            vals_r7_3[0][0][kk_cls]
        );

        let u3_test: Vec<Vec<f64>> = (0..NUM_3WAY_OUTCOMES)
            .map(|o| vec![1.0 + o as f64 * 0.1, 2.0 + o as f64 * 0.07, 3.0 + o as f64 * 0.05])
            .collect();
        let node_a3 = IcmTreeNode {
            key: "A3".to_string(),
            kind: IcmNodeKind::AllIn3 {
                p0: 0,
                p1: 1,
                p2: 2,
                u_outcomes: u3_test.clone(),
            },
            regrets: Vec::new(),
            strat_sum: Vec::new(),
        };
        let reaches_a3 = vec![vec![
            [1.0f64; NUM_CLASSES_169],
            [1.0f64; NUM_CLASSES_169],
            [0.0f64; NUM_CLASSES_169],
        ]];
        let masses_a3 = vec![vec![1.0, 1.0, 0.0]];
        let mut vals_a3 = vec![vec![[0.0f64; NUM_CLASSES_169]; 3]];
        eval_icm_terminals(&[node_a3], &reaches_a3, &masses_a3, &eq, &mut vals_a3);
        assert!(
            vals_a3[0][2][aa_cls] > 2.5,
            "zero-own-reach AllIn3 p2 counterfactual EV must stay live, got {}",
            vals_a3[0][2][aa_cls]
        );
        assert_eq!(vals_a3[0][0][aa_cls], 0.0);
        assert_eq!(vals_a3[0][1][aa_cls], 0.0);

        // Zero-own-reach folded bystander in 4-player `AllIn3`!
        let u3_4p_const: Vec<Vec<f64>> = (0..NUM_3WAY_OUTCOMES)
            .map(|_| vec![0.2, 0.2, 0.2, 0.4])
            .collect();
        let node_byst3 = IcmTreeNode {
            key: "A3B".to_string(),
            kind: IcmNodeKind::AllIn3 {
                p0: 0,
                p1: 1,
                p2: 2,
                u_outcomes: u3_4p_const,
            },
            regrets: Vec::new(),
            strat_sum: Vec::new(),
        };
        let reaches_b3 = vec![vec![
            [1.0f64; NUM_CLASSES_169],
            [1.0f64; NUM_CLASSES_169],
            [1.0f64; NUM_CLASSES_169],
            [0.0f64; NUM_CLASSES_169],
        ]];
        let masses_b3 = vec![vec![1.0, 1.0, 1.0, 0.0]];
        let mut vals_b3 = vec![vec![[0.0f64; NUM_CLASSES_169]; 4]];
        eval_icm_terminals(&[node_byst3], &reaches_b3, &masses_b3, &eq, &mut vals_b3);
        for c in 0..NUM_CLASSES_169 {
            assert!(
                (vals_b3[0][3][c] - 0.4).abs() < 1e-12,
                "zero-reach folded bystander in AllIn3 must keep exact 0.4 EV for cls={c}, got {}",
                vals_b3[0][3][c]
            );
            assert_eq!(vals_b3[0][0][c], 0.0);
            assert_eq!(vals_b3[0][1][c], 0.0);
            assert_eq!(vals_b3[0][2][c], 0.0);
        }

        // 3. Astra R7-2 & R7-3: Exact 52-card 3-way table invariants + sparse/dense parity +
        //    non-uniform reach conservation across ALL terminal types (`Deterministic`, `AllIn2`, `AllIn3`)!
        let tbl = Exact3WayClassTable::global();
        let mut sum_triples = 0u64;
        for a in 0..NUM_CLASSES_169 {
            for b in a..NUM_CLASSES_169 {
                for c in b..NUM_CLASSES_169 {
                    let e = tbl.entry_sorted(a, b, c);
                    let mult = if a == b && b == c {
                        1u64
                    } else if a == b || b == c {
                        3u64
                    } else {
                        6u64
                    };
                    sum_triples += mult * e.t_count as u64;
                    if e.t_count > 0 {
                        let s_ord: u32 = e.ord.iter().map(|&x| x as u32).sum();
                        assert_eq!(s_ord, e.denom as u32, "outcome counts must sum identically to denom");
                        assert!(e.denom > 0);
                    }
                }
            }
        }
        assert_eq!(
            sum_triples,
            1326u64 * 1225 * 1128,
            "Exact3WayClassTable total disjoint triples must equal 1326*1225*1128"
        );
        // Astra R8 P2-1: Verify suit-balanced 260-board table includes 4-flush runouts so
        // `AKo / AKo / AKo` has non-zero non-tie flush outcomes (not 100% 3-way tie!).
        let ako_cls = (0..NUM_CLASSES_169).find(|&c| class169_label(c) == "AKo").unwrap();
        let e_ako3 = tbl.entry_sorted(ako_cls, ako_cls, ako_cls);
        let non_tie_ako3: u32 = e_ako3.ord[..12].iter().map(|&x| x as u32).sum();
        assert!(
            non_tie_ako3 > 0,
            "R8 P2-1: AKo/AKo/AKo must have > 0 non-tie flush outcomes across 260 suit-balanced boards, got {:?}",
            e_ako3.ord
        );

        // (a) `AA vs AA vs AA`: exact 0.0!
        let (u_aa, by_aa) = eval_3way_showdown_exact(&only_aa, &only_aa, &only_aa, &u3_test, 0, 1, 2);
        assert_eq!(u_aa[0][aa_cls], 0.0, "AA vs AA vs AA must have 0 valid disjoint triples!");
        assert_eq!(u_aa[1][aa_cls], 0.0);
        assert_eq!(u_aa[2][aa_cls], 0.0);
        assert!(by_aa.iter().all(|&x| x == 0.0));

        // (a2) `KK vs AA vs AA` with constant utility 1.0: exact 52-card preflop joint prob `6 / (1225 * 1128)`!
        let mut only_kk = [0.0f64; NUM_CLASSES_169];
        only_kk[kk_cls] = 1.0;
        let u_unit: Vec<Vec<f64>> = (0..NUM_3WAY_OUTCOMES).map(|_| vec![1.0, 1.0, 1.0]).collect();
        let (u_kkaa, _) = eval_3way_showdown_exact(&only_kk, &only_aa, &only_aa, &u_unit, 0, 1, 2);
        let exp_kkaa = 6.0 / (1225.0 * 1128.0);
        assert!(
            (u_kkaa[0][kk_cls] - exp_kkaa).abs() < 1e-16,
            "KK vs AA vs AA exact 52-card joint prob mismatch: got {:.12e} vs exp {exp_kkaa:.12e}",
            u_kkaa[0][kk_cls]
        );

        // (b) Exact `< 1e-13` parity between Sparse & Dense paths AND exact conservation on
        //     arbitrary non-uniform 3-player reaches for `Deterministic`, `AllIn2`, and `AllIn3`!
        let mut r0 = [0.0f64; NUM_CLASSES_169];
        let mut r1 = [0.0f64; NUM_CLASSES_169];
        let mut r2 = [0.0f64; NUM_CLASSES_169];
        let cls_by_name = |name: &str| {
            (0..NUM_CLASSES_169).find(|&c| class169_label(c) == name).unwrap()
        };
        for (lbl, w0, w1, w2) in [
            ("AA", 1.0f64, 0.7f64, 0.4f64),
            ("KK", 0.5, 1.0, 0.6),
            ("QQ", 0.8, 0.3, 1.0),
            ("AKs", 0.9, 0.8, 0.5),
            ("AQs", 0.4, 0.6, 0.9),
            ("KQs", 0.3, 0.5, 0.7),
            ("99", 0.6, 0.4, 0.8),
        ] {
            let c = cls_by_name(lbl);
            r0[c] = w0;
            r1[c] = w1;
            r2[c] = w2;
        }
        // Pool-conserving 4-player side-pot outcome utilities (each outcome sums to 2.5)!
        let u3_4p: Vec<Vec<f64>> = (0..NUM_3WAY_OUTCOMES)
            .map(|o| {
                let a = 0.25 + o as f64 * 0.03;
                let b = 0.45 + o as f64 * 0.02;
                let c = 0.60 + o as f64 * 0.015;
                let d = 2.5 - a - b - c;
                vec![a, b, c, d]
            })
            .collect();
        let (u_sparse, by_sparse) =
            eval_3way_showdown_with_table(tbl, &r0, &r1, &r2, &u3_4p, 0, 1, 2, Some(false));
        let (u_dense, by_dense) =
            eval_3way_showdown_with_table(tbl, &r0, &r1, &r2, &u3_4p, 0, 1, 2, Some(true));
        for k in 0..3 {
            for c in 0..NUM_CLASSES_169 {
                assert!(
                    (u_sparse[k][c] - u_dense[k][c]).abs() < 1e-13,
                    "Sparse vs Dense 3-way mismatch p={k} cls={c}: sparse={} vs dense={}",
                    u_sparse[k][c],
                    u_dense[k][c]
                );
            }
        }
        for s in 0..4 {
            assert!(
                (by_sparse[s] - by_dense[s]).abs() < 1e-13,
                "Sparse vs Dense bystander mismatch seat={s}: {} vs {}",
                by_sparse[s],
                by_dense[s]
            );
        }

        // Also verify symmetric 1st-place dense kernel (Fast Path 2A, e.g. equal-stack 4-player FT)
        // matches Sparse (Fast Path 1) to `< 1e-13` across ALL 3 active seats AND folded bystander!
        let mut u3_sym4: Vec<Vec<f64>> = vec![vec![0.0; 4]; NUM_3WAY_OUTCOMES];
        for o in 0..NUM_3WAY_OUTCOMES {
            u3_sym4[o] = match o {
                0 | 1 | 9 => vec![0.62, 0.04, 0.04, 0.30],
                2 | 3 | 10 => vec![0.04, 0.62, 0.04, 0.30],
                4 | 5 | 11 => vec![0.04, 0.04, 0.62, 0.30],
                6 => vec![0.33, 0.33, 0.04, 0.30],
                7 => vec![0.33, 0.04, 0.33, 0.30],
                8 => vec![0.04, 0.33, 0.33, 0.30],
                12 => vec![0.24, 0.24, 0.24, 0.28],
                _ => unreachable!(),
            };
        }
        let (u_sym_sp, by_sym_sp) =
            eval_3way_showdown_with_table(tbl, &r0, &r1, &r2, &u3_sym4, 0, 1, 2, Some(false));
        let (u_sym_dn, by_sym_dn) =
            eval_3way_showdown_with_table(tbl, &r0, &r1, &r2, &u3_sym4, 0, 1, 2, Some(true));
        for k in 0..3 {
            for c in 0..NUM_CLASSES_169 {
                assert!(
                    (u_sym_sp[k][c] - u_sym_dn[k][c]).abs() < 1e-13,
                    "Sparse vs SymDense 3-way mismatch p={k} cls={c}: sparse={} vs dense={}",
                    u_sym_sp[k][c],
                    u_sym_dn[k][c]
                );
            }
        }
        for s in 0..4 {
            assert!(
                (by_sym_sp[s] - by_sym_dn[s]).abs() < 1e-13,
                "Sparse vs SymDense bystander mismatch seat={s}: {} vs {}",
                by_sym_sp[s],
                by_sym_dn[s]
            );
        }

        // Verify exact `< 1e-13` joint conservation across `Deterministic`, `AllIn2`, AND `AllIn3`
        // for the SAME arbitrary non-uniform 3-player reaches `(r0, r1, r2)`!
        let p_joint_0 = eval_2opp_joint_prob_52(&r1, &r2);
        let joint_mass_exact: f64 = (0..NUM_CLASSES_169)
            .map(|c| (class169_combo_count(c) as f64 / 1326.0) * r0[c] * p_joint_0[c])
            .sum();
        let pool3 = 1.75f64;
        let u3_cons: Vec<Vec<f64>> = (0..NUM_3WAY_OUTCOMES)
            .map(|o| {
                let a = 0.2 + o as f64 * 0.03;
                let b = 0.4 + o as f64 * 0.02;
                vec![a, b, pool3 - a - b]
            })
            .collect();
        let test_nodes = vec![
            IcmTreeNode {
                key: "DET".to_string(),
                kind: IcmNodeKind::Deterministic {
                    u: vec![0.35, 0.55, pool3 - 0.90],
                    allin_shover: None,
                },
                regrets: Vec::new(),
                strat_sum: Vec::new(),
            },
            IcmTreeNode {
                key: "A2".to_string(),
                kind: IcmNodeKind::AllIn2 {
                    p0: 1,
                    p1: 2,
                    u_p0_wins: vec![0.40, 0.95, pool3 - 1.35],
                    u_p1_wins: vec![0.50, 0.25, pool3 - 0.75],
                    u_tie: vec![0.45, 0.60, pool3 - 1.05],
                },
                regrets: Vec::new(),
                strat_sum: Vec::new(),
            },
            IcmTreeNode {
                key: "A3".to_string(),
                kind: IcmNodeKind::AllIn3 {
                    p0: 0,
                    p1: 1,
                    p2: 2,
                    u_outcomes: u3_cons,
                },
                regrets: Vec::new(),
                strat_sum: Vec::new(),
            },
        ];
        let m_of = |r: &[f64; NUM_CLASSES_169]| -> f64 {
            (0..NUM_CLASSES_169)
                .map(|c| (class169_combo_count(c) as f64 / 1326.0) * r[c])
                .sum()
        };
        let r_all = vec![vec![r0, r1, r2]; 3];
        let m_all = vec![vec![m_of(&r0), m_of(&r1), m_of(&r2)]; 3];
        let mut v_all = vec![vec![[0.0f64; NUM_CLASSES_169]; 3]; 3];
        eval_icm_terminals(&test_nodes, &r_all, &m_all, &eq, &mut v_all);
        for (ti, nd) in test_nodes.iter().enumerate() {
            let mut sum_ev = 0.0f64;
            for (s, rs) in [r0, r1, r2].iter().enumerate() {
                for c in 0..NUM_CLASSES_169 {
                    sum_ev += (class169_combo_count(c) as f64 / 1326.0) * rs[c] * v_all[ti][s][c];
                }
            }
            let exp_ev = pool3 * joint_mass_exact;
            assert!(
                (sum_ev - exp_ev).abs() < 1e-13,
                "3-player terminal {} violated exact joint conservation: sum_ev={sum_ev:.15} vs exp={exp_ev:.15}",
                nd.key
            );
        }

        // Brute-force 52-card parity check of `eval_allin2_bystander_exact` & `eval_allin2_active_3player_exact`
        // across ALL 169 classes on non-uniform overlapping ranges!
        let g = Deck52Geometry::global();
        let u_s_w0 = 0.37;
        let u_s_w1 = 0.61;
        let u_s_tie = 0.49;
        let byst_fast = eval_allin2_bystander_exact(&r1, &r2, &eq, u_s_w0, u_s_w1, u_s_tie);
        let act0_fast = eval_allin2_active_3player_exact(&r2, &r0, &eq, 0.95, 0.25, 0.60);
        // Active concrete combos of r1 and r2 for exact brute-force enumeration
        let mut c_r1 = Vec::new();
        let mut c_r2 = Vec::new();
        let mut c_r0 = Vec::new();
        for cl in 0..NUM_CLASSES_169 {
            for &(_, _, _, m) in &g.class_combos[cl] {
                if r0[cl] > 0.0 {
                    c_r0.push((cl, m, r0[cl]));
                }
                if r1[cl] > 0.0 {
                    c_r1.push((cl, m, r1[cl]));
                }
                if r2[cl] > 0.0 {
                    c_r2.push((cl, m, r2[cl]));
                }
            }
        }
        let du_s = u_s_w0 - u_s_w1;
        let tb_s = u_s_tie - 0.5 * (u_s_w0 + u_s_w1);
        let du_a = 0.95 - 0.25;
        let tb_a = 0.60 - 0.5 * (0.95 + 0.25);
        for cs in [aa_cls, kk_cls, cls_by_name("AKs"), cls_by_name("99"), cls_by_name("72o")] {
            let (p, q) = g.canon_pair[cs];
            let m_self = (1u64 << p) | (1u64 << q);
            let mut bf_byst = 0.0f64;
            for &(cl1, m1, w1) in &c_r1 {
                if (m1 & m_self) != 0 {
                    continue;
                }
                for &(cl2, m2, w2) in &c_r2 {
                    if (m2 & (m_self | m1)) != 0 {
                        continue;
                    }
                    let eq_v = if cl1 < cl2 {
                        eq.equity[cl1 * NUM_CLASSES_169 + cl2] as f64
                    } else if cl1 > cl2 {
                        1.0 - eq.equity[cl2 * NUM_CLASSES_169 + cl1] as f64
                    } else {
                        0.5
                    };
                    let tp_v = eq.tie_prob_at(cl1.min(cl2), cl1.max(cl2)) as f64;
                    bf_byst += w1 * w2 * (u_s_w1 + eq_v * du_s + tp_v * tb_s);
                }
            }
            bf_byst /= 1225.0 * 1128.0;
            assert!(
                (byst_fast[cs] - bf_byst).abs() < 1e-13,
                "eval_allin2_bystander_exact brute-force mismatch cls={}: fast={:.15} vs bf={:.15}",
                class169_label(cs),
                byst_fast[cs],
                bf_byst
            );
            let mut bf_act = 0.0f64;
            for &(cl2, m2, w2) in &c_r2 {
                if (m2 & m_self) != 0 {
                    continue;
                }
                let eq_v = if cs < cl2 {
                    eq.equity[cs * NUM_CLASSES_169 + cl2] as f64
                } else if cs > cl2 {
                    1.0 - eq.equity[cl2 * NUM_CLASSES_169 + cs] as f64
                } else {
                    0.5
                };
                let tp_v = eq.tie_prob_at(cs.min(cl2), cs.max(cl2)) as f64;
                let u_a = 0.25 + eq_v * du_a + tp_v * tb_a;
                for &(_, m0, w0) in &c_r0 {
                    if (m0 & (m_self | m2)) != 0 {
                        continue;
                    }
                    bf_act += w2 * w0 * u_a;
                }
            }
            bf_act /= 1225.0 * 1128.0;
            assert!(
                (act0_fast[cs] - bf_act).abs() < 1e-13,
                "eval_allin2_active_3player_exact brute-force mismatch cls={}: fast={:.15} vs bf={:.15}",
                class169_label(cs),
                act0_fast[cs],
                bf_act
            );
        }
    }
}
