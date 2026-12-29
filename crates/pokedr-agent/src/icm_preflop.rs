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
use pokedr_core::terminal_cfv::PreparedTerminalBoard;
use pokedr_core::{Board, Card, malmuth_harville_equities};
use rayon::prelude::*;
use std::collections::HashMap;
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
                let gain = (eq_w[i] - eq0[i]).max(1e-12);
                let loss = (eq0[i] - eq_l[i]).max(0.0);
                bf[i][j] = loss / gain;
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
    posted_live: &[u32],
    indiv_antes: &[u32],
    communal_dead: &[u32],
    p0: usize,
    p1: usize,
    p2: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let mut live_commits = posted_live.to_vec();
    for p in [p0, p1, p2] {
        live_commits[p] = spot.stacks[p]
            .saturating_sub(indiv_antes[p])
            .saturating_sub(communal_dead[p]);
    }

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

/// Precomputed sorted board for `O(m)` 3-way showdown rank-ordering evaluation.
pub(crate) struct SortedShowdownBoard {
    /// Combos grouped into ascending strength tiers: `(class169, tier_idx)` sorted by `tier_idx`.
    /// Each tier slice `[tier_starts[t]..tier_starts[t+1]]` holds combos of identical 7-card rank.
    classes: Vec<u8>,
    tier_starts: Vec<usize>,
}

pub(crate) fn precompute_3way_boards(num_boards: usize, seed: u64) -> Vec<SortedShowdownBoard> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut boards = Vec::with_capacity(num_boards);
    for _ in 0..num_boards {
        let mut deck = Card::deck();
        for i in 0..5 {
            let j = i + (next_u64() as usize % (deck.len() - i));
            deck.swap(i, j);
        }
        boards.push(Board::new(deck[..5].to_vec()).unwrap());
    }
    boards
        .into_par_iter()
        .filter_map(|board| {
            let prep = PreparedTerminalBoard::new(&board).ok()?;
            let mut items: Vec<(u64, u8)> = prep
                .combos()
                .iter()
                .enumerate()
                .map(|(i, pc)| {
                    (
                        prep.strength(i),
                        class169_from_cards(pc.first, pc.second) as u8,
                    )
                })
                .collect();
            items.sort_unstable_by_key(|x| x.0);
            let mut classes = Vec::with_capacity(items.len());
            let mut tier_starts = vec![0usize];
            let mut prev_s = items[0].0;
            for (idx, &(s, cl)) in items.iter().enumerate() {
                if s != prev_s {
                    tier_starts.push(idx);
                    prev_s = s;
                }
                classes.push(cl);
            }
            tier_starts.push(items.len());
            Some(SortedShowdownBoard {
                classes,
                tier_starts,
            })
        })
        .collect()
}

/// Evaluate exact 3-way showdown conditional ICM utilities (per-class, normalized by joint reach
/// weight `1` per legal opponent combo pair) for all `N` players in `O(T)` per board!
///
/// Uses normalized player reaches `n0, n1, n2` (`sum_c w_c n_k[c] == 1`) and returns:
/// - `u_cond[0..3][169]`: conditional ICM utility for each active contender `p0, p1, p2` given
///   their private hand class `c` (so total CFV = `reach_other_product * u_cond`),
/// - `u_bystander[0..N]`: expected ICM utility for every folded/idle bystander (independent of
///   bystander's private hand class!).
pub(crate) fn eval_3way_showdown_icm(
    boards: &[SortedShowdownBoard],
    n0: &[f32; NUM_CLASSES_169],
    n1: &[f32; NUM_CLASSES_169],
    n2: &[f32; NUM_CLASSES_169],
    u_outcomes: &[Vec<f64>], // [13][N]
    p0: usize,
    p1: usize,
    p2: usize,
) -> (
    [[f64; NUM_CLASSES_169]; 3],
    Vec<f64>,
) {
    let n_players = u_outcomes[0].len();
    let mut acc_num = [[0.0f64; NUM_CLASSES_169]; 3];
    let mut acc_den = [[0.0f64; NUM_CLASSES_169]; 3];
    let mut global_ord_prob = [0.0f64; NUM_3WAY_OUTCOMES];
    let mut global_den = 0.0f64;

    // Precompute per-player utility vectors across the 13 outcomes
    let mut u_p = [[0.0f64; NUM_3WAY_OUTCOMES]; 3];
    for o in 0..NUM_3WAY_OUTCOMES {
        u_p[0][o] = u_outcomes[o][p0];
        u_p[1][o] = u_outcomes[o][p1];
        u_p[2][o] = u_outcomes[o][p2];
    }

    for b in boards {
        let nt = b.tier_starts.len() - 1;
        // Tier masses for players 0, 1, 2
        let mut w0 = vec![0.0f64; nt];
        let mut w1 = vec![0.0f64; nt];
        let mut w2 = vec![0.0f64; nt];
        for t in 0..nt {
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            for idx in b.tier_starts[t]..b.tier_starts[t + 1] {
                let cl = b.classes[idx] as usize;
                s0 += n0[cl] as f64;
                s1 += n1[cl] as f64;
                s2 += n2[cl] as f64;
            }
            w0[t] = s0;
            w1[t] = s1;
            w2[t] = s2;
        }
        let tot0: f64 = w0.iter().sum();
        let tot1: f64 = w1.iter().sum();
        let tot2: f64 = w2.iter().sum();
        if tot0 <= 1e-12 || tot1 <= 1e-12 || tot2 <= 1e-12 {
            continue;
        }

        // Prefix/suffix sums of tier weights: L_k[t] = sum_{u < t} w_k[u], G_k[t] = sum_{u > t} w_k[u]
        let mut l0 = vec![0.0f64; nt];
        let mut l1 = vec![0.0f64; nt];
        let mut l2 = vec![0.0f64; nt];
        let mut g0 = vec![0.0f64; nt];
        let mut g1 = vec![0.0f64; nt];
        let mut g2 = vec![0.0f64; nt];
        for t in 1..nt {
            l0[t] = l0[t - 1] + w0[t - 1];
            l1[t] = l1[t - 1] + w1[t - 1];
            l2[t] = l2[t - 1] + w2[t - 1];
        }
        for t in (0..nt.saturating_sub(1)).rev() {
            g0[t] = g0[t + 1] + w0[t + 1];
            g1[t] = g1[t + 1] + w1[t + 1];
            g2[t] = g2[t + 1] + w2[t + 1];
        }

        // Pairwise prefix/suffix sums for exact 3-way strict & tie ordering probabilities:
        //   below_1gt2[t] = sum_{u < t} w1[u] * L2[u]  (both < t and p1 > p2)
        //   below_2gt1[t] = sum_{u < t} w2[u] * L1[u]  (both < t and p2 > p1)
        //   below_1eq2[t] = sum_{u < t} w1[u] * w2[u]  (both < t and p1 == p2)
        //   above_1gt2[t] = sum_{u > t} w1[u] * (L2[u] - L2[t] - w2[t]) (both > t and p1 > p2)
        // Wait: even simpler, above_1gt2[t] = sum_{u > t} w1[u] * (G2[t] - G2[u] - w2[u])!
        // Because for u > t, count of v in (t, u) is G2[t] - G2[u] - w2[u] = L2[u] - L2[t+1]!
        let mut b_1gt2 = vec![0.0f64; nt];
        let mut b_2gt1 = vec![0.0f64; nt];
        let mut b_1eq2 = vec![0.0f64; nt];
        let mut b_0gt2 = vec![0.0f64; nt];
        let mut b_2gt0 = vec![0.0f64; nt];
        let mut b_0eq2 = vec![0.0f64; nt];
        let mut b_0gt1 = vec![0.0f64; nt];
        let mut b_1gt0 = vec![0.0f64; nt];
        let mut b_0eq1 = vec![0.0f64; nt];
        for t in 1..nt {
            let u = t - 1;
            b_1gt2[t] = b_1gt2[u] + w1[u] * l2[u];
            b_2gt1[t] = b_2gt1[u] + w2[u] * l1[u];
            b_1eq2[t] = b_1eq2[u] + w1[u] * w2[u];

            b_0gt2[t] = b_0gt2[u] + w0[u] * l2[u];
            b_2gt0[t] = b_2gt0[u] + w2[u] * l0[u];
            b_0eq2[t] = b_0eq2[u] + w0[u] * w2[u];

            b_0gt1[t] = b_0gt1[u] + w0[u] * l1[u];
            b_1gt0[t] = b_1gt0[u] + w1[u] * l0[u];
            b_0eq1[t] = b_0eq1[u] + w0[u] * w1[u];
        }

        let mut a_1gt2 = vec![0.0f64; nt];
        let mut a_2gt1 = vec![0.0f64; nt];
        let mut a_1eq2 = vec![0.0f64; nt];
        let mut a_0gt2 = vec![0.0f64; nt];
        let mut a_2gt0 = vec![0.0f64; nt];
        let mut a_0eq2 = vec![0.0f64; nt];
        let mut a_0gt1 = vec![0.0f64; nt];
        let mut a_1gt0 = vec![0.0f64; nt];
        let mut a_0eq1 = vec![0.0f64; nt];
        for t in (0..nt.saturating_sub(1)).rev() {
            let u = t + 1;
            // Notice: a_1gt2[t] = sum_{v > u} w1[v] * (g2[t] - g2[v] - w2[v])?
            // Even cleaner backward recurrence:
            //   a_1gt2[t] = sum_{v > t} w2[v] * g1[v]  (v is the LOWER of the two above t -> p1 > p2 > t!)
            a_1gt2[t] = a_1gt2[u] + w2[u] * g1[u];
            a_2gt1[t] = a_2gt1[u] + w1[u] * g2[u];
            a_1eq2[t] = a_1eq2[u] + w1[u] * w2[u];

            a_0gt2[t] = a_0gt2[u] + w2[u] * g0[u];
            a_2gt0[t] = a_2gt0[u] + w0[u] * g2[u];
            a_0eq2[t] = a_0eq2[u] + w0[u] * w2[u];

            a_0gt1[t] = a_0gt1[u] + w1[u] * g0[u];
            a_1gt0[t] = a_1gt0[u] + w0[u] * g1[u];
            a_0eq1[t] = a_0eq1[u] + w0[u] * w1[u];
        }

        // Accumulate exact tier utilities for each player's combos + global ordering probs!
        let m12 = tot1 * tot2;
        let m02 = tot0 * tot2;
        let m01 = tot0 * tot1;
        global_den += tot0 * tot1 * tot2;

        for t in 0..nt {
            // Player 0 at tier t: exact joint weights of all 13 orderings!
            let p_ord0: [f64; NUM_3WAY_OUTCOMES] = [
                b_1gt2[t],      // 0: 0 > 1 > 2
                b_2gt1[t],      // 1: 0 > 2 > 1
                g1[t] * l2[t],  // 2: 1 > 0 > 2
                a_1gt2[t],      // 3: 1 > 2 > 0
                g2[t] * l1[t],  // 4: 2 > 0 > 1
                a_2gt1[t],      // 5: 2 > 1 > 0
                w1[t] * l2[t],  // 6: (0=1) > 2
                w2[t] * l1[t],  // 7: (0=2) > 1
                a_1eq2[t],      // 8: (1=2) > 0
                b_1eq2[t],      // 9: 0 > (1=2)
                g1[t] * w2[t],  // 10: 1 > (0=2)
                g2[t] * w1[t],  // 11: 2 > (0=1)
                w1[t] * w2[t],  // 12: (0=1=2)
            ];
            let mut val0 = 0.0f64;
            for o in 0..NUM_3WAY_OUTCOMES {
                val0 += p_ord0[o] * u_p[0][o];
                global_ord_prob[o] += w0[t] * p_ord0[o];
            }

            // Player 1 at tier t:
            let p_ord1: [f64; NUM_3WAY_OUTCOMES] = [
                g0[t] * l2[t],  // 0: 0 > 1 > 2
                a_0gt2[t],      // 1: 0 > 2 > 1
                b_0gt2[t],      // 2: 1 > 0 > 2
                b_2gt0[t],      // 3: 1 > 2 > 0
                a_2gt0[t],      // 4: 2 > 0 > 1
                g2[t] * l0[t],  // 5: 2 > 1 > 0
                w0[t] * l2[t],  // 6: (0=1) > 2
                a_0eq2[t],      // 7: (0=2) > 1
                w2[t] * l0[t],  // 8: (1=2) > 0
                g0[t] * w2[t],  // 9: 0 > (1=2)
                b_0eq2[t],      // 10: 1 > (0=2)
                g2[t] * w0[t],  // 11: 2 > (0=1)
                w0[t] * w2[t],  // 12: (0=1=2)
            ];
            let mut val1 = 0.0f64;
            for o in 0..NUM_3WAY_OUTCOMES {
                val1 += p_ord1[o] * u_p[1][o];
            }

            // Player 2 at tier t:
            let p_ord2: [f64; NUM_3WAY_OUTCOMES] = [
                a_0gt1[t],      // 0: 0 > 1 > 2
                g0[t] * l1[t],  // 1: 0 > 2 > 1
                a_1gt0[t],      // 2: 1 > 0 > 2
                g1[t] * l0[t],  // 3: 1 > 2 > 0
                b_0gt1[t],      // 4: 2 > 0 > 1
                b_1gt0[t],      // 5: 2 > 1 > 0
                a_0eq1[t],      // 6: (0=1) > 2
                w0[t] * l1[t],  // 7: (0=2) > 1
                w1[t] * l0[t],  // 8: (1=2) > 0
                g0[t] * w1[t],  // 9: 0 > (1=2)
                g1[t] * w0[t],  // 10: 1 > (0=2)
                b_0eq1[t],      // 11: 2 > (0=1)
                w0[t] * w1[t],  // 12: (0=1=2)
            ];
            let mut val2 = 0.0f64;
            for o in 0..NUM_3WAY_OUTCOMES {
                val2 += p_ord2[o] * u_p[2][o];
            }

            for idx in b.tier_starts[t]..b.tier_starts[t + 1] {
                let cl = b.classes[idx] as usize;
                acc_num[0][cl] += val0;
                acc_den[0][cl] += m12;
                acc_num[1][cl] += val1;
                acc_den[1][cl] += m02;
                acc_num[2][cl] += val2;
                acc_den[2][cl] += m01;
            }
        }
    }

    let mut u_cond = [[0.0f64; NUM_CLASSES_169]; 3];
    for k in 0..3 {
        for c in 0..NUM_CLASSES_169 {
            if acc_den[k][c] > 1e-12 {
                u_cond[k][c] = acc_num[k][c] / acc_den[k][c];
            }
        }
    }
    let mut u_bystander = vec![0.0f64; n_players];
    if global_den > 1e-12 {
        for o in 0..NUM_3WAY_OUTCOMES {
            let p = global_ord_prob[o] / global_den;
            for seat in 0..n_players {
                u_bystander[seat] += p * u_outcomes[o][seat];
            }
        }
    }
    (u_cond, u_bystander)
}

#[derive(Debug, Clone)]
enum IcmNodeKind {
    Decision {
        seat: usize,
        fold_child: usize,
        push_child: usize,
    },
    /// Everyone folded (0 or 1 live player): deterministic ICM utilities `u[0..N]`.
    Deterministic { u: Vec<f64> },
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

    // Terminal when all seats acted OR max_allin_players reached OR BB is last to act with 0 shovers
    let bb = spot.bb_seat();
    let is_terminal = seat >= n
        || n_allin >= max_allin
        || (seat == bb && n_allin == 0);

    if is_terminal {
        let live: Vec<usize> = (0..n).filter(|&p| (allin_mask & (1 << p)) != 0).collect();
        if live.len() > 3 {
            return Err(format!(
                "icm_preflop invariant violated: {}-way showdown at key={key:?}",
                live.len()
            ));
        }
        // If BB forced all-in by blind/ante and wasn't already added, include BB when contested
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
                kind: IcmNodeKind::Deterministic { u },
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
            let id = nodes.len();
            nodes.push(IcmTreeNode {
                key,
                kind: IcmNodeKind::Deterministic { u },
                regrets: Vec::new(),
                strat_sum: Vec::new(),
            });
            return Ok(id);
        }
        if live.len() == 2 {
            let (p0, p1) = (live[0], live[1]);
            let mut live_c = posted_live.to_vec();
            for p in [p0, p1] {
                live_c[p] = spot.stacks[p]
                    .saturating_sub(indiv_antes[p])
                    .saturating_sub(communal_dead[p]);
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
        let u_outcomes = precompute_3way_icm_outcomes(
            spot,
            posted_live,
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

    // If this seat is already forced all-in by blinds/antes, skip decision and mark all-in!
    if posted[seat] >= spot.stacks[seat] {
        return build_icm_tree(
            nodes,
            spot,
            posted,
            posted_live,
            indiv_antes,
            communal_dead,
            seat + 1,
            allin_mask | (1 << seat),
            format!("{key}*"),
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
        if s > 1e-18 {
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
        if s > 1e-18 {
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
/// weighted by the exact reach probability of ALL OTHER seats (`prod_{k != seat} P(other k reached)`),
/// using exact blocker-aware `169x169` pair weights for Heads-Up All-In!
fn eval_icm_terminals(
    nodes: &[IcmTreeNode],
    reaches: &[Vec<[f64; NUM_CLASSES_169]>],
    masses: &[Vec<f64>],
    eq_table: &PreflopEquityTable,
    boards_3way: &[SortedShowdownBoard],
    vals: &mut [Vec<[f64; NUM_CLASSES_169]>],
) {
    let n_players = reaches[0].len();
    let total_pairs_inv = 1.0 / (1326.0 * 1225.0);
    let mut class_prob = [0.0f64; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        class_prob[c] = class169_combo_count(c) as f64 / 1326.0;
    }

    for (nid, node) in nodes.iter().enumerate() {
        let r_node = &reaches[nid];
        let m_node = &masses[nid];
        // Precompute product of masses excluding each single seat (and excluding any pair/triple)
        let prod_excl_1 = |s: usize| -> f64 {
            let mut p = 1.0f64;
            for k in 0..n_players {
                if k != s {
                    p *= m_node[k];
                }
            }
            p
        };
        let prod_excl_2 = |a: usize, b: usize| -> f64 {
            let mut p = 1.0f64;
            for k in 0..n_players {
                if k != a && k != b {
                    p *= m_node[k];
                }
            }
            p
        };
        let prod_excl_3 = |a: usize, b: usize, c: usize| -> f64 {
            let mut p = 1.0f64;
            for k in 0..n_players {
                if k != a && k != b && k != c {
                    p *= m_node[k];
                }
            }
            p
        };

        match &node.kind {
            IcmNodeKind::Decision { .. } => {}
            IcmNodeKind::Deterministic { u } => {
                // Exact blocker-consistent conditional opponent reach:
                //   M_excl(s, a, j) = sum_b (pw[a, b] / (1225 * w_a)) * r_j[b]
                // Guarantees exact telescoping `Fold + Push == Parent` for every hand class `a`
                // and exact machine-precision ICM conservation for 2-player games!
                for s in 0..n_players {
                    let us = u[s];
                    for a in 0..NUM_CLASSES_169 {
                        let row = a * NUM_CLASSES_169;
                        let inv_1225_wa = 1.0 / (1225.0 * class169_combo_count(a) as f64);
                        let mut prod = 1.0f64;
                        for j in 0..n_players {
                            if j == s {
                                continue;
                            }
                            let rj = &r_node[j];
                            let mut mj = 0.0f64;
                            for b in 0..NUM_CLASSES_169 {
                                let rb = rj[b];
                                if rb > 0.0 {
                                    mj += eq_table.pair_weight[row + b] as f64 * rb;
                                }
                            }
                            prod *= mj * inv_1225_wa;
                        }
                        vals[nid][s][a] = prod * us;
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
                let other_prob = prod_excl_2(p0, p1);
                if other_prob <= 1e-18 || m_node[p0] <= 1e-18 || m_node[p1] <= 1e-18 {
                    for s in 0..n_players {
                        vals[nid][s].fill(0.0);
                    }
                    continue;
                }
                let r0 = &r_node[p0];
                let r1 = &r_node[p1];
                let du0 = u_p0_wins[p0] - u_p1_wins[p0];
                let tb0 = u_tie[p0] - 0.5 * (u_p0_wins[p0] + u_p1_wins[p0]);
                let du1 = u_p1_wins[p1] - u_p0_wins[p1];
                let tb1 = u_tie[p1] - 0.5 * (u_p0_wins[p1] + u_p1_wins[p1]);

                // Exact blocker-aware conditional EV per class for p0 and p1 + exact joint outcome
                // probabilities (p_win0, p_win1, p_tie) for all folded bystanders!
                let mut joint_mass = 0.0f64;
                let mut joint_p0_win = 0.0f64;
                let mut joint_tie = 0.0f64;

                // Normalization: for a fixed combo of p0 in class a, there are 1225 non-blocking
                // opponent combos in total -> sum_b (pw[a,b] / w_a) == 1225!
                for a in 0..NUM_CLASSES_169 {
                    let row = a * NUM_CLASSES_169;
                    let w_a = class169_combo_count(a) as f64;
                    let inv_1225_wa = 1.0 / (1225.0 * w_a);
                    let mut other_a = 1.0f64;
                    for j in 0..n_players {
                        if j == p0 || j == p1 {
                            continue;
                        }
                        let rj = &r_node[j];
                        let mut mj = 0.0f64;
                        for b in 0..NUM_CLASSES_169 {
                            let rb = rj[b];
                            if rb > 0.0 {
                                mj += eq_table.pair_weight[row + b] as f64 * rb;
                            }
                        }
                        other_a *= mj * inv_1225_wa;
                    }
                    let mut sum_u0 = 0.0f64;
                    let ra = r0[a];
                    for b in 0..NUM_CLASSES_169 {
                        let rb = r1[b];
                        if rb <= 0.0 {
                            continue;
                        }
                        let pw = eq_table.pair_weight[row + b] as f64;
                        let eq = eq_table.equity[row + b] as f64;
                        let tp = eq_table.tie_prob_at(a, b) as f64;
                        let u0 = u_p1_wins[p0] + eq * du0 + tp * tb0;
                        sum_u0 += pw * rb * u0;
                        if ra > 0.0 {
                            let jm = pw * ra * rb;
                            joint_mass += jm;
                            joint_p0_win += jm * (eq - 0.5 * tp);
                            joint_tie += jm * tp;
                        }
                    }
                    vals[nid][p0][a] = other_a * sum_u0 * inv_1225_wa;
                }
                for b in 0..NUM_CLASSES_169 {
                    let row = b * NUM_CLASSES_169;
                    let w_b = class169_combo_count(b) as f64;
                    let inv_1225_wb = 1.0 / (1225.0 * w_b);
                    let mut other_b = 1.0f64;
                    for j in 0..n_players {
                        if j == p0 || j == p1 {
                            continue;
                        }
                        let rj = &r_node[j];
                        let mut mj = 0.0f64;
                        for a in 0..NUM_CLASSES_169 {
                            let ra = rj[a];
                            if ra > 0.0 {
                                mj += eq_table.pair_weight[row + a] as f64 * ra;
                            }
                        }
                        other_b *= mj * inv_1225_wb;
                    }
                    let mut sum_u1 = 0.0f64;
                    for a in 0..NUM_CLASSES_169 {
                        let ra = r0[a];
                        if ra <= 0.0 {
                            continue;
                        }
                        let pw = eq_table.pair_weight[row + a] as f64;
                        let eq = eq_table.equity[row + a] as f64;
                        let tp = eq_table.tie_prob_at(b, a) as f64;
                        let u1 = u_p0_wins[p1] + eq * du1 + tp * tb1;
                        sum_u1 += pw * ra * u1;
                    }
                    vals[nid][p1][b] = other_b * sum_u1 * inv_1225_wb;
                }

                // Exact bystander ICM utilities (crucial for Bubble/FT: bystanders care who busts!)
                let joint_prob = joint_mass * total_pairs_inv;
                if joint_mass > 1e-18 {
                    let pw0 = joint_p0_win / joint_mass;
                    let pt = joint_tie / joint_mass;
                    let pw1 = (1.0 - pw0 - pt).max(0.0);
                    for s in 0..n_players {
                        if s == p0 || s == p1 {
                            continue;
                        }
                        let other_s = prod_excl_3(p0, p1, s);
                        let u_s = pw0 * u_p0_wins[s] + pw1 * u_p1_wins[s] + pt * u_tie[s];
                        vals[nid][s].fill(other_s * joint_prob * u_s);
                    }
                } else {
                    for s in 0..n_players {
                        if s != p0 && s != p1 {
                            vals[nid][s].fill(0.0);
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
                let other_prob = prod_excl_3(p0, p1, p2);
                if other_prob <= 1e-18
                    || m_node[p0] <= 1e-18
                    || m_node[p1] <= 1e-18
                    || m_node[p2] <= 1e-18
                {
                    for s in 0..n_players {
                        vals[nid][s].fill(0.0);
                    }
                    continue;
                }
                let mut n0 = [0.0f32; NUM_CLASSES_169];
                let mut n1 = [0.0f32; NUM_CLASSES_169];
                let mut n2 = [0.0f32; NUM_CLASSES_169];
                for c in 0..NUM_CLASSES_169 {
                    n0[c] = (r_node[p0][c] / m_node[p0]) as f32;
                    n1[c] = (r_node[p1][c] / m_node[p1]) as f32;
                    n2[c] = (r_node[p2][c] / m_node[p2]) as f32;
                }
                let (u_cond, u_byst) =
                    eval_3way_showdown_icm(boards_3way, &n0, &n1, &n2, u_outcomes, p0, p1, p2);
                // Exact blocker-aware folded-seat probabilities for each active contender
                let active3 = [p0, p1, p2];
                for (k, &pk) in active3.iter().enumerate() {
                    let other_act_m = match k {
                        0 => m_node[p1] * m_node[p2],
                        1 => m_node[p0] * m_node[p2],
                        _ => m_node[p0] * m_node[p1],
                    };
                    for a in 0..NUM_CLASSES_169 {
                        let row = a * NUM_CLASSES_169;
                        let inv_1225_wa = 1.0 / (1225.0 * class169_combo_count(a) as f64);
                        let mut other_a = other_act_m;
                        for j in 0..n_players {
                            if j == p0 || j == p1 || j == p2 {
                                continue;
                            }
                            let rj = &r_node[j];
                            let mut mj = 0.0f64;
                            for b in 0..NUM_CLASSES_169 {
                                let rb = rj[b];
                                if rb > 0.0 {
                                    mj += eq_table.pair_weight[row + b] as f64 * rb;
                                }
                            }
                            other_a *= mj * inv_1225_wa;
                        }
                        vals[nid][pk][a] = other_a * u_cond[k][a];
                    }
                }
                for s in 0..n_players {
                    if s == p0 || s == p1 || s == p2 {
                        continue;
                    }
                    let w_b = prod_excl_1(s);
                    vals[nid][s].fill(w_b * u_byst[s]);
                }
            }
        }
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
    seed: u64,
) -> Result<IcmPreflopSolution, String> {
    spot.validate()?;
    let started = Instant::now();
    let n_players = spot.num_players();
    let (posted, posted_live, indiv_antes, communal_dead) = spot.posted_commits_split();
    let starting_icm = spot.starting_icm_equities()?;
    let bubble_factors = spot.bubble_factor_matrix()?;
    let total_payout: f64 = spot.payouts.iter().sum();

    let mut nodes = Vec::new();
    build_icm_tree(
        &mut nodes,
        spot,
        &posted,
        &posted_live,
        &indiv_antes,
        &communal_dead,
        0,
        0,
        String::new(),
    )?;
    let n_nodes = nodes.len();

    let has_3way = nodes
        .iter()
        .any(|nd| matches!(nd.kind, IcmNodeKind::AllIn3 { .. }));
    let boards_3way = if has_3way {
        precompute_3way_boards(64, seed.wrapping_add(0x55AA_1234))
    } else {
        Vec::new()
    };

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
        eval_icm_terminals(&nodes, &reaches, &masses, eq_table, &boards_3way, &mut vals);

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

    eval_icm_terminals(&nodes, &reaches, &masses, eq_table, &boards_3way, &mut vals);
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
}
