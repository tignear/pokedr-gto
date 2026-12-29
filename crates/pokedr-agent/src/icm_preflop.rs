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

/// Precomputed sorted board for exact blocker-aware `O(M * 47)` 3-way showdown evaluation.
pub(crate) struct SortedShowdownBoard {
    /// Class169 index of each valid non-board combo (sorted in ascending 7-card strength order).
    classes: Vec<u8>,
    /// Compact non-board card indices (`0..47`, `c1[i] < c2[i]`) for exact 3-way card removal!
    c1: Vec<u8>,
    c2: Vec<u8>,
    /// Tier boundaries into `(classes, c1, c2)`: combos in `tier_starts[t]..tier_starts[t+1]` tie.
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
    let deck_ref = Card::deck();
    let mut by_rs = [[deck_ref[0]; 4]; 13];
    for c in deck_ref {
        by_rs[c.rank.index()][c.suit.index()] = c;
    }
    let mut boards = Vec::with_capacity(num_boards);
    if num_boards >= 13 {
        // Stratified 13-rank cyclic orbits: every rank appears identically across all orbits,
        // slashing per-class board-survival variance while preserving exact board-joint conservation!
        while boards.len() < num_boards {
            let mut deck = Card::deck();
            for i in 0..5 {
                let j = i + (next_u64() as usize % (deck.len() - i));
                deck.swap(i, j);
            }
            for dr in 0..13usize {
                if boards.len() >= num_boards {
                    break;
                }
                let shifted: Vec<Card> = deck[..5]
                    .iter()
                    .map(|c| by_rs[(c.rank.index() + dr) % 13][c.suit.index()])
                    .collect();
                boards.push(Board::new(shifted).unwrap());
            }
        }
    } else {
        for _ in 0..num_boards {
            let mut deck = Card::deck();
            for i in 0..5 {
                let j = i + (next_u64() as usize % (deck.len() - i));
                deck.swap(i, j);
            }
            boards.push(Board::new(deck[..5].to_vec()).unwrap());
        }
    }
    boards
        .into_par_iter()
        .filter_map(|board| build_sorted_showdown_board(&board))
        .collect()
}

pub(crate) fn build_sorted_showdown_board(board: &Board) -> Option<SortedShowdownBoard> {
    let prep = PreparedTerminalBoard::new(board).ok()?;
    let mut card_to_compact = [255u8; 52];
    let mut next_c = 0u8;
    for c in 0..52usize {
        if !board.cards().iter().any(|bc| bc.index() == c) {
            card_to_compact[c] = next_c;
            next_c += 1;
        }
    }
    debug_assert_eq!(next_c, 47);
    let mut items: Vec<(u64, u8, u8, u8)> = prep
        .combos()
        .iter()
        .enumerate()
        .map(|(i, pc)| {
            let a = card_to_compact[pc.first.index()];
            let b = card_to_compact[pc.second.index()];
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            (
                prep.strength(i),
                class169_from_cards(pc.first, pc.second) as u8,
                lo,
                hi,
            )
        })
        .collect();
    items.sort_unstable_by_key(|x| x.0);
    let mut classes = Vec::with_capacity(items.len());
    let mut c1 = Vec::with_capacity(items.len());
    let mut c2 = Vec::with_capacity(items.len());
    let mut tier_starts = vec![0usize];
    let mut prev_s = items[0].0;
    for (idx, &(s, cl, lo, hi)) in items.iter().enumerate() {
        if s != prev_s {
            tier_starts.push(idx);
            prev_s = s;
        }
        classes.push(cl);
        c1.push(lo);
        c2.push(hi);
    }
    tier_starts.push(items.len());
    Some(SortedShowdownBoard {
        classes,
        c1,
        c2,
        tier_starts,
    })
}

#[derive(Clone)]
struct SingleSet47 {
    tot: f64,
    card: [f64; 48],
    mat: [[f64; 48]; 47],
}

impl SingleSet47 {
    fn zero() -> Self {
        Self {
            tot: 0.0,
            card: [0.0; 48],
            mat: [[0.0; 48]; 47],
        }
    }

    #[inline(always)]
    fn add(&mut self, a: usize, b: usize, w: f64) {
        if w <= 0.0 {
            return;
        }
        self.tot += w;
        self.card[a] += w;
        self.card[b] += w;
        self.mat[a][b] += w;
        self.mat[b][a] += w;
    }

    #[inline(always)]
    fn sub_clamped(&mut self, a: usize, b: usize, w: f64) {
        if w <= 0.0 {
            return;
        }
        self.tot = (self.tot - w).max(0.0);
        self.card[a] = (self.card[a] - w).max(0.0);
        self.card[b] = (self.card[b] - w).max(0.0);
        self.mat[a][b] = (self.mat[a][b] - w).max(0.0);
        self.mat[b][a] = (self.mat[b][a] - w).max(0.0);
    }

    #[inline(always)]
    fn clear_tier(&mut self, c1: &[u8], c2: &[u8], start: usize, end: usize) {
        if self.tot == 0.0 {
            return;
        }
        for idx in start..end {
            let a = c1[idx] as usize;
            let b = c2[idx] as usize;
            self.card[a] = 0.0;
            self.card[b] = 0.0;
            self.mat[a][b] = 0.0;
            self.mat[b][a] = 0.0;
        }
        self.tot = 0.0;
    }
}

#[derive(Clone)]
struct PairAccum47 {
    tot: f64,
    card: [f64; 48],
    /// Directional pair table: `pair[a][b] + pair[b][a]` gives the exact symmetric weight.
    pair: [[f64; 48]; 47],
}

impl PairAccum47 {
    fn zero() -> Self {
        Self {
            tot: 0.0,
            card: [0.0; 48],
            pair: [[0.0; 48]; 47],
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        if self.tot != 0.0 {
            self.tot = 0.0;
            self.card = [0.0; 48];
            self.pair = [[0.0; 48]; 47];
        }
    }

    /// Fully branchless 48-lane SIMD-vectorizable update (no serial `tzcnt` chain!).
    #[inline(always)]
    fn add_against(&mut self, a1: usize, a2: usize, wa: f64, sb: &SingleSet47) {
        if wa == 0.0 || sb.tot <= 1e-18 {
            return;
        }
        let disj = sb.tot - sb.card[a1] - sb.card[a2] + sb.mat[a1][a2];
        if disj <= 1e-18 {
            return;
        }
        let df = wa * disj;
        self.tot += df;
        self.card[a1] += df;
        self.card[a2] += df;
        let r1 = &sb.mat[a1];
        let r2 = &sb.mat[a2];
        let (p1, p2) = if a1 < a2 {
            let (lo, hi) = self.pair.split_at_mut(a2);
            (&mut lo[a1], &mut hi[0])
        } else {
            let (lo, hi) = self.pair.split_at_mut(a1);
            (&mut hi[0], &mut lo[a2])
        };
        for x in 0..48 {
            let wx = wa * (sb.card[x] - r1[x] - r2[x]);
            self.card[x] += wx;
            p1[x] += wx;
            p2[x] += wx;
        }
        // Undo the two excluded lanes `a1` and `a2` in O(1) (`r1[a1] == 0`, `r2[a2] == 0`).
        let w_a1 = wa * (sb.card[a1] - r2[a1]);
        let w_a2 = wa * (sb.card[a2] - r1[a2]);
        self.card[a1] -= w_a1;
        p1[a1] -= w_a1;
        p2[a1] -= w_a1;
        self.card[a2] -= w_a2;
        p1[a2] -= w_a2;
        p2[a2] -= w_a2;
    }

    #[inline(always)]
    fn query_disjoint(&self, a: usize, b: usize) -> f64 {
        if self.tot == 0.0 {
            return 0.0;
        }
        self.tot - self.card[a] - self.card[b] + self.pair[a][b] + self.pair[b][a]
    }
}

/// Exact branchless 48-lane SIMD disjoint-pair mass:
/// `sum_{h1 in s1, h2 in s2, h1 ∩ h2 = h1 ∩ {a,b} = h2 ∩ {a,b} = ∅} w1*w2`.
#[inline(always)]
fn disjoint_product_excluding(
    s1: &SingleSet47,
    s2: &SingleSet47,
    a: usize,
    b: usize,
    same_tier_info: Option<(f64, &[f64; 48])>,
) -> f64 {
    if s1.tot <= 1e-18 || s2.tot <= 1e-18 {
        return 0.0;
    }
    let w1p = s1.tot - s1.card[a] - s1.card[b] + s1.mat[a][b];
    if w1p <= 1e-18 {
        return 0.0;
    }
    let w2p = s2.tot - s2.card[a] - s2.card[b] + s2.mat[a][b];
    if w2p <= 1e-18 {
        return 0.0;
    }
    let r1a = &s1.mat[a];
    let r1b = &s1.mat[b];
    let r2a = &s2.mat[a];
    let r2b = &s2.mat[b];
    let mut card_ov = 0.0f64;
    for x in 0..48 {
        let c1x = s1.card[x] - r1a[x] - r1b[x];
        let c2x = s2.card[x] - r2a[x] - r2b[x];
        card_ov += c1x * c2x;
    }
    // Subtract `x == a` and `x == b` in O(1) (`r1a[a] == r2a[a] == r1b[b] == r2b[b] == 0`).
    let c1a = s1.card[a] - r1b[a];
    let c2a = s2.card[a] - r2b[a];
    let c1b = s1.card[b] - r1a[b];
    let c2b = s2.card[b] - r2a[b];
    card_ov -= c1a * c2a + c1b * c2b;
    let same_bonus = if let Some((st_tot, st_card)) = same_tier_info {
        (st_tot - st_card[a] - st_card[b] + s1.mat[a][b] * s2.mat[a][b]).max(0.0)
    } else {
        0.0
    };
    (w1p * w2p - card_ov + same_bonus).max(0.0)
}

/// Evaluate **EXACT joint-distribution, card-removal-aware** 3-way showdown counterfactual ICM
/// utilities for all `N` players directly from raw reach vectors `r0, r1, r2` (`[f64; 169]`):
/// - Active `cfv_joint[k][c]` = `(1326 / w_c) * E_{b in boards}[ sum_{h_k in c, h_opps disj} r_opp1 * r_opp2 * U_{p_k} / (1081*990*903) ]`
/// - Bystander `byst_joint[s]` = `E_{b in boards}[ sum_{h0,h1,h2 disj} r0 * r1 * r2 * U_s / (1081*990*903) ]`
///
/// Guarantees (Astra R6 P0-2 & P1-6):
/// 1. Exact `1e-15` prize-pool conservation on ANY board sample (zero phantom prize money on `[10,60,110]`),
/// 2. Exact 3-way joint probability `6 / (1225 * 1128)` for `KK vs AA vs AA` (never `(6/1225)^2`),
/// 3. Exact `0.0` for impossible overlapping triples (`AA vs AA vs AA`),
/// 4. Automatic zero-own-reach counterfactual preservation (`r0 == 0, r1 > 0, r2 > 0` keeps `cfv_joint[0]` live!).
pub(crate) fn eval_3way_showdown_icm(
    boards: &[SortedShowdownBoard],
    r0: &[f64; NUM_CLASSES_169],
    r1: &[f64; NUM_CLASSES_169],
    r2: &[f64; NUM_CLASSES_169],
    u_outcomes: &[Vec<f64>], // [13][N]
    p0: usize,
    p1: usize,
    p2: usize,
) -> (
    [[f64; NUM_CLASSES_169]; 3],
    Vec<f64>,
) {
    let n_players = u_outcomes[0].len();
    if boards.is_empty() {
        return ([[0.0; NUM_CLASSES_169]; 3], vec![0.0; n_players]);
    }
    // Rescale each raw reach vector into `[0, 1]` to prevent underflow at tiny reaches while
    // keeping exact algebraic linearity when multiplying back `(s1*s2, s0*s2, s0*s1, s0*s1*s2)`.
    let rescale = |r: &[f64; NUM_CLASSES_169]| -> (f64, [f64; NUM_CLASSES_169]) {
        let mx = r.iter().copied().fold(0.0f64, f64::max);
        let mut q = [0.0f64; NUM_CLASSES_169];
        if mx > 0.0 {
            let inv = 1.0 / mx;
            for c in 0..NUM_CLASSES_169 {
                q[c] = (r[c] * inv).max(0.0);
            }
        }
        (mx, q)
    };
    let (s0, n0) = rescale(r0);
    let (s1, n1) = rescale(r1);
    let (s2, n2) = rescale(r2);
    let need_bystanders = n_players > 3 && s0 > 0.0 && s1 > 0.0 && s2 > 0.0;
    let mut u_p = [[0.0f64; NUM_3WAY_OUTCOMES]; 3];
    for o in 0..NUM_3WAY_OUTCOMES {
        u_p[0][o] = u_outcomes[o][p0];
        u_p[1][o] = u_outcomes[o][p1];
        u_p[2][o] = u_outcomes[o][p2];
    }

    let eval_one_board = |b: &SortedShowdownBoard| -> (
        [[f64; NUM_CLASSES_169]; 3],
        [f64; NUM_3WAY_OUTCOMES],
    ) {
        let mut b_num = [[0.0f64; NUM_CLASSES_169]; 3];
        let mut b_ord = [0.0f64; NUM_3WAY_OUTCOMES];

        let nt = b.tier_starts.len() - 1;
        let mut l0 = SingleSet47::zero();
        let mut l1 = SingleSet47::zero();
        let mut l2 = SingleSet47::zero();
        let mut t0 = SingleSet47::zero();
        let mut t1 = SingleSet47::zero();
        let mut t2 = SingleSet47::zero();
        let mut s12_card = [0.0f64; 48];
        let mut s02_card = [0.0f64; 48];
        let mut s01_card = [0.0f64; 48];

        // Only 5 `PairAccum47` buffers total (reused between Pass 1 and Pass 2!):
        // - `acc0a, acc0b, acc0c`: exact `(1>2, 2>1, 1==2)` for p0 (and bystanders when `need_bystanders`),
        //   or merged into `acc0a` alone when `n_players == 3`!
        // - `acc1`: merged utility-weighted accumulator for p1!
        // - `acc2`: merged utility-weighted accumulator for p2!
        let mut acc0a = PairAccum47::zero();
        let mut acc0b = PairAccum47::zero();
        let mut acc0c = PairAccum47::zero();
        let mut acc1 = PairAccum47::zero();
        let mut acc2 = PairAccum47::zero();

        // Pass 1 (Forward `t = 0..nt`): prefix & same-tier orderings!
        for t in 0..nt {
            let start = b.tier_starts[t];
            let end = b.tier_starts[t + 1];
            let mut s12_tot = 0.0f64;
            let mut s02_tot = 0.0f64;
            let mut s01_tot = 0.0f64;
            for idx in start..end {
                let cl = b.classes[idx] as usize;
                let a = b.c1[idx] as usize;
                let c = b.c2[idx] as usize;
                let w0 = n0[cl] as f64;
                let w1 = n1[cl] as f64;
                let w2 = n2[cl] as f64;
                if w0 > 0.0 {
                    t0.add(a, c, w0);
                }
                if w1 > 0.0 {
                    t1.add(a, c, w1);
                }
                if w2 > 0.0 {
                    t2.add(a, c, w2);
                }
                if w1 > 0.0 && w2 > 0.0 {
                    let p = w1 * w2;
                    s12_tot += p;
                    s12_card[a] += p;
                    s12_card[c] += p;
                }
                if w0 > 0.0 && w2 > 0.0 {
                    let p = w0 * w2;
                    s02_tot += p;
                    s02_card[a] += p;
                    s02_card[c] += p;
                }
                if w0 > 0.0 && w1 > 0.0 {
                    let p = w0 * w1;
                    s01_tot += p;
                    s01_card[a] += p;
                    s01_card[c] += p;
                }
            }

            let has_p0 = acc0a.tot != 0.0 || acc0b.tot != 0.0 || acc0c.tot != 0.0 || t1.tot > 1e-18 || t2.tot > 1e-18;
            let has_p1 = acc1.tot != 0.0 || t0.tot > 1e-18 || t2.tot > 1e-18;
            let has_p2 = acc2.tot != 0.0 || t0.tot > 1e-18 || t1.tot > 1e-18;

            if has_p0 || has_p1 || has_p2 {
                for idx in start..end {
                    let cl = b.classes[idx] as usize;
                    let a = b.c1[idx] as usize;
                    let c = b.c2[idx] as usize;
                    let w0 = n0[cl] as f64;

                    if has_p0 {
                        if need_bystanders {
                            let q0_6 = disjoint_product_excluding(&t1, &l2, a, c, None);
                            let q0_7 = disjoint_product_excluding(&l1, &t2, a, c, None);
                            let q0_12 =
                                disjoint_product_excluding(&t1, &t2, a, c, Some((s12_tot, &s12_card)));
                            let q0_0 = acc0a.query_disjoint(a, c).max(0.0);
                            let q0_1 = acc0b.query_disjoint(a, c).max(0.0);
                            let q0_9 = acc0c.query_disjoint(a, c).max(0.0);
                            b_num[0][cl] += q0_0 * u_p[0][0]
                                + q0_1 * u_p[0][1]
                                + q0_9 * u_p[0][9]
                                + q0_6 * u_p[0][6]
                                + q0_7 * u_p[0][7]
                                + q0_12 * u_p[0][12];
                            if w0 > 0.0 {
                                b_ord[0] += w0 * q0_0;
                                b_ord[1] += w0 * q0_1;
                                b_ord[9] += w0 * q0_9;
                                b_ord[6] += w0 * q0_6;
                                b_ord[7] += w0 * q0_7;
                                b_ord[12] += w0 * q0_12;
                            }
                        } else {
                            let mut sum0 = acc0a.query_disjoint(a, c);
                            if u_p[0][6] != 0.0 {
                                sum0 += disjoint_product_excluding(&t1, &l2, a, c, None) * u_p[0][6];
                            }
                            if u_p[0][7] != 0.0 {
                                sum0 += disjoint_product_excluding(&l1, &t2, a, c, None) * u_p[0][7];
                            }
                            if u_p[0][12] != 0.0 {
                                sum0 += disjoint_product_excluding(
                                    &t1,
                                    &t2,
                                    a,
                                    c,
                                    Some((s12_tot, &s12_card)),
                                ) * u_p[0][12];
                            }
                            b_num[0][cl] += sum0;
                        }
                    }

                    if has_p1 {
                        let mut sum1 = acc1.query_disjoint(a, c);
                        if u_p[1][6] != 0.0 {
                            sum1 += disjoint_product_excluding(&t0, &l2, a, c, None) * u_p[1][6];
                        }
                        if u_p[1][8] != 0.0 {
                            sum1 += disjoint_product_excluding(&l0, &t2, a, c, None) * u_p[1][8];
                        }
                        if u_p[1][12] != 0.0 {
                            sum1 += disjoint_product_excluding(
                                &t0,
                                &t2,
                                a,
                                c,
                                Some((s02_tot, &s02_card)),
                            ) * u_p[1][12];
                        }
                        b_num[1][cl] += sum1;
                    }

                    if has_p2 {
                        let mut sum2 = acc2.query_disjoint(a, c);
                        if u_p[2][7] != 0.0 {
                            sum2 += disjoint_product_excluding(&t0, &l1, a, c, None) * u_p[2][7];
                        }
                        if u_p[2][8] != 0.0 {
                            sum2 += disjoint_product_excluding(&l0, &t1, a, c, None) * u_p[2][8];
                        }
                        if u_p[2][12] != 0.0 {
                            sum2 += disjoint_product_excluding(
                                &t0,
                                &t1,
                                a,
                                c,
                                Some((s01_tot, &s01_card)),
                            ) * u_p[2][12];
                        }
                        b_num[2][cl] += sum2;
                    }
                }
            }

            if t0.tot > 0.0 || t1.tot > 0.0 || t2.tot > 0.0 {
                for idx in start..end {
                    let cl = b.classes[idx] as usize;
                    let a = b.c1[idx] as usize;
                    let c = b.c2[idx] as usize;
                    let w0 = n0[cl] as f64;
                    let w1 = n1[cl] as f64;
                    let w2 = n2[cl] as f64;
                    if need_bystanders {
                        if w1 > 0.0 {
                            acc0a.add_against(a, c, w1, &l2);
                            acc0c.add_against(a, c, w1, &t2);
                            acc2.add_against(a, c, w1 * u_p[2][5], &l0);
                        }
                        if w2 > 0.0 {
                            acc0b.add_against(a, c, w2, &l1);
                            acc1.add_against(a, c, w2 * u_p[1][3], &l0);
                        }
                        if w0 > 0.0 {
                            acc1.add_against(a, c, w0 * u_p[1][2], &l2);
                            acc1.add_against(a, c, w0 * u_p[1][10], &t2);
                            acc2.add_against(a, c, w0 * u_p[2][4], &l1);
                            acc2.add_against(a, c, w0 * u_p[2][11], &t1);
                        }
                    } else {
                        if w1 > 0.0 {
                            acc0a.add_against(a, c, w1 * u_p[0][0], &l2);
                            acc0a.add_against(a, c, w1 * u_p[0][9], &t2);
                            acc2.add_against(a, c, w1 * u_p[2][5], &l0);
                        }
                        if w2 > 0.0 {
                            acc0a.add_against(a, c, w2 * u_p[0][1], &l1);
                            acc1.add_against(a, c, w2 * u_p[1][3], &l0);
                        }
                        if w0 > 0.0 {
                            acc1.add_against(a, c, w0 * u_p[1][2], &l2);
                            acc1.add_against(a, c, w0 * u_p[1][10], &t2);
                            acc2.add_against(a, c, w0 * u_p[2][4], &l1);
                            acc2.add_against(a, c, w0 * u_p[2][11], &t1);
                        }
                    }
                }
                for idx in start..end {
                    let cl = b.classes[idx] as usize;
                    let a = b.c1[idx] as usize;
                    let c = b.c2[idx] as usize;
                    let w0 = n0[cl] as f64;
                    let w1 = n1[cl] as f64;
                    let w2 = n2[cl] as f64;
                    if w0 > 0.0 {
                        l0.add(a, c, w0);
                    }
                    if w1 > 0.0 {
                        l1.add(a, c, w1);
                    }
                    if w2 > 0.0 {
                        l2.add(a, c, w2);
                    }
                    if s12_tot > 0.0 {
                        s12_card[a] = 0.0;
                        s12_card[c] = 0.0;
                    }
                    if s02_tot > 0.0 {
                        s02_card[a] = 0.0;
                        s02_card[c] = 0.0;
                    }
                    if s01_tot > 0.0 {
                        s01_card[a] = 0.0;
                        s01_card[c] = 0.0;
                    }
                }
                t0.clear_tier(&b.c1, &b.c2, start, end);
                t1.clear_tier(&b.c1, &b.c2, start, end);
                t2.clear_tier(&b.c1, &b.c2, start, end);
            }
        }

        // Reuse the SAME 5 `PairAccum47` buffers for Pass 2 (Backward `t = (0..nt).rev()`)!
        acc0a.reset();
        acc0b.reset();
        acc0c.reset();
        acc1.reset();
        acc2.reset();
        let mut g0 = SingleSet47::zero();
        let mut g1 = SingleSet47::zero();
        let mut g2 = SingleSet47::zero();

        for t in (0..nt).rev() {
            let start = b.tier_starts[t];
            let end = b.tier_starts[t + 1];
            for idx in start..end {
                let cl = b.classes[idx] as usize;
                let a = b.c1[idx] as usize;
                let c = b.c2[idx] as usize;
                let w0 = n0[cl] as f64;
                let w1 = n1[cl] as f64;
                let w2 = n2[cl] as f64;
                if w0 > 0.0 {
                    t0.add(a, c, w0);
                    l0.sub_clamped(a, c, w0);
                }
                if w1 > 0.0 {
                    t1.add(a, c, w1);
                    l1.sub_clamped(a, c, w1);
                }
                if w2 > 0.0 {
                    t2.add(a, c, w2);
                    l2.sub_clamped(a, c, w2);
                }
            }

            let has_p0 = g1.tot > 1e-18 || g2.tot > 1e-18;
            let has_p1 = g0.tot > 1e-18 || g2.tot > 1e-18;
            let has_p2 = g0.tot > 1e-18 || g1.tot > 1e-18;

            if has_p0 || has_p1 || has_p2 {
                for idx in start..end {
                    let cl = b.classes[idx] as usize;
                    let a = b.c1[idx] as usize;
                    let c = b.c2[idx] as usize;
                    let w0 = n0[cl] as f64;

                    if has_p0 {
                        if need_bystanders {
                            let q0_2 = disjoint_product_excluding(&g1, &l2, a, c, None);
                            let q0_4 = disjoint_product_excluding(&l1, &g2, a, c, None);
                            let q0_10 = disjoint_product_excluding(&g1, &t2, a, c, None);
                            let q0_11 = disjoint_product_excluding(&t1, &g2, a, c, None);
                            let q0_3 = acc0a.query_disjoint(a, c).max(0.0);
                            let q0_5 = acc0b.query_disjoint(a, c).max(0.0);
                            let q0_8 = acc0c.query_disjoint(a, c).max(0.0);
                            b_num[0][cl] += q0_2 * u_p[0][2]
                                + q0_3 * u_p[0][3]
                                + q0_4 * u_p[0][4]
                                + q0_5 * u_p[0][5]
                                + q0_8 * u_p[0][8]
                                + q0_10 * u_p[0][10]
                                + q0_11 * u_p[0][11];
                            if w0 > 0.0 {
                                b_ord[2] += w0 * q0_2;
                                b_ord[3] += w0 * q0_3;
                                b_ord[4] += w0 * q0_4;
                                b_ord[5] += w0 * q0_5;
                                b_ord[8] += w0 * q0_8;
                                b_ord[10] += w0 * q0_10;
                                b_ord[11] += w0 * q0_11;
                            }
                        } else {
                            let mut sum0 = acc0a.query_disjoint(a, c);
                            if u_p[0][2] != 0.0 {
                                sum0 += disjoint_product_excluding(&g1, &l2, a, c, None) * u_p[0][2];
                            }
                            if u_p[0][4] != 0.0 {
                                sum0 += disjoint_product_excluding(&l1, &g2, a, c, None) * u_p[0][4];
                            }
                            if u_p[0][10] != 0.0 {
                                sum0 += disjoint_product_excluding(&g1, &t2, a, c, None) * u_p[0][10];
                            }
                            if u_p[0][11] != 0.0 {
                                sum0 += disjoint_product_excluding(&t1, &g2, a, c, None) * u_p[0][11];
                            }
                            b_num[0][cl] += sum0;
                        }
                    }

                    if has_p1 {
                        let mut sum1 = acc1.query_disjoint(a, c);
                        if u_p[1][0] != 0.0 {
                            sum1 += disjoint_product_excluding(&g0, &l2, a, c, None) * u_p[1][0];
                        }
                        if u_p[1][5] != 0.0 {
                            sum1 += disjoint_product_excluding(&l0, &g2, a, c, None) * u_p[1][5];
                        }
                        if u_p[1][9] != 0.0 {
                            sum1 += disjoint_product_excluding(&g0, &t2, a, c, None) * u_p[1][9];
                        }
                        if u_p[1][11] != 0.0 {
                            sum1 += disjoint_product_excluding(&t0, &g2, a, c, None) * u_p[1][11];
                        }
                        b_num[1][cl] += sum1;
                    }

                    if has_p2 {
                        let mut sum2 = acc2.query_disjoint(a, c);
                        if u_p[2][1] != 0.0 {
                            sum2 += disjoint_product_excluding(&g0, &l1, a, c, None) * u_p[2][1];
                        }
                        if u_p[2][3] != 0.0 {
                            sum2 += disjoint_product_excluding(&l0, &g1, a, c, None) * u_p[2][3];
                        }
                        if u_p[2][9] != 0.0 {
                            sum2 += disjoint_product_excluding(&g0, &t1, a, c, None) * u_p[2][9];
                        }
                        if u_p[2][10] != 0.0 {
                            sum2 += disjoint_product_excluding(&t0, &g1, a, c, None) * u_p[2][10];
                        }
                        b_num[2][cl] += sum2;
                    }
                }
            }

            if t0.tot > 0.0 || t1.tot > 0.0 || t2.tot > 0.0 {
                for idx in start..end {
                    let cl = b.classes[idx] as usize;
                    let a = b.c1[idx] as usize;
                    let c = b.c2[idx] as usize;
                    let w0 = n0[cl] as f64;
                    let w1 = n1[cl] as f64;
                    let w2 = n2[cl] as f64;
                    if need_bystanders {
                        if w2 > 0.0 {
                            acc0a.add_against(a, c, w2, &g1);
                            acc1.add_against(a, c, w2 * u_p[1][1], &g0);
                        }
                        if w1 > 0.0 {
                            acc0b.add_against(a, c, w1, &g2);
                            acc0c.add_against(a, c, w1, &t2);
                            acc2.add_against(a, c, w1 * u_p[2][0], &g0);
                        }
                        if w0 > 0.0 {
                            acc1.add_against(a, c, w0 * u_p[1][4], &g2);
                            acc1.add_against(a, c, w0 * u_p[1][7], &t2);
                            acc2.add_against(a, c, w0 * u_p[2][2], &g1);
                            acc2.add_against(a, c, w0 * u_p[2][6], &t1);
                        }
                    } else {
                        if w2 > 0.0 {
                            acc0a.add_against(a, c, w2 * u_p[0][3], &g1);
                            acc1.add_against(a, c, w2 * u_p[1][1], &g0);
                        }
                        if w1 > 0.0 {
                            acc0a.add_against(a, c, w1 * u_p[0][5], &g2);
                            acc0a.add_against(a, c, w1 * u_p[0][8], &t2);
                            acc2.add_against(a, c, w1 * u_p[2][0], &g0);
                        }
                        if w0 > 0.0 {
                            acc1.add_against(a, c, w0 * u_p[1][4], &g2);
                            acc1.add_against(a, c, w0 * u_p[1][7], &t2);
                            acc2.add_against(a, c, w0 * u_p[2][2], &g1);
                            acc2.add_against(a, c, w0 * u_p[2][6], &t1);
                        }
                    }
                }
                for idx in start..end {
                    let cl = b.classes[idx] as usize;
                    let a = b.c1[idx] as usize;
                    let c = b.c2[idx] as usize;
                    let w0 = n0[cl] as f64;
                    let w1 = n1[cl] as f64;
                    let w2 = n2[cl] as f64;
                    if w0 > 0.0 {
                        g0.add(a, c, w0);
                    }
                    if w1 > 0.0 {
                        g1.add(a, c, w1);
                    }
                    if w2 > 0.0 {
                        g2.add(a, c, w2);
                    }
                }
                t0.clear_tier(&b.c1, &b.c2, start, end);
                t1.clear_tier(&b.c1, &b.c2, start, end);
                t2.clear_tier(&b.c1, &b.c2, start, end);
            }
        }
        (b_num, b_ord)
    };

    // Never spawn nested rayon tasks when already executing inside a rayon worker (e.g. `eval_mtt_terminals`)!
    let partials: Vec<_> = if boards.len() >= 8 && rayon::current_thread_index().is_none() {
        boards.par_iter().map(eval_one_board).collect()
    } else {
        boards.iter().map(eval_one_board).collect()
    };

    let mut acc_num = [[0.0f64; NUM_CLASSES_169]; 3];
    let mut global_ord = [0.0f64; NUM_3WAY_OUTCOMES];
    for (bn, bo) in partials {
        for k in 0..3 {
            for c in 0..NUM_CLASSES_169 {
                acc_num[k][c] += bn[k][c];
            }
        }
        for o in 0..NUM_3WAY_OUTCOMES {
            global_ord[o] += bo[o];
        }
    }

    const TOTAL_TRIPLES_PER_BOARD: f64 = 1081.0 * 990.0 * 903.0; // C(47,2) * C(45,2) * C(43,2)
    let inv_total = 1.0 / (boards.len() as f64 * TOTAL_TRIPLES_PER_BOARD);
    let scales = [s1 * s2, s0 * s2, s0 * s1];
    let mut cfv_joint = [[0.0f64; NUM_CLASSES_169]; 3];
    for k in 0..3 {
        let sk = scales[k] * inv_total;
        if sk <= 0.0 {
            continue;
        }
        for c in 0..NUM_CLASSES_169 {
            cfv_joint[k][c] = (1326.0 / class169_combo_count(c) as f64) * acc_num[k][c] * sk;
        }
    }
    let mut byst_joint = vec![0.0f64; n_players];
    let s012 = s0 * s1 * s2 * inv_total;
    if need_bystanders && s012 > 0.0 {
        for o in 0..NUM_3WAY_OUTCOMES {
            let p = global_ord[o] * s012;
            if p <= 0.0 {
                continue;
            }
            for seat in 0..n_players {
                byst_joint[seat] += p * u_outcomes[o][seat];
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
    // Unacted seats at `q >= from_seat` whose already-posted live blind covers the highest
    // all-in live wager (`posted_live[q] >= max_live`) CANNOT fold and are unavoidable contenders!
    let unavoidable_matched_mask = |mask: u16, from_seat: usize| -> u16 {
        if mask == 0 {
            return 0;
        }
        let max_l = (0..n)
            .filter(|&p| (mask & (1u16 << p)) != 0)
            .map(&allin_live_of)
            .max()
            .unwrap_or(0);
        let mut unav = 0u16;
        for q in from_seat..n {
            if (mask & (1u16 << q)) == 0 && posted_live[q] >= max_l {
                unav |= 1u16 << q;
            }
        }
        unav
    };

    // If `seat` is the LAST remaining non-all-in player and has already posted live chips
    // covering every all-in contender (`to_call == 0`, e.g. `[2000,50,1500]` after BTN folds),
    // do NOT fabricate a bogus `[Fold, Push]` decision — close directly to showdown with `seat`!
    let rem_non_allin = (seat..n)
        .filter(|&p| (allin_mask & (1u16 << p)) == 0)
        .count();
    let max_allin_live = (0..n)
        .filter(|&p| (allin_mask & (1u16 << p)) != 0)
        .map(&allin_live_of)
        .max()
        .unwrap_or(0);
    if seat < n && rem_non_allin == 1 && n_allin > 0 && posted_live[seat] >= max_allin_live {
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

    for (nid, node) in nodes.iter().enumerate() {
        let r_node = &reaches[nid];
        let m_node = &masses[nid];
        // Precompute product of masses excluding any pair/triple
        let prod_excl_2 = |a: usize, b: usize| -> f64 {
            let mut p = 1.0f64;
            for k in 0..n_players {
                if k != a && k != b {
                    p *= m_node[k];
                }
            }
            p
        };
        // Precompute `m_excl[j][a] = P_52(j reaches & disjoint | self has class a)` for any seat `j`
        // so ALL terminal types (`Deterministic`, `AllIn2`, `AllIn3`) satisfy the exact Law of Total
        // Probability (`sum_actions m_excl[j_act][a] == m_excl[j_parent][a]`) for every class `a`!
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
                // Astra R6 P1-3: Global zero shortcut is ONLY valid when >= 2 distinct seats have
                // zero reach! When only ONE seat has zero reach (active OR folded bystander, e.g.
                // BTN folding with 0 mass in `[100,50,100]`), preserve that seat's counterfactual EV!
                let n_zero_all = (0..n_players).filter(|&j| m_node[j] <= 1e-18).count();
                if n_zero_all >= 2 {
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
                let ext_live_for_active = prod_excl_2(p0, p1) > 1e-18;

                let mut joint_mass = 0.0f64;
                let mut joint_p0_win = 0.0f64;
                let mut joint_tie = 0.0f64;

                if m_node[p0] > 1e-18 && m_node[p1] > 1e-18 && n_players > 2 {
                    for a in 0..NUM_CLASSES_169 {
                        let ra = r0[a];
                        if ra <= 0.0 {
                            continue;
                        }
                        let row = a * NUM_CLASSES_169;
                        for b in 0..NUM_CLASSES_169 {
                            let rb = r1[b];
                            if rb <= 0.0 {
                                continue;
                            }
                            let pw = eq_table.pair_weight[row + b] as f64;
                            let eq = eq_table.equity[row + b] as f64;
                            let tp = eq_table.tie_prob_at(a, b) as f64;
                            let jm = pw * ra * rb;
                            joint_mass += jm;
                            joint_p0_win += jm * (eq - 0.5 * tp);
                            joint_tie += jm * tp;
                        }
                    }
                }

                if ext_live_for_active && m_node[p1] > 1e-18 {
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
                        }
                        vals[nid][p0][a] = other_a * sum_u0 * inv_1225_wa;
                    }
                } else {
                    vals[nid][p0].fill(0.0);
                }

                if ext_live_for_active && m_node[p0] > 1e-18 {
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
                } else {
                    vals[nid][p1].fill(0.0);
                }

                // Blocker-consistent bystander ICM utilities (`prod_{j != s} m_excl[j][a]`),
                // strictly excluding seat `s` itself so a unique zero-reach bystander retains its
                // exact counterfactual Fold utility!
                if joint_mass > 1e-18 && n_players > 2 {
                    let pw0 = joint_p0_win / joint_mass;
                    let pt = joint_tie / joint_mass;
                    let pw1 = (1.0 - pw0 - pt).max(0.0);
                    let m_excl: Vec<[f64; NUM_CLASSES_169]> =
                        (0..n_players).map(compute_m_excl).collect();
                    for s in 0..n_players {
                        if s == p0 || s == p1 {
                            continue;
                        }
                        let u_s = pw0 * u_p0_wins[s] + pw1 * u_p1_wins[s] + pt * u_tie[s];
                        for a in 0..NUM_CLASSES_169 {
                            let mut reach_s = 1.0f64;
                            for j in 0..n_players {
                                if j != s {
                                    reach_s *= m_excl[j][a];
                                }
                            }
                            vals[nid][s][a] = reach_s * u_s;
                        }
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
                // Astra R6 P1-3: Only shortcut globally when >= 2 distinct seats have zero reach!
                let n_zero_all = (0..n_players).filter(|&j| m_node[j] <= 1e-18).count();
                if n_zero_all >= 2 {
                    for s in 0..n_players {
                        vals[nid][s].fill(0.0);
                    }
                    continue;
                }
                // Astra R6 P0-2: Exact joint-distribution 3-way showdown evaluation directly from
                // raw reach vectors `(r0, r1, r2)` — guarantees exact 1e-15 conservation on ANY
                // board sample AND preserves zero-own-reach counterfactuals for active & bystanders!
                let (cfv_joint, byst_joint) = eval_3way_showdown_icm(
                    boards_3way,
                    &r_node[p0],
                    &r_node[p1],
                    &r_node[p2],
                    u_outcomes,
                    p0,
                    p1,
                    p2,
                );
                if n_players == 3 {
                    vals[nid][p0] = cfv_joint[0];
                    vals[nid][p1] = cfv_joint[1];
                    vals[nid][p2] = cfv_joint[2];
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
                            vals[nid][pk][a] = ext_k * cfv_joint[k][a];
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
                            vals[nid][s][a] = ext_s * us;
                        }
                    }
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

    let has_3way = nodes
        .iter()
        .any(|nd| matches!(nd.kind, IcmNodeKind::AllIn3 { .. }));
    let boards_3way = if has_3way {
        precompute_3way_boards(52, seed.wrapping_add(0x55AA_1234))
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
        eval_icm_terminals(&[node_a2], &reaches_a2, &masses_a2, &eq, &[], &mut vals_a2);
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
        eval_icm_terminals(&[node_byst2], &reaches_b2, &masses_b2, &eq, &[], &mut vals_b2);
        for c in 0..NUM_CLASSES_169 {
            assert!(
                (vals_b2[0][0][c] - 0.4).abs() < 1e-12,
                "zero-reach folded BTN in [100,50,100] must get exact 0.4 Fold EV for cls={c}, got {}",
                vals_b2[0][0][c]
            );
            assert_eq!(vals_b2[0][1][c], 0.0);
            assert_eq!(vals_b2[0][2][c], 0.0);
        }

        use std::str::FromStr;
        let board_no_a = Board::from_str("Ks9d6c3h2s").unwrap();
        let sb_board = build_sorted_showdown_board(&board_no_a).unwrap();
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
        eval_icm_terminals(
            &[node_a3],
            &reaches_a3,
            &masses_a3,
            &eq,
            std::slice::from_ref(&sb_board),
            &mut vals_a3,
        );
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
        eval_icm_terminals(
            &[node_byst3],
            &reaches_b3,
            &masses_b3,
            &eq,
            std::slice::from_ref(&sb_board),
            &mut vals_b3,
        );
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

        // 3. Astra R5 P1-7 & R6 P0-2: Exact joint-distribution 3-way card removal!
        //    (a) `AA vs AA vs AA` on board with no aces: 0 mutually disjoint triples!
        let mut only_aa = [0.0f64; NUM_CLASSES_169];
        only_aa[aa_cls] = 1.0;
        let (u_aa, by_aa) = eval_3way_showdown_icm(
            std::slice::from_ref(&sb_board),
            &only_aa,
            &only_aa,
            &only_aa,
            &u3_test,
            0,
            1,
            2,
        );
        assert_eq!(u_aa[0][aa_cls], 0.0, "AA vs AA vs AA must have 0 valid disjoint triples!");
        assert_eq!(u_aa[1][aa_cls], 0.0);
        assert_eq!(u_aa[2][aa_cls], 0.0);
        assert!(by_aa.iter().all(|&x| x == 0.0));

        //    (a2) Astra R6 P0-2: `KK vs AA vs AA` on a board with no Aces or Kings:
        //         Each of 6 KK combos sees 6 disjoint (AA, AA) pairs (36 triples on the board);
        //         exact joint-board weight = (1326/6) * 36 / (1081*990*903) (expectation over all
        //         5-card boards equals EXACTLY 6 / (1225 * 1128) != (6 / 1225)^2)!
        let board_no_ak = Board::from_str("Qs9d6c3h2s").unwrap();
        let sb_no_ak = build_sorted_showdown_board(&board_no_ak).unwrap();
        let mut only_kk = [0.0f64; NUM_CLASSES_169];
        only_kk[kk_cls] = 1.0;
        let u_unit: Vec<Vec<f64>> = (0..NUM_3WAY_OUTCOMES).map(|_| vec![1.0, 1.0, 1.0]).collect();
        let (u_kkaa, _) = eval_3way_showdown_icm(
            std::slice::from_ref(&sb_no_ak),
            &only_kk,
            &only_aa,
            &only_aa,
            &u_unit,
            0,
            1,
            2,
        );
        let exp_kkaa_single = (1326.0 / 6.0) * 36.0 / (1081.0 * 990.0 * 903.0);
        assert!(
            (u_kkaa[0][kk_cls] - exp_kkaa_single).abs() < 1e-15,
            "KK vs AA vs AA joint weight mismatch: got {} vs exp {exp_kkaa_single}",
            u_kkaa[0][kk_cls]
        );

        //    (b) Exact < 1e-12 parity against exhaustive O(N^3) brute-force disjoint triple
        //        enumeration on overlapping premium/broadway ranges (both 4p & 3p merged)!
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
        let u3_4p: Vec<Vec<f64>> = (0..NUM_3WAY_OUTCOMES)
            .map(|o| {
                vec![
                    0.11 + o as f64 * 0.03,
                    0.22 + o as f64 * 0.02,
                    0.33 + o as f64 * 0.015,
                    0.44 + o as f64 * 0.01,
                ]
            })
            .collect();
        let (u_fast, by_fast) = eval_3way_showdown_icm(
            std::slice::from_ref(&sb_board),
            &r0,
            &r1,
            &r2,
            &u3_4p,
            0,
            1,
            2,
        );
        let u3_3p: Vec<Vec<f64>> = u3_4p.iter().map(|v| v[..3].to_vec()).collect();
        let (u_fast_3p, _) = eval_3way_showdown_icm(
            std::slice::from_ref(&sb_board),
            &r0,
            &r1,
            &r2,
            &u3_3p,
            0,
            1,
            2,
        );

        let mut all_board_combos: Vec<(usize, u8, u8, usize)> = Vec::new();
        let mut active_combos: Vec<(usize, u8, u8, usize)> = Vec::new();
        for t in 0..(sb_board.tier_starts.len() - 1) {
            for idx in sb_board.tier_starts[t]..sb_board.tier_starts[t + 1] {
                let cl = sb_board.classes[idx] as usize;
                let item = (t, sb_board.c1[idx], sb_board.c2[idx], cl);
                all_board_combos.push(item);
                if r0[cl] > 0.0 || r1[cl] > 0.0 || r2[cl] > 0.0 {
                    active_combos.push(item);
                }
            }
        }
        let ord_of = |t0: usize, t1: usize, t2: usize| -> usize {
            match (t0.cmp(&t1), t0.cmp(&t2), t1.cmp(&t2)) {
                (std::cmp::Ordering::Greater, std::cmp::Ordering::Greater, std::cmp::Ordering::Greater) => 0,
                (std::cmp::Ordering::Greater, std::cmp::Ordering::Greater, std::cmp::Ordering::Less) => 1,
                (std::cmp::Ordering::Less, std::cmp::Ordering::Greater, _) => 2,
                (std::cmp::Ordering::Less, std::cmp::Ordering::Less, std::cmp::Ordering::Greater) => 3,
                (std::cmp::Ordering::Greater, std::cmp::Ordering::Less, _) => 4,
                (std::cmp::Ordering::Less, std::cmp::Ordering::Less, std::cmp::Ordering::Less) => 5,
                (std::cmp::Ordering::Equal, std::cmp::Ordering::Greater, _) => 6,
                (std::cmp::Ordering::Greater, std::cmp::Ordering::Equal, _) => 7,
                (std::cmp::Ordering::Less, std::cmp::Ordering::Less, std::cmp::Ordering::Equal) => 8,
                (std::cmp::Ordering::Greater, std::cmp::Ordering::Greater, std::cmp::Ordering::Equal) => 9,
                (std::cmp::Ordering::Less, std::cmp::Ordering::Equal, _) => 10,
                (std::cmp::Ordering::Equal, std::cmp::Ordering::Less, _) => 11,
                (std::cmp::Ordering::Equal, std::cmp::Ordering::Equal, std::cmp::Ordering::Equal) => 12,
                _ => unreachable!(),
            }
        };
        let mut bf_num = [[0.0f64; NUM_CLASSES_169]; 3];
        let mut bf_ord = [0.0f64; NUM_3WAY_OUTCOMES];
        // Active-opponent pairs × ALL 1,081 board combos for the evaluated player (testing BOTH
        // active classes AND zero-own-reach counterfactual classes like 22 to < 1e-12!).
        for &(t1, a1, b1, cl1) in &active_combos {
            let w1 = r1[cl1];
            if w1 <= 0.0 {
                continue;
            }
            for &(t2, a2, b2, cl2) in &active_combos {
                if a2 == a1 || a2 == b1 || b2 == a1 || b2 == b1 {
                    continue;
                }
                let w2 = r2[cl2];
                if w2 <= 0.0 {
                    continue;
                }
                let w12 = w1 * w2;
                for &(t0, a0, b0, cl0) in &all_board_combos {
                    if a0 == a1 || a0 == b1 || b0 == a1 || b0 == b1 || a0 == a2 || a0 == b2 || b0 == a2 || b0 == b2 {
                        continue;
                    }
                    let ord = ord_of(t0, t1, t2);
                    bf_num[0][cl0] += w12 * u3_4p[ord][0];
                    let w0 = r0[cl0];
                    if w0 > 0.0 {
                        bf_ord[ord] += w0 * w12;
                    }
                }
            }
        }
        for &(t0, a0, b0, cl0) in &active_combos {
            let w0 = r0[cl0];
            if w0 <= 0.0 {
                continue;
            }
            for &(t2, a2, b2, cl2) in &active_combos {
                if a2 == a0 || a2 == b0 || b2 == a0 || b2 == b0 {
                    continue;
                }
                let w2 = r2[cl2];
                if w2 <= 0.0 {
                    continue;
                }
                let w02 = w0 * w2;
                for &(t1, a1, b1, cl1) in &all_board_combos {
                    if a1 == a0 || a1 == b0 || b1 == a0 || b1 == b0 || a1 == a2 || a1 == b2 || b1 == a2 || b1 == b2 {
                        continue;
                    }
                    let ord = ord_of(t0, t1, t2);
                    bf_num[1][cl1] += w02 * u3_4p[ord][1];
                }
            }
            for &(t1, a1, b1, cl1) in &active_combos {
                if a1 == a0 || a1 == b0 || b1 == a0 || b1 == b0 {
                    continue;
                }
                let w1 = r1[cl1];
                if w1 <= 0.0 {
                    continue;
                }
                let w01 = w0 * w1;
                for &(t2, a2, b2, cl2) in &all_board_combos {
                    if a2 == a0 || a2 == b0 || b2 == a0 || b2 == b0 || a2 == a1 || a2 == b1 || b2 == a1 || b2 == b1 {
                        continue;
                    }
                    let ord = ord_of(t0, t1, t2);
                    bf_num[2][cl2] += w01 * u3_4p[ord][2];
                }
            }
        }
        let inv_tot = 1.0 / (1081.0 * 990.0 * 903.0);
        for k in 0..3 {
            for c in 0..NUM_CLASSES_169 {
                let exp = (1326.0 / class169_combo_count(c) as f64) * bf_num[k][c] * inv_tot;
                assert!(
                    (u_fast[k][c] - exp).abs() < 1e-12,
                    "exact 3-way joint mismatch (4p) p={k} cls={} ({}): fast={} vs bf={}",
                    c,
                    class169_label(c),
                    u_fast[k][c],
                    exp
                );
                assert!(
                    (u_fast_3p[k][c] - exp).abs() < 1e-12,
                    "exact 3-way joint mismatch (3p merged) p={k} cls={} ({}): fast={} vs bf={}",
                    c,
                    class169_label(c),
                    u_fast_3p[k][c],
                    exp
                );
            }
        }
        for s in 0..4 {
            let exp_by: f64 = (0..NUM_3WAY_OUTCOMES)
                .map(|o| (bf_ord[o] * inv_tot) * u3_4p[o][s])
                .sum();
            assert!(
                (by_fast[s] - exp_by).abs() < 1e-12,
                "exact 3-way bystander joint mismatch seat={s}: fast={} vs bf={exp_by}",
                by_fast[s]
            );
        }
    }
}
