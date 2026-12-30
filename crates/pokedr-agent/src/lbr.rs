//! Lisý & Bowling (2017) Local Best Response (LBR) exploitability lower-bound evaluator.
//!
//! LBR plays a mathematically valid causal strategy against a live `HunlAgent`:
//! - It maintains Hero's exact Bayesian posterior over all 1,326 private hands by querying Hero's
//!   public policy distribution at every Hero decision.
//! - At each LBR decision, it greedily selects the action in `{Fold, Check/Call, Bet/Raise sizes}`
//!   maximizing check-down EV given showdown equity against Hero's posterior and Hero's true
//!   fold/continue response probabilities to each candidate bet.
//! - By Theorem 1 of Lisý & Bowling (2017), any positive LBR winrate (`mBB/hand` or `BB/100`) is a
//!   statistically valid LOWER BOUND on Hero's true full-game HUNL exploitability.
//!
//! ## Unbiased Variance Reduction (Default `LbrEstimator::RaoBlackwell`)
//! Standard single-trajectory Monte Carlo LBR suffers severe `±400–650 BB/100` variance per 100
//! hands in 200BB HUNL due to all-in coin flips, Hero hand coolers, and random Turn/River runouts.
//! `LbrEstimator::RaoBlackwell` preserves **exact mathematical unbiasedness** (identical Theorem 1
//! expectation) while cutting standard error by ~5–15x via five orthogonal variance reductions:
//! 1. **Decoupled Per-Pair RNG (Common Random Numbers)**: dealing RNG is strictly independent of
//!    preflop/postflop action RNG so two models evaluated on the same seed see identical deals.
//! 2. **Antithetic Strength-Balanced `lbr_hand` Pairing**: each i.i.d. pair assigns LBR exact
//!    antithetic rank complements `(r[u], r[1325 - u])` across SB/BB (marginally exact uniform
//!    over 1,326 combos, strictly i.i.d. across pairs for honest CI95).
//! 3. **Public-State Rao-Blackwellized Hero Integration**: never fixes a single `hero_hand`; Hero's
//!    public action is sampled from exact marginal `P(a) = Σ_h w_h π(a|h)`, terminal-only nodes
//!    (e.g. facing an All-In) are collapsed analytically with zero sampling variance, and every
//!    Showdown/All-In integrates over Hero's full 1,326-combo posterior `hero_reach`.
//! 4. **Exact Multi-Runout All-In / Showdown Scoring**: River = exact 7-card comparison; Turn
//!    All-In = exact all-46 rivers; Flop All-In = exact all-1,081 `(turn, river)` pairs; Preflop
//!    All-In = combo-level 2,048-board evaluation.
//! 5. **Texture-Stratified Systematic PPS Multi-Runout Branching (`turn_runouts = K`)**: after a
//!    non-All-In Flop closes, branches `K` guaranteed-distinct Turn cards using exact card-removal
//!    probabilities `p(t) = m(t) / 45` ordered by `(flush_completion, board_pair, rank)`, reusing
//!    the cached Flop solve `K` times with exact equal weights `1/K` and zero importance-weight
//!    variance.

use crate::agent::HunlAgent;
use crate::belief::{NUM_PRIVATE_COMBOS, all_1326_combos, combo_index_1326};
use crate::preflop::preflop_strategy_with_blueprint;
use crate::preflop_solver::{
    NUM_CLASSES_169, PreflopEquityTable, class169_from_cards, compute_preflop_equity_table,
};
use crate::state::{HandOutcome, HandStreet, HunlAction, HunlState, Seat};
use crate::subgame::SubgameConfig;
use pokedr_core::terminal_cfv::{PreparedTerminalBoard, evaluate_7_cards_batch};
use pokedr_core::{Board, Card};
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LbrMode {
    /// Full 4-street `fcpa` LBR (Fold, Call/Check, 0.5x pot, 1.0x pot, All-in on Preflop + Postflop).
    Fcpa,
    /// Realistic preflop (plays Hero's preflop distribution) + `fcpa` LBR on Flop, Turn, and River.
    PostflopFcpa,
    /// Hardened off-tree postflop LBR testing 0.25p, 0.5p, 1.0p, 2.0p, 4.0p, and All-In sizes
    /// (exposes block-bet, overbet, and extreme raise leaks missed by standard FCPA LBR).
    MultiSize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LbrEstimator {
    /// Rao-Blackwellized public-state LBR with exact multi-runout All-In/Showdown EV, antithetic
    /// LBR hand pairing, exact card-removal ancestral Flop sampling, and texture-stratified
    /// Systematic PPS Turn/River branching (default, lowest variance, 100% unbiased).
    RaoBlackwell,
    /// Classic single-hero-hand Monte Carlo LBR with decoupled per-pair deal RNG and exact
    /// multi-runout All-In EV (unbiased verification reference).
    MonteCarloAllInEv,
    /// Legacy single-hero-hand, single-runout Monte Carlo LBR with decoupled per-pair deal RNG
    /// (kept for A/B variance benchmarking and unbiasedness validation).
    MonteCarloRaw,
}

#[derive(Debug, Clone, Copy)]
pub struct LbrOptions {
    pub mode: LbrMode,
    pub estimator: LbrEstimator,
    /// Number of texture-stratified Systematic PPS Turn runouts branched per non-All-In Flop in
    /// `RaoBlackwell` mode (`1` = single runout, `4` = default, `>= 45` = exact all-47 Turns).
    pub turn_runouts: usize,
    /// Number of texture-stratified Systematic PPS River runouts branched per non-All-In Turn in
    /// `RaoBlackwell` mode (`1` = default, `>= 44` = exact all-46 Rivers).
    pub river_runouts: usize,
}

impl LbrOptions {
    pub fn new(mode: LbrMode) -> Self {
        Self {
            mode,
            estimator: LbrEstimator::RaoBlackwell,
            turn_runouts: 4,
            river_runouts: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LbrReport {
    pub pairs: usize,
    pub hands: usize,
    pub estimator: LbrEstimator,
    pub turn_runouts: usize,
    pub river_runouts: usize,
    pub lbr_chips: f64,
    pub lbr_bb_per_100: f64,
    pub lbr_ci95_bb_per_100: f64,
    pub lbr_mbb_per_hand: f64,
    /// Effective number of hands ending on each street (rounded from `street_weights`).
    pub street_counts: [usize; 4],
    /// Exact fractional hand-weight mass ending on each street (sums to `hands`).
    pub street_weights: [f64; 4],
    pub street_lbr_chips: [f64; 4],
    pub elapsed_s: f64,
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
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn deal_9_cards(&mut self) -> ([Card; 2], [Card; 2], [Card; 5]) {
        let mut deck = Card::deck();
        for i in 0..9 {
            let j = i + (self.next_u64() as usize % (deck.len() - i));
            deck.swap(i, j);
        }
        (
            [deck[0], deck[1]],
            [deck[2], deck[3]],
            [deck[4], deck[5], deck[6], deck[7], deck[8]],
        )
    }
}

fn cached_preflop_eq_table() -> &'static PreflopEquityTable {
    static EQ: OnceLock<PreflopEquityTable> = OnceLock::new();
    EQ.get_or_init(|| compute_preflop_equity_table(1500, 2026_0901))
}

fn cached_all_combos() -> &'static [(Card, Card)] {
    static ALL: OnceLock<Vec<(Card, Card)>> = OnceLock::new();
    ALL.get_or_init(all_1326_combos)
}

/// All 1,326 private hands ordered by average preflop equity vs a uniform range, used for
/// exact antithetic strength-balanced pairing `(r[u], r[1325 - u])` within each i.i.d. pair.
fn cached_sorted_1326_by_strength() -> &'static [(Card, Card)] {
    static SORTED: OnceLock<Vec<(Card, Card)>> = OnceLock::new();
    SORTED.get_or_init(|| {
        let eq_table = cached_preflop_eq_table();
        let mut combos = all_1326_combos();
        let mut class_w = [0.0f64; NUM_CLASSES_169];
        for &(c1, c2) in &combos {
            class_w[class169_from_cards(c1, c2)] += 1.0;
        }
        let total_w: f64 = class_w.iter().sum();
        let mut class_eq = [0.0f64; NUM_CLASSES_169];
        for ci in 0..NUM_CLASSES_169 {
            let row = ci * NUM_CLASSES_169;
            let mut num = 0.0f64;
            for cj in 0..NUM_CLASSES_169 {
                num += class_w[cj] * eq_table.equity[row + cj] as f64;
            }
            class_eq[ci] = num / total_w;
        }
        combos.sort_by(|&(a1, a2), &(b1, b2)| {
            let ea = class_eq[class169_from_cards(a1, a2)];
            let eb = class_eq[class169_from_cards(b1, b2)];
            ea.total_cmp(&eb)
                .then_with(|| a1.index().cmp(&b1.index()))
                .then_with(|| a2.index().cmp(&b2.index()))
        });
        combos
    })
}

#[inline]
fn card_bit(c: Card) -> u64 {
    1u64 << c.index()
}

/// Derive a deterministic per-pair RNG decoupled from all action RNGs (fixing Common Random
/// Numbers across models even when action counts diverge).
#[inline]
fn pair_seed_rng(seed: u64, pair_idx: usize, salt: u64) -> SplitMix {
    SplitMix::new(
        seed ^ (pair_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ salt,
    )
}

/// Draw an exact antithetic strength-balanced pair `(h_lbr_bb, h_lbr_sb)` for pair `pair_idx`.
/// Both marginal distributions are strictly uniform over all 1,326 hands; pairs are strictly i.i.d.
fn antithetic_lbr_hand_pair(seed: u64, pair_idx: usize) -> ((Card, Card), (Card, Card)) {
    let sorted = cached_sorted_1326_by_strength();
    let mut rng = pair_seed_rng(seed, pair_idx, 0x517C_C1B7_2722_0A95);
    let u = (rng.next_u64() as usize) % NUM_PRIVATE_COMBOS;
    let u_bar = NUM_PRIVATE_COMBOS - 1 - u;
    let flip = (rng.next_u64() & 1) != 0;
    if flip {
        (sorted[u_bar], sorted[u])
    } else {
        (sorted[u], sorted[u_bar])
    }
}

/// Collect active non-colliding Hero combos from `hero_reach` (with uniform fallback if collapsed).
fn collect_active_hero_combos(
    dead_mask: u64,
    hero_reach: &[f32; NUM_PRIVATE_COMBOS],
) -> (Vec<(usize, Card, Card, f64)>, f64) {
    let all = cached_all_combos();
    let mut active: Vec<(usize, Card, Card, f64)> = Vec::with_capacity(512);
    let mut w_sum = 0.0f64;
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if ((card_bit(c1) | card_bit(c2)) & dead_mask) != 0 {
            continue;
        }
        let w = hero_reach[idx] as f64;
        if w > 1e-12 {
            active.push((idx, c1, c2, w));
            w_sum += w;
        }
    }
    if w_sum <= 1e-12 {
        active.clear();
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if ((card_bit(c1) | card_bit(c2)) & dead_mask) == 0 {
                active.push((idx, c1, c2, 1.0));
                w_sum += 1.0;
            }
        }
    }
    (active, w_sum)
}

/// Fast check-down equity of `lbr_hand` vs Hero's 1326-combo reach vector `hero_reach`, used inside
/// `choose_lbr_action` (exact on River & Turn, deterministic 45-runout MC on Flop, 169x169 on Preflop).
fn lbr_showdown_equity(
    lbr_hand: (Card, Card),
    visible_board: &[Card],
    hero_reach: &[f32; NUM_PRIVATE_COMBOS],
) -> f64 {
    let dead_mask = card_bit(lbr_hand.0)
        | card_bit(lbr_hand.1)
        | visible_board.iter().fold(0u64, |m, &c| m | card_bit(c));
    let (active, w_sum) = collect_active_hero_combos(dead_mask, hero_reach);
    if active.is_empty() {
        return 0.5;
    }

    match visible_board.len() {
        0 => {
            let eq_table = cached_preflop_eq_table();
            let lbr_ci = class169_from_cards(lbr_hand.0, lbr_hand.1);
            let row = lbr_ci * NUM_CLASSES_169;
            let mut eq_num = 0.0f64;
            for &(_, c1, c2, w) in &active {
                let h_ci = class169_from_cards(c1, c2);
                eq_num += w * eq_table.equity[row + h_ci] as f64;
            }
            (eq_num / w_sum).clamp(0.0, 1.0)
        }
        5 => exact_river_equity(lbr_hand, visible_board, &active, w_sum),
        4 => exact_turn_equity(lbr_hand, visible_board, dead_mask, &active),
        3 => {
            // Fast 45-runout deterministic MC for LBR decision heuristic (valid causal policy).
            let rem: Vec<Card> = Card::deck()
                .into_iter()
                .filter(|&c| (card_bit(c) & dead_mask) == 0)
                .collect();
            let mut eval_combos: Vec<(Card, Card)> = Vec::with_capacity(active.len() + 1);
            eval_combos.push(lbr_hand);
            for &(_, c1, c2, _) in &active {
                eval_combos.push((c1, c2));
            }
            let mut strengths = vec![0u32; eval_combos.len()];
            let mut rng = SplitMix::new(dead_mask ^ 0xA5A5_1234_5678_9ABC);
            let mut total_eq = 0.0f64;
            let mut total_w = 0.0f64;
            let n_rem = rem.len();
            for _ in 0..45 {
                let i1 = (rng.next_u64() as usize) % n_rem;
                let mut i2 = (rng.next_u64() as usize) % (n_rem - 1);
                if i2 >= i1 {
                    i2 += 1;
                }
                let t = rem[i1];
                let r = rem[i2];
                let tr_mask = card_bit(t) | card_bit(r);
                let board5 = [visible_board[0], visible_board[1], visible_board[2], t, r];
                evaluate_7_cards_batch(board5, &eval_combos, &mut strengths);
                let s_lbr = strengths[0];
                for (i, &(_, c1, c2, w)) in active.iter().enumerate() {
                    if ((card_bit(c1) | card_bit(c2)) & tr_mask) != 0 {
                        continue;
                    }
                    let s_h = strengths[i + 1];
                    total_w += w;
                    if s_lbr > s_h {
                        total_eq += w;
                    } else if s_lbr == s_h {
                        total_eq += 0.5 * w;
                    }
                }
            }
            if total_w > 0.0 {
                (total_eq / total_w).clamp(0.0, 1.0)
            } else {
                0.5
            }
        }
        _ => 0.5,
    }
}

/// Exact River showdown equity against `active` combos.
fn exact_river_equity(
    lbr_hand: (Card, Card),
    visible_board: &[Card],
    active: &[(usize, Card, Card, f64)],
    w_sum: f64,
) -> f64 {
    let board = Board::new(visible_board.to_vec()).expect("valid 5-card board");
    let prepared = PreparedTerminalBoard::new(&board).expect("prepared terminal board");
    let lbr_idx = prepared
        .combo_index(lbr_hand.0, lbr_hand.1)
        .expect("lbr hand does not collide with board");
    let s_lbr = prepared.strength(lbr_idx);
    let mut eq_num = 0.0f64;
    for &(_, c1, c2, w) in active {
        if let Some(h_idx) = prepared.combo_index(c1, c2) {
            let s_h = prepared.strength(h_idx);
            if s_lbr > s_h {
                eq_num += w;
            } else if s_lbr == s_h {
                eq_num += 0.5 * w;
            }
        }
    }
    (eq_num / w_sum).clamp(0.0, 1.0)
}

/// 100% exact Turn All-In equity enumerating all 46 remaining river cards.
/// Every non-colliding Hero combo survives in exactly 44 of the 46 rivers, so `total_eq / total_w`
/// equals `Σ_c (w_c / Σw) * ExactEq(lbr_hand, c | turn_board)` with zero bias.
fn exact_turn_equity(
    lbr_hand: (Card, Card),
    visible_board: &[Card],
    dead_mask: u64,
    active: &[(usize, Card, Card, f64)],
) -> f64 {
    let mut eval_combos: Vec<(Card, Card)> = Vec::with_capacity(active.len() + 1);
    eval_combos.push(lbr_hand);
    for &(_, c1, c2, _) in active {
        eval_combos.push((c1, c2));
    }
    let mut strengths = vec![0u32; eval_combos.len()];
    let mut total_eq = 0.0f64;
    let mut total_w = 0.0f64;
    for river in Card::deck() {
        if (card_bit(river) & dead_mask) != 0 {
            continue;
        }
        let r_bit = card_bit(river);
        let board5 = [
            visible_board[0],
            visible_board[1],
            visible_board[2],
            visible_board[3],
            river,
        ];
        evaluate_7_cards_batch(board5, &eval_combos, &mut strengths);
        let s_lbr = strengths[0];
        for (i, &(_, c1, c2, w)) in active.iter().enumerate() {
            if ((card_bit(c1) | card_bit(c2)) & r_bit) != 0 {
                continue;
            }
            let s_h = strengths[i + 1];
            total_w += w;
            if s_lbr > s_h {
                total_eq += w;
            } else if s_lbr == s_h {
                total_eq += 0.5 * w;
            }
        }
    }
    if total_w > 0.0 {
        (total_eq / total_w).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// 100% exact Flop All-In equity enumerating all `C(47, 2) = 1,081` unordered `(turn, river)` pairs.
/// Every non-colliding Hero combo survives in exactly `C(45, 2) = 990` pairs, so `total_eq / total_w`
/// equals `Σ_c (w_c / Σw) * ExactEq(lbr_hand, c | flop)` identically!
fn exact_flop_equity(
    lbr_hand: (Card, Card),
    visible_board: &[Card],
    dead_mask: u64,
    active: &[(usize, Card, Card, f64)],
) -> f64 {
    let rem: Vec<Card> = Card::deck()
        .into_iter()
        .filter(|&c| (card_bit(c) & dead_mask) == 0)
        .collect();
    let mut eval_combos: Vec<(Card, Card)> = Vec::with_capacity(active.len() + 1);
    eval_combos.push(lbr_hand);
    for &(_, c1, c2, _) in active {
        eval_combos.push((c1, c2));
    }
    let mut strengths = vec![0u32; eval_combos.len()];
    let mut total_eq = 0.0f64;
    let mut total_w = 0.0f64;
    let n_rem = rem.len();
    for i1 in 0..n_rem {
        let t = rem[i1];
        let t_bit = card_bit(t);
        for &r in &rem[(i1 + 1)..n_rem] {
            let tr_mask = t_bit | card_bit(r);
            let board5 = [visible_board[0], visible_board[1], visible_board[2], t, r];
            evaluate_7_cards_batch(board5, &eval_combos, &mut strengths);
            let s_lbr = strengths[0];
            for (i, &(_, c1, c2, w)) in active.iter().enumerate() {
                if ((card_bit(c1) | card_bit(c2)) & tr_mask) != 0 {
                    continue;
                }
                let s_h = strengths[i + 1];
                total_w += w;
                if s_lbr > s_h {
                    total_eq += w;
                } else if s_lbr == s_h {
                    total_eq += 0.5 * w;
                }
            }
        }
    }
    if total_w > 0.0 {
        (total_eq / total_w).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// High-precision combo-level Preflop All-In equity over 2,048 deterministic 5-card boards
/// (respects exact suit-overlap card removal across `lbr_hand` and every active Hero combo).
fn exact_preflop_allin_equity(
    lbr_hand: (Card, Card),
    dead_mask: u64,
    active: &[(usize, Card, Card, f64)],
) -> f64 {
    let mut rem: Vec<Card> = Card::deck()
        .into_iter()
        .filter(|&c| (card_bit(c) & dead_mask) == 0)
        .collect();
    let mut eval_combos: Vec<(Card, Card)> = Vec::with_capacity(active.len() + 1);
    eval_combos.push(lbr_hand);
    for &(_, c1, c2, _) in active {
        eval_combos.push((c1, c2));
    }
    let mut strengths = vec![0u32; eval_combos.len()];
    let mut rng = SplitMix::new(dead_mask ^ 0x51F0_1234_ABCD_9876);
    let mut total_eq = 0.0f64;
    let mut total_w = 0.0f64;
    let n_rem = rem.len();
    for _ in 0..2048 {
        for i in 0..5 {
            let j = i + (rng.next_u64() as usize % (n_rem - i));
            rem.swap(i, j);
        }
        let board5 = [rem[0], rem[1], rem[2], rem[3], rem[4]];
        let b_mask = card_bit(rem[0])
            | card_bit(rem[1])
            | card_bit(rem[2])
            | card_bit(rem[3])
            | card_bit(rem[4]);
        evaluate_7_cards_batch(board5, &eval_combos, &mut strengths);
        let s_lbr = strengths[0];
        for (i, &(_, c1, c2, w)) in active.iter().enumerate() {
            if ((card_bit(c1) | card_bit(c2)) & b_mask) != 0 {
                continue;
            }
            let s_h = strengths[i + 1];
            total_w += w;
            if s_lbr > s_h {
                total_eq += w;
            } else if s_lbr == s_h {
                total_eq += 0.5 * w;
            }
        }
    }
    if total_w > 0.0 {
        (total_eq / total_w).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Exact terminal Showdown / All-In equity of `lbr_hand` vs Hero's 1,326-combo posterior `hero_reach`.
/// Uses exact enumeration on River (1), Turn (46 rivers), and Flop (1,081 `(turn, river)` pairs),
/// and 2,048-board combo-level evaluation on Preflop All-Ins.
fn exact_showdown_equity(
    lbr_hand: (Card, Card),
    visible_board: &[Card],
    hero_reach: &[f32; NUM_PRIVATE_COMBOS],
) -> f64 {
    let dead_mask = card_bit(lbr_hand.0)
        | card_bit(lbr_hand.1)
        | visible_board.iter().fold(0u64, |m, &c| m | card_bit(c));
    let (active, w_sum) = collect_active_hero_combos(dead_mask, hero_reach);
    if active.is_empty() {
        return 0.5;
    }
    match visible_board.len() {
        5 => exact_river_equity(lbr_hand, visible_board, &active, w_sum),
        4 => exact_turn_equity(lbr_hand, visible_board, dead_mask, &active),
        3 => exact_flop_equity(lbr_hand, visible_board, dead_mask, &active),
        0 => exact_preflop_allin_equity(lbr_hand, dead_mask, &active),
        _ => 0.5,
    }
}

/// Exact multi-runout head-to-head All-In equity for `sb_hand` vs `bb_hand` given `visible_board`
/// (used by `LbrEstimator::MonteCarloAllInEv`).
fn exact_hand_vs_hand_allin_equity(
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    visible_board: &[Card],
) -> f64 {
    let mut reach = [0.0f32; NUM_PRIVATE_COMBOS];
    if let Some(bb_idx) = combo_index_1326(bb_hand.0, bb_hand.1) {
        reach[bb_idx] = 1.0;
    }
    exact_showdown_equity(sb_hand, visible_board, &reach)
}

/// Condition `hero_reach` on newly revealed board cards (`new_mask`), zeroing colliding combos
/// and renormalizing surviving mass to `1.0`. Returns surviving mass before renormalization.
fn condition_reach_on_mask(hero_reach: &mut [f32; NUM_PRIVATE_COMBOS], new_mask: u64) -> f64 {
    let all = cached_all_combos();
    let mut sum = 0.0f64;
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if ((card_bit(c1) | card_bit(c2)) & new_mask) != 0 {
            hero_reach[idx] = 0.0;
        } else {
            sum += hero_reach[idx] as f64;
        }
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for r in hero_reach.iter_mut() {
            *r = (*r as f64 * inv) as f32;
        }
    }
    sum
}

/// Exact ancestral sampling of a 3-card Flop from `P(f | lbr_hand, preflop_history)`:
/// 1. Sample a latent Hero hand `c_h ~ hero_reach`;
/// 2. Deal 3 uniform cards from the 48 cards disjoint from `lbr_hand ∪ c_h`;
/// 3. Discard `c_h` (caller conditions `hero_reach` only on the dealt Flop).
/// Mathematically exact: `Pr(f) = (1 / C(48, 3)) * Σ_{c_h ∩ f = ∅} hero_reach[c_h]`.
fn sample_ancestral_flop(
    lbr_hand: (Card, Card),
    hero_reach: &[f32; NUM_PRIVATE_COMBOS],
    rng: &mut SplitMix,
) -> [Card; 3] {
    let all = cached_all_combos();
    let lbr_mask = card_bit(lbr_hand.0) | card_bit(lbr_hand.1);
    let mut total = 0.0f64;
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if ((card_bit(c1) | card_bit(c2)) & lbr_mask) == 0 {
            total += hero_reach[idx] as f64;
        }
    }
    let latent_hero = if total > 1e-12 {
        let target = rng.next_f64() * total;
        let mut acc = 0.0f64;
        let mut chosen = None;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if ((card_bit(c1) | card_bit(c2)) & lbr_mask) != 0 {
                continue;
            }
            let w = hero_reach[idx] as f64;
            if w <= 0.0 {
                continue;
            }
            acc += w;
            chosen = Some((c1, c2));
            if acc >= target {
                break;
            }
        }
        chosen
    } else {
        None
    };

    let dead = match latent_hero {
        Some((c1, c2)) => lbr_mask | card_bit(c1) | card_bit(c2),
        None => lbr_mask,
    };
    let mut rem: Vec<Card> = Card::deck()
        .into_iter()
        .filter(|&c| (card_bit(c) & dead) == 0)
        .collect();
    let n = rem.len();
    for i in 0..3 {
        let j = i + (rng.next_u64() as usize % (n - i));
        rem.swap(i, j);
    }
    [rem[0], rem[1], rem[2]]
}

/// Order remaining cards by strategic board texture so 1D Systematic PPS quantiles `u + j/K`
/// automatically stratify across flush completions, board pairs, overcards, and low blanks
/// while preserving 100% exact unbiasedness (`Pr(c selected) = K * p(c)` for every card `c`).
fn sort_runout_cards_by_texture(board: &[Card], cards: &mut [Card]) {
    let mut suit_counts = [0u8; 4];
    let mut rank_mask = 0u16;
    for &c in board {
        suit_counts[c.suit.index()] += 1;
        rank_mask |= 1u16 << c.rank.index();
    }
    cards.sort_by_key(|c| {
        let sc = suit_counts[c.suit.index()];
        let flush_grp: u8 = if sc >= 2 { 0 } else if sc == 1 { 1 } else { 2 };
        let pairs_board: u8 = if (rank_mask & (1u16 << c.rank.index())) != 0 {
            0
        } else {
            1
        };
        let rev_rank: u8 = 15 - c.rank.index() as u8;
        (flush_grp, pairs_board, rev_rank, c.suit.index() as u8)
    });
}

/// Compute exact card-removal probabilities `p(c) = P(next_card = c | lbr_hand, visible_board, hero_reach)`
/// for every remaining card `c` in `rem` in `O(1326)` time (`Σ p(c) == 1.0`, `max p(c) <= 1/(n_rem - 2)`).
fn compute_next_card_probs(
    rem: &[Card],
    dead_mask: u64,
    hero_reach: &[f32; NUM_PRIVATE_COMBOS],
) -> Vec<f64> {
    let all = cached_all_combos();
    let mut blocked_mass = [0.0f64; 52];
    let mut total_mass = 0.0f64;
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if ((card_bit(c1) | card_bit(c2)) & dead_mask) != 0 {
            continue;
        }
        let w = hero_reach[idx] as f64;
        if w > 0.0 {
            total_mass += w;
            blocked_mass[c1.index()] += w;
            blocked_mass[c2.index()] += w;
        }
    }
    if total_mass <= 1e-12 || rem.len() <= 2 {
        let u = 1.0 / rem.len().max(1) as f64;
        return vec![u; rem.len()];
    }
    let denom = ((rem.len() - 2) as f64) * total_mass;
    let mut probs: Vec<f64> = rem
        .iter()
        .map(|&c| ((total_mass - blocked_mass[c.index()]).max(0.0)) / denom)
        .collect();
    let sum: f64 = probs.iter().sum();
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    probs
}

/// Exact 1D Systematic PPS without-replacement runout selector.
/// - Because every card satisfies `p(c) <= 1 / (rem.len() - 2)`, any `1 <= k < rem.len() - 2`
///   guarantees `k` strictly distinct cards with equal weight `1/k` and exact inclusion probability
///   `Pr(c selected) = k * p(c)` (zero bias, zero importance-weight variance, never picks `p=0`).
/// - For `k >= rem.len() - 2`, returns exact full enumeration `(c, p(c))` over all `p(c) > 0`.
fn select_pps_runouts(
    rem_sorted: &[Card],
    probs: &[f64],
    k_req: usize,
    rng: &mut SplitMix,
) -> Vec<(Card, f64)> {
    debug_assert_eq!(rem_sorted.len(), probs.len());
    let exact_thresh = rem_sorted.len().saturating_sub(2);
    if k_req >= exact_thresh {
        return rem_sorted
            .iter()
            .zip(probs.iter())
            .filter_map(|(&c, &p)| if p > 1e-12 { Some((c, p)) } else { None })
            .collect();
    }
    let k = k_req.max(1);
    let step = 1.0 / (k as f64);
    let u = rng.next_f64() * step;
    let mut out = Vec::with_capacity(k);
    let mut cdf = 0.0f64;
    let mut j = 0usize;
    for (&c, &p) in rem_sorted.iter().zip(probs.iter()) {
        if p <= 1e-15 {
            continue;
        }
        cdf += p;
        while j < k {
            let target = u + (j as f64) * step;
            if target < cdf || (j + 1 == k && (cdf >= 1.0 - 1e-12)) {
                out.push((c, step));
                j += 1;
            } else {
                break;
            }
        }
        if j >= k {
            break;
        }
    }
    while out.len() < k {
        if let Some((&c, _)) = rem_sorted
            .iter()
            .zip(probs.iter())
            .rev()
            .find(|&(_, &p)| p > 1e-12)
        {
            out.push((c, step));
        } else {
            break;
        }
    }
    out
}

/// Candidate aggressive bet/raise sizes for LBR (`0.5x pot`, `1.0x pot`, `AllIn` in FCPA mode;
/// adds `0.25x`, `2.0x`, `4.0x`, and unconditional `AllIn` in `MultiSize` mode).
fn lbr_candidate_bets(state: &HunlState, lbr_seat: Seat, mode: LbrMode) -> Vec<u32> {
    let hero_seat = lbr_seat.other();
    if state.stack(hero_seat) == 0 || state.stack(lbr_seat) <= state.to_call() {
        return Vec::new();
    }
    let max_to = state.max_street_commit(lbr_seat);
    let min_to = state.min_bet_or_raise_to().min(max_to);
    let mut out: Vec<u32> = Vec::new();
    let mut push_size = |raw: u32| {
        let clamped = raw.max(min_to).min(max_to);
        if clamped > state.street_commit(lbr_seat)
            && clamped > state.street_commit(hero_seat)
            && !out.iter().any(|&x| (x as i64 - clamped as i64).abs() <= 25)
        {
            out.push(clamped);
        }
    };

    if state.street == HandStreet::Preflop {
        if state.raises_this_street == 0 && lbr_seat == Seat::Sb {
            push_size(250);
            push_size(400);
        } else if state.raises_this_street == 1 {
            let opp_c = state.street_commit(hero_seat);
            push_size((opp_c as f32 * 3.5).round() as u32);
            push_size((opp_c as f32 * 5.0).round() as u32);
        } else {
            let opp_c = state.street_commit(hero_seat);
            push_size((opp_c as f32 * 2.5).round() as u32);
        }
        push_size(max_to);
    } else {
        let base_to = state.street_commit(hero_seat);
        let pot_after_call = state.pot + state.to_call();
        if mode == LbrMode::MultiSize {
            push_size(base_to + (pot_after_call / 4).max(state.big_blind));
            push_size(base_to + (pot_after_call / 2).max(state.big_blind));
            push_size(base_to + pot_after_call.max(state.big_blind));
            push_size(base_to + pot_after_call.saturating_mul(2).max(state.big_blind));
            push_size(base_to + pot_after_call.saturating_mul(4).max(state.big_blind));
            push_size(max_to);
        } else {
            push_size(base_to + (pot_after_call / 2).max(state.big_blind));
            push_size(base_to + pot_after_call.max(state.big_blind));
            // Only add direct All-In when SPR <= 4 or after a raise (keeps flop probing realistic & fast)
            let eff = state.stack(lbr_seat).min(state.stack(hero_seat));
            if eff <= state.pot.saturating_mul(4) || state.raises_this_street >= 1 {
                push_size(max_to);
            }
        }
    }
    out
}

/// Choose the Local Best Response action at `state` without peeking at Hero's hole cards.
#[allow(clippy::too_many_arguments)]
fn choose_lbr_action(
    hero_agent: &mut HunlAgent,
    state: &HunlState,
    action_str: &str,
    visible_board: &[Card],
    lbr_seat: Seat,
    lbr_hand: (Card, Card),
    hero_reach: &[f32; NUM_PRIVATE_COMBOS],
    mode: LbrMode,
    rng: &mut SplitMix,
) -> Result<HunlAction, String> {
    if state.street == HandStreet::Preflop
        && matches!(mode, LbrMode::PostflopFcpa | LbrMode::MultiSize)
    {
        // Play realistic preflop distribution so postflop LBR evaluates standard ranges.
        let pre_prefix = action_str.split('/').next().unwrap_or("");
        let dec = preflop_strategy_with_blueprint(
            state,
            pre_prefix,
            lbr_hand.0,
            lbr_hand.1,
            hero_agent.config.preflop_blueprint.as_deref(),
        );
        let r = rng.next_f32();
        let mut acc = 0.0f32;
        for &(act, p) in &dec.actions {
            acc += p;
            if r <= acc {
                return Ok(state.clamp_action(act));
            }
        }
        return Ok(state.clamp_action(
            dec.actions
                .last()
                .map(|(a, _)| *a)
                .unwrap_or(HunlAction::Check),
        ));
    }

    let pot = state.pot as f64;
    let to_call = state.to_call();
    let eq_now = lbr_showdown_equity(lbr_hand, visible_board, hero_reach);

    let mut best_action = if to_call > 0 {
        HunlAction::Fold
    } else {
        HunlAction::Check
    };
    let mut best_ev = if to_call > 0 {
        0.0f64
    } else {
        eq_now * pot
    };

    // Check/Call option
    if to_call > 0 {
        let add = to_call.min(state.stack(lbr_seat)) as f64;
        let ev_call = eq_now * (pot + add) - add;
        if ev_call > best_ev {
            best_ev = ev_call;
            best_action = HunlAction::Call;
        }
    }

    // Aggressive bet/raise options
    let all = cached_all_combos();
    let dead_mask = card_bit(lbr_hand.0)
        | card_bit(lbr_hand.1)
        | visible_board.iter().fold(0u64, |m, &c| m | card_bit(c));
    let mut total_w = 0.0f64;
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if ((card_bit(c1) | card_bit(c2)) & dead_mask) == 0 {
            total_w += hero_reach[idx] as f64;
        }
    }

    for target in lbr_candidate_bets(state, lbr_seat, mode) {
        let bet_act = state.clamp_action(HunlAction::BetTo(target));
        let mut child_state = state.clone();
        if child_state.apply_action(bet_act).is_err() {
            continue;
        }
        if child_state.outcome != HandOutcome::Ongoing {
            continue;
        }
        let mut child_action_str = action_str.to_string();
        child_action_str.push_str(&bet_act.to_slumbot_incr());
        let Ok((hero_actions, hero_probs)) = hero_agent
            .query_public_strategy_1326_for_seat(&child_action_str, visible_board, lbr_seat.other())
        else {
            continue;
        };
        let fold_idx = hero_actions.iter().position(|&a| a == HunlAction::Fold);

        let mut w_fold = 0.0f64;
        let mut cont_reach = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut w_cont = 0.0f64;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if ((card_bit(c1) | card_bit(c2)) & dead_mask) != 0 {
                continue;
            }
            let r = hero_reach[idx] as f64;
            if r <= 0.0 {
                continue;
            }
            let pf = fold_idx
                .map(|fi| hero_probs[fi * NUM_PRIVATE_COMBOS + idx].clamp(0.0, 1.0) as f64)
                .unwrap_or(0.0);
            let pc = (1.0 - pf).clamp(0.0, 1.0);
            w_fold += r * pf;
            w_cont += r * pc;
            cont_reach[idx] = (r * pc) as f32;
        }

        let (p_fold, p_cont) = if total_w > 1e-12 {
            (w_fold / total_w, w_cont / total_w)
        } else {
            (0.0, 1.0)
        };
        let eq_cont = if w_cont > 1e-12 {
            lbr_showdown_equity(lbr_hand, visible_board, &cont_reach)
        } else {
            0.5
        };
        let lbr_add = (target.saturating_sub(state.street_commit(lbr_seat)))
            .min(state.stack(lbr_seat)) as f64;
        let hero_add = (target.saturating_sub(state.street_commit(lbr_seat.other())))
            .min(state.stack(lbr_seat.other())) as f64;
        let ev_bet = p_fold * pot + p_cont * (eq_cont * (pot + lbr_add + hero_add) - lbr_add);
        if ev_bet > best_ev {
            best_ev = ev_bet;
            best_action = bet_act;
        }
    }

    Ok(state.clamp_action(best_action))
}

#[inline]
fn street_index(street: HandStreet) -> usize {
    match street {
        HandStreet::Preflop => 0,
        HandStreet::Flop => 1,
        HandStreet::Turn => 2,
        HandStreet::River => 3,
    }
}

/// Evaluate exact Rao-Blackwellized LBR payoff at a terminal state (`Folded` or `Showdown`).
fn eval_terminal_rb(
    state: &HunlState,
    lbr_seat: Seat,
    lbr_hand: (Card, Card),
    visible_board: &[Card],
    hero_reach: &[f32; NUM_PRIVATE_COMBOS],
) -> f64 {
    match state.outcome {
        HandOutcome::Folded { winner } => {
            if winner == lbr_seat {
                match lbr_seat {
                    Seat::Sb => state.bb_total_commit as f64,
                    Seat::Bb => state.sb_total_commit as f64,
                }
            } else {
                match lbr_seat {
                    Seat::Sb => -(state.sb_total_commit as f64),
                    Seat::Bb => -(state.bb_total_commit as f64),
                }
            }
        }
        HandOutcome::Showdown => {
            let eq = exact_showdown_equity(lbr_hand, visible_board, hero_reach);
            let total_pot = (state.sb_total_commit + state.bb_total_commit) as f64;
            let lbr_commit = match lbr_seat {
                Seat::Sb => state.sb_total_commit as f64,
                Seat::Bb => state.bb_total_commit as f64,
            };
            eq * total_pot - lbr_commit
        }
        HandOutcome::Ongoing => unreachable!("eval_terminal_rb called on Ongoing state"),
    }
}

/// Merge any Hero actions that clamp to the same legal `HunlAction` into unique rows.
fn merge_clamped_hero_actions(
    state: &HunlState,
    raw_acts: &[HunlAction],
    raw_probs: &[f32],
) -> (Vec<HunlAction>, Vec<f32>) {
    let mut acts: Vec<HunlAction> = Vec::with_capacity(raw_acts.len());
    let mut probs: Vec<f32> = Vec::new();
    for (a_idx, &raw_a) in raw_acts.iter().enumerate() {
        let clamped = state.clamp_action(raw_a);
        let src = &raw_probs[a_idx * NUM_PRIVATE_COMBOS..(a_idx + 1) * NUM_PRIVATE_COMBOS];
        if let Some(dst_idx) = acts.iter().position(|&x| x == clamped) {
            let dst = &mut probs[dst_idx * NUM_PRIVATE_COMBOS..(dst_idx + 1) * NUM_PRIVATE_COMBOS];
            for i in 0..NUM_PRIVATE_COMBOS {
                dst[i] += src[i];
            }
        } else {
            acts.push(clamped);
            probs.extend_from_slice(src);
        }
    }
    (acts, probs)
}

fn snapshot_lbr_flop_end_pbs(
    hero_agent: &mut HunlAgent,
    action_str: &str,
    flop_cards: [Card; 3],
) -> Option<crate::dataset::PbsRecord> {
    let trimmed = action_str.trim_end_matches('/');
    let (st, belief) = hero_agent
        .replay_and_track_belief_opt(trimmed, &flop_cards, None)
        .ok()?;
    let eff = st.sb_stack.min(st.bb_stack);
    if st.pot == 0 || eff == 0 {
        return None;
    }
    let b_mask = card_bit(flop_cards[0]) | card_bit(flop_cards[1]) | card_bit(flop_cards[2]);
    let mut oop_range = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_range = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut o_sum = 0.0f32;
    let mut i_sum = 0.0f32;
    for (idx, &(c1, c2)) in belief.combos.iter().enumerate() {
        if ((card_bit(c1) | card_bit(c2)) & b_mask) != 0 {
            continue;
        }
        let wo = belief.bb_weights[idx].max(0.0);
        let wi = belief.sb_weights[idx].max(0.0);
        oop_range[idx] = wo;
        ip_range[idx] = wi;
        o_sum += wo;
        i_sum += wi;
    }
    if o_sum <= 1e-9 || i_sum <= 1e-9 {
        return None;
    }
    let inv_o = 1.0 / o_sum;
    let inv_i = 1.0 / i_sum;
    for v in &mut oop_range {
        *v *= inv_o;
    }
    for v in &mut ip_range {
        *v *= inv_i;
    }
    Some(crate::dataset::PbsRecord {
        board_len: 3,
        board_cards: [
            flop_cards[0].index() as u8,
            flop_cards[1].index() as u8,
            flop_cards[2].index() as u8,
            255,
            255,
        ],
        can_donk: st.can_donk,
        pot: st.pot as f32,
        eff_stack: eff as f32,
        oop_range,
        ip_range,
    })
}

/// Recursive Rao-Blackwellized public-state LBR evaluator with exact ancestral Flop dealing,
/// texture-stratified Systematic PPS Turn/River multi-runout branching, exact Postflop
/// facing-bet terminal separation + weight-thresholded Russian Roulette (eliminating rare
/// Hero-raise `-12,000` chip Bernoulli bombs with zero bias), and exact multi-runout Showdown EV.
#[allow(clippy::too_many_arguments)]
fn play_lbr_rb_from_state(
    hero_agent: &mut HunlAgent,
    hero_seat: Seat,
    lbr_hand: (Card, Card),
    mut state: HunlState,
    mut action_str: String,
    mut visible_board: Vec<Card>,
    mut hero_reach: [f32; NUM_PRIVATE_COMBOS],
    hand_id: &str,
    opts: LbrOptions,
    path_weight: f64,
    rng: &mut SplitMix,
    mut hard_pbs: Option<(&mut Vec<crate::dataset::PbsRecord>, f64)>,
) -> Result<(f64, [f64; 4], [f64; 4]), String> {
    let lbr_seat = hero_seat.other();
    let all = cached_all_combos();
    let trace_enabled = std::env::var_os("POKEDR_LBR_TRACE").is_some();
    let mut single_branch_flop_end: Option<(String, [Card; 3])> = None;

    while state.outcome == HandOutcome::Ongoing {
        let target_board_len = match state.street {
            HandStreet::Preflop => 0,
            HandStreet::Flop => 3,
            HandStreet::Turn => 4,
            HandStreet::River => 5,
        };

        // Deal street board card(s) with exact card-removal distribution P(board | lbr_hand, hero_reach).
        if target_board_len > visible_board.len() {
            match target_board_len {
                3 => {
                    let flop = sample_ancestral_flop(lbr_hand, &hero_reach, rng);
                    visible_board = flop.to_vec();
                    let f_mask = card_bit(flop[0]) | card_bit(flop[1]) | card_bit(flop[2]);
                    condition_reach_on_mask(&mut hero_reach, f_mask);
                    state.set_board(visible_board.clone())?;
                }
                4 | 5 => {
                    let dead_mask = card_bit(lbr_hand.0)
                        | card_bit(lbr_hand.1)
                        | visible_board.iter().fold(0u64, |m, &c| m | card_bit(c));
                    let mut rem: Vec<Card> = Card::deck()
                        .into_iter()
                        .filter(|&c| (card_bit(c) & dead_mask) == 0)
                        .collect();
                    sort_runout_cards_by_texture(&visible_board, &mut rem);
                    let probs = compute_next_card_probs(&rem, dead_mask, &hero_reach);
                    let k_req = if target_board_len == 4 {
                        if opts.turn_runouts >= 45 {
                            opts.turn_runouts
                        } else {
                            ((opts.turn_runouts as f64) * path_weight)
                                .round()
                                .clamp(1.0, opts.turn_runouts.max(1) as f64)
                                as usize
                        }
                    } else if opts.river_runouts >= 44 {
                        opts.river_runouts
                    } else {
                        ((opts.river_runouts as f64) * path_weight)
                            .round()
                            .clamp(1.0, opts.river_runouts.max(1) as f64)
                            as usize
                    };
                    let branches = select_pps_runouts(&rem, &probs, k_req, rng);
                    if branches.len() == 1 {
                        if target_board_len == 4 && visible_board.len() == 3 && hard_pbs.is_some() {
                            single_branch_flop_end = Some((
                                action_str.clone(),
                                [visible_board[0], visible_board[1], visible_board[2]],
                            ));
                        }
                        let c = branches[0].0;
                        visible_board.push(c);
                        condition_reach_on_mask(&mut hero_reach, card_bit(c));
                        state.set_board(visible_board.clone())?;
                    } else {
                        let branch_base = rng.next_u64();
                        let keep_board_len = visible_board.len();
                        let mut sum_ev = 0.0f64;
                        let mut sum_sw = [0.0f64; 4];
                        let mut sum_slbr = [0.0f64; 4];
                        for (card, w_branch) in branches {
                            let mut child_board = visible_board.clone();
                            child_board.push(card);
                            let mut child_state = state.clone();
                            child_state.set_board(child_board.clone())?;
                            let mut child_reach = hero_reach;
                            condition_reach_on_mask(&mut child_reach, card_bit(card));
                            let mut child_rng = SplitMix::new(
                                branch_base
                                    ^ (card.index() as u64)
                                        .wrapping_add(1)
                                        .wrapping_mul(0x9E37_79B9_7F4A_7C15),
                            );
                            let child_id = if trace_enabled {
                                format!("{hand_id}_{card}")
                            } else {
                                String::new()
                            };
                            let (ev_b, sw_b, slbr_b) = play_lbr_rb_from_state(
                                hero_agent,
                                hero_seat,
                                lbr_hand,
                                child_state,
                                action_str.clone(),
                                child_board,
                                child_reach,
                                &child_id,
                                opts,
                                path_weight * w_branch,
                                &mut child_rng,
                                None,
                            )?;
                            // Isolate sibling branches and keep memory O(1) while preserving Flop/Turn cache!
                            hero_agent.prune_hand_cache_above_board_len(keep_board_len);
                            sum_ev += w_branch * ev_b;
                            for s in 0..4 {
                                sum_sw[s] += w_branch * sw_b[s];
                                sum_slbr[s] += w_branch * slbr_b[s];
                            }
                        }
                        if target_board_len == 4 && visible_board.len() == 3 {
                            if let Some((buf, min_gain)) = hard_pbs.as_mut() {
                                if sum_ev >= *min_gain {
                                    let fc = [visible_board[0], visible_board[1], visible_board[2]];
                                    if let Some(rec) =
                                        snapshot_lbr_flop_end_pbs(hero_agent, &action_str, fc)
                                    {
                                        buf.push(rec);
                                    }
                                }
                            }
                        }
                        return Ok((sum_ev, sum_sw, sum_slbr));
                    }
                }
                _ => {}
            }
        }

        let chosen = if state.to_act == hero_seat {
            let (raw_acts, raw_probs, solved_opt) = hero_agent
                .query_public_strategy_1326_for_seat_with_solved(
                    &action_str,
                    &visible_board,
                    hero_seat,
                )?;
            let (h_acts, h_probs) = merge_clamped_hero_actions(&state, &raw_acts, &raw_probs);
            let dead_mask = card_bit(lbr_hand.0)
                | card_bit(lbr_hand.1)
                | visible_board.iter().fold(0u64, |m, &c| m | card_bit(c));

            // Exact marginal public action probabilities P(a | public_history) = Σ_h w_h π(a|h).
            let mut marg = vec![0.0f64; h_acts.len()];
            let mut marg_sum = 0.0f64;
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if ((card_bit(c1) | card_bit(c2)) & dead_mask) != 0 {
                    continue;
                }
                let w = hero_reach[idx] as f64;
                if w <= 0.0 {
                    continue;
                }
                for a_idx in 0..h_acts.len() {
                    let p = h_probs[a_idx * NUM_PRIVATE_COMBOS + idx].clamp(0.0, 1.0) as f64;
                    let contrib = w * p;
                    marg[a_idx] += contrib;
                    marg_sum += contrib;
                }
            }
            if marg_sum > 1e-12 {
                let inv = 1.0 / marg_sum;
                for m in &mut marg {
                    *m *= inv;
                }
            } else if !marg.is_empty() {
                let u = 1.0 / (marg.len() as f64);
                for m in &mut marg {
                    *m = u;
                }
            }

            // Partition Hero's positive-probability actions into immediately-terminal actions
            // (Fold, All-In Call, River Call/Check-back) vs Ongoing actions.
            let mut term_indices: Vec<usize> = Vec::new();
            let mut cont_indices: Vec<usize> = Vec::new();
            let mut p_term = 0.0f64;
            let mut p_cont = 0.0f64;
            for (a_idx, &act) in h_acts.iter().enumerate() {
                let pa = marg[a_idx];
                if pa <= 1e-12 {
                    continue;
                }
                let mut child = state.clone();
                child.apply_action(act)?;
                if child.outcome != HandOutcome::Ongoing {
                    term_indices.push(a_idx);
                    p_term += pa;
                } else {
                    cont_indices.push(a_idx);
                    p_cont += pa;
                }
            }

            let eval_term_action = |a_idx: usize| -> Result<(f64, usize), String> {
                let mut child = state.clone();
                child.apply_action(h_acts[a_idx])?;
                let row = &h_probs[a_idx * NUM_PRIVATE_COMBOS..(a_idx + 1) * NUM_PRIVATE_COMBOS];
                let mut child_reach = [0.0f32; NUM_PRIVATE_COMBOS];
                let mut rsum = 0.0f64;
                for i in 0..NUM_PRIVATE_COMBOS {
                    let v = (hero_reach[i] as f64) * (row[i].clamp(0.0, 1.0) as f64);
                    child_reach[i] = v as f32;
                    rsum += v;
                }
                if rsum > 1e-12 {
                    let inv = 1.0 / rsum;
                    for r in &mut child_reach {
                        *r = (*r as f64 * inv) as f32;
                    }
                }
                let ev_a = eval_terminal_rb(
                    &child,
                    lbr_seat,
                    lbr_hand,
                    &visible_board,
                    &child_reach,
                );
                Ok((ev_a, street_index(child.street)))
            };

            // Case A: All positive-prob actions are immediately terminal (e.g. facing an All-In)
            // -> 100% analytical, zero sampling variance, zero extra solves!
            if !term_indices.is_empty() && cont_indices.is_empty() {
                let inv_pt = 1.0 / p_term;
                let mut total_ev = 0.0f64;
                let mut sw = [0.0f64; 4];
                let mut slbr = [0.0f64; 4];
                for &a_idx in &term_indices {
                    let w_cond = marg[a_idx] * inv_pt;
                    let (ev_a, st_i) = eval_term_action(a_idx)?;
                    total_ev += w_cond * ev_a;
                    sw[st_i] += w_cond;
                    slbr[st_i] += w_cond * ev_a;
                }
                if trace_enabled && total_ev.abs() >= 200.0 {
                    let board_s: Vec<String> = visible_board.iter().map(|c| c.to_string()).collect();
                    println!(
                        "  LBR_TRACE {hand_id} [RB-ALLTERM] st={} lbr_seat={lbr_seat:?} lbr_ev={total_ev:+.1} lbr={}{} board={} act={action_str}",
                        street_index(state.street),
                        lbr_hand.0,
                        lbr_hand.1,
                        board_s.join(""),
                    );
                }
                return Ok((total_ev, sw, slbr));
            }

            // Case B: Postflop Hero facing an LBR Bet/Raise (`to_call > 0`) — exact separation of
            // all Terminal actions (Fold / River Call) + weight-thresholded exact expansion /
            // Russian Roulette on Ongoing actions (Call / Raise). Eliminates rare 5% Hero-raise
            // `-12,000` chip Bernoulli bombs with 100% mathematical unbiasedness!
            if state.street != HandStreet::Preflop && state.to_call() > 0 {
                let mut total_ev = 0.0f64;
                let mut sw = [0.0f64; 4];
                let mut slbr = [0.0f64; 4];
                for &a_idx in &term_indices {
                    let pa = marg[a_idx];
                    let (ev_a, st_i) = eval_term_action(a_idx)?;
                    total_ev += pa * ev_a;
                    sw[st_i] += pa;
                    slbr[st_i] += pa * ev_a;
                }
                let keep_board_len = visible_board.len();
                let branch_base = rng.next_u64();
                for &a_idx in &cont_indices {
                    let act = h_acts[a_idx];
                    let pa = marg[a_idx];
                    let w_eff = path_weight * pa;
                    let is_raise = matches!(act, HunlAction::BetTo(_));
                    let (w_thresh, q_min) = if is_raise { (0.04, 0.10) } else { (0.05, 0.10) };
                    let q = if w_eff >= w_thresh {
                        1.0
                    } else {
                        (w_eff / w_thresh).clamp(q_min, 1.0)
                    };
                    if q < 1.0 && rng.next_f64() >= q {
                        continue;
                    }
                    let mult = pa / q;
                    let mut child_state = state.clone();
                    let mut child_act_str = action_str.clone();
                    child_act_str.push_str(&act.to_slumbot_incr());
                    let closed = child_state.apply_action(act)?;
                    if closed && child_state.outcome == HandOutcome::Ongoing {
                        child_act_str.push('/');
                    }
                    let row = &h_probs[a_idx * NUM_PRIVATE_COMBOS..(a_idx + 1) * NUM_PRIVATE_COMBOS];
                    let mut child_reach = [0.0f32; NUM_PRIVATE_COMBOS];
                    let mut rsum = 0.0f64;
                    for i in 0..NUM_PRIVATE_COMBOS {
                        let v = (hero_reach[i] as f64) * (row[i].clamp(0.0, 1.0) as f64);
                        child_reach[i] = v as f32;
                        rsum += v;
                    }
                    if rsum > 1e-12 {
                        let inv = 1.0 / rsum;
                        for r in &mut child_reach {
                            *r = (*r as f64 * inv) as f32;
                        }
                    }
                    if let Some(ref solved) = solved_opt {
                        hero_agent.record_executed_hero_policy(
                            &visible_board,
                            &action_str,
                            act,
                            solved,
                        );
                    }
                    let mut child_rng = SplitMix::new(
                        branch_base
                            ^ (a_idx as u64)
                                .wrapping_add(1)
                                .wrapping_mul(0xD1B5_4A32_D192_ED03),
                    );
                    let child_id = if trace_enabled {
                        format!("{hand_id}_{}", act.to_slumbot_incr())
                    } else {
                        String::new()
                    };
                    let (ev_c, sw_c, slbr_c) = play_lbr_rb_from_state(
                        hero_agent,
                        hero_seat,
                        lbr_hand,
                        child_state,
                        child_act_str,
                        visible_board.clone(),
                        child_reach,
                        &child_id,
                        opts,
                        path_weight * mult,
                        &mut child_rng,
                        hard_pbs.as_mut().map(|(b, m)| (&mut **b, *m)),
                    )?;
                    hero_agent.prune_hand_cache_above_board_len(keep_board_len);
                    total_ev += mult * ev_c;
                    for s in 0..4 {
                        sw[s] += mult * sw_c[s];
                        slbr[s] += mult * slbr_c[s];
                    }
                }
                if trace_enabled && total_ev.abs() >= 200.0 {
                    let board_s: Vec<String> = visible_board.iter().map(|c| c.to_string()).collect();
                    println!(
                        "  LBR_TRACE {hand_id} [RB-SPLIT] st={} lbr_seat={lbr_seat:?} lbr_ev={total_ev:+.1} lbr={}{} board={} act={action_str}",
                        street_index(state.street),
                        lbr_hand.0,
                        lbr_hand.1,
                        board_s.join(""),
                    );
                }
                return Ok((total_ev, sw, slbr));
            }

            // Case C: River Hero facing Check (`to_call == 0`, Check-back is Terminal `0ms`, Bets
            // are Ongoing) -> analytically separate Check-back + sample 1 Bet via Russian Roulette!
            if state.street == HandStreet::River && !term_indices.is_empty() && !cont_indices.is_empty() {
                let mut total_ev = 0.0f64;
                let mut sw = [0.0f64; 4];
                let mut slbr = [0.0f64; 4];
                for &a_idx in &term_indices {
                    let pa = marg[a_idx];
                    let (ev_a, st_i) = eval_term_action(a_idx)?;
                    total_ev += pa * ev_a;
                    sw[st_i] += pa;
                    slbr[st_i] += pa * ev_a;
                }
                let w_eff = path_weight * p_cont;
                let q = if w_eff >= 0.15 {
                    1.0
                } else {
                    (w_eff / 0.15).clamp(0.10, 1.0)
                };
                if q >= 1.0 || rng.next_f64() < q {
                    let mult = p_cont / q;
                    let u_c = rng.next_f64();
                    let mut acc = 0.0f64;
                    let mut chosen_idx = *cont_indices.last().unwrap();
                    for &a_idx in &cont_indices {
                        acc += marg[a_idx] / p_cont.max(1e-12);
                        if u_c <= acc {
                            chosen_idx = a_idx;
                            break;
                        }
                    }
                    let act = h_acts[chosen_idx];
                    let mut child_state = state.clone();
                    let mut child_act_str = action_str.clone();
                    child_act_str.push_str(&act.to_slumbot_incr());
                    let closed = child_state.apply_action(act)?;
                    if closed && child_state.outcome == HandOutcome::Ongoing {
                        child_act_str.push('/');
                    }
                    let row =
                        &h_probs[chosen_idx * NUM_PRIVATE_COMBOS..(chosen_idx + 1) * NUM_PRIVATE_COMBOS];
                    let mut child_reach = [0.0f32; NUM_PRIVATE_COMBOS];
                    let mut rsum = 0.0f64;
                    for i in 0..NUM_PRIVATE_COMBOS {
                        let v = (hero_reach[i] as f64) * (row[i].clamp(0.0, 1.0) as f64);
                        child_reach[i] = v as f32;
                        rsum += v;
                    }
                    if rsum > 1e-12 {
                        let inv = 1.0 / rsum;
                        for r in &mut child_reach {
                            *r = (*r as f64 * inv) as f32;
                        }
                    }
                    if let Some(ref solved) = solved_opt {
                        hero_agent.record_executed_hero_policy(
                            &visible_board,
                            &action_str,
                            act,
                            solved,
                        );
                    }
                    let (ev_c, sw_c, slbr_c) = play_lbr_rb_from_state(
                        hero_agent,
                        hero_seat,
                        lbr_hand,
                        child_state,
                        child_act_str,
                        visible_board.clone(),
                        child_reach,
                        hand_id,
                        opts,
                        path_weight * mult,
                        rng,
                        None,
                    )?;
                    total_ev += mult * ev_c;
                    for s in 0..4 {
                        sw[s] += mult * sw_c[s];
                        slbr[s] += mult * slbr_c[s];
                    }
                }
                return Ok((total_ev, sw, slbr));
            }

            // Case D: Preflop (keep single trajectory to avoid multiplying Flop solves) or
            // Flop/Turn `to_call == 0` -> sample 1 public Hero action from exact marginal P(a).
            let u_branch = rng.next_f64();
            if !term_indices.is_empty() && u_branch < p_term {
                let inv_pt = 1.0 / p_term;
                let mut total_ev = 0.0f64;
                let mut sw = [0.0f64; 4];
                let mut slbr = [0.0f64; 4];
                for &a_idx in &term_indices {
                    let w_cond = marg[a_idx] * inv_pt;
                    let (ev_a, st_i) = eval_term_action(a_idx)?;
                    total_ev += w_cond * ev_a;
                    sw[st_i] += w_cond;
                    slbr[st_i] += w_cond * ev_a;
                }
                return Ok((total_ev, sw, slbr));
            }
            let u_cont = if p_cont > 1e-12 {
                ((u_branch - p_term).max(0.0) / p_cont).clamp(0.0, 1.0)
            } else {
                rng.next_f64()
            };
            let mut acc = 0.0f64;
            let mut chosen_idx = *cont_indices
                .last()
                .unwrap_or(&h_acts.len().saturating_sub(1));
            for &a_idx in &cont_indices {
                acc += marg[a_idx] / p_cont.max(1e-12);
                if u_cont <= acc {
                    chosen_idx = a_idx;
                    break;
                }
            }
            let clamped = h_acts[chosen_idx];
            let row = &h_probs[chosen_idx * NUM_PRIVATE_COMBOS..(chosen_idx + 1) * NUM_PRIVATE_COMBOS];
            let mut rsum = 0.0f64;
            for i in 0..NUM_PRIVATE_COMBOS {
                let v = (hero_reach[i] as f64) * (row[i].clamp(0.0, 1.0) as f64);
                hero_reach[i] = v as f32;
                rsum += v;
            }
            if rsum > 1e-12 {
                let inv = 1.0 / rsum;
                for r in &mut hero_reach {
                    *r = (*r as f64 * inv) as f32;
                }
            }
            if let Some(ref solved) = solved_opt {
                hero_agent.record_executed_hero_policy(&visible_board, &action_str, clamped, solved);
            }
            clamped
        } else {
            choose_lbr_action(
                hero_agent,
                &state,
                &action_str,
                &visible_board,
                lbr_seat,
                lbr_hand,
                &hero_reach,
                opts.mode,
                rng,
            )?
        };

        action_str.push_str(&chosen.to_slumbot_incr());
        let closed = state.apply_action(chosen)?;
        if closed && state.outcome == HandOutcome::Ongoing {
            action_str.push('/');
        }
    }

    let lbr_ev = eval_terminal_rb(&state, lbr_seat, lbr_hand, &visible_board, &hero_reach);
    if let (Some((f_act, fc)), Some((buf, min_gain))) =
        (single_branch_flop_end, hard_pbs.as_mut())
    {
        if lbr_ev >= *min_gain {
            if let Some(rec) = snapshot_lbr_flop_end_pbs(hero_agent, &f_act, fc) {
                buf.push(rec);
            }
        }
    }
    let end_st = street_index(state.street);
    if trace_enabled && lbr_ev.abs() >= 200.0 {
        let board_s: Vec<String> = visible_board.iter().map(|c| c.to_string()).collect();
        println!(
            "  LBR_TRACE {hand_id} [RB] st={end_st} lbr_seat={lbr_seat:?} lbr_ev={lbr_ev:+.1} lbr={}{} board={} act={action_str}",
            lbr_hand.0,
            lbr_hand.1,
            board_s.join(""),
        );
    }
    let mut sw = [0.0f64; 4];
    let mut slbr = [0.0f64; 4];
    sw[end_st] = 1.0;
    slbr[end_st] = lbr_ev;
    Ok((lbr_ev, sw, slbr))
}

fn play_lbr_hand_rb(
    hero_agent: &mut HunlAgent,
    hero_seat: Seat,
    lbr_hand: (Card, Card),
    hand_id: &str,
    opts: LbrOptions,
    rng: &mut SplitMix,
    hard_pbs: Option<(&mut Vec<crate::dataset::PbsRecord>, f64)>,
) -> Result<(f64, [f64; 4], [f64; 4]), String> {
    hero_agent.clear_hand_cache();
    let mut hero_reach = [1.0f32; NUM_PRIVATE_COMBOS];
    let lbr_mask = card_bit(lbr_hand.0) | card_bit(lbr_hand.1);
    condition_reach_on_mask(&mut hero_reach, lbr_mask);
    play_lbr_rb_from_state(
        hero_agent,
        hero_seat,
        lbr_hand,
        HunlState::new_slumbot_hand(),
        String::new(),
        Vec::new(),
        hero_reach,
        hand_id,
        opts,
        1.0,
        rng,
        hard_pbs,
    )
}

/// Classic single-hero-hand Monte Carlo LBR hand (used for `MonteCarloAllInEv` and `MonteCarloRaw`
/// reference/unbiasedness checks).
#[allow(clippy::too_many_arguments)]
fn play_lbr_hand_mc(
    hero_agent: &mut HunlAgent,
    hero_seat: Seat,
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    full_board: [Card; 5],
    hand_id: &str,
    mode: LbrMode,
    use_allin_ev: bool,
    rng: &mut SplitMix,
    mut hard_pbs: Option<(&mut Vec<crate::dataset::PbsRecord>, f64)>,
) -> Result<(f64, usize), String> {
    hero_agent.clear_hand_cache();
    let lbr_seat = hero_seat.other();
    let (hero_hand, lbr_hand) = match hero_seat {
        Seat::Sb => (sb_hand, bb_hand),
        Seat::Bb => (bb_hand, sb_hand),
    };

    let all = cached_all_combos();
    let mut hero_reach = [1.0f32; NUM_PRIVATE_COMBOS];
    let lbr_mask = card_bit(lbr_hand.0) | card_bit(lbr_hand.1);
    condition_reach_on_mask(&mut hero_reach, lbr_mask);

    let mut state = HunlState::new_slumbot_hand();
    let mut action_str = String::new();
    let mut visible_len = 0usize;
    let mut mc_flop_end: Option<String> = None;

    while state.outcome == HandOutcome::Ongoing {
        let board_len = match state.street {
            HandStreet::Preflop => 0,
            HandStreet::Flop => 3,
            HandStreet::Turn => 4,
            HandStreet::River => 5,
        };
        let visible_board = &full_board[..board_len];
        visible_len = board_len;
        if board_len > 0 && state.board.cards().len() != board_len {
            if board_len == 4 && state.board.cards().len() == 3 && hard_pbs.is_some() {
                mc_flop_end = Some(action_str.clone());
            }
            state.set_board(visible_board.to_vec())?;
            let b_mask = visible_board.iter().fold(0u64, |m, &c| m | card_bit(c));
            condition_reach_on_mask(&mut hero_reach, b_mask);
        }

        let chosen = if state.to_act == hero_seat {
            let dec = hero_agent.act_slumbot(
                hero_seat.to_slumbot_pos(),
                hero_hand,
                visible_board,
                &action_str,
                Some(hand_id),
            )?;
            let clamped = state.clamp_action(dec.action);
            if let Ok((h_acts, h_probs)) = hero_agent
                .query_public_strategy_1326_for_seat(&action_str, visible_board, hero_seat)
            {
                let (m_acts, m_probs) = merge_clamped_hero_actions(&state, &h_acts, &h_probs);
                if let Some(a_idx) = m_acts.iter().position(|&a| a == clamped) {
                    let row = &m_probs[a_idx * NUM_PRIVATE_COMBOS..(a_idx + 1) * NUM_PRIVATE_COMBOS];
                    let mut sum = 0.0f64;
                    for i in 0..NUM_PRIVATE_COMBOS {
                        let v = (hero_reach[i] as f64) * (row[i].clamp(0.0, 1.0) as f64);
                        hero_reach[i] = v as f32;
                        sum += v;
                    }
                    if sum > 1e-12 {
                        let inv = 1.0 / sum;
                        for r in &mut hero_reach {
                            *r = (*r as f64 * inv) as f32;
                        }
                    }
                }
            }
            clamped
        } else {
            choose_lbr_action(
                hero_agent,
                &state,
                &action_str,
                visible_board,
                lbr_seat,
                lbr_hand,
                &hero_reach,
                mode,
                rng,
            )?
        };

        action_str.push_str(&chosen.to_slumbot_incr());
        let closed = state.apply_action(chosen)?;
        if closed && state.outcome == HandOutcome::Ongoing {
            action_str.push('/');
        }
    }

    let sb_net = match state.outcome {
        HandOutcome::Folded { winner } => match winner {
            Seat::Sb => state.bb_total_commit as f64,
            Seat::Bb => -(state.sb_total_commit as f64),
        },
        HandOutcome::Showdown => {
            if use_allin_ev && visible_len < 5 {
                let eq_sb =
                    exact_hand_vs_hand_allin_equity(sb_hand, bb_hand, &full_board[..visible_len]);
                let total_pot = (state.sb_total_commit + state.bb_total_commit) as f64;
                eq_sb * total_pot - state.sb_total_commit as f64
            } else {
                let board = Board::new(full_board.to_vec())?;
                let prepared = PreparedTerminalBoard::new(&board)?;
                let sb_idx = prepared
                    .combo_index(sb_hand.0, sb_hand.1)
                    .ok_or_else(|| "SB combo conflicts with board".to_string())?;
                let bb_idx = prepared
                    .combo_index(bb_hand.0, bb_hand.1)
                    .ok_or_else(|| "BB combo conflicts with board".to_string())?;
                let s_sb = prepared.strength(sb_idx);
                let s_bb = prepared.strength(bb_idx);
                if s_sb > s_bb {
                    state.bb_total_commit as f64
                } else if s_bb > s_sb {
                    -(state.sb_total_commit as f64)
                } else {
                    0.0
                }
            }
        }
        HandOutcome::Ongoing => unreachable!(),
    };
    let _ = all;
    let lbr_net = match lbr_seat {
        Seat::Sb => sb_net,
        Seat::Bb => -sb_net,
    };
    if let (Some(f_act), Some((buf, min_gain))) = (mc_flop_end, hard_pbs.as_mut()) {
        if lbr_net >= *min_gain {
            let fc = [full_board[0], full_board[1], full_board[2]];
            if let Some(rec) = snapshot_lbr_flop_end_pbs(hero_agent, &f_act, fc) {
                buf.push(rec);
            }
        }
    }
    let end_street = street_index(state.street);
    if std::env::var_os("POKEDR_LBR_TRACE").is_some() && lbr_net.abs() >= 200.0 {
        let board_s: Vec<String> = full_board.iter().map(|c| c.to_string()).collect();
        println!(
            "  LBR_TRACE {hand_id} [MC] st={end_street} lbr_seat={lbr_seat:?} lbr_net={lbr_net:+.1} hero={}{} lbr={}{} board={} act={action_str}",
            hero_hand.0,
            hero_hand.1,
            lbr_hand.0,
            lbr_hand.1,
            board_s.join(""),
        );
    }
    Ok((lbr_net, end_street))
}

/// Evaluate a `SubgameConfig` against Lisý & Bowling (2017) Local Best Response over `pairs`
/// hand pairs (`2 * pairs` hands) using default Plan-B `RaoBlackwell` (`turn_runouts = 4`).
pub fn evaluate_lbr(
    hero_config: SubgameConfig,
    pairs: usize,
    seed: u64,
    mode: LbrMode,
    log_interval: usize,
) -> Result<LbrReport, String> {
    evaluate_lbr_with_options(hero_config, pairs, seed, LbrOptions::new(mode), log_interval)
}

/// Evaluate a `SubgameConfig` against Lisý & Bowling (2017) Local Best Response with explicit
/// estimator and multi-runout configuration (`LbrOptions`).
pub fn evaluate_lbr_with_options(
    hero_config: SubgameConfig,
    pairs: usize,
    seed: u64,
    opts: LbrOptions,
    log_interval: usize,
) -> Result<LbrReport, String> {
    evaluate_lbr_with_hard_pbs(hero_config, pairs, seed, opts, log_interval, None, 1.5)
}

/// Evaluate LBR and optionally harvest high-BR-gap Flop-End PBS records (`>= min_gain_bb` BB)
/// into `dump_hard_pbs` (`.pdrpbs`, tag=3) for LBR-guided Gen-1+ ReBeL active learning!
pub fn evaluate_lbr_with_hard_pbs(
    hero_config: SubgameConfig,
    pairs: usize,
    seed: u64,
    opts: LbrOptions,
    log_interval: usize,
    dump_hard_pbs: Option<&std::path::Path>,
    min_gain_bb: f64,
) -> Result<LbrReport, String> {
    let started = Instant::now();
    let mut hero = HunlAgent::with_config(hero_config, seed);
    let mut pair_lbr_bb_per_hand: Vec<f64> = Vec::with_capacity(pairs);
    let mut total_lbr_chips = 0.0f64;
    let mut street_weights = [0.0f64; 4];
    let mut street_lbr_chips = [0.0f64; 4];
    let mut harvested_hard_pbs: Vec<crate::dataset::PbsRecord> = Vec::new();
    let min_gain_chips = min_gain_bb.max(0.0) * 100.0;

    let mut pair_log_file = std::env::var("POKEDR_LBR_PAIR_LOG")
        .ok()
        .and_then(|p| std::fs::File::create(p).ok());

    for p in 0..pairs {
        let (lbr_a, sw_a, slbr_a, lbr_b, sw_b, slbr_b) = match opts.estimator {
            LbrEstimator::RaoBlackwell => {
                let (h_lbr_bb, h_lbr_sb) = antithetic_lbr_hand_pair(seed, p);
                let mut rng_a = pair_seed_rng(seed, p, 0xA11C_E001_CAFE_BABE);
                let mut rng_b = pair_seed_rng(seed, p, 0xB22D_F002_DEAD_BEEF);
                let (ea, sa, la) = play_lbr_hand_rb(
                    &mut hero,
                    Seat::Sb,
                    h_lbr_bb,
                    &format!("lbr_p{p}a"),
                    opts,
                    &mut rng_a,
                    if dump_hard_pbs.is_some() {
                        Some((&mut harvested_hard_pbs, min_gain_chips))
                    } else {
                        None
                    },
                )?;
                let (eb, sb, lb) = play_lbr_hand_rb(
                    &mut hero,
                    Seat::Bb,
                    h_lbr_sb,
                    &format!("lbr_p{p}b"),
                    opts,
                    &mut rng_b,
                    if dump_hard_pbs.is_some() {
                        Some((&mut harvested_hard_pbs, min_gain_chips))
                    } else {
                        None
                    },
                )?;
                (ea, sa, la, eb, sb, lb)
            }
            LbrEstimator::MonteCarloAllInEv | LbrEstimator::MonteCarloRaw => {
                // Strictly decoupled per-pair deal RNG + per-hand action RNG (Common Random Numbers!).
                let mut deal_rng = pair_seed_rng(seed, p, 0x1234_5678_9ABC_DEF0);
                let (h1, h2, board) = deal_rng.deal_9_cards();
                let mut rng_a = pair_seed_rng(seed, p, 0xA11C_E001_CAFE_BABE);
                let mut rng_b = pair_seed_rng(seed, p, 0xB22D_F002_DEAD_BEEF);
                let use_allin_ev = opts.estimator == LbrEstimator::MonteCarloAllInEv;
                let (ea, sta) = play_lbr_hand_mc(
                    &mut hero,
                    Seat::Sb,
                    (h1[0], h1[1]),
                    (h2[0], h2[1]),
                    board,
                    &format!("lbr_p{p}a"),
                    opts.mode,
                    use_allin_ev,
                    &mut rng_a,
                    if dump_hard_pbs.is_some() {
                        Some((&mut harvested_hard_pbs, min_gain_chips))
                    } else {
                        None
                    },
                )?;
                let (eb, stb) = play_lbr_hand_mc(
                    &mut hero,
                    Seat::Bb,
                    (h1[0], h1[1]),
                    (h2[0], h2[1]),
                    board,
                    &format!("lbr_p{p}b"),
                    opts.mode,
                    use_allin_ev,
                    &mut rng_b,
                    if dump_hard_pbs.is_some() {
                        Some((&mut harvested_hard_pbs, min_gain_chips))
                    } else {
                        None
                    },
                )?;
                let mut sa = [0.0f64; 4];
                let mut la = [0.0f64; 4];
                sa[sta] = 1.0;
                la[sta] = ea;
                let mut sb = [0.0f64; 4];
                let mut lb = [0.0f64; 4];
                sb[stb] = 1.0;
                lb[stb] = eb;
                (ea, sa, la, eb, sb, lb)
            }
        };

        let pair_lbr = lbr_a + lbr_b;
        total_lbr_chips += pair_lbr;
        for s in 0..4 {
            street_weights[s] += sw_a[s] + sw_b[s];
            street_lbr_chips[s] += slbr_a[s] + slbr_b[s];
        }
        pair_lbr_bb_per_hand.push((pair_lbr / 2.0) / 100.0);
        if let Some(ref mut f) = pair_log_file {
            use std::io::Write;
            let _ = writeln!(f, "{p},{lbr_a:.4},{lbr_b:.4},{pair_lbr:.4}");
        }

        let done = p + 1;
        if log_interval > 0 && (done % log_interval == 0 || done == pairs) {
            let (bb100, ci95) = bb100_ci95(&pair_lbr_bb_per_hand);
            println!(
                "lbr pairs={done}/{pairs} hands={} mode={:?} est={:?}(t={},r={}) lbr_chips={total_lbr_chips:+.1} lbr_bb100={bb100:+.2}±{ci95:.2} lbr_mbb_h={:+.1} elapsed_s={:.1}",
                done * 2,
                opts.mode,
                opts.estimator,
                opts.turn_runouts,
                opts.river_runouts,
                bb100 * 10.0,
                started.elapsed().as_secs_f64()
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }

    if let Some(out_path) = dump_hard_pbs {
        crate::dataset::save_pdrpbs_records(out_path, 3, &harvested_hard_pbs)?;
        println!(
            "lbr_hard_pbs saved={} min_gain_bb={:.2} path={}",
            harvested_hard_pbs.len(),
            min_gain_bb,
            out_path.display()
        );
    }

    let (lbr_bb_per_100, lbr_ci95_bb_per_100) = bb100_ci95(&pair_lbr_bb_per_hand);
    let mut street_counts = [0usize; 4];
    for s in 0..4 {
        street_counts[s] = street_weights[s].round() as usize;
    }
    Ok(LbrReport {
        pairs,
        hands: pairs * 2,
        estimator: opts.estimator,
        turn_runouts: opts.turn_runouts,
        river_runouts: opts.river_runouts,
        lbr_chips: total_lbr_chips,
        lbr_bb_per_100,
        lbr_ci95_bb_per_100,
        lbr_mbb_per_hand: lbr_bb_per_100 * 10.0,
        street_counts,
        street_weights,
        street_lbr_chips,
        elapsed_s: started.elapsed().as_secs_f64(),
    })
}

fn bb100_ci95(per_pair_bb_per_hand: &[f64]) -> (f64, f64) {
    let n = per_pair_bb_per_hand.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = per_pair_bb_per_hand.iter().sum::<f64>() / n as f64;
    if n == 1 {
        return (mean * 100.0, 0.0);
    }
    let var = per_pair_bb_per_hand
        .iter()
        .map(|&x| (x - mean) * (x - mean))
        .sum::<f64>()
        / (n - 1) as f64;
    let se = (var / n as f64).sqrt();
    (mean * 100.0, 1.96 * se * 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subgame::AgentMode;
    use std::str::FromStr;

    #[test]
    fn lbr_river_equity_matches_exact_showdown() {
        let all = all_1326_combos();
        let board = vec![
            Card::from_str("Ah").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("9s").unwrap(),
            Card::from_str("3h").unwrap(),
        ];
        let nuts = (Card::from_str("As").unwrap(), Card::from_str("Ad").unwrap());
        let air = (Card::from_str("6c").unwrap(), Card::from_str("4d").unwrap());
        let mut reach = [0.0f32; NUM_PRIVATE_COMBOS];
        let air_idx = combo_index_1326(air.0, air.1).unwrap();
        reach[air_idx] = 1.0;
        assert_eq!(all[air_idx], (air.0.min(air.1), air.0.max(air.1)));
        let eq = lbr_showdown_equity(nuts, &board, &reach);
        assert!((eq - 1.0).abs() < 1e-9, "AA set must beat 64o 100%: {eq}");
    }

    #[test]
    fn exact_flop_allin_equity_matches_brute_force_990() {
        let flop = vec![
            Card::from_str("9s").unwrap(),
            Card::from_str("Qh").unwrap(),
            Card::from_str("Th").unwrap(),
        ];
        let lbr_hand = (Card::from_str("As").unwrap(), Card::from_str("Qs").unwrap());
        let h1 = (Card::from_str("Kh").unwrap(), Card::from_str("Jh").unwrap());
        let h2 = (Card::from_str("8c").unwrap(), Card::from_str("8d").unwrap());
        let h3 = (Card::from_str("Ac").unwrap(), Card::from_str("Kd").unwrap());
        let mut reach = [0.0f32; NUM_PRIVATE_COMBOS];
        reach[combo_index_1326(h1.0, h1.1).unwrap()] = 0.25;
        reach[combo_index_1326(h2.0, h2.1).unwrap()] = 0.50;
        reach[combo_index_1326(h3.0, h3.1).unwrap()] = 0.25;

        let got = exact_showdown_equity(lbr_hand, &flop, &reach);

        // Brute-force weighted sum of exact 990-runout head-to-head equities.
        let mut expected = 0.0f64;
        for (h, w) in [(h1, 0.25), (h2, 0.50), (h3, 0.25)] {
            let dead = card_bit(lbr_hand.0)
                | card_bit(lbr_hand.1)
                | card_bit(h.0)
                | card_bit(h.1)
                | card_bit(flop[0])
                | card_bit(flop[1])
                | card_bit(flop[2]);
            let rem: Vec<Card> = Card::deck()
                .into_iter()
                .filter(|&c| (card_bit(c) & dead) == 0)
                .collect();
            assert_eq!(rem.len(), 45);
            let mut wins = 0.0f64;
            let mut cnt = 0usize;
            let mut strengths = [0u32; 2];
            for i in 0..rem.len() {
                for j in (i + 1)..rem.len() {
                    evaluate_7_cards_batch(
                        [flop[0], flop[1], flop[2], rem[i], rem[j]],
                        &[lbr_hand, h],
                        &mut strengths,
                    );
                    if strengths[0] > strengths[1] {
                        wins += 1.0;
                    } else if strengths[0] == strengths[1] {
                        wins += 0.5;
                    }
                    cnt += 1;
                }
            }
            assert_eq!(cnt, 990);
            expected += w * (wins / cnt as f64);
        }
        assert!(
            (got - expected).abs() < 1e-12,
            "exact Flop All-In equity mismatch: got={got:.12} expected={expected:.12}"
        );
    }

    #[test]
    fn systematic_pps_turn_runouts_are_unbiased_distinct_and_respect_card_removal() {
        let flop = vec![
            Card::from_str("9s").unwrap(),
            Card::from_str("Qh").unwrap(),
            Card::from_str("Th").unwrap(),
        ];
        let lbr_hand = (Card::from_str("2c").unwrap(), Card::from_str("3d").unwrap());
        let dead_mask = card_bit(lbr_hand.0)
            | card_bit(lbr_hand.1)
            | card_bit(flop[0])
            | card_bit(flop[1])
            | card_bit(flop[2]);

        // Extreme asymmetric range: 100% AsKs -> As and Ks MUST have p=0; all other 45 cards p=1/45!
        let mut reach_single = [0.0f32; NUM_PRIVATE_COMBOS];
        let asks = (Card::from_str("As").unwrap(), Card::from_str("Ks").unwrap());
        reach_single[combo_index_1326(asks.0, asks.1).unwrap()] = 1.0;

        let mut rem: Vec<Card> = Card::deck()
            .into_iter()
            .filter(|&c| (card_bit(c) & dead_mask) == 0)
            .collect();
        assert_eq!(rem.len(), 47);
        sort_runout_cards_by_texture(&flop, &mut rem);

        let probs_single = compute_next_card_probs(&rem, dead_mask, &reach_single);
        assert!((probs_single.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for (&c, &p) in rem.iter().zip(probs_single.iter()) {
            if c == asks.0 || c == asks.1 {
                assert!(p.abs() < 1e-12, "blocked card {c} must have p=0, got {p}");
            } else {
                assert!(
                    (p - 1.0 / 45.0).abs() < 1e-12,
                    "unblocked card {c} must have p=1/45, got {p}"
                );
            }
        }

        // Mixed asymmetric range: verify K=4 and K=8 PPS draws are ALWAYS distinct and 100% unbiased.
        let mut reach_mix = [0.0f32; NUM_PRIVATE_COMBOS];
        reach_mix[combo_index_1326(asks.0, asks.1).unwrap()] = 0.60;
        let ahkh = (Card::from_str("Ah").unwrap(), Card::from_str("Kh").unwrap());
        reach_mix[combo_index_1326(ahkh.0, ahkh.1).unwrap()] = 0.30;
        let jj = (Card::from_str("Jc").unwrap(), Card::from_str("Jd").unwrap());
        reach_mix[combo_index_1326(jj.0, jj.1).unwrap()] = 0.10;
        let probs_mix = compute_next_card_probs(&rem, dead_mask, &reach_mix);
        assert!((probs_mix.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        let mut rng = SplitMix::new(2026_1227);
        for k in [4usize, 8usize] {
            let n_trials = 40_000usize;
            let mut weight_sum = [0.0f64; 52];
            for _ in 0..n_trials {
                let picks = select_pps_runouts(&rem, &probs_mix, k, &mut rng);
                assert_eq!(picks.len(), k);
                let mut seen_mask = 0u64;
                for &(c, w) in &picks {
                    assert_eq!(seen_mask & card_bit(c), 0, "PPS picked duplicate card {c} for k={k}");
                    seen_mask |= card_bit(c);
                    assert!((w - 1.0 / k as f64).abs() < 1e-12);
                    weight_sum[c.index()] += w;
                }
            }
            let mut max_err = 0.0f64;
            for (&c, &p) in rem.iter().zip(probs_mix.iter()) {
                let emp = weight_sum[c.index()] / (n_trials as f64);
                max_err = max_err.max((emp - p).abs());
            }
            assert!(
                max_err < 0.002,
                "PPS k={k} empirical probability diverged from exact p(c): max_err={max_err:.5}"
            );
        }
    }

    #[test]
    fn antithetic_pairing_is_marginally_uniform_and_reduces_strength_variance() {
        let sorted = cached_sorted_1326_by_strength();
        let eq_table = cached_preflop_eq_table();
        let mut class_w = [0.0f64; NUM_CLASSES_169];
        for &(c1, c2) in sorted {
            class_w[class169_from_cards(c1, c2)] += 1.0;
        }
        let total_w: f64 = class_w.iter().sum();
        let hand_eq = |h: (Card, Card)| -> f64 {
            let ci = class169_from_cards(h.0, h.1);
            let row = ci * NUM_CLASSES_169;
            (0..NUM_CLASSES_169)
                .map(|cj| class_w[cj] * eq_table.equity[row + cj] as f64)
                .sum::<f64>()
                / total_w
        };

        let n = 5000usize;
        let mut anti_means = Vec::with_capacity(n);
        let mut rand_means = Vec::with_capacity(n);
        let mut rng = SplitMix::new(999);
        for p in 0..n {
            let (ha, hb) = antithetic_lbr_hand_pair(12345, p);
            anti_means.push(0.5 * (hand_eq(ha) + hand_eq(hb)));
            let r1 = sorted[(rng.next_u64() as usize) % NUM_PRIVATE_COMBOS];
            let r2 = sorted[(rng.next_u64() as usize) % NUM_PRIVATE_COMBOS];
            rand_means.push(0.5 * (hand_eq(r1) + hand_eq(r2)));
        }
        let mean_anti = anti_means.iter().sum::<f64>() / n as f64;
        let var_anti = anti_means
            .iter()
            .map(|&x| (x - mean_anti).powi(2))
            .sum::<f64>()
            / (n - 1) as f64;
        let mean_rand = rand_means.iter().sum::<f64>() / n as f64;
        let var_rand = rand_means
            .iter()
            .map(|&x| (x - mean_rand).powi(2))
            .sum::<f64>()
            / (n - 1) as f64;
        assert!(
            (mean_anti - 0.5).abs() < 0.005,
            "antithetic pair mean equity must stay 0.50: {mean_anti:.5}"
        );
        assert!(
            var_anti < var_rand * 0.15,
            "antithetic pairing must drastically cut hand-strength variance: anti={var_anti:.6} vs rand={var_rand:.6}"
        );
    }

    #[test]
    fn ancestral_flop_plus_pps_turn_equals_exact_turn_equity_unbiased() {
        // Verify end-to-end unbiasedness of ancestral Flop sampling + Systematic PPS Turn
        // branching + exact Turn showdown scoring against exact Preflop combo-level equity!
        let lbr_hand = (Card::from_str("As").unwrap(), Card::from_str("Ah").unwrap());
        let h_kk = (Card::from_str("Ks").unwrap(), Card::from_str("Kh").unwrap());
        let h_ak = (Card::from_str("Ad").unwrap(), Card::from_str("Kd").unwrap());
        let mut pre_reach = [0.0f32; NUM_PRIVATE_COMBOS];
        pre_reach[combo_index_1326(h_kk.0, h_kk.1).unwrap()] = 0.65;
        pre_reach[combo_index_1326(h_ak.0, h_ak.1).unwrap()] = 0.35;

        let exact_pre_eq = exact_showdown_equity(lbr_hand, &[], &pre_reach);

        let mut rng = SplitMix::new(777_888);
        let n_trials = 300usize;
        let mut acc = 0.0f64;
        for _ in 0..n_trials {
            let flop = sample_ancestral_flop(lbr_hand, &pre_reach, &mut rng);
            let mut flop_reach = pre_reach;
            condition_reach_on_mask(
                &mut flop_reach,
                card_bit(flop[0]) | card_bit(flop[1]) | card_bit(flop[2]),
            );
            let dead = card_bit(lbr_hand.0)
                | card_bit(lbr_hand.1)
                | card_bit(flop[0])
                | card_bit(flop[1])
                | card_bit(flop[2]);
            let mut rem: Vec<Card> = Card::deck()
                .into_iter()
                .filter(|&c| (card_bit(c) & dead) == 0)
                .collect();
            sort_runout_cards_by_texture(&flop, &mut rem);
            let probs = compute_next_card_probs(&rem, dead, &flop_reach);
            let turns = select_pps_runouts(&rem, &probs, 4, &mut rng);
            let mut trial_eq = 0.0f64;
            for (t, w) in turns {
                let mut turn_reach = flop_reach;
                condition_reach_on_mask(&mut turn_reach, card_bit(t));
                trial_eq += w * exact_showdown_equity(lbr_hand, &[flop[0], flop[1], flop[2], t], &turn_reach);
            }
            acc += trial_eq;
        }
        let est_eq = acc / (n_trials as f64);
        assert!(
            (est_eq - exact_pre_eq).abs() < 0.02,
            "Ancestral Flop + PPS-4 Turn equity must match exact Preflop equity: est={est_eq:.4} vs exact={exact_pre_eq:.4}"
        );
    }

    #[test]
    fn lbr_runs_duplicate_pair_cleanly() {
        let cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        let rep = evaluate_lbr(cfg.clone(), 1, 7, LbrMode::PostflopFcpa, 0).unwrap();
        assert_eq!(rep.hands, 2);
        assert!(rep.lbr_bb_per_100.is_finite());
        let w_sum: f64 = rep.street_weights.iter().sum();
        assert!(
            w_sum > 0.0 && w_sum.is_finite(),
            "RB street_weights sum must be positive and finite, got {w_sum}"
        );
        // Also verify MonteCarloAllInEv reference path runs cleanly.
        let rep_mc = evaluate_lbr_with_options(
            cfg,
            1,
            7,
            LbrOptions {
                mode: LbrMode::PostflopFcpa,
                estimator: LbrEstimator::MonteCarloAllInEv,
                turn_runouts: 1,
                river_runouts: 1,
            },
            0,
        )
        .unwrap();
        assert_eq!(rep_mc.hands, 2);
        assert!(rep_mc.lbr_bb_per_100.is_finite());
    }
}
