//! Phase 3A: Mode B Live Turn Continuous Sizing + Micro-Turn-Lead (`0.12P–0.20P`) Optimizer.
//!
//! Strictly frequency-free Asymmetric Bilevel Minimax Turn Game-Plan Optimizer (`TurnGamePlan`):
//!
//! ```text
//!   T_H* = argmax_{T_H in P_H(ACM-DO)} [ V_H*(T_H, T_V^det+) - kappa_leaf * N_leaves(T_H, T_V^det+) ]
//! ```
//!
//! Key guarantees & design:
//! 1. **Dual-Backend Support (Production Exact 48-River + Neural `turn_end_v7`)**:
//!    - **Exact Backend (`leaf_eval = None`, production Match default for ChipEV, ICM, and Capped Rake)**:
//!      Uses `TurnExactProbeContext` + `TurnProbeLeafEvaluator` (exact 48-river showdown + 4-card
//!      suit-symmetric Control-Variate River continuation) + `probe_turn_node_pure_offensive_exact`
//!      over `[0.12P, 2.50P] U {b_geo,2, b_kink,1, AllIn}` — ZERO neural bias, 100% exact ChipEV/ICM/Rake!
//!    - **Neural Backend (`leaf_eval = Some(eval)` with `BeforeChance(Turn)`, e.g. `turn_end_v7`)**:
//!      Uses `LeafProbeContext` + `probe_node_pure_offensive_lcb` with Phase 2A-2 Kill #5 calibrated
//!      Anti-Goodhart LCB (`lambda_good = 1.5`, exact `0.0` penalty on `AllIn`).
//! 2. **Explicit Micro-Turn-Lead (`0.12P–0.35P` OOP Donk) Discovery**:
//!    When OOP called IP's Flop C-bet (`can_donk == true`), probes `[0.12P, 1.50P] U {b_geo,2, b_kink,1, AllIn}`
//!    in parallel with OOP's facing-IP-bet continuous XR probe, explicitly testing micro-turn-lead
//!    (`0.12P–0.35P`), standard/large turn lead, 2-size lead, and clean `NoDonk` pruning.
//! 3. **Fixed High-Deterrence Villain Grid `T_V^det` + One-Way Add-Only Counter-Check**:
//!    Villain NEVER shrinks (`[0.33, 0.75, 1.50]`, Donk `[0.20, 0.55]`, Pot-anchored raises
//!    `[0.85P, AllIn]`). Whenever Hero's top Turn plan introduces a micro-bet / micro-turn-lead
//!    `<= 0.35P`, Villain's facing-small-bet node is probed over `{1.25P, 2.25P, AllIn}` and any
//!    high-leverage deterrent (`> 8 mPot`) is added add-only to `T_V^det+` before final ranking.
//! 4. **Exact Suit Symmetry & Zero Private-Info Leakage (`Kill #4`)**:
//!    Canonicalizes `(board4, oop_range, ip_range)` preserving unordered Flop `{f0,f1,f2}` + ordered
//!    Turn card `f3`, compresses ranges strictly along exact `G`-orbits (`hero_hand = None`), and
//!    runs strictly FIXED deterministic DCFR+ iterations -> `exact_L1 = xproc_L1 = 0.000000`.

use crate::game_plan::{
    EvaluatedPlanCandidate, FrozenCheckSubgame, allin_menu_eligibility, build_frozen_check_subgame,
    count_eval_terminals,
};
use pokedr_core::acm_do::{RiverProbeNodeState, canonicalize_board_and_ranges};
use pokedr_core::acm_do_leaf::{
    AntiGoodhartConfig, LeafProbeContext, probe_node_pure_offensive_lcb,
    solve_2action_leaf_vnet_probe,
};
use pokedr_core::acm_do_turn::{
    RiverMiniScratch, TurnExactProbeContext, TurnProbeLeafEvaluator,
    build_12_turn_stress_suite, eval_turn_asymmetric_pair_in_continuum_ref,
    eval_turn_public_state_in_continuum_ref, geometric_2street_bet,
    probe_turn_node_pure_offensive_exact, solve_2action_turn_exact_probe,
};
use pokedr_core::isomorphism::suit_permutations_preserving_ranges;
use pokedr_core::terminal_cfv::evaluate_6_cards;
use pokedr_core::{
    ActionAbstraction, ActionKind, BetSizeSpec, Board, Card, ChanceExpansion, ComboWeight,
    DepthLimit, IcmConfig, LeafUtilityCurve, LeafValueEvaluator, NodeLocalCfrSolver, Player,
    PublicNodeKind, PublicState, RaisePolicy, RaiseSizeSpec, RakeConfig, RangeSpec,
    RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, Street, StreetTemplate, TreeBuilder,
    TreeTemplate,
};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Configuration for the online Mode B Turn Game-Plan Optimizer (`Pass 1`).
#[derive(Debug, Clone, Copy)]
pub struct TurnGamePlanConfig {
    /// Target combo count per player for Pass 1 orbit-preserving Turn compression (`28`).
    pub scout_target_combos: usize,
    /// Fixed deterministic DCFR+ iterations for Pass 1 candidate evaluation (`14`).
    /// Must stay strictly fixed (never wall-clock bounded!) for bit-exact suit & xproc parity.
    pub scout_iterations: u32,
    /// Complexity penalty per Turn leaf (`pot` fraction units, default `0.0010` = `1.0 mPot/leaf`).
    pub kappa_leaf: f32,
    /// Maximum raises per Turn street (`2` live; `1` when matching a 1-raise Oracle).
    pub max_raises: u8,
    /// Optional explicit raise cap for candidate evaluation (`None` = fast online scouting
    /// capped at `max_raises.min(1)`; `Some(r)` = offline Critic training label evaluation at
    /// `r.min(max_raises)`, e.g. `Some(2)` for true 2-raise Turn Critic supervision!).
    pub eval_max_raises: Option<u8>,
}

impl Default for TurnGamePlanConfig {
    fn default() -> Self {
        Self {
            scout_target_combos: 28,
            scout_iterations: 20,
            kappa_leaf: 0.00025,
            // Hardening H1: unlock Turn 3-betting (`max_raises = 2`) in Pass-2 live trees while
            // keeping online scouting fast (`eval_max_raises = None` -> `1`), and allowing offline
            // Critic label generation (`sizing_prior.rs`) to set `eval_max_raises = Some(2)`.
            max_raises: 2,
            eval_max_raises: None,
        }
    }
}

/// Complete, human-readable Turn Game Plan selected at the Turn street root.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnGamePlan {
    pub name: String,
    pub hero: Player,
    /// Hero's Turn first-bet sizes (or OOP Turn donk / micro-lead sizes when `hero == Oop && can_donk`).
    /// Empty `vec![]` explicitly prunes OOP Turn donking (`Check` only!).
    pub hero_turn_bets: Vec<BetSizeSpec>,
    pub hero_apply_on_donk: bool,
    /// Hero's Turn raise sizes (`PotFraction` / `AllIn`).
    pub hero_turn_raises: Vec<RaiseSizeSpec>,
    pub hero_max_raises: u8,
    /// Fixed high-deterrence Villain Turn first-bet sizes (NEVER pruned!).
    pub villain_turn_bets: Vec<BetSizeSpec>,
    /// Fixed high-deterrence Villain Turn OOP donk sizes (includes `0.20P` micro-lead!).
    pub villain_donk_bets: Vec<BetSizeSpec>,
    /// Fixed high-deterrence Villain Turn raise sizes (NEVER pruned; add-only `+V` on micro-bets!).
    pub villain_turn_raises: Vec<RaiseSizeSpec>,
    pub villain_max_raises: u8,
    /// Pass 1 diagnostic telemetry.
    pub scout_hero_ev_pot: f32,
    pub scout_leaves: usize,
    pub scout_score: f32,
    pub scout_ms: f64,
    /// Full leaderboard of evaluated candidates `(name, ev_pot, leaves, score)` sorted desc.
    pub candidate_scores: Vec<(String, f32, usize, f32)>,
}

impl TurnGamePlan {
    /// Apply this Turn Game Plan to a `TreeBuilder` (asymmetric Hero plan vs fixed high-deterrence
    /// Villain grid), optionally snap-replacing Villain's observed first Turn bet.
    pub fn apply_to_tree_builder(
        &self,
        tb: TreeBuilder,
        spr: f32,
        observed_villain_bet: Option<(f32, bool)>,
    ) -> TreeBuilder {
        self.apply_to_tree_builder_with_min_raises(tb, spr, observed_villain_bet, 0)
    }

    pub fn apply_to_tree_builder_with_min_raises(
        &self,
        tb: TreeBuilder,
        spr: f32,
        observed_villain_bet: Option<(f32, bool)>,
        min_max_raises: u8,
    ) -> TreeBuilder {
        self.apply_to_tree_builder_with_observed(
            tb,
            spr,
            None,
            observed_villain_bet,
            None,
            min_max_raises,
        )
    }

    /// Apply this Turn Game Plan ensuring both Hero and Villain `max_raises >= min_max_raises`
    /// and cleanly MDF snap-replacing any externally observed off-grid Turn bet/raise so
    /// `forced_path` never creates a low-reach twin ghost branch.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_to_tree_builder_with_observed(
        &self,
        mut tb: TreeBuilder,
        spr: f32,
        observed_hero_bet: Option<(f32, bool)>,
        observed_villain_bet: Option<(f32, bool)>,
        observed_villain_raise_frac: Option<f32>,
        min_max_raises: u8,
    ) -> TreeBuilder {
        let vil = self.hero.other();

        // 1. Hero's Turn Game Plan
        let mut hero_bets = self.hero_turn_bets.clone();
        let mut hero_on_donk = self.hero_apply_on_donk;
        if let Some((f_obs, is_donk)) = observed_hero_bet {
            if f_obs > 0.04 {
                if hero_bets.is_empty() {
                    if is_donk == hero_on_donk {
                        hero_bets.push(BetSizeSpec::PotFraction(f_obs));
                    }
                } else if is_donk == hero_on_donk {
                    snap_replace_mdf_ex(&mut hero_bets, f_obs, spr, f32::INFINITY);
                } else {
                    hero_on_donk = is_donk;
                    snap_replace_mdf_ex(&mut hero_bets, f_obs, spr, f32::INFINITY);
                }
            }
        }
        tb = tb
            .with_player_street_bets(Street::Turn, self.hero, hero_bets, hero_on_donk)
            .with_player_street_raises(Street::Turn, self.hero, self.hero_turn_raises.clone())
            .with_player_street_max_raises(
                Street::Turn,
                self.hero,
                self.hero_max_raises.max(min_max_raises),
            );

        // 2. Villain's fixed high-deterrence Turn grid (NEVER shrunk!)
        let mut vil_bets = self.villain_turn_bets.clone();
        let mut vil_donks = self.villain_donk_bets.clone();
        if let Some((f_obs, is_donk)) = observed_villain_bet {
            let target_vec = if is_donk && !vil_donks.is_empty() {
                &mut vil_donks
            } else {
                &mut vil_bets
            };
            snap_replace_mdf_ex(target_vec, f_obs, spr, 0.45);
        }
        if vil == Player::Oop && !vil_donks.is_empty() {
            // Order matters: `.rev().find(...)` checks `vil_bets` (apply_on_donk=false) first,
            // falling through to `vil_donks` (apply_on_donk=true) whenever `can_donk == true`.
            tb = tb.with_player_street_bets(Street::Turn, vil, vil_donks, true);
            tb = tb.with_player_street_bets(Street::Turn, vil, vil_bets, false);
        } else {
            tb = tb.with_player_street_bets(Street::Turn, vil, vil_bets, false);
        }
        let mut vil_raises = self.villain_turn_raises.clone();
        if let Some(r_obs) = observed_villain_raise_frac {
            snap_replace_raise(&mut vil_raises, r_obs);
        }
        tb = tb
            .with_player_street_raises(Street::Turn, vil, vil_raises)
            .with_player_street_max_raises(
                Street::Turn,
                vil,
                self.villain_max_raises.max(min_max_raises),
            );
        tb
    }
}

fn snap_replace_mdf_ex(bets: &mut [BetSizeSpec], f_obs: f32, spr: f32, max_log_diff: f32) {
    if f_obs <= 0.04 || bets.is_empty() {
        return;
    }
    let mdf_obs = 1.0 / (1.0 + f_obs);
    let mut best_idx = 0usize;
    let mut best_mdf_diff = f32::INFINITY;
    let mut best_log_diff = f32::INFINITY;
    for (idx, b) in bets.iter().enumerate() {
        let bf = bet_spec_eff_frac(*b, spr);
        let dm = (1.0 / (1.0 + bf.max(0.04)) - mdf_obs).abs();
        if dm < best_mdf_diff {
            best_mdf_diff = dm;
            best_log_diff = (bf.max(0.04) / f_obs).ln().abs();
            best_idx = idx;
        }
    }
    if best_log_diff > 0.02
        && best_log_diff < max_log_diff
        && !matches!(bets[best_idx], BetSizeSpec::AllIn)
    {
        bets[best_idx] = BetSizeSpec::PotFraction(f_obs);
    }
}

fn snap_replace_raise(raises: &mut [RaiseSizeSpec], r_obs: f32) {
    if r_obs <= 0.10 || raises.is_empty() {
        return;
    }
    let mut best_idx: Option<usize> = None;
    let mut best_log_diff = f32::INFINITY;
    for (idx, r) in raises.iter().enumerate() {
        if let RaiseSizeSpec::PotFraction(rf) = *r {
            let d = (rf.max(0.10) / r_obs).ln().abs();
            if d < best_log_diff {
                best_log_diff = d;
                best_idx = Some(idx);
            }
        }
    }
    if let Some(idx) = best_idx {
        if best_log_diff > 0.02 && best_log_diff < 0.25 {
            raises[idx] = RaiseSizeSpec::PotFraction(r_obs);
        }
    }
}

/// Exact public suit-symmetry subgroup `G` fixing BOTH the 4-card Turn board (unordered Flop set
/// `{f0,f1,f2}` AND ordered Turn card `f3`) AND both player ranges.
fn turn_board_and_range_symmetry_group(
    board: &Board,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
) -> Vec<pokedr_core::isomorphism::SuitPermutation> {
    let bcards = board.cards();
    debug_assert_eq!(bcards.len(), 4);
    let mut f_sorted = [bcards[0], bcards[1], bcards[2]];
    f_sorted.sort_unstable();
    let t_card = bcards[3];
    suit_permutations_preserving_ranges(oop_range, ip_range)
        .into_iter()
        .filter(|perm| {
            let mut mf = [
                perm.apply_card(bcards[0]),
                perm.apply_card(bcards[1]),
                perm.apply_card(bcards[2]),
            ];
            mf.sort_unstable();
            mf == f_sorted && perm.apply_card(t_card) == t_card
        })
        .collect()
}

/// Fast `< 0.05ms`, strictly `G`-invariant 6-card Turn hand tier & continuous strength score.
/// Tiers:
/// - `3`: Strong Made (Two Pair, Trips/Set, Straight, Flush, Full House, Quads)
/// - `2`: One Pair (Overpair / Top Pair / Middle / Underpair; excludes pure board-pair air!)
/// - `1`: Strong Draw (4-card Flush Draw or >= 6-out Straight Draw on Turn)
/// - `0`: High Card / Gutshot / Air
fn turn_combo_tier_and_score(board: &[Card; 4], c1: Card, c2: Card) -> (u8, u64) {
    let cards = [board[0], board[1], board[2], board[3], c1, c2];
    let mut r_cnt = [0u8; 13];
    let mut s_cnt = [0u8; 4];
    let mut r_mask = 0u16;
    for c in cards {
        r_cnt[c.rank as usize] += 1;
        s_cnt[c.suit as usize] += 1;
        r_mask |= 1u16 << (c.rank as usize);
    }
    let mut b_rcnt = [0u8; 13];
    let mut b_scnt = [0u8; 4];
    let mut b_max_rank = 0u8;
    for c in board {
        b_rcnt[c.rank as usize] += 1;
        b_scnt[c.suit as usize] += 1;
        b_max_rank = b_max_rank.max(c.rank as u8);
    }
    let board_paired = b_rcnt.iter().any(|&x| x >= 2);
    let board_two_pair = b_rcnt.iter().filter(|&&x| x >= 2).count() >= 2;
    let board_trips = b_rcnt.iter().any(|&x| x >= 3);
    let board_quads = b_rcnt.iter().any(|&x| x >= 4);

    let has_flush = s_cnt.iter().any(|&x| x >= 5);
    let has_straight_mask = |m: u16| -> bool {
        let wm = if (m & (1u16 << 12)) != 0 {
            (m << 1) | 1
        } else {
            m << 1
        };
        for hi in 4..=13 {
            let win = 0x1Fu16 << (hi - 4);
            if (wm & win) == win {
                return true;
            }
        }
        false
    };
    let has_straight = has_straight_mask(r_mask);

    // 4-card Flush Draw (excluding pure 4-flush board where neither hole card has that suit)
    let has_fd = !has_flush
        && (0..4).any(|s| {
            s_cnt[s] == 4
                && (b_scnt[s] < 4 || c1.suit as usize == s || c2.suit as usize == s)
        });
    // Exact Turn straight-draw rank outs (number of distinct river ranks completing a straight)
    let mut str_rank_outs = 0u8;
    if !has_straight {
        for r in 0..13 {
            if (r_mask & (1u16 << r)) == 0 && has_straight_mask(r_mask | (1u16 << r)) {
                str_rank_outs += 1;
            }
        }
    }
    let has_oesd = str_rank_outs >= 2; // >= 8 outs (or 6+ non-flush outs)

    let quads = r_cnt.iter().any(|&x| x >= 4);
    let trips = r_cnt.iter().any(|&x| x == 3);
    let n_pairs = r_cnt.iter().filter(|&&x| x == 2).count();
    let hole_paired_board = b_rcnt[c1.rank as usize] > 0 || b_rcnt[c2.rank as usize] > 0;
    let is_pocket_pair = c1.rank == c2.rank;

    let exact_rank = evaluate_6_cards(cards);
    let draw_bonus = (if has_fd { 40u64 } else { 0 }) + (str_rank_outs as u64) * 15;

    let tier: u8 = if has_flush || has_straight || (quads && !board_quads) {
        3
    } else if trips && (!board_trips || is_pocket_pair || hole_paired_board) {
        // Full house / set / trips improved by hole cards
        if !board_trips || n_pairs >= 1 {
            3
        } else {
            2
        }
    } else if n_pairs >= 2 && (!board_two_pair || is_pocket_pair || hole_paired_board) {
        // Real two pair (not pure board double-pair with unimproved air)
        if board_paired && !is_pocket_pair && !hole_paired_board {
            // Pure board pair only
            if has_fd || has_oesd { 1 } else { 0 }
        } else {
            3
        }
    } else if (n_pairs >= 1 && !board_paired)
        || (board_paired && (is_pocket_pair || hole_paired_board))
    {
        2
    } else if has_fd || has_oesd {
        1
    } else {
        0
    };

    // Combine exact 6-card rank with draw bonus (higher score = stronger)
    let score = (exact_rank << 8) | draw_bonus.min(255);
    let _ = b_max_rank;
    (tier, score)
}

#[inline]
fn canonical_pair_u16(a: Card, b: Card) -> u16 {
    let ia = a.index() as u16;
    let ib = b.index() as u16;
    if ia < ib {
        (ia << 6) | ib
    } else {
        (ib << 6) | ia
    }
}

/// Strictly `G`-orbit-preserving, tier-stratified, mass-conserving 4-card Turn range compression.
///
/// Guarantees:
/// 1. `hero_hand = None` (100% public-information only).
/// 2. Every public suit permutation `perm in G` fixing the 4-card Turn board & both ranges
///    preserves the compressed ranges BIT-EXACTLY (`exact_L1 = xproc_L1 = 0.000000`).
/// 3. Total probability mass AND per-tier mass (Strong Made / One Pair / Strong Draw / Air)
///    are conserved to floating-point precision.
pub fn compress_turn_ranges_orbit_preserving(
    board: &Board,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    target_k: usize,
) -> (RangeSpec, RangeSpec) {
    let bcards = board.cards();
    if bcards.len() != 4 || target_k == 0 {
        return (oop_range.clone(), ip_range.clone());
    }
    let b4 = [bcards[0], bcards[1], bcards[2], bcards[3]];
    let group = turn_board_and_range_symmetry_group(board, oop_range, ip_range);

    let compress_one = |range: &RangeSpec| -> RangeSpec {
        let live: Vec<ComboWeight> = range
            .combos()
            .iter()
            .copied()
            .filter(|cw| {
                cw.weight > 0.0 && !board.contains(cw.first) && !board.contains(cw.second)
            })
            .collect();
        if live.len() <= target_k {
            return RangeSpec::new(live).unwrap_or_else(|_| range.clone());
        }

        let mut orbits_map: BTreeMap<u16, Vec<ComboWeight>> = BTreeMap::new();
        for cw in live {
            let mut canon = canonical_pair_u16(cw.first, cw.second);
            for perm in &group {
                let m = canonical_pair_u16(perm.apply_card(cw.first), perm.apply_card(cw.second));
                if m < canon {
                    canon = m;
                }
            }
            orbits_map.entry(canon).or_default().push(cw);
        }

        struct Orbit {
            canon: u16,
            score: u64,
            total_w: f32,
            combos: Vec<ComboWeight>,
        }

        let mut by_tier: [Vec<Orbit>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut tier_mass = [0.0f64; 4];
        let mut tier_combos = [0usize; 4];
        for (canon, mut combos) in orbits_map {
            combos.sort_by_key(|c| canonical_pair_u16(c.first, c.second));
            let rep = combos[0];
            let (tier, score) = turn_combo_tier_and_score(&b4, rep.first, rep.second);
            let total_w: f32 = combos.iter().map(|c| c.weight).sum();
            let ti = (tier as usize).min(3);
            tier_mass[ti] += total_w as f64;
            tier_combos[ti] += combos.len();
            by_tier[ti].push(Orbit {
                canon,
                score,
                total_w,
                combos,
            });
        }

        for t in &mut by_tier {
            t.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.canon.cmp(&b.canon)));
        }

        let tot_mass: f64 = tier_mass.iter().sum::<f64>().max(1e-12);
        let mut tier_budget = [0usize; 4];
        let floor_scale = (target_k as f64 / 96.0).clamp(0.25, 1.0);
        for ti in 0..4 {
            if tier_combos[ti] == 0 {
                continue;
            }
            let min_floor = match ti {
                3 => (16.0 * floor_scale).round() as usize,
                1 => (12.0 * floor_scale).round() as usize,
                2 => (20.0 * floor_scale).round() as usize,
                _ => (12.0 * floor_scale).round() as usize,
            }
            .max(4);
            let prop = ((tier_mass[ti] / tot_mass) * target_k as f64).round() as usize;
            tier_budget[ti] = prop.max(min_floor).min(tier_combos[ti]);
        }
        let trim_floor = 4usize.min(target_k / 4);
        while tier_budget.iter().sum::<usize>() > target_k {
            if let Some((ti, _)) = tier_budget
                .iter()
                .enumerate()
                .filter(|&(i, &b)| b > trim_floor && tier_combos[i] > trim_floor)
                .max_by_key(|&(_, &b)| b)
            {
                tier_budget[ti] -= 1;
            } else {
                break;
            }
        }

        let mut out_combos: Vec<ComboWeight> = Vec::with_capacity(target_k + 16);
        for ti in 0..4 {
            let orbits = &by_tier[ti];
            if orbits.is_empty() {
                continue;
            }
            if tier_combos[ti] <= tier_budget[ti] {
                for o in orbits {
                    out_combos.extend_from_slice(&o.combos);
                }
                continue;
            }
            let avg_orbit_sz = (tier_combos[ti] as f64 / orbits.len() as f64).max(1.0);
            let n_bins = ((tier_budget[ti] as f64 / avg_orbit_sz).round() as usize)
                .max(1)
                .min(orbits.len());

            let mut cum = 0.0f64;
            let bin_mass = tier_mass[ti] / n_bins as f64;
            let mut start = 0usize;
            for b in 0..n_bins {
                let target_end = if b + 1 == n_bins {
                    f64::INFINITY
                } else {
                    (b + 1) as f64 * bin_mass
                };
                let mut end = start;
                let mut chunk_w = 0.0f64;
                let remaining_bins = n_bins - 1 - b;
                let max_end = orbits.len().saturating_sub(remaining_bins);
                while end < max_end {
                    let ow = orbits[end].total_w as f64;
                    if end > start && cum + ow * 0.5 > target_end {
                        break;
                    }
                    cum += ow;
                    chunk_w += ow;
                    end += 1;
                }
                if end == start && start < orbits.len() {
                    chunk_w += orbits[start].total_w as f64;
                    cum += orbits[start].total_w as f64;
                    end = start + 1;
                }
                if start >= end {
                    break;
                }
                let mid = chunk_w * 0.5;
                let mut run = 0.0f64;
                let mut rep_idx = start;
                for idx in start..end {
                    run += orbits[idx].total_w as f64;
                    if run >= mid {
                        rep_idx = idx;
                        break;
                    }
                }
                let rep = &orbits[rep_idx];
                let scale = if rep.total_w > 1e-12 {
                    (chunk_w / rep.total_w as f64) as f32
                } else {
                    1.0
                };
                for cw in &rep.combos {
                    out_combos.push(ComboWeight {
                        first: cw.first,
                        second: cw.second,
                        weight: cw.weight * scale,
                    });
                }
                start = end;
            }
        }
        out_combos.sort_by_key(|c| canonical_pair_u16(c.first, c.second));
        RangeSpec::new(out_combos).unwrap_or_else(|_| range.clone())
    };

    (compress_one(oop_range), compress_one(ip_range))
}

/// Fixed High-Deterrence Villain Turn Grid `T_V^det` (NEVER pruned!).
/// Includes `[0.20, 0.55]` Villain Turn Donk sizes when `hero == Ip && can_donk` so IP
/// properly defends against Villain micro-turn-leads as well!
pub fn turn_villain_deterrence_grid(
    spr: f32,
    hero: Player,
    can_donk: bool,
) -> (Vec<BetSizeSpec>, Vec<BetSizeSpec>, Vec<RaiseSizeSpec>, u8) {
    let vil_bets = if spr <= 1.8 {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::AllIn,
        ]
    } else if spr <= 3.6 {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.50),
            BetSizeSpec::AllIn,
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.50),
        ]
    };
    let vil_donks = if hero == Player::Ip && can_donk {
        vec![
            BetSizeSpec::PotFraction(0.20),
            BetSizeSpec::PotFraction(0.55),
        ]
    } else {
        Vec::new()
    };
    let vil_raises = if spr <= 5.5 {
        vec![RaiseSizeSpec::PotFraction(0.85), RaiseSizeSpec::AllIn]
    } else {
        vec![RaiseSizeSpec::PotFraction(0.85)]
    };
    (vil_bets, vil_donks, vil_raises, 2)
}

#[derive(Debug, Clone)]
struct TurnCandidateSpec {
    name: String,
    hero_bets: Vec<BetSizeSpec>,
    hero_apply_on_donk: bool,
    hero_raises: Vec<RaiseSizeSpec>,
    hero_max_raises: u8,
}

fn bet_spec_eff_frac(b: BetSizeSpec, spr: f32) -> f32 {
    match b {
        BetSizeSpec::PotFraction(f) => f.max(0.04),
        BetSizeSpec::AllIn => spr.max(0.04),
        BetSizeSpec::Geometric {
            max_pot_fraction, ..
        } => max_pot_fraction.min(spr).max(0.04),
    }
}

fn raise_spec_eff_frac(r: RaiseSizeSpec, spr: f32) -> f32 {
    match r {
        RaiseSizeSpec::PotFraction(f) | RaiseSizeSpec::StreetPotFraction(f) => f.max(0.10),
        RaiseSizeSpec::PreviousBetMultiplier(m) => (m * 0.5).max(0.25),
        RaiseSizeSpec::AllIn => spr.max(0.25),
        RaiseSizeSpec::Geometric {
            max_pot_fraction, ..
        } => max_pot_fraction.min(spr).max(0.25),
    }
}

fn bet_spec_log_dist(a: BetSizeSpec, b: BetSizeSpec, spr: f32) -> f32 {
    if matches!(a, BetSizeSpec::AllIn) && matches!(b, BetSizeSpec::AllIn) {
        return 0.0;
    }
    let fa = bet_spec_eff_frac(a, spr);
    let fb = bet_spec_eff_frac(b, spr);
    ((1.0 + fa) / (1.0 + fb)).ln().abs()
}

fn raise_spec_log_dist(a: RaiseSizeSpec, b: RaiseSizeSpec, spr: f32) -> f32 {
    if matches!(a, RaiseSizeSpec::AllIn) && matches!(b, RaiseSizeSpec::AllIn) {
        return 0.0;
    }
    let fa = raise_spec_eff_frac(a, spr);
    let fb = raise_spec_eff_frac(b, spr);
    ((1.0 + fa) / (1.0 + fb)).ln().abs()
}

fn fmt_bet_spec(b: BetSizeSpec) -> String {
    match b {
        BetSizeSpec::AllIn => "AI".to_string(),
        BetSizeSpec::PotFraction(f) => format!("{f:.2}"),
        BetSizeSpec::Geometric { .. } => "Geo".to_string(),
    }
}

fn fmt_raise_spec(r: RaiseSizeSpec) -> String {
    match r {
        RaiseSizeSpec::AllIn => "AI".to_string(),
        RaiseSizeSpec::PotFraction(f) | RaiseSizeSpec::StreetPotFraction(f) => format!("{f:.2}"),
        RaiseSizeSpec::PreviousBetMultiplier(m) => format!("{m:.1}x"),
        RaiseSizeSpec::Geometric { .. } => "Geo".to_string(),
    }
}

fn action_to_bet_spec(act: ActionKind, pot: u32, stack: u32) -> Option<BetSizeSpec> {
    match act {
        ActionKind::AllIn { .. } => Some(BetSizeSpec::AllIn),
        ActionKind::Bet { amount } => {
            if amount >= stack {
                Some(BetSizeSpec::AllIn)
            } else {
                Some(BetSizeSpec::PotFraction(
                    (amount as f32 / pot.max(1) as f32).max(0.05),
                ))
            }
        }
        _ => None,
    }
}

fn action_to_raise_spec(act: ActionKind, st: &PublicState) -> Option<RaiseSizeSpec> {
    let (ac, oc, a_stack) = match st.player {
        Player::Oop => (st.oop_street_commit, st.ip_street_commit, st.oop_stack),
        Player::Ip => (st.ip_street_commit, st.oop_street_commit, st.ip_stack),
    };
    match act {
        ActionKind::AllIn { .. } => Some(RaiseSizeSpec::AllIn),
        ActionKind::Raise { to } => {
            if to >= ac + a_stack {
                Some(RaiseSizeSpec::AllIn)
            } else {
                let to_call = oc.saturating_sub(ac);
                let pot_ref = (st.pot + to_call).max(1) as f32;
                let extra = to.saturating_sub(oc) as f32;
                Some(RaiseSizeSpec::PotFraction((extra / pot_ref).clamp(0.45, 2.50)))
            }
        }
        _ => None,
    }
}

fn canonicalize_bet_list(mut bets: Vec<BetSizeSpec>, spr: f32) -> Vec<BetSizeSpec> {
    bets.sort_by(|a, b| {
        let a_ai = matches!(a, BetSizeSpec::AllIn);
        let b_ai = matches!(b, BetSizeSpec::AllIn);
        a_ai.cmp(&b_ai)
            .then_with(|| bet_spec_eff_frac(*a, spr).total_cmp(&bet_spec_eff_frac(*b, spr)))
    });
    let mut out: Vec<BetSizeSpec> = Vec::with_capacity(bets.len());
    for b in bets {
        if !out.iter().any(|&e| bet_spec_log_dist(e, b, spr) < 0.08) {
            out.push(b);
        }
    }
    out
}

fn canonicalize_raise_list(mut raises: Vec<RaiseSizeSpec>, spr: f32) -> Vec<RaiseSizeSpec> {
    raises.sort_by(|a, b| {
        let a_ai = matches!(a, RaiseSizeSpec::AllIn);
        let b_ai = matches!(b, RaiseSizeSpec::AllIn);
        a_ai.cmp(&b_ai)
            .then_with(|| raise_spec_eff_frac(*a, spr).total_cmp(&raise_spec_eff_frac(*b, spr)))
    });
    let mut out: Vec<RaiseSizeSpec> = Vec::with_capacity(raises.len());
    for r in raises {
        if !out.iter().any(|&e| raise_spec_log_dist(e, r, spr) < 0.12) {
            out.push(r);
        }
    }
    out
}

#[inline]
fn has_small_turn_bet(bets: &[BetSizeSpec]) -> bool {
    // Hardening H1: extend +V counter-raise deterrence to <= 0.50P Turn bets.
    bets.iter()
        .any(|b| matches!(*b, BetSizeSpec::PotFraction(f) if f <= 0.50))
}

fn base_turn_scout_template(spr: f32, min_bet: u32) -> TreeTemplate {
    TreeTemplate {
        action_abstraction: ActionAbstraction {
            min_bet,
            flop: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                donk_bet_sizes: Vec::new(),
            },
            turn: StreetTemplate {
                first_bet_sizes: vec![
                    BetSizeSpec::PotFraction(0.50),
                    BetSizeSpec::PotFraction(1.25),
                ],
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.20)],
            },
            river: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
                donk_bet_sizes: Vec::new(),
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: vec![RaiseSizeSpec::PotFraction(0.85)],
                max_raises_per_street: 1,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: if spr <= 3.5 { 1.5 } else { 0.8 },
                force_all_in_threshold: 0.18,
                merging_threshold: 0.12,
            },
        },
        chance_expansion: ChanceExpansion::Isomorphic,
    }
}

enum TurnScoutBackend {
    Exact {
        ctx: Arc<TurnExactProbeContext>,
        eval: Arc<dyn LeafValueEvaluator>,
        scout_max_raises: u8,
    },
    Neural {
        ctx: LeafProbeContext,
        eval: Arc<dyn LeafValueEvaluator>,
        ag_bet: AntiGoodhartConfig,
        ag_donk: AntiGoodhartConfig,
        ag_raise: AntiGoodhartConfig,
    },
}

impl TurnScoutBackend {
    fn leaf_eval(&self) -> Arc<dyn LeafValueEvaluator> {
        match self {
            Self::Exact { eval, .. } => Arc::clone(eval),
            Self::Neural { eval, .. } => Arc::clone(eval),
        }
    }

    fn is_neural(&self) -> bool {
        matches!(self, Self::Neural { .. })
    }

    fn probe_bet_or_donk(
        &self,
        solver: &NodeLocalCfrSolver,
        nid: usize,
        min_bet: u32,
        is_donk: bool,
        allow_allin: bool,
    ) -> Result<Vec<(f32, ActionKind, f32)>, String> {
        match self {
            Self::Exact {
                ctx,
                scout_max_raises,
                ..
            } => probe_turn_node_pure_offensive_exact(
                ctx,
                solver,
                nid,
                min_bet,
                *scout_max_raises,
                0.12,
                if is_donk { 1.50 } else { 2.50 },
                if is_donk { 0.20 } else { 0.22 },
                if is_donk { 5 } else { 6 },
                allow_allin,
                6,
            ),
            Self::Neural {
                ctx,
                ag_bet,
                ag_donk,
                ..
            } => {
                let cfg = if is_donk { ag_donk } else { ag_bet };
                let (scores, _, _) =
                    probe_node_pure_offensive_lcb(ctx, solver, nid, min_bet, cfg)?;
                Ok(scores
                    .into_iter()
                    .map(|(xi, act, sc)| (xi, act, sc.g_lcb))
                    .collect())
            }
        }
    }

    fn probe_raise(
        &self,
        solver: &NodeLocalCfrSolver,
        nid: usize,
        min_bet: u32,
        allow_allin: bool,
    ) -> Result<Vec<(f32, ActionKind, f32)>, String> {
        match self {
            Self::Exact {
                ctx,
                scout_max_raises,
                ..
            } => probe_turn_node_pure_offensive_exact(
                ctx,
                solver,
                nid,
                min_bet,
                *scout_max_raises,
                0.45,
                1.75,
                0.19,
                4,
                allow_allin,
                6,
            ),
            Self::Neural { ctx, ag_raise, .. } => {
                let (scores, _, _) =
                    probe_node_pure_offensive_lcb(ctx, solver, nid, min_bet, ag_raise)?;
                Ok(scores
                    .into_iter()
                    .map(|(xi, act, sc)| (xi, act, sc.g_lcb))
                    .collect())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_single_counter_raise(
        &self,
        pnode_st: RiverProbeNodeState,
        r_vil: &[f32],
        r_hero: &[f32],
        v_base: &[f32],
        act: ActionKind,
    ) -> Result<f32, String> {
        match self {
            Self::Exact { ctx, .. } => {
                let mut scratch = RiverMiniScratch::new(ctx.n_oop, ctx.n_ip);
                Ok(solve_2action_turn_exact_probe(
                    ctx,
                    pnode_st,
                    r_vil,
                    r_hero,
                    v_base,
                    act,
                    6,
                    &mut scratch,
                ))
            }
            Self::Neural { ctx, ag_raise, .. } => {
                let sc = solve_2action_leaf_vnet_probe(
                    ctx, pnode_st, r_vil, r_hero, v_base, act, ag_raise,
                )?;
                Ok(sc.g_lcb)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_and_solve_turn_candidate(
    pub_state: &PublicState,
    comp_oop: &RangeSpec,
    comp_ip: &RangeSpec,
    tmpl: &TreeTemplate,
    spr: f32,
    hero: Player,
    cand: &TurnCandidateSpec,
    vil_bets: &[BetSizeSpec],
    vil_donks: &[BetSizeSpec],
    vil_raises: &[RaiseSizeSpec],
    scout_max_raises: u8,
    scout_iterations: u32,
    pot_scale: f32,
    kappa_leaf: f32,
    is_neural: bool,
    leaf_eval: Arc<dyn LeafValueEvaluator>,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    frozen_sub: Option<&FrozenCheckSubgame>,
) -> Result<(NodeLocalCfrSolver, f32, usize, f32), String> {
    let (eff_state, eff_oop, eff_ip, eff_vil_bets, eff_vil_donks, eff_leaf_eval, eff_iters) =
        if let Some(fsub) = frozen_sub {
            let vb: &[BetSizeSpec] = if fsub.prune_vil_bets { &[] } else { vil_bets };
            let vd: &[BetSizeSpec] = if fsub.prune_vil_bets { &[] } else { vil_donks };
            (
                &fsub.sub_state,
                &fsub.sub_oop,
                &fsub.sub_ip,
                vb,
                vd,
                Arc::clone(&fsub.leaf_eval),
                scout_iterations.max(fsub.min_scout_iters),
            )
        } else {
            let it = if icm.is_some() {
                scout_iterations.max(36)
            } else {
                scout_iterations
            };
            (
                pub_state,
                comp_oop,
                comp_ip,
                vil_bets,
                vil_donks,
                leaf_eval,
                it,
            )
        };
    let plan_stub = TurnGamePlan {
        name: cand.name.clone(),
        hero,
        hero_turn_bets: cand.hero_bets.clone(),
        hero_apply_on_donk: cand.hero_apply_on_donk,
        hero_turn_raises: cand.hero_raises.clone(),
        hero_max_raises: scout_max_raises,
        villain_turn_bets: eff_vil_bets.to_vec(),
        villain_donk_bets: eff_vil_donks.to_vec(),
        villain_turn_raises: vil_raises.to_vec(),
        villain_max_raises: scout_max_raises,
        scout_hero_ev_pot: 0.0,
        scout_leaves: 0,
        scout_score: 0.0,
        scout_ms: 0.0,
        candidate_scores: Vec::new(),
    };
    let tb = TreeBuilder::new(tmpl.clone())
        .map_err(|e| format!("TreeBuilder::new failed in turn_game_plan: {e:?}"))?;
    let tb = plan_stub.apply_to_tree_builder(tb, spr, None);
    let tree = tb
        .build_from_state(
            eff_state.clone(),
            eff_oop.clone(),
            eff_ip.clone(),
            DepthLimit::BeforeChance(Street::Turn),
        )
        .map_err(|e| format!("build_from_state failed in turn_game_plan: {e:?}"))?;
    // Honest evaluation terminal count: count BOTH `TerminalReason::Leaf` AND `TerminalReason::AllIn`
    // so `1S(AI)` receives no free discount and dead `2S(x, AI)` / `3S(x, y, AI)` branches pay
    // strictly higher complexity cost!
    let n_leaves = count_eval_terminals(&tree) + frozen_sub.map_or(0, |f| f.extra_terminals);
    let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
        tree,
        eff_oop.clone(),
        eff_ip.clone(),
        Some(eff_leaf_eval),
    )?;
    if let Some(icm_cfg) = icm {
        solver.set_icm(icm_cfg.clone())?;
    } else if rake.is_raked() {
        solver.set_rake(rake)?;
    }
    solver.run_with_progress(
        RealCfrConfig {
            iterations: eff_iters,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 3.5,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        },
        |_| {},
    )?;
    let hero_ev = solver.raw_player_strategy_ev_at_root(hero)?;
    let raw_sub_ev_pot = hero_ev / pot_scale;
    let hero_ev_pot = if let Some(fsub) = frozen_sub {
        if fsub.p_reach < 0.9999 {
            fsub.ref_root_ev_pot + fsub.p_reach * (raw_sub_ev_pot - fsub.ref_sub_ev_pot)
        } else {
            raw_sub_ev_pot
        }
    } else {
        raw_sub_ev_pot
    };
    // Only apply gentle Astra overbet LCB regularization beyond 1.5P when using a neural leaf VNet
    // (Exact 48-river Turn Control-Variate has ZERO neural Goodhart error!).
    let overbet_lcb_pen = if is_neural {
        let max_non_ai = cand
            .hero_bets
            .iter()
            .filter_map(|b| match *b {
                BetSizeSpec::PotFraction(f) => Some(f),
                _ => None,
            })
            .fold(0.0f32, f32::max);
        0.0010 * (max_non_ai - 1.5).max(0.0)
    } else {
        0.0
    };
    let score = hero_ev_pot - kappa_leaf * (n_leaves as f32) - overbet_lcb_pen;
    Ok((solver, hero_ev_pot, n_leaves, score))
}

/// One-Way Add-Only Villain Counter-Check (`<= 0.35P` Micro-Turn-Lead / Micro-Bet anti-collapse guard).
/// Probes Villain's facing-small-bet node over `{1.25P, 2.25P, AllIn}` and returns the top
/// high-leverage counter-raise (`> 8 mPot`) to ADD add-only to `T_V^det+` (never shrinking `T_V^det`!).
#[allow(clippy::too_many_arguments)]
fn turn_villain_small_bet_counter_check(
    backend: &TurnScoutBackend,
    solver: &NodeLocalCfrSolver,
    hero: Player,
    existing_vil_raises: &[RaiseSizeSpec],
    spr: f32,
    min_bet: u32,
    pot_scale: f32,
    scout_max_raises: u8,
) -> Result<Option<RaiseSizeSpec>, String> {
    let vil = hero.other();
    let tree = solver.tree();
    let mut target_nid: Option<usize> = None;
    for (nid, node) in tree.nodes.iter().enumerate() {
        let PublicNodeKind::Decision { player, .. } = node.kind else {
            continue;
        };
        if player != vil || node.state.raises_this_street > 0 {
            continue;
        }
        let (vc, hc, v_stack, h_stack) = match vil {
            Player::Oop => (
                node.state.oop_street_commit,
                node.state.ip_street_commit,
                node.state.oop_stack,
                node.state.ip_stack,
            ),
            Player::Ip => (
                node.state.ip_street_commit,
                node.state.oop_street_commit,
                node.state.ip_stack,
                node.state.oop_stack,
            ),
        };
        let to_call = hc.saturating_sub(vc);
        if to_call == 0 || v_stack <= to_call || h_stack == 0 {
            continue;
        }
        let prev_pot = node.state.pot.saturating_sub(to_call).max(1) as f32;
        let bet_frac = to_call as f32 / prev_pot;
        if bet_frac <= 0.51 {
            target_nid = Some(nid);
            break;
        }
    }
    let Some(nid) = target_nid else {
        return Ok(None);
    };
    let st = &tree.nodes[nid].state;
    let pnode_st = RiverProbeNodeState::from_public_state(st, scout_max_raises, min_bet);
    let (oop_r, ip_r, v_base) = solver.raw_actor_profile_cfv_at_node(nid)?;
    let (r_vil, r_hero) = match vil {
        Player::Oop => (&oop_r[..], &ip_r[..]),
        Player::Ip => (&ip_r[..], &oop_r[..]),
    };
    let vc = pnode_st.actor_commit();
    let hc = pnode_st.opp_commit();
    let v_stack = pnode_st.actor_stack();
    let pot_ref = (st.pot + pnode_st.to_call()).max(1) as f32;
    let max_to = vc + v_stack;
    let min_r_to = (hc + st.last_raise_size.max(min_bet)).min(max_to);

    let mut probe_specs: Vec<(RaiseSizeSpec, ActionKind)> = Vec::new();
    for frac in [1.25f32, 2.25f32] {
        let spec = RaiseSizeSpec::PotFraction(frac);
        if existing_vil_raises
            .iter()
            .any(|&e| raise_spec_log_dist(e, spec, spr) < 0.18)
        {
            continue;
        }
        let extra = (frac * pot_ref).round() as u32;
        let to = (hc + extra).clamp(min_r_to, max_to);
        if to > hc && to < max_to {
            probe_specs.push((spec, ActionKind::Raise { to }));
        }
    }
    if !existing_vil_raises
        .iter()
        .any(|e| matches!(e, RaiseSizeSpec::AllIn))
        && spr <= 7.5
        && max_to > hc
    {
        probe_specs.push((RaiseSizeSpec::AllIn, ActionKind::AllIn { to: max_to }));
    }
    if probe_specs.is_empty() {
        return Ok(None);
    }

    let scored: Vec<(RaiseSizeSpec, f32)> = probe_specs
        .par_iter()
        .map(|&(spec, act)| {
            let g = backend.probe_single_counter_raise(pnode_st, r_vil, r_hero, &v_base, act)?;
            Ok((spec, g))
        })
        .collect::<Result<Vec<_>, String>>()?;

    // Trigger One-Way Add-Only Villain Counter-Check only on genuine high-leverage counter-raises
    // (`>= 8 mPot`), protecting against `0.15P -> large XR` collapse without Pass-2 bloat!
    let tau = 0.008 * pot_scale;
    let best = scored
        .into_iter()
        .filter(|&(_, g)| g > tau)
        .max_by(|a, b| {
            a.1.total_cmp(&b.1).then_with(|| {
                raise_spec_eff_frac(a.0, spr).total_cmp(&raise_spec_eff_frac(b.0, spr))
            })
        })
        .map(|(spec, _)| spec);
    Ok(best)
}

/// Phase 3A **Mode B Online Continuous Pure-Offensive `ACM-DO` Turn Game-Plan Optimizer**.
///
/// Supports BOTH:
/// - **Exact 48-River Turn Backend (`leaf_eval = None`, production default for ChipEV, ICM, Rake)**
/// - **Neural Turn Backend (`leaf_eval = Some(ev)`, e.g. `turn_end_v7` with Kill #5 `lambda = 1.5`)**
///
/// Explicitly unlocks **OOP Micro-Turn-Lead (`0.12P–0.35P` Donk after calling a Flop C-Bet)**,
/// continuous Turn Barrels/Probes (`[0.12P, 2.50P] U {b_geo,2, b_kink,1, AllIn}`), continuous Turn
/// XR discovery, and One-Way Add-Only Villain Counter-Check against small bets (`<= 0.35P`).
#[allow(clippy::too_many_arguments)]
pub fn plan_turn_game_tree(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    leaf_eval: Option<Arc<dyn LeafValueEvaluator>>,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    cfg: TurnGamePlanConfig,
) -> Result<TurnGamePlan, String> {
    let (plan, _) = plan_turn_game_tree_with_evals(
        pub_state, oop_range, ip_range, hero, leaf_eval, icm, rake, cfg, false,
    )?;
    Ok(plan)
}

/// Same as [`plan_turn_game_tree`], optionally evaluating diverse contrastive reference plans on
/// the exact same canonicalized compact ranges & `T_V^det` to train the Phase 3B v3 Candidate-
/// Scoring Critic `Q_theta(s, T_H)` with full action-space coverage!
#[allow(clippy::too_many_arguments)]
pub fn plan_turn_game_tree_with_evals(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    leaf_eval: Option<Arc<dyn LeafValueEvaluator>>,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    cfg: TurnGamePlanConfig,
    add_contrastive_for_critic: bool,
) -> Result<(TurnGamePlan, Vec<EvaluatedPlanCandidate>), String> {
    plan_turn_game_tree_with_menu(
        pub_state,
        oop_range,
        ip_range,
        hero,
        leaf_eval,
        icm,
        rake,
        cfg,
        add_contrastive_for_critic,
        None,
    )
}

/// Same as [`plan_turn_game_tree_with_evals`], optionally evaluating an explicit Critic menu
/// `extra_menu` on the exact same canonicalized compact ranges & `T_V^det+` (eliminating
/// train/test candidate menu OOD for `PDRCR002`!).
#[allow(clippy::too_many_arguments)]
pub fn plan_turn_game_tree_with_menu(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    leaf_eval: Option<Arc<dyn LeafValueEvaluator>>,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    cfg: TurnGamePlanConfig,
    add_contrastive_for_critic: bool,
    extra_menu: Option<&[(String, Vec<BetSizeSpec>, bool, Vec<RaiseSizeSpec>)]>,
) -> Result<(TurnGamePlan, Vec<EvaluatedPlanCandidate>), String> {
    if pub_state.street != Street::Turn || pub_state.board.cards().len() != 4 {
        return Err(format!(
            "plan_turn_game_tree requires Street::Turn with 4 board cards (got {:?}, len={})",
            pub_state.street,
            pub_state.board.cards().len()
        ));
    }
    let t0 = Instant::now();
    let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
    let spr = eff_stack as f32 / pub_state.pot.max(1) as f32;
    let min_bet = (pub_state.pot / 20).clamp(10, 100);

    // 0. Canonical suit representative (unordered Flop {f0,f1,f2} + ordered Turn f3) -> Kill #4 bit-exact!
    let (canon_board, canon_oop, canon_ip) =
        canonicalize_board_and_ranges(&pub_state.board, oop_range, ip_range)?;
    let mut canon_pub_state = pub_state.clone();
    canon_pub_state.board = canon_board;

    // 1. Strictly G-orbit-preserving Turn range compression (`hero_hand = None`, mass conserved!).
    let (comp_oop, comp_ip) = compress_turn_ranges_orbit_preserving(
        &canon_pub_state.board,
        &canon_oop,
        &canon_ip,
        cfg.scout_target_combos,
    );

    let root_curve = if let Some(icm_cfg) = icm {
        LeafUtilityCurve::from_icm(
            icm_cfg,
            canon_pub_state.pot,
            canon_pub_state.oop_stack,
            canon_pub_state.ip_stack,
        )
    } else {
        LeafUtilityCurve::from_rake(
            rake,
            canon_pub_state.pot,
            canon_pub_state.oop_stack,
            canon_pub_state.ip_stack,
            0,
            0,
        )
    };
    let pot_scale = match hero {
        Player::Oop => root_curve.delta_u_pot_oop as f32,
        Player::Ip => root_curve.delta_u_pot_ip as f32,
    }
    .max(1e-4);

    let (vil_bets, vil_donks, base_vil_raises, _) =
        turn_villain_deterrence_grid(spr, hero, canon_pub_state.can_donk);
    // Online fast scout defaults to `min(1, max_raises)`; offline Turn Critic label generation
    // sets `eval_max_raises = Some(2)` so candidate supervision solves TRUE 2-raise Turn trees!
    let scout_max_raises = cfg.eval_max_raises.unwrap_or(1).min(cfg.max_raises);
    let vil_max_raises = cfg.max_raises;
    let mut tmpl = base_turn_scout_template(spr, min_bet);
    tmpl.action_abstraction.raise.max_raises_per_street = scout_max_raises;

    let std_raise = if spr <= 5.5 {
        vec![RaiseSizeSpec::PotFraction(0.85), RaiseSizeSpec::AllIn]
    } else {
        vec![RaiseSizeSpec::PotFraction(0.85)]
    };
    let make_raise_vec = |r: RaiseSizeSpec| -> Vec<RaiseSizeSpec> {
        if spr <= 5.5 && !matches!(r, RaiseSizeSpec::AllIn) {
            canonicalize_raise_list(vec![r, RaiseSizeSpec::AllIn], spr)
        } else {
            vec![r]
        }
    };

    // Determine active backend: Neural (only when supported for active utility curve!) vs Exact 48-River!
    let usable_neural = leaf_eval.filter(|ev| {
        (icm.is_none() && !rake.is_raked()) || ev.supports_utility_curve()
    });
    let hu_curve_opt = icm.map(|icm_cfg| {
        pokedr_core::HuUtilityCurve::from_icm(
            icm_cfg,
            canon_pub_state.pot,
            canon_pub_state.oop_stack,
            canon_pub_state.ip_stack,
        )
    });
    let (_allow_turn_1s_ai, allow_turn_allin) =
        allin_menu_eligibility(spr, true, hero, hu_curve_opt.as_ref());

    // Precompute legal_z_root for Exact backend if needed
    let backend: TurnScoutBackend = if let Some(ev) = usable_neural {
        let _ = crate::equity_features::prewarm_active_plan(
            &canon_pub_state.board,
            comp_oop.combos(),
            comp_ip.combos(),
        );
        let ag_bet = AntiGoodhartConfig {
            lambda_good: 1.5,
            sigma_vn_base: 0.008,
            tau_add_vn_frac: 0.0030,
            delta_min_vn: 0.22,
            trust_min_frac: 0.12,
            trust_max_frac: 2.50,
            l1_drift_skip: 0.05,
            probe_iters: 4,
            max_raises_per_street: scout_max_raises,
            n_grid: 6,
            include_allin: allow_turn_allin,
            ..AntiGoodhartConfig::default()
        };
        let ag_donk = AntiGoodhartConfig {
            trust_max_frac: 1.50,
            delta_min_vn: 0.20,
            n_grid: 5,
            ..ag_bet
        };
        let ag_raise = AntiGoodhartConfig {
            delta_min_vn: 0.19,
            trust_max_frac: 1.75,
            n_grid: 4,
            ..ag_bet
        };
        // Construct LeafProbeContext cleanly from parts
        let mut ip_tot = 0.0f64;
        let mut ip_csum = [0.0f64; 52];
        let mut ip_map = std::collections::HashMap::with_capacity(comp_ip.combos().len());
        for (j, cw) in comp_ip.combos().iter().enumerate() {
            let (a, b) = (cw.first.index(), cw.second.index());
            let pair = if a < b { (a, b) } else { (b, a) };
            ip_map.insert(pair, j);
            let w = cw.weight as f64;
            ip_tot += w;
            ip_csum[a] += w;
            ip_csum[b] += w;
        }
        let mut z_sum = 0.0f64;
        for cw in comp_oop.combos() {
            let (a, b) = (cw.first.index(), cw.second.index());
            let pair = if a < b { (a, b) } else { (b, a) };
            let same_w = ip_map
                .get(&pair)
                .map_or(0.0, |&j| comp_ip.combos()[j].weight as f64);
            let legal_ip = (ip_tot - (ip_csum[a] + ip_csum[b]) + same_w).max(0.0);
            z_sum += (cw.weight as f64) * legal_ip;
        }
        let ctx = LeafProbeContext::from_parts(
            &canon_pub_state.board,
            canon_pub_state.pot,
            canon_pub_state.oop_stack,
            canon_pub_state.ip_stack,
            (z_sum as f32).max(1e-12),
            icm.cloned(),
            rake,
            comp_oop.combos(),
            comp_ip.combos(),
            Arc::clone(&ev),
        )?;
        TurnScoutBackend::Neural {
            ctx,
            eval: ev,
            ag_bet,
            ag_donk,
            ag_raise,
        }
    } else {
        // Exact 48-river Turn backend (ZERO neural bias, 100% exact ChipEV / ICM / Capped Rake!)
        let mut ip_tot = 0.0f64;
        let mut ip_csum = [0.0f64; 52];
        let mut ip_map = std::collections::HashMap::with_capacity(comp_ip.combos().len());
        for (j, cw) in comp_ip.combos().iter().enumerate() {
            let (a, b) = (cw.first.index(), cw.second.index());
            let pair = if a < b { (a, b) } else { (b, a) };
            ip_map.insert(pair, j);
            let w = cw.weight as f64;
            ip_tot += w;
            ip_csum[a] += w;
            ip_csum[b] += w;
        }
        let mut z_sum = 0.0f64;
        for cw in comp_oop.combos() {
            let (a, b) = (cw.first.index(), cw.second.index());
            let pair = if a < b { (a, b) } else { (b, a) };
            let same_w = ip_map
                .get(&pair)
                .map_or(0.0, |&j| comp_ip.combos()[j].weight as f64);
            let legal_ip = (ip_tot - (ip_csum[a] + ip_csum[b]) + same_w).max(0.0);
            z_sum += (cw.weight as f64) * legal_ip;
        }
        let exact_ctx = Arc::new(TurnExactProbeContext::from_parts(
            &canon_pub_state.board,
            canon_pub_state.pot,
            canon_pub_state.oop_stack,
            canon_pub_state.ip_stack,
            (z_sum as f32).max(1e-12),
            icm.cloned(),
            rake,
            comp_oop.combos(),
            comp_ip.combos(),
        )?);
        let eval: Arc<dyn LeafValueEvaluator> = Arc::new(
            TurnProbeLeafEvaluator::new_with_river_iters(Arc::clone(&exact_ctx), min_bet, 4),
        );
        TurnScoutBackend::Exact {
            ctx: exact_ctx,
            eval,
            scout_max_raises,
        }
    };

    let leaf_eval_for_scout = backend.leaf_eval();
    let is_neural = backend.is_neural();

    // For non-zero-sum ICM Role-2 Turn spots (`IP` or `OOP !can_donk`), solve ONE compact converged
    // reference equilibrium (`96` iters on `[0.33, 1.00]` + optional `AllIn`) to freeze Villain's
    // root strategy & `Check -> Check` continuation, eliminating ICM Braess & convergence lag!
    let frozen_sub: Option<FrozenCheckSubgame> = if let Some(icm_cfg) = icm {
        if !(hero == Player::Oop && canon_pub_state.can_donk) {
            let mut ref_bets: Vec<BetSizeSpec> = [0.33f32, 1.00]
                .into_iter()
                .filter(|&f| f < spr * 0.90)
                .map(BetSizeSpec::PotFraction)
                .collect();
            if allow_turn_allin || ref_bets.is_empty() {
                ref_bets.push(BetSizeSpec::AllIn);
            }
            ref_bets = canonicalize_bet_list(ref_bets, spr);
            let ref_plan = TurnGamePlan {
                name: "IcmTurnRefRich".into(),
                hero,
                hero_turn_bets: ref_bets,
                hero_apply_on_donk: false,
                hero_turn_raises: std_raise.clone(),
                hero_max_raises: scout_max_raises,
                villain_turn_bets: vil_bets.clone(),
                villain_donk_bets: vil_donks.clone(),
                villain_turn_raises: base_vil_raises.clone(),
                villain_max_raises: scout_max_raises,
                scout_hero_ev_pot: 0.0,
                scout_leaves: 0,
                scout_score: 0.0,
                scout_ms: 0.0,
                candidate_scores: Vec::new(),
            };
            let ref_tb = TreeBuilder::new(tmpl.clone())
                .map_err(|e| format!("TreeBuilder::new failed in icm_turn_ref: {e:?}"))?;
            let ref_tree = ref_plan
                .apply_to_tree_builder(ref_tb, spr, None)
                .build_from_state(
                    canon_pub_state.clone(),
                    comp_oop.clone(),
                    comp_ip.clone(),
                    DepthLimit::BeforeChance(Street::Turn),
                )
                .map_err(|e| format!("build_from_state failed in icm_turn_ref: {e:?}"))?;
            build_frozen_check_subgame(
                ref_tree,
                &canon_pub_state,
                &comp_oop,
                &comp_ip,
                hero,
                pot_scale,
                96,
                48,
                Arc::clone(&leaf_eval_for_scout),
                icm_cfg,
            )?
        } else {
            None
        }
    } else {
        None
    };
    let frozen_sub_ref = frozen_sub.as_ref();

    let mut candidate_plans: Vec<TurnCandidateSpec> = Vec::new();
    let mut pre_solved: Vec<(TurnCandidateSpec, NodeLocalCfrSolver, f32, usize, f32)> = Vec::new();

    let push_unique_cand = |list: &mut Vec<TurnCandidateSpec>,
                            already: &[(TurnCandidateSpec, NodeLocalCfrSolver, f32, usize, f32)],
                            cand: TurnCandidateSpec| {
        let same_plan = |a: &TurnCandidateSpec, b: &TurnCandidateSpec| -> bool {
            if a.hero_apply_on_donk != b.hero_apply_on_donk
                || a.hero_bets.len() != b.hero_bets.len()
                || a.hero_raises.len() != b.hero_raises.len()
            {
                return false;
            }
            let bets_match = a
                .hero_bets
                .iter()
                .zip(b.hero_bets.iter())
                .all(|(&x, &y)| bet_spec_log_dist(x, y, spr) < 0.06);
            let raises_match = a
                .hero_raises
                .iter()
                .zip(b.hero_raises.iter())
                .all(|(&x, &y)| raise_spec_log_dist(x, y, spr) < 0.10);
            bets_match && raises_match
        };
        if !list.iter().any(|c| same_plan(c, &cand))
            && !already.iter().any(|(c, _, _, _, _)| same_plan(c, &cand))
        {
            list.push(cand);
        }
    };

    if hero == Player::Oop && canon_pub_state.can_donk {
        // --- Role 1: OOP Called Flop C-Bet (`can_donk = true`) ---
        // Explicitly discovers Micro-Turn-Lead (`0.12P–0.35P`), standard/large Turn Lead,
        // 2-size Lead, AND continuous Turn XR in parallel!
        let base_cand = TurnCandidateSpec {
            name: "OOP-T:NoDonk+XR0.85".into(),
            hero_bets: Vec::new(),
            hero_apply_on_donk: true,
            hero_raises: std_raise.clone(),
            hero_max_raises: cfg.max_raises,
        };
        let (base_solver, base_ev, base_lf, base_sc) = build_and_solve_turn_candidate(
            &canon_pub_state,
            &comp_oop,
            &comp_ip,
            &tmpl,
            spr,
            hero,
            &base_cand,
            &vil_bets,
            &vil_donks,
            &base_vil_raises,
            scout_max_raises,
            cfg.scout_iterations,
            pot_scale,
            cfg.kappa_leaf,
            is_neural,
            Arc::clone(&leaf_eval_for_scout),
            icm,
            rake,
            None,
        )?;

        // Find OOP's single highest-reach facing-IP-bet node after Check
        let mut top_face_nid: Option<(usize, f64)> = None;
        if let Some(chk_idx) = base_solver
            .actions_at_node(0)
            .iter()
            .position(|a| matches!(a, ActionKind::Check))
        {
            if let Some(ip_nid) = base_solver.child_at_node(0, chk_idx) {
                for (ai, act) in base_solver.actions_at_node(ip_nid).iter().enumerate() {
                    if matches!(act, ActionKind::Bet { .. }) {
                        if let Some(fnid) = base_solver.child_at_node(ip_nid, ai) {
                            let st = &base_solver.tree().nodes[fnid].state;
                            if st.player == Player::Oop
                                && st.ip_street_commit > st.oop_street_commit
                                && st.oop_stack > st.ip_street_commit - st.oop_street_commit
                            {
                                if let Ok((ro, ri)) = base_solver.reach_at_node(fnid) {
                                    let mass = ro.iter().map(|&x| x as f64).sum::<f64>()
                                        * ri.iter().map(|&x| x as f64).sum::<f64>();
                                    if top_face_nid.map_or(true, |(bn, bm)| {
                                        mass > bm || (mass == bm && fnid < bn)
                                    }) {
                                        top_face_nid = Some((fnid, mass));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Probe Root Turn Donk (`[0.12P, 1.50P]`) AND Top-Reach XR in parallel!
        let (donk_res, xr_res) = rayon::join(
            || backend.probe_bet_or_donk(&base_solver, 0, min_bet, true, allow_turn_allin),
            || {
                if let Some((fnid, _)) = top_face_nid {
                    backend
                        .probe_raise(&base_solver, fnid, min_bet, allow_turn_allin)
                        .map(|v| Some((fnid, v)))
                } else {
                    Ok(None)
                }
            },
        );
        let donk_scores = donk_res?;
        let tau_donk = 0.0015 * pot_scale;

        let mut d_micro: Option<(f32, BetSizeSpec, f32)> = None;
        let mut d_polar: Option<(f32, BetSizeSpec, f32)> = None;
        for (xi, act, g) in donk_scores {
            if g <= tau_donk {
                break;
            }
            let Some(bs) =
                action_to_bet_spec(act, canon_pub_state.pot, canon_pub_state.oop_stack)
            else {
                continue;
            };
            if matches!(bs, BetSizeSpec::AllIn) && !allow_turn_allin {
                continue;
            }
            let f = bet_spec_eff_frac(bs, spr);
            if !matches!(bs, BetSizeSpec::AllIn) && f <= 0.35 {
                if d_micro.is_none() {
                    d_micro = Some((xi, bs, g));
                }
            } else if (matches!(bs, BetSizeSpec::AllIn) || f >= 0.55)
                && d_polar.is_none()
                && d_micro.map_or(true, |(x0, _, _)| (xi - x0).abs() >= 0.25)
            {
                d_polar = Some((xi, bs, g));
            }
        }

        let mut best_small_xr: Option<(RaiseSizeSpec, f32)> = None;
        let mut best_large_xr: Option<(RaiseSizeSpec, f32)> = None;
        if let Some((fnid, r_scores)) = xr_res? {
            let st_f = &base_solver.tree().nodes[fnid].state;
            for (_, act, g) in r_scores {
                if g <= 0.0 {
                    break;
                }
                let Some(rs) = action_to_raise_spec(act, st_f) else {
                    continue;
                };
                if matches!(rs, RaiseSizeSpec::AllIn) && !allow_turn_allin {
                    continue;
                }
                let rf = raise_spec_eff_frac(rs, spr);
                if rf < 0.72 {
                    if best_small_xr.map_or(true, |(_, bg)| g > bg) {
                        best_small_xr = Some((rs, g));
                    }
                } else if rf > 1.02 || matches!(rs, RaiseSizeSpec::AllIn) {
                    if best_large_xr.map_or(true, |(_, bg)| g > bg) {
                        best_large_xr = Some((rs, g));
                    }
                }
            }
        }

        pre_solved.push((base_cand, base_solver, base_ev, base_lf, base_sc));

        let best_alt_xr = match (best_small_xr, best_large_xr) {
            (Some(a), Some(b)) => Some(if a.1 >= b.1 { a.0 } else { b.0 }),
            (Some(a), None) => Some(a.0),
            (None, Some(b)) => Some(b.0),
            (None, None) => None,
        };
        if let Some(rx) = best_alt_xr {
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                TurnCandidateSpec {
                    name: format!("OOP-T:NoDonk+XR{}", fmt_raise_spec(rx)),
                    hero_bets: Vec::new(),
                    hero_apply_on_donk: true,
                    hero_raises: make_raise_vec(rx),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }
        if let Some((_, bm, _)) = d_micro {
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                TurnCandidateSpec {
                    name: format!("OOP-T:MicroDonk{}+XR0.85", fmt_bet_spec(bm)),
                    hero_bets: vec![bm],
                    hero_apply_on_donk: true,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
            if let Some(rx) = best_alt_xr {
                push_unique_cand(
                    &mut candidate_plans,
                    &pre_solved,
                    TurnCandidateSpec {
                        name: format!(
                            "OOP-T:MicroDonk{}+XR{}",
                            fmt_bet_spec(bm),
                            fmt_raise_spec(rx)
                        ),
                        hero_bets: vec![bm],
                        hero_apply_on_donk: true,
                        hero_raises: make_raise_vec(rx),
                        hero_max_raises: cfg.max_raises,
                    },
                );
            }
        }
        if let Some((_, bs, _)) = d_polar {
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                TurnCandidateSpec {
                    name: format!("OOP-T:Donk{}+XR0.85", fmt_bet_spec(bs)),
                    hero_bets: vec![bs],
                    hero_apply_on_donk: true,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }
        if let (Some((_, bm, gm)), Some((_, bs, gs))) = (d_micro, d_polar) {
            if gm > 0.0015 * pot_scale && gs > 0.0015 * pot_scale {
                let mut pair = canonicalize_bet_list(vec![bm, bs], spr);
                if spr <= 2.2 && !pair.contains(&BetSizeSpec::AllIn) {
                    pair.push(BetSizeSpec::AllIn);
                    pair = canonicalize_bet_list(pair, spr);
                }
                if pair.len() >= 2 {
                    let lbl = pair
                        .iter()
                        .map(|&b| fmt_bet_spec(b))
                        .collect::<Vec<_>>()
                        .join(",");
                    push_unique_cand(
                        &mut candidate_plans,
                        &pre_solved,
                        TurnCandidateSpec {
                            name: format!("OOP-T:2Donk({lbl})+XR0.85"),
                            hero_bets: pair,
                            hero_apply_on_donk: true,
                            hero_raises: std_raise.clone(),
                            hero_max_raises: cfg.max_raises,
                        },
                    );
                }
            }
        }
    } else {
        // --- Role 2: Turn Barrel / Turn Probe (`IP`, or `OOP && !can_donk`) ---
        // True 2-Round Sequential Residual Mode B `ACM-DO` anchored at the 2-street geometric
        // bet `b_geo,2` (eliminating Check-Only small-bet cannibalization so Hero ALWAYS keeps
        // a polarized/geometric Turn bet AND discovers true orthogonal Micro/Small + Overbet/Jam
        // complements!).
        let tag = if hero == Player::Ip { "IP-T" } else { "OOP-T" };
        let hero_stack = match hero {
            Player::Oop => canon_pub_state.oop_stack,
            Player::Ip => canon_pub_state.ip_stack,
        };
        let b_geo_anchor = geometric_2street_bet(canon_pub_state.pot, hero_stack, min_bet)
            .map(|b| {
                let f = (b as f32 / canon_pub_state.pot.max(1) as f32).clamp(0.55, 1.35);
                if f >= spr * 0.90 {
                    BetSizeSpec::AllIn
                } else {
                    BetSizeSpec::PotFraction(f)
                }
            })
            .unwrap_or_else(|| {
                if spr <= 1.25 {
                    BetSizeSpec::AllIn
                } else {
                    BetSizeSpec::PotFraction(0.75)
                }
            });
        let mut anchor_bets = vec![b_geo_anchor];
        if spr <= 2.8 && !matches!(b_geo_anchor, BetSizeSpec::AllIn) {
            anchor_bets.push(BetSizeSpec::AllIn);
        }
        anchor_bets = canonicalize_bet_list(anchor_bets, spr);
        let anchor_lbl = anchor_bets
            .iter()
            .map(|&b| fmt_bet_spec(b))
            .collect::<Vec<_>>()
            .join(",");
        let anchor_cand = TurnCandidateSpec {
            name: format!("{tag}:Geo({anchor_lbl})"),
            hero_bets: anchor_bets.clone(),
            hero_apply_on_donk: false,
            hero_raises: std_raise.clone(),
            hero_max_raises: cfg.max_raises,
        };
        // Round 0: Solve geometric anchor (`cfg.scout_iterations` once — reusable in final ranking!)
        let (r0_solver, r0_ev, r0_lf, r0_sc) = build_and_solve_turn_candidate(
            &canon_pub_state,
            &comp_oop,
            &comp_ip,
            &tmpl,
            spr,
            hero,
            &anchor_cand,
            &vil_bets,
            &vil_donks,
            &base_vil_raises,
            scout_max_raises,
            cfg.scout_iterations,
            pot_scale,
            cfg.kappa_leaf,
            is_neural,
            Arc::clone(&leaf_eval_for_scout),
            icm,
            rake,
            None,
        )?;

        let bet_nid_opt = if hero == Player::Ip {
            r0_solver
                .actions_at_node(0)
                .iter()
                .position(|a| matches!(a, ActionKind::Check))
                .and_then(|chk_idx| r0_solver.child_at_node(0, chk_idx))
        } else {
            Some(0)
        };

        // Round 1: Pure-Offensive RESIDUAL probe against the geometric anchor!
        // Partition residual peaks into strictly orthogonal Turn bands:
        //   - `b_sm` in `[0.12P, 0.52P]` (Micro-Block / Small Turn Probe / Thin Value)
        //   - `b_hi` in `[1.25P, 2.50P] U {AllIn}` (Polar Overbet / Rake Kink / ICM Coercion Jam)
        //   - `b_top`: overall highest-gain residual size regardless of band!
        let mut b_sm: Option<(f32, BetSizeSpec, f32)> = None;
        let mut b_hi: Option<(f32, BetSizeSpec, f32)> = None;
        let mut b_top: Option<(f32, BetSizeSpec, f32)> = None;
        let tau_res = 0.0010 * pot_scale;

        if let Some(bet_nid) = bet_nid_opt {
            let r0_scores =
                backend.probe_bet_or_donk(&r0_solver, bet_nid, min_bet, false, allow_turn_allin)?;
            for (xi, act, g) in r0_scores {
                if g <= tau_res {
                    break;
                }
                let Some(bs) = action_to_bet_spec(act, canon_pub_state.pot, hero_stack) else {
                    continue;
                };
                if matches!(bs, BetSizeSpec::AllIn) && !allow_turn_allin {
                    continue;
                }
                if anchor_bets
                    .iter()
                    .any(|&a| bet_spec_log_dist(a, bs, spr) < 0.16)
                {
                    continue;
                }
                if b_top.is_none() {
                    b_top = Some((xi, bs, g));
                }
                let f = bet_spec_eff_frac(bs, spr);
                if !matches!(bs, BetSizeSpec::AllIn) && f <= 0.52 {
                    if b_sm.is_none() {
                        b_sm = Some((xi, bs, g));
                    }
                } else if matches!(bs, BetSizeSpec::AllIn) || f >= 1.20 {
                    if b_hi.is_none() {
                        b_hi = Some((xi, bs, g));
                    }
                }
            }
        }

        if frozen_sub_ref.is_some() {
            push_unique_cand(&mut candidate_plans, &pre_solved, anchor_cand);
        } else {
            pre_solved.push((anchor_cand, r0_solver, r0_ev, r0_lf, r0_sc));
        }

        let with_turn_ai = |mut list: Vec<BetSizeSpec>| -> Vec<BetSizeSpec> {
            if allow_turn_allin && spr <= 3.2 && !list.contains(&BetSizeSpec::AllIn) && list.len() < 3 {
                list.push(BetSizeSpec::AllIn);
            }
            canonicalize_bet_list(list, spr)
        };
        let fmt_list = |list: &[BetSizeSpec]| -> String {
            list.iter()
                .map(|&b| fmt_bet_spec(b))
                .collect::<Vec<_>>()
                .join(",")
        };

        // Candidate 1: Small/Micro + Geometric Anchor (+ AllIn if SPR <= 3.2)
        if let Some((_, bs, _)) = b_sm {
            let bets = with_turn_ai(vec![bs, b_geo_anchor]);
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                TurnCandidateSpec {
                    name: format!("{tag}:{}S({})", bets.len(), fmt_list(&bets)),
                    hero_bets: bets,
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }
        // Candidate 2: Geometric Anchor + Polar Overbet/Jam
        if let Some((_, bh, _)) = b_hi {
            let bets = with_turn_ai(vec![b_geo_anchor, bh]);
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                TurnCandidateSpec {
                    name: format!("{tag}:{}S({})", bets.len(), fmt_list(&bets)),
                    hero_bets: bets,
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }
        // Candidate 3: Ultra-Polarized Small/Micro + Overbet/Jam (e.g. `2S(0.15, 1.80)` or `2S(0.18, AI)`)
        if let (Some((_, bs, _)), Some((_, bh, _))) = (b_sm, b_hi) {
            let bets = with_turn_ai(vec![bs, bh]);
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                TurnCandidateSpec {
                    name: format!("{tag}:{}S({})", bets.len(), fmt_list(&bets)),
                    hero_bets: bets,
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
            // Candidate 4: Full 3-Size Turn Spectrum `[Small/Micro, Geometric, Overbet/Jam]`!
            let mut full3 = canonicalize_bet_list(vec![bs, b_geo_anchor, bh], spr);
            if full3.len() == 3 {
                if spr <= 2.4 && !full3.contains(&BetSizeSpec::AllIn) {
                    full3[2] = BetSizeSpec::AllIn;
                    full3 = canonicalize_bet_list(full3, spr);
                }
                push_unique_cand(
                    &mut candidate_plans,
                    &pre_solved,
                    TurnCandidateSpec {
                        name: format!("{tag}:{}S({})", full3.len(), fmt_list(&full3)),
                        hero_bets: full3,
                        hero_apply_on_donk: false,
                        hero_raises: std_raise.clone(),
                        hero_max_raises: cfg.max_raises,
                    },
                );
            }
        }
        // Candidate 5: Anchor + Top Overall Residual (covers mid-band rake kinks / non-geo peaks!)
        if let Some((_, bt, _)) = b_top {
            let mut bets = anchor_bets.clone();
            bets.push(bt);
            bets = canonicalize_bet_list(bets, spr);
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                TurnCandidateSpec {
                    name: format!("{tag}:{}S({})", bets.len(), fmt_list(&bets)),
                    hero_bets: bets,
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }
    }

    // Optional contrastive negative/diverse plans for v3 Critic dataset generation (0 overhead live!)
    if add_contrastive_for_critic {
        let extras = if hero == Player::Oop && canon_pub_state.can_donk {
            vec![
                TurnCandidateSpec {
                    name: "TC:NoDonk+XR0.55".into(),
                    hero_bets: Vec::new(),
                    hero_apply_on_donk: true,
                    hero_raises: make_raise_vec(RaiseSizeSpec::PotFraction(0.55)),
                    hero_max_raises: cfg.max_raises,
                },
                TurnCandidateSpec {
                    name: "TC:MicroDonk0.15+XR0.85".into(),
                    hero_bets: vec![BetSizeSpec::PotFraction(0.15)],
                    hero_apply_on_donk: true,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
                TurnCandidateSpec {
                    name: "TC:Donk0.67+XR0.85".into(),
                    hero_bets: vec![BetSizeSpec::PotFraction(0.67)],
                    hero_apply_on_donk: true,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
                TurnCandidateSpec {
                    name: "TC:2Donk(0.15,0.75)+XR0.85".into(),
                    hero_bets: vec![
                        BetSizeSpec::PotFraction(0.15),
                        BetSizeSpec::PotFraction(0.75),
                    ],
                    hero_apply_on_donk: true,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            ]
        } else {
            let mut v = vec![
                TurnCandidateSpec {
                    name: "TC:1S(0.33)".into(),
                    hero_bets: vec![BetSizeSpec::PotFraction(0.33)],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
                TurnCandidateSpec {
                    name: "TC:2S(0.15,1.25)".into(),
                    hero_bets: vec![
                        BetSizeSpec::PotFraction(0.15),
                        BetSizeSpec::PotFraction(1.25),
                    ],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
                TurnCandidateSpec {
                    name: "TC:2S(0.50,1.25)".into(),
                    hero_bets: vec![
                        BetSizeSpec::PotFraction(0.50),
                        BetSizeSpec::PotFraction(1.25),
                    ],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
                TurnCandidateSpec {
                    name: "TC:3S(0.15,0.75,1.80)".into(),
                    hero_bets: vec![
                        BetSizeSpec::PotFraction(0.15),
                        BetSizeSpec::PotFraction(0.75),
                        BetSizeSpec::PotFraction(1.80),
                    ],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            ];
            if allow_turn_allin {
                v.push(TurnCandidateSpec {
                    name: "TC:2S(0.25,AI)".into(),
                    hero_bets: vec![BetSizeSpec::PotFraction(0.25), BetSizeSpec::AllIn],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                });
            }
            v
        };
        for c in extras {
            push_unique_cand(&mut candidate_plans, &pre_solved, c);
        }
    }
    if let Some(menu_items) = extra_menu {
        for (nm, bets, on_donk, raises) in menu_items {
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                TurnCandidateSpec {
                    name: nm.clone(),
                    hero_bets: bets.clone(),
                    hero_apply_on_donk: *on_donk,
                    hero_raises: raises.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }
    }

    // 2. Parallel exact Bilevel Verification of all 2-5 continuous Turn candidates!
    let par_solved: Result<Vec<(TurnCandidateSpec, NodeLocalCfrSolver, f32, usize, f32)>, String> =
        candidate_plans
            .into_par_iter()
            .map(|cand| {
                let (s, ev, lf, sc) = build_and_solve_turn_candidate(
                    &canon_pub_state,
                    &comp_oop,
                    &comp_ip,
                    &tmpl,
                    spr,
                    hero,
                    &cand,
                    &vil_bets,
                    &vil_donks,
                    &base_vil_raises,
                    scout_max_raises,
                    cfg.scout_iterations,
                    pot_scale,
                    cfg.kappa_leaf,
                    is_neural,
                    Arc::clone(&leaf_eval_for_scout),
                    icm,
                    rake,
                    frozen_sub_ref,
                )?;
                Ok((cand, s, ev, lf, sc))
            })
            .collect();

    let mut all_solved = pre_solved;
    all_solved.extend(par_solved?);
    all_solved.sort_by(|a, b| {
        b.4.total_cmp(&a.4)
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.0.name.cmp(&b.0.name))
    });

    // 3. One-Way Add-Only Villain Counter-Check (`<= 0.35P` Micro-Turn-Lead / Micro-Bet Guard!)
    let mut final_vil_raises = base_vil_raises.clone();
    let mut added_vil_counter: Option<RaiseSizeSpec> = None;
    if let Some((top_cand, top_solver, _, _, _)) = all_solved.first() {
        if has_small_turn_bet(&top_cand.hero_bets) {
            if let Some(counter_r) = turn_villain_small_bet_counter_check(
                &backend,
                top_solver,
                hero,
                &final_vil_raises,
                spr,
                min_bet,
                pot_scale,
                scout_max_raises,
            )? {
                final_vil_raises.push(counter_r);
                final_vil_raises = canonicalize_raise_list(final_vil_raises, spr);
                added_vil_counter = Some(counter_r);
            }
        }
    }

    let mut ranked: Vec<(TurnCandidateSpec, f32, usize, f32)> = all_solved
        .into_iter()
        .map(|(c, _, ev, lf, sc)| (c, ev, lf, sc))
        .collect();
    // B4 fix: re-evaluate ALL `has_small_turn_bet` candidates under `T_V^det+` in parallel!
    if added_vil_counter.is_some() && !ranked.is_empty() {
        let small_indices: Vec<usize> = ranked
            .iter()
            .enumerate()
            .filter(|(_, (c, _, _, _))| has_small_turn_bet(&c.hero_bets))
            .map(|(i, _)| i)
            .collect();
        let reevals: Result<Vec<(usize, f32, usize, f32)>, String> = small_indices
            .into_par_iter()
            .map(|idx| {
                let cand = &ranked[idx].0;
                let (_, ev_new, lf_new, sc_new) = build_and_solve_turn_candidate(
                    &canon_pub_state,
                    &comp_oop,
                    &comp_ip,
                    &tmpl,
                    spr,
                    hero,
                    cand,
                    &vil_bets,
                    &vil_donks,
                    &final_vil_raises,
                    scout_max_raises,
                    cfg.scout_iterations,
                    pot_scale,
                    cfg.kappa_leaf,
                    is_neural,
                    Arc::clone(&leaf_eval_for_scout),
                    icm,
                    rake,
                    frozen_sub_ref,
                )?;
                Ok((idx, ev_new, lf_new, sc_new))
            })
            .collect();
        for (idx, ev_new, lf_new, sc_new) in reevals? {
            ranked[idx].1 = ev_new;
            ranked[idx].2 = lf_new;
            ranked[idx].3 = sc_new;
        }
        ranked.sort_by(|a, b| {
            b.3.total_cmp(&a.3)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.0.name.cmp(&b.0.name))
        });
    }

    let candidate_scores: Vec<(String, f32, usize, f32)> = ranked
        .iter()
        .map(|(c, ev, lf, sc)| (c.name.clone(), *ev, *lf, *sc))
        .collect();
    let evaluated_candidates: Vec<EvaluatedPlanCandidate> = ranked
        .iter()
        .map(|(c, ev, lf, sc)| EvaluatedPlanCandidate {
            name: c.name.clone(),
            hero_bets: c.hero_bets.clone(),
            hero_apply_on_donk: c.hero_apply_on_donk,
            hero_raises: c.hero_raises.clone(),
            ev_pot: *ev,
            n_leaves: *lf,
            score: *sc,
        })
        .collect();
    let (mut best_cand, best_ev, best_leaves, best_score) = ranked
        .drain(..1)
        .next()
        .ok_or_else(|| "no candidate Turn game plans generated in plan_turn_game_tree".to_string())?;
    if has_small_turn_bet(&best_cand.hero_bets) {
        if let Some(cr) = added_vil_counter {
            best_cand.name = format!("{}+V{}", best_cand.name, fmt_raise_spec(cr));
        }
    } else {
        final_vil_raises = base_vil_raises;
    }

    let plan = TurnGamePlan {
        name: best_cand.name,
        hero,
        hero_turn_bets: best_cand.hero_bets,
        hero_apply_on_donk: best_cand.hero_apply_on_donk,
        hero_turn_raises: best_cand.hero_raises,
        hero_max_raises: best_cand.hero_max_raises,
        villain_turn_bets: vil_bets,
        villain_donk_bets: vil_donks,
        villain_turn_raises: final_vil_raises,
        villain_max_raises: vil_max_raises,
        scout_hero_ev_pot: best_ev,
        scout_leaves: best_leaves,
        scout_score: best_score,
        scout_ms: t0.elapsed().as_secs_f64() * 1000.0,
        candidate_scores,
    };
    Ok((plan, evaluated_candidates))
}

/// Dedicated 4-spot OOP Called-Flop-Cbet (`can_donk = true`) Micro-Turn-Lead stress suite!
/// Models realistic post-Flop-call ranges where Turn shifts nut/range advantage to OOP
/// (completing straights/flushes or pairing middle/low board cards) so OOP's exact 44-River
/// optimal strategy exploits small `0.12P–0.25P` Micro-Turn-Leads!
fn build_4_micro_turn_lead_spots() -> Result<Vec<(String, String, PublicState, RangeSpec, RangeSpec, Option<IcmConfig>, RakeConfig)>, String> {
    let mk_range = |spec: &str, board: &Board| -> Result<RangeSpec, String> {
        RangeSpec::from_str(spec).map(|r| r.without_board_conflicts(board))
    };

    let mut out = Vec::new();
    // 1. SRP BB called Flop C-bet on 9s7d4c, Turn 6h completes 85/T8 straights & favors BB's dense 9x/7x/6x!
    {
        let b = Board::from_str("9s7d4c6h")?;
        let oop = mk_range(
            "99,77,66,44,97s,96s,76s,85s,T8s,A9s,K9s,Q9s,J9s,T9s,98s,A7s,87s,A6s,65s,A5s,K8s,Q8s,J8s,54s,A4s,88,55",
            &b,
        )?;
        let ip = mk_range(
            "AA,KK,QQ,JJ,TT,99,77,44,AKs,AQs,AJs,ATs,A9s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,AKo,AQo,AJo,KQo",
            &b,
        )?;
        out.push((
            "micro_lead_9746_str".to_string(),
            "MicroLead".to_string(),
            PublicState {
                street: Street::Turn,
                board: b,
                pot: 1000,
                oop_stack: 3500,
                ip_stack: 3500,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            },
            oop,
            ip,
            None,
            RakeConfig::NONE,
        ));
    }
    // 2. SRP BB called Flop C-bet on Kh8d5d, Turn 5s pairs low board card (heavy BB 5x trips advantage!)
    {
        let b = Board::from_str("Kh8d5d5s")?;
        let oop = mk_range(
            "88,55,A5s,K5s,Q5s,J5s,T5s,95s,85s,75s,65s,54s,KQs,KJs,KTs,K9s,K8s,K7s,A8s,98s,87s,76s,Q9s,J9s,T9s,AQs,AJs,ATs,A7s,QJs,JTs,97s",
            &b,
        )?;
        let ip = mk_range(
            "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,KQs,KJs,KTs,K9s,QJs,QTs,JTs,A8s,AKo,AQo,AJo,KQo,KJo",
            &b,
        )?;
        out.push((
            "micro_lead_k855_pair".to_string(),
            "MicroLead".to_string(),
            PublicState {
                street: Street::Turn,
                board: b,
                pot: 1200,
                oop_stack: 4800,
                ip_stack: 4800,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            },
            oop,
            ip,
            None,
            RakeConfig::NONE,
        ));
    }
    // 3. SRP BB called Flop C-bet on Qs8s3c, Turn 4s completes front-door spade flush (BB has dense low/mid flushes!)
    {
        let b = Board::from_str("Qs8s3c4s")?;
        let oop = mk_range(
            "88,44,33,A9s,A7s,A6s,A5s,A2s,K9s,K7s,K6s,K5s,JTs,J9s,J7s,T9s,T7s,97s,96s,76s,75s,65s,AQs,KQs,QJs,QTs,Q9s,Q8s,A8s,98s,87s,99,77,66",
            &b,
        )?;
        let ip = mk_range(
            "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,KQs,KJs,KTs,QJs,QTs,JTs,AKo,AQo,AJo,KQo,KJo",
            &b,
        )?;
        out.push((
            "micro_lead_q834_flsh".to_string(),
            "MicroLead".to_string(),
            PublicState {
                street: Street::Turn,
                board: b,
                pot: 1000,
                oop_stack: 3200,
                ip_stack: 3200,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            },
            oop,
            ip,
            None,
            RakeConfig::NONE,
        ));
    }
    // 4. Bubble ICM BB called Flop C-bet on Td8c5h, Turn 7s completes 96/J9 straight under asymmetric Bubble pressure!
    {
        let b = Board::from_str("Td8c5h7s")?;
        let oop = mk_range(
            "TT,88,77,55,J9s,96s,T8s,T7s,87s,85s,75s,ATs,KTs,QTs,JTs,T9s,A8s,98s,A7s,76s,65s,99,66,A9s,K9s,Q9s",
            &b,
        )?;
        let ip = mk_range(
            "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,AKo,AQo,AJo,KQo",
            &b,
        )?;
        let icm = IcmConfig::new(
            1000,
            2600,
            2600,
            vec![1200.0, 4800.0],
            vec![50.0, 30.0, 20.0],
        )?;
        out.push((
            "micro_lead_icm_t857".to_string(),
            "ICM-Micro".to_string(),
            PublicState {
                street: Street::Turn,
                board: b,
                pot: 1000,
                oop_stack: 2600,
                ip_stack: 2600,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            },
            oop,
            ip,
            Some(icm),
            RakeConfig::NONE,
        ));
    }
    Ok(out)
}

/// Non-Circular Exact 44-River Turn Continuum Reference Benchmark for Phase 3A `TurnGamePlan`!
///
/// Compares:
/// - `BaseTurn`: Static Match abstraction (`[0.50, 1.25]`, `Donk[0.50]`, `Raise[2.5x]`)
/// - `TurnGP-Ex`: Mode B `TurnGamePlan` with Exact 48-River backend (`leaf_eval = None`)
/// - `TurnGP-VN` (optional, when `turn_vnet` is provided, ChipEV spots): Mode B `TurnGamePlan`
///   with `turn_end_v7` Neural backend (`lambda_good = 1.5`)
///
/// Evaluates EVERY strategy inside the **Exact 44-River Turn Continuum Reference Union Tree**
/// (ZERO ValueNet in evaluator!) across BOTH fixed Pass-2 iterations (`budget_ms = 0`) AND
/// equal total wall-clock budget (`budget_ms > 0`, Pass-1 planning deducted from Pass-2!).
#[allow(clippy::too_many_arguments)]
pub fn run_bench_turn_gameplan(
    turn_vnet: Option<Arc<dyn LeafValueEvaluator>>,
    pass2_iters: u32,
    budget_ms: u64,
    scout_k: usize,
    scout_iters: u32,
    suite: &str,
) -> Result<(), String> {
    run_bench_turn_gameplan_with_prior(
        turn_vnet,
        None,
        pass2_iters,
        budget_ms,
        scout_k,
        scout_iters,
        suite,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_bench_turn_gameplan_with_prior(
    turn_vnet: Option<Arc<dyn LeafValueEvaluator>>,
    sizing_prior: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
    pass2_iters: u32,
    budget_ms: u64,
    scout_k: usize,
    scout_iters: u32,
    suite: &str,
) -> Result<(), String> {
    let mut spots: Vec<(
        String,
        String,
        PublicState,
        RangeSpec,
        RangeSpec,
        Option<IcmConfig>,
        RakeConfig,
    )> = Vec::new();
    if suite == "all" || suite == "micro" {
        spots.extend(build_4_micro_turn_lead_spots()?);
    }
    if suite == "all" || suite == "stress12" {
        for sp in build_12_turn_stress_suite()? {
            let st = sp.root_state();
            spots.push((
                sp.name,
                sp.category,
                st,
                sp.oop_range,
                sp.ip_range,
                sp.icm,
                sp.rake,
            ));
        }
    }

    let gp_cfg = TurnGamePlanConfig {
        scout_target_combos: scout_k,
        scout_iterations: scout_iters,
        kappa_leaf: 0.00025,
        max_raises: TurnGamePlanConfig::default().max_raises,
        eval_max_raises: None,
    };

    println!(
        "\n=== Phase 3A TurnGamePlan Exact 44-River Continuum Benchmark (suite={suite}, n={}, pass2_iters={pass2_iters}, budget_ms={budget_ms}, scout_K={scout_k}, scout_it={scout_iters}, max_raises={}) ===",
        spots.len(),
        gp_cfg.max_raises,
    );
    println!(
        "{:<21} {:<9} | {:>8} {:>9} {:>9} | {:>7} | {:<26} | {:<24}",
        "Spot", "Cat", "Base(mP)", "TGP-Ex", "TGP-VN", "ms(Ex)", "OOP TurnGP-Ex", "IP TurnGP-Ex"
    );
    println!("{}", "-".repeat(126));

    let mut base_sum = 0.0f64;
    let mut gp_ex_sum = 0.0f64;
    let mut gp_vn_sum = 0.0f64;
    let mut gp_vn_n = 0usize;
    let mut gp_mc_sum = 0.0f64;
    let mut gp_mc_ms_sum = 0.0f64;
    let mut gp_mc_n = 0usize;
    let mut gp_ex_ms_sum = 0.0f64;
    let mut micro_lead_spots = 0usize;
    let mut micro_lead_discovered = 0usize;
    let mut micro_base_sum = 0.0f64;
    let mut micro_gp_sum = 0.0f64;

    let solve_single_turn_tree = |pub_st: &PublicState,
                                  oop_r: &RangeSpec,
                                  ip_r: &RangeSpec,
                                  icm: Option<&IcmConfig>,
                                  rake: RakeConfig,
                                  plan_opt: Option<&TurnGamePlan>,
                                  plan_ms: f64|
     -> Result<(NodeLocalCfrSolver, u32), String> {
        let eff = pub_st.oop_stack.min(pub_st.ip_stack);
        let spr = eff as f32 / pub_st.pot.max(1) as f32;
        let min_bet = (pub_st.pot / 20).clamp(10, 100);
        let river_bets = if spr <= 3.5 {
            vec![BetSizeSpec::PotFraction(0.75), BetSizeSpec::AllIn]
        } else {
            vec![BetSizeSpec::PotFraction(0.75)]
        };
        let abs = ActionAbstraction {
            min_bet,
            flop: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                donk_bet_sizes: Vec::new(),
            },
            turn: StreetTemplate {
                first_bet_sizes: if spr <= 2.5 {
                    vec![
                        BetSizeSpec::PotFraction(0.50),
                        BetSizeSpec::PotFraction(1.00),
                        BetSizeSpec::AllIn,
                    ]
                } else {
                    vec![
                        BetSizeSpec::PotFraction(0.50),
                        BetSizeSpec::PotFraction(1.25),
                    ]
                },
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
            },
            river: StreetTemplate {
                first_bet_sizes: river_bets,
                donk_bet_sizes: Vec::new(),
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: vec![RaiseSizeSpec::PreviousBetMultiplier(2.5)],
                max_raises_per_street: gp_cfg.max_raises,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 2.0,
                force_all_in_threshold: 0.20,
                merging_threshold: 0.12,
            },
        };
        let mut tb = TreeBuilder::new(TreeTemplate {
            action_abstraction: abs,
            chance_expansion: ChanceExpansion::Isomorphic,
        })
        .map_err(|e| format!("TreeBuilder::new(bench): {e:?}"))?;
        if let Some(plan) = plan_opt {
            // Faithfully mirror live `HunlAgent`: Hero plays `T_H*` against Villain's FULL
            // fixed high-deterrence grid `T_V^det+` (NEVER dropping Villain's deterrence!).
            tb = plan.apply_to_tree_builder_with_min_raises(tb, spr, None, gp_cfg.max_raises);
        }
        let (tree, _) = tb
            .build_from_state_with_forced_path(
                pub_st.clone(),
                oop_r.clone(),
                ip_r.clone(),
                DepthLimit::None,
                &[],
                Some(0),
            )
            .map_err(|e| format!("build_from_state(bench): {e:?}"))?;
        let mut solver = NodeLocalCfrSolver::new(tree, oop_r.clone(), ip_r.clone())?;
        if let Some(icm_cfg) = icm {
            solver.set_icm(icm_cfg.clone())?;
        } else if rake.is_raked() {
            solver.set_rake(rake)?;
        }
        let cfr_cfg = RealCfrConfig {
            iterations: if budget_ms > 0 { 1024 } else { pass2_iters },
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 3.5,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        let iters_done = if budget_ms > 0 {
            let rem = (budget_ms as f64 - plan_ms).max(40.0) as u64;
            let sum = solver.run_for_budget_with_deadline(
                cfr_cfg,
                Duration::from_millis(rem),
                12,
                None,
                0,
                None,
            )?;
            sum.iterations
        } else {
            solver.run_with_progress(cfr_cfg, |_| {})?;
            pass2_iters
        };
        Ok((solver, iters_done))
    };

    let solve_and_eval_turn = |pub_st: &PublicState,
                               oop_r: &RangeSpec,
                               ip_r: &RangeSpec,
                               icm: Option<&IcmConfig>,
                               rake: RakeConfig,
                               plan_oop: Option<&TurnGamePlan>,
                               plan_ip: Option<&TurnGamePlan>|
     -> Result<(f32, u32), String> {
        let min_bet = (pub_st.pot / 20).clamp(10, 100);
        match (plan_oop, plan_ip) {
            (None, None) => {
                let (s, it) =
                    solve_single_turn_tree(pub_st, oop_r, ip_r, icm, rake, None, 0.0)?;
                let (eval, _) = eval_turn_public_state_in_continuum_ref(
                    pub_st,
                    oop_r,
                    ip_r,
                    icm,
                    rake,
                    min_bet,
                    &s,
                    gp_cfg.max_raises,
                )?;
                Ok((eval.metric_mpot, it))
            }
            (Some(po), Some(pi)) => {
                // Solve OOP's REAL live tree `(T_OOP*, T_V^det(IP))` AND IP's REAL live tree
                // `(T_V^det(OOP), T_IP*)` independently with each player's own Pass-1 deduction!
                let (s_o, it_o) = solve_single_turn_tree(
                    pub_st,
                    oop_r,
                    ip_r,
                    icm,
                    rake,
                    Some(po),
                    po.scout_ms,
                )?;
                let (s_i, it_i) = solve_single_turn_tree(
                    pub_st,
                    oop_r,
                    ip_r,
                    icm,
                    rake,
                    Some(pi),
                    pi.scout_ms,
                )?;
                let (eval, _) = eval_turn_asymmetric_pair_in_continuum_ref(
                    pub_st,
                    oop_r,
                    ip_r,
                    icm,
                    rake,
                    min_bet,
                    &s_o,
                    &s_i,
                    gp_cfg.max_raises,
                )?;
                Ok((eval.metric_mpot, (it_o + it_i) / 2))
            }
            _ => Err("invalid plan pair".to_string()),
        }
    };

    for (name, cat, pub_st, oop_r, ip_r, icm, rake) in &spots {
        let (base_mp, _) =
            solve_and_eval_turn(pub_st, oop_r, ip_r, icm.as_ref(), *rake, None, None)?;
        let po_ex = plan_turn_game_tree(
            pub_st,
            oop_r,
            ip_r,
            Player::Oop,
            None,
            icm.as_ref(),
            *rake,
            gp_cfg,
        )?;
        let pi_ex = plan_turn_game_tree(
            pub_st,
            oop_r,
            ip_r,
            Player::Ip,
            None,
            icm.as_ref(),
            *rake,
            gp_cfg,
        )?;
        let avg_ex_ms = 0.5 * (po_ex.scout_ms + pi_ex.scout_ms);
        let (gp_ex_mp, _) = solve_and_eval_turn(
            pub_st,
            oop_r,
            ip_r,
            icm.as_ref(),
            *rake,
            Some(&po_ex),
            Some(&pi_ex),
        )?;

        let gp_vn_str = if let Some(ref vn) = turn_vnet {
            if (icm.is_none() && !rake.is_raked()) || vn.supports_utility_curve() {
                let po_vn = plan_turn_game_tree(
                    pub_st,
                    oop_r,
                    ip_r,
                    Player::Oop,
                    Some(Arc::clone(vn)),
                    icm.as_ref(),
                    *rake,
                    gp_cfg,
                )?;
                let pi_vn = plan_turn_game_tree(
                    pub_st,
                    oop_r,
                    ip_r,
                    Player::Ip,
                    Some(Arc::clone(vn)),
                    icm.as_ref(),
                    *rake,
                    gp_cfg,
                )?;
                let (mp_vn, _) = solve_and_eval_turn(
                    pub_st,
                    oop_r,
                    ip_r,
                    icm.as_ref(),
                    *rake,
                    Some(&po_vn),
                    Some(&pi_vn),
                )?;
                gp_vn_sum += mp_vn as f64;
                gp_vn_n += 1;
                format!("{mp_vn:9.2}")
            } else {
                format!("{:>9}", "N/A")
            }
        } else {
            format!("{:>9}", "-")
        };

        base_sum += base_mp as f64;
        gp_ex_sum += gp_ex_mp as f64;
        gp_ex_ms_sum += avg_ex_ms;
        if pub_st.can_donk {
            micro_lead_spots += 1;
            micro_base_sum += base_mp as f64;
            micro_gp_sum += gp_ex_mp as f64;
            if has_small_turn_bet(&po_ex.hero_turn_bets) {
                micro_lead_discovered += 1;
            }
        }

        let mut mc_tag = String::new();
        if let Some(ref sp) = sizing_prior {
            let po_mc = sp.propose_turn_plan(
                pub_st,
                oop_r,
                ip_r,
                Player::Oop,
                icm.as_ref(),
                *rake,
                gp_cfg.max_raises,
            )?;
            let pi_mc = sp.propose_turn_plan(
                pub_st,
                oop_r,
                ip_r,
                Player::Ip,
                icm.as_ref(),
                *rake,
                gp_cfg.max_raises,
            )?;
            let mc_ms = 0.5 * (po_mc.scout_ms + pi_mc.scout_ms);
            let (mp_mc, _) = solve_and_eval_turn(
                pub_st,
                oop_r,
                ip_r,
                icm.as_ref(),
                *rake,
                Some(&po_mc),
                Some(&pi_mc),
            )?;
            gp_mc_sum += mp_mc as f64;
            gp_mc_ms_sum += mc_ms;
            gp_mc_n += 1;
            mc_tag = format!(" | MC={mp_mc:6.2} ({mc_ms:.2}m) [{}/{}]", po_mc.name, pi_mc.name);
        }

        println!(
            "{:<21} {:<9} | {:8.2} {:9.2} {} | {:6.1}m | {:<26} | {:<24}{}",
            name,
            cat,
            base_mp,
            gp_ex_mp,
            gp_vn_str,
            avg_ex_ms,
            &po_ex.name[..po_ex.name.len().min(26)],
            &pi_ex.name[..pi_ex.name.len().min(24)],
            mc_tag,
        );
    }

    let n = spots.len().max(1) as f64;
    let base_mean = base_sum / n;
    let ex_mean = gp_ex_sum / n;
    let ex_delta = (ex_mean - base_mean) / base_mean.max(1e-6) * 100.0;
    println!("{}", "-".repeat(126));
    println!(
        "OVERALL MEAN ({} spots) | BaseTurn={:.2} mPot | TurnGP-Ex={:.2} mPot ({:+.1}%) | Avg Scout={:.1} ms",
        spots.len(),
        base_mean,
        ex_mean,
        ex_delta,
        gp_ex_ms_sum / n,
    );
    if gp_vn_n > 0 {
        println!(
            "NEURAL BACKEND ({} spots) | TurnGP-VN={:.2} mPot",
            gp_vn_n,
            gp_vn_sum / gp_vn_n as f64,
        );
    }
    if gp_mc_n > 0 {
        let mc_mean = gp_mc_sum / gp_mc_n as f64;
        println!(
            "MODE C DISTILLED PRIOR ({} spots) | TurnGP-MC={:.2} mPot (vs Base: {:+.1}%, vs ModeB-Ex: {:+.1}%) | Avg Scout={:.2} ms",
            gp_mc_n,
            mc_mean,
            (mc_mean - base_mean) / base_mean.max(1e-6) * 100.0,
            (mc_mean - ex_mean) / ex_mean.max(1e-6) * 100.0,
            gp_mc_ms_sum / gp_mc_n as f64,
        );
    }
    if micro_lead_spots > 0 {
        let mb = micro_base_sum / micro_lead_spots as f64;
        let mg = micro_gp_sum / micro_lead_spots as f64;
        println!(
            "MICRO-TURN-LEAD SUBSET ({} can_donk spots) | Base={:.2} -> TurnGP-Ex={:.2} mPot ({:+.1}%) | Micro-Lead Discovered: {}/{}",
            micro_lead_spots,
            mb,
            mg,
            (mg - mb) / mb.max(1e-6) * 100.0,
            micro_lead_discovered,
            micro_lead_spots,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pokedr_core::LeafEvalContext;

    /// Deliberately suit-asymmetric mock Turn ValueNet to prove canonicalization + orbit
    /// compression makes `plan_turn_game_tree` BIT-EXACT (`0.0`) across all suit permutations!
    #[derive(Debug)]
    struct SuitNoisyMockTurnVNet;

    impl LeafValueEvaluator for SuitNoisyMockTurnVNet {
        fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String> {
            let mut o = vec![0.0f32; ctx.oop_combos.len()];
            let mut i = vec![0.0f32; ctx.ip_combos.len()];
            self.evaluate_leaf_both(ctx, &mut o, &mut i)?;
            match ctx.update_player {
                Player::Oop => out.copy_from_slice(&o),
                Player::Ip => out.copy_from_slice(&i),
            }
            Ok(())
        }

        fn evaluate_leaf_both(
            &self,
            ctx: &LeafEvalContext<'_>,
            out_oop: &mut [f32],
            out_ip: &mut [f32],
        ) -> Result<(), String> {
            let pot = ctx.pot as f32;
            let oc = ctx.oop_total_commit as f32;
            let ic = ctx.ip_total_commit as f32;
            let sum_i: f32 = ctx.ip_reach.iter().sum();
            let sum_o: f32 = ctx.oop_reach.iter().sum();
            let board_bias = ctx
                .board
                .cards()
                .iter()
                .map(|c| (c.suit as u8 as f32) * 0.004)
                .sum::<f32>();
            for (k, cw) in ctx.oop_combos.iter().enumerate() {
                let s = ((cw.first.rank as u8 as f32) + (cw.second.rank as u8 as f32)) / 24.0;
                let eq = (0.30 + 0.40 * s + board_bias).clamp(0.05, 0.95);
                out_oop[k] = sum_i * (eq * pot - oc);
            }
            for (k, cw) in ctx.ip_combos.iter().enumerate() {
                let s = ((cw.first.rank as u8 as f32) + (cw.second.rank as u8 as f32)) / 24.0;
                let eq = (0.30 + 0.40 * s - board_bias).clamp(0.05, 0.95);
                out_ip[k] = sum_o * (eq * pot - ic);
            }
            Ok(())
        }

        fn supports_utility_curve(&self) -> bool {
            true
        }

        fn evaluate_leaf_both_with_curve(
            &self,
            ctx: &LeafEvalContext<'_>,
            _curve: &LeafUtilityCurve,
            out_oop: &mut [f32],
            out_ip: &mut [f32],
        ) -> Result<(), String> {
            self.evaluate_leaf_both(ctx, out_oop, out_ip)
        }
    }

    #[test]
    fn turn_orbit_preserving_compression_preserves_mass_and_exact_suit_symmetry() {
        let b = Board::from_str("Qs8s3c4d").expect("board");
        let oop = RangeSpec::from_str(
            "AA,KK,QQ,JJ,TT,99,88,77,66,AKs,AQs,AJs,ATs,A9s,A8s,KQs,KJs,QJs,JTs,T9s,98s,87s,76s,65s",
        )
        .expect("oop")
        .without_board_conflicts(&b);
        let ip = RangeSpec::from_str(
            "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,AKo,AQo,KQo",
        )
        .expect("ip")
        .without_board_conflicts(&b);

        let orig_o: f32 = oop.combos().iter().map(|c| c.weight).sum();
        let orig_i: f32 = ip.combos().iter().map(|c| c.weight).sum();
        let (co, ci) = compress_turn_ranges_orbit_preserving(&b, &oop, &ip, 28);
        let new_o: f32 = co.combos().iter().map(|c| c.weight).sum();
        let new_i: f32 = ci.combos().iter().map(|c| c.weight).sum();

        assert!((orig_o - new_o).abs() < 1e-3, "oop mass drifted: {orig_o} vs {new_o}");
        assert!((orig_i - new_i).abs() < 1e-3, "ip mass drifted: {orig_i} vs {new_i}");
        assert!(co.combos().len() <= 40);
        assert!(ci.combos().len() <= 40);

        let group = turn_board_and_range_symmetry_group(&b, &oop, &ip);
        assert!(!group.is_empty());
        let map_o: std::collections::HashMap<u16, f32> = co
            .combos()
            .iter()
            .map(|c| (canonical_pair_u16(c.first, c.second), c.weight))
            .collect();
        for perm in &group {
            for cw in co.combos() {
                let k = canonical_pair_u16(perm.apply_card(cw.first), perm.apply_card(cw.second));
                let w2 = *map_o.get(&k).expect("G-orbit broken");
                assert!((cw.weight - w2).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn plan_turn_game_tree_exact_bit_exact_suit_symmetry_kill4() {
        let cfg = TurnGamePlanConfig {
            scout_target_combos: 20,
            scout_iterations: 8,
            kappa_leaf: 0.0010,
            max_raises: 1,
            eval_max_raises: None,
        };
        let oop_str = "88,77,66,T8s,97s,87s,76s,65s,A9s,K9s,Q9s,J9s,T9s,98s";
        let ip_str = "AA,KK,QQ,JJ,TT,AKs,AQs,AJs,KQs,KJs,QJs,JTs,T9s";

        for (b1s, b2s, can_donk) in [
            ("9s7d4c6h", "9h7c4s6d", true),
            ("QdQs6h4c", "QsQd6c4h", false),
        ] {
            let b1 = Board::from_str(b1s).expect("b1");
            let b2 = Board::from_str(b2s).expect("b2");
            let o1 = RangeSpec::from_str(oop_str).unwrap().without_board_conflicts(&b1);
            let i1 = RangeSpec::from_str(ip_str).unwrap().without_board_conflicts(&b1);
            let o2 = RangeSpec::from_str(oop_str).unwrap().without_board_conflicts(&b2);
            let i2 = RangeSpec::from_str(ip_str).unwrap().without_board_conflicts(&b2);
            let st1 = PublicState {
                street: Street::Turn,
                board: b1,
                pot: 1000,
                oop_stack: 3200,
                ip_stack: 3200,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk,
                player: Player::Oop,
            };
            let mut st2 = st1.clone();
            st2.board = b2;
            for hero in [Player::Oop, Player::Ip] {
                let p1 = plan_turn_game_tree(&st1, &o1, &i1, hero, None, None, RakeConfig::NONE, cfg)
                    .expect("p1");
                let p2 = plan_turn_game_tree(&st2, &o2, &i2, hero, None, None, RakeConfig::NONE, cfg)
                    .expect("p2");
                assert_eq!(p1.name, p2.name, "Kill #4 exact Turn name mismatch {b1s} vs {b2s}");
                assert_eq!(p1.hero_turn_bets, p2.hero_turn_bets);
                assert_eq!(p1.hero_turn_raises, p2.hero_turn_raises);
                assert_eq!(p1.villain_turn_raises, p2.villain_turn_raises);
                assert_eq!(p1.scout_score.to_bits(), p2.scout_score.to_bits());
            }
        }
    }

    #[test]
    fn plan_turn_game_tree_vnet_bit_exact_suit_symmetry_kill4() {
        let cfg = TurnGamePlanConfig {
            scout_target_combos: 20,
            scout_iterations: 8,
            kappa_leaf: 0.0010,
            max_raises: 1,
            eval_max_raises: None,
        };
        let eval: Arc<dyn LeafValueEvaluator> = Arc::new(SuitNoisyMockTurnVNet);
        let b1 = Board::from_str("Kh8d5d5s").unwrap();
        let b2 = Board::from_str("Ks8c5c5h").unwrap();
        let oop_str = "88,55,A5s,K5s,85s,75s,65s,KQs,KJs,KTs,A8s,87s,76s";
        let ip_str = "AA,KK,QQ,JJ,TT,AKs,AQs,AJs,KQs,KJs,QJs,JTs";
        let o1 = RangeSpec::from_str(oop_str).unwrap().without_board_conflicts(&b1);
        let i1 = RangeSpec::from_str(ip_str).unwrap().without_board_conflicts(&b1);
        let o2 = RangeSpec::from_str(oop_str).unwrap().without_board_conflicts(&b2);
        let i2 = RangeSpec::from_str(ip_str).unwrap().without_board_conflicts(&b2);
        let st1 = PublicState {
            street: Street::Turn,
            board: b1,
            pot: 1200,
            oop_stack: 4000,
            ip_stack: 4000,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let mut st2 = st1.clone();
        st2.board = b2;
        for hero in [Player::Oop, Player::Ip] {
            let p1 = plan_turn_game_tree(
                &st1,
                &o1,
                &i1,
                hero,
                Some(Arc::clone(&eval)),
                None,
                RakeConfig::NONE,
                cfg,
            )
            .expect("p1");
            let p2 = plan_turn_game_tree(
                &st2,
                &o2,
                &i2,
                hero,
                Some(Arc::clone(&eval)),
                None,
                RakeConfig::NONE,
                cfg,
            )
            .expect("p2");
            assert_eq!(p1.name, p2.name);
            assert_eq!(p1.hero_turn_bets, p2.hero_turn_bets);
            assert_eq!(p1.scout_score.to_bits(), p2.scout_score.to_bits());
        }
    }

    #[test]
    fn plan_turn_game_tree_builds_valid_trees_and_preserves_villain_deterrence() {
        let spots = build_4_micro_turn_lead_spots().expect("spots");
        let cfg = TurnGamePlanConfig {
            scout_target_combos: 20,
            scout_iterations: 10,
            kappa_leaf: 0.0010,
            max_raises: 2,
            eval_max_raises: None,
        };
        let (_, _, ref st, ref oop, ref ip, ref icm, rake) = spots[0];
        let spr = st.oop_stack.min(st.ip_stack) as f32 / st.pot.max(1) as f32;
        for hero in [Player::Oop, Player::Ip] {
            let plan = plan_turn_game_tree(st, oop, ip, hero, None, icm.as_ref(), rake, cfg)
                .expect("plan");
            assert!(plan.villain_turn_bets.len() >= 3);
            assert!(!plan.villain_turn_raises.is_empty());
            if hero == Player::Ip {
                assert!(
                    plan.villain_donk_bets.len() >= 2,
                    "IP must defend against Villain Turn micro-lead + standard donk"
                );
            }
            let tb = TreeBuilder::new(base_turn_scout_template(spr, 50)).unwrap();
            let tb = plan.apply_to_tree_builder(tb, spr, Some((0.20, hero == Player::Ip)));
            let tree = tb
                .build_from_state(st.clone(), oop.clone(), ip.clone(), DepthLimit::None)
                .expect("exact 48-river tree");
            assert!(tree.stats().decisions > 10);
        }
    }

    #[test]
    fn offline_turn_critic_eval_max_raises_2_builds_reachable_bet_raise_reraise_tree() {
        // Gate R2-G5 (Astra P1-1): verify that offline Turn Critic scoring (`eval_max_raises = Some(2)`)
        // ACTUALLY builds and solves candidate trees containing a reachable `Bet -> Raise -> Re-raise`
        // sequence (`raises_this_street >= 2`), whereas fast online scouting (`eval_max_raises = None`)
        // stays capped at `raises_this_street <= 1`!
        let spots = build_4_micro_turn_lead_spots().expect("spots");
        let (_, _, ref st, ref oop, ref ip, _, rake) = spots[0];
        let spr = st.oop_stack.min(st.ip_stack) as f32 / st.pot.max(1) as f32;
        assert!(spr >= 3.0, "test spot must be deep enough for Bet->Raise->Re-raise");

        let max_turn_raises_in_tree = |eval_cap: u8| -> u8 {
            let mut tmpl = base_turn_scout_template(spr, 50);
            tmpl.action_abstraction.raise.max_raises_per_street = eval_cap;
            let stub = TurnGamePlan {
                name: "GateR2G5".into(),
                hero: Player::Oop,
                hero_turn_bets: vec![BetSizeSpec::PotFraction(0.33)],
                hero_apply_on_donk: true,
                hero_turn_raises: vec![RaiseSizeSpec::PotFraction(0.75), RaiseSizeSpec::AllIn],
                hero_max_raises: eval_cap,
                villain_turn_bets: vec![BetSizeSpec::PotFraction(0.66)],
                villain_donk_bets: vec![BetSizeSpec::PotFraction(0.33)],
                villain_turn_raises: vec![RaiseSizeSpec::PotFraction(0.75), RaiseSizeSpec::AllIn],
                villain_max_raises: eval_cap,
                scout_hero_ev_pot: 0.0,
                scout_leaves: 0,
                scout_score: 0.0,
                scout_ms: 0.0,
                candidate_scores: Vec::new(),
            };
            let tb = TreeBuilder::new(tmpl).unwrap();
            let tb = stub.apply_to_tree_builder(tb, spr, None);
            let tree = tb
                .build_from_state(st.clone(), oop.clone(), ip.clone(), DepthLimit::BeforeChance(Street::Turn))
                .unwrap();
            tree.nodes
                .iter()
                .map(|n| n.state.raises_this_street)
                .max()
                .unwrap_or(0)
        };
        assert_eq!(max_turn_raises_in_tree(1), 1, "1-raise scout cap must stop at 1 raise");
        assert!(
            max_turn_raises_in_tree(2) >= 2,
            "2-raise offline scoring tree MUST contain a reachable Bet->Raise->Re-raise node!"
        );

        // Also verify `plan_turn_game_tree_with_evals` with `eval_max_raises = Some(2)` genuinely
        // evaluates deeper 2-raise trees (including non-all-in Turn 3-bet -> Call leaves on SPR=8.0)
        // and changes candidate EV labels relative to 1-raise scoring (`eval_max_raises = None`)!
        let mut deep_st = st.clone();
        deep_st.oop_stack = 8_000;
        deep_st.ip_stack = 8_000;
        let cfg_1 = TurnGamePlanConfig {
            scout_target_combos: 16,
            scout_iterations: 6,
            kappa_leaf: 0.00025,
            max_raises: 2,
            eval_max_raises: None,
        };
        let cfg_2 = TurnGamePlanConfig {
            eval_max_raises: Some(2),
            ..cfg_1
        };
        let (_, evals_1) = plan_turn_game_tree_with_evals(&deep_st, oop, ip, Player::Oop, None, None, rake, cfg_1, false).unwrap();
        let (_, evals_2) = plan_turn_game_tree_with_evals(&deep_st, oop, ip, Player::Oop, None, None, rake, cfg_2, false).unwrap();
        let max_lf_1 = evals_1.iter().map(|e| e.n_leaves).max().unwrap_or(0);
        let max_lf_2 = evals_2.iter().map(|e| e.n_leaves).max().unwrap_or(0);
        assert!(
            max_lf_2 > max_lf_1,
            "eval_max_raises=Some(2) on SPR=8 must evaluate strictly deeper 2-raise trees: lf2={max_lf_2} vs lf1={max_lf_1}"
        );
    }
}
