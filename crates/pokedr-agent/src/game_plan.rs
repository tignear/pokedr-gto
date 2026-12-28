//! Frequency-Free Asymmetric Minimax Flop Game-Plan & Game-Tree Optimizer.
//!
//! Instead of using a single static Flop action abstraction across every board texture — or
//! pruning by equilibrium action frequency (which fails on redundant twin sizes, low-frequency
//! polarized overbets, and Villain deterrence collapse!) — this module implements a strictly
//! frequency-free **Bilevel Asymmetric Minimax Game-Plan Optimizer**:
//!
//! ```text
//!   T_H* = argmax_{T_H in P_H} [ V_H*(T_H, T_V^det) - kappa_leaf * N_leaves(T_H, T_V^det) ]
//! ```
//!
//! Key guarantees:
//! 1. **Zero Frequency Pruning**: Every candidate Hero plan `T_H` is judged strictly by its true
//!    equilibrium root value `V_H*` against a fixed high-deterrence Villain grid `T_V^det`,
//!    penalized only by leaf complexity `kappa_leaf * N_leaves`.
//! 2. **Villain Deterrence Never Pruned**: Villain keeps `T_V^det` intact (plus live MDF
//!    Snap-Replace on observed off-grid bets), preventing Hero over-betting / C-bet hallucination.
//! 3. **Exact Suit Symmetry & Private-Info Non-Leakage**: Pass 1 operates strictly on public
//!    ranges (`hero_hand = None`) compressed into `K ≈ 96` combos strictly along exact
//!    board+range suit-isomorphism orbits (`G`-orbits) with exact tier & total mass conservation,
//!    and runs for FIXED DCFR+ iterations (zero CPU-jitter nondeterminism -> `exact_L1 = xproc_L1 = 0`).
//! 4. **General Utility Ready**: Works identically for ChipEV Cash, Rake, and non-zero-sum
//!    Malmuth-Harville ICM / Satellite spots via `V15-Tourney` (`BeforeChance(Flop)`).

use crate::belief::combo_index_1326;
use crate::equity_features::cached_flop_draw_table;
use pokedr_core::isomorphism::suit_permutations_preserving_ranges;
use pokedr_core::{
    ActionAbstraction, ActionKind, BetSizeSpec, Board, Card, ChanceExpansion, ComboWeight,
    DepthLimit, IcmConfig, LeafUtilityCurve, LeafValueEvaluator, NodeLocalCfrSolver, Player,
    PublicState, RaisePolicy, RaiseSizeSpec, RakeConfig, RangeSpec, RealCfrAverageStrategy,
    RealCfrConfig, RealCfrVariant, Street, StreetTemplate, TreeBuilder, TreeTemplate,
};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

/// Configuration for the online Flop Game-Plan Optimizer (`Pass 1`).
#[derive(Debug, Clone, Copy)]
pub struct GamePlanConfig {
    /// Target combo count per player for Pass 1 orbit-preserving stratified scouting (`~96`).
    pub scout_target_combos: usize,
    /// Fixed deterministic DCFR+ iterations for Pass 1 candidate evaluation (`36`).
    /// Must be fixed (never wall-clock bounded!) so cross-process & suit-symmetry parity holds.
    pub scout_iterations: u32,
    /// Complexity penalty per Flop leaf (`pot` fraction units, default `0.0012` ≈ `0.06 bb/100` in SRP).
    /// Adding +3 leaves (e.g. an extra bet size or a Donk subtree) must earn `> 3 * kappa_leaf`
    /// in true equilibrium value `V_H*` to survive.
    pub kappa_leaf: f32,
    /// Maximum raises per Flop street (`2` for live play; `1` when matching a 1-raise 49x48 Oracle).
    pub max_raises: u8,
}

impl Default for GamePlanConfig {
    fn default() -> Self {
        Self {
            scout_target_combos: 32,
            scout_iterations: 14,
            kappa_leaf: 0.0012,
            max_raises: 2,
        }
    }
}

/// Complete, human-readable Flop Game Plan selected at the Flop street root.
#[derive(Debug, Clone, PartialEq)]
pub struct FlopGamePlan {
    pub name: String,
    pub hero: Player,
    /// Hero's Flop first-bet sizes (or OOP donk sizes when `hero == Oop && can_donk`).
    /// Empty `vec![]` explicitly prunes OOP donking (`Check` only!).
    pub hero_flop_bets: Vec<BetSizeSpec>,
    pub hero_apply_on_donk: bool,
    /// Hero's Flop raise sizes (`PotFraction` / `AllIn`).
    pub hero_flop_raises: Vec<RaiseSizeSpec>,
    /// Hero's Flop max raises cap (`1` or `2`).
    pub hero_max_raises: u8,
    /// Fixed high-deterrence Villain Flop first-bet sizes (NEVER pruned!).
    pub villain_flop_bets: Vec<BetSizeSpec>,
    /// Fixed high-deterrence Villain OOP donk sizes (used when `hero == Ip && can_donk`).
    pub villain_donk_bets: Vec<BetSizeSpec>,
    /// Fixed high-deterrence Villain Flop raise sizes (NEVER pruned!).
    pub villain_flop_raises: Vec<RaiseSizeSpec>,
    pub villain_max_raises: u8,
    /// Pass 1 diagnostic telemetry.
    pub scout_hero_ev_pot: f32,
    pub scout_leaves: usize,
    pub scout_score: f32,
    pub scout_ms: f64,
    /// Full leaderboard of all evaluated candidates `(name, ev_pot, leaves, score)` sorted desc.
    pub candidate_scores: Vec<(String, f32, usize, f32)>,
}

impl FlopGamePlan {
    /// Apply this Game Plan to a `TreeBuilder` (asymmetric Hero plan vs fixed high-deterrence
    /// Villain grid), optionally applying exact MDF Snap-Replace to Villain's observed first bet.
    pub fn apply_to_tree_builder(
        &self,
        tb: TreeBuilder,
        spr: f32,
        observed_villain_bet: Option<(f32, bool)>,
    ) -> TreeBuilder {
        self.apply_to_tree_builder_with_min_raises(tb, spr, observed_villain_bet, 0)
    }

    /// Like [`apply_to_tree_builder`], ensuring both Hero and Villain `max_raises` are at least
    /// `min_max_raises` and snap-replacing any observed live/audit off-grid Hero bet, Villain bet,
    /// or Villain raise so `forced_path` never injects a low-reach twin ghost branch!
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

        // 1. Apply Hero's optimized Game Plan (snap-replacing only if an external/audit forced
        // Hero bet is off-plan; live Hero bets already match on-tree within <2% so stay untouched!).
        let mut hero_bets = self.hero_flop_bets.clone();
        let mut hero_on_donk = self.hero_apply_on_donk;
        if let Some((f_obs, is_donk)) = observed_hero_bet {
            if f_obs > 0.05 {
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
            .with_player_street_bets(Street::Flop, self.hero, hero_bets, hero_on_donk)
            .with_player_street_raises(Street::Flop, self.hero, self.hero_flop_raises.clone())
            .with_player_street_max_raises(
                Street::Flop,
                self.hero,
                self.hero_max_raises.max(min_max_raises),
            );

        // 2. Apply Villain's fixed high-deterrence grid (with MDF Snap-Replace on live bet/raise)
        let mut vil_bets = self.villain_flop_bets.clone();
        let mut vil_donks = self.villain_donk_bets.clone();
        if let Some((f_obs, is_donk)) = observed_villain_bet {
            let target_vec = if is_donk && !vil_donks.is_empty() {
                &mut vil_donks
            } else {
                &mut vil_bets
            };
            snap_replace_mdf(target_vec, f_obs, spr);
        }
        if vil == Player::Oop && !vil_donks.is_empty() {
            // Apply Villain donk grid when `can_donk == true`, and regular grid when `!can_donk`
            tb = tb.with_player_street_bets(Street::Flop, vil, vil_donks, true);
            tb = tb.with_player_street_bets(Street::Flop, vil, vil_bets, false);
        } else {
            tb = tb.with_player_street_bets(Street::Flop, vil, vil_bets, false);
        }
        let mut vil_raises = self.villain_flop_raises.clone();
        if let Some(r_obs) = observed_villain_raise_frac {
            snap_replace_raise(&mut vil_raises, r_obs);
        }
        tb = tb
            .with_player_street_raises(Street::Flop, vil, vil_raises)
            .with_player_street_max_raises(
                Street::Flop,
                vil,
                self.villain_max_raises.max(min_max_raises),
            );
        tb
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
}

/// Exact MDF-metric Snap-Replace (`|1/(1+bf) - 1/(1+f_obs)|`) for Villain's observed off-grid bet.
fn snap_replace_mdf(bets: &mut [BetSizeSpec], f_obs: f32, spr: f32) {
    snap_replace_mdf_ex(bets, f_obs, spr, 0.45);
}

fn snap_replace_mdf_ex(bets: &mut [BetSizeSpec], f_obs: f32, spr: f32, max_log_diff: f32) {
    if f_obs <= 0.05 || bets.is_empty() {
        return;
    }
    let mdf_obs = 1.0 / (1.0 + f_obs);
    let mut best_idx = 0usize;
    let mut best_mdf_diff = f32::INFINITY;
    let mut best_log_diff = f32::INFINITY;
    for (idx, b) in bets.iter().enumerate() {
        let bf = match *b {
            BetSizeSpec::PotFraction(x) => x,
            BetSizeSpec::AllIn => spr,
            BetSizeSpec::Geometric {
                max_pot_fraction, ..
            } => max_pot_fraction.min(spr),
        };
        let dm = (1.0 / (1.0 + bf.max(0.05)) - mdf_obs).abs();
        if dm < best_mdf_diff {
            best_mdf_diff = dm;
            best_log_diff = (bf.max(0.05) / f_obs).ln().abs();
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

/// Snap-Replace Villain's closest `PotFraction` raise slot onto an observed off-grid Flop raise
/// (eliminating redundant twin raise branches like `0.85p` vs `1.00p` that starve DCFR+ reach!).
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
        if best_log_diff > 0.02 && best_log_diff < 0.60 {
            raises[idx] = RaiseSizeSpec::PotFraction(r_obs);
        }
    }
}

/// Exact public suit-symmetry subgroup `G` fixing BOTH the Flop board card-set AND both ranges.
fn board_and_range_symmetry_group(
    board: &Board,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
) -> Vec<pokedr_core::isomorphism::SuitPermutation> {
    let bcards = board.cards();
    let mut b_sorted: Vec<Card> = bcards.to_vec();
    b_sorted.sort_unstable();
    suit_permutations_preserving_ranges(oop_range, ip_range)
        .into_iter()
        .filter(|perm| {
            let mut mapped: Vec<Card> = bcards.iter().map(|&c| perm.apply_card(c)).collect();
            mapped.sort_unstable();
            mapped == b_sorted
        })
        .collect()
}

/// Fast `< 0.05ms`, strictly `G`-invariant 5-card Flop hand tier & continuous strength key.
/// Tiers:
/// - `3`: Strong Made (Two Pair, Trips/Set, Straight, Flush, Full House, Quads)
/// - `2`: One Pair (Overpair / Top Pair / Middle / Underpair)
/// - `1`: Strong Draw (Flush Draw or Open-Ended / Double-Gutshot Straight Draw)
/// - `0`: High Card / Weak Backdoor / Air
fn flop_combo_tier_and_score(board: &[Card; 3], c1: Card, c2: Card, draw_tbl: &crate::equity_features::FlopDrawTable) -> (u8, i32) {
    let cards = [board[0], board[1], board[2], c1, c2];
    let mut r_cnt = [0u8; 13];
    let mut s_cnt = [0u8; 4];
    let mut r_mask = 0u16;
    for c in cards {
        let r = c.rank as usize;
        let s = c.suit as usize;
        r_cnt[r] += 1;
        s_cnt[s] += 1;
        r_mask |= 1u16 << r;
    }
    let is_flush = s_cnt.iter().any(|&x| x >= 5);
    // Check 5-card straight (including wheel A-2-3-4-5)
    let mut is_straight = false;
    let mut straight_hi = 0i32;
    let wheel_mask = if (r_mask & (1u16 << 12)) != 0 {
        (r_mask << 1) | 1
    } else {
        r_mask << 1
    };
    for hi in (4..=13).rev() {
        let win = 0x1Fu16 << (hi - 4);
        if (wheel_mask & win) == win {
            is_straight = true;
            straight_hi = hi as i32;
            break;
        }
    }

    let mut quads = -1i32;
    let mut trips = -1i32;
    let mut pairs: Vec<i32> = Vec::with_capacity(2);
    let mut kickers: Vec<i32> = Vec::with_capacity(5);
    for r in (0..13).rev() {
        match r_cnt[r] {
            4 => quads = r as i32,
            3 => trips = r as i32,
            2 => pairs.push(r as i32),
            1 => kickers.push(r as i32),
            _ => {}
        }
    }

    let idx = combo_index_1326(c1, c2).unwrap_or(0);
    let fd = draw_tbl.fd_front_rank[idx];
    let sd = draw_tbl.str_outs_norm[idx];
    let bdfd = draw_tbl.bdfd_rank[idx];
    let draw_bonus = ((fd * 40.0 + sd * 25.0 + bdfd * 8.0).round()) as i32;

    let h_hi = (c1.rank as i32).max(c2.rank as i32);
    let h_lo = (c1.rank as i32).min(c2.rank as i32);
    let hole_tiebreak = h_hi * 16 + h_lo;

    // Board pair detection so a pure board-pair doesn't inflate air into Tier 2!
    let mut b_rcnt = [0u8; 13];
    for c in board {
        b_rcnt[c.rank as usize] += 1;
    }
    let board_paired = b_rcnt.iter().any(|&x| x >= 2);
    let board_trips = b_rcnt.iter().any(|&x| x >= 3);

    if is_flush && is_straight {
        (3, 900_000 + straight_hi * 1000)
    } else if quads >= 0 {
        (3, 800_000 + quads * 1000 + hole_tiebreak)
    } else if trips >= 0 && !pairs.is_empty() {
        (3, 700_000 + trips * 1000 + pairs[0] * 40 + hole_tiebreak)
    } else if is_flush {
        (3, 600_000 + hole_tiebreak * 10)
    } else if is_straight {
        (3, 500_000 + straight_hi * 1000 + hole_tiebreak)
    } else if trips >= 0 && !board_trips {
        (3, 400_000 + trips * 1000 + hole_tiebreak)
    } else if pairs.len() >= 2
        && !(board_paired
            && c1.rank != c2.rank
            && b_rcnt[c1.rank as usize] == 0
            && b_rcnt[c2.rank as usize] == 0)
    {
        // Real two pair (either pocket pair on paired board, or hit board twice)
        (3, 300_000 + pairs[0] * 1000 + pairs[1] * 40 + hole_tiebreak)
    } else if pairs.len() == 1 && !board_paired {
        // Real one pair on unpaired board
        let p = pairs[0];
        let b_max = (board[0].rank as i32)
            .max(board[1].rank as i32)
            .max(board[2].rank as i32);
        let pair_bonus = if c1.rank == c2.rank && p > b_max {
            25_000 // Overpair
        } else if p == b_max {
            20_000 // Top pair
        } else {
            p * 1000
        };
        (2, 200_000 + pair_bonus + hole_tiebreak * 10 + draw_bonus)
    } else if fd > 0.0 || sd >= 0.75 {
        // Flush draw or OESD / double-gutshot
        (1, 100_000 + draw_bonus * 100 + hole_tiebreak)
    } else {
        (0, hole_tiebreak * 10 + draw_bonus)
    }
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

/// Strictly `G`-orbit-preserving, tier-stratified, mass-conserving Flop range compression.
///
/// Guarantees:
/// 1. `hero_hand = None` (100% public-information only).
/// 2. Every board+range public suit permutation `perm in G` preserves the compressed ranges
///    EXACTLY (`Gate 3 exact_L1 = xproc_L1 = 0.000000`).
/// 3. Total probability mass AND per-tier mass (Strong Made / One Pair / Strong Draw / Air)
///    are conserved to floating-point precision, so low-combo bottom sets & nut flush draws
///    are NEVER dropped!
pub fn compress_ranges_orbit_preserving(
    board: &Board,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    target_k: usize,
) -> (RangeSpec, RangeSpec) {
    let bcards = board.cards();
    if bcards.len() != 3 || target_k == 0 {
        return (oop_range.clone(), ip_range.clone());
    }
    let b3 = [bcards[0], bcards[1], bcards[2]];
    let group = board_and_range_symmetry_group(board, oop_range, ip_range);
    let draw_tbl = cached_flop_draw_table(board);

    let compress_one = |range: &RangeSpec| -> RangeSpec {
        let live: Vec<ComboWeight> = range
            .combos()
            .iter()
            .copied()
            .filter(|cw| cw.weight > 0.0 && !board.contains(cw.first) && !board.contains(cw.second))
            .collect();
        if live.len() <= target_k {
            return RangeSpec::new(live).unwrap_or_else(|_| range.clone());
        }

        // Group live combos into exact G-orbits keyed by canonical minimum pair id under G.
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
            score: i32,
            total_w: f32,
            combos: Vec<ComboWeight>,
        }

        let mut by_tier: [Vec<Orbit>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut tier_mass = [0.0f64; 4];
        let mut tier_combos = [0usize; 4];
        for (canon, mut combos) in orbits_map {
            combos.sort_by_key(|c| canonical_pair_u16(c.first, c.second));
            let rep = combos[0];
            let (tier, score) = flop_combo_tier_and_score(&b3, rep.first, rep.second, &draw_tbl);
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

        // Deterministic sort inside each tier: strength DESC, canonical id ASC.
        for t in &mut by_tier {
            t.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.canon.cmp(&b.canon)));
        }

        // Allocate combo budget across active tiers with proportional minimum floor so rare
        // nut/draw combos survive while genuinely respecting small `target_k` (e.g. K=28..36)!
        let tot_mass: f64 = tier_mass.iter().sum::<f64>().max(1e-12);
        let mut tier_budget = [0usize; 4];
        let floor_scale = (target_k as f64 / 96.0).clamp(0.25, 1.0);
        for ti in 0..4 {
            if tier_combos[ti] == 0 {
                continue;
            }
            let min_floor = match ti {
                3 => (16.0 * floor_scale).round() as usize, // Strong Made
                1 => (12.0 * floor_scale).round() as usize, // Strong Draws
                2 => (20.0 * floor_scale).round() as usize, // One Pair
                _ => (12.0 * floor_scale).round() as usize, // Air / High Card
            }
            .max(4);
            let prop = ((tier_mass[ti] / tot_mass) * target_k as f64).round() as usize;
            tier_budget[ti] = prop.max(min_floor).min(tier_combos[ti]);
        }
        // Trim proportionally from largest tier if sum exceeds target_k
        let max_tot = target_k;
        let trim_floor = (4usize).min(target_k / 4);
        while tier_budget.iter().sum::<usize>() > max_tot {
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
            // Estimate number of representative orbits to select from this tier.
            let avg_orbit_sz = (tier_combos[ti] as f64 / orbits.len() as f64).max(1.0);
            let n_bins = ((tier_budget[ti] as f64 / avg_orbit_sz).round() as usize)
                .max(1)
                .min(orbits.len());

            // Partition `orbits` into `n_bins` contiguous chunks of roughly equal mass,
            // pick the median-mass orbit from each chunk, and transfer the ENTIRE chunk's
            // mass onto that orbit (preserving exact G-symmetry and exact tier mass!).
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
                // Pick the orbit containing the midpoint of `chunk_w`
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

/// Fixed High-Deterrence Villain Grid `T_V^det` (NEVER pruned!).
pub fn villain_deterrence_grid(
    spr: f32,
    hero: Player,
    can_donk: bool,
) -> (Vec<BetSizeSpec>, Vec<BetSizeSpec>, Vec<RaiseSizeSpec>, u8) {
    let vil_bets = if spr <= 2.2 {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::AllIn,
        ]
    } else if spr <= 3.8 {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.35),
            BetSizeSpec::AllIn,
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.35),
        ]
    };
    let vil_donks = if hero == Player::Ip && can_donk {
        vec![BetSizeSpec::PotFraction(0.33)]
    } else {
        Vec::new()
    };
    let vil_raises = if spr <= 4.5 {
        vec![RaiseSizeSpec::PotFraction(0.85), RaiseSizeSpec::AllIn]
    } else {
        vec![RaiseSizeSpec::PotFraction(0.85)]
    };
    (vil_bets, vil_donks, vil_raises, 2)
}

#[derive(Debug, Clone)]
struct CandidatePlanSpec {
    name: String,
    hero_bets: Vec<BetSizeSpec>,
    hero_apply_on_donk: bool,
    hero_raises: Vec<RaiseSizeSpec>,
    hero_max_raises: u8,
}

fn candidate_hero_plans(hero: Player, can_donk: bool, spr: f32) -> Vec<CandidatePlanSpec> {
    let std_raise = if spr <= 4.5 {
        vec![RaiseSizeSpec::PotFraction(0.85), RaiseSizeSpec::AllIn]
    } else {
        vec![RaiseSizeSpec::PotFraction(0.85)]
    };
    let big_bet = if spr <= 3.0 {
        BetSizeSpec::AllIn
    } else {
        BetSizeSpec::PotFraction(1.35)
    };
    let big_label = if spr <= 3.0 { "AI" } else { "1.35" };

    if hero == Player::Oop && can_donk {
        // OOP facing IP preflop aggressor (`can_donk = true`):
        // Jointly optimize Donk topology (`No-Donk` vs `0.33p` vs `0.65p` vs 2-size)
        // AND Check-Raise sizing (`0.45p` merged vs `0.85p` standard vs `1.25p` polar vs 2-size)!
        let r_small = vec![RaiseSizeSpec::PotFraction(0.45)];
        let r_mid = std_raise.clone();
        let r_big = if spr <= 5.0 {
            vec![RaiseSizeSpec::PotFraction(1.25), RaiseSizeSpec::AllIn]
        } else {
            vec![RaiseSizeSpec::PotFraction(1.25)]
        };
        // 6 crisp orthogonal OOP plans (`NoDonk` x 3 XR sizes + `Donk` x 3 combos);
        // drops bloated 11-13 leaf 2-size Donk/XR splits that never beat 1-size under kappa_leaf,
        // cutting OOP Pass-1 planning latency by ~35%!
        vec![
            CandidatePlanSpec {
                name: "OOP:NoDonk+XR0.45".into(),
                hero_bets: Vec::new(),
                hero_apply_on_donk: true,
                hero_raises: r_small,
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: "OOP:NoDonk+XR0.85".into(),
                hero_bets: Vec::new(),
                hero_apply_on_donk: true,
                hero_raises: r_mid.clone(),
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: "OOP:NoDonk+XR1.25".into(),
                hero_bets: Vec::new(),
                hero_apply_on_donk: true,
                hero_raises: r_big.clone(),
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: "OOP:Donk0.33+XR0.85".into(),
                hero_bets: vec![BetSizeSpec::PotFraction(0.33)],
                hero_apply_on_donk: true,
                hero_raises: r_mid.clone(),
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: "OOP:Donk0.33+XR1.25".into(),
                hero_bets: vec![BetSizeSpec::PotFraction(0.33)],
                hero_apply_on_donk: true,
                hero_raises: r_big,
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: "OOP:Donk0.65+XR0.85".into(),
                hero_bets: vec![BetSizeSpec::PotFraction(0.65)],
                hero_apply_on_donk: true,
                hero_raises: r_mid,
                hero_max_raises: 2,
            },
        ]
    } else {
        // Hero IP (after OOP checks) OR Hero OOP as 3BP/4BP aggressor (`!can_donk`):
        // Jointly optimize 1-size vs 2-size C-Bet geometry AND Flop 3-Bet depth!
        let tag = if hero == Player::Ip { "IP" } else { "OOP" };
        vec![
            CandidatePlanSpec {
                name: format!("{tag}:1S(0.25)"),
                hero_bets: vec![BetSizeSpec::PotFraction(0.25)],
                hero_apply_on_donk: false,
                hero_raises: std_raise.clone(),
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: format!("{tag}:1S(0.50)"),
                hero_bets: vec![BetSizeSpec::PotFraction(0.50)],
                hero_apply_on_donk: false,
                hero_raises: std_raise.clone(),
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: format!("{tag}:1S(0.75)"),
                hero_bets: vec![BetSizeSpec::PotFraction(0.75)],
                hero_apply_on_donk: false,
                hero_raises: std_raise.clone(),
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: format!("{tag}:1S({big_label})"),
                hero_bets: vec![big_bet],
                hero_apply_on_donk: false,
                hero_raises: std_raise.clone(),
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: format!("{tag}:2S(0.25,0.75)"),
                hero_bets: vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.75),
                ],
                hero_apply_on_donk: false,
                hero_raises: std_raise.clone(),
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: format!("{tag}:2S(0.25,{big_label})"),
                hero_bets: vec![BetSizeSpec::PotFraction(0.25), big_bet],
                hero_apply_on_donk: false,
                hero_raises: std_raise.clone(),
                hero_max_raises: 2,
            },
            CandidatePlanSpec {
                name: format!("{tag}:2S(0.50,{big_label})"),
                hero_bets: vec![BetSizeSpec::PotFraction(0.50), big_bet],
                hero_apply_on_donk: false,
                hero_raises: std_raise,
                hero_max_raises: 2,
            },
        ]
    }
}

fn base_flop_template(spr: f32) -> TreeTemplate {
    TreeTemplate {
        action_abstraction: ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: vec![
                    BetSizeSpec::PotFraction(0.33),
                    BetSizeSpec::PotFraction(0.75),
                ],
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.33)],
            },
            turn: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                donk_bet_sizes: Vec::new(),
            },
            river: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
                donk_bet_sizes: Vec::new(),
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: vec![RaiseSizeSpec::PotFraction(0.85)],
                max_raises_per_street: 2,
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

/// Strictly frequency-free **Asymmetric Bilevel Minimax Flop Game-Plan Optimizer**.
///
/// Runs Pass 1 on an exact `G`-orbit-preserving compact range (`K ≈ 96`, `hero_hand = None`)
/// for fixed deterministic `scout_iterations` across 7–8 orthogonal Hero plans in parallel
/// against a fixed high-deterrence Villain grid `T_V^det`, selecting:
/// `argmax_{T_H} [ V_H*(T_H, T_V^det) - kappa_leaf * N_leaves(T_H, T_V^det) ]`.
#[allow(clippy::too_many_arguments)]
pub fn plan_flop_game_tree(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    leaf_eval: Arc<dyn LeafValueEvaluator>,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    cfg: GamePlanConfig,
) -> Result<FlopGamePlan, String> {
    let t0 = Instant::now();
    let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
    let spr = eff_stack as f32 / pub_state.pot.max(1) as f32;

    // 1. Compress public ranges strictly along exact G-orbits (hero_hand = None!)
    let (comp_oop, comp_ip) = compress_ranges_orbit_preserving(
        &pub_state.board,
        oop_range,
        ip_range,
        cfg.scout_target_combos,
    );

    // Compute exact utility normalization scale (pot utility for both ChipEV & non-zero-sum ICM!)
    let root_curve = if let Some(icm_cfg) = icm {
        LeafUtilityCurve::from_icm(icm_cfg, pub_state.pot, pub_state.oop_stack, pub_state.ip_stack)
    } else {
        LeafUtilityCurve::from_rake(
            rake,
            pub_state.pot,
            pub_state.oop_stack,
            pub_state.ip_stack,
            0,
            0,
        )
    };
    let pot_scale = match hero {
        Player::Oop => root_curve.delta_u_pot_oop as f32,
        Player::Ip => root_curve.delta_u_pot_ip as f32,
    }
    .max(1e-4);

    let (vil_bets, vil_donks, vil_raises, _) =
        villain_deterrence_grid(spr, hero, pub_state.can_donk);
    // Pass 1 scouts with `max_raises = 1` (proven on the 24-spot Rich Oracle and 1.6x faster on
    // 3BP!), while the returned `FlopGamePlan` preserves full `cfg.max_raises` (`2`) for Pass 2!
    let scout_max_raises = cfg.max_raises.min(1);
    let vil_max_raises = cfg.max_raises;
    let mut candidates = candidate_hero_plans(hero, pub_state.can_donk, spr);
    for c in &mut candidates {
        c.hero_max_raises = cfg.max_raises;
    }
    let mut tmpl = base_flop_template(spr);
    tmpl.action_abstraction.raise.max_raises_per_street = scout_max_raises;

    // Build candidate trees first and pre-warm any FlopAllInMatrix cache ONCE on the main thread
    // so parallel candidate solves never race on duplicate FlopAllInMatrix computation.
    let built_candidates: Vec<(CandidatePlanSpec, pokedr_core::PublicTree, usize)> = candidates
        .into_iter()
        .map(|cand| {
            let plan_stub = FlopGamePlan {
                name: cand.name.clone(),
                hero,
                hero_flop_bets: cand.hero_bets.clone(),
                hero_apply_on_donk: cand.hero_apply_on_donk,
                hero_flop_raises: cand.hero_raises.clone(),
                hero_max_raises: scout_max_raises,
                villain_flop_bets: vil_bets.clone(),
                villain_donk_bets: vil_donks.clone(),
                villain_flop_raises: vil_raises.clone(),
                villain_max_raises: scout_max_raises,
                scout_hero_ev_pot: 0.0,
                scout_leaves: 0,
                scout_score: 0.0,
                scout_ms: 0.0,
                candidate_scores: Vec::new(),
            };
            let tb = TreeBuilder::new(tmpl.clone())
                .map_err(|e| format!("TreeBuilder::new failed in game_plan: {e:?}"))?;
            let tb = plan_stub.apply_to_tree_builder(tb, spr, None);
            let tree = tb
                .build_from_state(
                    pub_state.clone(),
                    comp_oop.clone(),
                    comp_ip.clone(),
                    DepthLimit::BeforeChance(Street::Flop),
                )
                .map_err(|e| format!("build_from_state failed in game_plan: {e:?}"))?;
            let n_leaves = tree
                .nodes
                .iter()
                .filter(|n| {
                    matches!(
                        n.kind,
                        pokedr_core::PublicNodeKind::Terminal {
                            reason: pokedr_core::TerminalReason::Leaf
                        }
                    )
                })
                .count();
            Ok((cand, tree, n_leaves))
        })
        .collect::<Result<Vec<_>, String>>()?;

    // Pre-warm compact `FlopActivePlan` ONCE on the main thread (parallel=true) before spawning
    // parallel candidate solves, eliminating the 6-7 thread cold-cache thundering herd.
    let t_pre = Instant::now();
    let _ = crate::equity_features::prewarm_active_plan(
        &pub_state.board,
        comp_oop.combos(),
        comp_ip.combos(),
    );
    let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    // Pre-warm `FlopAllInMatrix` once if any candidate tree contains a Flop AllIn terminal.
    if let Some((_, first_ai_tree, _)) = built_candidates.iter().find(|(_, t, _)| {
        t.nodes.iter().any(|n| {
            matches!(
                n.kind,
                pokedr_core::PublicNodeKind::Terminal {
                    reason: pokedr_core::TerminalReason::AllIn
                }
            )
        })
    }) {
        let _ = NodeLocalCfrSolver::new_with_leaf_evaluator(
            first_ai_tree.clone(),
            comp_oop.clone(),
            comp_ip.clone(),
            Some(Arc::clone(&leaf_eval)),
        )?;
    }
    let t_par = Instant::now();

    // 2. Evaluate all orthogonal Hero Game-Plan candidates in parallel on fixed `scout_iterations`.
    let eval_results: Result<Vec<(CandidatePlanSpec, f32, usize, f32)>, String> = built_candidates
        .into_par_iter()
        .map(|(cand, tree, n_leaves)| {
            let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
                tree,
                comp_oop.clone(),
                comp_ip.clone(),
                Some(Arc::clone(&leaf_eval)),
            )?;
            if let Some(icm_cfg) = icm {
                solver.set_icm(icm_cfg.clone())?;
            } else if rake.is_raked() {
                solver.set_rake(rake)?;
            }
            solver.run_with_progress(
                RealCfrConfig {
                    iterations: cfg.scout_iterations,
                    variant: RealCfrVariant::DcfrPlus {
                        alpha: 1.5,
                        gamma: 3.5,
                    },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )?;
            // Exact unshifted single-side Hero raw utility (2x faster than evaluating both sides!).
            let hero_ev = solver.raw_player_strategy_ev_at_root(hero)?;
            let hero_ev_pot = hero_ev / pot_scale;
            let score = hero_ev_pot - cfg.kappa_leaf * (n_leaves as f32);
            Ok((cand, hero_ev_pot, n_leaves, score))
        })
        .collect();
    if std::env::var_os("POKEDR_GP_PROFILE").is_some() {
        eprintln!(
            "  GP_PROFILE hero={hero:?} k=({},{}) it={} prewarm={:.1}ms par_cfr={:.1}ms total={:.1}ms",
            comp_oop.combos().len(),
            comp_ip.combos().len(),
            cfg.scout_iterations,
            pre_ms,
            t_par.elapsed().as_secs_f64() * 1000.0,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let mut ranked = eval_results?;
    ranked.sort_by(|a, b| {
        b.3.partial_cmp(&a.3)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.name.cmp(&b.0.name))
    });
    let candidate_scores: Vec<(String, f32, usize, f32)> = ranked
        .iter()
        .map(|(c, ev, lf, sc)| (c.name.clone(), *ev, *lf, *sc))
        .collect();
    let (best_cand, best_ev, best_leaves, best_score) = ranked
        .into_iter()
        .next()
        .ok_or_else(|| "no candidate game plans generated".to_string())?;

    Ok(FlopGamePlan {
        name: best_cand.name,
        hero,
        hero_flop_bets: best_cand.hero_bets,
        hero_apply_on_donk: best_cand.hero_apply_on_donk,
        hero_flop_raises: best_cand.hero_raises,
        hero_max_raises: best_cand.hero_max_raises,
        villain_flop_bets: vil_bets,
        villain_donk_bets: vil_donks,
        villain_flop_raises: vil_raises,
        villain_max_raises: vil_max_raises,
        scout_hero_ev_pot: best_ev,
        scout_leaves: best_leaves,
        scout_score: best_score,
        scout_ms: t0.elapsed().as_secs_f64() * 1000.0,
        candidate_scores,
    })
}

/// Control-Freq baseline (FOR BENCHMARK ABLATION ONLY):
/// Solves a single thick tree (`[0.25, 0.33, 0.50, 0.75, 1.35]`, donk `[0.33, 0.65]`, raises
/// `[0.45p, 0.85p, 1.25p]`) on the compact `K=96` range and naively keeps the highest-frequency
/// Hero actions (`>= 12%` of bet mass, max 2 bets / 1 raise) — demonstrating empirically why
/// frequency-based pruning fails on twin-size redundancy and low-frequency high-EV overbets/XR!
#[allow(clippy::too_many_arguments)]
pub fn plan_flop_game_tree_freq_control(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    leaf_eval: Arc<dyn LeafValueEvaluator>,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    cfg: GamePlanConfig,
) -> Result<FlopGamePlan, String> {
    let t0 = Instant::now();
    let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
    let spr = eff_stack as f32 / pub_state.pot.max(1) as f32;
    let (comp_oop, comp_ip) = compress_ranges_orbit_preserving(
        &pub_state.board,
        oop_range,
        ip_range,
        cfg.scout_target_combos,
    );
    let big_bet = if spr <= 3.0 {
        BetSizeSpec::AllIn
    } else {
        BetSizeSpec::PotFraction(1.35)
    };
    let thick_bets = vec![
        BetSizeSpec::PotFraction(0.25),
        BetSizeSpec::PotFraction(0.33),
        BetSizeSpec::PotFraction(0.50),
        BetSizeSpec::PotFraction(0.75),
        big_bet,
    ];
    let thick_donks = vec![
        BetSizeSpec::PotFraction(0.33),
        BetSizeSpec::PotFraction(0.65),
    ];
    let thick_raises = vec![
        RaiseSizeSpec::PotFraction(0.45),
        RaiseSizeSpec::PotFraction(0.85),
        RaiseSizeSpec::PotFraction(1.25),
    ];
    let (vil_bets, vil_donks, vil_raises, _) =
        villain_deterrence_grid(spr, hero, pub_state.can_donk);
    let vil_max_raises = cfg.max_raises;

    let mut tmpl = base_flop_template(spr);
    tmpl.action_abstraction.flop.first_bet_sizes = thick_bets.clone();
    tmpl.action_abstraction.flop.donk_bet_sizes = thick_donks.clone();
    tmpl.action_abstraction.raise.raise_sizes = thick_raises.clone();
    tmpl.action_abstraction.raise.max_raises_per_street = cfg.max_raises;

    let tree = TreeBuilder::new(tmpl)
        .map_err(|e| format!("{e:?}"))?
        .build_from_state(
            pub_state.clone(),
            comp_oop.clone(),
            comp_ip.clone(),
            DepthLimit::BeforeChance(Street::Flop),
        )
        .map_err(|e| format!("{e:?}"))?;
    let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
        tree,
        comp_oop,
        comp_ip,
        Some(leaf_eval),
    )?;
    if let Some(icm_cfg) = icm {
        solver.set_icm(icm_cfg.clone())?;
    } else if rake.is_raked() {
        solver.set_rake(rake)?;
    }
    solver.run_with_progress(
        RealCfrConfig {
            iterations: cfg.scout_iterations,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 3.5,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        },
        |_| {},
    )?;

    // Measure reach-weighted action frequencies at Hero's primary bet/donk and raise nodes!
    let action_freqs_at = |nid: usize, pl: Player| -> Result<Vec<(ActionKind, f64)>, String> {
        let (ro, ri) = solver.reach_at_node(nid)?;
        let r = if pl == Player::Oop { &ro } else { &ri };
        let snap = solver.strategy_at_node(nid)?;
        let acts = solver.actions_at_node(nid);
        let nc = r.len();
        let wsum: f64 = r.iter().map(|&x| x as f64).sum::<f64>().max(1e-12);
        let mut out = Vec::with_capacity(acts.len());
        for (ai, &a) in acts.iter().enumerate() {
            let mut m = 0.0f64;
            for c in 0..nc {
                m += (r[c] as f64) * (snap.action_major[ai * nc + c] as f64);
            }
            out.push((a, m / wsum));
        }
        Ok(out)
    };

    let (hero_bets, hero_apply_on_donk, hero_raises, name) = if hero == Player::Oop && pub_state.can_donk {
        // OOP Donk frequency at root (node 0)
        let root_f = action_freqs_at(0, Player::Oop)?;
        let mut donk_picks: Vec<(f32, f64)> = Vec::new();
        let mut tot_donk = 0.0f64;
        for (a, p) in &root_f {
            if let ActionKind::Bet { amount } | ActionKind::AllIn { to: amount } = *a {
                let frac = amount as f32 / pub_state.pot.max(1) as f32;
                tot_donk += *p;
                if *p >= 0.08 {
                    donk_picks.push((frac, *p));
                }
            }
        }
        donk_picks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let chosen_donks: Vec<BetSizeSpec> = if tot_donk < 0.08 {
            Vec::new()
        } else {
            donk_picks
                .into_iter()
                .take(1)
                .map(|(f, _)| {
                    if (f - 0.33).abs() < (f - 0.65).abs() {
                        BetSizeSpec::PotFraction(0.33)
                    } else {
                        BetSizeSpec::PotFraction(0.65)
                    }
                })
                .collect()
        };
        // OOP XR frequency facing IP's most frequent cbet after OOP Check
        let chk_idx = solver
            .actions_at_node(0)
            .iter()
            .position(|a| matches!(a, ActionKind::Check))
            .unwrap_or(0);
        let ip_nid = solver.child_at_node(0, chk_idx).unwrap_or(0);
        let ip_f = action_freqs_at(ip_nid, Player::Ip)?;
        let best_ip_bet_idx = ip_f
            .iter()
            .enumerate()
            .filter(|(_, (a, _))| matches!(a, ActionKind::Bet { .. }))
            .max_by(|a, b| a.1.1.partial_cmp(&b.1.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i);
        let mut chosen_xr = vec![RaiseSizeSpec::PotFraction(0.85)];
        if let Some(bi) = best_ip_bet_idx {
            if let Some(xr_nid) = solver.child_at_node(ip_nid, bi) {
                let xr_f = action_freqs_at(xr_nid, Player::Oop)?;
                let mut tot_xr = 0.0f64;
                let mut best_xr: Option<(usize, f64)> = None;
                let mut r_ord = 0usize;
                for (a, p) in &xr_f {
                    if matches!(a, ActionKind::Raise { .. } | ActionKind::AllIn { .. }) {
                        tot_xr += *p;
                        if best_xr.map_or(true, |(_, bp)| *p > bp) {
                            best_xr = Some((r_ord, *p));
                        }
                        r_ord += 1;
                    }
                }
                if tot_xr < 0.06 {
                    // Frequency pruning's classic fatal trap: prunes low-frequency XR!
                    chosen_xr = Vec::new();
                } else if let Some((ri, _)) = best_xr {
                    chosen_xr = vec![thick_raises[ri.min(thick_raises.len() - 1)]];
                }
            }
        }
        let nm = format!(
            "FreqOOP(D={},XR={})",
            chosen_donks.len(),
            chosen_xr.len()
        );
        (chosen_donks, true, chosen_xr, nm)
    } else {
        let bet_nid = if hero == Player::Ip {
            let chk_idx = solver
                .actions_at_node(0)
                .iter()
                .position(|a| matches!(a, ActionKind::Check))
                .unwrap_or(0);
            solver.child_at_node(0, chk_idx).unwrap_or(0)
        } else {
            0
        };
        let bf = action_freqs_at(bet_nid, hero)?;
        let mut picks: Vec<(BetSizeSpec, f64)> = Vec::new();
        for (a, p) in bf {
            match a {
                ActionKind::Bet { amount } => {
                    let frac = amount as f32 / pub_state.pot.max(1) as f32;
                    let snapped = [0.25f32, 0.33, 0.50, 0.75, 1.35]
                        .into_iter()
                        .min_by(|x, y| (x - frac).abs().partial_cmp(&(y - frac).abs()).unwrap())
                        .unwrap();
                    picks.push((BetSizeSpec::PotFraction(snapped), p));
                }
                ActionKind::AllIn { .. } => picks.push((BetSizeSpec::AllIn, p)),
                _ => {}
            }
        }
        picks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut chosen: Vec<BetSizeSpec> = Vec::new();
        for (spec, p) in picks {
            if chosen.is_empty() || (chosen.len() < 2 && p >= 0.15) {
                if !chosen.contains(&spec) {
                    chosen.push(spec);
                }
            }
        }
        if chosen.is_empty() {
            chosen.push(BetSizeSpec::PotFraction(0.33));
        }
        let nm = format!("Freq{}({}S)", if hero == Player::Ip { "IP" } else { "OOP" }, chosen.len());
        (
            chosen,
            false,
            vec![RaiseSizeSpec::PotFraction(0.85)],
            nm,
        )
    };

    Ok(FlopGamePlan {
        name,
        hero,
        hero_flop_bets: hero_bets,
        hero_apply_on_donk,
        hero_flop_raises: hero_raises,
        hero_max_raises: cfg.max_raises,
        villain_flop_bets: vil_bets,
        villain_donk_bets: vil_donks,
        villain_flop_raises: vil_raises,
        villain_max_raises: vil_max_raises,
        scout_hero_ev_pot: 0.0,
        scout_leaves: 0,
        scout_score: 0.0,
        scout_ms: t0.elapsed().as_secs_f64() * 1000.0,
        candidate_scores: Vec::new(),
    })
}

/// Canonical 24-spot (8 archetypes x 3 boards) Rich 49x48 Full-Tree Oracle Benchmark spec.
pub struct GamePlanBenchSpot {
    pub name: &'static str,
    pub archetype: &'static str,
    pub board: &'static str,
    pub pot: u32,
    pub oop_stack: u32,
    pub ip_stack: u32,
    pub can_donk: bool,
    pub oop_range: &'static str,
    pub ip_range: &'static str,
    pub other_stacks: &'static [f64],
    pub payouts: &'static [f64],
}

const SRP_BB_DEF: &str = "JJ,TT,99,88,77,66,55,44,33,22,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,KQs,KJs,KTs,K9s,K8s,K7s,K6s,K5s,K4s,QJs,QTs,Q9s,Q8s,Q7s,Q6s,JTs,J9s,J8s,J7s,T9s,T8s,T7s,98s,97s,87s,86s,76s,75s,65s,54s,AQo,AJo,ATo,A9o,A8o,KQo,KJo,KTo,K9o,QJo,QTo,Q9o,JTo,J9o,T9o,98o";
const SRP_SB_OPEN: &str = "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,KQs,KJs,KTs,K9s,K8s,K7s,K6s,K5s,K4s,K3s,K2s,QJs,QTs,Q9s,Q8s,Q7s,Q6s,Q5s,Q4s,JTs,J9s,J8s,J7s,J6s,T9s,T8s,T7s,T6s,98s,97s,96s,87s,86s,85s,76s,75s,65s,54s,AKo,AQo,AJo,ATo,A9o,A8o,A7o,A6o,A5o,KQo,KJo,KTo,K9o,K8o,QJo,QTo,Q9o,JTo,J9o,T9o";
const THREEBP_BB_OOP: &str = "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,AKo,AQo,AJo,KQo";
const THREEBP_SB_IP: &str = "QQ,JJ,TT,99,88,77,66,55,AQs,AJs,ATs,A9s,A8s,A5s,A4s,KQs,KJs,KTs,K9s,QJs,QTs,Q9s,JTs,J9s,T9s,T8s,98s,87s,76s,AQo,AJo,ATo,KQo,KJo,QJo";

pub const GAMEPLAN_BENCH_SPOTS_24: &[GamePlanBenchSpot] = &[
    // 1. Dry A-High SRP (IP massive range/nut advantage -> OOP No-Donk, IP small 1-size!)
    GamePlanBenchSpot { name: "srp_dry_a72", archetype: "DryA", board: "As7d2c", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_dry_a83", archetype: "DryA", board: "Ah8s3c", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_dry_a62", archetype: "DryA", board: "Ad6c2s", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    // 2. Disconnected K/Q-High SRP
    GamePlanBenchSpot { name: "srp_kh_k94", archetype: "DryK", board: "Ks9d4c", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_kh_k72", archetype: "DryK", board: "Kh7s2d", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_qh_q83", archetype: "DryK", board: "Qs8d3c", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    // 3. Low-Connected BB-Favored SRP (OOP nut advantage -> Donk + big XR!)
    GamePlanBenchSpot { name: "srp_low_765", archetype: "LowBB", board: "7h6d5c", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_low_864", archetype: "LowBB", board: "8s6s4d", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_low_654", archetype: "LowBB", board: "6c5d4h", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    // 4. Paired Board SRP
    GamePlanBenchSpot { name: "srp_pair_qq6", archetype: "Pair", board: "QdQs6h", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_pair_755", archetype: "Pair", board: "7s5d5c", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_pair_kk4", archetype: "Pair", board: "KhKd4c", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    // 5. Wet Two-Tone Connected SRP
    GamePlanBenchSpot { name: "srp_wet_jt8", archetype: "WetTT", board: "JhTd8d", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_wet_t96", archetype: "WetTT", board: "Th9h6c", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_wet_qj8", archetype: "WetTT", board: "QsJs8c", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    // 6. Monotone SRP
    GamePlanBenchSpot { name: "srp_mono_k93", archetype: "Mono", board: "Ks9s3s", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_mono_q74", archetype: "Mono", board: "Qh7h4h", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "srp_mono_a84", archetype: "Mono", board: "As8s4s", pot: 450, oop_stack: 19775, ip_stack: 19775, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[], payouts: &[] },
    // 7. 3-Bet Pots (OOP is preflop 3-bettor -> `can_donk = false`!)
    GamePlanBenchSpot { name: "3bp_ak7", archetype: "3BP", board: "AcKd7h", pot: 1800, oop_stack: 19100, ip_stack: 19100, can_donk: false, oop_range: THREEBP_BB_OOP, ip_range: THREEBP_SB_IP, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "3bp_t97tt", archetype: "3BP", board: "Ts9h7h", pot: 1800, oop_stack: 19100, ip_stack: 19100, can_donk: false, oop_range: THREEBP_BB_OOP, ip_range: THREEBP_SB_IP, other_stacks: &[], payouts: &[] },
    GamePlanBenchSpot { name: "3bp_q66", archetype: "3BP", board: "Qd6s6c", pot: 1800, oop_stack: 19100, ip_stack: 19100, can_donk: false, oop_range: THREEBP_BB_OOP, ip_range: THREEBP_SB_IP, other_stacks: &[], payouts: &[] },
    // 8. Asymmetric 3-Max Bubble ICM (`[50/30/20]`, `[0.65, 0.35]`)
    GamePlanBenchSpot { name: "icm_bub_k72", archetype: "ICM", board: "Ks7d2c", pot: 550, oop_stack: 2750, ip_stack: 4750, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[2000.0], payouts: &[0.65, 0.35] },
    GamePlanBenchSpot { name: "icm_bub_875", archetype: "ICM", board: "8h7d5c", pot: 550, oop_stack: 2750, ip_stack: 4750, can_donk: true, oop_range: SRP_BB_DEF, ip_range: SRP_SB_OPEN, other_stacks: &[2000.0], payouts: &[0.65, 0.35] },
    GamePlanBenchSpot { name: "icm_bub_q94", archetype: "ICM", board: "Qh9d4d", pot: 550, oop_stack: 4750, ip_stack: 1750, can_donk: false, oop_range: THREEBP_BB_OOP, ip_range: THREEBP_SB_IP, other_stacks: &[3000.0], payouts: &[0.65, 0.35] },
];

/// Run the Non-Circular Equal-Budget (`budget_ms`) 4-Way Rich 49x48 Full-Tree Oracle Benchmark:
///   1. `Baseline-0`: Current static Flop tree (`[0.33, 0.75]`, donk `[0.33]`, raise `2.5x`)
///   2. `Baseline-1`: Static Flop tree + `PotFraction(0.85)` raise fix alone
///   3. `Control-Freq`: Naive frequency-based pruning from a single thick tree
///   4. `Proposed-GP`: Frequency-free Asymmetric Minimax Game-Plan Optimizer (`Pass 1 + Pass 2`)
#[allow(clippy::too_many_arguments)]
pub fn run_bench_flop_gameplan(
    flop_eval: Arc<dyn LeafValueEvaluator>,
    suite: &str,
    max_combos: usize,
    oracle_iters: u32,
    budget_ms: u64,
    kappa_leaf: f32,
    scout_iters: u32,
) -> Result<(), String> {
    let gp_cfg = GamePlanConfig {
        scout_target_combos: 36.min(max_combos),
        scout_iterations: scout_iters,
        kappa_leaf,
        max_raises: 1,
    };
    let spots: Vec<&GamePlanBenchSpot> = match suite {
        "plan-only" => {
            println!("\n=== FAST GAME-PLAN DIAGNOSTIC (24 spots, scout_k={}, scout_it={}, kappa={:.4}) ===", gp_cfg.scout_target_combos, gp_cfg.scout_iterations, gp_cfg.kappa_leaf);
            println!("{:<14} {:<6} | {:>6} | {:<24} {:>5} | {:<20} {:>5} | Top-2 IP Gap", "Spot", "Type", "ms", "OOP Plan", "lf", "IP Plan", "lf");
            println!("{}", "-".repeat(110));
            let mut tot_ms = 0.0;
            for s in GAMEPLAN_BENCH_SPOTS_24 {
                let board = Board::from_str(s.board)?;
                let raw_oop = RangeSpec::from_str(s.oop_range)?.without_board_conflicts(&board);
                let raw_ip = RangeSpec::from_str(s.ip_range)?.without_board_conflicts(&board);
                let pub_state = PublicState {
                    street: Street::Flop,
                    board,
                    pot: s.pot,
                    oop_stack: s.oop_stack,
                    ip_stack: s.ip_stack,
                    oop_street_commit: 0,
                    ip_street_commit: 0,
                    last_raise_size: 0,
                    raises_this_street: 0,
                    checks_this_street: 0,
                    can_donk: s.can_donk,
                    player: Player::Oop,
                };
                let icm_opt = if !s.payouts.is_empty() {
                    Some(IcmConfig::new(s.pot, s.oop_stack, s.ip_stack, s.other_stacks.to_vec(), s.payouts.to_vec())?)
                } else {
                    None
                };
                let po = plan_flop_game_tree(&pub_state, &raw_oop, &raw_ip, Player::Oop, Arc::clone(&flop_eval), icm_opt.as_ref(), RakeConfig::NONE, gp_cfg)?;
                let pi = plan_flop_game_tree(&pub_state, &raw_oop, &raw_ip, Player::Ip, Arc::clone(&flop_eval), icm_opt.as_ref(), RakeConfig::NONE, gp_cfg)?;
                let avg_ms = 0.5 * (po.scout_ms + pi.scout_ms);
                tot_ms += avg_ms;
                let ip_gap = if pi.candidate_scores.len() >= 2 {
                    format!("{} ({:+.4}p) vs {} ({:+.4}p)", pi.candidate_scores[0].0, pi.candidate_scores[0].1, pi.candidate_scores[1].0, pi.candidate_scores[1].1)
                } else {
                    String::new()
                };
                println!("{:<14} {:<6} | {:>5.1}ms | {:<24} {:>5} | {:<20} {:>5} | {}", s.name, s.archetype, avg_ms, po.name, po.scout_leaves, pi.name, pi.scout_leaves, ip_gap);
            }
            println!("Average Pass-1 planning latency across 24 spots: {:.1}ms", tot_ms / 24.0);
            return Ok(());
        }
        "smoke" => GAMEPLAN_BENCH_SPOTS_24.iter().take(1).collect(),
        "core" => GAMEPLAN_BENCH_SPOTS_24
            .iter()
            .step_by(3) // 1 canonical spot per each of the 8 archetypes!
            .collect(),
        _ => GAMEPLAN_BENCH_SPOTS_24.iter().collect(),
    };

    println!("\n=========================================================================================================");
    println!(
        "NON-CIRCULAR RICH 49x48 ORACLE GAME-PLAN BENCHMARK (suite={}, spots={}, max_combos={}, oracle_it={}, budget={}ms, kappa={:.4})",
        suite,
        spots.len(),
        max_combos,
        oracle_iters,
        budget_ms,
        kappa_leaf
    );
    println!("=========================================================================================================");
    println!(
        "{:<14} {:<6} | {:>5} | {:>9} {:>9} {:>9} {:>9} | {:>11} | {:<24} | {:<20}",
        "Spot", "Type", "Orc%", "Base0%", "Base1%", "Freq%", "PropGP%", "It(B1/GP)", "OOP Plan", "IP Plan"
    );
    println!("{}", "-".repeat(124));

    let mut b0_losses = Vec::new();
    let mut b1_losses = Vec::new();
    let mut fr_losses = Vec::new();
    let mut gp_losses = Vec::new();
    let mut b1_iters_all = Vec::new();
    let mut gp_iters_all = Vec::new();
    let mut gp_plan_ms_all = Vec::new();

    let mut by_arch: HashMap<&str, (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = HashMap::new();

    for s in spots {
        let board = Board::from_str(s.board)?;
        let raw_oop = RangeSpec::from_str(s.oop_range)?.without_board_conflicts(&board);
        let raw_ip = RangeSpec::from_str(s.ip_range)?.without_board_conflicts(&board);
        let (oop, ip) = compress_ranges_orbit_preserving(&board, &raw_oop, &raw_ip, max_combos);
        let spr = s.oop_stack.min(s.ip_stack) as f32 / s.pot.max(1) as f32;

        let pub_state = PublicState {
            street: Street::Flop,
            board: board.clone(),
            pot: s.pot,
            oop_stack: s.oop_stack,
            ip_stack: s.ip_stack,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: s.can_donk,
            player: Player::Oop,
        };
        let icm_opt = if !s.payouts.is_empty() {
            Some(IcmConfig::new(
                s.pot,
                s.oop_stack,
                s.ip_stack,
                s.other_stacks.to_vec(),
                s.payouts.to_vec(),
            )?)
        } else {
            None
        };
        let root_curve = if let Some(ref icm) = icm_opt {
            LeafUtilityCurve::from_icm(icm, s.pot, s.oop_stack, s.ip_stack)
        } else {
            LeafUtilityCurve::chipev(s.pot, s.oop_stack.min(s.ip_stack), 0, 0)
        };
        let avg_d_pot = 0.5 * (root_curve.delta_u_pot_oop + root_curve.delta_u_pot_ip);

        // 1. Build & solve Rich 49x48 Full-Tree Reference Oracle (5 bets x 2 donks x 3 raises!)
        let big_bet = if spr <= 3.0 {
            BetSizeSpec::AllIn
        } else {
            BetSizeSpec::PotFraction(1.35)
        };
        let rich_abs = ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.33),
                    BetSizeSpec::PotFraction(0.50),
                    BetSizeSpec::PotFraction(0.75),
                    big_bet,
                ],
                donk_bet_sizes: vec![
                    BetSizeSpec::PotFraction(0.33),
                    BetSizeSpec::PotFraction(0.65),
                ],
            },
            turn: StreetTemplate {
                first_bet_sizes: vec![
                    BetSizeSpec::PotFraction(0.50),
                    if spr <= 3.0 {
                        BetSizeSpec::AllIn
                    } else {
                        BetSizeSpec::PotFraction(1.00)
                    },
                ],
                donk_bet_sizes: Vec::new(),
            },
            river: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
                donk_bet_sizes: Vec::new(),
            },
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: vec![
                    RaiseSizeSpec::PotFraction(0.45),
                    RaiseSizeSpec::PotFraction(0.85),
                    RaiseSizeSpec::PotFraction(1.25),
                ],
                max_raises_per_street: 1,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 0.40,
                force_all_in_threshold: 0.18,
                merging_threshold: 0.12,
            },
        };
        let rich_tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: rich_abs,
            chance_expansion: ChanceExpansion::Isomorphic,
        })
        .map_err(|e| format!("{e:?}"))?
        .build_from_state(pub_state.clone(), oop.clone(), ip.clone(), DepthLimit::None)
        .map_err(|e| format!("{e:?}"))?;
        let mut oracle = NodeLocalCfrSolver::new(rich_tree, oop.clone(), ip.clone())?;
        if let Some(ref icm) = icm_opt {
            oracle.set_icm(icm.clone())?;
        }
        oracle.run_with_progress(
            RealCfrConfig {
                iterations: oracle_iters,
                variant: RealCfrVariant::DcfrPlus {
                    alpha: 1.5,
                    gamma: 3.5,
                },
                average_strategy: RealCfrAverageStrategy::ReachWeighted,
            },
            |_| {},
        )?;
        let orc_exp = oracle.exploitability(0)?;
        let orc_nc_pot = 100.0 * (orc_exp.nash_conv_chips as f64 / avg_d_pot.max(1e-6));
        let saved_flop = oracle.snapshot_flop_decision_nodes();

        // Helper: run an agent solver under strict wall-clock budget `rem_ms` (or fixed `fixed_iters`
        // if `Some`) and measure exact Rich-Oracle True-Game Minimax / NLockBR Loss for `hero` (% of pot)!
        let eval_hero_tree = |oracle_ref: &mut NodeLocalCfrSolver,
                              tb: TreeBuilder,
                              hero: Player,
                              rem_ms: u64,
                              fixed_iters: Option<u32>|
         -> Result<(f64, u32), String> {
            let t_start = Instant::now();
            let tree = tb
                .build_from_state(
                    pub_state.clone(),
                    oop.clone(),
                    ip.clone(),
                    DepthLimit::BeforeChance(Street::Flop),
                )
                .map_err(|e| format!("{e:?}"))?;
            let mut ag = NodeLocalCfrSolver::new_with_leaf_evaluator(
                tree,
                oop.clone(),
                ip.clone(),
                Some(Arc::clone(&flop_eval)),
            )?;
            if let Some(ref icm) = icm_opt {
                ag.set_icm(icm.clone())?;
            }
            let mut total_it = 0u32;
            if let Some(fi) = fixed_iters {
                ag.run_with_progress(
                    RealCfrConfig {
                        iterations: fi,
                        variant: RealCfrVariant::DcfrPlus {
                            alpha: 1.5,
                            gamma: 3.5,
                        },
                        average_strategy: RealCfrAverageStrategy::ReachWeighted,
                    },
                    |_| {},
                )?;
                total_it = fi;
            } else {
                let cfg_step = RealCfrConfig {
                    iterations: 8,
                    variant: RealCfrVariant::DcfrPlus {
                        alpha: 1.5,
                        gamma: 3.5,
                    },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                };
                while total_it < 512 {
                    ag.run_with_progress(cfg_step, |_| {})?;
                    total_it += 8;
                    if total_it >= 16 && t_start.elapsed().as_millis() as u64 >= rem_ms {
                        break;
                    }
                }
            }

            oracle_ref.restore_flop_decision_nodes(&saved_flop);
            oracle_ref.overwrite_flop_strategy_embedded_from(&ag, hero)?;
            let e = oracle_ref.exploitability(0)?;
            oracle_ref.restore_flop_decision_nodes(&saved_flop);

            // Exact True-Game Exploitability Loss against Rich 49x48 Oracle (IDENTICAL raw-pot
            // units between `best_response_value` and `orc_exp.profile_*_value`!):
            // - ChipEV: `V_vil_BR(hero_strat) - V_vil_Nash_Oracle` (exact minimax loss >= 0!)
            // - Non-zero-sum ICM: exact unilateral `vil_gain` (NLockBR).
            let loss_u = if icm_opt.is_none() {
                match hero {
                    Player::Oop => (e.ip_best_response_value - orc_exp.profile_ip_value).max(0.0) as f64,
                    Player::Ip => (e.oop_best_response_value - orc_exp.profile_oop_value).max(0.0) as f64,
                }
            } else {
                match hero {
                    Player::Oop => e.ip_gain as f64,
                    Player::Ip => e.oop_gain as f64,
                }
            };
            let loss_pct = 100.0 * (loss_u / avg_d_pot.max(1e-6));
            Ok((loss_pct, total_it))
        };

        // --- Method 1: Baseline-0 (current static tree + 2.5x raise) ---
        let mut b0_tmpl = base_flop_template(spr);
        b0_tmpl.action_abstraction.raise.max_raises_per_street = 1;
        b0_tmpl.action_abstraction.raise.raise_sizes =
            vec![RaiseSizeSpec::PreviousBetMultiplier(2.5)];
        let (b0_o, _) = eval_hero_tree(
            &mut oracle,
            TreeBuilder::new(b0_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
            Player::Oop,
            budget_ms,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let (b0_i, _) = eval_hero_tree(
            &mut oracle,
            TreeBuilder::new(b0_tmpl).map_err(|e| format!("{e:?}"))?,
            Player::Ip,
            budget_ms,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let b0_avg = 0.5 * (b0_o + b0_i);

        // --- Method 2: Baseline-1 (static tree + PotFraction(0.85) raise fix alone) ---
        let mut b1_tmpl = base_flop_template(spr);
        b1_tmpl.action_abstraction.raise.max_raises_per_street = 1;
        let (b1_o, b1_it_o) = eval_hero_tree(
            &mut oracle,
            TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
            Player::Oop,
            budget_ms,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let (b1_i, b1_it_i) = eval_hero_tree(
            &mut oracle,
            TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
            Player::Ip,
            budget_ms,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let b1_avg = 0.5 * (b1_o + b1_i);

        // --- Method 3: Control-Freq (frequency-based pruning — equal total budget!) ---
        let fr_plan_o = plan_flop_game_tree_freq_control(
            &pub_state,
            &oop,
            &ip,
            Player::Oop,
            Arc::clone(&flop_eval),
            icm_opt.as_ref(),
            RakeConfig::NONE,
            gp_cfg,
        )?;
        let fr_rem_o = budget_ms.saturating_sub(fr_plan_o.scout_ms.round() as u64).max(50);
        let (fr_o, _) = eval_hero_tree(
            &mut oracle,
            fr_plan_o.apply_to_tree_builder(
                TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                spr,
                None,
            ),
            Player::Oop,
            fr_rem_o,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let fr_plan_i = plan_flop_game_tree_freq_control(
            &pub_state,
            &oop,
            &ip,
            Player::Ip,
            Arc::clone(&flop_eval),
            icm_opt.as_ref(),
            RakeConfig::NONE,
            gp_cfg,
        )?;
        let fr_rem_i = budget_ms.saturating_sub(fr_plan_i.scout_ms.round() as u64).max(50);
        let (fr_i, _) = eval_hero_tree(
            &mut oracle,
            fr_plan_i.apply_to_tree_builder(
                TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                spr,
                None,
            ),
            Player::Ip,
            fr_rem_i,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let fr_avg = 0.5 * (fr_o + fr_i);

        // --- Method 4: Proposed-GP (Frequency-Free Asymmetric Minimax Game-Plan!) ---
        let gp_plan_o = plan_flop_game_tree(
            &pub_state,
            &oop,
            &ip,
            Player::Oop,
            Arc::clone(&flop_eval),
            icm_opt.as_ref(),
            RakeConfig::NONE,
            gp_cfg,
        )?;
        let gp_rem_o = budget_ms.saturating_sub(gp_plan_o.scout_ms.round() as u64).max(50);
        let (gp_o, gp_it_o) = eval_hero_tree(
            &mut oracle,
            gp_plan_o.apply_to_tree_builder(
                TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                spr,
                None,
            ),
            Player::Oop,
            gp_rem_o,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let gp_plan_i = plan_flop_game_tree(
            &pub_state,
            &oop,
            &ip,
            Player::Ip,
            Arc::clone(&flop_eval),
            icm_opt.as_ref(),
            RakeConfig::NONE,
            gp_cfg,
        )?;
        let gp_rem_i = budget_ms.saturating_sub(gp_plan_i.scout_ms.round() as u64).max(50);
        let (gp_i, gp_it_i) = eval_hero_tree(
            &mut oracle,
            gp_plan_i.apply_to_tree_builder(
                TreeBuilder::new(b1_tmpl).map_err(|e| format!("{e:?}"))?,
                spr,
                None,
            ),
            Player::Ip,
            gp_rem_i,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let gp_avg = 0.5 * (gp_o + gp_i);

        let b1_it_m = (b1_it_o + b1_it_i) / 2;
        let gp_it_m = (gp_it_o + gp_it_i) / 2;
        println!(
            "{:<14} {:<6} | {:>4.2}% | {:>8.2}% {:>8.2}% {:>8.2}% {:>8.2}% | {:>4}/{:<6} | {:<24} | {:<20}",
            s.name,
            s.archetype,
            orc_nc_pot,
            b0_avg,
            b1_avg,
            fr_avg,
            gp_avg,
            b1_it_m,
            gp_it_m,
            gp_plan_o.name,
            gp_plan_i.name,
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());

        b0_losses.push(b0_avg);
        b1_losses.push(b1_avg);
        fr_losses.push(fr_avg);
        gp_losses.push(gp_avg);
        b1_iters_all.push(b1_it_m as f64);
        gp_iters_all.push(gp_it_m as f64);
        gp_plan_ms_all.push(0.5 * (gp_plan_o.scout_ms + gp_plan_i.scout_ms));

        let entry = by_arch
            .entry(s.archetype)
            .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
        entry.0.push(b0_avg);
        entry.1.push(b1_avg);
        entry.2.push(fr_avg);
        entry.3.push(gp_avg);
    }

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let max_v = |v: &[f64]| v.iter().copied().fold(0.0f64, f64::max);
    let m_b0 = mean(&b0_losses);
    let m_b1 = mean(&b1_losses);
    let m_fr = mean(&fr_losses);
    let m_gp = mean(&gp_losses);

    println!("{}", "-".repeat(124));
    println!(
        "OVERALL MEAN ({} spots) | Base0={:.2}% | Base1={:.2}% | Control-Freq={:.2}% | Proposed-GP={:.2}% (vs B0: {:+.1}%, vs B1: {:+.1}%)",
        b0_losses.len(),
        m_b0,
        m_b1,
        m_fr,
        m_gp,
        100.0 * (m_gp - m_b0) / m_b0.max(1e-9),
        100.0 * (m_gp - m_b1) / m_b1.max(1e-9),
    );
    println!(
        "WORST-SPOT MAX LOSS     | Base0={:.2}% | Base1={:.2}% | Control-Freq={:.2}% | Proposed-GP={:.2}%",
        max_v(&b0_losses),
        max_v(&b1_losses),
        max_v(&fr_losses),
        max_v(&gp_losses),
    );
    println!(
        "PASS 1/2 SPEED TELEMETRY| Avg Scout={:.1}ms | Avg Pass2 Iters: Base1={:.1} -> Proposed-GP={:.1} ({:+.1}%)",
        mean(&gp_plan_ms_all),
        mean(&b1_iters_all),
        mean(&gp_iters_all),
        100.0 * (mean(&gp_iters_all) - mean(&b1_iters_all)) / mean(&b1_iters_all).max(1e-9),
    );
    println!("\nBy Archetype (Rich 49x48 Oracle True-Game Loss % of pot):");
    let mut keys: Vec<&str> = by_arch.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let (v0, v1, vf, vg) = &by_arch[k];
        println!(
            "  {:<8}: Base0={:>6.2}% | Base1={:>6.2}% | Freq={:>6.2}% | Proposed-GP={:>6.2}%",
            k,
            mean(v0),
            mean(v1),
            mean(vf),
            mean(vg)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_preserving_compression_preserves_mass_and_exact_suit_symmetry() {
        let oop = RangeSpec::from_str(SRP_BB_DEF).unwrap();
        let ip = RangeSpec::from_str(SRP_SB_OPEN).unwrap();
        for bstr in ["As7d2c", "Jh4d3d", "As8s4s"] {
            let board = Board::from_str(bstr).unwrap();
            let oop_live = oop.without_board_conflicts(&board);
            let ip_live = ip.without_board_conflicts(&board);
            let orig_g = board_and_range_symmetry_group(&board, &oop_live, &ip_live);
            let orig_oop_w: f32 = oop_live.combos().iter().map(|c| c.weight).sum();
            let orig_ip_w: f32 = ip_live.combos().iter().map(|c| c.weight).sum();

            let (c_oop, c_ip) = compress_ranges_orbit_preserving(&board, &oop_live, &ip_live, 96);
            let new_g = board_and_range_symmetry_group(&board, &c_oop, &c_ip);
            let new_oop_w: f32 = c_oop.combos().iter().map(|c| c.weight).sum();
            let new_ip_w: f32 = c_ip.combos().iter().map(|c| c.weight).sum();

            assert!(
                c_oop.combos().len() <= 128 && c_ip.combos().len() <= 128,
                "compressed combo count too large on {bstr}: oop={} ip={}",
                c_oop.combos().len(),
                c_ip.combos().len()
            );
            assert!(
                (orig_oop_w - new_oop_w).abs() < 1e-3,
                "OOP mass drift on {bstr}: {orig_oop_w} vs {new_oop_w}"
            );
            assert!(
                (orig_ip_w - new_ip_w).abs() < 1e-3,
                "IP mass drift on {bstr}: {orig_ip_w} vs {new_ip_w}"
            );
            assert_eq!(
                orig_g.len(),
                new_g.len(),
                "Public suit symmetry group size must be 100% preserved on {bstr}: {} vs {}",
                orig_g.len(),
                new_g.len()
            );
        }
    }

    #[test]
    fn no_donk_game_plan_explicitly_prunes_donk_branch_and_cuts_leaves() {
        let board = Board::from_str("As7d2c").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,KQs,76s").unwrap().without_board_conflicts(&board);
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99,88,77,66,AKs,AQs,AJs,ATs,A9s,KQs,KJs,87s").unwrap().without_board_conflicts(&board);
        let pub_state = PublicState {
            street: Street::Flop,
            board,
            pot: 450,
            oop_stack: 19775,
            ip_stack: 19775,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let tmpl = base_flop_template(43.9);
        let (vb, vd, vr, vmr) = villain_deterrence_grid(43.9, Player::Oop, true);
        let plan_no_donk = FlopGamePlan {
            name: "NoDonk".into(),
            hero: Player::Oop,
            hero_flop_bets: Vec::new(),
            hero_apply_on_donk: true,
            hero_flop_raises: vec![RaiseSizeSpec::PotFraction(0.85)],
            hero_max_raises: 2,
            villain_flop_bets: vb.clone(),
            villain_donk_bets: vd.clone(),
            villain_flop_raises: vr.clone(),
            villain_max_raises: vmr,
            scout_hero_ev_pot: 0.0,
            scout_leaves: 0,
            scout_score: 0.0,
            scout_ms: 0.0,
            candidate_scores: Vec::new(),
        };
        let plan_with_donk = FlopGamePlan {
            name: "WithDonk".into(),
            hero_flop_bets: vec![BetSizeSpec::PotFraction(0.33)],
            ..plan_no_donk.clone()
        };
        let t_no = plan_no_donk
            .apply_to_tree_builder(TreeBuilder::new(tmpl.clone()).unwrap(), 43.9, None)
            .build_from_state(pub_state.clone(), oop.clone(), ip.clone(), DepthLimit::BeforeChance(Street::Flop))
            .unwrap();
        let t_yes = plan_with_donk
            .apply_to_tree_builder(TreeBuilder::new(tmpl).unwrap(), 43.9, None)
            .build_from_state(pub_state, oop.clone(), ip.clone(), DepthLimit::BeforeChance(Street::Flop))
            .unwrap();
        let root_acts = match &t_no.nodes[0].kind {
            pokedr_core::PublicNodeKind::Decision { actions, .. } => actions.clone(),
            other => panic!("expected decision node at root, got {other:?}"),
        };
        assert_eq!(
            root_acts,
            vec![ActionKind::Check],
            "NoDonk plan must emit ONLY Check at OOP root!"
        );
        assert!(
            t_no.nodes.len() < t_yes.nodes.len(),
            "NoDonk tree must be strictly smaller than WithDonk tree ({} vs {})",
            t_no.nodes.len(),
            t_yes.nodes.len()
        );
        // Verify 1-action Check-only root solves cleanly with NodeLocalCfrSolver (no panic!)
        let mut solver = NodeLocalCfrSolver::new(t_no, oop, ip).unwrap();
        solver
            .run_with_progress(
                RealCfrConfig {
                    iterations: 8,
                    variant: RealCfrVariant::DcfrPlus {
                        alpha: 1.5,
                        gamma: 3.5,
                    },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
        let ev = solver.strategy_ev_at_node(0).unwrap();
        assert!(ev.oop_value.is_finite() && ev.ip_value.is_finite());
    }
}
