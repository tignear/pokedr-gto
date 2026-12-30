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
use pokedr_core::acm_do::{RiverProbeNodeState, canonicalize_board_and_ranges};
use pokedr_core::acm_do_leaf::{
    AntiGoodhartConfig, LeafProbeContext, probe_node_pure_offensive_lcb,
    solve_2action_leaf_vnet_probe,
};
use pokedr_core::isomorphism::suit_permutations_preserving_ranges;
use pokedr_core::{
    ActionAbstraction, ActionKind, BetSizeSpec, Board, Card, ChanceExpansion, ComboWeight,
    DepthLimit, PublicTree, HuUtilityCurve, IcmConfig, LeafEvalContext, LeafUtilityCurve,
    LeafValueEvaluator, NodeLocalCfrSolver, Player, PublicNodeKind, PublicState, RaisePolicy,
    RaiseSizeSpec, RakeConfig, RangeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant,
    Street, StreetTemplate, TerminalReason, TreeBuilder, TreeTemplate,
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

/// Evaluated Hero candidate plan from Mode B Bilevel Verification (used to train Phase 3B
/// v3 Candidate-Scoring Critic `Q_theta(s, T_H)` with zero multimodal mean-collapse!).
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluatedPlanCandidate {
    pub name: String,
    pub hero_bets: Vec<BetSizeSpec>,
    pub hero_apply_on_donk: bool,
    pub hero_raises: Vec<RaiseSizeSpec>,
    pub ev_pot: f32,
    pub n_leaves: usize,
    pub score: f32,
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
            if is_donk && !vil_donks.is_empty() {
                snap_replace_mdf_ex(&mut vil_donks, f_obs, spr, 0.65);
            } else {
                snap_replace_mdf(&mut vil_bets, f_obs, spr);
            }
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
        // Only snap-replace genuine nearby twins (`±28%`, e.g. `0.85P` vs `1.00P`); NEVER overwrite
        // Villain's standard `0.85P` raise with a huge `1.43P–2.0P` overbet check-raise!
        if best_log_diff > 0.02 && best_log_diff < 0.25 {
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
        vec![BetSizeSpec::PotFraction(0.25), BetSizeSpec::PotFraction(0.67)]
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

pub(crate) fn base_flop_template(spr: f32) -> TreeTemplate {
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

/// Strictly frequency-free **Asymmetric Bilevel Minimax Flop Game-Plan Optimizer** (`v1` discrete
/// candidate templates; kept for direct A/B benchmarking against Mode B `ACM-DO` `v2`).
///
/// Runs Pass 1 on an exact `G`-orbit-preserving compact range (`K ≈ 32–44`, `hero_hand = None`)
/// after canonicalizing the Flop board+ranges (`exact_L1 = xproc_L1 = 0.000000`), evaluating
/// 6–7 orthogonal discrete Hero templates in parallel against a fixed high-deterrence Villain grid
/// `T_V^det`, selecting:
/// `argmax_{T_H} [ V_H*(T_H, T_V^det) - kappa_leaf * N_leaves(T_H, T_V^det) ]`.
#[allow(clippy::too_many_arguments)]
pub fn plan_flop_game_tree_v1(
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

    // 0. Canonical suit representative (`0.05ms`) so all 24 suit permutations yield bit-exact plans.
    let (canon_board, canon_oop, canon_ip) =
        canonicalize_board_and_ranges(&pub_state.board, oop_range, ip_range)?;
    let mut canon_pub_state = pub_state.clone();
    canon_pub_state.board = canon_board;

    // 1. Compress public ranges strictly along exact G-orbits (hero_hand = None!)
    let (comp_oop, comp_ip) = compress_ranges_orbit_preserving(
        &canon_pub_state.board,
        &canon_oop,
        &canon_ip,
        cfg.scout_target_combos,
    );
    let pub_state = &canon_pub_state;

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

/// Primary production entry point for the online Flop Game-Plan Optimizer.
/// Delegates to Mode B continuous Pure-Offensive `ACM-DO` (`plan_flop_game_tree_v2`).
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
    plan_flop_game_tree_v2(
        pub_state, oop_range, ip_range, hero, leaf_eval, icm, rake, cfg,
    )
}

#[inline]
fn bet_spec_eff_frac(b: BetSizeSpec, spr: f32) -> f32 {
    match b {
        BetSizeSpec::PotFraction(f) => f,
        BetSizeSpec::AllIn => spr.max(0.05),
        BetSizeSpec::Geometric {
            max_pot_fraction, ..
        } => max_pot_fraction.min(spr).max(0.05),
    }
}

#[inline]
fn bet_spec_log_dist(a: BetSizeSpec, b: BetSizeSpec, spr: f32) -> f32 {
    if matches!(a, BetSizeSpec::AllIn) && matches!(b, BetSizeSpec::AllIn) {
        return 0.0;
    }
    let fa = bet_spec_eff_frac(a, spr);
    let fb = bet_spec_eff_frac(b, spr);
    ((1.0 + fa) / (1.0 + fb)).ln().abs()
}

#[inline]
fn raise_spec_eff_frac(r: RaiseSizeSpec, spr: f32) -> f32 {
    match r {
        RaiseSizeSpec::PotFraction(f) | RaiseSizeSpec::StreetPotFraction(f) => f,
        RaiseSizeSpec::AllIn => spr.max(0.5),
        RaiseSizeSpec::PreviousBetMultiplier(m) => (m - 1.0).max(0.45),
        RaiseSizeSpec::Geometric {
            max_pot_fraction, ..
        } => max_pot_fraction.min(spr).max(0.45),
    }
}

#[inline]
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
fn has_small_bet(bets: &[BetSizeSpec]) -> bool {
    // Hardening H1: cover small & medium bets up to 0.50P so Villain's +V counter-raise
    // deterrence (`{1.50P, 2.50P, AI}`) guards the 0.36P-0.50P giant-XR blind spot too!
    bets.iter()
        .any(|b| matches!(*b, BetSizeSpec::PotFraction(f) if f <= 0.50))
}

/// Scale-free, affine-invariant AllIn menu eligibility gate shared by Flop & Turn Mode B and
/// Candidate-Scoring Critics (`PDRCR002`).
///
/// Returns `(allow_1s_ai, allow_multi_ai)`:
/// - Prevents degenerate open-shove-only `1S(AI)` (`Check 99.9% / AllIn 0.1%`) and dead
///   `0.01%`-usage `2S(x, AI)` branches at mid/high SPR under symmetric high-BF ICM
///   (e.g. `SPR = 4.83, BF = 2.39`),
/// - Strictly preserves shallow-SPR push/fold (`SPR <= 1.8..2.5`), Turn jams (`SPR <= 3.5..5.5`),
///   and asymmetric Big-Stack / PKO / Satellite Coercer jams (`T1` Mystery Bounty, `G7` OOD Sat).
#[inline]
pub(crate) fn allin_menu_eligibility(
    spr: f32,
    is_turn: bool,
    hero: Player,
    curve: Option<&HuUtilityCurve>,
) -> (bool, bool) {
    let (is_coercer, is_high_bf_hero) = match curve {
        Some(c) if !c.is_chipev => {
            let h_oop = hero == Player::Oop;
            let ell_h = c.ell_bf_call(h_oop, c.spr);
            let ell_v = c.ell_bf_call(!h_oop, c.spr);
            let coercer = (ell_v - ell_h > 0.55) || (c.delta_ko(h_oop) > 0.25);
            let hi_bf_h = ell_h > 0.30; // BF_hero > exp(0.30) ~= 1.35
            (coercer, hi_bf_h)
        }
        _ => (false, false),
    };
    if is_turn {
        let allow_1s = spr <= 1.8 || (spr <= 2.4 && !is_high_bf_hero) || (is_coercer && spr <= 4.0);
        let allow_multi =
            spr <= 3.5 || (spr <= 5.5 && !is_high_bf_hero) || (is_coercer && spr <= 8.5);
        (allow_1s, allow_multi)
    } else {
        let allow_1s = spr <= 1.8 || (spr <= 2.5 && !is_high_bf_hero) || (is_coercer && spr <= 4.0);
        let allow_multi =
            spr <= 2.8 || (spr <= 4.0 && !is_high_bf_hero) || (is_coercer && spr <= 7.5);
        (allow_1s, allow_multi)
    }
}

/// Linear frozen-Check leaf wrapper for non-zero-sum ICM candidate evaluation.
///
/// At `ctx.pot == frozen_pot` (exclusively the `Check -> Check` leaf of the candidate subgame),
/// returns exact frozen per-combo linear continuation values from the converged rich reference
/// equilibrium instead of re-invoking the non-linear ValueNet / River re-solver. This eliminates
/// BOTH Flop/Turn Stackelberg Braess self-handicapping AND Turn+River re-solving Braess windfalls
/// (where deleting Hero's bets causes the leaf evaluator to reward collusive check-down under
/// symmetric high-BF ICM), while delegating all `Bet -> Call` and `Bet -> Raise -> Call` leaves
/// (`ctx.pot > frozen_pot`) unchanged to `base_eval`.
#[derive(Debug)]
pub(crate) struct FrozenCheckLeafEvaluator {
    base_eval: Arc<dyn LeafValueEvaluator>,
    frozen_pot: u32,
    v_o_cond: Vec<f32>,
    v_i_cond: Vec<f32>,
    oop_same_ip: Vec<usize>,
    ip_same_oop: Vec<usize>,
}

impl FrozenCheckLeafEvaluator {
    fn new(
        base_eval: Arc<dyn LeafValueEvaluator>,
        frozen_pot: u32,
        v_o_cond: Vec<f32>,
        v_i_cond: Vec<f32>,
        oop_combos: &[ComboWeight],
        ip_combos: &[ComboWeight],
    ) -> Self {
        let pair_key = |cw: &ComboWeight| {
            let (a, b) = (cw.first.index(), cw.second.index());
            if a < b { (a, b) } else { (b, a) }
        };
        let mut ip_map = std::collections::HashMap::with_capacity(ip_combos.len());
        for (j, cw) in ip_combos.iter().enumerate() {
            ip_map.insert(pair_key(cw), j);
        }
        let mut oop_same_ip = vec![usize::MAX; oop_combos.len()];
        let mut ip_same_oop = vec![usize::MAX; ip_combos.len()];
        for (i, cw) in oop_combos.iter().enumerate() {
            if let Some(&j) = ip_map.get(&pair_key(cw)) {
                oop_same_ip[i] = j;
                ip_same_oop[j] = i;
            }
        }
        Self {
            base_eval,
            frozen_pot,
            v_o_cond,
            v_i_cond,
            oop_same_ip,
            ip_same_oop,
        }
    }

    #[inline]
    fn fill_frozen(&self, ctx: &LeafEvalContext<'_>, is_oop: bool, out: &mut [f32]) -> bool {
        let (vals, same_idx, own_combos, opp_combos, opp_r) = if is_oop {
            (
                &self.v_o_cond,
                &self.oop_same_ip,
                ctx.oop_combos,
                ctx.ip_combos,
                ctx.ip_reach,
            )
        } else {
            (
                &self.v_i_cond,
                &self.ip_same_oop,
                ctx.ip_combos,
                ctx.oop_combos,
                ctx.oop_reach,
            )
        };
        if out.len() != vals.len() || own_combos.len() != vals.len() || opp_combos.len() != opp_r.len()
        {
            return false;
        }
        let mut tot_opp = 0.0f64;
        let mut card_opp = [0.0f64; 52];
        for (j, cw) in opp_combos.iter().enumerate() {
            let w = opp_r[j] as f64;
            tot_opp += w;
            card_opp[cw.first.index()] += w;
            card_opp[cw.second.index()] += w;
        }
        for (i, cw) in own_combos.iter().enumerate() {
            let mut comp = tot_opp - card_opp[cw.first.index()] - card_opp[cw.second.index()];
            let si = same_idx[i];
            if si < opp_r.len() {
                comp += opp_r[si] as f64;
            }
            out[i] = vals[i] * (comp.max(0.0) as f32);
        }
        true
    }
}

impl LeafValueEvaluator for FrozenCheckLeafEvaluator {
    fn supports_utility_curve(&self) -> bool {
        self.base_eval.supports_utility_curve()
    }

    fn supports_hu_utility_curve(&self) -> bool {
        self.base_eval.supports_hu_utility_curve()
    }

    fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String> {
        if ctx.pot == self.frozen_pot && self.fill_frozen(ctx, ctx.update_player == Player::Oop, out)
        {
            return Ok(());
        }
        self.base_eval.evaluate_leaf(ctx, out)
    }

    fn evaluate_leaf_both(
        &self,
        ctx: &LeafEvalContext<'_>,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        if ctx.pot == self.frozen_pot
            && self.fill_frozen(ctx, true, out_oop)
            && self.fill_frozen(ctx, false, out_ip)
        {
            return Ok(());
        }
        self.base_eval.evaluate_leaf_both(ctx, out_oop, out_ip)
    }

    fn evaluate_leaf_with_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &LeafUtilityCurve,
        out: &mut [f32],
    ) -> Result<(), String> {
        if ctx.pot == self.frozen_pot && self.fill_frozen(ctx, ctx.update_player == Player::Oop, out)
        {
            return Ok(());
        }
        self.base_eval.evaluate_leaf_with_curve(ctx, curve, out)
    }

    fn evaluate_leaf_both_with_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &LeafUtilityCurve,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        if ctx.pot == self.frozen_pot
            && self.fill_frozen(ctx, true, out_oop)
            && self.fill_frozen(ctx, false, out_ip)
        {
            return Ok(());
        }
        self.base_eval
            .evaluate_leaf_both_with_curve(ctx, curve, out_oop, out_ip)
    }

    fn evaluate_leaf_with_hu_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &HuUtilityCurve,
        out: &mut [f32],
    ) -> Result<(), String> {
        if ctx.pot == self.frozen_pot && self.fill_frozen(ctx, ctx.update_player == Player::Oop, out)
        {
            return Ok(());
        }
        self.base_eval.evaluate_leaf_with_hu_curve(ctx, curve, out)
    }

    fn evaluate_leaf_both_with_hu_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &HuUtilityCurve,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        if ctx.pot == self.frozen_pot
            && self.fill_frozen(ctx, true, out_oop)
            && self.fill_frozen(ctx, false, out_ip)
        {
            return Ok(());
        }
        self.base_eval
            .evaluate_leaf_both_with_hu_curve(ctx, curve, out_oop, out_ip)
    }
}

/// Pre-solved non-zero-sum ICM Frozen-Check Subgame context shared across all candidate plans
/// in Role 2 (`IP` or `OOP !can_donk`) on both Flop and Turn.
pub(crate) struct FrozenCheckSubgame {
    pub sub_state: PublicState,
    pub sub_oop: RangeSpec,
    pub sub_ip: RangeSpec,
    pub leaf_eval: Arc<dyn LeafValueEvaluator>,
    /// Reach probability of reaching `sub_state` from the root (`1.0` for OOP / `!can_donk`).
    pub p_reach: f32,
    /// Reference solver root EV (in `pot_scale`) and conditional EV at `sub_state` (in `pot_scale`).
    pub ref_root_ev_pot: f32,
    pub ref_sub_ev_pot: f32,
    /// Constant evaluation terminal count (`Leaf | AllIn`) outside the subgame so total complexity
    /// matches the full tree.
    pub extra_terminals: usize,
    /// Whether to prune Villain's `first_bet_sizes` inside the subgame (`true` for `OOP !can_donk`
    /// so `OOP Check -> IP Check` directly hits the frozen `v_o_cond` continuation vector).
    pub prune_vil_bets: bool,
    /// Minimum DCFR+ scout iterations on the compact Frozen-Check Subgame.
    pub min_scout_iters: u32,
}

#[inline]
pub(crate) fn count_eval_terminals(tree: &PublicTree) -> usize {
    tree.nodes
        .iter()
        .filter(|n| {
            matches!(
                n.kind,
                PublicNodeKind::Terminal {
                    reason: TerminalReason::Leaf | TerminalReason::AllIn
                }
            )
        })
        .count()
}

fn count_subtree_eval_terminals(tree: &PublicTree, root_nid: usize) -> usize {
    let mut stack = vec![root_nid];
    let mut count = 0usize;
    while let Some(nid) = stack.pop() {
        let node = &tree.nodes[nid];
        if matches!(
            node.kind,
            PublicNodeKind::Terminal {
                reason: TerminalReason::Leaf | TerminalReason::AllIn
            }
        ) {
            count += 1;
        } else {
            for &ch in &node.children {
                stack.push(ch);
            }
        }
    }
    count
}

fn legal_joint_mass(
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
    oop_r: &[f32],
    ip_r: &[f32],
) -> f64 {
    let pair_key = |cw: &ComboWeight| {
        let (a, b) = (cw.first.index(), cw.second.index());
        if a < b { (a, b) } else { (b, a) }
    };
    let mut ip_tot = 0.0f64;
    let mut ip_card = [0.0f64; 52];
    let mut ip_map = std::collections::HashMap::with_capacity(ip_combos.len());
    for (j, cw) in ip_combos.iter().enumerate() {
        let w = ip_r[j] as f64;
        ip_tot += w;
        ip_card[cw.first.index()] += w;
        ip_card[cw.second.index()] += w;
        ip_map.insert(pair_key(cw), w);
    }
    let mut z = 0.0f64;
    for (i, cw) in oop_combos.iter().enumerate() {
        let same = ip_map.get(&pair_key(cw)).copied().unwrap_or(0.0);
        let comp = (ip_tot - ip_card[cw.first.index()] - ip_card[cw.second.index()] + same).max(0.0);
        z += (oop_r[i] as f64) * comp;
    }
    z
}

/// Build ONE converged rich reference equilibrium for a non-zero-sum ICM Role-2 spot (`IP` or
/// `OOP !can_donk`) and extract the Frozen-Check Subgame context.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_frozen_check_subgame(
    ref_tree: PublicTree,
    pub_state: &PublicState,
    comp_oop: &RangeSpec,
    comp_ip: &RangeSpec,
    hero: Player,
    pot_scale: f32,
    ref_iters: u32,
    min_scout_iters: u32,
    leaf_eval: Arc<dyn LeafValueEvaluator>,
    icm: &IcmConfig,
) -> Result<Option<FrozenCheckSubgame>, String> {
    if hero == Player::Oop && pub_state.can_donk {
        return Ok(None);
    }
    let mut ref_solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
        ref_tree,
        comp_oop.clone(),
        comp_ip.clone(),
        Some(Arc::clone(&leaf_eval)),
    )?;
    ref_solver.set_icm(icm.clone())?;
    ref_solver.run_with_progress(
        RealCfrConfig {
            iterations: ref_iters,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 3.5,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        },
        |_| {},
    )?;

    let total_ref_terms = count_eval_terminals(ref_solver.tree());
    if hero == Player::Ip {
        let r_ip_nid = if ref_solver.tree().nodes[0].state.player == Player::Ip {
            0usize
        } else {
            let Some(chk_idx) = ref_solver
                .actions_at_node(0)
                .iter()
                .position(|a| matches!(a, ActionKind::Check))
            else {
                return Ok(None);
            };
            let Some(cid) = ref_solver.child_at_node(0, chk_idx) else {
                return Ok(None);
            };
            cid
        };
        let ip_acts = ref_solver.actions_at_node(r_ip_nid);
        let Some(ip_chk_idx) = ip_acts.iter().position(|a| matches!(a, ActionKind::Check)) else {
            return Ok(None);
        };
        let (ro_root, ri_root) = ref_solver.profile_reach_at_node(0)?;
        let (ro_at_ip, ri_at_ip) = ref_solver.profile_reach_at_node(r_ip_nid)?;
        let z_root = legal_joint_mass(
            ref_solver.oop_combos(),
            ref_solver.ip_combos(),
            &ro_root,
            &ri_root,
        );
        let z_sub = legal_joint_mass(
            ref_solver.oop_combos(),
            ref_solver.ip_combos(),
            &ro_at_ip,
            &ri_at_ip,
        );
        if z_root <= 1e-12 || z_sub / z_root < 1e-4 {
            return Ok(None);
        }
        let p_reach = (z_sub / z_root).clamp(0.0, 1.0) as f32;
        let aev = ref_solver.action_ev_at_node(r_ip_nid)?;
        let n_ip = aev.combos;
        let mut v_i_cond = vec![0.0f32; n_ip];
        for c in 0..n_ip {
            let v = aev.action_major[ip_chk_idx * n_ip + c];
            v_i_cond[c] = if v.is_finite() { v } else { 0.0 };
        }
        let v_o_cond = vec![0.0f32; ref_solver.oop_combos().len()];
        let sub_oop = RangeSpec::new(
            ref_solver
                .oop_combos()
                .iter()
                .zip(&ro_at_ip)
                .map(|(c, &w)| ComboWeight {
                    first: c.first,
                    second: c.second,
                    weight: w.max(1e-12),
                })
                .collect(),
        )?;
        let sub_ip = comp_ip.clone();
        let sub_state = ref_solver.tree().nodes[r_ip_nid].state.clone();
        let ref_root_ev_pot = ref_solver.raw_player_strategy_ev_at_root(Player::Ip)? / pot_scale;
        let ref_sub_ev_pot = ref_solver.raw_strategy_ev_at_node(r_ip_nid)?.1 / pot_scale;
        let sub_ref_terms = count_subtree_eval_terminals(ref_solver.tree(), r_ip_nid);
        let extra_terminals = total_ref_terms.saturating_sub(sub_ref_terms);
        let frozen_eval: Arc<dyn LeafValueEvaluator> = Arc::new(FrozenCheckLeafEvaluator::new(
            leaf_eval,
            sub_state.pot,
            v_o_cond,
            v_i_cond,
            sub_oop.combos(),
            sub_ip.combos(),
        ));
        Ok(Some(FrozenCheckSubgame {
            sub_state,
            sub_oop,
            sub_ip,
            leaf_eval: frozen_eval,
            p_reach,
            ref_root_ev_pot,
            ref_sub_ev_pot,
            extra_terminals,
            prune_vil_bets: false,
            min_scout_iters,
        }))
    } else {
        // Role 2 OOP (`!can_donk`): freeze OOP's `Check` continuation at node `0`!
        let oop_acts = ref_solver.actions_at_node(0);
        let Some(oop_chk_idx) = oop_acts.iter().position(|a| matches!(a, ActionKind::Check)) else {
            return Ok(None);
        };
        let Some(chk_child_nid) = ref_solver.child_at_node(0, oop_chk_idx) else {
            return Ok(None);
        };
        let aev = ref_solver.action_ev_at_node(0)?;
        let n_oop = aev.combos;
        let mut v_o_cond = vec![0.0f32; n_oop];
        for c in 0..n_oop {
            let v = aev.action_major[oop_chk_idx * n_oop + c];
            v_o_cond[c] = if v.is_finite() { v } else { 0.0 };
        }
        let v_i_cond = vec![0.0f32; ref_solver.ip_combos().len()];
        let chk_terms = count_subtree_eval_terminals(ref_solver.tree(), chk_child_nid);
        let extra_terminals = chk_terms.saturating_sub(1);
        let frozen_eval: Arc<dyn LeafValueEvaluator> = Arc::new(FrozenCheckLeafEvaluator::new(
            leaf_eval,
            pub_state.pot,
            v_o_cond,
            v_i_cond,
            comp_oop.combos(),
            comp_ip.combos(),
        ));
        Ok(Some(FrozenCheckSubgame {
            sub_state: pub_state.clone(),
            sub_oop: comp_oop.clone(),
            sub_ip: comp_ip.clone(),
            leaf_eval: frozen_eval,
            p_reach: 1.0,
            ref_root_ev_pot: 0.0,
            ref_sub_ev_pot: 0.0,
            extra_terminals,
            prune_vil_bets: true,
            min_scout_iters,
        }))
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_and_solve_plan_candidate(
    pub_state: &PublicState,
    comp_oop: &RangeSpec,
    comp_ip: &RangeSpec,
    tmpl: &TreeTemplate,
    spr: f32,
    hero: Player,
    cand: &CandidatePlanSpec,
    vil_bets: &[BetSizeSpec],
    vil_donks: &[BetSizeSpec],
    vil_raises: &[RaiseSizeSpec],
    scout_max_raises: u8,
    scout_iterations: u32,
    pot_scale: f32,
    kappa_leaf: f32,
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
                scout_iterations.max(48)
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
    let plan_stub = FlopGamePlan {
        name: cand.name.clone(),
        hero,
        hero_flop_bets: cand.hero_bets.clone(),
        hero_apply_on_donk: cand.hero_apply_on_donk,
        hero_flop_raises: cand.hero_raises.clone(),
        hero_max_raises: scout_max_raises,
        villain_flop_bets: eff_vil_bets.to_vec(),
        villain_donk_bets: eff_vil_donks.to_vec(),
        villain_flop_raises: vil_raises.to_vec(),
        villain_max_raises: scout_max_raises,
        scout_hero_ev_pot: 0.0,
        scout_leaves: 0,
        scout_score: 0.0,
        scout_ms: 0.0,
        candidate_scores: Vec::new(),
    };
    let tb = TreeBuilder::new(tmpl.clone())
        .map_err(|e| format!("TreeBuilder::new failed in game_plan_v2: {e:?}"))?;
    let tb = plan_stub.apply_to_tree_builder(tb, spr, None);
    let tree = tb
        .build_from_state(
            eff_state.clone(),
            eff_oop.clone(),
            eff_ip.clone(),
            DepthLimit::BeforeChance(Street::Flop),
        )
        .map_err(|e| format!("build_from_state failed in game_plan_v2: {e:?}"))?;
    // Honest evaluation terminal count: count BOTH `TerminalReason::Leaf` AND `TerminalReason::AllIn`
    // so `1S(AI)` receives no free `kappa_leaf` discount and dead `2S(x, AI)` branches pay strictly
    // higher complexity cost than `1S(x)`!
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
    // Gentle Astra (1 + 2b/P) overbet Anti-Goodhart regularization in Bilevel scoring:
    // zero penalty for bets/raises <= 1.0P and exact AllIn; guards against OOD neural leaf
    // amplification on large non-AllIn Flop overbets AND over-raises (B2 fix!).
    let max_non_ai_bet = cand
        .hero_bets
        .iter()
        .filter_map(|b| match *b {
            BetSizeSpec::PotFraction(f) => Some(f),
            _ => None,
        })
        .fold(0.0f32, f32::max);
    let max_non_ai_raise = cand
        .hero_raises
        .iter()
        .filter_map(|r| match *r {
            RaiseSizeSpec::PotFraction(f) | RaiseSizeSpec::StreetPotFraction(f) => Some(f),
            _ => None,
        })
        .fold(0.0f32, f32::max);
    let overbet_lcb_pen = 0.0012 * (max_non_ai_bet - 1.0).max(0.0)
        + 0.0008 * (max_non_ai_raise - 1.0).max(0.0);
    let score = hero_ev_pot - kappa_leaf * (n_leaves as f32) - overbet_lcb_pen;
    Ok((solver, hero_ev_pot, n_leaves, score))
}

/// One-Way Add-Only Villain Counter-Check (`Astra & Carbon Phase 2B Section 6.1`):
/// Whenever Hero uses a small bet `<= 0.35P`, probe Villain's facing-small-bet node over
/// `{1.50P, 2.50P, AllIn}` using `solve_2action_leaf_vnet_probe` and return the top profitable
/// counter-raise (`g_lcb > tau_add_vn * pot_scale`) to ADD to `T_V^det` (never shrinking `T_V^det`!).
#[allow(clippy::too_many_arguments)]
fn villain_small_bet_counter_check(
    ctx: &LeafProbeContext,
    solver: &NodeLocalCfrSolver,
    hero: Player,
    existing_vil_raises: &[RaiseSizeSpec],
    spr: f32,
    min_bet: u32,
    pot_scale: f32,
    ag_cfg: &AntiGoodhartConfig,
) -> Result<Option<RaiseSizeSpec>, String> {
    let vil = hero.other();
    let tree = solver.tree();
    // Locate Villain's facing-small-bet decision node (`raises_this_street == 0`, bet `<= 0.36P`).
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
    let pnode_st = RiverProbeNodeState::from_public_state(st, ag_cfg.max_raises_per_street, min_bet);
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
    for frac in [1.50f32, 2.50f32] {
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
        && spr <= 6.5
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
            let sc = solve_2action_leaf_vnet_probe(
                ctx, pnode_st, r_vil, r_hero, &v_base, act, ag_cfg,
            )?;
            Ok((spec, sc.g_lcb))
        })
        .collect::<Result<Vec<_>, String>>()?;

    // Only trigger One-Way Add-Only Villain Counter-Check when Villain has a genuine high-leverage
    // exploitative counter-raise (`>= 9 mPot`, e.g. `0.25p -> 4x XR` collapse), avoiding Pass-2
    // tree bloat on benign `3-4 mPot` sizing noise!
    let tau = (ag_cfg.tau_add_vn_frac * 2.5).max(0.009) * pot_scale;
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

/// Phase 2B **Mode B Online Continuous Pure-Offensive `ACM-DO` Flop Game-Plan Optimizer (`v2`)**.
///
/// Architecture (Astra & Carbon unanimous Phase 2B spec):
/// 1. **Canonical Suit Representative**: Permutes `(board, oop_range, ip_range)` to its unique
///    lexicographically smallest suit-isomorphic representative (`canonicalize_board_and_ranges`)
///    BEFORE `G`-orbit-preserving `K`-compression, guaranteeing `exact_L1 = xproc_L1 = 0.000000`
///    across all 24 suit permutations and all paired-board card orderings.
/// 2. **Strict Mode B Pure-Offensive Hero-Only Probing**: Uses `probe_node_pure_offensive_lcb`
///    (Simultaneous 2-Leaf Exact VNet Probe + Astra's `(1 + 2b/P)` Anti-Goodhart LCB penalty +
///    exact `0.0` penalty on `AllIn`, NEVER `G_def`) over `[0.18P, 2.50P] U {b_geo,3, b_kink,1, AllIn}`
///    to directly discover Hero's continuous optimal 1-size, 2-size, Donk, and XR sizings.
/// 3. **Fixed High-Deterrence Villain Grid + One-Way Add-Only Counter-Check**: Villain keeps
///    `T_V^det` intact; whenever Hero proposes a small bet `<= 0.35P`, Villain's facing-small-bet
///    raises `{1.50P, 2.50P, AllIn}` are probed and any profitable deterrent is added add-only to
///    `T_V^det+`, structurally preventing `0.25p -> 4x XR` LBR collapse.
/// 4. **Exact Bilevel Verification & Fixed Deterministic Iterations**: The top 3–5 continuous
///    ACM-DO proposals are verified in parallel under fixed `cfg.scout_iterations` DCFR+ iterations
///    using `V_H*(T_H, T_V^det+) - kappa_leaf * N_leaves` (zero frequency pruning!).
#[allow(clippy::too_many_arguments)]
pub fn plan_flop_game_tree_v2(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    leaf_eval: Arc<dyn LeafValueEvaluator>,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    cfg: GamePlanConfig,
) -> Result<FlopGamePlan, String> {
    let (plan, _) = plan_flop_game_tree_v2_with_evals(
        pub_state, oop_range, ip_range, hero, leaf_eval, icm, rake, cfg, false,
    )?;
    Ok(plan)
}

/// Same as [`plan_flop_game_tree_v2`], optionally also evaluating diverse contrastive reference
/// plans on the exact same canonicalized compact ranges & `T_V^det` to train the Phase 3B v3
/// Candidate-Scoring Critic `Q_theta(s, T_H)` with full action-space coverage!
#[allow(clippy::too_many_arguments)]
pub fn plan_flop_game_tree_v2_with_evals(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    leaf_eval: Arc<dyn LeafValueEvaluator>,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    cfg: GamePlanConfig,
    add_contrastive_for_critic: bool,
) -> Result<(FlopGamePlan, Vec<EvaluatedPlanCandidate>), String> {
    plan_flop_game_tree_v2_with_menu(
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

/// Same as [`plan_flop_game_tree_v2_with_evals`], optionally evaluating an explicit Critic menu
/// `extra_menu` on the exact same canonicalized compact ranges & `T_V^det+` (eliminating
/// train/test candidate menu OOD for `PDRCR002`!).
#[allow(clippy::too_many_arguments)]
pub fn plan_flop_game_tree_v2_with_menu(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    hero: Player,
    leaf_eval: Arc<dyn LeafValueEvaluator>,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    cfg: GamePlanConfig,
    add_contrastive_for_critic: bool,
    extra_menu: Option<&[(String, Vec<BetSizeSpec>, bool, Vec<RaiseSizeSpec>)]>,
) -> Result<(FlopGamePlan, Vec<EvaluatedPlanCandidate>), String> {
    let t0 = Instant::now();
    let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
    let spr = eff_stack as f32 / pub_state.pot.max(1) as f32;

    // 0. Canonical suit representative so all 24 suit permutations produce bit-exact plans.
    let (canon_board, canon_oop, canon_ip) =
        canonicalize_board_and_ranges(&pub_state.board, oop_range, ip_range)?;
    let mut canon_pub_state = pub_state.clone();
    canon_pub_state.board = canon_board;

    // 1. Orbit-preserving K-compression (`hero_hand = None`, mass & symmetry preserved!).
    let (comp_oop, comp_ip) = compress_ranges_orbit_preserving(
        &canon_pub_state.board,
        &canon_oop,
        &canon_ip,
        cfg.scout_target_combos,
    );
    let _ = crate::equity_features::prewarm_active_plan(
        &canon_pub_state.board,
        comp_oop.combos(),
        comp_ip.combos(),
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
        villain_deterrence_grid(spr, hero, canon_pub_state.can_donk);
    let scout_max_raises = cfg.max_raises.min(1);
    let vil_max_raises = cfg.max_raises;
    let mut tmpl = base_flop_template(spr);
    tmpl.action_abstraction.raise.max_raises_per_street = scout_max_raises;
    let min_bet = tmpl.action_abstraction.min_bet;

    let std_raise = if spr <= 4.5 {
        vec![RaiseSizeSpec::PotFraction(0.85), RaiseSizeSpec::AllIn]
    } else {
        vec![RaiseSizeSpec::PotFraction(0.85)]
    };
    let make_raise_vec = |r: RaiseSizeSpec| -> Vec<RaiseSizeSpec> {
        if spr <= 4.5 && !matches!(r, RaiseSizeSpec::AllIn) {
            canonicalize_raise_list(vec![r, RaiseSizeSpec::AllIn], spr)
        } else {
            vec![r]
        }
    };

    // Calibrated Anti-Goodhart Mode B Flop config (lambda=1.5 from Phase 2A-2 Kill #5!)
    // Trust regions strictly stay inside `v14_champ` / `v16_icm` trained Flop support
    // (`[0.18P, 1.65P]` C-bet, `[0.18P, 1.00P]` Donk, `[0.45P, 1.55P]` Raise; curve-gated AllIn!).
    let hu_curve_opt = icm.map(|icm_cfg| {
        HuUtilityCurve::from_icm(
            icm_cfg,
            canon_pub_state.pot,
            canon_pub_state.oop_stack,
            canon_pub_state.ip_stack,
        )
    });
    let (allow_1s_ai, allow_multi_ai) =
        allin_menu_eligibility(spr, false, hero, hu_curve_opt.as_ref());
    let allow_flop_allin = allow_multi_ai;
    let ag_bet = AntiGoodhartConfig {
        lambda_good: 1.5,
        sigma_vn_base: 0.008,
        tau_add_vn_frac: 0.0035,
        delta_min_vn: 0.24,
        trust_min_frac: 0.18,
        trust_max_frac: 1.65,
        l1_drift_skip: 0.05,
        probe_iters: 3,
        max_raises_per_street: scout_max_raises,
        n_grid: 5,
        include_allin: allow_flop_allin,
        ..AntiGoodhartConfig::default()
    };
    let ag_donk = AntiGoodhartConfig {
        trust_max_frac: 1.00,
        n_grid: 4,
        include_allin: allow_1s_ai,
        ..ag_bet
    };
    let ag_raise = AntiGoodhartConfig {
        delta_min_vn: 0.19,
        trust_max_frac: 1.55,
        n_grid: 4,
        ..ag_bet
    };
    let r0_scout_iters = 4u32.min(cfg.scout_iterations.max(1));

    // For non-zero-sum ICM Role-2 spots (`IP` or `OOP !can_donk`), solve ONE compact converged
    // reference equilibrium (`128` iters on a clean 2-size polarized anchor `[0.25, 0.75]` +
    // optional `AllIn`) to freeze Villain's root strategy & the `Check -> Check` continuation,
    // eliminating both Flop & ValueNet Turn+River Braess self-handicapping AND high-BF lag!
    let frozen_sub: Option<FrozenCheckSubgame> = if let Some(icm_cfg) = icm {
        if !(hero == Player::Oop && canon_pub_state.can_donk) {
            let mut ref_bets: Vec<BetSizeSpec> = [0.25f32, 0.75]
                .into_iter()
                .filter(|&f| f < spr * 0.92)
                .map(BetSizeSpec::PotFraction)
                .collect();
            if allow_multi_ai || ref_bets.is_empty() {
                ref_bets.push(BetSizeSpec::AllIn);
            }
            ref_bets = canonicalize_bet_list(ref_bets, spr);
            let ref_plan = FlopGamePlan {
                name: "IcmRefRich".into(),
                hero,
                hero_flop_bets: ref_bets,
                hero_apply_on_donk: false,
                hero_flop_raises: std_raise.clone(),
                hero_max_raises: scout_max_raises,
                villain_flop_bets: vil_bets.clone(),
                villain_donk_bets: vil_donks.clone(),
                villain_flop_raises: base_vil_raises.clone(),
                villain_max_raises: scout_max_raises,
                scout_hero_ev_pot: 0.0,
                scout_leaves: 0,
                scout_score: 0.0,
                scout_ms: 0.0,
                candidate_scores: Vec::new(),
            };
            let ref_tb = TreeBuilder::new(tmpl.clone())
                .map_err(|e| format!("TreeBuilder::new failed in icm_ref: {e:?}"))?;
            let ref_tree = ref_plan
                .apply_to_tree_builder(ref_tb, spr, None)
                .build_from_state(
                    canon_pub_state.clone(),
                    comp_oop.clone(),
                    comp_ip.clone(),
                    DepthLimit::BeforeChance(Street::Flop),
                )
                .map_err(|e| format!("build_from_state failed in icm_ref: {e:?}"))?;
            build_frozen_check_subgame(
                ref_tree,
                &canon_pub_state,
                &comp_oop,
                &comp_ip,
                hero,
                pot_scale,
                128,
                64,
                Arc::clone(&leaf_eval),
                icm_cfg,
            )?
        } else {
            None
        }
    } else {
        None
    };

    let mut candidate_plans: Vec<CandidatePlanSpec> = Vec::new();
    let mut pre_solved: Vec<(CandidatePlanSpec, NodeLocalCfrSolver, f32, usize, f32)> = Vec::new();

    // Helper to deduplicate candidate plans before parallel Bilevel evaluation
    let push_unique_cand = |list: &mut Vec<CandidatePlanSpec>,
                            already: &[(CandidatePlanSpec, NodeLocalCfrSolver, f32, usize, f32)],
                            cand: CandidatePlanSpec| {
        let same_plan = |a: &CandidatePlanSpec, b: &CandidatePlanSpec| -> bool {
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

    let ctx: LeafProbeContext;

    if hero == Player::Oop && canon_pub_state.can_donk {
        // --- Role 1: OOP facing IP preflop aggressor (Continuous Donk + Continuous XR) ---
        let base_cand = CandidatePlanSpec {
            name: "OOPv2:NoDonk+XR0.85".into(),
            hero_bets: Vec::new(),
            hero_apply_on_donk: true,
            hero_raises: std_raise.clone(),
            hero_max_raises: cfg.max_raises,
        };
        let (base_solver, base_ev, base_lf, base_sc) = build_and_solve_plan_candidate(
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
            Arc::clone(&leaf_eval),
            icm,
            rake,
            None,
        )?;
        ctx = LeafProbeContext::from_solver(&base_solver, Arc::clone(&leaf_eval))?;

        // Locate OOP's single highest-reach facing-IP-bet node after Check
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

        // Run Root Donk LCB probe AND Top-Reach XR LCB probe IN PARALLEL (1 barrier!)
        let (donk_res, xr_res) = rayon::join(
            || probe_node_pure_offensive_lcb(&ctx, &base_solver, 0, min_bet, &ag_donk),
            || {
                if let Some((fnid, _)) = top_face_nid {
                    probe_node_pure_offensive_lcb(&ctx, &base_solver, fnid, min_bet, &ag_raise)
                        .map(|(v, _, _)| Some((fnid, v)))
                } else {
                    Ok(None)
                }
            },
        );
        let (donk_scores, _, _) = donk_res?;
        let tau_donk = ag_donk.tau_add_vn_frac * 0.5 * pot_scale;
        let mut donk_picks: Vec<(f32, BetSizeSpec, f32)> = Vec::new();
        for (xi, act, sc) in donk_scores {
            if sc.g_lcb <= tau_donk {
                break;
            }
            if let Some(bs) =
                action_to_bet_spec(act, canon_pub_state.pot, canon_pub_state.oop_stack)
            {
                if matches!(bs, BetSizeSpec::AllIn) && !allow_flop_allin {
                    continue;
                }
                if donk_picks
                    .iter()
                    .all(|&(pxi, _, _)| (xi - pxi).abs() >= ag_donk.delta_min_vn)
                {
                    donk_picks.push((xi, bs, sc.g_lcb));
                    if donk_picks.len() >= 2 {
                        break;
                    }
                }
            }
        }

        let mut best_small_xr: Option<(RaiseSizeSpec, f32)> = None;
        let mut best_large_xr: Option<(RaiseSizeSpec, f32)> = None;
        if let Some((fnid, r_scores)) = xr_res? {
            let st_f = &base_solver.tree().nodes[fnid].state;
            for (_, act, sc) in r_scores {
                if sc.g_lcb <= 0.0 {
                    break;
                }
                let Some(rs) = action_to_raise_spec(act, st_f) else {
                    continue;
                };
                if matches!(rs, RaiseSizeSpec::AllIn) && !allow_flop_allin {
                    continue;
                }
                let rf = raise_spec_eff_frac(rs, spr);
                if rf < 0.72 {
                    if best_small_xr.map_or(true, |(_, bg)| sc.g_lcb > bg) {
                        best_small_xr = Some((rs, sc.g_lcb));
                    }
                } else if rf > 1.02 || matches!(rs, RaiseSizeSpec::AllIn) {
                    if best_large_xr.map_or(true, |(_, bg)| sc.g_lcb > bg) {
                        best_large_xr = Some((rs, sc.g_lcb));
                    }
                }
            }
        }

        pre_solved.push((base_cand, base_solver, base_ev, base_lf, base_sc));

        if let Some((rs, _)) = best_small_xr {
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                CandidatePlanSpec {
                    name: format!("OOPv2:NoDonk+XR{}", fmt_raise_spec(rs)),
                    hero_bets: Vec::new(),
                    hero_apply_on_donk: true,
                    hero_raises: make_raise_vec(rs),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }
        if let Some((rl, _)) = best_large_xr {
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                CandidatePlanSpec {
                    name: format!("OOPv2:NoDonk+XR{}", fmt_raise_spec(rl)),
                    hero_bets: Vec::new(),
                    hero_apply_on_donk: true,
                    hero_raises: make_raise_vec(rl),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }

        let best_alt_xr = match (best_small_xr, best_large_xr) {
            (Some(a), Some(b)) => Some(if a.1 >= b.1 { a.0 } else { b.0 }),
            (Some(a), None) => Some(a.0),
            (None, Some(b)) => Some(b.0),
            (None, None) => None,
        };
        if let Some(&(_, bd1, _)) = donk_picks.first() {
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                CandidatePlanSpec {
                    name: format!("OOPv2:Donk{}+XR0.85", fmt_bet_spec(bd1)),
                    hero_bets: vec![bd1],
                    hero_apply_on_donk: true,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
            if let Some(rx) = best_alt_xr {
                push_unique_cand(
                    &mut candidate_plans,
                    &pre_solved,
                    CandidatePlanSpec {
                        name: format!("OOPv2:Donk{}+XR{}", fmt_bet_spec(bd1), fmt_raise_spec(rx)),
                        hero_bets: vec![bd1],
                        hero_apply_on_donk: true,
                        hero_raises: make_raise_vec(rx),
                        hero_max_raises: cfg.max_raises,
                    },
                );
            }
        }
    } else {
        // --- Role 2: IP C-Bettor OR OOP 3BP/4BP Aggressor (`!can_donk`) ---
        // Single-stage continuous LCB discovery + 1 parallel Bilevel verification batch (`<= v1` ms!).
        let tag = if hero == Player::Ip { "IPv2" } else { "OOPv2" };
        let hero_stack = match hero {
            Player::Oop => canon_pub_state.oop_stack,
            Player::Ip => canon_pub_state.ip_stack,
        };

        // Fast 4-iter Check-only base solve (~10ms) -> exact unpolluted Pure-Offensive LCB sweep!
        let r0_cand = CandidatePlanSpec {
            name: format!("{tag}:CheckOnly"),
            hero_bets: Vec::new(),
            hero_apply_on_donk: false,
            hero_raises: std_raise.clone(),
            hero_max_raises: cfg.max_raises,
        };
        let (r0_solver, r0_ev, r0_lf, r0_sc) = build_and_solve_plan_candidate(
            &canon_pub_state,
            &comp_oop,
            &comp_ip,
            &tmpl,
            spr,
            hero,
            &r0_cand,
            &vil_bets,
            &vil_donks,
            &base_vil_raises,
            scout_max_raises,
            r0_scout_iters,
            pot_scale,
            cfg.kappa_leaf,
            Arc::clone(&leaf_eval),
            icm,
            rake,
            None,
        )?;
        ctx = LeafProbeContext::from_solver(&r0_solver, Arc::clone(&leaf_eval))?;

        let bet_nid_opt = if hero == Player::Ip {
            r0_solver
                .actions_at_node(0)
                .iter()
                .position(|a| matches!(a, ActionKind::Check))
                .and_then(|chk_idx| r0_solver.child_at_node(0, chk_idx))
        } else {
            Some(0)
        };

        // Extract up to 3 well-separated continuous LCB peaks:
        //   - `b_sm`: highest-LCB small/medium continuous size `<= 0.58P` (guarantees DryA/3BP/ICM small bets!)
        //   - `b_lg`: highest-LCB well-separated size (`>= delta_min_vn` from `b_sm`)
        //   - `b_3rd`: third well-separated continuous peak (if positive LCB)
        let mut b_sm: Option<(f32, BetSizeSpec, f32)> = None;
        let mut b_lg: Option<(f32, BetSizeSpec, f32)> = None;
        let mut b_3rd: Option<(f32, BetSizeSpec, f32)> = None;
        let mut top_any_lcb = f32::NEG_INFINITY;

        if let Some(bet_nid) = bet_nid_opt {
            let (r0_scores, _, _) =
                probe_node_pure_offensive_lcb(&ctx, &r0_solver, bet_nid, min_bet, &ag_bet)?;
            let mut valid: Vec<(f32, BetSizeSpec, f32)> = Vec::with_capacity(r0_scores.len());
            for (xi, act, sc) in r0_scores {
                if let Some(bs) = action_to_bet_spec(act, canon_pub_state.pot, hero_stack) {
                    if matches!(bs, BetSizeSpec::AllIn) && !allow_flop_allin {
                        continue;
                    }
                    top_any_lcb = top_any_lcb.max(sc.g_lcb);
                    valid.push((xi, bs, sc.g_lcb));
                }
            }
            // 1. Best small/medium continuous size (<= 0.58P)
            for &(xi, bs, g) in &valid {
                if !matches!(bs, BetSizeSpec::AllIn) && bet_spec_eff_frac(bs, spr) <= 0.58 {
                    b_sm = Some((xi, bs, g));
                    break;
                }
            }
            // 2. Best well-separated companion continuous size (usually medium/large/overbet/geo/kink/AllIn)
            for &(xi, bs, g) in &valid {
                let sep_ok = b_sm.map_or(true, |(x0, _, _)| (xi - x0).abs() >= ag_bet.delta_min_vn);
                if sep_ok {
                    b_lg = Some((xi, bs, g));
                    break;
                }
            }
            // 3. Optional 3rd well-separated peak if positive LCB (captures 3-basin landscapes!)
            for &(xi, bs, g) in &valid {
                if g <= 0.0 {
                    break;
                }
                let sep_sm = b_sm.map_or(true, |(x0, _, _)| (xi - x0).abs() >= ag_bet.delta_min_vn);
                let sep_lg = b_lg.map_or(true, |(x1, _, _)| (xi - x1).abs() >= ag_bet.delta_min_vn);
                if sep_sm && sep_lg {
                    b_3rd = Some((xi, bs, g));
                    break;
                }
            }
        }

        if top_any_lcb <= 0.0 {
            if frozen_sub.is_some() {
                push_unique_cand(&mut candidate_plans, &pre_solved, r0_cand);
            } else {
                pre_solved.push((r0_cand, r0_solver, r0_ev, r0_lf, r0_sc));
            }
        }

        let mut single_peaks: Vec<(f32, BetSizeSpec, f32)> = Vec::new();
        if let Some(p) = b_sm {
            single_peaks.push(p);
        }
        if let Some(p) = b_lg {
            single_peaks.push(p);
        }
        if let Some(p) = b_3rd {
            single_peaks.push(p);
        }
        if single_peaks.is_empty() {
            single_peaks.push((0.285, BetSizeSpec::PotFraction(0.33), 0.0));
        }

        // Propose up to 3 continuous 1-size plans + up to 2 continuous 2-size polarized pairs (max 5 trees!)
        for &(_, bs, _) in &single_peaks {
            if matches!(bs, BetSizeSpec::AllIn) && !allow_1s_ai {
                continue;
            }
            push_unique_cand(
                &mut candidate_plans,
                &pre_solved,
                CandidatePlanSpec {
                    name: format!("{tag}:1S({})", fmt_bet_spec(bs)),
                    hero_bets: vec![bs],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }
        if let (Some((_, b0, _)), Some((_, b1, g1))) = (b_sm, b_lg) {
            if g1 > 0.0 {
                let pair = canonicalize_bet_list(vec![b0, b1], spr);
                if pair.len() == 2 {
                    push_unique_cand(
                        &mut candidate_plans,
                        &pre_solved,
                        CandidatePlanSpec {
                            name: format!(
                                "{tag}:2S({},{})",
                                fmt_bet_spec(pair[0]),
                                fmt_bet_spec(pair[1])
                            ),
                            hero_bets: pair,
                            hero_apply_on_donk: false,
                            hero_raises: std_raise.clone(),
                            hero_max_raises: cfg.max_raises,
                        },
                    );
                }
            }
        }
        if let Some((_, b2, g2)) = b_3rd {
            if g2 > 0.0 {
                // Pair b_3rd with whichever of b_sm / b_lg gives the widest complementary pair!
                let anchor = match (b_sm, b_lg) {
                    (Some((_, bs, _)), Some((_, bl, _))) => {
                        if bet_spec_log_dist(bs, b2, spr) >= bet_spec_log_dist(bl, b2, spr) {
                            bs
                        } else {
                            bl
                        }
                    }
                    (Some((_, bs, _)), None) => bs,
                    (None, Some((_, bl, _))) => bl,
                    (None, None) => b2,
                };
                if bet_spec_log_dist(anchor, b2, spr) >= ag_bet.delta_min_vn {
                    let pair = canonicalize_bet_list(vec![anchor, b2], spr);
                    if pair.len() == 2 {
                        push_unique_cand(
                            &mut candidate_plans,
                            &pre_solved,
                            CandidatePlanSpec {
                                name: format!(
                                    "{tag}:2S({},{})",
                                    fmt_bet_spec(pair[0]),
                                    fmt_bet_spec(pair[1])
                                ),
                                hero_bets: pair,
                                hero_apply_on_donk: false,
                                hero_raises: std_raise.clone(),
                                hero_max_raises: cfg.max_raises,
                            },
                        );
                    }
                }
            }
        }
    }

    // Optional contrastive negative/diverse plans for v3 Critic dataset generation (0 overhead live!)
    if add_contrastive_for_critic {
        let extras = if hero == Player::Oop && canon_pub_state.can_donk {
            vec![
                CandidatePlanSpec {
                    name: "C:NoDonk+XR0.50".into(),
                    hero_bets: Vec::new(),
                    hero_apply_on_donk: true,
                    hero_raises: make_raise_vec(RaiseSizeSpec::PotFraction(0.50)),
                    hero_max_raises: cfg.max_raises,
                },
                CandidatePlanSpec {
                    name: "C:NoDonk+XR1.25".into(),
                    hero_bets: Vec::new(),
                    hero_apply_on_donk: true,
                    hero_raises: make_raise_vec(RaiseSizeSpec::PotFraction(1.25)),
                    hero_max_raises: cfg.max_raises,
                },
                CandidatePlanSpec {
                    name: "C:Donk0.20+XR0.85".into(),
                    hero_bets: vec![BetSizeSpec::PotFraction(0.20)],
                    hero_apply_on_donk: true,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
                CandidatePlanSpec {
                    name: "C:Donk0.55+XR0.85".into(),
                    hero_bets: vec![BetSizeSpec::PotFraction(0.55)],
                    hero_apply_on_donk: true,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            ]
        } else {
            let mut v = vec![
                CandidatePlanSpec {
                    name: "C:1S(0.25)".into(),
                    hero_bets: vec![BetSizeSpec::PotFraction(0.25)],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
                CandidatePlanSpec {
                    name: "C:1S(0.67)".into(),
                    hero_bets: vec![BetSizeSpec::PotFraction(0.67)],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
                CandidatePlanSpec {
                    name: "C:1S(1.35)".into(),
                    hero_bets: vec![BetSizeSpec::PotFraction(1.35)],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
                CandidatePlanSpec {
                    name: "C:2S(0.25,1.25)".into(),
                    hero_bets: vec![
                        BetSizeSpec::PotFraction(0.25),
                        BetSizeSpec::PotFraction(1.25),
                    ],
                    hero_apply_on_donk: false,
                    hero_raises: std_raise.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            ];
            if allow_1s_ai {
                v.push(CandidatePlanSpec {
                    name: "C:1S(AI)".into(),
                    hero_bets: vec![BetSizeSpec::AllIn],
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
                CandidatePlanSpec {
                    name: nm.clone(),
                    hero_bets: bets.clone(),
                    hero_apply_on_donk: *on_donk,
                    hero_raises: raises.clone(),
                    hero_max_raises: cfg.max_raises,
                },
            );
        }
    }

    // 2. Single parallel exact Bilevel Verification of the 2-5 continuous ACM-DO candidates!
    let frozen_sub_ref = frozen_sub.as_ref();
    let par_solved: Result<Vec<(CandidatePlanSpec, NodeLocalCfrSolver, f32, usize, f32)>, String> =
        candidate_plans
            .into_par_iter()
            .map(|cand| {
                let (s, ev, lf, sc) = build_and_solve_plan_candidate(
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
                    Arc::clone(&leaf_eval),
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

    // 3. One-Way Add-Only Villain Counter-Check (`<= 0.35P` small-bet anti-collapse guard!)
    // Inspect the top candidate if it uses a small bet `<= 0.35P`; if Villain genuinely discovers a
    // high-leverage counter-raise (`>= 9 mPot`), re-score ONLY that small-bet candidate under
    // `T_V^det+` (1 tree!) and compare directly against #2!
    let mut final_vil_raises = base_vil_raises.clone();
    let mut added_vil_counter: Option<RaiseSizeSpec> = None;
    if let Some((top_cand, top_solver, _, _, _)) = all_solved.first() {
        if has_small_bet(&top_cand.hero_bets) {
            if let Some(counter_r) = villain_small_bet_counter_check(
                &ctx,
                top_solver,
                hero,
                &final_vil_raises,
                spr,
                min_bet,
                pot_scale,
                &ag_raise,
            )? {
                final_vil_raises.push(counter_r);
                final_vil_raises = canonicalize_raise_list(final_vil_raises, spr);
                added_vil_counter = Some(counter_r);
            }
        }
    }

    let mut ranked: Vec<(CandidatePlanSpec, f32, usize, f32)> = all_solved
        .into_iter()
        .map(|(c, _, ev, lf, sc)| (c, ev, lf, sc))
        .collect();
    // B4 fix: whenever `+V` Villain counter-check triggers, re-evaluate ALL `has_small_bet`
    // candidates under `T_V^det+` in parallel so no unpenalized small-bet candidate jumps
    // ahead of `#1` (fixing both live Mode B ranking AND Critic training labels!).
    if added_vil_counter.is_some() && !ranked.is_empty() {
        let small_indices: Vec<usize> = ranked
            .iter()
            .enumerate()
            .filter(|(_, (c, _, _, _))| has_small_bet(&c.hero_bets))
            .map(|(i, _)| i)
            .collect();
        let reevals: Result<Vec<(usize, f32, usize, f32)>, String> = small_indices
            .into_par_iter()
            .map(|idx| {
                let cand = &ranked[idx].0;
                let (_, ev_new, lf_new, sc_new) = build_and_solve_plan_candidate(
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
                    Arc::clone(&leaf_eval),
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
        .ok_or_else(|| "no candidate game plans generated in plan_flop_game_tree_v2".to_string())?;
    // Only attach the extra small-bet Villain counter-raise to Pass 2 if the winning Hero plan
    // actually keeps a small bet `<= 0.35P` (otherwise keep clean `T_V^det` with zero bloat!).
    if has_small_bet(&best_cand.hero_bets) {
        if let Some(cr) = added_vil_counter {
            best_cand.name = format!("{}+V{}", best_cand.name, fmt_raise_spec(cr));
        }
    } else {
        final_vil_raises = base_vil_raises;
    }

    let plan = FlopGamePlan {
        name: best_cand.name,
        hero,
        hero_flop_bets: best_cand.hero_bets,
        hero_apply_on_donk: best_cand.hero_apply_on_donk,
        hero_flop_raises: best_cand.hero_raises,
        hero_max_raises: best_cand.hero_max_raises,
        villain_flop_bets: vil_bets,
        villain_donk_bets: vil_donks,
        villain_flop_raises: final_vil_raises,
        villain_max_raises: vil_max_raises,
        scout_hero_ev_pot: best_ev,
        scout_leaves: best_leaves,
        scout_score: best_score,
        scout_ms: t0.elapsed().as_secs_f64() * 1000.0,
        candidate_scores,
    };
    Ok((plan, evaluated_candidates))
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

/// Run the Non-Circular Equal-Budget (`budget_ms`) 5-Way Unified Rich 49x48 Full-Tree Oracle Benchmark:
///   1. `Baseline-0`: Current static Flop tree (`[0.33, 0.75]`, donk `[0.33]`, raise `2.5x`)
///   2. `Baseline-1`: Static Flop tree + `PotFraction(0.85)` raise fix alone
///   3. `Control-Freq`: Naive frequency-based pruning from a single thick tree
///   4. `GP-v1`: Discrete-template Asymmetric Bilevel Minimax Game-Plan (`plan_flop_game_tree_v1`)
///   5. `GP-v2`: Phase 2B Mode B Continuous Pure-Offensive `ACM-DO` (`plan_flop_game_tree_v2`)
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
    run_bench_flop_gameplan_with_prior(
        flop_eval,
        None,
        suite,
        max_combos,
        oracle_iters,
        budget_ms,
        kappa_leaf,
        scout_iters,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_bench_flop_gameplan_with_prior(
    flop_eval: Arc<dyn LeafValueEvaluator>,
    sizing_prior: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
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
    let supports_curve = flop_eval.supports_utility_curve();
    let spots: Vec<&GamePlanBenchSpot> = match suite {
        "plan-only" => {
            println!(
                "\n=== FAST GAME-PLAN v1 vs v2 DIAGNOSTIC (scout_k={}, scout_it={}, kappa={:.4}) ===",
                gp_cfg.scout_target_combos, gp_cfg.scout_iterations, gp_cfg.kappa_leaf
            );
            println!(
                "{:<14} {:<6} | {:>11} | {:<24} | {:<28} | {:<18} | {:<24}",
                "Spot", "Type", "ms(v1/v2)", "OOP v1", "OOP v2 (ACM-DO)", "IP v1", "IP v2 (ACM-DO)"
            );
            println!("{}", "-".repeat(138));
            let mut tot_v1 = 0.0;
            let mut tot_v2 = 0.0;
            let mut n_ran = 0usize;
            for s in GAMEPLAN_BENCH_SPOTS_24 {
                if !s.payouts.is_empty() && !supports_curve {
                    continue;
                }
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
                let p1o = plan_flop_game_tree_v1(
                    &pub_state,
                    &raw_oop,
                    &raw_ip,
                    Player::Oop,
                    Arc::clone(&flop_eval),
                    icm_opt.as_ref(),
                    RakeConfig::NONE,
                    gp_cfg,
                )?;
                let p1i = plan_flop_game_tree_v1(
                    &pub_state,
                    &raw_oop,
                    &raw_ip,
                    Player::Ip,
                    Arc::clone(&flop_eval),
                    icm_opt.as_ref(),
                    RakeConfig::NONE,
                    gp_cfg,
                )?;
                let p2o = plan_flop_game_tree_v2(
                    &pub_state,
                    &raw_oop,
                    &raw_ip,
                    Player::Oop,
                    Arc::clone(&flop_eval),
                    icm_opt.as_ref(),
                    RakeConfig::NONE,
                    gp_cfg,
                )?;
                let p2i = plan_flop_game_tree_v2(
                    &pub_state,
                    &raw_oop,
                    &raw_ip,
                    Player::Ip,
                    Arc::clone(&flop_eval),
                    icm_opt.as_ref(),
                    RakeConfig::NONE,
                    gp_cfg,
                )?;
                let ms1 = 0.5 * (p1o.scout_ms + p1i.scout_ms);
                let ms2 = 0.5 * (p2o.scout_ms + p2i.scout_ms);
                tot_v1 += ms1;
                tot_v2 += ms2;
                n_ran += 1;
                println!(
                    "{:<14} {:<6} | {:>5.1}/{:<5.1} | {:<24} | {:<28} | {:<18} | {:<24}",
                    s.name, s.archetype, ms1, ms2, p1o.name, p2o.name, p1i.name, p2i.name
                );
            }
            println!(
                "Average Pass-1 planning latency ({} spots): v1={:.1}ms | v2(ACM-DO)={:.1}ms",
                n_ran,
                tot_v1 / n_ran.max(1) as f64,
                tot_v2 / n_ran.max(1) as f64
            );
            return Ok(());
        }
        "smoke" => GAMEPLAN_BENCH_SPOTS_24.iter().take(1).collect(),
        "chipev" => GAMEPLAN_BENCH_SPOTS_24
            .iter()
            .filter(|s| s.payouts.is_empty())
            .step_by(3)
            .collect(),
        "icm" => GAMEPLAN_BENCH_SPOTS_24
            .iter()
            .filter(|s| !s.payouts.is_empty())
            .collect(),
        "core" => GAMEPLAN_BENCH_SPOTS_24
            .iter()
            .step_by(3)
            .filter(|s| s.payouts.is_empty() || supports_curve)
            .collect(),
        _ => GAMEPLAN_BENCH_SPOTS_24
            .iter()
            .filter(|s| s.payouts.is_empty() || supports_curve)
            .collect(),
    };

    println!("\n==================================================================================================================================");
    println!(
        "NON-CIRCULAR UNIFIED 49x48 ORACLE GAME-PLAN BENCHMARK (suite={}, spots={}, max_combos={}, oracle_it={}, budget={}ms, kappa={:.4})",
        suite,
        spots.len(),
        max_combos,
        oracle_iters,
        budget_ms,
        kappa_leaf
    );
    println!("  Manifest: Base0=Static(33%/75%, 2.5x raise, max_r=1) | Base1=Static(33%/75%, 0.85P raise, max_r=1) | Freq/GPv1/GPv2/ModeC");
    println!("==================================================================================================================================");
    println!(
        "{:<14} {:<6} | {:>5} | {:>7} {:>7} {:>7} {:>7} {:>7} | {:>9} | {:<25} | {:<24}",
        "Spot", "Type", "Orc%", "Base0%", "Base1%", "Freq%", "GPv1%", "GPv2%", "ms(1/2)", "OOP GP-v2", "IP GP-v2"
    );
    println!("{}", "-".repeat(138));

    let mut b0_losses = Vec::new();
    let mut b1_losses = Vec::new();
    let mut fr_losses = Vec::new();
    let mut g1_losses = Vec::new();
    let mut g2_losses = Vec::new();
    let mut mc_losses = Vec::new();
    let mut b1_iters_all = Vec::new();
    let mut g1_iters_all = Vec::new();
    let mut g2_iters_all = Vec::new();
    let mut mc_iters_all = Vec::new();
    let mut g1_plan_ms_all = Vec::new();
    let mut g2_plan_ms_all = Vec::new();
    let mut mc_plan_ms_all = Vec::new();

    let mut by_arch: HashMap<&str, (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> =
        HashMap::new();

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

        // Precompute GP-v2 plans first so we can build the NON-CIRCULAR UNIFIED 49x48 Oracle
        // (`Rich U GP-v2`), guaranteeing zero snap-rounding distortion for continuous GP-v2 sizes
        // while ALL 5 methods face the exact same rich Oracle!
        let gp2_plan_o = plan_flop_game_tree_v2(
            &pub_state,
            &oop,
            &ip,
            Player::Oop,
            Arc::clone(&flop_eval),
            icm_opt.as_ref(),
            RakeConfig::NONE,
            gp_cfg,
        )?;
        let gp2_plan_i = plan_flop_game_tree_v2(
            &pub_state,
            &oop,
            &ip,
            Player::Ip,
            Arc::clone(&flop_eval),
            icm_opt.as_ref(),
            RakeConfig::NONE,
            gp_cfg,
        )?;
        let mc_plans = if let Some(ref sp) = sizing_prior {
            let po = sp.propose_flop_plan(
                &pub_state,
                &oop,
                &ip,
                Player::Oop,
                icm_opt.as_ref(),
                RakeConfig::NONE,
                gp_cfg.max_raises,
            )?;
            let pi = sp.propose_flop_plan(
                &pub_state,
                &oop,
                &ip,
                Player::Ip,
                icm_opt.as_ref(),
                RakeConfig::NONE,
                gp_cfg.max_raises,
            )?;
            Some((po, pi))
        } else {
            None
        };

        // 1. Build & solve Unified Rich 49x48 Full-Tree Reference Oracle (`Rich U GP-v2`)!
        let big_bet = if spr <= 3.0 {
            BetSizeSpec::AllIn
        } else {
            BetSizeSpec::PotFraction(1.35)
        };
        let mut oracle_first_bets = vec![
            BetSizeSpec::PotFraction(0.25),
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.50),
            BetSizeSpec::PotFraction(0.75),
            big_bet,
        ];
        let mut oracle_donks = vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.65),
        ];
        let mut oracle_raises = vec![
            RaiseSizeSpec::PotFraction(0.45),
            RaiseSizeSpec::PotFraction(0.85),
            RaiseSizeSpec::PotFraction(1.25),
        ];
        for &b in &gp2_plan_i.hero_flop_bets {
            oracle_first_bets.push(b);
        }
        if gp2_plan_o.hero_apply_on_donk && s.can_donk {
            for &b in &gp2_plan_o.hero_flop_bets {
                oracle_donks.push(b);
            }
        } else {
            for &b in &gp2_plan_o.hero_flop_bets {
                oracle_first_bets.push(b);
            }
        }
        for &r in gp2_plan_o
            .hero_flop_raises
            .iter()
            .chain(gp2_plan_i.hero_flop_raises.iter())
        {
            oracle_raises.push(r);
        }
        if let Some((ref mco, ref mci)) = mc_plans {
            for &b in &mci.hero_flop_bets {
                oracle_first_bets.push(b);
            }
            if mco.hero_apply_on_donk && s.can_donk {
                for &b in &mco.hero_flop_bets {
                    oracle_donks.push(b);
                }
            } else {
                for &b in &mco.hero_flop_bets {
                    oracle_first_bets.push(b);
                }
            }
            for &r in mco
                .hero_flop_raises
                .iter()
                .chain(mci.hero_flop_raises.iter())
            {
                oracle_raises.push(r);
            }
        }
        oracle_first_bets = canonicalize_bet_list(oracle_first_bets, spr);
        oracle_donks = canonicalize_bet_list(oracle_donks, spr);
        oracle_raises = canonicalize_raise_list(oracle_raises, spr);

        let rich_abs = ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: oracle_first_bets,
                donk_bet_sizes: oracle_donks,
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
                raise_sizes: oracle_raises,
                max_raises_per_street: 1,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 0.40,
                force_all_in_threshold: 0.18,
                merging_threshold: 0.09,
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

        // --- Method 4: GP-v1 (Discrete-Template Asymmetric Bilevel Minimax Game-Plan) ---
        let gp1_plan_o = plan_flop_game_tree_v1(
            &pub_state,
            &oop,
            &ip,
            Player::Oop,
            Arc::clone(&flop_eval),
            icm_opt.as_ref(),
            RakeConfig::NONE,
            gp_cfg,
        )?;
        let gp1_rem_o = budget_ms
            .saturating_sub(gp1_plan_o.scout_ms.round() as u64)
            .max(50);
        let (gp1_o, gp1_it_o) = eval_hero_tree(
            &mut oracle,
            gp1_plan_o.apply_to_tree_builder(
                TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                spr,
                None,
            ),
            Player::Oop,
            gp1_rem_o,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let gp1_plan_i = plan_flop_game_tree_v1(
            &pub_state,
            &oop,
            &ip,
            Player::Ip,
            Arc::clone(&flop_eval),
            icm_opt.as_ref(),
            RakeConfig::NONE,
            gp_cfg,
        )?;
        let gp1_rem_i = budget_ms
            .saturating_sub(gp1_plan_i.scout_ms.round() as u64)
            .max(50);
        let (gp1_i, gp1_it_i) = eval_hero_tree(
            &mut oracle,
            gp1_plan_i.apply_to_tree_builder(
                TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                spr,
                None,
            ),
            Player::Ip,
            gp1_rem_i,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let gp1_avg = 0.5 * (gp1_o + gp1_i);

        // --- Method 5: GP-v2 (Phase 2B Mode B Continuous Pure-Offensive ACM-DO!) ---
        let gp2_rem_o = budget_ms
            .saturating_sub(gp2_plan_o.scout_ms.round() as u64)
            .max(50);
        let (gp2_o, gp2_it_o) = eval_hero_tree(
            &mut oracle,
            gp2_plan_o.apply_to_tree_builder(
                TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                spr,
                None,
            ),
            Player::Oop,
            gp2_rem_o,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let gp2_rem_i = budget_ms
            .saturating_sub(gp2_plan_i.scout_ms.round() as u64)
            .max(50);
        let (gp2_i, gp2_it_i) = eval_hero_tree(
            &mut oracle,
            gp2_plan_i.apply_to_tree_builder(
                TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                spr,
                None,
            ),
            Player::Ip,
            gp2_rem_i,
            if budget_ms == 0 { Some(160) } else { None },
        )?;
        let gp2_avg = 0.5 * (gp2_o + gp2_i);

        // --- Optional Method 6: Mode C Distilled Sizing-Prior MLP (`< 0.15ms` Pass-1!) ---
        let mut mc_tag = String::new();
        if let Some((ref mco, ref mci)) = mc_plans {
            let mc_rem_o = budget_ms
                .saturating_sub(mco.scout_ms.round() as u64)
                .max(50);
            let (mc_o, mc_it_o) = eval_hero_tree(
                &mut oracle,
                mco.apply_to_tree_builder(
                    TreeBuilder::new(b1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                    spr,
                    None,
                ),
                Player::Oop,
                mc_rem_o,
                if budget_ms == 0 { Some(160) } else { None },
            )?;
            let mc_rem_i = budget_ms
                .saturating_sub(mci.scout_ms.round() as u64)
                .max(50);
            let (mc_i, mc_it_i) = eval_hero_tree(
                &mut oracle,
                mci.apply_to_tree_builder(
                    TreeBuilder::new(b1_tmpl).map_err(|e| format!("{e:?}"))?,
                    spr,
                    None,
                ),
                Player::Ip,
                mc_rem_i,
                if budget_ms == 0 { Some(160) } else { None },
            )?;
            let mc_avg = 0.5 * (mc_o + mc_i);
            let mc_it_m = (mc_it_o + mc_it_i) / 2;
            let mc_ms = 0.5 * (mco.scout_ms + mci.scout_ms);
            mc_losses.push(mc_avg);
            mc_iters_all.push(mc_it_m as f64);
            mc_plan_ms_all.push(mc_ms);
            mc_tag = format!(" | ModeC={mc_avg:5.2}% ({mc_ms:.2}ms, it={mc_it_m}) [{}/{}]", mco.name, mci.name);
        }

        let b1_it_m = (b1_it_o + b1_it_i) / 2;
        let g1_it_m = (gp1_it_o + gp1_it_i) / 2;
        let g2_it_m = (gp2_it_o + gp2_it_i) / 2;
        let ms1 = 0.5 * (gp1_plan_o.scout_ms + gp1_plan_i.scout_ms);
        let ms2 = 0.5 * (gp2_plan_o.scout_ms + gp2_plan_i.scout_ms);
        println!(
            "{:<14} {:<6} | {:>4.2}% | {:>6.2}% {:>6.2}% {:>6.2}% {:>6.2}% {:>6.2}% | {:>4.0}/{:<4.0} | {:<25} | {:<24}{}",
            s.name,
            s.archetype,
            orc_nc_pot,
            b0_avg,
            b1_avg,
            fr_avg,
            gp1_avg,
            gp2_avg,
            ms1,
            ms2,
            gp2_plan_o.name,
            gp2_plan_i.name,
            mc_tag,
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());

        b0_losses.push(b0_avg);
        b1_losses.push(b1_avg);
        fr_losses.push(fr_avg);
        g1_losses.push(gp1_avg);
        g2_losses.push(gp2_avg);
        b1_iters_all.push(b1_it_m as f64);
        g1_iters_all.push(g1_it_m as f64);
        g2_iters_all.push(g2_it_m as f64);
        g1_plan_ms_all.push(ms1);
        g2_plan_ms_all.push(ms2);

        let entry = by_arch
            .entry(s.archetype)
            .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()));
        entry.0.push(b0_avg);
        entry.1.push(b1_avg);
        entry.2.push(fr_avg);
        entry.3.push(gp1_avg);
        entry.4.push(gp2_avg);
    }

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let max_v = |v: &[f64]| v.iter().copied().fold(0.0f64, f64::max);
    let m_b0 = mean(&b0_losses);
    let m_b1 = mean(&b1_losses);
    let m_fr = mean(&fr_losses);
    let m_g1 = mean(&g1_losses);
    let m_g2 = mean(&g2_losses);

    println!("{}", "-".repeat(138));
    println!(
        "OVERALL MEAN ({} spots) | Base0={:.2}% | Base1={:.2}% | Freq={:.2}% | GP-v1={:.2}% | GP-v2={:.2}% (vs B0: {:+.1}%, B1: {:+.1}%, v1: {:+.1}%)",
        b0_losses.len(),
        m_b0,
        m_b1,
        m_fr,
        m_g1,
        m_g2,
        100.0 * (m_g2 - m_b0) / m_b0.max(1e-9),
        100.0 * (m_g2 - m_b1) / m_b1.max(1e-9),
        100.0 * (m_g2 - m_g1) / m_g1.max(1e-9),
    );
    println!(
        "WORST-SPOT MAX LOSS     | Base0={:.2}% | Base1={:.2}% | Freq={:.2}% | GP-v1={:.2}% | GP-v2={:.2}%",
        max_v(&b0_losses),
        max_v(&b1_losses),
        max_v(&fr_losses),
        max_v(&g1_losses),
        max_v(&g2_losses),
    );
    println!(
        "PASS 1/2 SPEED TELEMETRY| Avg Scout: v1={:.1}ms, v2={:.1}ms | Avg Pass2 Iters: B1={:.1}, v1={:.1}, v2={:.1}",
        mean(&g1_plan_ms_all),
        mean(&g2_plan_ms_all),
        mean(&b1_iters_all),
        mean(&g1_iters_all),
        mean(&g2_iters_all),
    );
    if !mc_losses.is_empty() {
        let m_mc = mean(&mc_losses);
        println!(
            "MODE C DISTILLED PRIOR  | Mean={:.2}% (vs B1: {:+.1}%, vs ModeB v2: {:+.1}%) | Max={:.2}% | Avg Scout={:.2}ms | Avg Pass2 Iters={:.1}",
            m_mc,
            100.0 * (m_mc - m_b1) / m_b1.max(1e-9),
            100.0 * (m_mc - m_g2) / m_g2.max(1e-9),
            max_v(&mc_losses),
            mean(&mc_plan_ms_all),
            mean(&mc_iters_all),
        );
    }
    println!("\nBy Archetype (Unified 49x48 Oracle True-Game Loss % of pot):");
    let mut keys: Vec<&str> = by_arch.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let (v0, v1, vf, vg1, vg2) = &by_arch[k];
        println!(
            "  {:<8}: Base0={:>6.2}% | Base1={:>6.2}% | Freq={:>6.2}% | GP-v1={:>6.2}% | GP-v2={:>6.2}%",
            k,
            mean(v0),
            mean(v1),
            mean(vf),
            mean(vg1),
            mean(vg2),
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

    /// Deliberately suit-index-sensitive mock LeafValueEvaluator (simulating ~1e-3 f32 SIMD
    /// suit-order non-associativity in neural ValueNets!) to prove `canonicalize_board_and_ranges`
    /// makes `plan_flop_game_tree_v2` 100% BIT-EXACT across ALL suit permutations & paired card orders!
    #[derive(Debug)]
    struct SuitNoisyLinearFlopEval;

    impl LeafValueEvaluator for SuitNoisyLinearFlopEval {
        fn evaluate_leaf(
            &self,
            req: &pokedr_core::LeafEvalContext<'_>,
            out: &mut [f32],
        ) -> Result<(), String> {
            let pot = req.pot as f32;
            let b_bias: f32 = req
                .board
                .cards()
                .iter()
                .enumerate()
                .map(|(k, c)| ((k + 1) as f32) * (c.suit as usize as f32) * 1e-4)
                .sum();
            let (my_combos, opp_combos, opp_reach) = match req.update_player {
                Player::Oop => (req.oop_combos, req.ip_combos, req.ip_reach),
                Player::Ip => (req.ip_combos, req.oop_combos, req.oop_reach),
            };
            let opp_total: f32 = opp_reach.iter().copied().sum();
            for (i, cw) in my_combos.iter().enumerate() {
                let s = (cw.first.rank as u8 as f32 + cw.second.rank as u8 as f32) / 24.0;
                let mut blocked = 0.0f32;
                for (j, ocw) in opp_combos.iter().enumerate() {
                    if ocw.first == cw.first
                        || ocw.first == cw.second
                        || ocw.second == cw.first
                        || ocw.second == cw.second
                    {
                        blocked += opp_reach[j];
                    }
                }
                let legal_opp = (opp_total - blocked).max(0.0);
                // Smooth pot-sensitive value with suit-order bias `b_bias`
                let eq = (0.35f32 + 0.30 * s + b_bias).clamp(0.05, 0.95);
                out[i] = legal_opp * pot * (eq - 0.5);
            }
            Ok(())
        }
    }

    #[test]
    fn plan_flop_game_tree_v2_bit_exact_suit_symmetry_kill4() {
        let eval: Arc<dyn LeafValueEvaluator> = Arc::new(SuitNoisyLinearFlopEval);
        let cfg = GamePlanConfig {
            scout_target_combos: 28,
            scout_iterations: 10,
            kappa_leaf: 0.0012,
            max_raises: 2,
        };
        let base_oop = RangeSpec::from_str(SRP_BB_DEF).unwrap();
        let base_ip = RangeSpec::from_str(SRP_SB_OPEN).unwrap();

        // Test BOTH rainbow AND paired boards with swapped paired-card orderings!
        let cases: &[(&str, &str, bool)] = &[
            ("As7d2c", "Ah7s2d", true),
            ("QdQs6h", "QsQd6c", true),
            ("QhQc6s", "QdQs6h", false),
            ("JhTd8d", "JsTc8c", true),
        ];
        for &(b1_str, b2_str, can_donk) in cases {
            let b1 = Board::from_str(b1_str).unwrap();
            let b2 = Board::from_str(b2_str).unwrap();
            let o1 = base_oop.without_board_conflicts(&b1);
            let i1 = base_ip.without_board_conflicts(&b1);
            let o2 = base_oop.without_board_conflicts(&b2);
            let i2 = base_ip.without_board_conflicts(&b2);
            let mk_state = |board: Board| PublicState {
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
                can_donk,
                player: Player::Oop,
            };
            for hero in [Player::Oop, Player::Ip] {
                let p1 = plan_flop_game_tree_v2(
                    &mk_state(b1.clone()),
                    &o1,
                    &i1,
                    hero,
                    Arc::clone(&eval),
                    None,
                    RakeConfig::NONE,
                    cfg,
                )
                .unwrap();
                let p2 = plan_flop_game_tree_v2(
                    &mk_state(b2.clone()),
                    &o2,
                    &i2,
                    hero,
                    Arc::clone(&eval),
                    None,
                    RakeConfig::NONE,
                    cfg,
                )
                .unwrap();
                assert_eq!(
                    p1.name, p2.name,
                    "Suit-symmetry name mismatch on {b1_str} vs {b2_str} ({hero:?})"
                );
                assert_eq!(
                    p1.hero_flop_bets, p2.hero_flop_bets,
                    "Suit-symmetry hero_flop_bets mismatch on {b1_str} vs {b2_str} ({hero:?})"
                );
                assert_eq!(
                    p1.hero_flop_raises, p2.hero_flop_raises,
                    "Suit-symmetry hero_flop_raises mismatch on {b1_str} vs {b2_str} ({hero:?})"
                );
                assert_eq!(
                    p1.villain_flop_raises, p2.villain_flop_raises,
                    "Suit-symmetry villain_flop_raises mismatch on {b1_str} vs {b2_str} ({hero:?})"
                );
                assert_eq!(
                    (p1.scout_score - p2.scout_score).abs(),
                    0.0,
                    "Suit-symmetry score must be bit-exact 0.0 on {b1_str} vs {b2_str} ({hero:?}): {} vs {}",
                    p1.scout_score,
                    p2.scout_score
                );
            }
        }
    }

    #[test]
    fn plan_flop_game_tree_v2_preserves_villain_deterrence_and_builds_valid_trees() {
        let eval: Arc<dyn LeafValueEvaluator> = Arc::new(SuitNoisyLinearFlopEval);
        let cfg = GamePlanConfig {
            scout_target_combos: 28,
            scout_iterations: 10,
            kappa_leaf: 0.0012,
            max_raises: 2,
        };
        let board = Board::from_str("7h6d5c").unwrap();
        let oop = RangeSpec::from_str(SRP_BB_DEF)
            .unwrap()
            .without_board_conflicts(&board);
        let ip = RangeSpec::from_str(SRP_SB_OPEN)
            .unwrap()
            .without_board_conflicts(&board);
        let st = PublicState {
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
        let spr = 19775.0 / 450.0;
        for hero in [Player::Oop, Player::Ip] {
            let (base_vb, base_vd, base_vr, _) = villain_deterrence_grid(spr, hero, true);
            let plan = plan_flop_game_tree_v2(
                &st,
                &oop,
                &ip,
                hero,
                Arc::clone(&eval),
                None,
                RakeConfig::NONE,
                cfg,
            )
            .unwrap();
            assert_eq!(
                plan.villain_flop_bets, base_vb,
                "Villain deterrence bets must NEVER be pruned ({hero:?})"
            );
            assert_eq!(
                plan.villain_donk_bets, base_vd,
                "Villain deterrence donks must NEVER be pruned ({hero:?})"
            );
            assert!(
                plan.villain_flop_raises.len() >= base_vr.len(),
                "Villain deterrence raises must be add-only ({hero:?}): {:?} vs {:?}",
                plan.villain_flop_raises,
                base_vr
            );
            // Verify resulting plan cleanly builds a Pass-2 BeforeChance(Flop) tree!
            let tmpl = base_flop_template(spr);
            let tb = plan.apply_to_tree_builder(TreeBuilder::new(tmpl).unwrap(), spr, None);
            let tree = tb
                .build_from_state(
                    st.clone(),
                    oop.clone(),
                    ip.clone(),
                    DepthLimit::BeforeChance(Street::Flop),
                )
                .unwrap();
            assert!(tree.nodes.len() >= 3);
        }
    }
}
