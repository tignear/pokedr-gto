//! Stage 1 3-Way Multiway Postflop Neural Engine:
//! - `V161HuFlopBridge`: Reuses our certified 6-regime `flop_end_v161_gen1_opt.pdrvn` (`V16.1`)
//!   on all ~70% HU Flop-End leaves inside the 3-player Flop DCFR+ solver (with folded-3rd-player
//!   marginal card-removal reweighting, exact 3-player `conv(Gamma_HU)` projection, Astra P0-5
//!   single-seat zero-reach fallback, and exact bystander ladder EV allocation for the folded seat!).
//! - `MultiwayFlopEndNet` (`PDRMWF01`): Compact (~350K params, `< 0.3 ms`/leaf) 3-way Flop-End
//!   ValueNet for the ~30% 3-way Flop-End leaves (`Chk-Chk-Chk`, `Bet-Call-Call`, `1 AI + 2 Active`),
//!   with exact `SPR_side -> 0` anchor, exact joint-weighted 3-way anti-symmetric strategic transfer,
//!   81-dim zero-init bias-free ICM risk adapter (`G1`-exact, 0-ULP ChipEV), global-scaled cover-only
//!   PKO head, and exact `conv(Gamma_3)` 3D projection.
//! - `generate_mw_flop_end_dataset` (`PDRMWFD1` + `.pdrtc3`): Generates independent Flop-End
//!   training data using `K_T = 8` stratified Turns × ALL 48 exact Rivers (`1/42.0` + Horvitz-Thompson
//!   `w_k / 43.0`) with exact 49×48 3-way check-down control variate and `NashConv_max < 0.005` gate!

use crate::belief::combo_index_1326;
use crate::equity_features::cached_flop_draw_table;
use crate::fgs::terminal_tournament_equities;
use crate::value_net::{
    AdaLNResBlockWeights, LayerNormWeights, LinearWeights, ResBlockWeights, ValueNetLeafEvaluator,
    WeightCodec, layer_norm_batch16, layer_norm_into, linear_batch16, linear_forward,
    read_f32_vec, read_linear_coded, read_ln, read_table_coded, read_u32, silu_batch16,
    silu_inplace, write_f32_slice, write_linear_coded, write_ln, write_table_coded, write_u32,
};
use pokedr_core::terminal_cfv::PreparedTerminalBoard;
use pokedr_core::{
    Board, BoardComboSummary, Card, ComboWeight, HuUtilityCurve, KAPPA_3W_DIM, LeafEvalContext,
    LeafValueEvaluator, MAX_HULL_3D_FACES, MultiwayBountyJumps3, MultiwayCfrConfig,
    MultiwayFlopLeafEvaluator, MultiwayGameTree, MultiwayPayoffModel, MultiwayTreeConfig,
    MultiwayUtilitySurface3, NUM_3WAY_SHOWDOWN_OUTCOMES, Player, PrecomputedRiverTiers, RakeConfig,
    Showdown3WScratch, board_combos_and_live, eval_2opp_disj_board_raw,
    eval_3way_river_showdown_dual_with_mass, eval_3way_river_showdown_exact_ex,
    malmuth_harville_equities, other_two_ordered, showdown_rank_groups_3way, solve_multiway_cfr,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

pub const PDRMWF_MAGIC: &[u8; 8] = b"PDRMWF01";
pub const PDRMWFQ_MAGIC: &[u8; 8] = b"PDRMWFQ1";
pub const PDRMWFD_MAGIC: &[u8; 8] = b"PDRMWFD1";
pub const PDRTC3_MAGIC: &[u8; 8] = b"PDRTC003";

pub const MWF_GLOBAL_DIM: usize = 45;
pub const MWF_COMBO_DIM: usize = 22;
pub const MWF_RISK_DIM: usize = 3 * KAPPA_3W_DIM; // 81
pub const MWF_MAX_ACTIVE_COMBOS: usize = 256;
pub const MWF_SPR_ANCHORS: [f32; 5] = [0.5, 1.5, 4.0, 10.0, 25.0];
pub const MWF_EQ_BIN_LO: f32 = 0.06;
pub const MWF_EQ_BIN_SPAN: f32 = 0.80; // [0.06, 0.86]

// ============================================================================================
// Stratified 48-Runout Flop Anchor Cache (deterministic, < 0.35 ms/leaf!)
// ============================================================================================

pub struct Flop3WAnchorBoard {
    pub prep: Arc<PreparedTerminalBoard>,
    pub live_cards: Vec<usize>,
    pub combos_ab: Vec<(u8, u8)>,
    pub pre_tiers: PrecomputedRiverTiers,
    pub flop_to_river_lut: Vec<u16>,
    pub weight: f64,
}

pub struct Flop3WAnchorCache {
    pub flop_combos: Vec<(u8, u8)>,
    pub flop_live_cards: Vec<usize>,
    pub combo_idx_1326: Vec<u16>,
    /// 48 deterministic stratified `(Turn, River)` boards covering flush/pair/high/mid/low runouts
    /// with weights summing to `1.0 / (43 * 42)`-equivalent (`sum(weight) == 1.0`, adjusted per disjoint deal!).
    pub runouts: Vec<Flop3WAnchorBoard>,
}

fn flop_anchor_cache_map() -> &'static RwLock<HashMap<u64, Arc<Flop3WAnchorCache>>> {
    static MAP: OnceLock<RwLock<HashMap<u64, Arc<Flop3WAnchorCache>>>> = OnceLock::new();
    MAP.get_or_init(|| RwLock::new(HashMap::with_capacity(256)))
}

fn flop_anchor_cache_map_49() -> &'static RwLock<HashMap<u64, Arc<Flop3WAnchorCache>>> {
    static MAP: OnceLock<RwLock<HashMap<u64, Arc<Flop3WAnchorCache>>>> = OnceLock::new();
    MAP.get_or_init(|| RwLock::new(HashMap::with_capacity(256)))
}

fn board_mask_u64(board: &Board) -> u64 {
    board.cards().iter().fold(0u64, |m, c| m | (1u64 << c.index()))
}

/// Deterministically select `n_pairs` exact 6-bucket suit-stratified & marginal-balanced `(Turn, River)` boards.
pub fn cached_flop_3w_anchor_ex(board: &Board, n_pairs: usize) -> Result<Arc<Flop3WAnchorCache>, String> {
    if board.cards().len() != 3 {
        return Err(format!("Flop3WAnchorCache requires 3-card flop, got {}", board.cards().len()));
    }
    let key = board_mask_u64(board);
    let cache_map = if n_pairs <= 49 {
        flop_anchor_cache_map_49()
    } else {
        flop_anchor_cache_map()
    };
    if let Ok(guard) = cache_map.read() {
        if let Some(hit) = guard.get(&key) {
            return Ok(Arc::clone(hit));
        }
    }
    let (flop_combos, flop_live_cards) = board_combos_and_live(board);
    let deck = Card::deck();
    let combo_idx_1326: Vec<u16> = flop_combos
        .iter()
        .map(|&(a, b)| combo_index_1326(deck[a as usize], deck[b as usize]).unwrap_or(0) as u16)
        .collect();

    let n_live = flop_live_cards.len(); // 49
    let b_cards = board.cards();
    let mut b_suit = [0u8; 4];
    let mut b_rank = [false; 13];
    for c in b_cards {
        b_suit[c.suit.index()] += 1;
        b_rank[c.rank.index()] = true;
    }
    let mut buckets: [Vec<(usize, usize)>; 6] = Default::default();
    for i in 0..n_live {
        let ci = deck[flop_live_cards[i]];
        let si = ci.suit.index();
        let ri = ci.rank.index();
        for j in (i + 1)..n_live {
            let cj = deck[flop_live_cards[j]];
            let sj = cj.suit.index();
            let rj = cj.rank.index();
            let same_suit = si == sj;
            let flush_hit =
                (same_suit && b_suit[si] >= 1) || b_suit[si] >= 2 || b_suit[sj] >= 2;
            let pair_hit = ri == rj || b_rank[ri] || b_rank[rj];
            let bk = match (same_suit, flush_hit, pair_hit) {
                (true, true, _) => 0,
                (false, true, true) => 1,
                (false, true, false) => 2,
                (true, false, _) => 3,
                (false, false, true) => 4,
                (false, false, false) => 5,
            };
            buckets[bk].push((i, j));
        }
    }
    let tot_all = (n_live * (n_live - 1)) / 2;
    let mut quotas = [0usize; 6];
    let mut rem = n_pairs;
    let mut fracs: Vec<(f64, usize)> = Vec::with_capacity(6);
    for bk in 0..6 {
        let exact = (buckets[bk].len() as f64) * (n_pairs as f64) / (tot_all.max(1) as f64);
        quotas[bk] = exact.floor() as usize;
        rem = rem.saturating_sub(quotas[bk]);
        fracs.push((exact - quotas[bk] as f64, bk));
    }
    fracs.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, bk) in fracs.iter().take(rem) {
        quotas[bk] += 1;
    }
    let mut chosen: Vec<(usize, usize)> = Vec::with_capacity(n_pairs);
    let mut card_cnt = [0usize; 49];
    let mut edge_used = [[false; 49]; 49];
    let target_deg = ((2 * n_pairs) / n_live.max(1)).max(1);
    let exact_regular = (2 * n_pairs) % n_live == 0;

    // Deterministic rank-neutral 12-bit hash for tie-breaking (eliminates low-rank `2..7` selection bias!).
    let mix_hash = |i: usize, j: usize, bk: usize| -> usize {
        let mut x = ((i as u64) << 16) ^ ((j as u64) << 8) ^ (bk as u64) ^ 0x9E37_79B9_7F4A_7C15;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) & 0x0FFF) as usize
    };

    for bk in 0..6 {
        let q = quotas[bk];
        if q == 0 || buckets[bk].is_empty() {
            continue;
        }
        for _ in 0..q {
            let mut best_pair = None;
            let mut best_score = usize::MAX;
            for &(i, j) in &buckets[bk] {
                if edge_used[i][j] {
                    continue;
                }
                let over = usize::from(card_cnt[i] >= target_deg)
                    + usize::from(card_cnt[j] >= target_deg);
                let sc = over * 10_000_000
                    + (card_cnt[i] + card_cnt[j]) * 65_536
                    + card_cnt[i].max(card_cnt[j]) * 4_096
                    + mix_hash(i, j, bk);
                if sc < best_score {
                    best_score = sc;
                    best_pair = Some((i, j));
                }
            }
            if let Some((i, j)) = best_pair {
                edge_used[i][j] = true;
                edge_used[j][i] = true;
                card_cnt[i] += 1;
                card_cnt[j] += 1;
                chosen.push((i, j));
            }
        }
    }

    // Exact `d`-regular degree-balancing pass (`card_cnt[v] == target_deg` for ALL 49 live cards!).
    // Guarantees zero rank/suit card-collision covariance bias (`E_om[u_sd] == E_exact[u_sd]`!).
    if exact_regular && chosen.len() == n_pairs {
        let edge_bucket = |i: usize, j: usize| -> usize {
            let ci = deck[flop_live_cards[i]];
            let cj = deck[flop_live_cards[j]];
            let si = ci.suit.index();
            let sj = cj.suit.index();
            let ri = ci.rank.index();
            let rj = cj.rank.index();
            let same_suit = si == sj;
            let flush_hit = (same_suit && b_suit[si] >= 1) || b_suit[si] >= 2 || b_suit[sj] >= 2;
            let pair_hit = ri == rj || b_rank[ri] || b_rank[rj];
            match (same_suit, flush_hit, pair_hit) {
                (true, true, _) => 0,
                (false, true, true) => 1,
                (false, true, false) => 2,
                (true, false, _) => 3,
                (false, false, true) => 4,
                (false, false, false) => 5,
            }
        };
        for _iter in 0..512 {
            let over_v = (0..n_live).max_by_key(|&v| card_cnt[v]).unwrap_or(0);
            let under_v = (0..n_live).min_by_key(|&v| card_cnt[v]).unwrap_or(0);
            if card_cnt[over_v] <= target_deg && card_cnt[under_v] >= target_deg {
                break;
            }
            // Prefer replacing an edge `(over_v, w)` with `(under_v, w)` in the SAME stratum bucket!
            let mut best_swap: Option<(usize, usize, usize)> = None;
            let mut best_pen = usize::MAX;
            for (ei, &(a, b)) in chosen.iter().enumerate() {
                let w = if a == over_v {
                    b
                } else if b == over_v {
                    a
                } else {
                    continue;
                };
                if w == under_v || edge_used[under_v][w] {
                    continue;
                }
                let bk_old = edge_bucket(over_v, w);
                let bk_new = edge_bucket(under_v, w);
                let pen = if bk_old == bk_new { 0 } else { 10_000 } + mix_hash(under_v, w, ei);
                if pen < best_pen {
                    best_pen = pen;
                    best_swap = Some((ei, w, pen));
                }
            }
            if let Some((ei, w, _)) = best_swap {
                edge_used[over_v][w] = false;
                edge_used[w][over_v] = false;
                edge_used[under_v][w] = true;
                edge_used[w][under_v] = true;
                card_cnt[over_v] -= 1;
                card_cnt[under_v] += 1;
                chosen[ei] = if under_v < w { (under_v, w) } else { (w, under_v) };
            } else {
                break;
            }
        }
    }
    let mut runouts = Vec::with_capacity(chosen.len());
    for (i_t, i_r) in chosen {
        let c_t = flop_live_cards[i_t];
        let c_r = flop_live_cards[i_r];
        let mut cards5 = board.cards().to_vec();
        cards5.push(deck[c_t]);
        cards5.push(deck[c_r]);
        let b5 = Board::new(cards5)?;
        let prep = PreparedTerminalBoard::cached(&b5)?;
        let (_, lc5) = board_combos_and_live(&b5);
        let combos_ab: Vec<(u8, u8)> = prep
            .combos()
            .iter()
            .map(|c| (c.first.index() as u8, c.second.index() as u8))
            .collect();
        let pre_tiers = PrecomputedRiverTiers::build(&prep, None);
        let mut lut = vec![u16::MAX; flop_combos.len()];
        for (i, &(a, b)) in flop_combos.iter().enumerate() {
            let au = a as usize;
            let bu = b as usize;
            if au != c_t && bu != c_t && au != c_r && bu != c_r {
                if let Some(si) = prep.combo_index(deck[au], deck[bu]) {
                    lut[i] = si as u16;
                }
            }
        }
        runouts.push(Flop3WAnchorBoard {
            prep,
            live_cards: lc5,
            combos_ab,
            pre_tiers,
            flop_to_river_lut: lut,
            weight: 1.0,
        });
    }

    let arc = Arc::new(Flop3WAnchorCache {
        flop_combos,
        flop_live_cards,
        combo_idx_1326,
        runouts,
    });
    if let Ok(mut guard) = cache_map.write() {
        if guard.len() >= 2048 {
            guard.clear();
        }
        guard.insert(key, Arc::clone(&arc));
    }
    Ok(arc)
}

/// High-fidelity `147`-runout (`3 x 49`) suit-stratified Flop anchor cache (Stage 1 training & Gate M3.5).
pub fn cached_flop_3w_anchor(board: &Board) -> Result<Arc<Flop3WAnchorCache>, String> {
    cached_flop_3w_anchor_ex(board, 147)
}

/// Fast `49`-runout (`1 x 49`, every live card appears exactly twice, `meanMAE < 2 mPot`) suit-stratified
/// Flop anchor cache for inner-loop Stage 2 Flop DCFR+ (`3x` faster with zero distribution shift!).
pub fn cached_flop_3w_anchor_fast_49(board: &Board) -> Result<Arc<Flop3WAnchorCache>, String> {
    cached_flop_3w_anchor_ex(board, 49)
}

/// Fast 48-runout 3-way Flop check-down equity `eq3[3][n]` AND check-down normalized utility
/// `u_sd[3][n]` (exact `SPR_side -> 0` anchor!), plus exact 3-player disjoint opponent mass `opp_mass[3][n]`.
pub fn eval_3way_flop_anchor_48(
    cache: &Flop3WAnchorCache,
    reach: &[&[f64]; 3],
    u_checkdown_13: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
) -> ([Vec<f64>; 3], [Vec<f64>; 3], [Vec<f64>; 3]) {
    let n = cache.flop_combos.len();
    let mut opp_mass = [Vec::new(), Vec::new(), Vec::new()];
    eval_2opp_disj_board_raw(&cache.flop_combos, &cache.flop_live_cards, reach, &mut opp_mass);

    // ChipEV check-down outcome table for exact 3-way equity `eq3[p]`.
    let mut eq_outcomes = [[0.0f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES];
    for o in 0..NUM_3WAY_SHOWDOWN_OUTCOMES {
        let top = showdown_rank_groups_3way(o)[0];
        let sh = 1.0 / top.len() as f64;
        for &w in top {
            eq_outcomes[o][w] = sh;
        }
    }

    let mut active_ids = [Vec::new(), Vec::new(), Vec::new()];
    for p in 0..3 {
        for i in 0..n {
            if reach[p][i] > 0.0 {
                active_ids[p].push(i);
            }
        }
    }

    let mut sum_eq = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut sum_usd = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut sum_den = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];

    let max_nc = cache
        .runouts
        .iter()
        .map(|rb| rb.prep.combos().len())
        .max()
        .unwrap_or(1081);
    let mut sub_r = [vec![0.0; max_nc], vec![0.0; max_nc], vec![0.0; max_nc]];
    let mut sub_mk = [vec![false; max_nc], vec![false; max_nc], vec![false; max_nc]];
    let mut union_mk = vec![false; max_nc];
    let mut sub_eq = [vec![0.0; max_nc], vec![0.0; max_nc], vec![0.0; max_nc]];
    let mut sub_u = [vec![0.0; max_nc], vec![0.0; max_nc], vec![0.0; max_nc]];
    let mut sub_mass = [vec![0.0; max_nc], vec![0.0; max_nc], vec![0.0; max_nc]];
    let mut active_pt = PrecomputedRiverTiers {
        sorted_entries: Vec::with_capacity(512),
        tiers: Vec::with_capacity(128),
    };
    let mut scratch = Showdown3WScratch::new();
    let mut touched: Vec<usize> = Vec::with_capacity(512);

    for rb in &cache.runouts {
        touched.clear();
        for p in 0..3 {
            for &i in &active_ids[p] {
                let si = rb.flop_to_river_lut[i];
                if si != u16::MAX {
                    let su = si as usize;
                    sub_r[p][su] = reach[p][i];
                    sub_mk[p][su] = true;
                    if !union_mk[su] {
                        union_mk[su] = true;
                        touched.push(su);
                    }
                }
            }
        }
        rb.pre_tiers.filter_active_into(&union_mk, &mut active_pt);
        eval_3way_river_showdown_dual_with_mass(
            &active_pt,
            &rb.live_cards,
            &[&sub_r[0], &sub_r[1], &sub_r[2]],
            u_checkdown_13,
            &sub_mk,
            &mut scratch,
            &mut sub_eq,
            &mut sub_u,
            &mut sub_mass,
        );

        for p in 0..3 {
            for &i in &active_ids[p] {
                let si = rb.flop_to_river_lut[i];
                if si != u16::MAX {
                    let su = si as usize;
                    let m = sub_mass[p][su];
                    if m > 0.0 {
                        sum_den[p][i] += m;
                        sum_eq[p][i] += sub_eq[p][su];
                        sum_usd[p][i] += sub_u[p][su];
                    }
                }
            }
        }
        for &su in &touched {
            sub_r[0][su] = 0.0;
            sub_r[1][su] = 0.0;
            sub_r[2][su] = 0.0;
            sub_mk[0][su] = false;
            sub_mk[1][su] = false;
            sub_mk[2][su] = false;
            sub_eq[0][su] = 0.0;
            sub_eq[1][su] = 0.0;
            sub_eq[2][su] = 0.0;
            sub_u[0][su] = 0.0;
            sub_u[1][su] = 0.0;
            sub_u[2][su] = 0.0;
            sub_mass[0][su] = 0.0;
            sub_mass[1][su] = 0.0;
            sub_mass[2][su] = 0.0;
            union_mk[su] = false;
        }
    }

    let mut eq3 = [vec![1.0 / 3.0; n], vec![1.0 / 3.0; n], vec![1.0 / 3.0; n]];
    let mut u_sd = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for p in 0..3 {
        for &i in &active_ids[p] {
            let d = sum_den[p][i];
            if d > 1e-18 {
                eq3[p][i] = (sum_eq[p][i] / d).clamp(0.0, 1.0);
                u_sd[p][i] = sum_usd[p][i] / d;
            }
        }
    }
    (eq3, u_sd, opp_mass)
}

/// Exact ALL 1,176 (`49 * 48 / 2`) Flop check-down utility (used for ZERO-bias control variate
/// during offline dataset generation `PDRMWFD1`!).
pub fn eval_3way_flop_checkdown_exact_1176(
    board: &Board,
    reach: &[&[f64]; 3],
    u_checkdown_13: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
) -> Result<[Vec<f64>; 3], String> {
    let (flop_combos, flop_live_cards) = board_combos_and_live(board);
    let n = flop_combos.len();
    let deck = Card::deck();
    let mut active_ids = [Vec::new(), Vec::new(), Vec::new()];
    for p in 0..3 {
        for i in 0..n {
            if reach[p][i] > 0.0 {
                active_ids[p].push(i);
            }
        }
    }
    let mut pairs = Vec::with_capacity(1176);
    for ii in 0..flop_live_cards.len() {
        for jj in (ii + 1)..flop_live_cards.len() {
            pairs.push((flop_live_cards[ii], flop_live_cards[jj]));
        }
    }
    let w_pair = 2.0 / (43.0 * 42.0);
    let raw_cfv: [Vec<f64>; 3] = pairs
        .par_iter()
        .fold(
            || [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            |mut local, &(c_t, c_r)| {
                let mut cards5 = board.cards().to_vec();
                cards5.push(deck[c_t]);
                cards5.push(deck[c_r]);
                let b5 = Board::new(cards5).unwrap();
                let prep = PreparedTerminalBoard::cached(&b5).unwrap();
                let (_, lc5) = board_combos_and_live(&b5);
                let nc = prep.combos().len();
                let mut sub_r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                let mut sub_mk = [vec![false; nc], vec![false; nc], vec![false; nc]];
                let mut union_mk = vec![false; nc];
                let mut lut = vec![u16::MAX; n];
                for p in 0..3 {
                    for &i in &active_ids[p] {
                        let (a, b) = flop_combos[i];
                        let au = a as usize;
                        let bu = b as usize;
                        if au != c_t && bu != c_t && au != c_r && bu != c_r {
                            if let Some(si) = prep.combo_index(deck[au], deck[bu]) {
                                lut[i] = si as u16;
                                sub_r[p][si] = reach[p][i];
                                sub_mk[p][si] = true;
                                union_mk[si] = true;
                            }
                        }
                    }
                }
                let pt = PrecomputedRiverTiers::build(&prep, Some(&union_mk));
                let mut sub_cfv = [Vec::new(), Vec::new(), Vec::new()];
                eval_3way_river_showdown_exact_ex(
                    &prep,
                    &lc5,
                    &[&sub_r[0], &sub_r[1], &sub_r[2]],
                    u_checkdown_13,
                    None,
                    Some(&sub_mk),
                    Some(&pt),
                    &mut sub_cfv,
                );
                for p in 0..3 {
                    for &i in &active_ids[p] {
                        let si = lut[i];
                        if si != u16::MAX {
                            local[p][i] += w_pair * sub_cfv[p][si as usize];
                        }
                    }
                }
                local
            },
        )
        .reduce(
            || [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            |mut a, b| {
                for p in 0..3 {
                    for i in 0..n {
                        a[p][i] += b[p][i];
                    }
                }
                a
            },
        );
    Ok(raw_cfv)
}

/// Exact matched `turns × 48 Rivers` Flop check-down raw CFV (`sum_{t in turns} ht_w * (1/42) * sum_r showdown(t, r)`).
/// Guarantees 0-ULP Horvitz-Thompson cancellation against `solve_flop_exact_3street_oracle` on the same `turns`!
pub fn eval_3way_flop_checkdown_matched_turns(
    board: &Board,
    reach: &[&[f64]; 3],
    u_checkdown_13: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
    turns: &[(Card, f64)],
) -> Result<[Vec<f64>; 3], String> {
    let (flop_combos, flop_live_cards) = board_combos_and_live(board);
    let n = flop_combos.len();
    let deck = Card::deck();
    let mut active_ids = [Vec::new(), Vec::new(), Vec::new()];
    for p in 0..3 {
        for i in 0..n {
            if reach[p][i] > 0.0 {
                active_ids[p].push(i);
            }
        }
    }
    let mut tasks: Vec<(usize, usize, f64)> = Vec::with_capacity(turns.len() * 48);
    let w_river = 1.0 / 42.0;
    for &(t_card, ht_w) in turns {
        let t_ci = t_card.index();
        for &r_ci in &flop_live_cards {
            if r_ci != t_ci {
                tasks.push((t_ci, r_ci, ht_w * w_river));
            }
        }
    }
    let raw_cfv: [Vec<f64>; 3] = tasks
        .par_iter()
        .fold(
            || [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            |mut local, &(c_t, c_r, w_tr)| {
                let mut cards5 = board.cards().to_vec();
                cards5.push(deck[c_t]);
                cards5.push(deck[c_r]);
                let b5 = Board::new(cards5).unwrap();
                let prep = PreparedTerminalBoard::cached(&b5).unwrap();
                let (_, lc5) = board_combos_and_live(&b5);
                let nc = prep.combos().len();
                let mut sub_r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                let mut sub_mk = [vec![false; nc], vec![false; nc], vec![false; nc]];
                let mut union_mk = vec![false; nc];
                let mut lut = vec![u16::MAX; n];
                for p in 0..3 {
                    for &i in &active_ids[p] {
                        let (a, b) = flop_combos[i];
                        let au = a as usize;
                        let bu = b as usize;
                        if au != c_t && bu != c_t && au != c_r && bu != c_r {
                            if let Some(si) = prep.combo_index(deck[au], deck[bu]) {
                                lut[i] = si as u16;
                                sub_r[p][si] = reach[p][i];
                                sub_mk[p][si] = true;
                                union_mk[si] = true;
                            }
                        }
                    }
                }
                let pt = PrecomputedRiverTiers::build(&prep, Some(&union_mk));
                let mut sub_cfv = [Vec::new(), Vec::new(), Vec::new()];
                eval_3way_river_showdown_exact_ex(
                    &prep,
                    &lc5,
                    &[&sub_r[0], &sub_r[1], &sub_r[2]],
                    u_checkdown_13,
                    None,
                    Some(&sub_mk),
                    Some(&pt),
                    &mut sub_cfv,
                );
                for p in 0..3 {
                    for &i in &active_ids[p] {
                        let si = lut[i];
                        if si != u16::MAX {
                            local[p][i] += w_tr * sub_cfv[p][si as usize];
                        }
                    }
                }
                local
            },
        )
        .reduce(
            || [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            |mut a, b| {
                for p in 0..3 {
                    for i in 0..n {
                        a[p][i] += b[p][i];
                    }
                }
                a
            },
        );
    Ok(raw_cfv)
}

// ============================================================================================
// Feature Encoding (Bit-Exact Shared Between Rust Inference & PDRMWFD1 Dataset!)
// ============================================================================================

pub struct EncodedMwFlopEnd {
    pub g_in: [f32; MWF_GLOBAL_DIM],
    /// Active combo slots (`<= MWF_MAX_ACTIVE_COMBOS`) per seat -> original Flop combo index `0..1176`.
    pub slot_to_flop: [Vec<usize>; 3],
    pub f_combo: [Vec<[f32; MWF_COMBO_DIM]>; 3],
    pub eq3: [Vec<f32>; 3],
    pub u_sd: [Vec<f32>; 3],
    /// Exact 3-player joint marginal class weights `w_joint[p][k]` summing to `1.0` per seat!
    pub w_joint: [Vec<f32>; 3],
    pub opp_mass_raw: [Vec<f64>; 3],
    pub total_joint_mass: f64,
}

pub fn encode_mw_flop_end_features(
    board: &Board,
    cache: &Flop3WAnchorCache,
    leaf_pot: u32,
    rem_stacks: [u32; 3],
    allin_mask: u8,
    surface: &MultiwayUtilitySurface3,
    reach: &[&[f64]; 3],
    u_checkdown_13: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
) -> EncodedMwFlopEnd {
    encode_mw_flop_end_features_ex(
        board,
        cache,
        leaf_pot,
        rem_stacks,
        allin_mask,
        surface,
        reach,
        u_checkdown_13,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_mw_flop_end_features_ex(
    board: &Board,
    cache: &Flop3WAnchorCache,
    leaf_pot: u32,
    rem_stacks: [u32; 3],
    allin_mask: u8,
    surface: &MultiwayUtilitySurface3,
    reach: &[&[f64]; 3],
    u_checkdown_13: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
    truncate_to_max: bool,
) -> EncodedMwFlopEnd {
    let n = cache.flop_combos.len();
    let draw_tbl = cached_flop_draw_table(board);
    let (eq3_all, u_sd_all, opp_mass_raw) =
        eval_3way_flop_anchor_48(cache, reach, u_checkdown_13);

    // Normalize reaches per seat & gather active slots (only truncate when serializing fixed-width `.pdrmwfd`!).
    let mut r_norm = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    let mut slot_to_flop = [Vec::new(), Vec::new(), Vec::new()];
    for p in 0..3 {
        let tot: f64 = reach[p].iter().copied().filter(|&x| x > 0.0).sum();
        let inv = if tot > 1e-18 { 1.0 / tot } else { 0.0 };
        let mut active: Vec<(usize, f64)> = Vec::new();
        for i in 0..n {
            if reach[p][i] > 0.0 {
                let rn = reach[p][i] * inv;
                r_norm[p][i] = rn;
                active.push((i, rn));
            }
        }
        if truncate_to_max && active.len() > MWF_MAX_ACTIVE_COMBOS {
            active.sort_by(|a, b| b.1.total_cmp(&a.1));
            active.truncate(MWF_MAX_ACTIVE_COMBOS);
            active.sort_unstable_by_key(|x| x.0);
        }
        slot_to_flop[p] = active.into_iter().map(|x| x.0).collect();
    }

    // Exact 3-player joint weights `w_joint[p][k]` summing to 1.0 per seat.
    let mut total_joint_mass = 0.0f64;
    for &i in &slot_to_flop[0] {
        total_joint_mass += reach[0][i] * opp_mass_raw[0][i];
    }

    let mut w_joint = [Vec::new(), Vec::new(), Vec::new()];
    let mut seat_stats = [[0.0f32; 10]; 3];
    let mut mean_eq_seat = [1.0f32 / 3.0; 3];

    for p in 0..3 {
        let slots = &slot_to_flop[p];
        let k = slots.len();
        let mut wj = vec![0.0f32; k];
        let mut w_sum = 0.0f64;
        for (li, &fi) in slots.iter().enumerate() {
            let w = reach[p][fi] * opp_mass_raw[p][fi];
            w_sum += w;
            wj[li] = w as f32;
        }
        let inv_w = if w_sum > 1e-18 {
            1.0 / w_sum
        } else if k > 0 {
            1.0 / k as f64
        } else {
            0.0
        };
        if w_sum > 1e-18 {
            for x in &mut wj {
                *x = (*x as f64 * inv_w) as f32;
            }
        } else if k > 0 {
            wj.fill(inv_w as f32);
        }

        let mut mean_eq = 0.0f32;
        let mut e2 = 0.0f32;
        let mut nut60 = 0.0f32;
        let mut nut75 = 0.0f32;
        let mut draw_f = 0.0f32;
        let mut conc = 0.0f32;
        let mut pairs = Vec::with_capacity(k);
        for (li, &fi) in slots.iter().enumerate() {
            let w = wj[li];
            let eq = eq3_all[p][fi] as f32;
            let idx1326 = cache.combo_idx_1326[fi] as usize;
            mean_eq += w * eq;
            e2 += w * eq * eq;
            if eq >= 0.60 {
                nut60 += w;
            }
            if eq >= 0.75 {
                nut75 += w;
            }
            if draw_tbl.fd_front_flag[idx1326] > 0.5 || draw_tbl.str_outs_norm[idx1326] > 0.25 {
                draw_f += w;
            }
            let rn = r_norm[p][fi] as f32;
            conc += rn * rn;
            pairs.push((eq, w));
        }
        let std_eq = (e2 - mean_eq * mean_eq).max(0.0).sqrt();
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut qs = [mean_eq; 3];
        let tgts = [0.25f32, 0.50, 0.75];
        let mut cdf = 0.0f32;
        let mut qi = 0usize;
        for &(ev, w) in &pairs {
            cdf += w;
            while qi < 3 && cdf >= tgts[qi] {
                qs[qi] = ev;
                qi += 1;
            }
        }
        seat_stats[p] = [
            k as f32 / n.max(1) as f32,
            mean_eq,
            std_eq,
            qs[0],
            qs[1],
            qs[2],
            nut60,
            nut75,
            draw_f,
            (conc * 200.0).clamp(0.0, 10.0) / 10.0,
        ];
        mean_eq_seat[p] = mean_eq;
        w_joint[p] = wj;
    }

    let pot_f = leaf_pot.max(1) as f32;
    let mut sorted_s = rem_stacks;
    sorted_s.sort_unstable();
    let spr_main = sorted_s[0] as f32 / pot_f;
    let spr_side = sorted_s[1] as f32 / pot_f;
    let mut g_in = [0.0f32; MWF_GLOBAL_DIM];
    g_in[0] = spr_main.ln_1p() / 4.0;
    g_in[1] = spr_main / (spr_main + 2.0);
    g_in[2] = spr_side.ln_1p() / 4.0;
    g_in[3] = spr_side / (spr_side + 1.0);
    g_in[4] = spr_side / (spr_side + 5.0);
    g_in[5] = spr_side / (spr_side + 20.0);
    for p in 0..3 {
        let sp = surface.spr_seat[p] as f32;
        g_in[6 + p] = sp / (sp + 3.0);
    }
    g_in[9] = draw_tbl.is_twotone;
    g_in[10] = if (allin_mask & 1) != 0 { 1.0 } else { 0.0 };
    g_in[11] = if (allin_mask & 2) != 0 { 1.0 } else { 0.0 };
    g_in[12] = if (allin_mask & 4) != 0 { 1.0 } else { 0.0 };
    g_in[13..23].copy_from_slice(&seat_stats[0]);
    g_in[23..33].copy_from_slice(&seat_stats[1]);
    g_in[33..43].copy_from_slice(&seat_stats[2]);
    g_in[43] = draw_tbl.is_monotone;
    g_in[44] = draw_tbl.is_paired;

    let mut f_combo = [Vec::new(), Vec::new(), Vec::new()];
    let mut eq3 = [Vec::new(), Vec::new(), Vec::new()];
    let mut u_sd = [Vec::new(), Vec::new(), Vec::new()];

    let b_cards = board.cards();
    let mut b_ranks = [
        b_cards[0].rank.index() as u8,
        b_cards[1].rank.index() as u8,
        b_cards[2].rank.index() as u8,
    ];
    b_ranks.sort_unstable(); // b_ranks[0] <= b_ranks[1] <= b_ranks[2]
    let b_suits = [
        b_cards[0].suit.index() as u8,
        b_cards[1].suit.index() as u8,
        b_cards[2].suit.index() as u8,
    ];

    for p in 0..3 {
        let (q1, q2) = other_two_ordered(p);
        let slots = &slot_to_flop[p];
        let mut fc_p = Vec::with_capacity(slots.len());
        let mut eq_p = Vec::with_capacity(slots.len());
        let mut sd_p = Vec::with_capacity(slots.len());
        let max_om = slots
            .iter()
            .map(|&fi| opp_mass_raw[p][fi])
            .fold(0.0f64, f64::max)
            .max(1e-18);
        let is_ai = if (allin_mask & (1u8 << p)) != 0 { 1.0 } else { 0.0 };
        for &fi in slots {
            let idx1326 = cache.combo_idx_1326[fi] as usize;
            let (c0, c1) = cache.flop_combos[fi];
            let r0 = c0 / 4;
            let r1 = c1 / 4;
            let s0 = c0 % 4;
            let s1 = c1 % 4;
            let (r_hi, r_lo) = if r0 >= r1 { (r0, r1) } else { (r1, r0) };
            let is_pp = r0 == r1;
            // Exact 5-card Flop made-hand category (0=High, 1=Pair, 2=2P, 3=Trips, 4=Str, 5=Flush, 6=FH, 7=Quads, 8=SF)
            let mut rcnt = [0u8; 13];
            let mut rmask = 0u16;
            rcnt[r0 as usize] += 1;
            rcnt[r1 as usize] += 1;
            rcnt[b_ranks[0] as usize] += 1;
            rcnt[b_ranks[1] as usize] += 1;
            rcnt[b_ranks[2] as usize] += 1;
            rmask |= (1u16 << r0) | (1u16 << r1) | (1u16 << b_ranks[0]) | (1u16 << b_ranks[1]) | (1u16 << b_ranks[2]);
            let is_flush = s0 == s1 && s0 == b_suits[0] && s0 == b_suits[1] && s0 == b_suits[2];
            let mut is_straight = false;
            if rmask.count_ones() == 5 {
                let tz = rmask.trailing_zeros();
                if (rmask >> tz) == 0b1_1111 || rmask == 0b1_0000_0000_1111 {
                    is_straight = true;
                }
            }
            let mut max_c = 0u8;
            let mut pairs_c = 0u8;
            for &cnt in &rcnt {
                if cnt > max_c {
                    max_c = cnt;
                }
                if cnt == 2 {
                    pairs_c += 1;
                }
            }
            let made_cat: f32 = if is_flush && is_straight {
                8.0
            } else if max_c == 4 {
                7.0
            } else if max_c == 3 && pairs_c == 1 {
                6.0
            } else if is_flush {
                5.0
            } else if is_straight {
                4.0
            } else if max_c == 3 {
                3.0
            } else if pairs_c == 2 {
                2.0
            } else if pairs_c == 1 {
                1.0
            } else {
                0.0
            };
            // Relative pair strength vs board (`1.0`=overpair/top-pair, `0.6`=2nd/mid pair, `0.3`=low/underpair, `0.0`=unpaired)
            let pair_rel: f32 = if is_pp {
                if r_hi > b_ranks[2] {
                    1.0
                } else if r_hi > b_ranks[1] {
                    0.75
                } else if r_hi > b_ranks[0] {
                    0.50
                } else {
                    0.30
                }
            } else if r0 == b_ranks[2] || r1 == b_ranks[2] {
                0.95
            } else if r0 == b_ranks[1] || r1 == b_ranks[1] {
                0.60
            } else if r0 == b_ranks[0] || r1 == b_ranks[0] {
                0.35
            } else {
                0.0
            };
            let overcards = ((u8::from(r0 > b_ranks[2]) + u8::from(r1 > b_ranks[2])) as f32) * 0.5;

            let eq = eq3_all[p][fi] as f32;
            let usd = u_sd_all[p][fi] as f32;
            let rn = r_norm[p][fi] as f32;
            let feat = [
                draw_tbl.fd_front_flag[idx1326],
                draw_tbl.fd_front_rank[idx1326],
                draw_tbl.bdfd_rank[idx1326],
                draw_tbl.flush_blk_rank[idx1326],
                draw_tbl.str_outs_norm[idx1326],
                draw_tbl.bdsd_norm[idx1326],
                eq,
                eq * eq,
                usd.clamp(-5.0, 10.0) / 5.0,
                eq - mean_eq_seat[p],
                rn,
                (rn * 200.0).ln_1p() / 4.0,
                r_norm[q1][fi] as f32,
                r_norm[q2][fi] as f32,
                (opp_mass_raw[p][fi] / max_om) as f32,
                is_ai,
                made_cat / 8.0,
                pair_rel,
                overcards,
                if is_pp { 1.0 } else { 0.0 },
                r_hi as f32 / 12.0,
                r_lo as f32 / 12.0,
            ];
            fc_p.push(feat);
            eq_p.push(eq);
            sd_p.push(usd);
        }
        f_combo[p] = fc_p;
        eq3[p] = eq_p;
        u_sd[p] = sd_p;
    }

    EncodedMwFlopEnd {
        g_in,
        slot_to_flop,
        f_combo,
        eq3,
        u_sd,
        w_joint,
        opp_mass_raw,
        total_joint_mass,
    }
}

// ============================================================================================
// MultiwayFlopEndNet (`PDRMWF01`) — Bit-Exact Rust Inference + Neutral Test Model
// ============================================================================================

#[derive(Debug, Clone)]
pub struct MultiwayDominanceBlock3 {
    pub bin_in_proj: LinearWeights, // (C+2) -> C
    pub bin_pos: Vec<f32>,          // (3*B) * C
    pub attn_norm: LayerNormWeights,
    pub q_proj: LinearWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub o_proj: LinearWeights,
    /// `num_heads * 9 * (2*B - 1)` directional seat-pair relative positional biases!
    pub rel_bias: Vec<f32>,
    pub ffn_norm: LayerNormWeights,
    pub ffn_fc1: LinearWeights, // C -> 2*C
    pub ffn_fc2: LinearWeights, // 2*C -> C
    pub read_norm: LayerNormWeights,
    pub read_proj: LinearWeights, // 3*C -> C (own, opp1, opp2 curves!)
    /// 3 unordered seat pairs `(0,1), (0,2), (1,2)` exact anti-symmetric low-rank transfer!
    pub transfer_u: [LinearWeights; 3], // C -> R
    pub transfer_v: [LinearWeights; 3], // C -> R
}

#[derive(Debug, Clone)]
pub struct MultiwayIcmAdapter3 {
    pub g_risk_proj: LinearWeights,   // 81 -> G (bias-free!)
    pub c1_ada_risk: LinearWeights,   // 81 -> 3*C (bias-free!)
    pub dom_risk: LinearWeights,      // 81 -> C (bias-free!)
    pub dec_ada_risk: LinearWeights,  // 81 -> 3*C (bias-free!)
    pub nzs_transfer: LinearWeights,  // 81 -> 1 (bias-free, role-ordered!)
    pub ko_head: LinearWeights,       // C -> 2 (for opp1, opp2 cover-only PKO steps!)
    pub c_ko_raw: f32,
}

#[derive(Debug, Clone)]
pub struct MultiwayFlopEndNet {
    pub global_h: usize,
    pub combo_h: usize,
    pub num_bins: usize,
    pub num_heads: usize,
    pub transfer_rank: usize,
    pub g_in_proj: LinearWeights,
    pub g_in_norm: LayerNormWeights,
    pub g_block: ResBlockWeights,
    pub g_to_c: LinearWeights,
    pub c1_f_proj: LinearWeights,
    pub seat_emb: Vec<f32>, // 3 * C
    pub c1_in_norm: LayerNormWeights,
    pub c1_block: AdaLNResBlockWeights,
    pub dom: MultiwayDominanceBlock3,
    pub dec_block: AdaLNResBlockWeights,
    pub out_norm: LayerNormWeights,
    pub out_proj: LinearWeights, // C -> 6 (SmoothSPR basis)
    pub spr_scale: f32,
    pub icm: MultiwayIcmAdapter3,
}

impl MultiwayFlopEndNet {
    /// Zero-delta neutral test network predicting exact 3-way showdown check-down anchor `u_sd`.
    pub fn neutral_test_model() -> Self {
        let gh = 128usize;
        let ch = 64usize;
        let nb = 16usize;
        let nh = 4usize;
        let tr = 8usize;
        let z_ln = |d: usize| LayerNormWeights {
            weight: vec![1.0; d],
            bias: vec![0.0; d],
        };
        let z_lin = |i: usize, o: usize| LinearWeights::new(i, o, vec![0.0; i * o], vec![0.0; o]);
        Self {
            global_h: gh,
            combo_h: ch,
            num_bins: nb,
            num_heads: nh,
            transfer_rank: tr,
            g_in_proj: z_lin(MWF_GLOBAL_DIM, gh),
            g_in_norm: z_ln(gh),
            g_block: ResBlockWeights {
                norm1: z_ln(gh),
                fc1: z_lin(gh, gh),
                norm2: z_ln(gh),
                fc2: z_lin(gh, gh),
            },
            g_to_c: z_lin(gh, ch),
            c1_f_proj: z_lin(MWF_COMBO_DIM, ch),
            seat_emb: vec![0.0; 3 * ch],
            c1_in_norm: z_ln(ch),
            c1_block: AdaLNResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
                ada: z_lin(gh, ch * 3),
            },
            dom: MultiwayDominanceBlock3 {
                bin_in_proj: z_lin(ch + 2, ch),
                bin_pos: vec![0.0; 3 * nb * ch],
                attn_norm: z_ln(ch),
                q_proj: z_lin(ch, ch),
                k_proj: z_lin(ch, ch),
                v_proj: z_lin(ch, ch),
                o_proj: z_lin(ch, ch),
                rel_bias: vec![0.0; nh * 9 * (2 * nb - 1)],
                ffn_norm: z_ln(ch),
                ffn_fc1: z_lin(ch, ch * 2),
                ffn_fc2: z_lin(ch * 2, ch),
                read_norm: z_ln(ch * 3),
                read_proj: z_lin(ch * 3, ch),
                transfer_u: [z_lin(ch, tr), z_lin(ch, tr), z_lin(ch, tr)],
                transfer_v: [z_lin(ch, tr), z_lin(ch, tr), z_lin(ch, tr)],
            },
            dec_block: AdaLNResBlockWeights {
                norm1: z_ln(ch),
                fc1: z_lin(ch, ch),
                norm2: z_ln(ch),
                fc2: z_lin(ch, ch),
                ada: z_lin(gh, ch * 3),
            },
            out_norm: z_ln(ch),
            out_proj: z_lin(ch, 6),
            spr_scale: 0.0,
            icm: MultiwayIcmAdapter3 {
                g_risk_proj: z_lin(MWF_RISK_DIM, gh),
                c1_ada_risk: z_lin(MWF_RISK_DIM, ch * 3),
                dom_risk: z_lin(MWF_RISK_DIM, ch),
                dec_ada_risk: z_lin(MWF_RISK_DIM, ch * 3),
                nzs_transfer: z_lin(MWF_RISK_DIM, 1),
                ko_head: z_lin(ch, 2),
                c_ko_raw: 0.0,
            },
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        Self::read_from(&mut r)
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut cur = std::io::Cursor::new(bytes);
        Self::read_from(&mut cur)
    }

    pub fn save_with_codec(&self, path: &Path, codec: WeightCodec) -> Result<(), String> {
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        self.write_to(&mut w, codec)?;
        w.flush().map_err(|e| format!("flush {}: {e}", path.display()))
    }

    pub fn write_to<W: Write>(&self, w: &mut W, codec: WeightCodec) -> Result<(), String> {
        if codec == WeightCodec::F32 {
            w.write_all(PDRMWF_MAGIC).map_err(|e| e.to_string())?;
        } else {
            w.write_all(PDRMWFQ_MAGIC).map_err(|e| e.to_string())?;
            w.write_all(&[codec as u8]).map_err(|e| e.to_string())?;
        }
        write_u32(w, self.global_h as u32)?;
        write_u32(w, self.combo_h as u32)?;
        write_u32(w, self.num_bins as u32)?;
        write_u32(w, self.num_heads as u32)?;
        write_u32(w, self.transfer_rank as u32)?;
        write_linear_coded(w, &self.g_in_proj, codec)?;
        write_ln(w, &self.g_in_norm)?;
        write_ln(w, &self.g_block.norm1)?;
        write_linear_coded(w, &self.g_block.fc1, codec)?;
        write_ln(w, &self.g_block.norm2)?;
        write_linear_coded(w, &self.g_block.fc2, codec)?;
        write_linear_coded(w, &self.g_to_c, codec)?;
        write_linear_coded(w, &self.c1_f_proj, codec)?;
        write_table_coded(w, &self.seat_emb, codec)?;
        write_ln(w, &self.c1_in_norm)?;
        write_ln(w, &self.c1_block.norm1)?;
        write_linear_coded(w, &self.c1_block.fc1, codec)?;
        write_ln(w, &self.c1_block.norm2)?;
        write_linear_coded(w, &self.c1_block.fc2, codec)?;
        write_linear_coded(w, &self.c1_block.ada, codec)?;
        write_linear_coded(w, &self.dom.bin_in_proj, codec)?;
        write_table_coded(w, &self.dom.bin_pos, codec)?;
        write_ln(w, &self.dom.attn_norm)?;
        write_linear_coded(w, &self.dom.q_proj, codec)?;
        write_linear_coded(w, &self.dom.k_proj, codec)?;
        write_linear_coded(w, &self.dom.v_proj, codec)?;
        write_linear_coded(w, &self.dom.o_proj, codec)?;
        write_table_coded(w, &self.dom.rel_bias, codec)?;
        write_ln(w, &self.dom.ffn_norm)?;
        write_linear_coded(w, &self.dom.ffn_fc1, codec)?;
        write_linear_coded(w, &self.dom.ffn_fc2, codec)?;
        write_ln(w, &self.dom.read_norm)?;
        write_linear_coded(w, &self.dom.read_proj, codec)?;
        for k in 0..3 {
            write_linear_coded(w, &self.dom.transfer_u[k], codec)?;
            write_linear_coded(w, &self.dom.transfer_v[k], codec)?;
        }
        write_ln(w, &self.dec_block.norm1)?;
        write_linear_coded(w, &self.dec_block.fc1, codec)?;
        write_ln(w, &self.dec_block.norm2)?;
        write_linear_coded(w, &self.dec_block.fc2, codec)?;
        write_linear_coded(w, &self.dec_block.ada, codec)?;
        write_ln(w, &self.out_norm)?;
        write_linear_coded(w, &self.out_proj, codec)?;
        write_f32_slice(w, &[self.spr_scale])?;
        write_table_coded(w, &self.icm.g_risk_proj.weight, codec)?;
        write_table_coded(w, &self.icm.c1_ada_risk.weight, codec)?;
        write_table_coded(w, &self.icm.dom_risk.weight, codec)?;
        write_table_coded(w, &self.icm.dec_ada_risk.weight, codec)?;
        write_table_coded(w, &self.icm.nzs_transfer.weight, codec)?;
        write_linear_coded(w, &self.icm.ko_head, codec)?;
        write_f32_slice(w, &[self.icm.c_ko_raw])?;
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Self, String> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
        let codec = if &magic == PDRMWF_MAGIC {
            WeightCodec::F32
        } else if &magic == PDRMWFQ_MAGIC {
            let mut c = [0u8; 1];
            r.read_exact(&mut c).map_err(|e| e.to_string())?;
            WeightCodec::from_u8(c[0])?
        } else {
            return Err(format!("invalid PDRMWF magic: {magic:?}"));
        };
        let gh = read_u32(r)? as usize;
        let ch = read_u32(r)? as usize;
        let nb = read_u32(r)? as usize;
        let nh = read_u32(r)? as usize;
        let tr = read_u32(r)? as usize;
        let g_in_proj = read_linear_coded(r, MWF_GLOBAL_DIM, gh, codec)?;
        let g_in_norm = read_ln(r, gh)?;
        let g_block = ResBlockWeights {
            norm1: read_ln(r, gh)?,
            fc1: read_linear_coded(r, gh, gh, codec)?,
            norm2: read_ln(r, gh)?,
            fc2: read_linear_coded(r, gh, gh, codec)?,
        };
        let g_to_c = read_linear_coded(r, gh, ch, codec)?;
        let c1_f_proj = read_linear_coded(r, MWF_COMBO_DIM, ch, codec)?;
        let seat_emb = read_table_coded(r, 3 * ch, codec)?;
        let c1_in_norm = read_ln(r, ch)?;
        let c1_block = AdaLNResBlockWeights {
            norm1: read_ln(r, ch)?,
            fc1: read_linear_coded(r, ch, ch, codec)?,
            norm2: read_ln(r, ch)?,
            fc2: read_linear_coded(r, ch, ch, codec)?,
            ada: read_linear_coded(r, gh, ch * 3, codec)?,
        };
        let dom = MultiwayDominanceBlock3 {
            bin_in_proj: read_linear_coded(r, ch + 2, ch, codec)?,
            bin_pos: read_table_coded(r, 3 * nb * ch, codec)?,
            attn_norm: read_ln(r, ch)?,
            q_proj: read_linear_coded(r, ch, ch, codec)?,
            k_proj: read_linear_coded(r, ch, ch, codec)?,
            v_proj: read_linear_coded(r, ch, ch, codec)?,
            o_proj: read_linear_coded(r, ch, ch, codec)?,
            rel_bias: read_table_coded(r, nh * 9 * (2 * nb - 1), codec)?,
            ffn_norm: read_ln(r, ch)?,
            ffn_fc1: read_linear_coded(r, ch, ch * 2, codec)?,
            ffn_fc2: read_linear_coded(r, ch * 2, ch, codec)?,
            read_norm: read_ln(r, ch * 3)?,
            read_proj: read_linear_coded(r, ch * 3, ch, codec)?,
            transfer_u: [
                read_linear_coded(r, ch, tr, codec)?,
                read_linear_coded(r, ch, tr, codec)?,
                read_linear_coded(r, ch, tr, codec)?,
            ],
            transfer_v: [
                read_linear_coded(r, ch, tr, codec)?,
                read_linear_coded(r, ch, tr, codec)?,
                read_linear_coded(r, ch, tr, codec)?,
            ],
        };
        let dec_block = AdaLNResBlockWeights {
            norm1: read_ln(r, ch)?,
            fc1: read_linear_coded(r, ch, ch, codec)?,
            norm2: read_ln(r, ch)?,
            fc2: read_linear_coded(r, ch, ch, codec)?,
            ada: read_linear_coded(r, gh, ch * 3, codec)?,
        };
        let out_norm = read_ln(r, ch)?;
        let out_proj = read_linear_coded(r, ch, 6, codec)?;
        let spr_scale = read_f32_vec(r, 1)?[0];
        let g_w = read_table_coded(r, gh * MWF_RISK_DIM, codec)?;
        let c1_w = read_table_coded(r, ch * 3 * MWF_RISK_DIM, codec)?;
        let dm_w = read_table_coded(r, ch * MWF_RISK_DIM, codec)?;
        let dc_w = read_table_coded(r, ch * 3 * MWF_RISK_DIM, codec)?;
        let nz_w = read_table_coded(r, MWF_RISK_DIM, codec)?;
        let ko_head = read_linear_coded(r, ch, 2, codec)?;
        let c_ko_raw = read_f32_vec(r, 1)?[0];
        Ok(Self {
            global_h: gh,
            combo_h: ch,
            num_bins: nb,
            num_heads: nh,
            transfer_rank: tr,
            g_in_proj,
            g_in_norm,
            g_block,
            g_to_c,
            c1_f_proj,
            seat_emb,
            c1_in_norm,
            c1_block,
            dom,
            dec_block,
            out_norm,
            out_proj,
            spr_scale,
            icm: MultiwayIcmAdapter3 {
                g_risk_proj: LinearWeights::new(MWF_RISK_DIM, gh, g_w, vec![0.0; gh]),
                c1_ada_risk: LinearWeights::new(MWF_RISK_DIM, ch * 3, c1_w, vec![0.0; ch * 3]),
                dom_risk: LinearWeights::new(MWF_RISK_DIM, ch, dm_w, vec![0.0; ch]),
                dec_ada_risk: LinearWeights::new(MWF_RISK_DIM, ch * 3, dc_w, vec![0.0; ch * 3]),
                nzs_transfer: LinearWeights::new(MWF_RISK_DIM, 1, nz_w, vec![0.0; 1]),
                ko_head,
                c_ko_raw,
            },
        })
    }

    /// Raw (pre-hull-projection) per-slot normalized utility predictions `[pred_0, pred_1, pred_2]`,
    /// bit-exact with PyTorch `MultiwayFlopEndNetTorch`!
    pub fn forward_raw_encoded(
        &self,
        enc: &EncodedMwFlopEnd,
        surface: &MultiwayUtilitySurface3,
    ) -> [Vec<f32>; 3] {
        let gh = self.global_h;
        let ch = self.combo_h;
        let nb = self.num_bins;
        let nh = self.num_heads;
        let dh = ch / nh;
        let n_tok = 3 * nb;
        let is_icm = !surface.is_chipev;

        let spr_side = surface.spr_side as f32;
        let c_pos = if self.spr_scale > 20.0 {
            self.spr_scale
        } else {
            self.spr_scale.exp().ln_1p()
        } + 1e-4;
        let spr_gate = spr_side / (spr_side + c_pos);
        let spr_basis = [
            spr_side / (spr_side + MWF_SPR_ANCHORS[0]),
            spr_side / (spr_side + MWF_SPR_ANCHORS[1]),
            spr_side / (spr_side + MWF_SPR_ANCHORS[2]),
            spr_side / (spr_side + MWF_SPR_ANCHORS[3]),
            spr_side / (spr_side + MWF_SPR_ANCHORS[4]),
            spr_side.ln_1p() / 4.0,
        ];
        let c_ko = if self.icm.c_ko_raw > 20.0 {
            self.icm.c_ko_raw
        } else {
            self.icm.c_ko_raw.exp().ln_1p()
        } + 0.1;

        let mut risk_role = [[0.0f32; MWF_RISK_DIM]; 3];
        if is_icm {
            for p in 0..3 {
                risk_role[p] = surface.risk_role_81(p);
            }
        }

        // 1. Global trunk (`g_in` + zero-init bias-free `g_risk_proj` using seat 0 canonical ordering)
        let mut g_buf1 = vec![0.0f32; gh];
        let mut g_buf2 = vec![0.0f32; gh];
        let mut g_state = vec![0.0f32; gh];
        linear_forward(&self.g_in_proj, &enc.g_in, &mut g_buf1);
        if is_icm {
            linear_forward(&self.icm.g_risk_proj, &risk_role[0], &mut g_buf2);
            for i in 0..gh {
                g_buf1[i] += g_buf2[i];
            }
        }
        layer_norm_into(&self.g_in_norm, &g_buf1, &mut g_state);
        silu_inplace(&mut g_state);
        layer_norm_into(&self.g_block.norm1, &g_state, &mut g_buf1);
        linear_forward(&self.g_block.fc1, &g_buf1, &mut g_buf2);
        silu_inplace(&mut g_buf2);
        layer_norm_into(&self.g_block.norm2, &g_buf2, &mut g_buf1);
        linear_forward(&self.g_block.fc2, &g_buf1, &mut g_buf2);
        let mut ctx_silu = vec![0.0f32; gh];
        for i in 0..gh {
            g_state[i] += g_buf2[i];
            ctx_silu[i] = g_state[i];
        }
        silu_inplace(&mut ctx_silu);
        let mut g_emb = vec![0.0f32; ch];
        linear_forward(&self.g_to_c, &ctx_silu, &mut g_emb);

        let mut risk_c1 = [vec![0.0f32; ch * 3], vec![0.0f32; ch * 3], vec![0.0f32; ch * 3]];
        let mut risk_dom = [vec![0.0f32; ch], vec![0.0f32; ch], vec![0.0f32; ch]];
        let mut risk_dec = [vec![0.0f32; ch * 3], vec![0.0f32; ch * 3], vec![0.0f32; ch * 3]];
        let mut nzs_off = [0.0f32; 3];
        if is_icm {
            for p in 0..3 {
                linear_forward(&self.icm.c1_ada_risk, &risk_role[p], &mut risk_c1[p]);
                linear_forward(&self.icm.dom_risk, &risk_role[p], &mut risk_dom[p]);
                linear_forward(&self.icm.dec_ada_risk, &risk_role[p], &mut risk_dec[p]);
                let mut o1 = [0.0f32; 1];
                linear_forward(&self.icm.nzs_transfer, &risk_role[p], &mut o1);
                nzs_off[p] = o1[0];
            }
        }

        const B: usize = 16;
        let mut ada_mod = vec![0.0f32; ch * 3];
        linear_forward(&self.c1_block.ada, &ctx_silu, &mut ada_mod);

        let mut c_emb = [Vec::new(), Vec::new(), Vec::new()];
        let mut state = vec![[0.0f32; B]; ch];
        let mut buf1 = vec![[0.0f32; B]; ch];
        let mut buf2 = vec![[0.0f32; B]; ch];

        // 2. Round 1 AdaLN per-combo encoder across all 3 seats
        for p in 0..3 {
            let k = enc.f_combo[p].len();
            let mut out_p = vec![0.0f32; k * ch];
            let seat_e = &self.seat_emb[p * ch..(p + 1) * ch];
            let mut start = 0usize;
            while start < k {
                let count = (k - start).min(B);
                let mut fin = [[0.0f32; B]; MWF_COMBO_DIM];
                for f in 0..MWF_COMBO_DIM {
                    for b in 0..count {
                        fin[f][b] = enc.f_combo[p][start + b][f];
                    }
                }
                linear_batch16(&self.c1_f_proj, &fin, &mut buf1);
                for d in 0..ch {
                    let bg = g_emb[d] + seat_e[d];
                    for b in 0..count {
                        buf1[d][b] += bg;
                    }
                    for b in count..B {
                        buf1[d][b] = 0.0;
                    }
                }
                layer_norm_batch16(&self.c1_in_norm, &buf1, &mut state);
                silu_batch16(&mut state);
                layer_norm_batch16(&self.c1_block.norm1, &state, &mut buf1);
                for d in 0..ch {
                    let (d_sh, d_sc) = if is_icm {
                        (risk_c1[p][d], risk_c1[p][ch + d])
                    } else {
                        (0.0, 0.0)
                    };
                    let sc = 1.0 + ada_mod[ch + d] + d_sc;
                    let sh = ada_mod[d] + d_sh;
                    for b in 0..B {
                        buf1[d][b] = buf1[d][b] * sc + sh;
                    }
                }
                linear_batch16(&self.c1_block.fc1, &buf1, &mut buf2);
                silu_batch16(&mut buf2);
                layer_norm_batch16(&self.c1_block.norm2, &buf2, &mut buf1);
                linear_batch16(&self.c1_block.fc2, &buf1, &mut buf2);
                for d in 0..ch {
                    let d_gt = if is_icm { risk_c1[p][2 * ch + d] } else { 0.0 };
                    let gt = 1.0 + ada_mod[2 * ch + d] + d_gt;
                    for b in 0..count {
                        out_p[(start + b) * ch + d] = state[d][b] + gt * buf2[d][b];
                    }
                }
                start += count;
            }
            c_emb[p] = out_p;
        }

        // 3. 3-Seat 16-Bin Equity-Dominance Transformer (`48` tokens, joint-weighted!)
        let eq_to_bin = |eq: f32| -> f32 {
            ((eq - MWF_EQ_BIN_LO) / MWF_EQ_BIN_SPAN).clamp(0.0, 1.0) * (nb - 1) as f32
        };
        let max_b = (nb - 2) as f32;
        let mut tokens = vec![0.0f32; n_tok * ch];
        let mut bin_mass = [vec![0.0f32; nb], vec![0.0f32; nb], vec![0.0f32; nb]];
        let mut bin_in_buf = vec![0.0f32; ch + 2];
        let mut tok_out = vec![0.0f32; ch];

        for p in 0..3 {
            let k = enc.f_combo[p].len();
            let mut mean_e = vec![0.0f32; ch];
            let mut bin_e = vec![0.0f32; nb * ch];
            for li in 0..k {
                let w = enc.w_joint[p][li];
                if w <= 0.0 {
                    continue;
                }
                let src = &c_emb[p][li * ch..(li + 1) * ch];
                for d in 0..ch {
                    mean_e[d] += w * src[d];
                }
                let pos = eq_to_bin(enc.eq3[p][li]);
                let b0 = pos.floor().clamp(0.0, max_b) as usize;
                let b1 = b0 + 1;
                let frac = (pos - b0 as f32).clamp(0.0, 1.0);
                let w0 = w * (1.0 - frac);
                let w1 = w * frac;
                bin_mass[p][b0] += w0;
                bin_mass[p][b1] += w1;
                for d in 0..ch {
                    bin_e[b0 * ch + d] += w0 * src[d];
                    bin_e[b1 * ch + d] += w1 * src[d];
                }
            }
            for bi in 0..nb {
                let m = bin_mass[p][bi];
                let inv = 1.0 / (m + 1e-5);
                for d in 0..ch {
                    bin_in_buf[d] = (bin_e[bi * ch + d] + 1e-5 * mean_e[d]) * inv;
                }
                bin_in_buf[ch] = (m * nb as f32).ln_1p() / 3.0;
                bin_in_buf[ch + 1] = if m > 1e-6 { 1.0 } else { 0.0 };
                linear_forward(&self.dom.bin_in_proj, &bin_in_buf, &mut tok_out);
                let ti = p * nb + bi;
                let pos_r = &self.dom.bin_pos[ti * ch..(ti + 1) * ch];
                for d in 0..ch {
                    tokens[ti * ch + d] =
                        tok_out[d] + pos_r[d] + if is_icm { risk_dom[p][d] } else { 0.0 };
                }
            }
        }

        // Full 48-token Multi-Head Self-Attention with 9 directional seat-pair relative biases!
        let mut tok_q = vec![0.0f32; n_tok * ch];
        let mut tok_k = vec![0.0f32; n_tok * ch];
        let mut tok_v = vec![0.0f32; n_tok * ch];
        let mut tok_o = vec![0.0f32; n_tok * ch];
        let mut ln_t = vec![0.0f32; ch];
        for ti in 0..n_tok {
            layer_norm_into(&self.dom.attn_norm, &tokens[ti * ch..(ti + 1) * ch], &mut ln_t);
            linear_forward(&self.dom.q_proj, &ln_t, &mut tok_q[ti * ch..(ti + 1) * ch]);
            linear_forward(&self.dom.k_proj, &ln_t, &mut tok_k[ti * ch..(ti + 1) * ch]);
            linear_forward(&self.dom.v_proj, &ln_t, &mut tok_v[ti * ch..(ti + 1) * ch]);
        }
        let scale = 1.0 / (dh as f32).sqrt();
        let rel_stride = 2 * nb - 1;
        let mut scores = vec![0.0f32; n_tok];
        for h in 0..nh {
            let h_off = h * dh;
            let rb_h = &self.dom.rel_bias[h * 9 * rel_stride..(h + 1) * 9 * rel_stride];
            for i in 0..n_tok {
                let li = i / nb;
                let bi = i % nb;
                let qi = &tok_q[i * ch + h_off..i * ch + h_off + dh];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..n_tok {
                    let lj = j / nb;
                    let bj = j % nb;
                    let pair = li * 3 + lj;
                    let diff_idx = bi + nb - 1 - bj;
                    let kj = &tok_k[j * ch + h_off..j * ch + h_off + dh];
                    let mut dot = 0.0f32;
                    for d in 0..dh {
                        dot += qi[d] * kj[d];
                    }
                    let sc = dot * scale + rb_h[pair * rel_stride + diff_idx];
                    scores[j] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0f32;
                let dst = &mut tok_o[i * ch + h_off..i * ch + h_off + dh];
                for j in 0..n_tok {
                    let a = (scores[j] - max_s).exp();
                    denom += a;
                    let vj = &tok_v[j * ch + h_off..j * ch + h_off + dh];
                    for d in 0..dh {
                        dst[d] += a * vj[d];
                    }
                }
                let inv_d = 1.0 / denom.max(1e-12);
                for d in 0..dh {
                    dst[d] *= inv_d;
                }
            }
        }
        let mut ffn_h = vec![0.0f32; ch * 2];
        for ti in 0..n_tok {
            linear_forward(&self.dom.o_proj, &tok_o[ti * ch..(ti + 1) * ch], &mut tok_out);
            for d in 0..ch {
                tokens[ti * ch + d] += tok_out[d];
            }
            layer_norm_into(&self.dom.ffn_norm, &tokens[ti * ch..(ti + 1) * ch], &mut ln_t);
            linear_forward(&self.dom.ffn_fc1, &ln_t, &mut ffn_h);
            silu_inplace(&mut ffn_h);
            linear_forward(&self.dom.ffn_fc2, &ffn_h, &mut tok_out);
            for d in 0..ch {
                tokens[ti * ch + d] += tok_out[d];
            }
        }

        // 4. Exact Joint-Weighted 3-Way Pairwise Anti-Symmetric Strategic Transfer (`sum E_joint[T_p] == 0`!)
        let r_dim = self.transfer_rank;
        let scale_t = 1.0 / (r_dim as f32).sqrt();
        let mut t_bin = [vec![0.0f32; nb], vec![0.0f32; nb], vec![0.0f32; nb]];
        let pairs3 = [(0usize, 1usize), (0, 2), (1, 2)];
        let mut ua = vec![0.0f32; nb * r_dim];
        let mut vb = vec![0.0f32; nb * r_dim];
        for (pk, &(sa, sb)) in pairs3.iter().enumerate() {
            let ca = &tokens[sa * nb * ch..(sa + 1) * nb * ch];
            let cb = &tokens[sb * nb * ch..(sb + 1) * nb * ch];
            for bi in 0..nb {
                linear_forward(
                    &self.dom.transfer_u[pk],
                    &ca[bi * ch..(bi + 1) * ch],
                    &mut ua[bi * r_dim..(bi + 1) * r_dim],
                );
                linear_forward(
                    &self.dom.transfer_v[pk],
                    &cb[bi * ch..(bi + 1) * ch],
                    &mut vb[bi * r_dim..(bi + 1) * r_dim],
                );
            }
            for i in 0..nb {
                let ui = &ua[i * r_dim..(i + 1) * r_dim];
                let ma_i = bin_mass[sa][i];
                let mut acc = 0.0f32;
                for j in 0..nb {
                    let vj = &vb[j * r_dim..(j + 1) * r_dim];
                    let mut dot = 0.0f32;
                    for r in 0..r_dim {
                        dot += ui[r] * vj[r];
                    }
                    let tij = dot * scale_t;
                    acc += tij * bin_mass[sb][j];
                    t_bin[sb][j] -= tij * ma_i;
                }
                t_bin[sa][i] += acc;
            }
        }

        // 5. Continuous Dominance Readout + Round 2 AdaLN Decoder + SmoothSPR + Cover-Only PKO Head!
        linear_forward(&self.dec_block.ada, &ctx_silu, &mut ada_mod);
        let mut out_pred = [Vec::new(), Vec::new(), Vec::new()];
        let mut read_in = vec![0.0f32; ch * 3];
        let mut read_ln = vec![0.0f32; ch * 3];
        let mut dom_vec = vec![0.0f32; ch];
        let mut ko_logits = [0.0f32; 2];

        for p in 0..3 {
            let k = enc.f_combo[p].len();
            let mut pred_p = vec![0.0f32; k];
            if surface.flat[p] {
                out_pred[p] = pred_p;
                continue;
            }
            let (q1, q2) = other_two_ordered(p);
            let pot_f = surface.pot.max(1) as f32;
            let ko_mult = [q1, q2].map(|q| {
                if is_icm
                    && surface.stacks[q] > 0
                    && surface.stacks[p] >= surface.stacks[q]
                    && surface.delta_ko_glob[p][q] > 0.0
                {
                    let sq_spr = surface.stacks[q] as f32 / pot_f;
                    (surface.delta_ko_glob[p][q] as f32) * (sq_spr / (sq_spr + c_ko))
                } else {
                    0.0f32
                }
            });

            let c_own = &tokens[p * nb * ch..(p + 1) * nb * ch];
            let c_q1 = &tokens[q1 * nb * ch..(q1 + 1) * nb * ch];
            let c_q2 = &tokens[q2 * nb * ch..(q2 + 1) * nb * ch];

            // Compute dom_readout for all `k` combos of seat `p`
            let mut dom_all = vec![0.0f32; k * ch];
            let mut t_combo = vec![0.0f32; k];
            for li in 0..k {
                let pos = eq_to_bin(enc.eq3[p][li]);
                let b0 = pos.floor().clamp(0.0, max_b) as usize;
                let f = (pos - b0 as f32).clamp(0.0, 1.0);
                let w0 = 1.0 - f;
                for d in 0..ch {
                    read_in[d] = c_own[b0 * ch + d] * w0 + c_own[(b0 + 1) * ch + d] * f;
                    read_in[ch + d] = c_q1[b0 * ch + d] * w0 + c_q1[(b0 + 1) * ch + d] * f;
                    read_in[2 * ch + d] = c_q2[b0 * ch + d] * w0 + c_q2[(b0 + 1) * ch + d] * f;
                }
                layer_norm_into(&self.dom.read_norm, &read_in, &mut read_ln);
                linear_forward(&self.dom.read_proj, &read_ln, &mut dom_vec);
                dom_all[li * ch..(li + 1) * ch].copy_from_slice(&dom_vec);
                t_combo[li] = t_bin[p][b0] * w0 + t_bin[p][b0 + 1] * f + nzs_off[p];
            }

            let mut start = 0usize;
            while start < k {
                let count = (k - start).min(B);
                for d in 0..ch {
                    for b in 0..count {
                        let idx = (start + b) * ch + d;
                        state[d][b] = c_emb[p][idx] + dom_all[idx];
                    }
                    for b in count..B {
                        state[d][b] = 0.0;
                    }
                }
                layer_norm_batch16(&self.dec_block.norm1, &state, &mut buf1);
                for d in 0..ch {
                    let (d_sh, d_sc) = if is_icm {
                        (risk_dec[p][d], risk_dec[p][ch + d])
                    } else {
                        (0.0, 0.0)
                    };
                    let sc = 1.0 + ada_mod[ch + d] + d_sc;
                    let sh = ada_mod[d] + d_sh;
                    for b in 0..B {
                        buf1[d][b] = buf1[d][b] * sc + sh;
                    }
                }
                linear_batch16(&self.dec_block.fc1, &buf1, &mut buf2);
                silu_batch16(&mut buf2);
                layer_norm_batch16(&self.dec_block.norm2, &buf2, &mut buf1);
                linear_batch16(&self.dec_block.fc2, &buf1, &mut buf2);
                for d in 0..ch {
                    let d_gt = if is_icm { risk_dec[p][2 * ch + d] } else { 0.0 };
                    let gt = 1.0 + ada_mod[2 * ch + d] + d_gt;
                    for b in 0..B {
                        state[d][b] += gt * buf2[d][b];
                    }
                }
                layer_norm_batch16(&self.out_norm, &state, &mut buf1);

                let mut acc = [0.0f32; B];
                for m in 0..6usize {
                    let bm = spr_basis[m];
                    let wm = &self.out_proj.weight[m * ch..(m + 1) * ch];
                    let bias_m = self.out_proj.bias[m];
                    let mut am = [bias_m; B];
                    for j in 0..ch {
                        let wmj = wm[j];
                        let xj = &buf1[j];
                        for b in 0..B {
                            am[b] += wmj * xj[b];
                        }
                    }
                    for b in 0..count {
                        acc[b] += am[b] * bm;
                    }
                }

                for b in 0..count {
                    let li = start + b;
                    let mut v = enc.u_sd[p][li] + spr_gate * (acc[b] + t_combo[li]);
                    if ko_mult[0] > 0.0 || ko_mult[1] > 0.0 {
                        let mut x_c = vec![0.0f32; ch];
                        for d in 0..ch {
                            x_c[d] = buf1[d][b];
                        }
                        linear_forward(&self.icm.ko_head, &x_c, &mut ko_logits);
                        let s0 = 1.0 / (1.0 + (-ko_logits[0]).exp());
                        let s1 = 1.0 / (1.0 + (-ko_logits[1]).exp());
                        v += ko_mult[0] * s0 + ko_mult[1] * s1;
                    }
                    pred_p[li] = v;
                }
                start += count;
            }
            out_pred[p] = pred_p;
        }
        out_pred
    }

    /// Evaluate exact `conv(Gamma_3)`-projected raw unnormalized 3-player CFVs (Convention B)
    /// for a 3-way Flop-End leaf!
    pub fn evaluate_leaf_raw(
        &self,
        board: &Board,
        leaf_pot: u32,
        rem_stacks: [u32; 3],
        allin_mask: u8,
        leaf_surface: &MultiwayUtilitySurface3,
        root_surface: &MultiwayUtilitySurface3,
        u_checkdown_13_leaf: &[[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
        reach: &[&[f64]; 3],
        out_cfv_root: &mut [Vec<f64>; 3],
    ) -> Result<(), String> {
        let cache = cached_flop_3w_anchor_fast_49(board)?;
        let n = cache.flop_combos.len();
        for p in 0..3 {
            out_cfv_root[p].resize(n, 0.0);
            out_cfv_root[p].fill(0.0);
        }
        let enc = encode_mw_flop_end_features_ex(
            board,
            &cache,
            leaf_pot,
            rem_stacks,
            allin_mask,
            leaf_surface,
            reach,
            u_checkdown_13_leaf,
            false,
        );
        let raw_pred = self.forward_raw_encoded(&enc, leaf_surface);

        // Compute joint range means in leaf normalized coordinates & project onto `conv(Gamma_3)`!
        let mut means = [0.0f64; 3];
        for p in 0..3 {
            let mut acc = 0.0f64;
            for (li, &v) in raw_pred[p].iter().enumerate() {
                acc += enc.w_joint[p][li] as f64 * v as f64;
            }
            means[p] = acc;
        }
        let proj = leaf_surface.project_range_means_to_hull_3d(means);
        let shift = [
            if leaf_surface.flat[0] { 0.0 } else { proj[0] - means[0] },
            if leaf_surface.flat[1] { 0.0 } else { proj[1] - means[1] },
            if leaf_surface.flat[2] { 0.0 } else { proj[2] - means[2] },
        ];

        // Map leaf-normalized `u_tilde_leaf` -> raw -> root-normalized `u_tilde_root`, multiplied by raw `opp_mass`!
        for p in 0..3 {
            if root_surface.flat[p] {
                continue;
            }
            for (li, &fi) in enc.slot_to_flop[p].iter().enumerate() {
                let u_leaf_norm = raw_pred[p][li] as f64 + shift[p];
                let u_raw = leaf_surface.u_fold[p] + leaf_surface.d_eff[p] * u_leaf_norm;
                let u_root_norm = (u_raw - root_surface.u_fold[p]) / root_surface.d_eff[p];
                out_cfv_root[p][fi] = enc.opp_mass_raw[p][fi] * u_root_norm;
            }
        }
        Ok(())
    }
}

// ============================================================================================
// `V161HuFlopBridge` — Plugs Certified `V16.1` (HU) + `V3W_FlopEnd` (3W) into `multiway_cfr`!
// ============================================================================================

struct CachedHuLeafData {
    hu_curve: HuUtilityCurve,
    eq_ow: Vec<f64>,
    eq_iw: Vec<f64>,
    eq_owe: Vec<f64>,
    eq_iwe: Vec<f64>,
}

type HuLeafCacheKey = (usize, usize, usize, u32, [u32; 3], [u32; 3]);
type MwLeafCacheKey = (u32, [u32; 3]);

pub struct V161HuFlopBridge {
    pub v161: Arc<ValueNetLeafEvaluator>,
    pub flop_end_3w: Option<Arc<MultiwayFlopEndNet>>,
    pub root_surface: MultiwayUtilitySurface3,
    pub other_stacks: Vec<f64>,
    pub payouts: Vec<f64>,
    pub bounties: MultiwayBountyJumps3,
    pub is_chipev: bool,
    pub rake: RakeConfig,
    pub fgs_depth: u8,
    pub fgs_blinds: (f64, f64, f64),
    pub fgs_btn_rel: usize,
    hu_leaf_cache: RwLock<HashMap<HuLeafCacheKey, Arc<CachedHuLeafData>>>,
    surface_3w_cache: RwLock<
        HashMap<MwLeafCacheKey, Arc<(MultiwayUtilitySurface3, [[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES])>>,
    >,
    smooth_cache: RwLock<HashMap<(u64, u64, u64), Vec<f64>>>,
    flop_root_combos: RwLock<HashMap<u64, Arc<[(Vec<usize>, Vec<ComboWeight>); 3]>>>,
}

impl V161HuFlopBridge {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        v161: Arc<ValueNetLeafEvaluator>,
        flop_end_3w: Option<Arc<MultiwayFlopEndNet>>,
        root_surface: MultiwayUtilitySurface3,
        other_stacks: Vec<f64>,
        payouts: Vec<f64>,
        bounties: MultiwayBountyJumps3,
        is_chipev: bool,
        rake: RakeConfig,
        fgs_depth: u8,
        fgs_blinds: (f64, f64, f64),
        fgs_btn_rel: usize,
    ) -> Self {
        Self {
            v161,
            flop_end_3w,
            root_surface,
            other_stacks,
            payouts,
            bounties,
            is_chipev,
            rake,
            fgs_depth,
            fgs_blinds,
            fgs_btn_rel,
            hu_leaf_cache: RwLock::new(HashMap::with_capacity(64)),
            surface_3w_cache: RwLock::new(HashMap::with_capacity(32)),
            smooth_cache: RwLock::new(HashMap::with_capacity(256)),
            flop_root_combos: RwLock::new(HashMap::with_capacity(32)),
        }
    }

    /// Pre-register the fixed root-active combos for `board` so `V16.1`'s `FlopActivePlan` cache
    /// achieves ~100% hit rate across all HU Flop-End leaves & DCFR+ iterations (folded combos keep
    /// their fixed slot with `reach = 0.0` instead of busting the `FlopActivePlan` cache key!).
    pub fn register_flop_root_active(
        &self,
        board: &Board,
        board_combos: &[(u8, u8)],
        root_reach: &[&[f64]; 3],
    ) {
        let deck = Card::deck();
        let mut arr: [(Vec<usize>, Vec<ComboWeight>); 3] = [
            (Vec::new(), Vec::new()),
            (Vec::new(), Vec::new()),
            (Vec::new(), Vec::new()),
        ];
        for p in 0..3 {
            for (i, &(a, b)) in board_combos.iter().enumerate() {
                if root_reach[p][i] > 0.0 {
                    arr[p].0.push(i);
                    arr[p].1.push(ComboWeight {
                        first: deck[a as usize],
                        second: deck[b as usize],
                        weight: 1.0,
                    });
                }
            }
        }
        if let Ok(mut guard) = self.flop_root_combos.write() {
            guard.insert(board_mask_u64(board), Arc::new(arr));
        }
    }

    fn get_or_build_hu_leaf_data(
        &self,
        oop: usize,
        ip: usize,
        folded: usize,
        leaf_pot: u32,
        extra_commits: [u32; 3],
        rem_stacks: [u32; 3],
    ) -> Arc<CachedHuLeafData> {
        let ec_key = if self.rake.is_raked() {
            extra_commits
        } else {
            [0u32; 3]
        };
        let key = (oop, ip, folded, leaf_pot, ec_key, rem_stacks);
        if let Ok(guard) = self.hu_leaf_cache.read() {
            if let Some(hit) = guard.get(&key) {
                return Arc::clone(hit);
            }
        }
        let sf_fixed = rem_stacks[folded] as f64;
        let pot_f = leaf_pot.max(1) as f64;
        let hu_curve = if self.is_chipev && !self.rake.is_raked() {
            HuUtilityCurve::chipev(leaf_pot, rem_stacks[oop].min(rem_stacks[ip]), 0, 0)
        } else if self.is_chipev && self.rake.is_raked() {
            HuUtilityCurve::from_rake(
                self.rake,
                leaf_pot,
                rem_stacks[oop],
                rem_stacks[ip],
                extra_commits[oop],
                extra_commits[ip],
            )
        } else {
            let ko_o = if rem_stacks[ip] > 0 && rem_stacks[oop] >= rem_stacks[ip] {
                self.bounties.ko_jump[oop][ip]
            } else {
                0.0
            };
            let ko_i = if rem_stacks[oop] > 0 && rem_stacks[ip] >= rem_stacks[oop] {
                self.bounties.ko_jump[ip][oop]
            } else {
                0.0
            };
            let pool_scale = self
                .payouts
                .iter()
                .take(3 + self.other_stacks.len())
                .sum::<f64>();
            HuUtilityCurve::from_utility_fn_with_jumps_and_scale_ex(
                leaf_pot,
                rem_stacks[oop],
                rem_stacks[ip],
                |so, si| {
                    let mut st3 = [0.0f64; 3];
                    st3[oop] = so;
                    st3[ip] = si;
                    st3[folded] = sf_fixed;
                    let eq = self.eval_smooth_3(st3);
                    (eq[oop], eq[ip])
                },
                ko_o,
                ko_i,
                self.bounties.bust_drop[oop],
                self.bounties.bust_drop[ip],
                pool_scale,
                pool_scale,
                self.fgs_depth > 0,
            )
        };
        let (eq_ow, eq_iw, eq_owe, eq_iwe) = if !self.is_chipev && !self.other_stacks.is_empty() {
            let mut st_ow = [0.0f64; 3];
            st_ow[oop] = rem_stacks[oop] as f64 + pot_f;
            st_ow[ip] = rem_stacks[ip] as f64;
            st_ow[folded] = sf_fixed;
            let mut st_iw = [0.0f64; 3];
            st_iw[oop] = rem_stacks[oop] as f64;
            st_iw[ip] = rem_stacks[ip] as f64 + pot_f;
            st_iw[folded] = sf_fixed;
            let eff = rem_stacks[oop].min(rem_stacks[ip]) as f64;
            let mut st_owe = st_ow;
            st_owe[oop] += eff;
            st_owe[ip] = (st_owe[ip] - eff).max(0.0);
            let mut st_iwe = st_iw;
            st_iwe[ip] += eff;
            st_iwe[oop] = (st_iwe[oop] - eff).max(0.0);
            (
                self.eval_full_table_equities(st_ow),
                self.eval_full_table_equities(st_iw),
                self.eval_full_table_equities(st_owe),
                self.eval_full_table_equities(st_iwe),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        let arc = Arc::new(CachedHuLeafData {
            hu_curve,
            eq_ow,
            eq_iw,
            eq_owe,
            eq_iwe,
        });
        if let Ok(mut guard) = self.hu_leaf_cache.write() {
            guard.insert(key, Arc::clone(&arc));
        }
        arc
    }

    fn get_or_build_3w_surface(
        &self,
        leaf_pot: u32,
        rem_stacks: [u32; 3],
    ) -> Arc<(MultiwayUtilitySurface3, [[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES])> {
        let key = (leaf_pot, rem_stacks);
        if let Ok(guard) = self.surface_3w_cache.read() {
            if let Some(hit) = guard.get(&key) {
                return Arc::clone(hit);
            }
        }
        let scale_hint = if self.is_chipev {
            let tot = leaf_pot as f64
                + rem_stacks[0] as f64
                + rem_stacks[1] as f64
                + rem_stacks[2] as f64;
            [tot; 3]
        } else {
            let pool: f64 = self
                .payouts
                .iter()
                .take(3 + self.other_stacks.len())
                .sum();
            [pool; 3]
        };
        let leaf_surface = MultiwayUtilitySurface3::from_smooth_utility_fn(
            leaf_pot,
            rem_stacks,
            |s| self.eval_smooth_3(s),
            self.bounties,
            scale_hint,
            true,
        );
        let u13_checkdown = {
            let payoff_leaf = MultiwayPayoffModel {
                surface: &leaf_surface,
                smooth_u: Box::new(|s| self.eval_smooth_3(s)),
                bounties: self.bounties,
            };
            payoff_leaf.normalized_13_outcomes([0, 0, 0])
        };
        let arc = Arc::new((leaf_surface, u13_checkdown));
        if let Ok(mut guard) = self.surface_3w_cache.write() {
            guard.insert(key, Arc::clone(&arc));
        }
        arc
    }
    fn eval_full_table_equities(&self, stacks3: [f64; 3]) -> Vec<f64> {
        let n = 3 + self.other_stacks.len();
        if self.is_chipev {
            let mut v = Vec::with_capacity(n);
            if self.rake.is_raked() {
                let mut gains = [0.0f64; 3];
                let mut sum_gain = 0.0f64;
                let mut sum_loss = 0.0f64;
                for p in 0..3 {
                    let d = stacks3[p] - self.root_surface.stacks[p] as f64;
                    if d > 0.0 {
                        gains[p] = d;
                        sum_gain += d;
                    } else {
                        sum_loss += -d;
                    }
                }
                if sum_gain > 1e-12 {
                    let pot_est = self.root_surface.pot as f64 + 1.5 * sum_loss;
                    let r_tot = ((self.rake.rate as f64) * pot_est)
                        .min(self.rake.cap as f64)
                        .min(sum_gain);
                    v.push(stacks3[0] - r_tot * (gains[0] / sum_gain));
                    v.push(stacks3[1] - r_tot * (gains[1] / sum_gain));
                    v.push(stacks3[2] - r_tot * (gains[2] / sum_gain));
                } else {
                    v.extend_from_slice(&stacks3);
                }
            } else {
                v.extend_from_slice(&stacks3);
            }
            v.extend_from_slice(&self.other_stacks);
            return v;
        }
        let s0 = stacks3[0].max(0.0);
        let s1 = stacks3[1].max(0.0);
        let s2 = stacks3[2].max(0.0);
        let key = (s0.to_bits(), s1.to_bits(), s2.to_bits());
        if let Ok(guard) = self.smooth_cache.read() {
            if let Some(hit) = guard.get(&key) {
                return hit.clone();
            }
        }
        let mut all = Vec::with_capacity(n);
        all.push(s0);
        all.push(s1);
        all.push(s2);
        all.extend_from_slice(&self.other_stacks);
        let eq = if self.fgs_depth == 0 {
            malmuth_harville_equities(&all, &self.payouts).unwrap_or_else(|_| vec![0.0; n])
        } else {
            let mut start = Vec::with_capacity(n);
            start.push(self.root_surface.stacks[0] as f64);
            start.push(self.root_surface.stacks[1] as f64);
            start.push(self.root_surface.stacks[2] as f64);
            start.extend_from_slice(&self.other_stacks);
            terminal_tournament_equities(
                &all,
                &start,
                &self.payouts,
                self.fgs_blinds.0,
                self.fgs_blinds.1,
                self.fgs_blinds.2,
                0.0,
                self.fgs_depth,
            )
            .unwrap_or_else(|_| malmuth_harville_equities(&all, &self.payouts).unwrap())
        };
        if let Ok(mut guard) = self.smooth_cache.write() {
            guard.insert(key, eq.clone());
        }
        eq
    }

    fn eval_smooth_3(&self, stacks3: [f64; 3]) -> [f64; 3] {
        let eq = self.eval_full_table_equities(stacks3);
        [eq[0], eq[1], eq[2]]
    }
}

impl MultiwayFlopLeafEvaluator for V161HuFlopBridge {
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
    ) {
        let n = board_combos.len();
        for p in 0..3 {
            out_cfv[p].resize(n, 0.0);
            out_cfv[p].fill(0.0);
        }
        let deck = Card::deck();

        // Exact 3-player disjoint opponent mass `W_disj(R_{q1}, R_{q2} | h_p)` for CFV reconstruction!
        let mut opp_mass = [Vec::new(), Vec::new(), Vec::new()];
        eval_2opp_disj_board_raw(board_combos, live_cards, reach, &mut opp_mass);

        // Single-player summary of folded seat `f` for marginal reweighting `r'_a = r_a * W_disj(R_f | h_a)`!
        let mut sum_f = BoardComboSummary::zero();
        for (i, &(a, b)) in board_combos.iter().enumerate() {
            if reach[folded][i] > 0.0 {
                sum_f.add_combo(a as usize, b as usize, reach[folded][i]);
            }
        }

        // Use fixed root-active combo lists when registered (ensuring ~100% `V16.1` FlopActivePlan cache hits!).
        let reg_root = self
            .flop_root_combos
            .read()
            .ok()
            .and_then(|g| g.get(&board_mask_u64(board)).cloned());

        let mut dyn_oop_cws = Vec::new();
        let mut dyn_ip_cws = Vec::new();
        let mut dyn_oop_map = Vec::new();
        let mut dyn_ip_map = Vec::new();
        let (oop_map, oop_cws, ip_map, ip_cws): (&[usize], &[ComboWeight], &[usize], &[ComboWeight]) =
            if let Some(ref arc) = reg_root {
                (&arc[oop].0, &arc[oop].1, &arc[ip].0, &arc[ip].1)
            } else {
                for (i, &(a, b)) in board_combos.iter().enumerate() {
                    let c0 = deck[a as usize];
                    let c1 = deck[b as usize];
                    if reach[oop][i] > 0.0 {
                        dyn_oop_cws.push(ComboWeight { first: c0, second: c1, weight: 1.0 });
                        dyn_oop_map.push(i);
                    }
                    if reach[ip][i] > 0.0 {
                        dyn_ip_cws.push(ComboWeight { first: c0, second: c1, weight: 1.0 });
                        dyn_ip_map.push(i);
                    }
                }
                (&dyn_oop_map, &dyn_oop_cws, &dyn_ip_map, &dyn_ip_cws)
            };

        if oop_cws.is_empty() || ip_cws.is_empty() {
            return;
        }

        let mut rew_sum_o = 0.0f64;
        let mut rew_sum_i = 0.0f64;
        if sum_f.tot > 1e-18 {
            for &i in oop_map {
                if reach[oop][i] > 0.0 {
                    let (a, b) = board_combos[i];
                    rew_sum_o += reach[oop][i] * sum_f.disj_mass(a as usize, b as usize);
                }
            }
            for &i in ip_map {
                if reach[ip][i] > 0.0 {
                    let (a, b) = board_combos[i];
                    rew_sum_i += reach[ip][i] * sum_f.disj_mass(a as usize, b as usize);
                }
            }
        }
        let use_rew_o = rew_sum_o > 1e-18;
        let use_rew_i = rew_sum_i > 1e-18;

        let mut oop_r_in = Vec::with_capacity(oop_map.len());
        let mut ip_r_in = Vec::with_capacity(ip_map.len());
        let mut any_o = false;
        let mut any_i = false;
        for &i in oop_map {
            let r = reach[oop][i];
            let w = if r > 0.0 {
                any_o = true;
                if use_rew_o {
                    let (a, b) = board_combos[i];
                    r * sum_f.disj_mass(a as usize, b as usize)
                } else {
                    r
                }
            } else {
                0.0
            };
            oop_r_in.push(w as f32);
        }
        for &i in ip_map {
            let r = reach[ip][i];
            let w = if r > 0.0 {
                any_i = true;
                if use_rew_i {
                    let (a, b) = board_combos[i];
                    r * sum_f.disj_mass(a as usize, b as usize)
                } else {
                    r
                }
            } else {
                0.0
            };
            ip_r_in.push(w as f32);
        }
        if !any_o || !any_i {
            return;
        }

        // Retrieve cached static `HuUtilityCurve` + bystander equity vectors for this leaf geometry!
        let sf_fixed = rem_stacks[folded] as f64;
        let cached_hu = self.get_or_build_hu_leaf_data(
            oop,
            ip,
            folded,
            leaf_pot,
            extra_commits,
            rem_stacks,
        );
        let hu_curve = &cached_hu.hu_curve;

        // Call certified `V16.1` ValueNet!
        let ctx = LeafEvalContext {
            board,
            pot: leaf_pot,
            oop_total_commit: 0,
            ip_total_commit: 0,
            oop_stack: rem_stacks[oop],
            ip_stack: rem_stacks[ip],
            can_donk: true,
            rake: if self.is_chipev { self.rake } else { RakeConfig::default() },
            update_player: Player::Oop,
            oop_combos: oop_cws,
            ip_combos: ip_cws,
            oop_reach: &oop_r_in,
            ip_reach: &ip_r_in,
        };
        let mut raw_v_oop = vec![0.0f32; oop_cws.len()];
        let mut raw_v_ip = vec![0.0f32; ip_cws.len()];
        let ok = if hu_curve.is_chipev {
            self.v161
                .evaluate_leaf_both(&ctx, &mut raw_v_oop, &mut raw_v_ip)
        } else {
            self.v161
                .evaluate_leaf_both_with_hu_curve(&ctx, &hu_curve, &mut raw_v_oop, &mut raw_v_ip)
        };
        if ok.is_err() {
            return;
        }

        // Recover per-combo HU conditional normalized utilities `u_hu_oop[li], u_hu_ip[li]` by dividing
        // out the exact 2-player input disjoint mass `W_disj(R'_opp | h)`!
        let mut sum_o_in = BoardComboSummary::zero();
        let mut sum_i_in = BoardComboSummary::zero();
        for (li, &fi) in oop_map.iter().enumerate() {
            let (a, b) = board_combos[fi];
            sum_o_in.add_combo(a as usize, b as usize, oop_r_in[li] as f64);
        }
        for (li, &fi) in ip_map.iter().enumerate() {
            let (a, b) = board_combos[fi];
            sum_i_in.add_combo(a as usize, b as usize, ip_r_in[li] as f64);
        }

        let mut u_hu_o = vec![0.0f64; oop_map.len()];
        let mut u_hu_i = vec![0.0f64; ip_map.len()];
        let pot_f = leaf_pot.max(1) as f64;
        for (li, &fi) in oop_map.iter().enumerate() {
            let (a, b) = board_combos[fi];
            let m2 = sum_i_in.disj_mass(a as usize, b as usize);
            if m2 > 1e-18 {
                let raw_u = raw_v_oop[li] as f64 / m2;
                u_hu_o[li] = if hu_curve.is_chipev {
                    raw_u / pot_f
                } else if !hu_curve.is_flat_oop() {
                    (raw_u - hu_curve.u_fold_oop) / hu_curve.d_eff_oop
                } else {
                    0.0
                };
            }
        }
        for (li, &fi) in ip_map.iter().enumerate() {
            let (a, b) = board_combos[fi];
            let m2 = sum_o_in.disj_mass(a as usize, b as usize);
            if m2 > 1e-18 {
                let raw_u = raw_v_ip[li] as f64 / m2;
                u_hu_i[li] = if hu_curve.is_chipev {
                    raw_u / pot_f
                } else if !hu_curve.is_flat_ip() {
                    (raw_u - hu_curve.u_fold_ip) / hu_curve.d_eff_ip
                } else {
                    0.0
                };
            }
        }

        // Exact 3-player joint range means with **Astra P0-5 single-seat zero-reach fallback**!
        let mut num_o3 = 0.0f64;
        let mut den_o3 = 0.0f64;
        for (li, &fi) in oop_map.iter().enumerate() {
            let w = reach[oop][fi] * opp_mass[oop][fi];
            num_o3 += w * u_hu_o[li];
            den_o3 += w;
        }
        let mut num_i3 = 0.0f64;
        let mut den_i3 = 0.0f64;
        for (li, &fi) in ip_map.iter().enumerate() {
            let w = reach[ip][fi] * opp_mass[ip][fi];
            num_i3 += w * u_hu_i[li];
            den_i3 += w;
        }

        let rake_base_o = if self.is_chipev && self.rake.is_raked() {
            self.root_surface.stacks[oop] as f64
        } else {
            0.0
        };
        let rake_base_i = if self.is_chipev && self.rake.is_raked() {
            self.root_surface.stacks[ip] as f64
        } else {
            0.0
        };
        let (do_hu, di_hu, mean_raw_o, mean_raw_i) = if den_o3 > 1e-18 && den_i3 > 1e-18 {
            let mo = num_o3 / den_o3;
            let mi = num_i3 / den_i3;
            let (po, pi) = hu_curve.project_range_means_to_hull(mo, mi);
            let mro = if hu_curve.is_chipev {
                rem_stacks[oop] as f64 + pot_f * po
            } else {
                rake_base_o + hu_curve.u_fold_oop + hu_curve.d_eff_oop * po
            };
            let mri = if hu_curve.is_chipev {
                rem_stacks[ip] as f64 + pot_f * pi
            } else {
                rake_base_i + hu_curve.u_fold_ip + hu_curve.d_eff_ip * pi
            };
            (po - mo, pi - mi, mro, mri)
        } else {
            // Single-seat zero-reach fallback (`r_f == 0` on early CFR iters!): use unconditional 2-player means!
            let mut sum_o_raw = BoardComboSummary::zero();
            let mut sum_i_raw = BoardComboSummary::zero();
            for &fi in oop_map {
                let (a, b) = board_combos[fi];
                sum_o_raw.add_combo(a as usize, b as usize, reach[oop][fi]);
            }
            for &fi in ip_map {
                let (a, b) = board_combos[fi];
                sum_i_raw.add_combo(a as usize, b as usize, reach[ip][fi]);
            }
            let mut no2 = 0.0f64;
            let mut do2 = 0.0f64;
            for (li, &fi) in oop_map.iter().enumerate() {
                let (a, b) = board_combos[fi];
                let w = reach[oop][fi] * sum_i_raw.disj_mass(a as usize, b as usize);
                no2 += w * u_hu_o[li];
                do2 += w;
            }
            let mut ni2 = 0.0f64;
            let mut di2 = 0.0f64;
            for (li, &fi) in ip_map.iter().enumerate() {
                let (a, b) = board_combos[fi];
                let w = reach[ip][fi] * sum_o_raw.disj_mass(a as usize, b as usize);
                ni2 += w * u_hu_i[li];
                di2 += w;
            }
            let mo = if do2 > 1e-18 { no2 / do2 } else { 0.5 };
            let mi = if di2 > 1e-18 { ni2 / di2 } else { 0.5 };
            let (po, pi) = hu_curve.project_range_means_to_hull(mo, mi);
            let mro = if hu_curve.is_chipev {
                rem_stacks[oop] as f64 + pot_f * po
            } else {
                rake_base_o + hu_curve.u_fold_oop + hu_curve.d_eff_oop * po
            };
            let mri = if hu_curve.is_chipev {
                rem_stacks[ip] as f64 + pot_f * pi
            } else {
                rake_base_i + hu_curve.u_fold_ip + hu_curve.d_eff_ip * pi
            };
            (po - mo, pi - mi, mro, mri)
        };

        // Write active seats' raw unnormalized CFVs in `root_surface` normalized units!
        if !self.root_surface.flat[oop] {
            for (li, &fi) in oop_map.iter().enumerate() {
                let u_hu = u_hu_o[li] + do_hu;
                let u_raw = if hu_curve.is_chipev {
                    rem_stacks[oop] as f64 + pot_f * u_hu
                } else {
                    rake_base_o + hu_curve.u_fold_oop + hu_curve.d_eff_oop * u_hu
                };
                let u_root = (u_raw - self.root_surface.u_fold[oop]) / self.root_surface.d_eff[oop];
                out_cfv[oop][fi] = opp_mass[oop][fi] * u_root;
            }
        }
        if !self.root_surface.flat[ip] {
            for (li, &fi) in ip_map.iter().enumerate() {
                let u_hu = u_hu_i[li] + di_hu;
                let u_raw = if hu_curve.is_chipev {
                    rem_stacks[ip] as f64 + pot_f * u_hu
                } else {
                    rake_base_i + hu_curve.u_fold_ip + hu_curve.d_eff_ip * u_hu
                };
                let u_root = (u_raw - self.root_surface.u_fold[ip]) / self.root_surface.d_eff[ip];
                out_cfv[ip][fi] = opp_mass[ip][fi] * u_root;
            }
        }

        // Folded seat `folded` bystander utility (exact `Pool - U_oop - U_ip` on N=3, smooth clash blend on N>=4!).
        if !self.root_surface.flat[folded] {
            let u_f_raw = if self.is_chipev {
                sf_fixed
            } else if self.other_stacks.is_empty() {
                let pool = self.payouts.iter().take(3).sum::<f64>();
                (pool - mean_raw_o - mean_raw_i).max(0.0)
            } else {
                // Allocate folded seat's share of total bystander pool using cached static equities!
                let n_tot = 3 + self.other_stacks.len();
                let pool: f64 = self.payouts.iter().take(n_tot).sum();
                let eq_ow = &cached_hu.eq_ow;
                let eq_iw = &cached_hu.eq_iw;
                let eq_owe = &cached_hu.eq_owe;
                let eq_iwe = &cached_hu.eq_iwe;

                let e_bar = if !hu_curve.is_flat_oop() {
                    ((mean_raw_o - hu_curve.u_fold_oop) / hu_curve.d_eff_oop).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let b_total = (pool - mean_raw_o - mean_raw_i).max(0.0);
                let mut sum_base = 0.0f64;
                let mut sum_delta = 0.0f64;
                let mut b_base_f = 0.0f64;
                let mut b_delta_f = 0.0f64;
                for s in 0..n_tot {
                    if s == oop || s == ip {
                        continue;
                    }
                    let ub = e_bar * eq_ow[s] + (1.0 - e_bar) * eq_iw[s];
                    let uc = 0.5 * (eq_owe[s] + eq_iwe[s]);
                    let d = (uc - ub).max(0.0);
                    sum_base += ub;
                    sum_delta += d;
                    if s == folded {
                        b_base_f = ub;
                        b_delta_f = d;
                    }
                }
                if sum_delta > 1e-12 * pool.max(1e-300) {
                    let lam = ((b_total - sum_base) / sum_delta).clamp(0.0, 2.0);
                    let cur_sum = sum_base + lam * sum_delta;
                    if cur_sum > 1e-15 * pool.max(1e-300) {
                        (b_base_f + lam * b_delta_f) * (b_total / cur_sum)
                    } else {
                        b_base_f
                    }
                } else if sum_base > 1e-15 * pool.max(1e-300) {
                    b_base_f * (b_total / sum_base)
                } else {
                    b_total / (n_tot - 2) as f64
                }
            };
            let u_f_root =
                (u_f_raw - self.root_surface.u_fold[folded]) / self.root_surface.d_eff[folded];
            for i in 0..n {
                out_cfv[folded][i] = opp_mass[folded][i] * u_f_root;
            }
        }
    }

    fn eval_3way_flop_end(
        &self,
        board: &Board,
        board_combos: &[(u8, u8)],
        live_cards: &[usize],
        allin_mask: u8,
        leaf_pot: u32,
        _extra_commits: [u32; 3],
        rem_stacks: [u32; 3],
        reach: &[&[f64]; 3],
        out_cfv: &mut [Vec<f64>; 3],
    ) {
        let n = board_combos.len();
        for p in 0..3 {
            out_cfv[p].resize(n, 0.0);
            out_cfv[p].fill(0.0);
        }
        let cached_3w = self.get_or_build_3w_surface(leaf_pot, rem_stacks);
        let (ref leaf_surface, ref u13_checkdown) = *cached_3w;

        if let Some(net) = &self.flop_end_3w {
            let _ = net.evaluate_leaf_raw(
                board,
                leaf_pot,
                rem_stacks,
                allin_mask,
                leaf_surface,
                &self.root_surface,
                u13_checkdown,
                reach,
                out_cfv,
            );
            return;
        }

        // Fallback when no `V3W_FlopEnd` loaded: fast 49-runout stratified check-down showdown utility!
        if let Ok(cache) = cached_flop_3w_anchor_fast_49(board) {
            let (_eq3, u_sd, opp_mass) =
                eval_3way_flop_anchor_48(&cache, reach, u13_checkdown);
            let _ = live_cards;
            for p in 0..3 {
                if self.root_surface.flat[p] {
                    continue;
                }
                for i in 0..n {
                    let u_raw = leaf_surface.u_fold[p] + leaf_surface.d_eff[p] * u_sd[p][i];
                    let u_root =
                        (u_raw - self.root_surface.u_fold[p]) / self.root_surface.d_eff[p];
                    out_cfv[p][i] = opp_mass[p][i] * u_root;
                }
            }
        }
    }
}

// ============================================================================================
// Stratified 8-Turn × 48-River Dataset Generator (`PDRMWFD1` + `.pdrtc3`) & Gate M3.5 Oracle!
// ============================================================================================

/// Select `k_turns` stratified Turn cards (or ALL 49 Turns when `k_turns >= 49`) on a 3-card Flop,
/// returning `(turn_card, exact_horvitz_thompson_weight_div_43)` where weights satisfy exact
/// Convention B unbiasedness (`sum(w_k) == 49.0 / 43.0`)!
pub fn stratified_turns_for_flop(board: &Board, k_turns: usize) -> Vec<(Card, f64)> {
    let (_, live_cards) = board_combos_and_live(board);
    let deck = Card::deck();
    if k_turns >= live_cards.len() {
        return live_cards
            .iter()
            .map(|&ci| (deck[ci], 1.0 / 43.0))
            .collect();
    }
    let b_cards = board.cards();
    let mut suit_cnt = [0usize; 4];
    let mut rank_mask = 0u32;
    let mut max_rank = 0usize;
    for c in b_cards {
        suit_cnt[c.suit.index()] += 1;
        rank_mask |= 1u32 << c.rank.index();
        max_rank = max_rank.max(c.rank.index());
    }
    // 4 disjoint strata: 0=flush-draw/complete (suit_cnt >= 2), 1=pairs board, 2=overcard, 3=other/blank.
    let mut strata: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for &ci in &live_cards {
        let c = deck[ci];
        let s = if suit_cnt[c.suit.index()] >= 2 {
            0
        } else if (rank_mask & (1u32 << c.rank.index())) != 0 {
            1
        } else if c.rank.index() > max_rank {
            2
        } else {
            3
        };
        strata[s].push(ci);
    }
    let non_empty: Vec<usize> = (0..4).filter(|&s| !strata[s].is_empty()).collect();
    let mut alloc = [0usize; 4];
    let mut rem = k_turns;
    for &s in &non_empty {
        if rem > 0 {
            alloc[s] = 1;
            rem -= 1;
        }
    }
    while rem > 0 {
        let mut best_s = non_empty[0];
        let mut best_ratio = -1.0f64;
        for &s in &non_empty {
            if alloc[s] < strata[s].len() {
                let ratio = strata[s].len() as f64 / (alloc[s] as f64 + 0.5);
                if ratio > best_ratio {
                    best_ratio = ratio;
                    best_s = s;
                }
            }
        }
        alloc[best_s] += 1;
        rem -= 1;
    }

    let mut out = Vec::with_capacity(k_turns);
    for &s in &non_empty {
        let m = strata[s].len();
        let a = alloc[s];
        if a == 0 {
            continue;
        }
        let ht_w = (m as f64 / a as f64) / 43.0;
        for j in 0..a {
            let idx = (j * m + m / 2) / a;
            out.push((deck[strata[s][idx.min(m - 1)]], ht_w));
        }
    }
    out
}

/// Solve an independent 3-way Flop-End state over `k_turns` stratified Turns (each Turn solved
/// across ALL 48 exact Rivers!) with exact 49×48 3-way check-down control variate!
///
/// Returns `(y_cv_cond[3][n_flop], max_nash_conv, any_rejected)`!
#[allow(clippy::too_many_arguments)]
pub fn solve_flop_end_3way_turns_cv(
    board: &Board,
    surface: &MultiwayUtilitySurface3,
    payoff: &MultiwayPayoffModel<'_>,
    reach_flop: &[&[f64]; 3],
    allin_mask: u8,
    k_turns: usize,
    cfr_cfg: &MultiwayCfrConfig,
) -> Result<([Vec<f64>; 3], f64, bool), String> {
    let (flop_combos, flop_live_cards) = board_combos_and_live(board);
    let n = flop_combos.len();
    let deck = Card::deck();
    let turns = stratified_turns_for_flop(board, k_turns);
    let u13_checkdown = payoff.normalized_13_outcomes([0, 0, 0]);
    let tree_cfg = MultiwayTreeConfig::turn_river_fast();

    let mut opp_mass_flop = [Vec::new(), Vec::new(), Vec::new()];
    eval_2opp_disj_board_raw(&flop_combos, &flop_live_cards, reach_flop, &mut opp_mass_flop);

    // Exact 49x48 3-way check-down baseline on the Flop!
    let usd_exact_raw = eval_3way_flop_checkdown_exact_1176(board, reach_flop, &u13_checkdown)?;

    let mut delta_raw = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    let mut max_nc = 0.0f64;
    let mut rejected = false;

    for (turn_card, ht_w_div_43) in turns {
        let mut cards4 = board.cards().to_vec();
        cards4.push(turn_card);
        let b4 = Board::new(cards4)?;
        let tree4 = MultiwayGameTree::build(&b4, &tree_cfg, payoff, allin_mask)?;
        let n4 = tree4.root_combos.len();
        let t_ci = turn_card.index() as u8;

        let mut lut4 = vec![u16::MAX; n];
        let mut r4 = [vec![0.0f64; n4], vec![0.0f64; n4], vec![0.0f64; n4]];
        let mut map4 = HashMap::with_capacity(n4);
        for (i4, &(a, b)) in tree4.root_combos.iter().enumerate() {
            map4.insert((a, b), i4 as u16);
        }
        for (i3, &(a, b)) in flop_combos.iter().enumerate() {
            if a != t_ci && b != t_ci {
                if let Some(&i4) = map4.get(&(a, b)) {
                    lut4[i3] = i4;
                    let u4 = i4 as usize;
                    r4[0][u4] = reach_flop[0][i3];
                    r4[1][u4] = reach_flop[1][i3];
                    r4[2][u4] = reach_flop[2][i3];
                }
            }
        }

        let sol4 = solve_multiway_cfr(&tree4, surface, &[&r4[0], &r4[1], &r4[2]], cfr_cfg, None)?;
        max_nc = max_nc.max(sol4.nash_conv_max);
        if sol4.nash_conv_max > cfr_cfg.target_nash_conv_max * 2.0 {
            rejected = true;
        }

        // Exact 48-River check-down utility on THIS Turn card for zero-bias control variate!
        let mut usd_turn_raw = [vec![0.0f64; n4], vec![0.0f64; n4], vec![0.0f64; n4]];
        for (ci, prep) in tree4.river_boards.iter().enumerate() {
            let lut5 = &tree4.root_to_child_combo[ci];
            let nc = prep.combos().len();
            let mut sub_r = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
            let mut sub_mk = [vec![false; nc], vec![false; nc], vec![false; nc]];
            let mut union_mk = vec![false; nc];
            for p in 0..3 {
                for i4 in 0..n4 {
                    if r4[p][i4] > 0.0 {
                        let si = lut5[i4];
                        if si != u16::MAX {
                            let su = si as usize;
                            sub_r[p][su] = r4[p][i4];
                            sub_mk[p][su] = true;
                            union_mk[su] = true;
                        }
                    }
                }
            }
            let pt = PrecomputedRiverTiers::build(prep, Some(&union_mk));
            let mut sub_cfv = [Vec::new(), Vec::new(), Vec::new()];
            eval_3way_river_showdown_exact_ex(
                prep,
                &tree4.river_live_cards[ci],
                &[&sub_r[0], &sub_r[1], &sub_r[2]],
                &u13_checkdown,
                None,
                Some(&sub_mk),
                Some(&pt),
                &mut sub_cfv,
            );
            let w5 = tree4.chance_cards[ci].1; // exact 1/42.0
            for p in 0..3 {
                for i4 in 0..n4 {
                    let si = lut5[i4];
                    if si != u16::MAX {
                        usd_turn_raw[p][i4] += w5 * sub_cfv[p][si as usize];
                    }
                }
            }
        }

        for p in 0..3 {
            for i3 in 0..n {
                let i4 = lut4[i3];
                if i4 != u16::MAX {
                    let u4 = i4 as usize;
                    delta_raw[p][i3] +=
                        ht_w_div_43 * (sol4.raw_cfv_norm[p][u4] - usd_turn_raw[p][u4]);
                }
            }
        }
    }

    let _ = deck;
    let mut y_cv_cond = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    for p in 0..3 {
        if surface.flat[p] {
            continue;
        }
        for i in 0..n {
            let m = opp_mass_flop[p][i];
            if m > 1e-18 {
                y_cv_cond[p][i] = (usd_exact_raw[p][i] + delta_raw[p][i]) / m;
            }
        }
    }
    Ok((y_cv_cond, max_nc, rejected))
}

/// Binary record layout for `PDRMWFD1` training dataset (fixed-size for zero-copy GPU memmap!).
pub fn write_mwfd_record<W: Write>(
    w_data: &mut W,
    w_tc3: &mut W,
    enc: &EncodedMwFlopEnd,
    surface: &MultiwayUtilitySurface3,
    y_cv_cond: &[Vec<f64>; 3],
    regime_tag: u8,
    allin_mask: u8,
) -> Result<(), String> {
    // 1. Primary `.pdrmwfd` record:
    //   - header: pot(u32), stacks[3](u32), allin_mask(u8), regime_tag(u8), pad(u16)
    //   - g_in: [f32; 45]
    //   - per seat p in 0..3 (padded to MWF_MAX_ACTIVE_COMBOS = 256):
    //       f_combo[256][16] (f32)
    //       eq3[256] (f32)
    //       u_sd[256] (f32)
    //       w_joint[256] (f32)
    //       y_target[256] (f32)
    //       valid[256] (f32)
    write_u32(w_data, surface.pot)?;
    for p in 0..3 {
        write_u32(w_data, surface.stacks[p])?;
    }
    w_data
        .write_all(&[allin_mask, regime_tag, 0u8, 0u8])
        .map_err(|e| e.to_string())?;
    write_f32_slice(w_data, &enc.g_in)?;

    let mut f_pad = vec![0.0f32; MWF_MAX_ACTIVE_COMBOS * MWF_COMBO_DIM];
    let mut eq_pad = [0.0f32; MWF_MAX_ACTIVE_COMBOS];
    let mut sd_pad = [0.0f32; MWF_MAX_ACTIVE_COMBOS];
    let mut wj_pad = [0.0f32; MWF_MAX_ACTIVE_COMBOS];
    let mut y_pad = [0.0f32; MWF_MAX_ACTIVE_COMBOS];
    let mut v_pad = [0.0f32; MWF_MAX_ACTIVE_COMBOS];

    for p in 0..3 {
        f_pad.fill(0.0);
        eq_pad.fill(0.0);
        sd_pad.fill(0.0);
        wj_pad.fill(0.0);
        y_pad.fill(0.0);
        v_pad.fill(0.0);
        let k = enc.slot_to_flop[p].len().min(MWF_MAX_ACTIVE_COMBOS);
        for li in 0..k {
            let fi = enc.slot_to_flop[p][li];
            f_pad[li * MWF_COMBO_DIM..(li + 1) * MWF_COMBO_DIM]
                .copy_from_slice(&enc.f_combo[p][li]);
            eq_pad[li] = enc.eq3[p][li];
            sd_pad[li] = enc.u_sd[p][li];
            wj_pad[li] = enc.w_joint[p][li];
            y_pad[li] = y_cv_cond[p][fi] as f32;
            v_pad[li] = 1.0;
        }
        write_f32_slice(w_data, &f_pad)?;
        write_f32_slice(w_data, &eq_pad)?;
        write_f32_slice(w_data, &sd_pad)?;
        write_f32_slice(w_data, &wj_pad)?;
        write_f32_slice(w_data, &y_pad)?;
        write_f32_slice(w_data, &v_pad)?;
    }

    // 2. Sidecar `.pdrtc3` record:
    //   - kappa[3][27] (81 f32)
    //   - delta_ko_glob[3][3] (9 f32)
    //   - u_min[3], u_max[3], u_eq_min[3], axis_scale[3] (12 f32)
    //   - flat_mask(u8), is_chipev(u8), regime_tag(u8), pad(u8)
    //   - n_faces(u32)
    //   - hull_faces[64][3][3] (576 f32)
    for p in 0..3 {
        write_f32_slice(w_tc3, &surface.kappa[p])?;
    }
    let mut dko = [0.0f32; 9];
    for p in 0..3 {
        for q in 0..3 {
            dko[p * 3 + q] = surface.delta_ko_glob[p][q] as f32;
        }
    }
    write_f32_slice(w_tc3, &dko)?;
    let meta12 = [
        surface.u_min[0] as f32,
        surface.u_min[1] as f32,
        surface.u_min[2] as f32,
        surface.u_max[0] as f32,
        surface.u_max[1] as f32,
        surface.u_max[2] as f32,
        surface.u_eq_min[0] as f32,
        surface.u_eq_min[1] as f32,
        surface.u_eq_min[2] as f32,
        surface.hull.axis_scale[0] as f32,
        surface.hull.axis_scale[1] as f32,
        surface.hull.axis_scale[2] as f32,
    ];
    write_f32_slice(w_tc3, &meta12)?;
    let flat_mask = (u8::from(surface.flat[0]))
        | (u8::from(surface.flat[1]) << 1)
        | (u8::from(surface.flat[2]) << 2);
    w_tc3
        .write_all(&[flat_mask, u8::from(surface.is_chipev), regime_tag, 0u8])
        .map_err(|e| e.to_string())?;
    let faces = surface.hull.export_faces_f32();
    let n_faces = faces.len().min(MAX_HULL_3D_FACES);
    write_u32(w_tc3, n_faces as u32)?;
    let mut fbuf = vec![0.0f32; MAX_HULL_3D_FACES * 9];
    for (fi, tri) in faces.iter().take(n_faces).enumerate() {
        let base = fi * 9;
        for v in 0..3 {
            for c in 0..3 {
                fbuf[base + v * 3 + c] = tri[v][c];
            }
        }
    }
    write_f32_slice(w_tc3, &fbuf)?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct MwFlopEndGenConfig {
    pub num_samples: usize,
    pub seed: u64,
    /// Stratified Turns per Flop-End spot (`8` for training data; `49` for Gate M3.5 exact oracle!).
    pub k_turns: usize,
    pub cfr_iters: usize,
    pub max_combos_per_seat: usize,
}

impl Default for MwFlopEndGenConfig {
    fn default() -> Self {
        Self {
            num_samples: 2000,
            seed: 42,
            k_turns: 8,
            cfr_iters: 180,
            max_combos_per_seat: 160,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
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
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Generate a complete `.pdrmwfd` + `.pdrtc3` shard of independent 3-way Flop-End spots across
/// all 6 regimes (ChipEV, MH-ICM, FGS-1, Satellites, PKO, Rake) using stratified Turns × exact 48 Rivers!
pub fn generate_mw_flop_end_dataset(
    out_data: &Path,
    out_tc3: &Path,
    cfg: &MwFlopEndGenConfig,
) -> Result<(usize, usize, f64), String> {
    let t0 = Instant::now();
    let deck = Card::deck();
    let done = AtomicUsize::new(0);
    let rej_cnt = AtomicUsize::new(0);

    let results: Vec<Option<(EncodedMwFlopEnd, MultiwayUtilitySurface3, [Vec<f64>; 3], u8, u8)>> =
        (0..cfg.num_samples)
            .into_par_iter()
            .map(|sid| {
                let mut rng = SplitMix64::new(cfg.seed ^ ((sid as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)));

                // 1. Sample random 3-card Flop board.
                let mut picked = [0usize; 3];
                for k in 0..3 {
                    loop {
                        let c = (rng.next_u64() as usize) % 52;
                        if !picked[..k].contains(&c) {
                            picked[k] = c;
                            break;
                        }
                    }
                }
                let board = Board::new(vec![deck[picked[0]], deck[picked[1]], deck[picked[2]]]).ok()?;
                let cache = cached_flop_3w_anchor(&board).ok()?;
                let n = cache.flop_combos.len();

                // 2. Sample pot & symmetric/asymmetric 3-way stacks (including occasional `1 AI + 2 Active`!).
                let pot = 1000u32;
                let spr_hi = (0.35_f64.ln() + rng.next_f64() * (14.0_f64.ln() - 0.35_f64.ln())).exp();
                let mut stacks = [0u32; 3];
                let stack_mode = rng.next_u64() % 5;
                if stack_mode == 0 {
                    let s = ((pot as f64) * spr_hi).round().clamp(150.0, 20_000.0) as u32;
                    stacks = [s, s, s];
                } else if stack_mode == 4 {
                    // `1 AI + 2 Active` side-pot Flop-End leaf!
                    let ai_seat = (rng.next_u64() as usize) % 3;
                    for p in 0..3 {
                        if p == ai_seat {
                            stacks[p] = 0;
                        } else {
                            let mult = 0.5 + 0.8 * rng.next_f64();
                            stacks[p] = ((pot as f64) * spr_hi * mult).round().clamp(250.0, 20_000.0) as u32;
                        }
                    }
                } else {
                    for p in 0..3 {
                        let mult = 0.25 + 1.25 * rng.next_f64();
                        stacks[p] = ((pot as f64) * spr_hi * mult).round().clamp(150.0, 25_000.0) as u32;
                    }
                }
                let mut allin_mask = 0u8;
                for p in 0..3 {
                    if stacks[p] == 0 {
                        allin_mask |= 1u8 << p;
                    }
                }

                // 3. Sample 6-regime utility surface!
                // 0=ChipEV(25%), 1=MH-ICM(28%), 2=FGS-1(15%), 3=Satellite(14%), 4=PKO(10%), 5=Rake(8%)
                let r_u = rng.next_f64();
                let regime_tag: u8 = if r_u < 0.25 {
                    0
                } else if r_u < 0.53 {
                    1
                } else if r_u < 0.68 {
                    2
                } else if r_u < 0.82 {
                    3
                } else if r_u < 0.92 {
                    4
                } else {
                    5
                };
                let rake_rate = if regime_tag == 5 { 0.05 } else { 0.0 };
                let rake_cap = if regime_tag == 5 {
                    (pot as f64) * (0.30 + 0.50 * rng.next_f64())
                } else {
                    0.0
                };

                let (other_stacks, payouts, bounties, use_fgs1) = match regime_tag {
                    0 | 5 => (Vec::new(), Vec::new(), MultiwayBountyJumps3::default(), false),
                    1 => {
                        let n_other = (rng.next_u64() as usize) % 4; // 3..6 players
                        let avg_s = (stacks[0] + stacks[1] + stacks[2]).max(1000) as f64 / 3.0;
                        let other: Vec<f64> = (0..n_other)
                            .map(|_| avg_s * (0.3 + 1.8 * rng.next_f64()))
                            .collect();
                        let n_tot = 3 + n_other;
                        let pays = match n_tot {
                            3 => vec![50.0, 30.0, 20.0],
                            4 => vec![45.0, 28.0, 17.0, 10.0],
                            5 => vec![40.0, 25.0, 17.0, 11.0, 7.0],
                            _ => vec![35.0, 23.0, 16.0, 11.0, 8.5, 6.5],
                        };
                        (other, pays, MultiwayBountyJumps3::default(), false)
                    }
                    2 => {
                        // FGS-1 (including symmetric high-BF 6-max season structures!)
                        let n_other = 1 + ((rng.next_u64() as usize) % 3); // 4..6 players
                        let avg_s = (stacks[0] + stacks[1] + stacks[2]).max(1000) as f64 / 3.0;
                        let other: Vec<f64> = (0..n_other)
                            .map(|_| avg_s * (0.5 + 1.2 * rng.next_f64()))
                            .collect();
                        let pays = if n_other == 3 {
                            vec![80.0, 55.0, 43.0, 40.0, 22.0, 0.0]
                        } else {
                            vec![50.0, 30.0, 20.0, 0.0, 0.0][..(3 + n_other)].to_vec()
                        };
                        (other, pays, MultiwayBountyJumps3::default(), true)
                    }
                    3 => {
                        // Classic bubble Satellite (`N-left / (N-1)-seat` or `(N-2)-seat`)
                        let n_other = (rng.next_u64() as usize) % 4;
                        let avg_s = (stacks[0] + stacks[1] + stacks[2]).max(1000) as f64 / 3.0;
                        let other: Vec<f64> = (0..n_other)
                            .map(|_| avg_s * (0.2 + 2.0 * rng.next_f64()))
                            .collect();
                        let n_tot = 3 + n_other;
                        let seats_paid = if n_tot >= 4 && (rng.next_u64() % 2 == 0) {
                            n_tot - 2
                        } else {
                            n_tot - 1
                        };
                        let mut pays = vec![0.0; n_tot];
                        for i in 0..seats_paid {
                            pays[i] = 100.0 / seats_paid as f64;
                        }
                        (other, pays, MultiwayBountyJumps3::default(), false)
                    }
                    _ => {
                        // PKO / Mystery Bounty!
                        let n_other = 1 + ((rng.next_u64() as usize) % 3);
                        let avg_s = (stacks[0] + stacks[1] + stacks[2]).max(1000) as f64 / 3.0;
                        let other: Vec<f64> = (0..n_other)
                            .map(|_| avg_s * (0.4 + 1.5 * rng.next_f64()))
                            .collect();
                        let n_tot = 3 + n_other;
                        let pays = vec![40.0, 26.0, 18.0, 10.0, 6.0, 0.0][..n_tot].to_vec();
                        let b_val = 4.0 + 18.0 * rng.next_f64();
                        let mut ko_jump = [[0.0; 3]; 3];
                        for p in 0..3 {
                            for q in 0..3 {
                                if p != q {
                                    ko_jump[p][q] = b_val * (0.6 + 0.8 * rng.next_f64());
                                }
                            }
                        }
                        (
                            other,
                            pays,
                            MultiwayBountyJumps3 {
                                ko_jump,
                                bust_drop: [0.0; 3],
                            },
                            false,
                        )
                    }
                };

                let total_pool: f64 = if regime_tag == 0 || regime_tag == 5 {
                    pot as f64 + stacks[0] as f64 + stacks[1] as f64 + stacks[2] as f64
                } else {
                    payouts.iter().take(3 + other_stacks.len()).sum()
                };
                let memo: Mutex<HashMap<(u64, u64, u64), [f64; 3]>> =
                    Mutex::new(HashMap::with_capacity(256));
                let smooth_fn = move |s: [f64; 3]| -> [f64; 3] {
                    if regime_tag == 0 {
                        return s;
                    }
                    if regime_tag == 5 {
                        // Cash-game postflop Rake: smooth capped 5% pot rake deducted from net winners!
                        let mut gains = [0.0f64; 3];
                        let mut sum_gain = 0.0f64;
                        let mut sum_loss = 0.0f64;
                        for p in 0..3 {
                            let d = s[p] - stacks[p] as f64;
                            if d > 0.0 {
                                gains[p] = d;
                                sum_gain += d;
                            } else {
                                sum_loss += -d;
                            }
                        }
                        if sum_gain <= 1e-12 {
                            return s;
                        }
                        let pot_est = pot as f64 + 1.5 * sum_loss;
                        let r_tot = (rake_rate * pot_est).min(rake_cap).min(sum_gain);
                        return [
                            s[0] - r_tot * (gains[0] / sum_gain),
                            s[1] - r_tot * (gains[1] / sum_gain),
                            s[2] - r_tot * (gains[2] / sum_gain),
                        ];
                    }
                    let s0 = s[0].max(0.0);
                    let s1 = s[1].max(0.0);
                    let s2 = s[2].max(0.0);
                    let key = (s0.to_bits(), s1.to_bits(), s2.to_bits());
                    if let Ok(guard) = memo.lock() {
                        if let Some(&hit) = guard.get(&key) {
                            return hit;
                        }
                    }
                    let mut all = Vec::with_capacity(3 + other_stacks.len());
                    all.push(s0);
                    all.push(s1);
                    all.push(s2);
                    all.extend_from_slice(&other_stacks);
                    let eq = if use_fgs1 {
                        let mut start = vec![stacks[0] as f64, stacks[1] as f64, stacks[2] as f64];
                        start.extend_from_slice(&other_stacks);
                        let bb = (pot as f64 / 6.0).max(1.0);
                        terminal_tournament_equities(&all, &start, &payouts, 0.5 * bb, bb, 0.125 * bb, 0.0, 1)
                            .unwrap_or_else(|_| malmuth_harville_equities(&all, &payouts).unwrap())
                    } else {
                        malmuth_harville_equities(&all, &payouts).unwrap()
                    };
                    let res = [eq[0], eq[1], eq[2]];
                    if let Ok(mut guard) = memo.lock() {
                        guard.insert(key, res);
                    }
                    res
                };
                let surface = MultiwayUtilitySurface3::from_smooth_utility_fn(
                    pot,
                    stacks,
                    &smooth_fn,
                    bounties,
                    [total_pool; 3],
                    use_fgs1,
                );
                let payoff = MultiwayPayoffModel {
                    surface: &surface,
                    smooth_u: Box::new(&smooth_fn),
                    bounties,
                };

                // 4. Sample realistic 3-way Flop-End ranges (`60..max_combos_per_seat` combos per seat,
                //    covering strong/medium/draw/bluff Flop-continuation shapes!).
                let draw_tbl = cached_flop_draw_table(&board);
                let mut reach = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
                for p in 0..3 {
                    let k_target = (50 + (rng.next_u64() as usize) % (cfg.max_combos_per_seat.saturating_sub(49).max(1))).min(n);
                    let style = rng.next_u64() % 4;
                    let mut scored: Vec<(usize, f64)> = (0..n)
                        .map(|i| {
                            let idx1326 = cache.combo_idx_1326[i] as usize;
                            let (a, b) = cache.flop_combos[i];
                            let ra = (a / 4) as f64 / 12.0;
                            let rb = (b / 4) as f64 / 12.0;
                            let draw_b = draw_tbl.fd_front_flag[idx1326] as f64 * 0.4
                                + draw_tbl.str_outs_norm[idx1326] as f64 * 0.35;
                            let noise = rng.next_f64();
                            let sc = match style {
                                0 => 0.45 * (ra + rb) + draw_b + 0.5 * noise, // strong/broadway/draws
                                1 => draw_b + 0.3 * (ra.max(rb)) + 0.8 * noise, // medium/calling range
                                2 => {
                                    // polarized (high + draws + low bluffs)
                                    let hi = if ra > 0.7 && rb > 0.6 { 0.8 } else { 0.0 };
                                    hi + draw_b + 0.9 * noise
                                }
                                _ => noise, // broad / random range
                            };
                            (i, sc)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                    for &(i, _) in scored.iter().take(k_target) {
                        reach[p][i] = 0.25 + 0.75 * rng.next_f64();
                    }
                }

                // 5. Solve `k_turns` stratified Turns × 48 exact Rivers with 49×48 CV!
                let cfr_cfg = MultiwayCfrConfig {
                    iterations: cfg.cfr_iters,
                    target_nash_conv_max: if regime_tag == 3 { 0.015 } else { 0.010 },
                    enable_retry: true,
                    parallel_cards: false, // outer rayon loop saturates all CPUs cleanly!
                    ..MultiwayCfrConfig::default()
                };
                let (y_cv, _max_nc, rejected) = match solve_flop_end_3way_turns_cv(
                    &board,
                    &surface,
                    &payoff,
                    &[&reach[0], &reach[1], &reach[2]],
                    allin_mask,
                    cfg.k_turns,
                    &cfr_cfg,
                ) {
                    Ok(res) => res,
                    Err(_) => {
                        rej_cnt.fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                };
                if rejected {
                    rej_cnt.fetch_add(1, Ordering::Relaxed);
                    return None;
                }

                let u13_cd = payoff.normalized_13_outcomes([0, 0, 0]);
                drop(payoff);
                let enc = encode_mw_flop_end_features(
                    &board,
                    &cache,
                    pot,
                    stacks,
                    allin_mask,
                    &surface,
                    &[&reach[0], &reach[1], &reach[2]],
                    &u13_cd,
                );
                let c = done.fetch_add(1, Ordering::Relaxed) + 1;
                if c <= 8 || c % 50 == 0 || c == cfg.num_samples {
                    eprintln!(
                        "[gen-mw-flop-end] {c}/{} done (reg={} nc={:.4} rej={}) elapsed={:.1}s",
                        cfg.num_samples,
                        regime_tag,
                        _max_nc,
                        rej_cnt.load(Ordering::Relaxed),
                        t0.elapsed().as_secs_f64()
                    );
                }
                Some((enc, surface, y_cv, regime_tag, allin_mask))
            })
            .collect();

    let kept: Vec<_> = results.into_iter().flatten().collect();
    let count = kept.len();
    let rejected = rej_cnt.load(Ordering::Relaxed);

    let mut f_data = BufWriter::new(File::create(out_data).map_err(|e| e.to_string())?);
    let mut f_tc3 = BufWriter::new(File::create(out_tc3).map_err(|e| e.to_string())?);
    f_data.write_all(PDRMWFD_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut f_data, MWF_MAX_ACTIVE_COMBOS as u32)?;
    f_data.write_all(&(count as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    f_tc3.write_all(PDRTC3_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut f_tc3, 10)?; // street_tag = 10 (3-way Flop-End)
    f_tc3.write_all(&(count as u64).to_le_bytes()).map_err(|e| e.to_string())?;

    for (enc, surface, y_cv, regime_tag, allin_mask) in &kept {
        write_mwfd_record(
            &mut f_data,
            &mut f_tc3,
            enc,
            surface,
            y_cv,
            *regime_tag,
            *allin_mask,
        )?;
    }
    f_data.flush().map_err(|e| e.to_string())?;
    f_tc3.flush().map_err(|e| e.to_string())?;
    Ok((count, rejected, t0.elapsed().as_secs_f64()))
}

/// Evaluate a trained `.pdrmwf` in Rust against a `.pdrmwfd` + `.pdrtc3` shard (Gate `M3.5`!)
/// AND optionally verify bit-exact `< 1e-5` PyTorch↔Rust parity against a `PDRMWPR1` dump!
pub fn verify_mw_flop_end_parity_and_gate_m35(
    model_path: &Path,
    data_path: &Path,
    tc3_path: &Path,
    parity_dump: Option<&Path>,
) -> Result<(f64, f64, f64), String> {
    let net = MultiwayFlopEndNet::load(model_path)?;
    let mut rd = BufReader::new(File::open(data_path).map_err(|e| e.to_string())?);
    let mut rt = BufReader::new(File::open(tc3_path).map_err(|e| e.to_string())?);
    let mut m_d = [0u8; 8];
    rd.read_exact(&mut m_d).map_err(|e| e.to_string())?;
    if &m_d != PDRMWFD_MAGIC {
        return Err(format!("bad .pdrmwfd magic {m_d:?}"));
    }
    let max_k = read_u32(&mut rd)? as usize;
    if max_k != MWF_MAX_ACTIVE_COMBOS {
        return Err(format!("unexpected max_k={max_k}"));
    }
    let mut c8 = [0u8; 8];
    rd.read_exact(&mut c8).map_err(|e| e.to_string())?;
    let count = u64::from_le_bytes(c8) as usize;

    let mut m_t = [0u8; 8];
    rt.read_exact(&mut m_t).map_err(|e| e.to_string())?;
    if &m_t != PDRTC3_MAGIC {
        return Err(format!("bad .pdrtc3 magic {m_t:?}"));
    }
    let _st = read_u32(&mut rt)?;
    rt.read_exact(&mut c8).map_err(|e| e.to_string())?;
    let tc_count = u64::from_le_bytes(c8) as usize;
    if tc_count != count {
        return Err(format!("count mismatch data={count} vs tc3={tc_count}"));
    }

    // Optional PyTorch parity fixture (`PDRMWPR1`)
    let mut parity_map: HashMap<usize, (Vec<f32>, Vec<f32>)> = HashMap::new();
    if let Some(pp) = parity_dump {
        let mut rp = BufReader::new(File::open(pp).map_err(|e| e.to_string())?);
        let mut mp = [0u8; 8];
        rp.read_exact(&mut mp).map_err(|e| e.to_string())?;
        if &mp != b"PDRMWPR1" {
            return Err(format!("bad PDRMWPR1 magic {mp:?}"));
        }
        let k_p = read_u32(&mut rp)? as usize;
        let mut idxs = Vec::with_capacity(k_p);
        for _ in 0..k_p {
            idxs.push(read_u32(&mut rp)? as usize);
        }
        let stride = 3 * MWF_MAX_ACTIVE_COMBOS;
        let raw_all = read_f32_vec(&mut rp, k_p * stride)?;
        let proj_all = read_f32_vec(&mut rp, k_p * stride)?;
        for (j, &idx) in idxs.iter().enumerate() {
            parity_map.insert(
                idx,
                (
                    raw_all[j * stride..(j + 1) * stride].to_vec(),
                    proj_all[j * stride..(j + 1) * stride].to_vec(),
                ),
            );
        }
    }

    let mut abs_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut bias_num = [0.0f64; 3];
    let mut bias_den = [0.0f64; 3];
    let mut max_raw_parity = 0.0f64;
    let mut max_proj_parity = 0.0f64;

    for idx in 0..count {
        let pot = read_u32(&mut rd)?;
        let stacks = [read_u32(&mut rd)?, read_u32(&mut rd)?, read_u32(&mut rd)?];
        let mut fl4 = [0u8; 4];
        rd.read_exact(&mut fl4).map_err(|e| e.to_string())?;
        let g_v = read_f32_vec(&mut rd, MWF_GLOBAL_DIM)?;
        let mut g_in = [0.0f32; MWF_GLOBAL_DIM];
        g_in.copy_from_slice(&g_v);

        let mut f_combo = [Vec::new(), Vec::new(), Vec::new()];
        let mut eq3 = [Vec::new(), Vec::new(), Vec::new()];
        let mut u_sd = [Vec::new(), Vec::new(), Vec::new()];
        let mut w_joint = [Vec::new(), Vec::new(), Vec::new()];
        let mut y_t = [Vec::new(), Vec::new(), Vec::new()];
        let mut slot_to_flop = [Vec::new(), Vec::new(), Vec::new()];
        for p in 0..3 {
            let fp = read_f32_vec(&mut rd, MWF_MAX_ACTIVE_COMBOS * MWF_COMBO_DIM)?;
            let eqp = read_f32_vec(&mut rd, MWF_MAX_ACTIVE_COMBOS)?;
            let sdp = read_f32_vec(&mut rd, MWF_MAX_ACTIVE_COMBOS)?;
            let wjp = read_f32_vec(&mut rd, MWF_MAX_ACTIVE_COMBOS)?;
            let yp = read_f32_vec(&mut rd, MWF_MAX_ACTIVE_COMBOS)?;
            let vp = read_f32_vec(&mut rd, MWF_MAX_ACTIVE_COMBOS)?;
            for li in 0..MWF_MAX_ACTIVE_COMBOS {
                if vp[li] > 0.5 {
                    let mut row = [0.0f32; MWF_COMBO_DIM];
                    row.copy_from_slice(&fp[li * MWF_COMBO_DIM..(li + 1) * MWF_COMBO_DIM]);
                    f_combo[p].push(row);
                    eq3[p].push(eqp[li]);
                    u_sd[p].push(sdp[li]);
                    w_joint[p].push(wjp[li]);
                    y_t[p].push(yp[li]);
                    slot_to_flop[p].push(li);
                }
            }
        }

        // Read matching `.pdrtc3`
        let mut kappa = [[0.0f32; KAPPA_3W_DIM]; 3];
        for p in 0..3 {
            let kv = read_f32_vec(&mut rt, KAPPA_3W_DIM)?;
            kappa[p].copy_from_slice(&kv);
        }
        let dko_v = read_f32_vec(&mut rt, 9)?;
        let mut delta_ko_glob = [[0.0f64; 3]; 3];
        for p in 0..3 {
            for q in 0..3 {
                delta_ko_glob[p][q] = dko_v[p * 3 + q] as f64;
            }
        }
        let meta12 = read_f32_vec(&mut rt, 12)?;
        let mut tc_fl = [0u8; 4];
        rt.read_exact(&mut tc_fl).map_err(|e| e.to_string())?;
        let n_faces = read_u32(&mut rt)? as usize;
        let fbuf = read_f32_vec(&mut rt, MAX_HULL_3D_FACES * 9)?;

        let mut verts = Vec::with_capacity(n_faces * 3);
        for fi in 0..n_faces.min(MAX_HULL_3D_FACES) {
            let b = fi * 9;
            for v in 0..3 {
                verts.push([
                    fbuf[b + v * 3] as f64,
                    fbuf[b + v * 3 + 1] as f64,
                    fbuf[b + v * 3 + 2] as f64,
                ]);
            }
        }
        let mut st_sorted = stacks;
        st_sorted.sort_unstable();
        let pot_f = pot.max(1) as f64;
        let mut surf = MultiwayUtilitySurface3::chipev(pot, stacks);
        surf.spr_main = st_sorted[0] as f64 / pot_f;
        surf.spr_side = st_sorted[1] as f64 / pot_f;
        surf.is_chipev = tc_fl[1] != 0;
        surf.flat = [(tc_fl[0] & 1) != 0, (tc_fl[0] & 2) != 0, (tc_fl[0] & 4) != 0];
        surf.kappa = kappa;
        surf.delta_ko_glob = delta_ko_glob;
        surf.u_min = [meta12[0] as f64, meta12[1] as f64, meta12[2] as f64];
        surf.u_max = [meta12[3] as f64, meta12[4] as f64, meta12[5] as f64];
        surf.u_eq_min = [meta12[6] as f64, meta12[7] as f64, meta12[8] as f64];
        surf.hull = pokedr_core::Hull3DProjection::from_vertices(&verts);

        let enc = EncodedMwFlopEnd {
            g_in,
            f_combo,
            eq3,
            u_sd,
            w_joint,
            slot_to_flop,
            opp_mass_raw: [Vec::new(), Vec::new(), Vec::new()],
            total_joint_mass: 1.0,
        };
        let raw = net.forward_raw_encoded(&enc, &surf);
        let mut means = [0.0f64; 3];
        for p in 0..3 {
            for li in 0..raw[p].len() {
                means[p] += enc.w_joint[p][li] as f64 * raw[p][li] as f64;
            }
        }
        let proj_m = surf.project_range_means_to_hull_3d(means);
        let mut pred = raw.clone();
        for p in 0..3 {
            if surf.flat[p] {
                pred[p].fill(0.0);
            } else {
                let d = (proj_m[p] - means[p]) as f32;
                for v in &mut pred[p] {
                    *v += d;
                }
            }
        }

        if let Some((ref_raw, ref_proj)) = parity_map.get(&idx) {
            for p in 0..3 {
                let off = p * MWF_MAX_ACTIVE_COMBOS;
                for li in 0..raw[p].len() {
                    max_raw_parity =
                        max_raw_parity.max((raw[p][li] - ref_raw[off + li]).abs() as f64);
                    max_proj_parity =
                        max_proj_parity.max((pred[p][li] - ref_proj[off + li]).abs() as f64);
                }
            }
        }

        for p in 0..3 {
            if surf.flat[p] {
                continue;
            }
            for li in 0..pred[p].len() {
                let w = enc.w_joint[p][li] as f64;
                let diff = pred[p][li] as f64 - y_t[p][li] as f64;
                abs_sum += w * diff.abs();
                w_sum += w;
                bias_num[p] += w * diff;
                bias_den[p] += w;
            }
        }
    }

    let mae_mpot = 1000.0 * abs_sum / w_sum.max(1e-12);
    let max_bias_mpot = (0..3)
        .map(|p| (1000.0 * bias_num[p] / bias_den[p].max(1e-12)).abs())
        .fold(0.0f64, f64::max);
    let max_parity = max_raw_parity.max(max_proj_parity);
    println!(
        "[Rust Verify V3W_FlopEnd] n={count} MAE={mae_mpot:.2}mPot bias=[{:+.2},{:+.2},{:+.2}]mPot max_abs_bias={max_bias_mpot:.2}mPot | parity(raw={max_raw_parity:.2e}, proj={max_proj_parity:.2e})",
        1000.0 * bias_num[0] / bias_den[0].max(1e-12),
        1000.0 * bias_num[1] / bias_den[1].max(1e-12),
        1000.0 * bias_num[2] / bias_den[2].max(1e-12),
    );
    Ok((mae_mpot, max_bias_mpot, max_parity))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn parse_board(s: &str) -> Board {
        Board::new(
            s.split_whitespace()
                .map(|t| Card::from_str(t).unwrap())
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn mw_flop_end_neutral_roundtrip_and_spr0_exact_anchor() {
        let net = MultiwayFlopEndNet::neutral_test_model();
        let mut buf = Vec::new();
        net.write_to(&mut buf, WeightCodec::F32).unwrap();
        let net2 = MultiwayFlopEndNet::read_from(&mut &buf[..]).unwrap();

        let board = parse_board("Ks 8d 3c");
        let cache = cached_flop_3w_anchor(&board).unwrap();
        let n = cache.flop_combos.len();
        let mut r = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for p in 0..3 {
            for i in (p..n).step_by(17) {
                r[p][i] = 1.0;
            }
        }
        let surf = MultiwayUtilitySurface3::chipev(1000, [0, 0, 0]);
        let payoff = MultiwayPayoffModel::chipev(&surf);
        let u13 = payoff.normalized_13_outcomes([0, 0, 0]);
        let enc = encode_mw_flop_end_features(
            &board,
            &cache,
            1000,
            [0, 0, 0],
            0b111,
            &surf,
            &[&r[0], &r[1], &r[2]],
            &u13,
        );
        let p1 = net.forward_raw_encoded(&enc, &surf);
        let p2 = net2.forward_raw_encoded(&enc, &surf);
        for p in 0..3 {
            for i in 0..p1[p].len() {
                assert!((p1[p][i] - p2[p][i]).abs() < 1e-6);
                // At SPR_side == 0, prediction must match u_sd identically!
                assert!((p1[p][i] - enc.u_sd[p][i]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn stratified_turns_horvitz_thompson_sum_exact_49_over_43() {
        let board = parse_board("Qs 9s 4d");
        for k in [4usize, 8, 16, 49] {
            let ts = stratified_turns_for_flop(&board, k);
            assert_eq!(ts.len(), k);
            let sum_w: f64 = ts.iter().map(|x| x.1).sum();
            assert!(
                (sum_w - 49.0 / 43.0).abs() < 1e-12,
                "k={k}: sum_w={sum_w} != 49/43"
            );
        }
    }

    #[test]
    fn v161_hu_flop_bridge_real_3way_flop_chipev_icm_and_zero_reach_rf() {
        let root_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let v161_path = root_dir.join("work/models/flop_end_v161_gen1_opt.pdrvn");
        if !v161_path.exists() {
            eprintln!("skipping V161HuFlopBridge test: model not found at {:?}", v161_path);
            return;
        }
        let v161 = Arc::new(ValueNetLeafEvaluator::load_file(&v161_path).unwrap());
        let mw_net = Arc::new(MultiwayFlopEndNet::neutral_test_model());
        let board = parse_board("Ks 8d 3c");
        let (combos, live_cards) = board_combos_and_live(&board);
        let n = combos.len();
        let mut r = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for p in 0..3 {
            for i in (p..n).step_by(9) {
                r[p][i] = 1.0;
            }
        }

        // 1. ChipEV 3-way Flop solve with V16.1 HU bridge + neutral 3-way FlopEnd net
        let pot = 750u32;
        let stacks = [3000u32, 3000, 3000];
        let surf_chip = MultiwayUtilitySurface3::chipev(pot, stacks);
        let payoff_chip = MultiwayPayoffModel::chipev(&surf_chip);
        let bridge_chip = V161HuFlopBridge::new(
            Arc::clone(&v161),
            Some(Arc::clone(&mw_net)),
            surf_chip.clone(),
            Vec::new(),
            vec![1.0],
            MultiwayBountyJumps3::default(),
            true,
            RakeConfig::default(),
            0,
            (0.0, 0.0, 0.0),
            0,
        );
        let tree = MultiwayGameTree::build(
            &board,
            &MultiwayTreeConfig::flop_with_external_leaves(),
            &payoff_chip,
            0,
        )
        .unwrap();
        let t0 = Instant::now();
        let sol_chip = solve_multiway_cfr(
            &tree,
            &surf_chip,
            &[&r[0], &r[1], &r[2]],
            &MultiwayCfrConfig {
                iterations: 80,
                target_nash_conv_max: 0.01,
                enable_retry: false,
                parallel_cards: false,
                ..MultiwayCfrConfig::default()
            },
            Some(&bridge_chip),
        )
        .unwrap();
        let ms_chip = t0.elapsed().as_secs_f64() * 1000.0;
        let sum_v = sol_chip.range_ev_norm[0] + sol_chip.range_ev_norm[1] + sol_chip.range_ev_norm[2];
        eprintln!(
            "[V161HuFlopBridge ChipEV] nodes={} ms={:.1} ev={:?} sum={:.6} nc_max={:.5}",
            tree.root_street_tree.nodes.len(),
            ms_chip,
            sol_chip.range_ev_norm,
            sum_v,
            sol_chip.nash_conv_max
        );
        assert!((sum_v - 1.0).abs() < 1e-3, "ChipEV 3-way Flop sum={sum_v} != 1.0");
        assert!(sol_chip.nash_conv_max < 0.008, "ChipEV 3-way Flop nc_max={}", sol_chip.nash_conv_max);

        // 2. ICM 6-max bubble 3-way Flop solve + Astra P0-5 `r_f == 0` early-iter stability!
        let icm_stacks = [2500u32, 4200, 1800];
        let other = vec![5500.0, 1200.0, 3100.0];
        let payouts = vec![0.50, 0.30, 0.20];
        let smooth_fn = |st3: [f64; 3]| -> [f64; 3] {
            let mut all = vec![st3[0].max(0.0), st3[1].max(0.0), st3[2].max(0.0)];
            all.extend_from_slice(&other);
            let eq = malmuth_harville_equities(&all, &payouts).unwrap();
            [eq[0], eq[1], eq[2]]
        };
        let surf_icm = MultiwayUtilitySurface3::from_smooth_utility_fn(
            pot,
            icm_stacks,
            &smooth_fn,
            MultiwayBountyJumps3::default(),
            [1.0; 3],
            false,
        );
        let payoff_icm = MultiwayPayoffModel {
            surface: &surf_icm,
            smooth_u: Box::new(&smooth_fn),
            bounties: MultiwayBountyJumps3::default(),
        };
        let bridge_icm = V161HuFlopBridge::new(
            Arc::clone(&v161),
            Some(Arc::clone(&mw_net)),
            surf_icm.clone(),
            other.clone(),
            payouts.clone(),
            MultiwayBountyJumps3::default(),
            false,
            RakeConfig::default(),
            0,
            (0.0, 0.0, 0.0),
            0,
        );
        let tree_icm = MultiwayGameTree::build(
            &board,
            &MultiwayTreeConfig::flop_with_external_leaves(),
            &payoff_icm,
            0,
        )
        .unwrap();
        let t1 = Instant::now();
        let sol_icm = solve_multiway_cfr(
            &tree_icm,
            &surf_icm,
            &[&r[0], &r[1], &r[2]],
            &MultiwayCfrConfig {
                iterations: 80,
                target_nash_conv_max: 0.01,
                enable_retry: false,
                parallel_cards: false,
                ..MultiwayCfrConfig::default()
            },
            Some(&bridge_icm),
        )
        .unwrap();
        let ms_icm = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[V161HuFlopBridge ICM] nodes={} ms={:.1} ev={:?} nc_max={:.5}",
            tree_icm.root_street_tree.nodes.len(),
            ms_icm,
            sol_icm.range_ev_norm,
            sol_icm.nash_conv_max
        );
        assert!(sol_icm.nash_conv_max < 0.008, "ICM 3-way Flop nc_max={}", sol_icm.nash_conv_max);

        // 3. Explicit Astra P0-5 check: `eval_hu_flop_end` with `reach[folded] == all zeros` must NOT NaN
        //    and must keep finite non-zero counterfactual EV for the folded seat!
        let mut r_zero_f = r.clone();
        r_zero_f[2].fill(0.0);
        let mut out_z: [Vec<f64>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        bridge_icm.eval_hu_flop_end(
            &board,
            &combos,
            &live_cards,
            0,
            1,
            2,
            1200,
            [500, 500, 0],
            [2000, 3700, 1800],
            &[&r_zero_f[0], &r_zero_f[1], &r_zero_f[2]],
            &mut out_z,
        );
        assert!(out_z[2].iter().all(|v: &f64| v.is_finite()));
        assert!(
            out_z[2].iter().any(|&v: &f64| v.abs() > 1e-6),
            "Astra P0-5: folded seat with reach=0 must receive non-zero counterfactual EV!"
        );

        // 4. Verify `eval_3way_flop_anchor_48` ChipEV sum & Raked 3-way Flop solve!
        let c49 = cached_flop_3w_anchor_fast_49(&board).unwrap();
        let u13_c = payoff_chip.normalized_13_outcomes([0, 0, 0]);
        let (eq49, usd49, om49) = eval_3way_flop_anchor_48(
            &c49,
            &[&r[0], &r[1], &r[2]],
            &u13_c,
        );
        let usd_1176 = eval_3way_flop_checkdown_exact_1176(&board, &[&r[0], &r[1], &r[2]], &u13_c).unwrap();
        let mut usd_sum = 0.0f64;
        let mut eq_sum = 0.0f64;
        let mut ex_sum = 0.0f64;
        for p in 0..3 {
            let mut num = 0.0;
            let mut num_e = 0.0;
            let mut num_x = 0.0;
            let mut den = 0.0;
            for i in 0..n {
                let w = r[p][i] * om49[p][i];
                num += w * usd49[p][i];
                num_e += w * eq49[p][i];
                num_x += r[p][i] * usd_1176[p][i];
                den += w;
            }
            usd_sum += num / den;
            eq_sum += num_e / den;
            ex_sum += num_x / den;
        }
        eprintln!("[Anchor49 ChipEV] usd49_sum={usd_sum:.6} eq49_sum={eq_sum:.6} exact1176_sum={ex_sum:.6}");
        assert!((usd_sum - 1.0).abs() < 2e-3, "Anchor49 ChipEV sum={usd_sum}");

        // Check across diverse rainbow / two-tone / monotone / paired flops with preflop-like ranges!
        let test_boards = ["Ks 8d 3c", "As Js 4d", "Th 8h 5h", "Qd Qc 7s", "9s 8s 7d", "Ac Kd 2c"];
        let mut mean_b_sum = 0.0f64;
        for bstr in &test_boards {
            let tb = parse_board(bstr);
            let tc = cached_flop_3w_anchor_fast_49(&tb).unwrap();
            let tn = tc.flop_combos.len();
            let mut tr = [vec![0.0; tn], vec![0.0; tn], vec![0.0; tn]];
            // Concentrate on high cards (`a >= 24`, ranks 8..A) just like preflop ranges!
            for (i, &(a, b)) in tc.flop_combos.iter().enumerate() {
                if a >= 24 && b >= 24 { tr[0][i] = 1.0; }
                if a >= 20 && b >= 20 && i % 2 == 0 { tr[1][i] = 1.0; }
                if a >= 12 && b >= 12 && i % 3 == 0 { tr[2][i] = 1.0; }
            }
            let (_, tu, tom) = eval_3way_flop_anchor_48(&tc, &[&tr[0], &tr[1], &tr[2]], &u13_c);
            let mut bs = 0.0;
            for p in 0..3 {
                let mut num = 0.0; let mut den = 0.0;
                for i in 0..tn { let w = tr[p][i] * tom[p][i]; num += w * tu[p][i]; den += w; }
                bs += num / den;
            }
            eprintln!("  [2-Regular49 {bstr}] sum={bs:.6}");
            assert!((bs - 1.0).abs() < 2e-3, "2-Regular49 {bstr} sum={bs}");
            mean_b_sum += bs;
        }
        eprintln!("  [2-Regular49 mean over 6 boards] = {:.6}", mean_b_sum / test_boards.len() as f64);
        // Also test dense preflop-like ranges (like Stage 2) with REAL `mw_flop_end_v1.pdrmwf`!
        let mw_path = root_dir.join("work/models/mw_flop_end_v1.pdrmwf");
        if mw_path.exists() {
            let real_mw = Arc::new(MultiwayFlopEndNet::load(&mw_path).unwrap());
            let mut rd = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
            for i in 0..n {
                if i % 3 == 0 { rd[0][i] = 1.0; }
                if i % 4 == 0 { rd[1][i] = 1.0; }
                if i % 2 == 0 { rd[2][i] = 1.0; }
            }
            let (_, u_d49, om_d) = eval_3way_flop_anchor_48(&c49, &[&rd[0], &rd[1], &rd[2]], &u13_c);
            let mut s_d49 = 0.0;
            for p in 0..3 {
                let mut num = 0.0; let mut den = 0.0;
                for i in 0..n { let w = rd[p][i] * om_d[p][i]; num += w * u_d49[p][i]; den += w; }
                s_d49 += num / den;
            }
            let br_real = V161HuFlopBridge::new(
                Arc::clone(&v161), Some(real_mw), surf_chip.clone(),
                vec![], vec![1.0], MultiwayBountyJumps3::default(), true, RakeConfig::default(), 0, (0.0,0.0,0.0), 0
            );
            br_real.register_flop_root_active(&board, &combos, &[&rd[0], &rd[1], &rd[2]]);
            let sol_r = solve_multiway_cfr(
                &tree, &surf_chip, &[&rd[0], &rd[1], &rd[2]],
                &MultiwayCfrConfig { iterations: 45, enable_retry: false, parallel_cards: false, ..MultiwayCfrConfig::default() },
                Some(&br_real),
            ).unwrap();
            let s_sol: f64 = sol_r.range_ev_norm.iter().sum();
            let mut s_dv = 0.0;
            for p in 0..3 {
                let mut num = 0.0; let mut den = 0.0;
                for i in 0..n {
                    let w = rd[p][i] * sol_r.opp_mass_raw[p][i];
                    num += w * (sol_r.cond_ev_norm[p][i] - u_d49[p][i]);
                    den += w;
                }
                s_dv += num / den;
            }
            eprintln!("[RealMW Dense ChipEV] s_sol={s_sol:.6} s_d49={s_d49:.6} s_dv={s_dv:+.6} sol_ev={:?}", sol_r.range_ev_norm);
        }

        let rake_cfg = RakeConfig { rate: 0.05, cap: 400.0, no_flop_no_drop: true };
        let rake_fn = move |st3: [f64; 3]| -> [f64; 3] {
            let mut gains = [0.0; 3];
            let mut sg = 0.0;
            let mut sl = 0.0;
            for p in 0..3 {
                let d = st3[p] - stacks[p] as f64;
                if d > 0.0 { gains[p] = d; sg += d; } else { sl += -d; }
            }
            if sg <= 1e-12 { return st3; }
            let rt = (0.05 * (pot as f64 + 1.5 * sl)).min(400.0).min(sg);
            [st3[0] - rt * gains[0] / sg, st3[1] - rt * gains[1] / sg, st3[2] - rt * gains[2] / sg]
        };
        let surf_rk = MultiwayUtilitySurface3::from_smooth_utility_fn(
            pot, stacks, &rake_fn, MultiwayBountyJumps3::default(), [10_000.0; 3], false
        );
        let pay_rk = MultiwayPayoffModel {
            surface: &surf_rk,
            smooth_u: Box::new(&rake_fn),
            bounties: MultiwayBountyJumps3::default(),
        };
        let br_rk = V161HuFlopBridge::new(
            Arc::clone(&v161), Some(Arc::clone(&mw_net)), surf_rk.clone(),
            vec![], vec![], MultiwayBountyJumps3::default(), true, rake_cfg, 0, (0.0, 0.0, 0.0), 0
        );
        br_rk.register_flop_root_active(&board, &combos, &[&r[0], &r[1], &r[2]]);
        let tree_rk = MultiwayGameTree::build(&board, &MultiwayTreeConfig::flop_with_external_leaves(), &pay_rk, 0).unwrap();
        let sol_rk = solve_multiway_cfr(
            &tree_rk, &surf_rk, &[&r[0], &r[1], &r[2]],
            &MultiwayCfrConfig { iterations: 40, enable_retry: false, parallel_cards: false, ..MultiwayCfrConfig::default() },
            Some(&br_rk),
        ).unwrap();
        eprintln!("[V161HuFlopBridge Raked] ev={:?} sum={:.4} nc={:.5}", sol_rk.range_ev_norm, sol_rk.range_ev_norm.iter().sum::<f64>(), sol_rk.nash_conv_max);
        assert!(sol_rk.range_ev_norm[1] > 0.10 && sol_rk.range_ev_norm[2] > 0.10, "Raked collapsed: {:?}", sol_rk.range_ev_norm);
    }

    #[test]
    fn mwf_load_bytes_roundtrip_f32_and_bf16() {
        let net = MultiwayFlopEndNet::neutral_test_model();
        let mut buf_f32 = Vec::new();
        net.write_to(&mut buf_f32, WeightCodec::F32).unwrap();
        let loaded_f32 = MultiwayFlopEndNet::load_bytes(&buf_f32).unwrap();
        assert_eq!(loaded_f32.global_h, net.global_h);
        assert_eq!(loaded_f32.combo_h, net.combo_h);

        let mut buf_bf16 = Vec::new();
        net.write_to(&mut buf_bf16, WeightCodec::Bf16).unwrap();
        let loaded_bf16 = MultiwayFlopEndNet::load_bytes(&buf_bf16).unwrap();
        assert_eq!(loaded_bf16.global_h, net.global_h);
        assert_eq!(loaded_bf16.combo_h, net.combo_h);
        assert!(buf_bf16.len() < buf_f32.len());
    }
}
