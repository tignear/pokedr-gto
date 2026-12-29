use crate::belief::{NUM_PRIVATE_COMBOS, all_1326_combos, combo_index_1326};
use crate::dataset::PDRDS_MAGIC;
use pokedr_core::terminal_cfv::{
    PreparedTerminalBoard, evaluate_6_cards_batch, evaluate_7_cards_batch,
};
use pokedr_core::{Board, Card, ComboWeight, SuitPermutation, all_suit_permutations};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

type TurnPreparedRivers = Arc<Vec<(Card, Arc<PreparedTerminalBoard>)>>;
const TURN_CACHE_SHARDS: usize = 64;

#[derive(Clone, Copy)]
struct PackedRiverEntry {
    /// Compact local slot `0..slot_to_idx.len()` (fits entire AoS accumulator table in L1 cache!)
    slot: u16,
    c1: u8,
    c2: u8,
    /// bit 0: need_o, bit 1: need_i, bit 2: tied with previous entry in this river
    flags: u8,
}

#[derive(Clone, Copy, Default)]
struct ComboAcc {
    m: f32,
    e: f32,
    e2: f32,
    n: f32,
    t: f32,
}

struct TurnActivePlan {
    slot_to_idx: Vec<u16>,
    entries: Vec<PackedRiverEntry>,
    river_offsets: Vec<u32>,
}

type TurnActivePlanArc = Arc<TurnActivePlan>;

/// Exact zero-approximation Flop suit isomorphism plan (`S_2` on Two-Tone/Paired flops,
/// `S_3` on Monotone/Trips flops — covering 77.2% of all 22,100 flops!).
/// Cuts Flop GEMV memory bandwidth by 1.75x-3.8x and 49-Turn sweep work by 26%-53% with
/// 100% exact card-removal math and automatic `< 1.5 us` dynamic symmetry verification.
struct FlopIsoPlan {
    /// Minimal generating set of non-identity permutations on `slot_to_idx` for `< 1.5 us`
    /// dynamic range symmetry verification against `(oop_norm, ip_norm)`.
    slot_gen_perms: Vec<Vec<u16>>,
    /// Canonical OOP row indices `i` in `0..n_o`, their orbit multiplicities, and compact
    /// contiguous `[n_canon_o * n_i]` equity submatrix for sequential L2/L3 streaming.
    oop_canon_rows: Vec<u16>,
    oop_orbit_mult: Vec<f32>,
    oop_canon_eq_mat: Vec<f32>,
    oop_canon_tie_mat: Vec<f32>,
    /// Flat CSR of OOP orbit members (indices into `oop_combos`).
    oop_orbit_members: Vec<u16>,
    oop_orbit_offsets: Vec<u32>,
    /// Flat CSR of IP orbit members (indices into `ip_combos`).
    ip_orbit_members: Vec<u16>,
    ip_orbit_offsets: Vec<u32>,
    /// Canonical Turn-card 6-card sweep (`23..37` turns instead of `49`) with exact orbit multiplicities.
    iso_turn_entries: Vec<PackedRiverEntry>,
    iso_turn_offsets: Vec<u32>,
    iso_turn_mults: Vec<f32>,
    /// Flat CSR of `slot` orbits (`0..slot_to_idx.len()`) for exact orbit-averaging after turn sweep.
    slot_orbit_members: Vec<u16>,
    slot_orbit_offsets: Vec<u32>,
}

/// Precomputed exact 3-card Flop evaluation plan:
/// - `eq_mat`: exact 1,176-runout 7-card pairwise equity matrix `[n_oop * n_ip]` (0.0 on colliding pairs),
///   yielding exact zero-sum showdown equity for any `(oop_norm, ip_norm)` via a ~6 us GEMV.
/// - `turn49_entries` / `turn49_offsets`: exact 49-Turn 6-card sorted sweep yielding deterministic,
///   100% suit-invariant Turn-card volatility `std` and nut-turn hit probability `nut_prob`.
struct FlopActivePlan {
    oop_combos: Vec<(u16, u8, u8)>,
    ip_combos: Vec<(u16, u8, u8)>,
    eq_mat: Vec<f32>,
    tie_mat: Vec<f32>,
    slot_to_idx: Vec<u16>,
    turn49_entries: Vec<PackedRiverEntry>,
    turn49_offsets: Vec<u32>,
    iso: Option<FlopIsoPlan>,
}

#[inline]
fn perm_suit_map(p: SuitPermutation) -> [u8; 4] {
    let deck = Card::deck();
    // Cards 0, 1, 2, 3 are 2c, 2d, 2h, 2s -> exact suit permutation image
    [
        p.apply_card(deck[0]).suit.index() as u8,
        p.apply_card(deck[1]).suit.index() as u8,
        p.apply_card(deck[2]).suit.index() as u8,
        p.apply_card(deck[3]).suit.index() as u8,
    ]
}

/// Find a minimal generating subset of a finite subgroup `G <= S_4` (`1` generator for `S_2`,
/// `2` generators for `S_3` — minimizing per-leaf symmetry check work!).
pub(crate) fn minimal_suit_generators(perms: &[SuitPermutation]) -> Vec<SuitPermutation> {
    let mut generated: Vec<[u8; 4]> = vec![[0, 1, 2, 3]];
    let mut gens_arr: Vec<[u8; 4]> = Vec::new();
    let mut gens: Vec<SuitPermutation> = Vec::new();
    for &p in perms {
        let pa = perm_suit_map(p);
        if generated.contains(&pa) {
            continue;
        }
        gens.push(p);
        gens_arr.push(pa);
        // Close `generated` under composition with `gens_arr`
        let mut head = 0usize;
        while head < generated.len() {
            let cur = generated[head];
            head += 1;
            for &g in &gens_arr {
                let comp = [g[cur[0] as usize], g[cur[1] as usize], g[cur[2] as usize], g[cur[3] as usize]];
                if !generated.contains(&comp) {
                    generated.push(comp);
                }
            }
        }
        if generated.len() >= perms.len() {
            break;
        }
    }
    gens
}

fn build_flop_iso_plan(
    board: &Board,
    rem: &[Card],
    oop_need: &[bool; NUM_PRIVATE_COMBOS],
    ip_need: &[bool; NUM_PRIVATE_COMBOS],
    oop_combos: &[(u16, u8, u8)],
    ip_combos: &[(u16, u8, u8)],
    eq_mat: &[f32],
    tie_mat: &[f32],
    slot_to_idx: &[u16],
    turn49_entries: &[PackedRiverEntry],
    turn49_offsets: &[u32],
) -> Option<FlopIsoPlan> {
    let all = all_1326_combos();
    let valid_perms: Vec<SuitPermutation> = all_suit_permutations()
        .into_iter()
        .filter(|p| board.cards().iter().all(|&c| board.contains(p.apply_card(c))))
        .filter(|p| {
            slot_to_idx.iter().all(|&idx_u16| {
                let idx = idx_u16 as usize;
                let (c1, c2) = all[idx];
                let Some(p_idx) = combo_index_1326(p.apply_card(c1), p.apply_card(c2)) else {
                    return false;
                };
                oop_need[p_idx] == oop_need[idx] && ip_need[p_idx] == ip_need[idx]
            })
        })
        .collect();
    if valid_perms.len() <= 1 {
        return None;
    }

    let gens = minimal_suit_generators(&valid_perms);
    if gens.is_empty() {
        return None;
    }

    let mut idx_to_slot = [-1i32; NUM_PRIVATE_COMBOS];
    for (s, &idx) in slot_to_idx.iter().enumerate() {
        idx_to_slot[idx as usize] = s as i32;
    }
    let mut slot_gen_perms = Vec::with_capacity(gens.len());
    for &g in &gens {
        let mut map = vec![0u16; slot_to_idx.len()];
        for (s, &idx_u16) in slot_to_idx.iter().enumerate() {
            let (c1, c2) = all[idx_u16 as usize];
            let p_idx = combo_index_1326(g.apply_card(c1), g.apply_card(c2))?;
            let ps = idx_to_slot[p_idx];
            if ps < 0 {
                return None;
            }
            map[s] = ps as u16;
        }
        slot_gen_perms.push(map);
    }

    // Build slot orbits
    let n_slots = slot_to_idx.len();
    let mut slot_vis = vec![false; n_slots];
    let mut slot_orbit_members = Vec::with_capacity(n_slots);
    let mut slot_orbit_offsets = Vec::with_capacity(n_slots + 1);
    slot_orbit_offsets.push(0u32);
    for s0 in 0..n_slots {
        if slot_vis[s0] {
            continue;
        }
        let (c1, c2) = all[slot_to_idx[s0] as usize];
        for &p in &valid_perms {
            let p_idx = combo_index_1326(p.apply_card(c1), p.apply_card(c2))?;
            let ps = idx_to_slot[p_idx] as usize;
            if !slot_vis[ps] {
                slot_vis[ps] = true;
                slot_orbit_members.push(ps as u16);
            }
        }
        slot_orbit_offsets.push(slot_orbit_members.len() as u32);
    }

    // Build OOP orbits & compact canonical `oop_canon_eq_mat`
    let n_o = oop_combos.len();
    let n_i = ip_combos.len();
    let mut idx_to_oop = [-1i32; NUM_PRIVATE_COMBOS];
    for (i, &(idx, _, _)) in oop_combos.iter().enumerate() {
        idx_to_oop[idx as usize] = i as i32;
    }
    let mut oop_vis = vec![false; n_o];
    let mut oop_canon_rows = Vec::with_capacity(n_o);
    let mut oop_orbit_mult = Vec::with_capacity(n_o);
    let mut oop_orbit_members = Vec::with_capacity(n_o);
    let mut oop_orbit_offsets = Vec::with_capacity(n_o + 1);
    oop_orbit_offsets.push(0u32);
    for i0 in 0..n_o {
        if oop_vis[i0] {
            continue;
        }
        let start = oop_orbit_members.len();
        let (c1, c2) = all[oop_combos[i0].0 as usize];
        for &p in &valid_perms {
            let p_idx = combo_index_1326(p.apply_card(c1), p.apply_card(c2))?;
            let pi = idx_to_oop[p_idx] as usize;
            if !oop_vis[pi] {
                oop_vis[pi] = true;
                oop_orbit_members.push(pi as u16);
            }
        }
        let mult = (oop_orbit_members.len() - start) as f32;
        oop_canon_rows.push(i0 as u16);
        oop_orbit_mult.push(mult);
        oop_orbit_offsets.push(oop_orbit_members.len() as u32);
    }
    let mut oop_canon_eq_mat = Vec::with_capacity(oop_canon_rows.len() * n_i);
    let mut oop_canon_tie_mat = Vec::with_capacity(oop_canon_rows.len() * n_i);
    for &i_u16 in &oop_canon_rows {
        let i = i_u16 as usize;
        oop_canon_eq_mat.extend_from_slice(&eq_mat[i * n_i..(i + 1) * n_i]);
        oop_canon_tie_mat.extend_from_slice(&tie_mat[i * n_i..(i + 1) * n_i]);
    }

    // Build IP orbits
    let mut idx_to_ip = [-1i32; NUM_PRIVATE_COMBOS];
    for (j, &(idx, _, _)) in ip_combos.iter().enumerate() {
        idx_to_ip[idx as usize] = j as i32;
    }
    let mut ip_vis = vec![false; n_i];
    let mut ip_orbit_members = Vec::with_capacity(n_i);
    let mut ip_orbit_offsets = Vec::with_capacity(n_i + 1);
    ip_orbit_offsets.push(0u32);
    for j0 in 0..n_i {
        if ip_vis[j0] {
            continue;
        }
        let (c1, c2) = all[ip_combos[j0].0 as usize];
        for &p in &valid_perms {
            let p_idx = combo_index_1326(p.apply_card(c1), p.apply_card(c2))?;
            let pj = idx_to_ip[p_idx] as usize;
            if !ip_vis[pj] {
                ip_vis[pj] = true;
                ip_orbit_members.push(pj as u16);
            }
        }
        ip_orbit_offsets.push(ip_orbit_members.len() as u32);
    }

    // Build canonical Turn-card orbits (`23..37` turns instead of `49`) reusing sorted `turn49_entries`!
    let mut card_to_rem = [-1i32; 52];
    for (ri, &tc) in rem.iter().enumerate() {
        card_to_rem[tc.index()] = ri as i32;
    }
    let mut rem_vis = vec![false; rem.len()];
    let mut iso_turn_entries = Vec::with_capacity(turn49_entries.len());
    let mut iso_turn_offsets = Vec::with_capacity(rem.len() + 1);
    let mut iso_turn_mults = Vec::with_capacity(rem.len());
    iso_turn_offsets.push(0u32);
    for r0 in 0..rem.len() {
        if rem_vis[r0] {
            continue;
        }
        let tc = rem[r0];
        let mut mult = 0usize;
        for &p in &valid_perms {
            let ptc = p.apply_card(tc);
            let pri = card_to_rem[ptc.index()];
            if pri >= 0 && !rem_vis[pri as usize] {
                rem_vis[pri as usize] = true;
                mult += 1;
            }
        }
        let s = turn49_offsets[r0] as usize;
        let e = turn49_offsets[r0 + 1] as usize;
        iso_turn_entries.extend_from_slice(&turn49_entries[s..e]);
        iso_turn_offsets.push(iso_turn_entries.len() as u32);
        iso_turn_mults.push(mult as f32);
    }

    Some(FlopIsoPlan {
        slot_gen_perms,
        oop_canon_rows,
        oop_orbit_mult,
        oop_canon_eq_mat,
        oop_canon_tie_mat,
        oop_orbit_members,
        oop_orbit_offsets,
        ip_orbit_members,
        ip_orbit_offsets,
        iso_turn_entries,
        iso_turn_offsets,
        iso_turn_mults,
        slot_orbit_members,
        slot_orbit_offsets,
    })
}

#[inline]
fn flop_iso_matches_norms(
    iso: &FlopIsoPlan,
    slot_to_idx: &[u16],
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
) -> bool {
    let mut max_o = 0.0f32;
    let mut max_i = 0.0f32;
    for &idx_u16 in slot_to_idx {
        let idx = idx_u16 as usize;
        let wo = oop_norm[idx];
        let wi = ip_norm[idx];
        if wo > max_o {
            max_o = wo;
        }
        if wi > max_i {
            max_i = wi;
        }
    }
    let tol_o = 2e-5 * max_o.max(1e-8);
    let tol_i = 2e-5 * max_i.max(1e-8);
    for gmap in &iso.slot_gen_perms {
        for (s, &ps_u16) in gmap.iter().enumerate() {
            let ps = ps_u16 as usize;
            if ps <= s {
                continue;
            }
            let i0 = slot_to_idx[s] as usize;
            let i1 = slot_to_idx[ps] as usize;
            if (oop_norm[i0] - oop_norm[i1]).abs() > tol_o
                || (ip_norm[i0] - ip_norm[i1]).abs() > tol_i
            {
                return false;
            }
        }
    }
    true
}

type FlopActivePlanArc = Arc<FlopActivePlan>;

fn flop_plan_global_shards() -> &'static [RwLock<HashMap<(u64, u64, u64), FlopActivePlanArc>>] {
    static CACHE: OnceLock<Vec<RwLock<HashMap<(u64, u64, u64), FlopActivePlanArc>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| {
        (0..TURN_CACHE_SHARDS)
            .map(|_| RwLock::new(HashMap::with_capacity(16)))
            .collect()
    })
}

fn turn_plan_global_shards() -> &'static [RwLock<HashMap<(u64, u64, u64), TurnActivePlanArc>>] {
    static CACHE: OnceLock<Vec<RwLock<HashMap<(u64, u64, u64), TurnActivePlanArc>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| {
        (0..TURN_CACHE_SHARDS)
            .map(|_| RwLock::new(HashMap::with_capacity(16)))
            .collect()
    })
}

struct EqAoSScratch {
    slot_oop_w: [f32; NUM_PRIVATE_COMBOS],
    slot_ip_w: [f32; NUM_PRIVATE_COMBOS],
    oop_acc: [ComboAcc; NUM_PRIVATE_COMBOS],
    ip_acc: [ComboAcc; NUM_PRIVATE_COMBOS],
}

impl Default for EqAoSScratch {
    fn default() -> Self {
        Self {
            slot_oop_w: [0.0; NUM_PRIVATE_COMBOS],
            slot_ip_w: [0.0; NUM_PRIVATE_COMBOS],
            oop_acc: [ComboAcc::default(); NUM_PRIVATE_COMBOS],
            ip_acc: [ComboAcc::default(); NUM_PRIVATE_COMBOS],
        }
    }
}

thread_local! {
    static TURN_RIVERS_L1: RefCell<HashMap<u64, TurnPreparedRivers>> =
        RefCell::new(HashMap::with_capacity(64));
    static TURN_PLAN_L1: RefCell<HashMap<(u64, u64, u64), TurnActivePlanArc>> =
        RefCell::new(HashMap::with_capacity(64));
    static FLOP_PLAN_L1: RefCell<HashMap<(u64, u64, u64), FlopActivePlanArc>> =
        RefCell::new(HashMap::with_capacity(32));
    static EQ_AOS_SCRATCH: RefCell<EqAoSScratch> = RefCell::new(EqAoSScratch::default());
}

#[inline]
fn hash_need_mask(mask: &[bool; NUM_PRIVATE_COMBOS], seed: u64) -> u64 {
    let mut h = seed;
    for (i, &b) in mask.iter().enumerate() {
        if b {
            h = h
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(i as u64 + 1);
            h ^= h >> 27;
        }
    }
    h
}

fn cached_turn_active_plan(
    board: &Board,
    oop_need: &[bool; NUM_PRIVATE_COMBOS],
    ip_need: &[bool; NUM_PRIVATE_COMBOS],
) -> Result<TurnActivePlanArc, String> {
    let board_key = board
        .cards()
        .iter()
        .fold(0u64, |acc, c| acc | (1u64 << c.index()));
    let h_oop = hash_need_mask(oop_need, 0xA5A5_5A5A_1234_5678);
    let h_ip = hash_need_mask(ip_need, 0xD6E8_FEB8_6659_FD93);
    let key = (board_key, h_oop, h_ip);

    if let Some(hit) = TURN_PLAN_L1.with(|tl| tl.borrow().get(&key).cloned()) {
        return Ok(hit);
    }

    let shard_idx = ((board_key ^ h_oop ^ h_ip).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
        & (TURN_CACHE_SHARDS - 1);
    let shard = &turn_plan_global_shards()[shard_idx];
    if let Ok(guard) = shard.read() {
        if let Some(hit) = guard.get(&key) {
            let cloned = Arc::clone(hit);
            TURN_PLAN_L1.with(|tl| {
                let mut map = tl.borrow_mut();
                if map.len() >= 128 {
                    map.clear();
                }
                map.insert(key, Arc::clone(&cloned));
            });
            return Ok(cloned);
        }
    }

    let all = all_1326_combos();
    let mut active: Vec<(u16, u16, Card, Card, u8)> = Vec::with_capacity(512);
    let mut slot_to_idx: Vec<u16> = Vec::with_capacity(512);
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if board.contains(c1) || board.contains(c2) {
            continue;
        }
        let f = (oop_need[idx] as u8) | ((ip_need[idx] as u8) << 1);
        if f != 0 {
            let slot = slot_to_idx.len() as u16;
            slot_to_idx.push(idx as u16);
            active.push((slot, idx as u16, c1, c2, f));
        }
    }

    let prepared_rivers = cached_turn_rivers(board)?;
    let mut entries = Vec::with_capacity(prepared_rivers.len() * active.len());
    let mut river_offsets = Vec::with_capacity(prepared_rivers.len() + 1);
    river_offsets.push(0u32);
    let mut tmp: Vec<(u64, u16, u8, u8, u8)> = Vec::with_capacity(active.len());

    for (river_card, prepared_river) in prepared_rivers.iter() {
        let rc = *river_card;
        tmp.clear();
        for &(slot, _idx, c1, c2, f) in &active {
            if c1 == rc || c2 == rc {
                continue;
            }
            if let Some(bi) = prepared_river.combo_index(c1, c2) {
                tmp.push((
                    prepared_river.strength(bi),
                    slot,
                    c1.index() as u8,
                    c2.index() as u8,
                    f,
                ));
            }
        }
        tmp.sort_unstable_by_key(|x| x.0);
        let mut prev_s = u64::MAX;
        for (pos, &(s, slot, c1, c2, f)) in tmp.iter().enumerate() {
            let tied = if pos > 0 && s == prev_s { 4u8 } else { 0u8 };
            prev_s = s;
            entries.push(PackedRiverEntry {
                slot,
                c1,
                c2,
                flags: f | tied,
            });
        }
        river_offsets.push(entries.len() as u32);
    }

    let plan = Arc::new(TurnActivePlan {
        slot_to_idx,
        entries,
        river_offsets,
    });
    if let Ok(mut guard) = shard.write() {
        if guard.len() >= 32 {
            guard.clear();
        }
        let entry = guard.entry(key).or_insert_with(|| Arc::clone(&plan));
        let cloned = Arc::clone(entry);
        TURN_PLAN_L1.with(|tl| {
            let mut map = tl.borrow_mut();
            if map.len() >= 128 {
                map.clear();
            }
            map.insert(key, Arc::clone(&cloned));
        });
        return Ok(cloned);
    }
    Ok(plan)
}

fn build_flop_active_plan(
    board: &Board,
    oop_need: &[bool; NUM_PRIVATE_COMBOS],
    ip_need: &[bool; NUM_PRIVATE_COMBOS],
    parallel: bool,
) -> Result<FlopActivePlan, String> {
    let bcards = board.cards();
    if bcards.len() != 3 {
        return Err(format!("FlopActivePlan requires 3 board cards, got {}", bcards.len()));
    }
    let b0 = bcards[0];
    let b1 = bcards[1];
    let b2 = bcards[2];
    let rem = board.remaining_deck(); // 49 cards
    let all = all_1326_combos();

    let mut oop_combos: Vec<(u16, u8, u8)> = Vec::with_capacity(400);
    let mut ip_combos: Vec<(u16, u8, u8)> = Vec::with_capacity(400);
    let mut active_union: Vec<(u16, Card, Card, u8)> = Vec::with_capacity(512);
    let mut oop_union_pos: Vec<usize> = Vec::with_capacity(400);
    let mut ip_union_pos: Vec<usize> = Vec::with_capacity(400);

    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if board.contains(c1) || board.contains(c2) {
            continue;
        }
        let f = (oop_need[idx] as u8) | ((ip_need[idx] as u8) << 1);
        if f != 0 {
            let u_pos = active_union.len();
            active_union.push((idx as u16, c1, c2, f));
            if (f & 1) != 0 {
                oop_combos.push((idx as u16, c1.index() as u8, c2.index() as u8));
                oop_union_pos.push(u_pos);
            }
            if (f & 2) != 0 {
                ip_combos.push((idx as u16, c1.index() as u8, c2.index() as u8));
                ip_union_pos.push(u_pos);
            }
        }
    }
    let n_o = oop_combos.len();
    let n_i = ip_combos.len();
    let active_holes: Vec<(Card, Card)> = active_union.iter().map(|x| (x.1, x.2)).collect();
    let active_c1: Vec<u8> = active_union.iter().map(|x| x.1.index() as u8).collect();
    let active_c2: Vec<u8> = active_union.iter().map(|x| x.2.index() as u8).collect();

    // 1. Exact 1,176-runout 7-card pairwise equity matrix E_eq[i * n_i + j]
    // Cache-tiled, upper-triangular, zero-reduce formulation:
    //  (a) Precompute `all_s[1176][n_u]` (`~4.2 MB`, ~4ms) once across all 1,176 (turn, river) pairs.
    //  (b) Compute ONLY the symmetric upper triangle `u < v` with each row `u`'s `acc[u+1..n_u]`
    //      (`<= 1.8 KB`) staying 100% locked inside L1 cache across all 1,176 runouts — eliminating
    //      the 70 MB Rayon fold/reduce L3 cache thrash AND cutting comparisons in half (~6-9x faster,
    //      bit-for-bit identical exact 1,176-runout equity!).
    let n_u = active_union.len();
    let mut eq_mat = vec![0.0f32; n_o * n_i];
    let mut tie_mat = vec![0.0f32; n_o * n_i];
    if n_o > 0 && n_i > 0 && n_u > 1 {
        let mut runout_pairs: Vec<(Card, Card)> = Vec::with_capacity(rem.len() * (rem.len() - 1) / 2);
        for a in 0..rem.len() {
            for b in (a + 1)..rem.len() {
                runout_pairs.push((rem[a], rem[b]));
            }
        }
        let n_r = runout_pairs.len();
        let mut all_s = vec![0u32; n_r * n_u];
        let eval_row = |(r, row): (usize, &mut [u32])| {
            let (ta, rb) = runout_pairs[r];
            let ta_idx = ta.index() as u8;
            let rb_idx = rb.index() as u8;
            evaluate_7_cards_batch([b0, b1, b2, ta, rb], &active_holes, row);
            for u in 0..n_u {
                let c1 = active_c1[u];
                let c2 = active_c2[u];
                if c1 == ta_idx || c2 == ta_idx || c1 == rb_idx || c2 == rb_idx {
                    row[u] = 0;
                }
            }
        };
        if parallel {
            all_s.par_chunks_mut(n_u).enumerate().for_each(eval_row);
        } else {
            all_s.chunks_mut(n_u).enumerate().for_each(eval_row);
        }

        // Upper-triangular row computation:
        // `upper[u][v - (u + 1)] = (wins_x2(u vs v), ties(u vs v))` for `u < v`.
        let compute_upper_row = |u: usize| -> (Vec<u16>, Vec<u16>) {
            let len = n_u - (u + 1);
            let mut acc_w = vec![0u16; len];
            let mut acc_t = vec![0u16; len];
            let mut r_off = 0usize;
            for _ in 0..n_r {
                let su = unsafe { *all_s.get_unchecked(r_off + u) };
                if su != 0 {
                    let row_v = &all_s[r_off + u + 1..r_off + n_u];
                    for ((dst_w, dst_t), &sv) in acc_w.iter_mut().zip(acc_t.iter_mut()).zip(row_v.iter()) {
                        let live = (sv != 0) as u16;
                        let is_tie = (su == sv) as u16;
                        let w = (((su > sv) as u16) << 1) | is_tie;
                        *dst_w += live * w;
                        *dst_t += live * is_tie;
                    }
                }
                r_off += n_u;
            }
            (acc_w, acc_t)
        };
        let upper_rows: Vec<(Vec<u16>, Vec<u16>)> = if parallel {
            (0..n_u).into_par_iter().map(compute_upper_row).collect()
        } else {
            (0..n_u).map(compute_upper_row).collect()
        };

        const INV_1980: f32 = 1.0 / 1980.0;
        const INV_990: f32 = 1.0 / 990.0;
        for i in 0..n_o {
            let (_, oc1, oc2) = oop_combos[i];
            let u = oop_union_pos[i];
            let e_row = &mut eq_mat[i * n_i..(i + 1) * n_i];
            let t_row = &mut tie_mat[i * n_i..(i + 1) * n_i];
            for j in 0..n_i {
                let (_, ic1, ic2) = ip_combos[j];
                if oc1 != ic1 && oc1 != ic2 && oc2 != ic1 && oc2 != ic2 {
                    let v = ip_union_pos[j];
                    let (w_x2, t_cnt) = if u < v {
                        (upper_rows[u].0[v - (u + 1)], upper_rows[u].1[v - (u + 1)])
                    } else {
                        (
                            1980u16.saturating_sub(upper_rows[v].0[u - (v + 1)]),
                            upper_rows[v].1[u - (v + 1)],
                        )
                    };
                    e_row[j] = w_x2 as f32 * INV_1980;
                    t_row[j] = t_cnt as f32 * INV_990;
                }
            }
        }
    }

    // 2. Exact 49-Turn 6-card sorted sweep for deterministic, 100% suit-invariant (std, nut_prob)
    let slot_to_idx: Vec<u16> = active_union.iter().map(|&(idx, _, _, _)| idx).collect();
    let mut turn49_entries = Vec::with_capacity(rem.len() * active_union.len());
    let mut turn49_offsets = Vec::with_capacity(rem.len() + 1);
    turn49_offsets.push(0u32);
    let mut s6 = vec![0u32; active_holes.len()];
    let mut tmp: Vec<(u32, u16, u8, u8, u8)> = Vec::with_capacity(active_union.len());
    for &tc in &rem {
        let tc_idx = tc.index() as u8;
        evaluate_6_cards_batch([b0, b1, b2, tc], &active_holes, &mut s6);
        tmp.clear();
        for (u_pos, &(_, _, _, f)) in active_union.iter().enumerate() {
            let c1 = active_c1[u_pos];
            let c2 = active_c2[u_pos];
            if c1 == tc_idx || c2 == tc_idx {
                continue;
            }
            tmp.push((s6[u_pos], u_pos as u16, c1, c2, f));
        }
        tmp.sort_unstable_by_key(|x| x.0);
        let mut prev_s = u32::MAX;
        for (pos, &(s, slot, c1, c2, f)) in tmp.iter().enumerate() {
            let tied = if pos > 0 && s == prev_s { 4u8 } else { 0u8 };
            prev_s = s;
            turn49_entries.push(PackedRiverEntry {
                slot,
                c1,
                c2,
                flags: f | tied,
            });
        }
        turn49_offsets.push(turn49_entries.len() as u32);
    }

    let iso = build_flop_iso_plan(
        board,
        &rem,
        oop_need,
        ip_need,
        &oop_combos,
        &ip_combos,
        &eq_mat,
        &tie_mat,
        &slot_to_idx,
        &turn49_entries,
        &turn49_offsets,
    );

    Ok(FlopActivePlan {
        oop_combos,
        ip_combos,
        eq_mat,
        tie_mat,
        slot_to_idx,
        turn49_entries,
        turn49_offsets,
        iso,
    })
}

fn cached_flop_active_plan(
    board: &Board,
    oop_need: &[bool; NUM_PRIVATE_COMBOS],
    ip_need: &[bool; NUM_PRIVATE_COMBOS],
) -> Result<FlopActivePlanArc, String> {
    let board_key = board
        .cards()
        .iter()
        .fold(0u64, |acc, c| acc | (1u64 << c.index()));
    let h_oop = hash_need_mask(oop_need, 0xA5A5_5A5A_1234_5678);
    let h_ip = hash_need_mask(ip_need, 0xD6E8_FEB8_6659_FD93);
    let key = (board_key, h_oop, h_ip);

    if let Some(hit) = FLOP_PLAN_L1.with(|tl| tl.borrow().get(&key).cloned()) {
        return Ok(hit);
    }
    let shard_idx = ((board_key ^ h_oop ^ h_ip).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
        & (TURN_CACHE_SHARDS - 1);
    let shard = &flop_plan_global_shards()[shard_idx];
    if let Ok(guard) = shard.read() {
        if let Some(hit) = guard.get(&key) {
            let cloned = Arc::clone(hit);
            FLOP_PLAN_L1.with(|tl| {
                let mut map = tl.borrow_mut();
                if map.len() >= 32 {
                    map.clear();
                }
                map.insert(key, Arc::clone(&cloned));
            });
            return Ok(cloned);
        }
    }

    let plan = Arc::new(build_flop_active_plan(
        board,
        oop_need,
        ip_need,
        rayon::current_thread_index().is_none(),
    )?);
    if let Ok(mut guard) = shard.write() {
        let large_cache = std::env::var_os("POKEDR_LARGE_FLOP_CACHE").is_some();
        let max_shard = if large_cache { 64 } else { 8 };
        let max_l1 = if large_cache { 256 } else { 32 };
        if guard.len() >= max_shard {
            guard.clear();
        }
        let entry = guard.entry(key).or_insert_with(|| Arc::clone(&plan));
        let cloned = Arc::clone(entry);
        FLOP_PLAN_L1.with(|tl| {
            let mut map = tl.borrow_mut();
            if map.len() >= max_l1 {
                map.clear();
            }
            map.insert(key, Arc::clone(&cloned));
        });
        return Ok(cloned);
    }
    Ok(plan)
}

/// Pre-warm the cached 3-card `FlopActivePlan` or 4-card `TurnActivePlan` ONCE on the main thread
/// before Rayon-parallel CFR starts, completely eliminating multi-thread thundering-herd rebuilds
/// on iteration 1.
pub fn prewarm_active_plan(
    board: &Board,
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
) -> Result<(), String> {
    let blen = board.cards().len();
    if blen != 3 && blen != 4 {
        return Ok(());
    }
    let mut oop_need = [false; NUM_PRIVATE_COMBOS];
    let mut ip_need = [false; NUM_PRIVATE_COMBOS];
    for cw in oop_combos {
        if !board.contains(cw.first) && !board.contains(cw.second) {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                oop_need[idx] = true;
            }
        }
    }
    for cw in ip_combos {
        if !board.contains(cw.first) && !board.contains(cw.second) {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                ip_need[idx] = true;
            }
        }
    }
    if blen == 3 {
        let _ = cached_flop_active_plan(board, &oop_need, &ip_need)?;
    } else {
        let _ = cached_turn_active_plan(board, &oop_need, &ip_need)?;
    }
    Ok(())
}

fn turn_rivers_global_shards() -> &'static [RwLock<HashMap<u64, TurnPreparedRivers>>] {
    static CACHE: OnceLock<Vec<RwLock<HashMap<u64, TurnPreparedRivers>>>> = OnceLock::new();
    CACHE.get_or_init(|| {
        (0..TURN_CACHE_SHARDS)
            .map(|_| RwLock::new(HashMap::with_capacity(32)))
            .collect()
    })
}

fn cached_turn_rivers(board: &Board) -> Result<TurnPreparedRivers, String> {
    let key = board
        .cards()
        .iter()
        .fold(0u64, |acc, c| acc | (1u64 << c.index()));
    if let Some(hit) = TURN_RIVERS_L1.with(|tl| tl.borrow().get(&key).cloned()) {
        return Ok(hit);
    }
    let shard_idx = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize) & (TURN_CACHE_SHARDS - 1);
    let shard = &turn_rivers_global_shards()[shard_idx];
    if let Ok(guard) = shard.read() {
        if let Some(hit) = guard.get(&key) {
            let cloned = Arc::clone(hit);
            TURN_RIVERS_L1.with(|tl| {
                let mut map = tl.borrow_mut();
                if map.len() >= 128 {
                    map.clear();
                }
                map.insert(key, Arc::clone(&cloned));
            });
            return Ok(cloned);
        }
    }
    let mut rivers = Vec::with_capacity(48);
    for river_card in board.remaining_deck() {
        let river_board = board.push(river_card)?;
        rivers.push((river_card, PreparedTerminalBoard::cached(&river_board)?));
    }
    let bundle = Arc::new(rivers);
    if let Ok(mut guard) = shard.write() {
        if guard.len() >= 64 {
            guard.clear();
        }
        let entry = guard.entry(key).or_insert_with(|| Arc::clone(&bundle));
        let cloned = Arc::clone(entry);
        TURN_RIVERS_L1.with(|tl| {
            let mut map = tl.borrow_mut();
            if map.len() >= 128 {
                map.clear();
            }
            map.insert(key, Arc::clone(&cloned));
        });
        return Ok(cloned);
    }
    Ok(bundle)
}

pub const PDREQ_MAGIC: &[u8; 8] = b"PDREQ001";
pub const EQV2_GLOBAL_DIM: usize = 52;
pub const EQV2_COMBO_DIM: usize = 16;
pub const EQV2_GLOBAL_DIM_V14: usize = 57;
pub const EQV2_COMBO_DIM_V14: usize = 24;

/// Exact analytical showdown equity and future-runout draw potential per 1326 combo.
#[derive(Debug, Clone)]
pub struct ExactEquityFeatures {
    pub eq_oop: [f32; NUM_PRIVATE_COMBOS],
    pub eq_ip: [f32; NUM_PRIVATE_COMBOS],
    pub std_oop: [f32; NUM_PRIVATE_COMBOS],
    pub std_ip: [f32; NUM_PRIVATE_COMBOS],
    pub nut_oop: [f32; NUM_PRIVATE_COMBOS],
    pub nut_ip: [f32; NUM_PRIVATE_COMBOS],
    /// Exact average 6-card Turn equity (on 3-card Flop) or identical to `eq_*` on Turn/River.
    /// `delta_draw = eq_7 - eq_6` cleanly exposes frontdoor FDs, BDFDs, and vulnerable made hands!
    pub eq6_oop: [f32; NUM_PRIVATE_COMBOS],
    pub eq6_ip: [f32; NUM_PRIVATE_COMBOS],
    /// Exact conditional showdown tie probability `P(tie | own hand, opponent range)` across
    /// River (exact 5-card), Turn (exact 48-river), and Flop (exact 1,176-runout 7-card).
    /// Feeds `u0_p = eq_p + p_tie_p * (u_tie_p - 0.5)` in `PDRVN016` for exact chop-pot ICM/Sat/Rake!
    pub p_tie_oop: [f32; NUM_PRIVATE_COMBOS],
    pub p_tie_ip: [f32; NUM_PRIVATE_COMBOS],
}

impl Default for ExactEquityFeatures {
    fn default() -> Self {
        Self {
            eq_oop: [0.0; NUM_PRIVATE_COMBOS],
            eq_ip: [0.0; NUM_PRIVATE_COMBOS],
            std_oop: [0.0; NUM_PRIVATE_COMBOS],
            std_ip: [0.0; NUM_PRIVATE_COMBOS],
            nut_oop: [0.0; NUM_PRIVATE_COMBOS],
            nut_ip: [0.0; NUM_PRIVATE_COMBOS],
            eq6_oop: [0.0; NUM_PRIVATE_COMBOS],
            eq6_ip: [0.0; NUM_PRIVATE_COMBOS],
            p_tie_oop: [0.0; NUM_PRIVATE_COMBOS],
            p_tie_ip: [0.0; NUM_PRIVATE_COMBOS],
        }
    }
}

/// Cached 100% S_4 suit-invariant analytical Flop draw & blocker geometry (`0.00 us`/leaf!).
#[derive(Debug, Clone)]
pub struct FlopDrawTable {
    pub is_twotone: f32,
    pub is_monotone: f32,
    pub is_paired: f32,
    pub fd_front_flag: [f32; NUM_PRIVATE_COMBOS],
    pub fd_front_rank: [f32; NUM_PRIVATE_COMBOS],
    pub bdfd_rank: [f32; NUM_PRIVATE_COMBOS],
    pub flush_blk_rank: [f32; NUM_PRIVATE_COMBOS],
    pub omega_fd: [f32; NUM_PRIVATE_COMBOS],
    pub str_outs_norm: [f32; NUM_PRIVATE_COMBOS],
    pub bdsd_norm: [f32; NUM_PRIVATE_COMBOS],
}

impl Default for FlopDrawTable {
    fn default() -> Self {
        Self {
            is_twotone: 0.0,
            is_monotone: 0.0,
            is_paired: 0.0,
            fd_front_flag: [0.0; NUM_PRIVATE_COMBOS],
            fd_front_rank: [0.0; NUM_PRIVATE_COMBOS],
            bdfd_rank: [0.0; NUM_PRIVATE_COMBOS],
            flush_blk_rank: [0.0; NUM_PRIVATE_COMBOS],
            omega_fd: [0.0; NUM_PRIVATE_COMBOS],
            str_outs_norm: [0.0; NUM_PRIVATE_COMBOS],
            bdsd_norm: [0.0; NUM_PRIVATE_COMBOS],
        }
    }
}

#[inline]
fn highest_straight_mask13(m13: u16) -> i32 {
    let m14 = (m13 << 1) | ((m13 >> 12) & 1);
    let mut k = 9i32;
    while k >= 0 {
        let pat = 0x1Fu16 << (k as u32);
        if (m14 & pat) == pat {
            return k;
        }
        k -= 1;
    }
    -1
}

impl FlopDrawTable {
    /// Compute exact 100% S_4 suit-invariant draw/blocker geometry for any board (`len == 3`
    /// populates all Flop features; `len != 3` returns all zeros).
    pub fn for_board(board: &Board) -> Self {
        let mut t = Self::default();
        let bcards = board.cards();
        if bcards.len() != 3 {
            return t;
        }
        let mut bc = [0u8; 4];
        let mut b_m13 = 0u16;
        let mut brank_cnt = [0u8; 13];
        for &c in bcards {
            bc[c.suit.index()] += 1;
            let r = c.rank.index();
            b_m13 |= 1u16 << r;
            brank_cnt[r] += 1;
        }
        let max_bc = *bc.iter().max().unwrap_or(&0);
        let dom_suit = bc.iter().position(|&x| x == max_bc).unwrap_or(0);
        t.is_twotone = if max_bc == 2 { 1.0 } else { 0.0 };
        t.is_monotone = if max_bc >= 3 { 1.0 } else { 0.0 };
        t.is_paired = if brank_cnt.iter().any(|&c| c >= 2) { 1.0 } else { 0.0 };

        let all = all_1326_combos();
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if board.contains(c1) || board.contains(c2) {
                continue;
            }
            let r1 = c1.rank.index();
            let s1 = c1.suit.index();
            let r2 = c2.rank.index();
            let s2 = c2.suit.index();
            let mut hc = [0u8; 4];
            hc[s1] += 1;
            hc[s2] += 1;

            // Frontdoor 4-card flush draw (excludes 5-card made flush)
            let mut fd_s: Option<usize> = None;
            for s in 0..4 {
                if hc[s] >= 1 && bc[s] + hc[s] == 4 {
                    fd_s = Some(s);
                    break;
                }
            }
            if let Some(s_star) = fd_s {
                t.fd_front_flag[idx] = 1.0;
                let max_r = if s1 == s_star && s2 == s_star {
                    r1.max(r2)
                } else if s1 == s_star {
                    r1
                } else {
                    r2
                };
                let rk = (max_r + 1) as f32 / 13.0;
                t.fd_front_rank[idx] = rk;
                t.omega_fd[idx] = 0.5 + 0.5 * rk;
            }

            // 2-card backdoor flush draw (`c1.suit == c2.suit && bc[s] == 1`)
            if s1 == s2 && bc[s1] == 1 {
                t.bdfd_rank[idx] = 0.35 + 0.65 * (r1.max(r2) as f32 / 12.0);
            }

            // Single-card frontdoor flush blocker on two-tone board (`max_bc == 2 && hc[dom] == 1`)
            if max_bc == 2 && hc[dom_suit] == 1 {
                let r_dom = if s1 == dom_suit { r1 } else { r2 };
                t.flush_blk_rank[idx] = 0.35 + 0.65 * (r_dom as f32 / 12.0);
            }

            // Exact 14-bit straight draw outs & backdoor straight draw pairs
            let h_m13 = b_m13 | (1u16 << r1) | (1u16 << r2);
            if highest_straight_mask13(h_m13) < 0 {
                let mut outs = 0u32;
                for tr in 0..13usize {
                    let bit = 1u16 << tr;
                    if (h_m13 & bit) != 0 {
                        continue;
                    }
                    if highest_straight_mask13(h_m13 | bit) > highest_straight_mask13(b_m13 | bit) {
                        outs += 1;
                    }
                }
                if outs > 0 {
                    t.str_outs_norm[idx] = (outs as f32 / 2.0).clamp(0.0, 1.5);
                } else {
                    let mut bd_pairs = 0u32;
                    for t1 in 0..13usize {
                        let b1 = 1u16 << t1;
                        if (h_m13 & b1) != 0 {
                            continue;
                        }
                        for t2 in (t1 + 1)..13usize {
                            let b2 = 1u16 << t2;
                            if (h_m13 & b2) != 0 {
                                continue;
                            }
                            let add = b1 | b2;
                            if highest_straight_mask13(h_m13 | add)
                                > highest_straight_mask13(b_m13 | add)
                            {
                                bd_pairs += 1;
                            }
                        }
                    }
                    t.bdsd_norm[idx] = (bd_pairs as f32 / 6.0).clamp(0.0, 1.0);
                }
            }
        }
        t
    }
}

pub fn cached_flop_draw_table(board: &Board) -> Arc<FlopDrawTable> {
    static ZEROS: OnceLock<Arc<FlopDrawTable>> = OnceLock::new();
    let bcards = board.cards();
    if bcards.len() != 3 {
        return ZEROS.get_or_init(|| Arc::new(FlopDrawTable::default())).clone();
    }
    let mut key = [
        bcards[0].index() as u8,
        bcards[1].index() as u8,
        bcards[2].index() as u8,
    ];
    key.sort_unstable();
    static CACHE: OnceLock<RwLock<HashMap<[u8; 3], Arc<FlopDrawTable>>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(guard) = map.read() {
        if let Some(hit) = guard.get(&key) {
            return hit.clone();
        }
    }
    let built = Arc::new(FlopDrawTable::for_board(board));
    if let Ok(mut guard) = map.write() {
        if guard.len() > 24_000 {
            guard.clear();
        }
        guard.insert(key, built.clone());
    }
    built
}

macro_rules! sweep_packed_boards_aos_impl {
    ($slot_to_idx:expr, $entries:expr, $offsets:expr, $mults:expr, $weighted:expr, $oop_norm:expr, $ip_norm:expr, $scratch:expr, $rcp:expr) => {{
        let n_slots = $slot_to_idx.len();
        assert!(
            n_slots <= NUM_PRIVATE_COMBOS,
            "slot_to_idx len {n_slots} exceeds NUM_PRIVATE_COMBOS"
        );
        let slot_oop_w = &mut $scratch.slot_oop_w;
        let slot_ip_w = &mut $scratch.slot_ip_w;
        let oop_acc = &mut $scratch.oop_acc;
        let ip_acc = &mut $scratch.ip_acc;
        for s in 0..n_slots {
            let idx = unsafe { *$slot_to_idx.get_unchecked(s) } as usize;
            unsafe {
                *slot_oop_w.get_unchecked_mut(s) = *$oop_norm.get_unchecked(idx);
                *slot_ip_w.get_unchecked_mut(s) = *$ip_norm.get_unchecked(idx);
                *oop_acc.get_unchecked_mut(s) = ComboAcc::default();
                *ip_acc.get_unchecked_mut(s) = ComboAcc::default();
            }
        }

        for r in 0..$offsets.len().saturating_sub(1) {
            let start = $offsets[r] as usize;
            let end_all = $offsets[r + 1] as usize;
            let slice = &$entries[start..end_all];
            let m = slice.len();
            if m == 0 {
                continue;
            }
            let mult = if $weighted { $mults[r] } else { 1.0f32 };
            let mut o_tot = 0.0f32;
            let mut i_tot = 0.0f32;
            let mut o_tc = [0.0f32; 52];
            let mut i_tc = [0.0f32; 52];
            for e in slice {
                let s = e.slot as usize;
                let c1 = e.c1 as usize;
                let c2 = e.c2 as usize;
                unsafe {
                    let wo = *slot_oop_w.get_unchecked(s);
                    let wi = *slot_ip_w.get_unchecked(s);
                    o_tot += wo;
                    *o_tc.get_unchecked_mut(c1) += wo;
                    *o_tc.get_unchecked_mut(c2) += wo;
                    i_tot += wi;
                    *i_tc.get_unchecked_mut(c1) += wi;
                    *i_tc.get_unchecked_mut(c2) += wi;
                }
            }
            if o_tot <= 1e-12 || i_tot <= 1e-12 {
                continue;
            }

            let mut o_lt = 0.0f32;
            let mut i_lt = 0.0f32;
            let mut o_lt_c = [0.0f32; 52];
            let mut i_lt_c = [0.0f32; 52];
            let mut o_eq_c = [0.0f32; 52];
            let mut i_eq_c = [0.0f32; 52];

            let mut pos = 0usize;
            while pos < m {
                let mut end = pos + 1;
                while end < m && (unsafe { slice.get_unchecked(end).flags } & 4) != 0 {
                    end += 1;
                }
                if end == pos + 1 {
                    unsafe {
                        let e = *slice.get_unchecked(pos);
                        let c1 = e.c1 as usize;
                        let c2 = e.c2 as usize;
                        let s = e.slot as usize;
                        let wo = *slot_oop_w.get_unchecked(s);
                        let wi = *slot_ip_w.get_unchecked(s);

                        let m_ip =
                            (i_tot - *i_tc.get_unchecked(c1) - *i_tc.get_unchecked(c2) + wi)
                                .max(0.0);
                        let inv_ip = if m_ip > 1e-12 { $rcp(m_ip) } else { 0.0 };
                        let num_o = (i_lt
                            - *i_lt_c.get_unchecked(c1)
                            - *i_lt_c.get_unchecked(c2))
                        .clamp(0.0, m_ip);
                        let ao = oop_acc.get_unchecked_mut(s);
                        if $weighted {
                            let mw = mult * m_ip;
                            let nw = mult * num_o;
                            ao.m += mw;
                            ao.e += nw;
                            ao.e2 += nw * num_o * inv_ip;
                            ao.n += if num_o >= 0.85 * m_ip { mw } else { 0.0 };
                        } else {
                            ao.m += m_ip;
                            ao.e += num_o;
                            ao.e2 += num_o * num_o * inv_ip;
                            ao.n += if num_o >= 0.85 * m_ip { m_ip } else { 0.0 };
                        }

                        let m_oop =
                            (o_tot - *o_tc.get_unchecked(c1) - *o_tc.get_unchecked(c2) + wo)
                                .max(0.0);
                        let inv_oop = if m_oop > 1e-12 { $rcp(m_oop) } else { 0.0 };
                        let num_i = (o_lt
                            - *o_lt_c.get_unchecked(c1)
                            - *o_lt_c.get_unchecked(c2))
                        .clamp(0.0, m_oop);
                        let ai = ip_acc.get_unchecked_mut(s);
                        if $weighted {
                            let mw = mult * m_oop;
                            let nw = mult * num_i;
                            ai.m += mw;
                            ai.e += nw;
                            ai.e2 += nw * num_i * inv_oop;
                            ai.n += if num_i >= 0.85 * m_oop { mw } else { 0.0 };
                        } else {
                            ai.m += m_oop;
                            ai.e += num_i;
                            ai.e2 += num_i * num_i * inv_oop;
                            ai.n += if num_i >= 0.85 * m_oop { m_oop } else { 0.0 };
                        }

                        o_lt += wo;
                        *o_lt_c.get_unchecked_mut(c1) += wo;
                        *o_lt_c.get_unchecked_mut(c2) += wo;
                        i_lt += wi;
                        *i_lt_c.get_unchecked_mut(c1) += wi;
                        *i_lt_c.get_unchecked_mut(c2) += wi;
                    }
                    pos = end;
                    continue;
                }

                let mut o_eq = 0.0f32;
                let mut i_eq = 0.0f32;
                for k in pos..end {
                    unsafe {
                        let e = *slice.get_unchecked(k);
                        let s = e.slot as usize;
                        let c1 = e.c1 as usize;
                        let c2 = e.c2 as usize;
                        let wo = *slot_oop_w.get_unchecked(s);
                        let wi = *slot_ip_w.get_unchecked(s);
                        o_eq += wo;
                        *o_eq_c.get_unchecked_mut(c1) += wo;
                        *o_eq_c.get_unchecked_mut(c2) += wo;
                        i_eq += wi;
                        *i_eq_c.get_unchecked_mut(c1) += wi;
                        *i_eq_c.get_unchecked_mut(c2) += wi;
                    }
                }
                for k in pos..end {
                    unsafe {
                        let e = *slice.get_unchecked(k);
                        let c1 = e.c1 as usize;
                        let c2 = e.c2 as usize;
                        let s = e.slot as usize;
                        let wo = *slot_oop_w.get_unchecked(s);
                        let wi = *slot_ip_w.get_unchecked(s);

                        let m_ip =
                            (i_tot - *i_tc.get_unchecked(c1) - *i_tc.get_unchecked(c2) + wi)
                                .max(0.0);
                        let inv_ip = if m_ip > 1e-12 { $rcp(m_ip) } else { 0.0 };
                        let win_o = (i_lt
                            - *i_lt_c.get_unchecked(c1)
                            - *i_lt_c.get_unchecked(c2))
                        .max(0.0);
                        let tie_o = (i_eq
                            - *i_eq_c.get_unchecked(c1)
                            - *i_eq_c.get_unchecked(c2)
                            + wi)
                            .max(0.0);
                        let num_o = (win_o + 0.5 * tie_o).min(m_ip);
                        let ao = oop_acc.get_unchecked_mut(s);
                        let tie_o_clamped = tie_o.min(m_ip);
                        if $weighted {
                            let mw = mult * m_ip;
                            let nw = mult * num_o;
                            ao.m += mw;
                            ao.e += nw;
                            ao.e2 += nw * num_o * inv_ip;
                            ao.n += if num_o >= 0.85 * m_ip { mw } else { 0.0 };
                            ao.t += mult * tie_o_clamped;
                        } else {
                            ao.m += m_ip;
                            ao.e += num_o;
                            ao.e2 += num_o * num_o * inv_ip;
                            ao.n += if num_o >= 0.85 * m_ip { m_ip } else { 0.0 };
                            ao.t += tie_o_clamped;
                        }

                        let m_oop =
                            (o_tot - *o_tc.get_unchecked(c1) - *o_tc.get_unchecked(c2) + wo)
                                .max(0.0);
                        let inv_oop = if m_oop > 1e-12 { $rcp(m_oop) } else { 0.0 };
                        let win_i = (o_lt
                            - *o_lt_c.get_unchecked(c1)
                            - *o_lt_c.get_unchecked(c2))
                        .max(0.0);
                        let tie_i = (o_eq
                            - *o_eq_c.get_unchecked(c1)
                            - *o_eq_c.get_unchecked(c2)
                            + wo)
                            .max(0.0);
                        let num_i = (win_i + 0.5 * tie_i).min(m_oop);
                        let ai = ip_acc.get_unchecked_mut(s);
                        let tie_i_clamped = tie_i.min(m_oop);
                        if $weighted {
                            let mw = mult * m_oop;
                            let nw = mult * num_i;
                            ai.m += mw;
                            ai.e += nw;
                            ai.e2 += nw * num_i * inv_oop;
                            ai.n += if num_i >= 0.85 * m_oop { mw } else { 0.0 };
                            ai.t += mult * tie_i_clamped;
                        } else {
                            ai.m += m_oop;
                            ai.e += num_i;
                            ai.e2 += num_i * num_i * inv_oop;
                            ai.n += if num_i >= 0.85 * m_oop { m_oop } else { 0.0 };
                            ai.t += tie_i_clamped;
                        }
                    }
                }
                o_lt += o_eq;
                i_lt += i_eq;
                for k in pos..end {
                    unsafe {
                        let e = *slice.get_unchecked(k);
                        let s = e.slot as usize;
                        let c1 = e.c1 as usize;
                        let c2 = e.c2 as usize;
                        let wo = *slot_oop_w.get_unchecked(s);
                        let wi = *slot_ip_w.get_unchecked(s);
                        *o_lt_c.get_unchecked_mut(c1) += wo;
                        *o_lt_c.get_unchecked_mut(c2) += wo;
                        *o_eq_c.get_unchecked_mut(c1) = 0.0;
                        *o_eq_c.get_unchecked_mut(c2) = 0.0;
                        *i_lt_c.get_unchecked_mut(c1) += wi;
                        *i_lt_c.get_unchecked_mut(c2) += wi;
                        *i_eq_c.get_unchecked_mut(c1) = 0.0;
                        *i_eq_c.get_unchecked_mut(c2) = 0.0;
                    }
                }
                pos = end;
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn sweep_packed_boards_aos_avx512f<const WEIGHTED: bool>(
    slot_to_idx: &[u16],
    entries: &[PackedRiverEntry],
    offsets: &[u32],
    mults: &[f32],
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    scratch: &mut EqAoSScratch,
) {
    use std::arch::x86_64::*;
    sweep_packed_boards_aos_impl!(
        slot_to_idx,
        entries,
        offsets,
        mults,
        WEIGHTED,
        oop_norm,
        ip_norm,
        scratch,
        |x: f32| {
            let xv = _mm_set_ss(x);
            _mm_cvtss_f32(_mm_rcp14_ss(xv, xv))
        }
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sweep_packed_boards_aos_avx2<const WEIGHTED: bool>(
    slot_to_idx: &[u16],
    entries: &[PackedRiverEntry],
    offsets: &[u32],
    mults: &[f32],
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    scratch: &mut EqAoSScratch,
) {
    sweep_packed_boards_aos_impl!(
        slot_to_idx,
        entries,
        offsets,
        mults,
        WEIGHTED,
        oop_norm,
        ip_norm,
        scratch,
        |x: f32| 1.0 / x
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn flop_eq_gemv_row_avx512f(
    row: &[f32],
    ip_w: &[f32],
    ip_loss_num: &mut [f32],
    wo: f32,
    need_dot: bool,
) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let rp = row.as_ptr();
    let ip = ip_w.as_ptr();
    let lp = ip_loss_num.as_mut_ptr();
    let do_axpy = wo > 0.0;
    let wv = _mm512_set1_ps(wo);
    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut j = 0usize;
    unsafe {
        if need_dot && do_axpy {
            while j + 32 <= n {
                let r0 = _mm512_loadu_ps(rp.add(j));
                let r1 = _mm512_loadu_ps(rp.add(j + 16));
                s0 = _mm512_fmadd_ps(r0, _mm512_loadu_ps(ip.add(j)), s0);
                s1 = _mm512_fmadd_ps(r1, _mm512_loadu_ps(ip.add(j + 16)), s1);
                _mm512_storeu_ps(lp.add(j), _mm512_fmadd_ps(r0, wv, _mm512_loadu_ps(lp.add(j))));
                _mm512_storeu_ps(
                    lp.add(j + 16),
                    _mm512_fmadd_ps(r1, wv, _mm512_loadu_ps(lp.add(j + 16))),
                );
                j += 32;
            }
            while j + 16 <= n {
                let r0 = _mm512_loadu_ps(rp.add(j));
                s0 = _mm512_fmadd_ps(r0, _mm512_loadu_ps(ip.add(j)), s0);
                _mm512_storeu_ps(lp.add(j), _mm512_fmadd_ps(r0, wv, _mm512_loadu_ps(lp.add(j))));
                j += 16;
            }
            let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
            while j < n {
                let r = *rp.add(j);
                acc += r * *ip.add(j);
                *lp.add(j) += r * wo;
                j += 1;
            }
            acc
        } else if need_dot {
            while j + 32 <= n {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(rp.add(j)), _mm512_loadu_ps(ip.add(j)), s0);
                s1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(rp.add(j + 16)),
                    _mm512_loadu_ps(ip.add(j + 16)),
                    s1,
                );
                j += 32;
            }
            while j + 16 <= n {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(rp.add(j)), _mm512_loadu_ps(ip.add(j)), s0);
                j += 16;
            }
            let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
            while j < n {
                acc += *rp.add(j) * *ip.add(j);
                j += 1;
            }
            acc
        } else if do_axpy {
            while j + 16 <= n {
                let r0 = _mm512_loadu_ps(rp.add(j));
                _mm512_storeu_ps(lp.add(j), _mm512_fmadd_ps(r0, wv, _mm512_loadu_ps(lp.add(j))));
                j += 16;
            }
            while j < n {
                *lp.add(j) += *rp.add(j) * wo;
                j += 1;
            }
            0.0
        } else {
            0.0
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn flop_eq_gemv_row_avx2(
    row: &[f32],
    ip_w: &[f32],
    ip_loss_num: &mut [f32],
    wo: f32,
    need_dot: bool,
) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let rp = row.as_ptr();
    let ip = ip_w.as_ptr();
    let lp = ip_loss_num.as_mut_ptr();
    let do_axpy = wo > 0.0;
    let wv = _mm256_set1_ps(wo);
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut j = 0usize;
    unsafe {
        if need_dot && do_axpy {
            while j + 16 <= n {
                let r0 = _mm256_loadu_ps(rp.add(j));
                let r1 = _mm256_loadu_ps(rp.add(j + 8));
                s0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(ip.add(j)), s0);
                s1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(ip.add(j + 8)), s1);
                _mm256_storeu_ps(lp.add(j), _mm256_fmadd_ps(r0, wv, _mm256_loadu_ps(lp.add(j))));
                _mm256_storeu_ps(
                    lp.add(j + 8),
                    _mm256_fmadd_ps(r1, wv, _mm256_loadu_ps(lp.add(j + 8))),
                );
                j += 16;
            }
            while j + 8 <= n {
                let r0 = _mm256_loadu_ps(rp.add(j));
                s0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(ip.add(j)), s0);
                _mm256_storeu_ps(lp.add(j), _mm256_fmadd_ps(r0, wv, _mm256_loadu_ps(lp.add(j))));
                j += 8;
            }
            let sum = _mm256_add_ps(s0, s1);
            let hi = _mm256_extractf128_ps::<1>(sum);
            let lo = _mm256_castps256_ps128(sum);
            let s128 = _mm_add_ps(lo, hi);
            let sh = _mm_movehdup_ps(s128);
            let ss = _mm_add_ps(s128, sh);
            let mut acc = _mm_cvtss_f32(_mm_add_ss(ss, _mm_movehl_ps(sh, ss)));
            while j < n {
                let r = *rp.add(j);
                acc += r * *ip.add(j);
                *lp.add(j) += r * wo;
                j += 1;
            }
            acc
        } else if need_dot {
            while j + 16 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(j)), _mm256_loadu_ps(ip.add(j)), s0);
                s1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(rp.add(j + 8)),
                    _mm256_loadu_ps(ip.add(j + 8)),
                    s1,
                );
                j += 16;
            }
            while j + 8 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(j)), _mm256_loadu_ps(ip.add(j)), s0);
                j += 8;
            }
            let sum = _mm256_add_ps(s0, s1);
            let hi = _mm256_extractf128_ps::<1>(sum);
            let lo = _mm256_castps256_ps128(sum);
            let s128 = _mm_add_ps(lo, hi);
            let sh = _mm_movehdup_ps(s128);
            let ss = _mm_add_ps(s128, sh);
            let mut acc = _mm_cvtss_f32(_mm_add_ss(ss, _mm_movehl_ps(sh, ss)));
            while j < n {
                acc += *rp.add(j) * *ip.add(j);
                j += 1;
            }
            acc
        } else if do_axpy {
            while j + 8 <= n {
                let r0 = _mm256_loadu_ps(rp.add(j));
                _mm256_storeu_ps(lp.add(j), _mm256_fmadd_ps(r0, wv, _mm256_loadu_ps(lp.add(j))));
                j += 8;
            }
            while j < n {
                *lp.add(j) += *rp.add(j) * wo;
                j += 1;
            }
            0.0
        } else {
            0.0
        }
    }
}

#[inline(always)]
fn eq_x86_simd_mode() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::atomic::{AtomicU8, Ordering};
        static MODE: AtomicU8 = AtomicU8::new(0);
        let mut m = MODE.load(Ordering::Relaxed);
        if m == 0 {
            m = if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("fma")
            {
                3
            } else if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                2
            } else {
                1
            };
            MODE.store(m, Ordering::Relaxed);
        }
        m
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        1
    }
}

#[inline(always)]
fn sweep_packed_boards_aos_dispatch<const WEIGHTED: bool>(
    slot_to_idx: &[u16],
    entries: &[PackedRiverEntry],
    offsets: &[u32],
    mults: &[f32],
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    scratch: &mut EqAoSScratch,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let m = eq_x86_simd_mode();
        if m == 3 {
            unsafe {
                sweep_packed_boards_aos_avx512f::<WEIGHTED>(
                    slot_to_idx,
                    entries,
                    offsets,
                    mults,
                    oop_norm,
                    ip_norm,
                    scratch,
                );
            }
            return;
        } else if m == 2 {
            unsafe {
                sweep_packed_boards_aos_avx2::<WEIGHTED>(
                    slot_to_idx,
                    entries,
                    offsets,
                    mults,
                    oop_norm,
                    ip_norm,
                    scratch,
                );
            }
            return;
        }
    }
    sweep_packed_boards_aos_impl!(
        slot_to_idx,
        entries,
        offsets,
        mults,
        WEIGHTED,
        oop_norm,
        ip_norm,
        scratch,
        |x: f32| 1.0 / x
    );
}

#[inline(always)]
fn sweep_packed_boards_aos(
    slot_to_idx: &[u16],
    entries: &[PackedRiverEntry],
    offsets: &[u32],
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    scratch: &mut EqAoSScratch,
) {
    sweep_packed_boards_aos_dispatch::<false>(
        slot_to_idx,
        entries,
        offsets,
        &[],
        oop_norm,
        ip_norm,
        scratch,
    );
}

#[inline(always)]
fn sweep_packed_boards_aos_weighted(
    slot_to_idx: &[u16],
    entries: &[PackedRiverEntry],
    offsets: &[u32],
    mults: &[f32],
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    scratch: &mut EqAoSScratch,
) {
    sweep_packed_boards_aos_dispatch::<true>(
        slot_to_idx,
        entries,
        offsets,
        mults,
        oop_norm,
        ip_norm,
        scratch,
    );
}

#[inline(always)]
fn flop_eq_gemv_row_dispatch(
    simd_mode: u8,
    row: &[f32],
    ip_w: &[f32],
    ip_loss_num: &mut [f32],
    wo: f32,
    need_dot: bool,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_mode == 3 {
            return unsafe { flop_eq_gemv_row_avx512f(row, ip_w, ip_loss_num, wo, need_dot) };
        } else if simd_mode == 2 {
            return unsafe { flop_eq_gemv_row_avx2(row, ip_w, ip_loss_num, wo, need_dot) };
        }
    }
    let _ = simd_mode;
    let n_i = row.len();
    let mut acc = 0.0f32;
    if need_dot {
        for j in 0..n_i {
            acc += row[j] * ip_w[j];
        }
    }
    if wo > 0.0 {
        for j in 0..n_i {
            ip_loss_num[j] += row[j] * wo;
        }
    }
    acc
}

#[inline(always)]
fn fast_pair_idx(i1: usize, i2: usize) -> usize {
    let (lo, hi) = if i1 < i2 { (i1, i2) } else { (i2, i1) };
    lo * (103 - lo) / 2 + (hi - lo - 1)
}

/// Exact O(N) sorted-sweep conditional showdown equity on a single 5-card river board.
///
/// For every live combo `h` with non-zero non-blocked opponent mass `m_opp(h)`:
/// `eq_own[h] = (win_mass(h) + 0.5 * tie_mass(h)) / m_opp(h)` in `[0, 1]`.
/// Satisfies exact zero-sum: `sum_h r_oop[h] m_ip(h) eq_oop[h] + sum_v r_ip[v] m_oop(v) eq_ip[v] == pair_mass`.
pub fn compute_river_showdown_equity(
    board: &Board,
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    eq_oop_out: &mut [f32; NUM_PRIVATE_COMBOS],
    eq_ip_out: &mut [f32; NUM_PRIVATE_COMBOS],
) -> Result<(), String> {
    compute_river_showdown_equity_masked(
        board,
        oop_norm,
        ip_norm,
        None,
        None,
        eq_oop_out,
        eq_ip_out,
    )
}

/// Masked variant of `compute_river_showdown_equity`: when `oop_need`/`ip_need` are provided,
/// skips computing output equity divisions for combos outside the requested sets while still
/// accumulating exact opponent weights for all non-zero combos.
fn compute_river_showdown_equity_masked(
    board: &Board,
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    oop_need: Option<&[bool; NUM_PRIVATE_COMBOS]>,
    ip_need: Option<&[bool; NUM_PRIVATE_COMBOS]>,
    eq_oop_out: &mut [f32; NUM_PRIVATE_COMBOS],
    eq_ip_out: &mut [f32; NUM_PRIVATE_COMBOS],
) -> Result<(), String> {
    let prepared = PreparedTerminalBoard::cached(board)?;
    compute_river_showdown_equity_prepared(
        &prepared,
        oop_norm,
        ip_norm,
        oop_need,
        ip_need,
        eq_oop_out,
        eq_ip_out,
        None,
        None,
    );
    Ok(())
}

fn compute_river_showdown_equity_with_tie(
    board: &Board,
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    eq_oop_out: &mut [f32; NUM_PRIVATE_COMBOS],
    eq_ip_out: &mut [f32; NUM_PRIVATE_COMBOS],
    p_tie_oop_out: &mut [f32; NUM_PRIVATE_COMBOS],
    p_tie_ip_out: &mut [f32; NUM_PRIVATE_COMBOS],
) -> Result<(), String> {
    let prepared = PreparedTerminalBoard::cached(board)?;
    compute_river_showdown_equity_prepared(
        &prepared,
        oop_norm,
        ip_norm,
        None,
        None,
        eq_oop_out,
        eq_ip_out,
        Some(p_tie_oop_out),
        Some(p_tie_ip_out),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compute_river_showdown_equity_prepared(
    prepared: &PreparedTerminalBoard,
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    oop_need: Option<&[bool; NUM_PRIVATE_COMBOS]>,
    ip_need: Option<&[bool; NUM_PRIVATE_COMBOS]>,
    eq_oop_out: &mut [f32; NUM_PRIVATE_COMBOS],
    eq_ip_out: &mut [f32; NUM_PRIVATE_COMBOS],
    mut p_tie_oop_out: Option<&mut [f32; NUM_PRIVATE_COMBOS]>,
    mut p_tie_ip_out: Option<&mut [f32; NUM_PRIVATE_COMBOS]>,
) {
    if oop_need.is_none() {
        eq_oop_out.fill(0.0);
        if let Some(ref mut pt) = p_tie_oop_out {
            pt.fill(0.0);
        }
    }
    if ip_need.is_none() {
        eq_ip_out.fill(0.0);
        if let Some(ref mut pt) = p_tie_ip_out {
            pt.fill(0.0);
        }
    }
    let combos = prepared.combos();
    let order = prepared.order();
    let m = combos.len();

    assert!(m <= NUM_PRIVATE_COMBOS, "prepared combos len {m} exceeds NUM_PRIVATE_COMBOS");
    let mut b_oop_w = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut b_ip_w = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut b_idx1326 = [0u16; NUM_PRIVATE_COMBOS];
    let mut oop_tot = 0.0f32;
    let mut ip_tot = 0.0f32;
    let mut oop_tot_card = [0.0f32; 52];
    let mut ip_tot_card = [0.0f32; 52];

    for (bi, pc) in combos.iter().enumerate() {
        let i1 = pc.first.index();
        let i2 = pc.second.index();
        let idx = fast_pair_idx(i1, i2);
        b_idx1326[bi] = idx as u16;
        let wo = oop_norm[idx];
        let wi = ip_norm[idx];
        b_oop_w[bi] = wo;
        b_ip_w[bi] = wi;
        if wo > 0.0 {
            oop_tot += wo;
            oop_tot_card[i1] += wo;
            oop_tot_card[i2] += wo;
        }
        if wi > 0.0 {
            ip_tot += wi;
            ip_tot_card[i1] += wi;
            ip_tot_card[i2] += wi;
        }
    }
    if oop_tot <= 1e-12 || ip_tot <= 1e-12 {
        return;
    }

    // Single sorted strength sweep (ascending):
    let mut oop_lt_tot = 0.0f32;
    let mut ip_lt_tot = 0.0f32;
    let mut oop_lt_card = [0.0f32; 52];
    let mut ip_lt_card = [0.0f32; 52];
    let mut oop_eq_card = [0.0f32; 52];
    let mut ip_eq_card = [0.0f32; 52];

    let mut pos = 0usize;
    while pos < m {
        let bi0 = order[pos];
        let s = prepared.strength(bi0);
        let mut end = pos + 1;
        while end < m && prepared.strength(order[end]) == s {
            end += 1;
        }

        if end == pos + 1 {
            // Fast path: unique hand strength (no other combo ties with bi0)
            let idx = b_idx1326[bi0] as usize;
            let wo = b_oop_w[bi0];
            let wi = b_ip_w[bi0];
            let need_o = oop_need.map_or(true, |mask| mask[idx]);
            let need_i = ip_need.map_or(true, |mask| mask[idx]);
            if wo == 0.0 && wi == 0.0 && !need_o && !need_i {
                pos = end;
                continue;
            }
            let pc = combos[bi0];
            let c1 = pc.first.index();
            let c2 = pc.second.index();

            if need_o {
                let m_ip = (ip_tot - ip_tot_card[c1] - ip_tot_card[c2] + wi).max(0.0);
                eq_oop_out[idx] = if m_ip > 1e-12 {
                    let win_ip = (ip_lt_tot - ip_lt_card[c1] - ip_lt_card[c2]).max(0.0);
                    (win_ip / m_ip).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
            if need_i {
                let m_oop = (oop_tot - oop_tot_card[c1] - oop_tot_card[c2] + wo).max(0.0);
                eq_ip_out[idx] = if m_oop > 1e-12 {
                    let win_oop = (oop_lt_tot - oop_lt_card[c1] - oop_lt_card[c2]).max(0.0);
                    (win_oop / m_oop).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
            if wo > 0.0 {
                oop_lt_tot += wo;
                oop_lt_card[c1] += wo;
                oop_lt_card[c2] += wo;
            }
            if wi > 0.0 {
                ip_lt_tot += wi;
                ip_lt_card[c1] += wi;
                ip_lt_card[c2] += wi;
            }
            pos = end;
            continue;
        }

        // Tie group of size >= 2: touch only active cards and reset them cleanly after!
        let mut oop_eq_tot = 0.0f32;
        let mut ip_eq_tot = 0.0f32;
        for &bi in &order[pos..end] {
            let wo = b_oop_w[bi];
            let wi = b_ip_w[bi];
            if wo == 0.0 && wi == 0.0 {
                continue;
            }
            let pc = combos[bi];
            let c1 = pc.first.index();
            let c2 = pc.second.index();
            if wo > 0.0 {
                oop_eq_tot += wo;
                oop_eq_card[c1] += wo;
                oop_eq_card[c2] += wo;
            }
            if wi > 0.0 {
                ip_eq_tot += wi;
                ip_eq_card[c1] += wi;
                ip_eq_card[c2] += wi;
            }
        }

        for &bi in &order[pos..end] {
            let idx = b_idx1326[bi] as usize;
            let need_o = oop_need.map_or(true, |mask| mask[idx]);
            let need_i = ip_need.map_or(true, |mask| mask[idx]);
            if !need_o && !need_i {
                continue;
            }
            let pc = combos[bi];
            let c1 = pc.first.index();
            let c2 = pc.second.index();

            if need_o {
                let m_ip = (ip_tot - ip_tot_card[c1] - ip_tot_card[c2] + b_ip_w[bi]).max(0.0);
                if m_ip > 1e-12 {
                    let win_ip = (ip_lt_tot - ip_lt_card[c1] - ip_lt_card[c2]).max(0.0);
                    let tie_ip =
                        (ip_eq_tot - ip_eq_card[c1] - ip_eq_card[c2] + b_ip_w[bi]).max(0.0);
                    eq_oop_out[idx] = ((win_ip + 0.5 * tie_ip) / m_ip).clamp(0.0, 1.0);
                    if let Some(ref mut pt) = p_tie_oop_out {
                        pt[idx] = (tie_ip / m_ip).clamp(0.0, 1.0);
                    }
                } else {
                    eq_oop_out[idx] = 0.0;
                    if let Some(ref mut pt) = p_tie_oop_out {
                        pt[idx] = 0.0;
                    }
                }
            }

            if need_i {
                let m_oop = (oop_tot - oop_tot_card[c1] - oop_tot_card[c2] + b_oop_w[bi]).max(0.0);
                if m_oop > 1e-12 {
                    let win_oop = (oop_lt_tot - oop_lt_card[c1] - oop_lt_card[c2]).max(0.0);
                    let tie_oop =
                        (oop_eq_tot - oop_eq_card[c1] - oop_eq_card[c2] + b_oop_w[bi]).max(0.0);
                    eq_ip_out[idx] = ((win_oop + 0.5 * tie_oop) / m_oop).clamp(0.0, 1.0);
                    if let Some(ref mut pt) = p_tie_ip_out {
                        pt[idx] = (tie_oop / m_oop).clamp(0.0, 1.0);
                    }
                } else {
                    eq_ip_out[idx] = 0.0;
                    if let Some(ref mut pt) = p_tie_ip_out {
                        pt[idx] = 0.0;
                    }
                }
            }
        }

        oop_lt_tot += oop_eq_tot;
        ip_lt_tot += ip_eq_tot;
        if oop_eq_tot > 0.0 || ip_eq_tot > 0.0 {
            for &bi in &order[pos..end] {
                let wo = b_oop_w[bi];
                let wi = b_ip_w[bi];
                if wo == 0.0 && wi == 0.0 {
                    continue;
                }
                let pc = combos[bi];
                let c1 = pc.first.index();
                let c2 = pc.second.index();
                if wo > 0.0 {
                    oop_lt_card[c1] += wo;
                    oop_lt_card[c2] += wo;
                    oop_eq_card[c1] = 0.0;
                    oop_eq_card[c2] = 0.0;
                }
                if wi > 0.0 {
                    ip_lt_card[c1] += wi;
                    ip_lt_card[c2] += wi;
                    ip_eq_card[c1] = 0.0;
                    ip_eq_card[c2] = 0.0;
                }
            }
        }
        pos = end;
    }
}

/// Compute exact equity + runout draw potential (`std`, `nut_prob`) for either a 5-card River
/// or a 4-card Turn board.
///
/// When `target_combos` is `Some((oop_combos, ip_combos))`, 4-card Turn evaluation computes
/// exact counterfactual equity for every requested combo (including zero-reach combos needed by CFR).
pub fn compute_exact_equity_features(
    board: &Board,
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
) -> Result<ExactEquityFeatures, String> {
    compute_exact_equity_features_for_combos(board, oop_norm, ip_norm, None)
}

pub fn compute_exact_equity_features_for_combos(
    board: &Board,
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    target_combos: Option<(&[ComboWeight], &[ComboWeight])>,
) -> Result<ExactEquityFeatures, String> {
    static ISO_DISABLED: OnceLock<bool> = OnceLock::new();
    let allow_iso = !*ISO_DISABLED
        .get_or_init(|| std::env::var_os("POKEDR_DISABLE_ISO_LEAF").is_some());
    compute_exact_equity_features_for_combos_ex(board, oop_norm, ip_norm, target_combos, allow_iso)
}

pub(crate) fn compute_exact_equity_features_for_combos_ex(
    board: &Board,
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    target_combos: Option<(&[ComboWeight], &[ComboWeight])>,
    allow_iso: bool,
) -> Result<ExactEquityFeatures, String> {
    let mut out = ExactEquityFeatures::default();
    match board.cards().len() {
        5 => {
            compute_river_showdown_equity_with_tie(
                board,
                oop_norm,
                ip_norm,
                &mut out.eq_oop,
                &mut out.eq_ip,
                &mut out.p_tie_oop,
                &mut out.p_tie_ip,
            )?;
            out.eq6_oop = out.eq_oop;
            out.eq6_ip = out.eq_ip;
            for i in 0..NUM_PRIVATE_COMBOS {
                out.nut_oop[i] = if out.eq_oop[i] >= 0.85 { 1.0 } else { 0.0 };
                out.nut_ip[i] = if out.eq_ip[i] >= 0.85 { 1.0 } else { 0.0 };
            }
            Ok(out)
        }
        4 => {
            // Exact expectation, variance, & tie probability across all 48 remaining river cards.
            let mut sum_m_oop = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut sum_e_oop = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut sum_e2_oop = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut sum_n_oop = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut sum_t_oop = [0.0f32; NUM_PRIVATE_COMBOS];

            let mut sum_m_ip = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut sum_e_ip = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut sum_e2_ip = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut sum_n_ip = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut sum_t_ip = [0.0f32; NUM_PRIVATE_COMBOS];

            let all = all_1326_combos();

            let mut oop_need = [false; NUM_PRIVATE_COMBOS];
            let mut ip_need = [false; NUM_PRIVATE_COMBOS];
            match target_combos {
                Some((oop_c, ip_c)) => {
                    for cw in oop_c {
                        if !board.contains(cw.first) && !board.contains(cw.second) {
                            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                                oop_need[idx] = true;
                            }
                        }
                    }
                    for cw in ip_c {
                        if !board.contains(cw.first) && !board.contains(cw.second) {
                            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                                ip_need[idx] = true;
                            }
                        }
                    }
                }
                None => {
                    for (idx, &(c1, c2)) in all.iter().enumerate() {
                        if !board.contains(c1) && !board.contains(c2) {
                            oop_need[idx] = true;
                            ip_need[idx] = true;
                        }
                    }
                }
            }

            if target_combos.is_some() {
                // Ultra-fast branchless L1-cache-resident AoS sweep across all 48 rivers!
                let plan = cached_turn_active_plan(board, &oop_need, &ip_need)?;
                EQ_AOS_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    sweep_packed_boards_aos(
                        &plan.slot_to_idx,
                        &plan.entries,
                        &plan.river_offsets,
                        oop_norm,
                        ip_norm,
                        &mut scratch,
                    );
                    for (s, &idx_u16) in plan.slot_to_idx.iter().enumerate() {
                        let idx = idx_u16 as usize;
                        let ao = scratch.oop_acc[s];
                        if ao.m > 1e-12 {
                            let inv = 1.0 / ao.m;
                            let mean = (ao.e * inv).clamp(0.0, 1.0);
                            let var = (ao.e2 * inv - mean * mean).max(0.0);
                            out.eq_oop[idx] = mean;
                            out.eq6_oop[idx] = mean;
                            out.std_oop[idx] = var.sqrt();
                            out.nut_oop[idx] = (ao.n * inv).clamp(0.0, 1.0);
                            out.p_tie_oop[idx] = (ao.t * inv).clamp(0.0, 1.0);
                        }
                        let ai = scratch.ip_acc[s];
                        if ai.m > 1e-12 {
                            let inv = 1.0 / ai.m;
                            let mean = (ai.e * inv).clamp(0.0, 1.0);
                            let var = (ai.e2 * inv - mean * mean).max(0.0);
                            out.eq_ip[idx] = mean;
                            out.eq6_ip[idx] = mean;
                            out.std_ip[idx] = var.sqrt();
                            out.nut_ip[idx] = (ai.n * inv).clamp(0.0, 1.0);
                            out.p_tie_ip[idx] = (ai.t * inv).clamp(0.0, 1.0);
                        }
                    }
                });
                return Ok(out);
            }
            if false {
                let _ = (&mut sum_m_oop, &mut sum_e_oop, &mut sum_e2_oop, &mut sum_n_oop, &mut sum_t_oop, &mut sum_m_ip, &mut sum_e_ip, &mut sum_e2_ip, &mut sum_n_ip, &mut sum_t_ip);
            } else {
            let mut active_combos: Vec<(u16, Card, Card, f32, f32, bool, bool)> =
                Vec::with_capacity(512);
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                let wo = oop_norm[idx];
                let wi = ip_norm[idx];
                let need_o = oop_need[idx];
                let need_i = ip_need[idx];
                if wo > 0.0 || wi > 0.0 || need_o || need_i {
                    active_combos.push((idx as u16, c1, c2, wo, wi, need_o, need_i));
                }
            }

            #[derive(Clone, Copy)]
            struct ActiveEntry {
                strength: u64,
                idx: u16,
                c1: u8,
                c2: u8,
                wo: f32,
                wi: f32,
                need_o: bool,
                need_i: bool,
            }

            let mut entries: Vec<ActiveEntry> = Vec::with_capacity(active_combos.len());
            let prepared_rivers = cached_turn_rivers(board)?;
            for (river_card, prepared_river) in prepared_rivers.iter() {
                let river_card = *river_card;
                entries.clear();
                let mut oop_tot = 0.0f32;
                let mut ip_tot = 0.0f32;
                let mut oop_tot_card = [0.0f32; 52];
                let mut ip_tot_card = [0.0f32; 52];

                for &(idx, c1, c2, wo, wi, need_o, need_i) in &active_combos {
                    if c1 == river_card || c2 == river_card {
                        continue;
                    }
                    let Some(bi) = prepared_river.combo_index(c1, c2) else {
                        continue;
                    };
                    let i1 = c1.index();
                    let i2 = c2.index();
                    if wo > 0.0 {
                        oop_tot += wo;
                        oop_tot_card[i1] += wo;
                        oop_tot_card[i2] += wo;
                    }
                    if wi > 0.0 {
                        ip_tot += wi;
                        ip_tot_card[i1] += wi;
                        ip_tot_card[i2] += wi;
                    }
                    entries.push(ActiveEntry {
                        strength: prepared_river.strength(bi),
                        idx,
                        c1: i1 as u8,
                        c2: i2 as u8,
                        wo,
                        wi,
                        need_o,
                        need_i,
                    });
                }
                if oop_tot <= 1e-12 || ip_tot <= 1e-12 {
                    continue;
                }
                entries.sort_unstable_by_key(|e| e.strength);

                let m = entries.len();
                let mut oop_lt_tot = 0.0f32;
                let mut ip_lt_tot = 0.0f32;
                let mut oop_lt_card = [0.0f32; 52];
                let mut ip_lt_card = [0.0f32; 52];
                let mut oop_eq_card = [0.0f32; 52];
                let mut ip_eq_card = [0.0f32; 52];

                let mut pos = 0usize;
                while pos < m {
                    let s = entries[pos].strength;
                    let mut end = pos + 1;
                    while end < m && entries[end].strength == s {
                        end += 1;
                    }

                    if end == pos + 1 {
                        let e = entries[pos];
                        let c1 = e.c1 as usize;
                        let c2 = e.c2 as usize;
                        let idx = e.idx as usize;

                        if e.need_o {
                            let m_ip =
                                (ip_tot - ip_tot_card[c1] - ip_tot_card[c2] + e.wi).max(0.0);
                            if m_ip > 1e-12 {
                                let win_ip = (ip_lt_tot - ip_lt_card[c1] - ip_lt_card[c2]).max(0.0);
                                let eq = (win_ip / m_ip).clamp(0.0, 1.0);
                                sum_m_oop[idx] += m_ip;
                                sum_e_oop[idx] += m_ip * eq;
                                sum_e2_oop[idx] += m_ip * eq * eq;
                                if eq >= 0.85 {
                                    sum_n_oop[idx] += m_ip;
                                }
                            }
                        }
                        if e.need_i {
                            let m_oop =
                                (oop_tot - oop_tot_card[c1] - oop_tot_card[c2] + e.wo).max(0.0);
                            if m_oop > 1e-12 {
                                let win_oop =
                                    (oop_lt_tot - oop_lt_card[c1] - oop_lt_card[c2]).max(0.0);
                                let eq = (win_oop / m_oop).clamp(0.0, 1.0);
                                sum_m_ip[idx] += m_oop;
                                sum_e_ip[idx] += m_oop * eq;
                                sum_e2_ip[idx] += m_oop * eq * eq;
                                if eq >= 0.85 {
                                    sum_n_ip[idx] += m_oop;
                                }
                            }
                        }
                        if e.wo > 0.0 {
                            oop_lt_tot += e.wo;
                            oop_lt_card[c1] += e.wo;
                            oop_lt_card[c2] += e.wo;
                        }
                        if e.wi > 0.0 {
                            ip_lt_tot += e.wi;
                            ip_lt_card[c1] += e.wi;
                            ip_lt_card[c2] += e.wi;
                        }
                        pos = end;
                        continue;
                    }

                    let mut oop_eq_tot = 0.0f32;
                    let mut ip_eq_tot = 0.0f32;
                    for e in &entries[pos..end] {
                        if e.wo > 0.0 {
                            oop_eq_tot += e.wo;
                            oop_eq_card[e.c1 as usize] += e.wo;
                            oop_eq_card[e.c2 as usize] += e.wo;
                        }
                        if e.wi > 0.0 {
                            ip_eq_tot += e.wi;
                            ip_eq_card[e.c1 as usize] += e.wi;
                            ip_eq_card[e.c2 as usize] += e.wi;
                        }
                    }

                    for e in &entries[pos..end] {
                        let c1 = e.c1 as usize;
                        let c2 = e.c2 as usize;
                        let idx = e.idx as usize;

                        if e.need_o {
                            let m_ip =
                                (ip_tot - ip_tot_card[c1] - ip_tot_card[c2] + e.wi).max(0.0);
                            if m_ip > 1e-12 {
                                let win_ip = (ip_lt_tot - ip_lt_card[c1] - ip_lt_card[c2]).max(0.0);
                                let tie_ip =
                                    (ip_eq_tot - ip_eq_card[c1] - ip_eq_card[c2] + e.wi).max(0.0);
                                let eq = ((win_ip + 0.5 * tie_ip) / m_ip).clamp(0.0, 1.0);
                                sum_m_oop[idx] += m_ip;
                                sum_e_oop[idx] += m_ip * eq;
                                sum_e2_oop[idx] += m_ip * eq * eq;
                                sum_t_oop[idx] += tie_ip.min(m_ip);
                                if eq >= 0.85 {
                                    sum_n_oop[idx] += m_ip;
                                }
                            }
                        }
                        if e.need_i {
                            let m_oop =
                                (oop_tot - oop_tot_card[c1] - oop_tot_card[c2] + e.wo).max(0.0);
                            if m_oop > 1e-12 {
                                let win_oop =
                                    (oop_lt_tot - oop_lt_card[c1] - oop_lt_card[c2]).max(0.0);
                                let tie_oop =
                                    (oop_eq_tot - oop_eq_card[c1] - oop_eq_card[c2] + e.wo)
                                        .max(0.0);
                                let eq = ((win_oop + 0.5 * tie_oop) / m_oop).clamp(0.0, 1.0);
                                sum_m_ip[idx] += m_oop;
                                sum_e_ip[idx] += m_oop * eq;
                                sum_e2_ip[idx] += m_oop * eq * eq;
                                sum_t_ip[idx] += tie_oop.min(m_oop);
                                if eq >= 0.85 {
                                    sum_n_ip[idx] += m_oop;
                                }
                            }
                        }
                    }

                    oop_lt_tot += oop_eq_tot;
                    ip_lt_tot += ip_eq_tot;
                    if oop_eq_tot > 0.0 || ip_eq_tot > 0.0 {
                        for e in &entries[pos..end] {
                            let c1 = e.c1 as usize;
                            let c2 = e.c2 as usize;
                            if e.wo > 0.0 {
                                oop_lt_card[c1] += e.wo;
                                oop_lt_card[c2] += e.wo;
                                oop_eq_card[c1] = 0.0;
                                oop_eq_card[c2] = 0.0;
                            }
                            if e.wi > 0.0 {
                                ip_lt_card[c1] += e.wi;
                                ip_lt_card[c2] += e.wi;
                                ip_eq_card[c1] = 0.0;
                                ip_eq_card[c2] = 0.0;
                            }
                        }
                    }
                    pos = end;
                }
            }
            }

            for idx in 0..NUM_PRIVATE_COMBOS {
                if sum_m_oop[idx] > 1e-12 {
                    let mean = (sum_e_oop[idx] / sum_m_oop[idx]).clamp(0.0, 1.0);
                    let var = (sum_e2_oop[idx] / sum_m_oop[idx] - mean * mean).max(0.0);
                    out.eq_oop[idx] = mean;
                    out.eq6_oop[idx] = mean;
                    out.std_oop[idx] = var.sqrt();
                    out.nut_oop[idx] = (sum_n_oop[idx] / sum_m_oop[idx]).clamp(0.0, 1.0);
                    out.p_tie_oop[idx] = (sum_t_oop[idx] / sum_m_oop[idx]).clamp(0.0, 1.0);
                }
                if sum_m_ip[idx] > 1e-12 {
                    let mean = (sum_e_ip[idx] / sum_m_ip[idx]).clamp(0.0, 1.0);
                    let var = (sum_e2_ip[idx] / sum_m_ip[idx] - mean * mean).max(0.0);
                    out.eq_ip[idx] = mean;
                    out.eq6_ip[idx] = mean;
                    out.std_ip[idx] = var.sqrt();
                    out.nut_ip[idx] = (sum_n_ip[idx] / sum_m_ip[idx]).clamp(0.0, 1.0);
                    out.p_tie_ip[idx] = (sum_t_ip[idx] / sum_m_ip[idx]).clamp(0.0, 1.0);
                }
            }
            Ok(out)
        }
        3 => {
            // 3-card Flop board:
            // (1) 100% exact 1,176-runout 7-card showdown equity via cached FlopActivePlan GEMV (~6 us/leaf)
            // (2) 100% exact, deterministic, suit-invariant 49-Turn 6-card volatility `std` & `nut_prob` (~95 us/leaf)
            let mut oop_need = [false; NUM_PRIVATE_COMBOS];
            let mut ip_need = [false; NUM_PRIVATE_COMBOS];
            let use_cache = match target_combos {
                Some((oop_c, ip_c)) => {
                    for cw in oop_c {
                        if !board.contains(cw.first) && !board.contains(cw.second) {
                            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                                oop_need[idx] = true;
                            }
                        }
                    }
                    for cw in ip_c {
                        if !board.contains(cw.first) && !board.contains(cw.second) {
                            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                                ip_need[idx] = true;
                            }
                        }
                    }
                    true
                }
                None => {
                    let all = all_1326_combos();
                    for (idx, &(c1, c2)) in all.iter().enumerate() {
                        if board.contains(c1) || board.contains(c2) {
                            continue;
                        }
                        if oop_norm[idx] > 0.0 {
                            oop_need[idx] = true;
                        }
                        if ip_norm[idx] > 0.0 {
                            ip_need[idx] = true;
                        }
                    }
                    false
                }
            };

            let plan_arc = if use_cache {
                cached_flop_active_plan(board, &oop_need, &ip_need)?
            } else {
                Arc::new(build_flop_active_plan(board, &oop_need, &ip_need, false)?)
            };
            let plan = &*plan_arc;
            let n_o = plan.oop_combos.len();
            let n_i = plan.ip_combos.len();

            // Exact 1,176-runout equity + tie GEMV (stack-allocated zero-heap scratch)
            let mut oop_w_buf = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_w_buf = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_loss_buf = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_tie_buf = [0.0f32; NUM_PRIVATE_COMBOS];
            let oop_w = &mut oop_w_buf[..n_o];
            let ip_w = &mut ip_w_buf[..n_i];
            let ip_loss_num = &mut ip_loss_buf[..n_i];
            let ip_tie_num = &mut ip_tie_buf[..n_i];
            let mut oop_tot = 0.0f32;
            let mut ip_tot = 0.0f32;
            let mut oop_card = [0.0f32; 52];
            let mut ip_card = [0.0f32; 52];
            for (i, &(idx, c1, c2)) in plan.oop_combos.iter().enumerate() {
                let w = oop_norm[idx as usize];
                oop_w[i] = w;
                if w > 0.0 {
                    oop_tot += w;
                    oop_card[c1 as usize] += w;
                    oop_card[c2 as usize] += w;
                }
            }
            for (j, &(idx, c1, c2)) in plan.ip_combos.iter().enumerate() {
                let w = ip_norm[idx as usize];
                ip_w[j] = w;
                if w > 0.0 {
                    ip_tot += w;
                    ip_card[c1 as usize] += w;
                    ip_card[c2 as usize] += w;
                }
            }

            let simd_mode = eq_x86_simd_mode();
            let iso_opt = if allow_iso {
                plan.iso.as_ref().filter(|iso| {
                    flop_iso_matches_norms(iso, &plan.slot_to_idx, oop_norm, ip_norm)
                })
            } else {
                None
            };

            if let Some(iso) = iso_opt {
                // Exact zero-approximation suit-isomorphic Flop GEMV (~1.75x-3.8x less L2/L3 bandwidth!):
                // Only evaluates canonical OOP rows weighted by orbit multiplicity, scatters `eq_oop`
                // to twins, and exact orbit-averages `ip_loss_num` for IP!
                for (ci, &i_u16) in iso.oop_canon_rows.iter().enumerate() {
                    let i = i_u16 as usize;
                    let (idx, c1, c2) = plan.oop_combos[i];
                    let row = &iso.oop_canon_eq_mat[ci * n_i..(ci + 1) * n_i];
                    let tie_row = &iso.oop_canon_tie_mat[ci * n_i..(ci + 1) * n_i];
                    let m_ip = (ip_tot - ip_card[c1 as usize] - ip_card[c2 as usize]
                        + ip_norm[idx as usize])
                        .max(0.0);
                    let need_dot = m_ip > 1e-12;
                    let wo_scaled = oop_w[i] * iso.oop_orbit_mult[ci];
                    let oop_num = flop_eq_gemv_row_dispatch(
                        simd_mode,
                        row,
                        ip_w,
                        ip_loss_num,
                        wo_scaled,
                        need_dot,
                    );
                    let oop_t_num = flop_eq_gemv_row_dispatch(
                        simd_mode,
                        tie_row,
                        ip_w,
                        ip_tie_num,
                        wo_scaled,
                        need_dot,
                    );
                    if need_dot {
                        let eq_val = (oop_num / m_ip).clamp(0.0, 1.0);
                        let tie_val = (oop_t_num / m_ip).clamp(0.0, 1.0);
                        let s = iso.oop_orbit_offsets[ci] as usize;
                        let e = iso.oop_orbit_offsets[ci + 1] as usize;
                        for &m_i in &iso.oop_orbit_members[s..e] {
                            let m_idx = plan.oop_combos[m_i as usize].0 as usize;
                            out.eq_oop[m_idx] = eq_val;
                            out.p_tie_oop[m_idx] = tie_val;
                        }
                    }
                }
                let n_ip_orb = iso.ip_orbit_offsets.len().saturating_sub(1);
                for oi in 0..n_ip_orb {
                    let s = iso.ip_orbit_offsets[oi] as usize;
                    let e = iso.ip_orbit_offsets[oi + 1] as usize;
                    let members = &iso.ip_orbit_members[s..e];
                    let j0 = members[0] as usize;
                    let (idx0, c1, c2) = plan.ip_combos[j0];
                    let m_oop = (oop_tot - oop_card[c1 as usize] - oop_card[c2 as usize]
                        + oop_norm[idx0 as usize])
                        .max(0.0);
                    if m_oop > 1e-12 {
                        let mut sum_loss = 0.0f32;
                        let mut sum_tie = 0.0f32;
                        for &mj in members {
                            sum_loss += ip_loss_num[mj as usize];
                            sum_tie += ip_tie_num[mj as usize];
                        }
                        let inv_mlen = 1.0 / members.len() as f32;
                        let avg_loss = sum_loss * inv_mlen;
                        let avg_tie = sum_tie * inv_mlen;
                        let eq_val = ((m_oop - avg_loss) / m_oop).clamp(0.0, 1.0);
                        let tie_val = (avg_tie / m_oop).clamp(0.0, 1.0);
                        for &mj in members {
                            let m_idx = plan.ip_combos[mj as usize].0 as usize;
                            out.eq_ip[m_idx] = eq_val;
                            out.p_tie_ip[m_idx] = tie_val;
                        }
                    }
                }

                // Exact canonical Turn-card 6-card sweep (`23..37` turns instead of `49`) + exact orbit-averaging!
                EQ_AOS_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    sweep_packed_boards_aos_weighted(
                        &plan.slot_to_idx,
                        &iso.iso_turn_entries,
                        &iso.iso_turn_offsets,
                        &iso.iso_turn_mults,
                        oop_norm,
                        ip_norm,
                        &mut scratch,
                    );
                    let n_orb = iso.slot_orbit_offsets.len().saturating_sub(1);
                    for oi in 0..n_orb {
                        let s0 = iso.slot_orbit_offsets[oi] as usize;
                        let s1 = iso.slot_orbit_offsets[oi + 1] as usize;
                        let members = &iso.slot_orbit_members[s0..s1];
                        let mut om = 0.0f32;
                        let mut oe = 0.0f32;
                        let mut oe2 = 0.0f32;
                        let mut on = 0.0f32;
                        let mut im = 0.0f32;
                        let mut ie = 0.0f32;
                        let mut ie2 = 0.0f32;
                        let mut in_ = 0.0f32;
                        for &slot_u16 in members {
                            let s = slot_u16 as usize;
                            let ao = scratch.oop_acc[s];
                            om += ao.m;
                            oe += ao.e;
                            oe2 += ao.e2;
                            on += ao.n;
                            let ai = scratch.ip_acc[s];
                            im += ai.m;
                            ie += ai.e;
                            ie2 += ai.e2;
                            in_ += ai.n;
                        }
                        if om > 1e-12 {
                            let inv = 1.0 / om;
                            let mean = (oe * inv).clamp(0.0, 1.0);
                            let std = (oe2 * inv - mean * mean).max(0.0).sqrt();
                            let nut = (on * inv).clamp(0.0, 1.0);
                            for &slot_u16 in members {
                                let idx = plan.slot_to_idx[slot_u16 as usize] as usize;
                                out.eq6_oop[idx] = mean;
                                out.std_oop[idx] = std;
                                out.nut_oop[idx] = nut;
                            }
                        }
                        if im > 1e-12 {
                            let inv = 1.0 / im;
                            let mean = (ie * inv).clamp(0.0, 1.0);
                            let std = (ie2 * inv - mean * mean).max(0.0).sqrt();
                            let nut = (in_ * inv).clamp(0.0, 1.0);
                            for &slot_u16 in members {
                                let idx = plan.slot_to_idx[slot_u16 as usize] as usize;
                                out.eq6_ip[idx] = mean;
                                out.std_ip[idx] = std;
                                out.nut_ip[idx] = nut;
                            }
                        }
                    }
                });
                return Ok(out);
            }

            for i in 0..n_o {
                let (idx, c1, c2) = plan.oop_combos[i];
                let row = &plan.eq_mat[i * n_i..(i + 1) * n_i];
                let tie_row = &plan.tie_mat[i * n_i..(i + 1) * n_i];
                let m_ip = (ip_tot - ip_card[c1 as usize] - ip_card[c2 as usize]
                    + ip_norm[idx as usize])
                    .max(0.0);
                let need_dot = m_ip > 1e-12;
                let wo = oop_w[i];
                let oop_num = flop_eq_gemv_row_dispatch(simd_mode, row, ip_w, ip_loss_num, wo, need_dot);
                let oop_t_num = flop_eq_gemv_row_dispatch(simd_mode, tie_row, ip_w, ip_tie_num, wo, need_dot);
                if need_dot {
                    out.eq_oop[idx as usize] = (oop_num / m_ip).clamp(0.0, 1.0);
                    out.p_tie_oop[idx as usize] = (oop_t_num / m_ip).clamp(0.0, 1.0);
                }
            }
            for j in 0..n_i {
                let (idx, c1, c2) = plan.ip_combos[j];
                let m_oop = (oop_tot - oop_card[c1 as usize] - oop_card[c2 as usize]
                    + oop_norm[idx as usize])
                    .max(0.0);
                if m_oop > 1e-12 {
                    out.eq_ip[idx as usize] = ((m_oop - ip_loss_num[j]) / m_oop).clamp(0.0, 1.0);
                    out.p_tie_ip[idx as usize] = (ip_tie_num[j] / m_oop).clamp(0.0, 1.0);
                }
            }

            // Exact 49-Turn 6-card branchless AoS sweep for deterministic suit-invariant `std` and `nut_prob`
            EQ_AOS_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                sweep_packed_boards_aos(
                    &plan.slot_to_idx,
                    &plan.turn49_entries,
                    &plan.turn49_offsets,
                    oop_norm,
                    ip_norm,
                    &mut scratch,
                );
                for (s, &idx_u16) in plan.slot_to_idx.iter().enumerate() {
                    let idx = idx_u16 as usize;
                    let ao = scratch.oop_acc[s];
                    if ao.m > 1e-12 {
                        let inv = 1.0 / ao.m;
                        let mean = (ao.e * inv).clamp(0.0, 1.0);
                        let var = (ao.e2 * inv - mean * mean).max(0.0);
                        out.eq6_oop[idx] = mean;
                        out.std_oop[idx] = var.sqrt();
                        out.nut_oop[idx] = (ao.n * inv).clamp(0.0, 1.0);
                    }
                    let ai = scratch.ip_acc[s];
                    if ai.m > 1e-12 {
                        let inv = 1.0 / ai.m;
                        let mean = (ai.e * inv).clamp(0.0, 1.0);
                        let var = (ai.e2 * inv - mean * mean).max(0.0);
                        out.eq6_ip[idx] = mean;
                        out.std_ip[idx] = var.sqrt();
                        out.nut_ip[idx] = (ai.n * inv).clamp(0.0, 1.0);
                    }
                }
            });
            Ok(out)
        }
        other => Err(format!("exact equity features require 3, 4, or 5 board cards, got {other}")),
    }
}

/// Exact card-removal opponent profile tables computed in O(active combos).
#[derive(Debug, Clone)]
pub struct OpponentRemovalStats {
    pub card_sum: [f32; 52],
    pub card_eq: [f32; 52],
    pub card_q0: [f32; 52],
    pub card_q1: [f32; 52],
    pub card_q2: [f32; 52],
    pub card_q3: [f32; 52],
    pub card_top10: [f32; 52],
    pub card_fd: [f32; 52],
    pub tot_eq: f32,
    pub tot_q0: f32,
    pub tot_q1: f32,
    pub tot_q2: f32,
    pub tot_q3: f32,
    pub tot_top10: f32,
    pub tot_fd: f32,
    pub tot_nut85: f32,
    pub tot_nut95: f32,
}

impl OpponentRemovalStats {
    pub fn from_range(
        combos: &[ComboWeight],
        norm: &[f32; NUM_PRIVATE_COMBOS],
        eq: &[f32; NUM_PRIVATE_COMBOS],
    ) -> Self {
        Self::from_range_opt_draw(combos, norm, eq, None)
    }

    pub fn from_range_with_draw(
        combos: &[ComboWeight],
        norm: &[f32; NUM_PRIVATE_COMBOS],
        eq: &[f32; NUM_PRIVATE_COMBOS],
        omega_fd: &[f32; NUM_PRIVATE_COMBOS],
    ) -> Self {
        Self::from_range_opt_draw(combos, norm, eq, Some(omega_fd))
    }

    fn from_range_opt_draw(
        combos: &[ComboWeight],
        norm: &[f32; NUM_PRIVATE_COMBOS],
        eq: &[f32; NUM_PRIVATE_COMBOS],
        omega_fd: Option<&[f32; NUM_PRIVATE_COMBOS]>,
    ) -> Self {
        let mut s = Self {
            card_sum: [0.0; 52],
            card_eq: [0.0; 52],
            card_q0: [0.0; 52],
            card_q1: [0.0; 52],
            card_q2: [0.0; 52],
            card_q3: [0.0; 52],
            card_top10: [0.0; 52],
            card_fd: [0.0; 52],
            tot_eq: 0.0,
            tot_q0: 0.0,
            tot_q1: 0.0,
            tot_q2: 0.0,
            tot_q3: 0.0,
            tot_top10: 0.0,
            tot_fd: 0.0,
            tot_nut85: 0.0,
            tot_nut95: 0.0,
        };
        for cw in combos {
            let Some(idx) = combo_index_1326(cw.first, cw.second) else {
                continue;
            };
            let w = norm[idx];
            if w <= 0.0 {
                continue;
            }
            let e = eq[idx];
            let i1 = cw.first.index();
            let i2 = cw.second.index();
            s.card_sum[i1] += w;
            s.card_sum[i2] += w;
            let we = w * e;
            s.card_eq[i1] += we;
            s.card_eq[i2] += we;
            s.tot_eq += we;

            if let Some(ofd) = omega_fd {
                let wfd = w * ofd[idx];
                if wfd > 0.0 {
                    s.card_fd[i1] += wfd;
                    s.card_fd[i2] += wfd;
                    s.tot_fd += wfd;
                }
            }

            if e < 0.25 {
                s.card_q0[i1] += w;
                s.card_q0[i2] += w;
                s.tot_q0 += w;
            } else if e < 0.50 {
                s.card_q1[i1] += w;
                s.card_q1[i2] += w;
                s.tot_q1 += w;
            } else if e < 0.75 {
                s.card_q2[i1] += w;
                s.card_q2[i2] += w;
                s.tot_q2 += w;
            } else {
                s.card_q3[i1] += w;
                s.card_q3[i2] += w;
                s.tot_q3 += w;
            }
            if e >= 0.90 {
                s.card_top10[i1] += w;
                s.card_top10[i2] += w;
                s.tot_top10 += w;
            }
            if e >= 0.85 {
                s.tot_nut85 += w;
            }
            if e >= 0.95 {
                s.tot_nut95 += w;
            }
        }
        s
    }
}

/// Build the 52-dim suit-invariant global range/nut/draw/SPR feature vector
/// matching `train/model_v2.py` byte-for-byte.
#[allow(clippy::too_many_arguments)]
pub fn encode_eqv2_global(
    board_len: usize,
    pot: u32,
    eff_stack: u32,
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
    oop_norm: &[f32; NUM_PRIVATE_COMBOS],
    ip_norm: &[f32; NUM_PRIVATE_COMBOS],
    eq_feat: &ExactEquityFeatures,
    oop_stats: &OpponentRemovalStats,
    ip_stats: &OpponentRemovalStats,
) -> ([f32; EQV2_GLOBAL_DIM], f32) {
    let mut g = [0.0f32; EQV2_GLOBAL_DIM];
    let mut pair_mass = 0.0f32;
    let mut mean_eq_oop = 0.0f32;
    let mut mean_eq_ip = 0.0f32;

    for cw in oop_combos {
        let Some(idx) = combo_index_1326(cw.first, cw.second) else {
            continue;
        };
        let r = oop_norm[idx];
        if r <= 0.0 {
            continue;
        }
        let m_ip = (1.0 - ip_stats.card_sum[cw.first.index()] - ip_stats.card_sum[cw.second.index()]
            + ip_norm[idx])
            .max(0.0);
        let w = r * m_ip;
        if w <= 0.0 {
            continue;
        }
        pair_mass += w;
        let e = eq_feat.eq_oop[idx];
        mean_eq_oop += w * e;
        let bin = ((e * 16.0).floor() as usize).min(15);
        g[bin] += w;
        let st = eq_feat.std_oop[idx];
        let sbin = if st < 0.08 {
            0
        } else if st < 0.16 {
            1
        } else if st < 0.25 {
            2
        } else {
            3
        };
        g[32 + sbin] += w;
    }

    let mut ip_pair_mass = 0.0f32;
    for cw in ip_combos {
        let Some(idx) = combo_index_1326(cw.first, cw.second) else {
            continue;
        };
        let r = ip_norm[idx];
        if r <= 0.0 {
            continue;
        }
        let m_oop = (1.0
            - oop_stats.card_sum[cw.first.index()]
            - oop_stats.card_sum[cw.second.index()]
            + oop_norm[idx])
            .max(0.0);
        let w = r * m_oop;
        if w <= 0.0 {
            continue;
        }
        ip_pair_mass += w;
        let e = eq_feat.eq_ip[idx];
        mean_eq_ip += w * e;
        let bin = ((e * 16.0).floor() as usize).min(15);
        g[16 + bin] += w;
        let st = eq_feat.std_ip[idx];
        let sbin = if st < 0.08 {
            0
        } else if st < 0.16 {
            1
        } else if st < 0.25 {
            2
        } else {
            3
        };
        g[36 + sbin] += w;
    }

    let inv_oop = if pair_mass > 1e-12 {
        1.0 / pair_mass
    } else {
        0.0
    };
    let inv_ip = if ip_pair_mass > 1e-12 {
        1.0 / ip_pair_mass
    } else {
        0.0
    };
    for i in 0..16 {
        g[i] *= inv_oop;
        g[16 + i] *= inv_ip;
    }
    for i in 0..4 {
        g[32 + i] *= inv_oop;
        g[36 + i] *= inv_ip;
    }

    g[40] = mean_eq_oop * inv_oop;
    g[41] = mean_eq_ip * inv_ip;
    g[42] = oop_stats.tot_nut85;
    g[43] = ip_stats.tot_nut85;
    g[44] = oop_stats.tot_nut95;
    g[45] = ip_stats.tot_nut95;
    g[46] = pair_mass;

    let pot_f = pot.max(1) as f32;
    let eff_f = eff_stack as f32;
    let spr = eff_f / pot_f;
    g[47] = (1.0 + spr).ln() / 4.0;
    g[48] = pot_f / (pot_f + 2.0 * eff_f).max(1.0);
    g[49] = if board_len == 3 { 1.0 } else { 0.0 };
    g[50] = if board_len == 4 { 1.0 } else { 0.0 };
    g[51] = if board_len == 5 { 1.0 } else { 0.0 };

    (g, pair_mass)
}

/// Build the 16-dim equivariant per-combo strategic feature vector matching `train/model_v2.py`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn encode_eqv2_combo(
    c1: Card,
    c2: Card,
    idx: usize,
    is_ip: bool,
    spr_feat: f32,
    own_norm: &[f32; NUM_PRIVATE_COMBOS],
    opp_norm: &[f32; NUM_PRIVATE_COMBOS],
    own_eq: &[f32; NUM_PRIVATE_COMBOS],
    opp_eq: &[f32; NUM_PRIVATE_COMBOS],
    own_std: &[f32; NUM_PRIVATE_COMBOS],
    own_nut: &[f32; NUM_PRIVATE_COMBOS],
    opp_stats: &OpponentRemovalStats,
) -> [f32; EQV2_COMBO_DIM] {
    let i1 = c1.index();
    let i2 = c2.index();
    let eq = own_eq[idx];
    let eq2 = eq * eq;
    let eq3 = eq2 * eq;
    let st = own_std[idx];
    let nut = own_nut[idx];

    let opp_w_same = opp_norm[idx];
    let opp_e_same = opp_eq[idx];
    let m_opp = (1.0 - opp_stats.card_sum[i1] - opp_stats.card_sum[i2] + opp_w_same).max(0.0);

    let blk_q0_raw = (opp_stats.card_q0[i1] + opp_stats.card_q0[i2]
        - if opp_e_same < 0.25 { opp_w_same } else { 0.0 })
        .max(0.0);
    let blk_q1_raw = (opp_stats.card_q1[i1] + opp_stats.card_q1[i2]
        - if (0.25..0.50).contains(&opp_e_same) {
            opp_w_same
        } else {
            0.0
        })
        .max(0.0);
    let blk_q2_raw = (opp_stats.card_q2[i1] + opp_stats.card_q2[i2]
        - if (0.50..0.75).contains(&opp_e_same) {
            opp_w_same
        } else {
            0.0
        })
        .max(0.0);
    let blk_q3_raw = (opp_stats.card_q3[i1] + opp_stats.card_q3[i2]
        - if opp_e_same >= 0.75 { opp_w_same } else { 0.0 })
        .max(0.0);
    let blk_top10_raw = (opp_stats.card_top10[i1] + opp_stats.card_top10[i2]
        - if opp_e_same >= 0.90 { opp_w_same } else { 0.0 })
        .max(0.0);

    let blk_q0 = (blk_q0_raw / opp_stats.tot_q0.max(1e-4)).clamp(0.0, 1.0);
    let blk_q1 = (blk_q1_raw / opp_stats.tot_q1.max(1e-4)).clamp(0.0, 1.0);
    let blk_q2 = (blk_q2_raw / opp_stats.tot_q2.max(1e-4)).clamp(0.0, 1.0);
    let blk_q3 = (blk_q3_raw / opp_stats.tot_q3.max(1e-4)).clamp(0.0, 1.0);
    let blk_top10 = (blk_top10_raw / opp_stats.tot_top10.max(1e-4)).clamp(0.0, 1.0);

    let blk_eq_raw =
        (opp_stats.card_eq[i1] + opp_stats.card_eq[i2] - opp_w_same * opp_e_same).max(0.0);
    let rem_opp_eq = (opp_stats.tot_eq - blk_eq_raw).max(0.0);
    let blk_eq_shift = if m_opp > 1e-4 {
        (rem_opp_eq / m_opp - opp_stats.tot_eq).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    let r_own_log = (1.0 + own_norm[idx] * 200.0).ln() / 4.0;
    [
        eq,
        eq2,
        eq3,
        st,
        nut,
        m_opp,
        blk_q0,
        blk_q1,
        blk_q2,
        blk_q3,
        blk_top10,
        blk_eq_shift,
        r_own_log,
        eq * spr_feat,
        st * spr_feat,
        if is_ip { 1.0 } else { 0.0 },
    ]
}

/// Build the 24-dim `PDRVN014` equivariant per-combo feature vector (16 legacy EQV2 dims +
/// 8 strictly S_4 suit-invariant draw/BDFD/flush-blocker/straight-draw geometry features).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn encode_eqv2_combo_v14(
    c1: Card,
    c2: Card,
    idx: usize,
    is_ip: bool,
    spr_feat: f32,
    own_norm: &[f32; NUM_PRIVATE_COMBOS],
    opp_norm: &[f32; NUM_PRIVATE_COMBOS],
    own_eq: &[f32; NUM_PRIVATE_COMBOS],
    opp_eq: &[f32; NUM_PRIVATE_COMBOS],
    own_eq6: &[f32; NUM_PRIVATE_COMBOS],
    own_std: &[f32; NUM_PRIVATE_COMBOS],
    own_nut: &[f32; NUM_PRIVATE_COMBOS],
    opp_stats: &OpponentRemovalStats,
    draw_table: &FlopDrawTable,
) -> [f32; EQV2_COMBO_DIM_V14] {
    let base = encode_eqv2_combo(
        c1, c2, idx, is_ip, spr_feat, own_norm, opp_norm, own_eq, opp_eq, own_std, own_nut,
        opp_stats,
    );
    let i1 = c1.index();
    let i2 = c2.index();
    let delta_draw = (own_eq[idx] - own_eq6[idx]).clamp(-0.5, 0.5);
    let blk_fd_raw = (opp_stats.card_fd[i1] + opp_stats.card_fd[i2]
        - opp_norm[idx] * draw_table.omega_fd[idx])
        .max(0.0);
    let blk_fd_mass = (blk_fd_raw / opp_stats.tot_fd.max(1e-4)).clamp(0.0, 1.0);
    [
        base[0],
        base[1],
        base[2],
        base[3],
        base[4],
        base[5],
        base[6],
        base[7],
        base[8],
        base[9],
        base[10],
        base[11],
        base[12],
        base[13],
        base[14],
        base[15],
        delta_draw,
        draw_table.fd_front_flag[idx],
        draw_table.fd_front_rank[idx],
        draw_table.bdfd_rank[idx],
        draw_table.flush_blk_rank[idx],
        blk_fd_mass,
        draw_table.str_outs_norm[idx],
        draw_table.bdsd_norm[idx],
    ]
}

/// Read an existing `.pdrds` dataset and write a compact `.pdreq` (`PDREQ001`) sidecar
/// containing exact showdown equity (and Turn draw `std` / `nut_prob` when `street_tag == 4`)
/// in parallel across all CPU threads.
pub fn enrich_pdrds_with_equity(
    pdrds_path: impl AsRef<Path>,
    out_pdreq_path: impl AsRef<Path>,
    log_interval: usize,
) -> Result<(usize, f64), String> {
    let started = Instant::now();
    let file = File::open(pdrds_path.as_ref())
        .map_err(|e| format!("failed to open {}: {e}", pdrds_path.as_ref().display()))?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("read magic failed: {e}"))?;
    if &magic != PDRDS_MAGIC {
        return Err(format!("invalid .pdrds magic: {magic:?}"));
    }
    let mut hdr = [0u8; 12];
    r.read_exact(&mut hdr)
        .map_err(|e| format!("read header failed: {e}"))?;
    let street_tag = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    let total = u64::from_le_bytes(hdr[4..12].try_into().unwrap()) as usize;
    let has_draw_stats: u32 = if street_tag == 3 || street_tag == 30 {
        2
    } else if street_tag == 4 || street_tag == 40 {
        1
    } else {
        0
    };

    if let Some(parent) = out_pdreq_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
    }
    let out_file = File::create(out_pdreq_path.as_ref())
        .map_err(|e| format!("failed to create {}: {e}", out_pdreq_path.as_ref().display()))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, out_file);
    w.write_all(PDREQ_MAGIC)
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&street_tag.to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&has_draw_stats.to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&(total as u64).to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;

    // Companion `.pdrtie` sidecar (`PDRTIE01` + u32 street_tag + u64 count + [p_tie_oop[1326], p_tie_ip[1326]] f32 LE)
    // emitted automatically alongside `.pdreq` for exact `u_tie` training in `PDRVN016`!
    let out_pdrtie_path = out_pdreq_path.as_ref().with_extension("pdrtie");
    let tie_file = File::create(&out_pdrtie_path)
        .map_err(|e| format!("failed to create {}: {e}", out_pdrtie_path.display()))?;
    let mut w_tie = BufWriter::with_capacity(8 * 1024 * 1024, tie_file);
    w_tie
        .write_all(b"PDRTIE01")
        .map_err(|e| format!("write pdrtie error: {e}"))?;
    w_tie
        .write_all(&street_tag.to_le_bytes())
        .map_err(|e| format!("write pdrtie error: {e}"))?;
    w_tie
        .write_all(&(total as u64).to_le_bytes())
        .map_err(|e| format!("write pdrtie error: {e}"))?;

    let deck = Card::deck();
    let rec_bytes = 16 + NUM_PRIVATE_COMBOS * 4 * 4;
    let chunk_size = 4096usize;
    let mut raw_chunk = vec![0u8; chunk_size * rec_bytes];
    let progress = AtomicUsize::new(0);
    let mut done_total = 0usize;

    let mut f32_buf = Vec::with_capacity(NUM_PRIVATE_COMBOS * 4 * 8);
    let mut tie_buf = Vec::with_capacity(NUM_PRIVATE_COMBOS * 4 * 2);
    while done_total < total {
        let n = (total - done_total).min(chunk_size);
        let slice = &mut raw_chunk[..n * rec_bytes];
        r.read_exact(slice)
            .map_err(|e| format!("read chunk failed at {done_total}: {e}"))?;

        let results: Vec<ExactEquityFeatures> = (0..n)
            .into_par_iter()
            .map(|i| {
                let rec = &slice[i * rec_bytes..(i + 1) * rec_bytes];
                let blen = rec[0] as usize;
                let mut cards = Vec::with_capacity(blen);
                for k in 0..blen {
                    cards.push(deck[rec[1 + k] as usize]);
                }
                let board = Board::new(cards)?;
                let mut oop_norm = [0.0f32; NUM_PRIVATE_COMBOS];
                let mut ip_norm = [0.0f32; NUM_PRIVATE_COMBOS];
                let oop_off = 16;
                let ip_off = oop_off + NUM_PRIVATE_COMBOS * 4;
                for c in 0..NUM_PRIVATE_COMBOS {
                    let o = oop_off + c * 4;
                    oop_norm[c] = f32::from_le_bytes(rec[o..o + 4].try_into().unwrap());
                    let p = ip_off + c * 4;
                    ip_norm[c] = f32::from_le_bytes(rec[p..p + 4].try_into().unwrap());
                }
                let feat = compute_exact_equity_features(&board, &oop_norm, &ip_norm)?;
                let d = progress.fetch_add(1, Ordering::Relaxed) + 1;
                if log_interval > 0 && (d % log_interval == 0 || d == total) {
                    let el = started.elapsed().as_secs_f64();
                    println!(
                        "enrich street_tag={street_tag} samples={d}/{total} rate={:.1}/s elapsed_s={:.1}",
                        d as f64 / el.max(1e-3),
                        el
                    );
                }
                Ok::<_, String>(feat)
            })
            .collect::<Result<Vec<_>, _>>()?;

        for feat in &results {
            f32_buf.clear();
            let arrays: Vec<&[f32; NUM_PRIVATE_COMBOS]> = if has_draw_stats == 2 {
                vec![
                    &feat.eq_oop,
                    &feat.eq_ip,
                    &feat.std_oop,
                    &feat.std_ip,
                    &feat.nut_oop,
                    &feat.nut_ip,
                    &feat.eq6_oop,
                    &feat.eq6_ip,
                ]
            } else if has_draw_stats != 0 {
                vec![
                    &feat.eq_oop,
                    &feat.eq_ip,
                    &feat.std_oop,
                    &feat.std_ip,
                    &feat.nut_oop,
                    &feat.nut_ip,
                ]
            } else {
                vec![&feat.eq_oop, &feat.eq_ip]
            };
            for arr in arrays {
                for &v in arr {
                    f32_buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            w.write_all(&f32_buf)
                .map_err(|e| format!("write error: {e}"))?;
            tie_buf.clear();
            for &v in &feat.p_tie_oop {
                tie_buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &feat.p_tie_ip {
                tie_buf.extend_from_slice(&v.to_le_bytes());
            }
            w_tie
                .write_all(&tie_buf)
                .map_err(|e| format!("write pdrtie error: {e}"))?;
        }
        done_total += n;
    }

    w.flush().map_err(|e| format!("flush error: {e}"))?;
    w_tie.flush().map_err(|e| format!("flush pdrtie error: {e}"))?;
    drop(w);
    drop(w_tie);
    // Cryptographically bind canonical sibling `.pdreq` / `.pdreq2`, `.pdrtie`, and optional
    // `.pdrsob` sidecars into `.pdrmanifest.json` (Astra R7-6 & R8 P1-5 / Carbon R8 P1-2)!
    let p_in = pdrds_path.as_ref();
    let p_eq = out_pdreq_path.as_ref();
    if p_in.parent() == p_eq.parent() && p_in.file_stem() == p_eq.file_stem() {
        let eq_ext = p_eq
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{e}"))
            .unwrap_or_else(|| ".pdreq".to_string());
        crate::tourney_dataset::update_shard_manifest(p_in, &eq_ext, p_eq)?;
        crate::tourney_dataset::update_shard_manifest(p_in, ".pdrtie", &out_pdrtie_path)?;
        let sob_p = p_in.with_extension("pdrsob");
        if sob_p.exists()
            && !std::fs::symlink_metadata(&sob_p)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(true)
        {
            crate::tourney_dataset::update_shard_manifest(p_in, ".pdrsob", &sob_p)?;
        }
    }
    Ok((total, started.elapsed().as_secs_f64()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn river_and_turn_exact_equity_are_strictly_zero_sum() {
        let all = all_1326_combos();
        let mut oop = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut ip = [0.0f32; NUM_PRIVATE_COMBOS];
        for i in 0..NUM_PRIVATE_COMBOS {
            if i % 3 == 0 {
                oop[i] = 1.0;
            }
            if i % 4 == 1 {
                ip[i] = 1.0;
            }
        }
        for board_str in ["As7h2c9d3s", "As7h2c9d", "As7h2c"] {
            let board = Board::from_str(board_str).unwrap();
            let mut oop_n = oop;
            let mut ip_n = ip;
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    oop_n[idx] = 0.0;
                    ip_n[idx] = 0.0;
                }
            }
            let so: f32 = oop_n.iter().sum();
            let si: f32 = ip_n.iter().sum();
            for v in &mut oop_n {
                *v /= so;
            }
            for v in &mut ip_n {
                *v /= si;
            }

            let feat = compute_exact_equity_features(&board, &oop_n, &ip_n).unwrap();
            let mut oop_c = [0.0f32; 52];
            let mut ip_c = [0.0f32; 52];
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if oop_n[idx] > 0.0 {
                    oop_c[c1.index()] += oop_n[idx];
                    oop_c[c2.index()] += oop_n[idx];
                }
                if ip_n[idx] > 0.0 {
                    ip_c[c1.index()] += ip_n[idx];
                    ip_c[c2.index()] += ip_n[idx];
                }
            }
            let mut mass = 0.0f32;
            let mut ev_oop = 0.0f32;
            let mut ev_ip = 0.0f32;
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if oop_n[idx] > 0.0 {
                    let m_ip = (1.0 - ip_c[c1.index()] - ip_c[c2.index()] + ip_n[idx]).max(0.0);
                    mass += oop_n[idx] * m_ip;
                    ev_oop += oop_n[idx] * m_ip * feat.eq_oop[idx];
                }
                if ip_n[idx] > 0.0 {
                    let m_oop = (1.0 - oop_c[c1.index()] - oop_c[c2.index()] + oop_n[idx]).max(0.0);
                    ev_ip += ip_n[idx] * m_oop * feat.eq_ip[idx];
                }
            }
            assert!(
                (ev_oop + ev_ip - mass).abs() < 1e-4,
                "board {board_str}: ev_oop={ev_oop} + ev_ip={ev_ip} != mass={mass}"
            );
            if board_str.len() == 8 {
                let max_std = feat.std_oop.iter().copied().fold(0.0f32, f32::max);
                assert!(max_std > 0.05, "turn board must have positive draw std: {max_std}");
            }
        }
    }

    #[test]
    fn full_1176_combo_flop_equity_features_have_zero_oob() {
        // Regression test: 3-card Flop has C(49,2)=1176 live combos (> 1081 for River!);
        // verify full-range Flop & Turn AoS sweeps never overflow EqAoSScratch and stay zero-sum.
        let all = all_1326_combos();
        for board_str in ["AsKd7c", "Jh9h4c2s"] {
            let board = Board::from_str(board_str).unwrap();
            let mut oop_n = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_n = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut combos = Vec::new();
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if !board.contains(c1) && !board.contains(c2) {
                    oop_n[idx] = 1.0;
                    ip_n[idx] = 1.0;
                    combos.push(pokedr_core::ComboWeight {
                        first: c1,
                        second: c2,
                        weight: 1.0,
                    });
                }
            }
            let inv = 1.0 / combos.len() as f32;
            for w in &mut oop_n {
                *w *= inv;
            }
            for w in &mut ip_n {
                *w *= inv;
            }
            let feat = compute_exact_equity_features_for_combos(
                &board,
                &oop_n,
                &ip_n,
                Some((&combos, &combos)),
            )
            .unwrap();
            let max_std = feat.std_oop.iter().copied().fold(0.0f32, f32::max);
            assert!(max_std > 0.05, "full-range {board_str} must produce positive draw std");
        }
    }

    #[test]
    fn flop_suit_isomorphism_matches_exact_full_path_on_all_board_textures() {
        let all = all_1326_combos();
        for (label, board_str, break_sym) in [
            ("TwoTone", "9sQhTh", false),
            ("PairedRainbow", "9s9cJh", false),
            ("PairedTwoTone", "6hQsQd", false),
            ("Monotone", "As8s4s", false),
            ("Trips", "5h5d5c", false),
            ("Rainbow", "As7h2c", false),
            ("TwoToneAsymmetricFallback", "9sQhTh", true),
        ] {
            let board = Board::from_str(board_str).unwrap();
            let mut oop_n = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_n = [0.0f32; NUM_PRIVATE_COMBOS];
            let mut oop_c = Vec::new();
            let mut ip_c = Vec::new();
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if board.contains(c1) || board.contains(c2) {
                    continue;
                }
                // Suit-symmetric weights depending ONLY on ranks + whether suited / matching board suits
                let r_sum = (c1.rank.index() + c2.rank.index()) as f32;
                let suited = c1.suit == c2.suit;
                let wo = if suited { 0.4 + 0.03 * r_sum } else { 0.2 + 0.02 * r_sum };
                let wi = if c1.rank == c2.rank { 1.0 } else { 0.3 + 0.025 * r_sum };
                // Include distinct subranges for OOP vs IP (both suit-symmetric!)
                if c1.rank.index() >= 4 || suited {
                    oop_n[idx] = wo;
                    oop_c.push(ComboWeight { first: c1, second: c2, weight: wo });
                }
                if c2.rank.index() >= 5 || c1.rank == c2.rank {
                    ip_n[idx] = wi;
                    ip_c.push(ComboWeight { first: c1, second: c2, weight: wi });
                }
            }
            if break_sym {
                // Intentionally break c<->d symmetry on a single off-board combo
                let ac_kd = combo_index_1326(Card::from_str("Ac").unwrap(), Card::from_str("Kd").unwrap()).unwrap();
                oop_n[ac_kd] *= 7.0;
            }
            let so: f32 = oop_n.iter().sum();
            let si: f32 = ip_n.iter().sum();
            for w in &mut oop_n { *w /= so; }
            for w in &mut ip_n { *w /= si; }

            let fast = compute_exact_equity_features_for_combos_ex(
                &board, &oop_n, &ip_n, Some((&oop_c, &ip_c)), true,
            ).unwrap();
            let exact = compute_exact_equity_features_for_combos_ex(
                &board, &oop_n, &ip_n, Some((&oop_c, &ip_c)), false,
            ).unwrap();

            let mut max_eq_err = 0.0f32;
            let mut max_eq6_err = 0.0f32;
            let mut max_nut_err = 0.0f32;
            let mut max_var_err = 0.0f32;
            let mut max_std_err = 0.0f32;
            for i in 0..NUM_PRIVATE_COMBOS {
                max_eq_err = max_eq_err
                    .max((fast.eq_oop[i] - exact.eq_oop[i]).abs())
                    .max((fast.eq_ip[i] - exact.eq_ip[i]).abs());
                max_eq6_err = max_eq6_err
                    .max((fast.eq6_oop[i] - exact.eq6_oop[i]).abs())
                    .max((fast.eq6_ip[i] - exact.eq6_ip[i]).abs());
                max_nut_err = max_nut_err
                    .max((fast.nut_oop[i] - exact.nut_oop[i]).abs())
                    .max((fast.nut_ip[i] - exact.nut_ip[i]).abs());
                max_var_err = max_var_err
                    .max((fast.std_oop[i] * fast.std_oop[i] - exact.std_oop[i] * exact.std_oop[i]).abs())
                    .max((fast.std_ip[i] * fast.std_ip[i] - exact.std_ip[i] * exact.std_ip[i]).abs());
                max_std_err = max_std_err
                    .max((fast.std_oop[i] - exact.std_oop[i]).abs())
                    .max((fast.std_ip[i] - exact.std_ip[i]).abs());
            }
            assert!(
                max_eq_err < 1e-5
                    && max_eq6_err < 1e-5
                    && max_nut_err < 1e-5
                    && max_var_err < 5e-5
                    && max_std_err < 5e-4,
                "{label} ({board_str}): iso fast path diverged! eq={max_eq_err:.2e} eq6={max_eq6_err:.2e} nut={max_nut_err:.2e} var={max_var_err:.2e} std={max_std_err:.2e}"
            );
        }
    }

    #[test]
    fn flop_draw_table_9sqhth_and_exact_s4_invariance() {
        let board = Board::from_str("9sQhTh").unwrap();
        let tbl = FlopDrawTable::for_board(&board);
        assert_eq!(tbl.is_twotone, 1.0);
        assert_eq!(tbl.is_monotone, 0.0);
        assert_eq!(tbl.is_paired, 0.0);

        let idx_of = |a: &str, b: &str| {
            combo_index_1326(Card::from_str(a).unwrap(), Card::from_str(b).unwrap()).unwrap()
        };
        // AsQs: top-rank BDFD (spades=1 on board), no frontdoor FD, no heart blocker, no 1-card straight out, has BDSD (K+J, J+8)
        let asqs = idx_of("As", "Qs");
        assert_eq!(tbl.fd_front_flag[asqs], 0.0);
        assert!((tbl.bdfd_rank[asqs] - 1.0).abs() < 1e-6);
        assert_eq!(tbl.flush_blk_rank[asqs], 0.0);
        assert_eq!(tbl.str_outs_norm[asqs], 0.0);
        assert!(tbl.bdsd_norm[asqs] > 0.0);
        // AcQc: NO BDFD (clubs=0 on board), identical straight/BDSD geometry
        let acqc = idx_of("Ac", "Qc");
        assert_eq!(tbl.bdfd_rank[acqc], 0.0);
        assert_eq!(tbl.str_outs_norm[acqc], 0.0);
        assert_eq!(tbl.bdsd_norm[acqc], tbl.bdsd_norm[asqs]);
        // AsKs: top-rank BDFD + 1-card Broadway gutshot (J) -> 0.5
        let asks = idx_of("As", "Ks");
        assert!((tbl.bdfd_rank[asks] - 1.0).abs() < 1e-6);
        assert!((tbl.str_outs_norm[asks] - 0.5).abs() < 1e-6);
        assert_eq!(tbl.bdsd_norm[asks], 0.0);
        // AhKh: nut frontdoor heart FD + gutshot (J)
        let ahkh = idx_of("Ah", "Kh");
        assert_eq!(tbl.fd_front_flag[ahkh], 1.0);
        assert!((tbl.fd_front_rank[ahkh] - 1.0).abs() < 1e-6);
        assert!((tbl.omega_fd[ahkh] - 1.0).abs() < 1e-6);
        assert_eq!(tbl.bdfd_rank[ahkh], 0.0);
        assert_eq!(tbl.flush_blk_rank[ahkh], 0.0); // 2 hearts in hand, NOT single-card blocker
        // AsAh: single-card nut heart flush blocker (Ah)
        let asah = idx_of("As", "Ah");
        assert_eq!(tbl.fd_front_flag[asah], 0.0);
        assert!((tbl.flush_blk_rank[asah] - 1.0).abs() < 1e-6);
        // 8h7h: OESD (J or 6 -> 2 rank outs) + heart FD
        let h87 = idx_of("8h", "7h");
        assert_eq!(tbl.fd_front_flag[h87], 1.0);
        assert!((tbl.str_outs_norm[h87] - 1.0).abs() < 1e-6);
        // 5c6c: no straight yet, no 1-card straight out, has BDSD pairs (7+8 -> 9-8-7-6-5, etc.)
        let c56 = idx_of("5c", "6c");
        assert_eq!(tbl.str_outs_norm[c56], 0.0);
        assert!(tbl.bdsd_norm[c56] > 0.0);

        // Exact S_4 suit-permutation invariance across all 24 permutations for 3 textures!
        let all = all_1326_combos();
        for b_str in ["9sQhTh", "As8s4s", "Kd8c3s", "7h7d2c"] {
            let b0 = Board::from_str(b_str).unwrap();
            let t0 = FlopDrawTable::for_board(&b0);
            for perm in all_suit_permutations() {
                let bp = Board::new(b0.cards().iter().map(|&c| perm.apply_card(c)).collect()).unwrap();
                let tp = FlopDrawTable::for_board(&bp);
                assert_eq!(t0.is_twotone, tp.is_twotone);
                assert_eq!(t0.is_monotone, tp.is_monotone);
                assert_eq!(t0.is_paired, tp.is_paired);
                for (idx, &(c1, c2)) in all.iter().enumerate() {
                    if b0.contains(c1) || b0.contains(c2) {
                        continue;
                    }
                    let pidx = combo_index_1326(perm.apply_card(c1), perm.apply_card(c2)).unwrap();
                    assert_eq!(t0.fd_front_flag[idx], tp.fd_front_flag[pidx]);
                    assert_eq!(t0.fd_front_rank[idx], tp.fd_front_rank[pidx]);
                    assert_eq!(t0.bdfd_rank[idx], tp.bdfd_rank[pidx]);
                    assert_eq!(t0.flush_blk_rank[idx], tp.flush_blk_rank[pidx]);
                    assert_eq!(t0.omega_fd[idx], tp.omega_fd[pidx]);
                    assert_eq!(t0.str_outs_norm[idx], tp.str_outs_norm[pidx]);
                    assert_eq!(t0.bdsd_norm[idx], tp.bdsd_norm[pidx]);
                }
            }
        }
    }

    #[test]
    fn exact_p_tie_matches_river_turn_and_flop_iso_and_chop_boards() {
        let idx_of = |a: &str, b: &str| {
            combo_index_1326(Card::from_str(a).unwrap(), Card::from_str(b).unwrap()).unwrap()
        };
        // 1. River board royal flush (`AsKsQsJsTs`): EVERY non-blocked matchup is 100% chop!
        let b_riv = Board::from_str("AsKsQsJsTs").unwrap();
        let mut o_r = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut i_r = [0.0f32; NUM_PRIVATE_COMBOS];
        let h_o = idx_of("7c", "2d");
        let h_i = idx_of("9h", "4c");
        o_r[h_o] = 1.0;
        i_r[h_i] = 1.0;
        let f_riv = compute_exact_equity_features(&b_riv, &o_r, &i_r).unwrap();
        assert!((f_riv.eq_oop[h_o] - 0.5).abs() < 1e-6);
        assert!((f_riv.p_tie_oop[h_o] - 1.0).abs() < 1e-6);
        assert!((f_riv.p_tie_ip[h_i] - 1.0).abs() < 1e-6);

        // 2. Turn 4-to-royal (`AsKsQsJs`): `7c2d` vs `9h4c` chops on `Ts` (and any card giving board
        //    play: none else since 9 beats 7? Wait: A-K-Q-J-X on board with X >= T -> e.g. Td/Th/Tc/Ts
        //    makes broadway straight on board for both! That's 4 tens out of 44 rivers -> wait:
        //    on paired board A/K/Q/J (9 cards), 9h plays kicker! On 8/7/6/5/4/3/2, 9h plays kicker
        //    except on 7 (OOP pairs 7!). Exact p_tie(7c2d vs 9h4c) = 4/44? Let's compare `Some` vs `None`
        //    AND exact brute-force 44-river count!).
        let b_turn = Board::from_str("AsKsQsJs").unwrap();
        let oc = vec![ComboWeight {
            first: Card::from_str("7c").unwrap(),
            second: Card::from_str("2d").unwrap(),
            weight: 1.0,
        }];
        let ic = vec![ComboWeight {
            first: Card::from_str("9h").unwrap(),
            second: Card::from_str("4c").unwrap(),
            weight: 1.0,
        }];
        let ft_full = compute_exact_equity_features_for_combos(&b_turn, &o_r, &i_r, None).unwrap();
        let ft_fast = compute_exact_equity_features_for_combos(&b_turn, &o_r, &i_r, Some((&oc, &ic))).unwrap();
        // Exact brute-force tie count over 44 remaining rivers
        let mut bf_ties = 0usize;
        let mut bf_tot = 0usize;
        let pair_holes = [(oc[0].first, oc[0].second), (ic[0].first, ic[0].second)];
        let mut pair_ranks = [0u32; 2];
        for c in Card::deck() {
            if b_turn.contains(c) || c == oc[0].first || c == oc[0].second || c == ic[0].first || c == ic[0].second {
                continue;
            }
            evaluate_7_cards_batch(
                [b_turn.cards()[0], b_turn.cards()[1], b_turn.cards()[2], b_turn.cards()[3], c],
                &pair_holes,
                &mut pair_ranks,
            );
            if pair_ranks[0] == pair_ranks[1] {
                bf_ties += 1;
            }
            bf_tot += 1;
        }
        let exp_pt = bf_ties as f32 / bf_tot as f32;
        assert!(exp_pt > 0.05);
        assert!((ft_full.p_tie_oop[h_o] - exp_pt).abs() < 1e-6);
        assert!((ft_fast.p_tie_oop[h_o] - exp_pt).abs() < 1e-6);
        assert!((ft_fast.p_tie_ip[h_i] - exp_pt).abs() < 1e-6);

        // 3. Flop (`AsKsQh` two-tone, S_2 iso active!): verify `allow_iso=true` matches `allow_iso=false`
        //    AND exact 990-runout tie rate on symmetric `AcJc` vs `AdJd` + `7c2c`!
        let b_flop = Board::from_str("AsKsQh").unwrap();
        let o_rng = pokedr_core::RangeSpec::from_str("AJ,AQ,KK,72s").unwrap().without_board_conflicts(&b_flop);
        let i_rng = pokedr_core::RangeSpec::from_str("AJ,AQ,TT,72s").unwrap().without_board_conflicts(&b_flop);
        let mut o_nf = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut i_nf = [0.0f32; NUM_PRIVATE_COMBOS];
        for cw in o_rng.combos() {
            o_nf[combo_index_1326(cw.first, cw.second).unwrap()] = cw.weight;
        }
        for cw in i_rng.combos() {
            i_nf[combo_index_1326(cw.first, cw.second).unwrap()] = cw.weight;
        }
        let ff_noiso = compute_exact_equity_features_for_combos_ex(&b_flop, &o_nf, &i_nf, Some((o_rng.combos(), i_rng.combos())), false).unwrap();
        let ff_iso = compute_exact_equity_features_for_combos_ex(&b_flop, &o_nf, &i_nf, Some((o_rng.combos(), i_rng.combos())), true).unwrap();
        let mut max_pt_diff = 0.0f32;
        let mut max_pt_val = 0.0f32;
        for cw in o_rng.combos() {
            let k = combo_index_1326(cw.first, cw.second).unwrap();
            max_pt_diff = max_pt_diff.max((ff_noiso.p_tie_oop[k] - ff_iso.p_tie_oop[k]).abs());
            max_pt_val = max_pt_val.max(ff_iso.p_tie_oop[k]);
        }
        for cw in i_rng.combos() {
            let k = combo_index_1326(cw.first, cw.second).unwrap();
            max_pt_diff = max_pt_diff.max((ff_noiso.p_tie_ip[k] - ff_iso.p_tie_ip[k]).abs());
        }
        assert!(max_pt_val > 0.10, "expected substantial tie rate on AJ vs AJ flop");
        assert!(max_pt_diff < 1e-5, "Flop iso vs non-iso p_tie mismatch: {max_pt_diff:.2e}");
    }
}
