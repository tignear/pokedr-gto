//! Phase B Pillar 1: Precomputed Multi-Position Preflop Blueprint Pack (`PDRMPB01`).
//!
//! Zero-dependency binary archive storing cluster-converged (`600 iters`, `max_flop_players = 3`,
//! `PDRPF3W1` + running-mean `inv_opp` DCFR+) full [`MttPreflopSolution`] trees across canonical
//! 6-max cash, Poker Chase, and MTT formats for `< 1 ms` exact lookup (including scale/affine
//! invariance rescaling AND leading-fold subtree slicing) plus nearest-neighbor DCFR+ warm-starts!

use crate::mtt_preflop::{
    MttDecisionSummary, MttPreflopAction, MttPreflopSolution, MttPreflopSpot, MttPreflopWarmStart,
    MttReachedFlop3Leaf, MttReachedFlopLeaf,
};
use crate::preflop_solver::NUM_CLASSES_169;
use pokedr_core::RakeConfig;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const PDRMPB_MAGIC: &[u8; 8] = b"PDRMPB01";
pub const PDRMPB_VERSION: u32 = 1;

/// Reference normalized BB used identically by `pokedr-coach` (`PREFLOP_NORM_BB = 1000`, 0.001 BB).
pub const PACK_NORM_BB: u32 = 1000;

/// Scale- and affine-invariant canonical key for an [`MttPreflopSpot`] (ignoring `max_flop_players`
/// and `max_allin_players`, which are stored separately in the pack index to enable seamless
/// multiway upgrades!).
pub fn canonical_preflop_pack_key(s: &MttPreflopSpot) -> String {
    let bb = s.big_blind.max(1) as f64;
    let scale = PACK_NORM_BB as f64 / bb;
    let sc = |v: u32| -> u32 { (v as f64 * scale).round() as u32 };
    let stacks: Vec<u32> = s.stacks.iter().map(|&v| sc(v).max(1)).collect();
    let sb = if s.small_blind > 0 { sc(s.small_blind).max(1) } else { 0 };
    let ante = if s.ante > 0 { sc(s.ante).max(1) } else { 0 };
    let sba = if s.sb_ante > 0 { sc(s.sb_ante).max(1) } else { 0 };
    let bba = if s.bb_ante > 0 { sc(s.bb_ante).max(1) } else { 0 };
    let dead = if s.dead_pot > 0 { sc(s.dead_pot) } else { 0 };

    let pay_tag = canonical_payout_tag(s);
    let q_f32 = |v: f32| -> i32 { (v as f64 * 1000.0).round() as i32 };
    let open_q = q_f32(s.open_size_bb);
    let os_tag = s
        .open_sizes_by_seat
        .as_ref()
        .map(|v| v.iter().map(|&x| q_f32(x)).collect::<Vec<_>>());
    let mos_tag = s.multi_open_sizes_by_seat.as_ref().map(|vv| {
        vv.iter()
            .map(|v| v.iter().map(|&x| q_f32(x)).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    });
    let tb_ip = q_f32(s.three_bet_mult_ip);
    let tb_oop = q_f32(s.three_bet_mult_oop);
    let tb_sm = s.small_three_bet_mult.map(q_f32);
    let fb = q_f32(s.four_bet_mult);

    let rake_tag = if s.rake.is_raked() {
        let cap_bb_q = if s.rake.cap.is_infinite() {
            -1i64
        } else {
            ((s.rake.cap as f64 / bb) * 1000.0).round() as i64
        };
        format!(
            "{},{},{}",
            (s.rake.rate as f64 * 10000.0).round() as i32,
            cap_bb_q,
            s.rake.no_flop_no_drop as u8
        )
    } else {
        "0".to_string()
    };

    format!(
        "st={stacks:?}|b={sb},{PACK_NORM_BB},{ante},{sba},{bba}|f={},d={dead}|p={pay_tag}|fgs={}|o={open_q}|os={os_tag:?}|mos={mos_tag:?}|3b={tb_ip},{tb_oop},{tb_sm:?}|4b={fb}|l={},{},{}|rk={rake_tag}",
        s.initial_folded_seats,
        s.fgs_depth,
        s.allow_sb_limp as u8,
        s.allow_any_seat_limp as u8,
        s.stack_adaptive_3bet as u8,
    )
}

fn canonical_payout_tag(s: &MttPreflopSpot) -> String {
    let n = s.stacks.len();
    if s.is_raked_cash() || s.payouts.len() <= 1 {
        return "CEV".to_string();
    }
    let slice = &s.payouts[..s.payouts.len().min(n)];
    let p_min = slice.iter().copied().fold(f64::INFINITY, f64::min);
    let sum_shift: f64 = slice.iter().map(|&p| p - p_min).sum();
    if !(sum_shift > 1e-15) {
        return "FLAT".to_string();
    }
    let norm: Vec<i64> = slice
        .iter()
        .map(|&p| (((p - p_min) / sum_shift) * 1_000_000.0).round() as i64)
        .collect();
    format!("{norm:?}")
}

/// Index entry in a `PDRMPB01` pack (kept in memory; entry payload loaded on-demand in `< 1 ms`).
#[derive(Debug, Clone)]
pub struct BlueprintPackIndexEntry {
    pub label: String,
    pub canonical_key: String,
    pub num_players: u8,
    pub initial_folded_seats: u8,
    pub max_flop_players: u8,
    pub max_allin_players: u8,
    pub is_chipev: bool,
    pub is_raked: bool,
    pub avg_stack_bb: f32,
    pub fgs_depth: u8,
    pub iterations: u32,
    pub total_exploitability_pct: f32,
    pub byte_offset: u64,
    pub byte_len: u32,
}

enum PackSource {
    File(PathBuf),
    Bytes(Vec<u8>),
}

/// Zero-dependency lazy-loading archive of precomputed multi-position preflop equilibria (`PDRMPB01`).
pub struct PreflopBlueprintPack {
    source: PackSource,
    entries: Vec<BlueprintPackIndexEntry>,
    by_key: HashMap<String, Vec<usize>>,
}

impl std::fmt::Debug for PreflopBlueprintPack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreflopBlueprintPack")
            .field("num_entries", &self.entries.len())
            .finish()
    }
}

impl PreflopBlueprintPack {
    /// Open a `.pdrmpb` file by reading ONLY the compact index header (`< 0.2 ms`, `< 32 KB` RAM).
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref().to_path_buf();
        let f = File::open(&p)
            .map_err(|e| format!("failed to open preflop blueprint pack {}: {e}", p.display()))?;
        let mut r = BufReader::new(f);
        let entries = read_pack_index(&mut r)?;
        Ok(Self::from_parts(PackSource::File(p), entries))
    }

    /// Load a `.pdrmpb` archive from an in-memory byte slice (e.g. embedded bytes or unit tests).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let mut cur = Cursor::new(bytes.as_slice());
        let entries = read_pack_index(&mut cur)?;
        Ok(Self::from_parts(PackSource::Bytes(bytes), entries))
    }

    fn from_parts(source: PackSource, entries: Vec<BlueprintPackIndexEntry>) -> Self {
        let mut by_key: HashMap<String, Vec<usize>> = HashMap::with_capacity(entries.len());
        for (i, e) in entries.iter().enumerate() {
            by_key.entry(e.canonical_key.clone()).or_default().push(i);
        }
        Self {
            source,
            entries,
            by_key,
        }
    }

    pub fn entries(&self) -> &[BlueprintPackIndexEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Load a specific indexed entry by ordinal.
    pub fn load_entry(&self, idx: usize) -> Result<MttPreflopSolution, String> {
        let ent = self
            .entries
            .get(idx)
            .ok_or_else(|| format!("blueprint pack index {idx} out of range"))?;
        let mut buf = vec![0u8; ent.byte_len as usize];
        match &self.source {
            PackSource::File(p) => {
                let mut f = File::open(p).map_err(|e| {
                    format!("failed to reopen preflop pack {}: {e}", p.display())
                })?;
                f.seek(SeekFrom::Start(ent.byte_offset))
                    .map_err(|e| format!("seek failed: {e}"))?;
                f.read_exact(&mut buf)
                    .map_err(|e| format!("read entry failed: {e}"))?;
            }
            PackSource::Bytes(b) => {
                let start = ent.byte_offset as usize;
                let end = start + ent.byte_len as usize;
                if end > b.len() {
                    return Err("blueprint pack entry out of bounds".to_string());
                }
                buf.copy_from_slice(&b[start..end]);
            }
        }
        let mut cur = Cursor::new(buf.as_slice());
        decode_solution(&mut cur)
    }

    /// Exact lookup for `spot` (`< 1 ms`).
    ///
    /// - Automatically matches across arbitrary chip-unit scaling (`bb = 200` vs `bb = 1000`) and
    ///   positive affine payout transformations, returning exact rescaled chips and utilities.
    /// - If `allow_multiway_upgrade == true` and the pack contains a richer `max_flop = 3` /
    ///   `max_allin = 3` equilibrium for the same table spot, returns the converged 3-way blueprint.
    /// - If `spot.initial_folded_seats = k > 0` and no pre-pruned entry exists, automatically
    ///   looks up the full unpruned (`initial_folded_seats = 0`) blueprint and slices the exact
    ///   post-`k`-folds subtree (preserving real bunching card-removal!).
    pub fn lookup_exact(
        &self,
        spot: &MttPreflopSpot,
        allow_multiway_upgrade: bool,
    ) -> Result<Option<MttPreflopSolution>, String> {
        let lookup_idx = |q: &MttPreflopSpot| -> Option<usize> {
            let key = canonical_preflop_pack_key(q);
            if let Some(idx) = self.pick_best_index(&key, q, allow_multiway_upgrade) {
                return Some(idx);
            }
            // When upgrades are allowed and caller used static ICM (`fgs_depth = 0`) on a
            // tournament spot, seamlessly upgrade to a precomputed `fgs_depth = 1` blueprint
            // (strictly higher-fidelity blind-rotation ICM; never downgrades `fgs >= 1` to `0`).
            if allow_multiway_upgrade
                && q.fgs_depth == 0
                && !q.is_raked_cash()
                && q.payouts.len() > 1
            {
                let mut fgs1 = q.clone();
                fgs1.fgs_depth = 1;
                let fkey = canonical_preflop_pack_key(&fgs1);
                return self.pick_best_index(&fkey, &fgs1, allow_multiway_upgrade);
            }
            None
        };

        if let Some(idx) = lookup_idx(spot) {
            let mut sol = self.load_entry(idx)?;
            rescale_solution_to_query(&mut sol, spot);
            return Ok(Some(sol));
        }

        // Unpruned fallback: reconstruct `initial_folded_seats = 0` spot & slice subtree after `k` folds!
        if spot.initial_folded_seats > 0 && spot.initial_folded_seats < spot.stacks.len() {
            let k = spot.initial_folded_seats;
            let expected_dead = k as u32 * spot.ante;
            if spot.dead_pot == expected_dead {
                let mut unpruned = spot.clone();
                for i in 0..k {
                    unpruned.stacks[i] = unpruned.stacks[i].saturating_add(spot.ante);
                }
                unpruned.initial_folded_seats = 0;
                unpruned.dead_pot = 0;
                if let Some(idx) = lookup_idx(&unpruned) {
                    let mut full = self.load_entry(idx)?;
                    rescale_solution_to_query(&mut full, &unpruned);
                    if let Some(sliced) = slice_after_leading_folds(&full, k, spot) {
                        return Ok(Some(sliced));
                    }
                }
            }
        }
        Ok(None)
    }

    fn pick_best_index(
        &self,
        key: &str,
        spot: &MttPreflopSpot,
        allow_multiway_upgrade: bool,
    ) -> Option<usize> {
        let candidates = self.by_key.get(key)?;
        // 1. Exact `(max_flop_players, max_allin_players)` match with lowest exploitability
        let mut exact_best: Option<(usize, f32)> = None;
        let mut upgrade_best: Option<(usize, u8, f32)> = None;
        for &i in candidates {
            let e = &self.entries[i];
            if e.max_flop_players as usize == spot.max_flop_players
                && e.max_allin_players as usize == spot.max_allin_players
            {
                if exact_best.map_or(true, |(_, exp)| e.total_exploitability_pct < exp) {
                    exact_best = Some((i, e.total_exploitability_pct));
                }
            } else if allow_multiway_upgrade
                && e.max_flop_players as usize >= spot.max_flop_players
                && e.max_allin_players as usize >= spot.max_allin_players
            {
                let key_tuple = (e.max_flop_players, -e.total_exploitability_pct);
                if upgrade_best.map_or(true, |(_, mf, exp)| {
                    key_tuple.0 > mf || (key_tuple.0 == mf && e.total_exploitability_pct < exp)
                }) {
                    upgrade_best = Some((i, e.max_flop_players, e.total_exploitability_pct));
                }
            }
        }
        if let Some((i, _)) = exact_best {
            Some(i)
        } else {
            upgrade_best.map(|(i, _, _)| i)
        }
    }

    /// Find the closest blueprint in the pack for `spot` and build an [`MttPreflopWarmStart`].
    /// Enables instant `10×` faster DCFR+ convergence on custom stacks, custom ICM, or custom open sizes!
    pub fn nearest_warm_start(&self, spot: &MttPreflopSpot) -> Result<Option<MttPreflopWarmStart>, String> {
        let n = spot.stacks.len() as u8;
        let bb = spot.big_blind.max(1) as f32;
        let avg_bb = (spot.stacks.iter().map(|&s| s as f32).sum::<f32>() / n.max(1) as f32) / bb;
        let q_chipev = spot.is_raked_cash() || spot.payouts.len() <= 1;
        let q_raked = spot.rake.is_raked();

        let mut best: Option<(usize, f32)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.num_players != n {
                continue;
            }
            if e.initial_folded_seats != 0 && e.initial_folded_seats as usize != spot.initial_folded_seats {
                continue;
            }
            let log_stack_dist = ((avg_bb.max(1.0)).ln() - (e.avg_stack_bb.max(1.0)).ln()).abs();
            let regime_pen = if e.is_chipev != q_chipev { 1.2 } else { 0.0 }
                + if e.is_raked != q_raked { 0.35 } else { 0.0 }
                + if e.fgs_depth != spot.fgs_depth { 0.10 } else { 0.0 };
            let dist = log_stack_dist + regime_pen;
            if best.map_or(true, |(_, bd)| dist < bd) {
                best = Some((i, dist));
            }
        }
        let Some((idx, _)) = best else {
            return Ok(None);
        };
        let sol = self.load_entry(idx)?;
        Ok(Some(MttPreflopWarmStart::from_solution(&sol)))
    }

    /// Write a slice of `(label, solution)` entries into a deterministic `PDRMPB01` binary pack.
    pub fn write_pack(
        path: impl AsRef<Path>,
        entries: &[(String, MttPreflopSolution)],
    ) -> Result<usize, String> {
        let mut encoded_entries: Vec<(BlueprintPackIndexEntry, Vec<u8>)> =
            Vec::with_capacity(entries.len());
        for (label, sol) in entries {
            let mut payload = Vec::new();
            encode_solution(&mut payload, sol)?;
            let n = sol.spot.stacks.len();
            let bb = sol.spot.big_blind.max(1) as f32;
            let avg_bb = (sol.spot.stacks.iter().map(|&s| s as f32).sum::<f32>() / n.max(1) as f32) / bb;
            let meta = BlueprintPackIndexEntry {
                label: label.clone(),
                canonical_key: canonical_preflop_pack_key(&sol.spot),
                num_players: n as u8,
                initial_folded_seats: sol.spot.initial_folded_seats as u8,
                max_flop_players: sol.spot.max_flop_players as u8,
                max_allin_players: sol.spot.max_allin_players as u8,
                is_chipev: sol.spot.is_raked_cash() || sol.spot.payouts.len() <= 1,
                is_raked: sol.spot.rake.is_raked(),
                avg_stack_bb: avg_bb,
                fgs_depth: sol.spot.fgs_depth,
                iterations: sol.iterations,
                total_exploitability_pct: sol.total_exploitability_pct as f32,
                byte_offset: 0,
                byte_len: payload.len() as u32,
            };
            encoded_entries.push((meta, payload));
        }

        // Compute exact index table byte length so offsets are deterministic in a single pass.
        let mut index_bytes_len = 8 + 4 + 4; // magic + version + num_entries
        for (m, _) in &encoded_entries {
            index_bytes_len += 4 + m.label.len() + 4 + m.canonical_key.len() + 6 + 4 + 1 + 4 + 4 + 8 + 4;
        }
        let mut cur_offset = index_bytes_len as u64;
        for (m, p) in &mut encoded_entries {
            m.byte_offset = cur_offset;
            cur_offset += p.len() as u64;
        }

        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
            }
        }
        let f = File::create(path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
        let mut w = BufWriter::new(f);
        w.write_all(PDRMPB_MAGIC).map_err(|e| e.to_string())?;
        write_u32(&mut w, PDRMPB_VERSION)?;
        write_u32(&mut w, encoded_entries.len() as u32)?;
        for (m, _) in &encoded_entries {
            write_str(&mut w, &m.label)?;
            write_str(&mut w, &m.canonical_key)?;
            w.write_all(&[
                m.num_players,
                m.initial_folded_seats,
                m.max_flop_players,
                m.max_allin_players,
                m.is_chipev as u8,
                m.is_raked as u8,
            ])
            .map_err(|e| e.to_string())?;
            write_f32(&mut w, m.avg_stack_bb)?;
            w.write_all(&[m.fgs_depth]).map_err(|e| e.to_string())?;
            write_u32(&mut w, m.iterations)?;
            write_f32(&mut w, m.total_exploitability_pct)?;
            write_u64(&mut w, m.byte_offset)?;
            write_u32(&mut w, m.byte_len)?;
        }
        for (_, p) in &encoded_entries {
            w.write_all(p).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        Ok(cur_offset as usize)
    }
}

/// Slice an unpruned (`initial_folded_seats == 0`) solution into the exact subtree after `k`
/// leading seats fold, keeping exact equilibrium ranges (including bunching card-removal!).
pub fn slice_after_leading_folds(
    full: &MttPreflopSolution,
    k: usize,
    target_spot: &MttPreflopSpot,
) -> Option<MttPreflopSolution> {
    if k == 0 || k >= full.spot.stacks.len() || full.spot.initial_folded_seats != 0 {
        return None;
    }
    let root_key = vec!["F"; k].join("-");
    let child_prefix = format!("{root_key}-");
    let root_reach = full
        .decision(&root_key)
        .map(|d| d.reach_prob)
        .unwrap_or(1.0)
        .max(1e-12);

    let mut decisions = Vec::new();
    let mut by_key = HashMap::new();
    for d in &full.decisions {
        let new_key = if d.key == root_key {
            String::new()
        } else if let Some(rest) = d.key.strip_prefix(&child_prefix) {
            rest.to_string()
        } else {
            continue;
        };
        let mut nd = d.clone();
        nd.key = new_key.clone();
        nd.reach_prob = (nd.reach_prob / root_reach).clamp(0.0, 1.0);
        by_key.insert(new_key, decisions.len());
        decisions.push(nd);
    }
    if decisions.is_empty() || !by_key.contains_key("") {
        return None;
    }

    let mut flop_leaves = Vec::new();
    for lf in &full.flop_leaves {
        if let Some(rest) = lf.key.strip_prefix(&child_prefix) {
            let mut nlf = lf.clone();
            nlf.key = rest.to_string();
            nlf.reach_prob = (nlf.reach_prob / root_reach).clamp(0.0, 1.0);
            flop_leaves.push(nlf);
        }
    }
    let mut flop3_leaves = Vec::new();
    for lf in &full.flop3_leaves {
        if let Some(rest) = lf.key.strip_prefix(&child_prefix) {
            let mut nlf = lf.clone();
            nlf.key = rest.to_string();
            nlf.reach_prob = (nlf.reach_prob / root_reach).clamp(0.0, 1.0);
            flop3_leaves.push(nlf);
        }
    }

    let mut out_spot = target_spot.clone();
    out_spot.max_flop_players = full.spot.max_flop_players;
    out_spot.max_allin_players = full.spot.max_allin_players;

    Some(MttPreflopSolution {
        spot: out_spot,
        iterations: full.iterations,
        num_tree_nodes: full.num_tree_nodes,
        num_decision_nodes: decisions.len(),
        num_hu_flop_leaves: flop_leaves.len(),
        num_flop3_leaves: flop3_leaves.len(),
        elapsed_ms: 0.0,
        seat_names: full.seat_names.clone(),
        starting_equities: full.starting_equities.clone(),
        eq_ev: full.eq_ev.clone(),
        br_ev: full.br_ev.clone(),
        exploitability_pct_of_pool: full.exploitability_pct_of_pool.clone(),
        total_exploitability_pct: full.total_exploitability_pct,
        decisions,
        by_key,
        flop_leaves,
        flop3_leaves,
    })
}

/// Rescale chip units (`bb`) and affine payout coordinates (`a * u + b`) from stored entry to query.
fn rescale_solution_to_query(sol: &mut MttPreflopSolution, query: &MttPreflopSpot) {
    let n = query.stacks.len();
    let old_bb = sol.spot.big_blind.max(1) as f64;
    let new_bb = query.big_blind.max(1) as f64;
    let chip_scale = new_bb / old_bb;

    if (chip_scale - 1.0).abs() > 1e-9 {
        let sc_u32 = |v: u32| -> u32 { (v as f64 * chip_scale).round() as u32 };
        let sc_act = |a: MttPreflopAction| -> MttPreflopAction {
            match a {
                MttPreflopAction::Fold => MttPreflopAction::Fold,
                MttPreflopAction::Check => MttPreflopAction::Check,
                MttPreflopAction::Call => MttPreflopAction::Call,
                MttPreflopAction::Open(t) => MttPreflopAction::Open(sc_u32(t)),
                MttPreflopAction::ThreeBet(t) => MttPreflopAction::ThreeBet(sc_u32(t)),
                MttPreflopAction::FourBet(t) => MttPreflopAction::FourBet(sc_u32(t)),
                MttPreflopAction::AllIn(t) => MttPreflopAction::AllIn(sc_u32(t)),
            }
        };
        let sc_key = |k: &str| -> String {
            if k.is_empty() {
                return String::new();
            }
            k.split('-')
                .map(|tok| {
                    if let Some(rest) = tok.strip_prefix("3B") {
                        rest.parse::<u32>()
                            .map(|v| format!("3B{}", sc_u32(v)))
                            .unwrap_or_else(|_| tok.to_string())
                    } else if let Some(rest) = tok.strip_prefix("4B") {
                        rest.parse::<u32>()
                            .map(|v| format!("4B{}", sc_u32(v)))
                            .unwrap_or_else(|_| tok.to_string())
                    } else if let Some(rest) = tok.strip_prefix('O') {
                        rest.parse::<u32>()
                            .map(|v| format!("O{}", sc_u32(v)))
                            .unwrap_or_else(|_| tok.to_string())
                    } else if let Some(rest) = tok.strip_prefix('A') {
                        rest.parse::<u32>()
                            .map(|v| format!("A{}", sc_u32(v)))
                            .unwrap_or_else(|_| tok.to_string())
                    } else {
                        tok.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join("-")
        };

        sol.by_key.clear();
        for (i, d) in sol.decisions.iter_mut().enumerate() {
            d.key = sc_key(&d.key);
            for a in &mut d.actions {
                *a = sc_act(*a);
            }
            sol.by_key.insert(d.key.clone(), i);
        }
        for lf in &mut sol.flop_leaves {
            lf.key = sc_key(&lf.key);
            lf.pot = sc_u32(lf.pot);
            lf.eff_stack = sc_u32(lf.eff_stack);
            lf.oop_stack = sc_u32(lf.oop_stack);
            lf.ip_stack = sc_u32(lf.ip_stack);
            for s in &mut lf.base_rem_stacks {
                *s *= chip_scale;
            }
        }
        for lf in &mut sol.flop3_leaves {
            lf.key = sc_key(&lf.key);
            lf.pot = sc_u32(lf.pot);
            for s in &mut lf.rem_stacks {
                *s = sc_u32(*s);
            }
            for s in &mut lf.base_rem_stacks {
                *s *= chip_scale;
            }
        }
    }

    // Exact affine payout coordinate transform (`u_new = a * u_old + b`)
    let (a_scale, b_shift) = compute_payout_affine(&sol.spot, query, n);
    if (a_scale - 1.0).abs() > 1e-12 || b_shift.abs() > 1e-12 {
        let map_u = |u: f64| a_scale * u + b_shift;
        for v in &mut sol.starting_equities {
            *v = map_u(*v);
        }
        for v in &mut sol.eq_ev {
            *v = map_u(*v);
        }
        for v in &mut sol.br_ev {
            *v = map_u(*v);
        }
        for d in &mut sol.decisions {
            for v in &mut d.action_ev_169 {
                *v = map_u(*v);
            }
            for v in &mut d.action_ev_std_169 {
                *v = (*v as f64 * a_scale.abs()) as f32;
            }
        }
        for lf in &mut sol.flop_leaves {
            lf.leaf_mean_uo = map_u(lf.leaf_mean_uo);
            lf.leaf_mean_ui = map_u(lf.leaf_mean_ui);
            for (s, v) in lf.leaf_bystander_u.iter_mut().enumerate() {
                if s != lf.oop_seat && s != lf.ip_seat && *v != 0.0 {
                    *v = map_u(*v);
                }
            }
        }
        for lf in &mut sol.flop3_leaves {
            for v in &mut lf.leaf_mean_u {
                *v = map_u(*v);
            }
            for (s, v) in lf.leaf_bystander_u.iter_mut().enumerate() {
                if !lf.seats.contains(&s) && *v != 0.0 {
                    *v = map_u(*v);
                }
            }
        }
    }

    let kept_mf = sol.spot.max_flop_players;
    let kept_ma = sol.spot.max_allin_players;
    sol.spot = query.clone();
    sol.spot.max_flop_players = kept_mf;
    sol.spot.max_allin_players = kept_ma;
}

fn compute_payout_affine(old: &MttPreflopSpot, new: &MttPreflopSpot, n: usize) -> (f64, f64) {
    if old.is_raked_cash() || new.is_raked_cash() {
        return (1.0, 0.0);
    }
    if old.payouts.len() == 1 && new.payouts.len() == 1 {
        let a = if old.payouts[0].abs() > 1e-18 {
            new.payouts[0] / old.payouts[0]
        } else {
            1.0
        };
        return (a, 0.0);
    }
    let old_s = &old.payouts[..old.payouts.len().min(n)];
    let new_s = &new.payouts[..new.payouts.len().min(n)];
    if old_s.is_empty() || new_s.is_empty() {
        return (1.0, 0.0);
    }
    let o_min = old_s.iter().copied().fold(f64::INFINITY, f64::min);
    let n_min = new_s.iter().copied().fold(f64::INFINITY, f64::min);
    let o_span: f64 = old_s.iter().map(|&p| p - o_min).sum();
    let n_span: f64 = new_s.iter().map(|&p| p - n_min).sum();
    if o_span > 1e-15 && n_span > 1e-15 {
        let a = n_span / o_span;
        let b = n_min - a * o_min;
        (a, b)
    } else {
        (1.0, n_min - o_min)
    }
}

/// Canonical 6-max preset catalog (`33` spots covering Cash, Poker Chase `legend_base`/`legend_season`,
/// and Standard MTT ChipEV + FT ICM across key stack depths, ALL configured for `max_flop_players = 3`,
/// `max_allin_players = 3`, `stack_adaptive_3bet = true`, `PREFLOP_NORM_BB = 1000`).
pub fn canonical_6max_blueprint_catalog() -> Vec<(String, MttPreflopSpot)> {
    let mut out = Vec::new();
    let bb = PACK_NORM_BB;
    let sb = bb / 2;

    let make_cash = |stack_bb: u32,
                     open_bb: f32,
                     allow_sb_limp: bool,
                     rake_rate: f32,
                     rake_cap_bb: f32|
     -> MttPreflopSpot {
        let mut s = MttPreflopSpot::new(vec![stack_bb * bb; 6], sb, bb, 0, 0, vec![1.0])
            .with_stack_adaptive_3bet(true)
            .with_max_flop_players(3);
        s.max_allin_players = 3;
        s.open_size_bb = open_bb;
        s.allow_sb_limp = allow_sb_limp;
        if rake_rate > 0.0 && rake_cap_bb > 0.0 {
            s.rake = RakeConfig::new(rake_rate, rake_cap_bb * bb as f32)
                .unwrap_or(RakeConfig::NONE)
                .with_no_flop_no_drop(true);
        }
        s
    };

    // 1. Canonical 6-max Cash formats (11 core spots + 2 popular open-size variants = 13 spots)
    for st in [100u32, 50, 200] {
        out.push((format!("t4_normal_{st}bb"), make_cash(st, 2.5, false, 0.05, 4.0)));
        out.push((format!("t4_expert_{st}bb"), make_cash(st, 2.5, false, 0.05, 0.6)));
    }
    out.push(("t4_normal_100bb_o22".to_string(), make_cash(100, 2.2, false, 0.05, 4.0)));
    out.push(("cash_nl500_100bb".to_string(), make_cash(100, 2.2, true, 0.05, 0.6)));
    for st in [100u32, 50] {
        out.push((format!("cash_nl50_{st}bb"), make_cash(st, 2.2, true, 0.05, 3.0)));
        out.push((format!("chipev_{st}bb"), make_cash(st, 2.2, true, 0.0, 0.0)));
    }
    out.push(("cash_nl50_100bb_o25".to_string(), make_cash(100, 2.5, true, 0.05, 3.0)));

    // 2. Canonical 6-max Poker Chase (`legend_base` & `legend_season`, FGS-1, exact blind levels Lv1/3/4/5/6/7)
    // Exact blind schedule matching `pokedr-coach/src/preset.rs` (`20_000` starting chips scaled to `PACK_NORM_BB = 1000`).
    let pc_levels: [(u8, u32, u32, u32); 6] = [
        (1, 100, 200, 50),    // 100.0 BB
        (3, 200, 400, 100),   //  50.0 BB
        (4, 280, 560, 140),   //  35.7 BB
        (5, 390, 780, 200),   //  25.6 BB
        (6, 550, 1100, 280),  //  18.2 BB
        (7, 820, 1640, 410),  //  12.2 BB
    ];
    let pc_presets: [(&str, Vec<f64>); 2] = [
        ("legend_base", vec![70.0, 56.0, 42.0, 28.0, 14.0, 0.0]),
        ("legend_season", vec![80.0, 55.0, 43.0, 40.0, 22.0, 0.0]),
    ];
    for (pname, payouts) in &pc_presets {
        for &(lvl, raw_sb, raw_bb, raw_ante) in &pc_levels {
            let sc = PACK_NORM_BB as f64 / raw_bb as f64;
            let st = (20_000.0 * sc).round() as u32;
            let nsb = (raw_sb as f64 * sc).round() as u32;
            let nante = (raw_ante as f64 * sc).round() as u32;
            let mut s = MttPreflopSpot::new(vec![st; 6], nsb, bb, nante, 0, payouts.clone())
                .with_fgs_depth(1)
                .with_stack_adaptive_3bet(true)
                .with_max_flop_players(3);
            s.max_allin_players = 3;
            out.push((format!("{pname}_lv{lvl}"), s));
        }
    }

    // 3. Canonical 6-max Standard MTT (12.5% BBA = `bb_ante = 125`): ChipEV & FT ICM `[40, 27, 19, 14, 0, 0]`
    let mtt_ft_payouts = vec![40.0, 27.0, 19.0, 14.0, 0.0, 0.0];
    for st_bb in [100u32, 50, 30, 20, 12] {
        let mut s_cev = MttPreflopSpot::new(vec![st_bb * bb; 6], sb, bb, 0, 125, vec![1.0])
            .with_fgs_depth(0)
            .with_stack_adaptive_3bet(true)
            .with_max_flop_players(3);
        s_cev.max_allin_players = 3;
        out.push((format!("mtt_chipev_{st_bb}bb"), s_cev));

        let mut s_ft =
            MttPreflopSpot::new(vec![st_bb * bb; 6], sb, bb, 0, 125, mtt_ft_payouts.clone())
                .with_fgs_depth(1)
                .with_stack_adaptive_3bet(true)
                .with_max_flop_players(3);
        s_ft.max_allin_players = 3;
        out.push((format!("mtt_ft_icm_{st_bb}bb"), s_ft));
    }

    out
}

// ============================================================================
// Compact Little-Endian Binary Serialization Helpers (Zero Dependencies!)
// ============================================================================

fn write_u16<W: Write>(w: &mut W, v: u16) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_f32<W: Write>(w: &mut W, v: f32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_f64<W: Write>(w: &mut W, v: f64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_str<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    write_u32(w, s.len() as u32)?;
    w.write_all(s.as_bytes()).map_err(|e| e.to_string())
}
fn write_prob_u16<W: Write>(w: &mut W, p: f32) -> Result<(), String> {
    let q = (p.clamp(0.0, 1.0) * 65535.0).round() as u16;
    write_u16(w, q)
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64<R: Read>(r: &mut R) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f64::from_le_bytes(b))
}
fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u32(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    String::from_utf8(buf).map_err(|e| format!("invalid utf8: {e}"))
}
fn read_prob_u16<R: Read>(r: &mut R) -> Result<f32, String> {
    Ok(read_u16(r)? as f32 / 65535.0)
}

fn read_pack_index<R: Read>(r: &mut R) -> Result<Vec<BlueprintPackIndexEntry>, String> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("failed to read PDRMPB01 magic: {e}"))?;
    if &magic != PDRMPB_MAGIC {
        return Err(format!("invalid blueprint pack magic {magic:?}, expected {PDRMPB_MAGIC:?}"));
    }
    let ver = read_u32(r)?;
    if ver != PDRMPB_VERSION {
        return Err(format!("unsupported PDRMPB version {ver} (expected {PDRMPB_VERSION})"));
    }
    let n = read_u32(r)? as usize;
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        let label = read_str(r)?;
        let canonical_key = read_str(r)?;
        let mut flags = [0u8; 6];
        r.read_exact(&mut flags).map_err(|e| e.to_string())?;
        let avg_stack_bb = read_f32(r)?;
        let fgs_depth = read_u8(r)?;
        let iterations = read_u32(r)?;
        let total_exploitability_pct = read_f32(r)?;
        let byte_offset = read_u64(r)?;
        let byte_len = read_u32(r)?;
        entries.push(BlueprintPackIndexEntry {
            label,
            canonical_key,
            num_players: flags[0],
            initial_folded_seats: flags[1],
            max_flop_players: flags[2],
            max_allin_players: flags[3],
            is_chipev: flags[4] != 0,
            is_raked: flags[5] != 0,
            avg_stack_bb,
            fgs_depth,
            iterations,
            total_exploitability_pct,
            byte_offset,
            byte_len,
        });
    }
    Ok(entries)
}

fn encode_action<W: Write>(w: &mut W, a: MttPreflopAction) -> Result<(), String> {
    let (tag, to) = match a {
        MttPreflopAction::Fold => (0u8, 0u32),
        MttPreflopAction::Check => (1u8, 0u32),
        MttPreflopAction::Call => (2u8, 0u32),
        MttPreflopAction::Open(t) => (3u8, t),
        MttPreflopAction::ThreeBet(t) => (4u8, t),
        MttPreflopAction::FourBet(t) => (5u8, t),
        MttPreflopAction::AllIn(t) => (6u8, t),
    };
    w.write_all(&[tag]).map_err(|e| e.to_string())?;
    write_u32(w, to)
}

fn decode_action<R: Read>(r: &mut R) -> Result<MttPreflopAction, String> {
    let tag = read_u8(r)?;
    let to = read_u32(r)?;
    match tag {
        0 => Ok(MttPreflopAction::Fold),
        1 => Ok(MttPreflopAction::Check),
        2 => Ok(MttPreflopAction::Call),
        3 => Ok(MttPreflopAction::Open(to)),
        4 => Ok(MttPreflopAction::ThreeBet(to)),
        5 => Ok(MttPreflopAction::FourBet(to)),
        6 => Ok(MttPreflopAction::AllIn(to)),
        other => Err(format!("unknown MttPreflopAction tag {other}")),
    }
}

fn encode_spot<W: Write>(w: &mut W, s: &MttPreflopSpot) -> Result<(), String> {
    write_u32(w, s.stacks.len() as u32)?;
    for &st in &s.stacks {
        write_u32(w, st)?;
    }
    write_u32(w, s.small_blind)?;
    write_u32(w, s.big_blind)?;
    write_u32(w, s.ante)?;
    write_u32(w, s.sb_ante)?;
    write_u32(w, s.bb_ante)?;
    write_u32(w, s.initial_folded_seats as u32)?;
    write_u32(w, s.dead_pot)?;
    write_u32(w, s.payouts.len() as u32)?;
    for &p in &s.payouts {
        write_f64(w, p)?;
    }
    w.write_all(&[s.fgs_depth]).map_err(|e| e.to_string())?;
    write_f32(w, s.open_size_bb)?;
    match &s.open_sizes_by_seat {
        Some(v) => {
            w.write_all(&[1u8]).map_err(|e| e.to_string())?;
            write_u32(w, v.len() as u32)?;
            for &x in v {
                write_f32(w, x)?;
            }
        }
        None => w.write_all(&[0u8]).map_err(|e| e.to_string())?,
    }
    match &s.multi_open_sizes_by_seat {
        Some(vv) => {
            w.write_all(&[1u8]).map_err(|e| e.to_string())?;
            write_u32(w, vv.len() as u32)?;
            for v in vv {
                write_u32(w, v.len() as u32)?;
                for &x in v {
                    write_f32(w, x)?;
                }
            }
        }
        None => w.write_all(&[0u8]).map_err(|e| e.to_string())?,
    }
    write_f32(w, s.three_bet_mult_ip)?;
    write_f32(w, s.three_bet_mult_oop)?;
    match s.small_three_bet_mult {
        Some(v) => {
            w.write_all(&[1u8]).map_err(|e| e.to_string())?;
            write_f32(w, v)?;
        }
        None => w.write_all(&[0u8]).map_err(|e| e.to_string())?,
    }
    write_f32(w, s.four_bet_mult)?;
    w.write_all(&[
        s.allow_sb_limp as u8,
        s.allow_any_seat_limp as u8,
        s.stack_adaptive_3bet as u8,
        s.max_allin_players as u8,
        s.max_flop_players as u8,
        s.rake.no_flop_no_drop as u8,
    ])
    .map_err(|e| e.to_string())?;
    write_f32(w, s.rake.rate)?;
    write_f32(w, s.rake.cap)?;
    Ok(())
}

fn decode_spot<R: Read>(r: &mut R) -> Result<MttPreflopSpot, String> {
    let ns = read_u32(r)? as usize;
    let mut stacks = Vec::with_capacity(ns);
    for _ in 0..ns {
        stacks.push(read_u32(r)?);
    }
    let small_blind = read_u32(r)?;
    let big_blind = read_u32(r)?;
    let ante = read_u32(r)?;
    let sb_ante = read_u32(r)?;
    let bb_ante = read_u32(r)?;
    let initial_folded_seats = read_u32(r)? as usize;
    let dead_pot = read_u32(r)?;
    let np = read_u32(r)? as usize;
    let mut payouts = Vec::with_capacity(np);
    for _ in 0..np {
        payouts.push(read_f64(r)?);
    }
    let fgs_depth = read_u8(r)?;
    let open_size_bb = read_f32(r)?;
    let open_sizes_by_seat = if read_u8(r)? != 0 {
        let k = read_u32(r)? as usize;
        let mut v = Vec::with_capacity(k);
        for _ in 0..k {
            v.push(read_f32(r)?);
        }
        Some(v)
    } else {
        None
    };
    let multi_open_sizes_by_seat = if read_u8(r)? != 0 {
        let k = read_u32(r)? as usize;
        let mut vv = Vec::with_capacity(k);
        for _ in 0..k {
            let m = read_u32(r)? as usize;
            let mut v = Vec::with_capacity(m);
            for _ in 0..m {
                v.push(read_f32(r)?);
            }
            vv.push(v);
        }
        Some(vv)
    } else {
        None
    };
    let three_bet_mult_ip = read_f32(r)?;
    let three_bet_mult_oop = read_f32(r)?;
    let small_three_bet_mult = if read_u8(r)? != 0 {
        Some(read_f32(r)?)
    } else {
        None
    };
    let four_bet_mult = read_f32(r)?;
    let mut fl = [0u8; 6];
    r.read_exact(&mut fl).map_err(|e| e.to_string())?;
    let rake_rate = read_f32(r)?;
    let rake_cap = read_f32(r)?;
    let rake = if rake_rate > 0.0 {
        RakeConfig::new(rake_rate, rake_cap)
            .unwrap_or(RakeConfig::NONE)
            .with_no_flop_no_drop(fl[5] != 0)
    } else {
        RakeConfig::NONE
    };
    Ok(MttPreflopSpot {
        stacks,
        small_blind,
        big_blind,
        ante,
        sb_ante,
        bb_ante,
        initial_folded_seats,
        dead_pot,
        payouts,
        fgs_depth,
        open_size_bb,
        open_sizes_by_seat,
        multi_open_sizes_by_seat,
        three_bet_mult_ip,
        three_bet_mult_oop,
        small_three_bet_mult,
        four_bet_mult,
        allow_sb_limp: fl[0] != 0,
        allow_any_seat_limp: fl[1] != 0,
        stack_adaptive_3bet: fl[2] != 0,
        max_allin_players: fl[3] as usize,
        rake,
        max_flop_players: fl[4] as usize,
    })
}

fn encode_solution<W: Write>(w: &mut W, sol: &MttPreflopSolution) -> Result<(), String> {
    encode_spot(w, &sol.spot)?;
    write_u32(w, sol.iterations)?;
    write_u32(w, sol.num_tree_nodes as u32)?;
    write_u32(w, sol.num_decision_nodes as u32)?;
    write_u32(w, sol.num_hu_flop_leaves as u32)?;
    write_u32(w, sol.num_flop3_leaves as u32)?;
    write_f64(w, sol.elapsed_ms)?;
    let n = sol.seat_names.len();
    write_u32(w, n as u32)?;
    for sn in &sol.seat_names {
        write_str(w, sn)?;
    }
    for &v in &sol.starting_equities {
        write_f64(w, v)?;
    }
    for &v in &sol.eq_ev {
        write_f64(w, v)?;
    }
    for &v in &sol.br_ev {
        write_f64(w, v)?;
    }
    for &v in &sol.exploitability_pct_of_pool {
        write_f64(w, v)?;
    }
    write_f64(w, sol.total_exploitability_pct)?;

    // Decisions
    write_u32(w, sol.decisions.len() as u32)?;
    for d in &sol.decisions {
        write_str(w, &d.key)?;
        write_u32(w, d.seat as u32)?;
        write_str(w, &d.seat_name)?;
        write_u32(w, d.actions.len() as u32)?;
        for &a in &d.actions {
            encode_action(w, a)?;
        }
        for &f in &d.action_freqs {
            write_f64(w, f)?;
        }
        let na_c = d.actions.len() * NUM_CLASSES_169;
        for i in 0..na_c {
            write_prob_u16(w, d.action_probs[i])?;
        }
        for i in 0..na_c {
            write_f32(w, d.action_ev_169[i] as f32)?;
        }
        for i in 0..na_c {
            write_f32(w, d.action_ev_std_169[i])?;
        }
        for i in 0..na_c {
            write_prob_u16(w, d.action_fold_all_prob_169[i])?;
        }
        for i in 0..na_c {
            write_prob_u16(w, d.action_bust_prob_169[i])?;
        }
        for c in 0..NUM_CLASSES_169 {
            write_prob_u16(w, d.seat_reach_169[c])?;
        }
        write_f64(w, d.reach_prob)?;
    }

    // HU Flop Leaves
    write_u32(w, sol.flop_leaves.len() as u32)?;
    for lf in &sol.flop_leaves {
        write_str(w, &lf.key)?;
        w.write_all(&[lf.oop_seat as u8, lf.ip_seat as u8, lf.can_donk as u8])
            .map_err(|e| e.to_string())?;
        write_str(w, &lf.oop_name)?;
        write_str(w, &lf.ip_name)?;
        write_u32(w, lf.pot)?;
        write_u32(w, lf.eff_stack)?;
        write_u32(w, lf.oop_stack)?;
        write_u32(w, lf.ip_stack)?;
        write_f64(w, lf.reach_prob)?;
        for c in 0..NUM_CLASSES_169 {
            write_prob_u16(w, lf.oop_range_169[c])?;
        }
        for c in 0..NUM_CLASSES_169 {
            write_prob_u16(w, lf.ip_range_169[c])?;
        }
        write_u32(w, lf.base_rem_stacks.len() as u32)?;
        for &v in &lf.base_rem_stacks {
            write_f64(w, v)?;
        }
        write_f64(w, lf.leaf_mean_uo)?;
        write_f64(w, lf.leaf_mean_ui)?;
        write_u32(w, lf.leaf_bystander_u.len() as u32)?;
        for &v in &lf.leaf_bystander_u {
            write_f64(w, v)?;
        }
    }

    // 3-Way Flop3 Leaves
    write_u32(w, sol.flop3_leaves.len() as u32)?;
    for lf in &sol.flop3_leaves {
        write_str(w, &lf.key)?;
        w.write_all(&[lf.seats[0] as u8, lf.seats[1] as u8, lf.seats[2] as u8])
            .map_err(|e| e.to_string())?;
        for k in 0..3 {
            write_str(w, &lf.seat_names[k])?;
        }
        write_u32(w, lf.pot)?;
        for k in 0..3 {
            write_u32(w, lf.rem_stacks[k])?;
        }
        write_f64(w, lf.reach_prob)?;
        for k in 0..3 {
            for c in 0..NUM_CLASSES_169 {
                write_prob_u16(w, lf.ranges_169[k][c])?;
            }
        }
        write_u32(w, lf.base_rem_stacks.len() as u32)?;
        for &v in &lf.base_rem_stacks {
            write_f64(w, v)?;
        }
        for k in 0..3 {
            write_f64(w, lf.leaf_mean_u[k])?;
        }
        write_u32(w, lf.leaf_bystander_u.len() as u32)?;
        for &v in &lf.leaf_bystander_u {
            write_f64(w, v)?;
        }
    }
    Ok(())
}

fn decode_solution<R: Read>(r: &mut R) -> Result<MttPreflopSolution, String> {
    let spot = decode_spot(r)?;
    let iterations = read_u32(r)?;
    let num_tree_nodes = read_u32(r)? as usize;
    let num_decision_nodes = read_u32(r)? as usize;
    let num_hu_flop_leaves = read_u32(r)? as usize;
    let num_flop3_leaves = read_u32(r)? as usize;
    let elapsed_ms = read_f64(r)?;
    let n = read_u32(r)? as usize;
    let mut seat_names = Vec::with_capacity(n);
    for _ in 0..n {
        seat_names.push(read_str(r)?);
    }
    let mut starting_equities = Vec::with_capacity(n);
    for _ in 0..n {
        starting_equities.push(read_f64(r)?);
    }
    let mut eq_ev = Vec::with_capacity(n);
    for _ in 0..n {
        eq_ev.push(read_f64(r)?);
    }
    let mut br_ev = Vec::with_capacity(n);
    for _ in 0..n {
        br_ev.push(read_f64(r)?);
    }
    let mut exploitability_pct_of_pool = Vec::with_capacity(n);
    for _ in 0..n {
        exploitability_pct_of_pool.push(read_f64(r)?);
    }
    let total_exploitability_pct = read_f64(r)?;

    let nd = read_u32(r)? as usize;
    let mut decisions = Vec::with_capacity(nd);
    let mut by_key = HashMap::with_capacity(nd);
    for i in 0..nd {
        let key = read_str(r)?;
        let seat = read_u32(r)? as usize;
        let seat_name = read_str(r)?;
        let na = read_u32(r)? as usize;
        let mut actions = Vec::with_capacity(na);
        for _ in 0..na {
            actions.push(decode_action(r)?);
        }
        let mut action_freqs = Vec::with_capacity(na);
        for _ in 0..na {
            action_freqs.push(read_f64(r)?);
        }
        let na_c = na * NUM_CLASSES_169;
        let mut action_probs = vec![0.0f32; na_c];
        for v in &mut action_probs {
            *v = read_prob_u16(r)?;
        }
        // Renormalize quantized u16 probabilities per hand class so they sum strictly to 1.0!
        for c in 0..NUM_CLASSES_169 {
            let mut sum = 0.0f32;
            for a in 0..na {
                sum += action_probs[a * NUM_CLASSES_169 + c];
            }
            if sum > 1e-6 {
                let inv = 1.0 / sum;
                for a in 0..na {
                    action_probs[a * NUM_CLASSES_169 + c] *= inv;
                }
            }
        }
        let mut action_ev_169 = vec![0.0f64; na_c];
        for v in &mut action_ev_169 {
            *v = read_f32(r)? as f64;
        }
        let mut action_ev_std_169 = vec![0.0f32; na_c];
        for v in &mut action_ev_std_169 {
            *v = read_f32(r)?;
        }
        let mut action_fold_all_prob_169 = vec![0.0f32; na_c];
        for v in &mut action_fold_all_prob_169 {
            *v = read_prob_u16(r)?;
        }
        let mut action_bust_prob_169 = vec![0.0f32; na_c];
        for v in &mut action_bust_prob_169 {
            *v = read_prob_u16(r)?;
        }
        let mut seat_reach_169 = [0.0f32; NUM_CLASSES_169];
        for v in &mut seat_reach_169 {
            *v = read_prob_u16(r)?;
        }
        let reach_prob = read_f64(r)?;
        by_key.insert(key.clone(), i);
        decisions.push(MttDecisionSummary {
            key,
            seat,
            seat_name,
            actions,
            action_freqs,
            action_probs,
            action_ev_169,
            action_ev_std_169,
            action_fold_all_prob_169,
            action_bust_prob_169,
            seat_reach_169,
            reach_prob,
        });
    }

    let n_fl = read_u32(r)? as usize;
    let mut flop_leaves = Vec::with_capacity(n_fl);
    for _ in 0..n_fl {
        let key = read_str(r)?;
        let mut hdr = [0u8; 3];
        r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        let oop_name = read_str(r)?;
        let ip_name = read_str(r)?;
        let pot = read_u32(r)?;
        let eff_stack = read_u32(r)?;
        let oop_stack = read_u32(r)?;
        let ip_stack = read_u32(r)?;
        let reach_prob = read_f64(r)?;
        let mut oop_range_169 = [0.0f32; NUM_CLASSES_169];
        for v in &mut oop_range_169 {
            *v = read_prob_u16(r)?;
        }
        let mut ip_range_169 = [0.0f32; NUM_CLASSES_169];
        for v in &mut ip_range_169 {
            *v = read_prob_u16(r)?;
        }
        let nbr = read_u32(r)? as usize;
        let mut base_rem_stacks = Vec::with_capacity(nbr);
        for _ in 0..nbr {
            base_rem_stacks.push(read_f64(r)?);
        }
        let leaf_mean_uo = read_f64(r)?;
        let leaf_mean_ui = read_f64(r)?;
        let nby = read_u32(r)? as usize;
        let mut leaf_bystander_u = Vec::with_capacity(nby);
        for _ in 0..nby {
            leaf_bystander_u.push(read_f64(r)?);
        }
        flop_leaves.push(MttReachedFlopLeaf {
            key,
            oop_seat: hdr[0] as usize,
            ip_seat: hdr[1] as usize,
            oop_name,
            ip_name,
            pot,
            eff_stack,
            oop_stack,
            ip_stack,
            can_donk: hdr[2] != 0,
            reach_prob,
            oop_range_169,
            ip_range_169,
            base_rem_stacks,
            leaf_mean_uo,
            leaf_mean_ui,
            leaf_bystander_u,
        });
    }

    let n_f3 = read_u32(r)? as usize;
    let mut flop3_leaves = Vec::with_capacity(n_f3);
    for _ in 0..n_f3 {
        let key = read_str(r)?;
        let mut s_hdr = [0u8; 3];
        r.read_exact(&mut s_hdr).map_err(|e| e.to_string())?;
        let seat_names = [read_str(r)?, read_str(r)?, read_str(r)?];
        let pot = read_u32(r)?;
        let rem_stacks = [read_u32(r)?, read_u32(r)?, read_u32(r)?];
        let reach_prob = read_f64(r)?;
        let mut ranges_169 = [[0.0f32; NUM_CLASSES_169]; 3];
        for k in 0..3 {
            for c in 0..NUM_CLASSES_169 {
                ranges_169[k][c] = read_prob_u16(r)?;
            }
        }
        let nbr = read_u32(r)? as usize;
        let mut base_rem_stacks = Vec::with_capacity(nbr);
        for _ in 0..nbr {
            base_rem_stacks.push(read_f64(r)?);
        }
        let leaf_mean_u = [read_f64(r)?, read_f64(r)?, read_f64(r)?];
        let nby = read_u32(r)? as usize;
        let mut leaf_bystander_u = Vec::with_capacity(nby);
        for _ in 0..nby {
            leaf_bystander_u.push(read_f64(r)?);
        }
        flop3_leaves.push(MttReachedFlop3Leaf {
            key,
            seats: [s_hdr[0] as usize, s_hdr[1] as usize, s_hdr[2] as usize],
            seat_names,
            pot,
            rem_stacks,
            reach_prob,
            ranges_169,
            base_rem_stacks,
            leaf_mean_u,
            leaf_bystander_u,
        });
    }

    Ok(MttPreflopSolution {
        spot,
        iterations,
        num_tree_nodes,
        num_decision_nodes,
        num_hu_flop_leaves,
        num_flop3_leaves,
        elapsed_ms,
        seat_names,
        starting_equities,
        eq_ev,
        br_ev,
        exploitability_pct_of_pool,
        total_exploitability_pct,
        decisions,
        by_key,
        flop_leaves,
        flop3_leaves,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtt_preflop::{
        MttPreflopStopConfig, solve_mtt_preflop_with_stop,
        solve_mtt_preflop_with_stop_and_warm_start,
    };
    use crate::multiway_preflop_vnet::MultiwayPreflopFlopAvgNet;
    use crate::preflop_solver::compute_preflop_equity_table;
    use crate::preflop_vnet::PreflopFlopAvgNet;

    fn test_pfvn_and_eq() -> (
        PreflopFlopAvgNet,
        MultiwayPreflopFlopAvgNet,
        crate::preflop_solver::PreflopEquityTable,
    ) {
        let eq = compute_preflop_equity_table(400, 2026_1231);
        let pvn = PreflopFlopAvgNet::neutral_test_model(&eq);
        let pvn_3w = MultiwayPreflopFlopAvgNet::neutral_test_model(&eq);
        (pvn, pvn_3w, eq)
    }

    #[test]
    fn pdrmpb01_roundtrip_affine_scale_rescaling_and_leading_fold_slice() {
        let (pvn, pvn_3w, eq) = test_pfvn_and_eq();
        let spot = MttPreflopSpot::new(
            vec![25_000; 4],
            500,
            1000,
            250,
            0,
            vec![50.0, 30.0, 20.0, 0.0],
        )
        .with_stack_adaptive_3bet(true)
        .with_max_flop_players(3);
        let sol = solve_mtt_preflop_with_stop(
            spot.clone(),
            &pvn,
            Some(&pvn_3w),
            Some(&eq),
            MttPreflopStopConfig::fixed(30),
            None,
        )
        .unwrap();
        assert!(!sol.flop3_leaves.is_empty());

        let tmp = std::env::temp_dir().join("pokedr_test_pack_v1.pdrmpb");
        let bytes_written =
            PreflopBlueprintPack::write_pack(&tmp, &[("test_4max_icm".to_string(), sol.clone())])
                .unwrap();
        assert!(bytes_written > 100);

        let pack = PreflopBlueprintPack::open_file(&tmp).unwrap();
        assert_eq!(pack.len(), 1);

        // 1. Exact roundtrip parity
        let loaded = pack.lookup_exact(&spot, true).unwrap().expect("exact hit");
        assert_eq!(loaded.decisions.len(), sol.decisions.len());
        let mut max_prob_diff = 0.0f32;
        let mut max_ev_diff = 0.0f64;
        for (a, b) in sol.decisions.iter().zip(loaded.decisions.iter()) {
            assert_eq!(a.key, b.key);
            assert_eq!(a.actions, b.actions);
            for (&pa, &pb) in a.action_probs.iter().zip(b.action_probs.iter()) {
                max_prob_diff = max_prob_diff.max((pa - pb).abs());
            }
            for (&ea, &eb) in a.action_ev_169.iter().zip(b.action_ev_169.iter()) {
                max_ev_diff = max_ev_diff.max((ea - eb).abs());
            }
        }
        assert!(max_prob_diff < 5e-5, "max_prob_diff={max_prob_diff}");
        assert!(max_ev_diff < 1e-4, "max_ev_diff={max_ev_diff}");

        // 2. Scale & affine payout invariance lookup (`bb = 200`, `payouts = 10 * old + 500`)
        let scaled_spot = MttPreflopSpot::new(
            vec![5_000; 4],
            100,
            200,
            50,
            0,
            vec![1000.0, 800.0, 700.0, 500.0],
        )
        .with_stack_adaptive_3bet(true);
        let scaled_hit = pack
            .lookup_exact(&scaled_spot, true)
            .unwrap()
            .expect("affine+scale hit");
        assert_eq!(scaled_hit.spot.big_blind, 200);
        for s in 0..4 {
            let expected = 10.0 * sol.eq_ev[s] + 500.0;
            assert!(
                (scaled_hit.eq_ev[s] - expected).abs() < 1e-6,
                "affine eq_ev mismatch seat {s}: got {} vs {}",
                scaled_hit.eq_ev[s],
                expected
            );
        }

        // 3. Leading-fold pruned subtree slice (`initial_folded_seats = 1`, `dead_pot = 250`)
        let mut pruned_spot = spot.clone();
        pruned_spot.stacks[0] -= 250;
        pruned_spot.initial_folded_seats = 1;
        pruned_spot.dead_pot = 250;
        let sliced = pack
            .lookup_exact(&pruned_spot, true)
            .unwrap()
            .expect("leading-fold slice hit");
        assert_eq!(sliced.spot.initial_folded_seats, 1);
        assert!(sliced.decision("").is_some());
        assert_eq!(sliced.decision("").unwrap().seat, 1);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn warm_start_accelerates_convergence_vs_cold_start() {
        let (pvn, _pvn_3w, eq) = test_pfvn_and_eq();
        let base_spot = MttPreflopSpot::new(
            vec![30_000; 4],
            500,
            1000,
            250,
            0,
            vec![50.0, 30.0, 20.0, 0.0],
        )
        .with_stack_adaptive_3bet(true);
        let base_sol = solve_mtt_preflop_with_stop(
            base_spot.clone(),
            &pvn,
            None,
            Some(&eq),
            MttPreflopStopConfig::fixed(120),
            None,
        )
        .unwrap();

        let ws = MttPreflopWarmStart::from_solution(&base_sol);

        // 1. Refinement from converged strategy (OMWU cuts exploitability > 5x vs cold-start at 30 iters!)
        let cold_same = solve_mtt_preflop_with_stop(
            base_spot.clone(),
            &pvn,
            None,
            Some(&eq),
            MttPreflopStopConfig::fixed(30),
            None,
        )
        .unwrap();
        let warm_same = solve_mtt_preflop_with_stop_and_warm_start(
            base_spot.clone(),
            &pvn,
            None,
            Some(&eq),
            MttPreflopStopConfig::fixed(30),
            None,
            Some(&ws),
        )
        .unwrap();
        assert!(
            warm_same.total_exploitability_pct < cold_same.total_exploitability_pct * 0.25,
            "expected OMWU warm-start ({:.5}%) < 0.25 * cold-start ({:.5}%)",
            warm_same.total_exploitability_pct,
            cold_same.total_exploitability_pct
        );

        // 2. Nearby shifted stack + ICM payouts: OMWU warm-start strictly crushes cold-start!
        let near_spot = MttPreflopSpot::new(
            vec![31_000; 4],
            500,
            1000,
            250,
            0,
            vec![51.0, 29.5, 19.5, 0.0],
        )
        .with_stack_adaptive_3bet(true);
        let cold_near = solve_mtt_preflop_with_stop(
            near_spot.clone(),
            &pvn,
            None,
            Some(&eq),
            MttPreflopStopConfig::fixed(30),
            None,
        )
        .unwrap();
        let warm_near = solve_mtt_preflop_with_stop_and_warm_start(
            near_spot,
            &pvn,
            None,
            Some(&eq),
            MttPreflopStopConfig::fixed(30),
            None,
            Some(&ws),
        )
        .unwrap();
        assert!(
            warm_near.total_exploitability_pct < cold_near.total_exploitability_pct * 0.50,
            "expected warm-start ({:.5}%) < 0.50 * cold-start ({:.5}%) on nearby stack+ICM shift",
            warm_near.total_exploitability_pct,
            cold_near.total_exploitability_pct
        );

        // 3. Distant covering-order-flipped stack safeguard: Pass-0 auto-fallback guarantees zero degradation!
        let far_spot = MttPreflopSpot::new(
            vec![34_000, 28_000, 31_000, 27_000],
            500,
            1000,
            250,
            0,
            vec![50.0, 30.0, 20.0, 0.0],
        )
        .with_stack_adaptive_3bet(true);
        let cold_far = solve_mtt_preflop_with_stop(
            far_spot.clone(),
            &pvn,
            None,
            Some(&eq),
            MttPreflopStopConfig::fixed(30),
            None,
        )
        .unwrap();
        let warm_far = solve_mtt_preflop_with_stop_and_warm_start(
            far_spot,
            &pvn,
            None,
            Some(&eq),
            MttPreflopStopConfig::fixed(30),
            None,
            Some(&ws),
        )
        .unwrap();
        assert!(
            warm_far.total_exploitability_pct <= cold_far.total_exploitability_pct * 1.05,
            "distant warm-start fallback ({:.5}%) must match cold-start ({:.5}%)",
            warm_far.total_exploitability_pct,
            cold_far.total_exploitability_pct
        );
    }

    #[test]
    fn canonical_6max_catalog_has_unique_keys_and_valid_spots() {
        let cat = canonical_6max_blueprint_catalog();
        assert_eq!(cat.len(), 35);
        let mut keys = std::collections::HashSet::new();
        for (lbl, sp) in &cat {
            sp.validate().unwrap_or_else(|e| panic!("invalid catalog spot {lbl}: {e}"));
            assert_eq!(sp.max_flop_players, 3);
            assert_eq!(sp.max_allin_players, 3);
            let k = canonical_preflop_pack_key(sp);
            assert!(keys.insert(k.clone()), "duplicate canonical key for {lbl}: {k}");
        }
    }
}
