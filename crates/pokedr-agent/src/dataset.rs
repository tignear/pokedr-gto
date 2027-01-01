use crate::belief::{BeliefState, NUM_PRIVATE_COMBOS, all_1326_combos, combo_index_1326};
use crate::state::{HunlAction, HunlState, Seat};
use crate::subgame::{AgentMode, postflop_abstraction_for_spot};
use crate::value_net::ValueNetLeafEvaluator;
use pokedr_core::{
    Board, Card, ChanceExpansion, ComboWeight, DepthLimit, LeafEvalContext, LeafValueEvaluator,
    NodeLocalCfrSolver, Player, RangeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant,
    Street, TreeBuilder, TreeTemplate,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub const PDRDS_MAGIC: &[u8; 8] = b"PDRDS001";
pub const PDRPBS_MAGIC: &[u8; 8] = b"PDRPBS01";
pub const PDRSOB_MAGIC: &[u8; 8] = b"PDRSOB01";

/// Compact Public Belief State (PBS) record collected during ReBeL self-play.
#[derive(Debug, Clone)]
pub struct PbsRecord {
    pub board_len: u8,
    pub board_cards: [u8; 5],
    pub can_donk: bool,
    pub pot: f32,
    pub eff_stack: f32,
    pub oop_range: Vec<f32>, // 1326, sum=1
    pub ip_range: Vec<f32>,  // 1326, sum=1
}

pub fn save_pdrpbs_records(
    path: impl AsRef<Path>,
    street_tag: u32,
    records: &[PbsRecord],
) -> Result<(), String> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file = File::create(path.as_ref())
        .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDRPBS_MAGIC)
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&street_tag.to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&(records.len() as u64).to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    let mut f32_buf = Vec::with_capacity(NUM_PRIVATE_COMBOS * 4);
    for r in records {
        let header = [
            r.board_len,
            r.board_cards[0],
            r.board_cards[1],
            r.board_cards[2],
            r.board_cards[3],
            r.board_cards[4],
            if r.can_donk { 1u8 } else { 0u8 },
            0u8,
        ];
        w.write_all(&header)
            .map_err(|e| format!("write error: {e}"))?;
        w.write_all(&r.pot.to_le_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        w.write_all(&r.eff_stack.to_le_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        for slice in [&r.oop_range, &r.ip_range] {
            f32_buf.clear();
            for &v in slice {
                f32_buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&f32_buf)
                .map_err(|e| format!("write error: {e}"))?;
        }
    }
    w.flush().map_err(|e| format!("flush error: {e}"))
}

pub fn load_pdrpbs_records(path: impl AsRef<Path>) -> Result<(u32, Vec<PbsRecord>), String> {
    let file = File::open(path.as_ref())
        .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("read error: {e}"))?;
    if &magic != PDRPBS_MAGIC {
        return Err(format!("invalid .pdrpbs magic: {magic:?}"));
    }
    let mut hdr = [0u8; 12];
    r.read_exact(&mut hdr)
        .map_err(|e| format!("read error: {e}"))?;
    let street_tag = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    let count = u64::from_le_bytes(hdr[4..12].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(count);
    let mut raw_f = vec![0u8; NUM_PRIVATE_COMBOS * 4];
    for _ in 0..count {
        let mut h = [0u8; 8];
        r.read_exact(&mut h)
            .map_err(|e| format!("read error: {e}"))?;
        let mut pe = [0u8; 8];
        r.read_exact(&mut pe)
            .map_err(|e| format!("read error: {e}"))?;
        let pot = f32::from_le_bytes(pe[0..4].try_into().unwrap());
        let eff_stack = f32::from_le_bytes(pe[4..8].try_into().unwrap());
        let mut read_vec = |r: &mut BufReader<File>| -> Result<Vec<f32>, String> {
            r.read_exact(&mut raw_f)
                .map_err(|e| format!("read error: {e}"))?;
            let mut v = Vec::with_capacity(NUM_PRIVATE_COMBOS);
            for chunk in raw_f.chunks_exact(4) {
                v.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(v)
        };
        let oop_range = read_vec(&mut r)?;
        let ip_range = read_vec(&mut r)?;
        out.push(PbsRecord {
            board_len: h[0],
            board_cards: [h[1], h[2], h[3], h[4], h[5]],
            can_donk: h[6] != 0,
            pot,
            eff_stack,
            oop_range,
            ip_range,
        });
    }
    Ok((street_tag, out))
}

#[derive(Debug, Clone)]
pub struct DatasetSample {
    pub board_len: u8,
    pub board_cards: [u8; 5],
    pub can_donk: bool,
    pub pot: f32,
    pub eff_stack: f32,
    pub oop_range: Vec<f32>, // 1326, sum=1
    pub ip_range: Vec<f32>,  // 1326, sum=1
    pub oop_cfv: Vec<f32>,   // 1326, pot=1 normalized
    pub ip_cfv: Vec<f32>,    // 1326, pot=1 normalized
    /// Exact 1-pass Scaling Envelope-Theorem Sobolev label `dV_O* / d[ln(1 + s)]` (`NaN` if N/A).
    pub d_oop_ev_dlog1p_spr: f32,
}

#[derive(Debug, Clone)]
pub struct DatasetGenConfig {
    /// `Street::River` generates 5-card river CFV data (for Turn->River Value Net).
    /// `Street::Turn` generates 4-card turn CFV data (`before_chance=false` -> Turn-root `street_tag=4`,
    /// `before_chance=true` -> 48-river-averaged Turn-end `street_tag=40` for `BeforeChance(Turn)`).
    /// `Street::Flop` generates 3-card 49-turn-averaged Flop-end CFV data (`street_tag=3` for `BeforeChance(Flop)`).
    pub street: Street,
    pub before_chance: bool,
    pub num_samples: usize,
    pub iterations: u32,
    pub seed: u64,
    pub max_range_combos: Option<usize>,
    /// Next-street Value Net used for chance-averaged continuation targets (`BeforeChance(Flop)` / `BeforeChance(Turn)`)
    /// or as leaf evaluator when generating Turn-root data.
    pub turn_leaf_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
    /// When `street == Street::Turn && !before_chance`, if true (`turn_leaf_evaluator` is a
    /// `street_tag == 40` `BeforeChance(Turn)` model), solve Turn-Root with `BeforeChance(Turn)`
    /// (~10x faster than expanding 48 Rivers!).
    pub turn_leaf_before_chance: bool,
    /// Optional ReBeL self-play PBS bank mixed into training generation (eliminating synthetic
    /// range distribution shift).
    pub selfplay_pbs: Option<Arc<Vec<PbsRecord>>>,
    /// Fraction of generated samples drawn from `selfplay_pbs` when provided (e.g. `0.60`).
    pub selfplay_frac: f32,
    /// Use threshold-free, non-geometric fixed-pot-fraction + explicit-AllIn trees (`max_raises=2`)
    /// and write exact 1-pass `dV_O*/d[ln(1+s)]` Sobolev sidecar (`.pdrsob`).
    pub sobolev_tree: bool,
    /// Optional Phase 3B Mode C Distilled Sizing-Prior / v3 Critic (`PDRSP001`/`PDRSP002`/`PDRCR001`)
    /// generating continuous, spot-adaptive symmetric Flop/Turn trees (including Micro-Turn-Lead)
    /// at ~0.5 ms overhead per sample.
    pub sizing_prior: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
    /// Optional output path for free Intermediate-Node CFV Harvesting of reached street-closing
    /// chance nodes (`Turn-End` tag=40 when solving exact 48-River Turn-Root, or `Flop-End` tag=3
    /// when solving 1-hop/exact Flop-Root).
    pub harvest_end_path: Option<std::path::PathBuf>,
    /// Minimum per-player reach fraction of root mass required to harvest an intermediate chance node.
    pub min_harvest_reach_frac: f32,
}

#[derive(Debug, Clone, Copy)]
struct FastRng(u64);

impl FastRng {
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

    fn sample_board(&mut self, n: usize) -> Board {
        let mut deck = Card::deck();
        for i in 0..n {
            let j = i + (self.next_u64() as usize % (deck.len() - i));
            deck.swap(i, j);
        }
        Board::new(deck[..n].to_vec()).unwrap()
    }
}

/// Sample a realistic + diversified pair of ranges (70% preflop-derived + random street filtering,
/// 30% randomized sparse Dirichlet-like range) along with full 200BB SPR coverage (`[0.35, 100.0]`).
fn sample_pbs(
    rng: &mut FastRng,
    board: &Board,
    max_combos: Option<usize>,
) -> (u32, u32, RangeSpec, RangeSpec, bool) {
    // Full 200BB HUNL SPR mixture:
    // - 25% committed / 4BP / River-turn jams: [0.35, 3.0]
    // - 35% 3BP / raised postflop:             [3.0, 15.0]
    // - 40% deep 200BB SRP (SPR ~44-50) & Limp (SPR ~99): [15.0, 100.0]
    let u_spr = rng.next_f32();
    let (lo, hi) = if u_spr < 0.25 {
        (0.35f32, 3.0f32)
    } else if u_spr < 0.60 {
        (3.0f32, 15.0f32)
    } else {
        (15.0f32, 100.0f32)
    };
    let log_spr = lo.ln() + rng.next_f32() * (hi.ln() - lo.ln());
    let spr = log_spr.exp();
    let pot = 1000u32;
    let eff_stack = ((pot as f32 * spr).round() as u32).clamp(200, 120_000);

    let mut belief = BeliefState::uniform();
    let can_donk;
    if rng.next_f32() < 0.70 {
        // Realistic preflop line: SRP (50%), 3-bet pot (30%), 4-bet pot (10%), Limp pot (10%)
        let u = rng.next_f32();
        let mut st = HunlState::new_slumbot_hand();
        let line: &[HunlAction] = if u < 0.50 {
            &[HunlAction::BetTo(250), HunlAction::Call]
        } else if u < 0.80 {
            &[
                HunlAction::BetTo(250),
                HunlAction::BetTo(1000),
                HunlAction::Call,
            ]
        } else if u < 0.90 {
            &[
                HunlAction::BetTo(250),
                HunlAction::BetTo(1000),
                HunlAction::BetTo(2500),
                HunlAction::Call,
            ]
        } else {
            &[HunlAction::Call, HunlAction::Check]
        };
        for &act in line {
            belief.update_preflop_action(&st, act);
            let _ = st.apply_action(act);
        }
        can_donk = st.can_donk;
        // Apply smooth multiplicative perturbation so postflop ranges cover wide belief variations.
        // 25% of preflop-derived spots simulate realistic polarized Flop-XR / post-C-bet transitions
        // (polarized value+draw+bluff vs condensed/capped calling range) to eliminate deep-SPR XR OOD!
        if rng.next_f32() < 0.25 && board.cards().len() >= 3 {
            let bcards = board.cards();
            let mut b_rcnt = [0u8; 13];
            let mut b_scnt = [0u8; 4];
            let mut top_br = 0u8;
            for &c in bcards {
                b_rcnt[c.rank.index()] += 1;
                b_scnt[c.suit.index()] += 1;
                top_br = top_br.max(c.rank.index() as u8);
            }
            let polar_seat = if rng.next_f32() < 0.55 { Seat::Bb } else { Seat::Sb };
            let cond_seat = polar_seat.other();
            let all = all_1326_combos();
            let bluff_keep = 0.08 + 0.25 * rng.next_f32();
            let mid_keep = 0.05 + 0.20 * rng.next_f32();
            for (k, w) in belief.weights_mut(polar_seat).iter_mut().enumerate() {
                if *w <= 0.0 {
                    continue;
                }
                let (c1, c2) = all[k];
                let r1 = c1.rank.index() as u8;
                let r2 = c2.rank.index() as u8;
                let s1 = c1.suit.index();
                let s2 = c2.suit.index();
                let hit_top = r1 == top_br || r2 == top_br || (r1 == r2 && r1 > top_br);
                let hit_two = b_rcnt[r1 as usize] > 0 && b_rcnt[r2 as usize] > 0;
                let hit_set = r1 == r2 && b_rcnt[r1 as usize] > 0;
                let is_fd = (s1 == s2 && b_scnt[s1] >= 2)
                    || (b_scnt[s1] >= 3)
                    || (b_scnt[s2] >= 3);
                let is_mid_pair = (b_rcnt[r1 as usize] > 0 || b_rcnt[r2 as usize] > 0 || r1 == r2)
                    && !hit_top
                    && !hit_two
                    && !hit_set;
                if hit_top || hit_two || hit_set || is_fd {
                    *w *= 0.65 + 0.35 * rng.next_f32();
                } else if is_mid_pair {
                    *w *= mid_keep * (0.5 + rng.next_f32());
                } else {
                    *w *= bluff_keep * (0.2 + 1.4 * rng.next_f32());
                }
            }
            let top_trap = 0.10 + 0.45 * rng.next_f32();
            for (k, w) in belief.weights_mut(cond_seat).iter_mut().enumerate() {
                if *w <= 0.0 {
                    continue;
                }
                let (c1, c2) = all[k];
                let r1 = c1.rank.index() as u8;
                let r2 = c2.rank.index() as u8;
                let s1 = c1.suit.index();
                let s2 = c2.suit.index();
                let hit_any = b_rcnt[r1 as usize] > 0 || b_rcnt[r2 as usize] > 0 || r1 == r2;
                let hit_strong = (r1 == r2 && b_rcnt[r1 as usize] > 0)
                    || (b_rcnt[r1 as usize] > 0 && b_rcnt[r2 as usize] > 0);
                let is_fd = s1 == s2 && b_scnt[s1] >= 2;
                if hit_strong {
                    *w *= top_trap;
                } else if hit_any || is_fd {
                    *w *= 0.55 + 0.45 * rng.next_f32();
                } else {
                    *w *= 0.08 + 0.30 * rng.next_f32();
                }
            }
        } else {
            for seat in [Seat::Bb, Seat::Sb] {
                let sharp = 0.4 + rng.next_f32() * 2.2;
                let drop_prob = rng.next_f32() * 0.45;
                for w in belief.weights_mut(seat) {
                    if *w > 0.0 {
                        if rng.next_f32() < drop_prob {
                            *w *= 0.05 + 0.15 * rng.next_f32();
                        } else {
                            *w *= rng.next_f32().max(1e-3).powf(sharp);
                        }
                    }
                }
            }
        }
    } else {
        // Pure diversified Dirichlet-like range over live combos
        can_donk = rng.next_f32() < 0.50;
        for seat in [Seat::Bb, Seat::Sb] {
            let keep_rate = 0.08 + rng.next_f32() * 0.70;
            let power = 0.5 + rng.next_f32() * 2.5;
            for w in belief.weights_mut(seat) {
                if rng.next_f32() < keep_rate {
                    *w = rng.next_f32().max(1e-3).powf(power);
                } else {
                    *w = 0.0;
                }
            }
        }
    }
    belief.remove_board_conflicts(board);

    let oop = belief.to_range_spec(Seat::Bb, board, 0.01, max_combos, None);
    let ip = belief.to_range_spec(Seat::Sb, board, 0.01, max_combos, None);
    (pot, eff_stack, oop, ip, can_donk)
}

/// Sample a clean, unpoisoned, 169-class suit-symmetric preflop range for `Flop-Root` (`tag=30`)
/// dataset generation (ZERO legacy blueprint bias, explicit trapped & capped counterfactuals).
fn sample_clean_flop_root_class_range(rng: &mut FastRng, style: u32) -> [f32; 169] {
    use crate::preflop_solver::class169_from_index;
    let mut r = [0.0f32; 169];
    match style % 6 {
        0 => {
            // Linear top-p% range (open / value-heavy 3-bet / 4-bet)
            let cutoff = 0.06 + rng.next_f32() * 0.84;
            let width = 0.03 + rng.next_f32() * 0.12;
            for c in 0..169 {
                let s = class169_from_index(c).hunl_strength();
                let z = (s - cutoff) / width;
                r[c] = (1.0 / (1.0 + (-z).exp())).max(0.0);
            }
        }
        1 => {
            // Polarized value + suited/blocker bluffs (3BP / 4BP / 5BP aggressor)
            let val_thr = 0.55 + rng.next_f32() * 0.36;
            let bluff_lo = 0.22 + rng.next_f32() * 0.28;
            let bluff_w = 0.12 + rng.next_f32() * 0.65;
            for c in 0..169 {
                let h = class169_from_index(c);
                let s = h.hunl_strength();
                let v = 1.0 / (1.0 + (-(s - val_thr) / 0.04).exp());
                let bl = if s >= bluff_lo && s < val_thr {
                    h.polar_bluff_affinity() * bluff_w
                } else {
                    0.0
                };
                r[c] = (v + bl).clamp(0.0, 1.0);
            }
        }
        2 => {
            // Capped / condensed calling range WITH realistic AA/KK/QQ slow-play traps (0%..55%)
            let lo = 0.12 + rng.next_f32() * 0.48;
            let hi = (lo + 0.15 + rng.next_f32() * 0.45).min(0.96);
            let top_trap = if rng.next_f32() < 0.35 {
                0.0 // Explicitly include pure capped 0%-AA/KK calling ranges!
            } else {
                0.05 + rng.next_f32() * 0.50
            };
            for c in 0..169 {
                let s = class169_from_index(c).hunl_strength();
                let p_lo = 1.0 / (1.0 + (-(s - lo) / 0.05).exp());
                let p_hi = 1.0 / (1.0 + ((s - hi) / 0.05).exp());
                r[c] = (p_lo * (p_hi + (1.0 - p_hi) * top_trap)).clamp(0.0, 1.0);
            }
        }
        3 => {
            // Narrow 4BP / 5BP top-heavy range (pairs + broadways + A5s-A4s)
            let pair_floor = (rng.next_u64() % 10) as usize; // 22..JJ floor
            let suited_thr = 0.52 + rng.next_f32() * 0.32;
            let off_thr = 0.68 + rng.next_f32() * 0.24;
            for c in 0..169 {
                let h = class169_from_index(c);
                let s = h.hunl_strength();
                let keep = if h.is_pair() {
                    (h.high as usize) >= pair_floor
                } else if h.suited {
                    s >= suited_thr || (h.high == 12 && h.low <= 3 && rng.next_f32() < 0.6)
                } else {
                    s >= off_thr
                };
                if keep {
                    r[c] = 0.25 + 0.75 * rng.next_f32();
                }
            }
            // Guarantee AA/KK/AKs present unless explicitly dropped 25% of time
            if rng.next_f32() > 0.25 {
                r[12] = 0.4 + 0.6 * rng.next_f32(); // AA
                r[11] = 0.4 + 0.6 * rng.next_f32(); // KK
            }
        }
        4 => {
            // Sparse / Gadget-game / Counterfactual subset (6..45 classes)
            let k = 6 + (rng.next_u64() as usize % 40);
            for _ in 0..k {
                let idx = rng.next_u64() as usize % 169;
                r[idx] = 0.15 + 0.85 * rng.next_f32();
            }
        }
        _ => {
            // Continuous softmax / Dirichlet-like 169-class distribution
            let temp = 0.4 + rng.next_f32() * 2.5;
            for c in 0..169 {
                let u1 = rng.next_f32().max(1e-6);
                let u2 = rng.next_f32();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                r[c] = (z * temp).clamp(-5.5, 5.5).exp();
            }
        }
    }
    // Smooth class-level multiplicative jitter
    let jitter = rng.next_f32() * 0.40;
    if jitter > 0.05 {
        for v in &mut r {
            if *v > 0.0 {
                let u1 = rng.next_f32().max(1e-6);
                let u2 = rng.next_f32();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                *v *= (jitter * z).clamp(-1.5, 1.5).exp();
            }
        }
    }
    if r.iter().copied().sum::<f32>() <= 1e-8 {
        r.fill(1.0);
    }
    r
}

/// Stratified 5-regime `Flop-Root` (`street_tag = 30`) PBS sampler with:
/// - Exact quotient-space canonical 1,755-Flop Feistel coverage
/// - 5 equal 20% SPR strata: 5BP `[0.08, 1.5]`, 4BP `[1.5, 5.5]`, 3BP `[5.5, 16.0]`,
///   SRP `[16.0, 52.0]`, Limp `[52.0, 110.0]`
/// - Strict 50/50 independent `can_donk` across ALL SPR strata (zero confounding!)
/// - Clean, unpoisoned 169-class suit-symmetric ranges (uncompressed for `SPR >= 1.50`).
fn sample_flop_root_pbs(
    rng: &mut FastRng,
    sample_idx: usize,
    seed: u64,
    max_combos: Option<usize>,
) -> (Board, u32, u32, RangeSpec, RangeSpec, bool) {
    use crate::preflop_solver::{canonical_1755_flops, class169_from_cards};
    let canon = canonical_1755_flops();
    let stride = 733usize; // gcd(733, 1755) == 1
    let offset = (seed as usize) % canon.len();
    let f_idx = (offset + sample_idx.wrapping_mul(stride)) % canon.len();
    let board = canon[f_idx].0.clone();

    // 5 equal 20% SPR strata spanning 5BP -> Limp
    let stratum = (sample_idx + (seed as usize)) % 5;
    let (lo_spr, hi_spr) = match stratum {
        0 => (0.08f32, 1.50f32),  // 5BP / Committed (solved EXACT DepthLimit::None!)
        1 => (1.50f32, 5.50f32),  // 4BP
        2 => (5.50f32, 16.0f32),  // 3BP
        3 => (16.0f32, 52.0f32),  // SRP
        _ => (52.0f32, 110.0f32), // Limp / Ultra-deep
    };
    let spr = (lo_spr.ln() + rng.next_f32() * (hi_spr.ln() - lo_spr.ln())).exp();
    let pot = 1000u32;
    let eff_stack = ((pot as f32 * spr).round() as u32).clamp(80, 120_000);

    // Strict 50/50 independent can_donk across ALL strata (eliminates spurious SPR/can_donk shortcuts!)
    let can_donk = (rng.next_u64() & 1) == 1;

    let mut belief = BeliefState::uniform();
    let u_mode = rng.next_f32();
    if u_mode < 0.30 {
        // Clean heuristic preflop line matched roughly to SPR band (+ smooth 169-class perturbation)
        let mut st = HunlState::new_slumbot_hand();
        let line: &[HunlAction] = match stratum {
            0 => &[HunlAction::BetTo(250), HunlAction::BetTo(1000), HunlAction::BetTo(2500), HunlAction::BetTo(6000), HunlAction::Call],
            1 => &[HunlAction::BetTo(250), HunlAction::BetTo(1000), HunlAction::BetTo(2500), HunlAction::Call],
            2 => &[HunlAction::BetTo(250), HunlAction::BetTo(1000), HunlAction::Call],
            3 => &[HunlAction::BetTo(250), HunlAction::Call],
            _ => &[HunlAction::Call, HunlAction::Check],
        };
        for &act in line {
            if st.outcome != crate::state::HandOutcome::Ongoing || st.street != crate::state::HandStreet::Preflop {
                break;
            }
            let clamped = st.clamp_action(act);
            belief.update_preflop_action(&st, clamped);
            let _ = st.apply_action(clamped);
        }
        // Class-consistent perturbation preserving suit symmetry + optional AA/KK/QQ trap boost
        let all = all_1326_combos();
        for seat in [Seat::Bb, Seat::Sb] {
            let mut cm = [1.0f32; 169];
            let sharp = 0.4 + rng.next_f32() * 1.6;
            let drop_p = rng.next_f32() * 0.25;
            for c in 0..169 {
                cm[c] = if rng.next_f32() < drop_p {
                    0.02 + 0.15 * rng.next_f32()
                } else {
                    rng.next_f32().max(1e-2).powf(sharp)
                };
            }
            // Explicitly ensure trapped AA/KK/QQ appear in 3BP/4BP calling ranges 50% of the time
            if stratum <= 2 && rng.next_f32() < 0.50 {
                cm[12] = 0.25 + 0.75 * rng.next_f32();
                cm[11] = 0.25 + 0.75 * rng.next_f32();
                cm[10] = 0.25 + 0.75 * rng.next_f32();
            }
            let ws = belief.weights_mut(seat);
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                let cl = class169_from_cards(c1, c2);
                if ws[idx] > 0.0 {
                    ws[idx] *= cm[cl];
                } else if stratum <= 2 && cl >= 10 && cl <= 12 && rng.next_f32() < 0.35 {
                    ws[idx] = 0.20 * cm[cl];
                }
            }
        }
    } else {
        // Pure 169-class suit-symmetric synthetic / counterfactual ranges
        let (s1, s2) = if stratum == 0 && rng.next_f32() < 0.65 {
            // Shallow 5BP realistic narrow / polarized / sparse ranges
            (
                if rng.next_f32() < 0.5 { 3 } else { 1 },
                if rng.next_f32() < 0.5 { 3 } else { 2 },
            )
        } else {
            (rng.next_u64() as u32 % 6, rng.next_u64() as u32 % 6)
        };
        let r_sb = sample_clean_flop_root_class_range(rng, s1);
        let r_bb = sample_clean_flop_root_class_range(rng, s2);
        let all = all_1326_combos();
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let cl = class169_from_cards(c1, c2);
            belief.sb_weights[idx] = r_sb[cl];
            belief.bb_weights[idx] = r_bb[cl];
        }
    }
    belief.remove_board_conflicts(&board);

    // At SPR < 1.50 we solve EXACT 49x48 DepthLimit::None: real 5BP ranges have 30-150 combos;
    // cap only ultra-wide synthetic ranges at 180 suit-symmetric combos so every exact low-SPR
    // solve finishes in ~0.1-0.4s with zero stragglers!
    // At SPR >= 1.50 (V14-Champ179k BeforeChance(Flop)), keep UNCOMPRESSED full active ranges!
    let eff_max_combos = if spr < 1.50 {
        Some(max_combos.unwrap_or(180).min(180))
    } else {
        max_combos
    };
    let oop = if let Some(mc) = eff_max_combos {
        build_suit_symmetric_range(&belief, Seat::Bb, &board, mc)
            .unwrap_or_else(|_| belief.to_range_spec(Seat::Bb, &board, 0.001, Some(mc), None))
    } else {
        belief.to_range_spec(Seat::Bb, &board, 0.001, None, None)
    };
    let ip = if let Some(mc) = eff_max_combos {
        build_suit_symmetric_range(&belief, Seat::Sb, &board, mc)
            .unwrap_or_else(|_| belief.to_range_spec(Seat::Sb, &board, 0.001, Some(mc), None))
    } else {
        belief.to_range_spec(Seat::Sb, &board, 0.001, None, None)
    };
    (board, pot, eff_stack, oop, ip, can_donk)
}

/// Install symmetric continuous Mode C Sizing-Prior / v3 Critic Hero menus for BOTH OOP and IP
/// onto `tb` on `street` (`Street::Flop` or `Street::Turn`), preserving counter-raises against
/// micro-bets (`<= 0.35P`) and exact suit-symmetry (`exact_L1 = 0.000000`).
fn apply_sizing_prior_symmetric_tree_builder(
    mut tb: TreeBuilder,
    street: Street,
    root_state: &pokedr_core::PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    sizing_prior: &crate::sizing_prior::AcmSizingPriorNet,
    max_raises: u8,
) -> Result<TreeBuilder, String> {
    use pokedr_core::{BetSizeSpec, RaiseSizeSpec, RakeConfig};
    let ensure_micro_counter =
        |bets: &[BetSizeSpec], opp_raises: &mut Vec<RaiseSizeSpec>, counter_frac: f32| {
            let has_small = bets
                .iter()
                .any(|b| matches!(*b, BetSizeSpec::PotFraction(f) if f <= 0.35));
            if has_small
                && !opp_raises
                    .iter()
                    .any(|r| matches!(*r, RaiseSizeSpec::PotFraction(f) if f >= counter_frac - 0.15))
            {
                opp_raises.push(RaiseSizeSpec::PotFraction(counter_frac));
            }
        };

    match street {
        Street::Flop => {
            let oop_plan = sizing_prior.propose_flop_plan(
                root_state,
                oop_range,
                ip_range,
                Player::Oop,
                None,
                RakeConfig::NONE,
                max_raises,
            )?;
            let ip_plan = sizing_prior.propose_flop_plan(
                root_state,
                oop_range,
                ip_range,
                Player::Ip,
                None,
                RakeConfig::NONE,
                max_raises,
            )?;
            let mut oop_raises = oop_plan.hero_flop_raises;
            let mut ip_raises = ip_plan.hero_flop_raises;
            ensure_micro_counter(&oop_plan.hero_flop_bets, &mut ip_raises, 1.50);
            ensure_micro_counter(&ip_plan.hero_flop_bets, &mut oop_raises, 1.50);
            tb = tb
                .with_player_street_bets(
                    Street::Flop,
                    Player::Oop,
                    oop_plan.hero_flop_bets,
                    root_state.can_donk,
                )
                .with_player_street_raises(Street::Flop, Player::Oop, oop_raises)
                .with_player_street_max_raises(Street::Flop, Player::Oop, max_raises)
                .with_player_street_bets(Street::Flop, Player::Ip, ip_plan.hero_flop_bets, true)
                .with_player_street_raises(Street::Flop, Player::Ip, ip_raises)
                .with_player_street_max_raises(Street::Flop, Player::Ip, max_raises);
        }
        Street::Turn => {
            let oop_plan = sizing_prior.propose_turn_plan(
                root_state,
                oop_range,
                ip_range,
                Player::Oop,
                None,
                RakeConfig::NONE,
                max_raises,
            )?;
            let ip_plan = sizing_prior.propose_turn_plan(
                root_state,
                oop_range,
                ip_range,
                Player::Ip,
                None,
                RakeConfig::NONE,
                max_raises,
            )?;
            let mut oop_raises = oop_plan.hero_turn_raises;
            let mut ip_raises = ip_plan.hero_turn_raises;
            ensure_micro_counter(&oop_plan.hero_turn_bets, &mut ip_raises, 1.25);
            ensure_micro_counter(&ip_plan.hero_turn_bets, &mut oop_raises, 1.25);
            tb = tb
                .with_player_street_bets(
                    Street::Turn,
                    Player::Oop,
                    oop_plan.hero_turn_bets,
                    root_state.can_donk,
                )
                .with_player_street_raises(Street::Turn, Player::Oop, oop_raises)
                .with_player_street_max_raises(Street::Turn, Player::Oop, max_raises)
                .with_player_street_bets(Street::Turn, Player::Ip, ip_plan.hero_turn_bets, true)
                .with_player_street_raises(Street::Turn, Player::Ip, ip_raises)
                .with_player_street_max_raises(Street::Turn, Player::Ip, max_raises);
        }
        Street::River => {}
    }
    Ok(tb)
}

#[allow(dead_code)]
fn solve_single_sample(cfg: &DatasetGenConfig, sample_idx: usize) -> Result<DatasetSample, String> {
    solve_single_sample_with_harvest(cfg, sample_idx).map(|(s, _)| s)
}

fn solve_single_sample_with_harvest(
    cfg: &DatasetGenConfig,
    sample_idx: usize,
) -> Result<(DatasetSample, Vec<DatasetSample>), String> {
    let mut rng = FastRng::new(
        cfg.seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(sample_idx as u64 + 1),
    );
    let board_len = match cfg.street {
        Street::Flop => 3,
        Street::Turn => 4,
        Street::River => 5,
    };
    let use_sp = cfg
        .selfplay_pbs
        .as_ref()
        .filter(|bank| !bank.is_empty())
        .is_some_and(|_| rng.next_f32() < cfg.selfplay_frac.clamp(0.0, 1.0));
    let is_flop_root = cfg.street == Street::Flop && !cfg.before_chance;
    let (board, pot, eff_stack, oop_range, ip_range, can_donk) = if use_sp {
        let bank = cfg.selfplay_pbs.as_ref().unwrap();
        let rec = &bank[(rng.next_u64() as usize) % bank.len()];
        let deck = Card::deck();
        let b_cards: Vec<Card> = rec.board_cards[..rec.board_len as usize]
            .iter()
            .map(|&idx| deck[idx as usize])
            .collect();
        let b = Board::new(b_cards)?;
        // Small multiplicative range jitter (10%) prevents overfitting repeated self-play roots
        // while preserving exact polarized-vs-condensed structure and true 200BB SPR.
        let mut belief = BeliefState::uniform();
        for i in 0..NUM_PRIVATE_COMBOS {
            let jo = 0.90 + 0.20 * rng.next_f32();
            let ji = 0.90 + 0.20 * rng.next_f32();
            belief.sb_weights[i] = rec.ip_range[i] * ji;
            belief.bb_weights[i] = rec.oop_range[i] * jo;
        }
        belief.remove_board_conflicts(&b);
        let oop = belief.to_range_spec(Seat::Bb, &b, 0.003, cfg.max_range_combos, None);
        let ip = belief.to_range_spec(Seat::Sb, &b, 0.003, cfg.max_range_combos, None);
        let pot_u = (rec.pot.round() as u32).max(100);
        let eff_u = (rec.eff_stack.round() as u32).max(100);
        (b, pot_u, eff_u, oop, ip, rec.can_donk)
    } else if is_flop_root {
        sample_flop_root_pbs(&mut rng, sample_idx, cfg.seed, cfg.max_range_combos)
    } else {
        let b = rng.sample_board(board_len);
        let (p, mut e, o, i, cd) = sample_pbs(&mut rng, &b, cfg.max_range_combos);
        if cfg.sobolev_tree && cfg.street == Street::Flop && cfg.before_chance {
            // Stratified log-SPR across all 4 Gate 4B-1 strata (0.3-1.5 / 1.5-4.0 / 4.0-10.0 / 10.0-25.0)
            // while selfplay_pbs covers real 200BB SPR up to 50+.
            let u = rng.next_f32();
            let (lo, hi) = if u < 0.25 {
                (0.30f32, 1.50f32)
            } else if u < 0.50 {
                (1.50f32, 4.00f32)
            } else if u < 0.75 {
                (4.00f32, 10.00f32)
            } else {
                (10.00f32, 25.00f32)
            };
            let spr_s = (lo.ln() + rng.next_f32() * (hi.ln() - lo.ln())).exp();
            e = ((p as f32 * spr_s).round() as u32).max(200);
        }
        (b, p, e, o, i, cd)
    };

    // Stage-3 BeforeChance(Flop) / Stage-2B BeforeChance(Turn) Continuation ValueNet target generation:
    // Exact next-street chance-weighted expectation E_{c}[V_next(b U {c}, P, S, r_o|_c, r_i|_c)]
    // evaluated directly from a trained next-street ValueNet (`turn_leaf_evaluator`).
    // Strictly zero-sum by construction and ~100x faster than solving full trees per sample!
    if (cfg.street == Street::Flop || cfg.street == Street::Turn) && cfg.before_chance {
        if let Some(turn_eval) = &cfg.turn_leaf_evaluator {
            let oop_combos: Vec<ComboWeight> = oop_range
                .combos()
                .iter()
                .copied()
                .filter(|cw| !board.contains(cw.first) && !board.contains(cw.second) && cw.weight > 0.0)
                .collect();
            let ip_combos: Vec<ComboWeight> = ip_range
                .combos()
                .iter()
                .copied()
                .filter(|cw| !board.contains(cw.first) && !board.contains(cw.second) && cw.weight > 0.0)
                .collect();
            let oop_sum: f32 = oop_combos.iter().map(|c| c.weight).sum();
            let ip_sum: f32 = ip_combos.iter().map(|c| c.weight).sum();
            if oop_sum <= 1e-9 || ip_sum <= 1e-9 {
                return Err("degenerate empty range in flop-end sample".to_string());
            }

            let mut oop_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
            let mut oop_reach_base = Vec::with_capacity(oop_combos.len());
            let mut ip_reach_base = Vec::with_capacity(ip_combos.len());
            for cw in &oop_combos {
                let v = cw.weight / oop_sum;
                oop_reach_base.push(v);
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    oop_range_1326[idx] = v;
                }
            }
            for cw in &ip_combos {
                let v = cw.weight / ip_sum;
                ip_reach_base.push(v);
                if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                    ip_range_1326[idx] = v;
                }
            }

            let mut num_oop = vec![0.0f32; oop_combos.len()];
            let mut den_oop = vec![0.0f32; oop_combos.len()];
            let mut num_ip = vec![0.0f32; ip_combos.len()];
            let mut den_ip = vec![0.0f32; ip_combos.len()];

            let mut oop_reach_t = vec![0.0f32; oop_combos.len()];
            let mut ip_reach_t = vec![0.0f32; ip_combos.len()];
            let mut out_oop_t = vec![0.0f32; oop_combos.len()];
            let mut out_ip_t = vec![0.0f32; ip_combos.len()];
            let pot_f = pot as f32;

            for tc in board.remaining_deck() {
                let turn_board = board.push(tc)?;
                let mut o_sum_t = 0.0f32;
                let mut i_sum_t = 0.0f32;
                let mut o_card_t = [0.0f32; 52];
                let mut i_card_t = [0.0f32; 52];
                for (i, cw) in oop_combos.iter().enumerate() {
                    let r = if cw.first == tc || cw.second == tc {
                        0.0
                    } else {
                        oop_reach_base[i]
                    };
                    oop_reach_t[i] = r;
                    if r > 0.0 {
                        o_sum_t += r;
                        o_card_t[cw.first.index()] += r;
                        o_card_t[cw.second.index()] += r;
                    }
                }
                for (j, cw) in ip_combos.iter().enumerate() {
                    let r = if cw.first == tc || cw.second == tc {
                        0.0
                    } else {
                        ip_reach_base[j]
                    };
                    ip_reach_t[j] = r;
                    if r > 0.0 {
                        i_sum_t += r;
                        i_card_t[cw.first.index()] += r;
                        i_card_t[cw.second.index()] += r;
                    }
                }
                if o_sum_t <= 1e-12 || i_sum_t <= 1e-12 {
                    continue;
                }
                let ctx_o = LeafEvalContext {
                    board: &turn_board,
                    pot,
                    oop_total_commit: 0,
                    ip_total_commit: 0,
                    oop_stack: eff_stack,
                    ip_stack: eff_stack,
                    can_donk,
                    rake: pokedr_core::RakeConfig::NONE,
                    update_player: Player::Oop,
                    oop_combos: &oop_combos,
                    ip_combos: &ip_combos,
                    oop_reach: &oop_reach_t,
                    ip_reach: &ip_reach_t,
                };
                turn_eval.evaluate_leaf(&ctx_o, &mut out_oop_t)?;
                let ctx_i = LeafEvalContext {
                    update_player: Player::Ip,
                    ..ctx_o
                };
                turn_eval.evaluate_leaf(&ctx_i, &mut out_ip_t)?;

                for (i, cw) in oop_combos.iter().enumerate() {
                    if cw.first == tc || cw.second == tc {
                        continue;
                    }
                    let same_ip = combo_index_1326(cw.first, cw.second)
                        .map(|idx| ip_range_1326[idx])
                        .unwrap_or(0.0);
                    let ip_mass_t = (i_sum_t - i_card_t[cw.first.index()] - i_card_t[cw.second.index()]
                        + same_ip)
                        .max(0.0);
                    if ip_mass_t > 1e-12 {
                        num_oop[i] += out_oop_t[i];
                        den_oop[i] += pot_f * ip_mass_t;
                    }
                }
                for (j, cw) in ip_combos.iter().enumerate() {
                    if cw.first == tc || cw.second == tc {
                        continue;
                    }
                    let same_oop = combo_index_1326(cw.first, cw.second)
                        .map(|idx| oop_range_1326[idx])
                        .unwrap_or(0.0);
                    let oop_mass_t = (o_sum_t - o_card_t[cw.first.index()] - o_card_t[cw.second.index()]
                        + same_oop)
                        .max(0.0);
                    if oop_mass_t > 1e-12 {
                        num_ip[j] += out_ip_t[j];
                        den_ip[j] += pot_f * oop_mass_t;
                    }
                }
            }

            let mut oop_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
            for (i, cw) in oop_combos.iter().enumerate() {
                if den_oop[i] > 1e-9 {
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        oop_cfv_1326[idx] = num_oop[i] / den_oop[i];
                    }
                }
            }
            for (j, cw) in ip_combos.iter().enumerate() {
                if den_ip[j] > 1e-9 {
                    if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                        ip_cfv_1326[idx] = num_ip[j] / den_ip[j];
                    }
                }
            }

            let mut board_cards = [255u8; 5];
            for (i, card) in board.cards().iter().enumerate() {
                board_cards[i] = card.index() as u8;
            }
            return Ok((
                DatasetSample {
                    board_len: board_len as u8,
                    board_cards,
                    can_donk,
                    pot: pot as f32,
                    eff_stack: eff_stack as f32,
                    oop_range: oop_range_1326,
                    ip_range: ip_range_1326,
                    oop_cfv: oop_cfv_1326,
                    ip_cfv: ip_cfv_1326,
                    d_oop_ev_dlog1p_spr: f32::NAN,
                },
                Vec::new(),
            ));
        } else if cfg.street == Street::Flop && cfg.sobolev_tree {
            return solve_exact_flop_end_sobolev(
                &board,
                pot,
                eff_stack,
                can_donk,
                &oop_range,
                &ip_range,
                cfg.iterations,
            )
            .map(|s| (s, Vec::new()));
        }
    }

    let spr = eff_stack as f32 / pot.max(1) as f32;
    // Per Astra Pre-A Guard: at shallow 5BP SPR < 1.50, Flop-Root uses EXACT 49x48 DepthLimit::None
    // (0 neural error, < 0.5s/tree!), while at SPR >= 1.50 it uses V14-Champ179k BeforeChance(Flop)
    // under the FULL `AgentMode::Match` Flop abstraction (100% Preflop->Flop self-consistent!).
    let exact_low_spr_flop_root = is_flop_root && spr < 1.50;
    let (pot, eff_stack, abstraction) = if cfg.sobolev_tree && cfg.turn_leaf_evaluator.is_none() {
        let p_scale = 10_000u32;
        let s_scale = ((p_scale as f64) * (spr as f64)).round().max(100.0) as u32;
        let abs = threshold_free_sobolev_abstraction();
        (p_scale, s_scale, abs)
    } else if exact_low_spr_flop_root {
        let mut abs = postflop_abstraction_for_spot(Street::Flop, AgentMode::Match, spr);
        abs.turn = pokedr_core::StreetTemplate {
            first_bet_sizes: vec![
                pokedr_core::BetSizeSpec::PotFraction(0.50),
                pokedr_core::BetSizeSpec::AllIn,
            ],
            donk_bet_sizes: vec![
                pokedr_core::BetSizeSpec::PotFraction(0.50),
                pokedr_core::BetSizeSpec::AllIn,
            ],
        };
        abs.river = pokedr_core::StreetTemplate {
            first_bet_sizes: vec![
                pokedr_core::BetSizeSpec::PotFraction(0.50),
                pokedr_core::BetSizeSpec::AllIn,
            ],
            donk_bet_sizes: vec![pokedr_core::BetSizeSpec::AllIn],
        };
        abs.raise.raise_sizes = vec![pokedr_core::RaiseSizeSpec::AllIn];
        abs.raise.max_raises_per_street = 1;
        (pot, eff_stack, abs)
    } else {
        let abstraction_mode = if is_flop_root
            || cfg.street == Street::River
            || (cfg.street == Street::Turn && cfg.turn_leaf_evaluator.is_none())
        {
            AgentMode::Match
        } else {
            AgentMode::FastEval
        };
        (
            pot,
            eff_stack,
            postflop_abstraction_for_spot(cfg.street, abstraction_mode, spr),
        )
    };
    let depth_limit = match cfg.street {
        Street::River => DepthLimit::None,
        Street::Turn => {
            if cfg.turn_leaf_evaluator.is_some() {
                if cfg.turn_leaf_before_chance {
                    DepthLimit::BeforeChance(Street::Turn)
                } else {
                    DepthLimit::AfterChance(Street::River)
                }
            } else {
                DepthLimit::None
            }
        }
        Street::Flop => {
            if exact_low_spr_flop_root {
                DepthLimit::None
            } else if cfg.turn_leaf_evaluator.is_some() && cfg.turn_leaf_before_chance {
                DepthLimit::BeforeChance(Street::Flop)
            } else {
                DepthLimit::AfterChance(Street::Turn)
            }
        }
    };
    let leaf_eval = if exact_low_spr_flop_root {
        None
    } else {
        match cfg.street {
            Street::Turn | Street::Flop => cfg.turn_leaf_evaluator.clone(),
            _ => None,
        }
    };

    let root_state = pokedr_core::PublicState {
        street: cfg.street,
        board: board.clone(),
        pot,
        oop_stack: eff_stack,
        ip_stack: eff_stack,
        oop_street_commit: 0,
        ip_street_commit: 0,
        last_raise_size: 0,
        raises_this_street: 0,
        checks_this_street: 0,
        can_donk: matches!(cfg.street, Street::Flop | Street::Turn) && can_donk,
        player: Player::Oop,
    };
    let max_raises_cap = abstraction.raise.max_raises_per_street.max(1);
    let mut tb = TreeBuilder::new(TreeTemplate {
        action_abstraction: abstraction,
        chance_expansion: ChanceExpansion::Isomorphic,
    })
    .map_err(|e| format!("TreeBuilder::new failed: {e:?}"))?;
    if let Some(ref sp) = cfg.sizing_prior {
        if matches!(cfg.street, Street::Flop | Street::Turn) {
            tb = apply_sizing_prior_symmetric_tree_builder(
                tb,
                cfg.street,
                &root_state,
                &oop_range,
                &ip_range,
                sp.as_ref(),
                max_raises_cap.min(2),
            )?;
        }
    }
    let future_max_raises =
        if cfg.street == Street::Turn && depth_limit == DepthLimit::None && !cfg.sobolev_tree {
            Some(1)
        } else {
            None
        };
    let (tree, _) = tb
        .build_from_state_with_forced_path(
            root_state,
            oop_range.clone(),
            ip_range.clone(),
            depth_limit,
            &[],
            future_max_raises,
        )
        .map_err(|e| format!("TreeBuilder::build_from_state failed: {e:?}"))?;

    let mut solver =
        NodeLocalCfrSolver::new_with_leaf_evaluator(tree, oop_range, ip_range, leaf_eval.clone())?;
    if leaf_eval.is_some()
        && matches!(
            depth_limit,
            DepthLimit::BeforeChance(Street::Flop) | DepthLimit::BeforeChance(Street::Turn)
        )
    {
        let _ = crate::equity_features::prewarm_active_plan(
            &board,
            solver.oop_combos(),
            solver.ip_combos(),
        );
    }
    let cfr_config = RealCfrConfig {
        iterations: if exact_low_spr_flop_root {
            cfg.iterations.min(64)
        } else {
            cfg.iterations
        },
        variant: RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 5.0,
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };
    solver.run_with_progress(cfr_config, |_| {})?;

    let (oop_cfv_raw, ip_cfv_raw) = solver.root_cfv()?;
    // A5 fix: disable fixed-pot-fraction Envelope-Theorem Sobolev gradient when SPR-dependent
    // continuous `--sizing-prior` trees are active!
    let d_oop_ev_dlog1p_spr = if cfg.sobolev_tree && leaf_eval.is_none() && cfg.sizing_prior.is_none() {
        solver.stack_scaling_sobolev_gradient()?.d_oop_ev_dlog1p_spr as f32
    } else {
        f32::NAN
    };
    let oop_combos = solver.oop_combos();
    let ip_combos = solver.ip_combos();
    let oop_sum: f32 = oop_combos.iter().map(|c| c.weight).sum();
    let ip_sum: f32 = ip_combos.iter().map(|c| c.weight).sum();
    if oop_sum <= 1e-9 || ip_sum <= 1e-9 {
        return Err("degenerate empty range in sample".to_string());
    }

    let mut oop_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_card_sum = [0.0f32; 52];
    let mut ip_card_sum = [0.0f32; 52];

    for cw in oop_combos {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let v = cw.weight / oop_sum;
            oop_range_1326[idx] = v;
            oop_card_sum[cw.first.index()] += v;
            oop_card_sum[cw.second.index()] += v;
        }
    }
    for cw in ip_combos {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let v = cw.weight / ip_sum;
            ip_range_1326[idx] = v;
            ip_card_sum[cw.first.index()] += v;
            ip_card_sum[cw.second.index()] += v;
        }
    }

    // Store conditional pot-fraction EV: CFV_root[h] / (pot * opp_non_blocked_reach[h]).
    // This factors out trivial blocker multiplication so the ValueNet predicts pure EV/pot.
    let pot_f = pot as f32;
    for (i, cw) in oop_combos.iter().enumerate() {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_ip = (1.0 - ip_card_sum[cw.first.index()] - ip_card_sum[cw.second.index()]
                + ip_range_1326[idx])
                .max(0.0);
            let denom = pot_f * ip_sum * m_ip;
            if denom > 1e-9 {
                oop_cfv_1326[idx] = oop_cfv_raw[i] / denom;
            }
        }
    }
    for (j, cw) in ip_combos.iter().enumerate() {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_oop = (1.0 - oop_card_sum[cw.first.index()] - oop_card_sum[cw.second.index()]
                + oop_range_1326[idx])
                .max(0.0);
            let denom = pot_f * oop_sum * m_oop;
            if denom > 1e-9 {
                ip_cfv_1326[idx] = ip_cfv_raw[j] / denom;
            }
        }
    }

    let mut board_cards = [255u8; 5];
    for (i, card) in board.cards().iter().enumerate() {
        board_cards[i] = card.index() as u8;
    }

    let mut harvested = Vec::new();
    let can_harvest_chance = cfg.harvest_end_path.is_some()
        && matches!(cfg.street, Street::Flop | Street::Turn)
        && !cfg.before_chance
        && !matches!(
            depth_limit,
            DepthLimit::BeforeChance(Street::Flop) | DepthLimit::BeforeChance(Street::Turn)
        );
    if can_harvest_chance {
        let min_rf = if cfg.min_harvest_reach_frac > 0.0 {
            cfg.min_harvest_reach_frac
        } else {
            0.03
        };
        let chance_nodes = solver.street_chance_nodes_cfv(board_len, min_rf)?;
        harvested.reserve(chance_nodes.len());
        for cn in chance_nodes {
            let eff = cn.oop_stack.min(cn.ip_stack);
            let cn_sob = if cfg.sobolev_tree && leaf_eval.is_none() {
                cn.d_oop_ev_dlog1p_spr
            } else {
                f32::NAN
            };
            if let Some(hs) = pack_node_cfv_sample(
                &cn.board,
                cn.pot,
                eff,
                cn.can_donk,
                cn.oop_total_commit,
                cn.ip_total_commit,
                solver.oop_combos(),
                solver.ip_combos(),
                &cn.oop_reach,
                &cn.ip_reach,
                &cn.oop_cfv,
                &cn.ip_cfv,
                cn_sob,
            ) {
                harvested.push(hs);
            }
        }
    }

    Ok((
        DatasetSample {
            board_len: board_len as u8,
            board_cards,
            can_donk,
            pot: pot_f,
            eff_stack: eff_stack as f32,
            oop_range: oop_range_1326,
            ip_range: ip_range_1326,
            oop_cfv: oop_cfv_1326,
            ip_cfv: ip_cfv_1326,
            d_oop_ev_dlog1p_spr,
        },
        harvested,
    ))
}

/// Threshold-free, non-geometric fixed-pot-fraction + overbet + explicit-AllIn abstraction
/// (`max_raises = 2`) where ONLY `TerminalReason::AllIn` showdowns depend on effective stack `S_0`,
/// guaranteeing exact 1-pass `stack_scaling_sobolev_gradient()` across `SPR 0.3..100.0`.
pub fn threshold_free_sobolev_abstraction() -> pokedr_core::ActionAbstraction {
    use pokedr_core::{ActionAbstraction, BetSizeSpec, RaisePolicy, RaiseSizeSpec, StreetTemplate};
    ActionAbstraction {
        min_bet: 100,
        flop: StreetTemplate {
            first_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.33),
                BetSizeSpec::PotFraction(0.85),
                BetSizeSpec::AllIn,
            ],
            donk_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.33),
                BetSizeSpec::AllIn,
            ],
        },
        turn: StreetTemplate {
            first_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.50),
                BetSizeSpec::PotFraction(1.50),
                BetSizeSpec::AllIn,
            ],
            donk_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.50),
                BetSizeSpec::AllIn,
            ],
        },
        river: StreetTemplate {
            first_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.75),
                BetSizeSpec::PotFraction(2.00),
                BetSizeSpec::AllIn,
            ],
            donk_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.75),
                BetSizeSpec::AllIn,
            ],
        },
        raise: RaisePolicy {
            raise_multiplier: 2.5,
            raise_sizes: vec![RaiseSizeSpec::PotFraction(1.00), RaiseSizeSpec::AllIn],
            max_raises_per_street: 2,
            shove_spr_threshold: 0.0,
            shove_commit_fraction: 1.0,
            add_all_in_threshold: 0.0,
            force_all_in_threshold: 0.0,
            merging_threshold: 0.0,
        },
    }
}

/// Companion `.pdrsob` path for a `.pdrds` path (replaces extension with `pdrsob`).
pub fn pdrsob_path_for(pdrds_path: impl AsRef<Path>) -> std::path::PathBuf {
    pdrds_path.as_ref().with_extension("pdrsob")
}

/// Write `PDRSOB01` sidecar (`magic[8] + street_tag[u32] + count[u64] + f32[count]`) containing
/// exact 1-pass scalar Sobolev labels `dV_O* / d[ln(1 + s)]`.
pub fn write_pdrsob_file(
    out_path: impl AsRef<Path>,
    street_tag: u32,
    samples: &[DatasetSample],
) -> Result<(), String> {
    if let Some(parent) = out_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file = File::create(out_path.as_ref())
        .map_err(|e| format!("failed to create {}: {e}", out_path.as_ref().display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDRSOB_MAGIC)
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&street_tag.to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&(samples.len() as u64).to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    for s in samples {
        w.write_all(&s.d_oop_ev_dlog1p_spr.to_le_bytes())
            .map_err(|e| format!("write error: {e}"))?;
    }
    w.flush().map_err(|e| format!("flush error: {e}"))
}

/// Direct exact 49-Turn x 48-River Flop-End (`street_tag = 3`) solver using the threshold-free
/// pot-fraction + explicit-AllIn Sobolev tree. Because all 49 Turn cards are strategically
/// independent once Flop betting closes, solving each 4-card Turn -> 48-River subgame sequentially
/// uses < 10 MB RAM/thread (L3-cache resident) and produces exact continuation CFVs AND exact
/// 1-pass `dV_O*/d[ln(1+s)]` Sobolev labels with zero neural bootstrapping.
pub fn solve_exact_flop_end_sobolev(
    board: &Board,
    pot: u32,
    eff_stack: u32,
    can_donk: bool,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    iterations: u32,
) -> Result<DatasetSample, String> {
    if board.cards().len() != 3 {
        return Err(format!(
            "solve_exact_flop_end_sobolev expects 3-card Flop board, got {}",
            board.cards().len()
        ));
    }
    let oop_combos: Vec<ComboWeight> = oop_range
        .combos()
        .iter()
        .copied()
        .filter(|cw| !board.contains(cw.first) && !board.contains(cw.second) && cw.weight > 0.0)
        .collect();
    let ip_combos: Vec<ComboWeight> = ip_range
        .combos()
        .iter()
        .copied()
        .filter(|cw| !board.contains(cw.first) && !board.contains(cw.second) && cw.weight > 0.0)
        .collect();
    let oop_sum: f32 = oop_combos.iter().map(|c| c.weight).sum();
    let ip_sum: f32 = ip_combos.iter().map(|c| c.weight).sum();
    if oop_sum <= 1e-9 || ip_sum <= 1e-9 {
        return Err("degenerate empty range in exact flop-end sobolev sample".to_string());
    }

    let mut oop_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_norm_combos = Vec::with_capacity(oop_combos.len());
    let mut ip_norm_combos = Vec::with_capacity(ip_combos.len());
    for cw in &oop_combos {
        let w = cw.weight / oop_sum;
        oop_norm_combos.push(ComboWeight {
            first: cw.first,
            second: cw.second,
            weight: w,
        });
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            oop_range_1326[idx] = w;
        }
    }
    for cw in &ip_combos {
        let w = cw.weight / ip_sum;
        ip_norm_combos.push(ComboWeight {
            first: cw.first,
            second: cw.second,
            weight: w,
        });
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            ip_range_1326[idx] = w;
        }
    }

    let spr = eff_stack as f64 / pot.max(1) as f64;
    let p_scale = 10_000u32;
    let s_scale = ((p_scale as f64) * spr).round().clamp(100.0, 2_000_000.0) as u32;
    let mut abs = threshold_free_sobolev_abstraction();
    abs.turn = pokedr_core::StreetTemplate {
        first_bet_sizes: vec![
            pokedr_core::BetSizeSpec::PotFraction(0.50),
            pokedr_core::BetSizeSpec::PotFraction(1.50),
            pokedr_core::BetSizeSpec::AllIn,
        ],
        donk_bet_sizes: vec![pokedr_core::BetSizeSpec::PotFraction(0.50)],
    };
    abs.river = pokedr_core::StreetTemplate {
        first_bet_sizes: vec![
            pokedr_core::BetSizeSpec::PotFraction(0.75),
            pokedr_core::BetSizeSpec::AllIn,
        ],
        donk_bet_sizes: vec![pokedr_core::BetSizeSpec::PotFraction(0.75)],
    };
    abs.raise.raise_sizes = vec![pokedr_core::RaiseSizeSpec::AllIn];
    abs.raise.max_raises_per_street = 1;

    let tb = TreeBuilder::new(TreeTemplate {
        action_abstraction: abs,
        chance_expansion: ChanceExpansion::Isomorphic,
    })
    .map_err(|e| format!("TreeBuilder::new failed: {e:?}"))?;
    let cfr_cfg = RealCfrConfig {
        iterations,
        variant: RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 5.0,
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };

    let mut num_oop = vec![0.0f64; NUM_PRIVATE_COMBOS];
    let mut den_oop = vec![0.0f64; NUM_PRIVATE_COMBOS];
    let mut num_ip = vec![0.0f64; NUM_PRIVATE_COMBOS];
    let mut den_ip = vec![0.0f64; NUM_PRIVATE_COMBOS];
    let mut sob_num = 0.0f64;
    let mut sob_den = 0.0f64;

    let mut oop_t_combos = Vec::with_capacity(oop_norm_combos.len());
    let mut ip_t_combos = Vec::with_capacity(ip_norm_combos.len());
    for tc in board.remaining_deck() {
        let turn_board = board.push(tc)?;
        oop_t_combos.clear();
        ip_t_combos.clear();
        let mut o_sum_t = 0.0f64;
        let mut i_sum_t = 0.0f64;
        let mut o_card_t = [0.0f64; 52];
        let mut i_card_t = [0.0f64; 52];
        for &cw in &oop_norm_combos {
            if cw.first == tc || cw.second == tc {
                continue;
            }
            oop_t_combos.push(cw);
            let w = cw.weight as f64;
            o_sum_t += w;
            o_card_t[cw.first.index()] += w;
            o_card_t[cw.second.index()] += w;
        }
        for &cw in &ip_norm_combos {
            if cw.first == tc || cw.second == tc {
                continue;
            }
            ip_t_combos.push(cw);
            let w = cw.weight as f64;
            i_sum_t += w;
            i_card_t[cw.first.index()] += w;
            i_card_t[cw.second.index()] += w;
        }
        if oop_t_combos.is_empty() || ip_t_combos.is_empty() || o_sum_t <= 1e-12 || i_sum_t <= 1e-12 {
            continue;
        }
        let oop_t_range = RangeSpec::new(oop_t_combos.clone())?;
        let ip_t_range = RangeSpec::new(ip_t_combos.clone())?;
        let root_state = pokedr_core::PublicState {
            street: Street::Turn,
            board: turn_board,
            pot: p_scale,
            oop_stack: s_scale,
            ip_stack: s_scale,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk,
            player: Player::Oop,
        };
        let tree = tb
            .build_from_state(root_state, oop_t_range.clone(), ip_t_range.clone(), DepthLimit::None)
            .map_err(|e| format!("exact flop-end turn tree build failed: {e:?}"))?;
        let mut solver = NodeLocalCfrSolver::new(tree, oop_t_range, ip_t_range)?;
        solver.run_with_progress(cfr_cfg, |_| {})?;
        let (oop_cfv_t, ip_cfv_t) = solver.root_cfv()?;
        let sob_t = solver.stack_scaling_sobolev_gradient()?;
        let o_reach_t: Vec<f32> = solver.oop_combos().iter().map(|c| c.weight).collect();
        let i_reach_t: Vec<f32> = solver.ip_combos().iter().map(|c| c.weight).collect();
        let z_t = solver.legal_joint_weight(&o_reach_t, &i_reach_t) as f64;
        if z_t > 1e-12 && sob_t.d_oop_ev_dlog1p_spr.is_finite() {
            sob_num += z_t * sob_t.d_oop_ev_dlog1p_spr;
            sob_den += z_t;
        }
        for (cw, &cfv) in solver.oop_combos().iter().zip(&oop_cfv_t) {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let same_ip = ip_range_1326[idx] as f64;
                let ip_mass_t =
                    (i_sum_t - i_card_t[cw.first.index()] - i_card_t[cw.second.index()] + same_ip)
                        .max(0.0);
                if ip_mass_t > 1e-12 {
                    num_oop[idx] += cfv as f64;
                    den_oop[idx] += (p_scale as f64) * ip_mass_t;
                }
            }
        }
        for (cw, &cfv) in solver.ip_combos().iter().zip(&ip_cfv_t) {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let same_oop = oop_range_1326[idx] as f64;
                let oop_mass_t =
                    (o_sum_t - o_card_t[cw.first.index()] - o_card_t[cw.second.index()] + same_oop)
                        .max(0.0);
                if oop_mass_t > 1e-12 {
                    num_ip[idx] += cfv as f64;
                    den_ip[idx] += (p_scale as f64) * oop_mass_t;
                }
            }
        }
    }

    let mut oop_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    for idx in 0..NUM_PRIVATE_COMBOS {
        if den_oop[idx] > 1e-9 {
            oop_cfv_1326[idx] = (num_oop[idx] / den_oop[idx]) as f32;
        }
        if den_ip[idx] > 1e-9 {
            ip_cfv_1326[idx] = (num_ip[idx] / den_ip[idx]) as f32;
        }
    }
    let mut board_cards = [255u8; 5];
    for (i, card) in board.cards().iter().enumerate() {
        board_cards[i] = card.index() as u8;
    }
    Ok(DatasetSample {
        board_len: 3,
        board_cards,
        can_donk,
        pot: p_scale as f32,
        eff_stack: s_scale as f32,
        oop_range: oop_range_1326,
        ip_range: ip_range_1326,
        oop_cfv: oop_cfv_1326,
        ip_cfv: ip_cfv_1326,
        d_oop_ev_dlog1p_spr: if sob_den > 1e-12 {
            (sob_num / sob_den) as f32
        } else {
            0.0
        },
    })
}

/// Generate `cfg.num_samples` exact CFV training samples in parallel across CPU threads
/// and write them to a flat `.pdrds` binary file ready for PyTorch `np.memmap` loading.
pub fn generate_cfv_dataset(
    cfg: &DatasetGenConfig,
    out_path: impl AsRef<Path>,
    log_interval: usize,
) -> Result<(usize, f64), String> {
    if cfg.before_chance
        && cfg.turn_leaf_evaluator.is_none()
        && !(cfg.street == Street::Flop && cfg.sobolev_tree)
    {
        return Err(format!(
            "generate_cfv_dataset: before_chance=true for {:?} requires a next-street leaf evaluator (or --sobolev-tree for exact 49-turn Flop-End)",
            cfg.street
        ));
    }
    let started = Instant::now();
    if let Some(parent) = out_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }

    let progress = AtomicUsize::new(0);
    let harvest_count = AtomicUsize::new(0);
    let results: Vec<(DatasetSample, Vec<DatasetSample>)> = (0..cfg.num_samples)
        .into_par_iter()
        .map(|idx| {
            let (sample, harvested) = solve_single_sample_with_harvest(cfg, idx)?;
            let done = progress.fetch_add(1, Ordering::Relaxed) + 1;
            let h_tot = harvest_count.fetch_add(harvested.len(), Ordering::Relaxed) + harvested.len();
            if log_interval > 0 && (done % log_interval == 0 || done == cfg.num_samples) {
                let elapsed = started.elapsed().as_secs_f64();
                if cfg.harvest_end_path.is_some() {
                    println!(
                        "dataset street={:?} samples={done}/{} harvested_end={h_tot} rate={:.2}/s elapsed_s={:.1}",
                        cfg.street,
                        cfg.num_samples,
                        done as f64 / elapsed.max(1e-3),
                        elapsed
                    );
                } else {
                    println!(
                        "dataset street={:?} samples={done}/{} rate={:.2}/s elapsed_s={:.1}",
                        cfg.street,
                        cfg.num_samples,
                        done as f64 / elapsed.max(1e-3),
                        elapsed
                    );
                }
                let _ = std::io::stdout().flush();
            }
            Ok::<_, String>((sample, harvested))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut samples = Vec::with_capacity(results.len());
    let mut harvested_all = Vec::with_capacity(harvest_count.load(Ordering::Relaxed));
    for (s, hs) in results {
        samples.push(s);
        harvested_all.extend(hs);
    }

    let street_tag: u32 = match (cfg.street, cfg.before_chance) {
        (Street::Flop, true) => 3,
        (Street::Flop, false) => 30,
        (Street::Turn, true) => 40,
        (Street::Turn, false) => 4,
        (Street::River, _) => 5,
    };
    write_pdrds_file(&out_path, street_tag, &samples)?;
    crate::tourney_dataset::write_primary_manifest(&out_path)?;
    if cfg.sobolev_tree && cfg.turn_leaf_evaluator.is_none() {
        let sob_path = pdrsob_path_for(&out_path);
        write_pdrsob_file(&sob_path, street_tag, &samples)?;
        crate::tourney_dataset::update_shard_manifest(&out_path, ".pdrsob", &sob_path)?;
    }
    if let Some(ref h_path) = cfg.harvest_end_path {
        let h_tag: u32 = match cfg.street {
            Street::Flop => 3,
            Street::Turn => 40,
            Street::River => 5,
        };
        write_pdrds_file(h_path, h_tag, &harvested_all)?;
        crate::tourney_dataset::write_primary_manifest(h_path)?;
        if cfg.sobolev_tree && cfg.turn_leaf_evaluator.is_none() {
            let h_sob = pdrsob_path_for(h_path);
            write_pdrsob_file(&h_sob, h_tag, &harvested_all)?;
            crate::tourney_dataset::update_shard_manifest(h_path, ".pdrsob", &h_sob)?;
        }
        println!(
            "harvested_end_done street_tag={h_tag} samples={} out={}",
            harvested_all.len(),
            h_path.display()
        );
    }
    Ok((samples.len(), started.elapsed().as_secs_f64()))
}

pub(crate) fn write_pdrds_file(
    out_path: impl AsRef<Path>,
    street_tag: u32,
    samples: &[DatasetSample],
) -> Result<(), String> {
    if let Some(parent) = out_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file = File::create(out_path.as_ref())
        .map_err(|e| format!("failed to create {}: {e}", out_path.as_ref().display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDRDS_MAGIC)
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&street_tag.to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&(samples.len() as u64).to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    let mut f32_buf = Vec::with_capacity(NUM_PRIVATE_COMBOS * 4);
    for s in samples {
        let header = [
            s.board_len,
            s.board_cards[0],
            s.board_cards[1],
            s.board_cards[2],
            s.board_cards[3],
            s.board_cards[4],
            if s.can_donk { 1u8 } else { 0u8 },
            0u8,
        ];
        w.write_all(&header)
            .map_err(|e| format!("write error: {e}"))?;
        w.write_all(&s.pot.to_le_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        w.write_all(&s.eff_stack.to_le_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        for slice in [&s.oop_range, &s.ip_range, &s.oop_cfv, &s.ip_cfv] {
            f32_buf.clear();
            for &v in slice {
                f32_buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&f32_buf)
                .map_err(|e| format!("write error: {e}"))?;
        }
    }
    w.flush().map_err(|e| format!("flush error: {e}"))
}

/// Configuration for Exact Full-Tree Flop-to-River Ground-Truth Distillation (`DepthLimit::None`,
/// 49x48 isomorphic runouts, ZERO neural bootstrap approximation).
#[derive(Debug, Clone)]
pub struct ExactFlopGenConfig {
    pub num_trees: usize,
    pub iterations: u32,
    pub seed: u64,
    pub max_combos: usize,
    pub min_chance_reach_frac: f32,
    pub selfplay_pbs: Option<Arc<Vec<PbsRecord>>>,
    pub selfplay_frac: f32,
    pub preflop_bp: Option<Arc<crate::preflop_solver::PreflopBlueprint>>,
    /// Use threshold-free, non-geometric fixed-pot-fraction + overbet + explicit-AllIn trees
    /// (with no stack thresholds) and emit `.pdrsob` sidecar Sobolev labels `dV_O*/d[ln(1+s)]`.
    pub sobolev_tree: bool,
    /// Optional Phase 3B Mode C Distilled Sizing-Prior / v3 Critic generating continuous Flop
    /// sizings and enabling Micro-Turn-Lead (`0.15P`) in Exact 49x48 anchors.
    pub sizing_prior: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
}

#[derive(Debug, Clone, Copy)]
pub struct ExactFlopGenStats {
    pub trees_solved: usize,
    pub root_samples: usize,
    pub end_samples: usize,
    pub elapsed_s: f64,
}

/// Build a 100% suit-symmetric class-stratified range (averaging within each 169 hand class so
/// `ChanceExpansion::Isomorphic` achieves maximal 3-4x collapse on full 49x48 Flop-to-River trees
/// while internal Flop->Turn chance nodes naturally develop exact suit-specific flush-draw ranges).
pub(crate) fn build_suit_symmetric_range(
    belief: &BeliefState,
    seat: Seat,
    board: &Board,
    max_combos: usize,
) -> Result<RangeSpec, String> {
    let full = belief.to_range_spec(seat, board, 0.005, None, None);
    let mut by_class: std::collections::BTreeMap<(pokedr_core::Rank, pokedr_core::Rank, bool), Vec<ComboWeight>> =
        std::collections::BTreeMap::new();
    for &cw in full.combos() {
        if board.contains(cw.first) || board.contains(cw.second) || cw.weight <= 0.0 {
            continue;
        }
        let key = (
            cw.first.rank.max(cw.second.rank),
            cw.first.rank.min(cw.second.rank),
            cw.first.suit == cw.second.suit,
        );
        by_class.entry(key).or_default().push(cw);
    }
    // Equalize weights across suit-isomorphic combos within each 169 class
    let mut classes: Vec<Vec<ComboWeight>> = Vec::with_capacity(by_class.len());
    for mut v in by_class.into_values() {
        let mean_w = v.iter().map(|c| c.weight).sum::<f32>() / (v.len() as f32).max(1.0);
        for cw in &mut v {
            cw.weight = mean_w;
        }
        classes.push(v);
    }
    let total_combos: usize = classes.iter().map(Vec::len).sum();
    if total_combos <= max_combos {
        let flat: Vec<ComboWeight> = classes.into_iter().flatten().collect();
        return RangeSpec::new(flat);
    }
    let stride = (total_combos as f64 / max_combos.max(16) as f64).max(1.0);
    let mut picked = Vec::with_capacity(max_combos + 16);
    let mut acc = 0.0f64;
    for cls in classes {
        if acc < 1.0 && picked.len() + cls.len() <= max_combos + 12 {
            picked.extend(cls);
            acc += stride;
        }
        acc -= 1.0;
        if acc < 0.0 {
            acc = 0.0;
        }
    }
    if picked.is_empty() {
        return Ok(full);
    }
    RangeSpec::new(picked)
}

fn pack_node_cfv_sample(
    board: &Board,
    pot: u32,
    eff_stack: u32,
    can_donk: bool,
    oop_commit: u32,
    ip_commit: u32,
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
    oop_reach: &[f32],
    ip_reach: &[f32],
    oop_cfv_raw: &[f32],
    ip_cfv_raw: &[f32],
    d_oop_ev_dlog1p_spr: f32,
) -> Option<DatasetSample> {
    let oop_sum: f32 = oop_reach.iter().sum();
    let ip_sum: f32 = ip_reach.iter().sum();
    if oop_sum <= 1e-9 || ip_sum <= 1e-9 || pot == 0 {
        return None;
    }
    let mut oop_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_card_sum = [0.0f32; 52];
    let mut ip_card_sum = [0.0f32; 52];

    for (i, cw) in oop_combos.iter().enumerate() {
        let r = oop_reach[i];
        if r > 0.0 {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let v = r / oop_sum;
                oop_range_1326[idx] = v;
                oop_card_sum[cw.first.index()] += v;
                oop_card_sum[cw.second.index()] += v;
            }
        }
    }
    for (j, cw) in ip_combos.iter().enumerate() {
        let r = ip_reach[j];
        if r > 0.0 {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let v = r / ip_sum;
                ip_range_1326[idx] = v;
                ip_card_sum[cw.first.index()] += v;
                ip_card_sum[cw.second.index()] += v;
            }
        }
    }

    let pot_f = pot as f32;
    let oop_c_f = oop_commit as f32;
    let ip_c_f = ip_commit as f32;
    for (i, cw) in oop_combos.iter().enumerate() {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_ip = (1.0 - ip_card_sum[cw.first.index()] - ip_card_sum[cw.second.index()]
                + ip_range_1326[idx])
                .max(0.0);
            let opp_mass = ip_sum * m_ip;
            if opp_mass > 1e-9 {
                oop_cfv_1326[idx] = (oop_cfv_raw[i] / opp_mass + oop_c_f) / pot_f;
            }
        }
    }
    for (j, cw) in ip_combos.iter().enumerate() {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_oop = (1.0 - oop_card_sum[cw.first.index()] - oop_card_sum[cw.second.index()]
                + oop_range_1326[idx])
                .max(0.0);
            let opp_mass = oop_sum * m_oop;
            if opp_mass > 1e-9 {
                ip_cfv_1326[idx] = (ip_cfv_raw[j] / opp_mass + ip_c_f) / pot_f;
            }
        }
    }

    let mut board_cards = [255u8; 5];
    for (i, card) in board.cards().iter().enumerate() {
        board_cards[i] = card.index() as u8;
    }
    Some(DatasetSample {
        board_len: board.cards().len() as u8,
        board_cards,
        can_donk,
        pot: pot_f,
        eff_stack: eff_stack as f32,
        oop_range: oop_range_1326,
        ip_range: ip_range_1326,
        oop_cfv: oop_cfv_1326,
        ip_cfv: ip_cfv_1326,
        d_oop_ev_dlog1p_spr,
    })
}

fn solve_single_exact_flop_tree(
    cfg: &ExactFlopGenConfig,
    tree_idx: usize,
) -> Result<(DatasetSample, Vec<DatasetSample>), String> {
    let mut rng = FastRng::new(
        cfg.seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(tree_idx as u64 + 1),
    );
    let use_sp = cfg
        .selfplay_pbs
        .as_ref()
        .filter(|bank| !bank.is_empty())
        .is_some_and(|_| rng.next_f32() < cfg.selfplay_frac.clamp(0.0, 1.0));

    let (board, pot, eff_stack, oop_range, ip_range, can_donk) = if use_sp {
        let bank = cfg.selfplay_pbs.as_ref().unwrap();
        let rec = &bank[(rng.next_u64() as usize) % bank.len()];
        let deck = Card::deck();
        let b_cards: Vec<Card> = rec.board_cards[..3]
            .iter()
            .map(|&idx| deck[idx as usize])
            .collect();
        let b = Board::new(b_cards)?;
        let mut belief = BeliefState::uniform();
        belief.sb_weights.copy_from_slice(&rec.ip_range);
        belief.bb_weights.copy_from_slice(&rec.oop_range);
        belief.remove_board_conflicts(&b);
        let oop = build_suit_symmetric_range(&belief, Seat::Bb, &b, cfg.max_combos)?;
        let ip = build_suit_symmetric_range(&belief, Seat::Sb, &b, cfg.max_combos)?;
        let pot_u = (rec.pot.round() as u32).max(200);
        let eff_u = (rec.eff_stack.round() as u32).max(200);
        (b, pot_u, eff_u, oop, ip, rec.can_donk)
    } else {
        // True quotient-space (Boards / S_4) canonical 1,755-flop stratified sampling:
        // zero suit-isomorphic duplicates across up to 1,755 trees, automatically giving
        // rare Monotone / Paired / Trips textures full representation without bias!
        let canon = crate::preflop_solver::canonical_1755_flops();
        // Bijective Feistel/coprime permutation of 0..1755 keyed by cfg.seed
        let stride = 733usize; // gcd(733, 1755) == 1
        let offset = (cfg.seed as usize) % canon.len();
        let f_idx = (offset + tree_idx.wrapping_mul(stride)) % canon.len();
        let b = canon[f_idx].0.clone();

        // Pot-EV-leveraged line mixture (3BP/4BP carry 3x-10x larger BB/100 leverage):
        // 35% SRP (SPR ~40-50), 35% 3BP (SPR ~10-15), 20% 4BP (SPR ~2-5), 10% Limp/Misc
        let u = rng.next_f32();
        let mut st = HunlState::new_slumbot_hand();
        let (line, lo_spr, hi_spr): (&[HunlAction], f32, f32) = if u < 0.35 {
            (&[HunlAction::BetTo(250), HunlAction::Call], 18.0, 55.0)
        } else if u < 0.70 {
            (
                &[HunlAction::BetTo(250), HunlAction::BetTo(1000), HunlAction::Call],
                5.0,
                18.0,
            )
        } else if u < 0.90 {
            (
                &[
                    HunlAction::BetTo(250),
                    HunlAction::BetTo(1000),
                    HunlAction::BetTo(2500),
                    HunlAction::Call,
                ],
                0.7,
                5.5,
            )
        } else {
            (&[HunlAction::Call, HunlAction::Check], 55.0, 100.0)
        };
        let spr = (lo_spr.ln() + rng.next_f32() * (hi_spr.ln() - lo_spr.ln())).exp();
        let pot_u = 1000u32;
        let eff_u = ((pot_u as f32 * spr).round() as u32).clamp(300, 100_000);

        let mut belief = BeliefState::uniform();
        let mut prefix = String::new();
        for &act in line {
            if let Some(ref bp) = cfg.preflop_bp {
                belief.update_preflop_action_with_blueprint_for_role(
                    &st,
                    &prefix,
                    act,
                    Some(bp.as_ref()),
                    false,
                );
            } else {
                belief.update_preflop_action(&st, act);
            }
            prefix.push_str(&act.to_slumbot_incr());
            let _ = st.apply_action(act);
        }
        // Class-consistent perturbation keeps 100% suit symmetry for ChanceExpansion::Isomorphic
        let all = all_1326_combos();
        for seat in [Seat::Bb, Seat::Sb] {
            let mut class_mult = [1.0f32; 169];
            let sharp = 0.5 + rng.next_f32() * 1.8;
            let drop_p = rng.next_f32() * 0.30;
            for m in &mut class_mult {
                *m = if rng.next_f32() < drop_p {
                    0.05 + 0.15 * rng.next_f32()
                } else {
                    rng.next_f32().max(1e-2).powf(sharp)
                };
            }
            let ws = belief.weights_mut(seat);
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if ws[idx] > 0.0 {
                    let cls = crate::preflop_solver::class169_from_cards(c1, c2);
                    ws[idx] *= class_mult[cls];
                }
            }
        }
        belief.remove_board_conflicts(&b);
        let oop = build_suit_symmetric_range(&belief, Seat::Bb, &b, cfg.max_combos)?;
        let ip = build_suit_symmetric_range(&belief, Seat::Sb, &b, cfg.max_combos)?;
        (b, pot_u, eff_u, oop, ip, st.can_donk)
    };

    let spr = eff_stack as f32 / pot.max(1) as f32;
    let (pot, eff_stack, mut abs) = if cfg.sobolev_tree {
        // Threshold-free, non-geometric fixed-pot-fraction + explicit-AllIn tree with `pot=10_000`
        // so every Flop->Turn chance node emits exact 1-pass `dV_O*/d[ln(1+s)]` Sobolev labels AND
        // richer Turn/River overbet+AllIn continuation values.
        let p_scale = 10_000u32;
        let s_scale = ((p_scale as f64) * (spr as f64)).round().clamp(300.0, 1_000_000.0) as u32;
        let mut a = threshold_free_sobolev_abstraction();
        a.flop = pokedr_core::StreetTemplate {
            first_bet_sizes: vec![
                pokedr_core::BetSizeSpec::PotFraction(0.33),
                pokedr_core::BetSizeSpec::PotFraction(0.85),
                pokedr_core::BetSizeSpec::AllIn,
            ],
            donk_bet_sizes: vec![pokedr_core::BetSizeSpec::PotFraction(0.33)],
        };
        a.turn = pokedr_core::StreetTemplate {
            first_bet_sizes: vec![
                pokedr_core::BetSizeSpec::PotFraction(0.50),
                pokedr_core::BetSizeSpec::PotFraction(1.50),
                pokedr_core::BetSizeSpec::AllIn,
            ],
            donk_bet_sizes: vec![pokedr_core::BetSizeSpec::PotFraction(0.50)],
        };
        a.river = pokedr_core::StreetTemplate {
            first_bet_sizes: vec![
                pokedr_core::BetSizeSpec::PotFraction(0.75),
                pokedr_core::BetSizeSpec::PotFraction(2.00),
                pokedr_core::BetSizeSpec::AllIn,
            ],
            donk_bet_sizes: vec![pokedr_core::BetSizeSpec::PotFraction(0.75)],
        };
        a.raise.raise_sizes = vec![
            pokedr_core::RaiseSizeSpec::PotFraction(1.00),
            pokedr_core::RaiseSizeSpec::AllIn,
        ];
        a.raise.max_raises_per_street = 1;
        (p_scale, s_scale, a)
    } else {
        let mut abs = postflop_abstraction_for_spot(Street::Flop, AgentMode::FastEval, spr);
        // Crisp 2-size Flop + 1-size geometric Turn/River full 49x48 tree: ~2.5x faster exact solving
        // while yielding 6-8 rich Flop->Turn chance nodes (x-x, small-c, big-c, donk-c, xr-c) per tree!
        let big_flop = if spr >= 12.0 { 1.00 } else if spr <= 2.5 { 0.75 } else { 0.85 };
        abs.flop = pokedr_core::StreetTemplate {
            first_bet_sizes: vec![
                pokedr_core::BetSizeSpec::PotFraction(0.33),
                pokedr_core::BetSizeSpec::PotFraction(big_flop),
            ],
            donk_bet_sizes: vec![pokedr_core::BetSizeSpec::PotFraction(0.33)],
        };
        let turn_frac = if spr >= 8.0 { 1.0 } else { 0.75 };
        abs.turn = pokedr_core::StreetTemplate {
            first_bet_sizes: vec![
                pokedr_core::BetSizeSpec::PotFraction(0.50),
                pokedr_core::BetSizeSpec::PotFraction(turn_frac),
            ],
            donk_bet_sizes: vec![pokedr_core::BetSizeSpec::PotFraction(0.50)],
        };
        abs.river = pokedr_core::StreetTemplate {
            first_bet_sizes: vec![pokedr_core::BetSizeSpec::PotFraction(0.75)],
            donk_bet_sizes: Vec::new(),
        };
        abs.raise.max_raises_per_street = 1;
        (pot, eff_stack, abs)
    };

    if cfg.sizing_prior.is_some()
        && !abs
            .turn
            .donk_bet_sizes
            .iter()
            .any(|b| matches!(*b, pokedr_core::BetSizeSpec::PotFraction(f) if f <= 0.25))
    {
        abs.turn
            .donk_bet_sizes
            .insert(0, pokedr_core::BetSizeSpec::PotFraction(0.15));
    }

    let root_state = pokedr_core::PublicState {
        street: Street::Flop,
        board: board.clone(),
        pot,
        oop_stack: eff_stack,
        ip_stack: eff_stack,
        oop_street_commit: 0,
        ip_street_commit: 0,
        last_raise_size: 0,
        raises_this_street: 0,
        checks_this_street: 0,
        can_donk,
        player: Player::Oop,
    };
    let max_raises_cap = abs.raise.max_raises_per_street.max(1);
    let mut tb = TreeBuilder::new(TreeTemplate {
        action_abstraction: abs,
        chance_expansion: ChanceExpansion::Isomorphic,
    })
    .map_err(|e| format!("exact flop TreeBuilder::new failed: {e:?}"))?;
    if let Some(ref sp) = cfg.sizing_prior {
        tb = apply_sizing_prior_symmetric_tree_builder(
            tb,
            Street::Flop,
            &root_state,
            &oop_range,
            &ip_range,
            sp.as_ref(),
            max_raises_cap,
        )?;
    }
    let tree = tb
        .build_from_state(root_state, oop_range.clone(), ip_range.clone(), DepthLimit::None)
        .map_err(|e| format!("exact flop build failed: {e:?}"))?;

    let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range)?;
    let cfr_cfg = RealCfrConfig {
        iterations: cfg.iterations,
        variant: RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 5.0,
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };
    solver.run_with_progress(cfr_cfg, |_| {})?;

    let (root_oop_cfv, root_ip_cfv) = solver.root_cfv()?;
    let allow_sobolev = cfg.sobolev_tree && cfg.sizing_prior.is_none();
    let root_sobolev = if allow_sobolev {
        solver.stack_scaling_sobolev_gradient()?.d_oop_ev_dlog1p_spr as f32
    } else {
        f32::NAN
    };
    let root_oop_reach: Vec<f32> = solver.oop_combos().iter().map(|c| c.weight).collect();
    let root_ip_reach: Vec<f32> = solver.ip_combos().iter().map(|c| c.weight).collect();
    let root_sample = pack_node_cfv_sample(
        &board,
        pot,
        eff_stack,
        can_donk,
        0,
        0,
        solver.oop_combos(),
        solver.ip_combos(),
        &root_oop_reach,
        &root_ip_reach,
        &root_oop_cfv,
        &root_ip_cfv,
        root_sobolev,
    )
    .ok_or_else(|| "degenerate exact flop root sample".to_string())?;

    let chance_nodes = solver.flop_chance_nodes_cfv(cfg.min_chance_reach_frac)?;
    let mut end_samples = Vec::with_capacity(chance_nodes.len());
    for cn in chance_nodes {
        let eff = cn.oop_stack.min(cn.ip_stack);
        let cn_sobolev = if allow_sobolev {
            cn.d_oop_ev_dlog1p_spr
        } else {
            f32::NAN
        };
        if let Some(s) = pack_node_cfv_sample(
            &cn.board,
            cn.pot,
            eff,
            cn.can_donk,
            cn.oop_total_commit,
            cn.ip_total_commit,
            solver.oop_combos(),
            solver.ip_combos(),
            &cn.oop_reach,
            &cn.ip_reach,
            &cn.oop_cfv,
            &cn.ip_cfv,
            cn_sobolev,
        ) {
            end_samples.push(s);
        }
    }

    Ok((root_sample, end_samples))
}

/// Generate Exact Full-Tree Flop-to-River Ground-Truth datasets (`DepthLimit::None`, ZERO neural
/// bootstrapping) in parallel across CPU threads. Each solved tree emits 1 Exact `Flop-Root`
/// (`tag=30`) sample AND all reached Exact `Flop-End` (`tag=3`) chance-node samples!
pub fn generate_exact_flop_ground_truth(
    cfg: &ExactFlopGenConfig,
    out_flop_root: impl AsRef<Path>,
    out_flop_end: impl AsRef<Path>,
    log_interval: usize,
) -> Result<ExactFlopGenStats, String> {
    let started = Instant::now();
    let progress = AtomicUsize::new(0);
    let end_count = AtomicUsize::new(0);

    let per_tree: Vec<(DatasetSample, Vec<DatasetSample>)> = (0..cfg.num_trees)
        .into_par_iter()
        .map(|idx| {
            let (root_s, end_s) = solve_single_exact_flop_tree(cfg, idx)?;
            let done = progress.fetch_add(1, Ordering::Relaxed) + 1;
            let ends = end_count.fetch_add(end_s.len(), Ordering::Relaxed) + end_s.len();
            if log_interval > 0 && (done % log_interval == 0 || done == cfg.num_trees) {
                let elapsed = started.elapsed().as_secs_f64();
                println!(
                    "exact-flop trees={done}/{} flop_end_samples={ends} tree_rate={:.2}/s end_rate={:.2}/s elapsed_s={:.1}",
                    cfg.num_trees,
                    done as f64 / elapsed.max(1e-3),
                    ends as f64 / elapsed.max(1e-3),
                    elapsed
                );
            }
            Ok::<_, String>((root_s, end_s))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut root_samples = Vec::with_capacity(per_tree.len());
    let mut end_samples = Vec::with_capacity(end_count.load(Ordering::Relaxed));
    for (r, es) in per_tree {
        root_samples.push(r);
        end_samples.extend(es);
    }

    write_pdrds_file(&out_flop_root, 30, &root_samples)?;
    crate::tourney_dataset::write_primary_manifest(&out_flop_root)?;
    write_pdrds_file(&out_flop_end, 3, &end_samples)?;
    crate::tourney_dataset::write_primary_manifest(&out_flop_end)?;
    if cfg.sobolev_tree {
        let root_sob = pdrsob_path_for(&out_flop_root);
        let end_sob = pdrsob_path_for(&out_flop_end);
        write_pdrsob_file(&root_sob, 30, &root_samples)?;
        crate::tourney_dataset::update_shard_manifest(&out_flop_root, ".pdrsob", &root_sob)?;
        write_pdrsob_file(&end_sob, 3, &end_samples)?;
        crate::tourney_dataset::update_shard_manifest(&out_flop_end, ".pdrsob", &end_sob)?;
    }
    Ok(ExactFlopGenStats {
        trees_solved: cfg.num_trees,
        root_samples: root_samples.len(),
        end_samples: end_samples.len(),
        elapsed_s: started.elapsed().as_secs_f64(),
    })
}

/// Convenience helper for loading a `.pdrvn` as a `LeafValueEvaluator`.
pub fn load_leaf_evaluator(path: impl AsRef<Path>) -> Result<Arc<dyn LeafValueEvaluator>, String> {
    let eval = ValueNetLeafEvaluator::load_file(path)?;
    Ok(Arc::new(eval))
}

/// Load a `.pdrvn` returning `(evaluator, street_tag)` so CLI/agent can auto-select
/// `BeforeChance(Flop)` for 3-card Flop models (`street_tag == 3`) vs `AfterChance(Turn)` (`street_tag == 4`).
pub fn load_leaf_evaluator_with_tag(
    path: impl AsRef<Path>,
) -> Result<(Arc<dyn LeafValueEvaluator>, u32), String> {
    let eval = ValueNetLeafEvaluator::load_file(path)?;
    let tag = eval.street_tag();
    Ok((Arc::new(eval), tag))
}

#[allow(dead_code)]
fn verify_combo_alignment(_combos: &[ComboWeight]) -> bool {
    let all = all_1326_combos();
    all.len() == NUM_PRIVATE_COMBOS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_exact_river_cfv_sample_that_is_zero_sum() {
        let cfg = DatasetGenConfig {
            street: Street::River,
            before_chance: false,
            num_samples: 1,
            iterations: 96,
            seed: 123,
            max_range_combos: Some(120),
            turn_leaf_evaluator: None,
            turn_leaf_before_chance: false,
            selfplay_pbs: None,
            selfplay_frac: 0.0,
            sobolev_tree: false,
            sizing_prior: None,
            harvest_end_path: None,
            min_harvest_reach_frac: 0.03,
        };
        let sample = solve_single_sample(&cfg, 0).unwrap();
        assert_eq!(sample.board_len, 5);
        let oop_sum: f32 = sample.oop_range.iter().sum();
        let ip_sum: f32 = sample.ip_range.iter().sum();
        assert!((oop_sum - 1.0).abs() < 1e-4);
        assert!((ip_sum - 1.0).abs() < 1e-4);

        // Compute non-colliding pair mass M and verify E[oop_cfv] + E[ip_cfv] == M
        let all = all_1326_combos();
        let mut oop_card_sum = [0.0f32; 52];
        let mut ip_card_sum = [0.0f32; 52];
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let wo = sample.oop_range[idx];
            if wo > 0.0 {
                oop_card_sum[c1.index()] += wo;
                oop_card_sum[c2.index()] += wo;
            }
            let wi = sample.ip_range[idx];
            if wi > 0.0 {
                ip_card_sum[c1.index()] += wi;
                ip_card_sum[c2.index()] += wi;
            }
        }
        let mut pair_mass = 0.0f32;
        let mut ev_oop = 0.0f32;
        let mut ev_ip = 0.0f32;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let rw = sample.oop_range[idx];
            if rw > 0.0 {
                let m_ip = (1.0 - ip_card_sum[c1.index()] - ip_card_sum[c2.index()]
                    + sample.ip_range[idx])
                    .max(0.0);
                pair_mass += rw * m_ip;
                ev_oop += rw * m_ip * sample.oop_cfv[idx];
            }
            let iw = sample.ip_range[idx];
            if iw > 0.0 {
                let m_oop = (1.0 - oop_card_sum[c1.index()] - oop_card_sum[c2.index()]
                    + sample.oop_range[idx])
                    .max(0.0);
                ev_ip += iw * m_oop * sample.ip_cfv[idx];
            }
        }
        assert!(
            (ev_oop + ev_ip - pair_mass).abs() < 0.02,
            "normalized river sample must be constant-sum: ev_oop={ev_oop} ev_ip={ev_ip} mass={pair_mass}"
        );
    }

    #[test]
    fn generates_49_turn_flop_end_cfv_sample_that_is_strictly_zero_sum() {
        use crate::value_net::TwoRoundDeepSetValueNetModel;
        let turn_eval = Arc::new(ValueNetLeafEvaluator::new_v3(
            TwoRoundDeepSetValueNetModel::neutral_test_model(4),
        ));
        let cfg = DatasetGenConfig {
            street: Street::Flop,
            before_chance: true,
            num_samples: 1,
            iterations: 1,
            seed: 456,
            max_range_combos: Some(120),
            turn_leaf_evaluator: Some(turn_eval),
            turn_leaf_before_chance: false,
            selfplay_pbs: None,
            selfplay_frac: 0.0,
            sobolev_tree: false,
            sizing_prior: None,
            harvest_end_path: None,
            min_harvest_reach_frac: 0.03,
        };
        let sample = solve_single_sample(&cfg, 0).unwrap();
        assert_eq!(sample.board_len, 3);
        let all = all_1326_combos();
        let mut oop_c = [0.0f32; 52];
        let mut ip_c = [0.0f32; 52];
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if sample.oop_range[idx] > 0.0 {
                oop_c[c1.index()] += sample.oop_range[idx];
                oop_c[c2.index()] += sample.oop_range[idx];
            }
            if sample.ip_range[idx] > 0.0 {
                ip_c[c1.index()] += sample.ip_range[idx];
                ip_c[c2.index()] += sample.ip_range[idx];
            }
        }
        let mut mass = 0.0f32;
        let mut ev_o = 0.0f32;
        let mut ev_i = 0.0f32;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let rw = sample.oop_range[idx];
            if rw > 0.0 {
                let m_ip = (1.0 - ip_c[c1.index()] - ip_c[c2.index()] + sample.ip_range[idx]).max(0.0);
                mass += rw * m_ip;
                ev_o += rw * m_ip * sample.oop_cfv[idx];
            }
            let iw = sample.ip_range[idx];
            if iw > 0.0 {
                let m_oop = (1.0 - oop_c[c1.index()] - oop_c[c2.index()] + sample.oop_range[idx]).max(0.0);
                ev_i += iw * m_oop * sample.ip_cfv[idx];
            }
        }
        assert!(
            (ev_o + ev_i - mass).abs() < 1e-3,
            "flop-end 49-turn expectation must be strictly zero-sum: ev_o={ev_o} ev_i={ev_i} mass={mass}"
        );
    }

    #[test]
    fn generates_48_river_turn_end_cfv_sample_that_is_strictly_zero_sum() {
        use crate::value_net::EquitySetValueNetModel;
        let river_eval = Arc::new(ValueNetLeafEvaluator::new_v2(
            EquitySetValueNetModel::neutral_test_model(5),
        ));
        let cfg = DatasetGenConfig {
            street: Street::Turn,
            before_chance: true,
            num_samples: 1,
            iterations: 1,
            seed: 789,
            max_range_combos: Some(120),
            turn_leaf_evaluator: Some(river_eval),
            turn_leaf_before_chance: false,
            selfplay_pbs: None,
            selfplay_frac: 0.0,
            sobolev_tree: false,
            sizing_prior: None,
            harvest_end_path: None,
            min_harvest_reach_frac: 0.03,
        };
        let sample = solve_single_sample(&cfg, 0).unwrap();
        assert_eq!(sample.board_len, 4);
        let all = all_1326_combos();
        let mut oop_c = [0.0f32; 52];
        let mut ip_c = [0.0f32; 52];
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if sample.oop_range[idx] > 0.0 {
                oop_c[c1.index()] += sample.oop_range[idx];
                oop_c[c2.index()] += sample.oop_range[idx];
            }
            if sample.ip_range[idx] > 0.0 {
                ip_c[c1.index()] += sample.ip_range[idx];
                ip_c[c2.index()] += sample.ip_range[idx];
            }
        }
        let mut mass = 0.0f32;
        let mut ev_o = 0.0f32;
        let mut ev_i = 0.0f32;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let rw = sample.oop_range[idx];
            if rw > 0.0 {
                let m_ip = (1.0 - ip_c[c1.index()] - ip_c[c2.index()] + sample.ip_range[idx]).max(0.0);
                mass += rw * m_ip;
                ev_o += rw * m_ip * sample.oop_cfv[idx];
            }
            let iw = sample.ip_range[idx];
            if iw > 0.0 {
                let m_oop = (1.0 - oop_c[c1.index()] - oop_c[c2.index()] + sample.oop_range[idx]).max(0.0);
                ev_i += iw * m_oop * sample.ip_cfv[idx];
            }
        }
        assert!(
            (ev_o + ev_i - mass).abs() < 1e-3,
            "turn-end 48-river expectation must be strictly zero-sum: ev_o={ev_o} ev_i={ev_i} mass={mass}"
        );
    }

    #[test]
    fn exact_flop_ground_truth_root_and_chance_nodes_are_strictly_zero_sum() {
        let cfg = ExactFlopGenConfig {
            num_trees: 1,
            iterations: 32,
            seed: 2026999,
            max_combos: 36,
            min_chance_reach_frac: 0.02,
            selfplay_pbs: None,
            selfplay_frac: 0.0,
            preflop_bp: None,
            sobolev_tree: true,
            sizing_prior: None,
        };
        let (root_s, end_s) = solve_single_exact_flop_tree(&cfg, 0).unwrap();
        assert!(root_s.d_oop_ev_dlog1p_spr.is_finite());
        assert!(end_s.iter().all(|s| s.d_oop_ev_dlog1p_spr.is_finite()));
        assert_eq!(root_s.board_len, 3);
        assert!(
            !end_s.is_empty(),
            "exact flop tree must yield at least 1 reached Flop->Turn chance node"
        );
        let all = all_1326_combos();
        for (label, sample) in std::iter::once(("root", &root_s))
            .chain(end_s.iter().enumerate().map(|(i, s)| (if i == 0 { "end0" } else { "endN" }, s)))
        {
            let mut oop_c = [0.0f32; 52];
            let mut ip_c = [0.0f32; 52];
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if sample.oop_range[idx] > 0.0 {
                    oop_c[c1.index()] += sample.oop_range[idx];
                    oop_c[c2.index()] += sample.oop_range[idx];
                }
                if sample.ip_range[idx] > 0.0 {
                    ip_c[c1.index()] += sample.ip_range[idx];
                    ip_c[c2.index()] += sample.ip_range[idx];
                }
            }
            let mut mass = 0.0f32;
            let mut ev_o = 0.0f32;
            let mut ev_i = 0.0f32;
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                let rw = sample.oop_range[idx];
                if rw > 0.0 {
                    let m_ip = (1.0 - ip_c[c1.index()] - ip_c[c2.index()] + sample.ip_range[idx]).max(0.0);
                    mass += rw * m_ip;
                    ev_o += rw * m_ip * sample.oop_cfv[idx];
                }
                let iw = sample.ip_range[idx];
                if iw > 0.0 {
                    let m_oop = (1.0 - oop_c[c1.index()] - oop_c[c2.index()] + sample.oop_range[idx]).max(0.0);
                    ev_i += iw * m_oop * sample.ip_cfv[idx];
                }
            }
            assert!(
                (ev_o + ev_i - mass).abs() < 0.025,
                "exact flop {label} sample must be constant-sum: ev_o={ev_o} ev_i={ev_i} mass={mass}"
            );
        }
    }

    #[test]
    fn exact_49_turn_flop_end_sobolev_matches_fd() {
        use std::str::FromStr;
        let board = Board::from_str("Kd8c3s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,AKs,A5s,KQs,QJs,98s,76s")
            .unwrap()
            .without_board_conflicts(&board);
        let ip = RangeSpec::from_str("KK:0.5,QQ,JJ,TT,99,AQ,AJ,KJs,QTs,JTs,87s")
            .unwrap()
            .without_board_conflicts(&board);

        let pot = 10_000u32;
        let spr = 2.2f64;
        let eff = (pot as f64 * spr).round() as u32;
        let s0 = solve_exact_flop_end_sobolev(&board, pot, eff, true, &oop, &ip, 256).unwrap();

        let eval_ev_o = |sample: &DatasetSample| -> (f64, f64, f64) {
            let all = all_1326_combos();
            let mut oop_c = [0.0f64; 52];
            let mut ip_c = [0.0f64; 52];
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if sample.oop_range[idx] > 0.0 {
                    oop_c[c1.index()] += sample.oop_range[idx] as f64;
                    oop_c[c2.index()] += sample.oop_range[idx] as f64;
                }
                if sample.ip_range[idx] > 0.0 {
                    ip_c[c1.index()] += sample.ip_range[idx] as f64;
                    ip_c[c2.index()] += sample.ip_range[idx] as f64;
                }
            }
            let mut mass = 0.0f64;
            let mut ev_o = 0.0f64;
            let mut ev_i = 0.0f64;
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                let rw = sample.oop_range[idx] as f64;
                if rw > 0.0 {
                    let m_ip = (1.0 - ip_c[c1.index()] - ip_c[c2.index()] + sample.ip_range[idx] as f64).max(0.0);
                    mass += rw * m_ip;
                    ev_o += rw * m_ip * sample.oop_cfv[idx] as f64;
                }
                let iw = sample.ip_range[idx] as f64;
                if iw > 0.0 {
                    let m_oop = (1.0 - oop_c[c1.index()] - oop_c[c2.index()] + sample.oop_range[idx] as f64).max(0.0);
                    ev_i += iw * m_oop * sample.ip_cfv[idx] as f64;
                }
            }
            (ev_o / mass, ev_i / mass, mass)
        };

        let (vo0, vi0, _) = eval_ev_o(&s0);
        assert!((vo0 + vi0 - 1.0).abs() < 2e-3, "zero-sum failed: {vo0} + {vi0}");

        let dw = 0.025f64;
        let sp = ((1.0 + spr).ln() + dw).exp() - 1.0;
        let sm = ((1.0 + spr).ln() - dw).exp() - 1.0;
        let sp_u = (pot as f64 * sp).round() as u32;
        let sm_u = (pot as f64 * sm).round() as u32;
        let s_hi = solve_exact_flop_end_sobolev(&board, pot, sp_u, true, &oop, &ip, 256).unwrap();
        let s_lo = solve_exact_flop_end_sobolev(&board, pot, sm_u, true, &oop, &ip, 256).unwrap();
        let (v_hi, _, _) = eval_ev_o(&s_hi);
        let (v_lo, _, _) = eval_ev_o(&s_lo);
        let fd = (v_hi - v_lo) / ((1.0 + sp_u as f64 / pot as f64).ln() - (1.0 + sm_u as f64 / pot as f64).ln());
        let anal = s0.d_oop_ev_dlog1p_spr as f64;
        let err = (fd - anal).abs();
        println!("49-Turn Flop-End Sobolev check: V_O={vo0:.5} FD={fd:+.6} 1-Pass={anal:+.6} |err|={err:.6}");
        assert!(
            err < 5e-3,
            "49-Turn Flop-End Sobolev mismatch: fd={fd} anal={anal} err={err}"
        );
    }

    #[test]
    fn harvested_turn_end_chance_nodes_are_zero_sum_and_match_standalone_48river() {
        let cfg = DatasetGenConfig {
            street: Street::Turn,
            before_chance: false,
            num_samples: 1,
            iterations: 96,
            seed: 20261229,
            max_range_combos: Some(40),
            turn_leaf_evaluator: None,
            turn_leaf_before_chance: false,
            selfplay_pbs: None,
            selfplay_frac: 0.0,
            sobolev_tree: true,
            sizing_prior: None,
            harvest_end_path: Some(std::path::PathBuf::from("/tmp/unused_harvest_test.pdrds")),
            min_harvest_reach_frac: 0.03,
        };
        let (root_s, harvested) = solve_single_sample_with_harvest(&cfg, 0).unwrap();
        assert_eq!(root_s.board_len, 4);
        assert!(
            !harvested.is_empty(),
            "exact 48-river Turn-Root must harvest at least 1 Turn->River Turn-End chance node"
        );
        let all = all_1326_combos();
        for (hi, sample) in harvested.iter().enumerate() {
            assert_eq!(sample.board_len, 4);
            assert!(sample.d_oop_ev_dlog1p_spr.is_finite());
            let mut oop_c = [0.0f32; 52];
            let mut ip_c = [0.0f32; 52];
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if sample.oop_range[idx] > 0.0 {
                    oop_c[c1.index()] += sample.oop_range[idx];
                    oop_c[c2.index()] += sample.oop_range[idx];
                }
                if sample.ip_range[idx] > 0.0 {
                    ip_c[c1.index()] += sample.ip_range[idx];
                    ip_c[c2.index()] += sample.ip_range[idx];
                }
            }
            let mut mass = 0.0f32;
            let mut ev_o = 0.0f32;
            let mut ev_i = 0.0f32;
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                let rw = sample.oop_range[idx];
                if rw > 0.0 {
                    let m_ip = (1.0 - ip_c[c1.index()] - ip_c[c2.index()] + sample.ip_range[idx])
                        .max(0.0);
                    mass += rw * m_ip;
                    ev_o += rw * m_ip * sample.oop_cfv[idx];
                }
                let iw = sample.ip_range[idx];
                if iw > 0.0 {
                    let m_oop = (1.0 - oop_c[c1.index()] - oop_c[c2.index()] + sample.oop_range[idx])
                        .max(0.0);
                    ev_i += iw * m_oop * sample.ip_cfv[idx];
                }
            }
            assert!(
                (ev_o + ev_i - mass).abs() < 0.02,
                "harvested Turn-End[{hi}] must be zero-sum: ev_o={ev_o} ev_i={ev_i} mass={mass}"
            );
        }

        // Cross-check harvested[0] EV against a standalone exact 48-River solve of that child state!
        let h0 = &harvested[0];
        let deck = Card::deck();
        let b4 = Board::new(
            h0.board_cards[..4]
                .iter()
                .map(|&idx| deck[idx as usize])
                .collect(),
        )
        .unwrap();
        let oop_cws: Vec<ComboWeight> = all
            .iter()
            .enumerate()
            .filter_map(|(idx, &(c1, c2))| {
                (h0.oop_range[idx] > 1e-7).then_some(ComboWeight {
                    first: c1,
                    second: c2,
                    weight: h0.oop_range[idx],
                })
            })
            .collect();
        let ip_cws: Vec<ComboWeight> = all
            .iter()
            .enumerate()
            .filter_map(|(idx, &(c1, c2))| {
                (h0.ip_range[idx] > 1e-7).then_some(ComboWeight {
                    first: c1,
                    second: c2,
                    weight: h0.ip_range[idx],
                })
            })
            .collect();
        let abs = threshold_free_sobolev_abstraction();
        let tb = TreeBuilder::new(TreeTemplate {
            action_abstraction: abs,
            chance_expansion: ChanceExpansion::Isomorphic,
        })
        .unwrap();
        let mut num_ev = 0.0f64;
        let mut den_z = 0.0f64;
        for rc in b4.remaining_deck() {
            let b5 = b4.push(rc).unwrap();
            let oc: Vec<ComboWeight> = oop_cws
                .iter()
                .copied()
                .filter(|cw| cw.first != rc && cw.second != rc)
                .collect();
            let ic: Vec<ComboWeight> = ip_cws
                .iter()
                .copied()
                .filter(|cw| cw.first != rc && cw.second != rc)
                .collect();
            if oc.is_empty() || ic.is_empty() {
                continue;
            }
            let or = RangeSpec::new(oc).unwrap();
            let ir = RangeSpec::new(ic).unwrap();
            let st = pokedr_core::PublicState {
                street: Street::River,
                board: b5,
                pot: h0.pot.round() as u32,
                oop_stack: h0.eff_stack.round() as u32,
                ip_stack: h0.eff_stack.round() as u32,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: h0.can_donk,
                player: Player::Oop,
            };
            let tree = tb
                .build_from_state(st, or.clone(), ir.clone(), DepthLimit::None)
                .unwrap();
            let mut s = NodeLocalCfrSolver::new(tree, or, ir).unwrap();
            s.run_with_progress(
                RealCfrConfig {
                    iterations: 128,
                    variant: RealCfrVariant::DcfrPlus {
                        alpha: 1.5,
                        gamma: 2.0,
                    },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
            let (ocfv, _) = s.root_cfv().unwrap();
            let oreach: Vec<f32> = s.oop_combos().iter().map(|c| c.weight).collect();
            let ireach: Vec<f32> = s.ip_combos().iter().map(|c| c.weight).collect();
            let z = s.legal_joint_weight(&oreach, &ireach) as f64;
            let ev_chips: f64 = oreach
                .iter()
                .zip(&ocfv)
                .map(|(&r, &v)| (r as f64) * (v as f64))
                .sum();
            num_ev += ev_chips / (h0.pot as f64);
            den_z += z;
        }
        let standalone_oop_ev = num_ev / den_z.max(1e-12);
        let mut ip_c = [0.0f64; 52];
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let w = h0.ip_range[idx] as f64;
            if w > 0.0 {
                ip_c[c1.index()] += w;
                ip_c[c2.index()] += w;
            }
        }
        let mut h_num = 0.0f64;
        let mut h_den = 0.0f64;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let rw = h0.oop_range[idx] as f64;
            if rw > 0.0 {
                let m_ip = (1.0 - ip_c[c1.index()] - ip_c[c2.index()] + h0.ip_range[idx] as f64)
                    .max(0.0);
                h_num += rw * m_ip * (h0.oop_cfv[idx] as f64);
                h_den += rw * m_ip;
            }
        }
        let harvested_oop_ev = h_num / h_den.max(1e-12);
        assert!(
            (harvested_oop_ev - standalone_oop_ev).abs() < 0.015,
            "harvested Turn-End EV ({harvested_oop_ev:.5}) must match standalone exact 48-River ({standalone_oop_ev:.5})"
        );
    }

    #[test]
    #[ignore]
    fn bench_sobolev_tree_recipes() {
        use pokedr_core::{ActionAbstraction, BetSizeSpec, RaisePolicy, RaiseSizeSpec, StreetTemplate};
        use std::str::FromStr;
        let board = Board::from_str("Kd8c3s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AKs,AQs,A5s,KQs,KJs,QJs,JTs,98s,76s")
            .unwrap()
            .without_board_conflicts(&board);
        let ip = RangeSpec::from_str("KK:0.5,QQ,JJ,TT,99,88,AQ,AJ,ATs,KQs,KJs,QTs,JTs,T9s,87s")
            .unwrap()
            .without_board_conflicts(&board);
        let make_abs = |t_bets: Vec<BetSizeSpec>, r_bets: Vec<BetSizeSpec>, raises: Vec<RaiseSizeSpec>| {
            ActionAbstraction {
                min_bet: 100,
                flop: StreetTemplate { first_bet_sizes: vec![], donk_bet_sizes: vec![] },
                turn: StreetTemplate { first_bet_sizes: t_bets, donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)] },
                river: StreetTemplate { first_bet_sizes: r_bets, donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)] },
                raise: RaisePolicy {
                    raise_multiplier: 2.5,
                    raise_sizes: raises,
                    max_raises_per_street: 1,
                    shove_spr_threshold: 0.0,
                    shove_commit_fraction: 1.0,
                    add_all_in_threshold: 0.0,
                    force_all_in_threshold: 0.0,
                    merging_threshold: 0.0,
                },
            }
        };
        let recipes: Vec<(&str, u32, ActionAbstraction)> = vec![
            ("Ref_Heavy_256", 256, make_abs(
                vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::PotFraction(1.50), BetSizeSpec::AllIn],
                vec![BetSizeSpec::PotFraction(0.75), BetSizeSpec::PotFraction(2.00), BetSizeSpec::AllIn],
                vec![RaiseSizeSpec::PotFraction(1.00), RaiseSizeSpec::AllIn],
            )),
            ("A_T3_R2_AI_96", 96, make_abs(
                vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::PotFraction(1.50), BetSizeSpec::AllIn],
                vec![BetSizeSpec::PotFraction(0.75), BetSizeSpec::AllIn],
                vec![RaiseSizeSpec::AllIn],
            )),
            ("A2_T3_R3_AI_96", 96, make_abs(
                vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::PotFraction(1.50), BetSizeSpec::AllIn],
                vec![BetSizeSpec::PotFraction(0.75), BetSizeSpec::PotFraction(2.00), BetSizeSpec::AllIn],
                vec![RaiseSizeSpec::AllIn],
            )),
            ("B_T2_R2_R2_96", 96, make_abs(
                vec![BetSizeSpec::PotFraction(0.65), BetSizeSpec::AllIn],
                vec![BetSizeSpec::PotFraction(0.75), BetSizeSpec::AllIn],
                vec![RaiseSizeSpec::PotFraction(1.00), RaiseSizeSpec::AllIn],
            )),
            ("C_T2_R2_AI_96", 96, make_abs(
                vec![BetSizeSpec::PotFraction(0.65), BetSizeSpec::AllIn],
                vec![BetSizeSpec::PotFraction(0.75), BetSizeSpec::AllIn],
                vec![RaiseSizeSpec::AllIn],
            )),
        ];
        // Test 5 representative Turn cards across 5 SPRs
        let turns: Vec<Card> = ["2h", "Ah", "8d", "Qd", "5s"].iter().map(|s| Card::from_str(s).unwrap()).collect();
        let sprs = [0.6f64, 1.5, 3.5, 8.0, 15.0];
        let mut ref_v = Vec::new();
        let mut ref_d = Vec::new();
        for (name, iters, abs) in &recipes {
            let t0 = Instant::now();
            let tb = TreeBuilder::new(TreeTemplate {
                action_abstraction: abs.clone(),
                chance_expansion: ChanceExpansion::Isomorphic,
            }).unwrap();
            let cfr_cfg = RealCfrConfig {
                iterations: *iters,
                variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
                average_strategy: RealCfrAverageStrategy::ReachWeighted,
            };
            let mut vs = Vec::new();
            let mut ds = Vec::new();
            for &spr in &sprs {
                let p_scale = 10_000u32;
                let s_scale = (p_scale as f64 * spr).round() as u32;
                let mut v_sum = 0.0f64;
                let mut d_sum = 0.0f64;
                for &tc in &turns {
                    let tb_board = board.push(tc).unwrap();
                    let o_t = oop.without_board_conflicts(&tb_board);
                    let i_t = ip.without_board_conflicts(&tb_board);
                    let st = pokedr_core::PublicState {
                        street: Street::Turn, board: tb_board, pot: p_scale,
                        oop_stack: s_scale, ip_stack: s_scale,
                        oop_street_commit: 0, ip_street_commit: 0,
                        last_raise_size: 0, raises_this_street: 0, checks_this_street: 0,
                        can_donk: false, player: Player::Oop,
                    };
                    let tree = tb.build_from_state(st, o_t.clone(), i_t.clone(), DepthLimit::None).unwrap();
                    let mut solver = NodeLocalCfrSolver::new(tree, o_t, i_t).unwrap();
                    solver.run_with_progress(cfr_cfg, |_| {}).unwrap();
                    let sob = solver.stack_scaling_sobolev_gradient().unwrap();
                    let (vo, _) = solver.root_cfv().unwrap();
                    let or: Vec<f32> = solver.oop_combos().iter().map(|c| c.weight).collect();
                    let ir: Vec<f32> = solver.ip_combos().iter().map(|c| c.weight).collect();
                    let z = solver.legal_joint_weight(&or, &ir) as f64;
                    let ev = or.iter().zip(&vo).map(|(&r, &v)| r as f64 * v as f64).sum::<f64>() / (z * p_scale as f64);
                    v_sum += ev / turns.len() as f64;
                    d_sum += sob.d_oop_ev_dlog1p_spr / turns.len() as f64;
                }
                vs.push(v_sum);
                ds.push(d_sum);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ref_v.is_empty() {
                ref_v = vs.clone();
                ref_d = ds.clone();
            }
            let v_mae: f64 = vs.iter().zip(&ref_v).map(|(a, b)| (a - b).abs()).sum::<f64>() / vs.len() as f64;
            let d_mae: f64 = ds.iter().zip(&ref_d).map(|(a, b)| (a - b).abs()).sum::<f64>() / ds.len() as f64;
            println!("{name:<15} ms={ms:7.1}  V_MAE={v_mae:.5}  dV_MAE={d_mae:.5}  dV={ds:+.4?}");
        }
    }
}
