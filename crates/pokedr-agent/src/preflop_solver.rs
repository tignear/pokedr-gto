use crate::preflop::{HandClass169, PreflopDecision};
use crate::state::{HUNL_BIG_BLIND, HUNL_DEFAULT_STACK, HUNL_SMALL_BLIND, HunlAction, HunlState, Seat};
use pokedr_core::terminal_cfv::PreparedTerminalBoard;
use pokedr_core::{Board, Card, Rank, Suit};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

pub const NUM_CLASSES_169: usize = 169;
pub const PDRPF_MAGIC: &[u8; 8] = b"PDRPF001";

/// Map canonical `HandClass169` to a dense index `0..169`.
/// - Pocket pairs: `0..13` (22..AA)
/// - Suited: `13..91` (78 classes, high > low)
/// - Offsuit: `91..169` (78 classes, high > low)
pub fn class169_index(c: HandClass169) -> usize {
    let h = c.high as usize;
    let l = c.low as usize;
    if h == l {
        return h;
    }
    let pair_idx = h * (h - 1) / 2 + l; // 0..78
    if c.suited {
        13 + pair_idx
    } else {
        13 + 78 + pair_idx
    }
}

pub fn class169_from_cards(a: Card, b: Card) -> usize {
    class169_index(HandClass169::from_cards(a, b))
}

pub fn class169_from_index(idx: usize) -> HandClass169 {
    if idx < 13 {
        return HandClass169 {
            high: idx as u8,
            low: idx as u8,
            suited: false,
        };
    }
    let (suited, rem) = if idx < 91 {
        (true, idx - 13)
    } else {
        (false, idx - 91)
    };
    let mut h = 1usize;
    while h * (h - 1) / 2 + h <= rem {
        h += 1;
    }
    let l = rem - h * (h - 1) / 2;
    HandClass169 {
        high: h as u8,
        low: l as u8,
        suited,
    }
}

pub fn class169_label(idx: usize) -> String {
    let c = class169_from_index(idx);
    let ranks = Rank::all();
    let rh = format!(
        "{}",
        Card {
            rank: ranks[c.high as usize],
            suit: Suit::Spades
        }
    );
    let rl = format!(
        "{}",
        Card {
            rank: ranks[c.low as usize],
            suit: Suit::Clubs
        }
    );
    let hch = rh.chars().next().unwrap();
    let lch = rl.chars().next().unwrap();
    if c.is_pair() {
        format!("{hch}{lch}")
    } else if c.suited {
        format!("{hch}{lch}s")
    } else {
        format!("{hch}{lch}o")
    }
}

/// Exact 169x169 preflop matchup matrix:
/// - `equity[a * 169 + b]`: all-in showdown equity of class `a` vs class `b` in `[0, 1]`.
/// - `pair_weight[a * 169 + b]`: exact count of non-colliding concrete combo pairs `(c_a, c_b)`.
#[derive(Debug, Clone)]
pub struct PreflopEquityTable {
    pub equity: Vec<f32>,
    pub pair_weight: Vec<f32>,
    pub boards_sampled: usize,
}

#[derive(Debug, Clone, Copy)]
struct Rng64(u64);

impl Rng64 {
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

    fn sample_5_cards(&mut self) -> Board {
        let mut deck = Card::deck();
        for i in 0..5 {
            let j = i + (self.next_u64() as usize % (deck.len() - i));
            deck.swap(i, j);
        }
        Board::new(deck[..5].to_vec()).unwrap()
    }
}

/// Compute exact blocker-aware 169x169 preflop equity and pair-weight matrices in parallel
/// over `num_boards` random 5-card runouts using `PreparedTerminalBoard`.
pub fn compute_preflop_equity_table(num_boards: usize, seed: u64) -> PreflopEquityTable {
    // 1. Exact analytical non-colliding pair weights over all 1326 x 1326 combos.
    let deck = Card::deck();
    let mut combos = Vec::with_capacity(1326);
    let mut combo_class = Vec::with_capacity(1326);
    for i in 0..deck.len() {
        for j in i + 1..deck.len() {
            combos.push((deck[i], deck[j]));
            combo_class.push(class169_from_cards(deck[i], deck[j]));
        }
    }
    let mut pair_weight = vec![0.0f32; NUM_CLASSES_169 * NUM_CLASSES_169];
    for i in 0..combos.len() {
        let (a1, a2) = combos[i];
        let ca = combo_class[i];
        for j in 0..combos.len() {
            let (b1, b2) = combos[j];
            if a1 == b1 || a1 == b2 || a2 == b1 || a2 == b2 {
                continue;
            }
            pair_weight[ca * NUM_CLASSES_169 + combo_class[j]] += 1.0;
        }
    }

    // 2. Parallel Monte Carlo over random 5-card boards using sorted strength sweep + blocker check.
    let n = NUM_CLASSES_169 * NUM_CLASSES_169;
    let (wins, totals) = (0..num_boards)
        .into_par_iter()
        .fold(
            || (vec![0.0f64; n], vec![0.0f64; n]),
            |(mut w_acc, mut t_acc), b_idx| {
                let mut rng = Rng64::new(
                    seed.wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(b_idx as u64 + 1),
                );
                let board = rng.sample_5_cards();
                if let Ok(prep) = PreparedTerminalBoard::new(&board) {
                    let c_list = prep.combos();
                    let m = c_list.len();
                    let mut items: Vec<(u64, u8, u8, u8)> = Vec::with_capacity(m);
                    for (idx, pc) in c_list.iter().enumerate() {
                        items.push((
                            prep.strength(idx),
                            pc.first.index() as u8,
                            pc.second.index() as u8,
                            class169_from_cards(pc.first, pc.second) as u8,
                        ));
                    }
                    items.sort_unstable_by_key(|x| x.0);

                    // Count all non-blocked combos per class with lower / equal strength.
                    // Because card blockers only affect combos sharing a card, we track
                    // total_by_class[169] and card_class counts for exact O(m * 169) sweep?
                    // Even simpler and exact: O(m^2 / 2) with tight bitmask check (~0.5M ops/board, ~0.4ms).
                    for i in 0..m {
                        let (si, a1, a2, ca) = items[i];
                        let mask_i = (1u64 << a1) | (1u64 << a2);
                        let row_a = ca as usize * NUM_CLASSES_169;
                        for j in (i + 1)..m {
                            let (sj, b1, b2, cb) = items[j];
                            let mask_j = (1u64 << b1) | (1u64 << b2);
                            if (mask_i & mask_j) != 0 {
                                continue;
                            }
                            let idx_ab = row_a + cb as usize;
                            let idx_ba = cb as usize * NUM_CLASSES_169 + ca as usize;
                            t_acc[idx_ab] += 1.0;
                            t_acc[idx_ba] += 1.0;
                            if sj > si {
                                w_acc[idx_ba] += 1.0;
                            } else {
                                w_acc[idx_ab] += 0.5;
                                w_acc[idx_ba] += 0.5;
                            }
                        }
                    }
                }
                (w_acc, t_acc)
            },
        )
        .reduce(
            || (vec![0.0f64; n], vec![0.0f64; n]),
            |(mut w1, mut t1), (w2, t2)| {
                for i in 0..n {
                    w1[i] += w2[i];
                    t1[i] += t2[i];
                }
                (w1, t1)
            },
        );

    let mut equity = vec![0.5f32; n];
    for a in 0..NUM_CLASSES_169 {
        for b in 0..NUM_CLASSES_169 {
            let idx = a * NUM_CLASSES_169 + b;
            if totals[idx] > 0.0 {
                equity[idx] = (wins[idx] / totals[idx]) as f32;
            }
        }
    }
    // Enforce exact antisymmetry eq[a,b] + eq[b,a] == 1.0
    for a in 0..NUM_CLASSES_169 {
        equity[a * NUM_CLASSES_169 + a] = 0.5;
        for b in (a + 1)..NUM_CLASSES_169 {
            let ab = a * NUM_CLASSES_169 + b;
            let ba = b * NUM_CLASSES_169 + a;
            let avg = 0.5 * (equity[ab] + (1.0 - equity[ba]));
            equity[ab] = avg;
            equity[ba] = 1.0 - avg;
        }
    }

    PreflopEquityTable {
        equity,
        pair_weight,
        boards_sampled: num_boards,
    }
}

#[derive(Debug, Clone)]
enum PfNodeKind {
    Decision {
        actor: Seat,
        actions: Vec<HunlAction>,
        children: Vec<usize>,
    },
    Fold {
        winner: Seat,
        sb_commit: u32,
        bb_commit: u32,
    },
    Showdown {
        pot: u32,
        sb_commit: u32,
        bb_commit: u32,
        eff_stack: u32,
        is_all_in: bool,
    },
}

#[derive(Debug, Clone)]
struct PfNode {
    key: String,
    kind: PfNodeKind,
    regrets: Vec<f32>,
    strategy_sum: Vec<f32>,
}

/// Solved 200BB HUNL preflop equilibrium blueprint (exact DCFR+ over 169 hand classes).
#[derive(Debug, Clone)]
pub struct PreflopBlueprint {
    pub stack: u32,
    pub small_blind: u32,
    pub big_blind: u32,
    pub exploitability_bb100: f32,
    pub iterations: u32,
    /// Map from Slumbot preflop action history string (e.g. `""`, `"b250"`, `"b250b1000"`)
    /// to `(actions, action_major_probs[actions.len() * 169])`.
    pub nodes: HashMap<String, (Vec<HunlAction>, Vec<f32>)>,
}

/// Diagnostic frequency summary for a solved 200BB preflop blueprint.
#[derive(Debug, Clone)]
pub struct PreflopBlueprintSummary {
    pub sb_open_rate: f32,
    pub sb_limp_rate: f32,
    pub sb_fold_rate: f32,
    pub bb_vs_250_3bet_rate: f32,
    pub bb_vs_250_call_rate: f32,
    pub bb_vs_250_fold_rate: f32,
    pub sb_vs_3bet_4bet_rate: f32,
    pub sb_vs_3bet_call_rate: f32,
    pub sb_vs_3bet_fold_rate: f32,
}

/// Combo count per canonical 169 hand class (pairs=6, suited=4, offsuit=12).
pub fn class169_combo_count(idx: usize) -> f32 {
    if idx < 13 {
        6.0
    } else if idx < 91 {
        4.0
    } else {
        12.0
    }
}

impl PreflopBlueprint {
    /// Look up action probabilities for a specific hand class at the given preflop history string.
    /// Supports exact match and size-normalized nearest-node matching for off-tree opponent opens/raises.
    pub fn lookup(&self, preflop_action_str: &str, class_idx: usize) -> Option<Vec<(HunlAction, f32)>> {
        let (_, (actions, probs)) = self.find_node_with_key(preflop_action_str)?;
        let out = actions
            .iter()
            .enumerate()
            .map(|(a, &act)| (act, probs[a * NUM_CLASSES_169 + class_idx]))
            .collect();
        Some(out)
    }

    /// Look up and legally adapt action probabilities to the live `HunlState`
    /// (rescaling non-all-in raises when matching an off-tree opponent bet size, and clamping all actions).
    pub fn strategy_for_state(
        &self,
        state: &HunlState,
        preflop_action_str: &str,
        c1: Card,
        c2: Card,
    ) -> Option<PreflopDecision> {
        let class_idx = class169_from_cards(c1, c2);
        self.strategy_for_state_class(state, preflop_action_str, class_idx)
    }

    /// Same as `strategy_for_state` but indexed directly by `0..169` hand class (fast path for beliefs).
    pub fn strategy_for_state_class(
        &self,
        state: &HunlState,
        preflop_action_str: &str,
        class_idx: usize,
    ) -> Option<PreflopDecision> {
        let (matched_key, (actions, probs)) = self.find_node_with_key(preflop_action_str)?;
        let actor = state.to_act;
        let opp = actor.other();
        let opp_is_all_in = state.stack(opp) == 0 || state.stack(actor) <= state.to_call();

        // Guard against matching a non-all-in tree node when facing an actual all-in (or vice versa).
        let matched_has_raise = actions
            .iter()
            .any(|a| matches!(a, HunlAction::BetTo(_)));
        if opp_is_all_in && matched_has_raise {
            return None;
        }

        let max_to = state.max_street_commit(actor);
        let scale = if matched_key == preflop_action_str {
            1.0f32
        } else {
            let actual_last_bet = last_bet_amount(preflop_action_str);
            let matched_last_bet = last_bet_amount(matched_key);
            match (actual_last_bet, matched_last_bet) {
                (Some(a), Some(m)) if a > 0 && m > 0 => (a as f32 / m as f32).clamp(0.65, 1.55),
                _ => 1.0,
            }
        };

        let mut adapted = Vec::with_capacity(actions.len());
        for (a_idx, &act) in actions.iter().enumerate() {
            let p = probs[a_idx * NUM_CLASSES_169 + class_idx];
            if p <= 0.0 {
                continue;
            }
            let mapped = match act {
                HunlAction::BetTo(b) => {
                    if b >= self.stack {
                        HunlAction::BetTo(max_to)
                    } else if (scale - 1.0).abs() > 1e-3 {
                        HunlAction::BetTo(((b as f32 * scale).round() as u32).min(max_to))
                    } else {
                        HunlAction::BetTo(b)
                    }
                }
                other => other,
            };
            adapted.push((state.clamp_action(mapped), p));
        }
        if adapted.is_empty() {
            return None;
        }
        Some(PreflopDecision::normalize(adapted))
    }

    pub fn summary_stats(&self) -> PreflopBlueprintSummary {
        let agg = |key: &str| -> (f32, f32, f32) {
            let Some((actions, probs)) = self.nodes.get(key) else {
                return (0.0, 0.0, 0.0);
            };
            let mut raise_w = 0.0f32;
            let mut call_w = 0.0f32;
            let mut fold_w = 0.0f32;
            let mut total_w = 0.0f32;
            for c in 0..NUM_CLASSES_169 {
                let w = class169_combo_count(c);
                total_w += w;
                for (a_idx, &act) in actions.iter().enumerate() {
                    let p = probs[a_idx * NUM_CLASSES_169 + c];
                    match act {
                        HunlAction::BetTo(_) => raise_w += w * p,
                        HunlAction::Call | HunlAction::Check => call_w += w * p,
                        HunlAction::Fold => fold_w += w * p,
                    }
                }
            }
            (
                raise_w / total_w.max(1.0),
                call_w / total_w.max(1.0),
                fold_w / total_w.max(1.0),
            )
        };
        let (sb_open_rate, sb_limp_rate, sb_fold_rate) = agg("");
        let (bb_vs_250_3bet_rate, bb_vs_250_call_rate, bb_vs_250_fold_rate) = agg("b250");
        let (sb_vs_3bet_4bet_rate, sb_vs_3bet_call_rate, sb_vs_3bet_fold_rate) = agg("b250b1000");
        PreflopBlueprintSummary {
            sb_open_rate,
            sb_limp_rate,
            sb_fold_rate,
            bb_vs_250_3bet_rate,
            bb_vs_250_call_rate,
            bb_vs_250_fold_rate,
            sb_vs_3bet_4bet_rate,
            sb_vs_3bet_call_rate,
            sb_vs_3bet_fold_rate,
        }
    }

    fn find_node_with_key<'a>(&'a self, key: &str) -> Option<(&'a str, &'a (Vec<HunlAction>, Vec<f32>))> {
        if let Some((k, v)) = self.nodes.get_key_value(key) {
            return Some((k.as_str(), v));
        }
        // Nearest-size match for off-tree preflop bet sizes (e.g. Slumbot opening b200 or b225 or b300)
        let target_seq = parse_preflop_bet_sequence(key)?;
        let mut best: Option<(f64, &'a str, &'a (Vec<HunlAction>, Vec<f32>))> = None;
        for (k, val) in &self.nodes {
            let Some(cand_seq) = parse_preflop_bet_sequence(k) else {
                continue;
            };
            if cand_seq.len() != target_seq.len() {
                continue;
            }
            let mut same_kinds = true;
            let mut dist = 0.0f64;
            for (t, c) in target_seq.iter().zip(&cand_seq) {
                match (*t, *c) {
                    (HunlAction::BetTo(tb), HunlAction::BetTo(cb)) => {
                        let ratio = (tb.max(1) as f64 / cb.max(1) as f64).ln().abs();
                        dist += ratio;
                    }
                    (a, b) if a == b => {}
                    _ => {
                        same_kinds = false;
                        break;
                    }
                }
            }
            if !same_kinds {
                continue;
            }
            if best.is_none() || dist < best.unwrap().0 {
                best = Some((dist, k.as_str(), val));
            }
        }
        // Only match if total log-ratio distance is reasonable (< ~0.55)
        best.and_then(|(d, k, v)| (d < 0.55).then_some((k, v)))
    }

    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let file = File::create(path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(PDRPF_MAGIC).map_err(|e| format!("write error: {e}"))?;
        w.write_all(&self.stack.to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
        w.write_all(&self.small_blind.to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
        w.write_all(&self.big_blind.to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
        w.write_all(&self.exploitability_bb100.to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
        w.write_all(&self.iterations.to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
        w.write_all(&(self.nodes.len() as u32).to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
        let mut keys: Vec<&String> = self.nodes.keys().collect();
        keys.sort();
        for key in keys {
            let (actions, probs) = &self.nodes[key];
            let kb = key.as_bytes();
            w.write_all(&(kb.len() as u32).to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
            w.write_all(kb).map_err(|e| format!("write error: {e}"))?;
            w.write_all(&(actions.len() as u32).to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
            for act in actions {
                let (tag, amt): (u8, u32) = match *act {
                    HunlAction::Fold => (0, 0),
                    HunlAction::Check => (1, 0),
                    HunlAction::Call => (2, 0),
                    HunlAction::BetTo(v) => (3, v),
                };
                w.write_all(&[tag]).map_err(|e| format!("write error: {e}"))?;
                w.write_all(&amt.to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
            }
            for &p in probs {
                w.write_all(&p.to_le_bytes()).map_err(|e| format!("write error: {e}"))?;
            }
        }
        w.flush().map_err(|e| format!("flush error: {e}"))
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read error: {e}"))?;
        if &magic != PDRPF_MAGIC {
            return Err(format!("invalid .pdrpf magic: {magic:?}"));
        }
        let read_u32 = |r: &mut BufReader<File>| -> Result<u32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| format!("read error: {e}"))?;
            Ok(u32::from_le_bytes(b))
        };
        let read_f32 = |r: &mut BufReader<File>| -> Result<f32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| format!("read error: {e}"))?;
            Ok(f32::from_le_bytes(b))
        };
        let stack = read_u32(&mut r)?;
        let small_blind = read_u32(&mut r)?;
        let big_blind = read_u32(&mut r)?;
        let exploitability_bb100 = read_f32(&mut r)?;
        let iterations = read_u32(&mut r)?;
        let num_nodes = read_u32(&mut r)? as usize;
        let mut nodes = HashMap::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let klen = read_u32(&mut r)? as usize;
            let mut kb = vec![0u8; klen];
            r.read_exact(&mut kb).map_err(|e| format!("read error: {e}"))?;
            let key = String::from_utf8(kb).map_err(|e| format!("utf8 error: {e}"))?;
            let n_act = read_u32(&mut r)? as usize;
            let mut actions = Vec::with_capacity(n_act);
            for _ in 0..n_act {
                let mut tag = [0u8; 1];
                r.read_exact(&mut tag).map_err(|e| format!("read error: {e}"))?;
                let amt = read_u32(&mut r)?;
                let act = match tag[0] {
                    0 => HunlAction::Fold,
                    1 => HunlAction::Check,
                    2 => HunlAction::Call,
                    3 => HunlAction::BetTo(amt),
                    other => return Err(format!("invalid action tag {other}")),
                };
                actions.push(act);
            }
            let mut probs = vec![0.0f32; n_act * NUM_CLASSES_169];
            for p in &mut probs {
                *p = read_f32(&mut r)?;
            }
            nodes.insert(key, (actions, probs));
        }
        Ok(Self {
            stack,
            small_blind,
            big_blind,
            exploitability_bb100,
            iterations,
            nodes,
        })
    }
}

fn parse_preflop_bet_sequence(key: &str) -> Option<Vec<HunlAction>> {
    if key.contains('/') {
        return None;
    }
    crate::state::parse_slumbot_action_string(key)
        .ok()
        .and_then(|mut s| s.pop())
}

fn last_bet_amount(key: &str) -> Option<u32> {
    parse_preflop_bet_sequence(key)?
        .into_iter()
        .rev()
        .find_map(|a| match a {
            HunlAction::BetTo(v) => Some(v),
            _ => None,
        })
}

fn build_preflop_tree(nodes: &mut Vec<PfNode>, state: &HunlState, key: String) -> usize {
    let id = nodes.len();
    nodes.push(PfNode {
        key: key.clone(),
        kind: PfNodeKind::Fold {
            winner: Seat::Sb,
            sb_commit: 0,
            bb_commit: 0,
        },
        regrets: Vec::new(),
        strategy_sum: Vec::new(),
    });

    match state.outcome {
        crate::state::HandOutcome::Folded { winner } => {
            nodes[id].kind = PfNodeKind::Fold {
                winner,
                sb_commit: state.sb_total_commit,
                bb_commit: state.bb_total_commit,
            };
            return id;
        }
        crate::state::HandOutcome::Showdown => {
            nodes[id].kind = PfNodeKind::Showdown {
                pot: state.pot,
                sb_commit: state.sb_total_commit,
                bb_commit: state.bb_total_commit,
                eff_stack: state.sb_stack.min(state.bb_stack),
                is_all_in: state.is_all_in(),
            };
            return id;
        }
        crate::state::HandOutcome::Ongoing => {}
    }

    if state.street != crate::state::HandStreet::Preflop {
        nodes[id].kind = PfNodeKind::Showdown {
            pot: state.pot,
            sb_commit: state.sb_total_commit,
            bb_commit: state.bb_total_commit,
            eff_stack: state.sb_stack.min(state.bb_stack),
            is_all_in: state.is_all_in(),
        };
        return id;
    }

    let actor = state.to_act;
    let opp = actor.other();
    let opp_commit = state.street_commit(opp);
    let max_to = state.max_street_commit(actor);
    let min_raise = state.min_bet_or_raise_to();
    let to_call = state.to_call();

    let mut actions = Vec::new();
    if actor == Seat::Sb && state.actions_this_street == 0 {
        // SB First-in at 200BB: Fold, Limp, 2bb, 2.5bb, 3bb
        actions.push(HunlAction::Fold);
        actions.push(HunlAction::Call);
        for &sz in &[200u32, 250, 300] {
            if sz <= max_to {
                actions.push(HunlAction::BetTo(sz));
            }
        }
    } else if actor == Seat::Bb && to_call == 0 {
        // BB vs SB limp: Check, Iso 3.5bb, Iso 4.5bb
        actions.push(HunlAction::Check);
        for &iso_target in &[350u32, 450] {
            let iso = iso_target.max(min_raise).min(max_to);
            if iso > state.street_commit(actor) {
                push_unique(&mut actions, HunlAction::BetTo(iso));
            }
        }
    } else {
        actions.push(HunlAction::Fold);
        actions.push(HunlAction::Call);
        if state.stack(opp) > 0 && state.stack(actor) > to_call {
            match state.raises_this_street {
                // Facing SB open (or BB iso)
                1 => {
                    let mult = if actor == Seat::Bb { 4.0 } else { 3.2 };
                    let r = ((opp_commit as f32 * mult).round() as u32)
                        .max(min_raise)
                        .min(max_to);
                    push_unique(&mut actions, HunlAction::BetTo(r));
                }
                // Facing 3-bet
                2 => {
                    let r = ((opp_commit as f32 * 2.5).round() as u32)
                        .max(min_raise)
                        .min(max_to);
                    if r as f32 >= max_to as f32 * 0.45 {
                        push_unique(&mut actions, HunlAction::BetTo(max_to));
                    } else {
                        push_unique(&mut actions, HunlAction::BetTo(r));
                    }
                }
                // Facing 4-bet
                3 => {
                    let r = ((opp_commit as f32 * 2.3).round() as u32)
                        .max(min_raise)
                        .min(max_to);
                    if r < max_to && (r as f32) < max_to as f32 * 0.45 {
                        push_unique(&mut actions, HunlAction::BetTo(r));
                    }
                    push_unique(&mut actions, HunlAction::BetTo(max_to));
                }
                // Facing 5-bet
                4 => {
                    push_unique(&mut actions, HunlAction::BetTo(max_to));
                }
                _ => {}
            }
        }
    }

    let mut children = Vec::with_capacity(actions.len());
    for &act in &actions {
        let mut next = state.clone();
        next.apply_action(act).expect("preflop tree action must be legal");
        let mut next_key = key.clone();
        next_key.push_str(&act.to_slumbot_incr());
        let child = build_preflop_tree(nodes, &next, next_key);
        children.push(child);
    }

    let slots = actions.len() * NUM_CLASSES_169;
    nodes[id].kind = PfNodeKind::Decision {
        actor,
        actions,
        children,
    };
    nodes[id].regrets = vec![0.0; slots];
    nodes[id].strategy_sum = vec![0.0; slots];
    id
}

fn push_unique(v: &mut Vec<HunlAction>, a: HunlAction) {
    if !v.contains(&a) {
        v.push(a);
    }
}

/// Zero-sum playability realization bonus per hand class at deep SPR
/// (suitedness, connectedness, pocket pairs realize more equity postflop than offsuit trash).
fn class_playability_table() -> &'static [f32; NUM_CLASSES_169] {
    static TABLE: OnceLock<[f32; NUM_CLASSES_169]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut out = [0.0f32; NUM_CLASSES_169];
        for idx in 0..NUM_CLASSES_169 {
            let c = class169_from_index(idx);
            let mut bonus = 0.0f32;
            if c.is_pair() {
                bonus += 0.012;
            } else {
                let gap = c.high - c.low;
                if c.suited {
                    bonus += 0.020;
                } else {
                    bonus -= 0.012;
                    if c.high <= 8 && gap >= 2 {
                        // Disconnected low offsuit trash (72o, 83o, 93o, 62o...) realizes poorly deep
                        bonus -= 0.016;
                    }
                }
                if gap == 1 {
                    bonus += 0.012;
                } else if gap == 2 {
                    bonus += 0.006;
                } else if c.high == 12 && c.low <= 3 {
                    // Wheel aces (A5-A2)
                    bonus += 0.008;
                }
            }
            out[idx] = bonus;
        }
        out
    })
}

/// Effective postflop equity realization for SB (IP) vs BB (OOP) in a non-all-in pot,
/// preserving exact constant-sum zero-sum (`sb_eq + bb_eq == 1.0`).
#[inline]
fn realized_sb_equity(
    raw_sb_eq: f32,
    sb_class: usize,
    bb_class: usize,
    pot: u32,
    spr: f32,
    is_all_in: bool,
    play_table: &[f32; NUM_CLASSES_169],
) -> f32 {
    if is_all_in || spr <= 0.0 {
        return raw_sb_eq;
    }
    // In a limped pot (pot == 2bb), SB has a capped range while BB checks back for free,
    // so IP's realization edge is smaller (~3.0%) than in deep raised pots (~6.6%).
    let spr_factor = 1.0 - (-spr / 10.0).exp();
    let base_pos_edge = if pot <= 2 * HUNL_BIG_BLIND {
        0.030
    } else {
        0.066
    };
    let pos_edge = base_pos_edge * spr_factor;
    let play_diff = (play_table[sb_class] - play_table[bb_class]) * spr_factor;
    (raw_sb_eq + pos_edge + play_diff).clamp(0.02, 0.98)
}

fn current_strat(regrets: &[f32], n_act: usize) -> Vec<f32> {
    let mut strat = vec![0.0f32; regrets.len()];
    let uniform = 1.0 / n_act as f32;
    for c in 0..NUM_CLASSES_169 {
        let mut denom = 0.0f32;
        for a in 0..n_act {
            denom += regrets[a * NUM_CLASSES_169 + c].max(0.0);
        }
        if denom > 0.0 {
            let inv = 1.0 / denom;
            for a in 0..n_act {
                strat[a * NUM_CLASSES_169 + c] = regrets[a * NUM_CLASSES_169 + c].max(0.0) * inv;
            }
        } else {
            for a in 0..n_act {
                strat[a * NUM_CLASSES_169 + c] = uniform;
            }
        }
    }
    strat
}

fn average_strat(strat_sum: &[f32], n_act: usize) -> Vec<f32> {
    let mut strat = vec![0.0f32; strat_sum.len()];
    let uniform = 1.0 / n_act as f32;
    for c in 0..NUM_CLASSES_169 {
        let mut denom = 0.0f32;
        for a in 0..n_act {
            denom += strat_sum[a * NUM_CLASSES_169 + c].max(0.0);
        }
        if denom > 0.0 {
            let inv = 1.0 / denom;
            for a in 0..n_act {
                strat[a * NUM_CLASSES_169 + c] = strat_sum[a * NUM_CLASSES_169 + c].max(0.0) * inv;
            }
        } else {
            for a in 0..n_act {
                strat[a * NUM_CLASSES_169 + c] = uniform;
            }
        }
    }
    strat
}

fn eval_terminal_cfv(
    kind: &PfNodeKind,
    update_seat: Seat,
    opp_reach: &[f32; NUM_CLASSES_169],
    eq_table: &PreflopEquityTable,
    out: &mut [f32; NUM_CLASSES_169],
) {
    match *kind {
        PfNodeKind::Fold {
            winner,
            sb_commit,
            bb_commit,
        } => {
            let payoff = match (update_seat, winner) {
                (Seat::Sb, Seat::Sb) => bb_commit as f32,
                (Seat::Sb, Seat::Bb) => -(sb_commit as f32),
                (Seat::Bb, Seat::Bb) => sb_commit as f32,
                (Seat::Bb, Seat::Sb) => -(bb_commit as f32),
            };
            for own in 0..NUM_CLASSES_169 {
                let row = own * NUM_CLASSES_169;
                let mut w = 0.0f32;
                for opp in 0..NUM_CLASSES_169 {
                    let r = opp_reach[opp];
                    if r > 0.0 {
                        w += r * eq_table.pair_weight[row + opp];
                    }
                }
                out[own] = w * payoff;
            }
        }
        PfNodeKind::Showdown {
            pot,
            sb_commit,
            bb_commit,
            eff_stack,
            is_all_in,
        } => {
            let pot_f = pot as f32;
            let spr = eff_stack as f32 / pot_f.max(1.0);
            let play_table = class_playability_table();
            let own_commit = match update_seat {
                Seat::Sb => sb_commit as f32,
                Seat::Bb => bb_commit as f32,
            };
            for own in 0..NUM_CLASSES_169 {
                let row = own * NUM_CLASSES_169;
                let mut acc = 0.0f32;
                for opp in 0..NUM_CLASSES_169 {
                    let r = opp_reach[opp];
                    if r <= 0.0 {
                        continue;
                    }
                    let pw = eq_table.pair_weight[row + opp];
                    let own_eq = match update_seat {
                        Seat::Sb => realized_sb_equity(
                            eq_table.equity[row + opp],
                            own,
                            opp,
                            pot,
                            spr,
                            is_all_in,
                            play_table,
                        ),
                        Seat::Bb => {
                            let sb_eq = realized_sb_equity(
                                eq_table.equity[opp * NUM_CLASSES_169 + own],
                                opp,
                                own,
                                pot,
                                spr,
                                is_all_in,
                                play_table,
                            );
                            1.0 - sb_eq
                        }
                    };
                    acc += r * pw * (pot_f * own_eq - own_commit);
                }
                out[own] = acc;
            }
        }
        PfNodeKind::Decision { .. } => unreachable!(),
    }
}

fn traverse_cfr(
    nodes: &mut [PfNode],
    node_id: usize,
    update_seat: Seat,
    sb_reach: &[f32; NUM_CLASSES_169],
    bb_reach: &[f32; NUM_CLASSES_169],
    iter: u32,
    eq_table: &PreflopEquityTable,
) -> [f32; NUM_CLASSES_169] {
    let mut out = [0.0f32; NUM_CLASSES_169];
    match &nodes[node_id].kind {
        PfNodeKind::Fold { .. } | PfNodeKind::Showdown { .. } => {
            let opp_reach = match update_seat {
                Seat::Sb => bb_reach,
                Seat::Bb => sb_reach,
            };
            eval_terminal_cfv(&nodes[node_id].kind, update_seat, opp_reach, eq_table, &mut out);
            return out;
        }
        PfNodeKind::Decision { .. } => {}
    }

    let (actor, children) = match &nodes[node_id].kind {
        PfNodeKind::Decision { actor, children, .. } => (*actor, children.clone()),
        _ => unreachable!(),
    };
    let n_act = children.len();
    let strat = current_strat(&nodes[node_id].regrets, n_act);

    if actor != update_seat {
        for (a, &child) in children.iter().enumerate() {
            let mut next_sb = *sb_reach;
            let mut next_bb = *bb_reach;
            match actor {
                Seat::Sb => {
                    for c in 0..NUM_CLASSES_169 {
                        next_sb[c] *= strat[a * NUM_CLASSES_169 + c];
                    }
                }
                Seat::Bb => {
                    for c in 0..NUM_CLASSES_169 {
                        next_bb[c] *= strat[a * NUM_CLASSES_169 + c];
                    }
                }
            }
            let child_v = traverse_cfr(nodes, child, update_seat, &next_sb, &next_bb, iter, eq_table);
            for c in 0..NUM_CLASSES_169 {
                out[c] += child_v[c];
            }
        }
        return out;
    }

    let mut action_vals = vec![[0.0f32; NUM_CLASSES_169]; n_act];
    for (a, &child) in children.iter().enumerate() {
        let mut next_sb = *sb_reach;
        let mut next_bb = *bb_reach;
        match actor {
            Seat::Sb => {
                for c in 0..NUM_CLASSES_169 {
                    next_sb[c] *= strat[a * NUM_CLASSES_169 + c];
                }
            }
            Seat::Bb => {
                for c in 0..NUM_CLASSES_169 {
                    next_bb[c] *= strat[a * NUM_CLASSES_169 + c];
                }
            }
        }
        action_vals[a] = traverse_cfr(nodes, child, update_seat, &next_sb, &next_bb, iter, eq_table);
        for c in 0..NUM_CLASSES_169 {
            out[c] += strat[a * NUM_CLASSES_169 + c] * action_vals[a][c];
        }
    }

    // DCFR+ (alpha = 1.5, gamma = 2.0) update
    let t = iter as f32;
    let pos_disc = if iter <= 1 {
        1.0
    } else {
        let p = (t - 1.0).powf(1.5);
        p / (p + 1.0)
    };
    let strat_disc = if iter <= 1 {
        1.0
    } else {
        ((t - 1.0) / t).powf(2.0)
    };
    let own_reach = match actor {
        Seat::Sb => sb_reach,
        Seat::Bb => bb_reach,
    };
    let node = &mut nodes[node_id];
    for a in 0..n_act {
        let off = a * NUM_CLASSES_169;
        for c in 0..NUM_CLASSES_169 {
            let r_old = node.regrets[off + c].max(0.0) * pos_disc;
            node.regrets[off + c] = (r_old + action_vals[a][c] - out[c]).max(0.0);
            node.strategy_sum[off + c] =
                node.strategy_sum[off + c] * strat_disc + own_reach[c] * strat[off + c];
        }
    }
    out
}

fn eval_profile_or_br(
    nodes: &[PfNode],
    node_id: usize,
    value_seat: Seat,
    opp_reach: &[f32; NUM_CLASSES_169],
    best_response: bool,
    eq_table: &PreflopEquityTable,
) -> [f32; NUM_CLASSES_169] {
    let mut out = [0.0f32; NUM_CLASSES_169];
    match &nodes[node_id].kind {
        PfNodeKind::Fold { .. } | PfNodeKind::Showdown { .. } => {
            eval_terminal_cfv(&nodes[node_id].kind, value_seat, opp_reach, eq_table, &mut out);
            return out;
        }
        PfNodeKind::Decision { actor, children, .. } => {
            let n_act = children.len();
            let strat = average_strat(&nodes[node_id].strategy_sum, n_act);
            if *actor == value_seat {
                if best_response {
                    out.fill(f32::NEG_INFINITY);
                    for &child in children {
                        let cv = eval_profile_or_br(
                            nodes,
                            child,
                            value_seat,
                            opp_reach,
                            true,
                            eq_table,
                        );
                        for c in 0..NUM_CLASSES_169 {
                            out[c] = out[c].max(cv[c]);
                        }
                    }
                } else {
                    for (a, &child) in children.iter().enumerate() {
                        let cv = eval_profile_or_br(
                            nodes,
                            child,
                            value_seat,
                            opp_reach,
                            false,
                            eq_table,
                        );
                        for c in 0..NUM_CLASSES_169 {
                            out[c] += strat[a * NUM_CLASSES_169 + c] * cv[c];
                        }
                    }
                }
            } else {
                for (a, &child) in children.iter().enumerate() {
                    let mut next_opp = *opp_reach;
                    for c in 0..NUM_CLASSES_169 {
                        next_opp[c] *= strat[a * NUM_CLASSES_169 + c];
                    }
                    let cv = eval_profile_or_br(
                        nodes,
                        child,
                        value_seat,
                        &next_opp,
                        best_response,
                        eq_table,
                    );
                    for c in 0..NUM_CLASSES_169 {
                        out[c] += cv[c];
                    }
                }
            }
        }
    }
    out
}

/// Solve a 200BB HUNL preflop equilibrium blueprint via exact DCFR+ over 169 classes.
pub fn solve_preflop_blueprint(
    iterations: u32,
    equity_boards: usize,
    seed: u64,
) -> PreflopBlueprint {
    let started = Instant::now();
    let eq_table = compute_preflop_equity_table(equity_boards, seed);
    let root_state = HunlState::new_hand(HUNL_SMALL_BLIND, HUNL_BIG_BLIND, HUNL_DEFAULT_STACK);
    let mut nodes = Vec::new();
    build_preflop_tree(&mut nodes, &root_state, String::new());

    let unit_reach = [1.0f32; NUM_CLASSES_169];
    for iter in 1..=iterations {
        let _ = traverse_cfr(&mut nodes, 0, Seat::Sb, &unit_reach, &unit_reach, iter, &eq_table);
        let _ = traverse_cfr(&mut nodes, 0, Seat::Bb, &unit_reach, &unit_reach, iter, &eq_table);
    }

    // Total non-colliding concrete pairs across all 1326 x 1326 deals = 1326 * 1225
    let total_pairs: f64 = eq_table.pair_weight.iter().map(|&x| x as f64).sum();
    let prof_sb = eval_profile_or_br(&nodes, 0, Seat::Sb, &unit_reach, false, &eq_table);
    let prof_bb = eval_profile_or_br(&nodes, 0, Seat::Bb, &unit_reach, false, &eq_table);
    let br_sb = eval_profile_or_br(&nodes, 0, Seat::Sb, &unit_reach, true, &eq_table);
    let br_bb = eval_profile_or_br(&nodes, 0, Seat::Bb, &unit_reach, true, &eq_table);

    let mean_chips = |v: &[f32; NUM_CLASSES_169]| -> f64 {
        v.iter().map(|&x| x as f64).sum::<f64>() / total_pairs
    };
    let sb_ev = mean_chips(&prof_sb);
    let bb_ev = mean_chips(&prof_bb);
    let sb_gain = (mean_chips(&br_sb) - sb_ev).max(0.0);
    let bb_gain = (mean_chips(&br_bb) - bb_ev).max(0.0);
    // Chips/hand to bb/100: (chips / 100) * 100 == chips
    let exploitability_bb100 = (0.5 * (sb_gain + bb_gain)) as f32;

    let mut map = HashMap::new();
    for node in &nodes {
        if let PfNodeKind::Decision { actions, .. } = &node.kind {
            let avg = average_strat(&node.strategy_sum, actions.len());
            map.insert(node.key.clone(), (actions.clone(), avg));
        }
    }

    let _elapsed = started.elapsed();
    PreflopBlueprint {
        stack: HUNL_DEFAULT_STACK,
        small_blind: HUNL_SMALL_BLIND,
        big_blind: HUNL_BIG_BLIND,
        exploitability_bb100,
        iterations,
        nodes: map,
    }
}

/// Process-wide cached default 200BB equilibrium preflop blueprint (~0.5s one-time solve).
pub fn default_preflop_blueprint() -> Arc<PreflopBlueprint> {
    static BP: OnceLock<Arc<PreflopBlueprint>> = OnceLock::new();
    BP.get_or_init(|| Arc::new(solve_preflop_blueprint(1000, 1500, 2026_1225)))
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class169_bijection_covers_all_169_classes() {
        let mut seen = vec![false; NUM_CLASSES_169];
        for i in 0..NUM_CLASSES_169 {
            let c = class169_from_index(i);
            let back = class169_index(c);
            assert_eq!(back, i);
            seen[back] = true;
        }
        assert!(seen.iter().all(|&x| x));
    }

    #[test]
    fn preflop_dcfr_converges_to_low_exploitability_at_200bb() {
        let bp = solve_preflop_blueprint(400, 300, 77);
        assert!(
            bp.exploitability_bb100 < 1.0,
            "200BB preflop DCFR+ exploitability too high: {} bb/100",
            bp.exploitability_bb100
        );
        // AA should never fold first-in
        let aa_idx = class169_index(HandClass169 {
            high: Rank::Ace.index() as u8,
            low: Rank::Ace.index() as u8,
            suited: false,
        });
        let root_aa = bp.lookup("", aa_idx).unwrap();
        let p_fold = root_aa
            .iter()
            .find(|(a, _)| *a == HunlAction::Fold)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(p_fold < 0.01, "AA folded in equilibrium preflop: {root_aa:?}");

        // Roundtrip serialization test
        let tmp = std::env::temp_dir().join("pokedr_preflop_test.pdrpf");
        bp.save_file(&tmp).unwrap();
        let loaded = PreflopBlueprint::load_file(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.nodes.len(), bp.nodes.len());
        assert!((loaded.exploitability_bb100 - bp.exploitability_bb100).abs() < 1e-4);
    }
}
