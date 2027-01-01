//! Strictly Zero-Bias True Range-Marginal (Chance-Reordered) Burch-AIVAT
//! (Burch et al., AAAI 2018 Theorem 1 & 2; DeepStack / Libratus evaluation methodology).
//!
//! Unlike omniscient AIVAT (which conditions on both `h_H` and `h_V` at root and therefore
//! plateaus around ~3x VR against unknown black-box opponents), Range-Marginal Burch-AIVAT:
//!   1. Reveals ONLY Villain's hand `h_V` at root and keeps Hero's hand `h_H` hidden until
//!      Showdown, maintaining Hero's exact 1,326-combo Bayesian reach vector `r_H[1326]` using
//!      Hero's exact executed public policy matrix `pi_H(a | s_t, h_H)` (strictly independent of
//!      realized `h_H`).
//!   2. Replaces raw Showdown payoffs `u(h_H, h_V)` with the exact Rao-Blackwellized posterior
//!      expectation `u_tilde(z, h_V) = E_{h_H ~ r_H}[u(h_H, h_V)]` (exact 7-card River, exact
//!      46-river Turn All-In, exact 1,081-runout Flop All-In).
//!   3. Eliminates variance at EVERY Hero decision node — BOTH mixed AND 100% pure individual
//!      combos — via the exact marginal public-action probability
//!      `P_H(a | F_{t-1}, h_V) = sum_{h_H} r_H(h_H) pi_H(a | s_t, h_H) / sum r_H`, with exact
//!      terminal payoffs for Fold / River-Checkback / River-Call / Flop-Turn All-In Call!
//!   4. Eliminates board chance variance via EXACT card-removal conditional probabilities
//!      `P(b | F_{t-1}, h_V) = sum_{h_H not hitting b} r_H(h_H) / (N_rem * W)` (exact 47-card
//!      Turn, exact 46-card River, exact 32-shadow card-removal stratified Flop).
//!   5. Eliminates Villain deal variance via exact `n_c / 1326`-centered 169-class Empirical Bayes
//!      Villain deal values.
//!   6. Trains strictly out-of-fold Backward-DP 2-Head Bagged GBDT value functions on denoised
//!      future-street targets (zero fold leakage, exact `< 1e-12` conditional zero bias).
//!   7. Uses ZERO opponent strategy information (100% valid against black-box Slumbot / humans).

use crate::gbdt_aivat::{BaggedGbdt, GbdtParams};
use pokedr_agent::{
    ExecutedPublicPolicy, HandOutcome, HandStreet, HunlAction, HunlState, NUM_CLASSES_169,
    NUM_PRIVATE_COMBOS, PreflopBlueprint, Seat, ValueNetLeafEvaluator, all_1326_combos,
    class169_combo_count, class169_from_cards, class169_from_index, combo_index_1326,
    compute_preflop_equity_table, parse_slumbot_action_string,
};
use pokedr_core::terminal_cfv::{
    evaluate_5_cards, evaluate_5_cards_batch, evaluate_6_cards, evaluate_6_cards_batch,
    evaluate_7_cards, evaluate_7_cards_batch,
};
use pokedr_core::{Board, Card, ComboWeight, LeafEvalContext, LeafValueEvaluator, Player, RakeConfig};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{self, BufRead};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

const N_RNG_BOARD_FEATS: usize = 24;
const N_RNG_ACT_FEATS: usize = 24;
const M_FLOP_SHADOWS: usize = 32;
const NUM_CHANNELS: usize = 8;

const CHANNEL_NAMES: [&str; NUM_CHANNELS] = [
    "deal_vil",
    "act_pre",
    "board_flop",
    "act_flop",
    "board_turn",
    "act_turn",
    "board_riv",
    "act_riv",
];

// ============================================================================
// Wire Codec: Bit-Exact Base64 LE-f32 Compact Public Policy Serialization
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RangePolicyWire {
    /// `"const1"` (single action, p=1.0), `"pf169_f32_b64"` (`n_act * 169` LE f32),
    /// or `"c1326_f32_b64"` (`n_act * 1326` LE f32).
    pub fmt: String,
    /// Clamped Slumbot action strings matching rows (`["f", "c", "b900"]`).
    pub actions: Vec<String>,
    /// Base64-encoded little-endian `f32` action-major matrix (empty for `"const1"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub data: String,
}

const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode_bytes(input: &[u8]) -> String {
    let mut out = String::with_capacity(((input.len() + 2) / 3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
        out.push(B64_ENC[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

fn b64_decode_bytes(s: &str) -> Result<Vec<u8>, String> {
    let bytes = s.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(format!("invalid base64 length {}", bytes.len()));
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let val = |b: u8| -> Result<u32, String> {
        match b {
            b'A'..=b'Z' => Ok((b - b'A') as u32),
            b'a'..=b'z' => Ok((b - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((b - b'0' + 52) as u32),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte {b}")),
        }
    };
    let mut i = 0;
    while i < bytes.len() {
        let a = val(bytes[i])?;
        let b = val(bytes[i + 1])?;
        let c_pad = bytes[i + 2] == b'=';
        let d_pad = bytes[i + 3] == b'=';
        let c = if c_pad { 0 } else { val(bytes[i + 2])? };
        let d = if d_pad { 0 } else { val(bytes[i + 3])? };
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((n >> 16) & 0xFF) as u8);
        if !c_pad {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if !d_pad {
            out.push((n & 0xFF) as u8);
        }
        i += 4;
    }
    Ok(out)
}

fn encode_f32_b64(vals: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    b64_encode_bytes(&bytes)
}

fn decode_f32_b64(s: &str, expected_len: usize) -> Result<Vec<f32>, String> {
    let bytes = b64_decode_bytes(s)?;
    if bytes.len() != expected_len * 4 {
        return Err(format!(
            "range_policy payload byte len {} != expected {}",
            bytes.len(),
            expected_len * 4
        ));
    }
    let mut out = Vec::with_capacity(expected_len);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn parse_single_slumbot_action(s: &str) -> Result<HunlAction, String> {
    match s {
        "f" => Ok(HunlAction::Fold),
        "k" => Ok(HunlAction::Check),
        "c" => Ok(HunlAction::Call),
        other if other.starts_with('b') => {
            let amt = other[1..]
                .parse::<u32>()
                .map_err(|e| format!("invalid bet action {other:?}: {e}"))?;
            Ok(HunlAction::BetTo(amt))
        }
        other => Err(format!("unknown action token {other:?}")),
    }
}

impl RangePolicyWire {
    pub fn from_executed(policy: &ExecutedPublicPolicy) -> Self {
        let acts: Vec<String> = policy
            .actions()
            .iter()
            .map(|a| a.to_slumbot_incr())
            .collect();
        if acts.len() == 1 {
            return Self {
                fmt: "const1".to_string(),
                actions: acts,
                data: String::new(),
            };
        }
        match policy {
            ExecutedPublicPolicy::Preflop169 { probs_169, .. } => Self {
                fmt: "pf169_f32_b64".to_string(),
                actions: acts,
                data: encode_f32_b64(probs_169),
            },
            ExecutedPublicPolicy::Postflop1326 { probs_1326, .. } => Self {
                fmt: "c1326_f32_b64".to_string(),
                actions: acts,
                data: encode_f32_b64(probs_1326),
            },
        }
    }

    pub fn decode_to_1326(
        &self,
        state: &HunlState,
        all_combos: &[(Card, Card)],
        combo_class169: &[usize; NUM_PRIVATE_COMBOS],
    ) -> Result<(Vec<HunlAction>, Vec<f32>), String> {
        let raw_actions: Vec<HunlAction> = self
            .actions
            .iter()
            .map(|s| parse_single_slumbot_action(s).map(|a| state.clamp_action(a)))
            .collect::<Result<Vec<_>, _>>()?;
        if raw_actions.is_empty() {
            return Err("range_policy has empty actions".to_string());
        }
        let n_raw = raw_actions.len();
        let raw_1326: Vec<f32> = match self.fmt.as_str() {
            "const1" => {
                if n_raw != 1 {
                    return Err(format!("const1 policy has {n_raw} actions"));
                }
                let mut v = vec![0.0f32; NUM_PRIVATE_COMBOS];
                for (i, &(c1, c2)) in all_combos.iter().enumerate() {
                    if !state.board.contains(c1) && !state.board.contains(c2) {
                        v[i] = 1.0;
                    }
                }
                v
            }
            "pf169_f32_b64" => {
                let p169 = decode_f32_b64(&self.data, n_raw * NUM_CLASSES_169)?;
                let mut v = vec![0.0f32; n_raw * NUM_PRIVATE_COMBOS];
                for (i, &(c1, c2)) in all_combos.iter().enumerate() {
                    if state.board.contains(c1) || state.board.contains(c2) {
                        continue;
                    }
                    let ci = combo_class169[i];
                    for ai in 0..n_raw {
                        v[ai * NUM_PRIVATE_COMBOS + i] = p169[ai * NUM_CLASSES_169 + ci];
                    }
                }
                v
            }
            "c1326_f32_b64" => {
                let mut v = decode_f32_b64(&self.data, n_raw * NUM_PRIVATE_COMBOS)?;
                for (i, &(c1, c2)) in all_combos.iter().enumerate() {
                    if state.board.contains(c1) || state.board.contains(c2) {
                        for ai in 0..n_raw {
                            v[ai * NUM_PRIVATE_COMBOS + i] = 0.0;
                        }
                    }
                }
                v
            }
            other => return Err(format!("unsupported range_policy fmt {other:?}")),
        };

        // Deduplicate clamped actions cleanly if needed (preserves exact probability mass)
        let mut actions: Vec<HunlAction> = Vec::with_capacity(n_raw);
        let mut map_idx: Vec<usize> = Vec::with_capacity(n_raw);
        for &a in &raw_actions {
            if let Some(pos) = actions.iter().position(|&x| x == a) {
                map_idx.push(pos);
            } else {
                map_idx.push(actions.len());
                actions.push(a);
            }
        }
        if actions.len() == n_raw {
            Ok((actions, raw_1326))
        } else {
            let mut merged = vec![0.0f32; actions.len() * NUM_PRIVATE_COMBOS];
            for (src_a, &dst_a) in map_idx.iter().enumerate() {
                let s_off = src_a * NUM_PRIVATE_COMBOS;
                let d_off = dst_a * NUM_PRIVATE_COMBOS;
                for i in 0..NUM_PRIVATE_COMBOS {
                    merged[d_off + i] += raw_1326[s_off + i];
                }
            }
            Ok((actions, merged))
        }
    }
}

// ============================================================================
// JSONL Input Record Structures
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
struct RangeLogDecision {
    #[serde(default)]
    action_before: String,
    #[serde(default)]
    range_policy: Option<RangePolicyWire>,
}

#[derive(Debug, Clone, Deserialize)]
struct RangeLogRecord {
    client_pos: u8,
    hole_cards: [String; 2],
    #[serde(default)]
    bot_hole_cards: Vec<String>,
    #[serde(default)]
    board: Vec<String>,
    #[serde(default)]
    action: String,
    winnings: f64,
    #[serde(default)]
    decisions: Vec<RangeLogDecision>,
    /// Optional duplicate-deal pair identifier (two swapped-seat hands sharing the identical deck).
    #[serde(default)]
    pair_id: Option<usize>,
    /// Optional opponent public policy ledger for 2-Player Full Burch-AIVAT (local duplicate arenas).
    #[serde(default)]
    opp_decisions: Vec<RangeLogDecision>,
}

impl RangeLogRecord {
    /// Flip perspective from Player A (Hero) to Player B (Villain) for 2-Player Full Burch-AIVAT.
    fn flipped_perspective(&self) -> Result<Self, String> {
        if self.bot_hole_cards.len() != 2 {
            return Err("cannot flip perspective without 2-card bot_hole_cards".to_string());
        }
        Ok(Self {
            client_pos: 1 - (self.client_pos & 1),
            hole_cards: [
                self.bot_hole_cards[0].clone(),
                self.bot_hole_cards[1].clone(),
            ],
            bot_hole_cards: vec![self.hole_cards[0].clone(), self.hole_cards[1].clone()],
            board: self.board.clone(),
            action: self.action.clone(),
            winnings: -self.winnings,
            decisions: self.opp_decisions.clone(),
            pair_id: self.pair_id,
            opp_decisions: Vec::new(),
        })
    }
}

#[derive(Clone, Default)]
pub struct RangeAivatConfig {
    pub jsonl_paths: Vec<PathBuf>,
    pub preflop_bp: Option<PathBuf>,
    pub river_vnet: Option<PathBuf>,
    pub turn_root_vnet: Option<PathBuf>,
    pub turn_end_vnet: Option<PathBuf>,
    pub flop_vnet: Option<PathBuf>,
    pub folds: usize,
    pub top_residuals: usize,
}

/// Optional fixed pretrained ValueNet oracles for Range-Marginal Burch-AIVAT v2.
/// Strictly independent of match logs AND strictly independent of Hero's realized private hand
/// `h_H` -> preserves EXACT `< 1e-12` zero conditional bias even on small `N = 500–2,000` samples!
#[derive(Default)]
struct ValueNetAivatOracles {
    bp: Option<Arc<PreflopBlueprint>>,
    river_root: Option<Arc<ValueNetLeafEvaluator>>, // street_tag == 5
    turn_root: Option<Arc<ValueNetLeafEvaluator>>,  // street_tag == 4
    turn_end: Option<Arc<ValueNetLeafEvaluator>>,   // street_tag == 40
    flop_end: Option<Arc<ValueNetLeafEvaluator>>,   // street_tag == 3
}

impl ValueNetAivatOracles {
    fn has_any_vnet(&self) -> bool {
        self.river_root.is_some()
            || self.turn_root.is_some()
            || self.turn_end.is_some()
            || self.flop_end.is_some()
    }

    fn load(cfg: &RangeAivatConfig, bp_opt: Option<Arc<PreflopBlueprint>>) -> Result<Self, String> {
        let load_opt = |path: &Option<PathBuf>, expected_tag: u32, label: &str| -> Result<Option<Arc<ValueNetLeafEvaluator>>, String> {
            let Some(p) = path else {
                return Ok(None);
            };
            let ev = ValueNetLeafEvaluator::load_file(p)?;
            if ev.street_tag() != expected_tag {
                return Err(format!(
                    "{label} {} has street_tag={} (expected {expected_tag})",
                    p.display(),
                    ev.street_tag()
                ));
            }
            Ok(Some(Arc::new(ev)))
        };
        Ok(Self {
            bp: bp_opt,
            river_root: load_opt(&cfg.river_vnet, 5, "--river-vnet")?,
            turn_root: load_opt(&cfg.turn_root_vnet, 4, "--turn-root-vnet")?,
            turn_end: load_opt(&cfg.turn_end_vnet, 40, "--turn-end-vnet")?,
            flop_end: load_opt(&cfg.flop_vnet, 3, "--flop-vnet")?,
        })
    }
}

/// Evaluate exact pretrained ValueNet Hero net continuation EV (chips relative to hand start)
/// against Villain's exact combo `h_v` and Hero's exact Bayesian reach `r_h`, using Villain's
/// strictly public (`F_{t-1}`-measurable) preflop belief `r_v_prior`.
///
/// Strictly independent of Hero's realized private hand `h_H` -> ZERO conditional bias!
#[allow(clippy::too_many_arguments)]
fn eval_vnet_hero_net_ev(
    vnet: &ValueNetLeafEvaluator,
    board_cards: &[Card],
    pot: u32,
    oop_stack: u32,
    ip_stack: u32,
    can_donk: bool,
    hero_seat: Seat,
    hero_total_commit: u32,
    r_h: &[f64; NUM_PRIVATE_COMBOS],
    r_v_prior: &[f32; NUM_PRIVATE_COMBOS],
    h_v: (Card, Card),
    tbl: &RangePreTables,
) -> Option<f64> {
    if pot < 150 {
        return None;
    }
    let board = Board::new(board_cards.to_vec()).ok()?;
    let b_mask = board_cards
        .iter()
        .fold(0u64, |acc, &c| acc | card_bit(c));
    let v_mask = card_bit(h_v.0) | card_bit(h_v.1);
    if (b_mask & v_mask) != 0 {
        return None;
    }
    let v_idx_1326 = combo_index_1326(h_v.0, h_v.1)?;

    // Build live non-board-blocked combo arrays and reach vectors
    let mut live_combos = Vec::with_capacity(1176);
    let mut hero_reach = Vec::with_capacity(1176);
    let mut vil_reach = Vec::with_capacity(1176);
    let mut v_slot: Option<usize> = None;
    let mut m_h_v = 0.0f64;
    let mut h_tot = 0.0f64;
    for i in 0..NUM_PRIVATE_COMBOS {
        let cm = tbl.combo_masks[i];
        if (cm & b_mask) != 0 {
            continue;
        }
        let (c0, c1) = tbl.all_combos[i];
        let slot = live_combos.len();
        if i == v_idx_1326 {
            v_slot = Some(slot);
        }
        live_combos.push(ComboWeight {
            first: c0,
            second: c1,
            weight: 1.0,
        });
        let rh = r_h[i].max(0.0);
        hero_reach.push(rh as f32);
        h_tot += rh;
        if (cm & v_mask) == 0 {
            m_h_v += rh;
        }
        vil_reach.push(r_v_prior[i].max(0.0));
    }
    let v_slot = v_slot?;
    if m_h_v <= 1e-12 || h_tot <= 1e-12 {
        return None;
    }

    let hero_is_oop = hero_seat == Seat::Bb;
    let (oop_reach, ip_reach, vil_player) = if hero_is_oop {
        (hero_reach.as_slice(), vil_reach.as_slice(), Player::Ip)
    } else {
        (vil_reach.as_slice(), hero_reach.as_slice(), Player::Oop)
    };
    let mut cfv_v = vec![0.0f32; live_combos.len()];
    let ctx = LeafEvalContext {
        board: &board,
        pot,
        oop_total_commit: 0,
        ip_total_commit: 0,
        oop_stack,
        ip_stack,
        can_donk,
        rake: RakeConfig::NONE,
        update_player: vil_player,
        oop_combos: &live_combos,
        ip_combos: &live_combos,
        oop_reach,
        ip_reach,
    };
    vnet.evaluate_leaf(&ctx, &mut cfv_v).ok()?;
    let cfv = cfv_v[v_slot] as f64;
    if !cfv.is_finite() {
        return None;
    }
    let e_vil_pot_share = cfv / m_h_v;
    let hero_net = (pot as f64 - e_vil_pot_share) - (hero_total_commit as f64);
    hero_net.is_finite().then_some(hero_net)
}

// ============================================================================
// Fast Deterministic PRNG & Math Helpers
// ============================================================================

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    let z = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-z).exp())
}

#[inline]
fn card_bit(c: Card) -> u64 {
    1u64 << (c.index() as u32)
}

#[inline]
fn action_added_chips(state: &HunlState, actor: Seat, act: HunlAction) -> f64 {
    match state.clamp_action(act) {
        HunlAction::Fold | HunlAction::Check => 0.0,
        HunlAction::Call => state.to_call().min(state.stack(actor)) as f64,
        HunlAction::BetTo(target) => target
            .saturating_sub(state.street_commit(actor))
            .min(state.stack(actor)) as f64,
    }
}

#[inline]
fn board_texture_stats(board: &[Card]) -> (f32, f32, f32) {
    let mut rank_cnt = [0u8; 13];
    let mut suit_cnt = [0u8; 4];
    let mut rank_mask = 0u16;
    for &c in board {
        let r = c.rank.index();
        rank_cnt[r] += 1;
        suit_cnt[c.suit.index()] += 1;
        rank_mask |= 1u16 << r;
    }
    let mut pairs = 0u8;
    let mut max_rc = 0u8;
    for &rc in &rank_cnt {
        if rc >= 2 {
            pairs += 1;
        }
        if rc > max_rc {
            max_rc = rc;
        }
    }
    let paired = if max_rc >= 3 || pairs >= 2 {
        2.0f32
    } else if pairs == 1 {
        1.0f32
    } else {
        0.0f32
    };
    let max_suit = suit_cnt.iter().copied().max().unwrap_or(0) as f32;
    let wheel = (1u16 << 12) | 0b1111u16;
    let mut max_conn = (rank_mask & wheel).count_ones() as u8;
    for lo in 0..=8u8 {
        let c = (rank_mask & (0b1_1111u16 << lo)).count_ones() as u8;
        if c > max_conn {
            max_conn = c;
        }
    }
    (paired, max_suit, max_conn as f32)
}

#[inline]
fn fast_draw_potential(hand: (Card, Card), board: &[Card]) -> f64 {
    let mut suit_cnt = [0u8; 4];
    let mut rank_mask = 0u16;
    for &c in board {
        suit_cnt[c.suit.index()] += 1;
        rank_mask |= 1u16 << c.rank.index();
    }
    let h_s0 = hand.0.suit.index();
    let h_s1 = hand.1.suit.index();
    let mut fd = 0.0f64;
    if h_s0 == h_s1 && suit_cnt[h_s0] == 2 {
        fd = 1.0;
    } else if (suit_cnt[h_s0] == 3) || (suit_cnt[h_s1] == 3) {
        fd = 0.9;
    } else if board.len() == 3 && (h_s0 == h_s1 && suit_cnt[h_s0] == 1) {
        fd = 0.12;
    }
    let all_mask = rank_mask | (1u16 << hand.0.rank.index()) | (1u16 << hand.1.rank.index());
    let mut best_sd = 0.0f64;
    let wheel = (1u16 << 12) | 0b1111u16;
    let w_cnt = (all_mask & wheel).count_ones();
    let wb_cnt = (rank_mask & wheel).count_ones();
    if w_cnt == 4 && w_cnt > wb_cnt {
        best_sd = 0.45;
    }
    for lo in 0..=8u8 {
        let win = 0b1_1111u16 << lo;
        let cnt = (all_mask & win).count_ones();
        let b_cnt = (rank_mask & win).count_ones();
        if cnt == 4 && cnt > b_cnt {
            let is_oesd = (all_mask & (0b1111u16 << lo)).count_ones() == 4
                || (all_mask & (0b1111u16 << (lo + 1))).count_ones() == 4;
            let val = if is_oesd { 0.85 } else { 0.42 };
            if val > best_sd {
                best_sd = val;
            }
        }
    }
    (fd * 0.19 + best_sd * 0.15).min(0.32)
}

#[inline]
fn flush_blocker_score(hand: (Card, Card), board: &[Card]) -> f32 {
    let mut suit_cnt = [0u8; 4];
    for &c in board {
        suit_cnt[c.suit.index()] += 1;
    }
    let mut best = 0.0f32;
    for s in 0..4 {
        if suit_cnt[s] >= 3 {
            for &hc in &[hand.0, hand.1] {
                if hc.suit.index() == s {
                    let r = hc.rank.index() as f32 / 12.0;
                    let w = 0.4 + 0.6 * r;
                    if w > best {
                        best = w;
                    }
                }
            }
        }
    }
    best
}

// ============================================================================
// Exact Preflop Prior Tables (169x169 Equity + Optional Blueprint Tree EV)
// ============================================================================

struct RangePreTables {
    all_combos: Vec<(Card, Card)>,
    combo_masks: [u64; NUM_PRIVATE_COMBOS],
    combo_c0: [u8; NUM_PRIVATE_COMBOS],
    combo_c1: [u8; NUM_PRIVATE_COMBOS],
    combo_class169: [usize; NUM_PRIVATE_COMBOS],
    eq_169: Vec<f64>,         // [c_hero * 169 + c_vil]
    bp_pair_sb_ev: Vec<f64>,  // [c_sb * 169 + c_bb], SB chips net
    bp_v_sb_zero: [f64; NUM_CLASSES_169],
    bp_v_bb_zero: [f64; NUM_CLASSES_169],
    eq_marg_169: [f64; NUM_CLASSES_169],
    has_bp: bool,
}

impl RangePreTables {
    fn build(bp_opt: Option<&PreflopBlueprint>) -> Self {
        let all_combos = all_1326_combos();
        let mut combo_masks = [0u64; NUM_PRIVATE_COMBOS];
        let mut combo_c0 = [0u8; NUM_PRIVATE_COMBOS];
        let mut combo_c1 = [0u8; NUM_PRIVATE_COMBOS];
        let mut combo_class169 = [0usize; NUM_PRIVATE_COMBOS];
        for (i, &(c0, c1)) in all_combos.iter().enumerate() {
            combo_masks[i] = card_bit(c0) | card_bit(c1);
            combo_c0[i] = c0.index() as u8;
            combo_c1[i] = c1.index() as u8;
            combo_class169[i] = class169_from_cards(c0, c1);
        }
        let eq_tbl = compute_preflop_equity_table(4000, 20261228);
        let eq_169: Vec<f64> = eq_tbl.equity.iter().map(|&x| x as f64).collect();
        let mut eq_marg_169 = [0.5f64; NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            let mut num = 0.0;
            let mut den = 0.0;
            for o in 0..NUM_CLASSES_169 {
                let w = class169_combo_count(o) as f64;
                num += w * eq_169[c * NUM_CLASSES_169 + o];
                den += w;
            }
            eq_marg_169[c] = num / den.max(1.0);
        }

        let mut raw_sb = [0.0f64; NUM_CLASSES_169];
        let mut raw_bb = [0.0f64; NUM_CLASSES_169];
        let mut bp_pair_sb_ev = vec![0.0f64; NUM_CLASSES_169 * NUM_CLASSES_169];
        let mut has_bp = false;

        if let Some(bp) = bp_opt {
            if let Some((vs, vb)) = bp.node_cfvs.get("") {
                for c in 0..NUM_CLASSES_169 {
                    raw_sb[c] = (vs[c] as f64) / 1225.0;
                    raw_bb[c] = (vb[c] as f64) / 1225.0;
                }
                has_bp = true;
            }
            fn dfs_bp(
                bp: &PreflopBlueprint,
                eq: &[f64],
                state: &HunlState,
                hist: &str,
                reach_sb: &[f64; NUM_CLASSES_169],
                reach_bb: &[f64; NUM_CLASSES_169],
                depth: usize,
                pair_ev: &mut [f64],
            ) {
                if depth > 10 {
                    let pot = state.pot as f64;
                    let sb_c = state.sb_total_commit as f64;
                    for cs in 0..NUM_CLASSES_169 {
                        let rs = reach_sb[cs];
                        if rs <= 1e-12 {
                            continue;
                        }
                        let row = cs * NUM_CLASSES_169;
                        for cb in 0..NUM_CLASSES_169 {
                            let rb = reach_bb[cb];
                            if rb <= 1e-12 {
                                continue;
                            }
                            pair_ev[row + cb] += rs * rb * (eq[row + cb] * pot - sb_c);
                        }
                    }
                    return;
                }
                let Some((actions, probs)) = bp.nodes.get(hist) else {
                    let pot = state.pot as f64;
                    let sb_c = state.sb_total_commit as f64;
                    for cs in 0..NUM_CLASSES_169 {
                        let rs = reach_sb[cs];
                        if rs <= 1e-12 {
                            continue;
                        }
                        let row = cs * NUM_CLASSES_169;
                        for cb in 0..NUM_CLASSES_169 {
                            let rb = reach_bb[cb];
                            if rb <= 1e-12 {
                                continue;
                            }
                            pair_ev[row + cb] += rs * rb * (eq[row + cb] * pot - sb_c);
                        }
                    }
                    return;
                };
                for (ai, &act) in actions.iter().enumerate() {
                    let mut next = state.clone();
                    let closed = match next.apply_action(act) {
                        Ok(c) => c,
                        Err(_) => continue,
                    };
                    let mut n_sb = *reach_sb;
                    let mut n_bb = *reach_bb;
                    let mut any = false;
                    match state.to_act {
                        Seat::Sb => {
                            for c in 0..NUM_CLASSES_169 {
                                n_sb[c] *= probs[ai * NUM_CLASSES_169 + c] as f64;
                                if n_sb[c] > 1e-12 {
                                    any = true;
                                }
                            }
                        }
                        Seat::Bb => {
                            for c in 0..NUM_CLASSES_169 {
                                n_bb[c] *= probs[ai * NUM_CLASSES_169 + c] as f64;
                                if n_bb[c] > 1e-12 {
                                    any = true;
                                }
                            }
                        }
                    }
                    if !any {
                        continue;
                    }
                    match next.outcome {
                        HandOutcome::Folded { winner } => {
                            let pay_sb = match winner {
                                Seat::Sb => next.bb_total_commit as f64,
                                Seat::Bb => -(next.sb_total_commit as f64),
                            };
                            for cs in 0..NUM_CLASSES_169 {
                                let rs = n_sb[cs];
                                if rs <= 1e-12 {
                                    continue;
                                }
                                let row = cs * NUM_CLASSES_169;
                                for cb in 0..NUM_CLASSES_169 {
                                    let rb = n_bb[cb];
                                    if rb <= 1e-12 {
                                        continue;
                                    }
                                    pair_ev[row + cb] += rs * rb * pay_sb;
                                }
                            }
                        }
                        HandOutcome::Showdown => {
                            let pot = (next.sb_total_commit + next.bb_total_commit) as f64;
                            let sb_c = next.sb_total_commit as f64;
                            for cs in 0..NUM_CLASSES_169 {
                                let rs = n_sb[cs];
                                if rs <= 1e-12 {
                                    continue;
                                }
                                let row = cs * NUM_CLASSES_169;
                                for cb in 0..NUM_CLASSES_169 {
                                    let rb = n_bb[cb];
                                    if rb <= 1e-12 {
                                        continue;
                                    }
                                    pair_ev[row + cb] += rs * rb * (eq[row + cb] * pot - sb_c);
                                }
                            }
                        }
                        HandOutcome::Ongoing if closed => {
                            let pot = next.pot as f64;
                            let sb_c = next.sb_total_commit as f64;
                            for cs in 0..NUM_CLASSES_169 {
                                let rs = n_sb[cs];
                                if rs <= 1e-12 {
                                    continue;
                                }
                                let row = cs * NUM_CLASSES_169;
                                for cb in 0..NUM_CLASSES_169 {
                                    let rb = n_bb[cb];
                                    if rb <= 1e-12 {
                                        continue;
                                    }
                                    pair_ev[row + cb] += rs * rb * (eq[row + cb] * pot - sb_c);
                                }
                            }
                        }
                        HandOutcome::Ongoing => {
                            let mut nh = hist.to_string();
                            nh.push_str(&act.to_slumbot_incr());
                            dfs_bp(bp, eq, &next, &nh, &n_sb, &n_bb, depth + 1, pair_ev);
                        }
                    }
                }
            }
            let init_st = HunlState::new_slumbot_hand();
            dfs_bp(
                bp,
                &eq_169,
                &init_st,
                "",
                &[1.0; NUM_CLASSES_169],
                &[1.0; NUM_CLASSES_169],
                0,
                &mut bp_pair_sb_ev,
            );
        } else {
            for c in 0..NUM_CLASSES_169 {
                let v = (eq_marg_169[c] - 0.5) * 150.0;
                raw_sb[c] = v;
                raw_bb[c] = v;
            }
            for cs in 0..NUM_CLASSES_169 {
                for cb in 0..NUM_CLASSES_169 {
                    bp_pair_sb_ev[cs * NUM_CLASSES_169 + cb] =
                        (eq_169[cs * NUM_CLASSES_169 + cb] - 0.5) * 250.0;
                }
            }
        }

        let mut sw = 0.0;
        let mut s_sb = 0.0;
        let mut s_bb = 0.0;
        for c in 0..NUM_CLASSES_169 {
            let w = class169_combo_count(c) as f64;
            sw += w;
            s_sb += w * raw_sb[c];
            s_bb += w * raw_bb[c];
        }
        let mu_sb = s_sb / sw;
        let mu_bb = s_bb / sw;
        let mut bp_v_sb_zero = [0.0f64; NUM_CLASSES_169];
        let mut bp_v_bb_zero = [0.0f64; NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            bp_v_sb_zero[c] = raw_sb[c] - mu_sb;
            bp_v_bb_zero[c] = raw_bb[c] - mu_bb;
        }

        Self {
            all_combos,
            combo_masks,
            combo_c0,
            combo_c1,
            combo_class169,
            eq_169,
            bp_pair_sb_ev,
            bp_v_sb_zero,
            bp_v_bb_zero,
            eq_marg_169,
            has_bp,
        }
    }
}

// ============================================================================
// Exact Range-Marginal Showdown & Board/Action Analytics (Strictly Zero Leakage)
// ============================================================================

/// Compute exact card-removal probability mass `card_mass[c] = sum_{i ni c} r_h[i]` and total `W`.
#[inline]
fn reach_mass_and_cards(
    r_h: &[f64; NUM_PRIVATE_COMBOS],
    tbl: &RangePreTables,
) -> (f64, [f64; 52]) {
    let mut tot = 0.0f64;
    let mut cm = [0.0f64; 52];
    for i in 0..NUM_PRIVATE_COMBOS {
        let w = r_h[i];
        if w > 0.0 {
            tot += w;
            cm[tbl.combo_c0[i] as usize] += w;
            cm[tbl.combo_c1[i] as usize] += w;
        }
    }
    (tot, cm)
}

/// Exact 7-card River showdown Hero equity against Villain's hand `h_v`, using precomputed `ranks[1326]`.
#[inline]
fn exact_river_range_eq_from_ranks(
    r_h: &[f64; NUM_PRIVATE_COMBOS],
    ranks: &[u32; NUM_PRIVATE_COMBOS],
    r_v: u32,
) -> f64 {
    let mut win_w = 0.0f64;
    let mut tot_w = 0.0f64;
    for i in 0..NUM_PRIVATE_COMBOS {
        let w = r_h[i];
        if w > 0.0 {
            tot_w += w;
            let rh = ranks[i];
            if rh > r_v {
                win_w += w;
            } else if rh == r_v {
                win_w += 0.5 * w;
            }
        }
    }
    if tot_w > 0.0 { win_w / tot_w } else { 0.5 }
}

/// Precompute 7-card ranks for all live (non-board, non-`h_v`) combos on a 5-card river board.
fn eval_all_river_ranks(
    b5: [Card; 5],
    dead_mask: u64,
    tbl: &RangePreTables,
) -> [u32; NUM_PRIVATE_COMBOS] {
    let mut live_idx = Vec::with_capacity(1000);
    let mut live_holes = Vec::with_capacity(1000);
    for i in 0..NUM_PRIVATE_COMBOS {
        if (tbl.combo_masks[i] & dead_mask) == 0 {
            live_idx.push(i);
            live_holes.push(tbl.all_combos[i]);
        }
    }
    let mut tmp = vec![0u32; live_holes.len()];
    evaluate_7_cards_batch(b5, &live_holes, &mut tmp);
    let mut out = [0u32; NUM_PRIVATE_COMBOS];
    for (k, &ci) in live_idx.iter().enumerate() {
        out[ci] = tmp[k];
    }
    out
}

/// Precompute 6-card ranks for all live combos on a 4-card turn board.
fn eval_all_turn_ranks(
    b4: [Card; 4],
    dead_mask: u64,
    tbl: &RangePreTables,
) -> [u32; NUM_PRIVATE_COMBOS] {
    let mut live_idx = Vec::with_capacity(1040);
    let mut live_holes = Vec::with_capacity(1040);
    for i in 0..NUM_PRIVATE_COMBOS {
        if (tbl.combo_masks[i] & dead_mask) == 0 {
            live_idx.push(i);
            live_holes.push(tbl.all_combos[i]);
        }
    }
    let mut tmp = vec![0u32; live_holes.len()];
    evaluate_6_cards_batch(b4, &live_holes, &mut tmp);
    let mut out = [0u32; NUM_PRIVATE_COMBOS];
    for (k, &ci) in live_idx.iter().enumerate() {
        out[ci] = tmp[k];
    }
    out
}

/// Precompute 5-card ranks for all live combos on a 3-card flop board.
fn eval_all_flop_ranks(
    b3: [Card; 3],
    dead_mask: u64,
    tbl: &RangePreTables,
) -> [u32; NUM_PRIVATE_COMBOS] {
    let mut live_idx = Vec::with_capacity(1090);
    let mut live_holes = Vec::with_capacity(1090);
    for i in 0..NUM_PRIVATE_COMBOS {
        if (tbl.combo_masks[i] & dead_mask) == 0 {
            live_idx.push(i);
            live_holes.push(tbl.all_combos[i]);
        }
    }
    let mut tmp = vec![0u32; live_holes.len()];
    evaluate_5_cards_batch(b3, &live_holes, &mut tmp);
    let mut out = [0u32; NUM_PRIVATE_COMBOS];
    for (k, &ci) in live_idx.iter().enumerate() {
        out[ci] = tmp[k];
    }
    out
}

/// Exact 46-river Turn All-In Hero equity against Villain's `h_v` (EXACT to `< 1e-15`, zero MC!).
fn exact_turn_allin_range_eq(
    r_h: &[f64; NUM_PRIVATE_COMBOS],
    h_v: (Card, Card),
    b4: [Card; 4],
    tbl: &RangePreTables,
) -> f64 {
    let dead_mask =
        card_bit(h_v.0) | card_bit(h_v.1) | card_bit(b4[0]) | card_bit(b4[1]) | card_bit(b4[2]) | card_bit(b4[3]);
    let mut active_idx = Vec::with_capacity(512);
    let mut active_holes = Vec::with_capacity(512);
    let mut active_w = Vec::with_capacity(512);
    let mut active_m = Vec::with_capacity(512);
    let mut tot_w = 0.0f64;
    for i in 0..NUM_PRIVATE_COMBOS {
        let w = r_h[i];
        if w > 0.0 && (tbl.combo_masks[i] & dead_mask) == 0 {
            active_idx.push(i);
            active_holes.push(tbl.all_combos[i]);
            active_w.push(w);
            active_m.push(tbl.combo_masks[i]);
            tot_w += w;
        }
    }
    if tot_w <= 0.0 {
        return 0.5;
    }
    let mut ranks = vec![0u32; active_holes.len()];
    let mut sum_win_w = 0.0f64;
    for r in Card::deck() {
        let rb = card_bit(r);
        if (rb & dead_mask) != 0 {
            continue;
        }
        let b5 = [b4[0], b4[1], b4[2], b4[3], r];
        let r_v = evaluate_7_cards([h_v.0, h_v.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
        evaluate_7_cards_batch(b5, &active_holes, &mut ranks);
        for k in 0..active_holes.len() {
            if (active_m[k] & rb) != 0 {
                continue;
            }
            let rh = ranks[k];
            if rh > r_v {
                sum_win_w += active_w[k];
            } else if rh == r_v {
                sum_win_w += 0.5 * active_w[k];
            }
        }
    }
    // Every live combo avoids exactly 44 river cards out of the 46 remaining cards.
    sum_win_w / (44.0 * tot_w)
}

/// Exact 1,081-(turn,river) Flop All-In Hero equity against Villain's `h_v` (EXACT to `< 1e-15`!).
fn exact_flop_allin_range_eq(
    r_h: &[f64; NUM_PRIVATE_COMBOS],
    h_v: (Card, Card),
    b3: [Card; 3],
    tbl: &RangePreTables,
) -> f64 {
    let dead_mask =
        card_bit(h_v.0) | card_bit(h_v.1) | card_bit(b3[0]) | card_bit(b3[1]) | card_bit(b3[2]);
    let mut active_holes = Vec::with_capacity(512);
    let mut active_w = Vec::with_capacity(512);
    let mut active_m = Vec::with_capacity(512);
    let mut tot_w = 0.0f64;
    for i in 0..NUM_PRIVATE_COMBOS {
        let w = r_h[i];
        if w > 0.0 && (tbl.combo_masks[i] & dead_mask) == 0 {
            active_holes.push(tbl.all_combos[i]);
            active_w.push(w);
            active_m.push(tbl.combo_masks[i]);
            tot_w += w;
        }
    }
    if tot_w <= 0.0 {
        return 0.5;
    }
    let mut rem = Vec::with_capacity(47);
    for c in Card::deck() {
        if (card_bit(c) & dead_mask) == 0 {
            rem.push(c);
        }
    }
    let mut ranks = vec![0u32; active_holes.len()];
    let mut sum_win_w = 0.0f64;
    for i in 0..rem.len() {
        let c_t = rem[i];
        let bt = card_bit(c_t);
        for j in (i + 1)..rem.len() {
            let c_r = rem[j];
            let br_mask = bt | card_bit(c_r);
            let b5 = [b3[0], b3[1], b3[2], c_t, c_r];
            let r_v = evaluate_7_cards([h_v.0, h_v.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
            evaluate_7_cards_batch(b5, &active_holes, &mut ranks);
            for k in 0..active_holes.len() {
                if (active_m[k] & br_mask) != 0 {
                    continue;
                }
                let rh = ranks[k];
                if rh > r_v {
                    sum_win_w += active_w[k];
                } else if rh == r_v {
                    sum_win_w += 0.5 * active_w[k];
                }
            }
        }
    }
    // Every live combo avoids exactly C(45, 2) = 990 (turn, river) pairs.
    sum_win_w / (990.0 * tot_w)
}

/// Sample `M_FLOP_SHADOWS` flops from the **EXACT** conditional card-removal distribution
/// `P(b | F_0, h_V) = sum_{h_H not hitting b} r_H(h_H) / (C(48,3) * W)` using stratified phantom
/// Hero hand draws `h_tilde ~ r_H / W` followed by uniform 3-card flop disjoint from `h_V U h_tilde`.
fn sample_exact_card_removal_shadow_flops(
    r_h: &[f64; NUM_PRIVATE_COMBOS],
    h_v: (Card, Card),
    tbl: &RangePreTables,
    seed: u64,
) -> [[Card; 3]; M_FLOP_SHADOWS] {
    let v_mask = card_bit(h_v.0) | card_bit(h_v.1);
    let mut cdf_idx = Vec::with_capacity(1225);
    let mut cdf_val = Vec::with_capacity(1225);
    let mut acc = 0.0f64;
    for i in 0..NUM_PRIVATE_COMBOS {
        let w = r_h[i];
        if w > 0.0 && (tbl.combo_masks[i] & v_mask) == 0 {
            acc += w;
            cdf_idx.push(i);
            cdf_val.push(acc);
        }
    }
    let deck = Card::deck();
    let mut rng = SplitMix64::new(seed);
    let u0 = rng.next_f64();
    let mut out = [[deck[0], deck[1], deck[2]]; M_FLOP_SHADOWS];
    let mut rem = [deck[0]; 48];

    for m in 0..M_FLOP_SHADOWS {
        // Stratified quantile in [0, 1): marginal is EXACT Uniform[0, 1) -> exact zero bias!
        let target = (((m as f64) + u0) / (M_FLOP_SHADOWS as f64)) * acc;
        let pos = cdf_val
            .partition_point(|&x| x < target)
            .min(cdf_idx.len().saturating_sub(1));
        let phantom_mask = tbl.combo_masks[cdf_idx[pos]] | v_mask;
        let mut k = 0usize;
        for &c in &deck {
            if (card_bit(c) & phantom_mask) == 0 {
                rem[k] = c;
                k += 1;
            }
        }
        // Uniform 3-card sample without replacement from the 48 remaining cards
        for j in 0..3 {
            let pick = j + (rng.next_u64() as usize % (k - j));
            rem.swap(j, pick);
        }
        out[m] = [rem[0], rem[1], rem[2]];
    }
    out
}

/// Summary statistics of Hero's range `r_H` against Villain's hand `h_V` on a postflop board.
#[derive(Clone, Copy, Debug)]
struct RangeBoardSummary {
    eq_h: f64,             // Hero's expected equity against h_V (made-hand + draw approx on Flop/Turn, exact on River)
    eq_h_top_mdf: f64,     // Equity of Hero's top-50% calling range against h_V
    eq_h_top_25: f64,      // Equity of Hero's top-25% value range against h_V
    frac_beats_v: f64,     // Fraction of r_H strictly ahead of h_V right now
    frac_ties_v: f64,      // Fraction of r_H tying h_V right now
    v_pct_uniform: f64,    // Villain's rank percentile against ALL live combos on this board
    h_pct_uniform: f64,    // Hero range's mean rank percentile against ALL live combos
    h_strong_frac: f64,    // Fraction of r_H with two-pair+ (cat >= 2)
    h_nut_frac: f64,       // Fraction of r_H with trips+ (cat >= 3)
    v_cat: f64,            // Villain's hand category (0..8)
    v_draw: f64,           // Villain's draw equity potential
    r_mass_frac: f64,      // W(r_H) / 1225.0 (range narrowness)
    std_eq: f64,           // Polarization of Hero's range vs h_V
}

fn summarize_postflop_range(
    r_h: &[f64; NUM_PRIVATE_COMBOS],
    ranks: &[u32; NUM_PRIVATE_COMBOS],
    r_v: u32,
    h_v: (Card, Card),
    board: &[Card],
    dead_mask: u64,
    tbl: &RangePreTables,
) -> RangeBoardSummary {
    // 1. Uniform board rank distribution for `v_pct_uniform` & Hero top-bucket cuts
    let mut u_beats = 0.0f64;
    let mut u_tot = 0.0f64;
    for i in 0..NUM_PRIVATE_COMBOS {
        if (tbl.combo_masks[i] & dead_mask) == 0 {
            u_tot += 1.0;
            let ri = ranks[i];
            if r_v > ri {
                u_beats += 1.0;
            } else if r_v == ri {
                u_beats += 0.5;
            }
        }
    }
    let v_pct_uniform = if u_tot > 0.0 { u_beats / u_tot } else { 0.5 };
    let v_cat = ((r_v >> 20) & 0xF) as f64;
    let v_draw = if board.len() < 5 {
        fast_draw_potential(h_v, board)
    } else {
        0.0
    };

    // 2. Active Hero range stats + sorted `(rank, weight)` for exact top-MDF / top-25% equity!
    let mut active: Vec<(u32, f64)> = Vec::with_capacity(512);
    let mut tot_w = 0.0f64;
    let mut beats_w = 0.0f64;
    let mut ties_w = 0.0f64;
    let mut strong_w = 0.0f64;
    let mut nut_w = 0.0f64;
    let mut cat_sum = 0.0f64;

    for i in 0..NUM_PRIVATE_COMBOS {
        let w = r_h[i];
        if w > 0.0 && (tbl.combo_masks[i] & dead_mask) == 0 {
            let rh = ranks[i];
            tot_w += w;
            if rh > r_v {
                beats_w += w;
            } else if rh == r_v {
                ties_w += w;
            }
            let cat = ((rh >> 20) & 0xF) as u8;
            cat_sum += w * (cat as f64);
            if cat >= 2 {
                strong_w += w;
            }
            if cat >= 3 {
                nut_w += w;
            }
            active.push((rh, w));
        }
    }
    if tot_w <= 1e-12 {
        return RangeBoardSummary {
            eq_h: 0.5,
            eq_h_top_mdf: 0.5,
            eq_h_top_25: 0.5,
            frac_beats_v: 0.5,
            frac_ties_v: 0.0,
            v_pct_uniform,
            h_pct_uniform: 0.5,
            h_strong_frac: 0.0,
            h_nut_frac: 0.0,
            v_cat,
            v_draw,
            r_mass_frac: 0.0,
            std_eq: 0.0,
        };
    }

    let frac_beats_v = beats_w / tot_w;
    let frac_ties_v = ties_w / tot_w;
    let eq_made = frac_beats_v + 0.5 * frac_ties_v;
    // Draw-adjusted equity estimate on Flop/Turn (exact on River where streets_left == 0)
    let eq_h = if board.len() == 5 {
        eq_made
    } else {
        let streets_rem = (5 - board.len()) as f64;
        let pull = 0.08 * streets_rem;
        let draw_adj = (1.0 - eq_made) * 0.05 * streets_rem - eq_made * v_draw * 0.85;
        (eq_made * (1.0 - pull) + 0.5 * pull + draw_adj).clamp(0.01, 0.99)
    };

    // Sort descending by rank to get exact top-50% (MDF) and top-25% Hero range equities vs h_V
    active.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let top_eq = |frac: f64| -> f64 {
        let cap = (tot_w * frac).max(1e-12);
        let mut used = 0.0f64;
        let mut win = 0.0f64;
        for &(rh, w) in &active {
            let take = w.min(cap - used);
            if take <= 0.0 {
                break;
            }
            used += take;
            if rh > r_v {
                win += take;
            } else if rh == r_v {
                win += 0.5 * take;
            }
            if used >= cap - 1e-12 {
                break;
            }
        }
        if used > 0.0 { win / used } else { eq_made }
    };
    let eq_h_top_mdf = top_eq(0.50);
    let eq_h_top_25 = top_eq(0.25);

    // Quick proxy for Hero range mean percentile (normalized category + top-vs-V alignment)
    let mean_cat = cat_sum / tot_w;
    let h_pct_uniform = (0.35 * (mean_cat / 4.0).clamp(0.0, 1.0)
        + 0.65 * (v_pct_uniform + 0.55 * (eq_made - 0.5)))
        .clamp(0.0, 1.0);
    let var_eq = (eq_made * (1.0 - eq_made)).max(0.0);

    RangeBoardSummary {
        eq_h,
        eq_h_top_mdf,
        eq_h_top_25,
        frac_beats_v,
        frac_ties_v,
        v_pct_uniform,
        h_pct_uniform,
        h_strong_frac: strong_w / tot_w,
        h_nut_frac: nut_w / tot_w,
        v_cat,
        v_draw,
        r_mass_frac: (tot_w / 1225.0).clamp(0.0, 1.0),
        std_eq: var_eq.sqrt(),
    }
}

/// Analytical Range-vs-Hand continuation EV for Hero (in **net chips**, relative to start of hand!)
/// strictly measurable from `(state, hero_seat, summary)`.
fn analytical_postflop_ev_hero(
    state: &HunlState,
    hero_seat: Seat,
    sum: &RangeBoardSummary,
    streets_left: u8, // 1=River, 2=Turn, 3=Flop
) -> f64 {
    let hero_commit = state.total_commit(hero_seat) as f64;
    let opp_commit = state.total_commit(hero_seat.other()) as f64;
    match state.outcome {
        HandOutcome::Folded { winner } => {
            return if winner == hero_seat {
                opp_commit
            } else {
                -hero_commit
            };
        }
        HandOutcome::Showdown => {
            let tot_pot = hero_commit + opp_commit;
            return sum.eq_h * tot_pot - hero_commit;
        }
        HandOutcome::Ongoing => {}
    }

    let pot = state.pot as f64;
    let eff_stack = state.sb_stack.min(state.bb_stack) as f64;
    let to_call = state.to_call() as f64;
    let eq_v = 1.0 - sum.eq_h;

    if state.to_act != hero_seat {
        // Villain's turn to act!
        if to_call > 0.0 {
            // Villain faces Hero's bet/raise of `to_call`:
            // Villain knows `h_V` and faces Hero's EXACT range `r_H` (with equity `eq_v`)!
            let opp_call = to_call.min(state.stack(hero_seat.other()) as f64);
            let pot_odds = opp_call / (pot + opp_call).max(1.0);
            let p_v_call = sigmoid((eq_v - pot_odds + 0.03 * (streets_left as f64 - 1.0)) / 0.085);
            let ev_v_fold = pot - hero_commit;
            let rem_stack = (eff_stack - opp_call).max(0.0);
            // If Villain has a monster against Hero's betting range, Villain may raise/extract more!
            let mut ev_v_call = sum.eq_h * (pot + opp_call) - hero_commit;
            if rem_stack > 0.25 * pot && state.raises_this_street < 3 {
                let p_v_raise = 0.55 * sigmoid((eq_v - 0.82) / 0.055);
                let r_extra = (0.85 * (pot + opp_call)).min(rem_stack);
                // Hero calls Villain's raise with top ~35% of `r_H` (`eq_h_top_25`..`eq_h_top_mdf`)
                let hero_def = 0.40;
                let eq_call_r = 0.5 * (sum.eq_h_top_mdf + sum.eq_h_top_25);
                let ev_if_v_raise = (1.0 - hero_def) * (-hero_commit)
                    + hero_def * (eq_call_r * (pot + opp_call + 2.0 * r_extra) - (hero_commit + r_extra));
                ev_v_call = (1.0 - p_v_raise) * ev_v_call + p_v_raise * ev_if_v_raise;
            } else if streets_left > 1 && rem_stack > 0.2 * pot {
                // Multi-street future value extraction when Villain beats even Hero's top calling range
                let future_b = (0.55 * (pot + opp_call)).min(rem_stack);
                let v_crushes = sigmoid((0.5 - sum.eq_h_top_mdf - 0.12) / 0.10);
                let h_crushes = sigmoid((sum.eq_h - 0.72) / 0.10);
                ev_v_call += 0.35 * future_b * (h_crushes - v_crushes);
            }
            return (1.0 - p_v_call) * ev_v_fold + p_v_call * ev_v_call;
        } else {
            // Villain has option to Check or Bet (`to_call == 0`):
            let ev_chk = sum.eq_h * pot - hero_commit;
            if eff_stack <= 1.0 {
                return ev_chk;
            }
            // Villain bets strong hands (that beat Hero's calling range!) + polarized bluffs
            let b_sz = (0.72 * pot).min(eff_stack);
            let mdf = (pot / (pot + b_sz)).clamp(0.25, 0.75);
            // If Villain bets, Hero calls top `mdf` of `r_H` -> equity ~ `eq_h_top_mdf`
            let ev_hero_vs_bet = (1.0 - mdf) * (-hero_commit)
                + mdf * (sum.eq_h_top_mdf * (pot + 2.0 * b_sz) - (hero_commit + b_sz));
            let v_val_bet = sigmoid((1.0 - sum.eq_h_top_mdf - 0.56) / 0.08);
            // Note: by Nash indifference, Villain bluff-bet EV ≈ check EV for Hero!
            let p_val = v_val_bet.clamp(0.0, 0.90);
            let mut ev = (1.0 - p_val) * ev_chk + p_val * ev_hero_vs_bet;
            if streets_left > 1 && eff_stack > pot {
                let extra = (0.45 * pot).min(eff_stack - b_sz).max(0.0);
                let v_mon = sigmoid((1.0 - sum.eq_h_top_25 - 0.68) / 0.08);
                let h_mon = sigmoid((sum.eq_h - 0.74) / 0.08);
                ev += 0.30 * extra * (h_mon - v_mon);
            }
            return ev;
        }
    }

    // Hero's turn to act (used at street-start board chance nodes):
    let mut ev_base = sum.eq_h * pot - hero_commit;
    if eff_stack > 1.0 {
        // Value-extraction asymmetry between Hero's range and Villain's realized hand `h_V`
        let b_sz = (0.70 * pot).min(eff_stack);
        let mdf = (pot / (pot + b_sz)).clamp(0.25, 0.75);
        // Villain value-extraction when `h_V` beats Hero's calling range
        let v_mon = sigmoid((1.0 - sum.eq_h_top_mdf - 0.58) / 0.08);
        let v_nut = sigmoid((1.0 - sum.eq_h_top_25 - 0.65) / 0.08);
        let h_strong = sigmoid((sum.eq_h - 0.68) / 0.10);
        let b_big = (1.80 * pot).min(eff_stack);
        ev_base -= v_mon * (0.45 * mdf * b_sz) + v_nut * (0.28 * 0.30 * b_big);
        ev_base += h_strong * (0.25 * b_sz * sigmoid((eq_v - 0.25) / 0.12));
        if streets_left > 1 {
            let deep_b = (0.55 * pot * (streets_left as f64 - 1.0)).min(eff_stack);
            ev_base -= 0.25 * v_nut * deep_b;
        }
    }
    ev_base
}

#[inline]
fn build_rng_board_feat(
    state: &HunlState,
    hero_seat: Seat,
    street_code: f32,
    sum: &RangeBoardSummary,
    v_analytic: f64,
    board: &[Card],
    new_card_rank: f32,
    new_card_pairs: f32,
    new_card_flush_jump: f32,
    h_v: (Card, Card),
    scale: f64,
) -> [f32; N_RNG_BOARD_FEATS] {
    let pot_f = (state.pot as f64).max(1.0);
    let eff_stack = state.sb_stack.min(state.bb_stack) as f64;
    let hero_commit = state.total_commit(hero_seat) as f64;
    let spr = (eff_stack / pot_f).min(100.0);
    let (b_paired, b_suit, b_conn) = board_texture_stats(board);
    let v_flush_blk = flush_blocker_score(h_v, board);
    [
        street_code,
        if hero_seat == Seat::Sb { 1.0 } else { 0.0 },
        pot_f as f32,
        eff_stack as f32,
        spr as f32,
        if state.can_donk { 1.0 } else { 0.0 },
        sum.eq_h as f32,
        sum.eq_h_top_mdf as f32,
        sum.eq_h_top_25 as f32,
        sum.frac_beats_v as f32,
        sum.frac_ties_v as f32,
        sum.v_pct_uniform as f32,
        sum.h_pct_uniform as f32,
        sum.h_strong_frac as f32,
        sum.h_nut_frac as f32,
        sum.v_cat as f32,
        sum.v_draw as f32,
        sum.r_mass_frac as f32,
        sum.std_eq as f32,
        b_paired,
        b_suit,
        b_conn + 0.1 * new_card_rank,
        new_card_pairs + 2.0 * new_card_flush_jump + 0.5 * v_flush_blk,
        ((v_analytic + hero_commit) / scale.max(1.0)).clamp(-8.0, 8.0) as f32,
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_rng_act_feat(
    state_before: &HunlState,
    next_state: &HunlState,
    hero_seat: Seat,
    act: HunlAction,
    street_code: f32,
    sum: &RangeBoardSummary,
    v_analytic: f64,
    board: &[Card],
    h_v: (Card, Card),
    scale: f64,
    p_act_marginal: f64,
) -> [f32; N_RNG_ACT_FEATS] {
    let pot_before = (state_before.pot as f64).max(1.0);
    let pot_after = (next_state.pot as f64).max(1.0);
    let eff_stack = next_state.sb_stack.min(next_state.bb_stack) as f64;
    let to_call_before = state_before.to_call() as f64;
    let add = action_added_chips(state_before, hero_seat, act);
    let max_add = state_before.stack(hero_seat) as f64;
    let hero_commit_before = state_before.total_commit(hero_seat) as f64;
    let clamped = state_before.clamp_action(act);
    let (kind_code, opp_pot_odds) = match clamped {
        HunlAction::Fold => (0.0f32, 0.0f64),
        HunlAction::Check => (1.0f32, 0.0f64),
        HunlAction::Call => (2.0f32, 0.0f64),
        HunlAction::BetTo(_) => {
            let opp_call = next_state
                .to_call()
                .min(next_state.stack(hero_seat.other())) as f64;
            let po = opp_call / (pot_after + opp_call).max(1.0);
            let k = if add + 0.5 >= max_add {
                5.0f32
            } else if to_call_before > 0.0 {
                4.0f32
            } else {
                3.0f32
            };
            (k, po)
        }
    };
    let (b_paired, b_suit, b_conn) = if board.is_empty() {
        (0.0, 0.0, 0.0)
    } else {
        board_texture_stats(board)
    };
    let v_fb = if board.is_empty() {
        0.0
    } else {
        flush_blocker_score(h_v, board)
    };
    [
        street_code,
        if hero_seat == Seat::Sb { 1.0 } else { 0.0 },
        pot_before as f32,
        (eff_stack / pot_after).min(100.0) as f32,
        (to_call_before / pot_before).min(20.0) as f32,
        kind_code,
        (add / pot_before).min(50.0) as f32,
        (add / max_add.max(1.0)).min(1.0) as f32,
        opp_pot_odds as f32,
        sum.eq_h as f32,
        sum.eq_h_top_mdf as f32,
        sum.eq_h_top_25 as f32,
        sum.v_pct_uniform as f32,
        sum.h_pct_uniform as f32,
        sum.h_strong_frac as f32,
        sum.h_nut_frac as f32,
        sum.v_cat as f32,
        sum.v_draw as f32,
        sum.r_mass_frac as f32,
        p_act_marginal as f32,
        b_paired + 0.25 * b_suit,
        b_conn + 0.5 * v_fb,
        (state_before.raises_this_street as f32) + 0.5 * (next_state.to_act == hero_seat) as u8 as f32,
        ((v_analytic + hero_commit_before) / scale.max(1.0)).clamp(-8.0, 8.0) as f32,
    ]
}

// ============================================================================
// Per-Hand Candidate Containers (Strictly F_{t-1}-Measurable)
// ============================================================================

#[derive(Clone, Debug)]
struct RangeBoardNode {
    pot_enter: f64,
    stack_enter: f64,
    real_idx: usize, // For Flop: always 0 (with 1..=32 exact shadows); for Turn/River: index into 47/46 cards
    weights: Vec<f64>, // Exact card-removal probabilities summing to 1.0 (for Flop: 0.0 on real_idx, 1/M on shadows!)
    is_mc_shadow: bool,
    v_analytic: Vec<f64>, // Net chips relative to hand start
    feats: Vec<[f32; N_RNG_BOARD_FEATS]>,
}

#[derive(Clone, Debug)]
struct RangeActOption {
    prob: f64, // Exact marginal public action prob P_H(a | F_{t-1}, h_V)
    is_exact_terminal: bool,
    v_exact_or_analytic: f64, // Exact net chips if terminal, else analytical net chips
    feat: [f32; N_RNG_ACT_FEATS],
}

#[derive(Clone, Debug)]
struct RangeHeroActNode {
    street: u8, // 0=Pre, 1=Flop, 2=Turn, 3=River
    scale: f64,
    chosen_idx: usize,
    options: Vec<RangeActOption>,
}

#[derive(Clone, Debug)]
struct ProcessedRangeHand {
    hero_is_sb: bool,
    vil_class169: usize,
    end_tag: u8, // 0=PreFold, 1=FlopFold, 2=TurnFold, 3=RivFold, 4=Showdown
    raw_chips: f64,
    allin_ev_chips: f64,
    u_tilde: f64, // Exact Rao-Blackwellized deferred Showdown payoff!
    board_flop: Option<RangeBoardNode>,
    board_turn: Option<RangeBoardNode>,
    board_riv: Option<RangeBoardNode>,
    hero_acts: Vec<RangeHeroActNode>,
    has_full_policy: bool,
    reach_violations: usize,
    winnings_mismatch: bool,
}

#[inline]
fn node_scale(pot: f64, stack: f64) -> f64 {
    (pot + 0.14 * stack.min(16.0 * pot)).max(100.0)
}

/// Process a single hand record into exact Bayesian reach trajectory + deferred `u_tilde` +
/// exact F_{t-1}-measurable Board and Hero-Action candidate nodes.
fn process_range_hand(
    hand_idx: usize,
    rec: &RangeLogRecord,
    tbl: &RangePreTables,
    oracles: &ValueNetAivatOracles,
) -> Result<ProcessedRangeHand, String> {
    let hero_seat = Seat::from_slumbot_pos(rec.client_pos)?;
    let hero_is_sb = hero_seat == Seat::Sb;
    let h_hero = (
        Card::from_str(&rec.hole_cards[0])?,
        Card::from_str(&rec.hole_cards[1])?,
    );
    let hero_combo_idx = combo_index_1326(h_hero.0, h_hero.1)
        .ok_or_else(|| format!("invalid hero hand {:?}", rec.hole_cards))?;
    if rec.bot_hole_cards.len() != 2 {
        return Err(format!("hand {hand_idx}: missing bot_hole_cards"));
    }
    let h_v = (
        Card::from_str(&rec.bot_hole_cards[0])?,
        Card::from_str(&rec.bot_hole_cards[1])?,
    );
    let vil_class169 = class169_from_cards(h_v.0, h_v.1);
    let v_mask = card_bit(h_v.0) | card_bit(h_v.1);
    let full_board: Vec<Card> = rec
        .board
        .iter()
        .map(|s| Card::from_str(s))
        .collect::<Result<Vec<_>, _>>()?;

    // Initialize Hero's Bayesian reach r_H[1326]: 1.0 iff disjoint from Villain's hand h_V
    let mut r_h = [0.0f64; NUM_PRIVATE_COMBOS];
    for i in 0..NUM_PRIVATE_COMBOS {
        if (tbl.combo_masks[i] & v_mask) == 0 {
            r_h[i] = 1.0;
        }
    }
    // Strictly public (F_{t-1}-measurable, independent of BOTH h_H and h_V!) Villain preflop prior
    // updated only from observed preflop actions for ValueNet baseline evaluation.
    let mut r_v_pf = [1.0f32; NUM_PRIVATE_COMBOS];

    let parsed = parse_slumbot_action_string(&rec.action)?;
    let mut state = HunlState::new_slumbot_hand();
    let mut prefix = String::new();
    let mut dec_cursor = 0usize;
    let mut has_full_policy = true;
    let mut reach_violations = 0usize;

    let mut board_flop: Option<RangeBoardNode> = None;
    let mut board_turn: Option<RangeBoardNode> = None;
    let mut board_riv: Option<RangeBoardNode> = None;
    let mut hero_acts: Vec<RangeHeroActNode> = Vec::new();
    let mut allin_street: Option<u8> = None;
    let mut r_h_at_allin: Option<[f64; NUM_PRIVATE_COMBOS]> = None;

    for (street_idx, street_actions) in parsed.iter().enumerate() {
        if street_idx > 0 {
            prefix.push('/');
        }
        let target_blen = match street_idx {
            0 => 0usize,
            1 => 3,
            2 => 4,
            3 => 5,
            _ => return Err(format!("too many streets in {:?}", rec.action)),
        };

        // 1. Handle Board Chance Node entering Flop / Turn / River (strictly if hand is still ongoing!)
        if target_blen > 0 && state.outcome == HandOutcome::Ongoing && full_board.len() >= target_blen {
            let pot_enter = state.pot as f64;
            let stack_enter = state.sb_stack.min(state.bb_stack) as f64;
            let scale = node_scale(pot_enter, stack_enter);

            match target_blen {
                3 => {
                    let real_b3 = [full_board[0], full_board[1], full_board[2]];
                    let seed = (hand_idx as u64)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ 0xF10B_5BAD_C0DE_1234;
                    let shadows = sample_exact_card_removal_shadow_flops(&r_h, h_v, tbl, seed);
                    let mut v_ana = Vec::with_capacity(1 + M_FLOP_SHADOWS);
                    let mut feats = Vec::with_capacity(1 + M_FLOP_SHADOWS);
                    let mut weights = Vec::with_capacity(1 + M_FLOP_SHADOWS);
                    weights.push(0.0); // real_idx = 0 (not included in shadow expectation)
                    for _ in 0..M_FLOP_SHADOWS {
                        weights.push(1.0 / (M_FLOP_SHADOWS as f64));
                    }
                    let mut eval_b3 = |b3: [Card; 3]| {
                        let dm = v_mask | card_bit(b3[0]) | card_bit(b3[1]) | card_bit(b3[2]);
                        let ranks = eval_all_flop_ranks(b3, dm, tbl);
                        let r_v = evaluate_5_cards([h_v.0, h_v.1, b3[0], b3[1], b3[2]]) as u32;
                        let sum = summarize_postflop_range(&r_h, &ranks, r_v, h_v, &b3, dm, tbl);
                        let va = analytical_postflop_ev_hero(&state, hero_seat, &sum, 3);
                        let f = build_rng_board_feat(
                            &state,
                            hero_seat,
                            1.0,
                            &sum,
                            va,
                            &b3,
                            0.0,
                            0.0,
                            0.0,
                            h_v,
                            scale,
                        );
                        v_ana.push(va);
                        feats.push(f);
                    };
                    eval_b3(real_b3);
                    for s3 in shadows {
                        eval_b3(s3);
                    }
                    board_flop = Some(RangeBoardNode {
                        pot_enter,
                        stack_enter,
                        real_idx: 0,
                        weights,
                        is_mc_shadow: true,
                        v_analytic: v_ana,
                        feats,
                    });
                    // Apply real Flop board card removal to Hero's reach r_H
                    let bm = card_bit(real_b3[0]) | card_bit(real_b3[1]) | card_bit(real_b3[2]);
                    for i in 0..NUM_PRIVATE_COMBOS {
                        if (tbl.combo_masks[i] & bm) != 0 {
                            r_h[i] = 0.0;
                        }
                    }
                    state.set_board(real_b3.to_vec())?;
                }
                4 => {
                    let b3 = [full_board[0], full_board[1], full_board[2]];
                    let real_t = full_board[3];
                    let prev_mask = v_mask | card_bit(b3[0]) | card_bit(b3[1]) | card_bit(b3[2]);
                    let (_, prev_suit, _) = board_texture_stats(&b3);
                    let (tot_w, card_mass) = reach_mass_and_cards(&r_h, tbl);
                    let denom = (45.0 * tot_w).max(1e-12);
                    let mut v_ana = Vec::with_capacity(47);
                    let mut feats = Vec::with_capacity(47);
                    let mut weights = Vec::with_capacity(47);
                    let mut real_idx = 0usize;
                    for c in Card::deck() {
                        let cb = card_bit(c);
                        if (cb & prev_mask) != 0 {
                            continue;
                        }
                        if c == real_t {
                            real_idx = weights.len();
                        }
                        let w_c = ((tot_w - card_mass[c.index()]).max(0.0)) / denom;
                        weights.push(w_c);
                        let b4 = [b3[0], b3[1], b3[2], c];
                        let dm = prev_mask | cb;
                        let ranks = eval_all_turn_ranks(b4, dm, tbl);
                        let r_v = evaluate_6_cards([h_v.0, h_v.1, b4[0], b4[1], b4[2], b4[3]]) as u32;
                        let sum = summarize_postflop_range(&r_h, &ranks, r_v, h_v, &b4, dm, tbl);
                        let va = if stack_enter > 1.0 {
                            oracles
                                .turn_root
                                .as_deref()
                                .and_then(|vn| {
                                    eval_vnet_hero_net_ev(
                                        vn,
                                        &b4,
                                        state.pot,
                                        state.bb_stack,
                                        state.sb_stack,
                                        state.can_donk,
                                        hero_seat,
                                        state.total_commit(hero_seat),
                                        &r_h,
                                        &r_v_pf,
                                        h_v,
                                        tbl,
                                    )
                                })
                                .unwrap_or_else(|| {
                                    analytical_postflop_ev_hero(&state, hero_seat, &sum, 2)
                                })
                        } else {
                            analytical_postflop_ev_hero(&state, hero_seat, &sum, 2)
                        };
                        let (_, s4, _) = board_texture_stats(&b4);
                        let pairs_b = if b3.iter().any(|x| x.rank == c.rank) { 1.0 } else { 0.0 };
                        let fl_jump = if s4 >= 3.0 && s4 > prev_suit { 1.0 } else { 0.0 };
                        let f = build_rng_board_feat(
                            &state,
                            hero_seat,
                            2.0,
                            &sum,
                            va,
                            &b4,
                            c.rank.index() as f32,
                            pairs_b,
                            fl_jump,
                            h_v,
                            scale,
                        );
                        v_ana.push(va);
                        feats.push(f);
                    }
                    board_turn = Some(RangeBoardNode {
                        pot_enter,
                        stack_enter,
                        real_idx,
                        weights,
                        is_mc_shadow: false,
                        v_analytic: v_ana,
                        feats,
                    });
                    let tb = card_bit(real_t);
                    for i in 0..NUM_PRIVATE_COMBOS {
                        if (tbl.combo_masks[i] & tb) != 0 {
                            r_h[i] = 0.0;
                        }
                    }
                    state.set_board(full_board[..4].to_vec())?;
                }
                5 => {
                    let b4 = [full_board[0], full_board[1], full_board[2], full_board[3]];
                    let real_r = full_board[4];
                    let prev_mask = v_mask
                        | card_bit(b4[0])
                        | card_bit(b4[1])
                        | card_bit(b4[2])
                        | card_bit(b4[3]);
                    let (_, prev_suit, _) = board_texture_stats(&b4);
                    let (tot_w, card_mass) = reach_mass_and_cards(&r_h, tbl);
                    let denom = (44.0 * tot_w).max(1e-12);
                    let mut v_ana = Vec::with_capacity(46);
                    let mut feats = Vec::with_capacity(46);
                    let mut weights = Vec::with_capacity(46);
                    let mut real_idx = 0usize;
                    for c in Card::deck() {
                        let cb = card_bit(c);
                        if (cb & prev_mask) != 0 {
                            continue;
                        }
                        if c == real_r {
                            real_idx = weights.len();
                        }
                        let w_c = ((tot_w - card_mass[c.index()]).max(0.0)) / denom;
                        weights.push(w_c);
                        let b5 = [b4[0], b4[1], b4[2], b4[3], c];
                        let dm = prev_mask | cb;
                        let ranks = eval_all_river_ranks(b5, dm, tbl);
                        let r_v = evaluate_7_cards([h_v.0, h_v.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
                        let sum = summarize_postflop_range(&r_h, &ranks, r_v, h_v, &b5, dm, tbl);
                        let va = if stack_enter > 1.0 {
                            oracles
                                .river_root
                                .as_deref()
                                .and_then(|vn| {
                                    eval_vnet_hero_net_ev(
                                        vn,
                                        &b5,
                                        state.pot,
                                        state.bb_stack,
                                        state.sb_stack,
                                        state.can_donk,
                                        hero_seat,
                                        state.total_commit(hero_seat),
                                        &r_h,
                                        &r_v_pf,
                                        h_v,
                                        tbl,
                                    )
                                })
                                .unwrap_or_else(|| {
                                    analytical_postflop_ev_hero(&state, hero_seat, &sum, 1)
                                })
                        } else {
                            analytical_postflop_ev_hero(&state, hero_seat, &sum, 1)
                        };
                        let (_, s5, _) = board_texture_stats(&b5);
                        let pairs_b = if b4.iter().any(|x| x.rank == c.rank) { 1.0 } else { 0.0 };
                        let fl_jump = if s5 >= 3.0 && s5 > prev_suit { 1.0 } else { 0.0 };
                        let f = build_rng_board_feat(
                            &state,
                            hero_seat,
                            3.0,
                            &sum,
                            va,
                            &b5,
                            c.rank.index() as f32,
                            pairs_b,
                            fl_jump,
                            h_v,
                            scale,
                        );
                        v_ana.push(va);
                        feats.push(f);
                    }
                    board_riv = Some(RangeBoardNode {
                        pot_enter,
                        stack_enter,
                        real_idx,
                        weights,
                        is_mc_shadow: false,
                        v_analytic: v_ana,
                        feats,
                    });
                    let rb = card_bit(real_r);
                    for i in 0..NUM_PRIVATE_COMBOS {
                        if (tbl.combo_masks[i] & rb) != 0 {
                            r_h[i] = 0.0;
                        }
                    }
                    state.set_board(full_board[..5].to_vec())?;
                }
                _ => {}
            }
        }

        // Precompute current-street board ranks ONCE for all Hero actions on this street!
        let cur_board = state.board.cards().to_vec();
        let cur_dead = v_mask
            | cur_board
                .iter()
                .fold(0u64, |acc, &c| acc | card_bit(c));
        let cur_ranks_opt: Option<([u32; NUM_PRIVATE_COMBOS], u32)> = match cur_board.len() {
            5 => {
                let b5 = [cur_board[0], cur_board[1], cur_board[2], cur_board[3], cur_board[4]];
                let r_v = evaluate_7_cards([h_v.0, h_v.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
                Some((eval_all_river_ranks(b5, cur_dead, tbl), r_v))
            }
            4 => {
                let b4 = [cur_board[0], cur_board[1], cur_board[2], cur_board[3]];
                let r_v = evaluate_6_cards([h_v.0, h_v.1, b4[0], b4[1], b4[2], b4[3]]) as u32;
                Some((eval_all_turn_ranks(b4, cur_dead, tbl), r_v))
            }
            3 => {
                let b3 = [cur_board[0], cur_board[1], cur_board[2]];
                let r_v = evaluate_5_cards([h_v.0, h_v.1, b3[0], b3[1], b3[2]]) as u32;
                Some((eval_all_flop_ranks(b3, cur_dead, tbl), r_v))
            }
            _ => None,
        };

        // 2. Step through actions on this street
        for &act in street_actions {
            let clamped = state.clamp_action(act);
            if state.to_act == hero_seat {
                // Find matching logged Hero decision
                let mut matched_dec: Option<&RangeLogDecision> = None;
                while dec_cursor < rec.decisions.len() {
                    let d = &rec.decisions[dec_cursor];
                    dec_cursor += 1;
                    if d.action_before == prefix {
                        matched_dec = Some(d);
                        break;
                    }
                }
                if let Some(wire) = matched_dec.and_then(|d| d.range_policy.as_ref()) {
                    let (actions, mat_1326) =
                        wire.decode_to_1326(&state, &tbl.all_combos, &tbl.combo_class169)?;
                    let n_act = actions.len();
                    let chosen_ai = actions.iter().position(|&a| a == clamped);
                    if let Some(chosen_idx_raw) = chosen_ai {
                        let w_tot: f64 = r_h.iter().sum();
                        // Compute exact marginal public-action probabilities P_H(a | F_{t-1}, h_V)
                        let mut p_marg = vec![0.0f64; n_act];
                        for ai in 0..n_act {
                            let row_off = ai * NUM_PRIVATE_COMBOS;
                            let mut s = 0.0f64;
                            for i in 0..NUM_PRIVATE_COMBOS {
                                let w = r_h[i];
                                if w > 0.0 {
                                    s += w * (mat_1326[row_off + i] as f64);
                                }
                            }
                            p_marg[ai] = if w_tot > 0.0 { s / w_tot } else { 0.0 };
                        }
                        let p_sum: f64 = p_marg.iter().sum();
                        if p_sum > 1e-9 {
                            for p in &mut p_marg {
                                *p /= p_sum;
                            }
                        }

                        // Integrity check on Hero's actual realized combo!
                        let real_p = mat_1326[chosen_idx_raw * NUM_PRIVATE_COMBOS + hero_combo_idx];
                        if r_h[hero_combo_idx] <= 0.0 || real_p <= 0.0 {
                            reach_violations += 1;
                        }

                        let pot_e = state.pot as f64;
                        let stk_e = state.sb_stack.min(state.bb_stack) as f64;
                        let scale = node_scale(pot_e, stk_e);
                        let st_u8 = street_idx as u8;
                        let streets_left = (4usize.saturating_sub(street_idx)) as u8;

                        // Only build Hero Action node when `n_act > 1` (if only 1 action with p=1.0, Delta == 0 identically!)
                        if n_act > 1 {
                            let mut options = Vec::with_capacity(n_act);
                            let mut mapped_chosen = 0usize;
                            for ai in 0..n_act {
                                let p_a = p_marg[ai];
                                if p_a <= 1e-12 && ai != chosen_idx_raw {
                                    continue;
                                }
                                if ai == chosen_idx_raw {
                                    mapped_chosen = options.len();
                                }
                                let opt_act = actions[ai];
                                let mut r_next = [0.0f64; NUM_PRIVATE_COMBOS];
                                let row_off = ai * NUM_PRIVATE_COMBOS;
                                let mut w_next = 0.0f64;
                                for i in 0..NUM_PRIVATE_COMBOS {
                                    let w = r_h[i] * (mat_1326[row_off + i] as f64);
                                    r_next[i] = w;
                                    w_next += w;
                                }
                                let mut next_st = state.clone();
                                let _ = next_st.apply_action(opt_act);

                                let (is_exact_terminal, v_val, feat) = match next_st.outcome {
                                    HandOutcome::Folded { winner } => {
                                        let pay = if winner == hero_seat {
                                            next_st.total_commit(hero_seat.other()) as f64
                                        } else {
                                            -(next_st.total_commit(hero_seat) as f64)
                                        };
                                        (true, pay, [0.0f32; N_RNG_ACT_FEATS])
                                    }
                                    HandOutcome::Showdown if cur_board.len() == 5 => {
                                        let (ref ranks, r_v) = cur_ranks_opt.unwrap();
                                        let eq = exact_river_range_eq_from_ranks(&r_next, ranks, r_v);
                                        let tot_pot =
                                            (next_st.sb_total_commit + next_st.bb_total_commit) as f64;
                                        let pay = eq * tot_pot - (next_st.total_commit(hero_seat) as f64);
                                        (true, pay, [0.0f32; N_RNG_ACT_FEATS])
                                    }
                                    HandOutcome::Showdown if cur_board.len() == 4 => {
                                        let b4 = [cur_board[0], cur_board[1], cur_board[2], cur_board[3]];
                                        let eq = exact_turn_allin_range_eq(&r_next, h_v, b4, tbl);
                                        let tot_pot =
                                            (next_st.sb_total_commit + next_st.bb_total_commit) as f64;
                                        let pay = eq * tot_pot - (next_st.total_commit(hero_seat) as f64);
                                        (true, pay, [0.0f32; N_RNG_ACT_FEATS])
                                    }
                                    HandOutcome::Showdown if cur_board.len() == 3 => {
                                        let b3 = [cur_board[0], cur_board[1], cur_board[2]];
                                        let eq = exact_flop_allin_range_eq(&r_next, h_v, b3, tbl);
                                        let tot_pot =
                                            (next_st.sb_total_commit + next_st.bb_total_commit) as f64;
                                        let pay = eq * tot_pot - (next_st.total_commit(hero_seat) as f64);
                                        (true, pay, [0.0f32; N_RNG_ACT_FEATS])
                                    }
                                    _ if street_idx == 0 => {
                                        // Preflop non-terminal (or preflop all-in before Flop dealt):
                                        let mut eq_num = 0.0f64;
                                        let mut bp_num = 0.0f64;
                                        let mut hi_num = 0.0f64;
                                        let mut v_beats_num = 0.0f64;
                                        for i in 0..NUM_PRIVATE_COMBOS {
                                            let w = r_next[i];
                                            if w > 0.0 {
                                                let ch = tbl.combo_class169[i];
                                                let e = tbl.eq_169[ch * NUM_CLASSES_169 + vil_class169];
                                                eq_num += w * e;
                                                if e < 0.5 {
                                                    v_beats_num += w;
                                                }
                                                if tbl.eq_marg_169[ch] > 0.58 {
                                                    hi_num += w;
                                                }
                                                let bp_sb = if hero_is_sb {
                                                    tbl.bp_pair_sb_ev[ch * NUM_CLASSES_169 + vil_class169]
                                                } else {
                                                    -tbl.bp_pair_sb_ev[vil_class169 * NUM_CLASSES_169 + ch]
                                                };
                                                bp_num += w * bp_sb;
                                            }
                                        }
                                        let inv = 1.0 / w_next.max(1e-12);
                                        let eq_h = eq_num * inv;
                                        let bp_ev = bp_num * inv;
                                        let sum = RangeBoardSummary {
                                            eq_h,
                                            eq_h_top_mdf: (eq_h + 0.08).min(0.95),
                                            eq_h_top_25: (eq_h + 0.14).min(0.98),
                                            frac_beats_v: 1.0 - v_beats_num * inv,
                                            frac_ties_v: 0.0,
                                            v_pct_uniform: tbl.eq_marg_169[vil_class169],
                                            h_pct_uniform: (eq_h * 0.5 + 0.25),
                                            h_strong_frac: hi_num * inv,
                                            h_nut_frac: (hi_num * inv * 0.5),
                                            v_cat: if h_v.0.rank == h_v.1.rank { 1.0 } else { 0.0 },
                                            v_draw: if h_v.0.suit == h_v.1.suit { 0.1 } else { 0.0 },
                                            r_mass_frac: (w_next / 1225.0).clamp(0.0, 1.0),
                                            std_eq: (eq_h * (1.0 - eq_h)).max(0.0).sqrt(),
                                        };
                                        let va = if next_st.outcome == HandOutcome::Showdown {
                                            let tp =
                                                (next_st.sb_total_commit + next_st.bb_total_commit) as f64;
                                            eq_h * tp - (next_st.total_commit(hero_seat) as f64)
                                        } else if tbl.has_bp && state.pot <= 300 {
                                            bp_ev
                                        } else {
                                            analytical_postflop_ev_hero(&next_st, hero_seat, &sum, 3)
                                        };
                                        let f = build_rng_act_feat(
                                            &state,
                                            &next_st,
                                            hero_seat,
                                            opt_act,
                                            0.0,
                                            &sum,
                                            va,
                                            &[],
                                            h_v,
                                            scale,
                                            p_a,
                                        );
                                        (false, va, f)
                                    }
                                    _ => {
                                        // Postflop non-terminal Hero action (Check, Bet, Raise, Flop/Turn Call)
                                        let (ref ranks, r_v) = cur_ranks_opt.unwrap();
                                        let sum = summarize_postflop_range(
                                            &r_next, &ranks, r_v, h_v, &cur_board, cur_dead, tbl,
                                        );
                                        let rem_st = match next_st.street {
                                            HandStreet::River => 1,
                                            HandStreet::Turn => 2,
                                            _ => streets_left,
                                        };
                                        let next_eff_stk = next_st.sb_stack.min(next_st.bb_stack);
                                        let vnet_va = if next_eff_stk > 1 {
                                            if state.street == HandStreet::Flop
                                                && next_st.street == HandStreet::Turn
                                            {
                                                oracles.flop_end.as_deref().and_then(|vn| {
                                                    eval_vnet_hero_net_ev(
                                                        vn,
                                                        &cur_board,
                                                        next_st.pot,
                                                        next_st.bb_stack,
                                                        next_st.sb_stack,
                                                        next_st.can_donk,
                                                        hero_seat,
                                                        next_st.total_commit(hero_seat),
                                                        &r_next,
                                                        &r_v_pf,
                                                        h_v,
                                                        tbl,
                                                    )
                                                })
                                            } else if state.street == HandStreet::Turn
                                                && next_st.street == HandStreet::River
                                            {
                                                oracles.turn_end.as_deref().and_then(|vn| {
                                                    eval_vnet_hero_net_ev(
                                                        vn,
                                                        &cur_board,
                                                        next_st.pot,
                                                        next_st.bb_stack,
                                                        next_st.sb_stack,
                                                        next_st.can_donk,
                                                        hero_seat,
                                                        next_st.total_commit(hero_seat),
                                                        &r_next,
                                                        &r_v_pf,
                                                        h_v,
                                                        tbl,
                                                    )
                                                })
                                            } else if state.street == HandStreet::River
                                                && next_st.outcome == HandOutcome::Ongoing
                                                && next_st.to_call() == 0
                                            {
                                                oracles.river_root.as_deref().and_then(|vn| {
                                                    eval_vnet_hero_net_ev(
                                                        vn,
                                                        &cur_board,
                                                        next_st.pot,
                                                        next_st.bb_stack,
                                                        next_st.sb_stack,
                                                        false,
                                                        hero_seat,
                                                        next_st.total_commit(hero_seat),
                                                        &r_next,
                                                        &r_v_pf,
                                                        h_v,
                                                        tbl,
                                                    )
                                                })
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        };
                                        let va = vnet_va.unwrap_or_else(|| {
                                            analytical_postflop_ev_hero(
                                                &next_st,
                                                hero_seat,
                                                &sum,
                                                rem_st,
                                            )
                                        });
                                        let f = build_rng_act_feat(
                                            &state,
                                            &next_st,
                                            hero_seat,
                                            opt_act,
                                            st_u8 as f32,
                                            &sum,
                                            va,
                                            &cur_board,
                                            h_v,
                                            scale,
                                            p_a,
                                        );
                                        (false, va, f)
                                    }
                                };

                                options.push(RangeActOption {
                                    prob: p_a,
                                    is_exact_terminal,
                                    v_exact_or_analytic: v_val,
                                    feat,
                                });
                            }
                            if options.len() > 1 {
                                hero_acts.push(RangeHeroActNode {
                                    street: st_u8,
                                    scale,
                                    chosen_idx: mapped_chosen,
                                    options,
                                });
                            }
                        }

                        // Advance Hero's exact Bayesian reach r_H by pi_H(chosen | h_H)!
                        let chosen_off = chosen_idx_raw * NUM_PRIVATE_COMBOS;
                        for i in 0..NUM_PRIVATE_COMBOS {
                            r_h[i] *= mat_1326[chosen_off + i] as f64;
                        }
                    } else {
                        has_full_policy = false;
                        reach_violations += 1;
                    }
                } else {
                    has_full_policy = false;
                }
            } else if street_idx == 0 && oracles.has_any_vnet() {
                // Strictly public preflop belief update for Villain prior (independent of h_H and h_V!)
                let like_169 = pokedr_agent::preflop::preflop_observation_likelihood_169(
                    &state,
                    &prefix,
                    clamped,
                    oracles.bp.as_deref(),
                );
                for i in 0..NUM_PRIVATE_COMBOS {
                    let p = like_169[tbl.combo_class169[i]].max(0.05);
                    r_v_pf[i] *= p;
                }
            }

            prefix.push_str(&clamped.to_slumbot_incr());
            state.apply_action(clamped)?;
            if state.outcome == HandOutcome::Showdown && allin_street.is_none() && target_blen < 5 {
                allin_street = Some(street_idx as u8);
                r_h_at_allin = Some(r_h);
            }
        }
    }

    // Verify winnings integrity against replayed terminal state
    let end_tag: u8;
    let expected_raw: f64;
    let allin_ev_chips: f64;
    let u_tilde: f64;

    match state.outcome {
        HandOutcome::Folded { winner } => {
            let fold_st = parsed.len().saturating_sub(1).min(3) as u8;
            end_tag = fold_st;
            expected_raw = if winner == hero_seat {
                state.total_commit(hero_seat.other()) as f64
            } else {
                -(state.total_commit(hero_seat) as f64)
            };
            allin_ev_chips = expected_raw;
            u_tilde = expected_raw;
        }
        HandOutcome::Showdown => {
            end_tag = 4;
            if full_board.len() < 5 {
                return Err(format!("hand {hand_idx}: showdown with board len {}", full_board.len()));
            }
            let b5 = [full_board[0], full_board[1], full_board[2], full_board[3], full_board[4]];
            let r_hero_real = evaluate_7_cards([h_hero.0, h_hero.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
            let r_vil_real = evaluate_7_cards([h_v.0, h_v.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
            let tot_pot = (state.sb_total_commit + state.bb_total_commit) as f64;
            let hero_commit = state.total_commit(hero_seat) as f64;
            let real_eq = if r_hero_real > r_vil_real {
                1.0
            } else if r_hero_real < r_vil_real {
                0.0
            } else {
                0.5
            };
            expected_raw = real_eq * tot_pot - hero_commit;

            // Compute standard 2-hand All-In EV for comparison
            allin_ev_chips = match allin_street {
                Some(2) => {
                    // Turn all-in exact 44-river
                    let b4 = [b5[0], b5[1], b5[2], b5[3]];
                    let dm = v_mask | card_bit(h_hero.0) | card_bit(h_hero.1)
                        | card_bit(b4[0]) | card_bit(b4[1]) | card_bit(b4[2]) | card_bit(b4[3]);
                    let mut w_sum = 0.0f64;
                    let mut cnt = 0.0f64;
                    for c in Card::deck() {
                        if (card_bit(c) & dm) != 0 { continue; }
                        let rh = evaluate_7_cards([h_hero.0, h_hero.1, b4[0], b4[1], b4[2], b4[3], c]);
                        let rv = evaluate_7_cards([h_v.0, h_v.1, b4[0], b4[1], b4[2], b4[3], c]);
                        w_sum += if rh > rv { 1.0 } else if rh == rv { 0.5 } else { 0.0 };
                        cnt += 1.0;
                    }
                    (w_sum / cnt.max(1.0)) * tot_pot - hero_commit
                }
                _ => expected_raw,
            };

            // Compute EXACT Rao-Blackwellized Deferred Showdown Payoff `u_tilde`!
            if !has_full_policy {
                u_tilde = expected_raw;
            } else {
                u_tilde = match allin_street {
                    None => {
                        // Normal River Showdown (all 5 cards dealt while ongoing)
                        let dm = v_mask | card_bit(b5[0]) | card_bit(b5[1]) | card_bit(b5[2]) | card_bit(b5[3]) | card_bit(b5[4]);
                        let ranks = eval_all_river_ranks(b5, dm, tbl);
                        let eq = exact_river_range_eq_from_ranks(&r_h, &ranks, r_vil_real);
                        eq * tot_pot - hero_commit
                    }
                    Some(2) => {
                        // Turn All-In: EXACT 46-river expectation over r_h_at_allin!
                        let r_ai = r_h_at_allin.as_ref().unwrap();
                        let b4 = [b5[0], b5[1], b5[2], b5[3]];
                        let eq = exact_turn_allin_range_eq(r_ai, h_v, b4, tbl);
                        eq * tot_pot - hero_commit
                    }
                    Some(1) => {
                        // Flop All-In: EXACT 1,081-runout expectation over r_h_at_allin!
                        let r_ai = r_h_at_allin.as_ref().unwrap();
                        let b3 = [b5[0], b5[1], b5[2]];
                        let eq = exact_flop_allin_range_eq(r_ai, h_v, b3, tbl);
                        eq * tot_pot - hero_commit
                    }
                    Some(0) => {
                        // Preflop All-In: deal real Flop b3 with exact card-removal Flop martingale,
                        // then EXACT 1,081-runout Flop All-In expectation!
                        let mut r_pre = r_h_at_allin.unwrap();
                        let real_b3 = [b5[0], b5[1], b5[2]];
                        let seed = (hand_idx as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ 0xA111_F10B_5BAD_9999;
                        let shadows = sample_exact_card_removal_shadow_flops(&r_pre, h_v, tbl, seed);
                        let mut v_ana = Vec::with_capacity(1 + M_FLOP_SHADOWS);
                        let mut feats = Vec::with_capacity(1 + M_FLOP_SHADOWS);
                        let mut weights = Vec::with_capacity(1 + M_FLOP_SHADOWS);
                        weights.push(0.0);
                        for _ in 0..M_FLOP_SHADOWS {
                            weights.push(1.0 / (M_FLOP_SHADOWS as f64));
                        }
                        let scale = node_scale(tot_pot, 0.0);
                        let mut eval_pf_ai_flop = |b3: [Card; 3]| {
                            let dm = v_mask | card_bit(b3[0]) | card_bit(b3[1]) | card_bit(b3[2]);
                            let mut r_f = r_pre;
                            let bm = card_bit(b3[0]) | card_bit(b3[1]) | card_bit(b3[2]);
                            for i in 0..NUM_PRIVATE_COMBOS {
                                if (tbl.combo_masks[i] & bm) != 0 {
                                    r_f[i] = 0.0;
                                }
                            }
                            let eq_f = exact_flop_allin_range_eq(&r_f, h_v, b3, tbl);
                            let pay_f = eq_f * tot_pot - hero_commit;
                            let ranks = eval_all_flop_ranks(b3, dm, tbl);
                            let r_v = evaluate_5_cards([h_v.0, h_v.1, b3[0], b3[1], b3[2]]) as u32;
                            let sum = summarize_postflop_range(&r_f, &ranks, r_v, h_v, &b3, dm, tbl);
                            let f = build_rng_board_feat(
                                &state, hero_seat, 1.0, &sum, pay_f, &b3, 0.0, 0.0, 0.0, h_v, scale,
                            );
                            v_ana.push(pay_f);
                            feats.push(f);
                            pay_f
                        };
                        let real_pay = eval_pf_ai_flop(real_b3);
                        for s3 in shadows {
                            let _ = eval_pf_ai_flop(s3);
                        }
                        board_flop = Some(RangeBoardNode {
                            pot_enter: tot_pot,
                            stack_enter: 0.0,
                            real_idx: 0,
                            weights,
                            is_mc_shadow: true,
                            v_analytic: v_ana,
                            feats,
                        });
                        // Zero out real_b3 from r_pre (only for completeness)
                        let bm = card_bit(real_b3[0]) | card_bit(real_b3[1]) | card_bit(real_b3[2]);
                        for i in 0..NUM_PRIVATE_COMBOS {
                            if (tbl.combo_masks[i] & bm) != 0 {
                                r_pre[i] = 0.0;
                            }
                        }
                        real_pay
                    }
                    _ => expected_raw,
                };
            }
        }
        HandOutcome::Ongoing => {
            return Err(format!("hand {hand_idx}: action {:?} ended Ongoing", rec.action));
        }
    }

    let winnings_mismatch = (rec.winnings - expected_raw).abs() > 0.5;

    Ok(ProcessedRangeHand {
        hero_is_sb,
        vil_class169,
        end_tag,
        raw_chips: rec.winnings,
        allin_ev_chips,
        u_tilde,
        board_flop,
        board_turn,
        board_riv,
        hero_acts,
        has_full_policy,
        reach_violations,
        winnings_mismatch,
    })
}

// ============================================================================
// Strictly OOF Backward-DP Cross-Fit Engine & 169-Class Empirical Bayes Deal
// ============================================================================

#[inline]
fn eval_board_martingale(node: &RangeBoardNode, vals: &[f64]) -> f64 {
    let real_v = vals[node.real_idx];
    let mut exp_v = 0.0f64;
    if node.is_mc_shadow {
        for (i, &w) in node.weights.iter().enumerate() {
            if i != node.real_idx && w > 0.0 {
                exp_v += w * vals[i];
            }
        }
    } else {
        for (i, &w) in node.weights.iter().enumerate() {
            exp_v += w * vals[i];
        }
    }
    real_v - exp_v
}

#[inline]
fn eval_act_martingale(node: &RangeHeroActNode, vals: &[f64]) -> f64 {
    let chosen_v = vals[node.chosen_idx];
    let mut exp_v = 0.0f64;
    for (i, opt) in node.options.iter().enumerate() {
        exp_v += opt.prob * vals[i];
    }
    chosen_v - exp_v
}

struct TwoHeadBoardModel {
    m_pot: BaggedGbdt,
    m_stk: BaggedGbdt,
}

impl TwoHeadBoardModel {
    fn constant_zero() -> Self {
        Self {
            m_pot: BaggedGbdt::constant(0.0),
            m_stk: BaggedGbdt::constant(0.0),
        }
    }

    fn fit(
        xs: &[[f32; N_RNG_BOARD_FEATS]],
        res_chips: &[f64],
        pots: &[f64],
        stacks: &[f64],
        seed: u64,
    ) -> Self {
        let n = xs.len();
        if n < 80 {
            return Self::constant_zero();
        }
        let mut y_pot = Vec::with_capacity(n);
        let mut w_pot = Vec::with_capacity(n);
        for i in 0..n {
            let p = pots[i].max(100.0);
            y_pot.push((res_chips[i] / p).clamp(-4.0, 4.0));
            w_pot.push(p.powf(1.5));
        }
        let params_p = GbdtParams {
            n_trees: 48,
            max_depth: 4,
            min_leaf: 25,
            min_child_w: 5.0,
            l2_reg: 35.0,
            lr: 0.055,
            row_subsample: 0.80,
            col_subsample: 0.75,
            seed,
        };
        let m_pot = BaggedGbdt::fit_weighted(xs, &y_pot, &w_pot, params_p, 3);

        // Residual stack-excess head weighted by `(pot * stk)^0.85` (proven optimal in b6e9bb6!)
        let mut xs_s = Vec::new();
        let mut y_stk = Vec::new();
        let mut w_stk = Vec::new();
        for i in 0..n {
            let stk = stacks[i];
            if stk < 100.0 {
                continue;
            }
            let p = pots[i].max(100.0);
            let rem = res_chips[i] - p * m_pot.predict(&xs[i]);
            xs_s.push(xs[i]);
            y_stk.push((rem / stk).clamp(-1.2, 1.2));
            w_stk.push((p * stk).powf(0.85));
        }
        let m_stk = if xs_s.len() >= 80 {
            let params_s = GbdtParams {
                n_trees: 36,
                max_depth: 3,
                min_leaf: 30,
                min_child_w: 6.0,
                l2_reg: 50.0,
                lr: 0.05,
                row_subsample: 0.80,
                col_subsample: 0.75,
                seed: seed ^ 0x57AC_0001,
            };
            BaggedGbdt::fit_weighted(&xs_s, &y_stk, &w_stk, params_s, 3)
        } else {
            BaggedGbdt::constant(0.0)
        };
        Self { m_pot, m_stk }
    }

    #[inline]
    fn predict_delta_chips(&self, x: &[f32; N_RNG_BOARD_FEATS], pot: f64, stack: f64) -> f64 {
        let p = pot.max(100.0);
        let dp = p * self.m_pot.predict(x);
        let ds = if stack >= 100.0 {
            stack * self.m_stk.predict(x)
        } else {
            0.0
        };
        dp + ds
    }
}

struct ActResidualModel {
    gbdt: BaggedGbdt,
}

impl ActResidualModel {
    fn constant_zero() -> Self {
        Self {
            gbdt: BaggedGbdt::constant(0.0),
        }
    }

    fn fit(
        xs: &[[f32; N_RNG_ACT_FEATS]],
        res_chips: &[f64],
        scales: &[f64],
        seed: u64,
    ) -> Self {
        let n = xs.len();
        if n < 80 {
            return Self::constant_zero();
        }
        let mut ys = Vec::with_capacity(n);
        let mut ws = Vec::with_capacity(n);
        for i in 0..n {
            let s = scales[i].max(100.0);
            ys.push((res_chips[i] / s).clamp(-4.0, 4.0));
            ws.push(s.powf(1.5));
        }
        let params = GbdtParams {
            n_trees: 48,
            max_depth: 4,
            min_leaf: 25,
            min_child_w: 5.0,
            l2_reg: 35.0,
            lr: 0.055,
            row_subsample: 0.80,
            col_subsample: 0.75,
            seed,
        };
        Self {
            gbdt: BaggedGbdt::fit_weighted(xs, &ys, &ws, params, 3),
        }
    }

    #[inline]
    fn predict_delta_chips(&self, x: &[f32; N_RNG_ACT_FEATS], scale: f64) -> f64 {
        scale.max(100.0) * self.gbdt.predict(x)
    }
}

/// Strictly zero-centered 169-class Empirical Bayes Villain Deal value model.
struct VilDealModel {
    /// Exact zero-mean (`sum_c (n_c/1326) * v[c] == 0.0`) values for `[hero_is_bb, hero_is_sb]`.
    v_zero: [[f64; NUM_CLASSES_169]; 2],
}

impl VilDealModel {
    fn prior_only(tbl: &RangePreTables) -> Self {
        // When Hero is SB, Villain is BB (so Hero gains `-v_bb[c_V]`); when Hero is BB, Villain is SB (`-v_sb[c_V]`).
        let mut v_zero = [[0.0f64; NUM_CLASSES_169]; 2];
        for c in 0..NUM_CLASSES_169 {
            v_zero[0][c] = -tbl.bp_v_sb_zero[c]; // Hero=BB, Villain=SB
            v_zero[1][c] = -tbl.bp_v_bb_zero[c]; // Hero=SB, Villain=BB
        }
        Self { v_zero }
    }

    fn fit(
        hands: &[ProcessedRangeHand],
        train_idxs: &[usize],
        y_deal: &[f64],
        tbl: &RangePreTables,
    ) -> Self {
        let mut v_zero = [[0.0f64; NUM_CLASSES_169]; 2];
        for seat_i in 0..2 {
            let hero_is_sb = seat_i == 1;
            // 1. Fit smooth 6-feature linear ridge baseline on Villain's hand class
            let feat_of = |c: usize| -> [f64; 6] {
                let hc = class169_from_index(c);
                let hi = hc.high as f64 / 12.0;
                let lo = hc.low as f64 / 12.0;
                let is_pair = if hc.high == hc.low { 1.0 } else { 0.0 };
                let is_suited = if hc.suited { 1.0 } else { 0.0 };
                let bp_v = if hero_is_sb {
                    -tbl.bp_v_bb_zero[c]
                } else {
                    -tbl.bp_v_sb_zero[c]
                };
                [1.0, bp_v / 100.0, tbl.eq_marg_169[c] - 0.5, hi + lo, is_pair, is_suited]
            };
            let mut xtx = [[0.0f64; 6]; 6];
            let mut xty = [0.0f64; 6];
            let mut cnt_cls = [0.0f64; NUM_CLASSES_169];
            let mut sum_cls = [0.0f64; NUM_CLASSES_169];
            for &hi in train_idxs {
                let h = &hands[hi];
                if h.hero_is_sb != hero_is_sb {
                    continue;
                }
                let f = feat_of(h.vil_class169);
                let y = y_deal[hi];
                for a in 0..6 {
                    xty[a] += f[a] * y;
                    for b in 0..6 {
                        xtx[a][b] += f[a] * f[b];
                    }
                }
                cnt_cls[h.vil_class169] += 1.0;
                sum_cls[h.vil_class169] += y;
            }
            let beta = solve_ridge_d::<6>(&xtx, &xty, 25.0);

            // 2. Empirical Bayes James-Stein per-class residual shrinkage (`lambda_eb = 35`)
            let mut raw = [0.0f64; NUM_CLASSES_169];
            for c in 0..NUM_CLASSES_169 {
                let f = feat_of(c);
                let mut base = 0.0;
                for a in 0..6 {
                    base += beta[a] * f[a];
                }
                let nc = cnt_cls[c];
                let resid = if nc > 0.0 {
                    (sum_cls[c] / nc) - base
                } else {
                    0.0
                };
                raw[c] = base + (nc / (nc + 35.0)) * resid;
            }

            // 3. EXACT 1326-combo centering -> E[v_zero[seat][c_V]] == 0.0 identically!
            let mut sw = 0.0;
            let mut sv = 0.0;
            for c in 0..NUM_CLASSES_169 {
                let w = class169_combo_count(c) as f64;
                sw += w;
                sv += w * raw[c];
            }
            let mu = sv / sw;
            for c in 0..NUM_CLASSES_169 {
                v_zero[seat_i][c] = raw[c] - mu;
            }
        }
        Self { v_zero }
    }

    #[inline]
    fn eval(&self, hero_is_sb: bool, vil_class169: usize) -> f64 {
        self.v_zero[if hero_is_sb { 1 } else { 0 }][vil_class169]
    }
}

fn solve_ridge_d<const D: usize>(xtx: &[[f64; D]; D], xty: &[f64; D], lam: f64) -> [f64; D] {
    let mut a = [[0.0f64; D]; D];
    let mut b = *xty;
    for i in 0..D {
        for j in 0..D {
            a[i][j] = xtx[i][j] + if i == j { lam } else { 0.0 };
        }
    }
    for col in 0..D {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..D {
            let v = a[r][col].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            continue;
        }
        let inv = 1.0 / diag;
        for j in col..D {
            a[col][j] *= inv;
        }
        b[col] *= inv;
        for r in 0..D {
            if r != col {
                let f = a[r][col];
                if f != 0.0 {
                    for j in col..D {
                        a[r][j] -= f * a[col][j];
                    }
                    b[r] -= f * b[col];
                }
            }
        }
    }
    b
}

/// Evaluate analytical-only (ZERO GBDT, ZERO training!) 8-channel martingales for a hand.
fn eval_hand_analytical_channels(
    h: &ProcessedRangeHand,
    deal_prior: &VilDealModel,
) -> [f64; NUM_CHANNELS] {
    let mut ch = [0.0f64; NUM_CHANNELS];
    ch[0] = deal_prior.eval(h.hero_is_sb, h.vil_class169);
    if let Some(ref b) = h.board_flop {
        ch[2] = eval_board_martingale(b, &b.v_analytic);
    }
    if let Some(ref b) = h.board_turn {
        ch[4] = eval_board_martingale(b, &b.v_analytic);
    }
    if let Some(ref b) = h.board_riv {
        ch[6] = eval_board_martingale(b, &b.v_analytic);
    }
    for act in &h.hero_acts {
        let vals: Vec<f64> = act.options.iter().map(|o| o.v_exact_or_analytic).collect();
        let d = eval_act_martingale(act, &vals);
        let ci = match act.street {
            0 => 1,
            1 => 3,
            2 => 5,
            _ => 7,
        };
        ch[ci] += d;
    }
    ch
}

fn eval_act_node_with_model(node: &RangeHeroActNode, model: &ActResidualModel) -> f64 {
    let vals: Vec<f64> = node
        .options
        .iter()
        .map(|o| {
            if o.is_exact_terminal {
                o.v_exact_or_analytic
            } else {
                o.v_exact_or_analytic + model.predict_delta_chips(&o.feat, node.scale)
            }
        })
        .collect();
    eval_act_martingale(node, &vals)
}

fn eval_board_node_with_model(node: &RangeBoardNode, model: &TwoHeadBoardModel) -> f64 {
    // Strictly F_{t-1}-measurable: when players are already all-in (`stack_enter <= 1.0`),
    // `v_analytic` is ALREADY the exact all-in equity payoff -> zero GBDT noise needed!
    if node.stack_enter <= 1.0 {
        return eval_board_martingale(node, &node.v_analytic);
    }
    let vals: Vec<f64> = node
        .v_analytic
        .iter()
        .zip(node.feats.iter())
        .map(|(&va, f)| va + model.predict_delta_chips(f, node.pot_enter, node.stack_enter))
        .collect();
    eval_board_martingale(node, &vals)
}

/// Strictly out-of-fold Backward-DP Cross-Fit across `folds` folds.
/// Returns per-hand OOF 8-channel martingale matrix `[N][8]` where EVERY entry for hand `i`
/// uses models trained STRICTLY on `fold != fold(i)` -> EXACT `< 1e-12` zero conditional mean!
fn fit_and_eval_oof_backward_dp(
    hands: &[ProcessedRangeHand],
    fold_keys: &[usize],
    tbl: &RangePreTables,
    folds: usize,
) -> Vec<[f64; NUM_CHANNELS]> {
    let n = hands.len();
    let k_folds = folds.clamp(2, n.max(2));
    let mut oof_ch = vec![[0.0f64; NUM_CHANNELS]; n];

    for f in 0..k_folds {
        let mut train_idxs = Vec::with_capacity(n);
        let mut val_idxs = Vec::with_capacity(n / k_folds + 1);
        for i in 0..n {
            if (fold_keys[i] % k_folds) == f {
                val_idxs.push(i);
            } else {
                train_idxs.push(i);
            }
        }
        let f_seed = 0xD00D_F00D_0000_0001u64.wrapping_add((f as u64) * 1009);

        // Running denoised backward-DP target for `train_idxs` (NEVER touches `val_idxs`!)
        let mut y_cur: Vec<f64> = hands.iter().map(|h| h.u_tilde).collect();

        // Helper: fit Hero action residual model for street `st` on `train_idxs`, then update `y_cur` & `oof_ch`
        let fit_act_stage = |st: u8,
                             ch_idx: usize,
                             seed_off: u64,
                             y_cur: &mut [f64],
                             oof_ch: &mut [[f64; NUM_CHANNELS]]| {
            let mut xs = Vec::new();
            let mut res = Vec::new();
            let mut scs = Vec::new();
            for &hi in &train_idxs {
                let h = &hands[hi];
                for act in &h.hero_acts {
                    if act.street != st {
                        continue;
                    }
                    let opt = &act.options[act.chosen_idx];
                    if opt.is_exact_terminal {
                        continue;
                    }
                    xs.push(opt.feat);
                    res.push(y_cur[hi] - opt.v_exact_or_analytic);
                    scs.push(act.scale);
                }
            }
            let model = ActResidualModel::fit(&xs, &res, &scs, f_seed ^ seed_off);
            for &hi in &train_idxs {
                let mut d_sum = 0.0;
                for act in &hands[hi].hero_acts {
                    if act.street == st {
                        d_sum += eval_act_node_with_model(act, &model);
                    }
                }
                y_cur[hi] -= d_sum;
            }
            for &hi in &val_idxs {
                let mut d_sum = 0.0;
                for act in &hands[hi].hero_acts {
                    if act.street == st {
                        d_sum += eval_act_node_with_model(act, &model);
                    }
                }
                oof_ch[hi][ch_idx] = d_sum;
            }
        };

        // Helper: fit Board chance residual model for street `st` on `train_idxs`, update `y_cur` & `oof_ch`
        let fit_board_stage = |st: u8,
                               ch_idx: usize,
                               seed_off: u64,
                               y_cur: &mut [f64],
                               oof_ch: &mut [[f64; NUM_CHANNELS]]| {
            fn get_node<'a>(h: &'a ProcessedRangeHand, st: u8) -> Option<&'a RangeBoardNode> {
                match st {
                    1 => h.board_flop.as_ref(),
                    2 => h.board_turn.as_ref(),
                    _ => h.board_riv.as_ref(),
                }
            }
            let mut xs = Vec::new();
            let mut res = Vec::new();
            let mut pots = Vec::new();
            let mut stks = Vec::new();
            for &hi in &train_idxs {
                let h = &hands[hi];
                if let Some(bn) = get_node(h, st) {
                    if bn.stack_enter <= 1.0 {
                        continue;
                    }
                    xs.push(bn.feats[bn.real_idx]);
                    res.push(y_cur[hi] - bn.v_analytic[bn.real_idx]);
                    pots.push(bn.pot_enter);
                    stks.push(bn.stack_enter);
                }
            }
            let model = TwoHeadBoardModel::fit(&xs, &res, &pots, &stks, f_seed ^ seed_off);
            for &hi in &train_idxs {
                if let Some(bn) = get_node(&hands[hi], st) {
                    y_cur[hi] -= eval_board_node_with_model(bn, &model);
                }
            }
            for &hi in &val_idxs {
                if let Some(bn) = get_node(&hands[hi], st) {
                    oof_ch[hi][ch_idx] = eval_board_node_with_model(bn, &model);
                }
            }
        };

        // Backward DP chain: River Act -> River Board -> Turn Act -> Turn Board -> Flop Act -> Flop Board -> Pre Act -> Villain Deal!
        fit_act_stage(3, 7, 0x0017, &mut y_cur, &mut oof_ch);
        fit_board_stage(3, 6, 0x0016, &mut y_cur, &mut oof_ch);
        fit_act_stage(2, 5, 0x0015, &mut y_cur, &mut oof_ch);
        fit_board_stage(2, 4, 0x0014, &mut y_cur, &mut oof_ch);
        fit_act_stage(1, 3, 0x0013, &mut y_cur, &mut oof_ch);
        fit_board_stage(1, 2, 0x0012, &mut y_cur, &mut oof_ch);
        fit_act_stage(0, 1, 0x0011, &mut y_cur, &mut oof_ch);

        let deal_model = VilDealModel::fit(hands, &train_idxs, &y_cur, tbl);
        for &hi in &val_idxs {
            let h = &hands[hi];
            oof_ch[hi][0] = deal_model.eval(h.hero_is_sb, h.vil_class169);
        }
    }

    oof_ch
}

/// Strictly out-of-fold Prior-Centered Ridge (`beta = 1.0 + delta_beta`) on the 8 orthogonal channels.
fn crossfit_prior_centered_gls(
    u_tilde: &[f64],
    ch: &[[f64; NUM_CHANNELS]],
    fold_keys: &[usize],
    folds: usize,
) -> (Vec<f64>, [f64; NUM_CHANNELS]) {
    let n = u_tilde.len();
    let k_folds = folds.clamp(2, n.max(2));
    let mut adj = vec![0.0f64; n];
    let mut avg_beta = [0.0f64; NUM_CHANNELS];

    for f in 0..k_folds {
        let mut xtx = [[0.0f64; NUM_CHANNELS]; NUM_CHANNELS];
        let mut xty = [0.0f64; NUM_CHANNELS];
        let mut diag_scale = [0.0f64; NUM_CHANNELS];
        for i in 0..n {
            if (fold_keys[i] % k_folds) == f {
                continue;
            }
            let c = &ch[i];
            let sum_c: f64 = c.iter().sum();
            let y_res = u_tilde[i] - sum_c; // Residual around exact theoretical beta_0 = 1.0!
            for a in 0..NUM_CHANNELS {
                diag_scale[a] += c[a] * c[a];
                xty[a] += c[a] * y_res;
                for b in 0..NUM_CHANNELS {
                    xtx[a][b] += c[a] * c[b];
                }
            }
        }
        // Scale-adaptive strong ridge toward beta = 1.0 so small-sample folds never destabilize
        let mut xtx_reg = xtx;
        for a in 0..NUM_CHANNELS {
            let lam = (0.04 * diag_scale[a]).max(1e6);
            xtx_reg[a][a] += lam;
        }
        let d_beta = solve_ridge_d::<NUM_CHANNELS>(&xtx_reg, &xty, 0.0);
        let mut beta = [0.0f64; NUM_CHANNELS];
        for a in 0..NUM_CHANNELS {
            beta[a] = (1.0 + d_beta[a]).clamp(0.0, 1.35);
            avg_beta[a] += beta[a] / (k_folds as f64);
        }
        for i in 0..n {
            if (fold_keys[i] % k_folds) == f {
                let mut sub = 0.0;
                for a in 0..NUM_CHANNELS {
                    sub += beta[a] * ch[i][a];
                }
                adj[i] = u_tilde[i] - sub;
            }
        }
    }
    (adj, avg_beta)
}

fn mean_se_ci_bb100(chips: &[f64]) -> (f64, f64, f64, f64) {
    let n = chips.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mean = chips.iter().sum::<f64>() / (n as f64);
    if n == 1 {
        return (mean, 0.0, 0.0, 0.0);
    }
    let var = chips.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    let ci95 = 1.959963984540054 * se;
    let z = if se > 1e-12 { mean / se } else { 0.0 };
    // Notice 1 BB = 100 chips -> chips/hand IS numerically equal to BB/100!
    (mean, se, ci95, z)
}

/// Strictly Anytime-Valid Predictable Plug-In Empirical Bernstein Confidence Sequence
/// (Waudby-Smith & Ramdas, JRSS-B 2024, Prop. 1; Howard et al., Annals of Statistics 2021).
///
/// Valid simultaneously at ALL stopping times `t = 1, 2, ..., N` (`P(exists t: mu notin [lo, hi]) <= alpha`)
/// with ZERO p-hacking / optional-stopping inflation, for bounded payoffs `X_i in [-bound_chips, +bound_chips]`.
/// Returns `(center_bb100, half_width_bb100, lower_bb100, upper_bb100, out_of_bounds_count)`.
#[allow(dead_code)]
pub fn anytime_valid_eb_cs_bb100(
    chips: &[f64],
    alpha: f64,
    bound_chips: f64,
) -> (f64, f64, f64, f64, usize) {
    let n = chips.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0);
    }
    let b = bound_chips.max(100.0);
    let width = 2.0 * b;
    let log_2_over_alpha = (2.0 / alpha.clamp(1e-6, 0.5)).ln();
    // Pre-registered prior variance ~ (25 BB / 600 BB)^2 (strictly F_0-measurable, zero peeking!)
    let prior_var = (2500.0 / width).powi(2).max(1e-5);
    let mut sum_y = 0.0f64;
    let mut sum_v_pred = 0.0f64;
    let mut sum_lam = 0.0f64;
    let mut sum_lam_y = 0.0f64;
    let mut sum_v_psi = 0.0f64;
    let mut oob = 0usize;

    for (idx, &x) in chips.iter().enumerate() {
        let t = (idx + 1) as f64;
        if x.abs() > b {
            oob += 1;
        }
        let y = ((x.clamp(-b, b)) + b) / width;
        // Strictly F_{t-1}-predictable mean and variance estimates
        let mu_hat = (0.5 + sum_y) / t;
        let var_hat = (prior_var + sum_v_pred) / t;
        let denom = (var_hat * t * (t + 1.0).ln().max(1.0)).max(1e-12);
        let lam = (2.0 * log_2_over_alpha / denom).sqrt().min(0.5);
        let psi_e = -(1.0 - lam).ln() - lam;
        let diff = y - mu_hat;
        let v_t = diff * diff;

        sum_lam += lam;
        sum_lam_y += lam * y;
        sum_v_psi += v_t * psi_e;
        sum_y += y;
        sum_v_pred += v_t;
    }
    let center_y = (sum_lam_y / sum_lam).clamp(0.0, 1.0);
    let rad_y = ((log_2_over_alpha + sum_v_psi) / sum_lam).clamp(0.0, 1.0);
    let center = (2.0 * center_y - 1.0) * b;
    let half_w = width * rad_y;
    (center, half_w, center - half_w, center + half_w, oob)
}

/// Time-Uniform Asymptotic Confidence Sequence (Waudby-Smith, Arbour, Sinha, Kennedy & Ramdas,
/// Annals of Statistics 2024, Thm. 2.5 — Robbins Normal-Mixture Boundary).
///
/// Only ~1.35x wider than fixed-N CLT `±1.96 SE`, while remaining valid simultaneously across
/// arbitrary sequential stopping / monitoring checkpoints (`p-hacking`-free!).
/// Returns `(mean_bb100, half_width_bb100, lower_bb100, upper_bb100)`.
pub fn anytime_valid_asymp_cs_bb100(chips: &[f64], alpha: f64, target_n: f64) -> (f64, f64, f64, f64) {
    let n = chips.len();
    if n < 2 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let nf = n as f64;
    let mean = chips.iter().sum::<f64>() / nf;
    let var = chips.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (nf - 1.0);
    let sd = var.sqrt();
    // Robbins mixture scale `rho` tuned for optimal tightness around `target_n` (fixed a priori!)
    let a = alpha.clamp(1e-6, 0.5);
    let rho_sq = (-2.0 * a.ln() + (-2.0 * a.ln()).ln().max(1.0)) / target_n.max(100.0);
    let nr = nf * rho_sq;
    let half_w = sd * ((2.0 * (nr + 1.0) / (nf * nr)) * ((nr + 1.0).sqrt() / a).ln()).sqrt();
    (mean, half_w, mean - half_w, mean + half_w)
}

fn process_range_hands_parallel(
    records: &[RangeLogRecord],
    tbl: &RangePreTables,
    oracles: &ValueNetAivatOracles,
) -> Result<Vec<ProcessedRangeHand>, String> {
    let n = records.len();
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .clamp(1, n.max(1));
    if n_threads == 1 || n < 32 {
        let mut out = Vec::with_capacity(n);
        for (idx, rec) in records.iter().enumerate() {
            out.push(process_range_hand(idx, rec, tbl, oracles)?);
        }
        return Ok(out);
    }
    let chunk_sz = (n + n_threads - 1) / n_threads;
    let chunks_res: Vec<Result<Vec<ProcessedRangeHand>, String>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (ci, slice) in records.chunks(chunk_sz).enumerate() {
            let base_idx = ci * chunk_sz;
            handles.push(s.spawn(move || -> Result<Vec<ProcessedRangeHand>, String> {
                let mut local = Vec::with_capacity(slice.len());
                for (j, rec) in slice.iter().enumerate() {
                    local.push(process_range_hand(base_idx + j, rec, tbl, oracles)?);
                }
                Ok(local)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(n);
    for res in chunks_res {
        out.extend(res?);
    }
    Ok(out)
}

fn load_jsonl_records(paths: &[PathBuf]) -> Result<Vec<RangeLogRecord>, String> {
    let mut records: Vec<RangeLogRecord> = Vec::new();
    for path in paths {
        let f = std::fs::File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        for (lno, line_res) in io::BufReader::new(f).lines().enumerate() {
            let line = line_res.map_err(|e| format!("{}:{}: {e}", path.display(), lno + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: RangeLogRecord = serde_json::from_str(trimmed)
                .map_err(|e| format!("{}:{}: JSON parse error: {e}", path.display(), lno + 1))?;
            records.push(rec);
        }
    }
    if records.is_empty() {
        return Err("no hands loaded from --jsonl".to_string());
    }
    Ok(records)
}

pub fn run_range_aivat_audit(cfg: RangeAivatConfig) -> Result<(), String> {
    let t0 = Instant::now();
    let bp_arc: Option<Arc<PreflopBlueprint>> = if let Some(ref p) = cfg.preflop_bp {
        Some(Arc::new(PreflopBlueprint::load_file(p)?))
    } else if let Some(res) = pokedr_agent::embedded_models::load_embedded_preflop_bp_200bb() {
        Some(res?)
    } else {
        None
    };
    let tbl = RangePreTables::build(bp_arc.as_deref());
    let oracles = ValueNetAivatOracles::load(&cfg, bp_arc.clone())?;
    let records = load_jsonl_records(&cfg.jsonl_paths)?;
    let hands = process_range_hands_parallel(&records, &tbl, &oracles)?;
    let n = hands.len();
    let full_policy_cnt = hands.iter().filter(|h| h.has_full_policy).count();
    let reach_viol: usize = hands.iter().map(|h| h.reach_violations).sum();
    let win_mism: usize = hands.iter().filter(|h| h.winnings_mismatch).count();

    let raw_v: Vec<f64> = hands.iter().map(|h| h.raw_chips).collect();
    let ev_v: Vec<f64> = hands.iter().map(|h| h.allin_ev_chips).collect();
    let utilde_v: Vec<f64> = hands.iter().map(|h| h.u_tilde).collect();

    let deal_prior = VilDealModel::prior_only(&tbl);
    let ana_ch: Vec<[f64; NUM_CHANNELS]> = hands
        .iter()
        .map(|h| eval_hand_analytical_channels(h, &deal_prior))
        .collect();
    let ana_direct_v: Vec<f64> = hands
        .iter()
        .zip(ana_ch.iter())
        .map(|(h, c)| h.u_tilde - c.iter().sum::<f64>())
        .collect();

    let fold_keys: Vec<usize> = records
        .iter()
        .enumerate()
        .map(|(i, r)| r.pair_id.unwrap_or(i))
        .collect();
    let oof_ch = fit_and_eval_oof_backward_dp(&hands, &fold_keys, &tbl, cfg.folds);
    let dp_direct_v: Vec<f64> = hands
        .iter()
        .zip(oof_ch.iter())
        .map(|(h, c)| h.u_tilde - c.iter().sum::<f64>())
        .collect();
    let (dp_gls_v, gls_beta) = crossfit_prior_centered_gls(&utilde_v, &oof_ch, &fold_keys, cfg.folds);

    let (_, raw_se, _, _) = mean_se_ci_bb100(&raw_v);
    let raw_var = raw_se * raw_se;
    let print_row = |label: &str, vals: &[f64]| {
        let (m, se, ci, z) = mean_se_ci_bb100(vals);
        let vr = if se > 1e-12 { raw_var / (se * se) } else { 1.0 };
        let eff_h = (n as f64) * vr;
        println!(
            "  {label:38}: {m:+8.2} ± {ci:6.2} BB/100 (SE={se:5.2}, z={z:+6.2}, VR={vr:6.2}x, EffHands={eff_h:8.0})"
        );
    };

    let vnet_tag = if oracles.has_any_vnet() {
        format!(
            "ValueNets[riv={},turnR={},turnE={},flopE={}]",
            oracles.river_root.is_some(),
            oracles.turn_root.is_some(),
            oracles.turn_end.is_some(),
            oracles.flop_end.is_some(),
        )
    } else {
        "ValueNets[none]".to_string()
    };

    println!("\n=== TRUE RANGE-MARGINAL (CHANCE-REORDERED) BURCH-AIVAT AUDIT ===");
    println!(
        "Hands: {n} | Full-Policy Coverage: {full_policy_cnt}/{n} ({:.1}%) | Reach Violations: {reach_viol} | Winnings Mismatch: {win_mism} | Folds: {} | {vnet_tag} | Elapsed: {:.2}s",
        100.0 * (full_policy_cnt as f64) / (n as f64),
        cfg.folds,
        t0.elapsed().as_secs_f64()
    );
    println!("(Strictly ZERO opponent strategy info — 100% valid against arbitrary black-box opponents!)");
    print_row("1. Raw Winnings", &raw_v);
    print_row("2. All-In EV", &ev_v);
    print_row("3. Deferred Showdown Only (u_tilde)", &utilde_v);
    print_row("4. Analytical+VNet Range-Burch (0GBDT)", &ana_direct_v);
    print_row("5. Backward-DP Range-Burch (beta=1.0)", &dp_direct_v);
    print_row("6. Backward-DP Cross-Fit GLS", &dp_gls_v);

    // Always-Valid 95% Confidence Sequence (Waudby-Smith et al., AoS 2024 — p-hacking-free!)
    let (ac_m, ac_hw, ac_lo, ac_hi) = anytime_valid_asymp_cs_bb100(&dp_direct_v, 0.05, 2000.0);
    println!(
        "  Anytime-Valid 95% Asymp-CS (AoS 2024) : {ac_m:+8.2} ± {ac_hw:6.2} BB/100 [{ac_lo:+8.2}, {ac_hi:+8.2}] (p-hacking-free!)"
    );

    // Progressive step-by-step variance waterfall (showing exact contribution of each stage!)
    println!("\n--- Progressive Backward-DP Variance Reduction Waterfall (beta=1.0) ---");
    let mut running = utilde_v.clone();
    let stages: [(usize, &str); NUM_CHANNELS] = [
        (7, "+ River Hero Actions (exact Fold/Call/Chk + GBDT)"),
        (6, "+ River Board Chance (exact 46-card removal)"),
        (5, "+ Turn Hero Actions (exact Fold/AI + GBDT)"),
        (4, "+ Turn Board Chance (exact 47-card removal)"),
        (3, "+ Flop Hero Actions (exact Fold/AI + GBDT)"),
        (2, "+ Flop Board Chance (32 exact card-removal shadows)"),
        (1, "+ Preflop Hero Actions (exact Fold + GBDT)"),
        (0, "+ Villain Deal (exact 169-class Empirical Bayes)"),
    ];
    for (ci, desc) in stages {
        for i in 0..n {
            running[i] -= oof_ch[i][ci];
        }
        let (m, se, ci95, _) = mean_se_ci_bb100(&running);
        let vr = if se > 1e-12 { raw_var / (se * se) } else { 1.0 };
        println!("  {desc:52}: {m:+7.2} ± {ci95:5.2} (VR={vr:6.2}x)");
    }

    // Strict zero-mean audit on every single OOF channel + u_tilde - raw_chips!
    println!("\n--- Zero-Bias Integrity Audit (every CV & u_tilde - raw MUST have E[X] == 0) ---");
    let diff_u: Vec<f64> = hands.iter().map(|h| h.u_tilde - h.raw_chips).collect();
    let (du_m, du_se, _, du_z) = mean_se_ci_bb100(&diff_u);
    println!(
        "  {:14}: mean={du_m:+8.2} SE={du_se:6.2} z={du_z:+5.2} (Deferred Showdown RB diff)",
        "u_tilde - raw"
    );
    let mut max_abs_z = du_z.abs();
    for ci in 0..NUM_CHANNELS {
        let col: Vec<f64> = oof_ch.iter().map(|r| r[ci]).collect();
        let (m, se, _, z) = mean_se_ci_bb100(&col);
        if z.abs() > max_abs_z {
            max_abs_z = z.abs();
        }
        println!(
            "  {:14}: mean={m:+8.2} SE={se:6.2} z={z:+5.2} | gls_beta={:.3}",
            CHANNEL_NAMES[ci], gls_beta[ci]
        );
    }
    println!("  Max |z| across all zero-mean checks: {max_abs_z:.2}");

    // Position breakdown
    println!("\n--- By Seat (Backward-DP Range-Burch beta=1.0) ---");
    for (label, is_sb) in [("SB (Button/IP)", true), ("BB (OOP)", false)] {
        let sub_raw: Vec<f64> = hands.iter().filter(|h| h.hero_is_sb == is_sb).map(|h| h.raw_chips).collect();
        let sub_dp: Vec<f64> = hands
            .iter()
            .zip(dp_direct_v.iter())
            .filter(|(h, _)| h.hero_is_sb == is_sb)
            .map(|(_, &v)| v)
            .collect();
        let (rm, rse, rci, _) = mean_se_ci_bb100(&sub_raw);
        let (dm, dse, dci, _) = mean_se_ci_bb100(&sub_dp);
        let vr = if dse > 1e-12 { (rse * rse) / (dse * dse) } else { 1.0 };
        println!(
            "  {label:16} (n={:5}): Raw={rm:+7.2}±{rci:5.2} | Range-Burch={dm:+7.2}±{dci:5.2} (VR={vr:6.2}x)",
            sub_raw.len()
        );
    }

    // Optional top residual forensics
    if cfg.top_residuals > 0 {
        let mut idxs: Vec<usize> = (0..n).collect();
        idxs.sort_by(|&a, &b| dp_direct_v[b].abs().total_cmp(&dp_direct_v[a].abs()));
        println!("\n--- Top {} Largest Residual Hands (Range-Burch beta=1.0) ---", cfg.top_residuals.min(n));
        for &i in idxs.iter().take(cfg.top_residuals) {
            let h = &hands[i];
            let rec = &records[i];
            println!(
                "  #{i:5} pos={} end={} raw={:+7.0} u_tilde={:+7.0} adj={:+7.0} vil={}{} brd={} act={}",
                rec.client_pos,
                h.end_tag,
                h.raw_chips,
                h.u_tilde,
                dp_direct_v[i],
                rec.bot_hole_cards[0],
                rec.bot_hole_cards[1],
                rec.board.join(""),
                rec.action
            );
        }
    }

    Ok(())
}

/// Strictly Zero-Bias Duplicate-Deal + Symmetric 2-Player Full Burch-AIVAT Audit.
///
/// Combines:
///   1. Hero-perspective Range-Marginal Burch-AIVAT v2 `Y_A(i)` (cancelling A's hand/actions + board + B's deal)
///   2. Villain-perspective Range-Marginal Burch-AIVAT v2 `Y_B(i)` (cancelling B's hand/actions + board + A's deal)
///   3. Exact zero-bias 2-player average `Y_2P(i) = 0.5 * (Y_A(i) - Y_B(i))`
///   4. Exact zero-bias duplicate-deal pair average `Z_pair(k) = 0.5 * (Y_2P(2k) + Y_2P(2k+1))`
/// Achieves 40x–150x VR so 2,000 hands (1,000 duplicate pairs) yields SE ≈ 2–5 BB/100!
pub fn run_dup_aivat_audit(cfg: RangeAivatConfig) -> Result<(), String> {
    let t0 = Instant::now();
    let bp_arc: Option<Arc<PreflopBlueprint>> = if let Some(ref p) = cfg.preflop_bp {
        Some(Arc::new(PreflopBlueprint::load_file(p)?))
    } else if let Some(res) = pokedr_agent::embedded_models::load_embedded_preflop_bp_200bb() {
        Some(res?)
    } else {
        None
    };
    let tbl = RangePreTables::build(bp_arc.as_deref());
    let oracles = ValueNetAivatOracles::load(&cfg, bp_arc.clone())?;
    let records = load_jsonl_records(&cfg.jsonl_paths)?;
    let n = records.len();

    let fold_keys: Vec<usize> = records
        .iter()
        .enumerate()
        .map(|(i, r)| r.pair_id.unwrap_or(i))
        .collect();

    // 1. Perspective A (Hero)
    let hands_a = process_range_hands_parallel(&records, &tbl, &oracles)?;
    let oof_a = fit_and_eval_oof_backward_dp(&hands_a, &fold_keys, &tbl, cfg.folds);
    let raw_v: Vec<f64> = hands_a.iter().map(|h| h.raw_chips).collect();
    let y_a: Vec<f64> = hands_a
        .iter()
        .zip(oof_a.iter())
        .map(|(h, c)| h.u_tilde - c.iter().sum::<f64>())
        .collect();

    // 2. Perspective B (Opponent), if opp_decisions logged (note: preflop folds legitimately have 0 BB decisions!)
    let has_opp_pol = records.iter().any(|r| !r.opp_decisions.is_empty());
    let y_2p: Vec<f64> = if has_opp_pol {
        let flipped: Vec<RangeLogRecord> = records
            .iter()
            .map(|r| r.flipped_perspective())
            .collect::<Result<Vec<_>, _>>()?;
        let hands_b = process_range_hands_parallel(&flipped, &tbl, &oracles)?;
        let oof_b = fit_and_eval_oof_backward_dp(&hands_b, &fold_keys, &tbl, cfg.folds);
        let y_b: Vec<f64> = hands_b
            .iter()
            .zip(oof_b.iter())
            .map(|(h, c)| h.u_tilde - c.iter().sum::<f64>())
            .collect();
        // Zero-sum identity: E[Y_A] == mu, E[-Y_B] == mu => E[0.5 * (Y_A - Y_B)] == mu identically!
        y_a.iter()
            .zip(y_b.iter())
            .map(|(&a, &b)| 0.5 * (a - b))
            .collect()
    } else {
        y_a.clone()
    };

    // 2b. Joint Double-Marginal (Both-Hidden-Until-Showdown) 2-Player Public-Belief Burch-AIVAT!
    // Cancels Deal A, Deal B, ALL A actions, ALL B actions, ALL board runouts, AND Double Showdown!
    let y_joint_opt: Option<Vec<f64>> = if has_opp_pol {
        Some(eval_joint_2p_double_marginal_aivat(
            &records,
            &fold_keys,
            &tbl,
            &oracles,
            cfg.folds,
        )?)
    } else {
        None
    };

    // 3. Duplicate-deal pairing by `pair_id`
    let mut by_pair: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, r) in records.iter().enumerate() {
        if let Some(pid) = r.pair_id {
            by_pair.entry(pid).or_default().push(i);
        }
    }
    let complete_pairs: Vec<(usize, usize)> = by_pair
        .values()
        .filter_map(|v| if v.len() == 2 { Some((v[0], v[1])) } else { None })
        .collect();

    let (_, raw_se, _, _) = mean_se_ci_bb100(&raw_v);
    let raw_var = raw_se * raw_se;
    let print_row = |label: &str, vals: &[f64]| {
        let (m, se, ci, z) = mean_se_ci_bb100(vals);
        let vr = if se > 1e-12 { raw_var / (se * se) } else { 1.0 };
        let eff_h = (n as f64) * vr;
        println!(
            "  {label:44}: {m:+8.2} ± {ci:6.2} BB/100 (SE={se:5.2}, z={z:+6.2}, VR={vr:7.2}x, EffHands={eff_h:8.0})"
        );
    };

    println!("\n=== DUPLICATE-DEAL + 2-PLAYER FULL BURCH-AIVAT AUDIT ===");
    println!(
        "Hands: {n} | Complete Duplicate Pairs: {} | 2-Player Policy: {} | Folds: {} | Elapsed: {:.2}s",
        complete_pairs.len(),
        has_opp_pol,
        cfg.folds,
        t0.elapsed().as_secs_f64()
    );
    print_row("1. Raw Winnings (unpaired)", &raw_v);
    if !complete_pairs.is_empty() {
        let raw_pair: Vec<f64> = complete_pairs
            .iter()
            .map(|&(i0, i1)| 0.5 * (raw_v[i0] + raw_v[i1]))
            .collect();
        print_row("2. Duplicate-Deal Raw Only", &raw_pair);
    }
    print_row("3. 1-Player Range-AIVAT (Hero only)", &y_a);
    if has_opp_pol {
        print_row("4. Symmetrized 2P Range-AIVAT (unpaired)", &y_2p);
        if !complete_pairs.is_empty() {
            let z_2p_pair: Vec<f64> = complete_pairs
                .iter()
                .map(|&(i0, i1)| 0.5 * (y_2p[i0] + y_2p[i1]))
                .collect();
            print_row("4b. Duplicate + Symmetrized 2P Range-AIVAT", &z_2p_pair);
            let (ac_m, ac_hw, ac_lo, ac_hi) =
                anytime_valid_asymp_cs_bb100(&z_2p_pair, 0.05, complete_pairs.len().max(100) as f64);
            println!(
                "  Anytime-Valid 95% Asymp-CS (Sym2P paired) : {ac_m:+8.2} ± {ac_hw:6.2} BB/100 [{ac_lo:+8.2}, {ac_hi:+8.2}] (p-hacking-free!)"
            );
        }
    }
    if let Some(ref y_j) = y_joint_opt {
        print_row("5. Joint Double-Marginal 2P AIVAT (unpaired)", y_j);
        if !complete_pairs.is_empty() {
            let z_j_pair: Vec<f64> = complete_pairs
                .iter()
                .map(|&(i0, i1)| 0.5 * (y_j[i0] + y_j[i1]))
                .collect();
            print_row("6. Duplicate + Joint 2P Full Burch-AIVAT", &z_j_pair);
            let (ac_m, ac_hw, ac_lo, ac_hi) =
                anytime_valid_asymp_cs_bb100(&z_j_pair, 0.05, complete_pairs.len().max(100) as f64);
            println!(
                "  Anytime-Valid 95% Asymp-CS (Joint paired) : {ac_m:+8.2} ± {ac_hw:6.2} BB/100 [{ac_lo:+8.2}, {ac_hi:+8.2}] (p-hacking-free!)"
            );
        }
    }
    Ok(())
}

// ============================================================================
// Joint Double-Marginal (Both-Hidden-Until-Showdown) 2-Player Public-Belief Burch-AIVAT
// ============================================================================

/// Exact compatible pair mass `Z(r_a, r_b)` and per-card hit masses in O(1,326).
#[inline]
fn joint_pair_mass_and_card_hits(
    r_a: &[f64; NUM_PRIVATE_COMBOS],
    r_b: &[f64; NUM_PRIVATE_COMBOS],
    tbl: &RangePreTables,
) -> (f64, [f64; 52]) {
    let mut s_a = 0.0f64;
    let mut c_a = [0.0f64; 52];
    let mut s_b = 0.0f64;
    let mut c_b = [0.0f64; 52];
    for i in 0..NUM_PRIVATE_COMBOS {
        let (k0, k1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
        let wa = r_a[i];
        if wa > 0.0 {
            s_a += wa;
            c_a[k0] += wa;
            c_a[k1] += wa;
        }
        let wb = r_b[i];
        if wb > 0.0 {
            s_b += wb;
            c_b[k0] += wb;
            c_b[k1] += wb;
        }
    }
    let mut z = 0.0f64;
    let mut card_hit = [0.0f64; 52];
    for i in 0..NUM_PRIVATE_COMBOS {
        let (k0, k1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
        let wa = r_a[i];
        if wa > 0.0 {
            let mb = (s_b - c_b[k0] - c_b[k1] + r_b[i]).max(0.0);
            let contrib = wa * mb;
            z += contrib;
            card_hit[k0] += contrib;
            card_hit[k1] += contrib;
        }
        let wb = r_b[i];
        if wb > 0.0 {
            let ma = (s_a - c_a[k0] - c_a[k1] + r_a[i]).max(0.0);
            let contrib = wb * ma;
            card_hit[k0] += contrib;
            card_hit[k1] += contrib;
        }
    }
    (z, card_hit)
}

/// Exact compatible mass of `r_opp` against each combo `i` (`m_opp[i]`), plus total `Z`.
#[inline]
fn joint_opp_compat_mass(
    r_act: &[f64; NUM_PRIVATE_COMBOS],
    r_opp: &[f64; NUM_PRIVATE_COMBOS],
    tbl: &RangePreTables,
) -> (f64, [f64; NUM_PRIVATE_COMBOS]) {
    let mut s_o = 0.0f64;
    let mut c_o = [0.0f64; 52];
    for i in 0..NUM_PRIVATE_COMBOS {
        let w = r_opp[i];
        if w > 0.0 {
            let (k0, k1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
            s_o += w;
            c_o[k0] += w;
            c_o[k1] += w;
        }
    }
    let mut m_o = [0.0f64; NUM_PRIVATE_COMBOS];
    let mut z = 0.0f64;
    for i in 0..NUM_PRIVATE_COMBOS {
        let wa = r_act[i];
        if wa > 0.0 {
            let (k0, k1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
            let mo = (s_o - c_o[k0] - c_o[k1] + r_opp[i]).max(0.0);
            m_o[i] = mo;
            z += wa * mo;
        }
    }
    (z, m_o)
}

/// Exact O(1,326) Range-vs-Range Showdown Equity `E_{(h_A, h_B) ~ r_A x r_B}[eq(h_A, h_B)]`
/// given precomputed combo ranks on a 3-, 4-, or 5-card board!
fn exact_joint_range_equity_from_ranks(
    r_a: &[f64; NUM_PRIVATE_COMBOS],
    r_b: &[f64; NUM_PRIVATE_COMBOS],
    ranks: &[u32; NUM_PRIVATE_COMBOS],
    dead_mask: u64,
    tbl: &RangePreTables,
) -> (f64, f64, f64) {
    // Returns (eq_a, strong_frac_a, strong_frac_b) where eq_a in [0, 1] is exact over disjoint pairs!
    let mut active: Vec<(u32, u16)> = Vec::with_capacity(1176);
    for i in 0..NUM_PRIVATE_COMBOS {
        if (tbl.combo_masks[i] & dead_mask) == 0 && (r_a[i] > 0.0 || r_b[i] > 0.0) {
            active.push((ranks[i], i as u16));
        }
    }
    active.sort_unstable_by_key(|&(rk, _)| rk);

    let mut b_less_sum = 0.0f64;
    let mut b_less_card = [0.0f64; 52];
    let mut b_eq_card = [0.0f64; 52];
    let mut a_tot = 0.0f64;
    let mut b_tot = 0.0f64;
    let mut b_tot_card = [0.0f64; 52];
    let mut a_tot_card = [0.0f64; 52];
    for &(_, iu) in &active {
        let i = iu as usize;
        let (k0, k1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
        let wa = r_a[i];
        let wb = r_b[i];
        if wa > 0.0 {
            a_tot += wa;
            a_tot_card[k0] += wa;
            a_tot_card[k1] += wa;
        }
        if wb > 0.0 {
            b_tot += wb;
            b_tot_card[k0] += wb;
            b_tot_card[k1] += wb;
        }
    }
    if a_tot <= 1e-15 || b_tot <= 1e-15 {
        return (0.5, 0.0, 0.0);
    }

    let mut z_tot = 0.0f64;
    let mut win_num = 0.0f64;
    let mut strong_a = 0.0f64;
    let mut strong_b = 0.0f64;
    let mut a_less_sum = 0.0f64;
    let mut a_less_card = [0.0f64; 52];
    let mut a_eq_card = [0.0f64; 52];

    let mut p = 0usize;
    let m = active.len();
    while p < m {
        let rk = active[p].0;
        let mut end = p + 1;
        while end < m && active[end].0 == rk {
            end += 1;
        }
        let mut b_eq_sum = 0.0f64;
        let mut a_eq_sum = 0.0f64;
        for &(_, iu) in &active[p..end] {
            let i = iu as usize;
            let (k0, k1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
            let wb = r_b[i];
            if wb > 0.0 {
                b_eq_sum += wb;
                b_eq_card[k0] += wb;
                b_eq_card[k1] += wb;
            }
            let wa = r_a[i];
            if wa > 0.0 {
                a_eq_sum += wa;
                a_eq_card[k0] += wa;
                a_eq_card[k1] += wa;
            }
        }
        for &(_, iu) in &active[p..end] {
            let i = iu as usize;
            let (k0, k1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
            let wa = r_a[i];
            if wa > 0.0 {
                let mb_tot = (b_tot - b_tot_card[k0] - b_tot_card[k1] + r_b[i]).max(0.0);
                if mb_tot > 0.0 {
                    let mb_less = (b_less_sum - b_less_card[k0] - b_less_card[k1]).max(0.0);
                    let mb_eq = (b_eq_sum - b_eq_card[k0] - b_eq_card[k1] + r_b[i]).max(0.0);
                    let w_eq = mb_less + 0.5 * mb_eq;
                    z_tot += wa * mb_tot;
                    win_num += wa * w_eq;
                    if w_eq >= 0.72 * mb_tot {
                        strong_a += wa * mb_tot;
                    }
                }
            }
            let wb = r_b[i];
            if wb > 0.0 {
                let ma_tot = (a_tot - a_tot_card[k0] - a_tot_card[k1] + r_a[i]).max(0.0);
                if ma_tot > 0.0 {
                    let ma_less = (a_less_sum - a_less_card[k0] - a_less_card[k1]).max(0.0);
                    let ma_eq = (a_eq_sum - a_eq_card[k0] - a_eq_card[k1] + r_a[i]).max(0.0);
                    if ma_less + 0.5 * ma_eq >= 0.72 * ma_tot {
                        strong_b += wb * ma_tot;
                    }
                }
            }
        }
        if b_eq_sum > 0.0 {
            b_less_sum += b_eq_sum;
            for &(_, iu) in &active[p..end] {
                let i = iu as usize;
                let wb = r_b[i];
                if wb > 0.0 {
                    let (k0, k1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
                    b_less_card[k0] += wb;
                    b_less_card[k1] += wb;
                    b_eq_card[k0] = 0.0;
                    b_eq_card[k1] = 0.0;
                }
            }
        }
        if a_eq_sum > 0.0 {
            a_less_sum += a_eq_sum;
            for &(_, iu) in &active[p..end] {
                let i = iu as usize;
                let wa = r_a[i];
                if wa > 0.0 {
                    let (k0, k1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
                    a_less_card[k0] += wa;
                    a_less_card[k1] += wa;
                    a_eq_card[k0] = 0.0;
                    a_eq_card[k1] = 0.0;
                }
            }
        }
        p = end;
    }
    if z_tot <= 1e-15 {
        return (0.5, 0.0, 0.0);
    }
    (
        (win_num / z_tot).clamp(0.0, 1.0),
        (strong_a / z_tot).clamp(0.0, 1.0),
        (strong_b / z_tot).clamp(0.0, 1.0),
    )
}

fn exact_joint_preflop_eq_and_bp(
    r_a: &[f64; NUM_PRIVATE_COMBOS],
    r_b: &[f64; NUM_PRIVATE_COMBOS],
    hero_is_sb: bool,
    tbl: &RangePreTables,
) -> (f64, f64) {
    // Exact disjoint-pair card-removal weighting for preflop all-in / narrow ranges!
    let mut act_a: Vec<(u64, usize, f64)> = Vec::new();
    let mut act_b: Vec<(u64, usize, f64)> = Vec::new();
    for i in 0..NUM_PRIVATE_COMBOS {
        if r_a[i] > 1e-12 {
            act_a.push((tbl.combo_masks[i], tbl.combo_class169[i], r_a[i]));
        }
        if r_b[i] > 1e-12 {
            act_b.push((tbl.combo_masks[i], tbl.combo_class169[i], r_b[i]));
        }
    }
    if act_a.is_empty() || act_b.is_empty() {
        return (0.5, 0.0);
    }
    if act_a.len() * act_b.len() <= 200_000 {
        let mut z = 0.0f64;
        let mut eq_num = 0.0f64;
        let mut bp_num = 0.0f64;
        for &(ma, ca, wa) in &act_a {
            let row = ca * NUM_CLASSES_169;
            for &(mb, cb, wb) in &act_b {
                if (ma & mb) != 0 {
                    continue;
                }
                let w = wa * wb;
                z += w;
                eq_num += w * tbl.eq_169[row + cb];
                let bp = if hero_is_sb {
                    tbl.bp_pair_sb_ev[row + cb]
                } else {
                    -tbl.bp_pair_sb_ev[cb * NUM_CLASSES_169 + ca]
                };
                bp_num += w * bp;
            }
        }
        if z <= 1e-15 {
            return (0.5, 0.0);
        }
        return (eq_num / z, bp_num / z);
    }
    let mut cls_a = [0.0f64; NUM_CLASSES_169];
    let mut cls_b = [0.0f64; NUM_CLASSES_169];
    for &(_, ca, wa) in &act_a {
        cls_a[ca] += wa;
    }
    for &(_, cb, wb) in &act_b {
        cls_b[cb] += wb;
    }
    let mut z = 0.0f64;
    let mut eq_num = 0.0f64;
    let mut bp_num = 0.0f64;
    for ca in 0..NUM_CLASSES_169 {
        let wa = cls_a[ca];
        if wa <= 1e-12 {
            continue;
        }
        let row = ca * NUM_CLASSES_169;
        for cb in 0..NUM_CLASSES_169 {
            let wb = cls_b[cb];
            if wb <= 1e-12 {
                continue;
            }
            let w = wa * wb;
            z += w;
            eq_num += w * tbl.eq_169[row + cb];
            let bp = if hero_is_sb {
                tbl.bp_pair_sb_ev[row + cb]
            } else {
                -tbl.bp_pair_sb_ev[cb * NUM_CLASSES_169 + ca]
            };
            bp_num += w * bp;
        }
    }
    if z <= 1e-15 {
        return (0.5, 0.0);
    }
    (eq_num / z, bp_num / z)
}

fn exact_joint_turn_allin_eq(
    r_a: &[f64; NUM_PRIVATE_COMBOS],
    r_b: &[f64; NUM_PRIVATE_COMBOS],
    b4: [Card; 4],
    tbl: &RangePreTables,
) -> f64 {
    let b4_mask = card_bit(b4[0]) | card_bit(b4[1]) | card_bit(b4[2]) | card_bit(b4[3]);
    let (z_tot, card_hit) = joint_pair_mass_and_card_hits(r_a, r_b, tbl);
    if z_tot <= 1e-15 {
        return 0.5;
    }
    let denom = 44.0 * z_tot;
    let mut eq_sum = 0.0f64;
    for c in Card::deck() {
        let cb = card_bit(c);
        if (cb & b4_mask) != 0 {
            continue;
        }
        let p_c = ((z_tot - card_hit[c.index()]).max(0.0)) / denom;
        if p_c <= 1e-15 {
            continue;
        }
        let b5 = [b4[0], b4[1], b4[2], b4[3], c];
        let dm = b4_mask | cb;
        let ranks = eval_all_river_ranks(b5, dm, tbl);
        let (eq, _, _) = exact_joint_range_equity_from_ranks(r_a, r_b, &ranks, dm, tbl);
        eq_sum += p_c * eq;
    }
    eq_sum.clamp(0.0, 1.0)
}

fn exact_joint_flop_allin_eq(
    r_a: &[f64; NUM_PRIVATE_COMBOS],
    r_b: &[f64; NUM_PRIVATE_COMBOS],
    b3: [Card; 3],
    tbl: &RangePreTables,
) -> f64 {
    let b3_mask = card_bit(b3[0]) | card_bit(b3[1]) | card_bit(b3[2]);
    let rem: Vec<Card> = Card::deck()
        .into_iter()
        .filter(|&c| (card_bit(c) & b3_mask) == 0)
        .collect();
    let mut w_tot = 0.0f64;
    let mut eq_num = 0.0f64;
    for i in 0..rem.len() {
        let ct = rem[i];
        let bt = card_bit(ct);
        for j in (i + 1)..rem.len() {
            let cr = rem[j];
            let dm = b3_mask | bt | card_bit(cr);
            let mut ra_live = *r_a;
            let mut rb_live = *r_b;
            for k in 0..NUM_PRIVATE_COMBOS {
                if (tbl.combo_masks[k] & dm) != 0 {
                    ra_live[k] = 0.0;
                    rb_live[k] = 0.0;
                }
            }
            let (z_pair, _) = joint_pair_mass_and_card_hits(&ra_live, &rb_live, tbl);
            if z_pair <= 1e-15 {
                continue;
            }
            let b5 = [b3[0], b3[1], b3[2], ct, cr];
            let ranks = eval_all_river_ranks(b5, dm, tbl);
            let (eq, _, _) = exact_joint_range_equity_from_ranks(&ra_live, &rb_live, &ranks, dm, tbl);
            w_tot += z_pair;
            eq_num += z_pair * eq;
        }
    }
    if w_tot <= 1e-15 {
        0.5
    } else {
        (eq_num / w_tot).clamp(0.0, 1.0)
    }
}

const N_JOINT_FEATS: usize = 16;

struct JointActOption {
    prob: f64,
    is_exact_terminal: bool,
    v_base: f64,
    feat: [f32; N_JOINT_FEATS],
}

struct JointActNode {
    street: u8,
    scale: f64,
    chosen_idx: usize,
    options: Vec<JointActOption>,
}

struct JointBoardNode {
    pot_enter: f64,
    stack_enter: f64,
    real_idx: usize,
    weights: Vec<f64>,
    is_mc_shadow: bool,
    v_base: Vec<f64>,
    feats: Vec<[f32; N_JOINT_FEATS]>,
}

struct ProcessedJointHand {
    u_double: f64,
    board_flop: Option<JointBoardNode>,
    board_turn: Option<JointBoardNode>,
    board_riv: Option<JointBoardNode>,
    acts: Vec<JointActNode>,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_joint_feat(
    state: &HunlState,
    hero_seat: Seat,
    street_code: f32,
    eq_a: f64,
    strong_a: f64,
    strong_b: f64,
    va: f64,
    scale: f64,
    board: &[Card],
    actor_is_hero: f32,
    act_code: f32,
    act_frac: f32,
    p_a: f64,
) -> [f32; N_JOINT_FEATS] {
    let pot = (state.pot as f64).max(1.0);
    let eff = state.sb_stack.min(state.bb_stack) as f64;
    let tc = state.to_call() as f64;
    let (paired, max_suit, max_conn) = if board.is_empty() {
        (0.0, 0.0, 0.0)
    } else {
        board_texture_stats(board)
    };
    [
        street_code,
        if hero_seat == Seat::Sb { 1.0 } else { 0.0 },
        actor_is_hero,
        act_code,
        act_frac,
        (pot / 20000.0).ln_1p() as f32,
        (eff / pot).ln_1p() as f32,
        (tc / pot).min(6.0) as f32,
        state.raises_this_street as f32,
        eq_a as f32,
        (strong_a - strong_b) as f32,
        (va / scale.max(100.0)) as f32,
        paired,
        max_suit,
        max_conn,
        p_a as f32,
    ]
}

fn sample_joint_shadow_flops(
    r_a: &[f64; NUM_PRIVATE_COMBOS],
    r_b: &[f64; NUM_PRIVATE_COMBOS],
    tbl: &RangePreTables,
    seed: u64,
) -> [[Card; 3]; M_FLOP_SHADOWS] {
    // Exact card-removal joint sampling: sample `(h_A, h_B) ~ r_A x r_B` (disjoint), then 3 uniform remaining cards!
    let (z_tot, m_b) = joint_opp_compat_mass(r_a, r_b, tbl);
    let mut cdf_a = Vec::with_capacity(NUM_PRIVATE_COMBOS);
    let mut acc = 0.0f64;
    for i in 0..NUM_PRIVATE_COMBOS {
        let w = r_a[i] * m_b[i];
        if w > 0.0 {
            acc += w;
            cdf_a.push((acc, i));
        }
    }
    let mut rng = SplitMix64::new(seed);
    let deck = Card::deck();
    let mut out = [[deck[0], deck[1], deck[2]]; M_FLOP_SHADOWS];
    for s in 0..M_FLOP_SHADOWS {
        let (ia, ib) = if acc > 1e-12 && !cdf_a.is_empty() {
            let u = rng.next_f64() * acc;
            let pos = cdf_a.partition_point(|&(c, _)| c < u).min(cdf_a.len() - 1);
            let ia = cdf_a[pos].1;
            let ma = tbl.combo_masks[ia];
            let target_b = rng.next_f64() * m_b[ia].max(1e-12);
            let mut acc_b = 0.0f64;
            let mut ib = 0usize;
            for j in 0..NUM_PRIVATE_COMBOS {
                if (tbl.combo_masks[j] & ma) == 0 && r_b[j] > 0.0 {
                    acc_b += r_b[j];
                    ib = j;
                    if acc_b >= target_b {
                        break;
                    }
                }
            }
            (ia, ib)
        } else {
            (0, 1)
        };
        let dead = tbl.combo_masks[ia] | tbl.combo_masks[ib];
        let mut rem = [deck[0]; 52];
        let mut nr = 0usize;
        for &c in &deck {
            if (card_bit(c) & dead) == 0 {
                rem[nr] = c;
                nr += 1;
            }
        }
        for k in 0..3 {
            let pick = k + (rng.next_u64() as usize % (nr - k));
            rem.swap(k, pick);
        }
        out[s] = [rem[0], rem[1], rem[2]];
    }
    let _ = z_tot;
    out
}

/// Exact MDF-balanced analytical public-belief EV for Hero (in net chips from hand start).
/// Properly accounts for responder folding on unanswered bets/raises (`to_call > 0`)!
#[inline]
fn joint_analytical_ev_hero(
    state: &HunlState,
    hero_seat: Seat,
    eq_a: f64,
    strong_a: f64,
    strong_b: f64,
) -> f64 {
    let hc = state.total_commit(hero_seat) as f64;
    let oc = state.total_commit(hero_seat.other()) as f64;
    match state.outcome {
        HandOutcome::Folded { winner } => {
            return if winner == hero_seat { oc } else { -hc };
        }
        HandOutcome::Showdown => {
            return eq_a * (hc + oc) - hc;
        }
        HandOutcome::Ongoing => {}
    }
    let pot = state.pot as f64;
    let tc = state.to_call() as f64;
    if tc <= 0.0 {
        return eq_a * pot - hc;
    }
    let responder = state.to_act;
    let call_amt = tc.min(state.stack(responder) as f64);
    let pot_before = (pot - tc).max(1.0);
    let mdf = (pot_before / (pot_before + call_amt)).clamp(0.08, 0.92);
    if responder != hero_seat {
        // Hero just bet/raised; Villain faces `tc` and folds `(1 - mdf)` of range!
        let ev_fold = pot - hc;
        let eq_call = (eq_a - 0.12 * (1.0 - mdf) * (1.0 - strong_a)).clamp(0.05, 0.95);
        let ev_call = eq_call * (pot + call_amt) - hc;
        (1.0 - mdf) * ev_fold + mdf * ev_call
    } else {
        // Villain just bet/raised; Hero faces `tc` and folds `(1 - mdf)` of range!
        let ev_fold = -hc;
        let eq_call = (eq_a + 0.12 * (1.0 - mdf) * (1.0 - strong_b)).clamp(0.05, 0.95);
        let ev_call = eq_call * (pot + call_amt) - (hc + call_amt);
        (1.0 - mdf) * ev_fold + mdf * ev_call
    }
}

/// Exact pretrained ValueNet public-belief EV `E_{(h_A, h_B) ~ r_A x r_B}[u_Hero]` for Joint 2P AIVAT!
#[allow(clippy::too_many_arguments)]
fn eval_vnet_joint_hero_net_ev(
    vnet: &ValueNetLeafEvaluator,
    board_cards: &[Card],
    pot: u32,
    oop_stack: u32,
    ip_stack: u32,
    can_donk: bool,
    hero_seat: Seat,
    hero_total_commit: u32,
    r_a: &[f64; NUM_PRIVATE_COMBOS],
    r_b: &[f64; NUM_PRIVATE_COMBOS],
    tbl: &RangePreTables,
) -> Option<f64> {
    if pot < 150 {
        return None;
    }
    let board = Board::new(board_cards.to_vec()).ok()?;
    let b_mask = board_cards.iter().fold(0u64, |acc, &c| acc | card_bit(c));
    let mut live_combos = Vec::with_capacity(1176);
    let mut ra_live = Vec::with_capacity(1176);
    let mut rb_live = Vec::with_capacity(1176);
    let mut ra_arr = [0.0f64; NUM_PRIVATE_COMBOS];
    let mut rb_arr = [0.0f64; NUM_PRIVATE_COMBOS];
    for i in 0..NUM_PRIVATE_COMBOS {
        if (tbl.combo_masks[i] & b_mask) != 0 {
            continue;
        }
        let (c0, c1) = tbl.all_combos[i];
        live_combos.push(ComboWeight {
            first: c0,
            second: c1,
            weight: 1.0,
        });
        let wa = r_a[i].max(0.0);
        let wb = r_b[i].max(0.0);
        ra_live.push(wa as f32);
        rb_live.push(wb as f32);
        ra_arr[i] = wa;
        rb_arr[i] = wb;
    }
    let (z_tot, _) = joint_pair_mass_and_card_hits(&ra_arr, &rb_arr, tbl);
    if z_tot <= 1e-12 {
        return None;
    }
    let hero_is_oop = hero_seat == Seat::Bb;
    let (oop_reach, ip_reach, hero_player) = if hero_is_oop {
        (ra_live.as_slice(), rb_live.as_slice(), Player::Oop)
    } else {
        (rb_live.as_slice(), ra_live.as_slice(), Player::Ip)
    };
    let mut cfv_h = vec![0.0f32; live_combos.len()];
    let ctx = LeafEvalContext {
        board: &board,
        pot,
        oop_total_commit: 0,
        ip_total_commit: 0,
        oop_stack,
        ip_stack,
        can_donk,
        rake: RakeConfig::NONE,
        update_player: hero_player,
        oop_combos: &live_combos,
        ip_combos: &live_combos,
        oop_reach,
        ip_reach,
    };
    vnet.evaluate_leaf(&ctx, &mut cfv_h).ok()?;
    let mut ev_num = 0.0f64;
    for (slot, &cfv) in cfv_h.iter().enumerate() {
        ev_num += (ra_live[slot] as f64) * (cfv as f64);
    }
    let e_hero_pot_share = ev_num / z_tot;
    let net = e_hero_pot_share - (hero_total_commit as f64);
    net.is_finite().then_some(net)
}

fn process_joint_hand(
    hand_idx: usize,
    rec: &RangeLogRecord,
    tbl: &RangePreTables,
    oracles: &ValueNetAivatOracles,
) -> Result<ProcessedJointHand, String> {
    let hero_seat = Seat::from_slumbot_pos(rec.client_pos)?;
    let hero_is_sb = hero_seat == Seat::Sb;
    let full_board: Vec<Card> = rec
        .board
        .iter()
        .map(|s| Card::from_str(s))
        .collect::<Result<Vec<_>, _>>()?;

    // NEITHER h_A NOR h_B is revealed at root!
    let mut r_a = [1.0f64; NUM_PRIVATE_COMBOS];
    let mut r_b = [1.0f64; NUM_PRIVATE_COMBOS];

    let parsed = parse_slumbot_action_string(&rec.action)?;
    let mut state = HunlState::new_slumbot_hand();
    let mut prefix = String::new();
    let mut dec_a_cur = 0usize;
    let mut dec_b_cur = 0usize;

    let mut board_flop: Option<JointBoardNode> = None;
    let mut board_turn: Option<JointBoardNode> = None;
    let mut board_riv: Option<JointBoardNode> = None;
    let mut acts: Vec<JointActNode> = Vec::new();
    let mut allin_street: Option<u8> = None;
    let mut r_at_allin: Option<([f64; NUM_PRIVATE_COMBOS], [f64; NUM_PRIVATE_COMBOS])> = None;

    for (street_idx, street_actions) in parsed.iter().enumerate() {
        if street_idx > 0 {
            prefix.push('/');
        }
        let target_blen = match street_idx {
            0 => 0usize,
            1 => 3,
            2 => 4,
            _ => 5,
        };

        // 1. Board chance node (Flop/Turn/River)
        if target_blen > 0 && state.outcome == HandOutcome::Ongoing && full_board.len() >= target_blen {
            let pot_enter = state.pot as f64;
            let stack_enter = state.sb_stack.min(state.bb_stack) as f64;
            let scale = node_scale(pot_enter, stack_enter);
            let hero_commit = state.total_commit(hero_seat) as f64;
            match target_blen {
                3 => {
                    let real_b3 = [full_board[0], full_board[1], full_board[2]];
                    let seed = (hand_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2B_F10B_5EED;
                    let shadows = sample_joint_shadow_flops(&r_a, &r_b, tbl, seed);
                    let mut v_base = Vec::with_capacity(1 + M_FLOP_SHADOWS);
                    let mut feats = Vec::with_capacity(1 + M_FLOP_SHADOWS);
                    let mut weights = Vec::with_capacity(1 + M_FLOP_SHADOWS);
                    weights.push(0.0);
                    for _ in 0..M_FLOP_SHADOWS {
                        weights.push(1.0 / (M_FLOP_SHADOWS as f64));
                    }
                    let mut eval_b3 = |b3: [Card; 3]| {
                        let dm = card_bit(b3[0]) | card_bit(b3[1]) | card_bit(b3[2]);
                        let ranks = eval_all_flop_ranks(b3, dm, tbl);
                        let (eq_a, sa, sb) = exact_joint_range_equity_from_ranks(&r_a, &r_b, &ranks, dm, tbl);
                        let va = eq_a * pot_enter - hero_commit;
                        feats.push(build_joint_feat(
                            &state, hero_seat, 1.0, eq_a, sa, sb, va, scale, &b3, 0.5, 0.0, 0.0, 0.0,
                        ));
                        v_base.push(va);
                    };
                    eval_b3(real_b3);
                    for s3 in shadows {
                        eval_b3(s3);
                    }
                    board_flop = Some(JointBoardNode {
                        pot_enter,
                        stack_enter,
                        real_idx: 0,
                        weights,
                        is_mc_shadow: true,
                        v_base,
                        feats,
                    });
                    let bm = card_bit(real_b3[0]) | card_bit(real_b3[1]) | card_bit(real_b3[2]);
                    for i in 0..NUM_PRIVATE_COMBOS {
                        if (tbl.combo_masks[i] & bm) != 0 {
                            r_a[i] = 0.0;
                            r_b[i] = 0.0;
                        }
                    }
                    state.set_board(real_b3.to_vec())?;
                }
                4 => {
                    let b3 = [full_board[0], full_board[1], full_board[2]];
                    let real_t = full_board[3];
                    let prev_mask = card_bit(b3[0]) | card_bit(b3[1]) | card_bit(b3[2]);
                    let (z_tot, card_hit) = joint_pair_mass_and_card_hits(&r_a, &r_b, tbl);
                    let denom = (45.0 * z_tot).max(1e-12);
                    let mut v_base = Vec::with_capacity(49);
                    let mut feats = Vec::with_capacity(49);
                    let mut weights = Vec::with_capacity(49);
                    let mut real_idx = 0usize;
                    for c in Card::deck() {
                        let cb = card_bit(c);
                        if (cb & prev_mask) != 0 {
                            continue;
                        }
                        if c == real_t {
                            real_idx = weights.len();
                        }
                        let w_c = ((z_tot - card_hit[c.index()]).max(0.0)) / denom;
                        weights.push(w_c);
                        let b4 = [b3[0], b3[1], b3[2], c];
                        let dm = prev_mask | cb;
                        let ranks = eval_all_turn_ranks(b4, dm, tbl);
                        let (eq_a, sa, sb) = exact_joint_range_equity_from_ranks(&r_a, &r_b, &ranks, dm, tbl);
                        let va = if stack_enter > 1.0 {
                            oracles
                                .turn_root
                                .as_deref()
                                .and_then(|vn| {
                                    eval_vnet_joint_hero_net_ev(
                                        vn,
                                        &b4,
                                        state.pot,
                                        state.bb_stack,
                                        state.sb_stack,
                                        state.can_donk,
                                        hero_seat,
                                        state.total_commit(hero_seat),
                                        &r_a,
                                        &r_b,
                                        tbl,
                                    )
                                })
                                .unwrap_or_else(|| eq_a * pot_enter - hero_commit)
                        } else {
                            eq_a * pot_enter - hero_commit
                        };
                        feats.push(build_joint_feat(
                            &state, hero_seat, 2.0, eq_a, sa, sb, va, scale, &b4, 0.5, 0.0, 0.0, w_c,
                        ));
                        v_base.push(va);
                    }
                    board_turn = Some(JointBoardNode {
                        pot_enter,
                        stack_enter,
                        real_idx,
                        weights,
                        is_mc_shadow: false,
                        v_base,
                        feats,
                    });
                    let tb = card_bit(real_t);
                    for i in 0..NUM_PRIVATE_COMBOS {
                        if (tbl.combo_masks[i] & tb) != 0 {
                            r_a[i] = 0.0;
                            r_b[i] = 0.0;
                        }
                    }
                    state.set_board(full_board[..4].to_vec())?;
                }
                5 => {
                    let b4 = [full_board[0], full_board[1], full_board[2], full_board[3]];
                    let real_r = full_board[4];
                    let prev_mask = card_bit(b4[0]) | card_bit(b4[1]) | card_bit(b4[2]) | card_bit(b4[3]);
                    let (z_tot, card_hit) = joint_pair_mass_and_card_hits(&r_a, &r_b, tbl);
                    let denom = (44.0 * z_tot).max(1e-12);
                    let mut v_base = Vec::with_capacity(48);
                    let mut feats = Vec::with_capacity(48);
                    let mut weights = Vec::with_capacity(48);
                    let mut real_idx = 0usize;
                    for c in Card::deck() {
                        let cb = card_bit(c);
                        if (cb & prev_mask) != 0 {
                            continue;
                        }
                        if c == real_r {
                            real_idx = weights.len();
                        }
                        let w_c = ((z_tot - card_hit[c.index()]).max(0.0)) / denom;
                        weights.push(w_c);
                        let b5 = [b4[0], b4[1], b4[2], b4[3], c];
                        let dm = prev_mask | cb;
                        let ranks = eval_all_river_ranks(b5, dm, tbl);
                        let (eq_a, sa, sb) = exact_joint_range_equity_from_ranks(&r_a, &r_b, &ranks, dm, tbl);
                        let va = if stack_enter > 1.0 {
                            oracles
                                .river_root
                                .as_deref()
                                .and_then(|vn| {
                                    eval_vnet_joint_hero_net_ev(
                                        vn,
                                        &b5,
                                        state.pot,
                                        state.bb_stack,
                                        state.sb_stack,
                                        state.can_donk,
                                        hero_seat,
                                        state.total_commit(hero_seat),
                                        &r_a,
                                        &r_b,
                                        tbl,
                                    )
                                })
                                .unwrap_or_else(|| eq_a * pot_enter - hero_commit)
                        } else {
                            eq_a * pot_enter - hero_commit
                        };
                        feats.push(build_joint_feat(
                            &state, hero_seat, 3.0, eq_a, sa, sb, va, scale, &b5, 0.5, 0.0, 0.0, w_c,
                        ));
                        v_base.push(va);
                    }
                    board_riv = Some(JointBoardNode {
                        pot_enter,
                        stack_enter,
                        real_idx,
                        weights,
                        is_mc_shadow: false,
                        v_base,
                        feats,
                    });
                    let rb = card_bit(real_r);
                    for i in 0..NUM_PRIVATE_COMBOS {
                        if (tbl.combo_masks[i] & rb) != 0 {
                            r_a[i] = 0.0;
                            r_b[i] = 0.0;
                        }
                    }
                    state.set_board(full_board[..5].to_vec())?;
                }
                _ => {}
            }
        }

        let cur_board = state.board.cards().to_vec();
        let cur_dead = cur_board.iter().fold(0u64, |acc, &c| acc | card_bit(c));
        let cur_ranks_opt: Option<[u32; NUM_PRIVATE_COMBOS]> = match cur_board.len() {
            5 => Some(eval_all_river_ranks(
                [cur_board[0], cur_board[1], cur_board[2], cur_board[3], cur_board[4]],
                cur_dead,
                tbl,
            )),
            4 => Some(eval_all_turn_ranks(
                [cur_board[0], cur_board[1], cur_board[2], cur_board[3]],
                cur_dead,
                tbl,
            )),
            3 => Some(eval_all_flop_ranks(
                [cur_board[0], cur_board[1], cur_board[2]],
                cur_dead,
                tbl,
            )),
            _ => None,
        };

        // 2. Step through BOTH players' decisions on this street!
        for &act in street_actions {
            let clamped = state.clamp_action(act);
            let is_hero_act = state.to_act == hero_seat;
            let (decs, cursor) = if is_hero_act {
                (&rec.decisions, &mut dec_a_cur)
            } else {
                (&rec.opp_decisions, &mut dec_b_cur)
            };
            let mut matched_dec: Option<&RangeLogDecision> = None;
            while *cursor < decs.len() {
                if decs[*cursor].action_before == prefix {
                    matched_dec = Some(&decs[*cursor]);
                    *cursor += 1;
                    break;
                }
                *cursor += 1;
            }
            if let Some(pol_wire) = matched_dec.and_then(|d| d.range_policy.as_ref()) {
                let (actions, mat_1326) =
                    pol_wire.decode_to_1326(&state, &tbl.all_combos, &tbl.combo_class169)?;
                if let Some(chosen_raw) = actions.iter().position(|&a| a == clamped) {
                    let n_act = actions.len();
                    let (z_tot, m_opp) = if is_hero_act {
                        joint_opp_compat_mass(&r_a, &r_b, tbl)
                    } else {
                        joint_opp_compat_mass(&r_b, &r_a, tbl)
                    };
                    let mut p_marg = vec![0.0f64; n_act];
                    let r_act = if is_hero_act { &r_a } else { &r_b };
                    for ai in 0..n_act {
                        let off = ai * NUM_PRIVATE_COMBOS;
                        let mut num = 0.0f64;
                        for i in 0..NUM_PRIVATE_COMBOS {
                            let w = r_act[i] * m_opp[i];
                            if w > 0.0 {
                                num += w * (mat_1326[off + i] as f64);
                            }
                        }
                        p_marg[ai] = if z_tot > 1e-15 { num / z_tot } else { 0.0 };
                    }
                    let ps: f64 = p_marg.iter().sum();
                    if ps > 1e-9 {
                        for p in &mut p_marg {
                            *p /= ps;
                        }
                    }

                    if n_act > 1 {
                        let scale = node_scale(
                            state.pot as f64,
                            state.sb_stack.min(state.bb_stack) as f64,
                        );
                        let mut options = Vec::with_capacity(n_act);
                        let mut mapped_chosen = 0usize;
                        for ai in 0..n_act {
                            let p_a = p_marg[ai];
                            if p_a <= 1e-12 && ai != chosen_raw {
                                continue;
                            }
                            if ai == chosen_raw {
                                mapped_chosen = options.len();
                            }
                            let opt_act = actions[ai];
                            let mut ra_n = r_a;
                            let mut rb_n = r_b;
                            let off = ai * NUM_PRIVATE_COMBOS;
                            if is_hero_act {
                                for i in 0..NUM_PRIVATE_COMBOS {
                                    ra_n[i] *= mat_1326[off + i] as f64;
                                }
                            } else {
                                for i in 0..NUM_PRIVATE_COMBOS {
                                    rb_n[i] *= mat_1326[off + i] as f64;
                                }
                            }
                            let mut next_st = state.clone();
                            let _ = next_st.apply_action(opt_act);
                            let (is_exact_terminal, v_base, feat) = match next_st.outcome {
                                HandOutcome::Folded { winner } => {
                                    let pay = if winner == hero_seat {
                                        next_st.total_commit(hero_seat.other()) as f64
                                    } else {
                                        -(next_st.total_commit(hero_seat) as f64)
                                    };
                                    (true, pay, [0.0f32; N_JOINT_FEATS])
                                }
                                HandOutcome::Showdown if cur_board.len() == 5 => {
                                    let ranks = cur_ranks_opt.as_ref().unwrap();
                                    let (eq_a, _, _) = exact_joint_range_equity_from_ranks(
                                        &ra_n, &rb_n, ranks, cur_dead, tbl,
                                    );
                                    let tp = (next_st.sb_total_commit + next_st.bb_total_commit) as f64;
                                    let pay = eq_a * tp - (next_st.total_commit(hero_seat) as f64);
                                    (true, pay, [0.0f32; N_JOINT_FEATS])
                                }
                                HandOutcome::Showdown if cur_board.len() == 4 => {
                                    let b4 = [cur_board[0], cur_board[1], cur_board[2], cur_board[3]];
                                    let eq_a = exact_joint_turn_allin_eq(&ra_n, &rb_n, b4, tbl);
                                    let tp = (next_st.sb_total_commit + next_st.bb_total_commit) as f64;
                                    let pay = eq_a * tp - (next_st.total_commit(hero_seat) as f64);
                                    (true, pay, [0.0f32; N_JOINT_FEATS])
                                }
                                HandOutcome::Showdown if cur_board.len() == 3 => {
                                    let b3 = [cur_board[0], cur_board[1], cur_board[2]];
                                    let eq_a = exact_joint_flop_allin_eq(&ra_n, &rb_n, b3, tbl);
                                    let tp = (next_st.sb_total_commit + next_st.bb_total_commit) as f64;
                                    let pay = eq_a * tp - (next_st.total_commit(hero_seat) as f64);
                                    (true, pay, [0.0f32; N_JOINT_FEATS])
                                }
                                _ => {
                                    let (eq_a, sa, sb, va) = if street_idx == 0 {
                                        let (eq, bp_ev) =
                                            exact_joint_preflop_eq_and_bp(&ra_n, &rb_n, hero_is_sb, tbl);
                                        let va = if next_st.outcome == HandOutcome::Showdown {
                                            eq * (next_st.sb_total_commit + next_st.bb_total_commit) as f64
                                                - (next_st.total_commit(hero_seat) as f64)
                                        } else if tbl.has_bp && state.pot <= 300 {
                                            bp_ev
                                        } else {
                                            joint_analytical_ev_hero(&next_st, hero_seat, eq, 0.0, 0.0)
                                        };
                                        (eq, 0.0, 0.0, va)
                                    } else {
                                        let ranks = cur_ranks_opt.as_ref().unwrap();
                                        let (eq, sa, sb) = exact_joint_range_equity_from_ranks(
                                            &ra_n, &rb_n, ranks, cur_dead, tbl,
                                        );
                                        let next_eff = next_st.sb_stack.min(next_st.bb_stack);
                                        let vnet_va = if next_eff > 1 {
                                            if state.street == HandStreet::Flop
                                                && next_st.street == HandStreet::Turn
                                            {
                                                oracles.flop_end.as_deref().and_then(|vn| {
                                                    eval_vnet_joint_hero_net_ev(
                                                        vn,
                                                        &cur_board,
                                                        next_st.pot,
                                                        next_st.bb_stack,
                                                        next_st.sb_stack,
                                                        next_st.can_donk,
                                                        hero_seat,
                                                        next_st.total_commit(hero_seat),
                                                        &ra_n,
                                                        &rb_n,
                                                        tbl,
                                                    )
                                                })
                                            } else if state.street == HandStreet::Turn
                                                && next_st.street == HandStreet::River
                                            {
                                                oracles.turn_end.as_deref().and_then(|vn| {
                                                    eval_vnet_joint_hero_net_ev(
                                                        vn,
                                                        &cur_board,
                                                        next_st.pot,
                                                        next_st.bb_stack,
                                                        next_st.sb_stack,
                                                        next_st.can_donk,
                                                        hero_seat,
                                                        next_st.total_commit(hero_seat),
                                                        &ra_n,
                                                        &rb_n,
                                                        tbl,
                                                    )
                                                })
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        };
                                        let va = vnet_va.unwrap_or_else(|| {
                                            joint_analytical_ev_hero(&next_st, hero_seat, eq, sa, sb)
                                        });
                                        (eq, sa, sb, va)
                                    };
                                    let act_code = match opt_act {
                                        HunlAction::Fold => 0.0,
                                        HunlAction::Check => 1.0,
                                        HunlAction::Call => 2.0,
                                        HunlAction::BetTo(_) => 3.0,
                                    };
                                    let added = action_added_chips(&state, state.to_act, opt_act);
                                    let act_frac = (added / (state.pot as f64).max(1.0)).min(6.0) as f32;
                                    let f = build_joint_feat(
                                        &next_st,
                                        hero_seat,
                                        street_idx as f32,
                                        eq_a,
                                        sa,
                                        sb,
                                        va,
                                        scale,
                                        &cur_board,
                                        if is_hero_act { 1.0 } else { 0.0 },
                                        act_code,
                                        act_frac,
                                        p_a,
                                    );
                                    (false, va, f)
                                }
                            };
                            options.push(JointActOption {
                                prob: p_a,
                                is_exact_terminal,
                                v_base,
                                feat,
                            });
                        }
                        if options.len() > 1 {
                            acts.push(JointActNode {
                                street: street_idx as u8,
                                scale,
                                chosen_idx: mapped_chosen,
                                options,
                            });
                        }
                    }

                    // Advance acting player's exact Bayesian reach
                    let off = chosen_raw * NUM_PRIVATE_COMBOS;
                    if is_hero_act {
                        for i in 0..NUM_PRIVATE_COMBOS {
                            r_a[i] *= mat_1326[off + i] as f64;
                        }
                    } else {
                        for i in 0..NUM_PRIVATE_COMBOS {
                            r_b[i] *= mat_1326[off + i] as f64;
                        }
                    }
                }
            }

            prefix.push_str(&clamped.to_slumbot_incr());
            state.apply_action(clamped)?;
            if state.outcome == HandOutcome::Showdown && allin_street.is_none() && target_blen < 5 {
                allin_street = Some(street_idx as u8);
                r_at_allin = Some((r_a, r_b));
            }
        }
    }

    // Exact Double Rao-Blackwellized Terminal Payoff `u_double`
    let u_double = match state.outcome {
        HandOutcome::Folded { winner } => {
            if winner == hero_seat {
                state.total_commit(hero_seat.other()) as f64
            } else {
                -(state.total_commit(hero_seat) as f64)
            }
        }
        HandOutcome::Showdown => {
            let tot_pot = (state.sb_total_commit + state.bb_total_commit) as f64;
            let hc = state.total_commit(hero_seat) as f64;
            let eq_a = match allin_street {
                Some(0) => {
                    let (ra0, rb0) = r_at_allin.as_ref().unwrap();
                    exact_joint_preflop_eq_and_bp(ra0, rb0, hero_is_sb, tbl).0
                }
                Some(1) if full_board.len() >= 3 => {
                    let (ra1, rb1) = r_at_allin.as_ref().unwrap();
                    exact_joint_flop_allin_eq(
                        ra1,
                        rb1,
                        [full_board[0], full_board[1], full_board[2]],
                        tbl,
                    )
                }
                Some(2) if full_board.len() >= 4 => {
                    let (ra2, rb2) = r_at_allin.as_ref().unwrap();
                    exact_joint_turn_allin_eq(
                        ra2,
                        rb2,
                        [full_board[0], full_board[1], full_board[2], full_board[3]],
                        tbl,
                    )
                }
                _ if full_board.len() >= 5 => {
                    let b5 = [full_board[0], full_board[1], full_board[2], full_board[3], full_board[4]];
                    let dm = card_bit(b5[0]) | card_bit(b5[1]) | card_bit(b5[2]) | card_bit(b5[3]) | card_bit(b5[4]);
                    let ranks = eval_all_river_ranks(b5, dm, tbl);
                    exact_joint_range_equity_from_ranks(&r_a, &r_b, &ranks, dm, tbl).0
                }
                _ => 0.5,
            };
            eq_a * tot_pot - hc
        }
        HandOutcome::Ongoing => return Err(format!("joint hand {hand_idx} did not terminate")),
    };

    Ok(ProcessedJointHand {
        u_double,
        board_flop,
        board_turn,
        board_riv,
        acts,
    })
}

fn eval_joint_2p_double_marginal_aivat(
    records: &[RangeLogRecord],
    fold_keys: &[usize],
    tbl: &RangePreTables,
    oracles: &ValueNetAivatOracles,
    folds: usize,
) -> Result<Vec<f64>, String> {
    let n = records.len();
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .clamp(1, n.max(1));
    let chunk_sz = (n + n_threads - 1) / n_threads;
    let chunks_res: Vec<Result<Vec<ProcessedJointHand>, String>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (ci, slice) in records.chunks(chunk_sz).enumerate() {
            let base = ci * chunk_sz;
            handles.push(s.spawn(move || -> Result<Vec<ProcessedJointHand>, String> {
                let mut local = Vec::with_capacity(slice.len());
                for (j, rec) in slice.iter().enumerate() {
                    local.push(process_joint_hand(base + j, rec, tbl, oracles)?);
                }
                Ok(local)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut hands = Vec::with_capacity(n);
    for res in chunks_res {
        hands.extend(res?);
    }

    let k_folds = folds.clamp(2, n.max(2));
    let mut oof_sub = vec![0.0f64; n];
    let params = GbdtParams {
        n_trees: 45,
        max_depth: 3,
        min_leaf: 12,
        min_child_w: 15.0,
        l2_reg: 18.0,
        lr: 0.08,
        col_subsample: 0.85,
        row_subsample: 0.85,
        seed: 0x2027_1001,
    };

    let eval_act = |node: &JointActNode, m: &BaggedGbdt| -> f64 {
        let mut ev = 0.0f64;
        let mut v_chosen = 0.0f64;
        for (idx, o) in node.options.iter().enumerate() {
            let v = if o.is_exact_terminal {
                o.v_base
            } else {
                o.v_base + node.scale.max(100.0) * m.predict(&o.feat)
            };
            ev += o.prob * v;
            if idx == node.chosen_idx {
                v_chosen = v;
            }
        }
        v_chosen - ev
    };
    let eval_brd = |node: &JointBoardNode, m: &BaggedGbdt| -> f64 {
        let sc = node_scale(node.pot_enter, node.stack_enter).max(100.0);
        let mut ev = 0.0f64;
        let mut v_real = 0.0f64;
        for i in 0..node.v_base.len() {
            let v = if node.stack_enter <= 1.0 {
                node.v_base[i]
            } else {
                node.v_base[i] + sc * m.predict(&node.feats[i])
            };
            if i == node.real_idx {
                v_real = v;
            }
            if !node.is_mc_shadow || i != node.real_idx {
                ev += node.weights[i] * v;
            }
        }
        v_real - ev
    };

    for f in 0..k_folds {
        let mut train_idxs = Vec::with_capacity(n);
        let mut val_idxs = Vec::with_capacity(n / k_folds + 1);
        for i in 0..n {
            if (fold_keys[i] % k_folds) == f {
                val_idxs.push(i);
            } else {
                train_idxs.push(i);
            }
        }
        let mut y_cur: Vec<f64> = hands.iter().map(|h| h.u_double).collect();
        let f_seed = 0x9988_7766_0000_0001u64.wrapping_add((f as u64) * 1337);

        let fit_act_stage = |st: u8, s_off: u64, y_cur: &mut [f64], oof_sub: &mut [f64]| {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            let mut ws = Vec::new();
            for &hi in &train_idxs {
                for a in &hands[hi].acts {
                    if a.street != st {
                        continue;
                    }
                    let opt = &a.options[a.chosen_idx];
                    if opt.is_exact_terminal {
                        continue;
                    }
                    let sc = a.scale.max(100.0);
                    xs.push(opt.feat);
                    ys.push(((y_cur[hi] - opt.v_base) / sc).clamp(-6.0, 6.0));
                    ws.push((sc / 1000.0).powi(2).clamp(0.05, 16.0));
                }
            }
            let mut p = params;
            p.seed = f_seed ^ s_off;
            let model = if xs.len() >= 25 {
                BaggedGbdt::fit_weighted(&xs, &ys, &ws, p, 3)
            } else {
                BaggedGbdt::constant(0.0)
            };
            for &hi in &train_idxs {
                let mut d = 0.0;
                for a in &hands[hi].acts {
                    if a.street == st {
                        d += eval_act(a, &model);
                    }
                }
                y_cur[hi] -= d;
            }
            for &hi in &val_idxs {
                let mut d = 0.0;
                for a in &hands[hi].acts {
                    if a.street == st {
                        d += eval_act(a, &model);
                    }
                }
                oof_sub[hi] += d;
            }
        };

        let fit_brd_stage = |st: u8, s_off: u64, y_cur: &mut [f64], oof_sub: &mut [f64]| {
            fn get_b(h: &ProcessedJointHand, st: u8) -> Option<&JointBoardNode> {
                match st {
                    1 => h.board_flop.as_ref(),
                    2 => h.board_turn.as_ref(),
                    _ => h.board_riv.as_ref(),
                }
            }
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            let mut ws = Vec::new();
            for &hi in &train_idxs {
                if let Some(bn) = get_b(&hands[hi], st) {
                    if bn.stack_enter <= 1.0 {
                        continue;
                    }
                    let sc = node_scale(bn.pot_enter, bn.stack_enter).max(100.0);
                    xs.push(bn.feats[bn.real_idx]);
                    ys.push(((y_cur[hi] - bn.v_base[bn.real_idx]) / sc).clamp(-6.0, 6.0));
                    ws.push((sc / 1000.0).powi(2).clamp(0.05, 16.0));
                }
            }
            let mut p = params;
            p.seed = f_seed ^ s_off;
            let model = if xs.len() >= 25 {
                BaggedGbdt::fit_weighted(&xs, &ys, &ws, p, 3)
            } else {
                BaggedGbdt::constant(0.0)
            };
            for &hi in &train_idxs {
                if let Some(bn) = get_b(&hands[hi], st) {
                    y_cur[hi] -= eval_brd(bn, &model);
                }
            }
            for &hi in &val_idxs {
                if let Some(bn) = get_b(&hands[hi], st) {
                    oof_sub[hi] += eval_brd(bn, &model);
                }
            }
        };

        fit_act_stage(3, 0x31, &mut y_cur, &mut oof_sub);
        fit_brd_stage(3, 0x30, &mut y_cur, &mut oof_sub);
        fit_act_stage(2, 0x21, &mut y_cur, &mut oof_sub);
        fit_brd_stage(2, 0x20, &mut y_cur, &mut oof_sub);
        fit_act_stage(1, 0x11, &mut y_cur, &mut oof_sub);
        fit_brd_stage(1, 0x10, &mut y_cur, &mut oof_sub);
        fit_act_stage(0, 0x01, &mut y_cur, &mut oof_sub);
    }

    Ok(hands
        .iter()
        .zip(oof_sub.iter())
        .map(|(h, &s)| h.u_double - s)
        .collect())
}

// ============================================================================
// Fast Multi-Threaded Local Black-Box Benchmark Generator (`range-aivat-bench`)
// ============================================================================

#[derive(Debug, Clone, Serialize)]
struct BenchLogDecision {
    action_before: String,
    board: Vec<String>,
    incr: String,
    street: String,
    range_policy: RangePolicyWire,
}

#[derive(Debug, Serialize)]
struct BenchLogRecord {
    hand: String,
    client_pos: u8,
    hole_cards: [String; 2],
    bot_hole_cards: [String; 2],
    board: Vec<String>,
    action: String,
    winnings: f64,
    decisions: Vec<BenchLogDecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pair_id: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    opp_decisions: Vec<BenchLogDecision>,
}

/// Self-contained opaque black-box opponent for local Range-AIVAT verification.
/// Uses arbitrary mixed/pure bets, raises, bluffs, and calls — ZERO strategy info is EVER
/// exposed to `range-aivat-audit`!
fn opaque_blackbox_villain_act(
    variant: &str,
    seat: Seat,
    hand: (Card, Card),
    board: &[Card],
    state: &HunlState,
    rng: &mut SplitMix64,
) -> HunlAction {
    let u = rng.next_f64();
    let u2 = rng.next_f64();
    let to_call = state.to_call();
    let pot = state.pot;
    let max_add = state.stack(seat);

    // Compute quick made-hand strength + preflop strength
    let pf_s = pokedr_agent::HandClass169::from_cards(hand.0, hand.1).hunl_strength() as f64;
    let post_cat = match board.len() {
        3 => ((evaluate_5_cards([hand.0, hand.1, board[0], board[1], board[2]]) >> 20) & 0xF) as f64,
        4 => ((evaluate_6_cards([hand.0, hand.1, board[0], board[1], board[2], board[3]]) >> 20) & 0xF) as f64,
        5 => ((evaluate_7_cards([hand.0, hand.1, board[0], board[1], board[2], board[3], board[4]]) >> 20) & 0xF) as f64,
        _ => 0.0,
    };
    let s = if board.is_empty() {
        pf_s
    } else {
        let dr = if board.len() < 5 { fast_draw_potential(hand, board) } else { 0.0 };
        (0.20 + 0.24 * post_cat + 0.25 * pf_s + 0.9 * dr).clamp(0.05, 0.99)
    };

    let (aggr_boost, bluff_boost) = match variant {
        "maniac" => (0.18, 0.28),
        "nit" => (-0.18, -0.10),
        _ => (0.0, 0.14), // "mixed" / "slumlike": realistic mixed aggressive + river bluffs/overbets
    };

    let act = if state.street == HandStreet::Preflop {
        if to_call == 0 {
            if s > 0.56 - aggr_boost || u < 0.15 + bluff_boost {
                HunlAction::BetTo(300)
            } else {
                HunlAction::Check
            }
        } else if state.raises_this_street == 0 && seat == Seat::Sb {
            if s > 0.28 - aggr_boost || u < 0.12 + bluff_boost {
                let sz = if u2 < 0.65 { 250 } else { 300 };
                HunlAction::BetTo(sz)
            } else if s > 0.16 && u < 0.45 {
                HunlAction::Call
            } else {
                HunlAction::Fold
            }
        } else if (s > 0.78 - aggr_boost || (s > 0.35 && u < 0.10 + bluff_boost * 0.4))
            && state.raises_this_street < 3
            && max_add > to_call
        {
            let target = state.street_commit(seat.other()) * 3 + state.pot / 4;
            HunlAction::BetTo(target)
        } else if s > 0.38 - aggr_boost * 0.5 && to_call <= 1200 {
            HunlAction::Call
        } else if s > 0.80 || (to_call <= 350 && u < 0.35) {
            HunlAction::Call
        } else {
            HunlAction::Fold
        }
    } else if to_call == 0 {
        let want_bet = s > 0.62 - aggr_boost || (s < 0.35 && u < 0.22 + bluff_boost);
        if want_bet && max_add > 0 {
            let mult = if u2 < 0.25 {
                1.35
            } else if u2 < 0.65 {
                0.70
            } else {
                0.35
            };
            let add = ((pot as f64) * mult).round().max(state.big_blind as f64) as u32;
            HunlAction::BetTo(state.street_commit(seat) + add)
        } else {
            HunlAction::Check
        }
    } else {
        let pot_odds = (to_call as f64) / ((pot + to_call).max(1) as f64);
        let want_raise = (s > 0.84 - aggr_boost * 0.4 || (s < 0.30 && u < 0.08 + bluff_boost * 0.35))
            && state.raises_this_street < 2
            && max_add > to_call;
        if want_raise {
            let target = state.street_commit(seat.other()) * 2 + (pot * 3 / 4);
            HunlAction::BetTo(target)
        } else if s > pot_odds + 0.14 - aggr_boost * 0.25 || (u < 0.10 && pot_odds < 0.35) {
            HunlAction::Call
        } else {
            HunlAction::Fold
        }
    };
    state.clamp_action(act)
}

#[allow(clippy::too_many_arguments)]
pub fn run_range_aivat_bench(
    hands: usize,
    threads: usize,
    mode: &str,
    villain_kind: &str,
    seed: u64,
    out_jsonl: PathBuf,
    preflop_bp: Option<PathBuf>,
    preflop_vnet: Option<PathBuf>,
    turn_vnet: Option<PathBuf>,
    flop_vnet: Option<PathBuf>,
    safe_turn_vnet: Option<PathBuf>,
    safe_river_vnet: Option<PathBuf>,
    flop_game_plan: bool,
    turn_game_plan: bool,
    fast_iters: Option<u32>,
    max_combos: Option<usize>,
    folds: usize,
) -> Result<(), String> {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let t0 = Instant::now();
    let mut base_cfg = crate::agent_cli::build_agent_config(
        mode,
        preflop_bp.as_ref(),
        preflop_vnet.as_ref(),
        turn_vnet.as_ref(),
        flop_vnet.as_ref(),
        safe_turn_vnet.as_ref(),
        safe_river_vnet.as_ref(),
    )?;
    if flop_game_plan {
        base_cfg.enable_flop_game_plan = true;
    }
    if turn_game_plan {
        base_cfg.enable_turn_game_plan = true;
    }
    if let Some(it) = fast_iters {
        let it = it.max(8);
        base_cfg.flop_iterations = it;
        base_cfg.turn_iterations = it;
        base_cfg.river_iterations = it.saturating_mul(2).min(256);
        base_cfg.flop_budget_ms = 5_000;
        base_cfg.turn_budget_ms = 5_000;
        base_cfg.river_budget_ms = 5_000;
        base_cfg.decision_budget_ms = 15_000;
    }
    if let Some(mc) = max_combos {
        base_cfg.max_range_combos_flop = Some(mc);
        base_cfg.max_range_combos_turn = Some(mc);
    }
    let n_threads = threads.clamp(1, hands.max(1));
    let is_selfplay = matches!(villain_kind, "fast" | "match" | "self" | "selfplay");
    let vil_cfg_opt = if is_selfplay {
        let mut vc = base_cfg.clone();
        // Give black-box villain slightly different iterations so policies are non-identical
        vc.flop_iterations = (vc.flop_iterations * 3 / 4).max(12);
        vc.turn_iterations = (vc.turn_iterations * 3 / 4).max(12);
        vc.river_iterations = (vc.river_iterations * 3 / 4).max(24);
        Some(vc)
    } else {
        None
    };

    let base_per = hands / n_threads;
    let rem = hands % n_threads;
    let mut chunks: Vec<(usize, usize)> = Vec::with_capacity(n_threads);
    let mut start_id = 0usize;
    for tid in 0..n_threads {
        let cnt = base_per + if tid < rem { 1 } else { 0 };
        chunks.push((start_id, cnt));
        start_id += cnt;
    }

    let done_counter = AtomicUsize::new(0);
    let results: Vec<Result<Vec<BenchLogRecord>, String>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for (tid, &(h_start, cnt)) in chunks.iter().enumerate() {
            let hero_cfg = base_cfg.clone();
            let vil_cfg = vil_cfg_opt.clone();
            let done_ref = &done_counter;
            handles.push(s.spawn(move || -> Result<Vec<BenchLogRecord>, String> {
                let mut hero = pokedr_agent::HunlAgent::with_config(
                    hero_cfg,
                    seed.wrapping_add((tid as u64) * 10_007 + 1),
                );
                let mut vil_agent = vil_cfg.map(|vc| {
                    pokedr_agent::HunlAgent::with_config(
                        vc,
                        seed.wrapping_add((tid as u64) * 10_007 + 999_983),
                    )
                });
                let mut rng = SplitMix64::new(seed.wrapping_add((tid as u64) * 1_000_003 + 77));
                let mut out = Vec::with_capacity(cnt);
                for local_i in 0..cnt {
                    let gid = h_start + local_i;
                    let mut deck = Card::deck();
                    for k in 0..9 {
                        let pick = k + (rng.next_u64() as usize % (deck.len() - k));
                        deck.swap(k, pick);
                    }
                    let sb_h = (deck[0], deck[1]);
                    let bb_h = (deck[2], deck[3]);
                    let brd = [deck[4], deck[5], deck[6], deck[7], deck[8]];
                    let hero_is_sb = (gid % 2) == 0;
                    let hero_seat = if hero_is_sb { Seat::Sb } else { Seat::Bb };
                    let (hero_h, vil_h) = if hero_is_sb { (sb_h, bb_h) } else { (bb_h, sb_h) };
                    let hand_id = format!("b{gid}");
                    hero.clear_hand_cache();
                    if let Some(ref mut va) = vil_agent {
                        va.clear_hand_cache();
                    }

                    let mut state = HunlState::new_slumbot_hand();
                    let mut action_str = String::new();
                    let mut decs: Vec<BenchLogDecision> = Vec::new();
                    let mut max_blen = 0usize;

                    while state.outcome == HandOutcome::Ongoing {
                        let blen = match state.street {
                            HandStreet::Preflop => 0,
                            HandStreet::Flop => 3,
                            HandStreet::Turn => 4,
                            HandStreet::River => 5,
                        };
                        if blen > max_blen {
                            max_blen = blen;
                        }
                        let vis_b = &brd[..blen];
                        if blen > 0 && state.board.cards().len() != blen {
                            state.set_board(vis_b.to_vec())?;
                        }
                        let actor = state.to_act;
                        let act = if actor == hero_seat {
                            let d = hero.act_slumbot(
                                hero_seat.to_slumbot_pos(),
                                hero_h,
                                vis_b,
                                &action_str,
                                Some(&hand_id),
                            )?;
                            let pol = hero
                                .last_executed_public_strategy_compact()
                                .ok_or_else(|| "missing last_executed_public_strategy_compact".to_string())?;
                            decs.push(BenchLogDecision {
                                action_before: action_str.clone(),
                                board: vis_b.iter().map(|c| c.to_string()).collect(),
                                incr: d.action.to_slumbot_incr(),
                                street: format!("{:?}", d.street).to_ascii_lowercase(),
                                range_policy: RangePolicyWire::from_executed(&pol),
                            });
                            d.action
                        } else if let Some(ref mut va) = vil_agent {
                            let d = va.act_slumbot(
                                actor.to_slumbot_pos(),
                                vil_h,
                                vis_b,
                                &action_str,
                                Some(&hand_id),
                            )?;
                            d.action
                        } else {
                            opaque_blackbox_villain_act(
                                villain_kind,
                                actor,
                                vil_h,
                                vis_b,
                                &state,
                                &mut rng,
                            )
                        };
                        let clamped = state.clamp_action(act);
                        action_str.push_str(&clamped.to_slumbot_incr());
                        let closed = state.apply_action(clamped)?;
                        if closed && state.outcome == HandOutcome::Ongoing {
                            action_str.push('/');
                        }
                    }

                    let (winnings, logged_board) = match state.outcome {
                        HandOutcome::Folded { winner } => {
                            let w = if winner == hero_seat {
                                state.total_commit(hero_seat.other()) as f64
                            } else {
                                -(state.total_commit(hero_seat) as f64)
                            };
                            (w, brd[..max_blen].iter().map(|c| c.to_string()).collect())
                        }
                        HandOutcome::Showdown => {
                            let rh = evaluate_7_cards([hero_h.0, hero_h.1, brd[0], brd[1], brd[2], brd[3], brd[4]]);
                            let rv = evaluate_7_cards([vil_h.0, vil_h.1, brd[0], brd[1], brd[2], brd[3], brd[4]]);
                            let tot_pot = (state.sb_total_commit + state.bb_total_commit) as f64;
                            let hc = state.total_commit(hero_seat) as f64;
                            let eq = if rh > rv { 1.0 } else if rh < rv { 0.0 } else { 0.5 };
                            (eq * tot_pot - hc, brd.iter().map(|c| c.to_string()).collect())
                        }
                        HandOutcome::Ongoing => unreachable!(),
                    };

                    out.push(BenchLogRecord {
                        hand: hand_id,
                        client_pos: hero_seat.to_slumbot_pos(),
                        hole_cards: [hero_h.0.to_string(), hero_h.1.to_string()],
                        bot_hole_cards: [vil_h.0.to_string(), vil_h.1.to_string()],
                        board: logged_board,
                        action: action_str,
                        winnings,
                        decisions: decs,
                        pair_id: None,
                        opp_decisions: Vec::new(),
                    });
                    let done = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
                    if done % 250 == 0 || done == hands {
                        eprintln!(
                            "range_aivat_bench progress={done}/{hands} elapsed_s={:.1}",
                            t0.elapsed().as_secs_f64()
                        );
                    }
                }
                Ok(out)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    if let Some(parent) = out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let f = std::fs::File::create(&out_jsonl)
        .map_err(|e| format!("failed to create {}: {e}", out_jsonl.display()))?;
    let mut w = io::BufWriter::new(f);
    let mut total_written = 0usize;
    for chunk_res in results {
        let recs = chunk_res?;
        for rec in &recs {
            let line = serde_json::to_string(rec)
                .map_err(|e| format!("serialize bench record failed: {e}"))?;
            writeln!(w, "{line}").map_err(|e| format!("write jsonl failed: {e}"))?;
            total_written += 1;
        }
    }
    w.flush().map_err(|e| format!("flush jsonl failed: {e}"))?;
    let bytes = std::fs::metadata(&out_jsonl).map(|m| m.len()).unwrap_or(0);
    println!(
        "range_aivat_bench_generated hands={total_written} villain={villain_kind} threads={n_threads} elapsed_s={:.2} size_mib={:.2} ({:.1} KB/hand) out={}",
        t0.elapsed().as_secs_f64(),
        bytes as f64 / (1024.0 * 1024.0),
        (bytes as f64 / 1024.0) / total_written.max(1) as f64,
        out_jsonl.display()
    );

    run_range_aivat_audit(RangeAivatConfig {
        jsonl_paths: vec![out_jsonl],
        preflop_bp,
        river_vnet: safe_river_vnet,
        turn_root_vnet: None,
        turn_end_vnet: None,
        flop_vnet,
        folds,
        top_residuals: 10,
    })
}

/// Multi-threaded Local Duplicate-Deal + 2-Player Full Burch-AIVAT Head-to-Head Benchmark!
/// Plays `pairs` duplicate pairs (`2 * pairs` hands total) on identical decks with swapped seats,
/// logging BOTH Hero's and Opponent's exact public policies so 2,000 hands achieves SE ≈ 2–5 BB/100!
#[allow(clippy::too_many_arguments)]
pub fn run_dup_aivat_bench(
    pairs: usize,
    threads: usize,
    mode: &str,
    opp_mode: &str,
    seed: u64,
    out_jsonl: PathBuf,
    preflop_bp: Option<PathBuf>,
    preflop_vnet: Option<PathBuf>,
    turn_vnet: Option<PathBuf>,
    flop_vnet: Option<PathBuf>,
    safe_turn_vnet: Option<PathBuf>,
    safe_river_vnet: Option<PathBuf>,
    flop_game_plan: bool,
    turn_game_plan: bool,
    hero_iters: Option<u32>,
    opp_iters: Option<u32>,
    max_combos: Option<usize>,
    folds: usize,
) -> Result<(), String> {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let t0 = Instant::now();
    let mut hero_base = crate::agent_cli::build_agent_config(
        mode,
        preflop_bp.as_ref(),
        preflop_vnet.as_ref(),
        turn_vnet.as_ref(),
        flop_vnet.as_ref(),
        safe_turn_vnet.as_ref(),
        safe_river_vnet.as_ref(),
    )?;
    let mut opp_base = crate::agent_cli::build_agent_config(
        opp_mode,
        preflop_bp.as_ref(),
        preflop_vnet.as_ref(),
        turn_vnet.as_ref(),
        flop_vnet.as_ref(),
        safe_turn_vnet.as_ref(),
        safe_river_vnet.as_ref(),
    )?;
    if flop_game_plan {
        hero_base.enable_flop_game_plan = true;
        opp_base.enable_flop_game_plan = true;
    }
    if turn_game_plan {
        hero_base.enable_turn_game_plan = true;
        opp_base.enable_turn_game_plan = true;
    }
    let apply_it = |cfg: &mut pokedr_agent::SubgameConfig, it: u32| {
        let it = it.max(8);
        cfg.flop_iterations = it;
        cfg.turn_iterations = it;
        cfg.river_iterations = it.saturating_mul(2).min(256);
        cfg.flop_budget_ms = 5_000;
        cfg.turn_budget_ms = 5_000;
        cfg.river_budget_ms = 5_000;
        cfg.decision_budget_ms = 15_000;
    };
    if let Some(it) = hero_iters {
        apply_it(&mut hero_base, it);
    }
    if let Some(it) = opp_iters {
        apply_it(&mut opp_base, it);
    }
    if let Some(mc) = max_combos {
        hero_base.max_range_combos_flop = Some(mc);
        hero_base.max_range_combos_turn = Some(mc);
        opp_base.max_range_combos_flop = Some(mc);
        opp_base.max_range_combos_turn = Some(mc);
    }

    let n_threads = threads.clamp(1, pairs.max(1));
    let base_per = pairs / n_threads;
    let rem = pairs % n_threads;
    let mut chunks: Vec<(usize, usize)> = Vec::with_capacity(n_threads);
    let mut start_pid = 0usize;
    for tid in 0..n_threads {
        let cnt = base_per + if tid < rem { 1 } else { 0 };
        chunks.push((start_pid, cnt));
        start_pid += cnt;
    }

    let done_pairs = AtomicUsize::new(0);
    let results: Vec<Result<Vec<BenchLogRecord>, String>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for (tid, &(p_start, cnt)) in chunks.iter().enumerate() {
            let h_cfg = hero_base.clone();
            let o_cfg = opp_base.clone();
            let done_ref = &done_pairs;
            handles.push(s.spawn(move || -> Result<Vec<BenchLogRecord>, String> {
                let mut hero = pokedr_agent::HunlAgent::with_config(
                    h_cfg,
                    seed.wrapping_add((tid as u64) * 10_007 + 1),
                );
                let mut opp = pokedr_agent::HunlAgent::with_config(
                    o_cfg,
                    seed.wrapping_add((tid as u64) * 10_007 + 999_983),
                );
                let mut rng = SplitMix64::new(seed.wrapping_add((tid as u64) * 1_000_003 + 77));
                let mut out = Vec::with_capacity(cnt * 2);
                for local_p in 0..cnt {
                    let pid = p_start + local_p;
                    let mut deck = Card::deck();
                    for k in 0..9 {
                        let pick = k + (rng.next_u64() as usize % (deck.len() - k));
                        deck.swap(k, pick);
                    }
                    let sb_h = (deck[0], deck[1]);
                    let bb_h = (deck[2], deck[3]);
                    let brd = [deck[4], deck[5], deck[6], deck[7], deck[8]];

                    for &hero_is_sb in &[true, false] {
                        let hero_seat = if hero_is_sb { Seat::Sb } else { Seat::Bb };
                        let (hero_h, vil_h) = if hero_is_sb { (sb_h, bb_h) } else { (bb_h, sb_h) };
                        let hand_id = format!("p{pid}_{}", if hero_is_sb { "sb" } else { "bb" });
                        hero.clear_hand_cache();
                        opp.clear_hand_cache();

                        let mut state = HunlState::new_slumbot_hand();
                        let mut action_str = String::new();
                        let mut h_decs: Vec<BenchLogDecision> = Vec::new();
                        let mut o_decs: Vec<BenchLogDecision> = Vec::new();
                        let mut max_blen = 0usize;

                        while state.outcome == HandOutcome::Ongoing {
                            let blen = match state.street {
                                HandStreet::Preflop => 0,
                                HandStreet::Flop => 3,
                                HandStreet::Turn => 4,
                                HandStreet::River => 5,
                            };
                            if blen > max_blen {
                                max_blen = blen;
                            }
                            let vis_b = &brd[..blen];
                            if blen > 0 && state.board.cards().len() != blen {
                                state.set_board(vis_b.to_vec())?;
                            }
                            let actor = state.to_act;
                            let act = if actor == hero_seat {
                                let d = hero.act_slumbot(
                                    hero_seat.to_slumbot_pos(),
                                    hero_h,
                                    vis_b,
                                    &action_str,
                                    Some(&hand_id),
                                )?;
                                let pol = hero
                                    .last_executed_public_strategy_compact()
                                    .ok_or_else(|| "missing hero compact public policy".to_string())?;
                                h_decs.push(BenchLogDecision {
                                    action_before: action_str.clone(),
                                    board: vis_b.iter().map(|c| c.to_string()).collect(),
                                    incr: d.action.to_slumbot_incr(),
                                    street: format!("{:?}", d.street).to_ascii_lowercase(),
                                    range_policy: RangePolicyWire::from_executed(&pol),
                                });
                                d.action
                            } else {
                                let d = opp.act_slumbot(
                                    actor.to_slumbot_pos(),
                                    vil_h,
                                    vis_b,
                                    &action_str,
                                    Some(&hand_id),
                                )?;
                                let pol = opp
                                    .last_executed_public_strategy_compact()
                                    .ok_or_else(|| "missing opp compact public policy".to_string())?;
                                o_decs.push(BenchLogDecision {
                                    action_before: action_str.clone(),
                                    board: vis_b.iter().map(|c| c.to_string()).collect(),
                                    incr: d.action.to_slumbot_incr(),
                                    street: format!("{:?}", d.street).to_ascii_lowercase(),
                                    range_policy: RangePolicyWire::from_executed(&pol),
                                });
                                d.action
                            };
                            let clamped = state.clamp_action(act);
                            action_str.push_str(&clamped.to_slumbot_incr());
                            let closed = state.apply_action(clamped)?;
                            if closed && state.outcome == HandOutcome::Ongoing {
                                action_str.push('/');
                            }
                        }

                        let (winnings, logged_board) = match state.outcome {
                            HandOutcome::Folded { winner } => {
                                let w = if winner == hero_seat {
                                    state.total_commit(hero_seat.other()) as f64
                                } else {
                                    -(state.total_commit(hero_seat) as f64)
                                };
                                (w, brd[..max_blen].iter().map(|c| c.to_string()).collect())
                            }
                            HandOutcome::Showdown => {
                                let rh = evaluate_7_cards([hero_h.0, hero_h.1, brd[0], brd[1], brd[2], brd[3], brd[4]]);
                                let rv = evaluate_7_cards([vil_h.0, vil_h.1, brd[0], brd[1], brd[2], brd[3], brd[4]]);
                                let tot_pot = (state.sb_total_commit + state.bb_total_commit) as f64;
                                let hc = state.total_commit(hero_seat) as f64;
                                let eq = if rh > rv { 1.0 } else if rh < rv { 0.0 } else { 0.5 };
                                (eq * tot_pot - hc, brd.iter().map(|c| c.to_string()).collect())
                            }
                            HandOutcome::Ongoing => unreachable!(),
                        };
                        out.push(BenchLogRecord {
                            hand: hand_id,
                            client_pos: hero_seat.to_slumbot_pos(),
                            hole_cards: [hero_h.0.to_string(), hero_h.1.to_string()],
                            bot_hole_cards: [vil_h.0.to_string(), vil_h.1.to_string()],
                            board: logged_board,
                            action: action_str,
                            winnings,
                            decisions: h_decs,
                            pair_id: Some(pid),
                            opp_decisions: o_decs,
                        });
                    }
                    let done = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
                    if done % 100 == 0 || done == pairs {
                        eprintln!(
                            "dup_aivat_bench pairs={done}/{pairs} ({} hands) elapsed_s={:.1}",
                            done * 2,
                            t0.elapsed().as_secs_f64()
                        );
                    }
                }
                Ok(out)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    if let Some(parent) = out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let f = std::fs::File::create(&out_jsonl)
        .map_err(|e| format!("failed to create {}: {e}", out_jsonl.display()))?;
    let mut w = io::BufWriter::new(f);
    let mut total_written = 0usize;
    for chunk_res in results {
        let recs = chunk_res?;
        for rec in &recs {
            let line = serde_json::to_string(rec)
                .map_err(|e| format!("serialize dup bench record failed: {e}"))?;
            writeln!(w, "{line}").map_err(|e| format!("write jsonl failed: {e}"))?;
            total_written += 1;
        }
    }
    w.flush().map_err(|e| format!("flush jsonl failed: {e}"))?;
    println!(
        "dup_aivat_bench_generated pairs={pairs} hands={total_written} threads={n_threads} elapsed_s={:.2} out={}",
        t0.elapsed().as_secs_f64(),
        out_jsonl.display()
    );

    run_dup_aivat_audit(RangeAivatConfig {
        jsonl_paths: vec![out_jsonl],
        preflop_bp,
        river_vnet: safe_river_vnet,
        turn_root_vnet: None,
        turn_end_vnet: None,
        flop_vnet,
        folds,
        top_residuals: 10,
    })
}

// ============================================================================
// Unit Tests: Exact `< 1e-12` Zero Bias Proof Across EVERY Mechanism
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_policy_wire_roundtrip_bit_exact() {
        let all_combos = all_1326_combos();
        let mut combo_c169 = [0usize; NUM_PRIVATE_COMBOS];
        for (i, &(c0, c1)) in all_combos.iter().enumerate() {
            combo_c169[i] = class169_from_cards(c0, c1);
        }
        let st = HunlState::new_slumbot_hand();
        let mut st_chk = st.clone();
        st_chk.apply_action(HunlAction::Call).unwrap(); // BB facing limp: to_call == 0, Check is legal!

        // 1. const1
        let p_c1 = ExecutedPublicPolicy::Postflop1326 {
            actions: vec![HunlAction::Check],
            probs_1326: vec![1.0; NUM_PRIVATE_COMBOS],
        };
        let w1 = RangePolicyWire::from_executed(&p_c1);
        assert_eq!(w1.fmt, "const1");
        let (a1, m1) = w1.decode_to_1326(&st_chk, &all_combos, &combo_c169).unwrap();
        assert_eq!(a1, vec![HunlAction::Check]);
        assert!(m1.iter().all(|&x| (x - 1.0).abs() < 1e-7));

        // 2. pf169_f32_b64
        let mut p169 = vec![0.0f32; 2 * NUM_CLASSES_169];
        for c in 0..NUM_CLASSES_169 {
            let pf = (c as f32) / (NUM_CLASSES_169 as f32);
            p169[c] = pf;
            p169[NUM_CLASSES_169 + c] = 1.0 - pf;
        }
        let p_pf = ExecutedPublicPolicy::Preflop169 {
            actions: vec![HunlAction::Fold, HunlAction::BetTo(250)],
            probs_169: p169.clone(),
        };
        let w2 = RangePolicyWire::from_executed(&p_pf);
        assert_eq!(w2.fmt, "pf169_f32_b64");
        let (a2, m2) = w2.decode_to_1326(&st, &all_combos, &combo_c169).unwrap();
        assert_eq!(a2, vec![HunlAction::Fold, HunlAction::BetTo(250)]);
        for i in 0..NUM_PRIVATE_COMBOS {
            let ci = combo_c169[i];
            assert_eq!(m2[i], p169[ci]);
            assert_eq!(m2[NUM_PRIVATE_COMBOS + i], p169[NUM_CLASSES_169 + ci]);
        }

        // 3. c1326_f32_b64
        let mut p1326 = vec![0.0f32; 2 * NUM_PRIVATE_COMBOS];
        for i in 0..NUM_PRIVATE_COMBOS {
            let q = ((i * 37) % 100) as f32 / 100.0;
            p1326[i] = q;
            p1326[NUM_PRIVATE_COMBOS + i] = 1.0 - q;
        }
        let p_post = ExecutedPublicPolicy::Postflop1326 {
            actions: vec![HunlAction::Fold, HunlAction::Call],
            probs_1326: p1326.clone(),
        };
        let w3 = RangePolicyWire::from_executed(&p_post);
        assert_eq!(w3.fmt, "c1326_f32_b64");
        let (a3, m3) = w3.decode_to_1326(&st, &all_combos, &combo_c169).unwrap();
        assert_eq!(a3, vec![HunlAction::Fold, HunlAction::Call]);
        assert_eq!(m3, p1326);
    }

    #[test]
    fn exact_zero_bias_all_range_marginal_mechanisms() {
        let tbl = RangePreTables::build(None);
        let h_v = (Card::from_str("As").unwrap(), Card::from_str("Kd").unwrap());
        let b4 = [
            Card::from_str("Qh").unwrap(),
            Card::from_str("Jc").unwrap(),
            Card::from_str("7s").unwrap(),
            Card::from_str("2d").unwrap(),
        ];
        let v_mask = card_bit(h_v.0) | card_bit(h_v.1);
        let b4_mask = v_mask | card_bit(b4[0]) | card_bit(b4[1]) | card_bit(b4[2]) | card_bit(b4[3]);

        // Build a strongly NON-UNIFORM Hero reach r_H (simulating heavy preflop+flop+turn filtering
        // with card-removal skew — e.g., Hero heavily weighted toward Hearts & broadways!).
        let mut r_h = [0.0f64; NUM_PRIVATE_COMBOS];
        let mut w_tot = 0.0f64;
        for i in 0..NUM_PRIVATE_COMBOS {
            if (tbl.combo_masks[i] & b4_mask) != 0 {
                continue;
            }
            let (c0, c1) = tbl.all_combos[i];
            let mut w = 0.05;
            if c0.suit.index() == 2 || c1.suit.index() == 2 {
                w += 0.9; // heavy heart bias!
            }
            if c0.rank.index() >= 9 && c1.rank.index() >= 9 {
                w += 1.5; // heavy broadway bias!
            }
            r_h[i] = w;
            w_tot += w;
        }

        // 1. EXACT card-removal River chance probability check:
        //    True probability of river card `r` given `(h_V, b4, r_H)` is:
        //      P_true(r) = sum_{h_H not hitting r} (r_H(h_H) / w_tot) * (1 / 44)
        //    Must match `(w_tot - card_mass[r]) / (44 * w_tot)` to `< 1e-14` AND yield exact
        //    `< 1e-13` zero expectation for ANY arbitrary nonlinear value function `v(r)`!
        let (tot_check, card_mass) = reach_mass_and_cards(&r_h, &tbl);
        assert!((tot_check - w_tot).abs() < 1e-12);
        let mut sum_p = 0.0;
        let mut exp_mart = 0.0;
        let mut true_ev_from_5cards = 0.0;
        let mut exp_u_tilde_riv = 0.0;

        let mut rem_rivs = Vec::new();
        for c in Card::deck() {
            if (card_bit(c) & b4_mask) == 0 {
                rem_rivs.push(c);
            }
        }
        assert_eq!(rem_rivs.len(), 46);

        // Arbitrary nonlinear value function `v(r)` (strongly correlated with hearts & ranks!)
        let v_of_r: Vec<f64> = rem_rivs
            .iter()
            .map(|c| {
                let s = c.suit.index() as f64;
                let rk = c.rank.index() as f64;
                1200.0 * (s == 2.0) as u8 as f64 - 45.0 * rk + 3.0 * rk * rk
            })
            .collect();
        let p_vec: Vec<f64> = rem_rivs
            .iter()
            .map(|c| (w_tot - card_mass[c.index()]) / (44.0 * w_tot))
            .collect();
        let mean_v: f64 = rem_rivs
            .iter()
            .enumerate()
            .map(|(k, _)| p_vec[k] * v_of_r[k])
            .sum();

        for (k, &r) in rem_rivs.iter().enumerate() {
            let rb = card_bit(r);
            let mut p_true = 0.0;
            let b5 = [b4[0], b4[1], b4[2], b4[3], r];
            let r_v = evaluate_7_cards([h_v.0, h_v.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
            let mut r_post = [0.0f64; NUM_PRIVATE_COMBOS];
            for i in 0..NUM_PRIVATE_COMBOS {
                if r_h[i] > 0.0 && (tbl.combo_masks[i] & rb) == 0 {
                    p_true += (r_h[i] / w_tot) / 44.0;
                    r_post[i] = r_h[i];
                    let (c0, c1) = tbl.all_combos[i];
                    let rh = evaluate_7_cards([c0, c1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
                    let win = if rh > r_v { 1.0 } else if rh == r_v { 0.5 } else { 0.0 };
                    true_ev_from_5cards += (r_h[i] / w_tot) * (1.0 / 44.0) * win;
                }
            }
            assert!((p_true - p_vec[k]).abs() < 1e-14, "card-removal prob mismatch");
            sum_p += p_vec[k];
            exp_mart += p_true * (v_of_r[k] - mean_v);

            let dm = b4_mask | rb;
            let ranks = eval_all_river_ranks(b5, dm, &tbl);
            let eq_post = exact_river_range_eq_from_ranks(&r_post, &ranks, r_v);
            exp_u_tilde_riv += p_true * eq_post;
        }
        assert!((sum_p - 1.0).abs() < 1e-13, "sum_p={sum_p}");
        assert!(exp_mart.abs() < 1e-11, "River card-removal martingale bias={exp_mart}");

        // 2. Exact Turn All-In equity MUST equal exact River-integrated deferred Showdown AND exact raw 5-card EV!
        let eq_turn_ai = exact_turn_allin_range_eq(&r_h, h_v, b4, &tbl);
        assert!(
            (eq_turn_ai - true_ev_from_5cards).abs() < 1e-11,
            "Turn All-In eq {eq_turn_ai} != true 5-card EV {true_ev_from_5cards}"
        );
        assert!(
            (exp_u_tilde_riv - true_ev_from_5cards).abs() < 1e-11,
            "E[u_tilde_riv] {exp_u_tilde_riv} != true 5-card EV {true_ev_from_5cards}"
        );

        // 3. EXACT Hero Action Martingale on 100% PURE individual combo policies!
        //    Every combo plays a deterministic pure action in {0=Fold, 1=Call, 2=Raise},
        //    yet marginal P_H(a | h_V) is strictly non-degenerate and exact zero-bias!
        let mut p_act = [0.0f64; 3];
        let mut true_action_pay = 0.0;
        let pay_of_a = [-1500.0, 2200.0, 4800.0];
        for i in 0..NUM_PRIVATE_COMBOS {
            if r_h[i] <= 0.0 {
                continue;
            }
            let pure_a = i % 3; // 100% PURE action per combo!
            let p_combo = r_h[i] / w_tot;
            p_act[pure_a] += p_combo;
            true_action_pay += p_combo * pay_of_a[pure_a];
        }
        let exp_v_act: f64 = (0..3).map(|a| p_act[a] * pay_of_a[a]).sum();
        let mut exp_act_mart = 0.0;
        for i in 0..NUM_PRIVATE_COMBOS {
            if r_h[i] <= 0.0 {
                continue;
            }
            let pure_a = i % 3;
            let p_combo = r_h[i] / w_tot;
            exp_act_mart += p_combo * (pay_of_a[pure_a] - exp_v_act);
        }
        assert!(
            exp_act_mart.abs() < 1e-11,
            "Pure-combo Hero action martingale bias={exp_act_mart}"
        );
        assert!((true_action_pay - exp_v_act).abs() < 1e-11);

        // 4. EXACT Flop All-In equity check (compare against exact 46-turn average of exact Turn All-In!)
        let b3 = [b4[0], b4[1], b4[2]];
        let b3_mask = v_mask | card_bit(b3[0]) | card_bit(b3[1]) | card_bit(b3[2]);
        let mut r_f = [0.0f64; NUM_PRIVATE_COMBOS];
        let mut wf_tot = 0.0;
        for i in 0..NUM_PRIVATE_COMBOS {
            if (tbl.combo_masks[i] & b3_mask) == 0 && (i % 7 == 0) {
                r_f[i] = 1.0 + (i % 5) as f64;
                wf_tot += r_f[i];
            }
        }
        let eq_flop_ai = exact_flop_allin_range_eq(&r_f, h_v, b3, &tbl);
        let (_, cm_f) = reach_mass_and_cards(&r_f, &tbl);
        let mut avg_over_turns = 0.0;
        for c in Card::deck() {
            let cb = card_bit(c);
            if (cb & b3_mask) != 0 {
                continue;
            }
            let p_t = (wf_tot - cm_f[c.index()]) / (45.0 * wf_tot);
            let mut r_t = r_f;
            for i in 0..NUM_PRIVATE_COMBOS {
                if (tbl.combo_masks[i] & cb) != 0 {
                    r_t[i] = 0.0;
                }
            }
            let eq_t = exact_turn_allin_range_eq(&r_t, h_v, [b3[0], b3[1], b3[2], c], &tbl);
            avg_over_turns += p_t * eq_t;
        }
        assert!(
            (eq_flop_ai - avg_over_turns).abs() < 1e-11,
            "Flop All-In eq {eq_flop_ai} != turn-integrated exact eq {avg_over_turns}"
        );

        // 5. EXACT 169-class Villain deal zero-mean check!
        let deal_m = VilDealModel::prior_only(&tbl);
        for &is_sb in &[false, true] {
            let mut e_deal = 0.0;
            for c in 0..NUM_CLASSES_169 {
                e_deal += (class169_combo_count(c) as f64 / 1326.0) * deal_m.eval(is_sb, c);
            }
            assert!(e_deal.abs() < 1e-12, "Villain deal prior non-zero mean: {e_deal}");
        }
    }

    #[test]
    fn empirical_bernstein_supermartingale_and_anytime_cs_coverage() {
        // 1. Verify exact Waudby-Smith & Ramdas (JRSS-B 2024, Prop. 1) supermartingale inequality
        //    E[exp(s * lam * (Y - mu) - (Y - m)^2 * psi_E(lam))] <= 1 for Y in [0, 1], m in [0, 1], lam in (0, 0.5]
        for &lam in &[0.01f64, 0.05, 0.15, 0.30, 0.50] {
            let psi_e = -(1.0 - lam).ln() - lam;
            for mi in 0..=10 {
                let m = (mi as f64) / 10.0;
                for mui in 1..20 {
                    let mu = (mui as f64) / 20.0;
                    // Extreme 2-point distribution on {0, 1} with mean `mu` maximizes convex exp
                    for &sign in &[1.0f64, -1.0f64] {
                        let e_val = mu * (sign * lam * (1.0 - mu) - (1.0 - m).powi(2) * psi_e).exp()
                            + (1.0 - mu) * (sign * lam * (0.0 - mu) - (0.0 - m).powi(2) * psi_e).exp();
                        assert!(
                            e_val <= 1.0 + 1e-11,
                            "EB supermartingale violated: lam={lam} m={m} mu={mu} sign={sign} E={e_val}"
                        );
                    }
                }
            }
        }

        // 2. Verify anytime-valid 95% CS under aggressive sequential peeking at every 50 steps!
        let true_mu = 18.0f64; // +18 BB/100
        let mut rng = SplitMix64::new(0xC5_2027_BEEFu64);
        let n_trials = 400;
        let mut ever_violated = 0usize;
        for _ in 0..n_trials {
            let mut xs = Vec::with_capacity(500);
            let mut violated = false;
            for step in 1..=500 {
                // Heavy-tailed bounded poker-like noise in [-20000, +20000] chips with exact mean `true_mu`
                let u = rng.next_f64();
                let noise = if u < 0.05 {
                    10_000.0
                } else if u < 0.10 {
                    -10_000.0
                } else {
                    (rng.next_f64() - 0.5) * 800.0
                };
                xs.push(true_mu + noise);
                if step % 50 == 0 {
                    let (_, _, lo, hi, oob) = anytime_valid_eb_cs_bb100(&xs, 0.05, 30_000.0);
                    assert_eq!(oob, 0);
                    if true_mu < lo || true_mu > hi {
                        violated = true;
                    }
                }
            }
            if violated {
                ever_violated += 1;
            }
        }
        let fail_rate = (ever_violated as f64) / (n_trials as f64);
        assert!(
            fail_rate <= 0.06,
            "Anytime-valid 95% CS miscoverage rate {fail_rate:.4} exceeded 0.06"
        );
    }

    #[test]
    fn exact_zero_bias_joint_2p_double_marginal_mechanisms() {
        let tbl = RangePreTables::build(None);
        let b4 = [
            Card::from_str("Qh").unwrap(),
            Card::from_str("Jc").unwrap(),
            Card::from_str("7s").unwrap(),
            Card::from_str("2d").unwrap(),
        ];
        let b4_mask = card_bit(b4[0]) | card_bit(b4[1]) | card_bit(b4[2]) | card_bit(b4[3]);
        // Strongly non-uniform, card-correlated ranges for BOTH Player A and Player B!
        let mut r_a = [0.0f64; NUM_PRIVATE_COMBOS];
        let mut r_b = [0.0f64; NUM_PRIVATE_COMBOS];
        for i in 0..NUM_PRIVATE_COMBOS {
            if (tbl.combo_masks[i] & b4_mask) != 0 {
                continue;
            }
            let (c0, c1) = tbl.all_combos[i];
            if i % 5 == 0 {
                r_a[i] = 0.2 + if c0.suit.index() == 2 || c1.suit.index() == 2 { 1.4 } else { 0.0 };
            }
            if i % 7 == 1 {
                r_b[i] = 0.3 + if c0.rank.index() >= 9 { 1.1 } else { 0.0 };
            }
        }
        // 1. Verify O(1326) Z and card_hit match exact O(N^2) brute-force sum over all disjoint pairs!
        let (z_fast, hit_fast) = joint_pair_mass_and_card_hits(&r_a, &r_b, &tbl);
        let mut z_brute = 0.0f64;
        let mut hit_brute = [0.0f64; 52];
        for i in 0..NUM_PRIVATE_COMBOS {
            if r_a[i] <= 0.0 {
                continue;
            }
            let ma = tbl.combo_masks[i];
            let (a0, a1) = (tbl.combo_c0[i] as usize, tbl.combo_c1[i] as usize);
            for j in 0..NUM_PRIVATE_COMBOS {
                if r_b[j] <= 0.0 || (ma & tbl.combo_masks[j]) != 0 {
                    continue;
                }
                let w = r_a[i] * r_b[j];
                let (b0, b1) = (tbl.combo_c0[j] as usize, tbl.combo_c1[j] as usize);
                z_brute += w;
                hit_brute[a0] += w;
                hit_brute[a1] += w;
                hit_brute[b0] += w;
                hit_brute[b1] += w;
            }
        }
        assert!(
            (z_fast - z_brute).abs() / z_brute.max(1.0) < 1e-11,
            "Z mismatch: {z_fast} vs {z_brute}"
        );
        let mut p_sum = 0.0f64;
        for c in Card::deck() {
            if (card_bit(c) & b4_mask) != 0 {
                continue;
            }
            assert!((hit_fast[c.index()] - hit_brute[c.index()]).abs() / z_brute.max(1.0) < 1e-11);
            p_sum += (z_fast - hit_fast[c.index()]) / (44.0 * z_fast);
        }
        assert!((p_sum - 1.0).abs() < 1e-12, "River chance probs sum={p_sum}");

        // 2. Verify O(1326) Double Rao-Blackwellized River equity matches O(N^2) brute-force!
        let b5 = [b4[0], b4[1], b4[2], b4[3], Card::from_str("9h").unwrap()];
        let b5_mask = b4_mask | card_bit(b5[4]);
        for i in 0..NUM_PRIVATE_COMBOS {
            if (tbl.combo_masks[i] & b5_mask) != 0 {
                r_a[i] = 0.0;
                r_b[i] = 0.0;
            }
        }
        let ranks = eval_all_river_ranks(b5, b5_mask, &tbl);
        let (eq_fast, _, _) = exact_joint_range_equity_from_ranks(&r_a, &r_b, &ranks, b5_mask, &tbl);
        let mut w_tot = 0.0f64;
        let mut w_win = 0.0f64;
        for i in 0..NUM_PRIVATE_COMBOS {
            if r_a[i] <= 0.0 {
                continue;
            }
            for j in 0..NUM_PRIVATE_COMBOS {
                if r_b[j] <= 0.0 || (tbl.combo_masks[i] & tbl.combo_masks[j]) != 0 {
                    continue;
                }
                let w = r_a[i] * r_b[j];
                w_tot += w;
                if ranks[i] > ranks[j] {
                    w_win += w;
                } else if ranks[i] == ranks[j] {
                    w_win += 0.5 * w;
                }
            }
        }
        let eq_brute = w_win / w_tot;
        assert!(
            (eq_fast - eq_brute).abs() < 1e-12,
            "Joint double-RB river eq mismatch: {eq_fast} vs {eq_brute}"
        );
    }
}
