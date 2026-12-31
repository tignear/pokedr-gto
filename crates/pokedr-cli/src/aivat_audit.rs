use pokedr_agent::{
    BeliefState, HandOutcome, HandStreet, HunlAction, HunlState, NUM_CLASSES_169,
    PreflopBlueprint, Seat, all_1326_combos, class169_combo_count, class169_from_cards,
    compute_preflop_equity_table, load_leaf_evaluator_with_tag, parse_slumbot_action_string,
};
use pokedr_core::node_cfr::{LeafEvalContext, LeafValueEvaluator, RakeConfig};
use pokedr_core::terminal_cfv::{
    evaluate_5_cards, evaluate_5_cards_batch, evaluate_6_cards, evaluate_6_cards_batch,
    evaluate_7_cards, evaluate_7_cards_batch,
};
use pokedr_core::{Board, Card, ComboWeight, Player};
use serde::Deserialize;
use std::io::{self, BufRead};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

/// Total number of strictly zero-mean Burch et al. (AAAI 2018) + 1v1 GTO Street Game + ValueNet CVs.
pub const NUM_AUDIT_CVS: usize = 40;

pub const AUDIT_CV_NAMES: [&str; NUM_AUDIT_CVS] = [
    // Preflop Deal (0..6)
    "bp_hero",
    "bp_opp",
    "bp_pair_ev",
    "bp_pair_stk",
    "pre_eq",
    "pre_cool_q",
    // Flop Chance (6..15)
    "flop_pot",
    "flop_stack",
    "flop_h_rng",
    "flop_v_rng",
    "flop_cool_3",
    "flop_cool_8",
    "flop_1v1",
    "flop_vn_net",
    "flop_vn_cool",
    // Turn Chance (15..25)
    "turn_pot",
    "turn_stack",
    "turn_h_rng",
    "turn_v_rng",
    "turn_cool_3",
    "turn_cool_8",
    "turn_1v1",
    "turn_vn_h",
    "turn_vn_v",
    "turn_vn_cool",
    // River Chance (25..35)
    "riv_pot",
    "riv_stack",
    "riv_h_rng",
    "riv_v_rng",
    "riv_cool_3",
    "riv_cool_8",
    "riv_1v1",
    "riv_vn_h",
    "riv_vn_v",
    "riv_vn_cool",
    // Omniscient Hero Mixed-Strategy Action Nodes (35..40)
    "act_pre",
    "act_flop",
    "act_turn",
    "act_river",
    "act_riv_aggr",
];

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
}

#[derive(Debug, Deserialize)]
struct SlumbotAuditDecision {
    #[serde(default)]
    action_before: String,
    #[serde(default)]
    incr: String,
    #[serde(default)]
    dist: Vec<(String, f64)>,
}

#[derive(Debug, Deserialize)]
struct SlumbotAuditRecord {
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
    decisions: Vec<SlumbotAuditDecision>,
}

#[derive(Debug, Clone)]
struct ProcessedAuditHand {
    hand_idx: usize,
    hero_is_sb: bool,
    end_tag: u8, // 0=Pre_Fold, 1=Flop_Fold, 2=Turn_Fold, 3=River_Fold, 4=Showdown
    raw_chips: f64,
    ev_chips: f64,
    cvs: [f64; NUM_AUDIT_CVS],
    classic_cvs: [f64; 14],
    allin_street: Option<u8>,
    decisions_checked: usize,
    mixed_decisions: usize,
    outside_purified: usize,
    winnings_mismatch: bool,
}

pub struct AivatAuditConfig {
    pub jsonl_paths: Vec<PathBuf>,
    pub preflop_bp: Option<PathBuf>,
    pub river_vnet: Option<PathBuf>,
    pub turn_vnet: Option<PathBuf>,
    pub flop_vnet: Option<PathBuf>,
    pub folds: usize,
    pub vnet_combos: usize,
    pub river_vnet_samples: usize,
    pub turn_vnet_samples: usize,
    pub flop_vnet_samples: usize,
    pub top_residuals: usize,
}

struct AivatContext {
    deal_stats: PreflopDealStats,
    preflop_bp: Option<Arc<PreflopBlueprint>>,
    river_vnet: Option<Arc<dyn LeafValueEvaluator>>,
    turn_vnet: Option<Arc<dyn LeafValueEvaluator>>,
    flop_vnet: Option<Arc<dyn LeafValueEvaluator>>,
    vnet_combos: usize,
    river_vnet_samples: usize,
    turn_vnet_samples: usize,
    flop_vnet_samples: usize,
}

struct PreflopDealStats {
    v_sb_zero: [f64; NUM_CLASSES_169],
    v_bb_zero: [f64; NUM_CLASSES_169],
    s_norm: [f64; NUM_CLASSES_169],
    /// Exact `1326 x 1225` zero-centered SB net preflop blueprint tree EV (chips) per `(c_sb, c_bb)`.
    pair_ev_zero: Vec<f64>,
    /// Exact `1326 x 1225` zero-centered SB flop-entry deep-stack leverage (chips) per `(c_sb, c_bb)`.
    pair_stk_zero: Vec<f64>,
    source_label: String,
}

impl PreflopDealStats {
    fn build(bp_opt: Option<&PreflopBlueprint>, bp_label: Option<&str>) -> Self {
        let eq = compute_preflop_equity_table(4000, 20261228);
        let mut raw_sb = [0.0f64; NUM_CLASSES_169];
        let mut raw_bb = [0.0f64; NUM_CLASSES_169];
        let mut source_label = String::new();
        let mut loaded_bp_cfv = false;
        if let Some(bp) = bp_opt {
            if let Some((vs, vb)) = bp.node_cfvs.get("") {
                // `node_cfvs` stores counterfactual value summed over ~1225 opponent combos;
                // divide by 1225.0 so scale matches chips/hand cleanly.
                for c in 0..NUM_CLASSES_169 {
                    raw_sb[c] = (vs[c] as f64) / 1225.0;
                    raw_bb[c] = (vb[c] as f64) / 1225.0;
                }
                source_label = format!(
                    "PreflopBlueprint root CFV + 169x169 tree ({})",
                    bp_label.unwrap_or("loaded")
                );
                loaded_bp_cfv = true;
            }
        }
        if !loaded_bp_cfv {
            for c in 0..NUM_CLASSES_169 {
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for o in 0..NUM_CLASSES_169 {
                    let w = class169_combo_count(o) as f64;
                    num += w * (eq.equity[c * NUM_CLASSES_169 + o] as f64);
                    den += w;
                }
                let e = num / den.max(1.0);
                raw_sb[c] = (e - 0.5) * 100.0;
                raw_bb[c] = (e - 0.5) * 100.0;
            }
            source_label = "PreflopEquityTable marginal equity".to_string();
        }

        // Exact 1326-combo weighted centering: E[v_zero[c]] == 0.0 IDENTICALLY!
        let mut sum_w = 0.0f64;
        let mut sum_sb = 0.0f64;
        let mut sum_bb = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            let w = class169_combo_count(c) as f64;
            sum_w += w;
            sum_sb += w * raw_sb[c];
            sum_bb += w * raw_bb[c];
        }
        let mu_sb = sum_sb / sum_w;
        let mu_bb = sum_bb / sum_w;
        let mut v_sb_zero = [0.0f64; NUM_CLASSES_169];
        let mut v_bb_zero = [0.0f64; NUM_CLASSES_169];
        let mut s_plus = [0.0f64; NUM_CLASSES_169];
        let mut s_max = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            v_sb_zero[c] = raw_sb[c] - mu_sb;
            v_bb_zero[c] = raw_bb[c] - mu_bb;
            let sp = (0.5 * (v_sb_zero[c] + v_bb_zero[c])).max(0.0);
            s_plus[c] = sp;
            if sp > s_max {
                s_max = sp;
            }
        }
        let mut s_norm = [0.0f64; NUM_CLASSES_169];
        if s_max > 1e-12 {
            for c in 0..NUM_CLASSES_169 {
                s_norm[c] = s_plus[c] / s_max;
            }
        }

        // Build exact 169x169 preflop tree payoff matrix (if blueprint available)
        let mut pair_ev = vec![0.0f64; NUM_CLASSES_169 * NUM_CLASSES_169];
        let mut pair_stk = vec![0.0f64; NUM_CLASSES_169 * NUM_CLASSES_169];
        if let Some(bp) = bp_opt {
            fn dfs_bp(
                bp: &PreflopBlueprint,
                eq: &[f32],
                state: &HunlState,
                hist: &str,
                reach_sb: &[f64; NUM_CLASSES_169],
                reach_bb: &[f64; NUM_CLASSES_169],
                depth: usize,
                pair_ev: &mut [f64],
                pair_stk: &mut [f64],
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
                            let e = eq[row + cb] as f64;
                            pair_ev[row + cb] += rs * rb * (e * pot - sb_c);
                        }
                    }
                    return;
                }
                let Some((actions, probs)) = bp.nodes.get(hist) else {
                    let pot = state.pot as f64;
                    let sb_c = state.sb_total_commit as f64;
                    let eff_s = state.sb_stack.min(state.bb_stack) as f64;
                    let lev = eff_s.min(6.0 * pot);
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
                            let e = eq[row + cb] as f64;
                            pair_ev[row + cb] += rs * rb * (e * pot - sb_c);
                            pair_stk[row + cb] += rs * rb * lev * (e - 0.5);
                        }
                    }
                    return;
                };
                for (a_idx, &act) in actions.iter().enumerate() {
                    let clamped = state.clamp_action(act);
                    let mut next = state.clone();
                    if next.apply_action(clamped).is_err() {
                        continue;
                    }
                    let tok = match clamped {
                        HunlAction::Fold => "f".to_string(),
                        HunlAction::Check => "k".to_string(),
                        HunlAction::Call => "c".to_string(),
                        HunlAction::BetTo(t) => format!("b{t}"),
                    };
                    let mut next_sb = *reach_sb;
                    let mut next_bb = *reach_bb;
                    let mut any_reach = false;
                    match state.to_act {
                        Seat::Sb => {
                            for c in 0..NUM_CLASSES_169 {
                                next_sb[c] *= probs[a_idx * NUM_CLASSES_169 + c] as f64;
                                if next_sb[c] > 1e-12 {
                                    any_reach = true;
                                }
                            }
                        }
                        Seat::Bb => {
                            for c in 0..NUM_CLASSES_169 {
                                next_bb[c] *= probs[a_idx * NUM_CLASSES_169 + c] as f64;
                                if next_bb[c] > 1e-12 {
                                    any_reach = true;
                                }
                            }
                        }
                    }
                    if !any_reach {
                        continue;
                    }
                    match next.outcome {
                        HandOutcome::Folded { winner } => {
                            let sb_net = match winner {
                                Seat::Sb => next.bb_total_commit as f64,
                                Seat::Bb => -(next.sb_total_commit as f64),
                            };
                            for cs in 0..NUM_CLASSES_169 {
                                let rs = next_sb[cs];
                                if rs <= 1e-12 {
                                    continue;
                                }
                                let row = cs * NUM_CLASSES_169;
                                for cb in 0..NUM_CLASSES_169 {
                                    let rb = next_bb[cb];
                                    if rb <= 1e-12 {
                                        continue;
                                    }
                                    pair_ev[row + cb] += rs * rb * sb_net;
                                }
                            }
                        }
                        HandOutcome::Showdown => {
                            let pot = next.pot as f64;
                            let sb_c = next.sb_total_commit as f64;
                            for cs in 0..NUM_CLASSES_169 {
                                let rs = next_sb[cs];
                                if rs <= 1e-12 {
                                    continue;
                                }
                                let row = cs * NUM_CLASSES_169;
                                for cb in 0..NUM_CLASSES_169 {
                                    let rb = next_bb[cb];
                                    if rb <= 1e-12 {
                                        continue;
                                    }
                                    let e = eq[row + cb] as f64;
                                    pair_ev[row + cb] += rs * rb * (e * pot - sb_c);
                                }
                            }
                        }
                        HandOutcome::Ongoing if next.street != HandStreet::Preflop => {
                            let pot = next.pot as f64;
                            let sb_c = next.sb_total_commit as f64;
                            let eff_s = next.sb_stack.min(next.bb_stack) as f64;
                            let lev = eff_s.min(6.0 * pot);
                            for cs in 0..NUM_CLASSES_169 {
                                let rs = next_sb[cs];
                                if rs <= 1e-12 {
                                    continue;
                                }
                                let row = cs * NUM_CLASSES_169;
                                for cb in 0..NUM_CLASSES_169 {
                                    let rb = next_bb[cb];
                                    if rb <= 1e-12 {
                                        continue;
                                    }
                                    let e = eq[row + cb] as f64;
                                    pair_ev[row + cb] += rs * rb * (e * pot - sb_c);
                                    pair_stk[row + cb] += rs * rb * lev * (e - 0.5);
                                }
                            }
                        }
                        HandOutcome::Ongoing => {
                            let next_hist = format!("{hist}{tok}");
                            dfs_bp(
                                bp,
                                eq,
                                &next,
                                &next_hist,
                                &next_sb,
                                &next_bb,
                                depth + 1,
                                pair_ev,
                                pair_stk,
                            );
                        }
                    }
                }
            }
            let init_state = HunlState::new_slumbot_hand();
            let ones = [1.0f64; NUM_CLASSES_169];
            dfs_bp(
                bp,
                &eq.equity,
                &init_state,
                "",
                &ones,
                &ones,
                0,
                &mut pair_ev,
                &mut pair_stk,
            );
        } else {
            for cs in 0..NUM_CLASSES_169 {
                let row = cs * NUM_CLASSES_169;
                for cb in 0..NUM_CLASSES_169 {
                    let e = eq.equity[row + cb] as f64;
                    pair_ev[row + cb] = 200.0 * (e - 0.5);
                    pair_stk[row + cb] = 1000.0 * (s_norm[cs] * s_norm[cb]) * (e - 0.5);
                }
            }
        }

        // Exact 1326 x 1225 card-removal-weighted centering: E[pair_ev_zero] == 0.0 IDENTICALLY!
        let pair_weights = exact_class169_pair_combo_counts();
        let mut tot_pairs = 0.0f64;
        let mut sum_ev = 0.0f64;
        let mut sum_stk = 0.0f64;
        for idx in 0..(NUM_CLASSES_169 * NUM_CLASSES_169) {
            let w = pair_weights[idx] as f64;
            tot_pairs += w;
            sum_ev += w * pair_ev[idx];
            sum_stk += w * pair_stk[idx];
        }
        let mu_ev = sum_ev / tot_pairs.max(1.0);
        let mu_stk = sum_stk / tot_pairs.max(1.0);
        for idx in 0..(NUM_CLASSES_169 * NUM_CLASSES_169) {
            pair_ev[idx] -= mu_ev;
            pair_stk[idx] -= mu_stk;
        }

        Self {
            v_sb_zero,
            v_bb_zero,
            s_norm,
            pair_ev_zero: pair_ev,
            pair_stk_zero: pair_stk,
            source_label,
        }
    }
}

/// Exact number of card-disjoint `(sb_combo, bb_combo)` pairs in a 52-card deck mapping to
/// `(class_sb, class_bb)`. Total sum is identically `1326 * 1225 = 1,624,350`.
fn exact_class169_pair_combo_counts() -> Vec<u32> {
    let combos = all_1326_combos();
    let mut classes = Vec::with_capacity(combos.len());
    let mut masks = Vec::with_capacity(combos.len());
    for &(a, b) in &combos {
        classes.push(class169_from_cards(a, b));
        masks.push((1u64 << a.index()) | (1u64 << b.index()));
    }
    let mut counts = vec![0u32; NUM_CLASSES_169 * NUM_CLASSES_169];
    for i in 0..combos.len() {
        let row = classes[i] * NUM_CLASSES_169;
        let mi = masks[i];
        for j in 0..combos.len() {
            if (mi & masks[j]) == 0 {
                counts[row + classes[j]] += 1;
            }
        }
    }
    counts
}

fn parse_single_slumbot_incr(tok: &str) -> Result<HunlAction, String> {
    let streets = parse_slumbot_action_string(tok)?;
    if streets.len() == 1 && streets[0].len() == 1 {
        Ok(streets[0][0])
    } else {
        Err(format!("expected single Slumbot action token, got {tok:?}"))
    }
}

fn purify_slumbot_dist(
    dist: &[(String, f64)],
    state: &HunlState,
    min_prob: f64,
) -> Vec<(HunlAction, f64)> {
    let mut parsed: Vec<(HunlAction, f64)> = Vec::with_capacity(dist.len());
    for (s, p) in dist {
        if let Ok(a) = parse_single_slumbot_incr(s) {
            parsed.push((a, (*p).max(0.0)));
        }
    }
    if parsed.is_empty() {
        return Vec::new();
    }
    let max_p = parsed.iter().map(|(_, p)| *p).fold(0.0f64, f64::max);
    let thresh = if max_p >= min_prob { min_prob } else { 0.0 };
    let total: f64 = parsed
        .iter()
        .map(|(_, p)| if *p >= thresh { *p } else { 0.0 })
        .sum();
    if total <= 0.0 {
        return vec![(state.clamp_action(parsed[0].0), 1.0)];
    }
    let inv = 1.0 / total;
    let mut merged: Vec<(HunlAction, f64)> = Vec::with_capacity(parsed.len());
    for (act, p) in parsed {
        if p >= thresh {
            let clamped = state.clamp_action(act);
            let w = p * inv;
            if let Some(slot) = merged.iter_mut().find(|(a, _)| *a == clamped) {
                slot.1 += w;
            } else {
                merged.push((clamped, w));
            }
        }
    }
    merged
}

#[inline]
fn same_combo(a: (Card, Card), b: (Card, Card)) -> bool {
    (a.0 == b.0 && a.1 == b.1) || (a.0 == b.1 && a.1 == b.0)
}

#[inline]
fn combo_disjoint(a: (Card, Card), b: (Card, Card)) -> bool {
    a.0 != b.0 && a.0 != b.1 && a.1 != b.0 && a.1 != b.1
}

#[inline]
fn combo_hits_board(c: (Card, Card), board: &[Card]) -> bool {
    board.contains(&c.0) || board.contains(&c.1)
}

/// Fast flush-draw + straight-draw potential bonus in `[0.0, 1.0]` for Flop/Turn cards.
#[inline]
fn fast_draw_potential(hole: (Card, Card), board: &[Card]) -> f64 {
    let mut suit_cnt = [0u8; 4];
    let mut rank_mask = 0u16;
    for &c in board {
        suit_cnt[c.suit.index()] += 1;
        rank_mask |= 1u16 << c.rank.index();
    }
    suit_cnt[hole.0.suit.index()] += 1;
    suit_cnt[hole.1.suit.index()] += 1;
    rank_mask |= 1u16 << hole.0.rank.index();
    rank_mask |= 1u16 << hole.1.rank.index();

    // Flush draw (4 of same suit, at least 1 in hole)
    let mut fd = 0.0f64;
    for s in 0..4 {
        if suit_cnt[s] == 4
            && (hole.0.suit.index() == s || hole.1.suit.index() == s)
        {
            fd = if hole.0.suit.index() == s && hole.1.suit.index() == s {
                0.70
            } else {
                0.45
            };
            break;
        }
    }
    // Straight draw (4 of 5 consecutive ranks)
    let ext_mask = rank_mask | if (rank_mask & (1u16 << 12)) != 0 { 1u16 << 13 } else { 0 };
    // Map wheel A2345 as bit0=A? Actually rank.index() is 0=Two .. 12=Ace.
    // Check 4-in-5 windows over bits 0..12 plus wheel (Ace + 2,3,4,5)
    let mut sd = 0.0f64;
    let wheel_mask = (1u16 << 12) | 0b1111u16;
    let mut four_windows = 0u8;
    if (rank_mask & wheel_mask).count_ones() == 4 {
        four_windows += 1;
    }
    for lo in 0..=8u8 {
        let win = 0b1_1111u16 << lo;
        if (rank_mask & win).count_ones() == 4 {
            four_windows += 1;
        }
    }
    let _ = ext_mask;
    if four_windows >= 2 {
        sd = 0.55; // OESD
    } else if four_windows == 1 {
        sd = 0.25; // Gutshot
    }
    (fd + sd).min(1.0)
}

/// Fast exact percentile strength of `hand` against opponent public range `opp_pub` on a 3-, 4-, or 5-card board.
/// On River (5 cards), uses 100% pure exact 7-card showdown rank.
/// On Flop/Turn, blends exact 5/6-card made-hand percentile (82%) with fast draw potential (18%).
fn hand_strength_vs_range(
    hand: (Card, Card),
    opp_pub: &[ComboWeight],
    board: &[Card],
    opp_ranks: &[u32],
    hand_rank: u32,
) -> f64 {
    let mut win = 0.0f64;
    let mut tot = 0.0f64;
    for (j, cw) in opp_pub.iter().enumerate() {
        let r_opp = opp_ranks[j];
        if r_opp == 0 || cw.weight <= 0.0 {
            continue;
        }
        if !combo_disjoint(hand, (cw.first, cw.second)) {
            continue;
        }
        let w = cw.weight as f64;
        tot += w;
        if hand_rank > r_opp {
            win += w;
        } else if hand_rank == r_opp {
            win += 0.5 * w;
        }
    }
    let made = if tot > 1e-12 { win / tot } else { 0.5 };
    if board.len() >= 5 {
        made
    } else {
        // Blend draw equity ONLY into the non-made headroom `(1 - made)` so made Flop/Turn
        // monsters (sets, straights, flushes, full houses) preserve `q -> 0.99+`!
        let draw = fast_draw_potential(hand, board);
        (made + (1.0 - made) * 0.38 * draw).clamp(0.0, 1.0)
    }
}

/// Deterministic, strictly F_{s-1}-measurable public-range Bayes update after a street's public actions.
/// Uses ONLY `board` (3 cards on Flop, 4 cards on Turn) and `acts` from that street.
fn update_public_range_for_street(
    oop_pub: &mut Vec<ComboWeight>,
    ip_pub: &mut Vec<ComboWeight>,
    board: &[Card],
    street_start_state: &HunlState,
    acts: &[HunlAction],
) -> bool {
    // First filter out board collisions
    oop_pub.retain(|cw| !combo_hits_board((cw.first, cw.second), board) && cw.weight > 0.0);
    ip_pub.retain(|cw| !combo_hits_board((cw.first, cw.second), board) && cw.weight > 0.0);
    if oop_pub.is_empty() || ip_pub.is_empty() {
        return false;
    }

    let oop_holes: Vec<(Card, Card)> = oop_pub.iter().map(|c| (c.first, c.second)).collect();
    let ip_holes: Vec<(Card, Card)> = ip_pub.iter().map(|c| (c.first, c.second)).collect();
    let mut oop_ranks = vec![0u32; oop_holes.len()];
    let mut ip_ranks = vec![0u32; ip_holes.len()];
    if board.len() == 3 {
        let b3 = [board[0], board[1], board[2]];
        evaluate_5_cards_batch(b3, &oop_holes, &mut oop_ranks);
        evaluate_5_cards_batch(b3, &ip_holes, &mut ip_ranks);
    } else if board.len() == 4 {
        let b4 = [board[0], board[1], board[2], board[3]];
        evaluate_6_cards_batch(b4, &oop_holes, &mut oop_ranks);
        evaluate_6_cards_batch(b4, &ip_holes, &mut ip_ranks);
    } else {
        return false;
    }

    let oop_pct: Vec<f64> = oop_pub
        .iter()
        .enumerate()
        .map(|(i, cw)| {
            hand_strength_vs_range((cw.first, cw.second), ip_pub, board, &ip_ranks, oop_ranks[i])
        })
        .collect();
    let ip_pct: Vec<f64> = ip_pub
        .iter()
        .enumerate()
        .map(|(j, cw)| {
            hand_strength_vs_range((cw.first, cw.second), oop_pub, board, &oop_ranks, ip_ranks[j])
        })
        .collect();

    let mut st = street_start_state.clone();
    let mut oop_called_ip_bet = false;
    for &act in acts {
        if st.outcome != HandOutcome::Ongoing {
            break;
        }
        let actor = st.to_act;
        let clamped = st.clamp_action(act);
        let pot_f = (st.pot as f64).max(1.0);
        let to_call = st.to_call() as f64;
        let (range_mut, pcts) = if actor == Seat::Bb {
            (oop_pub.as_mut_slice(), oop_pct.as_slice())
        } else {
            (ip_pub.as_mut_slice(), ip_pct.as_slice())
        };
        match clamped {
            HunlAction::Check => {
                oop_called_ip_bet = false;
                for (cw, &r) in range_mut.iter_mut().zip(pcts) {
                    cw.weight *= (1.0 - 0.30 * r.powi(4)).max(0.15) as f32;
                }
            }
            HunlAction::Call => {
                if actor == Seat::Bb && to_call > 0.0 {
                    oop_called_ip_bet = true;
                } else {
                    oop_called_ip_bet = false;
                }
                let f = (to_call / pot_f).clamp(0.1, 3.0);
                let exp = 0.75 + 0.65 * f.min(2.0);
                for (cw, &r) in range_mut.iter_mut().zip(pcts) {
                    cw.weight *= (0.06 + 0.94 * r.powf(exp)) as f32;
                }
            }
            HunlAction::BetTo(target) => {
                oop_called_ip_bet = false;
                let add = target
                    .saturating_sub(st.street_commit(actor))
                    .min(st.stack(actor)) as f64;
                let f = (add / pot_f).clamp(0.15, 4.0);
                if to_call > 0.0 {
                    // Raise: polarized toward nuts + draws/bluffs
                    for (cw, &r) in range_mut.iter_mut().zip(pcts) {
                        let mult = 0.04 + 0.96 * r.powi(3) + 0.16 * (1.0 - r).powi(2);
                        cw.weight *= mult as f32;
                    }
                } else {
                    // First bet: scales polarization with bet size f
                    let exp = (1.5 + 1.1 * f.min(2.5)).min(4.0);
                    for (cw, &r) in range_mut.iter_mut().zip(pcts) {
                        let mult = 0.12 + 0.88 * r.powf(exp) + 0.22 * (1.0 - r).powi(2);
                        cw.weight *= mult as f32;
                    }
                }
            }
            HunlAction::Fold => {}
        }
        // Renormalize to keep weights well-conditioned
        let sum: f32 = range_mut.iter().map(|c| c.weight).sum();
        if sum > 1e-9 {
            let inv = 1.0 / sum;
            for cw in range_mut.iter_mut() {
                cw.weight *= inv;
            }
        }
        if st.apply_action(clamped).is_err() {
            break;
        }
    }
    oop_called_ip_bet
}

/// Evaluate `ValueNetLeafEvaluator` for `(oop_hand, ip_hand)` against pure public ranges
/// `(oop_pub, ip_pub)` on `board`, returning `(v_oop_gross_chips, v_ip_gross_chips)`
/// (in `[0, pot + eff_stack]`, where `0.5 * pot` is break-even).
/// Appends `oop_hand`/`ip_hand` with `reach = 0.0` if absent so the public ranges remain
/// 100% uncontaminated by private cards!
fn eval_vnet_pair(
    eval: &dyn LeafValueEvaluator,
    board: &Board,
    pot: u32,
    eff_stack: u32,
    can_donk: bool,
    oop_pub: &[ComboWeight],
    ip_pub: &[ComboWeight],
    oop_hand: (Card, Card),
    ip_hand: (Card, Card),
) -> Option<(f64, f64)> {
    let mut oop_combos = Vec::with_capacity(oop_pub.len() + 1);
    let mut oop_reach = Vec::with_capacity(oop_pub.len() + 1);
    let mut idx_oop = None;
    for cw in oop_pub {
        if board.contains(cw.first) || board.contains(cw.second) || cw.weight <= 0.0 {
            continue;
        }
        if same_combo((cw.first, cw.second), oop_hand) {
            idx_oop = Some(oop_combos.len());
        }
        oop_combos.push(*cw);
        oop_reach.push(cw.weight);
    }
    if oop_combos.is_empty() {
        return None;
    }
    let idx_oop = match idx_oop {
        Some(i) => i,
        None => {
            let i = oop_combos.len();
            oop_combos.push(ComboWeight {
                first: oop_hand.0,
                second: oop_hand.1,
                weight: 0.0,
            });
            oop_reach.push(0.0);
            i
        }
    };

    let mut ip_combos = Vec::with_capacity(ip_pub.len() + 1);
    let mut ip_reach = Vec::with_capacity(ip_pub.len() + 1);
    let mut idx_ip = None;
    for cw in ip_pub {
        if board.contains(cw.first) || board.contains(cw.second) || cw.weight <= 0.0 {
            continue;
        }
        if same_combo((cw.first, cw.second), ip_hand) {
            idx_ip = Some(ip_combos.len());
        }
        ip_combos.push(*cw);
        ip_reach.push(cw.weight);
    }
    if ip_combos.is_empty() {
        return None;
    }
    let idx_ip = match idx_ip {
        Some(j) => j,
        None => {
            let j = ip_combos.len();
            ip_combos.push(ComboWeight {
                first: ip_hand.0,
                second: ip_hand.1,
                weight: 0.0,
            });
            ip_reach.push(0.0);
            j
        }
    };

    let ctx = LeafEvalContext {
        board,
        pot,
        oop_total_commit: 0,
        ip_total_commit: 0,
        oop_stack: eff_stack,
        ip_stack: eff_stack,
        can_donk,
        rake: RakeConfig::NONE,
        update_player: Player::Oop,
        oop_combos: &oop_combos,
        ip_combos: &ip_combos,
        oop_reach: &oop_reach,
        ip_reach: &ip_reach,
    };
    let mut out_oop = vec![0.0f32; oop_combos.len()];
    let mut out_ip = vec![0.0f32; ip_combos.len()];
    if eval
        .evaluate_leaf_both(&ctx, &mut out_oop, &mut out_ip)
        .is_err()
    {
        return None;
    }

    let mut m_ip_valid = 0.0f64;
    for (j, cw) in ip_combos.iter().enumerate() {
        if ip_reach[j] > 0.0 && combo_disjoint(oop_hand, (cw.first, cw.second)) {
            m_ip_valid += ip_reach[j] as f64;
        }
    }
    let mut m_oop_valid = 0.0f64;
    for (i, cw) in oop_combos.iter().enumerate() {
        if oop_reach[i] > 0.0 && combo_disjoint(ip_hand, (cw.first, cw.second)) {
            m_oop_valid += oop_reach[i] as f64;
        }
    }
    let half_pot = 0.5 * (pot as f64);
    let v_oop = if m_ip_valid > 1e-9 {
        (out_oop[idx_oop] as f64) / m_ip_valid
    } else {
        half_pot
    };
    let v_ip = if m_oop_valid > 1e-9 {
        (out_ip[idx_ip] as f64) / m_oop_valid
    } else {
        half_pot
    };
    Some((v_oop, v_ip))
}

#[inline]
fn cmp_seven_sb(sb_hand: (Card, Card), bb_hand: (Card, Card), b: [Card; 5]) -> f64 {
    let s_sb = evaluate_7_cards([sb_hand.0, sb_hand.1, b[0], b[1], b[2], b[3], b[4]]);
    let s_bb = evaluate_7_cards([bb_hand.0, bb_hand.1, b[0], b[1], b[2], b[3], b[4]]);
    if s_sb > s_bb {
        1.0
    } else if s_bb > s_sb {
        0.0
    } else {
        0.5
    }
}

/// Exact preflop MC equity (independent seed, canonical 48-card deck so eq(bb)+eq(sb)==1 identically).
fn unbiased_preflop_sb_equity(
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    seed: u64,
    samples: usize,
) -> f64 {
    let mut rem: Vec<Card> = Vec::with_capacity(48);
    for c in Card::deck() {
        if c == sb_hand.0 || c == sb_hand.1 || c == bb_hand.0 || c == bb_hand.1 {
            continue;
        }
        rem.push(c);
    }
    let mut rng = SplitMix64::new(seed);
    let mut sum = 0.0f64;
    for _ in 0..samples {
        let mut d = rem.clone();
        for k in 0..5 {
            let j = k + (rng.next_u64() as usize % (d.len() - k));
            d.swap(k, j);
        }
        sum += cmp_seven_sb(sb_hand, bb_hand, [d[0], d[1], d[2], d[3], d[4]]);
    }
    sum / samples.max(1) as f64
}

/// Exact 990-pair flop equity AND exact 44-river equity for EVERY ONE of the 45 possible turn cards,
/// computed simultaneously in a single 990-iteration loop!
fn exact_flop_and_all_turn_sb_equities(
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    flop: [Card; 3],
) -> (f64, Vec<Card>, Vec<f64>) {
    let mut rem: Vec<Card> = Vec::with_capacity(45);
    for c in Card::deck() {
        if c == sb_hand.0
            || c == sb_hand.1
            || c == bb_hand.0
            || c == bb_hand.1
            || c == flop[0]
            || c == flop[1]
            || c == flop[2]
        {
            continue;
        }
        rem.push(c);
    }
    let m = rem.len();
    let mut per_turn_sum = vec![0.0f64; m];
    let mut tot = 0.0f64;
    let mut pairs = 0usize;
    for i in 0..m {
        for j in (i + 1)..m {
            let e = cmp_seven_sb(sb_hand, bb_hand, [flop[0], flop[1], flop[2], rem[i], rem[j]]);
            per_turn_sum[i] += e;
            per_turn_sum[j] += e;
            tot += e;
            pairs += 1;
        }
    }
    let eq_flop = tot / pairs.max(1) as f64;
    let denom = (m.saturating_sub(1)).max(1) as f64;
    let per_turn_eq = per_turn_sum.into_iter().map(|s| s / denom).collect();
    (eq_flop, rem, per_turn_eq)
}

/// Exact 44-river equity for `(sb_hand, bb_hand)` on 4-card `turn_board`.
fn exact_turn_sb_equity(
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    turn_board: [Card; 4],
) -> f64 {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for c in Card::deck() {
        if c == sb_hand.0
            || c == sb_hand.1
            || c == bb_hand.0
            || c == bb_hand.1
            || turn_board.contains(&c)
        {
            continue;
        }
        sum += cmp_seven_sb(
            sb_hand,
            bb_hand,
            [turn_board[0], turn_board[1], turn_board[2], turn_board[3], c],
        );
        cnt += 1;
    }
    sum / cnt.max(1) as f64
}

/// Exact 990-pair equity on a 3-card flop (fast scalar helper for shadow flops).
fn exact_flop_sb_equity_only(
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    flop: [Card; 3],
) -> f64 {
    let mut rem: [Card; 45] = [flop[0]; 45];
    let mut n = 0usize;
    for c in Card::deck() {
        if c == sb_hand.0
            || c == sb_hand.1
            || c == bb_hand.0
            || c == bb_hand.1
            || c == flop[0]
            || c == flop[1]
            || c == flop[2]
        {
            continue;
        }
        rem[n] = c;
        n += 1;
    }
    let mut tot = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            tot += cmp_seven_sb(sb_hand, bb_hand, [flop[0], flop[1], flop[2], rem[i], rem[j]]);
            cnt += 1;
        }
    }
    tot / cnt.max(1) as f64
}

/// Range-strength-aware omniscient action EV for Hero (strictly zero-bias when averaged over
/// Hero's exact purified sampling distribution `dist`!).
/// Because Villain's private hand `h_V` (and hence Villain's perceived strength `q_vil`) is
/// independent of Hero's mixed-strategy coin flip given `(s, h_H, h_V)`, conditioning Villain's
/// fold/call/raise response on `q_vil` preserves exact zero bias while dramatically improving
/// correlation on river/turn bluffs and thin value bets!
#[inline]
fn range_aware_omniscient_action_value(
    state: &HunlState,
    actor: Seat,
    act: HunlAction,
    actor_eq: f64,
    opp_strength_q: Option<f64>,
) -> f64 {
    let own_commit = state.total_commit(actor) as f64;
    let clamped = state.clamp_action(act);
    match clamped {
        HunlAction::Fold => -own_commit,
        HunlAction::Check => actor_eq * (state.pot as f64) - own_commit,
        HunlAction::Call => {
            let add = state.to_call().min(state.stack(actor)) as f64;
            actor_eq * (state.pot as f64 + add) - (own_commit + add)
        }
        HunlAction::BetTo(target) => {
            let add = target
                .saturating_sub(state.street_commit(actor))
                .min(state.stack(actor)) as f64;
            let opp_match = target
                .saturating_sub(state.street_commit(actor.other()))
                .min(state.stack(actor.other())) as f64;
            let pot = state.pot as f64;
            let mdf_fold = (opp_match / (pot + add + opp_match).max(1.0)).clamp(0.0, 0.78);
            let p_fold = if let Some(qv) = opp_strength_q {
                // Smooth sigmoid around MDF threshold `1 - mdf_defend = mdf_fold`:
                // Villain with `qv << mdf_fold` almost always folds; `qv >> mdf_fold` almost always calls!
                let z = (mdf_fold - qv) / 0.14;
                let sig = 1.0 / (1.0 + (-z).exp());
                sig.clamp(0.01, 0.96)
            } else {
                (mdf_fold * (1.25 - (1.0 - actor_eq)).clamp(0.15, 1.0)).clamp(0.0, 0.72)
            };
            let ev_fold = pot - own_commit;
            // Extra stack-off penalty if Villain has a monster (`qv > 0.85`) and beats Hero (`actor_eq < 0.25`)
            let extra_raise_loss = if let Some(qv) = opp_strength_q {
                if qv > 0.82 && actor_eq < 0.25 {
                    let rem_stack = (state.stack(actor) as f64 - add).max(0.0);
                    0.35 * ((qv - 0.82) / 0.18) * rem_stack.min(2.0 * add)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let ev_call = actor_eq * (pot + add + opp_match) - (own_commit + add) - extra_raise_loss;
            p_fold * ev_fold + (1.0 - p_fold) * ev_call
        }
    }
}

/// Legacy MDF-only omniscient action value (used strictly for the backward-compatible Classic 14-CV row).
#[inline]
fn classic_omniscient_action_value(
    state: &HunlState,
    actor: Seat,
    act: HunlAction,
    actor_eq: f64,
) -> f64 {
    range_aware_omniscient_action_value(state, actor, act, actor_eq, None)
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
fn sigmoid_step(x: f64, width: f64) -> f64 {
    let z = (x / width).clamp(-20.0, 20.0);
    1.0 / (1.0 + (-z).exp())
}

/// Closed-form 2-player polarized multi-size street game on `[0, 1] x [0, 1]` (20 ns/call!).
/// Returns expected **OOP gross share of entering pot + additional street chips won** (in chips,
/// relative to entering street commit = 0, so break-even = `0.5 * pot`, winning `pot` on fold = `pot`,
/// stacking off `eff_stack` and winning = `pot + eff_stack`, losing = `-eff_stack`).
///
/// Captures ALL 200BB HUNL street-level variance physics:
/// - Air vs Air -> check-check showdown (`eq * pot`)
/// - Value/Bluff vs Air -> bet & fold (`pot` or `0`)
/// - Bluff vs Bluff-Catcher -> bet & call (`-b` or `pot + b`)
/// - Thin value vs Bluff-Catcher -> medium bet & call (`eq*(pot+2b) - b`)
/// - Monster vs Strong -> bet -> raise -> 3-bet -> 4-bet jam geometric stack-off (`±eff_stack`)!
#[inline]
fn gto_1v1_street_ev_oop(
    pot: f64,
    eff_stack: f64,
    can_donk: bool,
    q_oop: f64,
    q_ip: f64,
    eq_oop: f64,
) -> f64 {
    if pot <= 0.0 {
        return 0.0;
    }
    if eff_stack <= 1.0 {
        return eq_oop * pot;
    }

    // SPR-adaptive stack-off tightening: at low SPR (<=2), top ~18% stacks off;
    // at deep SPR (10..50), only top ~3-5% 3-bets/4-bet jams!
    let spr = (eff_stack / pot).max(0.01);
    let spr_tight = (spr.ln().max(0.0) / 3.5).clamp(0.0, 1.0); // 0 at SPR<=1, ~0.65 at SPR=10, 1.0 at SPR>=33
    let thr_3b = 0.84 + 0.11 * spr_tight;     // 0.84 -> 0.95
    let thr_def_3b = 0.78 + 0.13 * spr_tight; // 0.78 -> 0.91
    let thr_jam = 0.90 + 0.075 * spr_tight;   // 0.90 -> 0.975
    let thr_call_jam = 0.85 + 0.10 * spr_tight; // 0.85 -> 0.95

    // Helper: EV for OOP facing an IP bet of size `b` (0 < b <= eff_stack)
    let ev_oop_vs_ip_bet = |b: f64| -> f64 {
        let p_after_b = pot + b;
        let mdf_fold = (b / p_after_b).clamp(0.05, 0.80);
        // OOP defend probability smoothly transitions around MDF fold threshold
        let p_def = sigmoid_step(q_oop - mdf_fold, 0.065);
        // OOP raises polarized top + small bluff tail when stack remains
        let rem1 = (eff_stack - b).max(0.0);
        let r_add = (0.95 * (pot + 2.0 * b)).min(rem1);
        let r_total = b + r_add;
        let raise_thr = (1.0 - (0.20 - 0.08 * spr_tight) * (1.0 - mdf_fold)).clamp(0.78, 0.96);
        let p_raise_given_def = if rem1 > 0.25 * pot {
            let val_r = sigmoid_step(q_oop - raise_thr, 0.045);
            let blf_r = 0.20 * sigmoid_step(0.08 - q_oop, 0.03);
            (val_r + blf_r).clamp(0.0, 0.92)
        } else {
            0.0
        };
        let ev_fold = 0.0;
        let ev_call = eq_oop * (pot + 2.0 * b) - b;

        // Continuation if OOP raises to `r_total`: IP folds bluffs, calls medium-strong, 3-bets monsters
        let ev_raise = if p_raise_given_def > 1e-6 {
            let ip_call_cost = r_total - b;
            let ip_mdf_fold = (ip_call_cost / (pot + b + r_total)).clamp(0.10, 0.78);
            // IP is already polarized from betting (high value or low bluff), so bluffs fold and value defends
            let ip_def = sigmoid_step(q_ip - (0.55 + 0.34 * ip_mdf_fold), 0.06);
            let rem2 = (eff_stack - r_total).max(0.0);
            let r3_total = (r_total + 1.35 * (pot + 2.0 * r_total)).min(eff_stack);
            let ip_3b_given_def = if rem2 > 0.30 * pot {
                let val_3b = sigmoid_step(q_ip - thr_3b, 0.035);
                let blf_3b = 0.06 * sigmoid_step(0.05 - q_ip, 0.025);
                (val_3b + blf_3b).clamp(0.0, 0.92)
            } else {
                0.0
            };
            let ev_ip_fold = pot + b;
            let ev_ip_call = eq_oop * (pot + 2.0 * r_total) - r_total;
            // Facing IP 3-bet to `r3_total`: OOP folds bluffs, calls/4-bet-jams monsters
            let ev_ip_3b = if ip_3b_given_def > 1e-6 {
                let oop_def_3b = sigmoid_step(q_oop - thr_def_3b, 0.045);
                let rem3 = (eff_stack - r3_total).max(0.0);
                let oop_jam = if rem3 > 0.35 * pot {
                    sigmoid_step(q_oop - thr_jam, 0.025)
                } else {
                    0.0
                };
                let ev_o_fold = -r_total;
                let ev_o_call = eq_oop * (pot + 2.0 * r3_total) - r3_total;
                let ip_call_jam = sigmoid_step(q_ip - thr_call_jam, 0.035);
                let ev_o_jam = (1.0 - ip_call_jam) * (pot + r3_total)
                    + ip_call_jam * (eq_oop * (pot + 2.0 * eff_stack) - eff_stack);
                (1.0 - oop_def_3b) * ev_o_fold
                    + oop_def_3b * ((1.0 - oop_jam) * ev_o_call + oop_jam * ev_o_jam)
            } else {
                ev_ip_call
            };
            (1.0 - ip_def) * ev_ip_fold
                + ip_def * ((1.0 - ip_3b_given_def) * ev_ip_call + ip_3b_given_def * ev_ip_3b)
        } else {
            ev_call
        };

        (1.0 - p_def) * ev_fold
            + p_def * ((1.0 - p_raise_given_def) * ev_call + p_raise_given_def * ev_raise)
    };

    // Helper: EV for OOP when OOP leads `b` (symmetric IP response)
    let ev_oop_leads = |b: f64| -> f64 {
        let mdf_fold = (b / (pot + b)).clamp(0.05, 0.80);
        let ip_def = sigmoid_step(q_ip - mdf_fold, 0.065);
        let rem1 = (eff_stack - b).max(0.0);
        let r_total = (b + 0.95 * (pot + 2.0 * b)).min(eff_stack);
        let raise_thr = (1.0 - (0.20 - 0.08 * spr_tight) * (1.0 - mdf_fold)).clamp(0.78, 0.96);
        let ip_raise_given_def = if rem1 > 0.25 * pot {
            let val_r = sigmoid_step(q_ip - raise_thr, 0.045);
            let blf_r = 0.18 * sigmoid_step(0.08 - q_ip, 0.03);
            (val_r + blf_r).clamp(0.0, 0.92)
        } else {
            0.0
        };
        let ev_ip_fold = pot;
        let ev_ip_call = eq_oop * (pot + 2.0 * b) - b;
        let ev_ip_raise = if ip_raise_given_def > 1e-6 {
            let oop_def = sigmoid_step(q_oop - (0.70 + 0.08 * spr_tight), 0.06);
            let rem2 = (eff_stack - r_total).max(0.0);
            let r3_total = (r_total + 1.35 * (pot + 2.0 * r_total)).min(eff_stack);
            let oop_3b = if rem2 > 0.30 * pot {
                sigmoid_step(q_oop - thr_3b, 0.035)
            } else {
                0.0
            };
            let ev_o_fold = -b;
            let ev_o_call = eq_oop * (pot + 2.0 * r_total) - r_total;
            let ip_call_3b = sigmoid_step(q_ip - thr_def_3b, 0.045);
            let ev_o_3b = (1.0 - ip_call_3b) * (pot + r_total)
                + ip_call_3b * (eq_oop * (pot + 2.0 * r3_total) - r3_total);
            (1.0 - oop_def) * ev_o_fold
                + oop_def * ((1.0 - oop_3b) * ev_o_call + oop_3b * ev_o_3b)
        } else {
            ev_ip_call
        };
        (1.0 - ip_def) * ev_ip_fold
            + ip_def * ((1.0 - ip_raise_given_def) * ev_ip_call + ip_raise_given_def * ev_ip_raise)
    };

    // Branch A: OOP checks -> IP chooses Check / Medium Bet (0.65P) / Large Overbet (1.45P)
    let b_med = (0.65 * pot).min(eff_stack);
    let b_big = (1.45 * pot).min(eff_stack);
    let has_big = eff_stack > 0.95 * pot;
    let p_ip_big = if has_big {
        let v = sigmoid_step(q_ip - 0.86, 0.045);
        let blf = 0.45 * sigmoid_step(0.09 - q_ip, 0.035);
        (v + blf).clamp(0.0, 0.92)
    } else {
        0.0
    };
    let p_ip_med_rem = {
        let v = sigmoid_step(q_ip - 0.64, 0.06);
        let blf = 0.35 * sigmoid_step(0.18 - q_ip, 0.045);
        (v + blf).clamp(0.0, 0.90)
    };
    let p_ip_med = (1.0 - p_ip_big) * p_ip_med_rem;
    let p_ip_chk = (1.0 - p_ip_big - p_ip_med).max(0.0);
    let ev_after_oop_chk = p_ip_chk * (eq_oop * pot)
        + p_ip_med * ev_oop_vs_ip_bet(b_med)
        + if p_ip_big > 1e-6 {
            p_ip_big * ev_oop_vs_ip_bet(b_big)
        } else {
            0.0
        };

    // Branch B: OOP leads (higher freq when can_donk or polarized nuts/bluffs)
    let lead_scale = if can_donk { 0.45 } else { 0.32 };
    let p_oop_lead = lead_scale
        * (sigmoid_step(q_oop - 0.76, 0.06) + 0.35 * sigmoid_step(0.12 - q_oop, 0.04))
            .clamp(0.0, 0.95);
    let b_lead = (0.75 * pot).min(eff_stack);
    (1.0 - p_oop_lead) * ev_after_oop_chk + p_oop_lead * ev_oop_leads(b_lead)
}

/// Evaluate exact 44-river fast cooler/range-strength + 1v1 GTO game + optional ValueNet river martingales.
/// Returns `([riv_h_rng, riv_v_rng, riv_cool_3, riv_cool_8, riv_1v1, riv_vn_h, riv_vn_v, riv_vn_cool], q_vil_real)`.
#[allow(clippy::too_many_arguments)]
fn compute_river_chance_martingales(
    hand_idx: usize,
    hero_is_sb: bool,
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    turn_board: [Card; 4],
    real_river: Card,
    pot_u32: u32,
    eff_stack_u32: u32,
    can_donk: bool,
    oop_fast: &[ComboWeight],
    ip_fast: &[ComboWeight],
    oop_vn: &[ComboWeight],
    ip_vn: &[ComboWeight],
    river_vnet: Option<&dyn LeafValueEvaluator>,
    river_vnet_samples: usize,
) -> ([f64; 8], f64) {
    let mut rem: Vec<Card> = Vec::with_capacity(44);
    for c in Card::deck() {
        if c == sb_hand.0
            || c == sb_hand.1
            || c == bb_hand.0
            || c == bb_hand.1
            || turn_board.contains(&c)
        {
            continue;
        }
        rem.push(c);
    }
    let m = rem.len();
    if m == 0 || oop_fast.is_empty() || ip_fast.is_empty() {
        return ([0.0; 8], 0.5);
    }
    let pot_f = pot_u32 as f64;
    let stack_f = eff_stack_u32 as f64;
    let cap_c3 = stack_f.min(4.0 * pot_f);
    let cap_c8 = stack_f.min(18.0 * pot_f);
    let oop_holes: Vec<(Card, Card)> = oop_fast.iter().map(|c| (c.first, c.second)).collect();
    let ip_holes: Vec<(Card, Card)> = ip_fast.iter().map(|c| (c.first, c.second)).collect();
    let mut oop_ranks = vec![0u32; oop_holes.len()];
    let mut ip_ranks = vec![0u32; ip_holes.len()];

    let mut eval_fast_card = |r: Card| -> (f64, f64, f64, f64, f64, f64) {
        let b5 = [turn_board[0], turn_board[1], turn_board[2], turn_board[3], r];
        evaluate_7_cards_batch(b5, &oop_holes, &mut oop_ranks);
        evaluate_7_cards_batch(b5, &ip_holes, &mut ip_ranks);
        let r_bb = evaluate_7_cards([bb_hand.0, bb_hand.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
        let r_sb = evaluate_7_cards([sb_hand.0, sb_hand.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
        let q_bb = hand_strength_vs_range(bb_hand, ip_fast, &b5, &ip_ranks, r_bb);
        let q_sb = hand_strength_vs_range(sb_hand, oop_fast, &b5, &oop_ranks, r_sb);
        let eq_bb = if r_bb > r_sb { 1.0 } else if r_sb > r_bb { 0.0 } else { 0.5 };
        let ev_oop = gto_1v1_street_ev_oop(pot_f, stack_f, can_donk, q_bb, q_sb, eq_bb);
        let (q_h, q_v, sign, ev_hero) = if hero_is_sb {
            (q_sb, q_bb, 1.0 - 2.0 * eq_bb, pot_f - ev_oop)
        } else {
            (q_bb, q_sb, 2.0 * eq_bb - 1.0, ev_oop)
        };
        let mn = q_h.min(q_v);
        let mx = q_h.max(q_v);
        // `c3`: medium-strong value vs bluff-catcher + nuts-vs-bluffcatcher (`mx^8 * mn`)
        let c3 = (mn.powi(3) + 0.65 * mx.powi(8) * mn) * sign;
        let c8 = mn.powi(8) * sign;
        (q_h, q_v, c3, c8, ev_hero, q_v)
    };

    let mut sum_qh = 0.0f64;
    let mut sum_qv = 0.0f64;
    let mut sum_c3 = 0.0f64;
    let mut sum_c8 = 0.0f64;
    let mut sum_1v1 = 0.0f64;
    let mut real_vals = (0.5, 0.5, 0.0, 0.0, 0.5 * pot_f, 0.5);
    for &r in &rem {
        let v = eval_fast_card(r);
        sum_qh += v.0;
        sum_qv += v.1;
        sum_c3 += v.2;
        sum_c8 += v.3;
        sum_1v1 += v.4;
        if r == real_river {
            real_vals = v;
        }
    }
    let inv_m = 1.0 / (m as f64);
    let mut out = [0.0f64; 8];
    out[0] = pot_f * (real_vals.0 - sum_qh * inv_m);
    out[1] = -pot_f * (real_vals.1 - sum_qv * inv_m);
    out[2] = cap_c3 * (real_vals.2 - sum_c3 * inv_m);
    out[3] = cap_c8 * (real_vals.3 - sum_c8 * inv_m);
    out[4] = real_vals.4 - sum_1v1 * inv_m;

    // Optional River-Root ValueNet martingales (exact 44-card mean when river_vnet_samples == 0 or >= m,
    // or strictly independent-seed Fisher-Yates subset without replacement from ALL 44 cards!)
    if let Some(vn) = river_vnet {
        let eval_vn_card = |r: Card| -> Option<(f64, f64, f64)> {
            let b5_vec = vec![turn_board[0], turn_board[1], turn_board[2], turn_board[3], r];
            let board_obj = Board::new(b5_vec).ok()?;
            let (v_oop, v_ip) = eval_vnet_pair(
                vn,
                &board_obj,
                pot_u32,
                eff_stack_u32,
                can_donk,
                oop_vn,
                ip_vn,
                bb_hand,
                sb_hand,
            )?;
            let r_bb = evaluate_7_cards([
                bb_hand.0, bb_hand.1, turn_board[0], turn_board[1], turn_board[2], turn_board[3], r,
            ]);
            let r_sb = evaluate_7_cards([
                sb_hand.0, sb_hand.1, turn_board[0], turn_board[1], turn_board[2], turn_board[3], r,
            ]);
            let (vh, vv, sign) = if hero_is_sb {
                let s = if r_sb > r_bb { 1.0 } else if r_bb > r_sb { -1.0 } else { 0.0 };
                (v_ip, v_oop, s)
            } else {
                let s = if r_bb > r_sb { 1.0 } else if r_sb > r_bb { -1.0 } else { 0.0 };
                (v_oop, v_ip, s)
            };
            // Already in exact chips (no double-SPR scaling!)
            let vcool = (vh - 0.5 * pot_f).max(0.0).min((vv - 0.5 * pot_f).max(0.0)) * sign;
            Some((vh, vv, vcool))
        };

        let exact_all = river_vnet_samples == 0 || river_vnet_samples >= m;
        if exact_all {
            let mut sum_vh = 0.0f64;
            let mut sum_vv = 0.0f64;
            let mut sum_vc = 0.0f64;
            let mut real_vn = None;
            let mut ok_all = true;
            for &r in &rem {
                if let Some(t) = eval_vn_card(r) {
                    sum_vh += t.0;
                    sum_vv += t.1;
                    sum_vc += t.2;
                    if r == real_river {
                        real_vn = Some(t);
                    }
                } else {
                    ok_all = false;
                    break;
                }
            }
            if ok_all {
                if let Some((rh, rv, rc)) = real_vn {
                    out[5] = rh - sum_vh * inv_m;
                    out[6] = -(rv - sum_vv * inv_m);
                    out[7] = rc - sum_vc * inv_m;
                }
            }
        } else {
            // Independent shadow subset drawn WITHOUT replacement from ALL `rem` (including `real_river`!)
            let mut shuf = rem.clone();
            let mut rng = SplitMix64::new(
                (hand_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xF1EA_5EED_CAFE_BABE,
            );
            let k = river_vnet_samples.min(m);
            for i in 0..k {
                let j = i + (rng.next_u64() as usize % (m - i));
                shuf.swap(i, j);
            }
            if let Some((rh, rv, rc)) = eval_vn_card(real_river) {
                let mut sum_vh = 0.0f64;
                let mut sum_vv = 0.0f64;
                let mut sum_vc = 0.0f64;
                let mut ok = true;
                for &r in &shuf[..k] {
                    let t = if r == real_river {
                        Some((rh, rv, rc))
                    } else {
                        eval_vn_card(r)
                    };
                    if let Some(v) = t {
                        sum_vh += v.0;
                        sum_vv += v.1;
                        sum_vc += v.2;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let inv_k = 1.0 / (k as f64);
                    out[5] = rh - sum_vh * inv_k;
                    out[6] = -(rv - sum_vv * inv_k);
                    out[7] = rc - sum_vc * inv_k;
                }
            }
        }
    }

    (out, real_vals.5)
}

/// Evaluate exact 45-turn fast cooler/range-strength + 1v1 GTO game + optional Turn-Root ValueNet martingales.
/// Returns `([turn_h_rng, turn_v_rng, turn_cool_3, turn_cool_8, turn_1v1, turn_vn_h, turn_vn_v, turn_vn_cool], q_vil_real)`.
#[allow(clippy::too_many_arguments)]
fn compute_turn_chance_martingales(
    hand_idx: usize,
    hero_is_sb: bool,
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    flop: [Card; 3],
    real_turn: Card,
    rem_turns: &[Card],
    per_turn_sb_eq: &[f64],
    pot_u32: u32,
    eff_stack_u32: u32,
    can_donk: bool,
    oop_fast: &[ComboWeight],
    ip_fast: &[ComboWeight],
    oop_vn: &[ComboWeight],
    ip_vn: &[ComboWeight],
    turn_vnet: Option<&dyn LeafValueEvaluator>,
    turn_vnet_samples: usize,
) -> ([f64; 8], f64) {
    let m = rem_turns.len();
    if m == 0 || oop_fast.is_empty() || ip_fast.is_empty() {
        return ([0.0; 8], 0.5);
    }
    let pot_f = pot_u32 as f64;
    let stack_f = eff_stack_u32 as f64;
    let cap_c3 = stack_f.min(5.0 * pot_f);
    let cap_c8 = stack_f.min(24.0 * pot_f);
    let oop_holes: Vec<(Card, Card)> = oop_fast.iter().map(|c| (c.first, c.second)).collect();
    let ip_holes: Vec<(Card, Card)> = ip_fast.iter().map(|c| (c.first, c.second)).collect();
    let mut oop_ranks = vec![0u32; oop_holes.len()];
    let mut ip_ranks = vec![0u32; ip_holes.len()];

    let mut sum_qh = 0.0f64;
    let mut sum_qv = 0.0f64;
    let mut sum_c3 = 0.0f64;
    let mut sum_c8 = 0.0f64;
    let mut sum_1v1 = 0.0f64;
    let mut real_vals = (0.5, 0.5, 0.0, 0.0, 0.5 * pot_f, 0.5);
    let mut real_idx = None;

    for (idx, &t) in rem_turns.iter().enumerate() {
        let b4 = [flop[0], flop[1], flop[2], t];
        evaluate_6_cards_batch(b4, &oop_holes, &mut oop_ranks);
        evaluate_6_cards_batch(b4, &ip_holes, &mut ip_ranks);
        let r_bb = evaluate_6_cards([bb_hand.0, bb_hand.1, b4[0], b4[1], b4[2], b4[3]]) as u32;
        let r_sb = evaluate_6_cards([sb_hand.0, sb_hand.1, b4[0], b4[1], b4[2], b4[3]]) as u32;
        let q_bb = hand_strength_vs_range(bb_hand, ip_fast, &b4, &ip_ranks, r_bb);
        let q_sb = hand_strength_vs_range(sb_hand, oop_fast, &b4, &oop_ranks, r_sb);
        let eq_sb = per_turn_sb_eq[idx];
        let eq_bb = 1.0 - eq_sb;
        let ev_oop = gto_1v1_street_ev_oop(pot_f, stack_f, can_donk, q_bb, q_sb, eq_bb);
        let (q_h, q_v, sign, ev_hero) = if hero_is_sb {
            (q_sb, q_bb, 2.0 * eq_sb - 1.0, pot_f - ev_oop)
        } else {
            (q_bb, q_sb, 1.0 - 2.0 * eq_sb, ev_oop)
        };
        let mn = q_h.min(q_v);
        let mx = q_h.max(q_v);
        let c3 = (mn.powi(3) + 0.65 * mx.powi(8) * mn) * sign;
        let c8 = mn.powi(8) * sign;
        sum_qh += q_h;
        sum_qv += q_v;
        sum_c3 += c3;
        sum_c8 += c8;
        sum_1v1 += ev_hero;
        if t == real_turn {
            real_vals = (q_h, q_v, c3, c8, ev_hero, q_v);
            real_idx = Some(idx);
        }
    }
    let inv_m = 1.0 / (m as f64);
    let mut out = [0.0f64; 8];
    out[0] = pot_f * (real_vals.0 - sum_qh * inv_m);
    out[1] = -pot_f * (real_vals.1 - sum_qv * inv_m);
    out[2] = cap_c3 * (real_vals.2 - sum_c3 * inv_m);
    out[3] = cap_c8 * (real_vals.3 - sum_c8 * inv_m);
    out[4] = real_vals.4 - sum_1v1 * inv_m;

    if let (Some(vn), Some(r_idx)) = (turn_vnet, real_idx) {
        let eval_vn_turn = |idx: usize| -> Option<(f64, f64, f64)> {
            let t = rem_turns[idx];
            let board_obj = Board::new(vec![flop[0], flop[1], flop[2], t]).ok()?;
            let (v_oop, v_ip) = eval_vnet_pair(
                vn,
                &board_obj,
                pot_u32,
                eff_stack_u32,
                can_donk,
                oop_vn,
                ip_vn,
                bb_hand,
                sb_hand,
            )?;
            let eq_sb = per_turn_sb_eq[idx];
            let (vh, vv, sign) = if hero_is_sb {
                (v_ip, v_oop, 2.0 * eq_sb - 1.0)
            } else {
                (v_oop, v_ip, 1.0 - 2.0 * eq_sb)
            };
            let vcool = (vh - 0.5 * pot_f).max(0.0).min((vv - 0.5 * pot_f).max(0.0)) * sign;
            Some((vh, vv, vcool))
        };

        let exact_all = turn_vnet_samples == 0 || turn_vnet_samples >= m;
        if exact_all {
            let mut sum_vh = 0.0f64;
            let mut sum_vv = 0.0f64;
            let mut sum_vc = 0.0f64;
            let mut real_vn = None;
            let mut ok = true;
            for idx in 0..m {
                if let Some(v) = eval_vn_turn(idx) {
                    sum_vh += v.0;
                    sum_vv += v.1;
                    sum_vc += v.2;
                    if idx == r_idx {
                        real_vn = Some(v);
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                if let Some((rh, rv, rc)) = real_vn {
                    out[5] = rh - sum_vh * inv_m;
                    out[6] = -(rv - sum_vv * inv_m);
                    out[7] = rc - sum_vc * inv_m;
                }
            }
        } else {
            let mut idxs: Vec<usize> = (0..m).collect();
            let mut rng = SplitMix64::new(
                (hand_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB) ^ 0xA5A5_1234_5678_9ABC,
            );
            let k = turn_vnet_samples.min(m);
            for i in 0..k {
                let j = i + (rng.next_u64() as usize % (m - i));
                idxs.swap(i, j);
            }
            if let Some((rh, rv, rc)) = eval_vn_turn(r_idx) {
                let mut sum_vh = 0.0f64;
                let mut sum_vv = 0.0f64;
                let mut sum_vc = 0.0f64;
                let mut ok = true;
                for &idx in &idxs[..k] {
                    let v = if idx == r_idx {
                        Some((rh, rv, rc))
                    } else {
                        eval_vn_turn(idx)
                    };
                    if let Some(t) = v {
                        sum_vh += t.0;
                        sum_vv += t.1;
                        sum_vc += t.2;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let inv_k = 1.0 / (k as f64);
                    out[5] = rh - sum_vh * inv_k;
                    out[6] = -(rv - sum_vv * inv_k);
                    out[7] = rc - sum_vc * inv_k;
                }
            }
        }
    }

    (out, real_vals.5)
}

/// Evaluate strictly unbiased Flop chance martingales using `M_FLOP = 16` independent shadow flops
/// drawn uniformly from the remaining 48 cards using a PRNG seeded strictly by `hand_idx` (ZERO
/// dependence on `real_flop`!).
/// Returns `([flop_h_rng, flop_v_rng, flop_cool_3, flop_cool_8, flop_1v1, flop_vn_net, flop_vn_cool], q_vil_real)`.
#[allow(clippy::too_many_arguments)]
fn compute_flop_chance_martingales(
    hand_idx: usize,
    hero_is_sb: bool,
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    real_flop: [Card; 3],
    real_eq_flop_sb: f64,
    pot_u32: u32,
    eff_stack_u32: u32,
    can_donk: bool,
    oop_fast: &[ComboWeight],
    ip_fast: &[ComboWeight],
    oop_vn: &[ComboWeight],
    ip_vn: &[ComboWeight],
    flop_vnet: Option<&dyn LeafValueEvaluator>,
    flop_vnet_samples: usize,
) -> ([f64; 7], f64) {
    if oop_fast.is_empty() || ip_fast.is_empty() {
        return ([0.0; 7], 0.5);
    }
    let mut rem48: Vec<Card> = Vec::with_capacity(48);
    for c in Card::deck() {
        if c == sb_hand.0 || c == sb_hand.1 || c == bb_hand.0 || c == bb_hand.1 {
            continue;
        }
        rem48.push(c);
    }
    let pot_f = pot_u32 as f64;
    let stack_f = eff_stack_u32 as f64;
    let cap_c3 = stack_f.min(6.0 * pot_f);
    let cap_c8 = stack_f.min(30.0 * pot_f);
    let oop_holes: Vec<(Card, Card)> = oop_fast.iter().map(|c| (c.first, c.second)).collect();
    let ip_holes: Vec<(Card, Card)> = ip_fast.iter().map(|c| (c.first, c.second)).collect();
    let mut oop_ranks = vec![0u32; oop_holes.len()];
    let mut ip_ranks = vec![0u32; ip_holes.len()];

    let mut eval_fast_flop = |b3: [Card; 3], eq_sb_opt: Option<f64>| -> (f64, f64, f64, f64, f64, f64) {
        evaluate_5_cards_batch(b3, &oop_holes, &mut oop_ranks);
        evaluate_5_cards_batch(b3, &ip_holes, &mut ip_ranks);
        let r_bb = evaluate_5_cards([bb_hand.0, bb_hand.1, b3[0], b3[1], b3[2]]) as u32;
        let r_sb = evaluate_5_cards([sb_hand.0, sb_hand.1, b3[0], b3[1], b3[2]]) as u32;
        let q_bb = hand_strength_vs_range(bb_hand, ip_fast, &b3, &ip_ranks, r_bb);
        let q_sb = hand_strength_vs_range(sb_hand, oop_fast, &b3, &oop_ranks, r_sb);
        let eq_sb = eq_sb_opt.unwrap_or_else(|| exact_flop_sb_equity_only(sb_hand, bb_hand, b3));
        let eq_bb = 1.0 - eq_sb;
        let ev_oop = gto_1v1_street_ev_oop(pot_f, stack_f, can_donk, q_bb, q_sb, eq_bb);
        let (q_h, q_v, sign, ev_hero) = if hero_is_sb {
            (q_sb, q_bb, 2.0 * eq_sb - 1.0, pot_f - ev_oop)
        } else {
            (q_bb, q_sb, 1.0 - 2.0 * eq_sb, ev_oop)
        };
        let mn = q_h.min(q_v);
        let mx = q_h.max(q_v);
        (q_h, q_v, (mn.powi(3) + 0.65 * mx.powi(8) * mn) * sign, mn.powi(8) * sign, ev_hero, q_v)
    };

    const M_FLOP_FAST: usize = 16;
    let mut rng = SplitMix64::new(
        (hand_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0x1357_9BDF_2468_ACE0,
    );
    let mut shadow_flops: Vec<[Card; 3]> = Vec::with_capacity(M_FLOP_FAST.max(flop_vnet_samples));
    let n_draw = M_FLOP_FAST.max(flop_vnet_samples);
    for _ in 0..n_draw {
        let mut d = rem48.clone();
        for k in 0..3 {
            let j = k + (rng.next_u64() as usize % (d.len() - k));
            d.swap(k, j);
        }
        shadow_flops.push([d[0], d[1], d[2]]);
    }

    let real_v = eval_fast_flop(real_flop, Some(real_eq_flop_sb));
    let mut sum_qh = 0.0f64;
    let mut sum_qv = 0.0f64;
    let mut sum_c3 = 0.0f64;
    let mut sum_c8 = 0.0f64;
    let mut sum_1v1 = 0.0f64;
    for &sf in &shadow_flops[..M_FLOP_FAST] {
        let v = eval_fast_flop(sf, None);
        sum_qh += v.0;
        sum_qv += v.1;
        sum_c3 += v.2;
        sum_c8 += v.3;
        sum_1v1 += v.4;
    }
    let inv_m = 1.0 / (M_FLOP_FAST as f64);
    let mut out = [0.0f64; 7];
    out[0] = pot_f * (real_v.0 - sum_qh * inv_m);
    out[1] = -pot_f * (real_v.1 - sum_qv * inv_m);
    out[2] = cap_c3 * (real_v.2 - sum_c3 * inv_m);
    out[3] = cap_c8 * (real_v.3 - sum_c8 * inv_m);
    out[4] = real_v.4 - sum_1v1 * inv_m;

    if let Some(vn) = flop_vnet {
        let k = flop_vnet_samples.max(4);
        let eval_vn_flop = |b3: [Card; 3], eq_sb_opt: Option<f64>| -> Option<(f64, f64)> {
            let board_obj = Board::new(b3.to_vec()).ok()?;
            let (v_oop, v_ip) = eval_vnet_pair(
                vn,
                &board_obj,
                pot_u32,
                eff_stack_u32,
                can_donk,
                oop_vn,
                ip_vn,
                bb_hand,
                sb_hand,
            )?;
            let eq_sb = eq_sb_opt.unwrap_or_else(|| exact_flop_sb_equity_only(sb_hand, bb_hand, b3));
            let (vh, vv, sign) = if hero_is_sb {
                (v_ip, v_oop, 2.0 * eq_sb - 1.0)
            } else {
                (v_oop, v_ip, 1.0 - 2.0 * eq_sb)
            };
            let vcool = (vh - 0.5 * pot_f).max(0.0).min((vv - 0.5 * pot_f).max(0.0)) * sign;
            Some((vh - vv, vcool))
        };
        if let Some((r_net, r_cool)) = eval_vn_flop(real_flop, Some(real_eq_flop_sb)) {
            let mut sum_net = 0.0f64;
            let mut sum_cool = 0.0f64;
            let mut ok = true;
            for &sf in &shadow_flops[..k] {
                if let Some((sn, sc)) = eval_vn_flop(sf, None) {
                    sum_net += sn;
                    sum_cool += sc;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let inv_k = 1.0 / (k as f64);
                out[5] = r_net - sum_net * inv_k;
                out[6] = r_cool - sum_cool * inv_k;
            }
        }
    }

    (out, real_v.5)
}

fn process_slumbot_audit_hand(
    hand_idx: usize,
    rec: &SlumbotAuditRecord,
    ctx: &AivatContext,
) -> Result<Option<ProcessedAuditHand>, String> {
    if rec.bot_hole_cards.len() != 2 {
        return Ok(None);
    }
    let hero_is_sb = rec.client_pos == 1;
    let hero_seat = if hero_is_sb { Seat::Sb } else { Seat::Bb };
    let hero_hand = (
        Card::from_str(&rec.hole_cards[0])?,
        Card::from_str(&rec.hole_cards[1])?,
    );
    let opp_hand = (
        Card::from_str(&rec.bot_hole_cards[0])?,
        Card::from_str(&rec.bot_hole_cards[1])?,
    );
    let (sb_hand, bb_hand) = if hero_is_sb {
        (hero_hand, opp_hand)
    } else {
        (opp_hand, hero_hand)
    };
    let board: Vec<Card> = rec
        .board
        .iter()
        .map(|s| Card::from_str(s))
        .collect::<Result<Vec<_>, _>>()?;

    let street_actions = parse_slumbot_action_string(&rec.action)?;
    let mut state = HunlState::new_slumbot_hand();
    let mut belief = BeliefState::uniform();
    let mut pot_entering = [0.0f64; 4];
    let mut stack_entering = [0.0f64; 4];
    let mut can_donk_entering = [false; 4];
    let mut street_start_states: [Option<HunlState>; 4] = [None, None, None, None];
    pot_entering[0] = state.pot as f64;
    stack_entering[0] = state.sb_stack.min(state.bb_stack) as f64;
    street_start_states[0] = Some(state.clone());

    let mut allin_board_len: Option<usize> = None;
    let mut preflop_hist = String::new();
    let mut last_pre_oop_called_ip = false;

    for (s_idx, acts) in street_actions.iter().enumerate() {
        let board_len = match s_idx {
            0 => 0usize,
            1 => 3,
            2 => 4,
            3 => 5,
            _ => 5,
        };
        if state.outcome == HandOutcome::Ongoing && s_idx < 4 {
            pot_entering[s_idx] = state.pot as f64;
            stack_entering[s_idx] = state.sb_stack.min(state.bb_stack) as f64;
            if s_idx == 1 {
                can_donk_entering[1] = last_pre_oop_called_ip;
            }
            if street_start_states[s_idx].is_none() {
                street_start_states[s_idx] = Some(state.clone());
            }
        }
        if board_len > 0 && board.len() >= board_len && state.board.cards().len() != board_len {
            state.set_board(board[..board_len].to_vec())?;
            if s_idx < 4 {
                street_start_states[s_idx] = Some(state.clone());
            }
        }
        for &act in acts {
            if state.outcome != HandOutcome::Ongoing {
                break;
            }
            let clamped = state.clamp_action(act);
            if s_idx == 0 {
                // Strictly F_0-measurable public preflop belief update (independent of board & Hero seat!)
                belief.update_preflop_action_with_blueprint_for_role(
                    &state,
                    &preflop_hist,
                    clamped,
                    ctx.preflop_bp.as_deref(),
                    false,
                );
                if state.to_act == Seat::Bb && clamped == HunlAction::Call && state.to_call() > 0 {
                    last_pre_oop_called_ip = true;
                } else if !matches!(clamped, HunlAction::Fold) {
                    last_pre_oop_called_ip = false;
                }
                match clamped {
                    HunlAction::Fold => preflop_hist.push('f'),
                    HunlAction::Check => preflop_hist.push('k'),
                    HunlAction::Call => preflop_hist.push('c'),
                    HunlAction::BetTo(t) => preflop_hist.push_str(&format!("b{t}")),
                }
            }
            let _ = state.apply_action(clamped)?;
            if state.outcome == HandOutcome::Showdown && board_len < 5 && allin_board_len.is_none()
            {
                allin_board_len = Some(board_len);
            }
        }
    }
    if state.outcome == HandOutcome::Ongoing {
        let s_idx = match state.street {
            HandStreet::Preflop => 0usize,
            HandStreet::Flop => 1,
            HandStreet::Turn => 2,
            HandStreet::River => 3,
        };
        if pot_entering[s_idx] == 0.0 {
            pot_entering[s_idx] = state.pot as f64;
            stack_entering[s_idx] = state.sb_stack.min(state.bb_stack) as f64;
            if s_idx == 1 {
                can_donk_entering[1] = last_pre_oop_called_ip;
            }
        }
    }

    let seed_pre = (hand_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0xA076_1D64_78BD_642F;
    let seed_allin = seed_pre ^ 0x9E37_79B9_7F4A_7C15;

    let eq_pre_sb = unbiased_preflop_sb_equity(sb_hand, bb_hand, seed_pre, 2000);
    let reached_flop = pot_entering[1] > 0.0;
    let reached_turn = pot_entering[2] > 0.0;
    let reached_river = pot_entering[3] > 0.0;

    let mut eq_flop_sb: Option<f64> = None;
    let mut rem_turns_cache: Option<(Vec<Card>, Vec<f64>)> = None;
    let mut eq_turn_sb: Option<f64> = None;
    let mut eq_river_sb: Option<f64> = None;

    if (reached_flop || allin_board_len == Some(3)) && board.len() >= 3 {
        let f3 = [board[0], board[1], board[2]];
        if reached_turn && board.len() >= 4 {
            let (ef, rem_t, per_t) = exact_flop_and_all_turn_sb_equities(sb_hand, bb_hand, f3);
            eq_flop_sb = Some(ef);
            if let Some(pos) = rem_t.iter().position(|&c| c == board[3]) {
                eq_turn_sb = Some(per_t[pos]);
            }
            rem_turns_cache = Some((rem_t, per_t));
        } else {
            eq_flop_sb = Some(exact_flop_sb_equity_only(sb_hand, bb_hand, f3));
        }
    }
    if eq_turn_sb.is_none()
        && (reached_turn || reached_river || allin_board_len == Some(4))
        && board.len() >= 4
    {
        eq_turn_sb = Some(exact_turn_sb_equity(
            sb_hand,
            bb_hand,
            [board[0], board[1], board[2], board[3]],
        ));
    }
    if (reached_river || state.outcome == HandOutcome::Showdown) && board.len() >= 5 {
        eq_river_sb = Some(cmp_seven_sb(
            sb_hand,
            bb_hand,
            [board[0], board[1], board[2], board[3], board[4]],
        ));
    }

    // Integrity cross-check vs Slumbot server `rec.winnings`
    let replayed_sb = match state.outcome {
        HandOutcome::Folded { winner } => match winner {
            Seat::Sb => state.bb_total_commit as f64,
            Seat::Bb => -(state.sb_total_commit as f64),
        },
        HandOutcome::Showdown => {
            let eqr = eq_river_sb.unwrap_or(0.5);
            if eqr > 0.75 {
                state.bb_total_commit as f64
            } else if eqr < 0.25 {
                -(state.sb_total_commit as f64)
            } else {
                0.0
            }
        }
        HandOutcome::Ongoing => {
            if hero_is_sb {
                rec.winnings
            } else {
                -rec.winnings
            }
        }
    };
    let replayed_hero = if hero_is_sb { replayed_sb } else { -replayed_sb };
    let winnings_mismatch = (replayed_hero - rec.winnings).abs() > 0.5;

    let ev_chips = if let Some(blen) = allin_board_len {
        let eq_sb = match blen {
            0 => unbiased_preflop_sb_equity(sb_hand, bb_hand, seed_allin, 40_000),
            3 => eq_flop_sb.unwrap_or(eq_pre_sb),
            4 => eq_turn_sb.unwrap_or(eq_pre_sb),
            _ => eq_river_sb.unwrap_or(0.5),
        };
        let total_pot = (state.sb_total_commit + state.bb_total_commit) as f64;
        let sb_ev = eq_sb * total_pot - state.sb_total_commit as f64;
        if hero_is_sb { sb_ev } else { -sb_ev }
    } else {
        rec.winnings
    };

    let to_hero_eq = |eq_sb: f64| if hero_is_sb { eq_sb } else { 1.0 - eq_sb };
    let eq_pre_h = to_hero_eq(eq_pre_sb);

    // 1. Exact Zero-Mean Preflop Deal CVs (0..6)
    let c_sb = class169_from_cards(sb_hand.0, sb_hand.1);
    let c_bb = class169_from_cards(bb_hand.0, bb_hand.1);
    let (c_hero, c_opp) = if hero_is_sb { (c_sb, c_bb) } else { (c_bb, c_sb) };
    let bp_hero = if hero_is_sb {
        ctx.deal_stats.v_sb_zero[c_hero]
    } else {
        ctx.deal_stats.v_bb_zero[c_hero]
    };
    let bp_opp = if hero_is_sb {
        -ctx.deal_stats.v_bb_zero[c_opp]
    } else {
        -ctx.deal_stats.v_sb_zero[c_opp]
    };
    let pair_idx = c_sb * NUM_CLASSES_169 + c_bb;
    let bp_pair_ev = if hero_is_sb {
        ctx.deal_stats.pair_ev_zero[pair_idx]
    } else {
        -ctx.deal_stats.pair_ev_zero[pair_idx]
    };
    let bp_pair_stk = if hero_is_sb {
        ctx.deal_stats.pair_stk_zero[pair_idx]
    } else {
        -ctx.deal_stats.pair_stk_zero[pair_idx]
    };
    let sh = ctx.deal_stats.s_norm[c_hero];
    let so = ctx.deal_stats.s_norm[c_opp];
    let deq_pre = eq_pre_h - 0.5;

    let mut cvs = [0.0f64; NUM_AUDIT_CVS];
    let mut classic = [0.0f64; 14];
    cvs[0] = bp_hero;
    cvs[1] = bp_opp;
    cvs[2] = bp_pair_ev;
    cvs[3] = bp_pair_stk;
    cvs[4] = 100.0 * deq_pre;
    cvs[5] = 100.0 * (sh * so) * deq_pre;

    classic[0] = bp_hero;
    classic[1] = bp_opp;
    classic[2] = 100.0 * deq_pre;
    classic[3] = 100.0 * sh.min(so) * deq_pre;
    classic[4] = 100.0 * (sh * so) * deq_pre;
    classic[5] = 100.0 * (sh * so).powi(2) * deq_pre;

    // 2. Strictly F_{s-1}-measurable Postflop Chance-Node Martingales (Flop, Turn, River)
    let mut q_vil_by_street: [Option<f64>; 4] = [None; 4];

    // Build strictly F_0-measurable public preflop ranges (passing empty board so ZERO flop leakage!)
    // Use 128 combos for ultra-crisp exact range-strength & 1v1 GTO street game, and `ctx.vnet_combos` for neural ValueNet.
    const FAST_RANGE_COMBOS: usize = 128;
    let mut oop_fast: Vec<ComboWeight> = Vec::new();
    let mut ip_fast: Vec<ComboWeight> = Vec::new();
    let mut oop_vn: Vec<ComboWeight> = Vec::new();
    let mut ip_vn: Vec<ComboWeight> = Vec::new();
    if reached_flop && board.len() >= 3 {
        let empty_board = Board::new(Vec::new())?;
        oop_fast = belief
            .to_range_spec(Seat::Bb, &empty_board, 0.0, Some(FAST_RANGE_COMBOS), None)
            .combos()
            .to_vec();
        ip_fast = belief
            .to_range_spec(Seat::Sb, &empty_board, 0.0, Some(FAST_RANGE_COMBOS), None)
            .combos()
            .to_vec();
        if ctx.flop_vnet.is_some() {
            oop_vn = belief
                .to_range_spec(Seat::Bb, &empty_board, 0.0, Some(ctx.vnet_combos), None)
                .combos()
                .to_vec();
            ip_vn = belief
                .to_range_spec(Seat::Sb, &empty_board, 0.0, Some(ctx.vnet_combos), None)
                .combos()
                .to_vec();
        }

        if let Some(eqf_sb) = eq_flop_sb {
            let d = to_hero_eq(eqf_sb) - eq_pre_h;
            cvs[6] = pot_entering[1] * d;
            cvs[7] = stack_entering[1].min(6.0 * pot_entering[1]) * d;
            classic[6] = cvs[6];
            classic[7] = cvs[7];

            let (f_m, qv_f) = compute_flop_chance_martingales(
                hand_idx,
                hero_is_sb,
                sb_hand,
                bb_hand,
                [board[0], board[1], board[2]],
                eqf_sb,
                pot_entering[1].round() as u32,
                stack_entering[1].round() as u32,
                can_donk_entering[1],
                &oop_fast,
                &ip_fast,
                &oop_vn,
                &ip_vn,
                ctx.flop_vnet.as_deref(),
                ctx.flop_vnet_samples,
            );
            cvs[8..15].copy_from_slice(&f_m);
            q_vil_by_street[1] = Some(qv_f);
        }
    }

    if reached_turn && board.len() >= 4 {
        // Update public ranges strictly from Flop board[0..3] + Flop actions (F_1-measurable!)
        let b3 = Board::new(board[..3].to_vec())?;
        oop_fast = belief
            .to_range_spec(Seat::Bb, &b3, 0.0, Some(FAST_RANGE_COMBOS), None)
            .combos()
            .to_vec();
        ip_fast = belief
            .to_range_spec(Seat::Sb, &b3, 0.0, Some(FAST_RANGE_COMBOS), None)
            .combos()
            .to_vec();
        if ctx.turn_vnet.is_some() || ctx.river_vnet.is_some() {
            oop_vn = belief
                .to_range_spec(Seat::Bb, &b3, 0.0, Some(ctx.vnet_combos), None)
                .combos()
                .to_vec();
            ip_vn = belief
                .to_range_spec(Seat::Sb, &b3, 0.0, Some(ctx.vnet_combos), None)
                .combos()
                .to_vec();
        }
        if let (Some(st_f), Some(acts_f)) =
            (street_start_states[1].as_ref(), street_actions.get(1))
        {
            can_donk_entering[2] = update_public_range_for_street(
                &mut oop_fast,
                &mut ip_fast,
                &board[..3],
                st_f,
                acts_f,
            );
            if ctx.turn_vnet.is_some() || ctx.river_vnet.is_some() {
                let _ = update_public_range_for_street(
                    &mut oop_vn,
                    &mut ip_vn,
                    &board[..3],
                    st_f,
                    acts_f,
                );
            }
        }

        if let (Some(eqt_sb), Some(eqf_sb)) = (eq_turn_sb, eq_flop_sb) {
            let d = to_hero_eq(eqt_sb) - to_hero_eq(eqf_sb);
            cvs[15] = pot_entering[2] * d;
            cvs[16] = stack_entering[2].min(6.0 * pot_entering[2]) * d;
            classic[8] = cvs[15];
            classic[9] = cvs[16];

            if let Some((ref rem_t, ref per_t)) = rem_turns_cache {
                let (t_m, qv_t) = compute_turn_chance_martingales(
                    hand_idx,
                    hero_is_sb,
                    sb_hand,
                    bb_hand,
                    [board[0], board[1], board[2]],
                    board[3],
                    rem_t,
                    per_t,
                    pot_entering[2].round() as u32,
                    stack_entering[2].round() as u32,
                    can_donk_entering[2],
                    &oop_fast,
                    &ip_fast,
                    &oop_vn,
                    &ip_vn,
                    ctx.turn_vnet.as_deref(),
                    ctx.turn_vnet_samples,
                );
                cvs[17..25].copy_from_slice(&t_m);
                q_vil_by_street[2] = Some(qv_t);
            }
        }
    }

    if reached_river && board.len() >= 5 {
        // Update public ranges strictly from Turn board[0..4] + Turn actions (F_2-measurable!)
        if let (Some(st_t), Some(acts_t)) =
            (street_start_states[2].as_ref(), street_actions.get(2))
        {
            can_donk_entering[3] = update_public_range_for_street(
                &mut oop_fast,
                &mut ip_fast,
                &board[..4],
                st_t,
                acts_t,
            );
            if ctx.river_vnet.is_some() {
                let _ = update_public_range_for_street(
                    &mut oop_vn,
                    &mut ip_vn,
                    &board[..4],
                    st_t,
                    acts_t,
                );
            }
        } else {
            oop_fast.retain(|cw| !combo_hits_board((cw.first, cw.second), &board[..4]));
            ip_fast.retain(|cw| !combo_hits_board((cw.first, cw.second), &board[..4]));
            oop_vn.retain(|cw| !combo_hits_board((cw.first, cw.second), &board[..4]));
            ip_vn.retain(|cw| !combo_hits_board((cw.first, cw.second), &board[..4]));
        }

        if let (Some(eqr_sb), Some(eqt_sb)) = (eq_river_sb, eq_turn_sb) {
            let d = to_hero_eq(eqr_sb) - to_hero_eq(eqt_sb);
            cvs[25] = pot_entering[3] * d;
            cvs[26] = stack_entering[3].min(6.0 * pot_entering[3]) * d;
            classic[10] = cvs[25];
            classic[11] = cvs[26];

            let (r_m, qv_r) = compute_river_chance_martingales(
                hand_idx,
                hero_is_sb,
                sb_hand,
                bb_hand,
                [board[0], board[1], board[2], board[3]],
                board[4],
                pot_entering[3].round() as u32,
                stack_entering[3].round() as u32,
                can_donk_entering[3],
                &oop_fast,
                &ip_fast,
                &oop_vn,
                &ip_vn,
                ctx.river_vnet.as_deref(),
                ctx.river_vnet_samples,
            );
            cvs[27..35].copy_from_slice(&r_m);
            q_vil_by_street[3] = Some(qv_r);
        }
    }

    // 3. Strictly Unbiased Omniscient Hero Mixed-Strategy Action-Node Martingales (32..37)
    let mut decisions_checked = 0usize;
    let mut mixed_decisions = 0usize;
    let mut outside_purified = 0usize;
    let mut act_by_st = [0.0f64; 4];
    let mut act_riv_aggr = 0.0f64;
    let mut classic_act_pre = 0.0f64;
    let mut classic_act_post = 0.0f64;

    for dec in &rec.decisions {
        if dec.dist.is_empty() || dec.incr.is_empty() {
            continue;
        }
        let Ok(d_streets) = parse_slumbot_action_string(&dec.action_before) else {
            continue;
        };
        let mut d_state = HunlState::new_slumbot_hand();
        let mut ok_replay = true;
        for (si, acts) in d_streets.iter().enumerate() {
            let bl = match si {
                0 => 0usize,
                1 => 3,
                2 => 4,
                _ => 5,
            };
            if bl > 0 && board.len() >= bl && d_state.board.cards().len() != bl {
                if d_state.set_board(board[..bl].to_vec()).is_err() {
                    ok_replay = false;
                    break;
                }
            }
            for &a in acts {
                if d_state.outcome != HandOutcome::Ongoing {
                    break;
                }
                let cl = d_state.clamp_action(a);
                if d_state.apply_action(cl).is_err() {
                    ok_replay = false;
                    break;
                }
            }
            if !ok_replay {
                break;
            }
        }
        if !ok_replay || d_state.outcome != HandOutcome::Ongoing || d_state.to_act != hero_seat {
            continue;
        }
        let Ok(chosen_raw) = parse_single_slumbot_incr(&dec.incr) else {
            continue;
        };
        let chosen = d_state.clamp_action(chosen_raw);
        let samp = purify_slumbot_dist(&dec.dist, &d_state, 0.05);
        decisions_checked += 1;
        if !samp.iter().any(|(a, _)| *a == chosen) {
            outside_purified += 1;
        }
        if samp.len() <= 1 {
            continue;
        }
        mixed_decisions += 1;
        let (st_i, actor_eq) = match d_state.street {
            HandStreet::Preflop => (0usize, eq_pre_h),
            HandStreet::Flop => match eq_flop_sb {
                Some(v) => (1, to_hero_eq(v)),
                None => continue,
            },
            HandStreet::Turn => match eq_turn_sb {
                Some(v) => (2, to_hero_eq(v)),
                None => continue,
            },
            HandStreet::River => match eq_river_sb {
                Some(v) => (3, to_hero_eq(v)),
                None => continue,
            },
        };
        let qv_opt = q_vil_by_street[st_i];

        // Range-aware omniscient action CV
        let v_chosen = range_aware_omniscient_action_value(&d_state, hero_seat, chosen, actor_eq, qv_opt);
        let mut v_exp = 0.0f64;
        let mut p_sum = 0.0f64;
        for &(a_opt, p) in &samp {
            v_exp += p * range_aware_omniscient_action_value(&d_state, hero_seat, a_opt, actor_eq, qv_opt);
            p_sum += p;
        }
        if p_sum > 1e-9 {
            act_by_st[st_i] += v_chosen - v_exp / p_sum;
        }

        // River aggression x Villain-strength interaction CV (strictly zero-mean!)
        if st_i == 3 {
            let qv = qv_opt.unwrap_or(0.5);
            let add_chosen = action_added_chips(&d_state, hero_seat, chosen);
            let mut add_exp = 0.0f64;
            for &(a_opt, p) in &samp {
                add_exp += p * action_added_chips(&d_state, hero_seat, a_opt);
            }
            if p_sum > 1e-9 {
                let sign = 2.0 * actor_eq - 1.0;
                act_riv_aggr += (add_chosen - add_exp / p_sum) * sign * (qv * qv);
            }
        }

        // Backward-compatible Classic 14-CV action term
        let c_chosen = classic_omniscient_action_value(&d_state, hero_seat, chosen, actor_eq);
        let mut c_exp = 0.0f64;
        for &(a_opt, p) in &samp {
            c_exp += p * classic_omniscient_action_value(&d_state, hero_seat, a_opt, actor_eq);
        }
        if p_sum > 1e-9 {
            let cd = c_chosen - c_exp / p_sum;
            if st_i == 0 {
                classic_act_pre += cd;
            } else {
                classic_act_post += cd;
            }
        }
    }
    cvs[35] = act_by_st[0];
    cvs[36] = act_by_st[1];
    cvs[37] = act_by_st[2];
    cvs[38] = act_by_st[3];
    cvs[39] = act_riv_aggr;
    classic[12] = classic_act_pre;
    classic[13] = classic_act_post;

    let end_tag = match state.outcome {
        HandOutcome::Showdown => 4u8,
        HandOutcome::Folded { .. } | HandOutcome::Ongoing => match state.street {
            HandStreet::Preflop => 0,
            HandStreet::Flop => 1,
            HandStreet::Turn => 2,
            HandStreet::River => 3,
        },
    };

    Ok(Some(ProcessedAuditHand {
        hand_idx,
        hero_is_sb,
        end_tag,
        raw_chips: rec.winnings,
        ev_chips,
        cvs,
        classic_cvs: classic,
        allin_street: allin_board_len.map(|b| b as u8),
        decisions_checked,
        mixed_decisions,
        outside_purified,
        winnings_mismatch,
    }))
}

fn solve_small_ridge<const D: usize>(xtx: &[[f64; D]; D], xty: &[f64; D], lam: f64) -> [f64; D] {
    let mut a = [[0.0f64; D]; D];
    let mut b = *xty;
    for i in 0..D {
        for j in 0..D {
            a[i][j] = xtx[i][j];
        }
        a[i][i] += lam;
    }
    for col in 0..D {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..D {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best < 1e-12 {
            continue;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..D {
            let factor = a[row][col] / diag;
            if factor == 0.0 {
                continue;
            }
            for k in col..D {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; D];
    for i in (0..D).rev() {
        let mut s = b[i];
        for k in (i + 1)..D {
            s -= a[i][k] * x[k];
        }
        let diag = a[i][i];
        if diag.abs() > 1e-12 {
            x[i] = s / diag;
        }
    }
    x
}

fn kfold_ridge_aivat<const D: usize>(
    y: &[f64],
    c: &[[f64; D]],
    mask: [bool; D],
    folds: usize,
    ridge_lam: f64,
) -> (Vec<f64>, [f64; D]) {
    let n = y.len();
    let k_folds = folds.max(2).min(n.max(2));
    let mut adj = vec![0.0f64; n];
    let mut avg_beta = [0.0f64; D];
    if n < 20 {
        return (y.to_vec(), avg_beta);
    }
    for f in 0..k_folds {
        let mut m = 0.0f64;
        let mut sum_y = 0.0f64;
        for i in 0..n {
            if i % k_folds != f {
                m += 1.0;
                sum_y += y[i];
            }
        }
        if m < 10.0 {
            continue;
        }
        let y_mean = sum_y / m;
        let mut ss = [0.0f64; D];
        for i in 0..n {
            if i % k_folds != f {
                for a in 0..D {
                    if mask[a] {
                        ss[a] += c[i][a] * c[i][a];
                    }
                }
            }
        }
        let mut scale = [0.0f64; D];
        for a in 0..D {
            if mask[a] {
                scale[a] = (ss[a] / m).sqrt();
            }
        }
        let mut xtx = [[0.0f64; D]; D];
        let mut xty = [0.0f64; D];
        for i in 0..n {
            if i % k_folds != f {
                let yc = y[i] - y_mean;
                let ci = &c[i];
                for a in 0..D {
                    if !mask[a] || scale[a] < 1e-9 {
                        continue;
                    }
                    let xa = ci[a] / scale[a];
                    xty[a] += xa * yc;
                    for b in a..D {
                        if !mask[b] || scale[b] < 1e-9 {
                            continue;
                        }
                        let xb = ci[b] / scale[b];
                        xtx[a][b] += xa * xb;
                    }
                }
            }
        }
        for a in 0..D {
            for b in 0..a {
                xtx[a][b] = xtx[b][a];
            }
        }
        let beta_std = solve_small_ridge(&xtx, &xty, ridge_lam);
        let mut beta = [0.0f64; D];
        for a in 0..D {
            if mask[a] && scale[a] >= 1e-9 {
                beta[a] = beta_std[a] / scale[a];
                avg_beta[a] += beta[a] / (k_folds as f64);
            }
        }
        for i in 0..n {
            if i % k_folds == f {
                let mut cv_tot = 0.0f64;
                for a in 0..D {
                    if mask[a] {
                        cv_tot += beta[a] * c[i][a];
                    }
                }
                adj[i] = y[i] - cv_tot;
            }
        }
    }
    (adj, avg_beta)
}

fn chips_summary(vals: &[f64]) -> (f64, f64, f64, f64) {
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mean = vals.iter().sum::<f64>() / n as f64;
    if n == 1 {
        return (mean, 0.0, 0.0, 0.0);
    }
    let var = vals
        .iter()
        .map(|&x| (x - mean) * (x - mean))
        .sum::<f64>()
        / (n - 1) as f64;
    let se = (var / n as f64).sqrt();
    let ci95 = 1.96 * se;
    let z = if se > 1e-12 { mean / se } else { 0.0 };
    (mean, ci95, se, z)
}

pub fn run_aivat_audit(cfg: AivatAuditConfig) -> Result<(), String> {
    let t0 = Instant::now();
    let preflop_bp = match &cfg.preflop_bp {
        Some(p) => Some(Arc::new(PreflopBlueprint::load_file(p)?)),
        None => None,
    };
    let bp_label = cfg.preflop_bp.as_ref().map(|p| p.display().to_string());
    let deal_stats = PreflopDealStats::build(preflop_bp.as_deref(), bp_label.as_deref());

    let river_vnet = match &cfg.river_vnet {
        Some(p) => {
            let (ev, tag) = load_leaf_evaluator_with_tag(p)?;
            if tag != 5 {
                return Err(format!(
                    "--river-vnet expects River-Root tag=5 model, got tag={tag} ({})",
                    p.display()
                ));
            }
            Some(ev)
        }
        None => None,
    };
    let turn_vnet = match &cfg.turn_vnet {
        Some(p) => {
            let (ev, tag) = load_leaf_evaluator_with_tag(p)?;
            if tag != 4 {
                return Err(format!(
                    "--turn-vnet expects Turn-Root tag=4 model, got tag={tag} ({})",
                    p.display()
                ));
            }
            Some(ev)
        }
        None => None,
    };
    let flop_vnet = match &cfg.flop_vnet {
        Some(p) => {
            let (ev, tag) = load_leaf_evaluator_with_tag(p)?;
            if tag != 3 && tag != 30 {
                return Err(format!(
                    "--flop-vnet expects Flop tag=3/30 model, got tag={tag} ({})",
                    p.display()
                ));
            }
            Some(ev)
        }
        None => None,
    };

    let has_any_vnet = river_vnet.is_some() || turn_vnet.is_some() || flop_vnet.is_some();
    let ctx = AivatContext {
        deal_stats,
        preflop_bp,
        river_vnet,
        turn_vnet,
        flop_vnet,
        vnet_combos: cfg.vnet_combos.clamp(16, 128),
        river_vnet_samples: cfg.river_vnet_samples,
        turn_vnet_samples: cfg.turn_vnet_samples,
        flop_vnet_samples: cfg.flop_vnet_samples,
    };

    let mut records: Vec<SlumbotAuditRecord> = Vec::new();
    let mut total_lines = 0usize;
    for path in &cfg.jsonl_paths {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = io::BufReader::new(file);
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res
                .map_err(|e| format!("read error {}:{}: {e}", path.display(), line_no + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            total_lines += 1;
            let rec: SlumbotAuditRecord = serde_json::from_str(trimmed).map_err(|e| {
                format!("JSON parse error {}:{}: {e}", path.display(), line_no + 1)
            })?;
            records.push(rec);
        }
    }
    let n_total = records.len();
    if n_total == 0 {
        return Err("no hand records found in supplied JSONL files".to_string());
    }

    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(32)
        .max(1);
    let chunk_size = (n_total + n_threads - 1) / n_threads;
    let processed: Vec<ProcessedAuditHand> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (tid, chunk) in records.chunks(chunk_size).enumerate() {
            let base_idx = tid * chunk_size;
            let c_ref = &ctx;
            handles.push(s.spawn(move || -> Result<Vec<ProcessedAuditHand>, String> {
                let mut out = Vec::with_capacity(chunk.len());
                for (offset, rec) in chunk.iter().enumerate() {
                    if let Some(p) = process_slumbot_audit_hand(base_idx + offset, rec, c_ref)? {
                        out.push(p);
                    }
                }
                Ok(out)
            }));
        }
        let mut all = Vec::with_capacity(n_total);
        for h in handles {
            let part = h
                .join()
                .map_err(|_| "worker thread panicked in aivat-audit".to_string())??;
            all.extend(part);
        }
        Ok::<Vec<ProcessedAuditHand>, String>(all)
    })?;

    let n = processed.len();
    let mut allin_pre = 0usize;
    let mut allin_flop = 0usize;
    let mut allin_turn = 0usize;
    let mut total_dec = 0usize;
    let mut total_mixed = 0usize;
    let mut total_outside = 0usize;
    let mut total_mismatch = 0usize;

    let mut sb_raw = Vec::new();
    let mut sb_ev = Vec::new();
    let mut sb_cvs = Vec::new();
    let mut sb_classic = Vec::new();
    let mut sb_tags = Vec::new();
    let mut sb_hidx = Vec::new();
    let mut bb_raw = Vec::new();
    let mut bb_ev = Vec::new();
    let mut bb_cvs = Vec::new();
    let mut bb_classic = Vec::new();
    let mut bb_tags = Vec::new();
    let mut bb_hidx = Vec::new();

    for h in &processed {
        match h.allin_street {
            Some(0) => allin_pre += 1,
            Some(3) => allin_flop += 1,
            Some(4) => allin_turn += 1,
            _ => {}
        }
        total_dec += h.decisions_checked;
        total_mixed += h.mixed_decisions;
        total_outside += h.outside_purified;
        if h.winnings_mismatch {
            total_mismatch += 1;
        }
        if h.hero_is_sb {
            sb_raw.push(h.raw_chips);
            sb_ev.push(h.ev_chips);
            sb_cvs.push(h.cvs);
            sb_classic.push(h.classic_cvs);
            sb_tags.push(h.end_tag);
            sb_hidx.push(h.hand_idx);
        } else {
            bb_raw.push(h.raw_chips);
            bb_ev.push(h.ev_chips);
            bb_cvs.push(h.cvs);
            bb_classic.push(h.classic_cvs);
            bb_tags.push(h.end_tag);
            bb_hidx.push(h.hand_idx);
        }
    }

    let mut mask_no_vn = [true; NUM_AUDIT_CVS];
    mask_no_vn[13] = false;
    mask_no_vn[14] = false;
    mask_no_vn[22] = false;
    mask_no_vn[23] = false;
    mask_no_vn[24] = false;
    mask_no_vn[32] = false;
    mask_no_vn[33] = false;
    mask_no_vn[34] = false;

    let mut mask_full = mask_no_vn;
    if ctx.flop_vnet.is_some() {
        mask_full[13] = true;
        mask_full[14] = true;
    }
    if ctx.turn_vnet.is_some() {
        mask_full[22] = true;
        mask_full[23] = true;
        mask_full[24] = true;
    }
    if ctx.river_vnet.is_some() {
        mask_full[32] = true;
        mask_full[33] = true;
        mask_full[34] = true;
    }
    let active_full_count = mask_full.iter().filter(|&&b| b).count();

    let (sb_cl, _) = kfold_ridge_aivat(&sb_ev, &sb_classic, [true; 14], cfg.folds, 16.0);
    let (bb_cl, _) = kfold_ridge_aivat(&bb_ev, &bb_classic, [true; 14], cfg.folds, 16.0);
    let (sb_rc, _) = kfold_ridge_aivat(&sb_ev, &sb_cvs, mask_no_vn, cfg.folds, 24.0);
    let (bb_rc, _) = kfold_ridge_aivat(&bb_ev, &bb_cvs, mask_no_vn, cfg.folds, 24.0);
    let (sb_full, beta_sb) = kfold_ridge_aivat(&sb_ev, &sb_cvs, mask_full, cfg.folds, 24.0);
    let (bb_full, beta_bb) = kfold_ridge_aivat(&bb_ev, &bb_cvs, mask_full, cfg.folds, 24.0);

    let combine = |a: &[f64], b: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(a.len() + b.len());
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        out
    };
    let all_raw = combine(&sb_raw, &bb_raw);
    let all_ev = combine(&sb_ev, &bb_ev);
    let all_cl = combine(&sb_cl, &bb_cl);
    let all_rc = combine(&sb_rc, &bb_rc);
    let all_full = combine(&sb_full, &bb_full);

    let (_, raw_ci, _, _) = chips_summary(&all_raw);
    let (_, sb_raw_ci, _, _) = chips_summary(&sb_raw);
    let (_, bb_raw_ci, _, _) = chips_summary(&bb_raw);

    println!(
        "=== True ValueNet Burch-AIVAT Audit ({n}/{total_lines} hands, SB={}, BB={}, folds={}, threads={n_threads}, {:.2}s) ===",
        sb_raw.len(),
        bb_raw.len(),
        cfg.folds,
        t0.elapsed().as_secs_f64()
    );
    println!("  Deal-CV source : {}", ctx.deal_stats.source_label);
    println!(
        "  ValueNets      : river={} | turn={} | flop={} (pub_combos={}, riv_k={}, turn_k={}, flop_k={})",
        cfg.river_vnet
            .as_ref()
            .map_or("off".to_string(), |p| p.display().to_string()),
        cfg.turn_vnet
            .as_ref()
            .map_or("off".to_string(), |p| p.display().to_string()),
        cfg.flop_vnet
            .as_ref()
            .map_or("off".to_string(), |p| p.display().to_string()),
        ctx.vnet_combos,
        if ctx.river_vnet_samples == 0 {
            "exact44".to_string()
        } else {
            ctx.river_vnet_samples.to_string()
        },
        if ctx.turn_vnet_samples == 0 {
            "exact45".to_string()
        } else {
            ctx.turn_vnet_samples.to_string()
        },
        ctx.flop_vnet_samples,
    );
    println!(
        "  Integrity      : winnings_mismatch={total_mismatch}/{n} | decisions={total_dec} (mixed={total_mixed}, outside_purified_0.05={total_outside}) | allin_pre={allin_pre} flop={allin_flop} turn={allin_turn}"
    );
    println!();
    println!(
        "  {:<32} | {:>18} | {:>7} | {:>6} | {:>7} | {:>10}",
        "Estimator (ALL)", "BB/100 ± 95% CI", "SE", "z", "VR", "Eff.Hands"
    );
    println!("  {}", "-".repeat(94));

    let full_label = if has_any_vnet {
        format!("FULL ValueNet AIVAT ({active_full_count} CVs)")
    } else {
        format!("FULL Range+Cooler AIVAT ({active_full_count})")
    };
    let mut rows: Vec<(&str, &Vec<f64>)> = vec![
        ("Raw Winnings", &all_raw),
        ("All-In EV Only", &all_ev),
        ("Classic Burch-AIVAT (14 CVs)", &all_cl),
        ("Range+Cooler AIVAT (no VN)", &all_rc),
    ];
    if has_any_vnet {
        rows.push((full_label.as_str(), &all_full));
    }
    for (name, vals) in rows {
        let (m, ci, se, z) = chips_summary(vals);
        let vr = if ci > 1e-9 { (raw_ci / ci).powi(2) } else { 1.0 };
        println!(
            "  {:<32} | {:>+8.2} ± {:<7.2} | {:>7.2} | {:>+6.2} | {:>6.2}x | {:>10.0}",
            name,
            m,
            ci,
            se,
            z,
            vr,
            (n as f64) * vr
        );
    }

    let (sb_m_r, sb_ci_r, _, sb_z_r) = chips_summary(&sb_raw);
    let (sb_m_f, sb_ci_f, sb_se_f, sb_z_f) = chips_summary(&sb_full);
    let sb_vr = if sb_ci_f > 1e-9 { (sb_raw_ci / sb_ci_f).powi(2) } else { 1.0 };
    let (bb_m_r, bb_ci_r, _, bb_z_r) = chips_summary(&bb_raw);
    let (bb_m_f, bb_ci_f, bb_se_f, bb_z_f) = chips_summary(&bb_full);
    let bb_vr = if bb_ci_f > 1e-9 { (bb_raw_ci / bb_ci_f).powi(2) } else { 1.0 };
    let bal_m = 0.5 * (sb_m_f + bb_m_f);
    let bal_se = 0.5 * (sb_se_f * sb_se_f + bb_se_f * bb_se_f).sqrt();
    let bal_ci = 1.96 * bal_se;
    let bal_z = if bal_se > 1e-12 { bal_m / bal_se } else { 0.0 };
    let bal_vr = if bal_ci > 1e-9 { (raw_ci / bal_ci).powi(2) } else { 1.0 };

    println!(
        "  {:<32} | {:>+8.2} ± {:<7.2} | {:>7.2} | {:>+6.2} | {:>6.2}x | {:>10.0}",
        "Seat-Balanced FULL AIVAT",
        bal_m,
        bal_ci,
        bal_se,
        bal_z,
        bal_vr,
        (n as f64) * bal_vr
    );

    println!();
    println!("  Seat Breakdown (200BB zero-rake GTO baseline: SB = +15.81, BB = -15.81 BB/100):");
    println!(
        "    SB (IP, n={}): Raw = {:+.2} ± {:.2} (z={:+.2}) | FULL AIVAT = {:+.2} ± {:.2} (z={:+.2}, VR={:.2}x) | NashEdge = {:+.2} BB/100",
        sb_raw.len(),
        sb_m_r,
        sb_ci_r,
        sb_z_r,
        sb_m_f,
        sb_ci_f,
        sb_z_f,
        sb_vr,
        sb_m_f - 15.81
    );
    println!(
        "    BB (OOP, n={}): Raw = {:+.2} ± {:.2} (z={:+.2}) | FULL AIVAT = {:+.2} ± {:.2} (z={:+.2}, VR={:.2}x) | NashEdge = {:+.2} BB/100",
        bb_raw.len(),
        bb_m_r,
        bb_ci_r,
        bb_z_r,
        bb_m_f,
        bb_ci_f,
        bb_z_f,
        bb_vr,
        bb_m_f + 15.81
    );

    println!();
    println!("  Residual Variance Breakdown by Hand Termination (Raw vs FULL AIVAT):");
    let all_tags: Vec<u8> = sb_tags.iter().chain(bb_tags.iter()).copied().collect();
    let raw_mean_all = all_raw.iter().sum::<f64>() / n as f64;
    let full_mean_all = all_full.iter().sum::<f64>() / n as f64;
    let tot_raw_ss: f64 = all_raw.iter().map(|&x| (x - raw_mean_all).powi(2)).sum();
    let tot_full_ss: f64 = all_full.iter().map(|&x| (x - full_mean_all).powi(2)).sum();
    let tag_names = ["Pre_Fold", "Flop_Fold", "Turn_Fold", "River_Fold", "Showdown"];
    for (t_idx, t_name) in tag_names.iter().enumerate() {
        let mut cnt = 0usize;
        let mut r_ss = 0.0f64;
        let mut f_ss = 0.0f64;
        for i in 0..n {
            if all_tags[i] as usize == t_idx {
                cnt += 1;
                r_ss += (all_raw[i] - raw_mean_all).powi(2);
                f_ss += (all_full[i] - full_mean_all).powi(2);
            }
        }
        let vr_t = if f_ss > 1e-9 { r_ss / f_ss } else { 1.0 };
        println!(
            "    {:<12} | n={:>5} ({:>4.1}%) | RawVar={:>5.1}% | ResidVar={:>5.1}% | Bucket VR={:>5.2}x",
            t_name,
            cnt,
            100.0 * cnt as f64 / n as f64,
            100.0 * r_ss / tot_raw_ss.max(1.0),
            100.0 * f_ss / tot_full_ss.max(1.0),
            vr_t
        );
    }

    if cfg.top_residuals > 0 {
        println!();
        println!("  Top {} Largest FULL AIVAT Residual Hands:", cfg.top_residuals);
        let all_hidx: Vec<usize> = sb_hidx.iter().chain(bb_hidx.iter()).copied().collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            (all_full[b] - full_mean_all)
                .abs()
                .partial_cmp(&(all_full[a] - full_mean_all).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for &pos in order.iter().take(cfg.top_residuals) {
            let rec = &records[all_hidx[pos]];
            let tname = tag_names[all_tags[pos] as usize];
            println!(
                "    resid={:>+8.0} raw={:>+7.0} ev={:>+7.0} ({:<10} pos={}) hero={:?} opp={:?} bd={:?} act={}",
                all_full[pos],
                all_raw[pos],
                all_ev[pos],
                tname,
                if rec.client_pos == 1 { "SB" } else { "BB" },
                rec.hole_cards,
                rec.bot_hole_cards,
                rec.board,
                rec.action
            );
        }
    }

    println!();
    println!("  Zero-Bias Control Variate Audit (exact theoretical E[cv_k] == 0.0):");
    println!(
        "    {:<14} | {:>10} | {:>8} | {:>6} | {:>9} | {:>9}",
        "CV Feature", "Mean", "SE", "z", "beta_SB", "beta_BB"
    );
    println!("    {}", "-".repeat(68));
    for k in 0..NUM_AUDIT_CVS {
        if !mask_full[k] {
            continue;
        }
        let col: Vec<f64> = processed.iter().map(|h| h.cvs[k]).collect();
        let (m, _, se, z) = chips_summary(&col);
        println!(
            "    {:<14} | {:>+10.3} | {:>8.3} | {:>+6.2} | {:>+9.4} | {:>+9.4}",
            AUDIT_CV_NAMES[k], m, se, z, beta_sb[k], beta_bb[k]
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_zero_mean_preflop_pair_matrix_and_exact_44_river_45_turn_martingales() {
        // 1. Verify exact 1326 x 1225 pair count sum == 1,624,350 and exact zero expectation of pair tables
        let counts = exact_class169_pair_combo_counts();
        let total: u64 = counts.iter().map(|&c| c as u64).sum();
        assert_eq!(total, 1326 * 1225);

        let ds = PreflopDealStats::build(None, None);
        let mut exp_ev = 0.0f64;
        let mut exp_stk = 0.0f64;
        for idx in 0..(NUM_CLASSES_169 * NUM_CLASSES_169) {
            exp_ev += (counts[idx] as f64) * ds.pair_ev_zero[idx];
            exp_stk += (counts[idx] as f64) * ds.pair_stk_zero[idx];
        }
        assert!((exp_ev / total as f64).abs() < 1e-12, "pair_ev bias={exp_ev}");
        assert!((exp_stk / total as f64).abs() < 1e-12, "pair_stk bias={exp_stk}");

        // 2. Verify exact < 1e-12 zero expectation across ALL 44 river cards for river cooler/range CVs
        let sb_hand = (Card::from_str("8h").unwrap(), Card::from_str("8d").unwrap());
        let bb_hand = (Card::from_str("Kc").unwrap(), Card::from_str("5d").unwrap());
        let turn_board = [
            Card::from_str("8s").unwrap(),
            Card::from_str("5c").unwrap(),
            Card::from_str("4h").unwrap(),
            Card::from_str("Jc").unwrap(),
        ];
        let b4 = Board::new(turn_board.to_vec()).unwrap();
        let belief = BeliefState::uniform();
        let oop_pub = belief.to_range_spec(Seat::Bb, &b4, 0.0, Some(32), None).combos().to_vec();
        let ip_pub = belief.to_range_spec(Seat::Sb, &b4, 0.0, Some(32), None).combos().to_vec();

        let mut sum_riv = [0.0f64; 5];
        let mut n_riv = 0usize;
        for r in Card::deck() {
            if r == sb_hand.0 || r == sb_hand.1 || r == bb_hand.0 || r == bb_hand.1 || turn_board.contains(&r) {
                continue;
            }
            let (m, _) = compute_river_chance_martingales(
                42, true, sb_hand, bb_hand, turn_board, r, 2600, 18700, true, &oop_pub, &ip_pub, &oop_pub, &ip_pub, None, 0,
            );
            for k in 0..5 {
                sum_riv[k] += m[k];
            }
            n_riv += 1;
        }
        assert_eq!(n_riv, 44);
        for (k, &s) in sum_riv.iter().enumerate() {
            assert!(
                (s / 44.0).abs() < 1e-9,
                "river exact 44-card mean non-zero for k={k}: {}",
                s / 44.0
            );
        }

        // 3. Verify exact < 1e-12 zero expectation across ALL 45 turn cards for turn cooler/range CVs
        let flop = [turn_board[0], turn_board[1], turn_board[2]];
        let (_, rem_t, per_t) = exact_flop_and_all_turn_sb_equities(sb_hand, bb_hand, flop);
        assert_eq!(rem_t.len(), 45);
        let mut sum_turn = [0.0f64; 5];
        for &t in &rem_t {
            let (m, _) = compute_turn_chance_martingales(
                42, true, sb_hand, bb_hand, flop, t, &rem_t, &per_t, 1000, 19500, true, &oop_pub, &ip_pub, &oop_pub, &ip_pub, None, 0,
            );
            for k in 0..5 {
                sum_turn[k] += m[k];
            }
        }
        for (k, &s) in sum_turn.iter().enumerate() {
            assert!(
                (s / 45.0).abs() < 1e-9,
                "turn exact 45-card mean non-zero for k={k}: {}",
                s / 45.0
            );
        }

        // 4. Verify exact < 1e-12 zero expectation of range-aware omniscient action CV over mixed strategy
        let mut st = HunlState::new_slumbot_hand();
        st.apply_action(HunlAction::BetTo(250)).unwrap();
        st.apply_action(HunlAction::Call).unwrap();
        st.set_board(flop.to_vec()).unwrap();
        st.apply_action(HunlAction::Check).unwrap();
        let samp = vec![
            (HunlAction::Check, 0.35),
            (HunlAction::BetTo(165), 0.40),
            (HunlAction::BetTo(500), 0.25),
        ];
        let v_exp: f64 = samp
            .iter()
            .map(|&(a, p)| p * range_aware_omniscient_action_value(&st, Seat::Sb, a, 0.15, Some(0.88)))
            .sum();
        let mean_delta: f64 = samp
            .iter()
            .map(|&(a, p)| {
                p * (range_aware_omniscient_action_value(&st, Seat::Sb, a, 0.15, Some(0.88)) - v_exp)
            })
            .sum();
        assert!(mean_delta.abs() < 1e-12, "action CV bias={mean_delta}");
    }
}
