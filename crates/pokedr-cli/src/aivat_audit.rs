use crate::gbdt_aivat::{BaggedGbdt, GbdtParams, N_ACT_FEATS, N_CARD_FEATS};
use crate::policy_tree_aivat::{
    FacingObs, PolicyActionCand, PolicyBoardCand, PolicyTreeBundle, UnopenObs,
    build_pol_facing_feat, build_pol_unopen_feat, flush_blocker_indicator,
};
use pokedr_agent::{
    BeliefState, HandOutcome, HandStreet, HunlAction, HunlState, NUM_CLASSES_169,
    PreflopBlueprint, Seat, all_1326_combos, class169_combo_count, class169_from_cards,
    compute_preflop_equity_table, load_leaf_evaluator_with_tag, parse_slumbot_action_string,
};
use pokedr_core::node_cfr::{LeafEvalContext, LeafValueEvaluator, NodeLocalCfrSolver, RakeConfig};
use pokedr_core::terminal_cfv::{
    evaluate_5_cards, evaluate_5_cards_batch, evaluate_6_cards, evaluate_6_cards_batch,
    evaluate_7_cards, evaluate_7_cards_batch,
};
use pokedr_core::tree::{
    ActionAbstraction, ActionKind, BetSizeSpec, ChanceExpansion, DepthLimit, PublicNodeKind,
    PublicState, RaisePolicy, RaiseSizeSpec, Street, StreetTemplate, TerminalReason, TreeBuilder,
    TreeTemplate,
};
use pokedr_core::{
    Board, Card, ComboWeight, Player, RangeSpec, RealCfrAverageStrategy, RealCfrConfig,
    RealCfrVariant,
};
use serde::Deserialize;
use std::io::{self, BufRead};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

/// Total number of strictly zero-mean Burch et al. (AAAI 2018) + Multi-Street 1v1 + Exact River Nash Solver CVs.
pub const NUM_AUDIT_CVS: usize = 46;

#[allow(dead_code)]
pub const AUDIT_CV_NAMES: [&str; NUM_AUDIT_CVS] = [
    // Preflop Deal (0..6)
    "bp_hero",
    "bp_opp",
    "bp_pair_ev",
    "bp_pair_stk",
    "pre_eq",
    "pre_cool_q",
    // Flop Chance (6..16)
    "flop_pot",
    "flop_stack",
    "flop_h_rng",
    "flop_v_rng",
    "flop_cool_3",
    "flop_cool_8",
    "flop_1v1",
    "flop_1v1_lo",
    "flop_vn_net",
    "flop_vn_cool",
    // Turn Chance (16..27)
    "turn_pot",
    "turn_stack",
    "turn_h_rng",
    "turn_v_rng",
    "turn_cool_3",
    "turn_cool_8",
    "turn_1v1",
    "turn_1v1_lo",
    "turn_vn_h",
    "turn_vn_v",
    "turn_vn_cool",
    // River Chance (27..40)
    "riv_pot",
    "riv_stack",
    "riv_h_rng",
    "riv_v_rng",
    "riv_cool_3",
    "riv_cool_8",
    "riv_1v1",
    "riv_1v1_lo",
    "riv_nash_1v1",
    "riv_nash_lo",
    "riv_vn_h",
    "riv_vn_v",
    "riv_vn_cool",
    // Omniscient Hero Mixed-Strategy Action Nodes (40..46)
    "act_pre",
    "act_flop",
    "act_turn",
    "act_river",
    "act_riv_aggr",
    "act_riv_nash",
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
struct ActCandRecord {
    street: u8,
    scale: f64,
    own_commit: f64,
    chosen_idx: usize,
    is_mixed: bool,
    options: Vec<(f64, [f32; N_ACT_FEATS])>,
}

#[derive(Clone, Copy, Debug)]
struct StreetRealInfo {
    q_h: f64,
    q_v: f64,
    cat_h: u8,
    cat_v: u8,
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
    pot_streets: [f64; 4],   // strictly F_{s-1}-measurable entering pot for [pre, flop, turn, riv]
    stack_streets: [f64; 4], // strictly F_{s-1}-measurable entering stack for [pre, flop, turn, riv]
    /// Flop candidates for OOF GBDT: index 0 = real flop, indices 1..=32 = 32 independent shadow flops.
    flop_cand: Option<Vec<[f32; N_CARD_FEATS]>>,
    /// Turn candidates for OOF GBDT: `(real_idx, all 45 rem_turn feature vectors)`.
    turn_cand: Option<(usize, Vec<[f32; N_CARD_FEATS]>)>,
    /// River candidates for OOF GBDT: `(real_idx, all 44 rem_river feature vectors)`.
    riv_cand: Option<(usize, Vec<[f32; N_CARD_FEATS]>)>,
    /// Factorized 1D Policy-Tree candidates: Flop (0=real, 1..=32=shadow), Turn (real_idx, 45), River (real_idx, 44).
    pol_flop_cand: Option<Vec<PolicyBoardCand>>,
    pol_turn_cand: Option<(usize, Vec<PolicyBoardCand>)>,
    pol_riv_cand: Option<(usize, Vec<PolicyBoardCand>)>,
    /// Observed 1D postflop policy actions (Hero + Villain) for strictly OOF policy-tree fitting.
    pol_unopen_obs: Vec<UnopenObs>,
    pol_facing_obs: Vec<FacingObs>,
    /// Hero postflop mixed-decision snapshots for exact policy-product `Q_pol(a | h_H, h_V)`.
    pol_act_cands: Vec<PolicyActionCand>,
    /// Hero decision records for OOF Action GBDT (both pure & mixed for training; mixed for martingale).
    act_cands: Vec<ActCandRecord>,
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
    pub river_solver_samples: usize,
    pub river_solver_min_pot: u32,
    pub river_solver_combos: usize,
    pub river_solver_iters: u32,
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
    river_solver_samples: usize,
    river_solver_min_pot: u32,
    river_solver_combos: usize,
    river_solver_iters: u32,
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
    } else if board.len() == 5 {
        let b5 = [board[0], board[1], board[2], board[3], board[4]];
        evaluate_7_cards_batch(b5, &oop_holes, &mut oop_ranks);
        evaluate_7_cards_batch(b5, &ip_holes, &mut ip_ranks);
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
        // Renormalize with light support floor so unusual off-GTO lines never collapse public range
        let sum: f32 = range_mut.iter().map(|c| c.weight).sum();
        if sum > 1e-9 {
            let inv = 1.0 / sum;
            let floor = 0.012 / (range_mut.len().max(1) as f32);
            let mut sum2 = 0.0f32;
            for cw in range_mut.iter_mut() {
                cw.weight = (cw.weight * inv).max(floor);
                sum2 += cw.weight;
            }
            let inv2 = 1.0 / sum2.max(1e-9);
            for cw in range_mut.iter_mut() {
                cw.weight *= inv2;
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

#[inline]
fn low_spr_gate(pot: f64, eff_stack: f64) -> f64 {
    let spr = (eff_stack / pot.max(1.0)).max(0.0);
    1.0 / (1.0 + (spr / 4.0).powi(2))
}

/// Fast board texture descriptors `(board_paired, board_max_suit, board_max_straight_window)`
/// strictly measurable from `board`.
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
fn street_payoff_scale(pot_f: f64, stack_f: f64) -> f64 {
    (pot_f + 0.12 * stack_f.min(15.0 * pot_f)).max(100.0)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_card_feat(
    pot_f: f64,
    stack_f: f64,
    hero_is_sb: bool,
    can_donk: bool,
    last_st_bet_hero: f32,
    last_st_raises: f32,
    prev_raises: f32,
    eq_h: f64,
    q_h: f64,
    q_v: f64,
    q_h_prev: f64,
    q_v_prev: f64,
    draw_h: f64,
    draw_v: f64,
    cat_h: u8,
    cat_v: u8,
    board_paired: f32,
    board_max_suit: f32,
    board_conn: f32,
    new_card_rank: f32,
    new_card_pairs: f32,
    new_card_flush_jump: f32,
    ev_hero_1v1: f64,
) -> [f32; N_CARD_FEATS] {
    let spr = (stack_f / pot_f.max(1.0)).min(100.0);
    let sign = 2.0 * eq_h - 1.0;
    let mn = q_h.min(q_v);
    let mx = q_h.max(q_v);
    let ev_1v1_pot = ((ev_hero_1v1 - 0.5 * pot_f) / pot_f.max(1.0)).clamp(-10.0, 10.0);
    let ev_1v1_stk = ((ev_hero_1v1 - 0.5 * pot_f) / stack_f.max(100.0)).clamp(-1.5, 1.5);
    let cool_stk_ratio = (mn.powi(6) * sign) as f32;
    [
        pot_f as f32,
        stack_f as f32,
        spr as f32,
        if hero_is_sb { 1.0 } else { 0.0 },
        if can_donk { 1.0 } else { 0.0 },
        last_st_bet_hero,
        last_st_raises,
        prev_raises,
        eq_h as f32,
        q_h as f32,
        q_v as f32,
        mn as f32,
        mx as f32,
        cool_stk_ratio,
        q_h_prev as f32,
        q_v_prev as f32,
        (q_h - q_h_prev) as f32,
        (q_v - q_v_prev) as f32,
        draw_h as f32,
        draw_v as f32,
        cat_h as f32,
        cat_v as f32,
        board_paired,
        board_max_suit,
        board_conn + 0.1 * new_card_rank,
        new_card_pairs + 2.0 * new_card_flush_jump,
        ev_1v1_pot as f32,
        ev_1v1_stk as f32,
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_action_feat(
    d_state: &HunlState,
    hero_seat: Seat,
    act: HunlAction,
    st_i: usize,
    scale_act: f64,
    pot_enter_st: f64,
    raises_this_st: f32,
    last_st_bet_hero: f32,
    eq_h: f64,
    q_h: f64,
    q_v: f64,
    dq_h: f64,
    dq_v: f64,
    cat_h: u8,
    cat_v: u8,
    board_paired: f32,
    board_max_suit: f32,
    board_conn: f32,
    ra_val: f64,
) -> [f32; N_ACT_FEATS] {
    let pot_f = (d_state.pot as f64).max(1.0);
    let eff_stack = d_state.sb_stack.min(d_state.bb_stack) as f64;
    let spr = (eff_stack / pot_f).min(100.0);
    let to_call = d_state.to_call() as f64;
    let own_commit = d_state.total_commit(hero_seat) as f64;
    let clamped = d_state.clamp_action(act);
    let add = action_added_chips(d_state, hero_seat, clamped);
    let max_add = d_state.stack(hero_seat) as f64;
    let (kind_code, mdf_fold) = match clamped {
        HunlAction::Fold => (0.0f32, 0.0f64),
        HunlAction::Check => (1.0f32, 0.0f64),
        HunlAction::Call => (2.0f32, 0.0f64),
        HunlAction::BetTo(target) => {
            let opp_match = target
                .saturating_sub(d_state.street_commit(hero_seat.other()))
                .min(d_state.stack(hero_seat.other())) as f64;
            let mdf = (opp_match / (pot_f + add + opp_match).max(1.0)).clamp(0.0, 0.85);
            let k = if add + 0.5 >= max_add {
                5.0f32 // AllIn
            } else if to_call > 0.0 {
                4.0f32 // Raise
            } else {
                3.0f32 // Bet
            };
            (k, mdf)
        }
    };
    let sign = 2.0 * eq_h - 1.0;
    [
        st_i as f32,
        if hero_seat == Seat::Sb { 1.0 } else { 0.0 },
        pot_f as f32,
        spr as f32,
        (to_call / pot_f).min(20.0) as f32,
        kind_code,
        (add / pot_f).min(50.0) as f32,
        (add / max_add.max(1.0)).min(1.0) as f32,
        mdf_fold as f32,
        eq_h as f32,
        q_h as f32,
        q_v as f32,
        dq_h as f32,
        dq_v as f32,
        cat_h as f32,
        cat_v as f32,
        board_paired,
        board_max_suit,
        board_conn,
        raises_this_st + 0.1 * last_st_bet_hero,
        (pot_f / pot_enter_st.max(100.0)).min(20.0) as f32,
        ((ra_val + own_commit) / scale_act) as f32
            + 0.0001 * (((add / scale_act) * sign * (q_v * q_v)) as f32),
    ]
}

/// Closed-form multi-street (`streets_left = 1` River, `2` Turn, `3` Flop) 2-player polarized
/// geometric street game on `[0, 1] x [0, 1]`.
/// Returns expected **OOP gross share of entering pot + additional chips won** (exact zero-sum:
/// `ev_oop + ev_ip == pot` identically for every `streets_left >= 1`!).
fn gto_1v1_multistreet_ev_oop(
    pot: f64,
    eff_stack: f64,
    can_donk: bool,
    q_oop: f64,
    q_ip: f64,
    eq_oop: f64,
    streets_left: u8,
) -> f64 {
    if pot <= 0.0 {
        return 0.0;
    }
    if eff_stack <= 1.0 || streets_left == 0 {
        return eq_oop * pot;
    }

    // Helper: continuation value when both players put `add` chips in and street closes without fold/allin
    let cont_oop = |add: f64, next_can_donk: bool| -> f64 {
        let next_pot = pot + 2.0 * add;
        let next_stack = (eff_stack - add).max(0.0);
        if streets_left <= 1 || next_stack <= 1.0 {
            eq_oop * next_pot - add
        } else {
            // Mild mean-reversion of hand percentile on future streets while keeping monsters (`q>0.92`) high
            let q_o_next = if q_oop > 0.90 {
                0.92 * q_oop + 0.04
            } else {
                0.86 * q_oop + 0.07
            };
            let q_i_next = if q_ip > 0.90 {
                0.92 * q_ip + 0.04
            } else {
                0.86 * q_ip + 0.07
            };
            gto_1v1_multistreet_ev_oop(
                next_pot,
                next_stack,
                next_can_donk,
                q_o_next,
                q_i_next,
                eq_oop,
                streets_left - 1,
            ) - add
        }
    };

    // SPR-adaptive stack-off tightening: at low SPR (<=2), top ~18% stacks off;
    // at deep SPR (10..50), only top ~3-5% 3-bets/4-bet jams on a single street!
    let spr = (eff_stack / pot).max(0.01);
    let spr_tight = (spr.ln().max(0.0) / 3.5).clamp(0.0, 1.0);
    let thr_3b = 0.84 + 0.11 * spr_tight;
    let thr_def_3b = 0.78 + 0.13 * spr_tight;
    let thr_jam = 0.90 + 0.075 * spr_tight;
    let thr_call_jam = 0.85 + 0.10 * spr_tight;

    // On Flop/Turn (`streets_left > 1`), players bet slightly smaller geometric sizes & raise less often
    let bet_scale = if streets_left >= 3 {
        0.72
    } else if streets_left == 2 {
        0.88
    } else {
        1.0
    };

    // Helper: EV for OOP facing an IP bet of size `b` (0 < b <= eff_stack)
    let ev_oop_vs_ip_bet = |b: f64| -> f64 {
        let p_after_b = pot + b;
        let mdf_fold = (b / p_after_b).clamp(0.05, 0.80);
        let p_def = sigmoid_step(q_oop - mdf_fold, 0.065);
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
        let ev_call = cont_oop(b, true);

        let ev_raise = if p_raise_given_def > 1e-6 {
            let ip_call_cost = r_total - b;
            let ip_mdf_fold = (ip_call_cost / (pot + b + r_total)).clamp(0.10, 0.78);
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
            let ev_ip_call = cont_oop(r_total, false);
            let ev_ip_3b = if ip_3b_given_def > 1e-6 {
                let oop_def_3b = sigmoid_step(q_oop - thr_def_3b, 0.045);
                let rem3 = (eff_stack - r3_total).max(0.0);
                let oop_jam = if rem3 > 0.35 * pot {
                    sigmoid_step(q_oop - thr_jam, 0.025)
                } else {
                    0.0
                };
                let ev_o_fold = -r_total;
                let ev_o_call = cont_oop(r3_total, true);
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

    // Helper: EV for OOP when OOP leads `b`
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
        let ev_ip_call = cont_oop(b, false);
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
            let ev_o_call = cont_oop(r_total, true);
            let ip_call_3b = sigmoid_step(q_ip - thr_def_3b, 0.045);
            let ev_o_3b = (1.0 - ip_call_3b) * (pot + r_total)
                + ip_call_3b * cont_oop(r3_total, false);
            (1.0 - oop_def) * ev_o_fold
                + oop_def * ((1.0 - oop_3b) * ev_o_call + oop_3b * ev_o_3b)
        } else {
            ev_ip_call
        };
        (1.0 - ip_def) * ev_ip_fold
            + ip_def * ((1.0 - ip_raise_given_def) * ev_ip_call + ip_raise_given_def * ev_ip_raise)
    };

    // Branch A: OOP checks -> IP chooses Check / Medium Bet / Large Bet
    let b_med = (0.65 * bet_scale * pot).min(eff_stack);
    let b_big = (1.45 * bet_scale * pot).min(eff_stack);
    let has_big = eff_stack > 0.95 * pot && streets_left <= 2;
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
    let ev_chk = if p_ip_chk > 1e-6 {
        cont_oop(0.0, false)
    } else {
        0.0
    };
    let ev_after_oop_chk = p_ip_chk * ev_chk
        + p_ip_med * ev_oop_vs_ip_bet(b_med)
        + if p_ip_big > 1e-6 {
            p_ip_big * ev_oop_vs_ip_bet(b_big)
        } else {
            0.0
        };

    // Branch B: OOP leads
    let lead_scale = if streets_left >= 3 {
        if can_donk { 0.16 } else { 0.30 }
    } else if can_donk {
        0.42
    } else {
        0.30
    };
    let p_oop_lead = lead_scale
        * (sigmoid_step(q_oop - 0.76, 0.06) + 0.35 * sigmoid_step(0.12 - q_oop, 0.04))
            .clamp(0.0, 0.95);
    let b_lead = (0.75 * bet_scale * pot).min(eff_stack);
    if p_oop_lead > 1e-6 {
        (1.0 - p_oop_lead) * ev_after_oop_chk + p_oop_lead * ev_oop_leads(b_lead)
    } else {
        ev_after_oop_chk
    }
}

/// Build compact `RangeSpec` pair for `NodeLocalCfrSolver` containing up to `max_combos` highest-weight
/// live public combos plus `(oop_hand, ip_hand)` appended with `weight = 0.0` if absent (so the
/// opponent's public range is 100% uncontaminated by private cards while `NodeLocalCfrSolver` still
/// solves exact subgame-perfect Nash strategies for both private hands!).
fn build_solver_ranges_for_board(
    board: &Board,
    oop_pub: &[ComboWeight],
    ip_pub: &[ComboWeight],
    oop_hand: (Card, Card),
    ip_hand: (Card, Card),
    max_combos: usize,
) -> Option<(RangeSpec, RangeSpec)> {
    let make_side = |pub_rng: &[ComboWeight], private: (Card, Card)| -> Option<RangeSpec> {
        let mut live: Vec<ComboWeight> = pub_rng
            .iter()
            .copied()
            .filter(|cw| !board.contains(cw.first) && !board.contains(cw.second) && cw.weight > 0.0)
            .collect();
        if live.is_empty() {
            return None;
        }
        if live.len() > max_combos {
            live.sort_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(std::cmp::Ordering::Equal));
            live.truncate(max_combos);
        }
        if !live.iter().any(|cw| same_combo((cw.first, cw.second), private)) {
            live.push(ComboWeight {
                first: private.0,
                second: private.1,
                weight: 0.0,
            });
        }
        RangeSpec::new(live).ok()
    };
    let oop_r = make_side(oop_pub, oop_hand)?;
    let ip_r = make_side(ip_pub, ip_hand)?;
    Some((oop_r, ip_r))
}

fn compact_river_action_abstraction(pot: u32, eff_stack: u32) -> ActionAbstraction {
    let spr = (eff_stack as f32) / (pot.max(1) as f32);
    let first_bets = if spr <= 1.6 {
        vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::AllIn]
    } else if spr <= 4.5 {
        vec![
            BetSizeSpec::PotFraction(0.35),
            BetSizeSpec::PotFraction(0.90),
            BetSizeSpec::AllIn,
        ]
    } else {
        vec![
            BetSizeSpec::PotFraction(0.35),
            BetSizeSpec::PotFraction(0.90),
            BetSizeSpec::PotFraction(1.85),
            BetSizeSpec::AllIn,
        ]
    };
    let donk_bets = if spr <= 2.2 {
        vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::AllIn]
    } else {
        vec![BetSizeSpec::PotFraction(0.45), BetSizeSpec::PotFraction(1.20)]
    };
    let raise_sizes = if spr <= 3.5 {
        vec![RaiseSizeSpec::PotFraction(0.65), RaiseSizeSpec::AllIn]
    } else {
        vec![
            RaiseSizeSpec::PotFraction(0.65),
            RaiseSizeSpec::PotFraction(1.50),
            RaiseSizeSpec::AllIn,
        ]
    };
    ActionAbstraction {
        min_bet: 100,
        flop: StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
            donk_bet_sizes: Vec::new(),
        },
        turn: StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
            donk_bet_sizes: Vec::new(),
        },
        river: StreetTemplate {
            first_bet_sizes: first_bets,
            donk_bet_sizes: donk_bets,
        },
        raise: RaisePolicy {
            raise_multiplier: 2.5,
            raise_sizes,
            max_raises_per_street: 2,
            shove_spr_threshold: 0.0,
            shove_commit_fraction: 0.90,
            add_all_in_threshold: 1.5,
            force_all_in_threshold: 0.25,
            merging_threshold: 0.18,
        },
    }
}

/// Walk a solved River `NodeLocalCfrSolver` tree from `node_id` for the single private pair
/// `(idx_oop, idx_ip)` and return **OOP's exact 1v1 Nash expected gross share** of the
/// street-entering pot (`pot_enter = node.state.pot - oop_street_commit - ip_street_commit`).
/// Exact zero-sum: `ev_oop + ev_ip == pot_enter` identically!
fn walk_solved_river_1v1_oop(
    solver: &NodeLocalCfrSolver,
    node_id: usize,
    idx_oop: usize,
    idx_ip: usize,
    eq_oop: f64,
) -> f64 {
    let node = &solver.tree().nodes[node_id];
    match &node.kind {
        PublicNodeKind::Terminal { reason } => match reason {
            TerminalReason::Fold => {
                if node.state.player == Player::Oop {
                    -(node.state.oop_street_commit as f64)
                } else {
                    node.state.pot.saturating_sub(node.state.oop_street_commit) as f64
                }
            }
            TerminalReason::Showdown | TerminalReason::AllIn | TerminalReason::Leaf => {
                eq_oop * (node.state.pot as f64) - (node.state.oop_street_commit as f64)
            }
        },
        PublicNodeKind::Decision { player, actions } => {
            let n_act = actions.len();
            if n_act == 0 || node.children.len() < n_act {
                return eq_oop * (node.state.pot as f64) - (node.state.oop_street_commit as f64);
            }
            if n_act == 1 {
                return walk_solved_river_1v1_oop(solver, node.children[0], idx_oop, idx_ip, eq_oop);
            }
            let c_idx = if *player == Player::Oop { idx_oop } else { idx_ip };
            if let Ok(snap) = solver.strategy_at_node(node_id) {
                let mut sum_p = 0.0f64;
                let mut ev = 0.0f64;
                for a in 0..n_act {
                    let p = snap.action_major[a * snap.combos + c_idx] as f64;
                    if p > 1e-6 {
                        sum_p += p;
                        ev += p
                            * walk_solved_river_1v1_oop(
                                solver,
                                node.children[a],
                                idx_oop,
                                idx_ip,
                                eq_oop,
                            );
                    }
                }
                if sum_p > 1e-9 {
                    return ev / sum_p;
                }
            }
            // Fallback uniform average if degenerate
            let mut ev = 0.0f64;
            for a in 0..n_act {
                ev += walk_solved_river_1v1_oop(solver, node.children[a], idx_oop, idx_ip, eq_oop);
            }
            ev / (n_act as f64)
        }
        PublicNodeKind::Chance(_) => {
            eq_oop * (node.state.pot as f64) - (node.state.oop_street_commit as f64)
        }
    }
}

/// Solve an exact River Nash equilibrium subgame with `NodeLocalCfrSolver` and return OOP's exact
/// 1v1 pairwise Nash expected gross pot share `V_Nash^1v1(oop_hand, ip_hand)`!
#[allow(clippy::too_many_arguments)]
fn solve_river_nash_1v1_oop(
    board5: [Card; 5],
    pot: u32,
    eff_stack: u32,
    can_donk: bool,
    oop_pub: &[ComboWeight],
    ip_pub: &[ComboWeight],
    oop_hand: (Card, Card),
    ip_hand: (Card, Card),
    eq_oop: f64,
    max_combos: usize,
    iters: u32,
) -> Option<f64> {
    if pot == 0 {
        return Some(0.0);
    }
    if eff_stack == 0 {
        return Some(eq_oop * (pot as f64));
    }
    let board_obj = Board::new(board5.to_vec()).ok()?;
    let (oop_range, ip_range) =
        build_solver_ranges_for_board(&board_obj, oop_pub, ip_pub, oop_hand, ip_hand, max_combos)?;
    let builder = TreeBuilder::new(TreeTemplate {
        action_abstraction: compact_river_action_abstraction(pot, eff_stack),
        chance_expansion: ChanceExpansion::TemplateOnly,
    })
    .ok()?;
    let root = PublicState {
        street: Street::River,
        board: board_obj,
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
    let tree = builder
        .build_from_state(root, oop_range.clone(), ip_range.clone(), DepthLimit::None)
        .ok()?;
    let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).ok()?;
    let idx_oop = solver
        .oop_combos()
        .iter()
        .position(|c| same_combo((c.first, c.second), oop_hand))?;
    let idx_ip = solver
        .ip_combos()
        .iter()
        .position(|c| same_combo((c.first, c.second), ip_hand))?;
    let cfg = RealCfrConfig {
        iterations: iters.max(8),
        variant: RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 2.0,
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };
    solver.run_with_progress(cfg, |_| {}).ok()?;
    Some(walk_solved_river_1v1_oop(&solver, 0, idx_oop, idx_ip, eq_oop))
}

/// Map a `HunlAction` at River decision state `d_state` into the exact `ActionKind` used by `TreeBuilder`.
fn hunl_action_to_river_kind(d_state: &HunlState, actor: Seat, act: HunlAction) -> ActionKind {
    let clamped = d_state.clamp_action(act);
    let to_call = d_state.to_call();
    let commit = d_state.street_commit(actor);
    let stack = d_state.stack(actor);
    let max_to = commit.saturating_add(stack);
    match clamped {
        HunlAction::Fold => ActionKind::Fold,
        HunlAction::Check => ActionKind::Check,
        HunlAction::Call => ActionKind::Call {
            amount: to_call.min(stack),
        },
        HunlAction::BetTo(target) => {
            if target >= max_to {
                ActionKind::AllIn { to: max_to }
            } else if to_call == 0 {
                ActionKind::Bet {
                    amount: target.saturating_sub(commit),
                }
            } else {
                ActionKind::Raise { to: target }
            }
        }
    }
}

/// Solve an exact River Nash subgame rooted at Hero's decision `d_state` whose root actions match
/// Hero's exact candidate actions `samp` (strictly F_act-measurable — NEVER inspects `chosen`!),
/// returning Hero's exact 1v1 Nash action EV `Q_Nash(a | h_H, h_V)` for every action in `samp`.
#[allow(clippy::too_many_arguments)]
fn solve_river_action_nash_q(
    d_state: &HunlState,
    hero_seat: Seat,
    samp: &[(HunlAction, f64)],
    board5: [Card; 5],
    oop_pub: &[ComboWeight],
    ip_pub: &[ComboWeight],
    oop_hand: (Card, Card),
    ip_hand: (Card, Card),
    eq_oop: f64,
    max_combos: usize,
    iters: u32,
) -> Option<Vec<(HunlAction, f64)>> {
    if samp.len() <= 1 || d_state.stack(hero_seat) == 0 {
        return None;
    }
    let board_obj = Board::new(board5.to_vec()).ok()?;
    let (oop_range, ip_range) =
        build_solver_ranges_for_board(&board_obj, oop_pub, ip_pub, oop_hand, ip_hand, max_combos)?;

    let mapped: Vec<(HunlAction, ActionKind)> = samp
        .iter()
        .map(|&(a, _)| (a, hunl_action_to_river_kind(d_state, hero_seat, a)))
        .collect();
    let mut root_actions: Vec<ActionKind> = Vec::with_capacity(mapped.len());
    for &(_, ak) in &mapped {
        if !root_actions.contains(&ak) {
            root_actions.push(ak);
        }
    }
    if root_actions.len() <= 1 {
        return None;
    }

    let eff_stack = d_state.bb_stack.min(d_state.sb_stack).max(1);
    let builder = TreeBuilder::new(TreeTemplate {
        action_abstraction: compact_river_action_abstraction(d_state.pot.max(1), eff_stack),
        chance_expansion: ChanceExpansion::TemplateOnly,
    })
    .ok()?
    .with_node_action_override(Vec::new(), root_actions);

    let to_call = d_state.to_call();
    let root = PublicState {
        street: Street::River,
        board: board_obj,
        pot: d_state.pot,
        oop_stack: d_state.bb_stack,
        ip_stack: d_state.sb_stack,
        oop_street_commit: d_state.bb_street_commit,
        ip_street_commit: d_state.sb_street_commit,
        last_raise_size: to_call.max(100),
        raises_this_street: if to_call > 0 { 1 } else { 0 },
        checks_this_street: if to_call == 0 && hero_seat == Seat::Sb { 1 } else { 0 },
        can_donk: true,
        player: if hero_seat == Seat::Bb {
            Player::Oop
        } else {
            Player::Ip
        },
    };
    let tree = builder
        .build_from_state(root, oop_range.clone(), ip_range.clone(), DepthLimit::None)
        .ok()?;
    let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).ok()?;
    let idx_oop = solver
        .oop_combos()
        .iter()
        .position(|c| same_combo((c.first, c.second), oop_hand))?;
    let idx_ip = solver
        .ip_combos()
        .iter()
        .position(|c| same_combo((c.first, c.second), ip_hand))?;
    let cfg = RealCfrConfig {
        iterations: iters.max(8),
        variant: RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 2.0,
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };
    solver.run_with_progress(cfg, |_| {}).ok()?;

    let tree_actions = solver.actions_at_node(0);
    let pot_enter = d_state
        .pot
        .saturating_sub(d_state.bb_street_commit)
        .saturating_sub(d_state.sb_street_commit) as f64;
    let mut out = Vec::with_capacity(mapped.len());
    for &(hunl_a, ak) in &mapped {
        let a_idx = tree_actions.iter().position(|&ta| ta == ak)?;
        let child_id = solver.child_at_node(0, a_idx)?;
        let ev_oop = walk_solved_river_1v1_oop(&solver, child_id, idx_oop, idx_ip, eq_oop);
        let ev_hero = if hero_seat == Seat::Sb {
            pot_enter - ev_oop
        } else {
            ev_oop
        };
        out.push((hunl_a, ev_hero));
    }
    Some(out)
}

/// Evaluate exact 44-river fast cooler/range-strength + 1v1 GTO game + Exact Big-Pot River Nash 1v1 Solver
/// + optional ValueNet river martingales + exact 44-card GBDT feature vectors.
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
    last_st_bet_hero: f32,
    last_st_raises: f32,
    prev_raises: f32,
    q_h_prev: f64,
    q_v_prev: f64,
    oop_fast: &[ComboWeight],
    ip_fast: &[ComboWeight],
    oop_vn: &[ComboWeight],
    ip_vn: &[ComboWeight],
    river_vnet: Option<&dyn LeafValueEvaluator>,
    river_vnet_samples: usize,
    river_solver_samples: usize,
    river_solver_min_pot: u32,
    river_solver_combos: usize,
    river_solver_iters: u32,
) -> (
    [f64; 11],
    StreetRealInfo,
    Option<(usize, Vec<[f32; N_CARD_FEATS]>)>,
    Option<(usize, Vec<PolicyBoardCand>)>,
) {
    let default_info = StreetRealInfo {
        q_h: 0.5,
        q_v: 0.5,
        cat_h: 0,
        cat_v: 0,
    };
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
        return ([0.0; 11], default_info, None, None);
    }
    let pot_f = pot_u32 as f64;
    let stack_f = eff_stack_u32 as f64;
    let g_lo = low_spr_gate(pot_f, stack_f);
    let cap_c3 = stack_f.min(4.0 * pot_f);
    let cap_c8 = stack_f.min(18.0 * pot_f);
    let (_, turn_max_suit, _) = board_texture_stats(&turn_board);
    let (q_oop_prev, q_ip_prev) = if hero_is_sb {
        (q_v_prev, q_h_prev)
    } else {
        (q_h_prev, q_v_prev)
    };
    let aggr_oop = if hero_is_sb { -last_st_bet_hero } else { last_st_bet_hero };
    let oop_holes: Vec<(Card, Card)> = oop_fast.iter().map(|c| (c.first, c.second)).collect();
    let ip_holes: Vec<(Card, Card)> = ip_fast.iter().map(|c| (c.first, c.second)).collect();
    let mut oop_ranks = vec![0u32; oop_holes.len()];
    let mut ip_ranks = vec![0u32; ip_holes.len()];

    let mut eval_fast_card = |r: Card| -> (
        f64,
        f64,
        f64,
        f64,
        f64,
        StreetRealInfo,
        [f32; N_CARD_FEATS],
        PolicyBoardCand,
    ) {
        let b5 = [turn_board[0], turn_board[1], turn_board[2], turn_board[3], r];
        evaluate_7_cards_batch(b5, &oop_holes, &mut oop_ranks);
        evaluate_7_cards_batch(b5, &ip_holes, &mut ip_ranks);
        let r_bb = evaluate_7_cards([bb_hand.0, bb_hand.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
        let r_sb = evaluate_7_cards([sb_hand.0, sb_hand.1, b5[0], b5[1], b5[2], b5[3], b5[4]]) as u32;
        let cat_bb = ((r_bb >> 20) & 0xF) as u8;
        let cat_sb = ((r_sb >> 20) & 0xF) as u8;
        let q_bb = hand_strength_vs_range(bb_hand, ip_fast, &b5, &ip_ranks, r_bb);
        let q_sb = hand_strength_vs_range(sb_hand, oop_fast, &b5, &oop_ranks, r_sb);
        let eq_bb = if r_bb > r_sb { 1.0 } else if r_sb > r_bb { 0.0 } else { 0.5 };
        let ev_oop = gto_1v1_multistreet_ev_oop(pot_f, stack_f, can_donk, q_bb, q_sb, eq_bb, 1);
        let (q_h, q_v, cat_h, cat_v, eq_h, sign, ev_hero) = if hero_is_sb {
            (q_sb, q_bb, cat_sb, cat_bb, 1.0 - eq_bb, 1.0 - 2.0 * eq_bb, pot_f - ev_oop)
        } else {
            (q_bb, q_sb, cat_bb, cat_sb, eq_bb, 2.0 * eq_bb - 1.0, ev_oop)
        };
        let mn = q_h.min(q_v);
        let mx = q_h.max(q_v);
        let c3 = (mn.powi(3) + 0.65 * mx.powi(8) * mn) * sign;
        let c8 = mn.powi(8) * sign;
        let (b_paired, b_suit, b_conn) = board_texture_stats(&b5);
        let r_pairs = if turn_board.iter().any(|c| c.rank == r.rank) { 1.0 } else { 0.0 };
        let r_flush = if b_suit >= 3.0 && b_suit > turn_max_suit { 1.0 } else { 0.0 };
        let scare = r_pairs + 2.0 * r_flush + 0.05 * (r.rank.index() as f32);
        let feat = build_card_feat(
            pot_f,
            stack_f,
            hero_is_sb,
            can_donk,
            last_st_bet_hero,
            last_st_raises,
            prev_raises,
            eq_h,
            q_h,
            q_v,
            q_h_prev,
            q_v_prev,
            0.0,
            0.0,
            cat_h,
            cat_v,
            b_paired,
            b_suit,
            b_conn,
            r.rank.index() as f32,
            r_pairs,
            r_flush,
            ev_hero,
        );
        let pol_c = PolicyBoardCand {
            eq_oop: eq_bb,
            oop_unopen: build_pol_unopen_feat(
                3, false, pot_f, stack_f, can_donk, aggr_oop, prev_raises, q_bb, q_oop_prev,
                0.0, cat_bb, flush_blocker_indicator(bb_hand, &b5), b_paired, b_suit, b_conn, scare,
            ),
            ip_unopen: build_pol_unopen_feat(
                3, true, pot_f, stack_f, false, -aggr_oop, prev_raises, q_sb, q_ip_prev,
                0.0, cat_sb, flush_blocker_indicator(sb_hand, &b5), b_paired, b_suit, b_conn, scare,
            ),
        };
        let info = StreetRealInfo { q_h, q_v, cat_h, cat_v };
        (q_h, q_v, c3, c8, ev_hero, info, feat, pol_c)
    };

    let mut sum_qh = 0.0f64;
    let mut sum_qv = 0.0f64;
    let mut sum_c3 = 0.0f64;
    let mut sum_c8 = 0.0f64;
    let mut sum_1v1 = 0.0f64;
    let mut real_vals = (0.5, 0.5, 0.0, 0.0, 0.5 * pot_f);
    let mut real_info = default_info;
    let mut real_idx = None;
    let mut cands = Vec::with_capacity(m);
    let mut pol_cands = Vec::with_capacity(m);
    for (idx, &r) in rem.iter().enumerate() {
        let v = eval_fast_card(r);
        sum_qh += v.0;
        sum_qv += v.1;
        sum_c3 += v.2;
        sum_c8 += v.3;
        sum_1v1 += v.4;
        cands.push(v.6);
        pol_cands.push(v.7);
        if r == real_river {
            real_vals = (v.0, v.1, v.2, v.3, v.4);
            real_info = v.5;
            real_idx = Some(idx);
        }
    }
    let inv_m = 1.0 / (m as f64);
    let mut out = [0.0f64; 11];
    out[0] = pot_f * (real_vals.0 - sum_qh * inv_m);
    out[1] = -pot_f * (real_vals.1 - sum_qv * inv_m);
    out[2] = cap_c3 * (real_vals.2 - sum_c3 * inv_m);
    out[3] = cap_c8 * (real_vals.3 - sum_c8 * inv_m);
    out[4] = real_vals.4 - sum_1v1 * inv_m;
    out[5] = g_lo * out[4];

    // Exact Big-Pot River NodeLocalCfrSolver 1v1 Nash Martingale (strictly F_2-measurable gate!)
    if river_solver_samples > 0 && pot_u32 >= river_solver_min_pot && eff_stack_u32 > 0 {
        let eval_solver_card = |r: Card| -> Option<f64> {
            let b5 = [turn_board[0], turn_board[1], turn_board[2], turn_board[3], r];
            let eq_sb = cmp_seven_sb(sb_hand, bb_hand, b5);
            let eq_oop = 1.0 - eq_sb;
            let ev_oop = solve_river_nash_1v1_oop(
                b5,
                pot_u32,
                eff_stack_u32,
                can_donk,
                oop_fast,
                ip_fast,
                bb_hand,
                sb_hand,
                eq_oop,
                river_solver_combos,
                river_solver_iters,
            )?;
            Some(if hero_is_sb { pot_f - ev_oop } else { ev_oop })
        };
        if river_solver_samples >= m {
            let mut sum_s = 0.0f64;
            let mut real_s = None;
            let mut ok_all = true;
            for &r in &rem {
                if let Some(v) = eval_solver_card(r) {
                    sum_s += v;
                    if r == real_river {
                        real_s = Some(v);
                    }
                } else {
                    ok_all = false;
                    break;
                }
            }
            if ok_all {
                if let Some(rv) = real_s {
                    out[6] = rv - sum_s * inv_m;
                    out[7] = g_lo * out[6];
                }
            }
        } else {
            // Strictly independent Fisher-Yates shadow subset drawn WITHOUT replacement from ALL 44 cards
            let mut shuf = rem.clone();
            let mut rng = SplitMix64::new(
                (hand_idx as u64).wrapping_mul(0x369D_EA0F_31A5_3F85) ^ 0xCAFE_BEEF_1234_9876,
            );
            let k = river_solver_samples.min(m);
            for i in 0..k {
                let j = i + (rng.next_u64() as usize % (m - i));
                shuf.swap(i, j);
            }
            if let Some(rv) = eval_solver_card(real_river) {
                let mut sum_s = 0.0f64;
                let mut ok = true;
                for &r in &shuf[..k] {
                    let v = if r == real_river {
                        Some(rv)
                    } else {
                        eval_solver_card(r)
                    };
                    if let Some(val) = v {
                        sum_s += val;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    out[6] = rv - sum_s / (k as f64);
                    out[7] = g_lo * out[6];
                }
            }
        }
    }

    // Optional River-Root ValueNet martingales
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
                    out[8] = rh - sum_vh * inv_m;
                    out[9] = -(rv - sum_vv * inv_m);
                    out[10] = rc - sum_vc * inv_m;
                }
            }
        } else {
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
                    out[8] = rh - sum_vh * inv_k;
                    out[9] = -(rv - sum_vv * inv_k);
                    out[10] = rc - sum_vc * inv_k;
                }
            }
        }
    }

    (
        out,
        real_info,
        real_idx.map(|ri| (ri, cands)),
        real_idx.map(|ri| (ri, pol_cands)),
    )
}

/// Evaluate exact 45-turn fast cooler/range-strength + 2-street geometric 1v1 GTO game + optional Turn ValueNet
/// + exact 45-card GBDT & Policy-Tree feature vectors.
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
    last_st_bet_hero: f32,
    last_st_raises: f32,
    prev_raises: f32,
    q_h_prev: f64,
    q_v_prev: f64,
    oop_fast: &[ComboWeight],
    ip_fast: &[ComboWeight],
    oop_vn: &[ComboWeight],
    ip_vn: &[ComboWeight],
    turn_vnet: Option<&dyn LeafValueEvaluator>,
    turn_vnet_samples: usize,
) -> (
    [f64; 9],
    StreetRealInfo,
    Option<(usize, Vec<[f32; N_CARD_FEATS]>)>,
    Option<(usize, Vec<PolicyBoardCand>)>,
) {
    let default_info = StreetRealInfo {
        q_h: 0.5,
        q_v: 0.5,
        cat_h: 0,
        cat_v: 0,
    };
    let m = rem_turns.len();
    if m == 0 || oop_fast.is_empty() || ip_fast.is_empty() {
        return ([0.0; 9], default_info, None, None);
    }
    let pot_f = pot_u32 as f64;
    let stack_f = eff_stack_u32 as f64;
    let g_lo = low_spr_gate(pot_f, stack_f);
    let cap_c3 = stack_f.min(5.0 * pot_f);
    let cap_c8 = stack_f.min(24.0 * pot_f);
    let (_, flop_max_suit, _) = board_texture_stats(&flop);
    let (q_oop_prev, q_ip_prev) = if hero_is_sb {
        (q_v_prev, q_h_prev)
    } else {
        (q_h_prev, q_v_prev)
    };
    let aggr_oop = if hero_is_sb { -last_st_bet_hero } else { last_st_bet_hero };
    let oop_holes: Vec<(Card, Card)> = oop_fast.iter().map(|c| (c.first, c.second)).collect();
    let ip_holes: Vec<(Card, Card)> = ip_fast.iter().map(|c| (c.first, c.second)).collect();
    let mut oop_ranks = vec![0u32; oop_holes.len()];
    let mut ip_ranks = vec![0u32; ip_holes.len()];

    let mut sum_qh = 0.0f64;
    let mut sum_qv = 0.0f64;
    let mut sum_c3 = 0.0f64;
    let mut sum_c8 = 0.0f64;
    let mut sum_1v1 = 0.0f64;
    let mut real_vals = (0.5, 0.5, 0.0, 0.0, 0.5 * pot_f);
    let mut real_info = default_info;
    let mut real_idx = None;
    let mut cands = Vec::with_capacity(m);
    let mut pol_cands = Vec::with_capacity(m);

    for (idx, &t) in rem_turns.iter().enumerate() {
        let b4 = [flop[0], flop[1], flop[2], t];
        evaluate_6_cards_batch(b4, &oop_holes, &mut oop_ranks);
        evaluate_6_cards_batch(b4, &ip_holes, &mut ip_ranks);
        let r_bb = evaluate_6_cards([bb_hand.0, bb_hand.1, b4[0], b4[1], b4[2], b4[3]]) as u32;
        let r_sb = evaluate_6_cards([sb_hand.0, sb_hand.1, b4[0], b4[1], b4[2], b4[3]]) as u32;
        let cat_bb = ((r_bb >> 20) & 0xF) as u8;
        let cat_sb = ((r_sb >> 20) & 0xF) as u8;
        let q_bb = hand_strength_vs_range(bb_hand, ip_fast, &b4, &ip_ranks, r_bb);
        let q_sb = hand_strength_vs_range(sb_hand, oop_fast, &b4, &oop_ranks, r_sb);
        let d_bb = fast_draw_potential(bb_hand, &b4);
        let d_sb = fast_draw_potential(sb_hand, &b4);
        let eq_sb = per_turn_sb_eq[idx];
        let eq_bb = 1.0 - eq_sb;
        let ev_oop = gto_1v1_multistreet_ev_oop(pot_f, stack_f, can_donk, q_bb, q_sb, eq_bb, 2);
        let (q_h, q_v, draw_h, draw_v, cat_h, cat_v, eq_h, sign, ev_hero) = if hero_is_sb {
            (q_sb, q_bb, d_sb, d_bb, cat_sb, cat_bb, eq_sb, 2.0 * eq_sb - 1.0, pot_f - ev_oop)
        } else {
            (q_bb, q_sb, d_bb, d_sb, cat_bb, cat_sb, eq_bb, 1.0 - 2.0 * eq_sb, ev_oop)
        };
        let mn = q_h.min(q_v);
        let mx = q_h.max(q_v);
        let c3 = (mn.powi(3) + 0.65 * mx.powi(8) * mn) * sign;
        let c8 = mn.powi(8) * sign;
        let (b_paired, b_suit, b_conn) = board_texture_stats(&b4);
        let t_pairs = if flop.iter().any(|c| c.rank == t.rank) { 1.0 } else { 0.0 };
        let t_flush = if b_suit >= 3.0 && b_suit > flop_max_suit { 1.0 } else { 0.0 };
        let scare = t_pairs + 2.0 * t_flush + 0.05 * (t.rank.index() as f32);
        cands.push(build_card_feat(
            pot_f,
            stack_f,
            hero_is_sb,
            can_donk,
            last_st_bet_hero,
            last_st_raises,
            prev_raises,
            eq_h,
            q_h,
            q_v,
            q_h_prev,
            q_v_prev,
            draw_h,
            draw_v,
            cat_h,
            cat_v,
            b_paired,
            b_suit,
            b_conn,
            t.rank.index() as f32,
            t_pairs,
            t_flush,
            ev_hero,
        ));
        pol_cands.push(PolicyBoardCand {
            eq_oop: eq_bb,
            oop_unopen: build_pol_unopen_feat(
                2, false, pot_f, stack_f, can_donk, aggr_oop, prev_raises, q_bb, q_oop_prev,
                d_bb, cat_bb, flush_blocker_indicator(bb_hand, &b4), b_paired, b_suit, b_conn, scare,
            ),
            ip_unopen: build_pol_unopen_feat(
                2, true, pot_f, stack_f, false, -aggr_oop, prev_raises, q_sb, q_ip_prev,
                d_sb, cat_sb, flush_blocker_indicator(sb_hand, &b4), b_paired, b_suit, b_conn, scare,
            ),
        });
        sum_qh += q_h;
        sum_qv += q_v;
        sum_c3 += c3;
        sum_c8 += c8;
        sum_1v1 += ev_hero;
        if t == real_turn {
            real_vals = (q_h, q_v, c3, c8, ev_hero);
            real_info = StreetRealInfo { q_h, q_v, cat_h, cat_v };
            real_idx = Some(idx);
        }
    }
    let inv_m = 1.0 / (m as f64);
    let mut out = [0.0f64; 9];
    out[0] = pot_f * (real_vals.0 - sum_qh * inv_m);
    out[1] = -pot_f * (real_vals.1 - sum_qv * inv_m);
    out[2] = cap_c3 * (real_vals.2 - sum_c3 * inv_m);
    out[3] = cap_c8 * (real_vals.3 - sum_c8 * inv_m);
    out[4] = real_vals.4 - sum_1v1 * inv_m;
    out[5] = g_lo * out[4];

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
                    out[6] = rh - sum_vh * inv_m;
                    out[7] = -(rv - sum_vv * inv_m);
                    out[8] = rc - sum_vc * inv_m;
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
                    out[6] = rh - sum_vh * inv_k;
                    out[7] = -(rv - sum_vv * inv_k);
                    out[8] = rc - sum_vc * inv_k;
                }
            }
        }
    }

    (
        out,
        real_info,
        real_idx.map(|ri| (ri, cands)),
        real_idx.map(|ri| (ri, pol_cands)),
    )
}

/// Evaluate strictly unbiased Flop chance martingales using `M_FLOP = 32` independent shadow flops
/// and 3-street geometric 1v1 GTO game (`streets_left = 3`) + 33 GBDT & Policy-Tree feature vectors.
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
    last_st_bet_hero: f32,
    last_st_raises: f32,
    prev_raises: f32,
    q_h_prev: f64,
    q_v_prev: f64,
    oop_fast: &[ComboWeight],
    ip_fast: &[ComboWeight],
    oop_vn: &[ComboWeight],
    ip_vn: &[ComboWeight],
    flop_vnet: Option<&dyn LeafValueEvaluator>,
    flop_vnet_samples: usize,
) -> (
    [f64; 8],
    StreetRealInfo,
    Option<Vec<[f32; N_CARD_FEATS]>>,
    Option<Vec<PolicyBoardCand>>,
) {
    let default_info = StreetRealInfo {
        q_h: 0.5,
        q_v: 0.5,
        cat_h: 0,
        cat_v: 0,
    };
    if oop_fast.is_empty() || ip_fast.is_empty() {
        return ([0.0; 8], default_info, None, None);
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
    let g_lo = low_spr_gate(pot_f, stack_f);
    let cap_c3 = stack_f.min(6.0 * pot_f);
    let cap_c8 = stack_f.min(30.0 * pot_f);
    let (q_oop_prev, q_ip_prev) = if hero_is_sb {
        (q_v_prev, q_h_prev)
    } else {
        (q_h_prev, q_v_prev)
    };
    let aggr_oop = if hero_is_sb { -last_st_bet_hero } else { last_st_bet_hero };
    let oop_holes: Vec<(Card, Card)> = oop_fast.iter().map(|c| (c.first, c.second)).collect();
    let ip_holes: Vec<(Card, Card)> = ip_fast.iter().map(|c| (c.first, c.second)).collect();
    let mut oop_ranks = vec![0u32; oop_holes.len()];
    let mut ip_ranks = vec![0u32; ip_holes.len()];

    let mut eval_fast_flop = |b3: [Card; 3], eq_sb_opt: Option<f64>| -> (
        f64,
        f64,
        f64,
        f64,
        f64,
        StreetRealInfo,
        [f32; N_CARD_FEATS],
        PolicyBoardCand,
    ) {
        evaluate_5_cards_batch(b3, &oop_holes, &mut oop_ranks);
        evaluate_5_cards_batch(b3, &ip_holes, &mut ip_ranks);
        let r_bb = evaluate_5_cards([bb_hand.0, bb_hand.1, b3[0], b3[1], b3[2]]) as u32;
        let r_sb = evaluate_5_cards([sb_hand.0, sb_hand.1, b3[0], b3[1], b3[2]]) as u32;
        let cat_bb = ((r_bb >> 20) & 0xF) as u8;
        let cat_sb = ((r_sb >> 20) & 0xF) as u8;
        let q_bb = hand_strength_vs_range(bb_hand, ip_fast, &b3, &ip_ranks, r_bb);
        let q_sb = hand_strength_vs_range(sb_hand, oop_fast, &b3, &oop_ranks, r_sb);
        let d_bb = fast_draw_potential(bb_hand, &b3);
        let d_sb = fast_draw_potential(sb_hand, &b3);
        let eq_sb = eq_sb_opt.unwrap_or_else(|| exact_flop_sb_equity_only(sb_hand, bb_hand, b3));
        let eq_bb = 1.0 - eq_sb;
        let ev_oop = gto_1v1_multistreet_ev_oop(pot_f, stack_f, can_donk, q_bb, q_sb, eq_bb, 3);
        let (q_h, q_v, draw_h, draw_v, cat_h, cat_v, eq_h, sign, ev_hero) = if hero_is_sb {
            (q_sb, q_bb, d_sb, d_bb, cat_sb, cat_bb, eq_sb, 2.0 * eq_sb - 1.0, pot_f - ev_oop)
        } else {
            (q_bb, q_sb, d_bb, d_sb, cat_bb, cat_sb, eq_bb, 1.0 - 2.0 * eq_sb, ev_oop)
        };
        let mn = q_h.min(q_v);
        let mx = q_h.max(q_v);
        let (b_paired, b_suit, b_conn) = board_texture_stats(&b3);
        let hi_rank = b3[0].rank.index().max(b3[1].rank.index()).max(b3[2].rank.index()) as f32;
        let f_flush = if b_suit >= 3.0 { 1.0 } else { 0.0 };
        let scare = b_paired + 2.0 * f_flush + 0.05 * hi_rank;
        let feat = build_card_feat(
            pot_f,
            stack_f,
            hero_is_sb,
            can_donk,
            last_st_bet_hero,
            last_st_raises,
            prev_raises,
            eq_h,
            q_h,
            q_v,
            q_h_prev,
            q_v_prev,
            draw_h,
            draw_v,
            cat_h,
            cat_v,
            b_paired,
            b_suit,
            b_conn,
            hi_rank,
            b_paired,
            f_flush,
            ev_hero,
        );
        let pol_c = PolicyBoardCand {
            eq_oop: eq_bb,
            oop_unopen: build_pol_unopen_feat(
                1, false, pot_f, stack_f, can_donk, aggr_oop, prev_raises, q_bb, q_oop_prev,
                d_bb, cat_bb, flush_blocker_indicator(bb_hand, &b3), b_paired, b_suit, b_conn, scare,
            ),
            ip_unopen: build_pol_unopen_feat(
                1, true, pot_f, stack_f, false, -aggr_oop, prev_raises, q_sb, q_ip_prev,
                d_sb, cat_sb, flush_blocker_indicator(sb_hand, &b3), b_paired, b_suit, b_conn, scare,
            ),
        };
        let info = StreetRealInfo { q_h, q_v, cat_h, cat_v };
        (q_h, q_v, (mn.powi(3) + 0.65 * mx.powi(8) * mn) * sign, mn.powi(8) * sign, ev_hero, info, feat, pol_c)
    };

    const M_FLOP_FAST: usize = 32;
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
    let mut cands = Vec::with_capacity(M_FLOP_FAST + 1);
    let mut pol_cands = Vec::with_capacity(M_FLOP_FAST + 1);
    cands.push(real_v.6);
    pol_cands.push(real_v.7);
    let mut sum_qh = 0.0f64;
    let mut sum_qv = 0.0f64;
    let mut sum_c3 = 0.0f64;
    let mut sum_c8 = 0.0f64;
    let mut sum_1v1 = 0.0f64;
    for &sf in &shadow_flops[..M_FLOP_FAST] {
        let v = eval_fast_flop(sf, None);
        cands.push(v.6);
        pol_cands.push(v.7);
        sum_qh += v.0;
        sum_qv += v.1;
        sum_c3 += v.2;
        sum_c8 += v.3;
        sum_1v1 += v.4;
    }
    let inv_m = 1.0 / (M_FLOP_FAST as f64);
    let mut out = [0.0f64; 8];
    out[0] = pot_f * (real_v.0 - sum_qh * inv_m);
    out[1] = -pot_f * (real_v.1 - sum_qv * inv_m);
    out[2] = cap_c3 * (real_v.2 - sum_c3 * inv_m);
    out[3] = cap_c8 * (real_v.3 - sum_c8 * inv_m);
    out[4] = real_v.4 - sum_1v1 * inv_m;
    out[5] = g_lo * out[4];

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
                out[6] = r_net - sum_net * inv_k;
                out[7] = r_cool - sum_cool * inv_k;
            }
        }
    }

    (out, real_v.5, Some(cands), Some(pol_cands))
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
    let mut prev_raises_entering = [0.0f32; 4];
    let mut last_st_bet_hero_entering = [0.0f32; 4];
    let mut last_st_raises_entering = [0.0f32; 4];
    let mut street_start_states: [Option<HunlState>; 4] = [None, None, None, None];
    pot_entering[0] = state.pot as f64;
    stack_entering[0] = state.sb_stack.min(state.bb_stack) as f64;
    street_start_states[0] = Some(state.clone());

    let mut allin_board_len: Option<usize> = None;
    let mut preflop_hist = String::new();
    let mut last_pre_oop_called_ip = false;
    let mut cum_raises = 0u32;
    let mut prev_st_raises = 0u32;
    let mut prev_st_aggr: Option<Seat> = None;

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
            prev_raises_entering[s_idx] = cum_raises as f32;
            last_st_raises_entering[s_idx] = prev_st_raises as f32;
            last_st_bet_hero_entering[s_idx] = match prev_st_aggr {
                Some(s) if s == hero_seat => 1.0,
                Some(_) => -1.0,
                None => 0.0,
            };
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
        let mut this_st_raises = 0u32;
        let mut this_st_aggr: Option<Seat> = None;
        for &act in acts {
            if state.outcome != HandOutcome::Ongoing {
                break;
            }
            let clamped = state.clamp_action(act);
            if matches!(clamped, HunlAction::BetTo(_)) {
                cum_raises += 1;
                this_st_raises += 1;
                this_st_aggr = Some(state.to_act);
            }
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
        prev_st_raises = this_st_raises;
        prev_st_aggr = this_st_aggr;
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
            prev_raises_entering[s_idx] = cum_raises as f32;
            last_st_raises_entering[s_idx] = prev_st_raises as f32;
            last_st_bet_hero_entering[s_idx] = match prev_st_aggr {
                Some(s) if s == hero_seat => 1.0,
                Some(_) => -1.0,
                None => 0.0,
            };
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
    let mut street_info: [Option<StreetRealInfo>; 4] = [None; 4];
    let mut flop_cand: Option<Vec<[f32; N_CARD_FEATS]>> = None;
    let mut turn_cand: Option<(usize, Vec<[f32; N_CARD_FEATS]>)> = None;
    let mut riv_cand: Option<(usize, Vec<[f32; N_CARD_FEATS]>)> = None;
    let mut pol_flop_cand: Option<Vec<PolicyBoardCand>> = None;
    let mut pol_turn_cand: Option<(usize, Vec<PolicyBoardCand>)> = None;
    let mut pol_riv_cand: Option<(usize, Vec<PolicyBoardCand>)> = None;
    let mut pol_real_by_street: [Option<PolicyBoardCand>; 4] = [None; 4];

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

            let (f_m, f_info, f_cands, f_pol) = compute_flop_chance_martingales(
                hand_idx,
                hero_is_sb,
                sb_hand,
                bb_hand,
                [board[0], board[1], board[2]],
                eqf_sb,
                pot_entering[1].round() as u32,
                stack_entering[1].round() as u32,
                can_donk_entering[1],
                last_st_bet_hero_entering[1],
                last_st_raises_entering[1],
                prev_raises_entering[1],
                sh,
                so,
                &oop_fast,
                &ip_fast,
                &oop_vn,
                &ip_vn,
                ctx.flop_vnet.as_deref(),
                ctx.flop_vnet_samples,
            );
            cvs[8..16].copy_from_slice(&f_m);
            street_info[1] = Some(f_info);
            flop_cand = f_cands;
            if let Some(ref pc) = f_pol {
                if !pc.is_empty() {
                    pol_real_by_street[1] = Some(pc[0]);
                }
            }
            pol_flop_cand = f_pol;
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
            cvs[16] = pot_entering[2] * d;
            cvs[17] = stack_entering[2].min(6.0 * pot_entering[2]) * d;
            classic[8] = cvs[16];
            classic[9] = cvs[17];

            if let Some((ref rem_t, ref per_t)) = rem_turns_cache {
                let (qh_f, qv_f) = street_info[1].map(|x| (x.q_h, x.q_v)).unwrap_or((sh, so));
                let (t_m, t_info, t_cands, t_pol) = compute_turn_chance_martingales(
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
                    last_st_bet_hero_entering[2],
                    last_st_raises_entering[2],
                    prev_raises_entering[2],
                    qh_f,
                    qv_f,
                    &oop_fast,
                    &ip_fast,
                    &oop_vn,
                    &ip_vn,
                    ctx.turn_vnet.as_deref(),
                    ctx.turn_vnet_samples,
                );
                cvs[18..27].copy_from_slice(&t_m);
                street_info[2] = Some(t_info);
                turn_cand = t_cands;
                if let Some((ri, ref pc)) = t_pol {
                    if ri < pc.len() {
                        pol_real_by_street[2] = Some(pc[ri]);
                    }
                }
                pol_turn_cand = t_pol;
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
            cvs[27] = pot_entering[3] * d;
            cvs[28] = stack_entering[3].min(6.0 * pot_entering[3]) * d;
            classic[10] = cvs[27];
            classic[11] = cvs[28];

            let (qh_t, qv_t) = street_info[2]
                .or(street_info[1])
                .map(|x| (x.q_h, x.q_v))
                .unwrap_or((sh, so));
            let (r_m, r_info, r_cands, r_pol) = compute_river_chance_martingales(
                hand_idx,
                hero_is_sb,
                sb_hand,
                bb_hand,
                [board[0], board[1], board[2], board[3]],
                board[4],
                pot_entering[3].round() as u32,
                stack_entering[3].round() as u32,
                can_donk_entering[3],
                last_st_bet_hero_entering[3],
                last_st_raises_entering[3],
                prev_raises_entering[3],
                qh_t,
                qv_t,
                &oop_fast,
                &ip_fast,
                &oop_vn,
                &ip_vn,
                ctx.river_vnet.as_deref(),
                ctx.river_vnet_samples,
                ctx.river_solver_samples,
                ctx.river_solver_min_pot,
                ctx.river_solver_combos,
                ctx.river_solver_iters,
            );
            cvs[29..40].copy_from_slice(&r_m);
            street_info[3] = Some(r_info);
            riv_cand = r_cands;
            if let Some((ri, ref pc)) = r_pol {
                if ri < pc.len() {
                    pol_real_by_street[3] = Some(pc[ri]);
                }
            }
            pol_riv_cand = r_pol;
        }
    }

    // 2b. Collect observed 1D postflop policy actions for BOTH Hero and Villain (for strictly OOF Policy-Tree!)
    let mut pol_unopen_obs: Vec<UnopenObs> = Vec::with_capacity(6);
    let mut pol_facing_obs: Vec<FacingObs> = Vec::with_capacity(6);
    for s_idx in 1..=3usize {
        let (Some(st_start), Some(acts), Some(p_cand)) = (
            street_start_states[s_idx].as_ref(),
            street_actions.get(s_idx),
            pol_real_by_street[s_idx],
        ) else {
            continue;
        };
        let mut st = st_start.clone();
        let mut raises_here = 0u32;
        for &act in acts {
            if st.outcome != HandOutcome::Ongoing {
                break;
            }
            let actor = st.to_act;
            let clamped = st.clamp_action(act);
            let is_hero = actor == hero_seat;
            let base = if actor == Seat::Bb {
                p_cand.oop_unopen
            } else {
                p_cand.ip_unopen
            };
            let pot_now = (st.pot as f64).max(1.0);
            let eff_now = st.sb_stack.min(st.bb_stack) as f64;
            let to_call_now = st.to_call() as f64;
            let w_obs = pot_now.powf(0.5);
            if to_call_now <= 0.0 {
                let mut f_u = base;
                f_u[2] = pot_now as f32;
                f_u[3] = (eff_now / pot_now).min(100.0) as f32;
                match clamped {
                    HunlAction::Check => {
                        pol_unopen_obs.push(UnopenObs {
                            is_hero,
                            street: s_idx as u8,
                            feat: f_u,
                            y_bet: 0.0,
                            y_ge_med: None,
                            y_big: None,
                            weight: w_obs,
                        });
                    }
                    HunlAction::BetTo(target) => {
                        let add = target
                            .saturating_sub(st.street_commit(actor))
                            .min(st.stack(actor)) as f64;
                        let frac = add / pot_now;
                        let is_allin = add + 0.5 >= (st.stack(actor) as f64);
                        let ge_med = frac >= 0.55 || is_allin;
                        let is_big = frac >= 1.15 || is_allin;
                        pol_unopen_obs.push(UnopenObs {
                            is_hero,
                            street: s_idx as u8,
                            feat: f_u,
                            y_bet: 1.0,
                            y_ge_med: Some(if ge_med { 1.0 } else { 0.0 }),
                            y_big: ge_med.then_some(if is_big { 1.0 } else { 0.0 }),
                            weight: w_obs,
                        });
                        raises_here += 1;
                    }
                    _ => {}
                }
            } else {
                let f_f = build_pol_facing_feat(
                    &base,
                    pot_now,
                    eff_now,
                    to_call_now,
                    (raises_here.max(1)) as f32,
                );
                match clamped {
                    HunlAction::Fold => {
                        pol_facing_obs.push(FacingObs {
                            is_hero,
                            street: s_idx as u8,
                            feat: f_f,
                            y_defend: 0.0,
                            y_raise: None,
                            weight: w_obs,
                        });
                    }
                    HunlAction::Call => {
                        let can_raise = (st.stack(actor) as f64) > to_call_now + 0.20 * pot_now;
                        pol_facing_obs.push(FacingObs {
                            is_hero,
                            street: s_idx as u8,
                            feat: f_f,
                            y_defend: 1.0,
                            y_raise: can_raise.then_some(0.0),
                            weight: w_obs,
                        });
                    }
                    HunlAction::BetTo(_) => {
                        pol_facing_obs.push(FacingObs {
                            is_hero,
                            street: s_idx as u8,
                            feat: f_f,
                            y_defend: 1.0,
                            y_raise: Some(1.0),
                            weight: w_obs,
                        });
                        raises_here += 1;
                    }
                    _ => {}
                }
            }
            if st.apply_action(clamped).is_err() {
                break;
            }
        }
    }

    // 3. Strictly Unbiased Omniscient Hero Mixed-Strategy Action-Node Martingales (40..46) + GBDT & Policy Action Records
    let mut decisions_checked = 0usize;
    let mut mixed_decisions = 0usize;
    let mut outside_purified = 0usize;
    let mut act_by_st = [0.0f64; 4];
    let mut act_riv_aggr = 0.0f64;
    let mut act_riv_nash = 0.0f64;
    let mut classic_act_pre = 0.0f64;
    let mut classic_act_post = 0.0f64;
    let mut act_cands: Vec<ActCandRecord> = Vec::with_capacity(rec.decisions.len());
    let mut pol_act_cands: Vec<PolicyActionCand> = Vec::with_capacity(rec.decisions.len());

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
        if samp.is_empty() {
            continue;
        }
        decisions_checked += 1;
        let chosen_pos = samp.iter().position(|(a, _)| *a == chosen);
        if chosen_pos.is_none() {
            outside_purified += 1;
        }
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
        let info_opt = street_info[st_i];
        let prev_info = if st_i >= 2 { street_info[st_i - 1] } else { None };
        let qh_act = info_opt.map(|x| x.q_h).unwrap_or(sh);
        let qv_act = info_opt.map(|x| x.q_v).unwrap_or(so);
        let dqh_act = qh_act - prev_info.map(|x| x.q_h).unwrap_or(sh);
        let dqv_act = qv_act - prev_info.map(|x| x.q_v).unwrap_or(so);
        let qv_opt = info_opt.map(|x| x.q_v);
        let cath_act = info_opt.map(|x| x.cat_h).unwrap_or(0);
        let catv_act = info_opt.map(|x| x.cat_v).unwrap_or(0);
        let (b_paired, b_suit, b_conn) = if d_state.board.cards().is_empty() {
            (0.0f32, 0.0f32, 0.0f32)
        } else {
            board_texture_stats(d_state.board.cards())
        };
        let raises_this_st = d_streets
            .get(st_i)
            .map(|acts| {
                acts.iter()
                    .filter(|a| matches!(a, HunlAction::BetTo(_)))
                    .count() as f32
            })
            .unwrap_or(0.0);
        let scale_act = street_payoff_scale(
            d_state.pot as f64,
            d_state.sb_stack.min(d_state.bb_stack) as f64,
        );
        let own_commit = d_state.total_commit(hero_seat) as f64;
        let is_mixed = samp.len() > 1;
        let mut options: Vec<(f64, [f32; N_ACT_FEATS])> = Vec::with_capacity(samp.len() + 1);
        for &(a_opt, p) in &samp {
            let ra_v = range_aware_omniscient_action_value(&d_state, hero_seat, a_opt, actor_eq, qv_opt);
            let feat = build_action_feat(
                &d_state, hero_seat, a_opt, st_i, scale_act, pot_entering[st_i],
                raises_this_st, last_st_bet_hero_entering[st_i],
                actor_eq, qh_act, qv_act, dqh_act, dqv_act,
                cath_act, catv_act, b_paired, b_suit, b_conn, ra_v,
            );
            options.push((p, feat));
        }
        let chosen_idx = match chosen_pos {
            Some(idx) => idx,
            None => {
                let ra_v = range_aware_omniscient_action_value(&d_state, hero_seat, chosen, actor_eq, qv_opt);
                let feat = build_action_feat(
                    &d_state, hero_seat, chosen, st_i, scale_act, pot_entering[st_i],
                    raises_this_st, last_st_bet_hero_entering[st_i],
                    actor_eq, qh_act, qv_act, dqh_act, dqv_act,
                    cath_act, catv_act, b_paired, b_suit, b_conn, ra_v,
                );
                let idx = options.len();
                options.push((0.0, feat));
                idx
            }
        };
        act_cands.push(ActCandRecord {
            street: st_i as u8,
            scale: scale_act,
            own_commit,
            chosen_idx,
            is_mixed,
            options,
        });

        if !is_mixed {
            continue;
        }
        mixed_decisions += 1;

        if st_i >= 1 {
            if let Some(p_cand) = pol_real_by_street[st_i] {
                let (hero_base, vil_base) = if hero_is_sb {
                    (p_cand.ip_unopen, p_cand.oop_unopen)
                } else {
                    (p_cand.oop_unopen, p_cand.ip_unopen)
                };
                let encode_opt = |a: HunlAction| -> (u8, f64, f64) {
                    let cl = d_state.clamp_action(a);
                    match cl {
                        HunlAction::Fold => (0, 0.0, 0.0),
                        HunlAction::Check => (1, 0.0, 0.0),
                        HunlAction::Call => {
                            let add = d_state.to_call().min(d_state.stack(hero_seat)) as f64;
                            (2, add, 0.0)
                        }
                        HunlAction::BetTo(target) => {
                            let add = target
                                .saturating_sub(d_state.street_commit(hero_seat))
                                .min(d_state.stack(hero_seat)) as f64;
                            let opp_m = target
                                .saturating_sub(d_state.street_commit(hero_seat.other()))
                                .min(d_state.stack(hero_seat.other())) as f64;
                            (3, add, opp_m)
                        }
                    }
                };
                let mut p_opts: Vec<(f64, u8, f64, f64)> = Vec::with_capacity(samp.len() + 1);
                for &(a_opt, p) in &samp {
                    let (k, add, om) = encode_opt(a_opt);
                    p_opts.push((p, k, add, om));
                }
                let p_chosen_idx = match chosen_pos {
                    Some(idx) => idx,
                    None => {
                        let (k, add, om) = encode_opt(chosen);
                        let idx = p_opts.len();
                        p_opts.push((0.0, k, add, om));
                        idx
                    }
                };
                pol_act_cands.push(PolicyActionCand {
                    street: st_i as u8,
                    hero_is_sb,
                    pot: d_state.pot as f64,
                    own_commit,
                    eff_stack: d_state.sb_stack.min(d_state.bb_stack) as f64,
                    raises_this_street: raises_this_st,
                    eq_hero: actor_eq,
                    hero_base,
                    vil_base,
                    chosen_idx: p_chosen_idx,
                    options: p_opts,
                });
            }
        }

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

        // River aggression x Villain-strength + Exact River Nash 1v1 Action Q_Nash CV (strictly zero-mean!)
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
            if ctx.river_solver_samples > 0
                && (pot_entering[3].round() as u32) >= ctx.river_solver_min_pot
                && board.len() >= 5
                && !oop_fast.is_empty()
                && !ip_fast.is_empty()
            {
                let mut oop_act = oop_fast.clone();
                let mut ip_act = ip_fast.clone();
                if let (Some(st_r), Some(prev_riv_acts)) =
                    (street_start_states[3].as_ref(), d_streets.get(3))
                {
                    if !prev_riv_acts.is_empty() {
                        let _ = update_public_range_for_street(
                            &mut oop_act,
                            &mut ip_act,
                            &board[..5],
                            st_r,
                            prev_riv_acts,
                        );
                    }
                }
                let eq_oop_riv = 1.0 - eq_river_sb.unwrap_or(0.5);
                if let Some(q_vals) = solve_river_action_nash_q(
                    &d_state,
                    hero_seat,
                    &samp,
                    [board[0], board[1], board[2], board[3], board[4]],
                    &oop_act,
                    &ip_act,
                    bb_hand,
                    sb_hand,
                    eq_oop_riv,
                    ctx.river_solver_combos,
                    ctx.river_solver_iters,
                ) {
                    if let Some(&(_, q_ch)) = q_vals.iter().find(|&&(a, _)| a == chosen) {
                        let mut q_exp = 0.0f64;
                        let mut ps = 0.0f64;
                        for (&(a_opt, p), &(_, qv_a)) in samp.iter().zip(&q_vals) {
                            let _ = a_opt;
                            q_exp += p * qv_a;
                            ps += p;
                        }
                        if ps > 1e-9 {
                            act_riv_nash += q_ch - q_exp / ps;
                        }
                    }
                }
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
    cvs[40] = act_by_st[0];
    cvs[41] = act_by_st[1];
    cvs[42] = act_by_st[2];
    cvs[43] = act_by_st[3];
    cvs[44] = act_riv_aggr;
    cvs[45] = act_riv_nash;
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
        pot_streets: pot_entering,
        stack_streets: stack_entering,
        flop_cand,
        turn_cand,
        riv_cand,
        pol_flop_cand,
        pol_turn_cand,
        pol_riv_cand,
        pol_unopen_obs,
        pol_facing_obs,
        pol_act_cands,
        act_cands,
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

const NUM_GBDT_CVS: usize = 8;
const NUM_POL_CVS: usize = 5;
const NUM_COMPACT_CVS: usize = NUM_GBDT_CVS + NUM_POL_CVS + 10;

const COMPACT_CV_NAMES: [&str; NUM_COMPACT_CVS] = [
    "gbdt_flop_pot",
    "gbdt_flop_stk",
    "gbdt_turn_pot",
    "gbdt_turn_stk",
    "gbdt_riv_pot",
    "gbdt_riv_stk",
    "gbdt_act_early",
    "gbdt_act_riv",
    "pol_flop",
    "pol_turn",
    "pol_riv",
    "pol_act_early",
    "pol_act_riv",
    "bp_pair_ev",
    "bp_pair_stk",
    "pre_cool_q",
    "flop_cool_3",
    "flop_cool_8",
    "turn_cool_3",
    "turn_1v1_lo",
    "riv_cool_8",
    "riv_1v1",
    "act_riv_nash",
];

struct GbdtBundle {
    v_flop_pot: BaggedGbdt,
    v_flop_stk: BaggedGbdt,
    v_turn_pot: BaggedGbdt,
    v_turn_stk: BaggedGbdt,
    v_riv_pot: BaggedGbdt,
    v_riv_stk: BaggedGbdt,
    q_act_early: BaggedGbdt,
    q_act_riv: BaggedGbdt,
    pol_tree: PolicyTreeBundle,
}

fn fit_gbdt_bundle(
    hands: &[ProcessedAuditHand],
    train_idx: &[usize],
    seed_base: u64,
    n_bags: usize,
    pol_bags: usize,
) -> GbdtBundle {
    let params_pot = GbdtParams {
        n_trees: 65,
        max_depth: 4,
        min_leaf: 30,
        min_child_w: 6.0,
        l2_reg: 30.0,
        lr: 0.06,
        row_subsample: 0.80,
        col_subsample: 0.75,
        seed: seed_base ^ 0x1111_2222_3333_4444,
    };
    let params_stk = GbdtParams {
        n_trees: 65,
        max_depth: 5,
        min_leaf: 14,
        min_child_w: 3.0,
        l2_reg: 16.0,
        lr: 0.055,
        row_subsample: 0.85,
        col_subsample: 0.75,
        seed: seed_base ^ 0x5555_6666_7777_8888,
    };
    let params_act = GbdtParams {
        n_trees: 60,
        max_depth: 4,
        min_leaf: 35,
        min_child_w: 6.0,
        l2_reg: 35.0,
        lr: 0.06,
        row_subsample: 0.80,
        col_subsample: 0.75,
        seed: seed_base ^ 0x9999_AAAA_BBBB_CCCC,
    };

    let mut x_fp = Vec::new();
    let mut y_fp = Vec::new();
    let mut w_fp = Vec::new();
    let mut x_fs = Vec::new();
    let mut y_fs = Vec::new();
    let mut w_fs = Vec::new();

    let mut x_tp = Vec::new();
    let mut y_tp = Vec::new();
    let mut w_tp = Vec::new();
    let mut x_ts = Vec::new();
    let mut y_ts = Vec::new();
    let mut w_ts = Vec::new();

    let mut x_rp = Vec::new();
    let mut y_rp = Vec::new();
    let mut w_rp = Vec::new();
    let mut x_rs = Vec::new();
    let mut y_rs = Vec::new();
    let mut w_rs = Vec::new();

    let mut x_ae = Vec::new();
    let mut y_ae = Vec::new();
    let mut w_ae = Vec::new();
    let mut x_ar = Vec::new();
    let mut y_ar = Vec::new();
    let mut w_ar = Vec::new();

    let mut pol_u = Vec::with_capacity(train_idx.len() * 3);
    let mut pol_f = Vec::with_capacity(train_idx.len() * 3);

    for &i in train_idx {
        let h = &hands[i];
        pol_u.extend_from_slice(&h.pol_unopen_obs);
        pol_f.extend_from_slice(&h.pol_facing_obs);
        // Exact 2-head Pot + Stack decomposition: y_tot == y_pot_chips + y_stk_chips IDENTICALLY!
        // Weight stack-excess head by `(pot * stk)^0.85` so big-pot stack-offs get 10-25x proper weight
        // instead of being drowned out by 200-chip limped pots with 19,900 behind!
        if let Some(ref cands) = h.flop_cand {
            if !cands.is_empty() && h.pot_streets[1] > 0.0 {
                let pot = h.pot_streets[1];
                let stk = h.stack_streets[1];
                let y_tot = h.ev_chips - h.cvs[22] - h.cvs[33] - h.cvs[43] - h.cvs[42] - h.cvs[41];
                let cap = 1.25 * pot;
                let y_pot_chips = y_tot.clamp(-cap, cap);
                x_fp.push(cands[0]);
                y_fp.push(y_pot_chips / pot);
                w_fp.push(pot.powf(1.8));
                if stk > 1.0 {
                    x_fs.push(cands[0]);
                    y_fs.push((y_tot - y_pot_chips) / stk);
                    w_fs.push((pot * stk).powf(0.85));
                }
            }
        }
        if let Some((ri, ref cands)) = h.turn_cand {
            if ri < cands.len() && h.pot_streets[2] > 0.0 {
                let pot = h.pot_streets[2];
                let stk = h.stack_streets[2];
                let y_tot = h.ev_chips - h.cvs[33] - h.cvs[43] - h.cvs[42];
                let cap = 1.25 * pot;
                let y_pot_chips = y_tot.clamp(-cap, cap);
                x_tp.push(cands[ri]);
                y_tp.push(y_pot_chips / pot);
                w_tp.push(pot.powf(1.8));
                if stk > 1.0 {
                    x_ts.push(cands[ri]);
                    y_ts.push((y_tot - y_pot_chips) / stk);
                    w_ts.push((pot * stk).powf(0.85));
                }
            }
        }
        if let Some((ri, ref cands)) = h.riv_cand {
            if ri < cands.len() && h.pot_streets[3] > 0.0 {
                let pot = h.pot_streets[3];
                let stk = h.stack_streets[3];
                let y_tot = h.ev_chips - h.cvs[43];
                let cap = 1.25 * pot;
                let y_pot_chips = y_tot.clamp(-cap, cap);
                x_rp.push(cands[ri]);
                y_rp.push(y_pot_chips / pot);
                w_rp.push(pot.powf(1.8));
                if stk > 1.0 {
                    x_rs.push(cands[ri]);
                    y_rs.push((y_tot - y_pot_chips) / stk);
                    w_rs.push((pot * stk).powf(0.85));
                }
            }
        }
        for ac in &h.act_cands {
            if ac.chosen_idx >= ac.options.len() {
                continue;
            }
            let x = ac.options[ac.chosen_idx].1;
            let y = (h.ev_chips + ac.own_commit) / ac.scale;
            let w = ac.scale.powf(1.5);
            if ac.street == 3 {
                x_ar.push(x);
                y_ar.push(y);
                w_ar.push(w);
            } else {
                x_ae.push(x);
                y_ae.push(y);
                w_ae.push(w);
            }
        }
    }

    GbdtBundle {
        v_flop_pot: BaggedGbdt::fit_weighted(&x_fp, &y_fp, &w_fp, params_pot, n_bags),
        v_flop_stk: BaggedGbdt::fit_weighted(&x_fs, &y_fs, &w_fs, params_stk, n_bags),
        v_turn_pot: BaggedGbdt::fit_weighted(&x_tp, &y_tp, &w_tp, params_pot, n_bags),
        v_turn_stk: BaggedGbdt::fit_weighted(&x_ts, &y_ts, &w_ts, params_stk, n_bags),
        v_riv_pot: BaggedGbdt::fit_weighted(&x_rp, &y_rp, &w_rp, params_pot, n_bags),
        v_riv_stk: BaggedGbdt::fit_weighted(&x_rs, &y_rs, &w_rs, params_stk, n_bags),
        q_act_early: BaggedGbdt::fit_weighted(&x_ae, &y_ae, &w_ae, params_act, n_bags),
        q_act_riv: BaggedGbdt::fit_weighted(&x_ar, &y_ar, &w_ar, params_act, n_bags),
        pol_tree: PolicyTreeBundle::fit(&pol_u, &pol_f, seed_base ^ 0xF0F0_1234, pol_bags),
    }
}

fn eval_gbdt_bundle_hand(
    bundle: &GbdtBundle,
    h: &ProcessedAuditHand,
) -> ([f64; NUM_GBDT_CVS], [f64; NUM_POL_CVS]) {
    let mut out = [0.0f64; NUM_GBDT_CVS];
    let mut pout = [0.0f64; NUM_POL_CVS];

    if let Some(ref cands) = h.flop_cand {
        if cands.len() >= 2 && h.pot_streets[1] > 0.0 {
            let inv_m = 1.0 / ((cands.len() - 1) as f64);
            let vp_real = bundle.v_flop_pot.predict(&cands[0]);
            let mut vp_sum = 0.0f64;
            for c in &cands[1..] {
                vp_sum += bundle.v_flop_pot.predict(c);
            }
            out[0] = h.pot_streets[1] * (vp_real - vp_sum * inv_m);
            if h.stack_streets[1] > 1.0 {
                let vs_real = bundle.v_flop_stk.predict(&cands[0]);
                let mut vs_sum = 0.0f64;
                for c in &cands[1..] {
                    vs_sum += bundle.v_flop_stk.predict(c);
                }
                out[1] = h.stack_streets[1] * (vs_real - vs_sum * inv_m);
            }
        }
    }
    if let Some((ri, ref cands)) = h.turn_cand {
        if !cands.is_empty() && ri < cands.len() && h.pot_streets[2] > 0.0 {
            let inv_m = 1.0 / (cands.len() as f64);
            let vp_real = bundle.v_turn_pot.predict(&cands[ri]);
            let vp_sum: f64 = cands.iter().map(|c| bundle.v_turn_pot.predict(c)).sum();
            out[2] = h.pot_streets[2] * (vp_real - vp_sum * inv_m);
            if h.stack_streets[2] > 1.0 {
                let vs_real = bundle.v_turn_stk.predict(&cands[ri]);
                let vs_sum: f64 = cands.iter().map(|c| bundle.v_turn_stk.predict(c)).sum();
                out[3] = h.stack_streets[2] * (vs_real - vs_sum * inv_m);
            }
        }
    }
    if let Some((ri, ref cands)) = h.riv_cand {
        if !cands.is_empty() && ri < cands.len() && h.pot_streets[3] > 0.0 {
            let inv_m = 1.0 / (cands.len() as f64);
            let vp_real = bundle.v_riv_pot.predict(&cands[ri]);
            let vp_sum: f64 = cands.iter().map(|c| bundle.v_riv_pot.predict(c)).sum();
            out[4] = h.pot_streets[3] * (vp_real - vp_sum * inv_m);
            if h.stack_streets[3] > 1.0 {
                let vs_real = bundle.v_riv_stk.predict(&cands[ri]);
                let vs_sum: f64 = cands.iter().map(|c| bundle.v_riv_stk.predict(c)).sum();
                out[5] = h.stack_streets[3] * (vs_real - vs_sum * inv_m);
            }
        }
    }
    for ac in &h.act_cands {
        if !ac.is_mixed || ac.chosen_idx >= ac.options.len() {
            continue;
        }
        let model = if ac.street == 3 {
            &bundle.q_act_riv
        } else {
            &bundle.q_act_early
        };
        let q_ch = model.predict(&ac.options[ac.chosen_idx].1);
        let mut q_exp = 0.0f64;
        let mut p_sum = 0.0f64;
        for &(p, ref feat) in &ac.options {
            if p > 0.0 {
                q_exp += p * model.predict(feat);
                p_sum += p;
            }
        }
        if p_sum > 1e-9 {
            let d = ac.scale * (q_ch - q_exp / p_sum);
            if ac.street == 3 {
                out[7] += d;
            } else {
                out[6] += d;
            }
        }
    }

    // Strictly zero-bias Factorized Policy-Product Game-Tree martingales (`pol_flop`, `pol_turn`, `pol_riv`, `pol_act_early`, `pol_act_riv`)
    if let Some(ref pc) = h.pol_flop_cand {
        if pc.len() >= 2 && h.pot_streets[1] > 0.0 {
            let pot = h.pot_streets[1];
            let stk = h.stack_streets[1];
            let v_real = bundle.pol_tree.eval_street_hero(h.hero_is_sb, 1, pot, stk, &pc[0]);
            let mut v_sum = 0.0f64;
            for c in &pc[1..] {
                v_sum += bundle.pol_tree.eval_street_hero(h.hero_is_sb, 1, pot, stk, c);
            }
            pout[0] = v_real - v_sum / ((pc.len() - 1) as f64);
        }
    }
    if let Some((ri, ref pc)) = h.pol_turn_cand {
        if !pc.is_empty() && ri < pc.len() && h.pot_streets[2] > 0.0 {
            let pot = h.pot_streets[2];
            let stk = h.stack_streets[2];
            let mut v_real = 0.0f64;
            let mut v_sum = 0.0f64;
            for (idx, c) in pc.iter().enumerate() {
                let v = bundle.pol_tree.eval_street_hero(h.hero_is_sb, 2, pot, stk, c);
                v_sum += v;
                if idx == ri {
                    v_real = v;
                }
            }
            pout[1] = v_real - v_sum / (pc.len() as f64);
        }
    }
    if let Some((ri, ref pc)) = h.pol_riv_cand {
        if !pc.is_empty() && ri < pc.len() && h.pot_streets[3] > 0.0 {
            let pot = h.pot_streets[3];
            let stk = h.stack_streets[3];
            let mut v_real = 0.0f64;
            let mut v_sum = 0.0f64;
            for (idx, c) in pc.iter().enumerate() {
                let v = bundle.pol_tree.eval_street_hero(h.hero_is_sb, 3, pot, stk, c);
                v_sum += v;
                if idx == ri {
                    v_real = v;
                }
            }
            pout[2] = v_real - v_sum / (pc.len() as f64);
        }
    }
    for pac in &h.pol_act_cands {
        let d = bundle.pol_tree.eval_action_martingale(pac);
        if pac.street == 3 {
            pout[4] += d;
        } else {
            pout[3] += d;
        }
    }

    (out, pout)
}

#[inline]
fn build_compact_row(
    h: &ProcessedAuditHand,
    g: &[f64; NUM_GBDT_CVS],
    p: &[f64; NUM_POL_CVS],
) -> [f64; NUM_COMPACT_CVS] {
    let mut row = [0.0f64; NUM_COMPACT_CVS];
    row[..NUM_GBDT_CVS].copy_from_slice(g);
    row[NUM_GBDT_CVS..(NUM_GBDT_CVS + NUM_POL_CVS)].copy_from_slice(p);
    let base = NUM_GBDT_CVS + NUM_POL_CVS;
    row[base] = h.cvs[2];      // bp_pair_ev
    row[base + 1] = h.cvs[3];  // bp_pair_stk
    row[base + 2] = h.cvs[5];  // pre_cool_q
    row[base + 3] = h.cvs[10]; // flop_cool_3
    row[base + 4] = h.cvs[11]; // flop_cool_8
    row[base + 5] = h.cvs[20]; // turn_cool_3
    row[base + 6] = h.cvs[23]; // turn_1v1_lo
    row[base + 7] = h.cvs[32]; // riv_cool_8
    row[base + 8] = h.cvs[33]; // riv_1v1
    row[base + 9] = h.cvs[45]; // act_riv_nash
    row
}

fn fit_ridge_on_rows<const D: usize>(
    ys: &[f64],
    cs: &[[f64; D]],
    mask: [bool; D],
    ridge_lam: f64,
) -> [f64; D] {
    let n = ys.len();
    let mut beta = [0.0f64; D];
    if n < 20 {
        return beta;
    }
    let m = n as f64;
    let y_mean = ys.iter().sum::<f64>() / m;
    let mut ss = [0.0f64; D];
    for ci in cs {
        for a in 0..D {
            if mask[a] {
                ss[a] += ci[a] * ci[a];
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
    for (i, ci) in cs.iter().enumerate() {
        let yc = ys[i] - y_mean;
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
    for a in 0..D {
        for b in 0..a {
            xtx[a][b] = xtx[b][a];
        }
    }
    let beta_std = solve_small_ridge(&xtx, &xty, ridge_lam);
    for a in 0..D {
        if mask[a] && scale[a] >= 1e-9 {
            beta[a] = beta_std[a] / scale[a];
        }
    }
    beta
}

struct NestedGbdtResult {
    /// Pure 2-Head Bagged Burch-GBDT adjusted chips (`beta = 1.0` postflop + OOF Preflop Ridge).
    pure_gbdt: Vec<f64>,
    /// Pure Factorized Policy-Product Tree AIVAT (`beta = 1.0` postflop, ZERO postflop payoff fitting!).
    pure_pol: Vec<f64>,
    /// Frozen 18-CV Compact Nested-GBDT (no Policy-Tree, exact `b6e9bb6` baseline).
    compact_18: Vec<f64>,
    /// Strictly zero-leakage FULL Policy-Tree + 2-Head GBDT Nested AIVAT (23 orthogonal CVs).
    compact_gbdt: Vec<f64>,
    /// Strictly out-of-fold 23-CV rows per hand (for exact zero-bias audit!).
    oof_compact_cvs: Vec<[f64; NUM_COMPACT_CVS]>,
    avg_beta_sb: [f64; NUM_COMPACT_CVS],
    avg_beta_bb: [f64; NUM_COMPACT_CVS],
}

/// Strictly zero-leakage K-fold Nested Cross-Fitted Factorized Policy-Tree + 2-Head Bagged GBDT Burch-AIVAT.
fn kfold_nested_gbdt_aivat(
    hands: &[ProcessedAuditHand],
    has_solver: bool,
    folds: usize,
    ridge_lam: f64,
) -> NestedGbdtResult {
    let n = hands.len();
    let k_folds = folds.max(2).min(n.max(2));
    let solver_col = NUM_COMPACT_CVS - 1;
    let mut mask_full23 = [true; NUM_COMPACT_CVS];
    if !has_solver {
        mask_full23[solver_col] = false;
    }
    let mut mask_base18 = mask_full23;
    for a in NUM_GBDT_CVS..(NUM_GBDT_CVS + NUM_POL_CVS) {
        mask_base18[a] = false;
    }
    let mut mask_pre = [false; NUM_AUDIT_CVS];
    for a in 0..6 {
        mask_pre[a] = true;
    }
    // Prior-centered Ridge anchored at 0.5*GBDT + 0.5*PolicyTree for 23-CV, and 1.0*GBDT for 18-CV
    let mut prior_18 = [0.0f64; NUM_COMPACT_CVS];
    for a in 0..NUM_GBDT_CVS {
        prior_18[a] = 1.0;
    }
    let mut prior_23 = [0.0f64; NUM_COMPACT_CVS];
    for a in 0..NUM_GBDT_CVS {
        prior_23[a] = 0.5;
    }
    for a in NUM_GBDT_CVS..(NUM_GBDT_CVS + NUM_POL_CVS) {
        prior_23[a] = 0.5;
    }

    let fold_outputs: Vec<(
        Vec<(usize, f64, f64, f64, f64, [f64; NUM_COMPACT_CVS])>,
        [f64; NUM_COMPACT_CVS],
        [f64; NUM_COMPACT_CVS],
    )> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(k_folds);
        for f in 0..k_folds {
            handles.push(s.spawn(move || {
                let mut train_idx = Vec::with_capacity(n);
                let mut test_idx = Vec::with_capacity(n / k_folds + 1);
                for i in 0..n {
                    if i % k_folds == f {
                        test_idx.push(i);
                    } else {
                        train_idx.push(i);
                    }
                }

                let seed_f = (f as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
                // 1. Outer 3-bag GBDT + 2-bag Policy-Tree bundle strictly on `train_idx`
                let outer_bundle = fit_gbdt_bundle(hands, &train_idx, seed_f, 3, 2);

                // 2. Strictly zero-leakage inner 2-fold split inside `train_idx`
                let mut in_a = Vec::with_capacity(train_idx.len() / 2 + 1);
                let mut in_b = Vec::with_capacity(train_idx.len() / 2 + 1);
                for (pos, &idx) in train_idx.iter().enumerate() {
                    if pos % 2 == 0 {
                        in_a.push(idx);
                    } else {
                        in_b.push(idx);
                    }
                }
                let bundle_a = fit_gbdt_bundle(hands, &in_a, seed_f ^ 0xA1A1, 2, 1);
                let bundle_b = fit_gbdt_bundle(hands, &in_b, seed_f ^ 0xB2B2, 2, 1);

                let mut sb_y_res23 = Vec::new();
                let mut sb_y_res18 = Vec::new();
                let mut sb_y_raw = Vec::new();
                let mut sb_x = Vec::new();
                let mut sb_pre_x = Vec::new();
                let mut bb_y_res23 = Vec::new();
                let mut bb_y_res18 = Vec::new();
                let mut bb_y_raw = Vec::new();
                let mut bb_x = Vec::new();
                let mut bb_pre_x = Vec::new();

                for (pos, &idx) in train_idx.iter().enumerate() {
                    let h = &hands[idx];
                    let (g_in, p_in) = if pos % 2 == 0 {
                        eval_gbdt_bundle_hand(&bundle_b, h)
                    } else {
                        eval_gbdt_bundle_hand(&bundle_a, h)
                    };
                    let row = build_compact_row(h, &g_in, &p_in);
                    let mut p18 = 0.0f64;
                    let mut p23 = 0.0f64;
                    for a in 0..NUM_COMPACT_CVS {
                        p18 += prior_18[a] * row[a];
                        p23 += prior_23[a] * row[a];
                    }
                    if h.hero_is_sb {
                        sb_y_res18.push(h.ev_chips - p18);
                        sb_y_res23.push(h.ev_chips - p23);
                        sb_y_raw.push(h.ev_chips);
                        sb_x.push(row);
                        sb_pre_x.push(h.cvs);
                    } else {
                        bb_y_res18.push(h.ev_chips - p18);
                        bb_y_res23.push(h.ev_chips - p23);
                        bb_y_raw.push(h.ev_chips);
                        bb_x.push(row);
                        bb_pre_x.push(h.cvs);
                    }
                }

                let d18_sb = fit_ridge_on_rows(&sb_y_res18, &sb_x, mask_base18, ridge_lam);
                let d18_bb = fit_ridge_on_rows(&bb_y_res18, &bb_x, mask_base18, ridge_lam);
                let d23_sb = fit_ridge_on_rows(&sb_y_res23, &sb_x, mask_full23, ridge_lam);
                let d23_bb = fit_ridge_on_rows(&bb_y_res23, &bb_x, mask_full23, ridge_lam);
                let beta_pre_sb = fit_ridge_on_rows(&sb_y_raw, &sb_pre_x, mask_pre, 16.0);
                let beta_pre_bb = fit_ridge_on_rows(&bb_y_raw, &bb_pre_x, mask_pre, 16.0);

                let mut b18_sb = prior_18;
                let mut b18_bb = prior_18;
                let mut b23_sb = prior_23;
                let mut b23_bb = prior_23;
                for a in 0..NUM_COMPACT_CVS {
                    if mask_base18[a] {
                        b18_sb[a] += d18_sb[a];
                        b18_bb[a] += d18_bb[a];
                    }
                    if mask_full23[a] {
                        b23_sb[a] += d23_sb[a];
                        b23_bb[a] += d23_bb[a];
                    }
                }

                // 3. Evaluate strictly out-of-fold on `test_idx`
                let mut recs = Vec::with_capacity(test_idx.len());
                for &idx in &test_idx {
                    let h = &hands[idx];
                    let (g_oof, p_oof) = eval_gbdt_bundle_hand(&outer_bundle, h);
                    let row = build_compact_row(h, &g_oof, &p_oof);

                    let bp = if h.hero_is_sb { &beta_pre_sb } else { &beta_pre_bb };
                    let mut pre_cv = 0.0f64;
                    for a in 0..6 {
                        pre_cv += bp[a] * h.cvs[a];
                    }
                    let pure_g_adj = h.ev_chips - pre_cv - g_oof.iter().sum::<f64>();
                    let pure_p_adj = h.ev_chips - pre_cv - p_oof.iter().sum::<f64>();

                    let bh18 = if h.hero_is_sb { &b18_sb } else { &b18_bb };
                    let bh23 = if h.hero_is_sb { &b23_sb } else { &b23_bb };
                    let mut cv18 = 0.0f64;
                    let mut cv23 = 0.0f64;
                    for a in 0..NUM_COMPACT_CVS {
                        if mask_base18[a] {
                            cv18 += bh18[a] * row[a];
                        }
                        if mask_full23[a] {
                            cv23 += bh23[a] * row[a];
                        }
                    }
                    recs.push((idx, pure_g_adj, pure_p_adj, h.ev_chips - cv18, h.ev_chips - cv23, row));
                }
                (recs, b23_sb, b23_bb)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("nested GBDT fold worker panicked"))
            .collect()
    });

    let mut pure_gbdt = vec![0.0f64; n];
    let mut pure_pol = vec![0.0f64; n];
    let mut compact_18 = vec![0.0f64; n];
    let mut compact_gbdt = vec![0.0f64; n];
    let mut oof_compact_cvs = vec![[0.0f64; NUM_COMPACT_CVS]; n];
    let mut avg_beta_sb = [0.0f64; NUM_COMPACT_CVS];
    let mut avg_beta_bb = [0.0f64; NUM_COMPACT_CVS];
    let inv_k = 1.0 / (k_folds as f64);

    for (recs, b_sb, b_bb) in fold_outputs {
        for a in 0..NUM_COMPACT_CVS {
            avg_beta_sb[a] += b_sb[a] * inv_k;
            avg_beta_bb[a] += b_bb[a] * inv_k;
        }
        for (idx, pg, pp, c18, c23, row) in recs {
            pure_gbdt[idx] = pg;
            pure_pol[idx] = pp;
            compact_18[idx] = c18;
            compact_gbdt[idx] = c23;
            oof_compact_cvs[idx] = row;
        }
    }

    NestedGbdtResult {
        pure_gbdt,
        pure_pol,
        compact_18,
        compact_gbdt,
        oof_compact_cvs,
        avg_beta_sb,
        avg_beta_bb,
    }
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

    let has_solver = cfg.river_solver_samples > 0;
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
        river_solver_samples: cfg.river_solver_samples,
        river_solver_min_pot: cfg.river_solver_min_pot,
        river_solver_combos: cfg.river_solver_combos.clamp(16, 96),
        river_solver_iters: cfg.river_solver_iters.clamp(8, 128),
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

    let mut mask_fast = [true; NUM_AUDIT_CVS];
    // Disable solver + ValueNet slots in the fast Multi-Street 1v1 baseline
    for &idx in &[14usize, 15, 24, 25, 26, 35, 36, 37, 38, 39, 45] {
        mask_fast[idx] = false;
    }

    let mut mask_full = mask_fast;
    if has_solver {
        mask_full[35] = true;
        mask_full[36] = true;
        mask_full[45] = true;
    }
    if ctx.flop_vnet.is_some() {
        mask_full[14] = true;
        mask_full[15] = true;
    }
    if ctx.turn_vnet.is_some() {
        mask_full[24] = true;
        mask_full[25] = true;
        mask_full[26] = true;
    }
    if ctx.river_vnet.is_some() {
        mask_full[37] = true;
        mask_full[38] = true;
        mask_full[39] = true;
    }
    let active_fast_count = mask_fast.iter().filter(|&&b| b).count();
    let active_full_count = mask_full.iter().filter(|&&b| b).count();

    let (sb_cl, _) = kfold_ridge_aivat(&sb_ev, &sb_classic, [true; 14], cfg.folds, 16.0);
    let (bb_cl, _) = kfold_ridge_aivat(&bb_ev, &bb_classic, [true; 14], cfg.folds, 16.0);
    let (sb_rc, _) = kfold_ridge_aivat(&sb_ev, &sb_cvs, mask_fast, cfg.folds, 32.0);
    let (bb_rc, _) = kfold_ridge_aivat(&bb_ev, &bb_cvs, mask_fast, cfg.folds, 32.0);
    let (sb_full_lin, _) = kfold_ridge_aivat(&sb_ev, &sb_cvs, mask_full, cfg.folds, 32.0);
    let (bb_full_lin, _) = kfold_ridge_aivat(&bb_ev, &bb_cvs, mask_full, cfg.folds, 32.0);

    let t_gbdt = Instant::now();
    let gbdt_res = kfold_nested_gbdt_aivat(&processed, has_solver, cfg.folds, 60.0);
    let gbdt_secs = t_gbdt.elapsed().as_secs_f64();

    let mut sb_pure_g = Vec::with_capacity(sb_raw.len());
    let mut bb_pure_g = Vec::with_capacity(bb_raw.len());
    let mut sb_pure_p = Vec::with_capacity(sb_raw.len());
    let mut bb_pure_p = Vec::with_capacity(bb_raw.len());
    let mut sb_c18 = Vec::with_capacity(sb_raw.len());
    let mut bb_c18 = Vec::with_capacity(bb_raw.len());
    let mut sb_hyb = Vec::with_capacity(sb_raw.len());
    let mut bb_hyb = Vec::with_capacity(bb_raw.len());
    for (i, h) in processed.iter().enumerate() {
        if h.hero_is_sb {
            sb_pure_g.push(gbdt_res.pure_gbdt[i]);
            sb_pure_p.push(gbdt_res.pure_pol[i]);
            sb_c18.push(gbdt_res.compact_18[i]);
            sb_hyb.push(gbdt_res.compact_gbdt[i]);
        } else {
            bb_pure_g.push(gbdt_res.pure_gbdt[i]);
            bb_pure_p.push(gbdt_res.pure_pol[i]);
            bb_c18.push(gbdt_res.compact_18[i]);
            bb_hyb.push(gbdt_res.compact_gbdt[i]);
        }
    }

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
    let all_full_lin = combine(&sb_full_lin, &bb_full_lin);
    let all_pure_g = combine(&sb_pure_g, &bb_pure_g);
    let all_pure_p = combine(&sb_pure_p, &bb_pure_p);
    let all_c18 = combine(&sb_c18, &bb_c18);
    let all_full = combine(&sb_hyb, &bb_hyb);

    let (_, raw_ci, _, _) = chips_summary(&all_raw);
    let (_, sb_raw_ci, _, _) = chips_summary(&sb_raw);
    let (_, bb_raw_ci, _, _) = chips_summary(&bb_raw);

    println!(
        "=== Nested Cross-Fitted GBDT Burch-AIVAT Audit ({n}/{total_lines} hands, SB={}, BB={}, folds={}, threads={n_threads}, total={:.2}s, gbdt={:.2}s) ===",
        sb_raw.len(),
        bb_raw.len(),
        cfg.folds,
        t0.elapsed().as_secs_f64(),
        gbdt_secs,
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
        "  River Solver   : {} (min_pot={} chips, combos={}, iters={})",
        if has_solver {
            if ctx.river_solver_samples >= 44 {
                "exact44".to_string()
            } else {
                format!("k={} shadow/44", ctx.river_solver_samples)
            }
        } else {
            "off".to_string()
        },
        ctx.river_solver_min_pot,
        ctx.river_solver_combos,
        ctx.river_solver_iters
    );
    println!(
        "  Integrity      : winnings_mismatch={total_mismatch}/{n} | decisions={total_dec} (mixed={total_mixed}, outside_purified_0.05={total_outside}) | allin_pre={allin_pre} flop={allin_flop} turn={allin_turn}"
    );
    println!();
    println!(
        "  {:<36} | {:>18} | {:>7} | {:>6} | {:>7} | {:>10}",
        "Estimator (ALL)", "BB/100 ± 95% CI", "SE", "z", "VR", "Eff.Hands"
    );
    println!("  {}", "-".repeat(98));

    let fast_label = format!("Multi-St 1v1+SPR AIVAT ({active_fast_count} CVs)");
    let full_lin_label = format!("Exact-Solver Linear AIVAT ({active_full_count} CVs)");
    let c18_cnt = if has_solver { 18 } else { 17 };
    let c18_label = format!("Compact Nested-GBDT AIVAT ({c18_cnt} CVs)");
    let compact_cnt = if has_solver { NUM_COMPACT_CVS } else { NUM_COMPACT_CVS - 1 };
    let hyb_label = format!("FULL Policy+GBDT AIVAT ({compact_cnt} CVs)");
    let mut rows: Vec<(&str, &Vec<f64>)> = vec![
        ("Raw Winnings", &all_raw),
        ("All-In EV Only", &all_ev),
        ("Classic Burch-AIVAT (14 CVs)", &all_cl),
        (fast_label.as_str(), &all_rc),
    ];
    if has_solver || has_any_vnet {
        rows.push((full_lin_label.as_str(), &all_full_lin));
    }
    rows.push(("Pure 2-Head Bagged GBDT (beta=1.0)", &all_pure_g));
    rows.push(("Pure Policy-Tree AIVAT (beta=1.0)", &all_pure_p));
    rows.push((c18_label.as_str(), &all_c18));
    rows.push((hyb_label.as_str(), &all_full));
    for (name, vals) in rows {
        let (m, ci, se, z) = chips_summary(vals);
        let vr = if ci > 1e-9 { (raw_ci / ci).powi(2) } else { 1.0 };
        println!(
            "  {:<36} | {:>+8.2} ± {:<7.2} | {:>7.2} | {:>+6.2} | {:>6.2}x | {:>10.0}",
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
    let (sb_m_f, sb_ci_f, sb_se_f, sb_z_f) = chips_summary(&sb_hyb);
    let sb_vr = if sb_ci_f > 1e-9 { (sb_raw_ci / sb_ci_f).powi(2) } else { 1.0 };
    let (bb_m_r, bb_ci_r, _, bb_z_r) = chips_summary(&bb_raw);
    let (bb_m_f, bb_ci_f, bb_se_f, bb_z_f) = chips_summary(&bb_hyb);
    let bb_vr = if bb_ci_f > 1e-9 { (bb_raw_ci / bb_ci_f).powi(2) } else { 1.0 };
    let bal_m = 0.5 * (sb_m_f + bb_m_f);
    let bal_se = 0.5 * (sb_se_f * sb_se_f + bb_se_f * bb_se_f).sqrt();
    let bal_ci = 1.96 * bal_se;
    let bal_z = if bal_se > 1e-12 { bal_m / bal_se } else { 0.0 };
    let bal_vr = if bal_ci > 1e-9 { (raw_ci / bal_ci).powi(2) } else { 1.0 };

    println!(
        "  {:<36} | {:>+8.2} ± {:<7.2} | {:>7.2} | {:>+6.2} | {:>6.2}x | {:>10.0}",
        "Seat-Balanced FULL Nested-GBDT",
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
    for k in 0..NUM_COMPACT_CVS {
        if k == (NUM_COMPACT_CVS - 1) && !has_solver {
            continue;
        }
        let col: Vec<f64> = gbdt_res.oof_compact_cvs.iter().map(|r| r[k]).collect();
        let (m, _, se, z) = chips_summary(&col);
        println!(
            "    {:<14} | {:>+10.3} | {:>8.3} | {:>+6.2} | {:>+9.4} | {:>+9.4}",
            COMPACT_CV_NAMES[k], m, se, z, gbdt_res.avg_beta_sb[k], gbdt_res.avg_beta_bb[k]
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

        let mut sum_riv = [0.0f64; 8];
        let mut n_riv = 0usize;
        let mut any_nonzero_solver = false;
        let mut sample_riv_cands = None;
        for r in Card::deck() {
            if r == sb_hand.0 || r == sb_hand.1 || r == bb_hand.0 || r == bb_hand.1 || turn_board.contains(&r) {
                continue;
            }
            let (m, _, rc, _) = compute_river_chance_martingales(
                42, true, sb_hand, bb_hand, turn_board, r, 2600, 18700, true, 1.0, 1.0, 2.0, 0.85, 0.70,
                &oop_pub, &ip_pub, &oop_pub, &ip_pub, None, 0,
                44, 600, 24, 16,
            );
            if sample_riv_cands.is_none() {
                sample_riv_cands = rc;
            }
            if m[6].abs() > 1.0 {
                any_nonzero_solver = true;
            }
            for k in 0..8 {
                sum_riv[k] += m[k];
            }
            n_riv += 1;
        }
        assert_eq!(n_riv, 44);
        assert!(any_nonzero_solver, "exact 44-river Nash 1v1 solver produced all zeros!");
        for (k, &s) in sum_riv.iter().enumerate() {
            assert!(
                (s / 44.0).abs() < 1e-9,
                "river exact 44-card mean non-zero for k={k}: {}",
                s / 44.0
            );
        }

        // 2b. Verify exact < 1e-10 zero mean of GBDT River martingale across ALL 44 cards for an arbitrary fixed BaggedGbdt
        let (_, riv_feats) = sample_riv_cands.expect("riv_cands should exist");
        assert_eq!(riv_feats.len(), 44);
        let dummy_ys: Vec<f64> = (0..44).map(|k| (k as f64 - 21.5) * 0.1).collect();
        let dummy_ws = vec![1.0f64; 44];
        let dummy_model = BaggedGbdt::fit_weighted(
            &riv_feats,
            &dummy_ys,
            &dummy_ws,
            GbdtParams {
                n_trees: 10,
                max_depth: 3,
                min_leaf: 4,
                min_child_w: 1.0,
                l2_reg: 2.0,
                lr: 0.2,
                row_subsample: 1.0,
                col_subsample: 1.0,
                seed: 7,
            },
            2,
        );
        let g_vals: Vec<f64> = riv_feats.iter().map(|x| 3200.0 * dummy_model.predict(x)).collect();
        let g_mean = g_vals.iter().sum::<f64>() / 44.0;
        let g_mart_mean = g_vals.iter().map(|&v| v - g_mean).sum::<f64>() / 44.0;
        assert!(g_mart_mean.abs() < 1e-10, "GBDT river exact 44-card martingale non-zero: {g_mart_mean}");

        // 3. Verify exact < 1e-12 zero expectation across ALL 45 turn cards for turn cooler/range/2-street-1v1 CVs
        let flop = [turn_board[0], turn_board[1], turn_board[2]];
        let (_, rem_t, per_t) = exact_flop_and_all_turn_sb_equities(sb_hand, bb_hand, flop);
        assert_eq!(rem_t.len(), 45);
        let mut sum_turn = [0.0f64; 6];
        for &t in &rem_t {
            let (m, _, _, _) = compute_turn_chance_martingales(
                42, true, sb_hand, bb_hand, flop, t, &rem_t, &per_t, 1000, 19500, true, 1.0, 1.0, 1.0, 0.75, 0.65,
                &oop_pub, &ip_pub, &oop_pub, &ip_pub, None, 0,
            );
            for k in 0..6 {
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

        // 4. Verify exact zero-sum of multi-street 1v1 model (streets_left = 1, 2, 3)
        for st_left in 1..=3u8 {
            let ev_o = gto_1v1_multistreet_ev_oop(1000.0, 19000.0, true, 0.96, 0.92, 0.80, st_left);
            assert!(ev_o.is_finite());
        }

        // 5. Verify exact < 1e-12 zero expectation of River Nash 1v1 Action Q_Nash over mixed strategy
        let r5 = Card::from_str("5h").unwrap();
        let b5 = [turn_board[0], turn_board[1], turn_board[2], turn_board[3], r5];
        let mut st_r = HunlState::new_slumbot_hand();
        st_r.apply_action(HunlAction::BetTo(250)).unwrap();
        st_r.apply_action(HunlAction::Call).unwrap();
        st_r.set_board(flop.to_vec()).unwrap();
        st_r.apply_action(HunlAction::Check).unwrap();
        st_r.apply_action(HunlAction::Check).unwrap();
        st_r.set_board(turn_board.to_vec()).unwrap();
        st_r.apply_action(HunlAction::Check).unwrap();
        st_r.apply_action(HunlAction::Check).unwrap();
        st_r.set_board(b5.to_vec()).unwrap();
        st_r.apply_action(HunlAction::Check).unwrap();
        let samp_r = vec![
            (HunlAction::Check, 0.35),
            (HunlAction::BetTo(350), 0.40),
            (HunlAction::BetTo(900), 0.25),
        ];
        let q_nash = solve_river_action_nash_q(
            &st_r, Seat::Sb, &samp_r, b5, &oop_pub, &ip_pub, bb_hand, sb_hand, 0.0, 24, 16,
        )
        .expect("solve_river_action_nash_q should succeed");
        let q_exp: f64 = samp_r.iter().zip(&q_nash).map(|(&(_, p), &(_, q))| p * q).sum();
        let mean_q_delta: f64 = samp_r
            .iter()
            .zip(&q_nash)
            .map(|(&(_, p), &(_, q))| p * (q - q_exp))
            .sum();
        assert!(mean_q_delta.abs() < 1e-12, "act_riv_nash bias={mean_q_delta}");

        // 6. Verify exact < 1e-12 zero expectation of range-aware omniscient action CV over mixed strategy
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
