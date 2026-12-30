use crate::spot::format_mtt_action;
use pokedr_agent::{MttDecisionSummary, NUM_CLASSES_169, class169_combo_count, class169_from_index};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimplificationCandidate {
    pub label: String,
    pub target_bucket: String,
    pub simplified_action: String,
    pub approx_ev_loss_pt: f64,
    pub verified_by_nodelock: bool,
}

/// Classify a 169-hand class index into a human-meaningful preflop strategic bucket.
pub fn preflop_bucket_name(class_idx: usize) -> &'static str {
    let hc = class169_from_index(class_idx);
    if hc.is_pair() {
        if hc.high >= 10 {
            "Premium_Pairs_QQ_AA"
        } else if hc.high >= 4 {
            "Mid_Pairs_66_JJ"
        } else {
            "Small_Pairs_22_55"
        }
    } else if hc.high == 12 {
        if hc.low >= 10 {
            "Big_Ax_AK_AQ"
        } else if hc.suited {
            if hc.low <= 3 {
                "Suited_Wheel_A2s_A5s"
            } else {
                "Suited_Ax_A6s_AJs"
            }
        } else if hc.low >= 8 {
            "Offsuit_Broad_ATo_AJo"
        } else {
            "Offsuit_Weak_Ax"
        }
    } else if hc.suited {
        if hc.high >= 9 && hc.low >= 8 {
            "Suited_Broadways_KQs_JTs"
        } else if hc.high.saturating_sub(hc.low) <= 2 && hc.low >= 2 {
            "Suited_Connectors_Gappers"
        } else if hc.high >= 10 {
            "Suited_Kx_Qx_Low"
        } else {
            "Suited_Low_Trash"
        }
    } else if hc.high >= 9 && hc.low >= 8 {
        "Offsuit_Broadways"
    } else {
        "Offsuit_Low_Trash"
    }
}

/// Propose human-executable preflop simplification candidates for the acting bucket and Hero's hand,
/// quantifying approximate unilateral RP-EV cost against equilibrium opponents.
pub fn preflop_simplification_candidates(
    dec: &MttDecisionSummary,
    hero_class: usize,
    bb: u32,
) -> Vec<SimplificationCandidate> {
    let mut out = Vec::new();
    let n_acts = dec.actions.len();
    if n_acts <= 1 || dec.action_ev_169.len() < n_acts * NUM_CLASSES_169 {
        return out;
    }

    // 1. Hero's own hand pure-action simplification if mixed
    let mut hero_probs: Vec<(usize, f32, f64)> = (0..n_acts)
        .map(|a| {
            let p = dec.action_probs[a * NUM_CLASSES_169 + hero_class];
            let ev = dec.action_ev_169[a * NUM_CLASSES_169 + hero_class];
            (a, p, ev)
        })
        .collect();
    hero_probs.sort_by(|x, y| y.1.total_cmp(&x.1));
    let best_ev = hero_probs
        .iter()
        .map(|x| x.2)
        .fold(f64::NEG_INFINITY, f64::max);
    if hero_probs[0].1 < 0.90 && hero_probs.len() >= 2 && hero_probs[1].1 >= 0.10 {
        for &(a_idx, p, ev) in hero_probs.iter().take(2) {
            let act_str = format_mtt_action(dec.actions[a_idx], bb);
            let loss = (best_ev - ev).max(0.0);
            out.push(SimplificationCandidate {
                label: format!(
                    "Pure {act_str} with this hand instead of mixing ({:.0}%)",
                    p * 100.0
                ),
                target_bucket: pokedr_agent::class169_label(hero_class),
                simplified_action: act_str,
                approx_ev_loss_pt: round3(loss),
                verified_by_nodelock: false,
            });
        }
    }

    // 2. Bucket-wide pure simplification for Hero's category bucket
    let target_bucket = preflop_bucket_name(hero_class);
    let mut bucket_classes = Vec::new();
    for c in 0..NUM_CLASSES_169 {
        if preflop_bucket_name(c) == target_bucket && dec.seat_reach_169[c] > 1e-5 {
            bucket_classes.push(c);
        }
    }
    if !bucket_classes.is_empty() {
        let mut best_pure_act: Option<(usize, f64)> = None;
        for a in 0..n_acts {
            let mut w_sum = 0.0f64;
            let mut loss_sum = 0.0f64;
            for &c in &bucket_classes {
                let w = class169_combo_count(c) as f64 * dec.seat_reach_169[c] as f64;
                let eq_ev: f64 = (0..n_acts)
                    .map(|k| {
                        dec.action_probs[k * NUM_CLASSES_169 + c] as f64
                            * dec.action_ev_169[k * NUM_CLASSES_169 + c]
                    })
                    .sum();
                let pure_ev = dec.action_ev_169[a * NUM_CLASSES_169 + c];
                w_sum += w;
                loss_sum += w * (eq_ev - pure_ev).max(0.0);
            }
            if w_sum > 1e-9 {
                let avg_loss = loss_sum / w_sum;
                if best_pure_act.is_none_or(|(_, bl)| avg_loss < bl) {
                    best_pure_act = Some((a, avg_loss));
                }
            }
        }
        if let Some((a_idx, avg_loss)) = best_pure_act {
            let act_str = format_mtt_action(dec.actions[a_idx], bb);
            out.push(SimplificationCandidate {
                label: format!("Simplify entire {target_bucket} bucket to pure {act_str}"),
                target_bucket: target_bucket.to_string(),
                simplified_action: act_str,
                approx_ev_loss_pt: round3(avg_loss),
                verified_by_nodelock: false,
            });
        }
    }

    out.truncate(3);
    out
}

/// Propose postflop simplification candidates from combo-level strategies & exact `action_ev_pt`.
pub fn postflop_simplification_candidates(
    action_labels: &[String],
    combo_buckets: &[&'static str],
    combo_reaches: &[f32],
    combo_probs_action_major: &[f32],
    combo_ev_pt_action_major: &[f64],
    hero_bucket: &'static str,
) -> Vec<SimplificationCandidate> {
    let n_acts = action_labels.len();
    let n_combos = combo_buckets.len();
    if n_acts <= 1
        || n_combos == 0
        || combo_probs_action_major.len() < n_acts * n_combos
        || combo_ev_pt_action_major.len() < n_acts * n_combos
    {
        return Vec::new();
    }

    let mut out = Vec::new();

    // Candidate 1: Simplify Hero's bucket to its lowest-loss pure action
    let mut best_bucket_act: Option<(usize, f64)> = None;
    for a in 0..n_acts {
        let mut w_sum = 0.0f64;
        let mut loss_sum = 0.0f64;
        for ci in 0..n_combos {
            if combo_buckets[ci] != hero_bucket || combo_reaches[ci] <= 1e-6 {
                continue;
            }
            let w = combo_reaches[ci] as f64;
            let eq_ev: f64 = (0..n_acts)
                .map(|k| {
                    combo_probs_action_major[k * n_combos + ci] as f64
                        * combo_ev_pt_action_major[k * n_combos + ci]
                })
                .sum();
            let pure_ev = combo_ev_pt_action_major[a * n_combos + ci];
            w_sum += w;
            loss_sum += w * (eq_ev - pure_ev).max(0.0);
        }
        if w_sum > 1e-9 {
            let avg_loss = loss_sum / w_sum;
            if best_bucket_act.is_none_or(|(_, bl)| avg_loss < bl) {
                best_bucket_act = Some((a, avg_loss));
            }
        }
    }
    if let Some((a_idx, avg_loss)) = best_bucket_act {
        out.push(SimplificationCandidate {
            label: format!(
                "Simplify entire {hero_bucket} bucket to pure {}",
                action_labels[a_idx]
            ),
            target_bucket: hero_bucket.to_string(),
            simplified_action: action_labels[a_idx].clone(),
            approx_ev_loss_pt: round3(avg_loss),
            verified_by_nodelock: false,
        });
    }

    // Candidate 2: Range-wide single-bet-size simplification (when >= 2 Bet actions exist)
    let bet_indices: Vec<usize> = action_labels
        .iter()
        .enumerate()
        .filter(|(_, l)| l.starts_with("Bet("))
        .map(|(i, _)| i)
        .collect();
    if bet_indices.len() >= 2 {
        let mut best_single_bet: Option<(usize, f64)> = None;
        for &keep_b in &bet_indices {
            let mut w_sum = 0.0f64;
            let mut loss_sum = 0.0f64;
            for ci in 0..n_combos {
                let w = combo_reaches[ci] as f64;
                if w <= 1e-6 {
                    continue;
                }
                let eq_ev: f64 = (0..n_acts)
                    .map(|k| {
                        combo_probs_action_major[k * n_combos + ci] as f64
                            * combo_ev_pt_action_major[k * n_combos + ci]
                    })
                    .sum();
                let best_allowed = (0..n_acts)
                    .filter(|k| !bet_indices.contains(k) || *k == keep_b)
                    .map(|k| combo_ev_pt_action_major[k * n_combos + ci])
                    .fold(f64::NEG_INFINITY, f64::max);
                w_sum += w;
                loss_sum += w * (eq_ev - best_allowed).max(0.0);
            }
            if w_sum > 1e-9 {
                let avg_loss = loss_sum / w_sum;
                if best_single_bet.is_none_or(|(_, bl)| avg_loss < bl) {
                    best_single_bet = Some((keep_b, avg_loss));
                }
            }
        }
        if let Some((b_idx, avg_loss)) = best_single_bet {
            out.push(SimplificationCandidate {
                label: format!(
                    "Collapse multi-size betting into single bet size {}",
                    action_labels[b_idx]
                ),
                target_bucket: "Entire_Range".to_string(),
                simplified_action: action_labels[b_idx].clone(),
                approx_ev_loss_pt: round3(avg_loss),
                verified_by_nodelock: false,
            });
        }
    }

    out
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
