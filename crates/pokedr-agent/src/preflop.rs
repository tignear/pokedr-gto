use crate::preflop_solver::PreflopBlueprint;
use crate::state::{HunlAction, HunlState, Seat};
use pokedr_core::{Card, Rank};

/// Canonical 169 starting hand class (0..169).
///
/// Representation:
/// - `high >= low` (indices 0..13 where 0=2, 12=A).
/// - `suited`: true iff `high != low` and same suit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandClass169 {
    pub high: u8,
    pub low: u8,
    pub suited: bool,
}

impl HandClass169 {
    pub fn from_cards(a: Card, b: Card) -> Self {
        let ra = a.rank.index() as u8;
        let rb = b.rank.index() as u8;
        let (high, low) = if ra >= rb { (ra, rb) } else { (rb, ra) };
        let suited = high != low && a.suit == b.suit;
        Self { high, low, suited }
    }

    pub fn is_pair(self) -> bool {
        self.high == self.low
    }

    /// Approximate heads-up preflop hand strength score in `[0.0, 1.0]` calibrated for
    /// 200BB HUNL playability (high cards, pairs, suitedness, connectedness).
    pub fn hunl_strength(self) -> f32 {
        // Use a well-calibrated 200BB HU playability rank score (0..100 -> 0..1).
        let score = preflop_hu_percentile(self);
        score.clamp(0.0, 1.0)
    }

    /// Good 3-bet / 4-bet bluff candidate (suited wheel aces, suited kings, suited connectors,
    /// high blockers) for polarized preflop ranges at 200BB.
    pub fn polar_bluff_affinity(self) -> f32 {
        let h = self.high;
        let l = self.low;
        if self.is_pair() {
            return 0.0;
        }
        // Suited wheel aces A5s-A2s are classic 3-bet/4-bet bluffs with nut flush + blocker.
        if self.suited && h == Rank::Ace.index() as u8 && (l <= Rank::Five.index() as u8) {
            return 0.95;
        }
        // Suited Kings K9s-K5s
        if self.suited
            && h == Rank::King.index() as u8
            && (Rank::Five.index() as u8..=Rank::Nine.index() as u8).contains(&l)
        {
            return 0.72;
        }
        // Suited connectors 87s, 76s, 65s, 54s
        if self.suited && h - l == 1 && (Rank::Five.index() as u8..=Rank::Eight.index() as u8).contains(&h) {
            return 0.78;
        }
        // Suited one-gappers T8s, 97s, 86s, 75s
        if self.suited && h - l == 2 && (Rank::Seven.index() as u8..=Rank::Ten.index() as u8).contains(&h) {
            return 0.60;
        }
        // Offsuit Ace/King blocker hands (A9o-A6o, KJo, KTo, QJo)
        if !self.suited && h == Rank::Ace.index() as u8 && (Rank::Five.index() as u8..=Rank::Nine.index() as u8).contains(&l) {
            return 0.50;
        }
        if !self.suited && h == Rank::King.index() as u8 && (Rank::Nine.index() as u8..=Rank::Ten.index() as u8).contains(&l) {
            return 0.45;
        }
        0.0
    }
}

/// Calibration table: approximate 200BB HU strength percentile (higher is stronger).
/// AA = 1.00, KK = 0.995, ..., 32o = 0.00.
fn preflop_hu_percentile(c: HandClass169) -> f32 {
    let h = c.high as f32; // 0..12
    let l = c.low as f32; // 0..12
    if c.is_pair() {
        // 22 (~0.66) up to AA (1.00)
        return 0.66 + 0.34 * (h / 12.0).powf(0.85);
    }
    let gap = (c.high - c.low) as f32;
    let high_term = (h / 12.0).powf(1.35) * 0.56;
    let low_term = (l / 12.0).powf(1.15) * 0.24;
    let suited_bonus = if c.suited { 0.135 } else { 0.0 };
    let conn_bonus = match c.high - c.low {
        1 => {
            if c.suited {
                0.085
            } else {
                0.045
            }
        }
        2 => {
            if c.suited {
                0.055
            } else {
                0.020
            }
        }
        3 => {
            if c.suited {
                0.030
            } else {
                0.005
            }
        }
        _ => -(gap - 3.0) * 0.006,
    };
    // Wheel bonus for A5-A2
    let wheel_bonus = if c.high == 12 && c.low <= 3 { 0.035 } else { 0.0 };
    // Explicit top broadway boosts so AKs/AKo/AQs/KQs sit right below top pairs.
    let premium_bonus = match (c.high, c.low, c.suited) {
        (12, 11, true) => 0.075,  // AKs ~ 0.985
        (12, 11, false) => 0.115, // AKo ~ 0.96
        (12, 10, true) => 0.055,  // AQs ~ 0.945
        (12, 10, false) => 0.080, // AQo ~ 0.905
        (12, 9, true) => 0.040,   // AJs
        (11, 10, true) => 0.045,  // KQs
        _ => 0.0,
    };
    (high_term + low_term + suited_bonus + conn_bonus + wheel_bonus + premium_bonus - 0.04)
        .clamp(0.0, 0.992)
}

#[derive(Debug, Clone)]
pub struct PreflopDecision {
    pub actions: Vec<(HunlAction, f32)>,
}

impl PreflopDecision {
    pub fn normalize(mut actions: Vec<(HunlAction, f32)>) -> Self {
        let mut merged: Vec<(HunlAction, f32)> = Vec::new();
        for (act, p) in actions.drain(..) {
            let p = p.max(0.0);
            if p <= 0.0 {
                continue;
            }
            if let Some((_, existing)) = merged.iter_mut().find(|(a, _)| *a == act) {
                *existing += p;
            } else {
                merged.push((act, p));
            }
        }
        let sum: f32 = merged.iter().map(|(_, p)| *p).sum();
        if sum > 0.0 {
            for (_, p) in &mut merged {
                *p /= sum;
            }
        }
        Self { actions: merged }
    }

    pub fn prob_of(&self, action: HunlAction) -> f32 {
        // Exact match first; for off-tree bet sizes use pseudo-harmonic proximity.
        if let Some((_, p)) = self.actions.iter().find(|(a, _)| *a == action) {
            return *p;
        }
        let HunlAction::BetTo(target) = action else {
            return 0.0;
        };
        let mut bets: Vec<(u32, f32)> = self
            .actions
            .iter()
            .filter_map(|(a, p)| match *a {
                HunlAction::BetTo(b) => Some((b, *p)),
                _ => None,
            })
            .collect();
        if bets.is_empty() {
            return 0.0;
        }
        bets.sort_by_key(|(b, _)| *b);
        if bets.len() == 1 {
            return bets[0].1;
        }
        if target <= bets[0].0 {
            return bets[0].1;
        }
        if target >= bets.last().unwrap().0 {
            return bets.last().unwrap().1;
        }
        for w in bets.windows(2) {
            let (lo, p_lo) = w[0];
            let (hi, p_hi) = w[1];
            if target >= lo && target <= hi {
                let t = (target - lo) as f32 / (hi - lo).max(1) as f32;
                return p_lo * (1.0 - t) + p_hi * t;
            }
        }
        0.0
    }
}

/// Smooth sigmoid-like ramp in `[0, 1]` centered at `threshold` with half-width `width`.
fn smooth_step(x: f32, threshold: f32, width: f32) -> f32 {
    if width <= 0.0 {
        return if x >= threshold { 1.0 } else { 0.0 };
    }
    let t = ((x - (threshold - width)) / (2.0 * width)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Query the solved 200BB equilibrium `PreflopBlueprint` when available and applicable,
/// falling back cleanly to the size-adaptive `preflop_strategy` for extreme off-tree lines.
pub fn preflop_strategy_with_blueprint(
    state: &HunlState,
    preflop_action_str: &str,
    c1: Card,
    c2: Card,
    blueprint: Option<&PreflopBlueprint>,
) -> PreflopDecision {
    if let Some(bp) = blueprint {
        if let Some(decision) = bp.strategy_for_state(state, preflop_action_str, c1, c2) {
            return decision;
        }
    }
    preflop_strategy(state, c1, c2)
}

/// Compute a GTO-inspired 200BB HUNL preflop mixed strategy for a given state and hole cards.
pub fn preflop_strategy(state: &HunlState, c1: Card, c2: Card) -> PreflopDecision {
    let hand = HandClass169::from_cards(c1, c2);
    let s = hand.hunl_strength();
    let bluff = hand.polar_bluff_affinity();
    let bb = state.big_blind as f32;
    let to_call = state.to_call();
    let actor = state.to_act;
    let opp = actor.other();
    let opp_commit = state.street_commit(opp);
    let max_to = state.max_street_commit(actor);
    let min_raise = state.min_bet_or_raise_to();

    // 1. SB First-In (no raises yet, actions_this_street == 0)
    if actor == Seat::Sb && state.actions_this_street == 0 {
        // 200BB HU: SB opens ~80-83% to 2.5bb (250 chips), limps some playable hands ~4%, folds bottom ~15%.
        let open_to = state.clamp_action(HunlAction::BetTo((2.5 * bb).round() as u32));
        let p_play = smooth_step(s, 0.18, 0.07);
        // Mix occasional limps with low suited / weak offsuit Aces/connectors for board coverage
        let limp_zone = if s > 0.16 && s < 0.36 && !hand.is_pair() {
            0.14 * (1.0 - smooth_step(s, 0.32, 0.07))
        } else {
            0.0
        };
        let p_raise = (p_play * (1.0 - limp_zone)).clamp(0.0, 1.0);
        let p_limp = (p_play * limp_zone).clamp(0.0, 1.0);
        let p_fold = (1.0 - p_raise - p_limp).max(0.0);
        return PreflopDecision::normalize(vec![
            (open_to, p_raise),
            (HunlAction::Call, p_limp),
            (HunlAction::Fold, p_fold),
        ]);
    }

    // 2. BB facing SB limp (to_call == 0)
    if actor == Seat::Bb && to_call == 0 {
        // Iso-raise top ~30% + polarized bluffs to 3.5bb (350 chips), check back the rest.
        let iso_to = state.clamp_action(HunlAction::BetTo((3.5 * bb).round() as u32));
        let p_value = smooth_step(s, 0.64, 0.06);
        let p_bluff = if s < 0.56 { bluff * 0.35 } else { 0.0 };
        let p_raise = (p_value + p_bluff).clamp(0.0, 1.0);
        return PreflopDecision::normalize(vec![
            (iso_to, p_raise),
            (HunlAction::Check, 1.0 - p_raise),
        ]);
    }

    // 3. Facing an All-In (cannot raise further)
    let opp_is_all_in = state.stack(opp) == 0 || state.stack(actor) <= to_call;
    if opp_is_all_in {
        // Pot odds required equity: to_call / (pot + to_call)
        let call_amt = to_call.min(state.stack(actor)) as f32;
        let final_pot = state.pot as f32 + call_amt;
        let pot_odds = (call_amt / final_pot.max(1.0)).clamp(0.05, 0.50);
        // Map required equity to hand-strength threshold (at 200BB shove, pot_odds ~ 0.49 -> call only top ~4%: AA/KK/QQ/AKs)
        let call_threshold = if call_amt > 100.0 * bb {
            0.945 // 200bb cold shove: AA, KK, QQ, AKs, part AKo
        } else if call_amt > 40.0 * bb {
            0.895 // ~50-100bb shove: TT+, AQs+, AKo
        } else if call_amt > 18.0 * bb {
            0.82
        } else {
            (0.45 + pot_odds * 0.70).clamp(0.45, 0.85)
        };
        let p_call = smooth_step(s, call_threshold, 0.03);
        return PreflopDecision::normalize(vec![
            (HunlAction::Call, p_call),
            (HunlAction::Fold, 1.0 - p_call),
        ]);
    }

    // 4. Facing a raise (2-bet / 3-bet / 4-bet+): scale defense using pot-odds / MDF
    let raise_bb = opp_commit as f32 / bb;
    let call_amt = to_call as f32;
    let mdf = (state.pot as f32 / (state.pot as f32 + call_amt)).clamp(0.20, 0.85);

    match state.raises_this_street {
        // Facing SB open (or BB iso after limp)
        1 => {
            if actor == Seat::Bb {
                // BB vs SB Open: defend ~74% vs 2bb min-raise, ~68% vs 2.5bb, tighter vs larger opens.
                let size_delta = (raise_bb - 2.5).clamp(-0.6, 8.0);
                let size_penalty = (size_delta * 0.055).clamp(-0.04, 0.38);
                let defend_cutoff = (0.28 + size_penalty).clamp(0.20, 0.72);
                let p_defend = smooth_step(s, defend_cutoff, 0.07);

                // 3-bet size: ~4.0x open (e.g. 250 -> 1000, 200 -> 800) out of position at 200BB
                let three_bet_target = ((opp_commit as f32 * 4.0).round() as u32)
                    .max(min_raise)
                    .min(max_to);
                let three_bet_action = state.clamp_action(HunlAction::BetTo(three_bet_target));

                // Linear + polarized 3-bet (~16-20% overall vs 2.5bb open)
                let p_val_3b = smooth_step(s, 0.72 + size_penalty.max(0.0) * 0.35, 0.06);
                let p_bluff_3b = if s > defend_cutoff && s < 0.70 {
                    bluff * 0.55 * (1.0 - size_penalty.max(0.0))
                } else {
                    0.0
                };
                let p_3bet = (p_defend * (p_val_3b + p_bluff_3b)).clamp(0.0, p_defend);
                let p_call = (p_defend - p_3bet).max(0.0);
                let p_fold = (1.0 - p_defend).max(0.0);
                PreflopDecision::normalize(vec![
                    (three_bet_action, p_3bet),
                    (HunlAction::Call, p_call),
                    (HunlAction::Fold, p_fold),
                ])
            } else {
                // SB limped and faces BB iso-raise
                let size_penalty = ((raise_bb - 3.5).max(0.0) * 0.05).min(0.35);
                let defend_cutoff = (0.36 + size_penalty).clamp(0.28, 0.75);
                let p_defend = smooth_step(s, defend_cutoff, 0.07);
                let reraise_to = ((opp_commit as f32 * 3.0).round() as u32)
                    .max(min_raise)
                    .min(max_to);
                let p_reraise = p_defend * smooth_step(s, 0.85, 0.05);
                PreflopDecision::normalize(vec![
                    (state.clamp_action(HunlAction::BetTo(reraise_to)), p_reraise),
                    (HunlAction::Call, (p_defend - p_reraise).max(0.0)),
                    (HunlAction::Fold, (1.0 - p_defend).max(0.0)),
                ])
            }
        }
        // Facing 3-bet (usually SB IP facing BB's 3-bet ~8-12bb)
        2 => {
            let size_penalty = ((raise_bb - 10.0).max(0.0) * 0.015).min(0.30);
            let defend_cutoff = (0.50 + size_penalty + (0.65 - mdf).max(0.0) * 0.25).clamp(0.45, 0.86);
            let p_defend = smooth_step(s, defend_cutoff, 0.06);

            // 4-bet size ~2.5x 3-bet (e.g. 1000 -> 2500), or all-in if > 45% stack
            let raw_4bet = (opp_commit as f32 * 2.5).round() as u32;
            let four_bet_to = if raw_4bet as f32 >= max_to as f32 * 0.45 {
                max_to
            } else {
                raw_4bet.max(min_raise).min(max_to)
            };
            let p_val_4b = smooth_step(s, 0.90 + size_penalty * 0.2, 0.035);
            let p_bluff_4b = if s > defend_cutoff && s < 0.84 {
                bluff * 0.30 * (1.0 - size_penalty)
            } else {
                0.0
            };
            let p_4bet = (p_defend * (p_val_4b + p_bluff_4b)).clamp(0.0, p_defend);
            let p_call = (p_defend - p_4bet).max(0.0);
            let p_fold = (1.0 - p_defend).max(0.0);
            PreflopDecision::normalize(vec![
                (state.clamp_action(HunlAction::BetTo(four_bet_to)), p_4bet),
                (HunlAction::Call, p_call),
                (HunlAction::Fold, p_fold),
            ])
        }
        // Facing 4-bet (~22-35bb)
        3 => {
            let size_penalty = ((raise_bb - 25.0).max(0.0) * 0.008).min(0.18);
            let defend_cutoff = (0.76 + size_penalty).clamp(0.72, 0.93);
            let p_defend = smooth_step(s, defend_cutoff, 0.04);

            // 5-bet sizing at 200BB: ~2.3x or shove if deep commitment
            let raw_5bet = (opp_commit as f32 * 2.3).round() as u32;
            let five_bet_to = if raw_5bet as f32 >= max_to as f32 * 0.42 {
                max_to
            } else {
                raw_5bet.max(min_raise).min(max_to)
            };
            let p_val_5b = smooth_step(s, 0.945, 0.025);
            let p_bluff_5b = if hand.suited && hand.high == Rank::Ace.index() as u8 && hand.low <= Rank::Five.index() as u8 {
                0.35
            } else {
                0.0
            };
            let p_5bet = (p_defend * (p_val_5b + p_bluff_5b)).clamp(0.0, p_defend);
            let p_call = (p_defend - p_5bet).max(0.0);
            let p_fold = (1.0 - p_defend).max(0.0);
            PreflopDecision::normalize(vec![
                (state.clamp_action(HunlAction::BetTo(five_bet_to)), p_5bet),
                (HunlAction::Call, p_call),
                (HunlAction::Fold, p_fold),
            ])
        }
        // Facing 5-bet+
        _ => {
            let defend_cutoff = (0.91 + ((raise_bb - 55.0).max(0.0) * 0.001)).clamp(0.90, 0.97);
            let p_defend = smooth_step(s, defend_cutoff, 0.02);
            let p_jam = p_defend * smooth_step(s, 0.975, 0.015);
            let p_call = (p_defend - p_jam).max(0.0);
            let p_fold = (1.0 - p_defend).max(0.0);
            PreflopDecision::normalize(vec![
                (state.clamp_action(HunlAction::BetTo(max_to)), p_jam),
                (HunlAction::Call, p_call),
                (HunlAction::Fold, p_fold),
            ])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn aa_opens_nearly_always_and_72o_folds_mostly() {
        let state = HunlState::new_slumbot_hand();
        let aa = preflop_strategy(
            &state,
            Card::from_str("As").unwrap(),
            Card::from_str("Ah").unwrap(),
        );
        let trash = preflop_strategy(
            &state,
            Card::from_str("7c").unwrap(),
            Card::from_str("2d").unwrap(),
        );
        let p_aa_fold = aa.prob_of(HunlAction::Fold);
        let p_trash_fold = trash.prob_of(HunlAction::Fold);
        assert!(p_aa_fold < 0.01, "AA should never fold open: {aa:?}");
        assert!(p_trash_fold > 0.7, "72o should mostly fold open: {trash:?}");
    }

    #[test]
    fn bb_faces_open_with_sane_overall_frequencies() {
        let mut state = HunlState::new_slumbot_hand();
        state.apply_action(HunlAction::BetTo(250)).unwrap();
        let deck = Card::deck();
        let mut fold_sum = 0.0f32;
        let mut call_sum = 0.0f32;
        let mut raise_sum = 0.0f32;
        let mut total = 0.0f32;
        for i in 0..deck.len() {
            for j in i + 1..deck.len() {
                let d = preflop_strategy(&state, deck[i], deck[j]);
                for (a, p) in d.actions {
                    match a {
                        HunlAction::Fold => fold_sum += p,
                        HunlAction::Call => call_sum += p,
                        HunlAction::BetTo(_) => raise_sum += p,
                        HunlAction::Check => {}
                    }
                }
                total += 1.0;
            }
        }
        let fold_rate = fold_sum / total;
        let call_rate = call_sum / total;
        let raise_rate = raise_sum / total;
        assert!(
            (0.18..0.45).contains(&fold_rate),
            "BB fold vs 2.5bb out of range: {fold_rate}"
        );
        assert!(
            (0.35..0.65).contains(&call_rate),
            "BB call vs 2.5bb out of range: {call_rate}"
        );
        assert!(
            (0.10..0.28).contains(&raise_rate),
            "BB 3bet vs 2.5bb out of range: {raise_rate}"
        );
    }
}
