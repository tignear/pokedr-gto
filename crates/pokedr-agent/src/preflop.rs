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

    /// 200BB deep-stacked 3-bet-pot playability score in `[0.0, 1.0]`.
    /// Compared to raw `hunl_strength`, deep 3-bet pots reward suitedness, connectedness,
    /// and pairs (high nut-making implied odds) while heavily penalizing dominated offsuit
    /// rags (`K2o-K7o, Q2o-Q8o, J2o-J8o, T2o-T8o`) that suffer severe reverse implied odds.
    pub fn hunl_3bp_strength(self) -> f32 {
        let base = self.hunl_strength();
        if self.is_pair() {
            return (base + 0.02).min(1.0);
        }
        if self.suited {
            let gap = self.high - self.low;
            if self.high == Rank::Ace.index() as u8 {
                return (base + 0.14).min(0.995); // A2s+
            }
            if gap <= 2 && self.high >= 3 {
                return (base + 0.18).min(0.995); // 54s+, 75s+ suited connectors/gappers
            }
            if gap == 3 && self.high >= 5 {
                return (base + 0.08).min(0.995); // T7s, 96s, 85s, 74s suited 3-gappers
            }
            if self.high == Rank::King.index() as u8 && self.low >= 2 {
                return (base + 0.13).min(0.995); // K4s+
            }
            if self.high >= Rank::Jack.index() as u8 && self.low >= 4 {
                return (base + 0.10).min(0.995); // Q6s+, J6s+
            }
            return (base - 0.03).max(0.0); // weak disconnected suited (T2s, T4s, 94s)
        }
        // Offsuit: penalize dominated low-kicker offsuit hands in deep 3-bet pots
        if self.high == Rank::Ace.index() as u8 {
            if self.low <= 3 {
                return (base - 0.12).max(0.0); // A2o-A5o (playable IP vs small 3-bets, fold vs large)
            }
            if self.low <= 6 {
                return (base - 0.05).max(0.0); // A6o-A8o
            }
            return base; // A9o+
        }
        if self.low <= 5 {
            // x2o-x7o (K2o-K7o, Q2o-Q7o, J2o-J7o, T2o-T7o, etc.) — dominated offsuit trash
            return (base - 0.24).max(0.0);
        }
        if self.low == 6 {
            // x8o: connected 98o/T8o play decently IP vs small 3-bets; K8o/Q8o/J8o are dominated
            let pen = if self.high >= 9 { 0.13 } else { 0.05 };
            return (base - pen).max(0.0);
        }
        if self.low == 7 && self.high >= 9 {
            // K9o, Q9o, J9o
            return (base - 0.03).max(0.0);
        }
        base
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

    /// Exact probability of `action` in this decision with ZERO off-tree interpolation
    /// (required for Hero's exact executed-policy preflop belief conditioning!).
    pub fn exact_prob_of(&self, action: HunlAction) -> f32 {
        self.actions
            .iter()
            .find(|(a, _)| *a == action)
            .map_or(0.0, |(_, p)| *p)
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
/// smoothly blending into the size-adaptive `preflop_strategy` across off-tree log-distance
/// `[0.18, 0.36]` so there is ZERO 1-chip cliff at the blueprint boundary AND off-tree 33%+ size
/// mismatches never copy a mismatched defense frequency verbatim.
pub fn preflop_strategy_with_blueprint(
    state: &HunlState,
    preflop_action_str: &str,
    c1: Card,
    c2: Card,
    blueprint: Option<&PreflopBlueprint>,
) -> PreflopDecision {
    if let Some(bp) = blueprint {
        if let Some((bp_dec, dist)) =
            bp.strategy_for_state_with_distance(state, preflop_action_str, c1, c2)
        {
            if dist <= 0.18 {
                return bp_dec;
            }
            // Smoothly blend Blueprint -> Heuristic across [0.18, 0.36]
            let alpha = 1.0 - smooth_step(dist, 0.27, 0.09);
            let h_dec = preflop_strategy(state, c1, c2);
            let mut combined = Vec::with_capacity(bp_dec.actions.len() + h_dec.actions.len());
            for (act, p) in bp_dec.actions {
                combined.push((act, alpha * p));
            }
            for (act, p) in h_dec.actions {
                combined.push((act, (1.0 - alpha) * p));
            }
            return PreflopDecision::normalize(combined);
        }
    }
    preflop_strategy(state, c1, c2)
}

/// Size-aware preflop observation likelihood across all 169 hand classes.
///
/// Prevents giant-size belief poisoning (e.g., observing `b5000` / `b12000` / `b19500` and
/// naively extrapolating a 2.25BB or 3BB open likelihood flat across 100x sizing!).
/// When `action` is an aggressive `BetTo(target)` exceeding the strategy's max tree bet by
/// `> 1.35x`, smoothly blends the in-tree likelihood with a size-calibrated polarized value +
/// blocker-bluff likelihood plus a small safety prior (`0.06`) against maniacs.
pub fn preflop_observation_likelihood_169(
    state_before: &HunlState,
    preflop_action_str: &str,
    action: HunlAction,
    blueprint: Option<&PreflopBlueprint>,
) -> [f32; 169] {
    let mut out = [0.0f32; 169];
    let jam_to = state_before.max_street_commit(state_before.to_act);
    let mut max_nonjam_bet = 0u32;
    let mut has_jam = false;
    let mut class_raw = [0.0f32; 169];
    let mut class_jam = [0.0f32; 169];
    let deck = Card::deck();
    let mut rep = [(deck[0], deck[1]); 169];
    let mut seen = [false; 169];
    for i in 0..deck.len() {
        for j in (i + 1)..deck.len() {
            let ci = crate::preflop_solver::class169_from_cards(deck[i], deck[j]);
            if !seen[ci] {
                seen[ci] = true;
                rep[ci] = (deck[i], deck[j]);
            }
        }
    }
    for ci in 0..169 {
        let (c1, c2) = rep[ci];
        let dec = preflop_strategy_with_blueprint(state_before, preflop_action_str, c1, c2, blueprint);
        for &(a, p) in &dec.actions {
            if let HunlAction::BetTo(b) = a {
                if b >= jam_to {
                    has_jam = true;
                    class_jam[ci] += p;
                } else if b > max_nonjam_bet {
                    max_nonjam_bet = b;
                }
            }
        }
        class_raw[ci] = dec.prob_of(action);
    }

    let HunlAction::BetTo(target) = action else {
        return class_raw;
    };
    // Separate non-jam max size from jam_to (Astra Round-3 B2): if Blueprint has BOTH 57.5BB 5-bet
    // AND 200BB jam, observing a giant 120BB non-jam 5-bet MUST trigger polar extrapolation relative
    // to 57.5BB rather than being masked by jam_to=200BB!
    let ref_nonjam = if max_nonjam_bet > 0 {
        max_nonjam_bet as f32
    } else {
        state_before.min_bet_or_raise_to().max(state_before.big_blind * 2) as f32
    };
    let ratio = (target as f32 / ref_nonjam).max(1.0);
    if (has_jam && target >= jam_to) || ratio <= 1.35 {
        return class_raw;
    }

    // Extrapolation blend weight: 0 at ratio<=1.35 (~ln 0.30), smoothly -> 1.0 as ratio >= 3.0+
    let log_ratio = ratio.ln();
    let polar_w = smooth_step(log_ratio, 0.75, 0.45);
    let bb = state_before.big_blind.max(1) as f32;
    let target_bb = target as f32 / bb;
    let val_thr = (0.70 + 0.19 * (target_bb / 100.0).clamp(0.0, 1.0)).clamp(0.70, 0.90);
    let bluff_w = (0.30 - 0.08 * (target_bb / 150.0).clamp(0.0, 1.0)).clamp(0.18, 0.30);
    let safety_prior = 0.06f32;
    // When target approaches jam_to on a node that has an explicit jam branch, blend smoothly into
    // class_jam so 199.99BB -> 200BB has ZERO posterior jump!
    let rem_frac = (jam_to.saturating_sub(target) as f32) / (jam_to.max(1) as f32);
    let near_jam_obs_w = if has_jam {
        1.0 - smooth_step(rem_frac, 0.06, 0.06)
    } else {
        0.0
    };

    for ci in 0..169 {
        let hand = crate::preflop_solver::class169_from_index(ci);
        let s = hand.hunl_strength();
        let bluff = hand.polar_bluff_affinity();
        let l_val = smooth_step(s, val_thr, 0.045);
        let l_bluff = bluff * bluff_w * (1.0 - 0.5 * l_val);
        let l_polar = (0.94 * (l_val + l_bluff).clamp(0.0, 1.0) + safety_prior).clamp(0.0, 1.0);
        let base_est = (1.0 - polar_w) * class_raw[ci] + polar_w * l_polar;
        out[ci] = (1.0 - near_jam_obs_w) * base_est + near_jam_obs_w * class_jam[ci];
    }
    out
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
        // 200BB HU GTO: SB opens ~85% to 2.25bb (225 chips) and folds bottom ~15% (no limp-fold leak).
        let open_to = state.clamp_action(HunlAction::BetTo((2.25 * bb).round() as u32));
        let p_raise = smooth_step(s, 0.195, 0.055).clamp(0.0, 1.0);
        let p_fold = (1.0 - p_raise).max(0.0);
        return PreflopDecision::normalize(vec![
            (open_to, p_raise),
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

    // Continuous near-all-in commitment geometry (eliminates 199.99BB vs 200BB cliff &
    // deep-stack playability inflation when residual stack behind call approaches 0!).
    let call_amt_u32 = to_call.min(state.stack(actor));
    let call_amt_f = call_amt_u32 as f32;
    let rem_after_call = state.stack(actor).saturating_sub(call_amt_u32) as f32;
    let final_pot_f = (state.pot.saturating_add(call_amt_u32)).max(1) as f32;
    let residual_spr = rem_after_call / final_pot_f;
    let pot_odds = (call_amt_f / final_pot_f).clamp(0.05, 0.50);
    let c_bb = call_amt_f / bb;
    let base_jam_thr = (0.45 + pot_odds * 0.65).clamp(0.45, 0.82);
    let jam_threshold = base_jam_thr.max((0.72 + 0.165 * (c_bb / 100.0).clamp(0.0, 1.0)).min(0.885));
    let p_jam_call = smooth_step(s, jam_threshold, 0.025);
    // Smooth playability scaling: vanishes cleanly as residual_spr -> 0
    let playability_scale = (residual_spr / (residual_spr + 1.5)).clamp(0.0, 1.0);
    // Smooth near-jam blend weight: 0 for normal <= 8BB bets, -> 1.0 continuously as residual_spr -> 0
    let near_jam_blend =
        ((c_bb - 8.0) / 12.0).clamp(0.0, 1.0) * (1.0 / (1.0 + residual_spr * 1.5)).clamp(0.0, 1.0);

    // 3. Facing an All-In (cannot raise further)
    let opp_is_all_in = state.stack(opp) == 0 || state.stack(actor) <= to_call;
    if opp_is_all_in {
        return PreflopDecision::normalize(vec![
            (HunlAction::Call, p_jam_call),
            (HunlAction::Fold, 1.0 - p_jam_call),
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
                // BB vs SB Open: defend ~82% vs 2bb min-raise (3:1 pot odds at 200BB), ~76% vs 2.5bb,
                // tightening smoothly against larger opens.
                let size_delta = (raise_bb - 2.5).clamp(-0.6, 8.0);
                let size_penalty = if size_delta < 0.0 {
                    size_delta * 0.095
                } else {
                    (size_delta * 0.065).min(0.38)
                };
                let defend_cutoff = (0.245 + size_penalty).clamp(0.15, 0.72);
                let p_defend_deep = smooth_step(s, defend_cutoff, 0.065);
                let p_defend = (1.0 - near_jam_blend) * p_defend_deep + near_jam_blend * p_jam_call;

                // 3-bet size: ~4.0x open (e.g. 200 -> 800, 250 -> 1000) out of position at 200BB
                let three_bet_target = ((opp_commit as f32 * 4.0).round() as u32)
                    .max(min_raise)
                    .min(max_to);
                let three_bet_action = state.clamp_action(HunlAction::BetTo(three_bet_target));

                // Linear + polarized 3-bet (~19-22% overall vs 2-2.5bb open), smoothly suppressed near all-in
                let p_val_3b = smooth_step(s, 0.67 + size_penalty.max(0.0) * 0.35, 0.055);
                let p_bluff_3b = if s > defend_cutoff && s < 0.66 {
                    bluff * 0.65 * (1.0 - size_penalty.max(0.0)) * playability_scale
                } else {
                    0.0
                };
                let p_3bet = (p_defend * (p_val_3b + p_bluff_3b) * (1.0 - near_jam_blend * 0.9))
                    .clamp(0.0, p_defend);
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
                let p_defend_deep = smooth_step(s, defend_cutoff, 0.07);
                let p_defend = (1.0 - near_jam_blend) * p_defend_deep + near_jam_blend * p_jam_call;
                let reraise_to = ((opp_commit as f32 * 3.0).round() as u32)
                    .max(min_raise)
                    .min(max_to);
                let p_reraise = p_defend * smooth_step(s, 0.85, 0.05) * (1.0 - near_jam_blend * 0.9);
                PreflopDecision::normalize(vec![
                    (state.clamp_action(HunlAction::BetTo(reraise_to)), p_reraise),
                    (HunlAction::Call, (p_defend - p_reraise).max(0.0)),
                    (HunlAction::Fold, (1.0 - p_defend).max(0.0)),
                ])
            }
        }
        // Facing 3-bet (usually SB IP facing BB's 3-bet ~6-12bb)
        2 => {
            // 200BB IP vs 3-bet: defend wide in position against small 6bb/7.5bb 3-bets
            // (~70-72% vs 6bb, ~65-67% vs 7.5bb, ~57-59% vs 10bb) with suited connectors,
            // pairs, and playable broadways/aces while cleanly folding dominated offsuit trash
            // (K2o-K7o, Q2o-Q7o, J2o-J7o).
            let s3_raw = hand.hunl_3bp_strength();
            let s3 = s + playability_scale * (s3_raw - s);
            let size_delta = (raise_bb - 8.0).clamp(-4.0, 16.0);
            let size_penalty = if size_delta < 0.0 {
                (size_delta * 0.044).clamp(-0.11, 0.0)
            } else {
                (size_delta * 0.030).clamp(0.0, 0.30)
            };
            let ip_bonus = if actor == Seat::Sb { -0.055 * playability_scale } else { 0.0 };
            let defend_cutoff = (0.315 + size_penalty + ip_bonus + (0.60 - mdf).max(0.0) * 0.22)
                .clamp(0.20, 0.84);
            let p_defend_deep = smooth_step(s3, defend_cutoff, 0.045);
            let p_defend = (1.0 - near_jam_blend) * p_defend_deep + near_jam_blend * p_jam_call;

            // 4-bet size ~2.5x 3-bet, smoothly transitioning into all-in across 38%..52% of stack
            // (eliminates the 35.99BB -> 36.00BB 110BB sizing cliff!).
            let raw_4bet = (opp_commit as f32 * 2.5).round() as u32;
            let non_jam_4bet = raw_4bet.max(min_raise).min(max_to);
            let raw_frac = raw_4bet as f32 / max_to.max(1) as f32;
            let jam_mix = smooth_step(raw_frac, 0.45, 0.07);
            // CRITICAL (200BB UNCAPPED IP 3-BET CALLING RANGE):
            // Never 4-bet 100% of AA-88 / AK / AQ / KQs! Keep >=22% Call on AA/KK/AKs
            // and 35-85% Call on QQ-88/AKo/AQo/KQs, balanced with ~13-15% total 4-bet
            // frequency via polarized suited wheel aces / suited kings / blocker bluffs.
            let p_val_4b = 0.74 * smooth_step(s, 0.855 + size_penalty.max(0.0) * 0.15, 0.085);
            // Keep 4-bet bluffs disciplined & predominantly suited (wheel aces / suited kings) so
            // our 4-bet range stays ~55% value / ~45% bluffs and cannot be auto-exploited by 5-bets!
            let suited_bluff_mult = if hand.suited { 0.42 } else { 0.14 };
            let p_bluff_4b = if s3 > defend_cutoff && s < 0.86 {
                bluff * suited_bluff_mult * (1.0 - size_penalty.max(0.0) * 0.8).clamp(0.35, 1.0)
            } else {
                0.0
            };
            let p_4bet = (p_defend * (p_val_4b + p_bluff_4b) * (1.0 - near_jam_blend * 0.9))
                .clamp(0.0, p_defend * 0.76);
            let p_call = (p_defend - p_4bet).max(0.0);
            let p_fold = (1.0 - p_defend).max(0.0);
            PreflopDecision::normalize(vec![
                (state.clamp_action(HunlAction::BetTo(non_jam_4bet)), p_4bet * (1.0 - jam_mix)),
                (state.clamp_action(HunlAction::BetTo(max_to)), p_4bet * jam_mix),
                (HunlAction::Call, p_call),
                (HunlAction::Fold, p_fold),
            ])
        }
        // Facing 4-bet (~18-35bb): defend ~55-60% of 3-bet range (MDF-calibrated so light 4-bet
        // bluffs like Kd3s/J8o cannot auto-profit, while folding dominated 3-bet bluffs cleanly).
        3 => {
            let s3_raw = hand.hunl_3bp_strength();
            let s3 = s + playability_scale * (s3_raw - s);
            let size_penalty = ((raise_bb - 22.0) * 0.006).clamp(-0.06, 0.18);
            let ip_bonus = if actor == Seat::Sb { -0.03 * playability_scale } else { 0.0 };
            let defend_cutoff = (0.785 + size_penalty + ip_bonus + (0.62 - mdf).max(0.0) * 0.18)
                .clamp(0.68, 0.88);
            let p_defend_deep = smooth_step(s3.max(s * 0.95), defend_cutoff, 0.04);
            let p_defend = (1.0 - near_jam_blend) * p_defend_deep + near_jam_blend * p_jam_call;

            // 5-bet sizing at 200BB: ~2.3x smoothly blending to jam across 35%..49% of stack
            let raw_5bet = (opp_commit as f32 * 2.3).round() as u32;
            let non_jam_5bet = raw_5bet.max(min_raise).min(max_to);
            let raw_frac = raw_5bet as f32 / max_to.max(1) as f32;
            let jam_mix = smooth_step(raw_frac, 0.42, 0.07);
            let p_val_5b = 0.78 * smooth_step(s, 0.925, 0.035);
            let p_bluff_5b = if hand.suited && hand.high == Rank::Ace.index() as u8 && hand.low <= Rank::Five.index() as u8 {
                0.35 * playability_scale
            } else {
                0.0
            };
            let p_5bet = (p_defend * (p_val_5b + p_bluff_5b) * (1.0 - near_jam_blend))
                .clamp(0.0, p_defend * 0.80);
            let p_call = (p_defend - p_5bet).max(0.0);
            let p_fold = (1.0 - p_defend).max(0.0);
            PreflopDecision::normalize(vec![
                (state.clamp_action(HunlAction::BetTo(non_jam_5bet)), p_5bet * (1.0 - jam_mix)),
                (state.clamp_action(HunlAction::BetTo(max_to)), p_5bet * jam_mix),
                (HunlAction::Call, p_call),
                (HunlAction::Fold, p_fold),
            ])
        }
        // Facing 5-bet+ (~45-80bb): apply exact residual_spr playability decay & near_jam_blend
        // so QJs/KJs/ATs have ZERO 199.99BB vs 200BB cliff!
        _ => {
            let s3_raw = hand.hunl_3bp_strength();
            let s3 = s + playability_scale * (s3_raw - s);
            let size_penalty = ((raise_bb - 50.0) * 0.002).clamp(-0.05, 0.12);
            let defend_cutoff = (0.775 + size_penalty).clamp(0.73, 0.90);
            let p_deep = smooth_step(s3.max(s), defend_cutoff, 0.035);
            let p_defend = (1.0 - near_jam_blend) * p_deep + near_jam_blend * p_jam_call;
            let p_jam = p_defend * smooth_step(s, 0.955, 0.02) * (1.0 - near_jam_blend);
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

    #[test]
    fn sb_vs_3bet_folds_dominated_offsuit_rags_and_defends_suited_connectors() {
        let mut state = HunlState::new_slumbot_hand();
        state.apply_action(HunlAction::BetTo(225)).unwrap();
        state.apply_action(HunlAction::BetTo(750)).unwrap();
        for &(a, b) in &[("Js", "5h"), ("Qc", "4s"), ("Kh", "2s"), ("Jd", "3c")] {
            let d = preflop_strategy(&state, Card::from_str(a).unwrap(), Card::from_str(b).unwrap());
            assert!(
                d.prob_of(HunlAction::Fold) > 0.90,
                "{a}{b} should fold vs 7.5bb 3-bet at 200BB: {d:?}"
            );
        }
        for &(a, b) in &[("6s", "5s"), ("7h", "6h"), ("As", "5s"), ("Ah", "Ad"), ("7s", "7d")] {
            let d = preflop_strategy(&state, Card::from_str(a).unwrap(), Card::from_str(b).unwrap());
            assert!(
                d.prob_of(HunlAction::Fold) < 0.15,
                "{a}{b} should defend vs 7.5bb 3-bet at 200BB: {d:?}"
            );
        }
        // Uncapped 200BB IP 3-bet calling range: AA-88, AKs, AKo, KQs must retain significant Call weight!
        for &(a, b) in &[("Ah", "Ad"), ("Ks", "Kd"), ("Qs", "Qd"), ("Jh", "Jd"), ("Ts", "Td"), ("As", "Ks"), ("Ah", "Kd"), ("Ks", "Qs")] {
            let d = preflop_strategy(&state, Card::from_str(a).unwrap(), Card::from_str(b).unwrap());
            assert!(
                d.prob_of(HunlAction::Call) >= 0.20,
                "{a}{b} must retain >=20% Call vs 7.5bb 3-bet to keep IP calling range uncapped: {d:?}"
            );
        }
    }

    #[test]
    fn preflop_near_jam_has_no_199_99bb_cliff() {
        let deck = Card::deck();
        let defend_rate_vs_open = |open_to: u32| -> f32 {
            let mut st = HunlState::new_slumbot_hand();
            st.apply_action(HunlAction::BetTo(open_to)).unwrap();
            let mut def = 0.0f32;
            let mut tot = 0.0f32;
            for i in 0..deck.len() {
                for j in i + 1..deck.len() {
                    let d = preflop_strategy(&st, deck[i], deck[j]);
                    def += 1.0 - d.prob_of(HunlAction::Fold);
                    tot += 1.0;
                }
            }
            def / tot
        };
        let d_250 = defend_rate_vs_open(250);
        let d_1000 = defend_rate_vs_open(1000);
        let d_5000 = defend_rate_vs_open(5000);
        let d_15000 = defend_rate_vs_open(15000);
        let d_19999 = defend_rate_vs_open(19999);
        let d_20000 = defend_rate_vs_open(20000);
        assert!(d_250 > d_1000 && d_1000 > d_5000 && d_5000 > d_15000 && d_15000 >= d_19999);
        assert!(
            (d_19999 - d_20000).abs() < 0.002,
            "199.99BB cliff detected! d_19999={d_19999:.4} vs d_20000={d_20000:.4}"
        );
        // Also verify BB 199.99BB 3-bet vs 2.5BB open has NO suited-connector playability cliff!
        let mut st_3b_near = HunlState::new_slumbot_hand();
        st_3b_near.apply_action(HunlAction::BetTo(250)).unwrap();
        st_3b_near.apply_action(HunlAction::BetTo(19999)).unwrap();
        let d_65s = preflop_strategy(&st_3b_near, Card::from_str("6s").unwrap(), Card::from_str("5s").unwrap());
        assert!(
            d_65s.prob_of(HunlAction::Fold) > 0.99,
            "65s must fold vs 199.99BB near-jam 3-bet: {d_65s:?}"
        );

        // Astra Round-2 Test P1: Verify 5-bet+ near-jam has NO cliff for KJs/QJs/ATs!
        for &(a, b) in &[("Ks", "Js"), ("Qs", "Js"), ("As", "Ts")] {
            let mut st_19999 = HunlState::new_slumbot_hand();
            for &act in &[
                HunlAction::BetTo(225),
                HunlAction::BetTo(1400),
                HunlAction::BetTo(3500),
                HunlAction::BetTo(19999),
            ] {
                st_19999.apply_action(act).unwrap();
            }
            let mut st_20000 = HunlState::new_slumbot_hand();
            for &act in &[
                HunlAction::BetTo(225),
                HunlAction::BetTo(1400),
                HunlAction::BetTo(3500),
                HunlAction::BetTo(20000),
            ] {
                st_20000.apply_action(act).unwrap();
            }
            let d1 = preflop_strategy(&st_19999, Card::from_str(a).unwrap(), Card::from_str(b).unwrap());
            let d2 = preflop_strategy(&st_20000, Card::from_str(a).unwrap(), Card::from_str(b).unwrap());
            let diff = ((1.0 - d1.prob_of(HunlAction::Fold)) - (1.0 - d2.prob_of(HunlAction::Fold))).abs();
            assert!(
                diff < 0.01,
                "5-bet near-jam cliff on {a}{b}! vs19999={d1:?} vs20000={d2:?}"
            );
        }

        // Astra Round-2 Test P1: Verify 35.99BB -> 36.00BB 4-bet sizing has NO 110BB jump!
        let exp_commit = |bet_to: u32| -> f32 {
            let mut st = HunlState::new_slumbot_hand();
            st.apply_action(HunlAction::BetTo(225)).unwrap();
            st.apply_action(HunlAction::BetTo(bet_to)).unwrap();
            let d = preflop_strategy(&st, Card::from_str("As").unwrap(), Card::from_str("Ah").unwrap());
            d.actions
                .iter()
                .map(|&(a, p)| match a {
                    HunlAction::BetTo(x) => p * x as f32,
                    HunlAction::Call => p * bet_to as f32,
                    _ => 0.0,
                })
                .sum()
        };
        let c_3599 = exp_commit(3599);
        let c_3600 = exp_commit(3600);
        assert!(
            (c_3600 - c_3599).abs() < 50.0,
            "35.99BB -> 36.00BB sizing cliff detected! c_3599={c_3599:.1}, c_3600={c_3600:.1}"
        );
    }

    #[test]
    fn preflop_giant_size_likelihood_diverges_from_normal_open() {
        let st = HunlState::new_slumbot_hand();
        let l_225 = preflop_observation_likelihood_169(&st, "", HunlAction::BetTo(225), None);
        let l_12000 = preflop_observation_likelihood_169(&st, "", HunlAction::BetTo(12000), None);
        let aa = crate::preflop_solver::class169_from_cards(
            Card::from_str("As").unwrap(),
            Card::from_str("Ah").unwrap(),
        );
        let trash_76s = crate::preflop_solver::class169_from_cards(
            Card::from_str("7s").unwrap(),
            Card::from_str("6s").unwrap(),
        );
        // Normal open has 76s ~ 1.0; giant 120BB open must put much higher likelihood on AA than 76s!
        assert!(l_225[trash_76s] > 0.80);
        assert!(
            l_12000[aa] > l_12000[trash_76s] * 2.5,
            "giant 120BB open must sharply prefer AA over 76s: AA={} 76s={}",
            l_12000[aa],
            l_12000[trash_76s]
        );
    }

    #[test]
    fn preflop_giant_5bet_likelihood_continuity_57_5bb_to_200bb() {
        // Astra Round-3 B2 regression test: facing a giant 5-bet (57.5BB -> 199.99BB -> 200BB),
        // `preflop_observation_likelihood_169` must smoothly separate non-jam vs jam classes with
        // ZERO discontinuity at 199.99BB -> 200.00BB and strong AA >> 76s preference throughout.
        let mut st = HunlState::new_slumbot_hand();
        for &act in &[
            HunlAction::BetTo(225),
            HunlAction::BetTo(1000),
            HunlAction::BetTo(2600),
        ] {
            st.apply_action(act).unwrap();
        }
        let aa = crate::preflop_solver::class169_from_cards(
            Card::from_str("As").unwrap(),
            Card::from_str("Ah").unwrap(),
        );
        let trash_76s = crate::preflop_solver::class169_from_cards(
            Card::from_str("7s").unwrap(),
            Card::from_str("6s").unwrap(),
        );
        let l_5750 = preflop_observation_likelihood_169(&st, "b225b1000b2600", HunlAction::BetTo(5750), None);
        let l_12000 = preflop_observation_likelihood_169(&st, "b225b1000b2600", HunlAction::BetTo(12000), None);
        let l_19999 = preflop_observation_likelihood_169(&st, "b225b1000b2600", HunlAction::BetTo(19999), None);
        let l_20000 = preflop_observation_likelihood_169(&st, "b225b1000b2600", HunlAction::BetTo(20000), None);

        for (sz, l) in [(5750, &l_5750), (12000, &l_12000), (19999, &l_19999), (20000, &l_20000)] {
            assert!(
                l[aa] > l[trash_76s] * 4.0,
                "5-bet to {sz} must strongly favor AA over 76s: AA={} 76s={}",
                l[aa],
                l[trash_76s]
            );
        }
        let max_cliff = (0..169)
            .map(|c| (l_19999[c] - l_20000[c]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_cliff < 0.02,
            "199.99BB -> 200BB giant 5-bet observation likelihood cliff detected: max_diff={max_cliff:.4}"
        );
    }
}
