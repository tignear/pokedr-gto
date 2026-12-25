use crate::preflop::preflop_strategy;
use crate::preflop_solver::{NUM_CLASSES_169, PreflopBlueprint, class169_from_cards};
use crate::state::{HunlAction, HunlState, Seat};
use pokedr_core::{Board, Card, ComboWeight, RangeSpec};

pub const NUM_PRIVATE_COMBOS: usize = 1326;

/// Canonical ordered list of all 1326 two-card combinations `(first, second)` with `first.index() < second.index()`.
pub fn all_1326_combos() -> Vec<(Card, Card)> {
    let deck = Card::deck();
    let mut combos = Vec::with_capacity(NUM_PRIVATE_COMBOS);
    for i in 0..deck.len() {
        for j in i + 1..deck.len() {
            combos.push((deck[i], deck[j]));
        }
    }
    combos
}

/// Map a pair of distinct cards to its canonical index in `0..1326`.
pub fn combo_index_1326(a: Card, b: Card) -> Option<usize> {
    let ia = a.index();
    let ib = b.index();
    if ia == ib {
        return None;
    }
    let (lo, hi) = if ia < ib { (ia, ib) } else { (ib, ia) };
    // Sum_{k=0}^{lo-1} (51 - k) + (hi - lo - 1)
    let offset = lo * (103 - lo) / 2;
    Some(offset + (hi - lo - 1))
}

/// Tracks both players' probability distributions (unnormalized reach weights) over all 1326 private combos.
#[derive(Debug, Clone)]
pub struct BeliefState {
    pub combos: Vec<(Card, Card)>,
    pub sb_weights: Vec<f32>,
    pub bb_weights: Vec<f32>,
}

impl BeliefState {
    pub fn uniform() -> Self {
        Self {
            combos: all_1326_combos(),
            sb_weights: vec![1.0; NUM_PRIVATE_COMBOS],
            bb_weights: vec![1.0; NUM_PRIVATE_COMBOS],
        }
    }

    pub fn weights(&self, seat: Seat) -> &[f32] {
        match seat {
            Seat::Sb => &self.sb_weights,
            Seat::Bb => &self.bb_weights,
        }
    }

    pub fn weights_mut(&mut self, seat: Seat) -> &mut [f32] {
        match seat {
            Seat::Sb => &mut self.sb_weights,
            Seat::Bb => &mut self.bb_weights,
        }
    }

    pub fn remove_board_conflicts(&mut self, board: &Board) {
        for (idx, &(c1, c2)) in self.combos.iter().enumerate() {
            if board.contains(c1) || board.contains(c2) {
                self.sb_weights[idx] = 0.0;
                self.bb_weights[idx] = 0.0;
            }
        }
    }

    /// Update the acting seat's belief after observing a preflop action using the heuristic strategy.
    pub fn update_preflop_action(&mut self, state_before: &HunlState, action: HunlAction) {
        self.update_preflop_action_with_blueprint(state_before, "", action, None);
    }

    /// Update the acting seat's belief after observing a preflop action, using the solved
    /// equilibrium `PreflopBlueprint` when provided (caching per-169-class probabilities).
    pub fn update_preflop_action_with_blueprint(
        &mut self,
        state_before: &HunlState,
        preflop_action_str: &str,
        action: HunlAction,
        blueprint: Option<&PreflopBlueprint>,
    ) {
        let actor = state_before.to_act;
        let weights = match actor {
            Seat::Sb => &mut self.sb_weights,
            Seat::Bb => &mut self.bb_weights,
        };
        let backup = weights.to_vec();

        // Compute probability once per canonical 169 class (8x faster than per-1326 combo).
        let mut class_prob = [-1.0f32; NUM_CLASSES_169];
        let mut total = 0.0f32;
        for (idx, &(c1, c2)) in self.combos.iter().enumerate() {
            if weights[idx] <= 0.0 {
                continue;
            }
            let c_idx = class169_from_cards(c1, c2);
            let p = if class_prob[c_idx] >= 0.0 {
                class_prob[c_idx]
            } else {
                let decision = blueprint
                    .and_then(|bp| bp.strategy_for_state_class(state_before, preflop_action_str, c_idx))
                    .unwrap_or_else(|| preflop_strategy(state_before, c1, c2));
                let prob = decision.prob_of(action);
                class_prob[c_idx] = prob;
                prob
            };
            // Mix small epsilon so surprising off-policy opponent lines never collapse range to zero.
            weights[idx] *= p.max(0.01);
            total += weights[idx];
        }
        if total <= 1e-6 {
            weights.copy_from_slice(&backup);
        } else {
            normalize_max_one(weights);
        }
    }

    /// Update the acting seat's belief using explicit per-combo action probabilities for a subset of combos.
    ///
    /// Unseen combos belonging to a solved 169-hand class inherit that class's mean solved action
    /// probability; combos from pruned classes decay by `smoothing_floor` (never staying at 1.0).
    pub fn update_with_combo_probs(
        &mut self,
        seat: Seat,
        combo_weights: &[ComboWeight],
        action_probs: &[f32],
        smoothing_floor: f32,
    ) {
        let weights = match seat {
            Seat::Sb => &mut self.sb_weights,
            Seat::Bb => &mut self.bb_weights,
        };
        let backup = weights.to_vec();
        let floor = smoothing_floor.clamp(0.0, 0.2);

        let mut seen = [false; NUM_PRIVATE_COMBOS];
        let mut class_prob_sum = [0.0f32; NUM_CLASSES_169];
        let mut class_count = [0u32; NUM_CLASSES_169];
        let mut total = 0.0f32;

        for (cw, &prob) in combo_weights.iter().zip(action_probs) {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let c_idx = class169_from_cards(cw.first, cw.second);
                class_prob_sum[c_idx] += prob;
                class_count[c_idx] += 1;
                seen[idx] = true;
                if weights[idx] > 0.0 {
                    weights[idx] *= prob.max(floor);
                    total += weights[idx];
                }
            }
        }

        for (idx, &(c1, c2)) in self.combos.iter().enumerate() {
            if seen[idx] || weights[idx] <= 0.0 {
                continue;
            }
            let c_idx = class169_from_cards(c1, c2);
            let mult = if class_count[c_idx] > 0 {
                (class_prob_sum[c_idx] / class_count[c_idx] as f32).max(floor)
            } else {
                floor
            };
            weights[idx] *= mult;
            total += weights[idx];
        }

        if total <= 1e-6 {
            weights.copy_from_slice(&backup);
        } else {
            normalize_max_one(weights);
        }
    }

    /// Convert a seat's belief to a `RangeSpec`, filtering board conflicts and pruning negligible weights
    /// while optionally capping to `max_combos` via 169-class stratified selection (preserving exact
    /// per-class probability mass and zero rank bias, and always keeping `must_include`).
    pub fn to_range_spec(
        &self,
        seat: Seat,
        board: &Board,
        min_relative_weight: f32,
        max_combos: Option<usize>,
        must_include: Option<(Card, Card)>,
    ) -> RangeSpec {
        let weights = self.weights(seat);
        let must_idx = must_include.and_then(|(a, b)| combo_index_1326(a, b));
        let mut live: Vec<(usize, Card, Card, f32, usize)> = self
            .combos
            .iter()
            .enumerate()
            .filter_map(|(idx, &(c1, c2))| {
                if board.contains(c1) || board.contains(c2) {
                    return None;
                }
                let w = weights[idx];
                if w > 0.0 || Some(idx) == must_idx {
                    Some((idx, c1, c2, w, class169_from_cards(c1, c2)))
                } else {
                    None
                }
            })
            .collect();

        let max_w = live.iter().map(|x| x.3).fold(0.0f32, f32::max);
        if max_w <= 0.0 {
            // Fallback to uniform live range if completely empty.
            return RangeSpec::full_deck_uniform().without_board_conflicts(board);
        }
        let cutoff = max_w * min_relative_weight;
        live.retain(|x| x.3 >= cutoff || Some(x.0) == must_idx);

        if let Some(cap) = max_combos {
            if live.len() > cap {
                let mut class_total_w = [0.0f32; NUM_CLASSES_169];
                for &(_, _, _, w, c_idx) in &live {
                    class_total_w[c_idx] += w;
                }

                // Deterministic hash for rank-unbiased tie breaking across identical weights.
                let det_hash = |idx: usize| -> u64 {
                    let mut z = (idx as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^ (z >> 31)
                };

                // First sort within each 169-class (must_include first, highest weight first, hashed suit order)
                live.sort_by(|a, b| {
                    a.4.cmp(&b.4)
                        .then_with(|| (Some(b.0) == must_idx).cmp(&(Some(a.0) == must_idx)))
                        .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| det_hash(a.0).cmp(&det_hash(b.0)))
                });

                // Assign round-robin rank within each 169-class so EVERY active hand class (AA..32o)
                // gets represented before any class gets a 2nd/3rd combo.
                let mut class_seen = [0u16; NUM_CLASSES_169];
                let mut stratified: Vec<(usize, Card, Card, f32, usize, u16)> =
                    Vec::with_capacity(live.len());
                for (idx, c1, c2, w, c_idx) in live {
                    let r = class_seen[c_idx];
                    class_seen[c_idx] += 1;
                    stratified.push((idx, c1, c2, w, c_idx, r));
                }

                stratified.sort_by(|a, b| {
                    (Some(b.0) == must_idx)
                        .cmp(&(Some(a.0) == must_idx))
                        .then_with(|| a.5.cmp(&b.5))
                        .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| det_hash(a.0).cmp(&det_hash(b.0)))
                });
                stratified.truncate(cap);

                // Preserve exact per-class probability mass across kept combos.
                let mut class_kept_w = [0.0f32; NUM_CLASSES_169];
                for &(_, _, _, w, c_idx, _) in &stratified {
                    class_kept_w[c_idx] += w;
                }
                live = stratified
                    .into_iter()
                    .map(|(idx, c1, c2, w, c_idx, _)| {
                        let scale = if class_kept_w[c_idx] > 1e-9 && class_total_w[c_idx] > 0.0 {
                            (class_total_w[c_idx] / class_kept_w[c_idx]).clamp(1.0, 12.0)
                        } else {
                            1.0
                        };
                        (idx, c1, c2, w * scale, c_idx)
                    })
                    .collect();
            }
        }
        // Keep canonical index order for deterministic solver layouts.
        live.sort_by_key(|x| x.0);
        let combos: Vec<ComboWeight> = live
            .into_iter()
            .map(|(idx, first, second, w, _)| ComboWeight {
                first,
                second,
                weight: if Some(idx) == must_idx {
                    w.max(max_w * 0.05).max(1e-3)
                } else {
                    w
                },
            })
            .collect();
        RangeSpec::new(combos).expect("filtered belief combos are valid")
    }
}

fn normalize_max_one(weights: &mut [f32]) {
    let max_w = weights.iter().copied().fold(0.0f32, f32::max);
    if max_w > 0.0 {
        let inv = 1.0 / max_w;
        for w in weights {
            *w *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn combo_index_roundtrips_all_1326_combos() {
        let all = all_1326_combos();
        assert_eq!(all.len(), NUM_PRIVATE_COMBOS);
        for (expected, &(a, b)) in all.iter().enumerate() {
            assert_eq!(combo_index_1326(a, b), Some(expected));
            assert_eq!(combo_index_1326(b, a), Some(expected));
        }
    }

    #[test]
    fn belief_update_preserves_hero_combo_and_filters_board() {
        let mut belief = BeliefState::uniform();
        let state = HunlState::new_slumbot_hand();
        belief.update_preflop_action(&state, HunlAction::BetTo(250));
        let board = Board::from_str("As7h2c").unwrap();
        let hero = (
            Card::from_str("7c").unwrap(),
            Card::from_str("2d").unwrap(),
        );
        let range = belief.to_range_spec(Seat::Sb, &board, 0.05, Some(200), Some(hero));
        assert!(range.combos().len() <= 200);
        assert!(
            range
                .combos()
                .iter()
                .any(|c| (c.first == hero.0 && c.second == hero.1)
                    || (c.first == hero.1 && c.second == hero.0))
        );
        // Stratified capping must preserve high pairs (AA/KK) rather than truncating to low cards!
        assert!(
            range
                .combos()
                .iter()
                .any(|c| c.first.rank == pokedr_core::Rank::Ace && c.second.rank == pokedr_core::Rank::Ace),
            "stratified cap must keep AA combos"
        );
        assert!(
            range
                .combos()
                .iter()
                .any(|c| c.first.rank == pokedr_core::Rank::King && c.second.rank == pokedr_core::Rank::King),
            "stratified cap must keep KK combos"
        );
    }

    #[test]
    fn update_with_combo_probs_does_not_invert_unseen_combos() {
        let mut belief = BeliefState::uniform();
        let board = Board::from_str("8d4d2c").unwrap();
        let sub = belief.to_range_spec(Seat::Bb, &board, 0.01, Some(220), None);
        // Suppose only combos containing an Ace bet with prob 0.8, all others bet with prob 0.05.
        let probs: Vec<f32> = sub
            .combos()
            .iter()
            .map(|cw| {
                if cw.first.rank == pokedr_core::Rank::Ace || cw.second.rank == pokedr_core::Rank::Ace {
                    0.8
                } else {
                    0.05
                }
            })
            .collect();
        belief.update_with_combo_probs(Seat::Bb, sub.combos(), &probs, 0.03);
        let aa_idx = combo_index_1326(
            Card::from_str("As").unwrap(),
            Card::from_str("Ah").unwrap(),
        )
        .unwrap();
        let trash_idx = combo_index_1326(
            Card::from_str("7h").unwrap(),
            Card::from_str("3s").unwrap(),
        )
        .unwrap();
        assert!(
            belief.bb_weights[aa_idx] > belief.bb_weights[trash_idx] * 5.0,
            "unseen trash combo must not invert above Ace combos: aa={} trash={}",
            belief.bb_weights[aa_idx],
            belief.bb_weights[trash_idx]
        );
    }
}
