use crate::preflop::preflop_strategy;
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

    /// Update the acting seat's belief after observing a preflop action using the preflop blueprint.
    pub fn update_preflop_action(&mut self, state_before: &HunlState, action: HunlAction) {
        let actor = state_before.to_act;
        let weights = match actor {
            Seat::Sb => &mut self.sb_weights,
            Seat::Bb => &mut self.bb_weights,
        };
        let backup = weights.to_vec();
        let mut total = 0.0f32;
        for (idx, &(c1, c2)) in self.combos.iter().enumerate() {
            if weights[idx] <= 0.0 {
                continue;
            }
            let decision = preflop_strategy(state_before, c1, c2);
            // Mix small epsilon so surprising off-policy opponent lines never collapse range to zero.
            let p = decision.prob_of(action);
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
    pub fn update_with_combo_probs(
        &mut self,
        seat: Seat,
        combo_weights: &[ComboWeight],
        action_probs: &[f32],
        smoothing_floor: f32,
    ) {
        let weights = self.weights_mut(seat);
        let backup = weights.to_vec();
        let mut total = 0.0f32;
        let floor = smoothing_floor.clamp(0.0, 0.2);
        for (cw, &prob) in combo_weights.iter().zip(action_probs) {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                if weights[idx] > 0.0 {
                    weights[idx] *= prob.max(floor);
                    total += weights[idx];
                }
            }
        }
        if total <= 1e-6 {
            weights.copy_from_slice(&backup);
        } else {
            normalize_max_one(weights);
        }
    }

    /// Convert a seat's belief to a `RangeSpec`, filtering board conflicts and pruning negligible weights
    /// while optionally capping to the top `max_combos` combos (always keeping `must_include` if provided).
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
        let mut live: Vec<(usize, Card, Card, f32)> = self
            .combos
            .iter()
            .enumerate()
            .filter_map(|(idx, &(c1, c2))| {
                if board.contains(c1) || board.contains(c2) {
                    return None;
                }
                let w = weights[idx];
                if w > 0.0 || Some(idx) == must_idx {
                    Some((idx, c1, c2, w))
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
                live.sort_by(|a, b| {
                    let a_must = Some(a.0) == must_idx;
                    let b_must = Some(b.0) == must_idx;
                    b_must
                        .cmp(&a_must)
                        .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
                });
                live.truncate(cap);
            }
        }
        // Keep canonical index order for deterministic solver layouts.
        live.sort_by_key(|x| x.0);
        let combos: Vec<ComboWeight> = live
            .into_iter()
            .map(|(idx, first, second, w)| ComboWeight {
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
    }
}
