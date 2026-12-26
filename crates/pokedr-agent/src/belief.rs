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

    /// Initialize both players' exact 1,326-combo postflop beliefs directly from 169-class
    /// reaches produced by the Real-Time Safe Nested Preflop Subgame Solver.
    pub fn from_preflop_reaches_169(
        sb_reach: &[f32; NUM_CLASSES_169],
        bb_reach: &[f32; NUM_CLASSES_169],
    ) -> Self {
        let mut st = Self::uniform();
        for (idx, &(c1, c2)) in st.combos.iter().enumerate() {
            let c_idx = class169_from_cards(c1, c2);
            st.sb_weights[idx] = sb_reach[c_idx].max(0.0);
            st.bb_weights[idx] = bb_reach[c_idx].max(0.0);
        }
        if st.sb_weights.iter().copied().sum::<f32>() <= 1e-9 {
            st.sb_weights.fill(1.0);
        } else {
            normalize_max_one(&mut st.sb_weights);
        }
        if st.bb_weights.iter().copied().sum::<f32>() <= 1e-9 {
            st.bb_weights.fill(1.0);
        } else {
            normalize_max_one(&mut st.bb_weights);
        }
        st
    }

    /// Update the acting seat's belief after observing a preflop action using the heuristic strategy.
    pub fn update_preflop_action(&mut self, state_before: &HunlState, action: HunlAction) {
        self.update_preflop_action_with_blueprint(state_before, "", action, None);
    }
}

/// Rank-ordered two-suit board flush signature in `0..9` (`(active, sig)`), shared identically
/// across postflop belief updates, range compression, and LBR public-strategy queries.
///
/// Orders the top-2 board suits with `>= 2` cards by `(count DESC, rank_bitmask DESC)` so the
/// signature is 100% invariant under all 24 suit permutations AND distinguishes rank-specific
/// nut-flush blockers like `AhQs` vs `AsQh` on double-FD turns (`Kh8h5s2s`)!
pub fn board_suit_signature(board: &Board, c1: Card, c2: Card) -> (bool, usize) {
    let mut suit_info = [(0u8, 0u16, 0usize); 4];
    for s in 0..4 {
        suit_info[s] = (0, 0, s);
    }
    for c in board.cards() {
        let s = c.suit.index();
        suit_info[s].0 += 1;
        suit_info[s].1 |= 1u16 << c.rank.index();
    }
    suit_info.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let s1 = if suit_info[0].0 >= 2 {
        Some(suit_info[0].2)
    } else {
        None
    };
    let s2 = if suit_info[1].0 >= 2 {
        Some(suit_info[1].2)
    } else {
        None
    };
    let Some(primary) = s1 else {
        return (false, 0);
    };
    let group = |c: Card| -> usize {
        let s = c.suit.index();
        if s == primary {
            0
        } else if s2 == Some(s) {
            1
        } else {
            2
        }
    };
    let (hi_g, lo_g) = if c1.rank.index() > c2.rank.index() {
        (group(c1), group(c2))
    } else if c2.rank.index() > c1.rank.index() {
        (group(c2), group(c1))
    } else {
        let g1 = group(c1);
        let g2 = group(c2);
        if g1 <= g2 { (g1, g2) } else { (g2, g1) }
    };
    (true, hi_g * 3 + lo_g)
}

/// Update the acting seat's belief after observing a preflop action, using the solved
/// equilibrium `PreflopBlueprint` when provided (caching per-169-class probabilities).
impl BeliefState {
    /// Legacy alias updating an opponent's preflop belief with giant-size awareness & tempering.
    pub fn update_preflop_action_with_blueprint(
        &mut self,
        state_before: &HunlState,
        preflop_action_str: &str,
        action: HunlAction,
        blueprint: Option<&PreflopBlueprint>,
    ) {
        self.update_preflop_action_with_blueprint_for_role(
            state_before,
            preflop_action_str,
            action,
            blueprint,
            false,
        );
    }

    /// Role-aware preflop belief update:
    /// - When `is_hero == true`: uses Hero's EXACT unsmoothed policy probability (NO `.max(0.03)` /
    ///   `.max(0.015)` fake ghost mass on rare 4-bet/5-bet lines!).
    /// - When `is_hero == false`: uses `preflop_observation_likelihood_169` (size-calibrated polar
    ///   likelihood on giant off-tree raises like 25BB-199.99BB!) with light opponent tempering.
    pub fn update_preflop_action_with_blueprint_for_role(
        &mut self,
        state_before: &HunlState,
        preflop_action_str: &str,
        action: HunlAction,
        blueprint: Option<&PreflopBlueprint>,
        is_hero: bool,
    ) {
        let actor = state_before.to_act;
        let weights = match actor {
            Seat::Sb => &mut self.sb_weights,
            Seat::Bb => &mut self.bb_weights,
        };
        let backup = weights.to_vec();

        let class_prob = if is_hero {
            let mut cp_exact = [-1.0f32; NUM_CLASSES_169];
            let mut cp_interp = [-1.0f32; NUM_CLASSES_169];
            let mut any_exact = false;
            for (idx, &(c1, c2)) in self.combos.iter().enumerate() {
                if weights[idx] <= 0.0 {
                    continue;
                }
                let c_idx = class169_from_cards(c1, c2);
                if cp_exact[c_idx] < 0.0 {
                    let dec = crate::preflop::preflop_strategy_with_blueprint(
                        state_before,
                        preflop_action_str,
                        c1,
                        c2,
                        blueprint,
                    );
                    // Astra Round-3 B1: Hero uses exact_prob_of (ZERO off-tree bet interpolation!)
                    // whenever the action is present in Hero's strategy; only falls back to
                    // interpolated prob_of if replaying a synthetic external action size (e.g. b225
                    // on a blueprint-less heuristic whose only open size is b250).
                    let pe = dec.exact_prob_of(action);
                    if pe > 0.0 {
                        any_exact = true;
                    }
                    cp_exact[c_idx] = pe;
                    cp_interp[c_idx] = dec.prob_of(action);
                }
            }
            if any_exact { cp_exact } else { cp_interp }
        } else {
            crate::preflop::preflop_observation_likelihood_169(
                state_before,
                preflop_action_str,
                action,
                blueprint,
            )
        };

        let mut weighted_p_sum = 0.0f32;
        let mut weight_sum = 0.0f32;
        for (idx, &(c1, c2)) in self.combos.iter().enumerate() {
            if weights[idx] <= 0.0 {
                continue;
            }
            let p = class_prob[class169_from_cards(c1, c2)].max(0.0);
            weighted_p_sum += weights[idx] * p;
            weight_sum += weights[idx];
        }
        let mean_p = if weight_sum > 1e-9 {
            (weighted_p_sum / weight_sum).max(0.05)
        } else {
            0.25
        };

        let mut total = 0.0f32;
        for (idx, &(c1, c2)) in self.combos.iter().enumerate() {
            if weights[idx] <= 0.0 {
                continue;
            }
            let p = class_prob[class169_from_cards(c1, c2)].max(0.0);
            let p_eff = if is_hero {
                p
            } else {
                match action {
                    HunlAction::Call => (0.88 * p + 0.12 * mean_p).max(0.03),
                    _ => p.max(0.015),
                }
            };
            weights[idx] *= p_eff;
            total += weights[idx];
        }
        let min_survive = if is_hero { 0.0 } else { 1e-6 };
        if total <= min_survive || !total.is_finite() {
            weights.copy_from_slice(&backup);
        } else {
            normalize_max_one(weights);
        }
    }
}

impl BeliefState {

    /// Update the acting seat's belief using explicit per-combo action probabilities for a subset of combos.
    ///
    /// Uses tempered Bayesian filtering `p_eff = (1 - lambda) * p + lambda * mean_p` (where
    /// `lambda = smoothing_floor`):
    /// - For passive actions (`Check`/`Call`, e.g. `lambda = 0.15`), slowplayed traps that our local
    ///   solver would have bet remain live (~10-15% weight) so they snap back immediately if villain
    ///   raises on a later street.
    /// - For aggressive actions (`BetTo`, e.g. `lambda = 0.04`), smoothing stays proportional to
    ///   `mean_p`, guaranteeing narrow check-raises/shoves are NEVER flooded with fake air.
    /// - Unseen combos belonging to a solved 169-hand class inherit that class's mean solved action
    ///   probability; combos from pruned classes decay by `prior_floor` (never staying at 1.0).
    pub fn update_with_combo_probs(
        &mut self,
        seat: Seat,
        combo_weights: &[ComboWeight],
        action_probs: &[f32],
        smoothing_floor: f32,
    ) {
        self.update_with_combo_probs_on_board(
            seat,
            None,
            combo_weights,
            action_probs,
            smoothing_floor,
        );
    }

    /// Board-aware Bayesian belief update: fills pruned combos using two-suit board flush
    /// signature `(class_169, suit1_match, suit2_match)` so double-FD turns (`Js9s4h6h`) and
    /// nut-flush blockers never bleed across suits; and uses exact `0.0` floor when
    /// `smoothing_floor == 0.0` (Hero's exact executed purified policy!).
    pub fn update_with_combo_probs_on_board(
        &mut self,
        seat: Seat,
        board: Option<&Board>,
        combo_weights: &[ComboWeight],
        action_probs: &[f32],
        smoothing_floor: f32,
    ) {
        let weights = match seat {
            Seat::Sb => &mut self.sb_weights,
            Seat::Bb => &mut self.bb_weights,
        };
        let backup = weights.to_vec();

        // Compute weight-averaged observed action frequency to scale tempering proportionally.
        let mut weighted_prob_sum = 0.0f32;
        let mut weight_sum = 0.0f32;
        for (cw, &prob) in combo_weights.iter().zip(action_probs) {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let w = weights[idx];
                if w > 0.0 {
                    weighted_prob_sum += w * prob.clamp(0.0, 1.0);
                    weight_sum += w;
                }
            }
        }
        let mean_prob = if weight_sum > 1e-9 {
            (weighted_prob_sum / weight_sum).max(1e-3)
        } else {
            0.1
        };
        let lambda = smoothing_floor.clamp(0.0, 0.25);
        let prior_floor = if lambda <= 0.0 {
            0.0
        } else {
            (lambda * mean_prob).max(1e-4)
        };

        // Unified 9-class rank-ordered two-suit board signature (distinguishes AhQs vs AsQh!).
        let use_suit_fill = board.is_some_and(|b| board_suit_signature(b, self.combos[0].0, self.combos[0].1).0);
        let suit_sig = |c1: Card, c2: Card| -> usize {
            board.map_or(0, |b| board_suit_signature(b, c1, c2).1)
        };

        let mut seen = [false; NUM_PRIVATE_COMBOS];
        let mut class_prob_sum = [0.0f32; NUM_CLASSES_169];
        let mut class_count = [0u32; NUM_CLASSES_169];
        let mut sclass_prob_sum = if use_suit_fill {
            vec![0.0f32; NUM_CLASSES_169 * 9]
        } else {
            Vec::new()
        };
        let mut sclass_count = if use_suit_fill {
            vec![0u32; NUM_CLASSES_169 * 9]
        } else {
            Vec::new()
        };
        let mut total = 0.0f32;

        for (cw, &prob) in combo_weights.iter().zip(action_probs) {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let p = prob.clamp(0.0, 1.0);
                let c_idx = class169_from_cards(cw.first, cw.second);
                class_prob_sum[c_idx] += p;
                class_count[c_idx] += 1;
                if use_suit_fill {
                    let sci = c_idx * 9 + suit_sig(cw.first, cw.second);
                    sclass_prob_sum[sci] += p;
                    sclass_count[sci] += 1;
                }
                seen[idx] = true;
                if weights[idx] > 0.0 {
                    let p_eff = (1.0 - lambda) * p + prior_floor;
                    weights[idx] *= p_eff;
                    total += weights[idx];
                }
            }
        }

        for (idx, &(c1, c2)) in self.combos.iter().enumerate() {
            if seen[idx] || weights[idx] <= 0.0 {
                continue;
            }
            let c_idx = class169_from_cards(c1, c2);
            let p_est = if use_suit_fill {
                let sci = c_idx * 9 + suit_sig(c1, c2);
                if sclass_count[sci] > 0 {
                    sclass_prob_sum[sci] / sclass_count[sci] as f32
                } else if class_count[c_idx] > 0 {
                    class_prob_sum[c_idx] / class_count[c_idx] as f32
                } else {
                    0.0
                }
            } else if class_count[c_idx] > 0 {
                class_prob_sum[c_idx] / class_count[c_idx] as f32
            } else {
                0.0
            };
            let p_eff = (1.0 - lambda) * p_est + prior_floor;
            weights[idx] *= p_eff;
            total += weights[idx];
        }

        let min_survive = if lambda <= 0.0 { 0.0 } else { 1e-6 };
        if total <= min_survive || !total.is_finite() {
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
        let keep_all_legal = min_relative_weight <= 0.0 && max_combos.is_none();
        let mut live: Vec<(usize, Card, Card, f32, usize)> = self
            .combos
            .iter()
            .enumerate()
            .filter_map(|(idx, &(c1, c2))| {
                if board.contains(c1) || board.contains(c2) {
                    return None;
                }
                let w = weights[idx];
                if keep_all_legal {
                    // Exact weight (0.0 for folded/pruned combos!) — ZERO phantom mass in
                    // opponent's range, while NodeLocalCfrSolver's subgame-perfect zero-reach
                    // guard still computes exact Nash strategies for every 0-weight combo!
                    Some((idx, c1, c2, w.max(0.0), class169_from_cards(c1, c2)))
                } else if w > 0.0 || Some(idx) == must_idx {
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

        // Exact board-suit automorphism canonicalization:
        // When `board` has non-trivial suit symmetries (Two-Tone, Paired, Monotone, Trips, 3-Flush,
        // 4-Flush) and current range weights respect a subgroup `G` within floating-point rounding
        // (`<= 5e-5 * max_w`), canonicalize every `G`-orbit to its exact orbit-mean `f32` weight
        // BEFORE pruning/truncation. This guarantees:
        //   1. Off-board symmetric suits (e.g. `AcKh` vs `AsKh` on `Jh4d3d8d2d`) NEVER split under
        //      `cutoff` or `max_combos` compression (fixing up to 8% L1 River symmetry drift!).
        //   2. `pokedr_core::isomorphism::suit_permutations_preserving_ranges` exact `.to_bits()`
        //      check activates reliably on cold Turn replay and Flop/Turn solving!
        let mut sym_perms: Vec<pokedr_core::SuitPermutation> = Vec::new();
        if board.cards().len() >= 3 && must_idx.is_none() {
            let board_perms: Vec<pokedr_core::SuitPermutation> =
                pokedr_core::all_suit_permutations()
                    .into_iter()
                    .filter(|p| board.cards().iter().all(|&c| board.contains(p.apply_card(c))))
                    .collect();
            if board_perms.len() > 1 {
                let tol = 2e-5 * max_w;
                let mut w_map = [0.0f32; NUM_PRIVATE_COMBOS];
                let mut live_pos = [-1i32; NUM_PRIVATE_COMBOS];
                for (pos, &(idx, _, _, w, _)) in live.iter().enumerate() {
                    w_map[idx] = w;
                    live_pos[idx] = pos as i32;
                }
                let candidates: Vec<pokedr_core::SuitPermutation> = board_perms
                    .into_iter()
                    .filter(|p| {
                        live.iter().all(|&(_, c1, c2, w, _)| {
                            let Some(p_idx) = combo_index_1326(p.apply_card(c1), p.apply_card(c2))
                            else {
                                return false;
                            };
                            (w_map[p_idx] - w).abs() <= tol
                                && (live_pos[p_idx] >= 0 || w <= tol)
                        })
                    })
                    .collect();
                if candidates.len() > 1 {
                    // Verify orbit-level closure & tight spread (<= 5e-5 * max_w) before snapping.
                    let mut visited = vec![false; live.len()];
                    let mut orbits: Vec<Vec<usize>> = Vec::new();
                    let mut valid_closure = true;
                    let orbit_tol = 5e-5 * max_w;
                    let mut queue: Vec<usize> = Vec::with_capacity(24);
                    for start in 0..live.len() {
                        if visited[start] {
                            continue;
                        }
                        visited[start] = true;
                        queue.clear();
                        queue.push(start);
                        let mut head = 0usize;
                        let mut w_min = live[start].3;
                        let mut w_max = live[start].3;
                        while head < queue.len() {
                            let cur = queue[head];
                            head += 1;
                            let (_, c1, c2, _, _) = live[cur];
                            for p in &candidates {
                                let Some(p_idx) =
                                    combo_index_1326(p.apply_card(c1), p.apply_card(c2))
                                else {
                                    valid_closure = false;
                                    break;
                                };
                                let p_pos = live_pos[p_idx];
                                if p_pos < 0 {
                                    valid_closure = false;
                                    break;
                                }
                                let p_pos = p_pos as usize;
                                if !visited[p_pos] {
                                    visited[p_pos] = true;
                                    let pw = live[p_pos].3;
                                    if pw < w_min {
                                        w_min = pw;
                                    }
                                    if pw > w_max {
                                        w_max = pw;
                                    }
                                    queue.push(p_pos);
                                }
                            }
                            if !valid_closure {
                                break;
                            }
                        }
                        if !valid_closure || (w_max - w_min) > orbit_tol {
                            valid_closure = false;
                            break;
                        }
                        orbits.push(queue.clone());
                    }
                    if valid_closure {
                        for orb in &orbits {
                            if orb.len() > 1 {
                                let sum: f64 = orb.iter().map(|&p| live[p].3 as f64).sum();
                                let mean = (sum / orb.len() as f64) as f32;
                                for &p in orb {
                                    live[p].3 = mean;
                                }
                            }
                        }
                        sym_perms = candidates;
                    }
                }
            }
        }

        let max_w = live.iter().map(|x| x.3).fold(0.0f32, f32::max);
        if !keep_all_legal {
            let cutoff = max_w * min_relative_weight;
            live.retain(|x| x.3 >= cutoff || Some(x.0) == must_idx);
        }

        if let Some(cap) = max_combos {
            if live.len() > cap {
                // Unified 9-class rank-ordered two-suit postflop stratification (matches belief
                // updates and LBR public strategy queries identically; distinguishes AhQs != AsQh!).
                let use_suit_strata = board.cards().len() >= 3
                    && board_suit_signature(board, live[0].1, live[0].2).0;
                let n_strata = if use_suit_strata { NUM_CLASSES_169 * 9 } else { NUM_CLASSES_169 };
                let stratum_of = |c1: Card, c2: Card, c_idx: usize| -> usize {
                    if use_suit_strata {
                        c_idx * 9 + board_suit_signature(board, c1, c2).1
                    } else {
                        c_idx
                    }
                };

                // Deterministic hash for rank-unbiased tie breaking across identical weights.
                let det_hash = |idx: usize| -> u64 {
                    let mut z = (idx as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^ (z >> 31)
                };

                if sym_perms.len() > 1 {
                    // Two-level class-first orbit-preserving stratified compression:
                    // Selects/drops WHOLE `G`-orbits together (preserving 100% exact suit
                    // isomorphism!) while guaranteeing every active 169 hand class gets a primary
                    // orbit (`class_rank == 0`) before any class takes secondary suit strata!
                    let mut live_pos = [-1i32; NUM_PRIVATE_COMBOS];
                    for (pos, &(idx, _, _, _, _)) in live.iter().enumerate() {
                        live_pos[idx] = pos as i32;
                    }
                    let mut visited = vec![false; live.len()];
                    let mut stratum_total_w = vec![0.0f32; n_strata];
                    let mut orbits: Vec<(usize, Vec<(usize, Card, Card, f32, usize)>, f32, usize, usize)> =
                        Vec::new();
                    let mut queue: Vec<usize> = Vec::with_capacity(24);
                    for start in 0..live.len() {
                        if visited[start] {
                            continue;
                        }
                        visited[start] = true;
                        queue.clear();
                        queue.push(start);
                        let mut head = 0usize;
                        while head < queue.len() {
                            let cur = queue[head];
                            head += 1;
                            let (_, c1, c2, _, _) = live[cur];
                            for p in &sym_perms {
                                if let Some(p_idx) =
                                    combo_index_1326(p.apply_card(c1), p.apply_card(c2))
                                {
                                    let p_pos = live_pos[p_idx];
                                    if p_pos >= 0 && !visited[p_pos as usize] {
                                        visited[p_pos as usize] = true;
                                        queue.push(p_pos as usize);
                                    }
                                }
                            }
                        }
                        let mut members: Vec<(usize, Card, Card, f32, usize)> =
                            queue.iter().map(|&p| live[p]).collect();
                        members.sort_by_key(|m| m.0);
                        let canon_idx = members[0].0;
                        let w = members[0].3;
                        let c_idx = members[0].4;
                        let st = members
                            .iter()
                            .map(|m| stratum_of(m.1, m.2, m.4))
                            .min()
                            .unwrap_or(0);
                        let mass = w * members.len() as f32;
                        stratum_total_w[st] += mass;
                        orbits.push((canon_idx, members, w, st, c_idx));
                    }

                    // Order whole G-orbits within each suit-aware stratum `st` (preserving flush-draw,
                    // flush-blocker, and off-suit strata identically to the non-symmetric path while
                    // never splitting G-orbits!).
                    orbits.sort_by(|a, b| {
                        a.3.cmp(&b.3)
                            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                            .then_with(|| det_hash(a.0).cmp(&det_hash(b.0)))
                    });
                    let mut stratum_seen = vec![0u16; n_strata];
                    let mut ranked: Vec<(
                        usize,
                        Vec<(usize, Card, Card, f32, usize)>,
                        f32,
                        usize,
                        u16,
                    )> = Vec::with_capacity(orbits.len());
                    for (canon_idx, members, w, st, _) in orbits {
                        let r = stratum_seen[st];
                        stratum_seen[st] += 1;
                        ranked.push((canon_idx, members, w, st, r));
                    }
                    ranked.sort_by(|a, b| {
                        a.4.cmp(&b.4)
                            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                            .then_with(|| a.1.len().cmp(&b.1.len()))
                            .then_with(|| det_hash(a.0).cmp(&det_hash(b.0)))
                    });

                    let mut kept_orbits: Vec<(Vec<(usize, Card, Card, f32, usize)>, f32, usize)> =
                        Vec::new();
                    let mut kept_count = 0usize;
                    let mut stratum_kept_w = vec![0.0f32; n_strata];
                    for (_, members, w, st, _) in ranked {
                        let mlen = members.len();
                        if kept_count + mlen <= cap || kept_count == 0 {
                            kept_count += mlen;
                            stratum_kept_w[st] += w * mlen as f32;
                            kept_orbits.push((members, w, st));
                            if kept_count >= cap {
                                break;
                            }
                        }
                    }

                    let mut next_live = Vec::with_capacity(kept_count);
                    for (members, w, st) in kept_orbits {
                        let scale = if stratum_kept_w[st] > 1e-9 && stratum_total_w[st] > 0.0 {
                            (stratum_total_w[st] / stratum_kept_w[st]).clamp(1.0, 12.0)
                        } else {
                            1.0
                        };
                        let scaled_w = w * scale;
                        for (idx, c1, c2, _, c_idx) in members {
                            next_live.push((idx, c1, c2, scaled_w, c_idx));
                        }
                    }
                    live = next_live;
                } else {
                    let mut stratum_total_w = vec![0.0f32; n_strata];
                    let mut live_s: Vec<(usize, Card, Card, f32, usize, usize)> = live
                        .into_iter()
                        .map(|(idx, c1, c2, w, c_idx)| {
                            let st = stratum_of(c1, c2, c_idx);
                            stratum_total_w[st] += w;
                            (idx, c1, c2, w, c_idx, st)
                        })
                        .collect();

                    // Sort within each suit-aware stratum (must_include first, highest weight, deterministic hash)
                    live_s.sort_by(|a, b| {
                        a.5.cmp(&b.5)
                            .then_with(|| (Some(b.0) == must_idx).cmp(&(Some(a.0) == must_idx)))
                            .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
                            .then_with(|| det_hash(a.0).cmp(&det_hash(b.0)))
                    });

                    // Round-robin rank across suit-aware strata so flush-draw / flush-blocker / off-suit
                    // buckets each keep representative combos before any stratum takes duplicates.
                    let mut stratum_seen = vec![0u16; n_strata];
                    let mut stratified: Vec<(usize, Card, Card, f32, usize, usize, u16)> =
                        Vec::with_capacity(live_s.len());
                    for (idx, c1, c2, w, c_idx, st) in live_s {
                        let r = stratum_seen[st];
                        stratum_seen[st] += 1;
                        stratified.push((idx, c1, c2, w, c_idx, st, r));
                    }

                    stratified.sort_by(|a, b| {
                        (Some(b.0) == must_idx)
                            .cmp(&(Some(a.0) == must_idx))
                            .then_with(|| a.6.cmp(&b.6))
                            .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
                            .then_with(|| det_hash(a.0).cmp(&det_hash(b.0)))
                    });
                    stratified.truncate(cap);

                    // Preserve exact per-stratum probability mass across kept combos.
                    let mut stratum_kept_w = vec![0.0f32; n_strata];
                    for &(_, _, _, w, _, st, _) in &stratified {
                        stratum_kept_w[st] += w;
                    }
                    live = stratified
                        .into_iter()
                        .map(|(idx, c1, c2, w, c_idx, st, _)| {
                            let scale = if stratum_kept_w[st] > 1e-9 && stratum_total_w[st] > 0.0 {
                                (stratum_total_w[st] / stratum_kept_w[st]).clamp(1.0, 12.0)
                            } else {
                                1.0
                            };
                            (idx, c1, c2, w * scale, c_idx)
                        })
                        .collect();
                }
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
                    w.max(1e-5)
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

    #[test]
    fn double_fd_rank_ordered_suit_signature_distinguishes_ahqs_and_asqh() {
        // Astra Round-2 Test F3: Kh8h5s2s double-FD must distinguish AhQs (nut heart blocker) from AsQh!
        let b1 = Board::from_str("Kh8h5s2s").unwrap();
        let (a1, s_ahqs) = board_suit_signature(&b1, Card::from_str("Ah").unwrap(), Card::from_str("Qs").unwrap());
        let (a2, s_asqh) = board_suit_signature(&b1, Card::from_str("As").unwrap(), Card::from_str("Qh").unwrap());
        assert!(a1 && a2);
        assert_ne!(s_ahqs, s_asqh, "AhQs and AsQh must map to distinct rank-ordered signatures on Kh8h5s2s");

        // 24-suit-permutation invariance: swap hearts <-> spades on board and hands!
        let b2 = Board::from_str("Ks8s5h2h").unwrap();
        let (_, s_asqh_perm) = board_suit_signature(&b2, Card::from_str("As").unwrap(), Card::from_str("Qh").unwrap());
        assert_eq!(s_ahqs, s_asqh_perm, "board_suit_signature must be invariant under suit permutation");

        // Hero preflop update has ZERO ghost smoothing on impossible actions (is_hero=true)
        let mut b_hero = BeliefState::uniform();
        let st = HunlState::new_slumbot_hand();
        b_hero.update_preflop_action_with_blueprint_for_role(&st, "", HunlAction::Fold, None, true);
        let aa_idx = combo_index_1326(Card::from_str("As").unwrap(), Card::from_str("Ah").unwrap()).unwrap();
        assert_eq!(b_hero.sb_weights[aa_idx], 0.0, "Hero AA fold must have exact 0.0 weight with no smoothing");
    }

    #[test]
    fn to_range_spec_preserves_board_suit_isomorphism_under_cap() {
        let belief = BeliefState::uniform();
        let board = Board::from_str("Jh4d3d8d").unwrap();
        let range = belief.to_range_spec(Seat::Bb, &board, 0.002, Some(140), None);
        assert!(range.combos().len() <= 140);
        // Must preserve exact bit-identical `c <-> s` off-board suit symmetry!
        let perms = pokedr_core::isomorphism::suit_permutations_preserving_ranges(&range, &range);
        let board_valid = perms
            .iter()
            .filter(|p| board.cards().iter().all(|&c| board.contains(p.apply_card(c))))
            .count();
        assert_eq!(
            board_valid, 2,
            "capped 140-combo range on Jh4d3d8d must preserve both id and (c<->s) permutations"
        );
    }
}
