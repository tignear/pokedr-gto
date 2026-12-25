use crate::belief::{BeliefState, NUM_PRIVATE_COMBOS, combo_index_1326};
use crate::preflop::preflop_strategy_with_blueprint;
use crate::state::{HandOutcome, HandStreet, HunlAction, HunlState, Seat, parse_slumbot_action_string};
use crate::subgame::{
    AgentMode, SolvedSubgameRoot, SubgameConfig, solve_postflop_subgame_with_constraint,
};
use pokedr_core::{Card, Player};
use std::collections::HashMap;

/// Deterministic fast PRNG (SplitMix64) so agent evaluation and duplicate arenas are 100% reproducible.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            self.0
        };
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

#[derive(Debug, Clone)]
pub struct AgentDecision {
    pub action: HunlAction,
    pub distribution: Vec<(HunlAction, f32)>,
    pub street: HandStreet,
    pub solver_iterations: u32,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BeliefCacheKey {
    board_cards: Vec<u8>,
    action_prefix: String,
}

/// Real-time HUNL 200BB agent combining:
/// 1. 169-hand calibrated preflop blueprint + MDF size-adaptive defense;
/// 2. 1326-combo Bayesian belief tracking across streets;
/// 3. Real-time DCFR+ subgame solving (`pokedr-core::NodeLocalCfrSolver`) with exact river solving,
///    off-tree nested re-solving, and pluggable `LeafValueEvaluator` hooks for future GPU Value Nets.
pub struct HunlAgent {
    pub config: SubgameConfig,
    rng: SplitMix64,
    /// Per-hand cache of previously solved postflop roots keyed by `(board, action_prefix)`.
    solved_cache: HashMap<BeliefCacheKey, SolvedSubgameRoot>,
    /// Cached belief state at the latest seen prefix within a hand.
    last_hand_key: Option<String>,
    /// Tracked opponent alternative values over 1326 combos for continual safe re-solving.
    last_villain_cfv_1326: Option<(Player, u32, Vec<f32>)>,
}

impl HunlAgent {
    pub fn new(mode: AgentMode, seed: u64) -> Self {
        Self::with_config(SubgameConfig::for_mode(mode), seed)
    }

    pub fn with_config(config: SubgameConfig, seed: u64) -> Self {
        Self {
            config,
            rng: SplitMix64::new(seed),
            solved_cache: HashMap::new(),
            last_hand_key: None,
            last_villain_cfv_1326: None,
        }
    }

    pub fn clear_hand_cache(&mut self) {
        self.solved_cache.clear();
        self.last_hand_key = None;
        self.last_villain_cfv_1326 = None;
    }

    /// Decide an action directly from Slumbot-style inputs.
    pub fn act_slumbot(
        &mut self,
        client_pos: u8,
        hole_cards: (Card, Card),
        board_cards: &[Card],
        action_str: &str,
        hand_id: Option<&str>,
    ) -> Result<AgentDecision, String> {
        let hero_seat = Seat::from_slumbot_pos(client_pos)?;
        // Reset per-hand cache when a new hand starts (or action_str is empty/shorter).
        let reset = match (&self.last_hand_key, hand_id) {
            (Some(prev), Some(curr)) => prev != curr,
            _ => action_str.is_empty() || !action_str.contains('/'),
        };
        if reset {
            self.solved_cache.clear();
            self.last_villain_cfv_1326 = None;
            self.last_hand_key = hand_id.map(str::to_string);
        }

        let (state, belief) = self.replay_and_track_belief(action_str, board_cards, hero_seat, hole_cards)?;
        if state.outcome != HandOutcome::Ongoing {
            return Err(format!("hand is already finished: {:?}", state.outcome));
        }
        if state.to_act != hero_seat {
            return Err(format!(
                "not hero's turn: hero={hero_seat:?}, to_act={:?}, action={action_str:?}",
                state.to_act
            ));
        }
        self.decide_from_state(&state, &belief, hero_seat, hole_cards, action_str)
    }

    /// Decide an action given an explicit `HunlState` and tracked `BeliefState` (used by local arena).
    pub fn decide_from_state(
        &mut self,
        state: &HunlState,
        belief: &BeliefState,
        hero_seat: Seat,
        hole_cards: (Card, Card),
        action_key: &str,
    ) -> Result<AgentDecision, String> {
        if state.street == HandStreet::Preflop {
            let preflop_prefix = action_key.split('/').next().unwrap_or("");
            let decision = preflop_strategy_with_blueprint(
                state,
                preflop_prefix,
                hole_cards.0,
                hole_cards.1,
                self.config.preflop_blueprint.as_deref(),
            );
            let chosen = self.sample_action(&decision.actions, state);
            return Ok(AgentDecision {
                action: chosen,
                distribution: decision.actions,
                street: HandStreet::Preflop,
                solver_iterations: 0,
                elapsed_ms: 0.0,
            });
        }

        let cache_key = BeliefCacheKey {
            board_cards: state.board.cards().iter().map(|c| c.index() as u8).collect(),
            action_prefix: action_key.to_string(),
        };
        let solved = if let Some(cached) = self.solved_cache.get(&cache_key) {
            cached.clone()
        } else {
            let villain_player = hero_seat.other().postflop_player();
            let shifted_alt: Option<Vec<f32>> = self
                .last_villain_cfv_1326
                .as_ref()
                .filter(|(p, _, _)| *p == villain_player)
                .map(|(_, prev_pot, prev_vals)| {
                    // Scale alternative CFV proportionally to current pot if pot grew since prior root.
                    let scale = if *prev_pot > 0 {
                        (state.pot as f32 / *prev_pot as f32).clamp(0.5, 4.0)
                    } else {
                        1.0
                    };
                    prev_vals.iter().map(|&v| v * scale).collect()
                });
            let safe_arg = shifted_alt.as_deref().map(|v| (villain_player, v));
            let s = solve_postflop_subgame_with_constraint(
                state,
                belief,
                Some(hero_seat),
                Some(hole_cards),
                &self.config,
                None,
                safe_arg,
            )?;
            self.record_villain_cfv(villain_player, &s);
            self.solved_cache.insert(cache_key, s.clone());
            s
        };

        let dist = solved.action_probs_for_hand(hole_cards.0, hole_cards.1);
        let chosen = self.sample_action(&dist, state);
        Ok(AgentDecision {
            action: chosen,
            distribution: dist,
            street: state.street,
            solver_iterations: solved.iterations,
            elapsed_ms: solved.elapsed_ms,
        })
    }

    /// Replay a Slumbot action string from the start of the hand, updating both players'
    /// 1326-combo beliefs at every preflop and postflop action.
    pub fn replay_and_track_belief(
        &mut self,
        action_str: &str,
        board_cards: &[Card],
        hero_seat: Seat,
        hero_hand: (Card, Card),
    ) -> Result<(HunlState, BeliefState), String> {
        let mut state = HunlState::new_slumbot_hand();
        let mut belief = BeliefState::uniform();
        let parsed = parse_slumbot_action_string(action_str)?;
        let mut prefix = String::new();

        for (street_idx, street_actions) in parsed.iter().enumerate() {
            if street_idx > 0 {
                prefix.push('/');
            }
            let target_board_len = match street_idx {
                0 => 0,
                1 => 3,
                2 => 4,
                3 => 5,
                _ => return Err(format!("too many streets in {action_str:?}")),
            };
            if target_board_len > 0 && board_cards.len() >= target_board_len {
                state.set_board(board_cards[..target_board_len].to_vec())?;
                belief.remove_board_conflicts(&state.board);
            }

            for &act in street_actions {
                if state.street == HandStreet::Preflop {
                    belief.update_preflop_action_with_blueprint(
                        &state,
                        &prefix,
                        act,
                        self.config.preflop_blueprint.as_deref(),
                    );
                } else {
                    let key = BeliefCacheKey {
                        board_cards: state.board.cards().iter().map(|c| c.index() as u8).collect(),
                        action_prefix: prefix.clone(),
                    };
                    let solved = if let Some(cached) = self.solved_cache.get(&key) {
                        cached.clone()
                    } else {
                        // Replay solve for unseen opponent action nodes (32 iters, cached per hand)
                        let s = solve_postflop_subgame_with_constraint(
                            &state,
                            &belief,
                            Some(hero_seat),
                            Some(hero_hand),
                            &self.config,
                            Some(32),
                            None,
                        )?;
                        self.solved_cache.insert(key, s.clone());
                        s
                    };
                    let probs = solved.combo_probs_for_observed_action(act);
                    belief.update_with_combo_probs(state.to_act, &solved.combos, &probs, 0.03);
                }
                prefix.push_str(&act.to_slumbot_incr());
                state.apply_action(act)?;
            }
        }

        let final_cards = match state.street {
            HandStreet::Preflop => 0,
            HandStreet::Flop => board_cards.len().min(3),
            HandStreet::Turn => board_cards.len().min(4),
            HandStreet::River => board_cards.len().min(5),
        };
        if final_cards > 0 {
            state.set_board(board_cards[..final_cards].to_vec())?;
            belief.remove_board_conflicts(&state.board);
        }
        Ok((state, belief))
    }

    fn record_villain_cfv(&mut self, villain_player: Player, solved: &SolvedSubgameRoot) {
        if !self.config.enable_safe_resolving {
            return;
        }
        let (combos, vals) = match villain_player {
            Player::Oop => (&solved.oop_combos, &solved.root_oop_cfv),
            Player::Ip => (&solved.ip_combos, &solved.root_ip_cfv),
        };
        if combos.len() != vals.len() || vals.is_empty() {
            return;
        }
        let mut table = vec![0.0f32; NUM_PRIVATE_COMBOS];
        for (cw, &v) in combos.iter().zip(vals) {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                table[idx] = v;
            }
        }
        self.last_villain_cfv_1326 = Some((villain_player, solved.pot_at_root, table));
    }

    fn sample_action(&mut self, dist: &[(HunlAction, f32)], state: &HunlState) -> HunlAction {
        if dist.is_empty() {
            return state.clamp_action(HunlAction::Check);
        }
        let total: f32 = dist.iter().map(|(_, p)| p.max(0.0)).sum();
        if total <= 0.0 {
            return state.clamp_action(dist[0].0);
        }
        let r = self.rng.next_f32() * total;
        let mut acc = 0.0f32;
        for &(act, p) in dist {
            acc += p.max(0.0);
            if r <= acc {
                return state.clamp_action(act);
            }
        }
        state.clamp_action(dist.last().unwrap().0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn agent_handles_preflop_and_postflop_offtree_slumbot_spots() {
        let mut agent = HunlAgent::new(AgentMode::FastEval, 42);
        let hand = (
            Card::from_str("As").unwrap(),
            Card::from_str("Ks").unwrap(),
        );
        // Preflop: SB first to act
        let pre = agent.act_slumbot(1, hand, &[], "", Some("h1")).unwrap();
        assert_eq!(pre.street, HandStreet::Preflop);
        assert!(matches!(pre.action, HunlAction::BetTo(_)));

        // River: off-tree opponent bet b537 facing SB (IP)
        let board = vec![
            Card::from_str("Ah").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("9s").unwrap(),
            Card::from_str("3h").unwrap(),
        ];
        let riv = agent
            .act_slumbot(1, hand, &board, "b250c/kk/kk/b537", Some("h2"))
            .unwrap();
        assert_eq!(riv.street, HandStreet::River);
        assert!(riv.solver_iterations > 0);
        // AK on A-high dry board facing ~pot bet should never fold
        let p_fold = riv
            .distribution
            .iter()
            .find(|(a, _)| *a == HunlAction::Fold)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            p_fold < 0.05,
            "AK top pair top kicker folded too often on river: {:?}",
            riv.distribution
        );

        // Regression test: K-high facing triple-barrel pot-sized bets on double-paired board must mostly fold!
        let kh_js = (
            Card::from_str("Kh").unwrap(),
            Card::from_str("Js").unwrap(),
        );
        let board3 = vec![
            Card::from_str("8d").unwrap(),
            Card::from_str("4d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("4s").unwrap(),
            Card::from_str("2s").unwrap(),
        ];
        let riv3 = agent
            .act_slumbot(1, kh_js, &board3, "b250c/b250c/b1000c/b3000", Some("h3"))
            .unwrap();
        let p_fold_khigh = riv3
            .distribution
            .iter()
            .find(|(a, _)| *a == HunlAction::Fold)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            p_fold_khigh > 0.50,
            "K-high facing triple-barrel pot river bet should fold mostly: {:?}",
            riv3.distribution
        );
    }
}
