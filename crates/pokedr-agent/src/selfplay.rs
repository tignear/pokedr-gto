//! ReBeL Self-Play Public Belief State (PBS) collector (Brown et al., NeurIPS 2020).
//!
//! Plays parallel 200BB HUNL self-play games using our live 3-street hierarchy (`BeforeChance(Flop)`
//! + `BeforeChance(Turn)` + Exact River + 200BB Preflop) with postflop epsilon-exploration so both
//! on-policy lines and rare off-policy lines (Flop C/R, BB SRP donks, Turn donks, 3BP/4BP pots)
//! are richly represented. Captures exact normalized `(board, pot, eff_stack, oop_range, ip_range)`
//! PBS records at Flop-End (`tag=3`), Turn-Start (`tag=4`), Turn-End (`tag=40`), and River-Start
//! (`tag=5`) for Iteration-2+ ReBeL ValueNet retraining.

use crate::belief::{BeliefState, NUM_PRIVATE_COMBOS, combo_index_1326};
use crate::dataset::{PbsRecord, save_pdrpbs_records};
use crate::preflop::preflop_strategy_with_blueprint;
use crate::state::{HandOutcome, HandStreet, HunlAction, HunlState, Seat};
use crate::subgame::{SubgameConfig, postflop_abstraction_for_spot};
use pokedr_core::{
    BetSizeSpec, Card, ChanceExpansion, DepthLimit, NodeLocalCfrSolver, Player, RaiseSizeSpec,
    RakeConfig, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, Street, TreeBuilder,
    TreeTemplate,
};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct SelfPlayConfig {
    pub num_hands: usize,
    pub seed: u64,
    /// Postflop epsilon-exploration probability (ReBeL uses ~0.15-0.25 to cover off-policy lines).
    pub explore_eps: f32,
    /// Multiplicative ±jitter applied to postflop pot-fraction bet/raise sizes (e.g. `0.15` for ±15%).
    pub size_jitter_frac: f32,
    pub agent_config: SubgameConfig,
}

#[derive(Debug, Clone, Default)]
pub struct SelfPlayPbsBank {
    pub flop_end: Vec<PbsRecord>,
    pub turn_start: Vec<PbsRecord>,
    pub turn_end: Vec<PbsRecord>,
    pub river_start: Vec<PbsRecord>,
}

#[derive(Debug, Clone, Copy)]
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn deal_9_cards(&mut self) -> ([Card; 2], [Card; 2], [Card; 5]) {
        let mut deck = Card::deck();
        for i in 0..9 {
            let j = i + (self.next_u64() as usize % (deck.len() - i));
            deck.swap(i, j);
        }
        (
            [deck[0], deck[1]],
            [deck[2], deck[3]],
            [deck[4], deck[5], deck[6], deck[7], deck[8]],
        )
    }
}

fn snapshot_pbs(state: &HunlState, belief: &BeliefState, board_cards: &[Card]) -> Option<PbsRecord> {
    let eff = state.sb_stack.min(state.bb_stack);
    if state.pot == 0 || eff == 0 {
        return None;
    }
    let mut oop_range = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_range = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut o_sum = 0.0f32;
    let mut i_sum = 0.0f32;
    let b_mask = board_cards
        .iter()
        .fold(0u64, |m, &c| m | (1u64 << c.index()));
    for (idx, &(c1, c2)) in belief.combos.iter().enumerate() {
        if (((1u64 << c1.index()) | (1u64 << c2.index())) & b_mask) != 0 {
            continue;
        }
        let wo = belief.bb_weights[idx].max(0.0);
        let wi = belief.sb_weights[idx].max(0.0);
        oop_range[idx] = wo;
        ip_range[idx] = wi;
        o_sum += wo;
        i_sum += wi;
    }
    if o_sum <= 1e-9 || i_sum <= 1e-9 {
        return None;
    }
    let inv_o = 1.0 / o_sum;
    let inv_i = 1.0 / i_sum;
    for v in &mut oop_range {
        *v *= inv_o;
    }
    for v in &mut ip_range {
        *v *= inv_i;
    }
    let mut bc = [255u8; 5];
    for (i, &c) in board_cards.iter().enumerate() {
        bc[i] = c.index() as u8;
    }
    Some(PbsRecord {
        board_len: board_cards.len() as u8,
        board_cards: bc,
        can_donk: state.can_donk,
        pot: state.pot as f32,
        eff_stack: eff as f32,
        oop_range,
        ip_range,
    })
}

fn sample_dist(dist: &[(HunlAction, f32)], explore_eps: f32, rng: &mut Rng64) -> HunlAction {
    if dist.is_empty() {
        return HunlAction::Check;
    }
    if explore_eps > 0.0 && dist.len() > 1 && rng.next_f32() < explore_eps {
        let idx = (rng.next_u64() as usize) % dist.len();
        return dist[idx].0;
    }
    let total: f32 = dist.iter().map(|(_, p)| p.max(0.0)).sum();
    if total <= 0.0 {
        return dist[0].0;
    }
    let r = rng.next_f32() * total;
    let mut acc = 0.0f32;
    for &(act, p) in dist {
        acc += p.max(0.0);
        if r <= acc {
            return act;
        }
    }
    dist.last().unwrap().0
}

fn play_selfplay_hand(cfg: &SelfPlayConfig, hand_idx: usize) -> SelfPlayPbsBank {
    let mut bank = SelfPlayPbsBank::default();
    let mut rng = Rng64::new(
        cfg.seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(hand_idx as u64 + 1),
    );
    let (sb_cards, bb_cards, full_board) = rng.deal_9_cards();
    let mut state = HunlState::new_slumbot_hand();
    let mut belief = BeliefState::uniform();
    let mut pre_prefix = String::new();

    // 1. Preflop with slight 3-bet/call exploration (5%) so 3BP/4BP/Limp pots are well covered.
    while state.outcome == HandOutcome::Ongoing && state.street == HandStreet::Preflop {
        let actor = state.to_act;
        let hand = match actor {
            Seat::Sb => (sb_cards[0], sb_cards[1]),
            Seat::Bb => (bb_cards[0], bb_cards[1]),
        };
        let dec = preflop_strategy_with_blueprint(
            &state,
            &pre_prefix,
            hand.0,
            hand.1,
            cfg.agent_config.preflop_blueprint.as_deref(),
        );
        let chosen = state.clamp_action(sample_dist(&dec.actions, 0.05, &mut rng));
        belief.update_preflop_action_with_blueprint(
            &state,
            &pre_prefix,
            chosen,
            cfg.agent_config.preflop_blueprint.as_deref(),
        );
        pre_prefix.push_str(&chosen.to_slumbot_incr());
        if state.apply_action(chosen).is_err() {
            return bank;
        }
    }
    if state.outcome != HandOutcome::Ongoing {
        return bank;
    }

    // 2. Postflop streets: solve the entire street tree ONCE at street-start, then walk down the
    //    solved decision nodes directly (zero redundant re-solves per street!), sampling with
    //    `explore_eps` and updating exact beliefs to record every non-all-in street-boundary PBS!
    for &(street_enum, board_len, street_iters) in &[
        (HandStreet::Flop, 3usize, 32u32),
        (HandStreet::Turn, 4usize, 32u32),
    ] {
        if state.outcome != HandOutcome::Ongoing || state.street != street_enum {
            break;
        }
        let vis_board = &full_board[..board_len];
        if state.set_board(vis_board.to_vec()).is_err() {
            return bank;
        }
        belief.remove_board_conflicts(&state.board);

        // Record Turn-Start PBS right after Turn card is dealt
        if street_enum == HandStreet::Turn {
            if let Some(rec) = snapshot_pbs(&state, &belief, vis_board) {
                bank.turn_start.push(rec);
            }
        }

        let Ok(pub_state) = state.to_postflop_public_state() else {
            return bank;
        };
        let street = pub_state.street;
        let eff_stack = pub_state.oop_stack.min(pub_state.ip_stack);
        let spr = eff_stack as f32 / pub_state.pot.max(1) as f32;
        let (depth_limit, leaf_eval) = match street {
            Street::Flop => (
                cfg.agent_config.flop_depth_limit,
                cfg.agent_config.flop_leaf_evaluator.clone(),
            ),
            Street::Turn => (
                cfg.agent_config.turn_depth_limit,
                cfg.agent_config.turn_leaf_evaluator.clone(),
            ),
            Street::River => (DepthLimit::None, None),
        };
        let oop_range = belief.to_range_spec(
            Seat::Bb,
            &pub_state.board,
            cfg.agent_config.min_relative_weight,
            Some(220),
            Some((bb_cards[0], bb_cards[1])),
        );
        let ip_range = belief.to_range_spec(
            Seat::Sb,
            &pub_state.board,
            cfg.agent_config.min_relative_weight,
            Some(220),
            Some((sb_cards[0], sb_cards[1])),
        );
        let mut abstraction = postflop_abstraction_for_spot(street, cfg.agent_config.mode, spr);
        let jitter = cfg.size_jitter_frac.clamp(0.0, 0.45);
        let jitter_bet = |b: &mut BetSizeSpec, r: &mut Rng64| {
            if jitter > 0.0 {
                if let BetSizeSpec::PotFraction(f) = b {
                    let mult = 1.0 + (2.0 * r.next_f32() - 1.0) * jitter;
                    *f = (*f * mult).clamp(0.10, 4.0);
                }
            }
        };
        let jitter_raise = |rz: &mut RaiseSizeSpec, r: &mut Rng64| {
            if jitter > 0.0 {
                if let RaiseSizeSpec::PotFraction(f) = rz {
                    let mult = 1.0 + (2.0 * r.next_f32() - 1.0) * jitter;
                    *f = (*f * mult).clamp(0.25, 4.0);
                }
            }
        };
        if jitter > 0.0 {
            for b in &mut abstraction.flop.first_bet_sizes {
                jitter_bet(b, &mut rng);
            }
            for b in &mut abstraction.flop.donk_bet_sizes {
                jitter_bet(b, &mut rng);
            }
            for b in &mut abstraction.turn.first_bet_sizes {
                jitter_bet(b, &mut rng);
            }
            for b in &mut abstraction.turn.donk_bet_sizes {
                jitter_bet(b, &mut rng);
            }
            for rz in &mut abstraction.raise.raise_sizes {
                jitter_raise(rz, &mut rng);
            }
        }
        let future_max_raises = if street == Street::Turn && depth_limit == DepthLimit::None {
            Some(1)
        } else {
            None
        };
        let Ok(mut builder) = TreeBuilder::new(TreeTemplate {
            action_abstraction: abstraction,
            chance_expansion: ChanceExpansion::Isomorphic,
        }) else {
            return bank;
        };
        if street == Street::Flop {
            if let Some(cr) = cfg
                .agent_config
                .flop_sizing_prior_net
                .as_deref()
                .or(cfg.agent_config.sizing_prior_net.as_deref())
            {
                if let (Ok(mut po), Ok(mut pi)) = (
                    cr.propose_flop_plan(
                        &pub_state,
                        &oop_range,
                        &ip_range,
                        Player::Oop,
                        None,
                        RakeConfig::NONE,
                        1,
                    ),
                    cr.propose_flop_plan(
                        &pub_state,
                        &oop_range,
                        &ip_range,
                        Player::Ip,
                        None,
                        RakeConfig::NONE,
                        1,
                    ),
                ) {
                    if jitter > 0.0 {
                        for b in &mut po.hero_flop_bets {
                            jitter_bet(b, &mut rng);
                        }
                        for rz in &mut po.hero_flop_raises {
                            jitter_raise(rz, &mut rng);
                        }
                        for b in &mut pi.hero_flop_bets {
                            jitter_bet(b, &mut rng);
                        }
                        for rz in &mut pi.hero_flop_raises {
                            jitter_raise(rz, &mut rng);
                        }
                    }
                    builder = builder
                        .with_player_street_bets(
                            Street::Flop,
                            Player::Oop,
                            po.hero_flop_bets,
                            po.hero_apply_on_donk,
                        )
                        .with_player_street_raises(Street::Flop, Player::Oop, po.hero_flop_raises)
                        .with_player_street_max_raises(
                            Street::Flop,
                            Player::Oop,
                            po.hero_max_raises.max(1),
                        )
                        .with_player_street_bets(
                            Street::Flop,
                            Player::Ip,
                            pi.hero_flop_bets,
                            pi.hero_apply_on_donk,
                        )
                        .with_player_street_raises(Street::Flop, Player::Ip, pi.hero_flop_raises)
                        .with_player_street_max_raises(
                            Street::Flop,
                            Player::Ip,
                            pi.hero_max_raises.max(1),
                        );
                }
            }
        }
        let Ok((tree, _)) = builder.build_from_state_with_forced_path(
            pub_state,
            oop_range.clone(),
            ip_range.clone(),
            depth_limit,
            &[],
            future_max_raises,
        ) else {
            return bank;
        };
        let Ok(mut solver) = NodeLocalCfrSolver::new_with_leaf_evaluator(
            tree,
            oop_range,
            ip_range,
            leaf_eval.clone(),
        ) else {
            return bank;
        };
        if leaf_eval.is_some()
            && matches!(
                depth_limit,
                DepthLimit::BeforeChance(Street::Flop) | DepthLimit::BeforeChance(Street::Turn)
            )
        {
            let _ = crate::equity_features::prewarm_active_plan(
                &state.board,
                solver.oop_combos(),
                solver.ip_combos(),
            );
        }
        let cfr_cfg = RealCfrConfig {
            iterations: street_iters,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        if solver.run_with_progress(cfr_cfg, |_| {}).is_err() {
            return bank;
        }

        let mut cur_node = 0usize;
        let mut safety_guard = 0usize;
        while state.outcome == HandOutcome::Ongoing
            && state.street == street_enum
            && safety_guard < 8
        {
            safety_guard += 1;
            let Some(player) = solver.player_at_node(cur_node) else {
                return bank;
            };
            let actor = Seat::from_postflop_player(player);
            if actor != state.to_act {
                return bank;
            }
            let hand = match actor {
                Seat::Sb => (sb_cards[0], sb_cards[1]),
                Seat::Bb => (bb_cards[0], bb_cards[1]),
            };
            let actions: Vec<HunlAction> = solver
                .actions_at_node(cur_node)
                .iter()
                .map(|&a| state.clamp_action(HunlAction::from_postflop_action(&state, a)))
                .collect();
            let Ok(strat) = solver.strategy_at_node(cur_node) else {
                return bank;
            };
            let combos = match player {
                Player::Oop => solver.oop_combos(),
                Player::Ip => solver.ip_combos(),
            };
            let n_combos = combos.len();
            let target_idx = combo_index_1326(hand.0, hand.1);
            let Some(c_pos) = combos
                .iter()
                .position(|cw| combo_index_1326(cw.first, cw.second) == target_idx)
            else {
                return bank;
            };
            let dist: Vec<(HunlAction, f32)> = actions
                .iter()
                .enumerate()
                .map(|(a_idx, &a)| (a, strat.action_major[a_idx * n_combos + c_pos]))
                .collect();
            let chosen = state.clamp_action(sample_dist(&dist, cfg.explore_eps, &mut rng));
            let Some(chosen_idx) = actions.iter().position(|&a| a == chosen) else {
                return bank;
            };
            let probs = &strat.action_major[chosen_idx * n_combos..(chosen_idx + 1) * n_combos];
            let temper_lambda = match chosen {
                HunlAction::BetTo(_) => 0.015,
                HunlAction::Check | HunlAction::Call => 0.10,
                HunlAction::Fold => 0.03,
            };
            belief.update_with_combo_probs(actor, combos, probs, temper_lambda);
            if state.apply_action(chosen).is_err() {
                return bank;
            }
            if state.outcome == HandOutcome::Ongoing && state.street == street_enum {
                let Some(next_node) = solver.child_at_node(cur_node, chosen_idx) else {
                    return bank;
                };
                cur_node = next_node;
            }
        }

        if state.outcome != HandOutcome::Ongoing {
            break;
        }
        // Street closed without fold or all-in! Record Flop-End / Turn-End PBS right before next card!
        if street_enum == HandStreet::Flop {
            if let Some(rec) = snapshot_pbs(&state, &belief, vis_board) {
                bank.flop_end.push(rec);
            }
        } else if street_enum == HandStreet::Turn {
            if let Some(rec) = snapshot_pbs(&state, &belief, vis_board) {
                bank.turn_end.push(rec);
            }
            // Also deal River card and record River-Start PBS!
            let riv_board = &full_board[..5];
            if state.set_board(riv_board.to_vec()).is_ok() {
                belief.remove_board_conflicts(&state.board);
                if let Some(rec) = snapshot_pbs(&state, &belief, riv_board) {
                    bank.river_start.push(rec);
                }
            }
        }
    }

    bank
}

/// Collect real ReBeL self-play PBS banks in parallel and write all 4 street files into `out_dir`:
/// - `selfplay_flop_end.pdrpbs` (tag=3)
/// - `selfplay_turn_start.pdrpbs` (tag=4)
/// - `selfplay_turn_end.pdrpbs` (tag=40)
/// - `selfplay_river_start.pdrpbs` (tag=5)
pub fn collect_selfplay_pbs(
    cfg: &SelfPlayConfig,
    out_dir: impl AsRef<Path>,
    log_interval: usize,
) -> Result<SelfPlayPbsBank, String> {
    let started = Instant::now();
    let completed = AtomicUsize::new(0);
    let per_hand: Vec<SelfPlayPbsBank> = (0..cfg.num_hands)
        .into_par_iter()
        .map(|idx| {
            let b = play_selfplay_hand(cfg, idx);
            let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
            if log_interval > 0 && (done % log_interval == 0 || done == cfg.num_hands) {
                let elapsed = started.elapsed().as_secs_f64();
                eprintln!(
                    "selfplay hands={done}/{} rate={:.1}/s elapsed_s={:.1}",
                    cfg.num_hands,
                    done as f64 / elapsed.max(1e-3),
                    elapsed
                );
            }
            b
        })
        .collect();

    let mut merged = SelfPlayPbsBank::default();
    for mut b in per_hand {
        merged.flop_end.append(&mut b.flop_end);
        merged.turn_start.append(&mut b.turn_start);
        merged.turn_end.append(&mut b.turn_end);
        merged.river_start.append(&mut b.river_start);
    }

    let dir = out_dir.as_ref();
    save_pdrpbs_records(dir.join("selfplay_flop_end.pdrpbs"), 3, &merged.flop_end)?;
    save_pdrpbs_records(dir.join("selfplay_turn_start.pdrpbs"), 4, &merged.turn_start)?;
    save_pdrpbs_records(dir.join("selfplay_turn_end.pdrpbs"), 40, &merged.turn_end)?;
    save_pdrpbs_records(dir.join("selfplay_river_start.pdrpbs"), 5, &merged.river_start)?;
    if log_interval > 0 {
        let spr_hist = |recs: &[PbsRecord]| -> String {
            let (mut b0, mut b1, mut b2, mut b3) = (0usize, 0usize, 0usize, 0usize);
            for r in recs {
                let spr = r.eff_stack / r.pot.max(1.0);
                if spr < 3.0 {
                    b0 += 1;
                } else if spr < 15.0 {
                    b1 += 1;
                } else if spr < 40.0 {
                    b2 += 1;
                } else {
                    b3 += 1;
                }
            }
            format!("n={} [<3:{b0}, 3-15:{b1}, 15-40:{b2}, >=40:{b3}]", recs.len())
        };
        println!(
            "selfplay_done hands={} elapsed_s={:.1}\n  flop_end   : {}\n  turn_start : {}\n  turn_end   : {}\n  river_start: {}",
            cfg.num_hands,
            started.elapsed().as_secs_f64(),
            spr_hist(&merged.flop_end),
            spr_hist(&merged.turn_start),
            spr_hist(&merged.turn_end),
            spr_hist(&merged.river_start),
        );
    }
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::load_pdrpbs_records;
    use crate::subgame::AgentMode;

    #[test]
    fn selfplay_collects_valid_normalized_pbs_records_and_roundtrips() {
        let mut agent_cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        agent_cfg.flop_iterations = 16;
        agent_cfg.flop_budget_ms = 25;
        agent_cfg.turn_iterations = 16;
        agent_cfg.turn_budget_ms = 25;
        let cfg = SelfPlayConfig {
            num_hands: 12,
            seed: 42,
            explore_eps: 0.20,
            size_jitter_frac: 0.15,
            agent_config: agent_cfg,
        };
        let dir = std::env::temp_dir().join("pokedr_selfplay_test");
        let bank = collect_selfplay_pbs(&cfg, &dir, 0).unwrap();
        assert!(
            !bank.flop_end.is_empty(),
            "12 self-play hands should reach at least one flop-end PBS"
        );
        let (tag, loaded) = load_pdrpbs_records(dir.join("selfplay_flop_end.pdrpbs")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(tag, 3);
        assert_eq!(loaded.len(), bank.flop_end.len());
        for rec in &loaded {
            assert_eq!(rec.board_len, 3);
            let os: f32 = rec.oop_range.iter().sum();
            let is: f32 = rec.ip_range.iter().sum();
            assert!((os - 1.0).abs() < 1e-3, "oop sum={os}");
            assert!((is - 1.0).abs() < 1e-3, "ip sum={is}");
        }
    }

    #[test]
    #[ignore]
    fn gen_v14u_universal_pbs_file() {
        use crate::belief::all_1326_combos;
        use crate::preflop_solver::{
            PreflopBlueprint, canonical_1755_flops, class169_from_cards,
            solve_preflop_blueprint_for_root_with_flop_avg_net,
        };
        use crate::preflop_vnet::PreflopFlopAvgNet;

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let bp_200 =
            PreflopBlueprint::load_file(root.join("work/models/preflop_200bb_pdrpf3_v4.pdrpf"))
                .unwrap();
        let pvn =
            PreflopFlopAvgNet::load_file(root.join("work/models/preflop_flop_avg_v4.pdrpfvn"))
                .unwrap();

        // Collect all reachable non-all-in Flop leaves from a (root_state, blueprint) pair.
        struct LeafRange {
            pot: u32,
            eff_stack: u32,
            can_donk: bool,
            sb_r: [f32; 169],
            bb_r: [f32; 169],
            weight: f32,
        }
        fn extract_flop_leaves(
            root_st: &HunlState,
            bp: &PreflopBlueprint,
            tag: &str,
            out: &mut Vec<LeafRange>,
        ) {
            fn dfs(
                st: &HunlState,
                key: &str,
                sb_r: [f32; 169],
                bb_r: [f32; 169],
                bp: &PreflopBlueprint,
                out: &mut Vec<LeafRange>,
            ) {
                if st.outcome != HandOutcome::Ongoing {
                    return;
                }
                if st.street != HandStreet::Preflop {
                    let eff = st.sb_stack.min(st.bb_stack);
                    if eff >= 100 && st.pot >= 200 {
                        let sm: f32 = sb_r.iter().sum();
                        let bm: f32 = bb_r.iter().sum();
                        if sm > 0.5 && bm > 0.5 {
                            let spr = eff as f32 / st.pot as f32;
                            // Weight pot leverage & key wide-range SPR band
                            let w = if (1.0..=15.0).contains(&spr) { 2.0 } else { 1.0 };
                            out.push(LeafRange {
                                pot: st.pot,
                                eff_stack: eff,
                                can_donk: st.can_donk,
                                sb_r,
                                bb_r,
                                weight: w,
                            });
                        }
                    }
                    return;
                }
                let Some((acts, probs)) = bp.nodes.get(key) else {
                    return;
                };
                let actor = st.to_act;
                for (ai, &act) in acts.iter().enumerate() {
                    let off = ai * 169;
                    let mut nsb = sb_r;
                    let mut nbb = bb_r;
                    let mut mass = 0.0f32;
                    for c in 0..169 {
                        let p = probs[off + c];
                        match actor {
                            Seat::Sb => {
                                nsb[c] *= p;
                                mass += nsb[c];
                            }
                            Seat::Bb => {
                                nbb[c] *= p;
                                mass += nbb[c];
                            }
                        }
                    }
                    if mass <= 0.25 {
                        continue;
                    }
                    let mut next = st.clone();
                    if next.apply_action(act).is_ok() {
                        let nk = format!("{key}{}", act.to_slumbot_incr());
                        dfs(&next, &nk, nsb, nbb, bp, out);
                    }
                }
            }
            let before = out.len();
            dfs(root_st, "", [1.0; 169], [1.0; 169], bp, out);
            println!("  extracted {} flop leaves from {tag}", out.len() - before);
        }

        let mut leaves_200 = Vec::new();
        extract_flop_leaves(&HunlState::new_slumbot_hand(), &bp_200, "200BB v4", &mut leaves_200);

        let tourney_specs = [
            ("10BB 0-ante", HunlState::new_hand_with_antes(50, 100, 1_000, 1_000, 0, 0, 0)),
            ("15BB +1BB ante", HunlState::new_hand_with_antes(50, 100, 1_500, 1_500, 0, 100, 0)),
            ("20BB 0-ante", HunlState::new_hand_with_antes(50, 100, 2_000, 2_000, 0, 0, 0)),
            ("20BB +1BB ante", HunlState::new_hand_with_antes(50, 100, 2_000, 2_000, 0, 100, 0)),
            ("35BB +1BB ante", HunlState::new_hand_with_antes(50, 100, 3_500, 3_500, 0, 100, 0)),
            ("60BB 0-ante", HunlState::new_hand_with_antes(50, 100, 6_000, 6_000, 0, 0, 0)),
        ];
        let mut leaves_mtt = Vec::new();
        for (name, st) in &tourney_specs {
            let bp =
                solve_preflop_blueprint_for_root_with_flop_avg_net(st.clone(), 1200, &pvn, 0)
                    .unwrap();
            extract_flop_leaves(st, &bp, name, &mut leaves_mtt);
        }

        // Partition canonical 1,755 flops into Monotone / Two-Tone / Rainbow for texture-balanced sampling
        let canon = canonical_1755_flops();
        let (mut mono, mut twotone, mut rainbow) = (Vec::new(), Vec::new(), Vec::new());
        for (b, _) in &canon {
            let cs = b.cards();
            let s0 = cs[0].suit;
            let s1 = cs[1].suit;
            let s2 = cs[2].suit;
            if s0 == s1 && s1 == s2 {
                mono.push(b.clone());
            } else if s0 == s1 || s1 == s2 || s0 == s2 {
                twotone.push(b.clone());
            } else {
                rainbow.push(b.clone());
            }
        }
        println!(
            "Canonical flops: mono={} twotone={} rainbow={} | leaves_200={} leaves_mtt={}",
            mono.len(),
            twotone.len(),
            rainbow.len(),
            leaves_200.len(),
            leaves_mtt.len()
        );

        let all_1326 = all_1326_combos();
        let mut rng = Rng64::new(2026_1228_14);
        let pick_leaf = |pool: &[LeafRange], rng: &mut Rng64| -> usize {
            let tot: f32 = pool.iter().map(|l| l.weight).sum();
            let mut r = rng.next_f32() * tot;
            for (i, l) in pool.iter().enumerate() {
                r -= l.weight;
                if r <= 0.0 {
                    return i;
                }
            }
            pool.len() - 1
        };

        let n_records = 4000usize;
        let mut records = Vec::with_capacity(n_records);
        for i in 0..n_records {
            // 45% 200BB v4 preflop-range leaves + 55% 10BB-60BB wide tournament leaves
            let leaf = if (i % 20) < 9 {
                &leaves_200[pick_leaf(&leaves_200, &mut rng)]
            } else {
                &leaves_mtt[pick_leaf(&leaves_mtt, &mut rng)]
            };
            // Texture mix: 25% Monotone, 45% Two-Tone, 30% Rainbow!
            let u_tex = rng.next_f32();
            let board = if u_tex < 0.25 {
                &mono[(rng.next_u64() as usize) % mono.len()]
            } else if u_tex < 0.70 {
                &twotone[(rng.next_u64() as usize) % twotone.len()]
            } else {
                &rainbow[(rng.next_u64() as usize) % rainbow.len()]
            };

            // Mild class-symmetric perturbation preserving 100% suit isomorphism
            let mut m_sb = [1.0f32; 169];
            let mut m_bb = [1.0f32; 169];
            if rng.next_f32() < 0.65 {
                for c in 0..169 {
                    m_sb[c] = (0.65 + 0.70 * rng.next_f32()).max(0.05);
                    m_bb[c] = (0.65 + 0.70 * rng.next_f32()).max(0.05);
                }
            }
            let b_mask = board
                .cards()
                .iter()
                .fold(0u64, |m, &c| m | (1u64 << c.index()));
            let mut oop_range = vec![0.0f32; NUM_PRIVATE_COMBOS];
            let mut ip_range = vec![0.0f32; NUM_PRIVATE_COMBOS];
            let (mut o_sum, mut i_sum) = (0.0f32, 0.0f32);
            for (idx, &(c1, c2)) in all_1326.iter().enumerate() {
                if (((1u64 << c1.index()) | (1u64 << c2.index())) & b_mask) != 0 {
                    continue;
                }
                let cl = class169_from_cards(c1, c2);
                let wo = leaf.bb_r[cl] * m_bb[cl];
                let wi = leaf.sb_r[cl] * m_sb[cl];
                oop_range[idx] = wo;
                ip_range[idx] = wi;
                o_sum += wo;
                i_sum += wi;
            }
            if o_sum <= 1e-9 || i_sum <= 1e-9 {
                continue;
            }
            for v in &mut oop_range {
                *v /= o_sum;
            }
            for v in &mut ip_range {
                *v /= i_sum;
            }
            let cs = board.cards();
            let mut bc = [255u8; 5];
            bc[0] = cs[0].index() as u8;
            bc[1] = cs[1].index() as u8;
            bc[2] = cs[2].index() as u8;
            // Mild SPR jitter (±15%) around real leaf SPR
            let spr_j = 0.85 + 0.30 * rng.next_f32();
            let pot = 1000.0f32;
            let eff = ((leaf.eff_stack as f32 / leaf.pot.max(1) as f32) * spr_j * pot)
                .clamp(250.0, 100_000.0);
            records.push(PbsRecord {
                board_len: 3,
                board_cards: bc,
                can_donk: leaf.can_donk,
                pot,
                eff_stack: eff,
                oop_range,
                ip_range,
            });
        }
        let out_path = root.join("work/v14u/universal_flop_root.pdrpbs");
        save_pdrpbs_records(&out_path, 3, &records).unwrap();
        println!(
            "Saved {} universal (200BB v4 + 10BB..60BB MTT wide-range) PBS records to {}",
            records.len(),
            out_path.display()
        );
    }
}
