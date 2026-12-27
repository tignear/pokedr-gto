//! Lisý & Bowling (2017) Local Best Response (LBR) exploitability lower-bound evaluator.
//!
//! LBR plays a mathematically valid causal strategy against a live `HunlAgent`:
//! - It maintains Hero's exact Bayesian posterior over all 1,326 private hands by querying Hero's
//!   public policy distribution at every Hero decision.
//! - At each LBR decision, it greedily selects the action in `{Fold, Check/Call, Bet/Raise sizes}`
//!   maximizing check-down EV given exact showdown equity against Hero's posterior and Hero's true
//!   fold/continue response probabilities to each candidate bet.
//! - By Theorem 1 of Lisý & Bowling (2017), any positive LBR winrate (`mBB/hand` or `BB/100`) is a
//!   statistically valid LOWER BOUND on Hero's true full-game HUNL exploitability.

use crate::agent::HunlAgent;
use crate::belief::{NUM_PRIVATE_COMBOS, all_1326_combos};
use crate::preflop::preflop_strategy_with_blueprint;
use crate::preflop_solver::{
    NUM_CLASSES_169, PreflopEquityTable, class169_from_cards, compute_preflop_equity_table,
};
use crate::state::{HandOutcome, HandStreet, HunlAction, HunlState, Seat};
use crate::subgame::SubgameConfig;
use pokedr_core::terminal_cfv::{PreparedTerminalBoard, evaluate_7_cards_batch};
use pokedr_core::{Board, Card};
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LbrMode {
    /// Full 4-street `fcpa` LBR (Fold, Call/Check, 0.5x pot, 1.0x pot, All-in on Preflop + Postflop).
    Fcpa,
    /// Realistic preflop (plays Hero's preflop distribution) + `fcpa` LBR on Flop, Turn, and River.
    PostflopFcpa,
    /// Hardened off-tree postflop LBR testing 0.25p, 0.5p, 1.0p, 2.0p, 4.0p, and All-In sizes
    /// (exposes block-bet, overbet, and extreme raise leaks missed by standard FCPA LBR).
    MultiSize,
}

#[derive(Debug, Clone)]
pub struct LbrReport {
    pub pairs: usize,
    pub hands: usize,
    pub lbr_chips: f64,
    pub lbr_bb_per_100: f64,
    pub lbr_ci95_bb_per_100: f64,
    pub lbr_mbb_per_hand: f64,
    pub street_counts: [usize; 4],
    pub street_lbr_chips: [f64; 4],
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Copy)]
struct SplitMix(u64);

impl SplitMix {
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

fn cached_preflop_eq_table() -> &'static PreflopEquityTable {
    static EQ: OnceLock<PreflopEquityTable> = OnceLock::new();
    EQ.get_or_init(|| compute_preflop_equity_table(1500, 2026_0901))
}

fn cached_all_combos() -> &'static [(Card, Card)] {
    static ALL: OnceLock<Vec<(Card, Card)>> = OnceLock::new();
    ALL.get_or_init(all_1326_combos)
}

#[inline]
fn card_bit(c: Card) -> u64 {
    1u64 << c.index()
}

/// Exact/MC check-down equity of `lbr_hand` vs Hero's 1326-combo reach vector `hero_reach`.
fn lbr_showdown_equity(
    lbr_hand: (Card, Card),
    visible_board: &[Card],
    hero_reach: &[f32; NUM_PRIVATE_COMBOS],
) -> f64 {
    let all = cached_all_combos();
    let dead_mask = card_bit(lbr_hand.0)
        | card_bit(lbr_hand.1)
        | visible_board.iter().fold(0u64, |m, &c| m | card_bit(c));

    // Collect active non-colliding Hero combos (with uniform fallback if posterior collapsed).
    let mut active: Vec<(usize, Card, Card, f64)> = Vec::with_capacity(512);
    let mut w_sum = 0.0f64;
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if ((card_bit(c1) | card_bit(c2)) & dead_mask) != 0 {
            continue;
        }
        let w = hero_reach[idx] as f64;
        if w > 1e-12 {
            active.push((idx, c1, c2, w));
            w_sum += w;
        }
    }
    if w_sum <= 1e-12 {
        active.clear();
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if ((card_bit(c1) | card_bit(c2)) & dead_mask) == 0 {
                active.push((idx, c1, c2, 1.0));
                w_sum += 1.0;
            }
        }
    }
    if active.is_empty() {
        return 0.5;
    }

    match visible_board.len() {
        0 => {
            // Preflop: exact 169x169 equity table weighted by Hero's reach.
            let eq_table = cached_preflop_eq_table();
            let lbr_ci = class169_from_cards(lbr_hand.0, lbr_hand.1);
            let row = lbr_ci * NUM_CLASSES_169;
            let mut eq_num = 0.0f64;
            for &(_, c1, c2, w) in &active {
                let h_ci = class169_from_cards(c1, c2);
                eq_num += w * eq_table.equity[row + h_ci] as f64;
            }
            (eq_num / w_sum).clamp(0.0, 1.0)
        }
        5 => {
            // River: 100% exact 7-card showdown comparison.
            let board = Board::new(visible_board.to_vec()).expect("valid 5-card board");
            let prepared = PreparedTerminalBoard::new(&board).expect("prepared terminal board");
            let lbr_idx = prepared
                .combo_index(lbr_hand.0, lbr_hand.1)
                .expect("lbr hand does not collide with board");
            let s_lbr = prepared.strength(lbr_idx);
            let mut eq_num = 0.0f64;
            for &(_, c1, c2, w) in &active {
                if let Some(h_idx) = prepared.combo_index(c1, c2) {
                    let s_h = prepared.strength(h_idx);
                    if s_lbr > s_h {
                        eq_num += w;
                    } else if s_lbr == s_h {
                        eq_num += 0.5 * w;
                    }
                }
            }
            (eq_num / w_sum).clamp(0.0, 1.0)
        }
        4 => {
            // Turn: 100% exact enumeration over all 46 remaining river cards.
            let mut eval_combos: Vec<(Card, Card)> = Vec::with_capacity(active.len() + 1);
            eval_combos.push(lbr_hand);
            for &(_, c1, c2, _) in &active {
                eval_combos.push((c1, c2));
            }
            let mut strengths = vec![0u32; eval_combos.len()];
            let mut total_eq = 0.0f64;
            let mut total_w = 0.0f64;
            for river in Card::deck() {
                if (card_bit(river) & dead_mask) != 0 {
                    continue;
                }
                let r_bit = card_bit(river);
                let board5 = [
                    visible_board[0],
                    visible_board[1],
                    visible_board[2],
                    visible_board[3],
                    river,
                ];
                evaluate_7_cards_batch(board5, &eval_combos, &mut strengths);
                let s_lbr = strengths[0];
                for (i, &(_, c1, c2, w)) in active.iter().enumerate() {
                    if ((card_bit(c1) | card_bit(c2)) & r_bit) != 0 {
                        continue;
                    }
                    let s_h = strengths[i + 1];
                    total_w += w;
                    if s_lbr > s_h {
                        total_eq += w;
                    } else if s_lbr == s_h {
                        total_eq += 0.5 * w;
                    }
                }
            }
            if total_w > 0.0 {
                (total_eq / total_w).clamp(0.0, 1.0)
            } else {
                0.5
            }
        }
        3 => {
            // Flop: deterministic 45-runout MC equity over remaining 47 cards (fast & low-variance).
            let rem: Vec<Card> = Card::deck()
                .into_iter()
                .filter(|&c| (card_bit(c) & dead_mask) == 0)
                .collect();
            let mut eval_combos: Vec<(Card, Card)> = Vec::with_capacity(active.len() + 1);
            eval_combos.push(lbr_hand);
            for &(_, c1, c2, _) in &active {
                eval_combos.push((c1, c2));
            }
            let mut strengths = vec![0u32; eval_combos.len()];
            let mut rng = SplitMix::new(dead_mask ^ 0xA5A5_1234_5678_9ABC);
            let mut total_eq = 0.0f64;
            let mut total_w = 0.0f64;
            let n_rem = rem.len();
            for _ in 0..45 {
                let i1 = (rng.next_u64() as usize) % n_rem;
                let mut i2 = (rng.next_u64() as usize) % (n_rem - 1);
                if i2 >= i1 {
                    i2 += 1;
                }
                let t = rem[i1];
                let r = rem[i2];
                let tr_mask = card_bit(t) | card_bit(r);
                let board5 = [visible_board[0], visible_board[1], visible_board[2], t, r];
                evaluate_7_cards_batch(board5, &eval_combos, &mut strengths);
                let s_lbr = strengths[0];
                for (i, &(_, c1, c2, w)) in active.iter().enumerate() {
                    if ((card_bit(c1) | card_bit(c2)) & tr_mask) != 0 {
                        continue;
                    }
                    let s_h = strengths[i + 1];
                    total_w += w;
                    if s_lbr > s_h {
                        total_eq += w;
                    } else if s_lbr == s_h {
                        total_eq += 0.5 * w;
                    }
                }
            }
            if total_w > 0.0 {
                (total_eq / total_w).clamp(0.0, 1.0)
            } else {
                0.5
            }
        }
        _ => 0.5,
    }
}

/// Candidate aggressive bet/raise sizes for LBR (`0.5x pot`, `1.0x pot`, `AllIn` in FCPA mode;
/// adds `0.25x`, `2.0x`, `4.0x`, and unconditional `AllIn` in `MultiSize` mode).
fn lbr_candidate_bets(state: &HunlState, lbr_seat: Seat, mode: LbrMode) -> Vec<u32> {
    let hero_seat = lbr_seat.other();
    if state.stack(hero_seat) == 0 || state.stack(lbr_seat) <= state.to_call() {
        return Vec::new();
    }
    let max_to = state.max_street_commit(lbr_seat);
    let min_to = state.min_bet_or_raise_to().min(max_to);
    let mut out: Vec<u32> = Vec::new();
    let mut push_size = |raw: u32| {
        let clamped = raw.max(min_to).min(max_to);
        if clamped > state.street_commit(lbr_seat)
            && clamped > state.street_commit(hero_seat)
            && !out.iter().any(|&x| (x as i64 - clamped as i64).abs() <= 25)
        {
            out.push(clamped);
        }
    };

    if state.street == HandStreet::Preflop {
        if state.raises_this_street == 0 && lbr_seat == Seat::Sb {
            push_size(250);
            push_size(400);
        } else if state.raises_this_street == 1 {
            let opp_c = state.street_commit(hero_seat);
            push_size((opp_c as f32 * 3.5).round() as u32);
            push_size((opp_c as f32 * 5.0).round() as u32);
        } else {
            let opp_c = state.street_commit(hero_seat);
            push_size((opp_c as f32 * 2.5).round() as u32);
        }
        push_size(max_to);
    } else {
        let base_to = state.street_commit(hero_seat);
        let pot_after_call = state.pot + state.to_call();
        if mode == LbrMode::MultiSize {
            push_size(base_to + (pot_after_call / 4).max(state.big_blind));
            push_size(base_to + (pot_after_call / 2).max(state.big_blind));
            push_size(base_to + pot_after_call.max(state.big_blind));
            push_size(base_to + pot_after_call.saturating_mul(2).max(state.big_blind));
            push_size(base_to + pot_after_call.saturating_mul(4).max(state.big_blind));
            push_size(max_to);
        } else {
            push_size(base_to + (pot_after_call / 2).max(state.big_blind));
            push_size(base_to + pot_after_call.max(state.big_blind));
            // Only add direct All-In when SPR <= 4 or after a raise (keeps flop probing realistic & fast)
            let eff = state.stack(lbr_seat).min(state.stack(hero_seat));
            if eff <= state.pot.saturating_mul(4) || state.raises_this_street >= 1 {
                push_size(max_to);
            }
        }
    }
    out
}

/// Choose the Local Best Response action at `state` without peeking at Hero's hole cards.
fn choose_lbr_action(
    hero_agent: &mut HunlAgent,
    state: &HunlState,
    action_str: &str,
    visible_board: &[Card],
    lbr_seat: Seat,
    lbr_hand: (Card, Card),
    hero_reach: &[f32; NUM_PRIVATE_COMBOS],
    mode: LbrMode,
    rng: &mut SplitMix,
) -> Result<HunlAction, String> {
    if state.street == HandStreet::Preflop
        && matches!(mode, LbrMode::PostflopFcpa | LbrMode::MultiSize)
    {
        // Play realistic preflop distribution so postflop LBR evaluates standard ranges.
        let pre_prefix = action_str.split('/').next().unwrap_or("");
        let dec = preflop_strategy_with_blueprint(
            state,
            pre_prefix,
            lbr_hand.0,
            lbr_hand.1,
            hero_agent.config.preflop_blueprint.as_deref(),
        );
        let r = rng.next_f32();
        let mut acc = 0.0f32;
        for &(act, p) in &dec.actions {
            acc += p;
            if r <= acc {
                return Ok(state.clamp_action(act));
            }
        }
        return Ok(state.clamp_action(
            dec.actions
                .last()
                .map(|(a, _)| *a)
                .unwrap_or(HunlAction::Check),
        ));
    }

    let pot = state.pot as f64;
    let to_call = state.to_call();
    let eq_now = lbr_showdown_equity(lbr_hand, visible_board, hero_reach);

    let mut best_action = if to_call > 0 {
        HunlAction::Fold
    } else {
        HunlAction::Check
    };
    let mut best_ev = if to_call > 0 {
        0.0f64
    } else {
        eq_now * pot
    };

    // Check/Call option
    if to_call > 0 {
        let add = to_call.min(state.stack(lbr_seat)) as f64;
        let ev_call = eq_now * (pot + add) - add;
        if ev_call > best_ev {
            best_ev = ev_call;
            best_action = HunlAction::Call;
        }
    }

    // Aggressive bet/raise options (`0.5p`, `1.0p`, `AllIn`)
    let all = cached_all_combos();
    let dead_mask = card_bit(lbr_hand.0)
        | card_bit(lbr_hand.1)
        | visible_board.iter().fold(0u64, |m, &c| m | card_bit(c));
    let mut total_w = 0.0f64;
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if ((card_bit(c1) | card_bit(c2)) & dead_mask) == 0 {
            total_w += hero_reach[idx] as f64;
        }
    }

    for target in lbr_candidate_bets(state, lbr_seat, mode) {
        let bet_act = state.clamp_action(HunlAction::BetTo(target));
        let mut child_state = state.clone();
        if child_state.apply_action(bet_act).is_err() {
            continue;
        }
        if child_state.outcome != HandOutcome::Ongoing {
            continue;
        }
        let mut child_action_str = action_str.to_string();
        child_action_str.push_str(&bet_act.to_slumbot_incr());
        let Ok((hero_actions, hero_probs)) = hero_agent
            .query_public_strategy_1326_for_seat(&child_action_str, visible_board, lbr_seat.other())
        else {
            continue;
        };
        let fold_idx = hero_actions.iter().position(|&a| a == HunlAction::Fold);

        let mut w_fold = 0.0f64;
        let mut cont_reach = [0.0f32; NUM_PRIVATE_COMBOS];
        let mut w_cont = 0.0f64;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if ((card_bit(c1) | card_bit(c2)) & dead_mask) != 0 {
                continue;
            }
            let r = hero_reach[idx] as f64;
            if r <= 0.0 {
                continue;
            }
            let pf = fold_idx
                .map(|fi| hero_probs[fi * NUM_PRIVATE_COMBOS + idx].clamp(0.0, 1.0) as f64)
                .unwrap_or(0.0);
            let pc = (1.0 - pf).clamp(0.0, 1.0);
            w_fold += r * pf;
            w_cont += r * pc;
            cont_reach[idx] = (r * pc) as f32;
        }

        let (p_fold, p_cont) = if total_w > 1e-12 {
            (w_fold / total_w, w_cont / total_w)
        } else {
            (0.0, 1.0)
        };
        let eq_cont = if w_cont > 1e-12 {
            lbr_showdown_equity(lbr_hand, visible_board, &cont_reach)
        } else {
            0.5
        };
        let lbr_add = (target.saturating_sub(state.street_commit(lbr_seat)))
            .min(state.stack(lbr_seat)) as f64;
        let hero_add = (target.saturating_sub(state.street_commit(lbr_seat.other())))
            .min(state.stack(lbr_seat.other())) as f64;
        let ev_bet = p_fold * pot + p_cont * (eq_cont * (pot + lbr_add + hero_add) - lbr_add);
        if ev_bet > best_ev {
            best_ev = ev_bet;
            best_action = bet_act;
        }
    }

    Ok(state.clamp_action(best_action))
}

fn play_lbr_hand(
    hero_agent: &mut HunlAgent,
    hero_seat: Seat,
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    full_board: [Card; 5],
    hand_id: &str,
    mode: LbrMode,
    rng: &mut SplitMix,
) -> Result<(f64, usize), String> {
    hero_agent.clear_hand_cache();
    let lbr_seat = hero_seat.other();
    let (hero_hand, lbr_hand) = match hero_seat {
        Seat::Sb => (sb_hand, bb_hand),
        Seat::Bb => (bb_hand, sb_hand),
    };

    let all = cached_all_combos();
    let mut hero_reach = [1.0f32; NUM_PRIVATE_COMBOS];
    let lbr_mask = card_bit(lbr_hand.0) | card_bit(lbr_hand.1);
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        if ((card_bit(c1) | card_bit(c2)) & lbr_mask) != 0 {
            hero_reach[idx] = 0.0;
        }
    }

    let mut state = HunlState::new_slumbot_hand();
    let mut action_str = String::new();

    while state.outcome == HandOutcome::Ongoing {
        let board_len = match state.street {
            HandStreet::Preflop => 0,
            HandStreet::Flop => 3,
            HandStreet::Turn => 4,
            HandStreet::River => 5,
        };
        let visible_board = &full_board[..board_len];
        if board_len > 0 && state.board.cards().len() != board_len {
            state.set_board(visible_board.to_vec())?;
            let b_mask = visible_board.iter().fold(0u64, |m, &c| m | card_bit(c));
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                if ((card_bit(c1) | card_bit(c2)) & b_mask) != 0 {
                    hero_reach[idx] = 0.0;
                }
            }
        }

        let chosen = if state.to_act == hero_seat {
            let dec = hero_agent.act_slumbot(
                hero_seat.to_slumbot_pos(),
                hero_hand,
                visible_board,
                &action_str,
                Some(hand_id),
            )?;
            let clamped = state.clamp_action(dec.action);
            // Update LBR's exact Bayesian posterior over Hero's range using Hero's true public policy!
            if let Ok((h_acts, h_probs)) = hero_agent
                .query_public_strategy_1326_for_seat(&action_str, visible_board, hero_seat)
            {
                if let Some(a_idx) = h_acts.iter().position(|&a| a == clamped) {
                    let row = &h_probs[a_idx * NUM_PRIVATE_COMBOS..(a_idx + 1) * NUM_PRIVATE_COMBOS];
                    let mut sum = 0.0f32;
                    for i in 0..NUM_PRIVATE_COMBOS {
                        hero_reach[i] *= row[i];
                        sum += hero_reach[i];
                    }
                    if sum > 1e-12 {
                        let inv = 1.0 / sum;
                        for r in &mut hero_reach {
                            *r *= inv;
                        }
                    }
                }
            }
            clamped
        } else {
            choose_lbr_action(
                hero_agent,
                &state,
                &action_str,
                visible_board,
                lbr_seat,
                lbr_hand,
                &hero_reach,
                mode,
                rng,
            )?
        };

        action_str.push_str(&chosen.to_slumbot_incr());
        let closed = state.apply_action(chosen)?;
        if closed && state.outcome == HandOutcome::Ongoing {
            action_str.push('/');
        }
    }

    let sb_net = match state.outcome {
        HandOutcome::Folded { winner } => match winner {
            Seat::Sb => state.bb_total_commit as f64,
            Seat::Bb => -(state.sb_total_commit as f64),
        },
        HandOutcome::Showdown => {
            let board = Board::new(full_board.to_vec())?;
            let prepared = PreparedTerminalBoard::new(&board)?;
            let sb_idx = prepared
                .combo_index(sb_hand.0, sb_hand.1)
                .ok_or_else(|| "SB combo conflicts with board".to_string())?;
            let bb_idx = prepared
                .combo_index(bb_hand.0, bb_hand.1)
                .ok_or_else(|| "BB combo conflicts with board".to_string())?;
            let s_sb = prepared.strength(sb_idx);
            let s_bb = prepared.strength(bb_idx);
            if s_sb > s_bb {
                state.bb_total_commit as f64
            } else if s_bb > s_sb {
                -(state.sb_total_commit as f64)
            } else {
                0.0
            }
        }
        HandOutcome::Ongoing => unreachable!(),
    };
    let lbr_net = match lbr_seat {
        Seat::Sb => sb_net,
        Seat::Bb => -sb_net,
    };
    let end_street = match state.street {
        HandStreet::Preflop => 0,
        HandStreet::Flop => 1,
        HandStreet::Turn => 2,
        HandStreet::River => 3,
    };
    if std::env::var_os("POKEDR_LBR_TRACE").is_some() && lbr_net.abs() >= 200.0 {
        let board_s: Vec<String> = full_board.iter().map(|c| c.to_string()).collect();
        println!(
            "  LBR_TRACE {hand_id} st={end_street} lbr_seat={lbr_seat:?} lbr_net={lbr_net:+.0} hero={}{} lbr={}{} board={} act={action_str}",
            hero_hand.0,
            hero_hand.1,
            lbr_hand.0,
            lbr_hand.1,
            board_s.join(""),
        );
    }
    Ok((lbr_net, end_street))
}

/// Evaluate a `SubgameConfig` against Lisý & Bowling (2017) Local Best Response over `pairs`
/// duplicate hand pairs (`2 * pairs` hands).
pub fn evaluate_lbr(
    hero_config: SubgameConfig,
    pairs: usize,
    seed: u64,
    mode: LbrMode,
    log_interval: usize,
) -> Result<LbrReport, String> {
    let started = Instant::now();
    let mut hero = HunlAgent::with_config(hero_config, seed);
    let mut rng = SplitMix::new(seed.wrapping_add(0x1234_5678));
    let mut pair_lbr_bb_per_hand: Vec<f64> = Vec::with_capacity(pairs);
    let mut total_lbr_chips = 0.0f64;
    let mut street_counts = [0usize; 4];
    let mut street_lbr_chips = [0.0f64; 4];

    for p in 0..pairs {
        let (h1, h2, board) = rng.deal_9_cards();
        // Hand A: Hero = SB (h1), LBR = BB (h2)
        let (lbr_a, st_a) = play_lbr_hand(
            &mut hero,
            Seat::Sb,
            (h1[0], h1[1]),
            (h2[0], h2[1]),
            board,
            &format!("lbr_p{p}a"),
            mode,
            &mut rng,
        )?;
        // Hand B (Duplicate): Hero = BB (h2), LBR = SB (h1)
        let (lbr_b, st_b) = play_lbr_hand(
            &mut hero,
            Seat::Bb,
            (h1[0], h1[1]),
            (h2[0], h2[1]),
            board,
            &format!("lbr_p{p}b"),
            mode,
            &mut rng,
        )?;
        let pair_lbr = lbr_a + lbr_b;
        total_lbr_chips += pair_lbr;
        street_counts[st_a] += 1;
        street_counts[st_b] += 1;
        street_lbr_chips[st_a] += lbr_a;
        street_lbr_chips[st_b] += lbr_b;
        pair_lbr_bb_per_hand.push((pair_lbr / 2.0) / 100.0);

        let done = p + 1;
        if log_interval > 0 && (done % log_interval == 0 || done == pairs) {
            let (bb100, ci95) = bb100_ci95(&pair_lbr_bb_per_hand);
            println!(
                "lbr pairs={done}/{pairs} hands={} mode={mode:?} lbr_chips={total_lbr_chips:+.0} lbr_bb100={bb100:+.2}±{ci95:.2} lbr_mbb_h={:+.1} elapsed_s={:.1}",
                done * 2,
                bb100 * 10.0,
                started.elapsed().as_secs_f64()
            );
        }
    }

    let (lbr_bb_per_100, lbr_ci95_bb_per_100) = bb100_ci95(&pair_lbr_bb_per_hand);
    Ok(LbrReport {
        pairs,
        hands: pairs * 2,
        lbr_chips: total_lbr_chips,
        lbr_bb_per_100,
        lbr_ci95_bb_per_100,
        lbr_mbb_per_hand: lbr_bb_per_100 * 10.0,
        street_counts,
        street_lbr_chips,
        elapsed_s: started.elapsed().as_secs_f64(),
    })
}

fn bb100_ci95(per_pair_bb_per_hand: &[f64]) -> (f64, f64) {
    let n = per_pair_bb_per_hand.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = per_pair_bb_per_hand.iter().sum::<f64>() / n as f64;
    if n == 1 {
        return (mean * 100.0, 0.0);
    }
    let var = per_pair_bb_per_hand
        .iter()
        .map(|&x| (x - mean) * (x - mean))
        .sum::<f64>()
        / (n - 1) as f64;
    let se = (var / n as f64).sqrt();
    (mean * 100.0, 1.96 * se * 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::combo_index_1326;
    use crate::subgame::AgentMode;
    use std::str::FromStr;

    #[test]
    fn lbr_river_equity_matches_exact_showdown() {
        let all = all_1326_combos();
        let board = vec![
            Card::from_str("Ah").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("9s").unwrap(),
            Card::from_str("3h").unwrap(),
        ];
        let nuts = (Card::from_str("As").unwrap(), Card::from_str("Ad").unwrap());
        let air = (Card::from_str("6c").unwrap(), Card::from_str("4d").unwrap());
        let mut reach = [0.0f32; NUM_PRIVATE_COMBOS];
        let air_idx = combo_index_1326(air.0, air.1).unwrap();
        reach[air_idx] = 1.0;
        assert_eq!(all[air_idx], (air.0.min(air.1), air.0.max(air.1)));
        let eq = lbr_showdown_equity(nuts, &board, &reach);
        assert!((eq - 1.0).abs() < 1e-9, "AA set must beat 64o 100%: {eq}");
    }

    #[test]
    fn lbr_runs_duplicate_pair_cleanly() {
        let cfg = SubgameConfig::for_mode(AgentMode::FastEval);
        let rep = evaluate_lbr(cfg, 1, 7, LbrMode::PostflopFcpa, 0).unwrap();
        assert_eq!(rep.hands, 2);
        assert!(rep.lbr_bb_per_100.is_finite());
    }
}
