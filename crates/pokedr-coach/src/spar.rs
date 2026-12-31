use crate::factsheet::{AnalyzeRequest, analyze_spot};
use crate::meta::{NodeLockOverride, build_preflop_node_lock};
use crate::preset::{LEGEND_TOTAL_CHIPS, PayoutPreset, blind_level};
use crate::runtime::CoachRuntime;
use crate::spot::{
    CanonicalSpot, HeroSpec, PostflopActionInput, PostflopSpec, Precision, PreflopActionInput,
    SpotInput, SpotStreet, TableSpec, format_mtt_action, format_postflop_action,
    match_postflop_action_str, match_preflop_action_str, parse_seat_name, seat_names_for_n,
};
use pokedr_agent::{
    AgentMode, BeliefState, HandOutcome, HandStreet, HunlAction, HunlState, MttPreflopAction,
    MttPreflopSolution, MttPreflopSpot, MttReachedFlopLeaf, NUM_CLASSES_169, Seat, SubgameConfig,
    TournamentIcmSpec, class169_from_cards, solve_mtt_preflop, solve_mtt_preflop_locked,
    subgame::solve_street_anchored_subgame_with_plan_and_deadline,
};
use pokedr_core::terminal_cfv::evaluate_7_cards;
use pokedr_core::{Board, Card};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayStartRequest {
    #[serde(default = "default_preset")]
    pub preset: String,
    #[serde(default = "default_players")]
    pub players: usize,
    #[serde(default)]
    pub level: Option<u8>,
    #[serde(default)]
    pub stacks_bb: Option<Vec<f64>>,
    #[serde(default)]
    pub hero_seat: Option<String>,
    /// Opponent meta profile: `"gto_icm"`, `"overfold_reg"`, `"chipev_fish"`, `"mixed_2600"`.
    #[serde(default = "default_meta")]
    pub opponent_meta: String,
    #[serde(default)]
    pub seed: Option<u64>,
}

fn default_preset() -> String {
    "legend_base".to_string()
}
fn default_players() -> usize {
    6
}
fn default_meta() -> String {
    "gto_icm".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayStepRequest {
    pub hand_id: String,
    pub action: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparActionLogEntry {
    pub street: String,
    pub seat: String,
    pub action: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroDecisionAudit {
    pub street: String,
    pub spot_id: String,
    pub chosen_action: String,
    pub best_action: String,
    pub ev_loss_pt: f64,
    pub severity: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayStateResponse {
    pub hand_id: String,
    pub finished: bool,
    pub awaiting_hero: bool,
    pub street: String,
    pub preset: String,
    pub opponent_meta: String,
    pub seat_names: Vec<String>,
    pub stacks_bb: Vec<f64>,
    pub bb: u32,
    pub sb: u32,
    pub ante: u32,
    pub pot_bb: f64,
    pub hero_seat: String,
    pub hero_hand: String,
    pub board: Vec<String>,
    pub action_log: Vec<SparActionLogEntry>,
    pub legal_actions: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result_summary: Option<SparResultSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparResultSummary {
    pub reason: String,
    pub hero_start_stack_bb: f64,
    pub hero_end_stack_bb: f64,
    pub hero_rp_delta: f64,
    pub revealed_hands: Vec<(String, String)>,
    pub decisions_audit: Vec<HeroDecisionAudit>,
    pub total_ev_loss_pt: f64,
    pub worst_decision_spot_id: Option<String>,
}

#[derive(Clone)]
pub struct SparHandState {
    pub hand_id: String,
    pub preset: PayoutPreset,
    pub opponent_meta: String,
    pub seat_names: Vec<String>,
    pub start_stacks: Vec<u32>,
    pub sb: u32,
    pub bb: u32,
    pub ante: u32,
    pub fgs_depth: u8,
    pub hero_seat: usize,
    pub seat_cards: Vec<(Card, Card)>,
    pub runout_board: [Card; 5],
    pub rng_state: u64,
    pub pf_sol: Arc<MttPreflopSolution>,
    pub pf_key: String,
    pub pf_history_in: Vec<PreflopActionInput>,
    pub action_log: Vec<SparActionLogEntry>,
    pub decisions_audit: Vec<HeroDecisionAudit>,
    // Postflop state once HU flop is reached
    pub postflop: Option<SparPostflopState>,
    pub finished: bool,
    pub result_summary: Option<SparResultSummary>,
}

#[derive(Clone)]
pub struct SparPostflopState {
    pub oop_seat: usize,
    pub ip_seat: usize,
    pub hero_is_oop: bool,
    pub base_rem_stacks: Vec<f64>,
    pub state: HunlState,
    pub street_start_state: HunlState,
    pub street_start_belief: BeliefState,
    pub belief: BeliefState,
    pub street_actions: Vec<HunlAction>,
    pub history_in: Vec<PostflopActionInput>,
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

pub fn start_spar_hand(
    rt: &CoachRuntime,
    req: &PlayStartRequest,
) -> Result<PlayStateResponse, String> {
    let n = req.players.clamp(3, 6);
    let preset = PayoutPreset::from_name(&req.preset)?;
    let seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(20261230)
    });
    let mut rng = Rng(seed);
    let lvl_num = req.level.unwrap_or_else(|| match n {
        3 => 8,
        4 => 7,
        _ => 6,
    });
    let bl = blind_level(lvl_num)?;
    let stacks: Vec<u32> = if let Some(ref sbb) = req.stacks_bb {
        if sbb.len() != n {
            return Err(format!("stacks_bb length {} != players {n}", sbb.len()));
        }
        sbb.iter()
            .map(|&x| (x * bl.bb as f64).round().max(bl.bb as f64 * 2.0) as u32)
            .collect()
    } else {
        let base_each = LEGEND_TOTAL_CHIPS / n as u32;
        let raw: Vec<u32> = (0..n)
            .map(|_| {
                let pct = ((rng.next_u64() % 51) as i32) - 25;
                ((base_each as f64 * (1.0 + pct as f64 / 100.0)).round().max(bl.bb as f64 * 6.0))
                    as u32
            })
            .collect();
        let sum: f64 = raw.iter().map(|&x| x as f64).sum::<f64>().max(1.0);
        raw.into_iter()
            .map(|x| ((x as f64 / sum) * LEGEND_TOTAL_CHIPS as f64).round().max(bl.bb as f64 * 5.0) as u32)
            .collect()
    };

    let seat_names = seat_names_for_n(n);
    let hero_seat = match req.hero_seat.as_deref() {
        Some(s) => parse_seat_name(s, &seat_names)?,
        None => (rng.next_u64() as usize) % n,
    };

    // Deal real 52-card deck: 2 hole cards per seat + 5 board cards
    let mut deck = Card::deck();
    for i in (1..deck.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        deck.swap(i, j);
    }
    let mut seat_cards = Vec::with_capacity(n);
    for i in 0..n {
        seat_cards.push((deck[2 * i], deck[2 * i + 1]));
    }
    let runout_board = [
        deck[2 * n],
        deck[2 * n + 1],
        deck[2 * n + 2],
        deck[2 * n + 3],
        deck[2 * n + 4],
    ];

    let avg_bb = stacks.iter().map(|&s| s as f64).sum::<f64>() / (n as f64 * bl.bb as f64);
    let fgs_depth = if !preset.is_chipev && avg_bb <= 25.0 { 1 } else { 0 };

    // Build & solve preflop tree (using fast 2-way allin cap for interactive speed;
    // prune leading folded seats only if hero_seat > 0? No, for a full hand from UTG, solve full table
    // or if n >= 5 prune non-hero leading seats ONLY if they fold—actually at 2-way allin cap,
    // let's solve up to 4 active seats fast, or for 5-6 seats auto-fold UTG/(HJ) to keep latency < 3s!)
    let eq_table = rt.eq_table()?;
    let pvn = rt.pfvn()?;

    let mut init_folded = 0usize;
    let mut eff_stacks = stacks.clone();
    let mut dead_pot = 0u32;
    let mut init_log = Vec::new();
    let mut init_pf_hist = Vec::new();
    // For 5-6 handed tables, if Hero sits in late position (CO/BTN/SB/BB), simulate quick realistic
    // early-position folds when `hero_seat >= 2` to keep interactive sparring sub-3 seconds.
    if n >= 5 && hero_seat >= n.saturating_sub(4) {
        let max_skip = (n - 4).min(hero_seat);
        for s in 0..max_skip {
            let hc = class169_from_cards(seat_cards[s].0, seat_cards[s].1);
            // Only skip if early seat holds a realistic UTG/HJ fold (bottom ~82% of hands)
            if !is_early_open_hand(hc) && eff_stacks[s] > bl.ante {
                eff_stacks[s] -= bl.ante;
                dead_pot += bl.ante;
                init_folded += 1;
                init_log.push(SparActionLogEntry {
                    street: "preflop".to_string(),
                    seat: seat_names[s].clone(),
                    action: "Fold".to_string(),
                });
                init_pf_hist.push(PreflopActionInput {
                    seat: Some(seat_names[s].clone()),
                    action: "fold".to_string(),
                    to_bb: None,
                    to_chips: None,
                });
            } else {
                break;
            }
        }
    }

    let mut mtt_spot = MttPreflopSpot::new(
        eff_stacks,
        bl.sb,
        bl.bb,
        bl.ante,
        0,
        preset.solver_payouts_for(n),
    )
    .with_fgs_depth(fgs_depth)
    .with_stack_adaptive_3bet(true);
    mtt_spot.initial_folded_seats = init_folded;
    mtt_spot.dead_pot = dead_pot;
    mtt_spot.max_allin_players = 2;

    let base_gto = solve_mtt_preflop(mtt_spot.clone(), &pvn, Some(&eq_table), 70)?;
    let pf_sol = if req.opponent_meta.eq_ignore_ascii_case("gto_icm") || preset.is_chipev {
        Arc::new(base_gto)
    } else {
        let canon = CanonicalSpot::from_input(SpotInput {
            preset: preset.name.clone(),
            custom_payouts: None,
            table: TableSpec {
                stacks_bb: None,
                stacks: Some(stacks.clone()),
                level: Some(lvl_num),
                sb: Some(bl.sb),
                bb: Some(bl.bb),
                ante: Some(bl.ante),
                bb_ante: Some(0),
                fgs_depth: Some(fgs_depth),
                allow_any_seat_limp: Some(false),
                ..TableSpec::default()
            },
            hero: HeroSpec {
                seat: seat_names[hero_seat].clone(),
                hand: format!("{}{}", seat_cards[hero_seat].0, seat_cards[hero_seat].1),
            },
            street: SpotStreet::Preflop,
            preflop_history: init_pf_hist.clone(),
            postflop: None,
        })?;
        let lk = build_preflop_node_lock(
            &canon,
            &base_gto,
            &NodeLockOverride {
                opponent_profile: req.opponent_meta.clone(),
                target_node_key: None,
                fold_delta: 0.0,
                call_delta: 0.0,
                suppress_raises: false,
            },
            &pvn,
            None,
            &eq_table,
            2,
            60,
        )?;
        Arc::new(solve_mtt_preflop_locked(
            mtt_spot,
            &pvn,
            Some(&eq_table),
            40,
            Some(&lk),
        )?)
    };

    let hand_id = format!("hand_{:012x}", rng.next_u64() & 0xffff_ffff_ffff);
    let mut hand = SparHandState {
        hand_id: hand_id.clone(),
        preset,
        opponent_meta: req.opponent_meta.clone(),
        seat_names,
        start_stacks: stacks,
        sb: bl.sb,
        bb: bl.bb,
        ante: bl.ante,
        fgs_depth,
        hero_seat,
        seat_cards,
        runout_board,
        rng_state: rng.0,
        pf_sol,
        pf_key: String::new(),
        pf_history_in: init_pf_hist,
        action_log: init_log,
        decisions_audit: Vec::new(),
        postflop: None,
        finished: false,
        result_summary: None,
    };

    advance_until_hero_or_end(rt, &mut hand)?;
    let resp = build_play_response(&hand);
    rt.put_spar_hand(hand_id, hand);
    Ok(resp)
}

pub fn step_spar_hand(
    rt: &CoachRuntime,
    req: &PlayStepRequest,
) -> Result<PlayStateResponse, String> {
    let mut hand = rt
        .get_spar_hand(&req.hand_id)
        .ok_or_else(|| format!("hand_id {:?} not found; start one via `coach_play_start`", req.hand_id))?;
    if hand.finished {
        return Ok(build_play_response(&hand));
    }

    if hand.postflop.is_none() {
        // Hero preflop decision!
        let dec = hand
            .pf_sol
            .decision(&hand.pf_key)
            .ok_or_else(|| format!("unexpected preflop terminal at key={:?}", hand.pf_key))?
            .clone();
        if dec.seat != hand.hero_seat {
            return Err(format!("not hero's turn (actor is {})", dec.seat_name));
        }
        let a_idx = match_preflop_action_str(&req.action, &dec.actions, hand.bb).ok_or_else(|| {
            let avail: Vec<String> = dec
                .actions
                .iter()
                .map(|&a| format_mtt_action(a, hand.bb))
                .collect();
            format!("action {:?} does not match legal actions {:?}", req.action, avail)
        })?;
        let chosen = dec.actions[a_idx];
        let chosen_label = format_mtt_action(chosen, hand.bb);

        // Audit Hero's preflop decision immediately (and cache spot for post-hand review!)
        let hc = class169_from_cards(hand.seat_cards[hand.hero_seat].0, hand.seat_cards[hand.hero_seat].1);
        let n_acts = dec.actions.len();
        let best_idx = (0..n_acts)
            .max_by(|&a, &b| {
                dec.action_ev_169[a * NUM_CLASSES_169 + hc]
                    .total_cmp(&dec.action_ev_169[b * NUM_CLASSES_169 + hc])
            })
            .unwrap_or(0);
        let best_u = dec.action_ev_169[best_idx * NUM_CLASSES_169 + hc];
        let chosen_u = dec.action_ev_169[a_idx * NUM_CLASSES_169 + hc];
        let ev_loss = (best_u - chosen_u).max(0.0);
        let spot_in = SpotInput {
            preset: hand.preset.name.clone(),
            custom_payouts: None,
            table: TableSpec {
                stacks_bb: None,
                stacks: Some(hand.start_stacks.clone()),
                level: None,
                sb: Some(hand.sb),
                bb: Some(hand.bb),
                ante: Some(hand.ante),
                bb_ante: Some(0),
                fgs_depth: Some(hand.fgs_depth),
                allow_any_seat_limp: Some(false),
                ..TableSpec::default()
            },
            hero: HeroSpec {
                seat: hand.seat_names[hand.hero_seat].clone(),
                hand: format!("{}{}", hand.seat_cards[hand.hero_seat].0, hand.seat_cards[hand.hero_seat].1),
            },
            street: SpotStreet::Preflop,
            preflop_history: hand.pf_history_in.clone(),
            postflop: None,
        };
        let canon = CanonicalSpot::from_input(spot_in)?;
        rt.put_cached_solve(
            canon.spot_id.clone(),
            crate::runtime::CachedSolve {
                canonical: canon.clone(),
                preflop_solution: Some(Arc::clone(&hand.pf_sol)),
                preflop_node_key: Some(hand.pf_key.clone()),
                postflop: None,
                multiway_postflop: None,
            },
        );
        hand.decisions_audit.push(HeroDecisionAudit {
            street: "preflop".to_string(),
            spot_id: canon.spot_id,
            chosen_action: chosen_label.clone(),
            best_action: format_mtt_action(dec.actions[best_idx], hand.bb),
            ev_loss_pt: round3(ev_loss),
            severity: crate::factsheet::severity_from_loss_pt(ev_loss, hand.preset.is_chipev)
                .to_string(),
        });

        let hero_seat = hand.hero_seat;
        apply_preflop_action(&mut hand, hero_seat, chosen);
    } else {
        // Hero postflop decision!
        let pf = hand.postflop.as_ref().unwrap().clone();
        let hero_hunl = if pf.hero_is_oop { Seat::Bb } else { Seat::Sb };
        if pf.state.to_act != hero_hunl {
            return Err("not hero's turn postflop".to_string());
        }
        // Build current postflop SpotInput & audit Hero's decision via `analyze_spot` (caches warm!)
        let street_enum = match pf.state.street {
            HandStreet::Flop => SpotStreet::Flop,
            HandStreet::Turn => SpotStreet::Turn,
            _ => SpotStreet::River,
        };
        let spot_in = SpotInput {
            preset: hand.preset.name.clone(),
            custom_payouts: None,
            table: TableSpec {
                stacks_bb: None,
                stacks: Some(hand.start_stacks.clone()),
                level: None,
                sb: Some(hand.sb),
                bb: Some(hand.bb),
                ante: Some(hand.ante),
                bb_ante: Some(0),
                fgs_depth: Some(hand.fgs_depth),
                allow_any_seat_limp: Some(false),
                ..TableSpec::default()
            },
            hero: HeroSpec {
                seat: hand.seat_names[hand.hero_seat].clone(),
                hand: format!("{}{}", hand.seat_cards[hand.hero_seat].0, hand.seat_cards[hand.hero_seat].1),
            },
            street: street_enum,
            preflop_history: hand.pf_history_in.clone(),
            postflop: Some(PostflopSpec {
                board: pf.state.board.cards().iter().map(|c| c.to_string()).collect(),
                history: pf.history_in.clone(),
            }),
        };
        let fs = analyze_spot(
            rt,
            &AnalyzeRequest {
                spot_id: None,
                spot: Some(spot_in),
                hero_action: Some(req.action.clone()),
                precision: Precision::Fast,
                include_chipev_diff: false,
                include_static_icm_diff: "never".to_string(),
                include_meta_matrix: false,
            },
        )?;
        let cached = rt
            .get_cached_solve(&fs.spot_id)
            .and_then(|c| c.postflop)
            .ok_or_else(|| "postflop solve not cached".to_string())?;
        let st = &cached.target_state;
        let idx = match_postflop_action_str(
            &req.action,
            &cached.solved_root.actions,
            st.big_blind,
            st.pot,
            st.to_call(),
            st.max_street_commit(st.to_act),
        )
        .ok_or_else(|| format!("invalid postflop action {:?}", req.action))?;
        let ha = cached.solved_root.actions[idx];
        let label = format_postflop_action(
            ha,
            st.big_blind,
            st.pot,
            st.to_call(),
            st.max_street_commit(st.to_act),
        );
        let ha_orig = match ha {
            HunlAction::BetTo(amt) if st.big_blind != hand.bb && st.big_blind > 0 => {
                let scaled = (amt as f64 * hand.bb as f64 / st.big_blind as f64).round() as u32;
                let pf_st = &hand.postflop.as_ref().unwrap().state;
                pf_st.clamp_action(HunlAction::BetTo(scaled.max(1)))
            }
            other => other,
        };
        hand.decisions_audit.push(HeroDecisionAudit {
            street: street_enum.as_str().to_string(),
            spot_id: fs.spot_id,
            chosen_action: label.clone(),
            best_action: fs.hero_decision.best_action,
            ev_loss_pt: fs.hero_decision.ev_loss_pt.unwrap_or(0.0),
            severity: fs
                .hero_decision
                .severity
                .unwrap_or_else(|| "optimal".to_string()),
        });
        let probs = cached.solved_root.combo_probs_for_observed_action(ha);
        let combos = cached.solved_root.combos.clone();
        apply_postflop_action(&mut hand, ha_orig, &label, Some((&combos, &probs)))?;
    }

    advance_until_hero_or_end(rt, &mut hand)?;
    let resp = build_play_response(&hand);
    rt.put_spar_hand(req.hand_id.clone(), hand);
    Ok(resp)
}

fn advance_until_hero_or_end(rt: &CoachRuntime, hand: &mut SparHandState) -> Result<(), String> {
    let mut rng = Rng(hand.rng_state);
    loop {
        if hand.finished {
            break;
        }
        if hand.postflop.is_none() {
            // Preflop advancement
            if let Some(dec) = hand.pf_sol.decision(&hand.pf_key).cloned() {
                if dec.seat == hand.hero_seat {
                    break;
                }
                let hc = class169_from_cards(hand.seat_cards[dec.seat].0, hand.seat_cards[dec.seat].1);
                let n_acts = dec.actions.len();
                let u = rng.next_f64();
                let mut acc = 0.0f64;
                let mut pick = n_acts - 1;
                for a in 0..n_acts {
                    acc += dec.action_probs[a * NUM_CLASSES_169 + hc] as f64;
                    if u <= acc {
                        pick = a;
                        break;
                    }
                }
                let chosen = dec.actions[pick];
                apply_preflop_action(hand, dec.seat, chosen);
            } else {
                // Reached a preflop terminal! Check if it's a HU Flop leaf involving Hero!
                if let Some(leaf) = hand
                    .pf_sol
                    .flop_leaves
                    .iter()
                    .find(|l| l.key == hand.pf_key)
                    .cloned()
                {
                    if leaf.oop_seat == hand.hero_seat || leaf.ip_seat == hand.hero_seat {
                        enter_postflop_flop(hand, &leaf)?;
                        continue;
                    }
                }
                // Otherwise settle preflop fold / all-in showdown / Hero-folded hand!
                settle_preflop_terminal(hand)?;
                break;
            }
        } else {
            // Postflop advancement
            let pf = hand.postflop.as_ref().unwrap().clone();
            match pf.state.outcome {
                HandOutcome::Folded { winner } => {
                    settle_postflop_terminal(hand, Some(winner))?;
                    break;
                }
                HandOutcome::Showdown => {
                    settle_postflop_terminal(hand, None)?;
                    break;
                }
                HandOutcome::Ongoing => {}
            }
            if pf.state.is_all_in() {
                settle_postflop_terminal(hand, None)?;
                break;
            }
            // Check if street transitioned and needs new board card dealt
            let needed_cards = match pf.state.street {
                HandStreet::Flop => 3,
                HandStreet::Turn => 4,
                HandStreet::River => 5,
                HandStreet::Preflop => 0,
            };
            if pf.state.board.cards().len() < needed_cards {
                let pf_mut = hand.postflop.as_mut().unwrap();
                let next_cards = hand.runout_board[0..needed_cards].to_vec();
                let next_board = Board::new(next_cards.clone())?;
                pf_mut.state.set_board(next_cards)?;
                pf_mut.belief.remove_board_conflicts(&next_board);
                pf_mut.street_start_state = pf_mut.state.clone();
                pf_mut.street_start_belief = pf_mut.belief.clone();
                pf_mut.street_actions.clear();
                continue;
            }
            let hero_hunl = if pf.hero_is_oop { Seat::Bb } else { Seat::Sb };
            if pf.state.to_act == hero_hunl {
                break;
            }
            // AI postflop turn: solve current street and sample AI action for AI's real cards
            let ai_seat_idx = if pf.hero_is_oop { pf.ip_seat } else { pf.oop_seat };
            let ai_cards = hand.seat_cards[ai_seat_idx];
            let (ai_act, label, combos, probs) = solve_ai_postflop_action(rt, hand, ai_cards, &mut rng)?;
            apply_postflop_action(hand, ai_act, &label, Some((&combos, &probs)))?;
        }
    }
    hand.rng_state = rng.0;
    Ok(())
}

fn apply_preflop_action(hand: &mut SparHandState, seat: usize, act: MttPreflopAction) {
    let label = format_mtt_action(act, hand.bb);
    hand.action_log.push(SparActionLogEntry {
        street: "preflop".to_string(),
        seat: hand.seat_names[seat].clone(),
        action: label,
    });
    let (act_name, to_chips) = match act {
        MttPreflopAction::Fold => ("fold", None),
        MttPreflopAction::Check => ("check", None),
        MttPreflopAction::Call => ("call", None),
        MttPreflopAction::Open(t) => ("open", Some(t)),
        MttPreflopAction::ThreeBet(t) => ("3bet", Some(t)),
        MttPreflopAction::FourBet(t) => ("4bet", Some(t)),
        MttPreflopAction::AllIn(t) => ("allin", Some(t)),
    };
    hand.pf_history_in.push(PreflopActionInput {
        seat: Some(hand.seat_names[seat].clone()),
        action: act_name.to_string(),
        to_bb: None,
        to_chips,
    });
    let tag = act.short_tag();
    if hand.pf_key.is_empty() {
        hand.pf_key = tag;
    } else {
        hand.pf_key.push('-');
        hand.pf_key.push_str(&tag);
    }
}

fn enter_postflop_flop(hand: &mut SparHandState, leaf: &MttReachedFlopLeaf) -> Result<(), String> {
    let flop_board = Board::new(hand.runout_board[0..3].to_vec())?;
    let st = HunlState {
        small_blind: hand.sb,
        big_blind: hand.bb,
        initial_stack: leaf.oop_stack.min(leaf.ip_stack),
        street: HandStreet::Flop,
        board: flop_board.clone(),
        pot: leaf.pot,
        sb_stack: leaf.ip_stack,
        bb_stack: leaf.oop_stack,
        sb_street_commit: 0,
        bb_street_commit: 0,
        sb_total_commit: 0,
        bb_total_commit: 0,
        last_raise_size: hand.bb,
        raises_this_street: 0,
        actions_this_street: 0,
        checks_this_street: 0,
        last_aggressor: None,
        can_donk: leaf.can_donk,
        to_act: Seat::Bb,
        outcome: HandOutcome::Ongoing,
        history: Vec::new(),
    };
    let mut belief = BeliefState::from_preflop_reaches_169(&leaf.ip_range_169, &leaf.oop_range_169);
    belief.remove_board_conflicts(&flop_board);
    hand.postflop = Some(SparPostflopState {
        oop_seat: leaf.oop_seat,
        ip_seat: leaf.ip_seat,
        hero_is_oop: leaf.oop_seat == hand.hero_seat,
        base_rem_stacks: leaf.base_rem_stacks.clone(),
        street_start_state: st.clone(),
        state: st,
        street_start_belief: belief.clone(),
        belief,
        street_actions: Vec::new(),
        history_in: Vec::new(),
    });
    Ok(())
}

fn solve_ai_postflop_action(
    rt: &CoachRuntime,
    hand: &SparHandState,
    ai_cards: (Card, Card),
    rng: &mut Rng,
) -> Result<(HunlAction, String, Vec<pokedr_core::ComboWeight>, Vec<f32>), String> {
    let pf = hand.postflop.as_ref().unwrap();
    let other_stacks: Vec<f64> = pf
        .base_rem_stacks
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != pf.oop_seat && i != pf.ip_seat && pf.base_rem_stacks[i] > 0.0)
        .map(|(_, &s)| s)
        .collect();
    let icm_spec = if hand.preset.is_chipev {
        None
    } else {
        Some(
            TournamentIcmSpec::new(
                other_stacks,
                hand.preset.solver_payouts_for(hand.start_stacks.len()),
            )
            .with_fgs_depth(hand.fgs_depth)
            .with_blinds(hand.sb as f64, hand.bb as f64, hand.ante as f64, 0.0)
            .with_table_seat_order(pf.base_rem_stacks.clone(), pf.oop_seat, pf.ip_seat),
        )
    };
    let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
    cfg.flop_leaf_evaluator = rt.flop_vnet()?;
    cfg.flop_sizing_prior_net = rt.flop_critic()?;
    cfg.turn_sizing_prior_net = rt.turn_critic()?;
    cfg.icm = icm_spec;
    cfg.enable_tournament_sizing = true;
    cfg.export_action_evs = false;

    let iters = match pf.street_start_state.street {
        HandStreet::Flop => 48,
        HandStreet::Turn => 32,
        _ => 256,
    };
    let solved_tree = solve_street_anchored_subgame_with_plan_and_deadline(
        &pf.street_start_state,
        &pf.street_start_belief,
        &pf.street_actions,
        Some(pf.state.to_act),
        None,
        &cfg,
        Some(iters),
        false,
        false,
        None,
        None,
        None,
        0,
        None,
    )?;
    let step = solved_tree
        .path_steps
        .get(pf.street_actions.len())
        .or_else(|| solved_tree.path_steps.last())
        .ok_or_else(|| "empty path_steps in AI postflop turn".to_string())?;
    let root = step.to_solved_root(
        solved_tree.street,
        pf.street_start_state.pot,
        solved_tree.iterations,
        solved_tree.elapsed_ms,
        None,
    );
    let probs = root.action_probs_for_hand_on_board(Some(&pf.state.board), ai_cards.0, ai_cards.1);
    let u = rng.next_f64();
    let mut acc = 0.0f64;
    let mut chosen = root.actions[0];
    for &(act, p) in &probs {
        acc += p as f64;
        if u <= acc {
            chosen = act;
            break;
        }
    }
    let label = format_postflop_action(
        chosen,
        hand.bb,
        pf.state.pot,
        pf.state.to_call(),
        pf.state.max_street_commit(pf.state.to_act),
    );
    let combo_probs = root.combo_probs_for_observed_action(chosen);
    Ok((chosen, label, root.combos, combo_probs))
}

fn apply_postflop_action(
    hand: &mut SparHandState,
    act: HunlAction,
    label: &str,
    belief_update: Option<(&[pokedr_core::ComboWeight], &[f32])>,
) -> Result<(), String> {
    let pf = hand.postflop.as_mut().unwrap();
    let street_str = match pf.state.street {
        HandStreet::Flop => "flop",
        HandStreet::Turn => "turn",
        _ => "river",
    };
    let actor_seat_idx = match pf.state.to_act {
        Seat::Bb => pf.oop_seat,
        Seat::Sb => pf.ip_seat,
    };
    if let Some((combos, probs)) = belief_update {
        pf.belief.update_with_combo_probs_on_board(
            pf.state.to_act,
            Some(&pf.state.board),
            combos,
            probs,
            0.0,
        );
    }
    let (act_name, amt_chips) = match act {
        HunlAction::Fold => ("fold", None),
        HunlAction::Check => ("check", None),
        HunlAction::Call => ("call", None),
        HunlAction::BetTo(t) => ("bet", Some(t)),
    };
    pf.history_in.push(PostflopActionInput {
        street: street_str.to_string(),
        seat: Some(hand.seat_names[actor_seat_idx].clone()),
        action: act_name.to_string(),
        amount_bb: None,
        amount_chips: amt_chips,
        amount_pct_pot: None,
    });
    pf.street_actions.push(act);
    pf.state.apply_action(act)?;
    hand.action_log.push(SparActionLogEntry {
        street: street_str.to_string(),
        seat: hand.seat_names[actor_seat_idx].clone(),
        action: label.to_string(),
    });
    Ok(())
}

fn settle_preflop_terminal(hand: &mut SparHandState) -> Result<(), String> {
    let n = hand.start_stacks.len();
    let final_stacks: Vec<f64>;
    let mut folded = vec![false; n];
    let mut live_bets = vec![0u32; n];
    let mut indiv_antes = vec![0u32; n];
    let sb_seat = n - 2;
    let bb_seat = n - 1;
    live_bets[sb_seat] = hand.sb.min(hand.start_stacks[sb_seat]);
    live_bets[bb_seat] = hand.bb.min(hand.start_stacks[bb_seat]);
    for i in 0..n {
        let rem = hand.start_stacks[i].saturating_sub(live_bets[i]);
        indiv_antes[i] = hand.ante.min(rem);
    }
    for entry in &hand.pf_history_in {
        let Some(ref sn) = entry.seat else { continue };
        let Ok(s) = parse_seat_name(sn, &hand.seat_names) else { continue };
        let highest = live_bets.iter().copied().max().unwrap_or(0);
        let max_live = hand.start_stacks[s].saturating_sub(indiv_antes[s]);
        match entry.action.as_str() {
            "fold" => folded[s] = true,
            "check" => {}
            "call" => live_bets[s] = highest.min(max_live),
            _ => {
                if let Some(t) = entry.to_chips {
                    live_bets[s] = t.min(max_live);
                }
            }
        }
    }
    let alive: Vec<usize> = (0..n).filter(|&i| !folded[i]).collect();
    let mut revealed = Vec::new();
    let reason = if alive.len() <= 1 {
        let w = alive.first().copied().unwrap_or(bb_seat);
        final_stacks = pokedr_agent::icm_preflop::settle_side_pots_exact(
            &hand.start_stacks,
            &live_bets,
            &indiv_antes,
            &vec![0u32; n],
            &[&[w]],
        );
        format!("{} won uncontested preflop", hand.seat_names[w])
    } else {
        // Preflop showdown (all-in or hero folded)
        let mut ranked: Vec<(usize, u64)> = alive
            .iter()
            .map(|&s| {
                let (c1, c2) = hand.seat_cards[s];
                revealed.push((hand.seat_names[s].clone(), format!("{c1}{c2}")));
                let cards7 = [
                    c1,
                    c2,
                    hand.runout_board[0],
                    hand.runout_board[1],
                    hand.runout_board[2],
                    hand.runout_board[3],
                    hand.runout_board[4],
                ];
                (s, evaluate_7_cards(cards7))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1));
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut last_rank: Option<u64> = None;
        for (s, rank) in ranked {
            if last_rank == Some(rank) {
                if let Some(last) = groups.last_mut() {
                    last.push(s);
                    continue;
                }
            }
            groups.push(vec![s]);
            last_rank = Some(rank);
        }
        let slices: Vec<&[usize]> = groups.iter().map(|g| g.as_slice()).collect();
        final_stacks = pokedr_agent::icm_preflop::settle_side_pots_exact(
            &hand.start_stacks,
            &live_bets,
            &indiv_antes,
            &vec![0u32; n],
            &slices,
        );
        "Preflop showdown".to_string()
    };

    finalize_hand(hand, &final_stacks, reason, revealed)
}

fn settle_postflop_terminal(hand: &mut SparHandState, fold_winner: Option<Seat>) -> Result<(), String> {
    let pf = hand.postflop.as_ref().unwrap().clone();
    let mut final_stacks = pf.base_rem_stacks.clone();
    final_stacks[pf.oop_seat] = pf.state.bb_stack as f64;
    final_stacks[pf.ip_seat] = pf.state.sb_stack as f64;
    let pot = pf.state.pot as f64;
    let mut revealed = Vec::new();

    let reason = if let Some(w_seat) = fold_winner {
        let w_idx = match w_seat {
            Seat::Bb => pf.oop_seat,
            Seat::Sb => pf.ip_seat,
        };
        final_stacks[w_idx] += pot;
        format!("{} won postflop by fold", hand.seat_names[w_idx])
    } else {
        let (oc1, oc2) = hand.seat_cards[pf.oop_seat];
        let (ic1, ic2) = hand.seat_cards[pf.ip_seat];
        revealed.push((hand.seat_names[pf.oop_seat].clone(), format!("{oc1}{oc2}")));
        revealed.push((hand.seat_names[pf.ip_seat].clone(), format!("{ic1}{ic2}")));
        let o_rank = evaluate_7_cards([
            oc1,
            oc2,
            hand.runout_board[0],
            hand.runout_board[1],
            hand.runout_board[2],
            hand.runout_board[3],
            hand.runout_board[4],
        ]);
        let i_rank = evaluate_7_cards([
            ic1,
            ic2,
            hand.runout_board[0],
            hand.runout_board[1],
            hand.runout_board[2],
            hand.runout_board[3],
            hand.runout_board[4],
        ]);
        if o_rank > i_rank {
            final_stacks[pf.oop_seat] += pot;
            format!("{} won at showdown", hand.seat_names[pf.oop_seat])
        } else if i_rank > o_rank {
            final_stacks[pf.ip_seat] += pot;
            format!("{} won at showdown", hand.seat_names[pf.ip_seat])
        } else {
            final_stacks[pf.oop_seat] += 0.5 * pot;
            final_stacks[pf.ip_seat] += 0.5 * pot;
            "Split pot at showdown".to_string()
        }
    };

    finalize_hand(hand, &final_stacks, reason, revealed)
}

fn finalize_hand(
    hand: &mut SparHandState,
    final_stacks: &[f64],
    reason: String,
    revealed_hands: Vec<(String, String)>,
) -> Result<(), String> {
    let start_f: Vec<f64> = hand.start_stacks.iter().map(|&s| s as f64).collect();
    let payouts = hand.preset.solver_payouts_for(hand.start_stacks.len());
    let eq_start = pokedr_agent::fgs::tournament_equities(
        &start_f,
        &payouts,
        hand.sb as f64,
        hand.bb as f64,
        hand.ante as f64,
        0.0,
        hand.fgs_depth,
    )?;
    let eq_end = pokedr_agent::fgs::terminal_tournament_equities(
        final_stacks,
        &start_f,
        &payouts,
        hand.sb as f64,
        hand.bb as f64,
        hand.ante as f64,
        0.0,
        hand.fgs_depth,
    )?;
    let rp_delta = eq_end[hand.hero_seat] - eq_start[hand.hero_seat];
    let total_loss: f64 = hand.decisions_audit.iter().map(|d| d.ev_loss_pt).sum();
    let worst_id = hand
        .decisions_audit
        .iter()
        .max_by(|a, b| a.ev_loss_pt.total_cmp(&b.ev_loss_pt))
        .map(|d| d.spot_id.clone());

    hand.finished = true;
    hand.result_summary = Some(SparResultSummary {
        reason,
        hero_start_stack_bb: round1(hand.start_stacks[hand.hero_seat] as f64 / hand.bb as f64),
        hero_end_stack_bb: round1(final_stacks[hand.hero_seat] / hand.bb as f64),
        hero_rp_delta: round3(rp_delta),
        revealed_hands,
        decisions_audit: hand.decisions_audit.clone(),
        total_ev_loss_pt: round3(total_loss),
        worst_decision_spot_id: worst_id,
    });
    Ok(())
}

fn build_play_response(hand: &SparHandState) -> PlayStateResponse {
    let bb_f = hand.bb as f64;
    let (street, pot_bb, board, legal_actions, awaiting_hero) = if hand.finished {
        let b = if let Some(ref pf) = hand.postflop {
            pf.state.board.cards().iter().map(|c| c.to_string()).collect()
        } else if hand
            .result_summary
            .as_ref()
            .is_some_and(|r| !r.revealed_hands.is_empty())
        {
            hand.runout_board.iter().map(|c| c.to_string()).collect()
        } else {
            Vec::new()
        };
        ("finished".to_string(), 0.0, b, Vec::new(), false)
    } else if let Some(ref pf) = hand.postflop {
        let st_str = match pf.state.street {
            HandStreet::Flop => "flop",
            HandStreet::Turn => "turn",
            _ => "river",
        };
        let to_call = pf.state.to_call();
        let max_to = pf.state.max_street_commit(pf.state.to_act);
        let legal = if to_call == 0 {
            vec![
                "Check".into(),
                format!("Bet(33%p / {:.1}BB)", 0.33 * pf.state.pot as f64 / bb_f),
                format!("Bet(67%p / {:.1}BB)", 0.67 * pf.state.pot as f64 / bb_f),
                format!("AllIn({:.1}BB)", max_to as f64 / bb_f),
            ]
        } else {
            vec![
                "Fold".into(),
                "Call".into(),
                format!("AllIn({:.1}BB)", max_to as f64 / bb_f),
            ]
        };
        (
            st_str.to_string(),
            round2(pf.state.pot as f64 / bb_f),
            pf.state.board.cards().iter().map(|c| c.to_string()).collect(),
            legal,
            true,
        )
    } else {
        let legal = hand
            .pf_sol
            .decision(&hand.pf_key)
            .map(|d| {
                d.actions
                    .iter()
                    .map(|&a| format_mtt_action(a, hand.bb))
                    .collect()
            })
            .unwrap_or_default();
        let pot_bb = round2((hand.sb + hand.bb + hand.ante * hand.start_stacks.len() as u32) as f64 / bb_f);
        ("preflop".to_string(), pot_bb, Vec::new(), legal, true)
    };

    PlayStateResponse {
        hand_id: hand.hand_id.clone(),
        finished: hand.finished,
        awaiting_hero,
        street,
        preset: hand.preset.name.clone(),
        opponent_meta: hand.opponent_meta.clone(),
        seat_names: hand.seat_names.clone(),
        stacks_bb: hand
            .start_stacks
            .iter()
            .map(|&s| round1(s as f64 / bb_f))
            .collect(),
        bb: hand.bb,
        sb: hand.sb,
        ante: hand.ante,
        pot_bb,
        hero_seat: hand.seat_names[hand.hero_seat].clone(),
        hero_hand: format!(
            "{}{}",
            hand.seat_cards[hand.hero_seat].0, hand.seat_cards[hand.hero_seat].1
        ),
        board,
        action_log: hand.action_log.clone(),
        legal_actions,
        result_summary: hand.result_summary.clone(),
    }
}

fn is_early_open_hand(class_idx: usize) -> bool {
    let hc = pokedr_agent::class169_from_index(class_idx);
    if hc.is_pair() {
        return hc.high >= 5; // 77+
    }
    if hc.high == 12 {
        return (hc.suited && hc.low >= 7) || hc.low >= 9; // A9s+, AJo+
    }
    hc.suited && hc.high >= 10 && hc.low >= 8 // KTs+, QTs+, KQs
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
