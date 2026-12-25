use pokedr_agent::{
    AgentMode, DatasetGenConfig, HandClass169, HandOutcome, HandStreet, HunlAction, HunlAgent,
    HunlState, PreflopBlueprint, Seat, SubgameConfig, default_preflop_blueprint,
    generate_cfv_dataset, load_leaf_evaluator, solve_preflop_blueprint,
};
use pokedr_core::terminal_cfv::PreparedTerminalBoard;
use pokedr_core::{Board, Card, DepthLimit, Street};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Deserialize)]
struct StdioRequest {
    client_pos: u8,
    hole_cards: [String; 2],
    #[serde(default)]
    board: Vec<String>,
    #[serde(default)]
    action: String,
    #[serde(default)]
    hand_id: Option<String>,
}

#[derive(Debug, Serialize)]
struct StdioResponse {
    incr: String,
    street: String,
    iterations: u32,
    elapsed_ms: f64,
    distribution: Vec<(String, f32)>,
}

#[derive(Debug, Serialize)]
struct StdioError {
    error: String,
}

pub fn parse_agent_mode(mode: &str) -> Result<AgentMode, String> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "fast" | "fast-eval" | "fasteval" => Ok(AgentMode::FastEval),
        "match" | "strong" => Ok(AgentMode::Match),
        other => Err(format!("unknown agent mode {other:?} (expected fast or match)")),
    }
}

pub fn build_agent_config(
    mode: &str,
    preflop_bp: Option<&PathBuf>,
    turn_vnet: Option<&PathBuf>,
    flop_vnet: Option<&PathBuf>,
) -> Result<SubgameConfig, String> {
    let agent_mode = parse_agent_mode(mode)?;
    let mut cfg = SubgameConfig::for_mode(agent_mode);
    if let Some(path) = preflop_bp {
        let bp = if path.as_os_str() == "auto" {
            default_preflop_blueprint()
        } else {
            Arc::new(PreflopBlueprint::load_file(path)?)
        };
        cfg.preflop_blueprint = Some(bp);
    }
    if let Some(path) = turn_vnet {
        let eval = load_leaf_evaluator(path)?;
        cfg.turn_leaf_evaluator = Some(eval);
        cfg.turn_depth_limit = DepthLimit::AfterChance(Street::River);
    }
    if let Some(path) = flop_vnet {
        let eval = load_leaf_evaluator(path)?;
        cfg.flop_leaf_evaluator = Some(eval);
        cfg.flop_depth_limit = DepthLimit::AfterChance(Street::Turn);
    }
    Ok(cfg)
}

pub fn run_solve_preflop(
    iterations: u32,
    boards: usize,
    seed: u64,
    out_path: PathBuf,
) -> Result<(), String> {
    let started = Instant::now();
    let bp = solve_preflop_blueprint(iterations, boards, seed);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    bp.save_file(&out_path)?;
    let s = bp.summary_stats();
    println!(
        "preflop_done iterations={} boards={} nodes={} exploitability={:.4}bb/100 elapsed_s={:.2} out={}",
        bp.iterations,
        boards,
        bp.nodes.len(),
        bp.exploitability_bb100,
        started.elapsed().as_secs_f64(),
        out_path.display()
    );
    println!(
        "  SB first-in: open={:.1}% limp={:.1}% fold={:.1}%",
        s.sb_open_rate * 100.0,
        s.sb_limp_rate * 100.0,
        s.sb_fold_rate * 100.0
    );
    println!(
        "  BB vs 2.5bb: 3bet={:.1}% call={:.1}% fold={:.1}%",
        s.bb_vs_250_3bet_rate * 100.0,
        s.bb_vs_250_call_rate * 100.0,
        s.bb_vs_250_fold_rate * 100.0
    );
    println!(
        "  SB vs 10bb 3bet: 4bet={:.1}% call={:.1}% fold={:.1}%",
        s.sb_vs_3bet_4bet_rate * 100.0,
        s.sb_vs_3bet_call_rate * 100.0,
        s.sb_vs_3bet_fold_rate * 100.0
    );
    Ok(())
}

pub fn run_agent_stdio(
    mode: &str,
    seed: u64,
    preflop_bp: Option<PathBuf>,
    turn_vnet: Option<PathBuf>,
    flop_vnet: Option<PathBuf>,
) -> Result<(), String> {
    let cfg = build_agent_config(mode, preflop_bp.as_ref(), turn_vnet.as_ref(), flop_vnet.as_ref())?;
    let mut agent = HunlAgent::with_config(cfg, seed);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("failed to read stdin: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response_json = match handle_stdio_line(&mut agent, trimmed) {
            Ok(resp) => serde_json::to_string(&resp)
                .map_err(|e| format!("failed to serialize response: {e}"))?,
            Err(err) => serde_json::to_string(&StdioError { error: err })
                .map_err(|e| format!("failed to serialize error: {e}"))?,
        };
        writeln!(out, "{response_json}").map_err(|e| format!("failed to write stdout: {e}"))?;
        out.flush().map_err(|e| format!("failed to flush stdout: {e}"))?;
    }
    Ok(())
}

fn handle_stdio_line(agent: &mut HunlAgent, line: &str) -> Result<StdioResponse, String> {
    let req: StdioRequest =
        serde_json::from_str(line).map_err(|e| format!("invalid JSON request: {e}"))?;
    let c1 = Card::from_str(&req.hole_cards[0])?;
    let c2 = Card::from_str(&req.hole_cards[1])?;
    let board: Vec<Card> = req
        .board
        .iter()
        .map(|s| Card::from_str(s))
        .collect::<Result<Vec<_>, _>>()?;
    let decision = agent.act_slumbot(
        req.client_pos,
        (c1, c2),
        &board,
        &req.action,
        req.hand_id.as_deref(),
    )?;
    Ok(StdioResponse {
        incr: decision.action.to_slumbot_incr(),
        street: format!("{:?}", decision.street).to_ascii_lowercase(),
        iterations: decision.solver_iterations,
        elapsed_ms: decision.elapsed_ms,
        distribution: decision
            .distribution
            .into_iter()
            .map(|(a, p)| (a.to_slumbot_incr(), p))
            .collect(),
    })
}

#[derive(Debug, Clone, Copy)]
struct SimpleRng(u64);

impl SimpleRng {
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

enum ArenaBot {
    Pokedr(HunlAgent),
    CallStation,
    Random(SimpleRng),
    Tag(SimpleRng),
}

impl ArenaBot {
    fn from_name(name: &str, seed: u64) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "fast" | "fast-eval" | "fasteval" => Ok(Self::Pokedr(HunlAgent::new(AgentMode::FastEval, seed))),
            "match" | "strong" => Ok(Self::Pokedr(HunlAgent::new(AgentMode::Match, seed))),
            "call-station" | "callstation" | "station" => Ok(Self::CallStation),
            "random" => Ok(Self::Random(SimpleRng::new(seed))),
            "tag" => Ok(Self::Tag(SimpleRng::new(seed))),
            other => Err(format!(
                "unknown villain {other:?} (expected fast, match, call-station, random, or tag)"
            )),
        }
    }

    fn clear_hand(&mut self) {
        if let Self::Pokedr(agent) = self {
            agent.clear_hand_cache();
        }
    }

    fn act(
        &mut self,
        seat: Seat,
        hand: (Card, Card),
        board: &[Card],
        state: &HunlState,
        action_str: &str,
        hand_id: &str,
    ) -> Result<(HunlAction, f64), String> {
        match self {
            Self::Pokedr(agent) => {
                let t0 = Instant::now();
                let d = agent.act_slumbot(
                    seat.to_slumbot_pos(),
                    hand,
                    board,
                    action_str,
                    Some(hand_id),
                )?;
                Ok((d.action, t0.elapsed().as_secs_f64() * 1000.0))
            }
            Self::CallStation => {
                let act = if state.to_call() > 0 {
                    HunlAction::Call
                } else {
                    HunlAction::Check
                };
                Ok((state.clamp_action(act), 0.0))
            }
            Self::Random(rng) => {
                let to_call = state.to_call();
                let u = rng.next_f32();
                let act = if to_call > 0 {
                    if u < 0.35 {
                        HunlAction::Fold
                    } else if u < 0.80 {
                        HunlAction::Call
                    } else {
                        let target = state.street_commit(seat.other()) + state.pot.max(state.big_blind);
                        HunlAction::BetTo(target)
                    }
                } else if u < 0.65 {
                    HunlAction::Check
                } else {
                    let target = state.street_commit(seat) + (state.pot / 2).max(state.big_blind);
                    HunlAction::BetTo(target)
                };
                Ok((state.clamp_action(act), 0.0))
            }
            Self::Tag(rng) => {
                let s = HandClass169::from_cards(hand.0, hand.1).hunl_strength();
                let to_call = state.to_call();
                let u = rng.next_f32();
                let act = if state.street == HandStreet::Preflop {
                    if to_call == 0 {
                        if s > 0.55 {
                            HunlAction::BetTo(300)
                        } else {
                            HunlAction::Check
                        }
                    } else if state.raises_this_street == 0 && seat == Seat::Sb {
                        if s > 0.42 {
                            HunlAction::BetTo(250)
                        } else {
                            HunlAction::Fold
                        }
                    } else if s > 0.78 && u < 0.65 {
                        HunlAction::BetTo(state.street_commit(seat.other()) * 3)
                    } else if s > 0.45 && to_call <= 1000 {
                        HunlAction::Call
                    } else if s > 0.88 {
                        HunlAction::Call
                    } else {
                        HunlAction::Fold
                    }
                } else if to_call == 0 {
                    if s > 0.72 || u < 0.25 {
                        HunlAction::BetTo((state.pot * 2 / 3).max(state.big_blind))
                    } else {
                        HunlAction::Check
                    }
                } else if s > 0.82 && u < 0.35 {
                    HunlAction::BetTo(state.street_commit(seat.other()) * 2 + state.pot / 2)
                } else if s > 0.50 || (to_call as f32 / (state.pot + to_call).max(1) as f32) < 0.25 {
                    HunlAction::Call
                } else {
                    HunlAction::Fold
                };
                Ok((state.clamp_action(act), 0.0))
            }
        }
    }
}

/// Play a single HUNL 200BB hand and return chips won by Seat::Sb (net delta).
fn play_single_hand(
    sb_bot: &mut ArenaBot,
    bb_bot: &mut ArenaBot,
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    full_board: [Card; 5],
    hand_id: &str,
) -> Result<(f64, usize, f64), String> {
    sb_bot.clear_hand();
    bb_bot.clear_hand();
    let mut state = HunlState::new_slumbot_hand();
    let mut action_str = String::new();
    let mut hero_decisions = 0usize;
    let mut hero_ms = 0.0f64;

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
        }
        let actor = state.to_act;
        let (act, ms) = match actor {
            Seat::Sb => sb_bot.act(Seat::Sb, sb_hand, visible_board, &state, &action_str, hand_id)?,
            Seat::Bb => bb_bot.act(Seat::Bb, bb_hand, visible_board, &state, &action_str, hand_id)?,
        };
        if ms > 0.0 {
            hero_decisions += 1;
            hero_ms += ms;
        }
        let clamped = state.clamp_action(act);
        action_str.push_str(&clamped.to_slumbot_incr());
        let closed = state.apply_action(clamped)?;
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
    if std::env::var_os("POKEDR_ARENA_TRACE").is_some() && sb_net.abs() >= 3000.0 {
        let board_s: Vec<String> = full_board.iter().map(|c| c.to_string()).collect();
        println!(
            "  TRACE {hand_id} sb_net={sb_net:+.0} sb={}{} bb={}{} board={} act={action_str}",
            sb_hand.0,
            sb_hand.1,
            bb_hand.0,
            bb_hand.1,
            board_s.join(""),
        );
    }
    Ok((sb_net, hero_decisions, hero_ms))
}

pub fn run_generate_dataset(
    street_str: &str,
    samples: usize,
    iterations: u32,
    seed: u64,
    max_combos: Option<usize>,
    turn_vnet: Option<PathBuf>,
    out_path: PathBuf,
    log_interval: usize,
) -> Result<(), String> {
    let street = match street_str.trim().to_ascii_lowercase().as_str() {
        "river" => Street::River,
        "turn" => Street::Turn,
        "flop" => Street::Flop,
        other => return Err(format!("invalid street {other:?} (expected river, turn, or flop)")),
    };
    let turn_leaf_evaluator = match turn_vnet {
        Some(path) => Some(load_leaf_evaluator(path)?),
        None => None,
    };
    let cfg = DatasetGenConfig {
        street,
        num_samples: samples,
        iterations,
        seed,
        max_range_combos: max_combos,
        turn_leaf_evaluator,
    };
    let (count, elapsed) = generate_cfv_dataset(&cfg, &out_path, log_interval)?;
    println!(
        "dataset_done street={street:?} samples={count} elapsed_s={elapsed:.2} rate={:.1}/s out={}",
        count as f64 / elapsed.max(1e-3),
        out_path.display()
    );
    Ok(())
}

pub fn run_duplicate_arena(
    pairs: usize,
    hero_mode: &str,
    villain_name: &str,
    seed: u64,
    log_interval: usize,
    preflop_bp: Option<PathBuf>,
    turn_vnet: Option<PathBuf>,
    flop_vnet: Option<PathBuf>,
) -> Result<(), String> {
    let hero_cfg = build_agent_config(
        hero_mode,
        preflop_bp.as_ref(),
        turn_vnet.as_ref(),
        flop_vnet.as_ref(),
    )?;
    let mut hero = ArenaBot::Pokedr(HunlAgent::with_config(hero_cfg, seed));
    let mut villain = ArenaBot::from_name(villain_name, seed.wrapping_add(1_000_003))?;
    let mut rng = SimpleRng::new(seed.wrapping_add(777_777));
    let started = Instant::now();

    let mut pair_deltas_bb: Vec<f64> = Vec::with_capacity(pairs);
    let mut total_chips = 0.0f64;
    let mut total_decisions = 0usize;
    let mut total_ms = 0.0f64;

    for p in 0..pairs {
        let (h1, h2, board) = rng.deal_9_cards();
        // Hand A: hero = SB (h1), villain = BB (h2)
        let (sb_net_a, d_a, ms_a) = play_single_hand(
            &mut hero,
            &mut villain,
            (h1[0], h1[1]),
            (h2[0], h2[1]),
            board,
            &format!("p{p}a"),
        )?;
        // Hand B (Duplicate): villain = SB (h1), hero = BB (h2)
        let (sb_net_b, d_b, ms_b) = play_single_hand(
            &mut villain,
            &mut hero,
            (h1[0], h1[1]),
            (h2[0], h2[1]),
            board,
            &format!("p{p}b"),
        )?;
        let hero_chips_pair = sb_net_a - sb_net_b;
        total_chips += hero_chips_pair;
        total_decisions += d_a + d_b;
        total_ms += ms_a + ms_b;
        // Convert pair net chips (over 2 hands) to average BB/hand for this duplicate pair
        pair_deltas_bb.push((hero_chips_pair / 2.0) / 100.0);

        let done = p + 1;
        if log_interval > 0 && (done % log_interval == 0 || done == pairs) {
            let (bb100, ci95_bb100) = bb100_and_ci95(&pair_deltas_bb);
            let avg_ms = if total_decisions > 0 {
                total_ms / total_decisions as f64
            } else {
                0.0
            };
            println!(
                "arena pairs={done}/{pairs} hands={} hero={hero_mode} villain={villain_name} chips={total_chips:+.1} bb_per_100={bb100:+.2}±{ci95_bb100:.2} mbb_per_hand={:+.1} avg_decision_ms={avg_ms:.2} elapsed_s={:.2}",
                done * 2,
                bb100 * 10.0,
                started.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

fn bb100_and_ci95(per_pair_bb_per_hand: &[f64]) -> (f64, f64) {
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
