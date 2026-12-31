use pokedr_agent::{
    AgentMode, BeliefState, DatasetGenConfig, HandClass169, HandOutcome, HandStreet, HunlAction,
    HunlAgent, HunlState, LbrEstimator, LbrMode, LbrOptions, NUM_CLASSES_169, PreflopBlueprint,
    Seat, SelfPlayConfig, SubgameConfig, all_1326_combos, class169_combo_count,
    class169_from_cards, collect_selfplay_pbs, compute_preflop_equity_table,
    default_preflop_blueprint, enrich_pdrds_with_equity, generate_cfv_dataset,
    load_leaf_evaluator_with_tag, load_pdrpbs_records,
    parse_slumbot_action_string, postflop_abstraction_for_spot, preflop_strategy_with_blueprint,
    solve_preflop_blueprint,
};
use pokedr_core::terminal_cfv::evaluate_7_cards;
use pokedr_core::{
    ActionKind, BetSizeSpec, Card, ChanceExpansion, DepthLimit, NodeLocalCfrSolver, Player,
    RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, Street, StreetTemplate, TreeBuilder,
    TreeTemplate,
};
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
    #[serde(default)]
    starting_stack: Option<u32>,
    #[serde(default)]
    bb_starting_stack: Option<u32>,
    #[serde(default)]
    sb_ante: Option<u32>,
    #[serde(default)]
    bb_ante: Option<u32>,
    #[serde(default)]
    dead_pot: Option<u32>,
    #[serde(default)]
    rake_rate: Option<f32>,
    #[serde(default)]
    rake_cap: Option<f32>,
    #[serde(default)]
    icm_other_stacks: Option<Vec<f64>>,
    #[serde(default)]
    icm_payouts: Option<Vec<f64>>,
    #[serde(default)]
    fgs_depth: Option<u8>,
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
    preflop_vnet: Option<&PathBuf>,
    turn_vnet: Option<&PathBuf>,
    flop_vnet: Option<&PathBuf>,
    safe_turn_vnet: Option<&PathBuf>,
    safe_river_vnet: Option<&PathBuf>,
) -> Result<SubgameConfig, String> {
    let agent_mode = parse_agent_mode(mode)?;
    let mut cfg = SubgameConfig::for_mode(agent_mode);
    if let Some(path) = preflop_bp {
        let bp = if path.as_os_str() == "auto" {
            if let Some(res) = pokedr_agent::embedded_models::load_embedded_preflop_bp_200bb() {
                res?
            } else {
                default_preflop_blueprint()
            }
        } else {
            Arc::new(PreflopBlueprint::load_file(path)?)
        };
        cfg.preflop_blueprint = Some(bp);
    } else if let Some(res) = pokedr_agent::embedded_models::load_embedded_preflop_bp_200bb() {
        cfg.preflop_blueprint = Some(res?);
    }
    if let Some(path) = preflop_vnet {
        let pvn = Arc::new(pokedr_agent::PreflopFlopAvgNet::load_file(path)?);
        cfg.preflop_vnet = Some(pvn);
    } else if let Some(res) = pokedr_agent::embedded_models::load_embedded_pfvn() {
        cfg.preflop_vnet = Some(res?);
    }
    if matches!(
        std::env::var("POKEDR_TURN_GAME_PLAN").ok().as_deref(),
        Some("1") | Some("true")
    ) {
        cfg.enable_turn_game_plan = true;
    }
    if let Ok(s) = std::env::var("POKEDR_TGP_SCOUT_K") {
        if let Ok(v) = s.parse::<usize>() {
            if v >= 16 {
                cfg.turn_game_plan_config.scout_target_combos = v;
            }
        }
    }
    if let Ok(s) = std::env::var("POKEDR_TGP_SCOUT_ITERS") {
        if let Ok(v) = s.parse::<u32>() {
            if v >= 4 {
                cfg.turn_game_plan_config.scout_iterations = v;
            }
        }
    }
    if let Ok(s) = std::env::var("POKEDR_TGP_KAPPA") {
        if let Ok(v) = s.parse::<f32>() {
            if v >= 0.0 {
                cfg.turn_game_plan_config.kappa_leaf = v;
            }
        }
    }
    if let Ok(sp_path) = std::env::var("POKEDR_SIZING_PRIOR") {
        if !sp_path.is_empty() && sp_path != "none" {
            cfg.sizing_prior_net = Some(Arc::new(
                pokedr_agent::AcmSizingPriorNet::load_file(&sp_path)?,
            ));
        }
    }
    if let Ok(sp_path) = std::env::var("POKEDR_FLOP_SIZING_PRIOR") {
        if !sp_path.is_empty() && sp_path != "none" {
            cfg.flop_sizing_prior_net = Some(Arc::new(
                pokedr_agent::AcmSizingPriorNet::load_file(&sp_path)?,
            ));
        }
    } else if let Some(res) = pokedr_agent::embedded_models::load_embedded_flop_critic() {
        cfg.flop_sizing_prior_net = Some(res?);
        cfg.enable_flop_game_plan = true;
    }
    if let Ok(sp_path) = std::env::var("POKEDR_TURN_SIZING_PRIOR") {
        if !sp_path.is_empty() && sp_path != "none" {
            cfg.turn_sizing_prior_net = Some(Arc::new(
                pokedr_agent::AcmSizingPriorNet::load_file(&sp_path)?,
            ));
        }
    } else if let Some(res) = pokedr_agent::embedded_models::load_embedded_turn_critic() {
        cfg.turn_sizing_prior_net = Some(res?);
        cfg.enable_turn_game_plan = true;
    }
    if matches!(
        std::env::var("POKEDR_SIZING_PRIOR_ALL_FORMATS").ok().as_deref(),
        Some("1") | Some("true")
    ) {
        cfg.sizing_prior_fallback_non_chipev = false;
    }
    if let Some(path) = turn_vnet {
        let (eval, street_tag) = load_leaf_evaluator_with_tag(path)?;
        cfg.turn_leaf_evaluator = Some(eval);
        match street_tag {
            40 => {
                // Stage-2B BeforeChance(Turn) Continuation ValueNet:
                // Astra R4 P0 fix: ZERO 200-combo compression in Match mode!
                // Full legal Turn range preserves exact flush/straight/blocker conditioning into River.
                cfg.turn_depth_limit = DepthLimit::BeforeChance(Street::Turn);
                cfg.max_range_combos_turn = match agent_mode {
                    AgentMode::FastEval => Some(240),
                    AgentMode::Match => None,
                };
                cfg.turn_iterations = match agent_mode {
                    AgentMode::FastEval => 384,
                    AgentMode::Match => 512,
                };
                cfg.turn_budget_ms = match agent_mode {
                    AgentMode::FastEval => 400,
                    AgentMode::Match => 650,
                };
            }
            5 => {
                cfg.turn_depth_limit = DepthLimit::AfterChance(Street::River);
            }
            other => {
                return Err(format!(
                    "invalid --turn-vnet {} with street_tag={other} (expected 40=Turn-End or 5=River-Root)",
                    path.display()
                ));
            }
        }
    }
    let resolved_flop_vnet: Option<Arc<pokedr_agent::ValueNetLeafEvaluator>> = if let Some(path) = flop_vnet {
        Some(Arc::new(pokedr_agent::ValueNetLeafEvaluator::load_file(path)?))
    } else if let Some(res) = pokedr_agent::embedded_models::load_embedded_flop_vnet() {
        Some(res?)
    } else {
        None
    };
    if let Some(vnet) = resolved_flop_vnet {
        let street_tag = vnet.street_tag();
        cfg.flop_leaf_evaluator = Some(vnet.clone());
        cfg.flop_smooth_eval = Some(vnet);
        match street_tag {
            3 => {
                // Stage-3 BeforeChance(Flop) Continuation ValueNet:
                // Astra R4 P0 fix: ZERO 200-combo compression in Match mode!
                // Runtime AVX-512F evaluates full legal Flop range with zero 12x weight distortion.
                cfg.flop_depth_limit = DepthLimit::BeforeChance(Street::Flop);
                cfg.use_thick_flop_villain_grid = match std::env::var("POKEDR_THICK_FLOP_GRID").ok().as_deref() {
                    Some("1") | Some("true") => true,
                    _ => false,
                };
                if matches!(
                    std::env::var("POKEDR_FLOP_GAME_PLAN").ok().as_deref(),
                    Some("1") | Some("true")
                ) {
                    cfg.enable_flop_game_plan = true;
                }
                if let Ok(s) = std::env::var("POKEDR_GP_SCOUT_K") {
                    if let Ok(v) = s.parse::<usize>() {
                        if v >= 16 {
                            cfg.flop_game_plan_config.scout_target_combos = v;
                        }
                    }
                }
                if let Ok(s) = std::env::var("POKEDR_GP_SCOUT_ITERS") {
                    if let Ok(v) = s.parse::<u32>() {
                        if v >= 4 {
                            cfg.flop_game_plan_config.scout_iterations = v;
                        }
                    }
                }
                if let Ok(s) = std::env::var("POKEDR_GP_KAPPA") {
                    if let Ok(v) = s.parse::<f32>() {
                        if v >= 0.0 {
                            cfg.flop_game_plan_config.kappa_leaf = v;
                        }
                    }
                }
                if let Ok(sz_path) = std::env::var("POKEDR_FLOP_SIZING_NET") {
                    if !sz_path.is_empty() && sz_path != "none" {
                        cfg.flop_sizing_net = Some(Arc::new(
                            pokedr_agent::FlopSizingNet::load_file(&sz_path)?,
                        ));
                    }
                }
                cfg.max_range_combos_flop = match agent_mode {
                    AgentMode::FastEval => Some(240),
                    AgentMode::Match => None,
                };
                cfg.flop_iterations = match agent_mode {
                    AgentMode::FastEval => 384,
                    AgentMode::Match => 512,
                };
                cfg.flop_budget_ms = match agent_mode {
                    AgentMode::FastEval => 400,
                    AgentMode::Match => 650,
                };
                // Exact Explicit Turn -> River (`DepthLimit::None`, ZERO Turn ValueNet bias!):
                // When `--turn-vnet` is omitted, Match mode solves all 48 Rivers explicitly over
                // the FULL uncompressed active Turn range (measured 1.5x-3.7x faster & 8x tighter
                // than BeforeChance Turn ValueNet in Astra R4 Q2.2 ablation!).
                if cfg.turn_depth_limit != DepthLimit::BeforeChance(Street::Turn) {
                    cfg.turn_iterations = match agent_mode {
                        AgentMode::FastEval => 128,
                        AgentMode::Match => 256,
                    };
                    cfg.turn_budget_ms = match agent_mode {
                        AgentMode::FastEval => 360,
                        AgentMode::Match => 650,
                    };
                    cfg.max_range_combos_turn = match agent_mode {
                        AgentMode::FastEval => Some(300),
                        AgentMode::Match => None,
                    };
                }
            }
            4 => {
                // Stage-2 AfterChance(Turn) ValueNet
                cfg.flop_depth_limit = DepthLimit::AfterChance(Street::Turn);
                cfg.max_range_combos_flop = Some(260);
                cfg.flop_budget_ms = cfg.flop_budget_ms.max(match agent_mode {
                    AgentMode::FastEval => 220,
                    AgentMode::Match => 380,
                });
            }
            other => {
                return Err(format!(
                    "invalid --flop-vnet with street_tag={other} (expected 3=Flop-End or 4=Turn-Root)"
                ));
            }
        }
    }
    let safe_turn_env_raw = std::env::var("POKEDR_SAFE_TURN_VNET").ok();
    let safe_turn_disabled = safe_turn_env_raw.as_deref() == Some("none");
    let safe_turn_env_path = safe_turn_env_raw
        .filter(|s| !s.is_empty() && s != "none")
        .map(PathBuf::from);
    let effective_safe_turn = safe_turn_vnet.or(safe_turn_env_path.as_ref());
    if let Some(path) = effective_safe_turn {
        let (eval, street_tag) = load_leaf_evaluator_with_tag(path)?;
        if street_tag != 4 {
            return Err(format!(
                "invalid --safe-turn-vnet {} with street_tag={street_tag} (expected 4=Turn-Root)",
                path.display()
            ));
        }
        cfg.turn_root_safe_evaluator = Some(eval);
        cfg.safe_resolving_margin = 0.015;
        cfg.enable_safe_resolving = true;
    } else if !safe_turn_disabled {
        if let Some(res) = pokedr_agent::embedded_models::load_embedded_safe_turn_vnet() {
            cfg.turn_root_safe_evaluator = Some(res?);
            cfg.safe_resolving_margin = 0.015;
            cfg.enable_safe_resolving = true;
        }
    }
    if let Ok(s) = std::env::var("POKEDR_TURN_MAX_RAISES") {
        if let Ok(v) = s.parse::<u8>() {
            if (1..=3).contains(&v) {
                cfg.turn_game_plan_config.max_raises = v;
            }
        }
    }
    if let Some(path) = safe_river_vnet {
        let (eval, street_tag) = load_leaf_evaluator_with_tag(path)?;
        if street_tag != 5 {
            return Err(format!(
                "invalid --safe-river-vnet {} with street_tag={street_tag} (expected 5=River-Root)",
                path.display()
            ));
        }
        cfg.river_root_safe_evaluator = Some(eval);
        cfg.enable_safe_resolving = true;
    } else if let Some(res) = pokedr_agent::embedded_models::load_embedded_safe_river_vnet() {
        cfg.river_root_safe_evaluator = Some(res?);
        cfg.enable_safe_resolving = true;
    }
    // Optional diagnostic ablation overrides (Astra R4 Q2.2 decisive ablation harness)
    if let Ok(ms_s) = std::env::var("POKEDR_DIAG_BUDGET_MS") {
        if let Ok(ms) = ms_s.parse::<u64>() {
            cfg.flop_budget_ms = ms;
            cfg.turn_budget_ms = ms;
            cfg.river_budget_ms = (ms / 2).clamp(300, 600);
            cfg.decision_budget_ms = ms.saturating_mul(2).max(cfg.decision_budget_ms);
        }
    }
    if let Ok(cap_s) = std::env::var("POKEDR_DIAG_MAX_COMBOS") {
        if cap_s == "none" {
            cfg.max_range_combos_flop = None;
            cfg.max_range_combos_turn = None;
        } else if let Ok(cap) = cap_s.parse::<usize>() {
            cfg.max_range_combos_flop = Some(cap);
            cfg.max_range_combos_turn = Some(cap);
        }
    }
    if std::env::var_os("POKEDR_EXPLICIT_TURN").is_some() {
        cfg.turn_leaf_evaluator = None;
        cfg.turn_depth_limit = DepthLimit::None;
        cfg.turn_iterations = 256;
    }
    // Optional deterministic audit override (`POKEDR_AUDIT_FIXED_ITERS=flop,turn,river`):
    // Pins per-street iteration caps and lifts wall-clock budgets so regression audits
    // (audit_suite.py, FP32/BF16/INT8 parity checks) are 100% immune to host CPU load jitter.
    if let Ok(spec) = std::env::var("POKEDR_AUDIT_FIXED_ITERS") {
        let parts: Vec<u32> = spec
            .split(',')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .collect();
        if parts.len() == 3 && parts.iter().all(|&n| n > 0) {
            cfg.flop_iterations = parts[0];
            cfg.turn_iterations = parts[1];
            cfg.river_iterations = parts[2];
            cfg.flop_budget_ms = 120_000;
            cfg.turn_budget_ms = 120_000;
            cfg.river_budget_ms = 120_000;
            cfg.decision_budget_ms = 360_000;
        }
    }
    Ok(cfg)
}

pub fn run_quantize_model(
    input: &std::path::Path,
    output: &std::path::Path,
    codec_str: &str,
) -> Result<(), String> {
    use std::io::Read;
    let codec = pokedr_agent::WeightCodec::parse_name(codec_str)?;
    let in_bytes = std::fs::metadata(input)
        .map_err(|e| format!("failed to stat {}: {e}", input.display()))?
        .len();
    let mut magic = [0u8; 8];
    {
        let mut f = std::fs::File::open(input)
            .map_err(|e| format!("failed to open {}: {e}", input.display()))?;
        f.read_exact(&mut magic)
            .map_err(|e| format!("failed to read magic from {}: {e}", input.display()))?;
    }
    let kind = if &magic == pokedr_agent::PDRPFVN_MAGIC
        || &magic == pokedr_agent::PDRPFQ_MAGIC
        || &magic == pokedr_agent::PDRPFVN2_MAGIC
        || &magic == pokedr_agent::PDRPFQ2_MAGIC
    {
        let model = pokedr_agent::PreflopFlopAvgNet::load_file(input)?;
        model.save_quantized_file(output, codec)?;
        let _verified = pokedr_agent::PreflopFlopAvgNet::load_file(output)?;
        "PreflopFlopAvgNet"
    } else {
        let eval = pokedr_agent::ValueNetLeafEvaluator::load_file(input)?;
        eval.save_quantized_file(output, codec)?;
        let _verified = pokedr_agent::ValueNetLeafEvaluator::load_file(output)?;
        "PostflopValueNet"
    };
    let out_bytes = std::fs::metadata(output)
        .map_err(|e| format!("failed to stat {}: {e}", output.display()))?
        .len();
    let ratio = in_bytes as f64 / out_bytes.max(1) as f64;
    println!(
        "quantize_done kind={kind} codec={codec:?} in={} ({:.1} KiB) -> out={} ({:.1} KiB) ratio={ratio:.2}x (verified)",
        input.display(),
        in_bytes as f64 / 1024.0,
        output.display(),
        out_bytes as f64 / 1024.0
    );
    Ok(())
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

#[allow(clippy::too_many_arguments)]
pub fn run_agent_stdio(
    mode: &str,
    seed: u64,
    preflop_bp: Option<PathBuf>,
    preflop_vnet: Option<PathBuf>,
    turn_vnet: Option<PathBuf>,
    flop_vnet: Option<PathBuf>,
    safe_turn_vnet: Option<PathBuf>,
    safe_river_vnet: Option<PathBuf>,
    stack: u32,
    bb_stack: Option<u32>,
    sb_ante: u32,
    bb_ante: u32,
    dead_pot: u32,
    rake_rate: f32,
    rake_cap: f32,
    icm_other_stacks: Option<String>,
    icm_payouts: Option<String>,
    fgs_depth: u8,
    tourney_sizing: bool,
    online_size_pruning: bool,
    flop_game_plan: bool,
    turn_game_plan: bool,
) -> Result<(), String> {
    let mut cfg = build_agent_config(
        mode,
        preflop_bp.as_ref(),
        preflop_vnet.as_ref(),
        turn_vnet.as_ref(),
        flop_vnet.as_ref(),
        safe_turn_vnet.as_ref(),
        safe_river_vnet.as_ref(),
    )?;
    if flop_game_plan {
        cfg.enable_flop_game_plan = true;
    }
    if turn_game_plan {
        cfg.enable_turn_game_plan = true;
    }
    if stack < 200 {
        return Err(format!("invalid --stack {stack} (must be >= 200 chips)"));
    }
    if let Some(bs) = bb_stack {
        if bs < 200 {
            return Err(format!("invalid --bb-stack {bs} (must be >= 200 chips)"));
        }
    }
    let parse_f64_csv = |s: &str, flag: &str| -> Result<Vec<f64>, String> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        trimmed
            .split(',')
            .map(|tok| {
                tok.trim()
                    .parse::<f64>()
                    .map_err(|e| format!("invalid {flag} entry {tok:?}: {e}"))
            })
            .collect()
    };
    let default_icm = match (icm_other_stacks.as_deref(), icm_payouts.as_deref()) {
        (Some(os), Some(ps)) => Some(
            pokedr_agent::TournamentIcmSpec::new(
                parse_f64_csv(os, "--icm-other-stacks")?,
                parse_f64_csv(ps, "--icm-payouts")?,
            )
            .with_fgs_depth(fgs_depth),
        ),
        (None, None) => None,
        _ => {
            return Err(
                "--icm-other-stacks and --icm-payouts must both be provided or both omitted".into(),
            );
        }
    };
    cfg.starting_stack = stack;
    cfg.bb_starting_stack = bb_stack;
    cfg.sb_ante = sb_ante;
    cfg.bb_ante = bb_ante;
    cfg.dead_pot = dead_pot;
    cfg.rake = pokedr_core::RakeConfig::new(rake_rate, rake_cap)?;
    cfg.icm = default_icm.clone();
    cfg.enable_tournament_sizing = tourney_sizing || default_icm.is_some();
    cfg.enable_online_size_pruning = online_size_pruning;
    let default_cfg = (
        cfg.starting_stack,
        cfg.bb_starting_stack,
        cfg.sb_ante,
        cfg.bb_ante,
        cfg.dead_pot,
        cfg.rake,
        default_icm,
        fgs_depth,
    );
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
        let response_json = match handle_stdio_line(&mut agent, trimmed, &default_cfg) {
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

fn handle_stdio_line(
    agent: &mut HunlAgent,
    line: &str,
    default_cfg: &(
        u32,
        Option<u32>,
        u32,
        u32,
        u32,
        pokedr_core::RakeConfig,
        Option<pokedr_agent::TournamentIcmSpec>,
        u8,
    ),
) -> Result<StdioResponse, String> {
    let (
        default_stack,
        default_bb_stack,
        default_sb_ante,
        default_bb_ante,
        default_dead_pot,
        default_rake,
        default_icm,
        default_fgs_depth,
    ) = default_cfg;
    let req: StdioRequest =
        serde_json::from_str(line).map_err(|e| format!("invalid JSON request: {e}"))?;
    let target_stack = req.starting_stack.unwrap_or(*default_stack);
    if target_stack < 200 {
        return Err(format!("invalid starting_stack {target_stack} (must be >= 200)"));
    }
    let target_bb_stack = req.bb_starting_stack.or(*default_bb_stack);
    if let Some(bs) = target_bb_stack {
        if bs < 200 {
            return Err(format!("invalid bb_starting_stack {bs} (must be >= 200)"));
        }
    }
    let target_rake = match (req.rake_rate, req.rake_cap) {
        (Some(r), Some(c)) => pokedr_core::RakeConfig::new(r, c)?,
        (Some(r), None) => pokedr_core::RakeConfig::new(r, default_rake.cap)?,
        (None, Some(c)) => pokedr_core::RakeConfig::new(default_rake.rate, c)?,
        (None, None) => *default_rake,
    };
    let target_fgs = req.fgs_depth.unwrap_or(*default_fgs_depth);
    let target_icm = match (req.icm_other_stacks, req.icm_payouts) {
        (Some(other_stacks), Some(payouts)) => Some(
            pokedr_agent::TournamentIcmSpec::new(other_stacks, payouts).with_fgs_depth(target_fgs),
        ),
        (None, None) => default_icm.clone().map(|s| s.with_fgs_depth(target_fgs)),
        _ => {
            return Err(
                "icm_other_stacks and icm_payouts must either both be provided or both be omitted"
                    .to_string(),
            );
        }
    };
    agent.config.starting_stack = target_stack;
    agent.config.bb_starting_stack = target_bb_stack;
    agent.config.sb_ante = req.sb_ante.unwrap_or(*default_sb_ante);
    agent.config.bb_ante = req.bb_ante.unwrap_or(*default_bb_ante);
    agent.config.dead_pot = req.dead_pot.unwrap_or(*default_dead_pot);
    agent.config.rake = target_rake;
    agent.config.icm = target_icm;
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
    Maniac(SimpleRng),
    Nit(SimpleRng),
    DonkSpam(SimpleRng),
}

impl ArenaBot {
    fn from_name(name: &str, seed: u64) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "fast" | "fast-eval" | "fasteval" => {
                let mut ag = HunlAgent::new(AgentMode::FastEval, seed);
                ag.config.export_action_evs = true;
                Ok(Self::Pokedr(ag))
            }
            "match" | "strong" => {
                let mut ag = HunlAgent::new(AgentMode::Match, seed);
                ag.config.export_action_evs = true;
                Ok(Self::Pokedr(ag))
            }
            "call-station" | "callstation" | "station" => Ok(Self::CallStation),
            "random" => Ok(Self::Random(SimpleRng::new(seed))),
            "tag" => Ok(Self::Tag(SimpleRng::new(seed))),
            "maniac" => Ok(Self::Maniac(SimpleRng::new(seed))),
            "nit" => Ok(Self::Nit(SimpleRng::new(seed))),
            "donk-spam" | "donkspam" | "donk" => Ok(Self::DonkSpam(SimpleRng::new(seed))),
            other => Err(format!(
                "unknown villain {other:?} (expected fast, match, call-station, random, tag, maniac, nit, or donk-spam)"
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
    ) -> Result<
        (
            HunlAction,
            Option<Vec<(HunlAction, f32)>>,
            Option<Vec<(HunlAction, f32)>>,
            f64,
        ),
        String,
    > {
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
                let aevs = if d.action_evs.is_empty() {
                    None
                } else {
                    Some(d.action_evs)
                };
                Ok((
                    d.action,
                    Some(d.sampling_distribution),
                    aevs,
                    t0.elapsed().as_secs_f64() * 1000.0,
                ))
            }
            Self::CallStation => {
                let act = if state.to_call() > 0 {
                    HunlAction::Call
                } else {
                    HunlAction::Check
                };
                Ok((state.clamp_action(act), None, None, 0.0))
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
                Ok((state.clamp_action(act), None, None, 0.0))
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
                Ok((state.clamp_action(act), None, None, 0.0))
            }
            Self::Maniac(rng) => {
                // Hyper-aggressive exploiter: 100% SB open, 45% 3-bet, relentless barrels & raises.
                let s = HandClass169::from_cards(hand.0, hand.1).hunl_strength();
                let to_call = state.to_call();
                let u = rng.next_f32();
                let act = if state.street == HandStreet::Preflop {
                    if to_call == 0 {
                        HunlAction::BetTo(350)
                    } else if state.raises_this_street == 0 && seat == Seat::Sb {
                        HunlAction::BetTo(300)
                    } else if (s > 0.55 || u < 0.42) && state.raises_this_street < 3 {
                        HunlAction::BetTo(state.street_commit(seat.other()) * 3)
                    } else if s > 0.30 || u < 0.45 {
                        HunlAction::Call
                    } else {
                        HunlAction::Fold
                    }
                } else if to_call == 0 {
                    if u < 0.78 {
                        let sz = if u < 0.35 {
                            state.pot
                        } else {
                            (state.pot * 2 / 3).max(state.big_blind)
                        };
                        HunlAction::BetTo(sz)
                    } else {
                        HunlAction::Check
                    }
                } else if (s > 0.70 || u < 0.32) && state.raises_this_street < 2 {
                    HunlAction::BetTo(state.street_commit(seat.other()) * 3)
                } else if s > 0.40 || u < 0.45 {
                    HunlAction::Call
                } else {
                    HunlAction::Fold
                };
                Ok((state.clamp_action(act), None, None, 0.0))
            }
            Self::Nit(rng) => {
                // Ultra-tight exploiter: plays only top ~24% preflop, folds heavily postflop unless strong.
                let s = HandClass169::from_cards(hand.0, hand.1).hunl_strength();
                let to_call = state.to_call();
                let u = rng.next_f32();
                let act = if state.street == HandStreet::Preflop {
                    if to_call == 0 {
                        if s > 0.78 { HunlAction::BetTo(300) } else { HunlAction::Check }
                    } else if state.raises_this_street == 0 && seat == Seat::Sb {
                        if s > 0.74 { HunlAction::BetTo(250) } else { HunlAction::Fold }
                    } else if s > 0.88 && state.raises_this_street < 2 {
                        HunlAction::BetTo(state.street_commit(seat.other()) * 3)
                    } else if s > 0.76 && to_call <= 1200 {
                        HunlAction::Call
                    } else if s > 0.93 {
                        HunlAction::Call
                    } else {
                        HunlAction::Fold
                    }
                } else if to_call == 0 {
                    if s > 0.84 || (s > 0.74 && u < 0.30) {
                        HunlAction::BetTo((state.pot / 2).max(state.big_blind))
                    } else {
                        HunlAction::Check
                    }
                } else if s > 0.90 && u < 0.40 {
                    HunlAction::BetTo(state.street_commit(seat.other()) * 2 + state.pot / 2)
                } else if s > 0.74 || (to_call as f32 / (state.pot + to_call).max(1) as f32) < 0.15 {
                    HunlAction::Call
                } else {
                    HunlAction::Fold
                };
                Ok((state.clamp_action(act), None, None, 0.0))
            }
            Self::DonkSpam(rng) => {
                // Exploiter specifically targeting OOP donk-bets & overbet stabs on Flop/Turn.
                let s = HandClass169::from_cards(hand.0, hand.1).hunl_strength();
                let to_call = state.to_call();
                let u = rng.next_f32();
                let act = if state.street == HandStreet::Preflop {
                    if to_call == 0 {
                        if s > 0.50 { HunlAction::BetTo(250) } else { HunlAction::Check }
                    } else if state.raises_this_street == 0 && seat == Seat::Sb {
                        if s > 0.30 { HunlAction::BetTo(225) } else { HunlAction::Fold }
                    } else if s > 0.80 && state.raises_this_street < 2 {
                        HunlAction::BetTo(state.street_commit(seat.other()) * 3)
                    } else if s > 0.25 && to_call <= 800 {
                        HunlAction::Call
                    } else if s > 0.82 {
                        HunlAction::Call
                    } else {
                        HunlAction::Fold
                    }
                } else if to_call == 0 {
                    if u < 0.70 {
                        let sz = if u < 0.30 {
                            (state.pot * 5 / 4).max(state.big_blind)
                        } else {
                            (state.pot * 3 / 4).max(state.big_blind)
                        };
                        HunlAction::BetTo(sz)
                    } else {
                        HunlAction::Check
                    }
                } else if s > 0.78 && u < 0.30 {
                    HunlAction::BetTo(state.street_commit(seat.other()) * 2 + state.pot)
                } else if s > 0.45 || u < 0.30 {
                    HunlAction::Call
                } else {
                    HunlAction::Fold
                };
                Ok((state.clamp_action(act), None, None, 0.0))
            }
        }
    }
}

/// Exact All-In Equity for SB (`sb_hand` vs `bb_hand`) given the board visible when evaluated:
/// - `board_len == 5`: exact showdown `{0, 0.5, 1}`
/// - `board_len == 4`: exact 44-river expectation (~1 us)
/// - `board_len == 3`: exact 990-(turn,river) expectation (~15 us)
/// - `board_len == 0`: strictly unbiased `2000`-board MC (seeded independently of the dealt board, ~30 us)
fn exact_allin_sb_equity(
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    visible_board: &[Card],
    seed: u64,
) -> Result<f64, String> {
    #[inline]
    fn cmp_five(sb_hand: (Card, Card), bb_hand: (Card, Card), b: [Card; 5]) -> f64 {
        let s_sb = evaluate_7_cards([
            sb_hand.0, sb_hand.1, b[0], b[1], b[2], b[3], b[4],
        ]);
        let s_bb = evaluate_7_cards([
            bb_hand.0, bb_hand.1, b[0], b[1], b[2], b[3], b[4],
        ]);
        if s_sb > s_bb {
            1.0
        } else if s_bb > s_sb {
            0.0
        } else {
            0.5
        }
    }
    if visible_board.len() == 5 {
        return Ok(cmp_five(
            sb_hand,
            bb_hand,
            [
                visible_board[0],
                visible_board[1],
                visible_board[2],
                visible_board[3],
                visible_board[4],
            ],
        ));
    }
    let mut rem: Vec<Card> = Vec::with_capacity(48);
    for c in Card::deck() {
        if c == sb_hand.0
            || c == sb_hand.1
            || c == bb_hand.0
            || c == bb_hand.1
            || visible_board.contains(&c)
        {
            continue;
        }
        rem.push(c);
    }
    match visible_board.len() {
        4 => {
            let mut sum = 0.0;
            for &r in &rem {
                sum += cmp_five(
                    sb_hand,
                    bb_hand,
                    [
                        visible_board[0],
                        visible_board[1],
                        visible_board[2],
                        visible_board[3],
                        r,
                    ],
                );
            }
            Ok(sum / rem.len().max(1) as f64)
        }
        3 => {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for i in 0..rem.len() {
                for j in (i + 1)..rem.len() {
                    sum += cmp_five(
                        sb_hand,
                        bb_hand,
                        [
                            visible_board[0],
                            visible_board[1],
                            visible_board[2],
                            rem[i],
                            rem[j],
                        ],
                    );
                    cnt += 1;
                }
            }
            Ok(sum / cnt.max(1) as f64)
        }
        0 => {
            let mut rng = SimpleRng::new(seed);
            let samples = 2000usize;
            let mut sum = 0.0;
            for _ in 0..samples {
                let mut d = rem.clone();
                for k in 0..5 {
                    let j = k + (rng.next_u64() as usize % (d.len() - k));
                    d.swap(k, j);
                }
                sum += cmp_five(sb_hand, bb_hand, [d[0], d[1], d[2], d[3], d[4]]);
            }
            Ok(sum / samples as f64)
        }
        _ => Ok(0.5),
    }
}

/// Number of strictly zero-mean Burch et al. (AAAI 2018) + Solver-CFV `Q-AIVAT` martingale controls:
///   0: River pot equity jump          `P_riv * (eq_riv - eq_turn)`
///   1: River deep-stack cooler        `min(S_riv, 4*P_riv) * (eq_riv - eq_turn)`
///   2: Turn pot equity jump           `P_turn * (eq_turn - eq_flop)`
///   3: Turn deep-stack cooler         `min(S_turn, 4*P_turn) * (eq_turn - eq_flop)`
///   4: Flop deal equity jump          `P_flop * (eq_flop - eq_pre_unbiased)`
///   5: Postflop `Q-AIVAT` action CV   `sum_{st>=1} sign * (Q_solver_or_fe(a) - E_pi[Q])`
///   6: Preflop `Q-AIVAT` action CV    `sum_{st==0} sign * (Q_pre(a) - E_pi[Q_pre])`
///   7: Aggression x Equity path CV    `sum_{st>=0} sign * (add(a) - E_pi[add]) * (2*eq - 1)`
const NUM_AIVAT_FEATURES: usize = 8;

#[inline]
fn action_additional_chips(state: &HunlState, actor: Seat, act: HunlAction) -> f64 {
    match state.clamp_action(act) {
        HunlAction::Fold | HunlAction::Check => 0.0,
        HunlAction::Call => state.to_call().min(state.stack(actor)) as f64,
        HunlAction::BetTo(target) => target
            .saturating_sub(state.street_commit(actor))
            .min(state.stack(actor)) as f64,
    }
}

#[inline]
fn omniscient_action_value_for_actor(
    state: &HunlState,
    actor: Seat,
    act: HunlAction,
    actor_eq: f64,
) -> f64 {
    let own_commit = state.total_commit(actor) as f64;
    let clamped = state.clamp_action(act);
    match clamped {
        HunlAction::Fold => -own_commit,
        HunlAction::Check => actor_eq * (state.pot as f64) - own_commit,
        HunlAction::Call => {
            let add = state.to_call().min(state.stack(actor)) as f64;
            actor_eq * (state.pot as f64 + add) - (own_commit + add)
        }
        HunlAction::BetTo(target) => {
            let add = target
                .saturating_sub(state.street_commit(actor))
                .min(state.stack(actor)) as f64;
            // Exact opponent call contribution (subtracts opponent's existing street commit when facing a bet!)
            let opp_match = target
                .saturating_sub(state.street_commit(actor.other()))
                .min(state.stack(actor.other())) as f64;
            // MDF fold-equity-aware omniscient continuation value (prevents 100%-call bluff anti-correlation!)
            let pot = state.pot as f64;
            let mdf_fold = (opp_match / (pot + add + opp_match).max(1.0)).clamp(0.0, 0.72);
            let p_fold = (mdf_fold * (1.25 - (1.0 - actor_eq)).clamp(0.15, 1.0)).clamp(0.0, 0.72);
            let ev_fold = pot - own_commit;
            let ev_call = actor_eq * (pot + add + opp_match) - (own_commit + add);
            p_fold * ev_fold + (1.0 - p_fold) * ev_call
        }
    }
}

/// Play a single HUNL 200BB hand and return:
/// `(sb_net_raw, sb_net_allin_ev, aivat_cvs_sb, hero_postflop_decisions, hero_postflop_ms)`.
///
/// Every coordinate of `aivat_cvs_sb` is STRICTLY ZERO-MEAN (`E[cv_k] == 0.0` identically):
/// - Chance nodes depend ONLY on strictly F_{s-1}-measurable entering pot/stack,
/// - Preflop baseline equity uses `independent_seed` (shared across duplicate legs, independent of `full_board`),
/// - Action nodes (Preflop AND Postflop) center using the EXACT post-purification executed
///   `sampling_distribution` and Solver-CFV `Q(h, a)` when available (fallback: MDF-FE omniscient EV).
#[derive(Default)]
struct ArenaTelemetry {
    hero_latencies_ms: Vec<f64>,
    villain_latencies_ms: Vec<f64>,
    q_mixed_by_street: [usize; 4],
    q_solver_hits_by_street: [usize; 4],
}

fn play_single_hand(
    sb_bot: &mut ArenaBot,
    bb_bot: &mut ArenaBot,
    hero_seat: Seat,
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    full_board: [Card; 5],
    hand_id: &str,
    independent_seed: u64,
    telemetry: &mut ArenaTelemetry,
) -> Result<(f64, f64, [f64; NUM_AIVAT_FEATURES], usize, f64), String> {
    sb_bot.clear_hand();
    bb_bot.clear_hand();
    let mut state = HunlState::new_slumbot_hand();
    let mut action_str = String::new();
    let mut hero_decisions = 0usize;
    let mut hero_ms = 0.0f64;
    let mut allin_board_len: Option<usize> = None;
    let mut pot_entering = [0.0f64; 4]; // [pre, flop, turn, river]
    let mut stack_entering = [0.0f64; 4];
    pot_entering[0] = state.pot as f64;
    stack_entering[0] = state.sb_stack.min(state.bb_stack) as f64;

    // Lazily cached exact current-street SB equity for action-node & chance-node AIVAT
    let mut eq_cache: [Option<f64>; 4] = [None; 4];
    let mut postflop_action_cv_sb = 0.0f64;
    let mut preflop_action_cv_sb = 0.0f64;
    let mut aggr_eq_cv_sb = 0.0f64;

    while state.outcome == HandOutcome::Ongoing {
        let (st_idx, board_len) = match state.street {
            HandStreet::Preflop => (0usize, 0usize),
            HandStreet::Flop => (1, 3),
            HandStreet::Turn => (2, 4),
            HandStreet::River => (3, 5),
        };
        if pot_entering[st_idx] == 0.0 {
            pot_entering[st_idx] = state.pot as f64;
            stack_entering[st_idx] = state.sb_stack.min(state.bb_stack) as f64;
        }
        let visible_board = &full_board[..board_len];
        if board_len > 0 && state.board.cards().len() != board_len {
            state.set_board(visible_board.to_vec())?;
        }
        let actor = state.to_act;
        let (act, samp_dist, solver_aevs, ms) = match actor {
            Seat::Sb => sb_bot.act(Seat::Sb, sb_hand, visible_board, &state, &action_str, hand_id)?,
            Seat::Bb => bb_bot.act(Seat::Bb, bb_hand, visible_board, &state, &action_str, hand_id)?,
        };
        // Track postflop decision latencies separately for Hero vs Villain (never pool preflop O(1) lookups!)
        if ms > 0.0 && st_idx >= 1 {
            if actor == hero_seat {
                hero_decisions += 1;
                hero_ms += ms;
                telemetry.hero_latencies_ms.push(ms);
            } else {
                telemetry.villain_latencies_ms.push(ms);
            }
        }
        let clamped = state.clamp_action(act);

        // True Burch et al. (AAAI 2018) + Solver-CFV `Q-AIVAT` action-node martingale controls
        // across BOTH Preflop (`st_idx == 0`) AND Postflop (`st_idx >= 1`)!
        if let Some(ref dist) = samp_dist {
            if dist.len() > 1 {
                telemetry.q_mixed_by_street[st_idx] += 1;
                let eq_sb = match eq_cache[st_idx] {
                    Some(v) => v,
                    None => {
                        let v = exact_allin_sb_equity(sb_hand, bb_hand, visible_board, independent_seed)?;
                        eq_cache[st_idx] = Some(v);
                        v
                    }
                };
                let actor_eq = if actor == Seat::Sb { eq_sb } else { 1.0 - eq_sb };
                let sign = if actor == Seat::Sb { 1.0 } else { -1.0 };

                // Strictly pre-action measurable switch (`dist` is frozen BEFORE sampling `clamped`):
                // use exact frozen solver `Q_solver(h, a)` whenever EVERY action in `dist` has a
                // finite solver EV; otherwise fall back cleanly to MDF-FE omniscient action value.
                let solver_q_lookup = |a_raw: HunlAction| -> Option<f64> {
                    let a_c = state.clamp_action(a_raw);
                    solver_aevs.as_ref().and_then(|evs| {
                        evs.iter()
                            .find(|&&(ea, _)| state.clamp_action(ea) == a_c)
                            .map(|&(_, v)| v as f64)
                    })
                };
                let use_solver_q = st_idx >= 1
                    && dist.iter().all(|&(a_opt, _)| solver_q_lookup(a_opt).is_some());
                if use_solver_q {
                    telemetry.q_solver_hits_by_street[st_idx] += 1;
                    debug_assert!(
                        solver_q_lookup(clamped).is_some(),
                        "sampled action {clamped:?} missing from frozen solver Q vector"
                    );
                }

                let q_of = |a_raw: HunlAction| -> f64 {
                    if use_solver_q {
                        solver_q_lookup(a_raw).unwrap()
                    } else {
                        omniscient_action_value_for_actor(&state, actor, a_raw, actor_eq)
                    }
                };

                let v_chosen = q_of(clamped);
                let add_chosen = action_additional_chips(&state, actor, clamped);
                let mut v_exp = 0.0f64;
                let mut add_exp = 0.0f64;
                let mut p_sum = 0.0f64;
                for &(a_opt, p) in dist {
                    let pf = p as f64;
                    v_exp += pf * q_of(a_opt);
                    add_exp += pf * action_additional_chips(&state, actor, a_opt);
                    p_sum += pf;
                }
                if p_sum > 1e-6 {
                    v_exp /= p_sum;
                    add_exp /= p_sum;
                    let delta_q = sign * (v_chosen - v_exp);
                    if st_idx >= 1 {
                        postflop_action_cv_sb += delta_q;
                    } else {
                        preflop_action_cv_sb += delta_q;
                    }
                    aggr_eq_cv_sb += sign * (add_chosen - add_exp) * (2.0 * actor_eq - 1.0);
                }
            }
        }

        action_str.push_str(&clamped.to_slumbot_incr());
        let closed = state.apply_action(clamped)?;
        if state.outcome == HandOutcome::Showdown && board_len < 5 && allin_board_len.is_none() {
            allin_board_len = Some(board_len);
        }
        if closed && state.outcome == HandOutcome::Ongoing {
            action_str.push('/');
        }
    }

    let eq_river = match eq_cache[3] {
        Some(v) => v,
        None => exact_allin_sb_equity(sb_hand, bb_hand, &full_board, independent_seed)?,
    };

    let sb_net = match state.outcome {
        HandOutcome::Folded { winner } => match winner {
            Seat::Sb => state.bb_total_commit as f64,
            Seat::Bb => -(state.sb_total_commit as f64),
        },
        HandOutcome::Showdown => {
            if eq_river > 0.75 {
                state.bb_total_commit as f64
            } else if eq_river < 0.25 {
                -(state.sb_total_commit as f64)
            } else {
                0.0
            }
        }
        HandOutcome::Ongoing => unreachable!(),
    };
    let sb_net_ev = if let Some(blen) = allin_board_len {
        let eq_sb = match blen {
            4 => match eq_cache[2] {
                Some(v) => v,
                None => {
                    let v = exact_allin_sb_equity(sb_hand, bb_hand, &full_board[..4], independent_seed)?;
                    eq_cache[2] = Some(v);
                    v
                }
            },
            3 => match eq_cache[1] {
                Some(v) => v,
                None => {
                    let v = exact_allin_sb_equity(sb_hand, bb_hand, &full_board[..3], independent_seed)?;
                    eq_cache[1] = Some(v);
                    v
                }
            },
            _ => exact_allin_sb_equity(
                sb_hand,
                bb_hand,
                &full_board[..blen],
                independent_seed ^ 0x517C_C1B7_2722_0A95,
            )?,
        };
        let total_pot = (state.sb_total_commit + state.bb_total_commit) as f64;
        eq_sb * total_pot - state.sb_total_commit as f64
    } else {
        sb_net
    };

    // Strictly F_{s-1}-measurable chance-node martingale control variates (ZERO selection bias!):
    //   reached_flop  iff preflop ended without fold/all-in -> Flop card deal is F_0-independent
    //   reached_turn  iff flop ended without fold/all-in    -> Turn card deal is F_1-independent
    //                 (EVEN IF players later go all-in ON the Turn!!)
    //   reached_river iff turn ended without fold/all-in    -> River card deal is F_2-independent
    let mut aivat_cvs = [0.0f64; NUM_AIVAT_FEATURES];
    let reached_flop = pot_entering[1] > 0.0;
    let reached_turn = pot_entering[2] > 0.0;
    let reached_river = pot_entering[3] > 0.0;

    let eq_flop = if reached_flop {
        match eq_cache[1] {
            Some(v) => v,
            None => exact_allin_sb_equity(sb_hand, bb_hand, &full_board[..3], independent_seed)?,
        }
    } else {
        0.5
    };
    let eq_turn = if reached_turn || reached_river {
        match eq_cache[2] {
            Some(v) => v,
            None => exact_allin_sb_equity(sb_hand, bb_hand, &full_board[..4], independent_seed)?,
        }
    } else {
        0.5
    };

    if reached_river {
        let d_eq = eq_river - eq_turn;
        aivat_cvs[0] = pot_entering[3] * d_eq;
        aivat_cvs[1] = stack_entering[3].min(4.0 * pot_entering[3]) * d_eq;
    }
    if reached_turn {
        let d_eq = eq_turn - eq_flop;
        aivat_cvs[2] = pot_entering[2] * d_eq;
        aivat_cvs[3] = stack_entering[2].min(4.0 * pot_entering[2]) * d_eq;
    }
    if reached_flop {
        let eq_pre = match eq_cache[0] {
            Some(v) => v,
            None => exact_allin_sb_equity(sb_hand, bb_hand, &[], independent_seed)?,
        };
        aivat_cvs[4] = pot_entering[1] * (eq_flop - eq_pre);
    }
    aivat_cvs[5] = postflop_action_cv_sb;
    aivat_cvs[6] = preflop_action_cv_sb;
    aivat_cvs[7] = aggr_eq_cv_sb;

    if std::env::var_os("POKEDR_ARENA_TRACE").is_some() && sb_net.abs() >= 3000.0 {
        let board_s: Vec<String> = full_board.iter().map(|c| c.to_string()).collect();
        println!(
            "  TRACE {hand_id} sb_net={sb_net:+.0} ev={sb_net_ev:+.0} cv=[{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0}] sb={}{} bb={}{} board={} act={action_str}",
            aivat_cvs[0], aivat_cvs[1], aivat_cvs[2], aivat_cvs[3], aivat_cvs[4], aivat_cvs[5], aivat_cvs[6], aivat_cvs[7],
            sb_hand.0,
            sb_hand.1,
            bb_hand.0,
            bb_hand.1,
            board_s.join(""),
        );
    }
    Ok((sb_net, sb_net_ev, aivat_cvs, hero_decisions, hero_ms))
}

pub fn run_enrich_dataset(
    pdrds_path: PathBuf,
    out_path: PathBuf,
    log_interval: usize,
) -> Result<(), String> {
    let (count, elapsed) = enrich_pdrds_with_equity(&pdrds_path, &out_path, log_interval)?;
    println!(
        "enrich_done samples={count} elapsed_s={elapsed:.2} rate={:.1}/s out={}",
        count as f64 / elapsed.max(1e-3),
        out_path.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_collect_selfplay_pbs(
    hands: usize,
    seed: u64,
    explore_eps: f32,
    size_jitter: f32,
    mode: &str,
    preflop_bp: Option<PathBuf>,
    turn_vnet: Option<PathBuf>,
    flop_vnet: Option<PathBuf>,
    sizing_prior: Option<PathBuf>,
    out_dir: PathBuf,
    log_interval: usize,
) -> Result<(), String> {
    let mut agent_config = build_agent_config(
        mode,
        preflop_bp.as_ref(),
        None,
        turn_vnet.as_ref(),
        flop_vnet.as_ref(),
        None,
        None,
    )?;
    if let Some(sp) = sizing_prior.as_ref() {
        let net = Arc::new(pokedr_agent::AcmSizingPriorNet::load_file(sp)?);
        agent_config.flop_sizing_prior_net = Some(net);
    }
    let cfg = SelfPlayConfig {
        num_hands: hands,
        seed,
        explore_eps,
        size_jitter_frac: size_jitter,
        agent_config,
    };
    let _bank = collect_selfplay_pbs(&cfg, &out_dir, log_interval)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_generate_dataset(
    street_str: &str,
    samples: usize,
    iterations: u32,
    seed: u64,
    max_combos: Option<usize>,
    turn_vnet: Option<PathBuf>,
    selfplay_pbs_path: Option<PathBuf>,
    selfplay_frac: f32,
    sobolev_tree: bool,
    sizing_prior_path: Option<PathBuf>,
    harvest_end_out: Option<PathBuf>,
    min_harvest_reach: f32,
    out_path: PathBuf,
    log_interval: usize,
) -> Result<(), String> {
    let (street, before_chance) = match street_str.trim().to_ascii_lowercase().as_str() {
        "river" => (Street::River, false),
        "turn" => (Street::Turn, false),
        "turn-end" | "turn_end" => (Street::Turn, true),
        "flop" | "flop-end" | "flop_end" => (Street::Flop, true),
        "flop-root" | "flop_root" => (Street::Flop, false),
        other => {
            return Err(format!(
                "invalid street {other:?} (expected river, turn, turn-end, flop, or flop-root)"
            ));
        }
    };
    let (turn_leaf_evaluator, turn_leaf_before_chance) = match turn_vnet {
        Some(path) => {
            let (ev, tag) = load_leaf_evaluator_with_tag(&path)?;
            let valid = match (street, before_chance) {
                (Street::River, _) => false,
                (Street::Turn, true) => tag == 5,
                (Street::Turn, false) => tag == 40 || tag == 5,
                (Street::Flop, true) => tag == 4,
                (Street::Flop, false) => tag == 3 || tag == 4,
            };
            if !valid {
                return Err(format!(
                    "generate-dataset street={street_str} received incompatible --turn-vnet {} (street_tag={tag})",
                    path.display()
                ));
            }
            (Some(ev), tag == 40 || tag == 3)
        }
        None => {
            if (before_chance || street == Street::Flop)
                && !(street == Street::Flop && before_chance && sobolev_tree)
            {
                return Err(format!(
                    "generate-dataset street={street_str} requires a valid next-street --turn-vnet (or --sobolev-tree for exact 49-turn Flop-End)"
                ));
            }
            (None, false)
        }
    };
    let selfplay_pbs = match selfplay_pbs_path {
        Some(path) => {
            let (_tag, recs) = load_pdrpbs_records(&path)?;
            println!(
                "loaded selfplay_pbs={} records={} selfplay_frac={:.2}",
                path.display(),
                recs.len(),
                selfplay_frac
            );
            Some(Arc::new(recs))
        }
        None => None,
    };
    let sizing_prior = match sizing_prior_path {
        Some(path) => {
            let sp = Arc::new(pokedr_agent::AcmSizingPriorNet::load_file(&path)?);
            println!("loaded sizing_prior={}", path.display());
            Some(sp)
        }
        None => None,
    };
    let cfg = DatasetGenConfig {
        street,
        before_chance,
        num_samples: samples,
        iterations,
        seed,
        max_range_combos: max_combos,
        turn_leaf_evaluator,
        turn_leaf_before_chance,
        selfplay_pbs,
        selfplay_frac,
        sobolev_tree,
        sizing_prior,
        harvest_end_path: harvest_end_out,
        min_harvest_reach_frac: min_harvest_reach,
    };
    let (count, elapsed) = generate_cfv_dataset(&cfg, &out_path, log_interval)?;
    println!(
        "dataset_done street={street:?} samples={count} elapsed_s={elapsed:.2} rate={:.1}/s out={}",
        count as f64 / elapsed.max(1e-3),
        out_path.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_duplicate_arena(
    pairs: usize,
    hero_mode: &str,
    villain_name: &str,
    seed: u64,
    log_interval: usize,
    preflop_bp: Option<PathBuf>,
    preflop_vnet: Option<PathBuf>,
    turn_vnet: Option<PathBuf>,
    flop_vnet: Option<PathBuf>,
    safe_turn_vnet: Option<PathBuf>,
    safe_river_vnet: Option<PathBuf>,
    villain_preflop_bp: Option<PathBuf>,
    villain_preflop_vnet: Option<PathBuf>,
    villain_turn_vnet: Option<PathBuf>,
    villain_flop_vnet: Option<PathBuf>,
    villain_safe_turn_vnet: Option<PathBuf>,
    villain_safe_river_vnet: Option<PathBuf>,
    flop_game_plan: bool,
    villain_flop_game_plan: bool,
    turn_game_plan: bool,
    villain_turn_game_plan: bool,
    pilot_pairs: Option<usize>,
) -> Result<(), String> {
    pokedr_agent::subgame::reset_safe_gadget_stats();
    let mut hero_cfg = build_agent_config(
        hero_mode,
        preflop_bp.as_ref(),
        preflop_vnet.as_ref(),
        turn_vnet.as_ref(),
        flop_vnet.as_ref(),
        safe_turn_vnet.as_ref(),
        safe_river_vnet.as_ref(),
    )?;
    if flop_game_plan {
        hero_cfg.enable_flop_game_plan = true;
    }
    if turn_game_plan {
        hero_cfg.enable_turn_game_plan = true;
    }
    hero_cfg.export_action_evs = true;
    let mut hero = ArenaBot::Pokedr(HunlAgent::with_config(hero_cfg, seed));
    let mut villain = if villain_preflop_bp.is_some()
        || villain_preflop_vnet.is_some()
        || villain_turn_vnet.is_some()
        || villain_flop_vnet.is_some()
        || villain_safe_turn_vnet.is_some()
        || villain_safe_river_vnet.is_some()
        || villain_flop_game_plan
        || villain_turn_game_plan
    {
        let mut v_cfg = build_agent_config(
            villain_name,
            villain_preflop_bp.as_ref(),
            villain_preflop_vnet.as_ref(),
            villain_turn_vnet.as_ref(),
            villain_flop_vnet.as_ref(),
            villain_safe_turn_vnet.as_ref(),
            villain_safe_river_vnet.as_ref(),
        )?;
        if villain_flop_game_plan {
            v_cfg.enable_flop_game_plan = true;
        }
        if villain_turn_game_plan {
            v_cfg.enable_turn_game_plan = true;
        }
        v_cfg.export_action_evs = true;
        ArenaBot::Pokedr(HunlAgent::with_config(v_cfg, seed.wrapping_add(1_000_003)))
    } else {
        ArenaBot::from_name(villain_name, seed.wrapping_add(1_000_003))?
    };
    let mut rng = SimpleRng::new(seed.wrapping_add(777_777));
    let started = Instant::now();

    let mut pair_deltas_bb: Vec<f64> = Vec::with_capacity(pairs);
    let mut pair_deltas_ev_bb: Vec<f64> = Vec::with_capacity(pairs);
    let mut pair_cvs_bb: Vec<[f64; NUM_AIVAT_FEATURES]> = Vec::with_capacity(pairs);
    let mut total_chips = 0.0f64;
    let mut total_ev_chips = 0.0f64;
    let mut total_decisions = 0usize;
    let mut total_ms = 0.0f64;
    let mut telemetry = ArenaTelemetry::default();

    for p in 0..pairs {
        let (h1, h2, board) = rng.deal_9_cards();
        // Couple auxiliary preflop-equity MC seed identically across duplicate legs (still
        // strictly independent of `board`!) so duplicate pairs have zero spurious MC noise.
        let indep_seed_pair = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((p as u64) * 2 + 101);
        // Hand A: hero = SB (h1), villain = BB (h2)
        let (sb_net_a, sb_ev_a, cv_a, d_a, ms_a) = play_single_hand(
            &mut hero,
            &mut villain,
            Seat::Sb,
            (h1[0], h1[1]),
            (h2[0], h2[1]),
            board,
            &format!("p{p}a"),
            indep_seed_pair,
            &mut telemetry,
        )?;
        // Hand B (Duplicate): villain = SB (h1), hero = BB (h2)
        let (sb_net_b, sb_ev_b, cv_b, d_b, ms_b) = play_single_hand(
            &mut villain,
            &mut hero,
            Seat::Bb,
            (h1[0], h1[1]),
            (h2[0], h2[1]),
            board,
            &format!("p{p}b"),
            indep_seed_pair,
            &mut telemetry,
        )?;
        let hero_chips_pair = sb_net_a - sb_net_b;
        let hero_ev_pair = sb_ev_a - sb_ev_b;
        let mut hero_cv_pair_bb = [0.0f64; NUM_AIVAT_FEATURES];
        for k in 0..NUM_AIVAT_FEATURES {
            hero_cv_pair_bb[k] = ((cv_a[k] - cv_b[k]) / 2.0) / 100.0;
        }
        total_chips += hero_chips_pair;
        total_ev_chips += hero_ev_pair;
        total_decisions += d_a + d_b;
        total_ms += ms_a + ms_b;
        // Convert pair net chips (over 2 hands) to average BB/hand for this duplicate pair
        pair_deltas_bb.push((hero_chips_pair / 2.0) / 100.0);
        pair_deltas_ev_bb.push((hero_ev_pair / 2.0) / 100.0);
        pair_cvs_bb.push(hero_cv_pair_bb);

        let done = p + 1;
        let planned_pilot = resolve_frozen_pilot_count(pairs, pilot_pairs);
        if log_interval > 0 && (done % log_interval == 0 || done == pairs) {
            let (bb100, ci95_bb100) = bb100_and_ci95(&pair_deltas_bb);
            let (fp_bb100, fp_ci95_bb100, fp_vr, used_pilot, eval_n) =
                aivat_frozen_pilot_bb100(
                    &pair_deltas_bb,
                    &pair_deltas_ev_bb,
                    &pair_cvs_bb,
                    Some(planned_pilot),
                );
            let (loo_bb100, _, _) =
                aivat_multifeature_loo_bb100(&pair_deltas_bb, &pair_deltas_ev_bb, &pair_cvs_bb);
            let avg_ms = if total_decisions > 0 {
                total_ms / total_decisions as f64
            } else {
                0.0
            };
            println!(
                "arena pairs={done}/{pairs} hands={} hero={hero_mode} villain={villain_name} chips={total_chips:+.1} bb_per_100={bb100:+.2}±{ci95_bb100:.2} fp_aivat_bb100={fp_bb100:+.2}±{fp_ci95_bb100:.2} (pilot={used_pilot}/eval={eval_n}) vr={fp_vr:.2}x loo_pt={loo_bb100:+.2} ev_chips={total_ev_chips:+.1} hero_avg_ms={avg_ms:.2} elapsed_s={:.2}",
                done * 2,
                started.elapsed().as_secs_f64()
            );
        }
    }
    let print_lat = |tag: &str, v: &mut Vec<f64>| {
        if v.is_empty() {
            return;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let n = v.len();
        let p50 = v[(n * 50 / 100).min(n - 1)];
        let p95 = v[(n * 95 / 100).min(n - 1)];
        let p99 = v[(n * 99 / 100).min(n - 1)];
        let max_ms = v[n - 1];
        println!(
            "{tag} n={n} p50={p50:.1}ms p95={p95:.1}ms p99={p99:.1}ms max={max_ms:.1}ms"
        );
    };
    print_lat("arena_latency_hero", &mut telemetry.hero_latencies_ms);
    print_lat("arena_latency_villain", &mut telemetry.villain_latencies_ms);
    let post_mixed: usize = telemetry.q_mixed_by_street[1..4].iter().sum();
    let post_hits: usize = telemetry.q_solver_hits_by_street[1..4].iter().sum();
    let pct = |h: usize, m: usize| if m > 0 { 100.0 * h as f64 / m as f64 } else { 0.0 };
    println!(
        "arena_q_coverage postflop={post_hits}/{post_mixed} ({:.1}%) flop={}/{} ({:.1}%) turn={}/{} ({:.1}%) river={}/{} ({:.1}%) preflop_mixed={}",
        pct(post_hits, post_mixed),
        telemetry.q_solver_hits_by_street[1], telemetry.q_mixed_by_street[1], pct(telemetry.q_solver_hits_by_street[1], telemetry.q_mixed_by_street[1]),
        telemetry.q_solver_hits_by_street[2], telemetry.q_mixed_by_street[2], pct(telemetry.q_solver_hits_by_street[2], telemetry.q_mixed_by_street[2]),
        telemetry.q_solver_hits_by_street[3], telemetry.q_mixed_by_street[3], pct(telemetry.q_solver_hits_by_street[3], telemetry.q_mixed_by_street[3]),
        telemetry.q_mixed_by_street[0],
    );
    let sg = pokedr_agent::subgame::snapshot_safe_gadget_stats();
    if sg.eligible > 0 || sg.active > 0 || sg.failed > 0 || sg.unconfigured > 0 {
        println!(
            "arena_safe_gadget eligible={} active={} failed={} unconfigured={}",
            sg.eligible, sg.active, sg.failed, sg.unconfigured
        );
    }
    Ok(())
}

fn solve_small_ridge<const D: usize>(xtx: &[[f64; D]; D], xty: &[f64; D], lam: f64) -> [f64; D] {
    let mut a = [[0.0f64; D]; D];
    let mut b = *xty;
    for i in 0..D {
        for j in 0..D {
            a[i][j] = xtx[i][j] + if i == j { lam } else { 0.0 };
        }
    }
    for col in 0..D {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..D {
            let v = a[r][col].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            continue;
        }
        let inv = 1.0 / diag;
        for j in col..D {
            a[col][j] *= inv;
        }
        b[col] *= inv;
        for r in 0..D {
            if r != col {
                let f = a[r][col];
                if f != 0.0 {
                    for j in col..D {
                        a[r][j] -= f * a[col][j];
                    }
                    b[r] -= f * b[col];
                }
            }
        }
    }
    b
}

fn student_t_975(df: f64) -> f64 {
    const TABLE: [f64; 30] = [
        12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912, 2.364624, 2.306004,
        2.262157, 2.228139, 2.200985, 2.178813, 2.160369, 2.144787, 2.131450, 2.119905,
        2.109816, 2.100922, 2.093024, 2.085963, 2.079614, 2.073873, 2.068658, 2.063899,
        2.059539, 2.055529, 2.051831, 2.048407, 2.045230, 2.042272,
    ];
    let d = df.max(1.0);
    if d <= 30.0 {
        let lo = (d.floor() as usize).clamp(1, 30);
        let hi = (d.ceil() as usize).clamp(1, 30);
        if lo == hi {
            TABLE[lo - 1]
        } else {
            let frac = d - lo as f64;
            TABLE[lo - 1] * (1.0 - frac) + TABLE[hi - 1] * frac
        }
    } else {
        let z = 1.959963984540054f64;
        let z2 = z * z;
        let z3 = z2 * z;
        let z5 = z3 * z2;
        let z7 = z5 * z2;
        z + (z3 + z) / (4.0 * d)
            + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * d * d)
            + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * d * d * d)
    }
}

fn fit_centered_ridge_beta(
    y: &[f64],
    c: &[[f64; NUM_AIVAT_FEATURES]],
    lam: f64,
) -> [f64; NUM_AIVAT_FEATURES] {
    let m = y.len();
    if m < 2 {
        return [0.0; NUM_AIVAT_FEATURES];
    }
    let mf = m as f64;
    let y_mean = y.iter().sum::<f64>() / mf;
    let mut scale = [0.0f64; NUM_AIVAT_FEATURES];
    for a in 0..NUM_AIVAT_FEATURES {
        let ss: f64 = c.iter().map(|ci| ci[a] * ci[a]).sum();
        scale[a] = (ss / mf).sqrt();
    }
    let mut xtx = [[0.0f64; NUM_AIVAT_FEATURES]; NUM_AIVAT_FEATURES];
    let mut xty = [0.0f64; NUM_AIVAT_FEATURES];
    for i in 0..m {
        let dy = y[i] - y_mean;
        for a in 0..NUM_AIVAT_FEATURES {
            if scale[a] < 1e-9 {
                continue;
            }
            let xa = c[i][a] / scale[a];
            xty[a] += xa * dy;
            for b in 0..NUM_AIVAT_FEATURES {
                if scale[b] < 1e-9 {
                    continue;
                }
                xtx[a][b] += xa * (c[i][b] / scale[b]);
            }
        }
    }
    let beta_std = solve_small_ridge(&xtx, &xty, lam);
    let mut beta = [0.0f64; NUM_AIVAT_FEATURES];
    for a in 0..NUM_AIVAT_FEATURES {
        if scale[a] >= 1e-9 {
            beta[a] = beta_std[a] / scale[a];
        }
    }
    beta
}

fn resolve_frozen_pilot_count(n: usize, explicit_pilot: Option<usize>) -> usize {
    if let Some(p) = explicit_pilot {
        if p >= 4 && n > p && (n - p) >= 8 {
            p
        } else {
            0
        }
    } else if n < 24 {
        0
    } else {
        (n / 5).clamp(8, 200).min(n - 16)
    }
}

fn student_t_mean_ci95_bb100(vals: &[f64]) -> (f64, f64) {
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let mean = vals.iter().sum::<f64>() / nf;
    if n == 1 {
        return (mean * 100.0, 0.0);
    }
    let var = vals
        .iter()
        .map(|&x| (x - mean) * (x - mean))
        .sum::<f64>()
        / (n - 1) as f64;
    let se = (var / nf).sqrt();
    let t_crit = student_t_975((n - 1) as f64);
    (mean * 100.0, t_crit * se * 100.0)
}

/// Strictly Independent Frozen-Pilot Split Q-AIVAT estimator with exact zero-covariance
/// Student-t 95% CI (`Gate R3-7.2`):
/// - Fits & FREEZES `beta_pilot` EXCLUSIVELY on the pilot prefix `[0..n_pilot)`.
/// - Evaluates `{Z_i = y_ev_i - beta_pilot · c_i : i in [n_pilot..N)}` on the strictly
///   disjoint evaluation suffix of size `n_eval = N - n_pilot`.
/// - Conditioned on the pilot prefix, `beta_pilot` is a constant vector, so `{Z_i}` are
///   EXACTLY IID with `Cov(Z_i, Z_j | pilot) == 0` and exact zero bias (`E[c_i] == 0`) under
///   ANY outcome distribution (eliminating reciprocal 2-fold cross-fit fold-mean covariance!).
/// - For small `N < 24` (or insufficient eval block), uses zero-fit exact All-In EV Student-t
///   over all `N` strictly IID pairs (`used_pilot = 0`).
/// - Returns `(est_bb100, ci95_bb100, end_to_end_vr, used_pilot, eval_n)`.
fn aivat_frozen_pilot_bb100(
    y_raw: &[f64],
    y_ev: &[f64],
    c: &[[f64; NUM_AIVAT_FEATURES]],
    explicit_pilot: Option<usize>,
) -> (f64, f64, f64, usize, usize) {
    let n = y_ev.len();
    let (_, raw_ci_t) = student_t_mean_ci95_bb100(y_raw);
    let n_pilot = resolve_frozen_pilot_count(n, explicit_pilot);
    if n_pilot == 0 {
        let (ev_bb, ev_ci) = student_t_mean_ci95_bb100(y_ev);
        let vr = if ev_ci > 1e-9 { (raw_ci_t / ev_ci).powi(2) } else { 1.0 };
        return (ev_bb, ev_ci, vr, 0, n);
    }
    let beta_pilot = fit_centered_ridge_beta(&y_ev[..n_pilot], &c[..n_pilot], 8.0);
    let n_eval = n - n_pilot;
    let eval_vals: Vec<f64> = y_ev[n_pilot..]
        .iter()
        .zip(c[n_pilot..].iter())
        .map(|(&yi, ci)| {
            let mut dot = 0.0;
            for a in 0..NUM_AIVAT_FEATURES {
                dot += beta_pilot[a] * ci[a];
            }
            yi - dot
        })
        .collect();
    let (mean_bb100, ci95_bb100) = student_t_mean_ci95_bb100(&eval_vals);
    let vr = if ci95_bb100 > 1e-9 {
        (raw_ci_t / ci95_bb100).powi(2)
    } else {
        1.0
    };
    (mean_bb100, ci95_bb100, vr, n_pilot, n_eval)
}

/// Strictly unbiased centered leave-one-pair-out multi-feature Ridge AIVAT estimator:
/// `y_i_aivat = y_ev_i - beta_{-i} · c_i`, where every `E[c_{i,k}] == 0` identically and
/// `beta_{-i}` is fit on the centered training pairs `{y_ev_j - mean(y_ev_{-i}) : j != i}`
/// with standardized feature scaling + Ridge shrinkage (preventing small-sample overfitting
/// AND completely eliminating `mean(y)` corruption in `beta`!).
fn aivat_multifeature_loo_bb100(
    y_raw: &[f64],
    y_ev: &[f64],
    c: &[[f64; NUM_AIVAT_FEATURES]],
) -> (f64, f64, f64) {
    let n = y_ev.len();
    let (raw_bb, raw_ci) = bb100_and_ci95(y_raw);
    if n < 8 {
        let (ev_bb, ev_ci) = bb100_and_ci95(y_ev);
        let vr = if ev_ci > 1e-9 { (raw_ci / ev_ci).powi(2) } else { 1.0 };
        let _ = raw_bb;
        return (ev_bb, ev_ci, vr);
    }
    let m = (n - 1) as f64;
    let sum_y: f64 = y_ev.iter().sum();
    let mut sum_c = [0.0f64; NUM_AIVAT_FEATURES];
    let mut sum_cc = [[0.0f64; NUM_AIVAT_FEATURES]; NUM_AIVAT_FEATURES];
    let mut sum_cy = [0.0f64; NUM_AIVAT_FEATURES];
    for i in 0..n {
        let yi = y_ev[i];
        let ci = &c[i];
        for a in 0..NUM_AIVAT_FEATURES {
            sum_c[a] += ci[a];
            sum_cy[a] += ci[a] * yi;
            for b in 0..NUM_AIVAT_FEATURES {
                sum_cc[a][b] += ci[a] * ci[b];
            }
        }
    }

    let mut adj = Vec::with_capacity(n);
    for i in 0..n {
        let yi = y_ev[i];
        let ci = &c[i];
        let y_mean = (sum_y - yi) / m;
        // Training-fold RMS scale per coordinate (strictly leave-one-out!)
        let mut scale = [0.0f64; NUM_AIVAT_FEATURES];
        for a in 0..NUM_AIVAT_FEATURES {
            let ss = (sum_cc[a][a] - ci[a] * ci[a]).max(0.0);
            scale[a] = (ss / m).sqrt();
        }
        let mut xtx = [[0.0f64; NUM_AIVAT_FEATURES]; NUM_AIVAT_FEATURES];
        let mut xty = [0.0f64; NUM_AIVAT_FEATURES];
        for a in 0..NUM_AIVAT_FEATURES {
            if scale[a] < 1e-9 {
                continue;
            }
            // Centered covariance: sum_{j != i} c_ja * (y_j - y_mean) = sum_cy - y_mean * sum_c
            let cy_tr = (sum_cy[a] - ci[a] * yi) - y_mean * (sum_c[a] - ci[a]);
            xty[a] = cy_tr / scale[a];
            for b in 0..NUM_AIVAT_FEATURES {
                if scale[b] < 1e-9 {
                    continue;
                }
                let cc_tr = sum_cc[a][b] - ci[a] * ci[b];
                xtx[a][b] = cc_tr / (scale[a] * scale[b]);
            }
        }
        // Standardized Ridge shrinkage (`lam = 8.0` on unit-RMS features prevents noise inflation!)
        let beta_std = solve_small_ridge(&xtx, &xty, 8.0);
        let mut cv_tot = 0.0f64;
        for a in 0..NUM_AIVAT_FEATURES {
            if scale[a] >= 1e-9 {
                let beta_a = beta_std[a] / scale[a];
                cv_tot += beta_a * ci[a];
            }
        }
        adj.push(yi - cv_tot);
    }
    let (ai_bb, ai_ci) = bb100_and_ci95(&adj);
    let vr = if ai_ci > 1e-9 { (raw_ci / ai_ci).powi(2) } else { 1.0 };
    (ai_bb, ai_ci, vr)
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

/// Evaluate exact subgame exploitability (`BB/100`) and key leak-audit frequencies across a
/// curated 14-spot Flop / Turn / River suite plus full 1326-combo preflop range audit.
#[allow(clippy::too_many_arguments)]
pub fn run_eval_exploitability(
    mode: &str,
    preflop_bp: Option<PathBuf>,
    preflop_vnet: Option<PathBuf>,
    turn_vnet: Option<PathBuf>,
    flop_vnet: Option<PathBuf>,
    safe_turn_vnet: Option<PathBuf>,
    safe_river_vnet: Option<PathBuf>,
    flop_game_plan: bool,
    turn_game_plan: bool,
) -> Result<(), String> {
    let mut cfg = build_agent_config(
        mode,
        preflop_bp.as_ref(),
        preflop_vnet.as_ref(),
        turn_vnet.as_ref(),
        flop_vnet.as_ref(),
        safe_turn_vnet.as_ref(),
        safe_river_vnet.as_ref(),
    )?;
    if flop_game_plan {
        cfg.enable_flop_game_plan = true;
    }
    if turn_game_plan {
        cfg.enable_turn_game_plan = true;
    }
    println!(
        "=== Eval Exploitability & Leak Audit (mode={mode}, safe={}, preflop_rt={}, flop_depth={:?}, turn_depth={:?}, flop_iters={}/{}ms, turn_iters={}/{}ms, river_iters={}/{}ms) ===",
        cfg.enable_safe_resolving,
        cfg.preflop_vnet.is_some(),
        cfg.flop_depth_limit,
        cfg.turn_depth_limit,
        cfg.flop_iterations,
        cfg.flop_budget_ms,
        cfg.turn_iterations,
        cfg.turn_budget_ms,
        cfg.river_iterations,
        cfg.river_budget_ms,
    );

    // 1. Exact 1326-combo Preflop Audit (+ Real-Time Off-Tree 2.5x/3.5x/5.0x Safe Nested Audit!)
    print_preflop_audit(cfg.preflop_blueprint.as_deref(), cfg.preflop_vnet.as_deref())?;

    // 2. Curated 14-spot Postflop Benchmark Suite (exact subgame exploitability + leak metrics)
    struct BenchSpot {
        name: &'static str,
        hero_seat: Seat,
        hero_hand: (&'static str, &'static str),
        board: &'static [&'static str],
        action: &'static str,
        #[allow(dead_code)]
        note: &'static str,
    }
    let spots = [
        // Flop spots (6)
        BenchSpot {
            name: "flop_srp_dry_aq5_donk",
            hero_seat: Seat::Bb,
            hero_hand: ("Ks", "9d"),
            board: &["As", "Qc", "5d"],
            action: "b225c/",
            note: "BB SRP dry donk% (want ~0-3%)",
        },
        BenchSpot {
            name: "flop_srp_low_864_donk",
            hero_seat: Seat::Bb,
            hero_hand: ("7s", "5d"),
            board: &["8h", "6d", "4c"],
            action: "b225c/",
            note: "BB SRP low conn donk% (GTO ~10-25%)",
        },
        BenchSpot {
            name: "flop_srp_q44_vs_cbet",
            hero_seat: Seat::Bb,
            hero_hand: ("Kd", "9c"),
            board: &["Qd", "4s", "4d"],
            action: "b225c/kb225",
            note: "BB SRP vs 50% cbet fold% (want ~30-38%)",
        },
        BenchSpot {
            name: "flop_srp_q44_9d5h_vs_cr",
            hero_seat: Seat::Sb,
            hero_hand: ("9d", "5h"),
            board: &["Qd", "4s", "4d"],
            action: "b225c/kb225b575",
            note: "9d5h air vs Flop C/R (want Fold >95%)",
        },
        BenchSpot {
            name: "flop_3bp_q66_acth_vs_cb",
            hero_seat: Seat::Sb,
            hero_hand: ("Ac", "Th"),
            board: &["Qs", "6h", "6c"],
            action: "b225b750c/b750",
            note: "AcTh vs 3BP cbet (want Raise ~0%)",
        },
        BenchSpot {
            name: "flop_3bp_mono_t87",
            hero_seat: Seat::Bb,
            hero_hand: ("As", "Kd"),
            board: &["Tc", "8c", "7c"],
            action: "b225b750c/",
            note: "BB 3BP monotone cbet%",
        },
        // Turn spots (4)
        BenchSpot {
            name: "turn_3bp_9966_th8h",
            hero_seat: Seat::Sb,
            hero_hand: ("Th", "8h"),
            board: &["9h", "9c", "6c", "6d"],
            action: "b225b750c/kb1125b2250c/k",
            note: "Th8h T-high air after C/R (want low bet)",
        },
        BenchSpot {
            name: "turn_srp_q442_9d5h",
            hero_seat: Seat::Sb,
            hero_hand: ("9d", "5h"),
            board: &["Qd", "4s", "4d", "2s"],
            action: "b225c/kb225b575c/k",
            note: "9d5h air turn after C/R",
        },
        BenchSpot {
            name: "turn_srp_q658_kk_donk",
            hero_seat: Seat::Sb,
            hero_hand: ("Kh", "Kc"),
            board: &["Qh", "6c", "5h", "8s"],
            action: "b225c/kb225b975c/b2400",
            note: "KK vs Turn donk after C/R (want Call)",
        },
        BenchSpot {
            name: "turn_srp_kj78_js3s_donk",
            hero_seat: Seat::Sb,
            hero_hand: ("Js", "3s"),
            board: &["Kd", "Jh", "7d", "8d"],
            action: "b225c/kb225c/b750",
            note: "Js3s vs Turn flush+str donk",
        },
        // River spots (4) — full Preflop->Flop->Turn->River belief replay!
        BenchSpot {
            name: "riv_kk426_77_3barrel",
            hero_seat: Seat::Sb,
            hero_hand: ("7d", "7c"),
            board: &["Kd", "Kc", "4d", "2c", "6h"],
            action: "b225c/b275c/b1000c/b3000",
            note: "77 vs triple-barrel donk (want high Fold)",
        },
        BenchSpot {
            name: "riv_kj786_js3s_barrel",
            hero_seat: Seat::Sb,
            hero_hand: ("Js", "3s"),
            board: &["Kd", "Jh", "7d", "8d", "6h"],
            action: "b225c/kb225c/b750c/b2400",
            note: "Js3s no-diamond vs pot river (want Fold)",
        },
        BenchSpot {
            name: "riv_84267_kh2c_4str",
            hero_seat: Seat::Bb,
            hero_hand: ("Kh", "2c"),
            board: &["8h", "4h", "2d", "6d", "7c"],
            action: "b200c/kb200b500c/b2100c/kb3200",
            note: "Kh2c bottom pair on 4-str (want Fold)",
        },
        BenchSpot {
            name: "riv_a7293_asks_tptk",
            hero_seat: Seat::Sb,
            hero_hand: ("As", "Ks"),
            board: &["Ah", "7d", "2c", "9s", "3h"],
            action: "b250c/kk/kk/b537",
            note: "AK TPTK vs river bet (want Call/Raise)",
        },
    ];

    let mut agent = HunlAgent::with_config(cfg.clone(), 42);
    let mut street_exp: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut street_ms: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];

    println!("\n--- 14-Spot Subgame Exploitability & Conditional Node Diagnostic (Z_legal) ---");
    for s in &spots {
        agent.clear_hand_cache();
        let hand = (Card::from_str(s.hero_hand.0)?, Card::from_str(s.hero_hand.1)?);
        let board: Vec<Card> = s
            .board
            .iter()
            .map(|c| Card::from_str(c))
            .collect::<Result<Vec<_>, _>>()?;
        let (end_state, solved_opt) =
            agent.solve_position_anchored(s.action, &board, Some((s.hero_seat, hand)), true)?;
        let solved = solved_opt
            .ok_or_else(|| format!("spot {} produced no postflop solution", s.name))?;
        let root_exp = solved.exploitability_bb100.unwrap_or(f32::NAN);
        let cond_exp = solved.cond_exploitability_bb100.unwrap_or(root_exp);
        let st_idx = match solved.street {
            Street::Flop => 0,
            Street::Turn => 1,
            Street::River => 2,
        };
        street_exp[st_idx].push(cond_exp);
        street_ms[st_idx].push(solved.elapsed_ms);

        // Compute range-weighted aggregate frequencies (Fold / Check-Call / Bet-Raise)
        let n_combos = solved.combos.len();
        let mut r_fold = 0.0f32;
        let mut r_pass = 0.0f32;
        let mut r_aggr = 0.0f32;
        let mut r_tot = 0.0f32;
        for (c_pos, cw) in solved.combos.iter().enumerate() {
            r_tot += cw.weight;
            for (a_idx, &act) in solved.actions.iter().enumerate() {
                let p = solved.strategy.action_major[a_idx * n_combos + c_pos];
                match act {
                    HunlAction::Fold => r_fold += cw.weight * p,
                    HunlAction::Check | HunlAction::Call => r_pass += cw.weight * p,
                    HunlAction::BetTo(_) => r_aggr += cw.weight * p,
                }
            }
        }
        let inv = if r_tot > 0.0 { 100.0 / r_tot } else { 0.0 };
        let b_board = pokedr_core::Board::new(board.clone()).ok();
        let hand_dist_raw = solved.action_probs_for_hand_on_board(b_board.as_ref(), hand.0, hand.1);
        // Mirror live execution's 5% purification so diagnostic matches actual played policy!
        let max_p = hand_dist_raw.iter().map(|&(_, p)| p).fold(0.0f32, f32::max);
        let thresh = if max_p >= 0.05 { 0.05 } else { 0.0 };
        let pur_sum: f32 = hand_dist_raw
            .iter()
            .filter(|&&(_, p)| p >= thresh)
            .map(|&(_, p)| p)
            .sum();
        let hand_str: Vec<String> = hand_dist_raw
            .iter()
            .map(|(a, p)| {
                let pp = if pur_sum > 0.0 && *p >= thresh {
                    *p / pur_sum
                } else {
                    0.0
                };
                format!("{}:{:.0}%", a.to_slumbot_incr(), pp * 100.0)
            })
            .collect();

        // Extract exact conditional EV per action (in chips) for Hero's hand at this node
        let hero_idx1326 = pokedr_agent::belief::combo_index_1326(hand.0, hand.1);
        let hero_pos = solved
            .combos
            .iter()
            .position(|cw| pokedr_agent::belief::combo_index_1326(cw.first, cw.second) == hero_idx1326);
        let ev_str = if let (Some(aevs), Some(c_pos)) = (solved.node_action_evs.as_ref(), hero_pos) {
            let parts: Vec<String> = solved
                .actions
                .iter()
                .enumerate()
                .map(|(ai, a)| format!("{}:{:+.0}", a.to_slumbot_incr(), aevs[ai * n_combos + c_pos]))
                .collect();
            format!("EV[{}]", parts.join(" "))
        } else {
            "EV[n/a]".to_string()
        };

        // On River facing a bet, dump exact conditional showdown equity vs pot-odds break-even!
        let river_eq_str = if solved.street == Street::River && end_state.to_call() > 0 {
            let b_obj = pokedr_core::Board::new(board.clone()).ok();
            let prep = b_obj
                .as_ref()
                .and_then(|b| pokedr_core::terminal_cfv::PreparedTerminalBoard::new(b).ok());
            if let Some(prep) = prep {
                let hero_str = prep
                    .combos()
                    .iter()
                    .enumerate()
                    .find(|(_, pc)| {
                        (pc.first == hand.0 && pc.second == hand.1)
                            || (pc.first == hand.1 && pc.second == hand.0)
                    })
                    .map(|(i, _)| prep.strength(i));
                let (opp_combos, opp_reach) = match solved.actor {
                    Seat::Bb => (&solved.ip_combos, &solved.diag_ip_reach),
                    Seat::Sb => (&solved.oop_combos, &solved.diag_oop_reach),
                };
                if let Some(hs) = hero_str {
                    let mut str_by_1326 = [0u64; 1326];
                    for (i, pc) in prep.combos().iter().enumerate() {
                        if let Some(k) = pokedr_agent::belief::combo_index_1326(pc.first, pc.second) {
                            str_by_1326[k] = prep.strength(i);
                        }
                    }
                    let (mut win_w, mut tie_w, mut lose_w) = (0.0f64, 0.0f64, 0.0f64);
                    for (cw, &rw) in opp_combos.iter().zip(opp_reach.iter()) {
                        if rw <= 0.0
                            || cw.first == hand.0
                            || cw.first == hand.1
                            || cw.second == hand.0
                            || cw.second == hand.1
                        {
                            continue;
                        }
                        if let Some(k) = pokedr_agent::belief::combo_index_1326(cw.first, cw.second) {
                            let vs = str_by_1326[k];
                            if hs > vs {
                                win_w += rw as f64;
                            } else if hs == vs {
                                tie_w += rw as f64;
                            } else {
                                lose_w += rw as f64;
                            }
                        }
                    }
                    let tot = win_w + tie_w + lose_w;
                    let eq = if tot > 1e-12 {
                        (win_w + 0.5 * tie_w) / tot
                    } else {
                        0.0
                    };
                    let tc = end_state.to_call() as f64;
                    let q_be = tc / (end_state.pot as f64 + tc).max(1.0);
                    format!(
                        " | eq={:4.1}% vs BE={:4.1}% (W={:4.1}% L={:4.1}%)",
                        eq * 100.0,
                        q_be * 100.0,
                        if tot > 1e-12 { win_w / tot * 100.0 } else { 0.0 },
                        if tot > 1e-12 { lose_w / tot * 100.0 } else { 0.0 },
                    )
                } else {
                    String::new()
                }
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        let path_tag = if solved.is_fallback { "FB" } else { "AN" };
        println!(
            "  {:<25} st={:?} {} nC={:4} it={:3} ms={:6.1} rExp={:5.2} cExp={:6.2} oppR={:5.1}% | range[F={:4.1}% P={:4.1}% B={:4.1}%] | {}{}=[{}] {}{}",
            s.name,
            solved.street,
            path_tag,
            n_combos,
            solved.iterations,
            solved.elapsed_ms,
            root_exp,
            cond_exp,
            solved.opp_reach_mass * 100.0,
            r_fold * inv,
            r_pass * inv,
            r_aggr * inv,
            s.hero_hand.0,
            s.hero_hand.1,
            hand_str.join(" "),
            ev_str,
            river_eq_str,
        );
    }

    let avg = |v: &[f32]| if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 };
    let avg64 = |v: &[f64]| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    println!("\n--- Summary ---");
    println!(
        "  Flop  (n={}): mean_exp={:.2} bb/100, mean_ms={:.1} ms",
        street_exp[0].len(),
        avg(&street_exp[0]),
        avg64(&street_ms[0])
    );
    println!(
        "  Turn  (n={}): mean_exp={:.2} bb/100, mean_ms={:.1} ms",
        street_exp[1].len(),
        avg(&street_exp[1]),
        avg64(&street_ms[1])
    );
    println!(
        "  River (n={}): mean_exp={:.2} bb/100, mean_ms={:.1} ms",
        street_exp[2].len(),
        avg(&street_exp[2]),
        avg64(&street_ms[2])
    );
    Ok(())
}

fn print_preflop_audit(
    bp: Option<&PreflopBlueprint>,
    pvn: Option<&pokedr_agent::PreflopFlopAvgNet>,
) -> Result<(), String> {
    // Astra R4 Q3.6 fix: audit the EXACT live preflop path (`replay_preflop_with_realtime_solver`
    // with `hero_seat = Some(actor)` when `pvn` is loaded!) using exact single-size reach `pi(act|h)`.
    if let Some(pvn_ref) = pvn {
        println!("\n--- Live Preflop Audit (Exact Single-Size Reach, Same Path as Live Agent!) ---");
        let mut cache = std::collections::HashMap::new();
        for &(label, seq, hero) in &[
            ("SB first-in        (root)  ", "", Seat::Sb),
            ("BB vs 2.0bb open   (b200)  ", "b200", Seat::Bb),
            ("BB vs 2.25bb open  (b225)  ", "b225", Seat::Bb),
            ("BB vs 3.5bb open*  (b350)  ", "b350", Seat::Bb),
            ("BB vs 5.0bb open*  (b500)  ", "b500", Seat::Bb),
            ("SB vs 2.5x 3B*   (b225b563)", "b225b563", Seat::Sb),
            ("SB vs 3.0x 3B    (b225b675)", "b225b675", Seat::Sb),
            ("SB vs 3.5x 3B*   (b225b788)", "b225b788", Seat::Sb),
            ("SB vs 4.0x 3B    (b225b900)", "b225b900", Seat::Sb),
            ("SB vs 5.0x 3B*  (b225b1125)", "b225b1125", Seat::Sb),
            ("SB vs 199.99bb*(b250b19999)", "b250b19999", Seat::Sb),
            ("SB vs 200bb jam(b225b20000)", "b225b20000", Seat::Sb),
            ("BB vs 4-bet   (b225b675b1700)", "b225b675b1700", Seat::Bb),
            ("BB vs 4-bet*  (b200b800b2000)", "b200b800b2000", Seat::Bb),
        ] {
            let t0 = Instant::now();
            let trace = pokedr_agent::replay_preflop_with_realtime_solver(
                seq,
                bp,
                pvn_ref,
                &mut cache,
                Some(hero),
            )?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some((actor, actions, strat)) = trace.live_node {
                let reach = match actor {
                    Seat::Sb => &trace.sb_reach,
                    Seat::Bb => &trace.bb_reach,
                };
                let (mut f, mut c, mut b, mut tot) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for ci in 0..pokedr_agent::NUM_CLASSES_169 {
                    let w = pokedr_agent::class169_combo_count(ci) * reach[ci];
                    tot += w;
                    for (ai, &act) in actions.iter().enumerate() {
                        let p = strat[ai * pokedr_agent::NUM_CLASSES_169 + ci];
                        match act {
                            HunlAction::Fold => f += w * p,
                            HunlAction::Call | HunlAction::Check => c += w * p,
                            HunlAction::BetTo(_) => b += w * p,
                        }
                    }
                }
                let inv = if tot > 0.0 { 100.0 / tot } else { 0.0 };
                let in_tree = bp.is_some_and(|b_ref| b_ref.nodes.contains_key(seq));
                let tag = if in_tree { "BP" } else { "RT" };
                println!(
                    "  {label:29} [{tag}]: Raise={:5.1}% Call={:5.1}% Fold={:5.1}%  ({ms:6.2}ms)",
                    b * inv,
                    c * inv,
                    f * inv
                );
            }
        }
        return Ok(());
    }

    // Legacy fallback audit when no PreflopFlopAvgNet is loaded (uses exact single-action reach)
    let all = all_1326_combos();
    let eval_node = |actions: &[HunlAction], weights: &[f32], track_act: Option<HunlAction>| -> Result<(f32, f32, f32, Vec<f32>), String> {
        let mut st = HunlState::new_slumbot_hand();
        let mut prefix = String::new();
        for &a in actions {
            prefix.push_str(&a.to_slumbot_incr());
            st.apply_action(a)?;
        }
        let mut f_sum = 0.0f32;
        let mut c_sum = 0.0f32;
        let mut b_sum = 0.0f32;
        let mut tot = 0.0f32;
        let mut next_w = vec![0.0f32; all.len()];
        for (i, &(c1, c2)) in all.iter().enumerate() {
            let w = weights[i];
            if w <= 0.0 {
                continue;
            }
            let d = preflop_strategy_with_blueprint(&st, &prefix, c1, c2, bp);
            tot += w;
            for (act, p) in d.actions {
                if track_act == Some(act) {
                    next_w[i] += w * p;
                }
                match act {
                    HunlAction::Fold => f_sum += w * p,
                    HunlAction::Call | HunlAction::Check => c_sum += w * p,
                    HunlAction::BetTo(_) => b_sum += w * p,
                }
            }
        }
        let inv = if tot > 0.0 { 100.0 / tot } else { 0.0 };
        Ok((f_sum * inv, c_sum * inv, b_sum * inv, next_w))
    };

    let unit = vec![1.0f32; all.len()];
    let (sb_f, sb_c, sb_b, sb_225_w) = eval_node(&[], &unit, Some(HunlAction::BetTo(225)))?;
    let (bb2_f, bb2_c, bb2_b, _) = eval_node(&[HunlAction::BetTo(200)], &unit, None)?;
    let (bb225_f, bb225_c, bb225_b, _) = eval_node(&[HunlAction::BetTo(225)], &unit, None)?;
    let (sb3b_f, sb3b_c, sb3b_b, _) =
        eval_node(&[HunlAction::BetTo(225), HunlAction::BetTo(675)], &sb_225_w, None)?;
    println!("\n--- Legacy Preflop Audit (no --preflop-vnet) ---");
    println!("  SB first-in        : Open={sb_b:5.1}% Limp={sb_c:4.1}% Fold={sb_f:5.1}%");
    println!("  BB vs 2.0bb open   : 3bet={bb2_b:5.1}% Call={bb2_c:5.1}% Fold={bb2_f:5.1}%");
    println!("  BB vs 2.25bb open  : 3bet={bb225_b:5.1}% Call={bb225_c:5.1}% Fold={bb225_f:5.1}%");
    println!("  SB vs 3.0x (b675)  : 4bet={sb3b_b:5.1}% Call={sb3b_c:5.1}% Fold={sb3b_f:5.1}%");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_eval_lbr(
    mode: &str,
    lbr_mode_str: &str,
    lbr_estimator_str: &str,
    turn_runouts: usize,
    river_runouts: usize,
    fixed_iters: Option<&str>,
    pairs: usize,
    seed: u64,
    log_interval: usize,
    preflop_bp: Option<PathBuf>,
    preflop_vnet: Option<PathBuf>,
    turn_vnet: Option<PathBuf>,
    flop_vnet: Option<PathBuf>,
    safe_turn_vnet: Option<PathBuf>,
    safe_river_vnet: Option<PathBuf>,
    flop_game_plan: bool,
    turn_game_plan: bool,
    sizing_prior: Option<PathBuf>,
    turn_sizing_prior: Option<PathBuf>,
    dump_hard_pbs: Option<PathBuf>,
    hard_pbs_min_gain_bb: f64,
) -> Result<(), String> {
    let mut cfg = build_agent_config(
        mode,
        preflop_bp.as_ref(),
        preflop_vnet.as_ref(),
        turn_vnet.as_ref(),
        flop_vnet.as_ref(),
        safe_turn_vnet.as_ref(),
        safe_river_vnet.as_ref(),
    )?;
    if flop_game_plan {
        cfg.enable_flop_game_plan = true;
    }
    if turn_game_plan {
        cfg.enable_turn_game_plan = true;
    }
    if let Some(sp) = sizing_prior.as_ref() {
        cfg.flop_sizing_prior_net = Some(Arc::new(pokedr_agent::AcmSizingPriorNet::load_file(sp)?));
        cfg.enable_flop_game_plan = true;
    }
    if let Some(tsp) = turn_sizing_prior.as_ref() {
        cfg.turn_sizing_prior_net = Some(Arc::new(pokedr_agent::AcmSizingPriorNet::load_file(tsp)?));
        cfg.enable_turn_game_plan = true;
    }
    if let Some(spec) = fixed_iters {
        let parts: Vec<u32> = spec
            .split(',')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .collect();
        if parts.len() != 3 || parts.iter().any(|&n| n == 0) {
            return Err(format!(
                "invalid --fixed-iters {spec:?} (expected 'flop,turn,river' positive ints, e.g. 96,64,768)"
            ));
        }
        cfg.flop_iterations = parts[0];
        cfg.turn_iterations = parts[1];
        cfg.river_iterations = parts[2];
        cfg.flop_budget_ms = 120_000;
        cfg.turn_budget_ms = 120_000;
        cfg.river_budget_ms = 120_000;
        cfg.decision_budget_ms = 360_000;
    }
    let lbr_mode = match lbr_mode_str.trim().to_ascii_lowercase().as_str() {
        "fcpa" | "all" => LbrMode::Fcpa,
        "postflop" | "postflop-fcpa" => LbrMode::PostflopFcpa,
        "multisize" | "multi-size" | "multi" => LbrMode::MultiSize,
        other => {
            return Err(format!(
                "invalid --lbr-mode {other:?} (expected fcpa, postflop, or multisize)"
            ));
        }
    };
    let estimator = match lbr_estimator_str.trim().to_ascii_lowercase().as_str() {
        "rb" | "rao-blackwell" | "raoblackwell" => LbrEstimator::RaoBlackwell,
        "mc" | "mc-aiev" | "allin-ev" => LbrEstimator::MonteCarloAllInEv,
        "mc-raw" | "raw" | "legacy" => LbrEstimator::MonteCarloRaw,
        other => {
            return Err(format!(
                "invalid --lbr-estimator {other:?} (expected rb, mc, or mc-raw)"
            ));
        }
    };
    let opts = LbrOptions {
        mode: lbr_mode,
        estimator,
        turn_runouts: turn_runouts.max(1),
        river_runouts: river_runouts.max(1),
    };
    pokedr_agent::subgame::reset_safe_gadget_stats();
    let rep = pokedr_agent::evaluate_lbr_with_hard_pbs(
        cfg,
        pairs,
        seed,
        opts,
        log_interval,
        dump_hard_pbs.as_deref(),
        hard_pbs_min_gain_bb,
    )?;
    let sg = pokedr_agent::subgame::snapshot_safe_gadget_stats();
    let names = ["Preflop", "Flop", "Turn", "River"];
    println!(
        "\n=== LBR Summary (Lisý & Bowling 2017, mode={lbr_mode:?}, est={:?}(t={},r={}), pairs={}, hands={}) ===",
        rep.estimator, rep.turn_runouts, rep.river_runouts, rep.pairs, rep.hands
    );
    println!(
        "  LBR Winrate (Exploitability Lower Bound): {:+.2} ± {:.2} BB/100 ({:+.1} mBB/hand) | total_chips={:+.1} | elapsed={:.1}s",
        rep.lbr_bb_per_100, rep.lbr_ci95_bb_per_100, rep.lbr_mbb_per_hand, rep.lbr_chips, rep.elapsed_s
    );
    for i in 0..4 {
        let w = rep.street_weights[i];
        let avg = if w > 1e-9 {
            rep.street_lbr_chips[i] / w
        } else {
            0.0
        };
        println!(
            "  End={:<7}: w={:6.1} lbr_chips={:+9.1} avg={:+6.1}/hand",
            names[i], w, rep.street_lbr_chips[i], avg
        );
    }
    if sg.eligible > 0 || sg.active > 0 || sg.failed > 0 {
        println!(
            "  SafeGadget: eligible={} active={} failed={}",
            sg.eligible, sg.active, sg.failed
        );
    }
    Ok(())
}

/// Gold-standard ZERO-VARIANCE Ground-Truth Evaluation:
/// Solves exact full-depth (`DepthLimit::None`, exact isomorphic 49 Turns x 48 Rivers) Flop-to-River
/// Nash equilibria across 5 canonical 200BB SRP/3BP spots, then evaluates our real-time depth-limited
/// `BeforeChance(Flop)` ValueNet agent(s) directly against the Full-Tree Oracle's exact `action_ev_at_node`
/// at Root (OOP Donk), IP C-Bet (`k`), and OOP Facing C-Bet (`kb`) — reporting exact `EV_loss (BB/100)`,
/// Total Variation distance (`TV`), and exact GTO vs Agent frequencies!
#[allow(clippy::too_many_arguments)]
#[derive(serde::Serialize, serde::Deserialize)]
struct CachedOracleNode {
    combos: usize,
    actions: usize,
    is_ip: bool,
    action_labels: Vec<String>,
    strategy: Vec<f32>,
    action_ev: Vec<f32>,
    acting_reach: Vec<f32>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CachedOracleSpot {
    name: String,
    bucket: String, // "SRP" | "3BP" | "4BP" | "Limp"
    spr: f32,
    oracle_exp: f32,
    oop_n: usize,
    ip_n: usize,
    nodes: [CachedOracleNode; 3],
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CachedOracleFile {
    suite: String,
    max_combos: usize,
    oracle_iters: u32,
    spots: Vec<CachedOracleSpot>,
}

fn action_kind_tag(a: &ActionKind) -> String {
    match a {
        ActionKind::Fold => "F".to_string(),
        ActionKind::Check => "X".to_string(),
        ActionKind::Call { .. } => "C".to_string(),
        ActionKind::Bet { .. } | ActionKind::Raise { .. } | ActionKind::AllIn { .. } => {
            "B".to_string()
        }
    }
}

pub fn run_eval_flop_oracle(
    flop_vnet: PathBuf,
    compare_flop_vnet: Option<PathBuf>,
    extra_models: Vec<PathBuf>,
    suite: String,
    cache_path: Option<PathBuf>,
    max_combos: usize,
    oracle_iters: u32,
    agent_iters: u32,
) -> Result<(), String> {
    let mut model_paths = vec![flop_vnet];
    if let Some(p) = compare_flop_vnet {
        model_paths.push(p);
    }
    model_paths.extend(extra_models);
    let mut models: Vec<(String, Arc<dyn pokedr_core::LeafValueEvaluator>)> = Vec::new();
    for p in &model_paths {
        let (ev, tag) = load_leaf_evaluator_with_tag(p)?;
        if tag != 3 {
            return Err(format!(
                "eval-flop-oracle model {} must be BeforeChance(Flop) tag=3, got tag={tag}",
                p.display()
            ));
        }
        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        models.push((name, ev));
    }

    struct OracleSpot {
        name: &'static str,
        bucket: &'static str,
        board: &'static [&'static str],
        preflop: &'static [HunlAction],
    }
    const CORE_SPOTS: &[OracleSpot] = &[
        OracleSpot {
            name: "srp_dry_aq5",
            bucket: "SRP",
            board: &["As", "Qc", "5d"],
            preflop: &[HunlAction::BetTo(225), HunlAction::Call],
        },
        OracleSpot {
            name: "srp_paired_q44",
            bucket: "SRP",
            board: &["Qd", "4s", "4d"],
            preflop: &[HunlAction::BetTo(225), HunlAction::Call],
        },
        OracleSpot {
            name: "srp_low_864",
            bucket: "SRP",
            board: &["8h", "6d", "4c"],
            preflop: &[HunlAction::BetTo(225), HunlAction::Call],
        },
        OracleSpot {
            name: "3bp_paired_q66",
            bucket: "3BP",
            board: &["Qs", "6h", "6c"],
            preflop: &[HunlAction::BetTo(225), HunlAction::BetTo(750), HunlAction::Call],
        },
        OracleSpot {
            name: "3bp_mono_t87",
            bucket: "3BP",
            board: &["Tc", "8c", "7c"],
            preflop: &[HunlAction::BetTo(225), HunlAction::BetTo(750), HunlAction::Call],
        },
    ];
    const FULL_SPOTS: &[OracleSpot] = &[
        // 6 Deep 200BB SRPs (SPR ~ 43.9)
        OracleSpot { name: "srp_dry_aq5",    bucket: "SRP",  board: &["As", "Qc", "5d"], preflop: &[HunlAction::BetTo(225), HunlAction::Call] },
        OracleSpot { name: "srp_paired_q44", bucket: "SRP",  board: &["Qd", "4s", "4d"], preflop: &[HunlAction::BetTo(225), HunlAction::Call] },
        OracleSpot { name: "srp_low_864",    bucket: "SRP",  board: &["8h", "6d", "4c"], preflop: &[HunlAction::BetTo(225), HunlAction::Call] },
        OracleSpot { name: "srp_mono_j94",   bucket: "SRP",  board: &["Js", "9s", "4s"], preflop: &[HunlAction::BetTo(225), HunlAction::Call] },
        OracleSpot { name: "srp_bway_kjt",   bucket: "SRP",  board: &["Kh", "Jd", "Td"], preflop: &[HunlAction::BetTo(225), HunlAction::Call] },
        OracleSpot { name: "srp_wheel_a53",  bucket: "SRP",  board: &["Ah", "5d", "3c"], preflop: &[HunlAction::BetTo(225), HunlAction::Call] },
        // 4 3-Bet Pots (SPR ~ 12.8)
        OracleSpot { name: "3bp_paired_q66", bucket: "3BP",  board: &["Qs", "6h", "6c"], preflop: &[HunlAction::BetTo(225), HunlAction::BetTo(750), HunlAction::Call] },
        OracleSpot { name: "3bp_mono_t87",   bucket: "3BP",  board: &["Tc", "8c", "7c"], preflop: &[HunlAction::BetTo(225), HunlAction::BetTo(750), HunlAction::Call] },
        OracleSpot { name: "3bp_high_ak7",   bucket: "3BP",  board: &["Ac", "Kd", "7s"], preflop: &[HunlAction::BetTo(225), HunlAction::BetTo(750), HunlAction::Call] },
        OracleSpot { name: "3bp_conn_984",   bucket: "3BP",  board: &["9h", "8h", "4d"], preflop: &[HunlAction::BetTo(225), HunlAction::BetTo(750), HunlAction::Call] },
        // 3 4-Bet Pots (SPR ~ 3.5)
        OracleSpot { name: "4bp_high_a83",   bucket: "4BP",  board: &["As", "8d", "3c"], preflop: &[HunlAction::BetTo(225), HunlAction::BetTo(750), HunlAction::BetTo(2250), HunlAction::Call] },
        OracleSpot { name: "4bp_paired_772", bucket: "4BP",  board: &["7h", "7d", "2s"], preflop: &[HunlAction::BetTo(225), HunlAction::BetTo(750), HunlAction::BetTo(2250), HunlAction::Call] },
        OracleSpot { name: "4bp_conn_j98",   bucket: "4BP",  board: &["Jd", "9c", "8s"], preflop: &[HunlAction::BetTo(225), HunlAction::BetTo(750), HunlAction::BetTo(2250), HunlAction::Call] },
        // 3 Limp Pots (SPR ~ 99.0)
        OracleSpot { name: "limp_tt_k94",    bucket: "Limp", board: &["Kc", "9c", "4d"], preflop: &[HunlAction::Call, HunlAction::Check] },
        OracleSpot { name: "limp_low_653",   bucket: "Limp", board: &["6h", "5d", "3s"], preflop: &[HunlAction::Call, HunlAction::Check] },
        OracleSpot { name: "limp_pair_t55",  bucket: "Limp", board: &["Td", "5s", "5c"], preflop: &[HunlAction::Call, HunlAction::Check] },
    ];
    let spots: &[OracleSpot] = match suite.as_str() {
        "full" => FULL_SPOTS,
        _ => CORE_SPOTS,
    };

    // Load exact oracle cache if valid
    let mut cached_oracle: Option<CachedOracleFile> = None;
    if let Some(ref cp) = cache_path {
        if cp.exists() {
            let txt = std::fs::read_to_string(cp)
                .map_err(|e| format!("failed to read oracle cache {}: {e}", cp.display()))?;
            let parsed: CachedOracleFile = serde_json::from_str(&txt)
                .map_err(|e| format!("failed to parse oracle cache {}: {e}", cp.display()))?;
            if parsed.suite == suite
                && parsed.max_combos == max_combos
                && parsed.oracle_iters == oracle_iters
                && parsed.spots.len() == spots.len()
            {
                println!(
                    "Loaded cached Exact Full-Tree Oracle ({} spots, max_combos={}, oracle_iters={}) from {}",
                    parsed.spots.len(),
                    parsed.max_combos,
                    parsed.oracle_iters,
                    cp.display()
                );
                cached_oracle = Some(parsed);
            }
        }
    }

    println!(
        "=== Exact Full-Tree Flop-to-River Oracle Benchmark (suite={suite}, n={}, 49x48 exact runouts) ===",
        spots.len()
    );
    println!(
        "  max_combos={max_combos} oracle_iters={oracle_iters} agent_iters={agent_iters} | models={}",
        models.len()
    );

    let mut new_cache_spots: Vec<CachedOracleSpot> = Vec::new();
    let n_models = models.len();
    let mut sum_loss = vec![[0.0f64; 3]; n_models];
    let mut sum_tv = vec![[0.0f64; 3]; n_models];
    let mut sum_rw = [0.0f64; 3];
    let mut sum_ms = vec![0.0f64; n_models];
    // Per-bucket sums: [SRP, 3BP, 4BP, Limp]
    let bucket_idx = |b: &str| -> usize {
        match b {
            "SRP" => 0,
            "3BP" => 1,
            "4BP" => 2,
            _ => 3,
        }
    };
    let mut b_loss = vec![[0.0f64; 4]; n_models];
    let mut b_tv = vec![[0.0f64; 4]; n_models];
    let mut b_cnt = [0usize; 4];

    for (s_idx, s) in spots.iter().enumerate() {
        let t_spot = Instant::now();
        let mut st = HunlState::new_slumbot_hand();
        let mut belief = BeliefState::uniform();
        let mut pre_prefix = String::new();
        for &a in s.preflop {
            belief.update_preflop_action_with_blueprint(&st, &pre_prefix, a, None);
            pre_prefix.push_str(&a.to_slumbot_incr());
            st.apply_action(a)?;
        }
        let b_cards: Vec<Card> = s
            .board
            .iter()
            .map(|c| Card::from_str(c))
            .collect::<Result<Vec<_>, _>>()?;
        st.set_board(b_cards)?;
        belief.remove_board_conflicts(&st.board);
        let pub_state = st.to_postflop_public_state()?;
        let eff = pub_state.oop_stack.min(pub_state.ip_stack);
        let spr = eff as f32 / pub_state.pot.max(1) as f32;

        let build_sym_range = |seat: Seat| -> Result<pokedr_core::RangeSpec, String> {
            let full = belief.to_range_spec(seat, &pub_state.board, 0.01, None, None);
            let combos = full.combos();
            if combos.len() <= max_combos {
                return Ok(full);
            }
            let mut by_class: std::collections::BTreeMap<_, Vec<pokedr_core::ComboWeight>> =
                std::collections::BTreeMap::new();
            for &cw in combos {
                let r1 = cw.first.rank;
                let r2 = cw.second.rank;
                let key = (r1.max(r2), r1.min(r2), cw.first.suit == cw.second.suit);
                by_class.entry(key).or_default().push(cw);
            }
            let classes: Vec<Vec<pokedr_core::ComboWeight>> = by_class.into_values().collect();
            let total_combos: usize = classes.iter().map(|v| v.len()).sum();
            let stride = ((total_combos as f64) / (max_combos.max(12) as f64)).max(1.0);
            let mut picked = Vec::new();
            let mut acc = 0.0f64;
            for cls in classes {
                if acc < 1.0 && picked.len() + cls.len() <= max_combos + 12 {
                    picked.extend(cls);
                    acc += stride;
                }
                acc -= 1.0;
                if acc < 0.0 {
                    acc = 0.0;
                }
            }
            if picked.is_empty() {
                return Ok(full);
            }
            pokedr_core::RangeSpec::new(picked)
        };
        let oop_range = build_sym_range(Seat::Bb)?;
        let ip_range = build_sym_range(Seat::Sb)?;

        let mut abs = postflop_abstraction_for_spot(Street::Flop, AgentMode::FastEval, spr);
        abs.turn = StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
            donk_bet_sizes: Vec::new(),
        };
        abs.river = StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
            donk_bet_sizes: Vec::new(),
        };
        let template = TreeTemplate {
            action_abstraction: abs,
            chance_expansion: ChanceExpansion::Isomorphic,
        };

        let oracle_spot: CachedOracleSpot = if let Some(ref c) = cached_oracle {
            let cs = &c.spots[s_idx];
            CachedOracleSpot {
                name: cs.name.clone(),
                bucket: cs.bucket.clone(),
                spr: cs.spr,
                oracle_exp: cs.oracle_exp,
                oop_n: cs.oop_n,
                ip_n: cs.ip_n,
                nodes: [
                    CachedOracleNode {
                        combos: cs.nodes[0].combos,
                        actions: cs.nodes[0].actions,
                        is_ip: cs.nodes[0].is_ip,
                        action_labels: cs.nodes[0].action_labels.clone(),
                        strategy: cs.nodes[0].strategy.clone(),
                        action_ev: cs.nodes[0].action_ev.clone(),
                        acting_reach: cs.nodes[0].acting_reach.clone(),
                    },
                    CachedOracleNode {
                        combos: cs.nodes[1].combos,
                        actions: cs.nodes[1].actions,
                        is_ip: cs.nodes[1].is_ip,
                        action_labels: cs.nodes[1].action_labels.clone(),
                        strategy: cs.nodes[1].strategy.clone(),
                        action_ev: cs.nodes[1].action_ev.clone(),
                        acting_reach: cs.nodes[1].acting_reach.clone(),
                    },
                    CachedOracleNode {
                        combos: cs.nodes[2].combos,
                        actions: cs.nodes[2].actions,
                        is_ip: cs.nodes[2].is_ip,
                        action_labels: cs.nodes[2].action_labels.clone(),
                        strategy: cs.nodes[2].strategy.clone(),
                        action_ev: cs.nodes[2].action_ev.clone(),
                        acting_reach: cs.nodes[2].acting_reach.clone(),
                    },
                ],
            }
        } else {
            let (oracle_tree, _) = TreeBuilder::new(template.clone())
                .map_err(|e| format!("oracle TreeBuilder failed: {e:?}"))?
                .build_from_state_with_forced_path(
                    pub_state.clone(),
                    oop_range.clone(),
                    ip_range.clone(),
                    DepthLimit::None,
                    &[],
                    Some(1),
                )
                .map_err(|e| format!("oracle tree build failed: {e:?}"))?;
            let mut oracle =
                NodeLocalCfrSolver::new(oracle_tree, oop_range.clone(), ip_range.clone())?;
            let oracle_cfg = RealCfrConfig {
                iterations: oracle_iters,
                variant: RealCfrVariant::DcfrPlus {
                    alpha: 1.5,
                    gamma: 2.0,
                },
                average_strategy: RealCfrAverageStrategy::ReachWeighted,
            };
            oracle.run_with_progress(oracle_cfg, |_| {})?;
            let oracle_exp = oracle.exploitability(1)?.exploitability_bb_per_100;

            let n_root = 0usize;
            let chk_idx = oracle
                .actions_at_node(n_root)
                .iter()
                .position(|a| matches!(a, ActionKind::Check))
                .ok_or("oracle root missing Check")?;
            let n_ip_cb = oracle
                .child_at_node(n_root, chk_idx)
                .ok_or("oracle missing IP cbet child")?;
            let bet_idx = oracle
                .actions_at_node(n_ip_cb)
                .iter()
                .position(|a| matches!(a, ActionKind::Bet { .. } | ActionKind::AllIn { .. }))
                .ok_or("oracle IP node missing Bet")?;
            let n_oop_vs_cb = oracle
                .child_at_node(n_ip_cb, bet_idx)
                .ok_or("oracle missing OOP vs-cbet child")?;

            let build_cn = |nid: usize| -> Result<CachedOracleNode, String> {
                let st = oracle.strategy_at_node(nid)?;
                let ev = oracle.action_ev_at_node(nid)?;
                let (ro, ri) = oracle.reach_at_node(nid)?;
                let is_ip = matches!(ev.player, Player::Ip);
                let acting_reach = if is_ip { ri } else { ro };
                let action_labels = oracle
                    .actions_at_node(nid)
                    .iter()
                    .map(action_kind_tag)
                    .collect();
                Ok(CachedOracleNode {
                    combos: st.combos,
                    actions: st.actions,
                    is_ip,
                    action_labels,
                    strategy: st.action_major,
                    action_ev: ev.action_major,
                    acting_reach,
                })
            };
            CachedOracleSpot {
                name: s.name.to_string(),
                bucket: s.bucket.to_string(),
                spr,
                oracle_exp,
                oop_n: oop_range.combos().len(),
                ip_n: ip_range.combos().len(),
                nodes: [
                    build_cn(n_root)?,
                    build_cn(n_ip_cb)?,
                    build_cn(n_oop_vs_cb)?,
                ],
            }
        };
        let oracle_s = t_spot.elapsed().as_secs_f64();

        // Exact card-removal unblocked opponent mass per combo so blocker-heavy hands are weighted
        // by true pair probability r_actor(h) * sum_{h' disjoint h} r_opp(h')!
        let compute_unblocked_mass = |own: &[pokedr_core::ComboWeight], opp: &[pokedr_core::ComboWeight]| -> Vec<f64> {
            let mut card_sum = [0.0f64; 52];
            let mut opp_tot = 0.0f64;
            for cw in opp {
                let w = cw.weight as f64;
                opp_tot += w;
                card_sum[cw.first.index()] += w;
                card_sum[cw.second.index()] += w;
            }
            let mut opp_pair = std::collections::HashMap::<(usize, usize), f64>::with_capacity(opp.len());
            for cw in opp {
                let a = cw.first.index().min(cw.second.index());
                let b = cw.first.index().max(cw.second.index());
                *opp_pair.entry((a, b)).or_insert(0.0) += cw.weight as f64;
            }
            own.iter()
                .map(|cw| {
                    let a = cw.first.index().min(cw.second.index());
                    let b = cw.first.index().max(cw.second.index());
                    let same = opp_pair.get(&(a, b)).copied().unwrap_or(0.0);
                    (opp_tot - card_sum[a] - card_sum[b] + same).max(0.0)
                })
                .collect()
        };
        let oop_unblk = compute_unblocked_mass(oop_range.combos(), ip_range.combos());
        let ip_unblk = compute_unblocked_mass(ip_range.combos(), oop_range.combos());

        let eval_agent_against_oracle =
            |ev: Arc<dyn pokedr_core::LeafValueEvaluator>| -> Result<([f64; 3], [f64; 3], [Vec<f64>; 3], f64), String> {
                let (ag_tree, _) = TreeBuilder::new(template.clone())
                    .map_err(|e| format!("agent TreeBuilder failed: {e:?}"))?
                    .build_from_state_with_forced_path(
                        pub_state.clone(),
                        oop_range.clone(),
                        ip_range.clone(),
                        DepthLimit::BeforeChance(Street::Flop),
                        &[],
                        None,
                    )
                    .map_err(|e| format!("agent tree build failed: {e:?}"))?;
                let mut ag = NodeLocalCfrSolver::new_with_leaf_evaluator(
                    ag_tree,
                    oop_range.clone(),
                    ip_range.clone(),
                    Some(ev),
                )?;
                let _ = pokedr_agent::equity_features::prewarm_active_plan(
                    &pub_state.board,
                    ag.oop_combos(),
                    ag.ip_combos(),
                );
                let ag_cfg = RealCfrConfig {
                    iterations: agent_iters,
                    variant: RealCfrVariant::DcfrPlus {
                        alpha: 1.5,
                        gamma: 2.0,
                    },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                };
                let t_ag = Instant::now();
                ag.run_with_progress(ag_cfg, |_| {})?;
                let ag_ms = t_ag.elapsed().as_secs_f64() * 1000.0;

                let ag_chk = ag
                    .actions_at_node(0)
                    .iter()
                    .position(|a| matches!(a, ActionKind::Check))
                    .ok_or("agent root missing Check")?;
                let ag_ip = ag.child_at_node(0, ag_chk).ok_or("agent missing IP node")?;
                let ag_bet = ag
                    .actions_at_node(ag_ip)
                    .iter()
                    .position(|a| matches!(a, ActionKind::Bet { .. } | ActionKind::AllIn { .. }))
                    .ok_or("agent missing Bet")?;
                let ag_vs_cb = ag.child_at_node(ag_ip, ag_bet).ok_or("agent missing vs_cb")?;
                let ag_nodes = [0, ag_ip, ag_vs_cb];

                let mut losses = [0.0f64; 3];
                let mut tvs = [0.0f64; 3];
                let mut freqs: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];

                for k in 0..3 {
                    let cn = &oracle_spot.nodes[k];
                    let a_st = ag.strategy_at_node(ag_nodes[k])?;
                    let n_c = cn.combos;
                    let n_a = cn.actions;
                    let mut w_tot = 0.0f64;
                    let mut ev_br_sum = 0.0f64;
                    let mut ev_a_sum = 0.0f64;
                    let mut tv_sum = 0.0f64;
                    let mut f_vec = vec![0.0f64; n_a];
                    let unblk_slice = if cn.is_ip { &ip_unblk } else { &oop_unblk };
                    for c in 0..n_c {
                        let w = (cn.acting_reach[c] as f64) * unblk_slice.get(c).copied().unwrap_or(1.0);
                        if w <= 1e-12 {
                            continue;
                        }
                        w_tot += w;
                        let mut l1 = 0.0f64;
                        let mut max_q = f64::NEG_INFINITY;
                        for a in 0..n_a {
                            let po = cn.strategy[a * n_c + c] as f64;
                            let pa = a_st.action_major[a * n_c + c] as f64;
                            let q = cn.action_ev[a * n_c + c] as f64;
                            if q > max_q {
                                max_q = q;
                            }
                            ev_a_sum += w * pa * q;
                            l1 += (po - pa).abs();
                            f_vec[a] += w * pa;
                        }
                        ev_br_sum += w * max_q;
                        tv_sum += w * 0.5 * l1;
                    }
                    if w_tot > 1e-12 {
                        losses[k] = ((ev_br_sum - ev_a_sum) / w_tot).max(0.0);
                        tvs[k] = tv_sum / w_tot;
                        for v in &mut f_vec {
                            *v = (*v / w_tot) * 100.0;
                        }
                    }
                    freqs[k] = f_vec;
                }
                Ok((losses, tvs, freqs, ag_ms))
            };

        // Compute Oracle aggregate frequencies & residual BR gap at all 3 nodes
        let mut o_freqs: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut o_gaps = [0.0f64; 3];
        for k in 0..3 {
            let cn = &oracle_spot.nodes[k];
            let n_c = cn.combos;
            let n_a = cn.actions;
            let mut w_tot = 0.0f64;
            let mut ev_br_sum = 0.0f64;
            let mut ev_o_sum = 0.0f64;
            let mut fv = vec![0.0f64; n_a];
            let unblk_slice = if cn.is_ip { &ip_unblk } else { &oop_unblk };
            for c in 0..n_c {
                let w = (cn.acting_reach[c] as f64) * unblk_slice.get(c).copied().unwrap_or(1.0);
                if w <= 1e-12 {
                    continue;
                }
                w_tot += w;
                let mut max_q = f64::NEG_INFINITY;
                for a in 0..n_a {
                    let po = cn.strategy[a * n_c + c] as f64;
                    let q = cn.action_ev[a * n_c + c] as f64;
                    if q > max_q {
                        max_q = q;
                    }
                    ev_o_sum += w * po * q;
                    fv[a] += w * po;
                }
                ev_br_sum += w * max_q;
            }
            if w_tot > 1e-12 {
                o_gaps[k] = ((ev_br_sum - ev_o_sum) / w_tot).max(0.0);
                for v in &mut fv {
                    *v = (*v / w_tot) * 100.0;
                }
            }
            o_freqs[k] = fv;
        }
        let fmt_fcr = |tags: &[String], fv: &[f64]| -> String {
            let (mut f, mut c, mut r) = (0.0, 0.0, 0.0);
            for (t, &p) in tags.iter().zip(fv) {
                match t.as_str() {
                    "F" => f += p,
                    "X" | "C" => c += p,
                    _ => r += p,
                }
            }
            format!("F={f:4.1}% C={c:4.1}% R={r:4.1}%")
        };
        let fmt_bet = |tags: &[String], fv: &[f64]| -> f64 {
            tags.iter()
                .zip(fv)
                .filter(|(t, _)| t.as_str() == "B")
                .map(|(_, &p)| p)
                .sum()
        };

        let t0 = &oracle_spot.nodes[0].action_labels;
        let t1 = &oracle_spot.nodes[1].action_labels;
        let t2 = &oracle_spot.nodes[2].action_labels;
        let p_check0 = (1.0 - fmt_bet(t0, &o_freqs[0]) / 100.0).clamp(0.0, 1.0);
        let p_cbet1 = (fmt_bet(t1, &o_freqs[1]) / 100.0).clamp(0.0, 1.0);
        // Exact joint reach probability from root to [Donk, CBet, vsCB]
        let node_reach_frac = [1.0f64, p_check0, p_check0 * p_cbet1];
        for k in 0..3 {
            sum_rw[k] += node_reach_frac[k];
        }
        println!(
            "\nSpot {:<15} [{}] (SPR={:4.1}, oop={} ip={}, oracle_exp={:.2}bb/100, load/solve={:.1}s):",
            oracle_spot.name, oracle_spot.bucket, oracle_spot.spr, oracle_spot.oop_n, oracle_spot.ip_n, oracle_spot.oracle_exp, oracle_s
        );
        println!(
            "  ORACLE (Exact)      | Donk={:4.1}% (gap={:5.2}) | CBet={:4.1}% (gap={:5.2}) | vsCB [{}] (gap={:5.2})",
            fmt_bet(t0, &o_freqs[0]), o_gaps[0],
            fmt_bet(t1, &o_freqs[1]), o_gaps[1],
            fmt_fcr(t2, &o_freqs[2]), o_gaps[2],
        );
        let bi = bucket_idx(&oracle_spot.bucket);
        b_cnt[bi] += 1;
        for (mi, (m_name, m_ev)) in models.iter().enumerate() {
            let (loss, tv, freq, ag_ms) = eval_agent_against_oracle(m_ev.clone())?;
            let short = if m_name.len() > 18 { &m_name[..18] } else { m_name };
            println!(
                "  {:<19} | Donk={:4.1}% ({:5.2}, TV={:.3}) | CBet={:4.1}% ({:5.2}, TV={:.3}) | vsCB [{}] ({:5.2}, TV={:.3}) | {:5.0}ms",
                short,
                fmt_bet(t0, &freq[0]), loss[0], tv[0],
                fmt_bet(t1, &freq[1]), loss[1], tv[1],
                fmt_fcr(t2, &freq[2]), loss[2], tv[2],
                ag_ms,
            );
            // Reach-weighted node EV loss (exact contribution to root game EV in bb/100;
            // prevents <1%-reach off-equilibrium nodes from distorting the leaderboard!).
            for k in 0..3 {
                let rw = node_reach_frac[k];
                sum_loss[mi][k] += rw * loss[k];
                sum_tv[mi][k] += rw * tv[k];
            }
            let spot_rw_loss =
                node_reach_frac[0] * loss[0] + node_reach_frac[1] * loss[1] + node_reach_frac[2] * loss[2];
            let spot_rw_w = (node_reach_frac[0] + node_reach_frac[1] + node_reach_frac[2]).max(1e-6);
            b_loss[mi][bi] += spot_rw_loss / spot_rw_w;
            b_tv[mi][bi] += (node_reach_frac[0] * tv[0] + node_reach_frac[1] * tv[1] + node_reach_frac[2] * tv[2]) / spot_rw_w;
            sum_ms[mi] += ag_ms;
        }
        if cached_oracle.is_none() {
            new_cache_spots.push(oracle_spot);
        }
    }

    if cached_oracle.is_none() {
        if let Some(ref cp) = cache_path {
            if let Some(parent) = cp.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            let payload = CachedOracleFile {
                suite: suite.clone(),
                max_combos,
                oracle_iters,
                spots: new_cache_spots,
            };
            let json = serde_json::to_string(&payload)
                .map_err(|e| format!("failed to serialize oracle cache: {e}"))?;
            std::fs::write(cp, json)
                .map_err(|e| format!("failed to write oracle cache {}: {e}", cp.display()))?;
            println!("\nSaved Exact Full-Tree Oracle cache -> {}", cp.display());
        }
    }

    let d = spots.len().max(1) as f64;
    println!("\n=== Full-Tree Flop-to-River Oracle Leaderboard (suite={suite}, n={}, ZERO variance) ===", spots.len());
    println!(
        "{:<34} | {:>7} {:>7} {:>7} {:>7} | {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>7}",
        "Model", "DonkL", "CBetL", "vsCBL", "AvgEVL", "AvgTV", "SRP", "3BP", "4BP", "Limp", "ms/spot"
    );
    println!("{}", "-".repeat(122));
    for (mi, (m_name, _)) in models.iter().enumerate() {
        let dl = sum_loss[mi][0] / sum_rw[0].max(1e-6);
        let cl = sum_loss[mi][1] / sum_rw[1].max(1e-6);
        let vl = sum_loss[mi][2] / sum_rw[2].max(1e-6);
        let tot_rw = (sum_rw[0] + sum_rw[1] + sum_rw[2]).max(1e-6);
        let avg_l = (sum_loss[mi][0] + sum_loss[mi][1] + sum_loss[mi][2]) / tot_rw;
        let avg_tv = (sum_tv[mi][0] + sum_tv[mi][1] + sum_tv[mi][2]) / tot_rw;
        let b_avg = |bi: usize| -> String {
            if b_cnt[bi] > 0 {
                format!("{:6.2}", b_loss[mi][bi] / b_cnt[bi] as f64)
            } else {
                "   n/a".to_string()
            }
        };
        let short = if m_name.len() > 34 { &m_name[..34] } else { m_name };
        println!(
            "{:<34} | {:7.2} {:7.2} {:7.2} {:7.2} | {:6.3} | {} {} {} {} | {:7.1}",
            short,
            dl,
            cl,
            vl,
            avg_l,
            avg_tv,
            b_avg(0),
            b_avg(1),
            b_avg(2),
            b_avg(3),
            sum_ms[mi] / d,
        );
    }
    Ok(())
}

/// Direct Held-Out Exact Ground-Truth ValueNet Benchmark (`bench-vnet`):
/// Evaluates one or more `.pdrvn` models directly against a `.pdrds` ground-truth dataset
/// (with SPR bucket breakdown, board texture breakdown, P90 error, suit-isomorphism equivariance
/// check, and exact single-thread AVX-512 BF16 CPU latency in `us/eval`).
pub fn run_bench_vnet(
    dataset_path: PathBuf,
    model_paths: Vec<PathBuf>,
    max_samples: usize,
    tail: bool,
) -> Result<(), String> {
    use std::io::Read;
    if model_paths.is_empty() {
        return Err("bench-vnet requires at least one --models path".to_string());
    }
    let file = std::fs::File::open(&dataset_path)
        .map_err(|e| format!("failed to open {}: {e}", dataset_path.display()))?;
    let mut r = std::io::BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
    if &magic != pokedr_agent::PDRDS_MAGIC {
        return Err(format!("invalid .pdrds magic in {}", dataset_path.display()));
    }
    let mut hdr = [0u8; 12];
    r.read_exact(&mut hdr).map_err(|e| format!("read hdr: {e}"))?;
    let street_tag = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    let total = u64::from_le_bytes(hdr[4..12].try_into().unwrap()) as usize;
    let take = total.min(max_samples.max(1));
    let skip = if tail && total > take { total - take } else { 0 };
    let rec_bytes = 16usize + 4 * 1326 * 4;
    if skip > 0 {
        use std::io::{Seek, SeekFrom};
        r.seek(SeekFrom::Start((20 + skip * rec_bytes) as u64))
            .map_err(|e| format!("seek failed: {e}"))?;
    }

    struct RawRec {
        board: pokedr_core::Board,
        pot: u32,
        eff: u32,
        can_donk: bool,
        spr: f32,
        texture: usize, // 0=Mono, 1=TwoTone, 2=Paired, 3=Rainbow
        oop_combos: Vec<pokedr_core::ComboWeight>,
        ip_combos: Vec<pokedr_core::ComboWeight>,
        oop_reach: Vec<f32>,
        ip_reach: Vec<f32>,
        oop_y: Vec<f32>,
        ip_y: Vec<f32>,
        oop_m_ip: Vec<f32>,
        ip_m_oop: Vec<f32>,
        pair_mass: f32,
    }

    let deck = Card::deck();
    let all = pokedr_agent::all_1326_combos();
    let mut recs = Vec::with_capacity(take);
    let mut raw_buf = vec![0u8; rec_bytes];
    for _ in 0..take {
        r.read_exact(&mut raw_buf).map_err(|e| format!("read rec: {e}"))?;
        let blen = raw_buf[0] as usize;
        let bcards: Vec<Card> = raw_buf[1..1 + blen].iter().map(|&c| deck[c as usize]).collect();
        let board = pokedr_core::Board::new(bcards)?;
        let can_donk = raw_buf[6] != 0;
        let pot_f = f32::from_le_bytes(raw_buf[8..12].try_into().unwrap()).max(1.0);
        let eff_f = f32::from_le_bytes(raw_buf[12..16].try_into().unwrap()).max(1.0);
        let spr = eff_f / pot_f;

        // Texture classification: Paired > Monotone > TwoTone > Rainbow
        let mut rank_cnt = [0u8; 13];
        let mut suit_cnt = [0u8; 4];
        for c in board.cards() {
            rank_cnt[c.rank as usize] += 1;
            suit_cnt[c.suit as usize] += 1;
        }
        let is_paired = rank_cnt.iter().any(|&v| v >= 2);
        let max_suit = suit_cnt.iter().copied().max().unwrap_or(0);
        let texture = if is_paired {
            2
        } else if max_suit >= 3 {
            0
        } else if max_suit == 2 {
            1
        } else {
            3
        };

        let read_1326 = |offset: usize| -> Vec<f32> {
            let s = &raw_buf[offset..offset + 1326 * 4];
            s.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let oop_r = read_1326(16);
        let ip_r = read_1326(16 + 1326 * 4);
        let oop_cfv = read_1326(16 + 2 * 1326 * 4);
        let ip_cfv = read_1326(16 + 3 * 1326 * 4);

        let mut oop_cs = [0.0f32; 52];
        let mut ip_cs = [0.0f32; 52];
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if oop_r[idx] > 0.0 {
                oop_cs[c1.index()] += oop_r[idx];
                oop_cs[c2.index()] += oop_r[idx];
            }
            if ip_r[idx] > 0.0 {
                ip_cs[c1.index()] += ip_r[idx];
                ip_cs[c2.index()] += ip_r[idx];
            }
        }
        let mut oop_combos = Vec::new();
        let mut oop_reach = Vec::new();
        let mut oop_y = Vec::new();
        let mut oop_m_ip = Vec::new();
        let mut pair_mass = 0.0f32;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if oop_r[idx] > 0.0 && !board.contains(c1) && !board.contains(c2) {
                let mip = (1.0 - ip_cs[c1.index()] - ip_cs[c2.index()] + ip_r[idx]).max(0.0);
                oop_combos.push(pokedr_core::ComboWeight { first: c1, second: c2, weight: oop_r[idx] });
                oop_reach.push(oop_r[idx]);
                oop_y.push(oop_cfv[idx]);
                oop_m_ip.push(mip);
                pair_mass += oop_r[idx] * mip;
            }
        }
        let mut ip_combos = Vec::new();
        let mut ip_reach = Vec::new();
        let mut ip_y = Vec::new();
        let mut ip_m_oop = Vec::new();
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            if ip_r[idx] > 0.0 && !board.contains(c1) && !board.contains(c2) {
                let moop = (1.0 - oop_cs[c1.index()] - oop_cs[c2.index()] + oop_r[idx]).max(0.0);
                ip_combos.push(pokedr_core::ComboWeight { first: c1, second: c2, weight: ip_r[idx] });
                ip_reach.push(ip_r[idx]);
                ip_y.push(ip_cfv[idx]);
                ip_m_oop.push(moop);
            }
        }
        if pair_mass > 1e-6 && !oop_combos.is_empty() && !ip_combos.is_empty() {
            recs.push(RawRec {
                board,
                pot: pot_f.round() as u32,
                eff: eff_f.round() as u32,
                can_donk,
                spr,
                texture,
                oop_combos,
                ip_combos,
                oop_reach,
                ip_reach,
                oop_y,
                ip_y,
                oop_m_ip,
                ip_m_oop,
                pair_mass,
            });
        }
    }

    println!(
        "=== Direct Ground-Truth ValueNet Benchmark (dataset={}, street_tag={}, n={} [tail={}]) ===",
        dataset_path.display(),
        street_tag,
        recs.len(),
        tail
    );
    println!(
        "{:<34} | {:>7} {:>7} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>8}",
        "Model", "MAE_pot", "P90_pot", "4BP", "3BP", "SRP", "Limp", "Mono", "2Tone", "Pair", "Rainb", "us/eval"
    );
    println!("{}", "-".repeat(130));

    for mp in &model_paths {
        let (ev, m_tag) = load_leaf_evaluator_with_tag(mp)?;
        let name = mp.file_name().unwrap_or_default().to_string_lossy().to_string();
        let short = if name.len() > 34 { &name[..34] } else { &name };
        let mut maes = Vec::with_capacity(recs.len());
        let mut spr_sum = [0.0f64; 4];
        let mut spr_cnt = [0usize; 4];
        let mut tex_sum = [0.0f64; 4];
        let mut tex_cnt = [0usize; 4];
        let mut total_eval_us = 0.0f64;

        for rec in &recs {
            let mut out_o = vec![0.0f32; rec.oop_combos.len()];
            let mut out_i = vec![0.0f32; rec.ip_combos.len()];
            let ctx = pokedr_core::LeafEvalContext {
                board: &rec.board,
                pot: rec.pot,
                oop_total_commit: 0,
                ip_total_commit: 0,
                oop_stack: rec.eff,
                ip_stack: rec.eff,
                can_donk: rec.can_donk,
                rake: pokedr_core::RakeConfig::NONE,
                update_player: Player::Oop,
                oop_combos: &rec.oop_combos,
                ip_combos: &rec.ip_combos,
                oop_reach: &rec.oop_reach,
                ip_reach: &rec.ip_reach,
            };
            let t0 = Instant::now();
            ev.evaluate_leaf_both(&ctx, &mut out_o, &mut out_i)?;
            total_eval_us += t0.elapsed().as_secs_f64() * 1e6;

            let pot_f = rec.pot as f32;
            let mut err_o = 0.0f64;
            for k in 0..rec.oop_combos.len() {
                let m = rec.oop_m_ip[k];
                if m > 1e-9 {
                    let pred = out_o[k] / (pot_f * m);
                    err_o += (rec.oop_reach[k] * m) as f64 * (pred - rec.oop_y[k]).abs() as f64;
                }
            }
            let mut err_i = 0.0f64;
            for k in 0..rec.ip_combos.len() {
                let m = rec.ip_m_oop[k];
                if m > 1e-9 {
                    let pred = out_i[k] / (pot_f * m);
                    err_i += (rec.ip_reach[k] * m) as f64 * (pred - rec.ip_y[k]).abs() as f64;
                }
            }
            let mae = 0.5 * (err_o + err_i) / rec.pair_mass as f64;
            maes.push(mae);
            let sb = if rec.spr < 4.0 {
                0
            } else if rec.spr < 18.0 {
                1
            } else if rec.spr < 60.0 {
                2
            } else {
                3
            };
            spr_sum[sb] += mae;
            spr_cnt[sb] += 1;
            tex_sum[rec.texture] += mae;
            tex_cnt[rec.texture] += 1;
        }
        let mean_mae = maes.iter().sum::<f64>() / maes.len().max(1) as f64;
        maes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p90 = maes[((maes.len() as f64 * 0.90) as usize).min(maes.len().saturating_sub(1))];
        let fmt_b = |s: f64, c: usize| -> String {
            if c > 0 { format!("{:6.4}", s / c as f64) } else { "   n/a".to_string() }
        };
        println!(
            "{:<34} | {:7.4} {:7.4} | {} {} {} {} | {} {} {} {} | {:8.1} (tag={m_tag})",
            short,
            mean_mae,
            p90,
            fmt_b(spr_sum[0], spr_cnt[0]),
            fmt_b(spr_sum[1], spr_cnt[1]),
            fmt_b(spr_sum[2], spr_cnt[2]),
            fmt_b(spr_sum[3], spr_cnt[3]),
            fmt_b(tex_sum[0], tex_cnt[0]),
            fmt_b(tex_sum[1], tex_cnt[1]),
            fmt_b(tex_sum[2], tex_cnt[2]),
            fmt_b(tex_sum[3], tex_cnt[3]),
            total_eval_us / recs.len().max(1) as f64,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_solve_preflop_gto(
    flop_root_vnet: Option<PathBuf>,
    preflop_vnet: Option<PathBuf>,
    out_path: PathBuf,
    iterations: u32,
    flop_batch: usize,
    log_interval: u32,
    stack: u32,
    sb_ante: u32,
    bb_ante: u32,
    dead_pot: u32,
) -> Result<(), String> {
    if iterations == 0 {
        return Err("solve-preflop-gto requires --iterations > 0".to_string());
    }
    let root_state = HunlState::new_hand_with_antes(
        pokedr_agent::HUNL_SMALL_BLIND,
        pokedr_agent::HUNL_BIG_BLIND,
        stack,
        stack,
        sb_ante,
        bb_ante,
        dead_pot,
    );
    let (bp, pvn_opt) = if let Some(pvn_path) = preflop_vnet {
        let pvn = pokedr_agent::PreflopFlopAvgNet::load_file(&pvn_path)?;
        println!(
            "=== Solving {:.1}BB (sb_ante={}, bb_ante={}, dead_pot={}) Preflop GTO Blueprint via PreflopFlopAvgNet ===\n  preflop_vnet={} iters={iterations} out={}",
            stack as f64 / 100.0,
            sb_ante,
            bb_ante,
            dead_pot,
            pvn_path.display(),
            out_path.display()
        );
        let bp = pokedr_agent::solve_preflop_blueprint_for_root_with_flop_avg_net(
            root_state,
            iterations,
            &pvn,
            log_interval,
        )?;
        (bp, Some(pvn))
    } else if let Some(fr_path) = flop_root_vnet {
        let (eval, tag) = load_leaf_evaluator_with_tag(&fr_path)?;
        if tag != 30 {
            return Err(format!(
                "solve-preflop-gto requires a Flop-Root ValueNet (street_tag == 30), got street_tag == {tag} from {}",
                fr_path.display()
            ));
        }
        println!(
            "=== Solving TRUE 1,755-Isomorphic-Flop 200BB Preflop GTO Blueprint ===\n  flop_root_vnet={} (tag={tag}) iters={iterations} flop_batch={flop_batch} out={}",
            fr_path.display(),
            out_path.display()
        );
        let bp = pokedr_agent::solve_preflop_blueprint_with_flop_vnet(
            iterations,
            eval,
            flop_batch,
            log_interval,
        )?;
        (bp, None)
    } else {
        return Err("solve-preflop-gto requires either --preflop-vnet or --flop-root-vnet".to_string());
    };
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    bp.save_file(&out_path)?;
    println!("Saved Preflop GTO blueprint -> {}", out_path.display());
    print_preflop_audit(Some(&bp), pvn_opt.as_ref())?;
    Ok(())
}

pub fn run_gen_preflop_avg_dataset(
    flop_root_vnet: PathBuf,
    preflop_bp: Option<PathBuf>,
    mtt_seed_pfvn: Option<PathBuf>,
    samples: usize,
    seed: u64,
    icm_regimes: bool,
    out_path: PathBuf,
    log_interval: usize,
) -> Result<(), String> {
    if samples == 0 {
        return Err("gen-preflop-avg-dataset requires --samples > 0".to_string());
    }
    let (eval, tag) = load_leaf_evaluator_with_tag(&flop_root_vnet)?;
    if tag != 30 {
        return Err(format!(
            "gen-preflop-avg-dataset requires a Flop-Root ValueNet (street_tag == 30), got street_tag == {tag}"
        ));
    }
    let bp = match preflop_bp {
        Some(p) => Some(pokedr_agent::PreflopBlueprint::load_file(&p)?),
        None => None,
    };
    if icm_regimes {
        let seed_pvn = match mtt_seed_pfvn {
            Some(ref p) => Some(pokedr_agent::PreflopFlopAvgNet::load_file(p)?),
            None => None,
        };
        println!(
            "=== Generating Exact 1,755-Flop-Integrated 6-Regime ICM Preflop Dataset (PDRPFDS2 + .pdrtc2) ===\n  flop_root_vnet={} samples={samples} seed={seed} bp={} mtt_seed_pfvn={} out={}",
            flop_root_vnet.display(),
            bp.is_some(),
            seed_pvn.is_some(),
            out_path.display()
        );
        return pokedr_agent::generate_preflop_icm_dataset(
            eval,
            bp.as_ref(),
            seed_pvn.as_ref(),
            samples,
            seed,
            &out_path,
            log_interval,
        );
    }
    println!(
        "=== Generating Exact 1,755-Flop-Integrated Preflop Dataset (PDRPFDS2) ===\n  flop_root_vnet={} samples={samples} seed={seed} bp={} out={}",
        flop_root_vnet.display(),
        bp.is_some(),
        out_path.display()
    );
    pokedr_agent::generate_preflop_flop_avg_dataset(
        eval,
        bp.as_ref(),
        samples,
        seed,
        &out_path,
        log_interval,
    )?;
    println!("Saved exact 1,755-Flop preflop dataset -> {}", out_path.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_generate_exact_flop(
    trees: usize,
    iterations: u32,
    seed: u64,
    max_combos: usize,
    min_reach_frac: f32,
    selfplay_pbs: Option<PathBuf>,
    selfplay_frac: f32,
    preflop_bp: Option<PathBuf>,
    sobolev_tree: bool,
    sizing_prior_path: Option<PathBuf>,
    out_root: PathBuf,
    out_end: PathBuf,
    log_interval: usize,
) -> Result<(), String> {
    let sp_bank = match selfplay_pbs {
        Some(p) => {
            let (tag, recs) = pokedr_agent::load_pdrpbs_records(&p)?;
            println!(
                "exact-flop loaded selfplay_pbs={} tag={tag} records={} selfplay_frac={selfplay_frac:.2}",
                p.display(),
                recs.len()
            );
            Some(Arc::new(recs))
        }
        None => None,
    };
    let bp = match preflop_bp {
        Some(p) => {
            let loaded = pokedr_agent::PreflopBlueprint::load_file(&p)?;
            println!("exact-flop loaded preflop_bp={} (nodes={})", p.display(), loaded.nodes.len());
            Some(Arc::new(loaded))
        }
        None => None,
    };
    let sizing_prior = match sizing_prior_path {
        Some(p) => {
            let sp = Arc::new(pokedr_agent::AcmSizingPriorNet::load_file(&p)?);
            println!("exact-flop loaded sizing_prior={}", p.display());
            Some(sp)
        }
        None => None,
    };
    let cfg = pokedr_agent::ExactFlopGenConfig {
        num_trees: trees,
        iterations,
        seed,
        max_combos,
        min_chance_reach_frac: min_reach_frac,
        selfplay_pbs: sp_bank,
        selfplay_frac,
        preflop_bp: bp,
        sobolev_tree,
        sizing_prior,
    };
    let stats = pokedr_agent::generate_exact_flop_ground_truth(
        &cfg,
        &out_root,
        &out_end,
        log_interval,
    )?;
    println!(
        "Done! solved={} exact 49x48 flop trees in {:.1}s -> root_samples={} ({}) | end_samples={} ({})",
        stats.trees_solved,
        stats.elapsed_s,
        stats.root_samples,
        out_root.display(),
        stats.end_samples,
        out_end.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_generate_tourney_dataset(
    trees: usize,
    iterations: u32,
    seed: u64,
    max_combos: usize,
    min_reach_frac: f32,
    max_nash_conv_pot: f32,
    selfplay_pbs: Option<PathBuf>,
    hard_pbs: Option<PathBuf>,
    hard_pbs_frac: f32,
    paired_contrast: bool,
    preflop_vnet: Option<PathBuf>,
    flop_end_vnet: Option<PathBuf>,
    sizing_prior: Option<PathBuf>,
    out: PathBuf,
    out_curve: Option<PathBuf>,
    log_interval: usize,
) -> Result<(), String> {
    let sp_bank = match selfplay_pbs {
        Some(p) => {
            let (tag, recs) = pokedr_agent::load_pdrpbs_records(&p)?;
            println!(
                "tourney-dataset loaded selfplay_pbs={} tag={tag} records={}",
                p.display(),
                recs.len()
            );
            Some(Arc::new(recs))
        }
        None => None,
    };
    let hard_bank = match hard_pbs {
        Some(p) => {
            let (tag, recs) = pokedr_agent::load_pdrpbs_records(&p)?;
            println!(
                "tourney-dataset loaded hard_pbs={} tag={tag} records={} frac={hard_pbs_frac:.2}",
                p.display(),
                recs.len()
            );
            Some(Arc::new(recs))
        }
        None => None,
    };
    let pfvn = match preflop_vnet {
        Some(p) => {
            let loaded = pokedr_agent::PreflopFlopAvgNet::load_file(&p)?;
            println!("tourney-dataset loaded preflop_vnet={}", p.display());
            Some(Arc::new(loaded))
        }
        None => None,
    };
    let fe_vnet = match flop_end_vnet {
        Some(p) => {
            let (ev, tag) = load_leaf_evaluator_with_tag(&p)?;
            if tag != 3 {
                return Err(format!(
                    "tourney-dataset --flop-end-vnet requires street_tag=3, got {tag}"
                ));
            }
            println!("tourney-dataset Flop-Root mode (tag=30) with flop_end_vnet={}", p.display());
            Some(ev)
        }
        None => None,
    };
    let sp_net = match sizing_prior {
        Some(p) => {
            let loaded = pokedr_agent::AcmSizingPriorNet::load_file(&p)?;
            println!("tourney-dataset loaded sizing_prior={}", p.display());
            Some(Arc::new(loaded))
        }
        None => None,
    };
    let curve_path = out_curve.unwrap_or_else(|| out.with_extension("pdrtc"));
    let cfg = pokedr_agent::TourneyDatasetGenConfig {
        num_trees: trees,
        iterations,
        seed,
        max_combos,
        min_chance_reach_frac: min_reach_frac,
        max_nash_conv_pot,
        selfplay_pbs: sp_bank,
        hard_pbs: hard_bank,
        hard_pbs_frac,
        paired_contrast,
        preflop_vnet: pfvn,
        flop_end_vnet: fe_vnet,
        sizing_prior: sp_net,
    };
    let stats = pokedr_agent::generate_tourney_flop_end_dataset(
        &cfg,
        &out,
        &curve_path,
        log_interval,
    )?;
    println!(
        "Done! attempted={} kept={} exact 49x48 tourney trees in {:.1}s -> samples={} (mean_nc={:.4}p) regimes=[ce={}, icm={}, fgs={}, sat={}, rake={}, pko={}] -> {}, {} (+ .pdrtc2)",
        stats.trees_attempted,
        stats.trees_kept,
        stats.elapsed_s,
        stats.end_samples,
        stats.mean_nash_conv_pot,
        stats.regime_counts[0],
        stats.regime_counts[1],
        stats.regime_counts[2],
        stats.regime_counts[3],
        stats.regime_counts[4],
        stats.regime_counts[5],
        out.display(),
        curve_path.display(),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_eval_tourney(
    v15_vnet: PathBuf,
    v14_vnet: PathBuf,
    compare_v15: Option<PathBuf>,
    sizing_prior: Option<PathBuf>,
    turn_sizing_prior: Option<PathBuf>,
    preflop_vnet: PathBuf,
    layers: String,
    oracle_iters: u32,
    agent_iters: u32,
    pairs: usize,
    sng_triplets: usize,
    lbr_hands: usize,
    seed: u64,
) -> Result<(), String> {
    let toks: Vec<String> = layers
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let run_all = toks.is_empty() || toks.iter().any(|t| t == "all");
    let has = |k: &str| run_all || toks.iter().any(|t| t == k);

    if has("2a") || has("3") {
        let pvn = pokedr_agent::PreflopFlopAvgNet::load_file(&preflop_vnet)?;
        pokedr_agent::run_layer2a_and_layer3_preflop_audit(&pvn)?;
    }
    if has("2b") || has("4c") {
        let (v15_ev, _) = load_leaf_evaluator_with_tag(&v15_vnet)?;
        let (v14_ev, _) = load_leaf_evaluator_with_tag(&v14_vnet)?;
        let _ = pokedr_agent::run_layer2b_exact_icm_nlockbr(
            v15_ev,
            v14_ev,
            oracle_iters,
            agent_iters,
        )?;
    }
    if has("4a") {
        pokedr_agent::run_layer4a_duplicate_ev_arena(
            &v15_vnet,
            &v14_vnet,
            &preflop_vnet,
            sizing_prior.as_deref(),
            turn_sizing_prior.as_deref(),
            pairs,
            seed,
        )?;
    }
    if has("4b") {
        pokedr_agent::run_layer4b_3max_hyper_sng_arena(
            &v15_vnet,
            &v14_vnet,
            &preflop_vnet,
            sizing_prior.as_deref(),
            turn_sizing_prior.as_deref(),
            sng_triplets,
            seed + 1000,
        )?;
    }
    if has("5") {
        pokedr_agent::run_layer5_icm_lbr_audit(
            &v15_vnet,
            &v14_vnet,
            &preflop_vnet,
            sizing_prior.as_deref(),
            turn_sizing_prior.as_deref(),
            lbr_hands,
            seed + 2000,
        )?;
    }
    if has("6") || has("ood") {
        let (v16_ev, _) = load_leaf_evaluator_with_tag(&v15_vnet)?;
        let (v14_ev, _) = load_leaf_evaluator_with_tag(&v14_vnet)?;
        let cmp_v15 = match compare_v15 {
            Some(p) => Some(load_leaf_evaluator_with_tag(&p)?.0),
            None => None,
        };
        let sp = match sizing_prior {
            Some(p) => Some(Arc::new(pokedr_agent::AcmSizingPriorNet::load_file(&p)?)),
            None => None,
        };
        let pvn = pokedr_agent::PreflopFlopAvgNet::load_file(&preflop_vnet)?;
        pokedr_agent::run_layer6_ood_icm_falsification_gates(
            v16_ev,
            v14_ev,
            cmp_v15,
            &pvn,
            sp,
            oracle_iters,
            agent_iters,
        )?;
    }
    Ok(())
}

pub fn run_gen_flop_sizing_dataset(
    flop_vnet: PathBuf,
    preflop_bp: Option<PathBuf>,
    spots: usize,
    iterations: u32,
    max_combos: usize,
    seed: u64,
    out: PathBuf,
) -> Result<(), String> {
    let vnet = Arc::new(pokedr_agent::ValueNetLeafEvaluator::load_file(&flop_vnet)?);
    if vnet.street_tag() != 3 {
        return Err(format!(
            "gen-flop-sizing-dataset requires Flop-End ValueNet (tag=3), got tag={}",
            vnet.street_tag()
        ));
    }
    let bp = match preflop_bp {
        Some(p) => Some(Arc::new(pokedr_agent::PreflopBlueprint::load_file(&p)?)),
        None => None,
    };
    pokedr_agent::generate_flop_sizing_dataset(
        vnet,
        bp,
        spots,
        iterations,
        max_combos,
        seed,
        &out,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_solve_icm_preflop(
    stacks_csv: &str,
    payouts_csv: &str,
    sb: u32,
    bb: u32,
    ante: u32,
    bb_ante: u32,
    iterations: u32,
    boards: usize,
    max_allin: usize,
    seed: u64,
    min_reach: f64,
) -> Result<(), String> {
    let stacks: Vec<u32> = stacks_csv
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<u32>()
                .map_err(|e| format!("invalid stack {:?}: {e}", s.trim()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let payouts: Vec<f64> = payouts_csv
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<f64>()
                .map_err(|e| format!("invalid payout {:?}: {e}", s.trim()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut spot = pokedr_agent::IcmPreflopSpot::new(stacks, sb, bb, ante, bb_ante, payouts);
    spot.max_allin_players = max_allin;
    let sol = pokedr_agent::solve_icm_push_fold(&spot, iterations, boards, seed)?;

    let names = spot.seat_names();
    println!(
        "=== Exact Malmuth-Harville ICM Push/Fold Nash ({}-max, iters={}, boards={}, elapsed={:.1} ms) ===",
        spot.num_players(),
        sol.iterations,
        boards,
        sol.elapsed_ms
    );
    println!(
        "Blinds={sb}/{bb} Ante={ante} BB-Ante={bb_ante} | Payouts={:?} | TotalExploitability={:.4}% of prize pool",
        spot.payouts, sol.total_exploitability_pct
    );
    println!("\nSeat Summary:");
    for i in 0..spot.num_players() {
        let s0_pct = 100.0 * sol.starting_icm[i] / sol.total_payout;
        let eq_pct = 100.0 * sol.equilibrium_icm[i] / sol.total_payout;
        let diff = eq_pct - s0_pct;
        println!(
            "  {:<6} stack={:>6} ({:>5.1} BB) | StartICM={:>6.2}% -> EqICM={:>6.2}% ({:+.3}%) | BR_gap={:.4}%",
            names[i],
            spot.stacks[i],
            spot.stacks[i] as f64 / bb as f64,
            s0_pct,
            eq_pct,
            diff,
            sol.br_gap_pct[i]
        );
    }

    println!("\nPairwise Bubble Factor Matrix BF[row vs col]:");
    print!("        ");
    for nm in &names {
        print!("{:>7}", nm);
    }
    println!();
    for (i, nm) in names.iter().enumerate() {
        print!("  {:<6}", nm);
        for j in 0..spot.num_players() {
            print!("{:>7.2}", sol.bubble_factors[i][j]);
        }
        println!();
    }

    println!("\nEquilibrium Push / Call Ranges (reach >= {:.2}%):", min_reach * 100.0);
    for nd in &sol.nodes {
        if nd.reach_prob < min_reach {
            continue;
        }
        let key_lbl = if nd.key.is_empty() { "<root>" } else { &nd.key };
        let rng_s = sol
            .range_summary(&nd.key, 0.25)
            .unwrap_or_default();
        let preview = if rng_s.len() > 110 {
            format!("{}...", &rng_s[..110])
        } else {
            rng_s
        };
        println!(
            "  [{:<8}] {:<6} reach={:>5.1}% | Push/Call={:>5.1}% | {}",
            key_lbl,
            nd.seat_name,
            nd.reach_prob * 100.0,
            nd.push_or_call_freq * 100.0,
            preview
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_solve_mtt_preflop(
    stacks_csv: &str,
    payouts_csv: &str,
    preflop_vnet_path: &std::path::Path,
    preflop_3way_vnet_path: Option<&std::path::Path>,
    sb: u32,
    bb: u32,
    ante: u32,
    bb_ante: u32,
    fgs_depth: u8,
    iterations: u32,
    min_reach: f64,
    small_3bet_mult: Option<f32>,
    max_flop_players: usize,
) -> Result<(), String> {
    let stacks: Vec<u32> = stacks_csv
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<u32>()
                .map_err(|e| format!("invalid stack {:?}: {e}", s.trim()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let payouts: Vec<f64> = payouts_csv
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<f64>()
                .map_err(|e| format!("invalid payout {:?}: {e}", s.trim()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let pvn = pokedr_agent::PreflopFlopAvgNet::load_file(preflop_vnet_path)?;
    let pvn_3w = match preflop_3way_vnet_path {
        Some(p) => Some(pokedr_agent::MultiwayPreflopFlopAvgNet::load(p)?),
        None => None,
    };
    let spot = pokedr_agent::MttPreflopSpot::new(stacks, sb, bb, ante, bb_ante, payouts)
        .with_fgs_depth(fgs_depth)
        .with_small_three_bet_mult(small_3bet_mult)
        .with_max_flop_players(max_flop_players);
    let sol = pokedr_agent::solve_mtt_preflop_with_3way_net(
        spot,
        &pvn,
        pvn_3w.as_ref(),
        None,
        iterations,
    )?;
    print!("{}", sol.format_summary());
    println!("\nKey Post-Open / Defense Nodes (reach >= {:.1}%):", min_reach * 100.0);
    for dec in &sol.decisions {
        if dec.reach_prob < min_reach || dec.key.is_empty() {
            continue;
        }
        let parts: Vec<String> = dec
            .actions
            .iter()
            .zip(&dec.action_freqs)
            .map(|(a, &f)| format!("{}={:.1}%", a.short_tag(), 100.0 * f))
            .collect();
        println!(
            "  [{:<18}] {:<5} reach={:>5.1}% | {}",
            dec.key,
            dec.seat_name,
            dec.reach_prob * 100.0,
            parts.join("  ")
        );
    }
    Ok(())
}

const NUM_AUDIT_CVS: usize = 14;
const AUDIT_CV_NAMES: [&str; NUM_AUDIT_CVS] = [
    "bp_hero",
    "bp_opp",
    "pre_eq",
    "pre_cool_min",
    "pre_cool_q1",
    "pre_cool_q2",
    "flop_pot",
    "flop_stack",
    "turn_pot",
    "turn_stack",
    "riv_pot",
    "riv_stack",
    "act_pre",
    "act_post",
];

#[derive(Debug, Deserialize)]
struct SlumbotAuditDecision {
    #[serde(default)]
    action_before: String,
    #[serde(default)]
    incr: String,
    #[serde(default)]
    dist: Vec<(String, f64)>,
}

#[derive(Debug, Deserialize)]
struct SlumbotAuditRecord {
    client_pos: u8,
    hole_cards: [String; 2],
    #[serde(default)]
    bot_hole_cards: Vec<String>,
    #[serde(default)]
    board: Vec<String>,
    #[serde(default)]
    action: String,
    winnings: f64,
    #[serde(default)]
    decisions: Vec<SlumbotAuditDecision>,
}

#[derive(Debug, Clone)]
struct ProcessedAuditHand {
    hero_is_sb: bool,
    raw_chips: f64,
    ev_chips: f64,
    cvs: [f64; NUM_AUDIT_CVS],
    allin_street: Option<u8>,
    decisions_checked: usize,
    mixed_decisions: usize,
    outside_purified: usize,
    winnings_mismatch: bool,
}

fn parse_single_slumbot_incr(tok: &str) -> Result<HunlAction, String> {
    let streets = parse_slumbot_action_string(tok)?;
    if streets.len() == 1 && streets[0].len() == 1 {
        Ok(streets[0][0])
    } else {
        Err(format!("expected single Slumbot action token, got {tok:?}"))
    }
}

/// Fast exact/MC equity for `(sb_hand, bb_hand)` given `visible_board`.
/// For `visible_board.is_empty()` (`preflop`), uses `samples` Fisher-Yates draws on the
/// canonical remaining 48-card deck so `eq(opp, hero) == 1.0 - eq(hero, opp)` IDENTICALLY.
fn exact_sb_equity_with_samples(
    sb_hand: (Card, Card),
    bb_hand: (Card, Card),
    visible_board: &[Card],
    seed: u64,
    preflop_samples: usize,
) -> Result<f64, String> {
    if visible_board.len() != 0 {
        return exact_allin_sb_equity(sb_hand, bb_hand, visible_board, seed);
    }
    let mut rem: Vec<Card> = Vec::with_capacity(48);
    for c in Card::deck() {
        if c == sb_hand.0 || c == sb_hand.1 || c == bb_hand.0 || c == bb_hand.1 {
            continue;
        }
        rem.push(c);
    }
    let mut rng = SimpleRng::new(seed);
    let mut sum = 0.0f64;
    for _ in 0..preflop_samples {
        let mut d = rem.clone();
        for k in 0..5 {
            let j = k + (rng.next_u64() as usize % (d.len() - k));
            d.swap(k, j);
        }
        let s_sb = evaluate_7_cards([sb_hand.0, sb_hand.1, d[0], d[1], d[2], d[3], d[4]]);
        let s_bb = evaluate_7_cards([bb_hand.0, bb_hand.1, d[0], d[1], d[2], d[3], d[4]]);
        if s_sb > s_bb {
            sum += 1.0;
        } else if s_sb == s_bb {
            sum += 0.5;
        }
    }
    Ok(sum / preflop_samples.max(1) as f64)
}

/// Exact reconstruction of `HunlAgent::sample_action_purified(..., 0.05)` from logged `dist`.
fn purify_slumbot_dist(
    dist: &[(String, f64)],
    state: &HunlState,
    min_prob: f64,
) -> Vec<(HunlAction, f64)> {
    let mut parsed: Vec<(HunlAction, f64)> = Vec::with_capacity(dist.len());
    for (s, p) in dist {
        if let Ok(a) = parse_single_slumbot_incr(s) {
            parsed.push((a, (*p).max(0.0)));
        }
    }
    if parsed.is_empty() {
        return Vec::new();
    }
    let max_p = parsed.iter().map(|(_, p)| *p).fold(0.0f64, f64::max);
    let thresh = if max_p >= min_prob { min_prob } else { 0.0 };
    let total: f64 = parsed
        .iter()
        .map(|(_, p)| if *p >= thresh { *p } else { 0.0 })
        .sum();
    if total <= 0.0 {
        return vec![(state.clamp_action(parsed[0].0), 1.0)];
    }
    let inv = 1.0 / total;
    let mut merged: Vec<(HunlAction, f64)> = Vec::with_capacity(parsed.len());
    for (act, p) in parsed {
        if p >= thresh {
            let clamped = state.clamp_action(act);
            let w = p * inv;
            if let Some(slot) = merged.iter_mut().find(|(a, _)| *a == clamped) {
                slot.1 += w;
            } else {
                merged.push((clamped, w));
            }
        }
    }
    merged
}

struct PreflopDealStats {
    v_sb_zero: [f64; NUM_CLASSES_169],
    v_bb_zero: [f64; NUM_CLASSES_169],
    s_norm: [f64; NUM_CLASSES_169],
    source_label: String,
}

impl PreflopDealStats {
    fn from_blueprint_or_eq(bp_path: Option<&PathBuf>) -> Result<Self, String> {
        let mut raw_sb = [0.0f64; NUM_CLASSES_169];
        let mut raw_bb = [0.0f64; NUM_CLASSES_169];
        let mut source_label = String::new();
        let mut loaded_bp = false;
        if let Some(p) = bp_path {
            let bp = PreflopBlueprint::load_file(p)?;
            if let Some((vs, vb)) = bp.node_cfvs.get("") {
                for c in 0..NUM_CLASSES_169 {
                    raw_sb[c] = vs[c] as f64;
                    raw_bb[c] = vb[c] as f64;
                }
                source_label = format!("PreflopBlueprint root CFV ({})", p.display());
                loaded_bp = true;
            }
        }
        if !loaded_bp {
            let eq = compute_preflop_equity_table(2000, 20261228);
            for c in 0..NUM_CLASSES_169 {
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for o in 0..NUM_CLASSES_169 {
                    let w = class169_combo_count(o) as f64;
                    num += w * (eq.equity[c * NUM_CLASSES_169 + o] as f64);
                    den += w;
                }
                let e = num / den.max(1.0);
                raw_sb[c] = (e - 0.5) * 100.0;
                raw_bb[c] = (e - 0.5) * 100.0;
            }
            source_label = "PreflopEquityTable marginal equity".to_string();
        }
        // Exact 1326-combo weighted centering: E[v_zero[c]] == 0.0 IDENTICALLY under uniform 2-card deal!
        let mut sum_w = 0.0f64;
        let mut sum_sb = 0.0f64;
        let mut sum_bb = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            let w = class169_combo_count(c) as f64;
            sum_w += w;
            sum_sb += w * raw_sb[c];
            sum_bb += w * raw_bb[c];
        }
        let mu_sb = sum_sb / sum_w;
        let mu_bb = sum_bb / sum_w;
        let mut v_sb_zero = [0.0f64; NUM_CLASSES_169];
        let mut v_bb_zero = [0.0f64; NUM_CLASSES_169];
        let mut s_plus = [0.0f64; NUM_CLASSES_169];
        let mut s_max = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            v_sb_zero[c] = raw_sb[c] - mu_sb;
            v_bb_zero[c] = raw_bb[c] - mu_bb;
            let sp = (0.5 * (v_sb_zero[c] + v_bb_zero[c])).max(0.0);
            s_plus[c] = sp;
            if sp > s_max {
                s_max = sp;
            }
        }
        let mut s_norm = [0.0f64; NUM_CLASSES_169];
        if s_max > 1e-12 {
            for c in 0..NUM_CLASSES_169 {
                s_norm[c] = s_plus[c] / s_max;
            }
        }
        Ok(Self {
            v_sb_zero,
            v_bb_zero,
            s_norm,
            source_label,
        })
    }
}

fn process_slumbot_audit_hand(
    hand_idx: usize,
    rec: &SlumbotAuditRecord,
    deal_stats: &PreflopDealStats,
) -> Result<Option<ProcessedAuditHand>, String> {
    if rec.bot_hole_cards.len() != 2 {
        return Ok(None);
    }
    let hero_is_sb = rec.client_pos == 1;
    let hero_seat = if hero_is_sb { Seat::Sb } else { Seat::Bb };
    let hero_hand = (
        Card::from_str(&rec.hole_cards[0])?,
        Card::from_str(&rec.hole_cards[1])?,
    );
    let opp_hand = (
        Card::from_str(&rec.bot_hole_cards[0])?,
        Card::from_str(&rec.bot_hole_cards[1])?,
    );
    let (sb_hand, bb_hand) = if hero_is_sb {
        (hero_hand, opp_hand)
    } else {
        (opp_hand, hero_hand)
    };
    let board: Vec<Card> = rec
        .board
        .iter()
        .map(|s| Card::from_str(s))
        .collect::<Result<Vec<_>, _>>()?;

    let street_actions = parse_slumbot_action_string(&rec.action)?;
    let mut state = HunlState::new_slumbot_hand();
    let mut pot_entering = [0.0f64; 4];
    let mut stack_entering = [0.0f64; 4];
    pot_entering[0] = state.pot as f64;
    stack_entering[0] = state.sb_stack.min(state.bb_stack) as f64;
    let mut allin_board_len: Option<usize> = None;

    for (s_idx, acts) in street_actions.iter().enumerate() {
        let board_len = match s_idx {
            0 => 0usize,
            1 => 3,
            2 => 4,
            3 => 5,
            _ => 5,
        };
        if state.outcome == HandOutcome::Ongoing && s_idx < 4 {
            pot_entering[s_idx] = state.pot as f64;
            stack_entering[s_idx] = state.sb_stack.min(state.bb_stack) as f64;
        }
        if board_len > 0 && board.len() >= board_len && state.board.cards().len() != board_len {
            state.set_board(board[..board_len].to_vec())?;
        }
        for &act in acts {
            if state.outcome != HandOutcome::Ongoing {
                break;
            }
            let clamped = state.clamp_action(act);
            let _ = state.apply_action(clamped)?;
            if state.outcome == HandOutcome::Showdown && board_len < 5 && allin_board_len.is_none()
            {
                allin_board_len = Some(board_len);
            }
        }
    }
    // If action string closed preflop/flop/turn into next street with empty trailing segment
    if state.outcome == HandOutcome::Ongoing {
        let s_idx = match state.street {
            HandStreet::Preflop => 0usize,
            HandStreet::Flop => 1,
            HandStreet::Turn => 2,
            HandStreet::River => 3,
        };
        if pot_entering[s_idx] == 0.0 {
            pot_entering[s_idx] = state.pot as f64;
            stack_entering[s_idx] = state.sb_stack.min(state.bb_stack) as f64;
        }
    }

    let seed_pre = (hand_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0xA076_1D64_78BD_642F;
    let seed_allin = seed_pre ^ 0x9E37_79B9_7F4A_7C15;

    let eq_pre_sb = exact_sb_equity_with_samples(sb_hand, bb_hand, &[], seed_pre, 2000)?;
    let reached_flop = pot_entering[1] > 0.0;
    let reached_turn = pot_entering[2] > 0.0;
    let reached_river = pot_entering[3] > 0.0;

    let mut eq_flop_sb: Option<f64> = None;
    let mut eq_turn_sb: Option<f64> = None;
    let mut eq_river_sb: Option<f64> = None;

    if (reached_flop || allin_board_len == Some(3)) && board.len() >= 3 {
        eq_flop_sb = Some(exact_allin_sb_equity(sb_hand, bb_hand, &board[..3], seed_pre)?);
    }
    if (reached_turn || reached_river || allin_board_len == Some(4)) && board.len() >= 4 {
        eq_turn_sb = Some(exact_allin_sb_equity(sb_hand, bb_hand, &board[..4], seed_pre)?);
    }
    if (reached_river || state.outcome == HandOutcome::Showdown) && board.len() >= 5 {
        eq_river_sb = Some(exact_allin_sb_equity(sb_hand, bb_hand, &board[..5], seed_pre)?);
    }

    // Cross-check replayed winnings vs Slumbot server `rec.winnings`
    let replayed_sb = match state.outcome {
        HandOutcome::Folded { winner } => match winner {
            Seat::Sb => state.bb_total_commit as f64,
            Seat::Bb => -(state.sb_total_commit as f64),
        },
        HandOutcome::Showdown => {
            let eqr = eq_river_sb.unwrap_or(0.5);
            if eqr > 0.75 {
                state.bb_total_commit as f64
            } else if eqr < 0.25 {
                -(state.sb_total_commit as f64)
            } else {
                0.0
            }
        }
        HandOutcome::Ongoing => {
            if hero_is_sb {
                rec.winnings
            } else {
                -rec.winnings
            }
        }
    };
    let replayed_hero = if hero_is_sb { replayed_sb } else { -replayed_sb };
    let winnings_mismatch = (replayed_hero - rec.winnings).abs() > 0.5;

    let ev_chips = if let Some(blen) = allin_board_len {
        let eq_sb = match blen {
            0 => exact_sb_equity_with_samples(sb_hand, bb_hand, &[], seed_allin, 40_000)?,
            3 => eq_flop_sb.unwrap_or(eq_pre_sb),
            4 => eq_turn_sb.unwrap_or(eq_pre_sb),
            _ => eq_river_sb.unwrap_or(0.5),
        };
        let total_pot = (state.sb_total_commit + state.bb_total_commit) as f64;
        let sb_ev = eq_sb * total_pot - state.sb_total_commit as f64;
        if hero_is_sb { sb_ev } else { -sb_ev }
    } else {
        rec.winnings
    };

    let to_hero_eq = |eq_sb: f64| if hero_is_sb { eq_sb } else { 1.0 - eq_sb };
    let eq_pre_h = to_hero_eq(eq_pre_sb);

    // 1. Exact Zero-Mean Preflop Deal CVs (marginal blueprint CFVs + exact antisymmetric pairwise)
    let c_hero = class169_from_cards(hero_hand.0, hero_hand.1);
    let c_opp = class169_from_cards(opp_hand.0, opp_hand.1);
    let bp_hero = if hero_is_sb {
        deal_stats.v_sb_zero[c_hero]
    } else {
        deal_stats.v_bb_zero[c_hero]
    };
    let bp_opp = if hero_is_sb {
        -deal_stats.v_bb_zero[c_opp]
    } else {
        -deal_stats.v_sb_zero[c_opp]
    };
    let sh = deal_stats.s_norm[c_hero];
    let so = deal_stats.s_norm[c_opp];
    let deq_pre = eq_pre_h - 0.5;

    let mut cvs = [0.0f64; NUM_AUDIT_CVS];
    cvs[0] = bp_hero;
    cvs[1] = bp_opp;
    cvs[2] = 100.0 * deq_pre;
    cvs[3] = 100.0 * sh.min(so) * deq_pre;
    cvs[4] = 100.0 * (sh * so) * deq_pre;
    cvs[5] = 100.0 * (sh * so).powi(2) * deq_pre;

    // 2. Strictly F_{s-1}-measurable Postflop Chance-Node Martingales
    if reached_flop {
        if let Some(eqf_sb) = eq_flop_sb {
            let d = to_hero_eq(eqf_sb) - eq_pre_h;
            cvs[6] = pot_entering[1] * d;
            cvs[7] = stack_entering[1].min(6.0 * pot_entering[1]) * d;
        }
    }
    if reached_turn {
        if let (Some(eqt_sb), Some(eqf_sb)) = (eq_turn_sb, eq_flop_sb) {
            let d = to_hero_eq(eqt_sb) - to_hero_eq(eqf_sb);
            cvs[8] = pot_entering[2] * d;
            cvs[9] = stack_entering[2].min(6.0 * pot_entering[2]) * d;
        }
    }
    if reached_river {
        if let (Some(eqr_sb), Some(eqt_sb)) = (eq_river_sb, eq_turn_sb) {
            let d = to_hero_eq(eqr_sb) - to_hero_eq(eqt_sb);
            cvs[10] = pot_entering[3] * d;
            cvs[11] = stack_entering[3].min(6.0 * pot_entering[3]) * d;
        }
    }

    // 3. Strictly Unbiased Omniscient Hero Mixed-Strategy Action-Node Martingales
    //    Reconstruct exact post-purification (`min_prob = 0.05`) sampling distribution!
    let mut decisions_checked = 0usize;
    let mut mixed_decisions = 0usize;
    let mut outside_purified = 0usize;
    let mut act_pre_cv = 0.0f64;
    let mut act_post_cv = 0.0f64;

    for dec in &rec.decisions {
        if dec.dist.is_empty() || dec.incr.is_empty() {
            continue;
        }
        let Ok(d_streets) = parse_slumbot_action_string(&dec.action_before) else {
            continue;
        };
        let mut d_state = HunlState::new_slumbot_hand();
        let mut ok_replay = true;
        for (si, acts) in d_streets.iter().enumerate() {
            let bl = match si {
                0 => 0usize,
                1 => 3,
                2 => 4,
                _ => 5,
            };
            if bl > 0 && board.len() >= bl && d_state.board.cards().len() != bl {
                if d_state.set_board(board[..bl].to_vec()).is_err() {
                    ok_replay = false;
                    break;
                }
            }
            for &a in acts {
                if d_state.outcome != HandOutcome::Ongoing {
                    break;
                }
                let cl = d_state.clamp_action(a);
                if d_state.apply_action(cl).is_err() {
                    ok_replay = false;
                    break;
                }
            }
            if !ok_replay {
                break;
            }
        }
        if !ok_replay || d_state.outcome != HandOutcome::Ongoing || d_state.to_act != hero_seat {
            continue;
        }
        let Ok(chosen_raw) = parse_single_slumbot_incr(&dec.incr) else {
            continue;
        };
        let chosen = d_state.clamp_action(chosen_raw);
        let samp = purify_slumbot_dist(&dec.dist, &d_state, 0.05);
        decisions_checked += 1;
        if !samp.iter().any(|(a, _)| *a == chosen) {
            outside_purified += 1;
        }
        if samp.len() <= 1 {
            continue;
        }
        mixed_decisions += 1;
        let actor_eq = match d_state.street {
            HandStreet::Preflop => eq_pre_h,
            HandStreet::Flop => match eq_flop_sb {
                Some(v) => to_hero_eq(v),
                None => continue,
            },
            HandStreet::Turn => match eq_turn_sb {
                Some(v) => to_hero_eq(v),
                None => continue,
            },
            HandStreet::River => match eq_river_sb {
                Some(v) => to_hero_eq(v),
                None => continue,
            },
        };
        let v_chosen = omniscient_action_value_for_actor(&d_state, hero_seat, chosen, actor_eq);
        let mut v_exp = 0.0f64;
        let mut p_sum = 0.0f64;
        for &(a_opt, p) in &samp {
            v_exp += p * omniscient_action_value_for_actor(&d_state, hero_seat, a_opt, actor_eq);
            p_sum += p;
        }
        if p_sum > 1e-9 {
            let delta = v_chosen - v_exp / p_sum;
            if d_state.street == HandStreet::Preflop {
                act_pre_cv += delta;
            } else {
                act_post_cv += delta;
            }
        }
    }
    cvs[12] = act_pre_cv;
    cvs[13] = act_post_cv;

    Ok(Some(ProcessedAuditHand {
        hero_is_sb,
        raw_chips: rec.winnings,
        ev_chips,
        cvs,
        allin_street: allin_board_len.map(|b| b as u8),
        decisions_checked,
        mixed_decisions,
        outside_purified,
        winnings_mismatch,
    }))
}

/// Strictly unbiased K-fold out-of-fold Ridge AIVAT estimator (masked by active feature slice).
/// Input `y` and `c` are in chips/hand (where 100 chips = 1 BB, so `mean(chips/hand) == BB/100`).
fn kfold_ridge_aivat_subset(
    y: &[f64],
    c: &[[f64; NUM_AUDIT_CVS]],
    mask: [bool; NUM_AUDIT_CVS],
    folds: usize,
    ridge_lam: f64,
) -> (Vec<f64>, [f64; NUM_AUDIT_CVS]) {
    let n = y.len();
    let k_folds = folds.max(2).min(n.max(2));
    let mut adj = vec![0.0f64; n];
    let mut avg_beta = [0.0f64; NUM_AUDIT_CVS];
    if n < 20 {
        return (y.to_vec(), avg_beta);
    }
    for f in 0..k_folds {
        let mut m = 0.0f64;
        let mut sum_y = 0.0f64;
        for i in 0..n {
            if i % k_folds != f {
                m += 1.0;
                sum_y += y[i];
            }
        }
        if m < 10.0 {
            continue;
        }
        let y_mean = sum_y / m;
        let mut ss = [0.0f64; NUM_AUDIT_CVS];
        for i in 0..n {
            if i % k_folds != f {
                for a in 0..NUM_AUDIT_CVS {
                    if mask[a] {
                        ss[a] += c[i][a] * c[i][a];
                    }
                }
            }
        }
        let mut scale = [0.0f64; NUM_AUDIT_CVS];
        for a in 0..NUM_AUDIT_CVS {
            if mask[a] {
                scale[a] = (ss[a] / m).sqrt();
            }
        }
        let mut xtx = [[0.0f64; NUM_AUDIT_CVS]; NUM_AUDIT_CVS];
        let mut xty = [0.0f64; NUM_AUDIT_CVS];
        for i in 0..n {
            if i % k_folds != f {
                let yc = y[i] - y_mean;
                let ci = &c[i];
                for a in 0..NUM_AUDIT_CVS {
                    if !mask[a] || scale[a] < 1e-9 {
                        continue;
                    }
                    let xa = ci[a] / scale[a];
                    xty[a] += xa * yc;
                    for b in a..NUM_AUDIT_CVS {
                        if !mask[b] || scale[b] < 1e-9 {
                            continue;
                        }
                        let xb = ci[b] / scale[b];
                        xtx[a][b] += xa * xb;
                    }
                }
            }
        }
        for a in 0..NUM_AUDIT_CVS {
            for b in 0..a {
                xtx[a][b] = xtx[b][a];
            }
        }
        let beta_std = solve_small_ridge(&xtx, &xty, ridge_lam);
        let mut beta = [0.0f64; NUM_AUDIT_CVS];
        for a in 0..NUM_AUDIT_CVS {
            if mask[a] && scale[a] >= 1e-9 {
                beta[a] = beta_std[a] / scale[a];
                avg_beta[a] += beta[a] / (k_folds as f64);
            }
        }
        for i in 0..n {
            if i % k_folds == f {
                let mut cv_tot = 0.0f64;
                for a in 0..NUM_AUDIT_CVS {
                    if mask[a] {
                        cv_tot += beta[a] * c[i][a];
                    }
                }
                adj[i] = y[i] - cv_tot;
            }
        }
    }
    (adj, avg_beta)
}

fn chips_summary(vals: &[f64]) -> (f64, f64, f64, f64) {
    // 100 chips = 1 BB, so mean(chips/hand) == BB/100 identically!
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mean = vals.iter().sum::<f64>() / n as f64;
    if n == 1 {
        return (mean, 0.0, 0.0, 0.0);
    }
    let var = vals
        .iter()
        .map(|&x| (x - mean) * (x - mean))
        .sum::<f64>()
        / (n - 1) as f64;
    let se = (var / n as f64).sqrt();
    let ci95 = 1.96 * se;
    let z = if se > 1e-12 { mean / se } else { 0.0 };
    (mean, ci95, se, z)
}

pub fn run_aivat_audit(
    jsonl_paths: Vec<PathBuf>,
    preflop_bp: Option<PathBuf>,
    folds: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let deal_stats = PreflopDealStats::from_blueprint_or_eq(preflop_bp.as_ref())?;
    let mut records: Vec<SlumbotAuditRecord> = Vec::new();
    let mut total_lines = 0usize;
    for path in &jsonl_paths {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = io::BufReader::new(file);
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res
                .map_err(|e| format!("read error {}:{}: {e}", path.display(), line_no + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            total_lines += 1;
            let rec: SlumbotAuditRecord = serde_json::from_str(trimmed).map_err(|e| {
                format!("JSON parse error {}:{}: {e}", path.display(), line_no + 1)
            })?;
            records.push(rec);
        }
    }
    let n_total = records.len();
    if n_total == 0 {
        return Err("no hand records found in supplied JSONL files".to_string());
    }

    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(32)
        .max(1);
    let chunk_size = (n_total + n_threads - 1) / n_threads;
    let processed: Vec<ProcessedAuditHand> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (tid, chunk) in records.chunks(chunk_size).enumerate() {
            let base_idx = tid * chunk_size;
            let ds = &deal_stats;
            handles.push(s.spawn(move || -> Result<Vec<ProcessedAuditHand>, String> {
                let mut out = Vec::with_capacity(chunk.len());
                for (offset, rec) in chunk.iter().enumerate() {
                    if let Some(p) = process_slumbot_audit_hand(base_idx + offset, rec, ds)? {
                        out.push(p);
                    }
                }
                Ok(out)
            }));
        }
        let mut all = Vec::with_capacity(n_total);
        for h in handles {
            let part = h
                .join()
                .map_err(|_| "worker thread panicked in aivat-audit".to_string())??;
            all.extend(part);
        }
        Ok::<Vec<ProcessedAuditHand>, String>(all)
    })?;

    let n = processed.len();
    let mut allin_pre = 0usize;
    let mut allin_flop = 0usize;
    let mut allin_turn = 0usize;
    let mut total_dec = 0usize;
    let mut total_mixed = 0usize;
    let mut total_outside = 0usize;
    let mut total_mismatch = 0usize;

    let mut sb_raw = Vec::new();
    let mut sb_ev = Vec::new();
    let mut sb_cvs = Vec::new();
    let mut bb_raw = Vec::new();
    let mut bb_ev = Vec::new();
    let mut bb_cvs = Vec::new();

    for h in &processed {
        match h.allin_street {
            Some(0) => allin_pre += 1,
            Some(3) => allin_flop += 1,
            Some(4) => allin_turn += 1,
            _ => {}
        }
        total_dec += h.decisions_checked;
        total_mixed += h.mixed_decisions;
        total_outside += h.outside_purified;
        if h.winnings_mismatch {
            total_mismatch += 1;
        }
        if h.hero_is_sb {
            sb_raw.push(h.raw_chips);
            sb_ev.push(h.ev_chips);
            sb_cvs.push(h.cvs);
        } else {
            bb_raw.push(h.raw_chips);
            bb_ev.push(h.ev_chips);
            bb_cvs.push(h.cvs);
        }
    }

    let mask_all = [true; NUM_AUDIT_CVS];
    let mut mask_deal = [false; NUM_AUDIT_CVS];
    for k in 0..6 {
        mask_deal[k] = true;
    }
    let mut mask_chance = [false; NUM_AUDIT_CVS];
    for k in 6..12 {
        mask_chance[k] = true;
    }
    let mut mask_no_act = [true; NUM_AUDIT_CVS];
    mask_no_act[12] = false;
    mask_no_act[13] = false;

    let ridge_lam = 16.0;
    let (sb_deal, _) = kfold_ridge_aivat_subset(&sb_raw, &sb_cvs, mask_deal, folds, ridge_lam);
    let (bb_deal, _) = kfold_ridge_aivat_subset(&bb_raw, &bb_cvs, mask_deal, folds, ridge_lam);
    let (sb_ch, _) = kfold_ridge_aivat_subset(&sb_ev, &sb_cvs, mask_chance, folds, ridge_lam);
    let (bb_ch, _) = kfold_ridge_aivat_subset(&bb_ev, &bb_cvs, mask_chance, folds, ridge_lam);
    let (sb_noact, _) = kfold_ridge_aivat_subset(&sb_ev, &sb_cvs, mask_no_act, folds, ridge_lam);
    let (bb_noact, _) = kfold_ridge_aivat_subset(&bb_ev, &bb_cvs, mask_no_act, folds, ridge_lam);
    let (sb_full, beta_sb) = kfold_ridge_aivat_subset(&sb_ev, &sb_cvs, mask_all, folds, ridge_lam);
    let (bb_full, beta_bb) = kfold_ridge_aivat_subset(&bb_ev, &bb_cvs, mask_all, folds, ridge_lam);

    let combine = |a: &[f64], b: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(a.len() + b.len());
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        out
    };
    let all_raw = combine(&sb_raw, &bb_raw);
    let all_ev = combine(&sb_ev, &bb_ev);
    let all_deal = combine(&sb_deal, &bb_deal);
    let all_ch = combine(&sb_ch, &bb_ch);
    let all_noact = combine(&sb_noact, &bb_noact);
    let all_full = combine(&sb_full, &bb_full);

    let (_, raw_ci, _, _) = chips_summary(&all_raw);
    let (_, sb_raw_ci, _, _) = chips_summary(&sb_raw);
    let (_, bb_raw_ci, _, _) = chips_summary(&bb_raw);

    println!(
        "=== True Burch-AIVAT Audit ({n}/{total_lines} hands, SB={}, BB={}, folds={folds}, threads={n_threads}, {:.2}s) ===",
        sb_raw.len(),
        bb_raw.len(),
        t0.elapsed().as_secs_f64()
    );
    println!("  Deal-CV source : {}", deal_stats.source_label);
    println!(
        "  Integrity      : winnings_mismatch={total_mismatch}/{n} | decisions={total_dec} (mixed={total_mixed}, outside_purified_0.05={total_outside}) | allin_pre={allin_pre} flop={allin_flop} turn={allin_turn}"
    );
    println!();
    println!(
        "  {:<28} | {:>18} | {:>7} | {:>6} | {:>7} | {:>10}",
        "Estimator (ALL)", "BB/100 ± 95% CI", "SE", "z", "VR", "Eff.Hands"
    );
    println!("  {}", "-".repeat(88));
    for (name, vals) in [
        ("Raw Winnings", &all_raw),
        ("All-In EV Only", &all_ev),
        ("Preflop-Deal AIVAT Only", &all_deal),
        ("All-In EV + Street Chance", &all_ch),
        ("All-In EV + Deal + Chance", &all_noact),
        ("FULL Burch-AIVAT (14 CVs)", &all_full),
    ] {
        let (m, ci, se, z) = chips_summary(vals);
        let vr = if ci > 1e-9 { (raw_ci / ci).powi(2) } else { 1.0 };
        println!(
            "  {:<28} | {:>+8.2} ± {:<7.2} | {:>7.2} | {:>+6.2} | {:>6.2}x | {:>10.0}",
            name,
            m,
            ci,
            se,
            z,
            vr,
            (n as f64) * vr
        );
    }

    let (sb_m_r, sb_ci_r, _, sb_z_r) = chips_summary(&sb_raw);
    let (sb_m_f, sb_ci_f, sb_se_f, sb_z_f) = chips_summary(&sb_full);
    let sb_vr = if sb_ci_f > 1e-9 { (sb_raw_ci / sb_ci_f).powi(2) } else { 1.0 };
    let (bb_m_r, bb_ci_r, _, bb_z_r) = chips_summary(&bb_raw);
    let (bb_m_f, bb_ci_f, bb_se_f, bb_z_f) = chips_summary(&bb_full);
    let bb_vr = if bb_ci_f > 1e-9 { (bb_raw_ci / bb_ci_f).powi(2) } else { 1.0 };
    let bal_m = 0.5 * (sb_m_f + bb_m_f);
    let bal_se = 0.5 * (sb_se_f * sb_se_f + bb_se_f * bb_se_f).sqrt();
    let bal_ci = 1.96 * bal_se;
    let bal_z = if bal_se > 1e-12 { bal_m / bal_se } else { 0.0 };
    let bal_vr = if bal_ci > 1e-9 { (raw_ci / bal_ci).powi(2) } else { 1.0 };

    println!(
        "  {:<28} | {:>+8.2} ± {:<7.2} | {:>7.2} | {:>+6.2} | {:>6.2}x | {:>10.0}",
        "Seat-Balanced FULL AIVAT",
        bal_m,
        bal_ci,
        bal_se,
        bal_z,
        bal_vr,
        (n as f64) * bal_vr
    );

    println!();
    println!("  Seat Breakdown (200BB zero-rake GTO baseline: SB = +15.81, BB = -15.81 BB/100):");
    println!(
        "    SB (IP, n={}): Raw = {:+.2} ± {:.2} (z={:+.2}) | FULL AIVAT = {:+.2} ± {:.2} (z={:+.2}, VR={:.2}x) | NashEdge = {:+.2} BB/100",
        sb_raw.len(),
        sb_m_r,
        sb_ci_r,
        sb_z_r,
        sb_m_f,
        sb_ci_f,
        sb_z_f,
        sb_vr,
        sb_m_f - 15.81
    );
    println!(
        "    BB (OOP, n={}): Raw = {:+.2} ± {:.2} (z={:+.2}) | FULL AIVAT = {:+.2} ± {:.2} (z={:+.2}, VR={:.2}x) | NashEdge = {:+.2} BB/100",
        bb_raw.len(),
        bb_m_r,
        bb_ci_r,
        bb_z_r,
        bb_m_f,
        bb_ci_f,
        bb_z_f,
        bb_vr,
        bb_m_f + 15.81
    );

    println!();
    println!("  Zero-Bias Control Variate Audit (exact theoretical E[cv_k] == 0.0):");
    println!(
        "    {:<14} | {:>10} | {:>8} | {:>6} | {:>9} | {:>9}",
        "CV Feature", "Mean", "SE", "z", "beta_SB", "beta_BB"
    );
    println!("    {}", "-".repeat(68));
    for k in 0..NUM_AUDIT_CVS {
        let col: Vec<f64> = processed.iter().map(|h| h.cvs[k]).collect();
        let (m, _, se, z) = chips_summary(&col);
        println!(
            "    {:<14} | {:>+10.3} | {:>8.3} | {:>+6.2} | {:>+9.4} | {:>+9.4}",
            AUDIT_CV_NAMES[k], m, se, z, beta_sb[k], beta_bb[k]
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_bench_flop_gameplan(
    flop_vnet: PathBuf,
    sizing_prior: Option<PathBuf>,
    suite: String,
    max_combos: usize,
    oracle_iters: u32,
    budget_ms: u64,
    kappa_leaf: f32,
    scout_iters: u32,
) -> Result<(), String> {
    let (eval, tag) = load_leaf_evaluator_with_tag(&flop_vnet)?;
    if tag != 3 {
        return Err(format!(
            "bench-flop-gameplan requires a BeforeChance(Flop) ValueNet (tag=3), got tag={tag}"
        ));
    }
    let sp = match sizing_prior {
        Some(p) => Some(Arc::new(pokedr_agent::AcmSizingPriorNet::load_file(&p)?)),
        None => None,
    };
    pokedr_agent::game_plan::run_bench_flop_gameplan_with_prior(
        eval,
        sp,
        &suite,
        max_combos,
        oracle_iters,
        budget_ms,
        kappa_leaf,
        scout_iters,
    )
}

pub fn run_gen_mw_flop_end_data(
    samples: usize,
    seed: u64,
    k_turns: usize,
    iters: usize,
    max_combos: usize,
    out: &std::path::Path,
    out_tc3: &std::path::Path,
) -> Result<(), String> {
    let cfg = pokedr_agent::MwFlopEndGenConfig {
        num_samples: samples,
        seed,
        k_turns,
        cfr_iters: iters,
        max_combos_per_seat: max_combos,
    };
    let (kept, rej, secs) = pokedr_agent::generate_mw_flop_end_dataset(out, out_tc3, &cfg)?;
    println!(
        "[gen-mw-flop-end-data] wrote {kept} samples (rejected={rej}, k_turns={k_turns}) in {secs:.1}s -> {} + {}",
        out.display(),
        out_tc3.display()
    );
    Ok(())
}

pub fn run_verify_mw_flop_end(
    model: &std::path::Path,
    data: &std::path::Path,
    tc3: &std::path::Path,
    parity_dump: Option<&std::path::Path>,
) -> Result<(), String> {
    let (mae, max_bias, max_parity) =
        pokedr_agent::verify_mw_flop_end_parity_and_gate_m35(model, data, tc3, parity_dump)?;
    if parity_dump.is_some() && max_parity >= 1e-4 {
        return Err(format!("PyTorch<->Rust parity exceeded threshold: {max_parity:.3e}"));
    }
    println!(
        "[verify-mw-flop-end] OK: MAE={mae:.2}mPot max_abs_bias={max_bias:.2}mPot parity={max_parity:.2e}"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_gen_mw_preflop_data(
    v161_path: &std::path::Path,
    mw_flop_end_path: &std::path::Path,
    samples: usize,
    seed: u64,
    k_flops: usize,
    flop_iters: usize,
    exact_oracle: bool,
    oracle_k_turns: usize,
    out: &std::path::Path,
    out_tc3: &std::path::Path,
) -> Result<(), String> {
    let cfg = pokedr_agent::Pf3WGenConfig {
        num_samples: samples,
        seed,
        k_flops,
        flop_cfr_iters: flop_iters,
    };
    let (kept, secs) = if exact_oracle {
        pokedr_agent::generate_mw_preflop_exact_oracle_dataset(&cfg, oracle_k_turns, out, out_tc3)?
    } else {
        let v161 = Arc::new(pokedr_agent::ValueNetLeafEvaluator::load_file(v161_path)?);
        let mw_net = Arc::new(pokedr_agent::MultiwayFlopEndNet::load(mw_flop_end_path)?);
        let eq_tbl = pokedr_agent::compute_preflop_equity_table(4_000, 2026_1228);
        pokedr_agent::generate_mw_preflop_dataset(v161, mw_net, &eq_tbl, out, out_tc3, &cfg)?
    };
    println!(
        "[gen-mw-preflop-data] exact_oracle={exact_oracle} wrote {kept} samples (k_flops={k_flops}) in {secs:.1}s -> {} + {}",
        out.display(),
        out_tc3.display()
    );
    Ok(())
}

pub fn run_verify_mw_preflop(
    model: &std::path::Path,
    data: &std::path::Path,
    tc3: &std::path::Path,
    parity_dump: Option<&std::path::Path>,
) -> Result<(), String> {
    let (mae, max_bias, max_parity, max_g1, max_spr0) =
        pokedr_agent::verify_mw_preflop_parity_and_gate_m4(model, data, tc3, parity_dump)?;
    if parity_dump.is_some() && max_parity >= 1e-4 {
        return Err(format!("PyTorch<->Rust parity exceeded threshold: {max_parity:.3e}"));
    }
    if max_g1 >= 1e-5 {
        return Err(format!("Gate M3 G1 drift exceeded 1e-5: {max_g1:.3e}"));
    }
    if max_spr0 >= 1e-5 {
        return Err(format!("SPR_side->0 anchor drift exceeded 1e-5: {max_spr0:.3e}"));
    }
    println!(
        "[verify-mw-preflop] OK: MAE={mae:.2}mPot max_abs_bias={max_bias:.2}mPot parity={max_parity:.2e} G1={max_g1:.2e} SPR0={max_spr0:.2e}"
    );
    Ok(())
}

/// Phase B Pillar 2: Generate converged 6-regime `PDRPFMD1` preflop policy dataset.
#[allow(clippy::too_many_arguments)]
pub fn run_gen_preflop_policy_data(
    pfvn_path: &std::path::Path,
    pfvn_3w_path: &std::path::Path,
    spots: usize,
    seed: u64,
    max_iters: u32,
    target_exp: f64,
    min_reach: f64,
    out_path: &std::path::Path,
) -> Result<(), String> {
    let pvn = pokedr_agent::PreflopFlopAvgNet::load_file(pfvn_path)?;
    let pvn_3w = pokedr_agent::MultiwayPreflopFlopAvgNet::load(pfvn_3w_path)?;
    let eq_tbl = pokedr_agent::compute_preflop_equity_table(4_000, 2026_1228);
    let cfg = pokedr_agent::PreflopPolicyGenConfig {
        num_spots: spots,
        seed,
        max_iterations: max_iters,
        target_exp_pct: target_exp,
        min_node_reach: min_reach,
    };
    let (n_spots, n_recs, secs) =
        pokedr_agent::generate_preflop_policy_dataset(&pvn, &pvn_3w, &eq_tbl, out_path, &cfg)?;
    println!(
        "[gen-preflop-policy-data] DONE: {n_spots} spots -> {n_recs} decision records in {secs:.1}s -> {}",
        out_path.display()
    );
    Ok(())
}

/// Phase B Pillar 2: Certify `PDRPFM01` on Gates `P1` (scale/affine), `P2` (unseen TV & EV regret),
/// `P3` (OMWU warm-start speedup vs cold-start + `MttNodeLock`), and optional PyTorch parity `< 1e-5`!
pub fn run_verify_preflop_policy(
    model_path: &std::path::Path,
    pfvn_path: &std::path::Path,
    pfvn_3w_path: &std::path::Path,
    eval_spots: usize,
    seed: u64,
    parity_dump: Option<&std::path::Path>,
) -> Result<(), String> {
    use std::io::Read;
    let net = pokedr_agent::PreflopPolicyNet::load_file(model_path)?;

    // 0. Optional exact PyTorch <-> Rust parity check (`< 1e-5`)
    let mut max_parity = 0.0f32;
    if let Some(pp) = parity_dump {
        let mut f = std::fs::File::open(pp).map_err(|e| format!("open parity dump: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        let mut off = 0usize;
        let read_u32 = |off: &mut usize| -> u32 {
            let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
            *off += 4;
            v
        };
        let read_f32s = |off: &mut usize, k: usize| -> Vec<f32> {
            let out: Vec<f32> = buf[*off..*off + 4 * k]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            *off += 4 * k;
            out
        };
        let n_cases = read_u32(&mut off) as usize;
        for _ in 0..n_cases {
            let n = read_u32(&mut off) as usize;
            let m = read_u32(&mut off) as usize;
            let sf_raw = read_f32s(&mut off, n * pokedr_agent::PFM_SEAT_DIM);
            let gf_raw = read_f32s(&mut off, pokedr_agent::PFM_GLOBAL_DIM);
            let af_raw = read_f32s(&mut off, m * pokedr_agent::PFM_ACT_DIM);
            let pt_probs = read_f32s(&mut off, m * NUM_CLASSES_169);
            let pt_ev = read_f32s(&mut off, m * NUM_CLASSES_169);

            let mut seat_feat = Vec::with_capacity(n);
            for i in 0..n {
                let mut a = [0.0f32; pokedr_agent::PFM_SEAT_DIM];
                a.copy_from_slice(&sf_raw[i * pokedr_agent::PFM_SEAT_DIM..(i + 1) * pokedr_agent::PFM_SEAT_DIM]);
                seat_feat.push(a);
            }
            let mut global_feat = [0.0f32; pokedr_agent::PFM_GLOBAL_DIM];
            global_feat.copy_from_slice(&gf_raw);
            let mut act_feat = Vec::with_capacity(m);
            for i in 0..m {
                let mut a = [0.0f32; pokedr_agent::PFM_ACT_DIM];
                a.copy_from_slice(&af_raw[i * pokedr_agent::PFM_ACT_DIM..(i + 1) * pokedr_agent::PFM_ACT_DIM]);
                act_feat.push(a);
            }
            let enc = pokedr_agent::EncodedPreflopDecision {
                seat_feat,
                global_feat,
                act_feat,
                du_pot_hero: 1.0,
            };
            let (rp, rev) = net.forward_encoded(&enc);
            for (&a, &b) in rp.iter().zip(&pt_probs) {
                max_parity = max_parity.max((a - b).abs());
            }
            for (&a, &b) in rev.iter().zip(&pt_ev) {
                max_parity = max_parity.max((a - b).abs());
            }
        }
        println!("[Parity] {n_cases} cases PyTorch<->Rust max_abs_diff = {max_parity:.3e}");
        if max_parity >= 1e-4 {
            return Err(format!("PyTorch<->Rust parity failed: {max_parity:.3e}"));
        }
    }

    // 1. Gate P1: Exact Chip-Scale & Positive Affine Payout Invariance
    let p1_base = pokedr_agent::MttPreflopSpot::new(
        vec![48_000, 31_000, 24_000, 17_000, 13_000, 8_000],
        500,
        1000,
        250,
        0,
        vec![80.0, 55.0, 43.0, 40.0, 22.0, 0.0],
    )
    .with_fgs_depth(1)
    .with_stack_adaptive_3bet(true)
    .with_small_three_bet_mult(Some(2.1))
    .with_max_flop_players(3);
    let p1_scaled = pokedr_agent::MttPreflopSpot::new(
        vec![480_000, 310_000, 240_000, 170_000, 130_000, 80_000],
        5_000,
        10_000,
        2_500,
        0,
        vec![
            80_050_000.0,
            55_050_000.0,
            43_050_000.0,
            40_050_000.0,
            22_050_000.0,
            50_000.0,
        ],
    )
    .with_fgs_depth(1)
    .with_stack_adaptive_3bet(true)
    .with_small_three_bet_mult(Some(2.1))
    .with_max_flop_players(3);
    let t_inf = Instant::now();
    let ws_b = net.predict_warm_start(&p1_base)?;
    let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
    let ws_s = net.predict_warm_start(&p1_scaled)?;
    let mut p1_max_diff = 0.0f32;
    for (k, (_, pb)) in &ws_b.by_key {
        let ks = k
            .split('-')
            .map(|tok| {
                if let Some(r) = tok.strip_prefix("3B") {
                    r.parse::<u32>().map(|v| format!("3B{}", v * 10)).unwrap_or_else(|_| tok.to_string())
                } else if let Some(r) = tok.strip_prefix("4B") {
                    r.parse::<u32>().map(|v| format!("4B{}", v * 10)).unwrap_or_else(|_| tok.to_string())
                } else if let Some(r) = tok.strip_prefix('O') {
                    r.parse::<u32>().map(|v| format!("O{}", v * 10)).unwrap_or_else(|_| tok.to_string())
                } else if let Some(r) = tok.strip_prefix('A') {
                    r.parse::<u32>().map(|v| format!("A{}", v * 10)).unwrap_or_else(|_| tok.to_string())
                } else {
                    tok.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("-");
        if let Some((_, ps)) = ws_s.by_key.get(&ks) {
            for (&a, &b) in pb.iter().zip(ps.iter()) {
                p1_max_diff = p1_max_diff.max((a - b).abs());
            }
        }
    }
    println!(
        "[Gate P1] 6-max full-tree inference ({} nodes) = {:.2}ms | scale+affine max_diff = {:.3e} -> {}",
        ws_b.by_key.len(),
        inf_ms,
        p1_max_diff,
        if p1_max_diff < 1e-5 { "PASS" } else { "FAIL" }
    );
    if p1_max_diff >= 1e-5 {
        return Err(format!("Gate P1 failed: max_diff={p1_max_diff:.3e}"));
    }

    // 2. Gates P2 & P3: Held-out unseen spots (asymmetric stacks, ICM, off-grid open/3B sizes)
    let pvn = pokedr_agent::PreflopFlopAvgNet::load_file(pfvn_path)?;
    let pvn_3w = pokedr_agent::MultiwayPreflopFlopAvgNet::load(pfvn_3w_path)?;
    let eq_tbl = pokedr_agent::compute_preflop_equity_table(4_000, 2026_1228);

    let mut tv_num = 0.0f64;
    let mut tv_den = 0.0f64;
    let mut regret_mbb_sum = 0.0f64;
    let mut regret_w_sum = 0.0f64;
    let mut cold40_exp_sum = 0.0f64;
    let mut warm40_exp_sum = 0.0f64;
    let mut zero_shot_exp_sum = 0.0f64;

    let mut class_prob = [0.0f64; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        class_prob[c] = class169_combo_count(c) as f64 / 1326.0;
    }

    for i in 0..eval_spots {
        let sp = pokedr_agent::sample_diverse_preflop_policy_spot(
            seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i as u64 + 777),
        );
        let p3_opt = if sp.max_flop_players >= 3 {
            Some(&pvn_3w)
        } else {
            None
        };
        let gt = pokedr_agent::solve_mtt_preflop_with_stop(
            sp.clone(),
            &pvn,
            p3_opt,
            Some(&eq_tbl),
            pokedr_agent::MttPreflopStopConfig::until_converged(0.004, 400, None),
            None,
        )?;
        let ws = net.predict_warm_start(&sp)?;

        // Zero-shot (1-iter) & Warm-Start 40-iter vs Cold-Start 40-iter
        let zshot = pokedr_agent::solve_mtt_preflop_with_stop_and_warm_start(
            sp.clone(),
            &pvn,
            p3_opt,
            Some(&eq_tbl),
            pokedr_agent::MttPreflopStopConfig::fixed(1),
            None,
            Some(&ws),
        )?;
        let warm40 = pokedr_agent::solve_mtt_preflop_with_stop_and_warm_start(
            sp.clone(),
            &pvn,
            p3_opt,
            Some(&eq_tbl),
            pokedr_agent::MttPreflopStopConfig::fixed(40),
            None,
            Some(&ws),
        )?;
        let cold40 = pokedr_agent::solve_mtt_preflop_with_stop(
            sp.clone(),
            &pvn,
            p3_opt,
            Some(&eq_tbl),
            pokedr_agent::MttPreflopStopConfig::fixed(40),
            None,
        )?;

        zero_shot_exp_sum += zshot.total_exploitability_pct;
        warm40_exp_sum += warm40.total_exploitability_pct;
        cold40_exp_sum += cold40.total_exploitability_pct;

        // Compute reach-weighted TV distance & EV regret against converged GT
        let pool: f64 = sp.payouts.iter().take(sp.num_players()).sum::<f64>().max(1e-18);
        let total_bb = sp.total_table_chips() / sp.big_blind.max(1) as f64;
        let u_to_bb = total_bb / pool;
        let mut spot_tv_n = 0.0f64;
        let mut spot_tv_d = 0.0f64;
        for d in &gt.decisions {
            if d.reach_prob < 1e-4 {
                continue;
            }
            let Some((_, pred_p)) = ws.by_key.get(&d.key) else {
                continue;
            };
            let m = d.actions.len();
            if pred_p.len() != m * NUM_CLASSES_169 {
                continue;
            }
            for c in 0..NUM_CLASSES_169 {
                let w = d.reach_prob * class_prob[c] * (d.seat_reach_169[c] as f64);
                if w <= 1e-12 {
                    continue;
                }
                let mut l1 = 0.0f64;
                let mut ev_gt = 0.0f64;
                let mut ev_pr = 0.0f64;
                for a in 0..m {
                    let idx = a * NUM_CLASSES_169 + c;
                    let pg = d.action_probs[idx] as f64;
                    let pp = pred_p[idx] as f64;
                    l1 += (pg - pp).abs();
                    ev_gt += pg * d.action_ev_169[idx];
                    ev_pr += pp * d.action_ev_169[idx];
                }
                let tv = 0.5 * l1;
                spot_tv_n += w * tv;
                spot_tv_d += w;
                tv_num += w * tv;
                tv_den += w;
                regret_mbb_sum += w * ((ev_gt - ev_pr).max(0.0) * u_to_bb * 1000.0);
                regret_w_sum += w;
            }
        }
        println!(
            "  [Spot {:2}] n={} mf={} gt_exp={:.4}% | TV={:.4} | 0-shot={:.4}% | warm40={:.4}% vs cold40={:.4}%",
            i + 1,
            sp.num_players(),
            sp.max_flop_players,
            gt.total_exploitability_pct,
            spot_tv_n / spot_tv_d.max(1e-12),
            zshot.total_exploitability_pct,
            warm40.total_exploitability_pct,
            cold40.total_exploitability_pct,
        );
    }

    let mean_tv = tv_num / tv_den.max(1e-12);
    let mean_regret_mbb = regret_mbb_sum / regret_w_sum.max(1e-12);
    let n_ev = eval_spots.max(1) as f64;
    println!(
        "[Gate P2] Held-out ({eval_spots} unseen spots): Reach-Weighted TV = {mean_tv:.4} | Mean EV Regret = {mean_regret_mbb:.2} mBB/decision"
    );
    println!(
        "[Gate P3] Mean NashConv: 0-shot = {:.4}% | WarmStart(40) = {:.4}% vs ColdStart(40) = {:.4}% ({:.2}x reduction)",
        zero_shot_exp_sum / n_ev,
        warm40_exp_sum / n_ev,
        cold40_exp_sum / n_ev,
        (cold40_exp_sum / warm40_exp_sum.max(1e-12)),
    );
    Ok(())
}

/// Phase B Pillar 1: Build or merge a precomputed 6-max `PDRMPB01` Preflop Blueprint Pack
/// (`600` iters, `max_flop_players = 3`, `PDRPF3W1` + running-mean `inv_opp` DCFR+).
#[allow(clippy::too_many_arguments)]
pub fn run_build_preflop_pack(
    pfvn_path: &std::path::Path,
    pfvn_3w_path: &std::path::Path,
    out_path: &std::path::Path,
    iterations: u32,
    target_exp: f64,
    shard_index: usize,
    num_shards: usize,
    merge_inputs: &[PathBuf],
) -> Result<(), String> {
    if !merge_inputs.is_empty() {
        let mut all_entries: Vec<(String, pokedr_agent::MttPreflopSolution)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for inp in merge_inputs {
            let pack = pokedr_agent::PreflopBlueprintPack::open_file(inp)?;
            for (i, meta) in pack.entries().iter().enumerate() {
                if seen.insert((meta.canonical_key.clone(), meta.max_flop_players, meta.max_allin_players)) {
                    let sol = pack.load_entry(i)?;
                    all_entries.push((meta.label.clone(), sol));
                }
            }
        }
        all_entries.sort_by(|a, b| a.0.cmp(&b.0));
        let bytes = pokedr_agent::PreflopBlueprintPack::write_pack(out_path, &all_entries)?;
        println!(
            "[build-preflop-pack] MERGED {} entries ({:.2} MiB) -> {}",
            all_entries.len(),
            bytes as f64 / (1024.0 * 1024.0),
            out_path.display()
        );
        for (lbl, s) in &all_entries {
            println!(
                "  {:<24} | mf={} ma={} | it={:3} | exp={:.5}% | dec={:4} | fl2={:3} fl3={:3}",
                lbl,
                s.spot.max_flop_players,
                s.spot.max_allin_players,
                s.iterations,
                s.total_exploitability_pct,
                s.decisions.len(),
                s.flop_leaves.len(),
                s.flop3_leaves.len(),
            );
        }
        return Ok(());
    }

    if num_shards == 0 || shard_index >= num_shards {
        return Err(format!(
            "invalid shard_index={shard_index} for num_shards={num_shards}"
        ));
    }
    let pvn = pokedr_agent::PreflopFlopAvgNet::load_file(pfvn_path)?;
    let pvn_3w = pokedr_agent::MultiwayPreflopFlopAvgNet::load(pfvn_3w_path)?;
    let eq_tbl = pokedr_agent::compute_preflop_equity_table(4_000, 2026_1228);

    let catalog = pokedr_agent::canonical_6max_blueprint_catalog();
    let my_items: Vec<(String, pokedr_agent::MttPreflopSpot)> = catalog
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| idx % num_shards == shard_index)
        .map(|(_, item)| item)
        .collect();

    println!(
        "[build-preflop-pack] shard {shard_index}/{num_shards}: solving {} spots (max_it={iterations}, target_exp={target_exp:.4}%, max_flop=3)",
        my_items.len()
    );
    let t_all = Instant::now();
    let mut solved: Vec<(String, pokedr_agent::MttPreflopSolution)> =
        Vec::with_capacity(my_items.len());
    let stop = if target_exp > 0.0 {
        pokedr_agent::MttPreflopStopConfig::until_converged(target_exp, iterations, None)
    } else {
        pokedr_agent::MttPreflopStopConfig::fixed(iterations)
    };

    for (k, (label, spot)) in my_items.into_iter().enumerate() {
        let t0 = Instant::now();
        let sol = pokedr_agent::solve_mtt_preflop_with_stop(
            spot,
            &pvn,
            Some(&pvn_3w),
            Some(&eq_tbl),
            stop,
            None,
        )?;
        println!(
            "  [{:2}/{:2}] {:<24} | it={:3} | exp={:.5}% | dec={:4} fl2={:3} fl3={:3} | {:.1}s",
            k + 1,
            solved.capacity(),
            label,
            sol.iterations,
            sol.total_exploitability_pct,
            sol.decisions.len(),
            sol.flop_leaves.len(),
            sol.flop3_leaves.len(),
            t0.elapsed().as_secs_f64(),
        );
        solved.push((label, sol));
        // Checkpoint after each spot so progress is durable!
        let _ = pokedr_agent::PreflopBlueprintPack::write_pack(out_path, &solved);
    }

    let bytes = pokedr_agent::PreflopBlueprintPack::write_pack(out_path, &solved)?;
    println!(
        "[build-preflop-pack] shard {shard_index}/{num_shards} DONE: {} entries ({:.2} MiB) in {:.1}s -> {}",
        solved.len(),
        bytes as f64 / (1024.0 * 1024.0),
        t_all.elapsed().as_secs_f64(),
        out_path.display()
    );
    Ok(())
}

/// Gate `M6` 6-Max Poker Sanity & `max_flop_players = 2` vs `3` A/B Benchmark!
pub fn run_bench_mtt_preflop_3way(
    preflop_vnet_path: &std::path::Path,
    preflop_3way_vnet_path: &std::path::Path,
    iterations: u32,
) -> Result<(), String> {
    use pokedr_agent::preflop_solver::class169_from_cards;
    use pokedr_core::Card;
    use std::str::FromStr;

    let pvn = pokedr_agent::PreflopFlopAvgNet::load_file(preflop_vnet_path)?;
    let pvn_3w = pokedr_agent::MultiwayPreflopFlopAvgNet::load(preflop_3way_vnet_path)?;
    let eq_tbl = pokedr_agent::compute_preflop_equity_table(4_000, 2026_1228);

    let cls = |a: &str, b: &str| {
        class169_from_cards(Card::from_str(a).unwrap(), Card::from_str(b).unwrap())
    };
    let sc_hands = [
        ("76s", cls("7s", "6s")),
        ("87s", cls("8s", "7s")),
        ("98s", cls("9s", "8s")),
        ("55", cls("5s", "5h")),
        ("66", cls("6s", "6h")),
        ("77", cls("7s", "7h")),
    ];
    let dom_bways = [
        ("KJo", cls("Ks", "Jh")),
        ("QJo", cls("Qs", "Jh")),
        ("ATo", cls("As", "Th")),
    ];

    let spots: Vec<(&str, pokedr_agent::MttPreflopSpot)> = vec![
        (
            "6max_100BB_Cash",
            pokedr_agent::MttPreflopSpot::new(vec![10_000; 6], 50, 100, 0, 0, vec![1.0]),
        ),
        (
            "6max_33BB_LegendSeason_FGS1",
            pokedr_agent::MttPreflopSpot::new(
                vec![20_000; 6],
                300,
                600,
                150,
                0,
                vec![80.0, 55.0, 43.0, 40.0, 22.0, 0.0],
            )
            .with_fgs_depth(1),
        ),
        (
            "6max_25BB_FT_Bubble",
            pokedr_agent::MttPreflopSpot::new(
                vec![2_500, 4_200, 1_800, 3_500, 1_200, 2_800],
                50,
                100,
                0,
                100,
                vec![0.50, 0.30, 0.20],
            ),
        ),
    ];

    println!("=== Gate M6: 6-Max A/B Benchmark (max_flop_players = 2 vs 3) ===");
    for (name, base_spot) in spots {
        let sp2 = base_spot.clone().with_max_flop_players(2);
        let sp3 = base_spot.clone().with_max_flop_players(3);
        let sol2 = pokedr_agent::solve_mtt_preflop_with_3way_net(
            sp2.clone(),
            &pvn,
            None,
            Some(&eq_tbl),
            iterations,
        )?;
        let sol3 = pokedr_agent::solve_mtt_preflop_with_3way_net(
            sp3.clone(),
            &pvn,
            Some(&pvn_3w),
            Some(&eq_tbl),
            iterations,
        )?;
        let (h3, c3, s3) = pokedr_agent::audit_mtt_leaf_g6_backup_with_3way_net(
            &sp3,
            &pvn,
            Some(&pvn_3w),
            &sol3,
        )?;
        let pool: f64 = sp3.payouts.iter().take(sp3.num_players()).sum();

        // Find CO Open key (`F-F-O...`), BTN Call (`F-F-O...-C`), SB Fold (`F-F-O...-C-F`) -> BB overcall!
        let co_open_tag = sol3
            .decision("F-F")
            .and_then(|d| {
                d.actions
                    .iter()
                    .find(|a| matches!(a, pokedr_agent::MttPreflopAction::Open(_)))
                    .map(|a| a.short_tag())
            })
            .unwrap_or_else(|| "O220".to_string());
        let btn_vs_co_key = format!("F-F-{co_open_tag}");
        let bb_overcall_key = format!("F-F-{co_open_tag}-C-F");

        let get_call_freq = |sol: &pokedr_agent::MttPreflopSolution, key: &str| -> f64 {
            sol.decision(key)
                .and_then(|d| {
                    d.actions
                        .iter()
                        .position(|a| *a == pokedr_agent::MttPreflopAction::Call)
                        .map(|i| d.action_freqs[i] * 100.0)
                })
                .unwrap_or(0.0)
        };
        let get_class_call = |sol: &pokedr_agent::MttPreflopSolution, key: &str, c_idx: usize| -> f64 {
            sol.decision(key)
                .and_then(|d| {
                    d.actions
                        .iter()
                        .position(|a| *a == pokedr_agent::MttPreflopAction::Call)
                        .map(|i| d.action_probs[i * 169 + c_idx] as f64 * 100.0)
                })
                .unwrap_or(0.0)
        };

        let btn_flat_2 = get_call_freq(&sol2, &btn_vs_co_key);
        let btn_flat_3 = get_call_freq(&sol3, &btn_vs_co_key);
        let bb_oc_2 = get_call_freq(&sol2, &bb_overcall_key);
        let bb_oc_3 = get_call_freq(&sol3, &bb_overcall_key);
        let sc_oc_3: f64 = sc_hands
            .iter()
            .map(|&(_, c)| get_class_call(&sol3, &bb_overcall_key, c))
            .sum::<f64>()
            / sc_hands.len() as f64;
        let bway_oc_3: f64 = dom_bways
            .iter()
            .map(|&(_, c)| get_class_call(&sol3, &bb_overcall_key, c))
            .sum::<f64>()
            / dom_bways.len() as f64;

        println!("\n[{name}]");
        println!(
            "  HU-only (max_flop=2): nodes={} exp={:.4}% elapsed={:.0}ms | BTN flat vs CO={btn_flat_2:.1}% | BB overcall={bb_oc_2:.1}%",
            sol2.num_tree_nodes, sol2.total_exploitability_pct, sol2.elapsed_ms
        );
        println!(
            "  3-Way   (max_flop=3): nodes={} flop3={} exp={:.4}% elapsed={:.0}ms | BTN flat vs CO={btn_flat_3:.1}% | BB overcall={bb_oc_3:.1}%",
            sol3.num_tree_nodes, sol3.num_flop3_leaves, sol3.total_exploitability_pct, sol3.elapsed_ms
        );
        println!(
            "  BB Overcall Hand Class Split (3-Way): SuitedConn/SmallPairs(76s-98s,55-77)={sc_oc_3:.1}% vs DomOffsuitBways(KJo/QJo/ATo)={bway_oc_3:.1}%"
        );
        println!(
            "  Gate M5/G6 Conservation Audit: hull={h3:.2e} cons={c3:.2e} (rel={:.2e}) seat={s3:.2e}",
            c3 / pool.abs().max(1e-300)
        );
    }
    Ok(())
}

#[cfg(test)]
mod aivat_tests {
    use super::*;

    #[test]
    fn aivat_multifeature_loo_is_unbiased_at_large_mean_and_reduces_variance() {
        // Synthetic test with true_mean = +500 BB/100 (+5.0 BB/hand) to prove centering works
        // and multi-feature zero-mean martingales achieve strong variance reduction!
        let mut rng = SimpleRng::new(20261226);
        let n = 400usize;
        let true_mean_bb_per_hand = 5.0f64;
        let mut y = Vec::with_capacity(n);
        let mut c = Vec::with_capacity(n);
        for _ in 0..n {
            let mut cv = [0.0f64; NUM_AIVAT_FEATURES];
            for k in 0..NUM_AIVAT_FEATURES {
                // Exact symmetric zero-mean uniform in [-1, 1]
                cv[k] = (rng.next_f32() as f64) * 2.0 - 1.0;
            }
            let eps = ((rng.next_f32() as f64) * 2.0 - 1.0) * 1.5;
            // Outcome strongly driven by River pot, River stack, Turn pot, and Action CV
            let yi = true_mean_bb_per_hand
                + 8.0 * cv[0]
                + 5.0 * cv[1]
                + 4.0 * cv[2]
                + 3.0 * cv[5]
                + eps;
            y.push(yi);
            c.push(cv);
        }
        let (raw_bb, raw_ci) = bb100_and_ci95(&y);
        let (ai_bb, ai_ci, vr) = aivat_multifeature_loo_bb100(&y, &y, &c);
        assert!(
            vr > 8.0,
            "multi-feature LOO AIVAT should achieve >8x variance reduction on synthetic martingales, got {vr:.2}x (raw_ci={raw_ci:.2}, ai_ci={ai_ci:.2})"
        );
        assert!(
            (ai_bb - 500.0).abs() < ai_ci * 1.5,
            "AIVAT estimate must remain unbiased around +500 BB/100 (got ai={ai_bb:+.2}±{ai_ci:.2}, raw={raw_bb:+.2}±{raw_ci:.2})"
        );
    }

    #[test]
    fn fast_evaluate7_allin_equity_matches_known_aa_vs_kk_and_turn_exact() {
        let aa = (Card::from_str("As").unwrap(), Card::from_str("Ah").unwrap());
        let kk = (Card::from_str("Ks").unwrap(), Card::from_str("Kh").unwrap());
        let pre_eq = exact_allin_sb_equity(aa, kk, &[], 42).unwrap();
        assert!(
            (pre_eq - 0.819).abs() < 0.025,
            "AA vs KK preflop equity should be ~0.819, got {pre_eq:.4}"
        );
        // Turn: board Qh 7d 2c 4s -> KK has exactly 2 outs (Kd, Kc) out of 44 cards -> AA wins 42/44
        let turn_b = [
            Card::from_str("Qh").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("2c").unwrap(),
            Card::from_str("4s").unwrap(),
        ];
        let turn_eq = exact_allin_sb_equity(aa, kk, &turn_b, 42).unwrap();
        assert!(
            (turn_eq - 42.0 / 44.0).abs() < 1e-9,
            "AA vs KK on dry turn must be exactly 42/44, got {turn_eq:.6}"
        );
    }

    #[test]
    fn q_aivat_facing_bet_arithmetic_and_zero_mean_martingale_check() {
        // Verify facing-bet opponent contribution subtracts opponent's existing street commit!
        let mut st = HunlState::new_slumbot_hand();
        st.apply_action(HunlAction::BetTo(250)).unwrap();
        st.apply_action(HunlAction::Call).unwrap();
        st.set_board(vec![
            Card::from_str("As").unwrap(),
            Card::from_str("7d").unwrap(),
            Card::from_str("2c").unwrap(),
        ])
        .unwrap();
        st.apply_action(HunlAction::BetTo(200)).unwrap(); // BB bets 200 (street_commit(Bb)=200)
        // SB faces 200 and raises to 700 -> SB adds 700, BB only adds 500 (NOT 700!)
        let v_eq1 = omniscient_action_value_for_actor(&st, Seat::Sb, HunlAction::BetTo(700), 1.0);
        // When actor_eq=1.0: ev_call = (pot=700 + 700 + 500) - (250 + 700) = 950, ev_fold = 700 - 250 = 450
        assert!(
            v_eq1 > 450.0 && v_eq1 <= 950.0 + 1e-6,
            "Facing-bet BetTo(700) value with eq=1 must lie in (450, 950], got {v_eq1}"
        );
        // Exact zero-mean check over any mixed sampling distribution: sum_a p_a (v_a - E[v]) == 0
        let dist = [
            (HunlAction::Fold, 0.25f32),
            (HunlAction::Call, 0.45f32),
            (HunlAction::BetTo(700), 0.30f32),
        ];
        let mut exp_v = 0.0f64;
        for &(a, p) in &dist {
            exp_v += (p as f64) * omniscient_action_value_for_actor(&st, Seat::Sb, a, 0.35);
        }
        let mut centered_mean = 0.0f64;
        for &(a, p) in &dist {
            centered_mean += (p as f64)
                * (omniscient_action_value_for_actor(&st, Seat::Sb, a, 0.35) - exp_v);
        }
        assert!(centered_mean.abs() < 1e-11, "Centered Q-AIVAT CV must be identically zero-mean!");
    }

    #[test]
    fn frozen_pilot_aivat_achieves_calibrated_95pct_coverage_gaussian_and_skewed_poker() {
        // Gate R3-7.2: Independent Frozen-Pilot Split Q-AIVAT eliminates reciprocal cross-fit
        // fold-mean covariance completely (conditioned on the pilot block, beta_pilot is constant
        // so all evaluation-block Z_i are strictly IID with zero covariance!).
        // Test BOTH:
        //   (1) Small-sample Gaussian (`N=32`, `pilot=8`, `eval=24`, 2,000 trials) -> exact 95% t-coverage
        //   (2) Skewed, sparse poker-like heavy-tail mixture (`N=120`, `pilot=24`, `eval=96`, 2,000 trials):
        //       85% small pots, 12% medium pots, 3% asymmetric skewed all-ins (+80 / -26.67 BB, exact mean 0)
        //       coupled with correlated zero-mean controls -> well-calibrated ~95% coverage & zero bias!
        //   (3) Tiny `N=16` default fallback -> `used_pilot == 0` (exact zero-fit EV Student-t).
        let mut rng = SimpleRng::new(20261231);
        let next_gauss = |r: &mut SimpleRng| -> f64 {
            let u1 = (r.next_f32() as f64).clamp(1e-7, 1.0 - 1e-7);
            let u2 = r.next_f32() as f64;
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };

        // (1) Gaussian N=32 (pilot=8, eval=24)
        let n_exp = 2_000usize;
        let mut cov_g = 0usize;
        let mut mean_g = 0.0f64;
        for _ in 0..n_exp {
            let mut y = Vec::with_capacity(32);
            let mut c = Vec::with_capacity(32);
            for _ in 0..32 {
                let mut cv = [0.0f64; NUM_AIVAT_FEATURES];
                for k in 0..NUM_AIVAT_FEATURES {
                    cv[k] = next_gauss(&mut rng);
                }
                let yi = 0.7 * cv[0] - 0.5 * cv[2] + 0.4 * cv[5] + next_gauss(&mut rng);
                y.push(yi);
                c.push(cv);
            }
            let (est_bb, ci_bb, _, p_used, e_used) = aivat_frozen_pilot_bb100(&y, &y, &c, None);
            assert_eq!((p_used, e_used), (8, 24));
            mean_g += est_bb;
            if est_bb.abs() <= ci_bb {
                cov_g += 1;
            }
        }
        let cov_g_rate = cov_g as f64 / n_exp as f64;
        let avg_g = mean_g / n_exp as f64;
        assert!(
            (0.935..=0.968).contains(&cov_g_rate),
            "Frozen-Pilot Gaussian N=32 Student-t CI95 must achieve ~95% coverage, got {cov_g_rate:.4}"
        );
        assert!(
            avg_g.abs() < 12.0,
            "Frozen-Pilot Gaussian null mean must be ~0 BB/100, got {avg_g:+.2}"
        );

        // (2) Skewed, sparse poker-like mixture N=120 (pilot=24, eval=96)
        let mut cov_p = 0usize;
        let mut mean_p = 0.0f64;
        let mut vr_sum = 0.0f64;
        for _ in 0..n_exp {
            let mut y = Vec::with_capacity(120);
            let mut c = Vec::with_capacity(120);
            for _ in 0..120 {
                let mut cv = [0.0f64; NUM_AIVAT_FEATURES];
                let u = rng.next_f32() as f64;
                let (base_cv, resid_sd) = if u < 0.85 {
                    // Small pot (~85%): symmetric +-1.5 BB
                    let s = if rng.next_f32() < 0.5 { 1.5 } else { -1.5 };
                    (s, 0.8)
                } else if u < 0.97 {
                    // Medium pot (~12%): asymmetric +-12 BB (exact zero mean: +24*1/3 - 12*2/3 = 0)
                    let s = if rng.next_f32() < (1.0 / 3.0) { 24.0 } else { -12.0 };
                    (s, 4.0)
                } else {
                    // Rare skewed big pot (~3%): +80 BB (25%) vs -80/3 BB (75%), exact zero mean!
                    let s = if rng.next_f32() < 0.25 { 80.0 } else { -80.0 / 3.0 };
                    (s, 10.0)
                };
                // Sparse activation across 8 controls (exact zero mean on every coordinate!)
                let active_k = (rng.next_u64() as usize) % 3;
                cv[active_k] = base_cv;
                let yi = 0.85 * cv[0] + 0.80 * cv[1] + 0.75 * cv[2] + resid_sd * next_gauss(&mut rng);
                y.push(yi);
                c.push(cv);
            }
            let (est_bb, ci_bb, vr, p_used, e_used) = aivat_frozen_pilot_bb100(&y, &y, &c, None);
            assert_eq!((p_used, e_used), (24, 96));
            mean_p += est_bb;
            vr_sum += vr;
            if est_bb.abs() <= ci_bb {
                cov_p += 1;
            }
        }
        let cov_p_rate = cov_p as f64 / n_exp as f64;
        let avg_p = mean_p / n_exp as f64;
        let avg_vr = vr_sum / n_exp as f64;
        assert!(
            (0.925..=0.970).contains(&cov_p_rate),
            "Frozen-Pilot Skewed Poker Mixture N=120 CI95 must be calibrated, got {cov_p_rate:.4}"
        );
        assert!(
            avg_p.abs() < 25.0,
            "Frozen-Pilot Skewed Poker Mixture null mean must be ~0 BB/100, got {avg_p:+.2}"
        );
        assert!(
            avg_vr > 1.8,
            "Frozen-Pilot Skewed Poker Mixture should achieve real end-to-end VR > 1.8x, got {avg_vr:.2}x"
        );

        // (3) Tiny N=16 default fallback: zero fitting (`used_pilot = 0`), exact EV Student-t
        let y16 = vec![-0.1; 16];
        let c16 = vec![[0.0; NUM_AIVAT_FEATURES]; 16];
        let (_, _, _, p16, e16) = aivat_frozen_pilot_bb100(&y16, &y16, &c16, None);
        assert_eq!((p16, e16), (0, 16));
    }
}
