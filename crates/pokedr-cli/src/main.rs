mod agent_cli;
mod aivat_audit;
mod gbdt_aivat;
mod policy_tree_aivat;
mod range_aivat;

use axum::{
    Json, Router,
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
    routing::get,
};
use clap::{Parser, Subcommand};
use pokedr_agent::{FlopTreeRequest, build_flop_tree};
use pokedr_core::node_cfr::NodeLocalActionEv;
use pokedr_core::terminal_cfv::PreparedTerminalBoard;
use pokedr_core::{
    ActionAbstraction, ActionKind, Board, Card, CfrStorageConfig, ChanceExpansion, ComboWeight,
    HuFullGameConfig, HuFullGamePlan, NodeLocalCfrSolver, NodeLocalSolutionNodeKind,
    NodeLocalSolutionSnapshot, NodeLocalStrategyEv, Player, PublicNodeKind, PublicTree,
    RaisePolicy, RangeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, Spot, Street,
    StreetTemplate, TreeBuilder, TreeTemplate, fixed_flop_future_board_isomorphism,
    full_deck_future_board_isomorphism_survey, plan_cfr_work, plan_hu_full_game,
};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::collections::HashSet;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tower_http::services::{ServeDir, ServeFile};
use tracing::info;

use pokedr_core::tree::{BetSizeSpec, RaiseSizeSpec};

#[derive(Debug, Parser)]
#[command(name = "pokedr-cli", version)]
#[command(about = "Pokedr GTO solver, agent, and Poker Chase MCP CLI")]
struct Cli {
    #[arg(
        long,
        global = true,
        help = "Tracing level: error, warn, info, debug, trace"
    )]
    log_level: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    #[command(about = "Inspect a schematic flop public tree and its exact board-expanded size")]
    BuildTree {
        #[arg(required_unless_present = "config")]
        flop: Option<String>,
        #[arg(long)]
        config: Vec<PathBuf>,
        #[arg(long)]
        pot: Option<u32>,
        #[arg(long)]
        effective_stack: Option<u32>,
        #[arg(long)]
        oop_range: Option<String>,
        #[arg(long)]
        ip_range: Option<String>,
        #[arg(long)]
        first_player: Option<String>,
        #[arg(long)]
        tree_preset: Option<String>,
        #[arg(long)]
        print_nodes: Option<usize>,
        #[arg(long)]
        enumerate_chance: bool,
        #[arg(long)]
        chunk_mib: Option<u32>,
    },
    #[command(about = "Solve a fixed flop with the node-local full-range postflop CFR solver")]
    SolveFlop {
        #[arg(required_unless_present = "config")]
        flop: Option<String>,
        #[arg(long)]
        config: Vec<PathBuf>,
        #[arg(long)]
        pot: Option<u32>,
        #[arg(long)]
        effective_stack: Option<u32>,
        #[arg(long)]
        oop_range: Option<String>,
        #[arg(long)]
        ip_range: Option<String>,
        #[arg(long)]
        first_player: Option<String>,
        #[arg(long)]
        tree_preset: Option<String>,
        #[arg(long)]
        enumerate_chance: bool,
        #[arg(long)]
        iterations: Option<u32>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        log_interval: Option<u32>,
        #[arg(long)]
        exploitability_interval: Option<u32>,
        #[arg(long)]
        target_exploitability_bb100: Option<f32>,
        #[arg(long)]
        variant: Option<String>,
        #[arg(long)]
        average_strategy: Option<String>,
        #[arg(long)]
        dcfr_alpha: Option<f32>,
        #[arg(long)]
        dcfr_beta: Option<f32>,
        #[arg(long)]
        dcfr_gamma: Option<f32>,
        #[arg(
            long,
            help = "Write the solved public tree and strategies to a SQLite database"
        )]
        db: Option<PathBuf>,
        #[arg(
            long,
            default_value = "turn",
            help = "Maximum street whose strategy payload is written to --db: flop, turn, or river"
        )]
        db_max_street: String,
    },
    #[command(about = "Solve a fixed flop and serve an interactive solution viewer")]
    Viewer {
        #[arg(required_unless_present_any = ["config", "db"])]
        flop: Option<String>,
        #[arg(long)]
        config: Vec<PathBuf>,
        #[arg(
            long,
            help = "Serve an existing SQLite solution database instead of solving"
        )]
        db: Option<PathBuf>,
        #[arg(long)]
        pot: Option<u32>,
        #[arg(long)]
        effective_stack: Option<u32>,
        #[arg(long)]
        oop_range: Option<String>,
        #[arg(long)]
        ip_range: Option<String>,
        #[arg(long)]
        first_player: Option<String>,
        #[arg(long)]
        tree_preset: Option<String>,
        #[arg(long)]
        enumerate_chance: bool,
        #[arg(long)]
        iterations: Option<u32>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        log_interval: Option<u32>,
        #[arg(long)]
        exploitability_interval: Option<u32>,
        #[arg(long)]
        target_exploitability_bb100: Option<f32>,
        #[arg(long)]
        variant: Option<String>,
        #[arg(long)]
        average_strategy: Option<String>,
        #[arg(long)]
        dcfr_alpha: Option<f32>,
        #[arg(long)]
        dcfr_beta: Option<f32>,
        #[arg(long)]
        dcfr_gamma: Option<f32>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 5174)]
        port: u16,
        #[arg(long, default_value = "viewer/dist")]
        assets: PathBuf,
    },
    #[command(about = "Inspect exact future-board suit isomorphism for a fixed flop and ranges")]
    BoardIsomorphism {
        #[arg(required_unless_present = "config")]
        flop: Option<String>,
        #[arg(long)]
        config: Vec<PathBuf>,
        #[arg(long)]
        oop_range: Option<String>,
        #[arg(long)]
        ip_range: Option<String>,
        #[arg(long)]
        print_turns: Option<usize>,
        #[arg(
            long,
            help = "Survey every unordered flop instead of only the supplied flop"
        )]
        survey_all_flops: bool,
    },
    #[command(about = "Estimate the HU full-game preflop-to-river CFR tree and storage")]
    PlanFullGame {
        #[arg(long)]
        config: Vec<PathBuf>,
        #[arg(
            long,
            help = "SB/button preflop range; defaults to spot.ip_range or full"
        )]
        sb_range: Option<String>,
        #[arg(long, help = "BB preflop range; defaults to spot.oop_range or full")]
        bb_range: Option<String>,
        #[arg(long, default_value_t = 50)]
        small_blind: u32,
        #[arg(long, default_value_t = 100)]
        big_blind: u32,
        #[arg(long, default_value_t = 0)]
        ante: u32,
        #[arg(long, default_value_t = 1500)]
        sb_stack: u32,
        #[arg(long, default_value_t = 1500)]
        bb_stack: u32,
        #[arg(long)]
        tree_preset: Option<String>,
        #[arg(long)]
        chunk_mib: Option<u32>,
    },
    #[command(about = "Quantize a .pdrvn, .pdrpfvn, .pdrpf3w, or .pdrmwf ValueNet into compact BF16 or per-row INT8 format")]
    QuantizeModel {
        #[arg(long, help = "Input FP32/quantized .pdrvn, .pdrpfvn, .pdrpf3w, or .pdrmwf model path")]
        input: PathBuf,
        #[arg(long, help = "Output compact model path")]
        output: PathBuf,
        #[arg(long, default_value = "bf16", help = "Weight codec: bf16 (~2x smaller) or int8 (~3.4x smaller)")]
        codec: String,
    },
    #[command(about = "Run the coaching MCP server over stdio (uses embedded models when built with --features embed-models)")]
    Mcp {
        #[arg(long, help = "Optional TOML configuration file")]
        config: Option<PathBuf>,
        #[arg(long, help = "SQLite database path for attempt history and L2 solve cache")]
        db: Option<PathBuf>,
        #[arg(long, help = "PreflopFlopAvgNet (.pdrpfvn) model path (overrides embedded model)")]
        pfvn: Option<PathBuf>,
        #[arg(long, help = "Optional 3-way PreflopFlopAvgNet (.pdrpf3w) model path (overrides embedded model)")]
        pfvn_3w: Option<PathBuf>,
        #[arg(long, help = "Flop-End ValueNet (.pdrvn) model path (overrides embedded model)")]
        flop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional 3-way Multiway Flop-End ValueNet (.pdrmwf) model path (overrides embedded model)")]
        mw_flop_vnet: Option<PathBuf>,
        #[arg(long, help = "Flop Critic (.pdrcr2) model path (overrides embedded model)")]
        flop_critic: Option<PathBuf>,
        #[arg(long, help = "Turn Critic (.pdrcr2) model path (overrides embedded model)")]
        turn_critic: Option<PathBuf>,
        #[arg(long, help = "Optional Turn-Root Safe ValueNet (.pdrvn)")]
        safe_turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional River-Root Safe ValueNet (.pdrvn)")]
        safe_river_vnet: Option<PathBuf>,
        #[arg(long, help = "Rayon worker thread count")]
        threads: Option<usize>,
    },
    #[command(about = "Import and batch-review online poker hand histories (Ten-Four / PokerStars / GGPoker / KKPoker)")]
    ReviewHh {
        #[arg(help = "Path to hand history .txt/.hh file or directory (omit or pass '-' to read stdin)")]
        input: Option<String>,
        #[arg(long, default_value = "auto", help = "Preset: auto, t4_normal, t4_expert, cash_nl50, cash_nl500, gg_nl50, chipev, legend_base, legend_season")]
        preset: String,
        #[arg(long, default_value = "fast", help = "Solve precision: fast, standard, or deep")]
        precision: String,
        #[arg(long, default_value_t = 20, help = "Maximum number of Hero decisions to solve")]
        max_decisions: usize,
        #[arg(long, help = "Comma-separated street filter (e.g. preflop,flop)")]
        streets: Option<String>,
        #[arg(long, help = "Skip decisions with pot strictly below this BB threshold")]
        min_pot_bb: Option<f64>,
        #[arg(long, help = "Override cash rake rate (e.g. 0.05 for 5%)")]
        rake_rate: Option<f32>,
        #[arg(long, help = "Override cash rake cap in BB (e.g. 4.0 for T4 Normal, 0.6 for T4 Expert)")]
        rake_cap_bb: Option<f32>,
        #[arg(long, help = "Override No-Flop-No-Drop (true/false)")]
        no_flop_no_drop: Option<bool>,
        #[arg(long, help = "Hero player name override if not inferred from 'Dealt to'")]
        hero_name: Option<String>,
        #[arg(long, default_value_t = false, help = "Parse hands without running solver")]
        parse_only: bool,
        #[arg(long, default_value_t = false, help = "Record reviewed decisions into SQLite coach.db")]
        record: bool,
        #[arg(long, default_value_t = false, help = "Output full structured JSON")]
        json: bool,
        #[arg(long, help = "Optional TOML configuration file")]
        config: Option<PathBuf>,
        #[arg(long, help = "SQLite database path")]
        db: Option<PathBuf>,
        #[arg(long, help = "Optional 3-way PreflopFlopAvgNet (.pdrpf3w) model path")]
        pfvn_3w: Option<PathBuf>,
        #[arg(long, help = "Optional 3-way Multiway Flop-End ValueNet (.pdrmwf) model path")]
        mw_flop_vnet: Option<PathBuf>,
        #[arg(long, help = "Rayon worker thread count")]
        threads: Option<usize>,
    },
    #[command(about = "Run the HUNL 200BB agent over JSON Lines stdin/stdout (for Slumbot/external harnesses)")]
    AgentStdio {
        #[arg(long, default_value = "fast")]
        mode: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, help = "Optional 200BB equilibrium PreflopBlueprint (.pdrpf) path or 'auto'")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, help = "Optional 1,755-Flop-Integrated PreflopFlopAvgNet (.pdrpfvn) for Real-Time Safe Nested Preflop Solving")]
        preflop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn ValueNet (.pdrvn) path")]
        turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Flop ValueNet (.pdrvn) path")]
        flop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn-Root ValueNet (.pdrvn, tag=4) for Flop->Turn Safe Re-Solving")]
        safe_turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional River-Root ValueNet (.pdrvn, tag=5) for Turn->River Safe Re-Solving")]
        safe_river_vnet: Option<PathBuf>,
        #[arg(long, default_value_t = 20_000, help = "Starting SB (and default BB) stack in chips (20000 = 200 BB)")]
        stack: u32,
        #[arg(long, help = "Optional asymmetric BB starting stack in chips (defaults to --stack)")]
        bb_stack: Option<u32>,
        #[arg(long, default_value_t = 0, help = "Dead SB ante in chips (default 0)")]
        sb_ante: u32,
        #[arg(long, default_value_t = 0, help = "Dead BB ante in chips (e.g. 100 = 1 BB MTT BB-Ante)")]
        bb_ante: u32,
        #[arg(long, default_value_t = 0, help = "Additional dead chips in pot from folded players (default 0)")]
        dead_pot: u32,
        #[arg(long, default_value_t = 0.0, help = "Cash-game rake fraction in [0.0, 1.0) (e.g., 0.05 for 5%)")]
        rake_rate: f32,
        #[arg(long, default_value_t = 0.0, help = "Cash-game rake cap in chips (e.g., 300 = 3 BB; 0 disables rake)")]
        rake_cap: f32,
        #[arg(long, help = "Default ICM other live player stacks in chips, comma-separated (e.g., 2000,1500)")]
        icm_other_stacks: Option<String>,
        #[arg(long, help = "Default ICM descending prize payouts, comma-separated (e.g., 0.65,0.35)")]
        icm_payouts: Option<String>,
        #[arg(long, default_value_t = 0, help = "FGS blind-rotation lookahead depth (0=MH-ICM, 1=FGS-1, 2=FGS-2)")]
        fgs_depth: u8,
        #[arg(long, default_value_t = false, help = "Enable tournament stack/ICM-adaptive bet & raise sizing")]
        tourney_sizing: bool,
        #[arg(long, default_value_t = false, help = "Enable online compact-range bet-size screening & pruning")]
        online_size_pruning: bool,
        #[arg(long, default_value_t = false, help = "Enable strictly frequency-free Asymmetric Minimax Flop Game-Plan optimization")]
        flop_game_plan: bool,
        #[arg(long, default_value_t = false, help = "Enable Mode B Live Turn Continuous Sizing + Micro-Turn-Lead Game-Plan optimization")]
        turn_game_plan: bool,
        #[arg(long, default_value_t = false, help = "Export Hero's bit-exact executed public policy matrix (169 preflop / 1326 postflop) for Range-Marginal Burch-AIVAT")]
        export_range_policy: bool,
    },
    #[command(about = "Run a local duplicate HUNL 200BB match arena with BB/100, All-In EV, and 95% CI")]
    Arena {
        #[arg(long, default_value_t = 50)]
        pairs: usize,
        #[arg(long, default_value = "fast")]
        hero: String,
        #[arg(long, default_value = "tag")]
        villain: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 10)]
        log_interval: usize,
        #[arg(long, help = "Optional 200BB equilibrium PreflopBlueprint (.pdrpf) for hero (or 'auto')")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, help = "Optional PreflopFlopAvgNet (.pdrpfvn) for hero Real-Time Safe Nested Preflop Solving")]
        preflop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn ValueNet (.pdrvn) for hero")]
        turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Flop ValueNet (.pdrvn) for hero")]
        flop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn-Root Safe Re-Solving ValueNet (.pdrvn, tag=4) for hero")]
        safe_turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional River-Root Safe Re-Solving ValueNet (.pdrvn, tag=5) for hero")]
        safe_river_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) for villain (for agent vs agent)")]
        villain_preflop_bp: Option<PathBuf>,
        #[arg(long, help = "Optional PreflopFlopAvgNet (.pdrpfvn) for villain")]
        villain_preflop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn ValueNet (.pdrvn) for villain")]
        villain_turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Flop ValueNet (.pdrvn) for villain")]
        villain_flop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn-Root Safe Re-Solving ValueNet (.pdrvn, tag=4) for villain")]
        villain_safe_turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional River-Root Safe Re-Solving ValueNet (.pdrvn, tag=5) for villain")]
        villain_safe_river_vnet: Option<PathBuf>,
        #[arg(long, default_value_t = false, help = "Enable Asymmetric Minimax Flop Game-Plan optimization for hero")]
        flop_game_plan: bool,
        #[arg(long, default_value_t = false, help = "Enable Asymmetric Minimax Flop Game-Plan optimization for villain")]
        villain_flop_game_plan: bool,
        #[arg(long, default_value_t = false, help = "Enable Mode B Live Turn Continuous Sizing + Micro-Turn-Lead Game-Plan for hero")]
        turn_game_plan: bool,
        #[arg(long, default_value_t = false, help = "Enable Mode B Live Turn Continuous Sizing + Micro-Turn-Lead Game-Plan for villain")]
        villain_turn_game_plan: bool,
        #[arg(long, help = "Optional explicit frozen-pilot pair count for Independent Pilot-Split Student-t Q-AIVAT CI (default: auto ~20% clamped [8,200] when pairs >= 24)")]
        pilot_pairs: Option<usize>,
    },
    #[command(about = "Evaluate subgame exploitability (BB/100) and leak-audit metrics across 14 benchmark spots + preflop")]
    EvalExploitability {
        #[arg(long, default_value = "fast")]
        mode: String,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) or 'auto'")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, help = "Optional PreflopFlopAvgNet (.pdrpfvn) for Real-Time Safe Nested Preflop Solving")]
        preflop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn ValueNet (.pdrvn)")]
        turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Flop ValueNet (.pdrvn)")]
        flop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn-Root Safe Re-Solving ValueNet (.pdrvn, tag=4)")]
        safe_turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional River-Root Safe Re-Solving ValueNet (.pdrvn, tag=5)")]
        safe_river_vnet: Option<PathBuf>,
        #[arg(long, default_value_t = false, help = "Enable Asymmetric Minimax Flop Game-Plan optimization")]
        flop_game_plan: bool,
        #[arg(long, default_value_t = false, help = "Enable Mode B Live Turn Continuous Sizing + Micro-Turn-Lead Game-Plan optimization")]
        turn_game_plan: bool,
    },
    #[command(about = "Evaluate HUNL agent against Lisý & Bowling (2017) Local Best Response (LBR)")]
    EvalLbr {
        #[arg(long, default_value = "fast")]
        mode: String,
        #[arg(long, default_value = "postflop", help = "LBR mode: postflop, fcpa, or multisize")]
        lbr_mode: String,
        #[arg(
            long,
            default_value = "rb",
            help = "Variance-reduction estimator: 'rb' (Rao-Blackwell + exact All-In EV + PPS runouts, default), 'mc' (single hero hand + exact All-In EV), or 'mc-raw' (legacy single-runout MC)"
        )]
        lbr_estimator: String,
        #[arg(
            long,
            default_value_t = 4,
            help = "Number of texture-stratified Systematic PPS Turn runouts per non-All-In Flop in 'rb' mode (1=single, 4=default, >=45=exact all 47)"
        )]
        turn_runouts: usize,
        #[arg(
            long,
            default_value_t = 1,
            help = "Number of texture-stratified Systematic PPS River runouts per non-All-In Turn in 'rb' mode (1=default, >=44=exact all 46)"
        )]
        river_runouts: usize,
        #[arg(
            long,
            help = "Optional deterministic fixed iteration triple 'flop,turn,river' (e.g. '96,64,768') lifting wall-clock budgets for zero timing jitter"
        )]
        fixed_iters: Option<String>,
        #[arg(long, default_value_t = 30)]
        pairs: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 10)]
        log_interval: usize,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) or 'auto'")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, help = "Optional PreflopFlopAvgNet (.pdrpfvn) for Real-Time Safe Nested Preflop Solving")]
        preflop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn ValueNet (.pdrvn)")]
        turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Flop ValueNet (.pdrvn)")]
        flop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn-Root Safe Re-Solving ValueNet (.pdrvn, tag=4)")]
        safe_turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional River-Root Safe Re-Solving ValueNet (.pdrvn, tag=5)")]
        safe_river_vnet: Option<PathBuf>,
        #[arg(long, default_value_t = false, help = "Enable Asymmetric Minimax Flop Game-Plan optimization")]
        flop_game_plan: bool,
        #[arg(long, default_value_t = false, help = "Enable Mode B Live Turn Continuous Sizing + Micro-Turn-Lead Game-Plan optimization")]
        turn_game_plan: bool,
        #[arg(long, help = "Optional Mode C Flop Sizing Critic (.pdrcr2)")]
        sizing_prior: Option<PathBuf>,
        #[arg(long, help = "Optional Mode C Turn Sizing Critic (.pdrcr2)")]
        turn_sizing_prior: Option<PathBuf>,
        #[arg(long, help = "Optional path to dump high-BR-gap Flop-End PBS records (.pdrpbs, tag=3) for LBR-guided ReBeL")]
        dump_hard_pbs: Option<PathBuf>,
        #[arg(long, default_value_t = 1.5, help = "Minimum LBR gain in BB to harvest a visited Flop-End PBS into --dump-hard-pbs")]
        hard_pbs_min_gain_bb: f64,
    },
    #[command(about = "Evaluate Flop ValueNet(s) directly against Exact Full-Tree Flop-to-River Nash equilibria (zero variance)")]
    EvalFlopOracle {
        #[arg(long, help = "Primary BeforeChance(Flop) ValueNet (.pdrvn, tag=3)")]
        flop_vnet: PathBuf,
        #[arg(long, help = "Optional second BeforeChance(Flop) ValueNet (.pdrvn, tag=3) for exact A/B comparison")]
        compare_flop_vnet: Option<PathBuf>,
        #[arg(long, num_args = 0.., help = "Additional BeforeChance(Flop) ValueNets to benchmark side-by-side")]
        extra_models: Vec<PathBuf>,
        #[arg(long, default_value = "core", help = "Spot suite: 'core' (5 spots) or 'full' (16 spots across SRP/3BP/4BP/Limp)")]
        suite: String,
        #[arg(long, help = "Optional JSON cache path to save/load exact 49x48 Full-Tree Oracle solutions")]
        cache: Option<PathBuf>,
        #[arg(long, default_value_t = 100)]
        max_combos: usize,
        #[arg(long, default_value_t = 128)]
        oracle_iters: u32,
        #[arg(long, default_value_t = 160)]
        agent_iters: u32,
    },
    #[command(about = "Benchmark ValueNet(s) directly against held-out Exact Ground-Truth .pdrds (SPR/Texture/P90/Latency)")]
    BenchVnet {
        #[arg(long, help = "Ground-truth .pdrds dataset path")]
        dataset: PathBuf,
        #[arg(long, num_args = 1.., required = true, help = "One or more .pdrvn models to benchmark")]
        models: Vec<PathBuf>,
        #[arg(long, default_value_t = 600)]
        max_samples: usize,
        #[arg(long, help = "Evaluate the leak-free tail split of --dataset")]
        tail: bool,
    },
    #[command(about = "Generate Exact Full-Tree Flop-to-River Ground-Truth CFVs (DepthLimit::None, 49x48 runouts) for distillation")]
    GenerateExactFlop {
        #[arg(long, default_value_t = 200)]
        trees: usize,
        #[arg(long, default_value_t = 128)]
        iterations: u32,
        #[arg(long, default_value_t = 20265001)]
        seed: u64,
        #[arg(long, default_value_t = 112)]
        max_combos: usize,
        #[arg(long, default_value_t = 0.02)]
        min_reach_frac: f32,
        #[arg(long, help = "Optional self-play PBS bank (.pdrpbs) to mix into exact full-tree roots")]
        selfplay_pbs: Option<PathBuf>,
        #[arg(long, default_value_t = 0.50)]
        selfplay_frac: f32,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) for realistic synthetic Flop ranges")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, default_value_t = false, help = "Use threshold-free pot-frac + explicit AllIn tree and write exact 1-pass .pdrsob Sobolev labels")]
        sobolev_tree: bool,
        #[arg(long, help = "Optional Phase 3B Mode C Distilled Sizing-Prior / v3 Critic (.pdrsp1/.pdrsp2/.pdrcr1) for continuous Flop trees + Micro-Turn-Lead")]
        sizing_prior: Option<PathBuf>,
        #[arg(long, help = "Output Flop-Root (tag=30) exact ground-truth .pdrds")]
        out_root: PathBuf,
        #[arg(long, help = "Output Flop-End (tag=3) exact ground-truth .pdrds")]
        out_end: PathBuf,
        #[arg(long, default_value_t = 10)]
        log_interval: usize,
    },
    #[command(about = "Generate exact 49x48 non-zero-sum Tournament/ICM/Satellite/Rake-Cap/6-max Flop-End dataset (.pdrds + .pdrtc)")]
    GenerateTourneyDataset {
        #[arg(long, default_value_t = 300)]
        trees: usize,
        #[arg(long, default_value_t = 96)]
        iterations: u32,
        #[arg(long, default_value_t = 20261501)]
        seed: u64,
        #[arg(long, default_value_t = 64)]
        max_combos: usize,
        #[arg(long, default_value_t = 0.02)]
        min_reach_frac: f32,
        #[arg(long, default_value_t = 0.015)]
        max_nash_conv_pot: f32,
        #[arg(long, help = "Optional universal selfplay PBS bank (.pdrpbs) to mix with 6-max MTT leaves")]
        selfplay_pbs: Option<PathBuf>,
        #[arg(long, help = "Optional LBR-harvested hard-PBS bank (.pdrpbs, tag=3) for Gen-1+ ReBeL active learning")]
        hard_pbs: Option<PathBuf>,
        #[arg(long, default_value_t = 0.25, help = "Sampling fraction from --hard-pbs when provided")]
        hard_pbs_frac: f32,
        #[arg(long, default_value_t = false, help = "Solve paired multi-utility contrast (primary tourney + ChipEV or 2nd regime) on shared trees/boards")]
        paired_contrast: bool,
        #[arg(long, help = "Optional PDRPFVN2 (.pdrpfvn) to pre-solve realistic 6-max MTT preflop leaf ranges")]
        preflop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Flop-End PDRVN016-ICM (.pdrvn, tag=3) to generate fast 1-street 6-regime Flop-Root (tag=30) dataset")]
        flop_end_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional PDRCR002-ICM Flop Critic (.pdrcr2) paired with --flop-end-vnet")]
        sizing_prior: Option<PathBuf>,
        #[arg(long, help = "Output .pdrds path")]
        out: PathBuf,
        #[arg(long, help = "Output companion .pdrtc curve path (defaults to replacing extension with .pdrtc)")]
        out_curve: Option<PathBuf>,
        #[arg(long, default_value_t = 10)]
        log_interval: usize,
    },
    #[command(about = "Run Full 5-Layer Non-Circular Tournament Evaluation Suite (NashConv/HRC, 49x48 ICM NLockBR, Duplicate $EV Arena, 3-Max SNG, Zero-Leak ICM-LBR)")]
    EvalTourney {
        #[arg(long, help = "PDRVN015/016-Tourney Flop-End ValueNet (.pdrvn)")]
        v15_vnet: PathBuf,
        #[arg(long, help = "ChipEV V14u Flop-End ValueNet (.pdrvn) baseline")]
        v14_vnet: PathBuf,
        #[arg(long, help = "Optional legacy PDRVN015 Flop-End ValueNet (.pdrvn) to compare alongside PDRVN016 in Layer 6")]
        compare_v15: Option<PathBuf>,
        #[arg(long, help = "Optional PDRCR002-ICM Flop Sizing Critic (.pdrcr2) for Layers 4A/4B/5 and Layer 6 G7")]
        sizing_prior: Option<PathBuf>,
        #[arg(long, help = "Optional PDRCR002-ICM Turn Sizing Critic (.pdrcr2) for Layers 4A/4B/5")]
        turn_sizing_prior: Option<PathBuf>,
        #[arg(long, help = "PDRPFVN2/3 (.pdrpfvn) preflop value net")]
        preflop_vnet: PathBuf,
        #[arg(long, default_value = "all", help = "Comma-separated layers: 2a,2b,4a,4b,5,6 or 'all'")]
        layers: String,
        #[arg(long, default_value_t = 96)]
        oracle_iters: u32,
        #[arg(long, default_value_t = 96)]
        agent_iters: u32,
        #[arg(long, default_value_t = 500, help = "Duplicate pairs per spot for Layer 4A (2x hands)")]
        pairs: usize,
        #[arg(long, default_value_t = 60, help = "Seat-permuted 3-max SNG triplets for Layer 4B (3x SNGs)")]
        sng_triplets: usize,
        #[arg(long, default_value_t = 100, help = "Hands per seat for Layer 5 ICM-LBR (2x hands)")]
        lbr_hands: usize,
        #[arg(long, default_value_t = 20261599)]
        seed: u64,
    },
    #[command(about = "Strictly Unbiased Burch et al. (AAAI 2018) ValueNet + Range-Cooler + Preflop-Deal AIVAT Audit on Slumbot JSONL Logs")]
    AivatAudit {
        #[arg(long, required = true, num_args = 1.., help = "Slumbot JSONL log file(s)")]
        jsonl: Vec<PathBuf>,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf, PDRPF002/003) for exact zero-mean root CFV & 169x169 tree deal CVs")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, help = "Optional River-Root ValueNet (.pdrvn, tag=5) for exact 44-river ValueNet chance martingales")]
        river_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Turn-Root ValueNet (.pdrvn, tag=4) for unbiased Turn ValueNet chance martingales")]
        turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Flop ValueNet (.pdrvn, tag=3/30) for unbiased Flop ValueNet chance martingales")]
        flop_vnet: Option<PathBuf>,
        #[arg(long, default_value_t = 10, help = "Out-of-fold CV folds")]
        folds: usize,
        #[arg(long, default_value_t = 48, help = "Stratified public range combos per seat for ValueNet & range-strength evaluation")]
        vnet_combos: usize,
        #[arg(long, default_value_t = 0, help = "River ValueNet shadow cards (0 = exact all 44 remaining cards)")]
        river_vnet_samples: usize,
        #[arg(long, default_value_t = 12, help = "Turn ValueNet shadow cards drawn without replacement from 45 remaining cards (0 = exact all 45)")]
        turn_vnet_samples: usize,
        #[arg(long, default_value_t = 12, help = "Flop ValueNet shadow flops drawn independently from 48 remaining cards")]
        flop_vnet_samples: usize,
        #[arg(long, default_value_t = 12, help = "Exact River Nash 1v1 solver shadow cards drawn without replacement from 44 cards (0=off, 44=exact all 44)")]
        river_solver_samples: usize,
        #[arg(long, default_value_t = 600, help = "Strictly F_2-measurable minimum entering River pot (chips) for Exact River Nash 1v1 solver")]
        river_solver_min_pot: u32,
        #[arg(long, default_value_t = 36, help = "Stratified public range combos per seat for Exact River Nash 1v1 solver")]
        river_solver_combos: usize,
        #[arg(long, default_value_t = 20, help = "DCFR+ iterations for Exact River Nash 1v1 solver")]
        river_solver_iters: u32,
        #[arg(long, default_value_t = 0, help = "Print top N largest residual hands for forensic variance diagnosis")]
        top_residuals: usize,
    },
    #[command(about = "Strictly Zero-Bias True Range-Marginal (Chance-Reordered) Burch-AIVAT Audit on JSONL Logs with Hero Public Policy Matrices")]
    RangeAivatAudit {
        #[arg(long, required = true, num_args = 1.., help = "Slumbot/Arena JSONL log file(s) with range_policy fields")]
        jsonl: Vec<PathBuf>,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) for exact zero-mean root Villain deal prior")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, help = "Optional pretrained River-Root ValueNet (.pdrvn, tag=5) for ValueNet-backed Range-AIVAT v2")]
        river_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional pretrained Turn-Root ValueNet (.pdrvn, tag=4) for ValueNet-backed Range-AIVAT v2")]
        turn_root_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional pretrained Turn-End ValueNet (.pdrvn, tag=40) for ValueNet-backed Range-AIVAT v2")]
        turn_end_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional pretrained Flop-End ValueNet (.pdrvn, tag=3) for ValueNet-backed Range-AIVAT v2")]
        flop_vnet: Option<PathBuf>,
        #[arg(long, default_value_t = 10, help = "Out-of-fold cross-fitting folds")]
        folds: usize,
        #[arg(long, default_value_t = 0, help = "Print top N largest residual hands")]
        top_residuals: usize,
    },
    #[command(about = "Audit Duplicate-Deal + Symmetric 2-Player Full Burch-AIVAT (40x-150x VR, SE ~2-5 BB/100 in 2,000 hands)")]
    DupAivatAudit {
        #[arg(long, required = true, num_args = 1.., help = "Duplicate JSONL log file(s) with pair_id, decisions, and opp_decisions")]
        jsonl: Vec<PathBuf>,
        #[arg(long)]
        preflop_bp: Option<PathBuf>,
        #[arg(long)]
        river_vnet: Option<PathBuf>,
        #[arg(long)]
        turn_root_vnet: Option<PathBuf>,
        #[arg(long)]
        turn_end_vnet: Option<PathBuf>,
        #[arg(long)]
        flop_vnet: Option<PathBuf>,
        #[arg(long, default_value_t = 10)]
        folds: usize,
        #[arg(long, default_value_t = 0)]
        top_residuals: usize,
    },
    #[command(about = "Run a multi-threaded local Duplicate-Deal + 2-Player Full Burch-AIVAT head-to-head benchmark (e.g. 1,000 pairs = 2,000 hands)")]
    DupAivatBench {
        #[arg(long, default_value_t = 1000, help = "Number of duplicate pairs (2 * pairs total hands)")]
        pairs: usize,
        #[arg(long, default_value_t = 8, help = "Parallel worker threads")]
        threads: usize,
        #[arg(long, default_value = "fast", help = "Hero (Agent A) mode (fast or match)")]
        mode: String,
        #[arg(long, default_value = "fast", help = "Opponent (Agent B) mode (fast or match)")]
        opp_mode: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, help = "Output JSONL path")]
        out: PathBuf,
        #[arg(long)]
        preflop_bp: Option<PathBuf>,
        #[arg(long)]
        preflop_vnet: Option<PathBuf>,
        #[arg(long)]
        turn_vnet: Option<PathBuf>,
        #[arg(long)]
        flop_vnet: Option<PathBuf>,
        #[arg(long)]
        safe_turn_vnet: Option<PathBuf>,
        #[arg(long)]
        safe_river_vnet: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        flop_game_plan: bool,
        #[arg(long, default_value_t = false)]
        turn_game_plan: bool,
        #[arg(long, help = "Optional fixed postflop iterations for Hero (Agent A)")]
        hero_iters: Option<u32>,
        #[arg(long, help = "Optional fixed postflop iterations for Opponent (Agent B)")]
        opp_iters: Option<u32>,
        #[arg(long, help = "Optional Flop/Turn max_range_combos cap for fast local benchmarks")]
        max_combos: Option<usize>,
        #[arg(long, default_value_t = 10)]
        folds: usize,
    },
    #[command(about = "Run a multi-threaded local black-box HUNL benchmark logging Hero range_policy and audit Range-Marginal Burch-AIVAT VR")]
    RangeAivatBench {
        #[arg(long, default_value_t = 2000, help = "Total number of hands to simulate")]
        hands: usize,
        #[arg(long, default_value_t = 8, help = "Parallel worker threads")]
        threads: usize,
        #[arg(long, default_value = "fast", help = "Hero agent mode (fast or match)")]
        mode: String,
        #[arg(long, default_value = "mixed", help = "Opaque black-box opponent: mixed, maniac, nit, or selfplay")]
        villain: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, help = "Output JSONL path for simulated hands")]
        out: PathBuf,
        #[arg(long)]
        preflop_bp: Option<PathBuf>,
        #[arg(long)]
        preflop_vnet: Option<PathBuf>,
        #[arg(long)]
        turn_vnet: Option<PathBuf>,
        #[arg(long)]
        flop_vnet: Option<PathBuf>,
        #[arg(long)]
        safe_turn_vnet: Option<PathBuf>,
        #[arg(long)]
        safe_river_vnet: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        flop_game_plan: bool,
        #[arg(long, default_value_t = false)]
        turn_game_plan: bool,
        #[arg(long, help = "Optional fixed postflop iterations cap for fast local VR benchmark")]
        fast_iters: Option<u32>,
        #[arg(long, help = "Optional Flop/Turn max_range_combos cap for fast local VR benchmark")]
        max_combos: Option<usize>,
        #[arg(long, default_value_t = 10)]
        folds: usize,
    },
    #[command(about = "Non-Circular Rich 49x48 Full-Tree Oracle Benchmark: Frequency-Free Asymmetric Minimax Flop Game-Plan vs Fixed & Frequency-Pruned Trees")]
    BenchFlopGameplan {
        #[arg(long, help = "BeforeChance(Flop) ValueNet (.pdrvn, tag=3, e.g. V15-Gentle)")]
        flop_vnet: PathBuf,
        #[arg(long, help = "Optional Phase 3B Mode C Distilled Sizing-Prior MLP (.pdrsp1)")]
        sizing_prior: Option<PathBuf>,
        #[arg(long, default_value = "core", help = "Spot suite: 'core' (8 archetypes) or 'full' (24 spots)")]
        suite: String,
        #[arg(long, default_value_t = 96, help = "Max orbit-preserving combos per player for Rich 49x48 Oracle & agents")]
        max_combos: usize,
        #[arg(long, default_value_t = 128, help = "DCFR+ iterations for Rich 49x48 Full-Tree Oracle")]
        oracle_iters: u32,
        #[arg(long, default_value_t = 650, help = "Equal total wall-clock budget per spot (ms)")]
        budget_ms: u64,
        #[arg(long, default_value_t = 0.0012, help = "Complexity penalty kappa_leaf (pot/leaf)")]
        kappa_leaf: f32,
        #[arg(long, default_value_t = 36, help = "Fixed Pass 1 scouting DCFR+ iterations")]
        scout_iters: u32,
    },
    #[command(about = "Solve true 1,755-isomorphic-flop 200BB HUNL Preflop GTO blueprint (.pdrpf) using Flop-Root or PreflopFlopAvgNet")]
    SolvePreflopGto {
        #[arg(long, help = "Flop-Root ValueNet (.pdrvn, tag=30) for direct 1,755-flop integration")]
        flop_root_vnet: Option<PathBuf>,
        #[arg(long, help = "Distilled 1,755-Flop-Integrated PreflopFlopAvgNet (.pdrpfvn) for ~3s PDRPF002 solve")]
        preflop_vnet: Option<PathBuf>,
        #[arg(long, help = "Output .pdrpf blueprint path")]
        out: PathBuf,
        #[arg(long, default_value_t = 180)]
        iterations: u32,
        #[arg(long, default_value_t = 195, help = "Canonical flops per rotating batch (1755 = all flops every iter)")]
        flop_batch: usize,
        #[arg(long, default_value_t = 20)]
        log_interval: u32,
        #[arg(long, default_value_t = 20_000, help = "Starting effective stack in chips (20000 = 200 BB, 2000 = 20 BB)")]
        stack: u32,
        #[arg(long, default_value_t = 0, help = "SB dead ante in chips")]
        sb_ante: u32,
        #[arg(long, default_value_t = 0, help = "BB dead ante in chips (100 = 1 BB tournament BB-ante)")]
        bb_ante: u32,
        #[arg(long, default_value_t = 0, help = "Extra dead pot chips (e.g., folded blinds/antes)")]
        dead_pot: u32,
    },
    #[command(about = "Compare two 200BB HUNL Preflop Blueprints (.pdrpf) across 169 hand classes, archetypes, action shifts, and EV deltas")]
    DiffPreflopBp {
        #[arg(long, help = "Baseline PreflopBlueprint (.pdrpf, e.g. PFv4 static-tree GTO)")]
        base: PathBuf,
        #[arg(long, help = "New PreflopBlueprint (.pdrpf, e.g. PFv5 continuous-sizing GTO)")]
        new: PathBuf,
        #[arg(long, default_value_t = 15, help = "Number of top individual 169-hand movers to print per node")]
        top: usize,
    },
    #[command(about = "Solve an exact N-player (2..=9) Malmuth-Harville ICM Push/Fold Nash Equilibrium")]
    SolveIcmPreflop {
        #[arg(long, help = "Comma-separated starting stacks in action order [UTG.., BTN, SB, BB] (e.g., 2500,300,1500)")]
        stacks: String,
        #[arg(long, help = "Comma-separated descending tournament prize payouts (e.g., 0.65,0.35 or 50,30,20)")]
        payouts: String,
        #[arg(long, default_value_t = 50, help = "Small blind in chips")]
        sb: u32,
        #[arg(long, default_value_t = 100, help = "Big blind in chips")]
        bb: u32,
        #[arg(long, default_value_t = 0, help = "Per-player dead ante in chips")]
        ante: u32,
        #[arg(long, default_value_t = 0, help = "Dead BB ante in chips (TDA order, e.g., 100 = 1 BB)")]
        bb_ante: u32,
        #[arg(long, default_value_t = 1000, help = "DCFR+ iterations")]
        iterations: u32,
        #[arg(long, default_value_t = 4000, help = "Random 5-card boards for exact 169x169 equity & tie_prob table")]
        boards: usize,
        #[arg(long, default_value_t = 3, help = "Max simultaneous all-in contenders (2 or 3)")]
        max_allin: usize,
        #[arg(long, default_value_t = 2026, help = "Deterministic RNG seed")]
        seed: u64,
        #[arg(long, default_value_t = 0.01, help = "Only display decision nodes with equilibrium reach >= min_reach")]
        min_reach: f64,
    },
    #[command(about = "Solve an N-player (2..=9) multi-position MTT preflop equilibrium (Open/Call/3B/4B/Squeeze/AllIn + ICM/FGS + PDRPFVN2)")]
    SolveMttPreflop {
        #[arg(long, help = "Comma-separated starting stacks in action order [UTG.., BTN, SB, BB] (e.g., 3000,3000,3000,3000,3000,3000)")]
        stacks: String,
        #[arg(long, help = "Comma-separated descending tournament prize payouts (e.g., 1.0 for ChipEV, or 0.50,0.30,0.20)")]
        payouts: String,
        #[arg(long, default_value = "work/models/preflop_flop_avg_v4.pdrpfvn", help = "PreflopFlopAvgNet (.pdrpfvn) for HU Flop leaves")]
        preflop_vnet: PathBuf,
        #[arg(long, default_value_t = 50, help = "Small blind in chips")]
        sb: u32,
        #[arg(long, default_value_t = 100, help = "Big blind in chips")]
        bb: u32,
        #[arg(long, default_value_t = 0, help = "Per-player dead ante in chips")]
        ante: u32,
        #[arg(long, default_value_t = 100, help = "Dead BB ante in chips (TDA order, e.g., 100 = 1 BB)")]
        bb_ante: u32,
        #[arg(long, default_value_t = 0, help = "FGS lookahead depth (0=static MH ICM, 1=FGS-1, 2=FGS-2)")]
        fgs_depth: u8,
        #[arg(long, default_value_t = 250, help = "DCFR+ iterations")]
        iterations: u32,
        #[arg(long, default_value_t = 0.02, help = "Only display extra decision nodes with equilibrium reach >= min_reach")]
        min_reach: f64,
        #[arg(long, help = "Optional small ICM 3-bet multiplier over open size (e.g. 2.05) alongside standard 3-bet")]
        small_3bet_mult: Option<f32>,
        #[arg(long, default_value_t = 2, help = "Max non-all-in players reaching the Flop (2=HU-only, 3=full 3-way Flop3)")]
        max_flop_players: usize,
        #[arg(long, help = "Optional 3-Way Preflop ValueNet (.pdrpf3w) for Flop3 leaves when --max-flop-players 3")]
        preflop_3way_vnet: Option<PathBuf>,
    },
    #[command(about = "Generate Stage 1 3-way Flop-End training or Gate M3.5 exact 49x48 oracle dataset (.pdrmwfd + .pdrtc3)")]
    GenMwFlopEndData {
        #[arg(long, default_value_t = 2000)]
        samples: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 8, help = "Stratified Turns per Flop-End spot (8 for train, 49 for Gate M3.5 exact oracle)")]
        k_turns: usize,
        #[arg(long, default_value_t = 200, help = "DCFR+ iterations per Turn+48-River solve")]
        iters: usize,
        #[arg(long, default_value_t = 160, help = "Max active combos per seat")]
        max_combos: usize,
        #[arg(long, help = "Output .pdrmwfd dataset path")]
        out: PathBuf,
        #[arg(long, help = "Output .pdrtc3 sidecar path")]
        out_tc3: PathBuf,
    },
    #[command(about = "Verify trained Stage 1 V3W_FlopEnd (.pdrmwf) Gate M3.5 accuracy & PyTorch<->Rust <1e-5 parity")]
    VerifyMwFlopEnd {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        tc3: PathBuf,
        #[arg(long)]
        parity_dump: Option<PathBuf>,
    },
    #[command(about = "Generate converged 6-regime preflop policy dataset (PDRPFMD1) for Amortized Preflop Model (PDRPFM01)")]
    GenPreflopPolicyData {
        #[arg(long, default_value = "work/models/preflop_flop_avg_v3_icm_gen3.pdrpfvn")]
        pfvn: PathBuf,
        #[arg(long, default_value = "work/models/preflop_3way_v1.pdrpf3w")]
        pfvn_3w: PathBuf,
        #[arg(long, default_value_t = 100)]
        spots: usize,
        #[arg(long, default_value_t = 20261231)]
        seed: u64,
        #[arg(long, default_value_t = 400)]
        max_iters: u32,
        #[arg(long, default_value_t = 0.008)]
        target_exp: f64,
        #[arg(long, default_value_t = 1e-4)]
        min_reach: f64,
        #[arg(long)]
        out: PathBuf,
    },
    #[command(about = "Verify trained PDRPFM01 Amortized Preflop Model on Gates P1 (scale/affine), P2 (held-out TV & EV regret), P3 (warm-start speedup), and PyTorch parity")]
    VerifyPreflopPolicy {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "work/models/preflop_flop_avg_v3_icm_gen3.pdrpfvn")]
        pfvn: PathBuf,
        #[arg(long, default_value = "work/models/preflop_3way_v1.pdrpf3w")]
        pfvn_3w: PathBuf,
        #[arg(long, default_value_t = 8)]
        eval_spots: usize,
        #[arg(long, default_value_t = 99991)]
        seed: u64,
        #[arg(long, help = "Optional PyTorch parity binary dump to check < 1e-5 max diff")]
        parity_dump: Option<PathBuf>,
    },
    #[command(about = "Build or merge a precomputed 6-max multi-position preflop blueprint pack (PDRMPB01)")]
    BuildPreflopPack {
        #[arg(long, default_value = "work/models/preflop_flop_avg_v3_icm_gen3.pdrpfvn")]
        pfvn: PathBuf,
        #[arg(long, default_value = "work/models/preflop_3way_v1.pdrpf3w")]
        pfvn_3w: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 600)]
        iterations: u32,
        #[arg(long, default_value_t = 0.002)]
        target_exp: f64,
        #[arg(long, default_value_t = 0)]
        shard_index: usize,
        #[arg(long, default_value_t = 1)]
        num_shards: usize,
        #[arg(long, help = "Merge existing .pdrmpb shard files into --out instead of solving")]
        merge_inputs: Vec<PathBuf>,
    },
    #[command(about = "Generate Stage 2 3-way Preflop training (.pdrpf3d + .pdrtc3) or Gate M4 neural-free exact oracle dataset")]
    GenMwPreflopData {
        #[arg(long, default_value = "work/models/flop_end_v161_gen1_opt.pdrvn")]
        v161: PathBuf,
        #[arg(long, default_value = "work/models/mw_flop_end_v1.pdrmwf")]
        mw_flop_end: PathBuf,
        #[arg(long, default_value_t = 2000)]
        samples: usize,
        #[arg(long, default_value_t = 1001)]
        seed: u64,
        #[arg(long, default_value_t = 24, help = "Stratified canonical Flops per spot")]
        k_flops: usize,
        #[arg(long, default_value_t = 80, help = "Flop DCFR+ iterations")]
        flop_iters: usize,
        #[arg(long, default_value_t = false, help = "Run 100% neural-free exact 3-street (Flop + Turns + 48 Rivers) Gate M4 oracle")]
        exact_oracle: bool,
        #[arg(long, default_value_t = 16, help = "Stratified Turns per Flop when --exact-oracle is set")]
        oracle_k_turns: usize,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        out_tc3: PathBuf,
    },
    #[command(about = "Verify trained Stage 2 PDRPFVN3_3W (.pdrpf3w) Gate M4 accuracy, PyTorch<->Rust parity, G1 & SPR0")]
    VerifyMwPreflop {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        tc3: PathBuf,
        #[arg(long)]
        parity_dump: Option<PathBuf>,
    },
    #[command(about = "Run Gate M6 6-Max Poker Sanity & max_flop_players = 2 vs 3 A/B benchmark")]
    BenchMttPreflop3Way {
        #[arg(long, default_value = "work/models/preflop_flop_avg_v3_icm_gen3.pdrpfvn")]
        preflop_vnet: PathBuf,
        #[arg(long, default_value = "work/models/preflop_3way_v1.pdrpf3w")]
        preflop_3way_vnet: PathBuf,
        #[arg(long, default_value_t = 150)]
        iterations: u32,
    },
    #[command(about = "Generate exact 1,755-Flop-integrated preflop training samples (.pdrpfds) for PreflopFlopAvgNet")]
    GenPreflopAvgDataset {
        #[arg(long, help = "Flop-Root ValueNet (.pdrvn, tag=30)")]
        flop_root_vnet: PathBuf,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) to sample live preflop tree ranges")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, help = "Optional PreflopFlopAvgNet (.pdrpfvn) to harvest real 3..9-max MTT preflop equilibrium leaves for --icm-regimes Gen-2 distillation")]
        mtt_seed_pfvn: Option<PathBuf>,
        #[arg(long, default_value_t = 1000)]
        samples: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = false, help = "Generate 6-regime ICM/FGS/Satellite/PKO/Rake 1,755-Flop targets (.pdrpfds + .pdrtc2) using Flop-Root PDRVN016-ICM")]
        icm_regimes: bool,
        #[arg(long, help = "Output .pdrpfds dataset path")]
        out: PathBuf,
        #[arg(long, default_value_t = 25)]
        log_interval: usize,
    },
    #[command(about = "Collect ReBeL self-play Public Belief States (.pdrpbs) in parallel for Iteration-2+ training")]
    CollectSelfplayPbs {
        #[arg(long, default_value_t = 10000)]
        hands: usize,
        #[arg(long, default_value_t = 20261226)]
        seed: u64,
        #[arg(long, default_value_t = 0.18)]
        explore_eps: f32,
        #[arg(long, default_value_t = 0.0, help = "Multiplicative ±jitter on postflop pot-fraction bet/raise sizes (e.g. 0.15 for ±15%)")]
        size_jitter: f32,
        #[arg(long, default_value = "fast")]
        mode: String,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) or 'auto'")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, help = "Optional Turn ValueNet (.pdrvn)")]
        turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Flop ValueNet (.pdrvn)")]
        flop_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Mode C Flop Sizing Critic (.pdrcr2) for continuous-sizing selfplay")]
        sizing_prior: Option<PathBuf>,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 500)]
        log_interval: usize,
    },
    #[command(about = "Solve a 200BB HUNL preflop Nash equilibrium blueprint (.pdrpf) via DCFR+")]
    SolvePreflop {
        #[arg(long, default_value_t = 2000)]
        iterations: u32,
        #[arg(long, default_value_t = 3000)]
        boards: usize,
        #[arg(long, default_value_t = 20261225)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    #[command(about = "Enrich a .pdrds dataset with exact analytical showdown equity & draw potential (.pdreq)")]
    EnrichDataset {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 25000)]
        log_interval: usize,
    },
    #[command(about = "Generate exact CFV training dataset (.pdrds) in parallel for ValueNet training")]
    GenerateDataset {
        #[arg(long, default_value = "river", help = "Target street: river, turn, turn-end, or flop")]
        street: String,
        #[arg(long, default_value_t = 1000)]
        samples: usize,
        #[arg(long, default_value_t = 128)]
        iterations: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        max_combos: Option<usize>,
        #[arg(long, help = "Optional next-street ValueNet (.pdrvn) when generating turn/turn-end/flop datasets")]
        turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional ReBeL self-play .pdrpbs file mixed into training generation")]
        selfplay_pbs: Option<PathBuf>,
        #[arg(long, default_value_t = 0.60, help = "Fraction of samples drawn from --selfplay-pbs")]
        selfplay_frac: f32,
        #[arg(long, default_value_t = false, help = "Use threshold-free pot-frac + explicit AllIn tree and write exact 1-pass .pdrsob Sobolev labels")]
        sobolev_tree: bool,
        #[arg(long, help = "Optional Phase 3B Mode C Distilled Sizing-Prior / v3 Critic (.pdrsp1/.pdrsp2/.pdrcr1) for continuous Flop/Turn trees")]
        sizing_prior: Option<PathBuf>,
        #[arg(long, help = "Optional output .pdrds path for free Intermediate-Node CFV Harvesting of reached street-closing chance nodes")]
        harvest_end_out: Option<PathBuf>,
        #[arg(long, default_value_t = 0.03, help = "Minimum per-player reach fraction required to harvest an intermediate chance node")]
        min_harvest_reach: f32,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 100)]
        log_interval: usize,
    },
    #[command(about = "Generate offline 3-basin Flop Sizing Oracle dataset (.pdrfszd) using PDRVN011/012")]
    GenFlopSizingDataset {
        #[arg(long, help = "Flop-End ValueNet (.pdrvn, tag=3, preferably PDRVN011/012)")]
        flop_vnet: PathBuf,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) for realistic Flop ranges")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, default_value_t = 1000)]
        spots: usize,
        #[arg(long, default_value_t = 250)]
        iterations: u32,
        #[arg(long, default_value_t = 128)]
        max_combos: usize,
        #[arg(long, default_value_t = 20268001)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    #[command(about = "Run the non-circular 18-log-point Continuum Reference Benchmark for Exact River ACM-DO")]
    BenchAcmDo {
        #[arg(long, default_value = "20,60,180", help = "Comma-separated equal wall-clock budgets in ms")]
        budgets_ms: String,
        #[arg(long, default_value_t = 3, help = "Maximum raises per street (tough regime = 3)")]
        max_raises: u8,
    },
    #[command(about = "Run the Phase 2A-1 Non-Circular Exact 2-Street Turn->44-River Continuum Reference Benchmark for ACM-DO")]
    BenchAcmDoTurn {
        #[arg(long, default_value = "150,450,1200", help = "Comma-separated equal wall-clock budgets in ms")]
        budgets_ms: String,
        #[arg(long, default_value_t = 2, help = "Maximum raises per Turn street (default = 2)")]
        max_raises: u8,
    },
    #[command(about = "Run Phase 2A-2 Kill #5 Anti-Goodhart Calibration for LeafValueEvaluator ACM-DO on Turn->44-River Reference")]
    BenchAcmDoTurnVnet {
        #[arg(long, default_value = "work/models/turn_end_v7_r2_100k_c48.pdrvn", help = "BeforeChance(Turn) ValueNet (.pdrvn, tag=2)")]
        turn_vnet: PathBuf,
        #[arg(long, default_value = "0.0,0.5,1.0,1.5,2.0", help = "Comma-separated lambda_good values to calibrate against Kill #5")]
        lambdas: String,
        #[arg(long, default_value_t = 2, help = "Maximum raises per Turn street (default = 2)")]
        max_raises: u8,
    },
    #[command(about = "Run Phase 3A Exact 44-River Turn Continuum Benchmark for Live TurnGamePlan + Micro-Turn-Lead")]
    BenchTurnGameplan {
        #[arg(long, help = "Optional BeforeChance(Turn) ValueNet (.pdrvn, e.g. turn_end_v7) to compare Neural vs Exact backend")]
        turn_vnet: Option<PathBuf>,
        #[arg(long, help = "Optional Phase 3B Mode C Distilled Sizing-Prior MLP (.pdrsp1)")]
        sizing_prior: Option<PathBuf>,
        #[arg(long, default_value_t = 96, help = "Pass-2 DCFR+ iterations when budget_ms=0")]
        pass2_iters: u32,
        #[arg(long, default_value_t = 0, help = "Equal total wall-clock budget in ms (0 = fixed pass2_iters)")]
        budget_ms: u64,
        #[arg(long, default_value_t = 28, help = "Pass-1 orbit-preserving compressed combo count K")]
        scout_k: usize,
        #[arg(long, default_value_t = 14, help = "Pass-1 fixed deterministic DCFR+ iterations")]
        scout_iters: u32,
        #[arg(long, default_value = "all", help = "Spot suite: 'all' (16 spots), 'micro' (4 OOP micro-lead spots), or 'stress12'")]
        suite: String,
    },
    #[command(about = "Generate Phase 3B Mode C Flop+Turn ACM-DO distillation dataset (PDRSPD01)")]
    GenSizingPriorData {
        #[arg(long, help = "BeforeChance(Flop) ValueNet (.pdrvn, tag=3, e.g. V15-Gentle)")]
        flop_vnet: PathBuf,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) for realistic Flop/Turn ranges")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, default_value_t = 1200, help = "Number of Flop spots (x2 OOP/IP = 2400 records)")]
        flop_spots: usize,
        #[arg(long, default_value_t = 1200, help = "Number of Turn spots (x2 OOP/IP = 2400 records)")]
        turn_spots: usize,
        #[arg(long, default_value_t = 20261229)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    #[command(about = "Generate Phase 3B v3 Candidate-Scoring Critic dataset (PDRCRD01) with all Mode B + contrastive plans")]
    GenCriticData {
        #[arg(long, help = "BeforeChance(Flop) ValueNet (.pdrvn, tag=3, e.g. V15-Gentle)")]
        flop_vnet: PathBuf,
        #[arg(long, help = "Optional PreflopBlueprint (.pdrpf) for realistic Flop/Turn ranges")]
        preflop_bp: Option<PathBuf>,
        #[arg(long, default_value_t = 1600, help = "Number of Flop spots (x2 OOP/IP)")]
        flop_spots: usize,
        #[arg(long, default_value_t = 1600, help = "Number of Turn spots (x2 OOP/IP)")]
        turn_spots: usize,
        #[arg(long, default_value_t = false, help = "Emit PDRCRD03 (DeepSets + 16-bin profile) dataset")]
        v3: bool,
        #[arg(long, default_value_t = false, help = "100% pure 200BB ChipEV cash spots (no ICM/Rake)")]
        chipev_only: bool,
        #[arg(long, default_value_t = 20261230)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> Result<(), String> {
    let Cli { log_level, command } = Cli::parse();
    match command {
        Command::BuildTree {
            flop,
            config,
            pot,
            effective_stack,
            oop_range,
            ip_range,
            first_player,
            tree_preset,
            print_nodes,
            enumerate_chance,
            chunk_mib,
        } => {
            let config = load_config(&config)?;
            init_logging(log_level.as_deref(), &config)?;
            let spot = resolve_spot_options(
                &config,
                SpotCliOverrides {
                    flop,
                    pot,
                    effective_stack,
                    oop_range,
                    ip_range,
                    first_player,
                },
            )?;
            let tree_options = resolve_tree_options(&config, tree_preset, enumerate_chance)?;
            let request = flop_tree_request(&spot, tree_options.action_abstraction.clone())?;
            log_config(config.source.as_deref(), &spot, &tree_options);
            let tree = build_tree(request.clone(), tree_options.enumerate_chance)?;
            print_tree_report(
                &tree,
                &request,
                chunk_mib
                    .or(config.output.as_ref().and_then(|output| output.chunk_mib))
                    .unwrap_or(256),
                print_nodes
                    .or(config.output.as_ref().and_then(|output| output.print_nodes))
                    .unwrap_or(20),
            );
        }
        Command::SolveFlop {
            flop,
            config,
            pot,
            effective_stack,
            oop_range,
            ip_range,
            first_player,
            tree_preset,
            enumerate_chance,
            iterations,
            threads,
            log_interval,
            exploitability_interval,
            target_exploitability_bb100,
            variant,
            average_strategy,
            dcfr_alpha,
            dcfr_beta,
            dcfr_gamma,
            db,
            db_max_street,
        } => {
            let config = load_config(&config)?;
            init_logging(log_level.as_deref(), &config)?;
            let spot = resolve_spot_options(
                &config,
                SpotCliOverrides {
                    flop,
                    pot,
                    effective_stack,
                    oop_range,
                    ip_range,
                    first_player,
                },
            )?;
            let tree_options = resolve_tree_options(&config, tree_preset, enumerate_chance)?;
            let solver_options = resolve_solver_options(
                &config,
                SolverCliOverrides {
                    iterations,
                    threads,
                    log_interval,
                    exploitability_interval,
                    target_exploitability_bb100,
                    variant,
                    average_strategy,
                    dcfr_alpha,
                    dcfr_beta,
                    dcfr_gamma,
                },
            )?;
            let request = flop_tree_request(&spot, tree_options.action_abstraction.clone())?;
            log_config(config.source.as_deref(), &spot, &tree_options);
            log_solver_config(&solver_options);
            let tree = build_tree(request.clone(), tree_options.enumerate_chance)?;
            log_tree_summary(&tree, &request);
            let solver = solve_flop(
                tree,
                request.oop_range.clone(),
                request.ip_range.clone(),
                solver_options.iterations,
                solver_options.threads,
                solver_options.log_interval,
                solver_options.exploitability_interval,
                solver_options.target_exploitability_bb100,
                RealCfrConfig {
                    iterations: solver_options.iterations,
                    variant: solver_options.variant,
                    average_strategy: solver_options.average_strategy,
                },
            )?;
            if let Some(path) = db {
                let max_street = parse_street(&db_max_street)?;
                export_solution_db(
                    &path,
                    &solver,
                    &request,
                    &solver_options,
                    tree_options.enumerate_chance,
                    max_street,
                )?;
            }
        }
        Command::Viewer {
            flop,
            config,
            pot,
            effective_stack,
            oop_range,
            ip_range,
            first_player,
            tree_preset,
            enumerate_chance,
            iterations,
            threads,
            log_interval,
            exploitability_interval,
            target_exploitability_bb100,
            variant,
            average_strategy,
            dcfr_alpha,
            dcfr_beta,
            dcfr_gamma,
            db,
            host,
            port,
            assets,
        } => {
            let config = load_config(&config)?;
            init_logging(log_level.as_deref(), &config)?;
            if let Some(path) = db {
                let viewer = load_viewer_from_db(&path)?;
                serve_viewer(viewer, host, port, assets)?;
                return Ok(());
            }
            let spot = resolve_spot_options(
                &config,
                SpotCliOverrides {
                    flop,
                    pot,
                    effective_stack,
                    oop_range,
                    ip_range,
                    first_player,
                },
            )?;
            let tree_options = resolve_tree_options(&config, tree_preset, enumerate_chance)?;
            let solver_options = resolve_solver_options(
                &config,
                SolverCliOverrides {
                    iterations,
                    threads,
                    log_interval,
                    exploitability_interval,
                    target_exploitability_bb100,
                    variant,
                    average_strategy,
                    dcfr_alpha,
                    dcfr_beta,
                    dcfr_gamma,
                },
            )?;
            let request = flop_tree_request(&spot, tree_options.action_abstraction.clone())?;
            log_config(config.source.as_deref(), &spot, &tree_options);
            log_solver_config(&solver_options);
            let tree = build_tree(request.clone(), tree_options.enumerate_chance)?;
            log_tree_summary(&tree, &request);
            let viewer = solve_for_viewer(tree, request, &solver_options)?;
            serve_viewer(viewer, host, port, assets)?;
        }
        Command::BoardIsomorphism {
            flop,
            config,
            oop_range,
            ip_range,
            print_turns,
            survey_all_flops,
        } => {
            let config = load_config(&config)?;
            init_logging(log_level.as_deref(), &config)?;
            let spot = resolve_spot_options(
                &config,
                SpotCliOverrides {
                    flop,
                    pot: None,
                    effective_stack: None,
                    oop_range,
                    ip_range,
                    first_player: None,
                },
            )?;
            let oop_range = RangeSpec::from_str(&spot.oop_range)?;
            let ip_range = RangeSpec::from_str(&spot.ip_range)?;
            if survey_all_flops {
                let survey = full_deck_future_board_isomorphism_survey(&oop_range, &ip_range)?;
                println!("flops={}", survey.flops);
                println!(
                    "ordered_turn_river concrete_events_per_flop={} min_representative_events={} max_representative_events={} average_representative_events={:.3} average_eliminated_events={:.3} average_eliminated_fraction={:.6}",
                    survey.ordered_turn_river_concrete_events_per_flop,
                    survey.min_representative_events,
                    survey.max_representative_events,
                    survey.average_representative_events,
                    survey.average_eliminated_events,
                    survey.average_eliminated_fraction
                );
                return Ok(());
            }
            let flop = Board::from_str(&spot.flop)?;
            let report = fixed_flop_future_board_isomorphism(&flop, &oop_range, &ip_range)?;
            println!("board={}", report.flop);
            println!(
                "valid_public_range_suit_permutations={}",
                report.valid_permutations
            );
            println!(
                "turn concrete_events={} classes={} eliminated={} multiplicity_sum={}",
                report.turn.concrete_events,
                report.turn.classes.len(),
                report
                    .turn
                    .concrete_events
                    .saturating_sub(report.turn.classes.len()),
                report
                    .turn
                    .classes
                    .iter()
                    .map(|class| class.multiplicity)
                    .sum::<usize>()
            );
            println!(
                "ordered_turn_river concrete_events={} representative_events={} eliminated={}",
                report.ordered_turn_river_concrete_events,
                report.ordered_turn_river_representative_events,
                report
                    .ordered_turn_river_concrete_events
                    .saturating_sub(report.ordered_turn_river_representative_events)
            );
            let print_turns = print_turns
                .or(config.output.as_ref().and_then(|output| output.print_turns))
                .unwrap_or(8);
            for (index, turn_class) in report.turn.classes.iter().take(print_turns).enumerate() {
                let turn = turn_class
                    .representative
                    .first()
                    .map(ToString::to_string)
                    .unwrap_or_else(|| "-".to_string());
                let river = &report.representative_turn_river_classes[index];
                println!(
                    "turn_class index={} card={} multiplicity={} river_concrete_events={} river_classes={} river_eliminated={}",
                    index,
                    turn,
                    turn_class.multiplicity,
                    river.concrete_events,
                    river.classes.len(),
                    river.concrete_events.saturating_sub(river.classes.len())
                );
            }
        }
        Command::PlanFullGame {
            config,
            sb_range,
            bb_range,
            small_blind,
            big_blind,
            ante,
            sb_stack,
            bb_stack,
            tree_preset,
            chunk_mib,
        } => {
            let config = load_config(&config)?;
            init_logging(log_level.as_deref(), &config)?;
            let tree_options = resolve_tree_options(&config, tree_preset, false)?;
            let spot = config.spot.as_ref();
            let sb_range = RangeSpec::from_str(
                &sb_range
                    .or_else(|| spot.and_then(|spot| spot.ip_range.clone()))
                    .unwrap_or_else(|| "full".to_string()),
            )?;
            let bb_range = RangeSpec::from_str(
                &bb_range
                    .or_else(|| spot.and_then(|spot| spot.oop_range.clone()))
                    .unwrap_or_else(|| "full".to_string()),
            )?;
            let mut full_game = HuFullGameConfig::short_stack_15bb(
                sb_range,
                bb_range,
                tree_options.action_abstraction,
            );
            full_game.small_blind = small_blind;
            full_game.big_blind = big_blind;
            full_game.ante = ante;
            full_game.sb_stack = sb_stack;
            full_game.bb_stack = bb_stack;
            if let Some(chunk_mib) =
                chunk_mib.or(config.output.as_ref().and_then(|output| output.chunk_mib))
            {
                full_game.storage.chunk_target_bytes = chunk_mib as u128 * 1024 * 1024;
            }
            let plan = plan_hu_full_game(&full_game)?;
            print_full_game_plan(&full_game, &plan);
        }
        Command::QuantizeModel {
            input,
            output,
            codec,
        } => {
            agent_cli::run_quantize_model(&input, &output, &codec)?;
        }
        Command::Mcp {
            config,
            db,
            pfvn,
            pfvn_3w,
            flop_vnet,
            mw_flop_vnet,
            flop_critic,
            turn_critic,
            safe_turn_vnet,
            safe_river_vnet,
            threads,
        } => {
            let cfg = pokedr_coach::config::CoachConfig::load_with_overrides(
                config.as_deref(),
                db,
                pfvn,
                pfvn_3w,
                flop_vnet,
                mw_flop_vnet,
                flop_critic,
                turn_critic,
                safe_turn_vnet,
                safe_river_vnet,
                threads,
            )?;
            pokedr_coach::run_mcp_stdio(cfg)?;
        }
        Command::ReviewHh {
            input,
            preset,
            precision,
            max_decisions,
            streets,
            min_pot_bb,
            rake_rate,
            rake_cap_bb,
            no_flop_no_drop,
            hero_name,
            parse_only,
            record,
            json,
            config,
            db,
            pfvn_3w,
            mw_flop_vnet,
            threads,
        } => {
            use std::io::Read;
            let cfg = pokedr_coach::config::CoachConfig::load_with_overrides(
                config.as_deref(),
                db,
                None,
                pfvn_3w,
                None,
                mw_flop_vnet,
                None,
                None,
                None,
                None,
                threads,
            )?;
            let prec = match precision.trim().to_ascii_lowercase().as_str() {
                "fast" => pokedr_coach::spot::Precision::Fast,
                "standard" | "std" => pokedr_coach::spot::Precision::Standard,
                "deep" => pokedr_coach::spot::Precision::Deep,
                other => {
                    return Err(format!(
                        "invalid --precision {other:?} (expected fast, standard, or deep)"
                    ));
                }
            };
            let (text, path) = match input.as_deref() {
                None | Some("-") => {
                    let mut buf = String::new();
                    std::io::stdin()
                        .read_to_string(&mut buf)
                        .map_err(|e| format!("failed to read hand history from stdin: {e}"))?;
                    (Some(buf), None)
                }
                Some(p) => (None, Some(p.to_string())),
            };
            let streets_vec = streets.map(|s| {
                s.split(',')
                    .map(|x| x.trim().to_ascii_lowercase())
                    .filter(|x| !x.is_empty())
                    .collect::<Vec<_>>()
            });
            let req = pokedr_coach::hand_history::ImportHhRequest {
                text,
                path,
                preset,
                custom_payouts: None,
                rake_rate,
                rake_cap_bb,
                no_flop_no_drop,
                hero_name,
                analyze: !parse_only,
                precision: prec,
                max_decisions: Some(max_decisions),
                streets: streets_vec,
                min_pot_bb,
                record_attempts: record,
            };
            pokedr_coach::run_review_hh_cli(cfg, &req, json)?;
        }
        Command::AgentStdio {
            mode,
            seed,
            preflop_bp,
            preflop_vnet,
            turn_vnet,
            flop_vnet,
            safe_turn_vnet,
            safe_river_vnet,
            stack,
            bb_stack,
            sb_ante,
            bb_ante,
            dead_pot,
            rake_rate,
            rake_cap,
            icm_other_stacks,
            icm_payouts,
            fgs_depth,
            tourney_sizing,
            online_size_pruning,
            flop_game_plan,
            turn_game_plan,
            export_range_policy,
        } => {
            agent_cli::run_agent_stdio(
                &mode,
                seed,
                preflop_bp,
                preflop_vnet,
                turn_vnet,
                flop_vnet,
                safe_turn_vnet,
                safe_river_vnet,
                stack,
                bb_stack,
                sb_ante,
                bb_ante,
                dead_pot,
                rake_rate,
                rake_cap,
                icm_other_stacks,
                icm_payouts,
                fgs_depth,
                tourney_sizing,
                online_size_pruning,
                flop_game_plan,
                turn_game_plan,
                export_range_policy,
            )?;
        }
        Command::Arena {
            pairs,
            hero,
            villain,
            seed,
            log_interval,
            preflop_bp,
            preflop_vnet,
            turn_vnet,
            flop_vnet,
            safe_turn_vnet,
            safe_river_vnet,
            villain_preflop_bp,
            villain_preflop_vnet,
            villain_turn_vnet,
            villain_flop_vnet,
            villain_safe_turn_vnet,
            villain_safe_river_vnet,
            flop_game_plan,
            villain_flop_game_plan,
            turn_game_plan,
            villain_turn_game_plan,
            pilot_pairs,
        } => {
            agent_cli::run_duplicate_arena(
                pairs,
                &hero,
                &villain,
                seed,
                log_interval,
                preflop_bp,
                preflop_vnet,
                turn_vnet,
                flop_vnet,
                safe_turn_vnet,
                safe_river_vnet,
                villain_preflop_bp,
                villain_preflop_vnet,
                villain_turn_vnet,
                villain_flop_vnet,
                villain_safe_turn_vnet,
                villain_safe_river_vnet,
                flop_game_plan,
                villain_flop_game_plan,
                turn_game_plan,
                villain_turn_game_plan,
                pilot_pairs,
            )?;
        }
        Command::EvalExploitability {
            mode,
            preflop_bp,
            preflop_vnet,
            turn_vnet,
            flop_vnet,
            safe_turn_vnet,
            safe_river_vnet,
            flop_game_plan,
            turn_game_plan,
        } => {
            agent_cli::run_eval_exploitability(
                &mode,
                preflop_bp,
                preflop_vnet,
                turn_vnet,
                flop_vnet,
                safe_turn_vnet,
                safe_river_vnet,
                flop_game_plan,
                turn_game_plan,
            )?;
        }
        Command::EvalLbr {
            mode,
            lbr_mode,
            lbr_estimator,
            turn_runouts,
            river_runouts,
            fixed_iters,
            pairs,
            seed,
            log_interval,
            preflop_bp,
            preflop_vnet,
            turn_vnet,
            flop_vnet,
            safe_turn_vnet,
            safe_river_vnet,
            flop_game_plan,
            turn_game_plan,
            sizing_prior,
            turn_sizing_prior,
            dump_hard_pbs,
            hard_pbs_min_gain_bb,
        } => {
            agent_cli::run_eval_lbr(
                &mode,
                &lbr_mode,
                &lbr_estimator,
                turn_runouts,
                river_runouts,
                fixed_iters.as_deref(),
                pairs,
                seed,
                log_interval,
                preflop_bp,
                preflop_vnet,
                turn_vnet,
                flop_vnet,
                safe_turn_vnet,
                safe_river_vnet,
                flop_game_plan,
                turn_game_plan,
                sizing_prior,
                turn_sizing_prior,
                dump_hard_pbs,
                hard_pbs_min_gain_bb,
            )?;
        }
        Command::EvalFlopOracle {
            flop_vnet,
            compare_flop_vnet,
            extra_models,
            suite,
            cache,
            max_combos,
            oracle_iters,
            agent_iters,
        } => {
            agent_cli::run_eval_flop_oracle(
                flop_vnet,
                compare_flop_vnet,
                extra_models,
                suite,
                cache,
                max_combos,
                oracle_iters,
                agent_iters,
            )?;
        }
        Command::BenchVnet {
            dataset,
            models,
            max_samples,
            tail,
        } => {
            agent_cli::run_bench_vnet(dataset, models, max_samples, tail)?;
        }
        Command::GenerateExactFlop {
            trees,
            iterations,
            seed,
            max_combos,
            min_reach_frac,
            selfplay_pbs,
            selfplay_frac,
            preflop_bp,
            sobolev_tree,
            sizing_prior,
            out_root,
            out_end,
            log_interval,
        } => {
            agent_cli::run_generate_exact_flop(
                trees,
                iterations,
                seed,
                max_combos,
                min_reach_frac,
                selfplay_pbs,
                selfplay_frac,
                preflop_bp,
                sobolev_tree,
                sizing_prior,
                out_root,
                out_end,
                log_interval,
            )?;
        }
        Command::GenerateTourneyDataset {
            trees,
            iterations,
            seed,
            max_combos,
            min_reach_frac,
            max_nash_conv_pot,
            selfplay_pbs,
            hard_pbs,
            hard_pbs_frac,
            paired_contrast,
            preflop_vnet,
            flop_end_vnet,
            sizing_prior,
            out,
            out_curve,
            log_interval,
        } => {
            agent_cli::run_generate_tourney_dataset(
                trees,
                iterations,
                seed,
                max_combos,
                min_reach_frac,
                max_nash_conv_pot,
                selfplay_pbs,
                hard_pbs,
                hard_pbs_frac,
                paired_contrast,
                preflop_vnet,
                flop_end_vnet,
                sizing_prior,
                out,
                out_curve,
                log_interval,
            )?;
        }
        Command::EvalTourney {
            v15_vnet,
            v14_vnet,
            compare_v15,
            sizing_prior,
            turn_sizing_prior,
            preflop_vnet,
            layers,
            oracle_iters,
            agent_iters,
            pairs,
            sng_triplets,
            lbr_hands,
            seed,
        } => {
            agent_cli::run_eval_tourney(
                v15_vnet,
                v14_vnet,
                compare_v15,
                sizing_prior,
                turn_sizing_prior,
                preflop_vnet,
                layers,
                oracle_iters,
                agent_iters,
                pairs,
                sng_triplets,
                lbr_hands,
                seed,
            )?;
        }
        Command::AivatAudit {
            jsonl,
            preflop_bp,
            river_vnet,
            turn_vnet,
            flop_vnet,
            folds,
            vnet_combos,
            river_vnet_samples,
            turn_vnet_samples,
            flop_vnet_samples,
            river_solver_samples,
            river_solver_min_pot,
            river_solver_combos,
            river_solver_iters,
            top_residuals,
        } => {
            aivat_audit::run_aivat_audit(aivat_audit::AivatAuditConfig {
                jsonl_paths: jsonl,
                preflop_bp,
                river_vnet,
                turn_vnet,
                flop_vnet,
                folds,
                vnet_combos,
                river_vnet_samples,
                turn_vnet_samples,
                flop_vnet_samples,
                river_solver_samples,
                river_solver_min_pot,
                river_solver_combos,
                river_solver_iters,
                top_residuals,
            })?;
        }
        Command::RangeAivatAudit {
            jsonl,
            preflop_bp,
            river_vnet,
            turn_root_vnet,
            turn_end_vnet,
            flop_vnet,
            folds,
            top_residuals,
        } => {
            range_aivat::run_range_aivat_audit(range_aivat::RangeAivatConfig {
                jsonl_paths: jsonl,
                preflop_bp,
                river_vnet,
                turn_root_vnet,
                turn_end_vnet,
                flop_vnet,
                folds,
                top_residuals,
            })?;
        }
        Command::DupAivatAudit {
            jsonl,
            preflop_bp,
            river_vnet,
            turn_root_vnet,
            turn_end_vnet,
            flop_vnet,
            folds,
            top_residuals,
        } => {
            range_aivat::run_dup_aivat_audit(range_aivat::RangeAivatConfig {
                jsonl_paths: jsonl,
                preflop_bp,
                river_vnet,
                turn_root_vnet,
                turn_end_vnet,
                flop_vnet,
                folds,
                top_residuals,
            })?;
        }
        Command::DupAivatBench {
            pairs,
            threads,
            mode,
            opp_mode,
            seed,
            out,
            preflop_bp,
            preflop_vnet,
            turn_vnet,
            flop_vnet,
            safe_turn_vnet,
            safe_river_vnet,
            flop_game_plan,
            turn_game_plan,
            hero_iters,
            opp_iters,
            max_combos,
            folds,
        } => {
            range_aivat::run_dup_aivat_bench(
                pairs,
                threads,
                &mode,
                &opp_mode,
                seed,
                out,
                preflop_bp,
                preflop_vnet,
                turn_vnet,
                flop_vnet,
                safe_turn_vnet,
                safe_river_vnet,
                flop_game_plan,
                turn_game_plan,
                hero_iters,
                opp_iters,
                max_combos,
                folds,
            )?;
        }
        Command::RangeAivatBench {
            hands,
            threads,
            mode,
            villain,
            seed,
            out,
            preflop_bp,
            preflop_vnet,
            turn_vnet,
            flop_vnet,
            safe_turn_vnet,
            safe_river_vnet,
            flop_game_plan,
            turn_game_plan,
            fast_iters,
            max_combos,
            folds,
        } => {
            range_aivat::run_range_aivat_bench(
                hands,
                threads,
                &mode,
                &villain,
                seed,
                out,
                preflop_bp,
                preflop_vnet,
                turn_vnet,
                flop_vnet,
                safe_turn_vnet,
                safe_river_vnet,
                flop_game_plan,
                turn_game_plan,
                fast_iters,
                max_combos,
                folds,
            )?;
        }
        Command::BenchFlopGameplan {
            flop_vnet,
            sizing_prior,
            suite,
            max_combos,
            oracle_iters,
            budget_ms,
            kappa_leaf,
            scout_iters,
        } => {
            agent_cli::run_bench_flop_gameplan(
                flop_vnet,
                sizing_prior,
                suite,
                max_combos,
                oracle_iters,
                budget_ms,
                kappa_leaf,
                scout_iters,
            )?;
        }
        Command::SolvePreflopGto {
            flop_root_vnet,
            preflop_vnet,
            out,
            iterations,
            flop_batch,
            log_interval,
            stack,
            sb_ante,
            bb_ante,
            dead_pot,
        } => {
            agent_cli::run_solve_preflop_gto(
                flop_root_vnet,
                preflop_vnet,
                out,
                iterations,
                flop_batch,
                log_interval,
                stack,
                sb_ante,
                bb_ante,
                dead_pot,
            )?;
        }
        Command::DiffPreflopBp { base, new, top } => {
            let base_bp = pokedr_agent::PreflopBlueprint::load_file(&base)?;
            let new_bp = pokedr_agent::PreflopBlueprint::load_file(&new)?;
            let base_lbl = base
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("base");
            let new_lbl = new
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("new");
            pokedr_agent::print_preflop_blueprint_diff(&base_bp, &new_bp, base_lbl, new_lbl, top)?;
        }
        Command::SolveIcmPreflop {
            stacks,
            payouts,
            sb,
            bb,
            ante,
            bb_ante,
            iterations,
            boards,
            max_allin,
            seed,
            min_reach,
        } => {
            agent_cli::run_solve_icm_preflop(
                &stacks,
                &payouts,
                sb,
                bb,
                ante,
                bb_ante,
                iterations,
                boards,
                max_allin,
                seed,
                min_reach,
            )?;
        }
        Command::SolveMttPreflop {
            stacks,
            payouts,
            preflop_vnet,
            sb,
            bb,
            ante,
            bb_ante,
            fgs_depth,
            iterations,
            min_reach,
            small_3bet_mult,
            max_flop_players,
            preflop_3way_vnet,
        } => {
            agent_cli::run_solve_mtt_preflop(
                &stacks,
                &payouts,
                &preflop_vnet,
                preflop_3way_vnet.as_deref(),
                sb,
                bb,
                ante,
                bb_ante,
                fgs_depth,
                iterations,
                min_reach,
                small_3bet_mult,
                max_flop_players,
            )?;
        }
        Command::GenMwFlopEndData {
            samples,
            seed,
            k_turns,
            iters,
            max_combos,
            out,
            out_tc3,
        } => {
            agent_cli::run_gen_mw_flop_end_data(
                samples, seed, k_turns, iters, max_combos, &out, &out_tc3,
            )?;
        }
        Command::VerifyMwFlopEnd {
            model,
            data,
            tc3,
            parity_dump,
        } => {
            agent_cli::run_verify_mw_flop_end(&model, &data, &tc3, parity_dump.as_deref())?;
        }
        Command::GenPreflopPolicyData {
            pfvn,
            pfvn_3w,
            spots,
            seed,
            max_iters,
            target_exp,
            min_reach,
            out,
        } => {
            agent_cli::run_gen_preflop_policy_data(
                &pfvn,
                &pfvn_3w,
                spots,
                seed,
                max_iters,
                target_exp,
                min_reach,
                &out,
            )?;
        }
        Command::VerifyPreflopPolicy {
            model,
            pfvn,
            pfvn_3w,
            eval_spots,
            seed,
            parity_dump,
        } => {
            agent_cli::run_verify_preflop_policy(
                &model,
                &pfvn,
                &pfvn_3w,
                eval_spots,
                seed,
                parity_dump.as_deref(),
            )?;
        }
        Command::BuildPreflopPack {
            pfvn,
            pfvn_3w,
            out,
            iterations,
            target_exp,
            shard_index,
            num_shards,
            merge_inputs,
        } => {
            agent_cli::run_build_preflop_pack(
                &pfvn,
                &pfvn_3w,
                &out,
                iterations,
                target_exp,
                shard_index,
                num_shards,
                &merge_inputs,
            )?;
        }
        Command::GenMwPreflopData {
            v161,
            mw_flop_end,
            samples,
            seed,
            k_flops,
            flop_iters,
            exact_oracle,
            oracle_k_turns,
            out,
            out_tc3,
        } => {
            agent_cli::run_gen_mw_preflop_data(
                &v161,
                &mw_flop_end,
                samples,
                seed,
                k_flops,
                flop_iters,
                exact_oracle,
                oracle_k_turns,
                &out,
                &out_tc3,
            )?;
        }
        Command::VerifyMwPreflop {
            model,
            data,
            tc3,
            parity_dump,
        } => {
            agent_cli::run_verify_mw_preflop(&model, &data, &tc3, parity_dump.as_deref())?;
        }
        Command::BenchMttPreflop3Way {
            preflop_vnet,
            preflop_3way_vnet,
            iterations,
        } => {
            agent_cli::run_bench_mtt_preflop_3way(&preflop_vnet, &preflop_3way_vnet, iterations)?;
        }
        Command::GenPreflopAvgDataset {
            flop_root_vnet,
            preflop_bp,
            mtt_seed_pfvn,
            samples,
            seed,
            icm_regimes,
            out,
            log_interval,
        } => {
            agent_cli::run_gen_preflop_avg_dataset(
                flop_root_vnet,
                preflop_bp,
                mtt_seed_pfvn,
                samples,
                seed,
                icm_regimes,
                out,
                log_interval,
            )?;
        }
        Command::CollectSelfplayPbs {
            hands,
            seed,
            explore_eps,
            size_jitter,
            mode,
            preflop_bp,
            turn_vnet,
            flop_vnet,
            sizing_prior,
            out_dir,
            log_interval,
        } => {
            agent_cli::run_collect_selfplay_pbs(
                hands,
                seed,
                explore_eps,
                size_jitter,
                &mode,
                preflop_bp,
                turn_vnet,
                flop_vnet,
                sizing_prior,
                out_dir,
                log_interval,
            )?;
        }
        Command::SolvePreflop {
            iterations,
            boards,
            seed,
            out,
        } => {
            agent_cli::run_solve_preflop(iterations, boards, seed, out)?;
        }
        Command::EnrichDataset {
            dataset,
            out,
            log_interval,
        } => {
            agent_cli::run_enrich_dataset(dataset, out, log_interval)?;
        }
        Command::GenerateDataset {
            street,
            samples,
            iterations,
            seed,
            max_combos,
            turn_vnet,
            selfplay_pbs,
            selfplay_frac,
            sobolev_tree,
            sizing_prior,
            harvest_end_out,
            min_harvest_reach,
            out,
            log_interval,
        } => {
            agent_cli::run_generate_dataset(
                &street,
                samples,
                iterations,
                seed,
                max_combos,
                turn_vnet,
                selfplay_pbs,
                selfplay_frac,
                sobolev_tree,
                sizing_prior,
                harvest_end_out,
                min_harvest_reach,
                out,
                log_interval,
            )?;
        }
        Command::GenFlopSizingDataset {
            flop_vnet,
            preflop_bp,
            spots,
            iterations,
            max_combos,
            seed,
            out,
        } => {
            agent_cli::run_gen_flop_sizing_dataset(
                flop_vnet,
                preflop_bp,
                spots,
                iterations,
                max_combos,
                seed,
                out,
            )?;
        }
        Command::BenchAcmDo {
            budgets_ms,
            max_raises,
        } => {
            let budgets: Vec<u64> = budgets_ms
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    s.trim()
                        .parse::<u64>()
                        .map_err(|e| format!("invalid budget_ms '{s}': {e}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            pokedr_core::acm_do::run_acm_do_continuum_benchmark(&budgets, max_raises)?;
        }
        Command::BenchAcmDoTurn {
            budgets_ms,
            max_raises,
        } => {
            let budgets: Vec<u64> = budgets_ms
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    s.trim()
                        .parse::<u64>()
                        .map_err(|e| format!("invalid budget_ms '{s}': {e}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            pokedr_core::acm_do_turn::run_acm_do_turn_continuum_benchmark(&budgets, max_raises)?;
        }
        Command::BenchAcmDoTurnVnet {
            turn_vnet,
            lambdas,
            max_raises,
        } => {
            let lam_vec: Vec<f32> = lambdas
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    s.trim()
                        .parse::<f32>()
                        .map_err(|e| format!("invalid lambda '{s}': {e}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let eval = pokedr_agent::load_leaf_evaluator(&turn_vnet)?;
            pokedr_core::acm_do_leaf::run_acm_do_turn_vnet_kill5_benchmark(
                eval, &lam_vec, max_raises,
            )?;
        }
        Command::BenchTurnGameplan {
            turn_vnet,
            sizing_prior,
            pass2_iters,
            budget_ms,
            scout_k,
            scout_iters,
            suite,
        } => {
            let eval = match turn_vnet {
                Some(p) => Some(pokedr_agent::load_leaf_evaluator(&p)?),
                None => None,
            };
            let sp = match sizing_prior {
                Some(p) => Some(std::sync::Arc::new(
                    pokedr_agent::AcmSizingPriorNet::load_file(&p)?,
                )),
                None => None,
            };
            pokedr_agent::turn_game_plan::run_bench_turn_gameplan_with_prior(
                eval,
                sp,
                pass2_iters,
                budget_ms,
                scout_k,
                scout_iters,
                &suite,
            )?;
        }
        Command::GenSizingPriorData {
            flop_vnet,
            preflop_bp,
            flop_spots,
            turn_spots,
            seed,
            out,
        } => {
            let (eval, tag) = pokedr_agent::load_leaf_evaluator_with_tag(&flop_vnet)?;
            if tag != 3 {
                return Err(format!(
                    "gen-sizing-prior-data requires BeforeChance(Flop) ValueNet (tag=3), got tag={tag}"
                ));
            }
            let bp = match preflop_bp {
                Some(p) => Some(std::sync::Arc::new(pokedr_agent::PreflopBlueprint::load_file(&p)?)),
                None => None,
            };
            pokedr_agent::generate_sizing_prior_dataset(
                eval,
                bp,
                flop_spots,
                turn_spots,
                seed,
                out,
            )?;
        }
        Command::GenCriticData {
            flop_vnet,
            preflop_bp,
            flop_spots,
            turn_spots,
            v3,
            chipev_only,
            seed,
            out,
        } => {
            let (eval, tag) = pokedr_agent::load_leaf_evaluator_with_tag(&flop_vnet)?;
            if tag != 3 {
                return Err(format!(
                    "gen-critic-data requires BeforeChance(Flop) ValueNet (tag=3), got tag={tag}"
                ));
            }
            let bp = match preflop_bp {
                Some(p) => Some(std::sync::Arc::new(
                    pokedr_agent::PreflopBlueprint::load_file(&p)?,
                )),
                None => None,
            };
            if v3 {
                pokedr_agent::generate_plan_critic_v3_dataset(
                    eval,
                    bp,
                    flop_spots,
                    turn_spots,
                    chipev_only,
                    seed,
                    out,
                )?;
            } else {
                pokedr_agent::generate_plan_critic_dataset(
                    eval,
                    bp,
                    flop_spots,
                    turn_spots,
                    seed,
                    out,
                )?;
            }
        }
    }
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
struct CliConfig {
    #[serde(skip)]
    source: Option<String>,
    #[serde(default)]
    spot: Option<SpotConfig>,
    #[serde(default)]
    tree: Option<TreeConfig>,
    #[serde(default)]
    solver: Option<SolverConfig>,
    #[serde(default)]
    output: Option<OutputConfig>,
    #[serde(default)]
    logging: Option<LoggingConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct SpotConfig {
    flop: Option<String>,
    pot: Option<u32>,
    effective_stack: Option<u32>,
    oop_range: Option<String>,
    ip_range: Option<String>,
    first_player: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct TreeConfig {
    preset: Option<String>,
    tree_preset: Option<String>,
    enumerate_chance: Option<bool>,
    min_bet: Option<u32>,
    flop_first_bets: Option<Vec<String>>,
    flop_donk_bets: Option<Vec<String>>,
    turn_first_bets: Option<Vec<String>>,
    turn_donk_bets: Option<Vec<String>>,
    river_first_bets: Option<Vec<String>>,
    river_donk_bets: Option<Vec<String>>,
    raise_multiplier: Option<f32>,
    raise_sizes: Option<Vec<String>>,
    max_raises_per_street: Option<u8>,
    shove_spr_threshold: Option<f32>,
    shove_commit_fraction: Option<f32>,
    add_all_in_threshold: Option<f32>,
    force_all_in_threshold: Option<f32>,
    merging_threshold: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
struct SolverConfig {
    iterations: Option<u32>,
    threads: Option<usize>,
    log_interval: Option<u32>,
    exploitability_interval: Option<u32>,
    target_exploitability_bb100: Option<f32>,
    variant: Option<String>,
    average_strategy: Option<String>,
    dcfr_alpha: Option<f32>,
    dcfr_beta: Option<f32>,
    dcfr_gamma: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
struct OutputConfig {
    print_nodes: Option<usize>,
    print_turns: Option<usize>,
    chunk_mib: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct LoggingConfig {
    level: Option<String>,
}

impl CliConfig {
    fn merge(&mut self, other: CliConfig) {
        merge_option_struct(&mut self.spot, other.spot, SpotConfig::merge);
        merge_option_struct(&mut self.tree, other.tree, TreeConfig::merge);
        merge_option_struct(&mut self.solver, other.solver, SolverConfig::merge);
        merge_option_struct(&mut self.output, other.output, OutputConfig::merge);
        merge_option_struct(&mut self.logging, other.logging, LoggingConfig::merge);
    }
}

impl SpotConfig {
    fn merge(&mut self, other: Self) {
        merge_option(&mut self.flop, other.flop);
        merge_option(&mut self.pot, other.pot);
        merge_option(&mut self.effective_stack, other.effective_stack);
        merge_option(&mut self.oop_range, other.oop_range);
        merge_option(&mut self.ip_range, other.ip_range);
        merge_option(&mut self.first_player, other.first_player);
    }
}

impl TreeConfig {
    fn merge(&mut self, other: Self) {
        merge_option(&mut self.preset, other.preset);
        merge_option(&mut self.tree_preset, other.tree_preset);
        merge_option(&mut self.enumerate_chance, other.enumerate_chance);
        merge_option(&mut self.min_bet, other.min_bet);
        merge_option(&mut self.flop_first_bets, other.flop_first_bets);
        merge_option(&mut self.flop_donk_bets, other.flop_donk_bets);
        merge_option(&mut self.turn_first_bets, other.turn_first_bets);
        merge_option(&mut self.turn_donk_bets, other.turn_donk_bets);
        merge_option(&mut self.river_first_bets, other.river_first_bets);
        merge_option(&mut self.river_donk_bets, other.river_donk_bets);
        merge_option(&mut self.raise_multiplier, other.raise_multiplier);
        merge_option(&mut self.raise_sizes, other.raise_sizes);
        merge_option(&mut self.max_raises_per_street, other.max_raises_per_street);
        merge_option(&mut self.shove_spr_threshold, other.shove_spr_threshold);
        merge_option(&mut self.shove_commit_fraction, other.shove_commit_fraction);
        merge_option(&mut self.add_all_in_threshold, other.add_all_in_threshold);
        merge_option(
            &mut self.force_all_in_threshold,
            other.force_all_in_threshold,
        );
        merge_option(&mut self.merging_threshold, other.merging_threshold);
    }
}

impl SolverConfig {
    fn merge(&mut self, other: Self) {
        merge_option(&mut self.iterations, other.iterations);
        merge_option(&mut self.threads, other.threads);
        merge_option(&mut self.log_interval, other.log_interval);
        merge_option(
            &mut self.exploitability_interval,
            other.exploitability_interval,
        );
        merge_option(
            &mut self.target_exploitability_bb100,
            other.target_exploitability_bb100,
        );
        merge_option(&mut self.variant, other.variant);
        merge_option(&mut self.average_strategy, other.average_strategy);
        merge_option(&mut self.dcfr_alpha, other.dcfr_alpha);
        merge_option(&mut self.dcfr_beta, other.dcfr_beta);
        merge_option(&mut self.dcfr_gamma, other.dcfr_gamma);
    }
}

impl OutputConfig {
    fn merge(&mut self, other: Self) {
        merge_option(&mut self.print_nodes, other.print_nodes);
        merge_option(&mut self.print_turns, other.print_turns);
        merge_option(&mut self.chunk_mib, other.chunk_mib);
    }
}

impl LoggingConfig {
    fn merge(&mut self, other: Self) {
        merge_option(&mut self.level, other.level);
    }
}

fn merge_option<T>(base: &mut Option<T>, override_value: Option<T>) {
    if override_value.is_some() {
        *base = override_value;
    }
}

fn merge_option_struct<T>(
    base: &mut Option<T>,
    override_value: Option<T>,
    merge: impl FnOnce(&mut T, T),
) {
    if let Some(override_value) = override_value {
        if let Some(base) = base {
            merge(base, override_value);
        } else {
            *base = Some(override_value);
        }
    }
}

#[derive(Debug)]
struct SpotCliOverrides {
    flop: Option<String>,
    pot: Option<u32>,
    effective_stack: Option<u32>,
    oop_range: Option<String>,
    ip_range: Option<String>,
    first_player: Option<String>,
}

#[derive(Debug)]
struct SolverCliOverrides {
    iterations: Option<u32>,
    threads: Option<usize>,
    log_interval: Option<u32>,
    exploitability_interval: Option<u32>,
    target_exploitability_bb100: Option<f32>,
    variant: Option<String>,
    average_strategy: Option<String>,
    dcfr_alpha: Option<f32>,
    dcfr_beta: Option<f32>,
    dcfr_gamma: Option<f32>,
}

#[derive(Debug)]
struct SpotOptions {
    flop: String,
    pot: u32,
    effective_stack: u32,
    oop_range: String,
    ip_range: String,
    first_player: String,
}

#[derive(Debug)]
struct TreeOptions {
    tree_preset: String,
    enumerate_chance: bool,
    action_abstraction: ActionAbstraction,
}

#[derive(Debug, Clone)]
struct SolverOptions {
    iterations: u32,
    threads: usize,
    log_interval: u32,
    exploitability_interval: u32,
    target_exploitability_bb100: Option<f32>,
    variant: RealCfrVariant,
    average_strategy: RealCfrAverageStrategy,
}

fn load_config(paths: &[PathBuf]) -> Result<CliConfig, String> {
    if paths.is_empty() {
        return Ok(CliConfig::default());
    }
    let mut merged = CliConfig::default();
    let mut sources = Vec::with_capacity(paths.len());
    for path in paths {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("failed to read config {}: {error}", path.display()))?;
        let config: CliConfig = toml::from_str(&text)
            .map_err(|error| format!("failed to parse config {}: {error}", path.display()))?;
        sources.push(path.display().to_string());
        merged.merge(config);
    }
    merged.source = Some(sources.join(","));
    Ok(merged)
}

fn init_logging(cli_level: Option<&str>, config: &CliConfig) -> Result<(), String> {
    let level = cli_level
        .or_else(|| {
            config
                .logging
                .as_ref()
                .and_then(|logging| logging.level.as_deref())
        })
        .unwrap_or("info");
    let level = tracing::Level::from_str(level).map_err(|_| {
        format!("invalid log level {level:?}; expected error, warn, info, debug, or trace")
    })?;
    tracing_subscriber::fmt()
        .with_max_level(level)
        .with_target(false)
        .without_time()
        .compact()
        .try_init()
        .map_err(|error| format!("failed to initialize tracing subscriber: {error}"))
}

fn resolve_spot_options(config: &CliConfig, cli: SpotCliOverrides) -> Result<SpotOptions, String> {
    let spot = config.spot.as_ref();
    let flop = cli
        .flop
        .or_else(|| spot.and_then(|spot| spot.flop.clone()))
        .ok_or_else(|| {
            "missing flop; pass it as an argument or set spot.flop in config".to_string()
        })?;
    Ok(SpotOptions {
        flop,
        pot: cli
            .pot
            .or_else(|| spot.and_then(|spot| spot.pot))
            .unwrap_or(650),
        effective_stack: cli
            .effective_stack
            .or_else(|| spot.and_then(|spot| spot.effective_stack))
            .unwrap_or(9700),
        oop_range: cli
            .oop_range
            .or_else(|| spot.and_then(|spot| spot.oop_range.clone()))
            .unwrap_or_else(|| "full".to_string()),
        ip_range: cli
            .ip_range
            .or_else(|| spot.and_then(|spot| spot.ip_range.clone()))
            .unwrap_or_else(|| "full".to_string()),
        first_player: cli
            .first_player
            .or_else(|| spot.and_then(|spot| spot.first_player.clone()))
            .unwrap_or_else(|| "oop".to_string()),
    })
}

fn resolve_tree_options(
    config: &CliConfig,
    cli_tree_preset: Option<String>,
    cli_enumerate_chance: bool,
) -> Result<TreeOptions, String> {
    let tree = config.tree.as_ref();
    let tree_preset = cli_tree_preset
        .or_else(|| tree.and_then(|tree| tree.tree_preset.clone()))
        .or_else(|| tree.and_then(|tree| tree.preset.clone()))
        .unwrap_or_else(|| "conservative".to_string());
    let mut action_abstraction = parse_tree_preset(&tree_preset)?;
    if let Some(tree) = tree {
        apply_tree_config_overrides(&mut action_abstraction, tree)?;
    }
    Ok(TreeOptions {
        tree_preset,
        enumerate_chance: cli_enumerate_chance
            || tree.and_then(|tree| tree.enumerate_chance).unwrap_or(false),
        action_abstraction,
    })
}

fn resolve_solver_options(
    config: &CliConfig,
    cli: SolverCliOverrides,
) -> Result<SolverOptions, String> {
    let solver = config.solver.as_ref();
    let iterations = cli
        .iterations
        .or_else(|| solver.and_then(|solver| solver.iterations))
        .unwrap_or(1);
    let threads = cli
        .threads
        .or_else(|| solver.and_then(|solver| solver.threads))
        .map(resolve_thread_count)
        .unwrap_or_else(default_thread_count);
    let log_interval = cli
        .log_interval
        .or_else(|| solver.and_then(|solver| solver.log_interval))
        .unwrap_or(1);
    let exploitability_interval = cli
        .exploitability_interval
        .or_else(|| solver.and_then(|solver| solver.exploitability_interval))
        .unwrap_or(0);
    let target_exploitability_bb100 = cli
        .target_exploitability_bb100
        .or_else(|| solver.and_then(|solver| solver.target_exploitability_bb100));
    let variant = cli
        .variant
        .or_else(|| solver.and_then(|solver| solver.variant.clone()))
        .unwrap_or_else(|| "dcfr-plus".to_string());
    let average_strategy = cli
        .average_strategy
        .or_else(|| solver.and_then(|solver| solver.average_strategy.clone()))
        .unwrap_or_else(|| "reach-weighted".to_string());
    let dcfr_alpha = cli
        .dcfr_alpha
        .or_else(|| solver.and_then(|solver| solver.dcfr_alpha))
        .unwrap_or(1.5);
    let dcfr_beta = cli
        .dcfr_beta
        .or_else(|| solver.and_then(|solver| solver.dcfr_beta))
        .unwrap_or(0.0);
    let dcfr_gamma = cli
        .dcfr_gamma
        .or_else(|| solver.and_then(|solver| solver.dcfr_gamma))
        .unwrap_or(2.0);
    Ok(SolverOptions {
        iterations,
        threads,
        log_interval,
        exploitability_interval,
        target_exploitability_bb100,
        variant: parse_cfr_variant(&variant, dcfr_alpha, dcfr_beta, dcfr_gamma)?,
        average_strategy: parse_average_strategy(&average_strategy)?,
    })
}

fn resolve_thread_count(threads: usize) -> usize {
    if threads == 0 {
        default_thread_count()
    } else {
        threads
    }
}

fn default_thread_count() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
}

fn log_config(source: Option<&str>, spot: &SpotOptions, tree: &TreeOptions) {
    info!(
        config = source.unwrap_or("<cli-only>"),
        flop = %spot.flop,
        pot_bb = spot.pot as f32 / 100.0,
        effective_stack_bb = spot.effective_stack as f32 / 100.0,
        first_player = %spot.first_player,
        oop_range = %spot.oop_range,
        ip_range = %spot.ip_range,
        tree_preset = %tree.tree_preset,
        enumerate_chance = tree.enumerate_chance,
        min_bet_bb = tree.action_abstraction.min_bet as f32 / 100.0,
        max_raises_per_street = tree.action_abstraction.raise.max_raises_per_street,
        "solver_input"
    );
}

fn log_solver_config(options: &SolverOptions) {
    info!(
        iterations = options.iterations,
        threads = options.threads,
        log_interval = options.log_interval,
        exploitability_interval = options.exploitability_interval,
        target_exploitability_bb100 = options.target_exploitability_bb100,
        variant = %format_cfr_variant(options.variant),
        average_strategy = format_average_strategy(options.average_strategy),
        "solver_config"
    );
}

fn log_tree_summary(tree: &PublicTree, request: &FlopTreeRequest) {
    let stats = tree.stats();
    let estimate = estimate_tree_work(
        tree,
        request.oop_range.combos().len(),
        request.ip_range.combos().len(),
    );
    info!(
        nodes = stats.nodes,
        decisions = stats.decisions,
        chances = stats.chances,
        terminals = stats.terminals,
        max_depth = stats.max_depth,
        private_infosets = estimate.private_infosets,
        action_slots = estimate.action_slots,
        terminal_pair_visits = estimate.terminal_pair_visits,
        memory_regret_strategy_f32_mb = estimate.memory_regret_strategy_f32_mb,
        "tree_summary"
    );
}

#[allow(clippy::too_many_arguments)]
fn solve_flop(
    tree: PublicTree,
    oop_range: RangeSpec,
    ip_range: RangeSpec,
    iterations: u32,
    threads: usize,
    log_interval: u32,
    exploitability_interval: u32,
    target_exploitability_bb100: Option<f32>,
    config: RealCfrConfig,
) -> Result<NodeLocalCfrSolver, String> {
    info!(
        flop = %tree.spot.board,
        variant = %format_cfr_variant(config.variant),
        average_strategy = format_average_strategy(config.average_strategy),
        iterations,
        threads,
        "node_cfr_start"
    );
    let started = Instant::now();
    let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range)?;
    let interval = if exploitability_interval > 0 {
        exploitability_interval
    } else if target_exploitability_bb100.is_some() {
        log_interval.max(16)
    } else {
        0
    };
    let mut completed = 0u32;
    let mut summary = solver.summary();
    while completed < iterations {
        let remaining = iterations - completed;
        let chunk = if interval > 0 {
            remaining.min(interval)
        } else {
            remaining
        };
        let chunk_start = completed;
        summary = solver.run_with_progress(
            RealCfrConfig {
                iterations: chunk,
                ..config
            },
            |progress| {
                let global_iteration = chunk_start + progress.iteration;
                if log_interval > 0
                    && (global_iteration == 1
                        || global_iteration == iterations
                        || global_iteration % log_interval == 0)
                {
                    info!(
                        iteration = global_iteration,
                        terminal_evals = progress.terminal_evals,
                        iteration_ms = progress.elapsed_ms,
                        oop_pass_value = progress.oop_update_pass_value,
                        ip_pass_value = progress.ip_update_pass_value,
                        "node_cfr_progress"
                    );
                }
            },
        )?;
        completed = summary.iterations;
        if interval > 0 {
            let exploitability = solver.exploitability(threads)?;
            info!(
                iteration = completed,
                profile_oop = exploitability.profile_oop_value,
                profile_ip = exploitability.profile_ip_value,
                zero_sum_delta = exploitability.profile_oop_value + exploitability.profile_ip_value,
                oop_br = exploitability.oop_best_response_value,
                ip_br = exploitability.ip_best_response_value,
                oop_gain = exploitability.oop_gain,
                ip_gain = exploitability.ip_gain,
                nash_conv_chips = exploitability.nash_conv_chips,
                exploitability_chips = exploitability.exploitability_chips,
                exploitability_bb_per_100 = exploitability.exploitability_bb_per_100,
                "node_cfr_exploitability"
            );
            if target_exploitability_bb100
                .is_some_and(|target| exploitability.exploitability_bb_per_100 <= target)
            {
                break;
            }
        }
    }
    info!(
        iterations = summary.iterations,
        states = summary.states,
        decision_states = summary.decision_states,
        action_slots = summary.action_slots,
        terminal_evals = summary.terminal_evals,
        elapsed_ms = summary.elapsed_ms,
        oop_pass_value = summary.oop_update_pass_value,
        ip_pass_value = summary.ip_update_pass_value,
        "node_cfr_summary"
    );
    if summary.terminal_calls > 0 {
        info!(
            scratch_allocations = summary.scratch_allocations,
            terminal_calls = summary.terminal_calls,
            terminal_ms = ns_to_ms(summary.terminal_ns),
            fold_calls = summary.fold_calls,
            fold_ms = ns_to_ms(summary.fold_ns),
            showdown_calls = summary.showdown_calls,
            showdown_ms = ns_to_ms(summary.showdown_ns),
            showdown_only_calls = summary.showdown_only_calls,
            showdown_only_ms = ns_to_ms(summary.showdown_only_ns),
            allin_calls = summary.allin_calls,
            allin_ms = ns_to_ms(summary.allin_ns),
            allin_flop_calls = summary.allin_flop_calls,
            allin_flop_ms = ns_to_ms(summary.allin_flop_ns),
            allin_turn_calls = summary.allin_turn_calls,
            allin_turn_ms = ns_to_ms(summary.allin_turn_ns),
            allin_river_calls = summary.allin_river_calls,
            allin_river_ms = ns_to_ms(summary.allin_river_ns),
            "node_cfr_profile"
        );
    }
    info!(
        state_allocated = true,
        storage_gib = summary.storage_gib,
        total_elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
        "node_cfr_finish"
    );
    Ok(solver)
}

fn export_solution_db(
    path: &PathBuf,
    solver: &NodeLocalCfrSolver,
    request: &FlopTreeRequest,
    options: &SolverOptions,
    enumerate_chance: bool,
    max_strategy_street: Street,
) -> Result<(), String> {
    let summary = solver.summary();
    let snapshot = solver.solution_snapshot_until_street(Some(max_strategy_street));
    let mut connection = Connection::open(path).map_err(|error| {
        format!(
            "failed to open solution database {}: {error}",
            path.display()
        )
    })?;
    connection
        .execute_batch(
            r#"
            PRAGMA foreign_keys = OFF;
            DROP TABLE IF EXISTS metadata;
            DROP TABLE IF EXISTS combos;
            DROP TABLE IF EXISTS nodes;
            DROP TABLE IF EXISTS actions;
            DROP TABLE IF EXISTS edges;
            DROP TABLE IF EXISTS strategy_evs;
            DROP TABLE IF EXISTS action_evs;

            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE combos (
                player TEXT NOT NULL,
                combo_index INTEGER NOT NULL,
                label TEXT NOT NULL,
                class TEXT NOT NULL,
                first_card TEXT NOT NULL,
                second_card TEXT NOT NULL,
                weight REAL NOT NULL,
                PRIMARY KEY (player, combo_index)
            );

            CREATE TABLE nodes (
                id INTEGER PRIMARY KEY,
                public_node INTEGER NOT NULL,
                street TEXT NOT NULL,
                board TEXT NOT NULL,
                pot_bb REAL NOT NULL,
                player TEXT NOT NULL,
                kind TEXT NOT NULL,
                terminal_reason TEXT,
                strategy_player TEXT,
                strategy_combos INTEGER,
                strategy_actions INTEGER,
                strategy_action_major_json TEXT
            );

            CREATE TABLE actions (
                node_id INTEGER NOT NULL,
                action_index INTEGER NOT NULL,
                label TEXT NOT NULL,
                child_id INTEGER,
                PRIMARY KEY (node_id, action_index)
            );

            CREATE TABLE edges (
                parent_id INTEGER NOT NULL,
                edge_index INTEGER NOT NULL,
                child_id INTEGER NOT NULL,
                label TEXT NOT NULL,
                PRIMARY KEY (parent_id, edge_index)
            );

            CREATE TABLE strategy_evs (
                node_id INTEGER PRIMARY KEY,
                board TEXT NOT NULL,
                pot_bb REAL NOT NULL,
                oop_ev_bb REAL NOT NULL,
                ip_ev_bb REAL NOT NULL,
                oop_weight REAL NOT NULL,
                ip_weight REAL NOT NULL,
                terminal_evals INTEGER NOT NULL
            );

            CREATE TABLE action_evs (
                node_id INTEGER PRIMARY KEY,
                board TEXT NOT NULL,
                pot_bb REAL NOT NULL,
                player TEXT NOT NULL,
                combos INTEGER NOT NULL,
                actions INTEGER NOT NULL,
                action_major_bb_json TEXT NOT NULL,
                terminal_evals INTEGER NOT NULL
            );

            CREATE INDEX idx_nodes_public_node ON nodes(public_node);
            CREATE INDEX idx_nodes_street ON nodes(street);
            CREATE INDEX idx_nodes_board ON nodes(board);
            CREATE INDEX idx_edges_child ON edges(child_id);
            "#,
        )
        .map_err(|error| format!("failed to initialize solution database: {error}"))?;

    let transaction = connection
        .transaction()
        .map_err(|error| format!("failed to start solution database transaction: {error}"))?;
    insert_metadata(
        &transaction,
        &[
            ("schema_version", "4".to_string()),
            ("flop", request.board.to_string()),
            ("pot", request.pot.to_string()),
            ("effective_stack", request.effective_stack.to_string()),
            ("first_player", format_player(request.first_player)),
            ("oop_range", format_exact_range(&snapshot.oop_combos)),
            ("ip_range", format_exact_range(&snapshot.ip_combos)),
            ("iterations", snapshot.iterations.to_string()),
            ("variant", format_cfr_variant(options.variant)),
            (
                "average_strategy",
                format_average_strategy(options.average_strategy).to_string(),
            ),
            ("threads", options.threads.to_string()),
            ("enumerate_chance", enumerate_chance.to_string()),
            (
                "max_strategy_street",
                format_street(max_strategy_street).to_string(),
            ),
            ("states", summary.states.to_string()),
            ("decision_states", summary.decision_states.to_string()),
            ("action_slots", summary.action_slots.to_string()),
            ("storage_gib", summary.storage_gib.to_string()),
            (
                "action_abstraction_json",
                action_abstraction_json(&request.action_abstraction).to_string(),
            ),
        ],
    )?;
    insert_combos(&transaction, "oop", &snapshot.oop_combos)?;
    insert_combos(&transaction, "ip", &snapshot.ip_combos)?;
    let node_ids = snapshot
        .nodes
        .iter()
        .map(|node| node.id)
        .collect::<HashSet<_>>();
    let nodes_by_id = snapshot
        .nodes
        .iter()
        .map(|node| (node.id, node))
        .collect::<HashMap<_, _>>();
    for node in &snapshot.nodes {
        insert_solution_node(&transaction, node)?;
    }
    for node in &snapshot.nodes {
        insert_solution_edges(&transaction, &node_ids, &nodes_by_id, node)?;
    }
    let strategy_evs =
        insert_solution_strategy_evs(&transaction, solver, &snapshot, max_strategy_street)?;
    let action_evs = insert_solution_action_evs(
        &transaction,
        solver,
        &snapshot,
        max_action_ev_street(max_strategy_street),
    )?;
    transaction
        .commit()
        .map_err(|error| format!("failed to commit solution database: {error}"))?;
    info!(
        path = %path.display(),
        nodes = snapshot.nodes.len(),
        strategy_evs,
        action_evs,
        max_strategy_street = format_street(max_strategy_street),
        "solution_db_written"
    );
    Ok(())
}

fn insert_metadata(connection: &Connection, values: &[(&str, String)]) -> Result<(), String> {
    for (key, value) in values {
        connection
            .execute(
                "INSERT INTO metadata (key, value) VALUES (?1, ?2)",
                params![key, value],
            )
            .map_err(|error| format!("failed to insert metadata {key}: {error}"))?;
    }
    Ok(())
}

fn insert_combos(
    connection: &Connection,
    player: &str,
    combos: &[ComboWeight],
) -> Result<(), String> {
    for (index, combo) in combos.iter().enumerate() {
        connection
            .execute(
                r#"
                INSERT INTO combos
                    (player, combo_index, label, class, first_card, second_card, weight)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                "#,
                params![
                    player,
                    index as i64,
                    format!("{}{}", combo.first, combo.second),
                    combo_class(combo),
                    combo.first.to_string(),
                    combo.second.to_string(),
                    combo.weight,
                ],
            )
            .map_err(|error| format!("failed to insert {player} combo {index}: {error}"))?;
    }
    Ok(())
}

fn insert_solution_node(
    connection: &Connection,
    node: &pokedr_core::NodeLocalSolutionNode,
) -> Result<(), String> {
    let (kind, terminal_reason) = match node.kind {
        NodeLocalSolutionNodeKind::Decision => ("decision", None),
        NodeLocalSolutionNodeKind::Chance => ("chance", None),
        NodeLocalSolutionNodeKind::Terminal { reason } => {
            ("terminal", Some(format!("{reason:?}").to_ascii_lowercase()))
        }
    };
    let strategy_player = node
        .strategy
        .as_ref()
        .map(|strategy| format_player(strategy.player));
    let strategy_combos = node
        .strategy
        .as_ref()
        .map(|strategy| strategy.combos as i64);
    let strategy_actions = node
        .strategy
        .as_ref()
        .map(|strategy| strategy.actions as i64);
    let strategy_json = node
        .strategy
        .as_ref()
        .map(|strategy| serde_json::to_string(&strategy.action_major))
        .transpose()
        .map_err(|error| format!("failed to serialize strategy for node {}: {error}", node.id))?;
    connection
        .execute(
            r#"
            INSERT INTO nodes
                (id, public_node, street, board, pot_bb, player, kind, terminal_reason,
                 strategy_player, strategy_combos, strategy_actions, strategy_action_major_json)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
            "#,
            params![
                node.id as i64,
                node.public_node as i64,
                format_street(node.street),
                node.board.to_string(),
                node.pot as f32 / 100.0,
                format_player(node.player),
                kind,
                terminal_reason,
                strategy_player,
                strategy_combos,
                strategy_actions,
                strategy_json,
            ],
        )
        .map_err(|error| format!("failed to insert node {}: {error}", node.id))?;
    Ok(())
}

fn insert_solution_edges(
    connection: &Connection,
    node_ids: &HashSet<usize>,
    nodes_by_id: &HashMap<usize, &pokedr_core::NodeLocalSolutionNode>,
    node: &pokedr_core::NodeLocalSolutionNode,
) -> Result<(), String> {
    for (index, action) in node.actions.iter().enumerate() {
        connection
            .execute(
                "INSERT INTO actions (node_id, action_index, label, child_id) VALUES (?1, ?2, ?3, ?4)",
                params![
                    node.id as i64,
                    index as i64,
                    format_action(action),
                    node.children.get(index).copied().map(|child| child as i64)
                ],
            )
            .map_err(|error| format!("failed to insert action {index} for node {}: {error}", node.id))?;
    }
    for (index, child) in node.children.iter().copied().enumerate() {
        if !node_ids.contains(&child) {
            continue;
        }
        let label = node
            .actions
            .get(index)
            .map(format_action)
            .or_else(|| {
                nodes_by_id
                    .get(&child)
                    .map(|child_node| child_node.board.to_string())
            })
            .unwrap_or_else(|| format!("next:{child}"));
        connection
            .execute(
                "INSERT INTO edges (parent_id, edge_index, child_id, label) VALUES (?1, ?2, ?3, ?4)",
                params![node.id as i64, index as i64, child as i64, label],
            )
            .map_err(|error| {
                format!(
                    "failed to insert edge {index} for node {} -> {child}: {error}",
                    node.id
                )
            })?;
    }
    Ok(())
}

fn insert_solution_strategy_evs(
    connection: &Connection,
    solver: &NodeLocalCfrSolver,
    snapshot: &NodeLocalSolutionSnapshot,
    max_strategy_street: Street,
) -> Result<usize, String> {
    let mut inserted = 0usize;
    for node in &snapshot.nodes {
        if !should_store_strategy_ev(node, max_strategy_street) {
            continue;
        }
        let ev = solver.strategy_ev_at_node(node.id).map_err(|error| {
            format!(
                "failed to calculate strategy EV for node {}: {error}",
                node.id
            )
        })?;
        insert_strategy_ev(connection, node.id, &ev)?;
        inserted += 1;
    }
    Ok(inserted)
}

fn insert_solution_action_evs(
    connection: &Connection,
    solver: &NodeLocalCfrSolver,
    snapshot: &NodeLocalSolutionSnapshot,
    max_strategy_street: Street,
) -> Result<usize, String> {
    let mut inserted = 0usize;
    for node in &snapshot.nodes {
        if !should_store_action_ev(node, max_strategy_street) {
            continue;
        }
        let ev = solver.action_ev_at_node(node.id).map_err(|error| {
            format!(
                "failed to calculate action EV for node {}: {error}",
                node.id
            )
        })?;
        insert_action_ev(connection, node.id, &ev)?;
        inserted += 1;
    }
    Ok(inserted)
}

fn should_store_strategy_ev(
    node: &pokedr_core::NodeLocalSolutionNode,
    max_strategy_street: Street,
) -> bool {
    node.id == 0
        || node.strategy.is_some() && node.street <= max_strategy_street
        || matches!(node.kind, NodeLocalSolutionNodeKind::Chance)
            && node.street <= max_strategy_street
}

fn should_store_action_ev(
    node: &pokedr_core::NodeLocalSolutionNode,
    max_strategy_street: Street,
) -> bool {
    node.strategy.is_some() && node.street <= max_strategy_street
}

fn max_action_ev_street(max_strategy_street: Street) -> Street {
    match max_strategy_street {
        Street::River => Street::Turn,
        street => street,
    }
}

fn insert_strategy_ev(
    connection: &Connection,
    node_id: usize,
    ev: &NodeLocalStrategyEv,
) -> Result<(), String> {
    connection
        .execute(
            r#"
            INSERT INTO strategy_evs
                (node_id, board, pot_bb, oop_ev_bb, ip_ev_bb, oop_weight, ip_weight, terminal_evals)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            "#,
            params![
                node_id as i64,
                ev.board.to_string(),
                ev.pot as f32 / 100.0,
                ev.oop_value / 100.0,
                ev.ip_value / 100.0,
                ev.oop_weight,
                ev.ip_weight,
                ev.terminal_evals as i64,
            ],
        )
        .map_err(|error| format!("failed to insert strategy EV for node {node_id}: {error}"))?;
    Ok(())
}

fn insert_action_ev(
    connection: &Connection,
    node_id: usize,
    ev: &NodeLocalActionEv,
) -> Result<(), String> {
    let action_major_bb = ev
        .action_major
        .iter()
        .map(|value| *value / 100.0)
        .collect::<Vec<_>>();
    let action_major_json = serde_json::to_string(&action_major_bb)
        .map_err(|error| format!("failed to serialize action EV for node {node_id}: {error}"))?;
    connection
        .execute(
            r#"
            INSERT INTO action_evs
                (node_id, board, pot_bb, player, combos, actions, action_major_bb_json, terminal_evals)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            "#,
            params![
                node_id as i64,
                ev.board.to_string(),
                ev.pot as f32 / 100.0,
                format_player(ev.player),
                ev.combos as i64,
                ev.actions as i64,
                action_major_json,
                ev.terminal_evals as i64,
            ],
        )
        .map_err(|error| format!("failed to insert action EV for node {node_id}: {error}"))?;
    Ok(())
}

fn format_exact_range(combos: &[ComboWeight]) -> String {
    combos
        .iter()
        .map(|combo| {
            let label = format!("{}{}", combo.first, combo.second);
            if (combo.weight - 1.0).abs() < f32::EPSILON {
                label
            } else {
                format!("{label}:{}", combo.weight)
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn action_abstraction_json(action: &ActionAbstraction) -> serde_json::Value {
    serde_json::json!({
        "min_bet": action.min_bet,
        "flop": {
            "first_bet_sizes": action.flop.first_bet_sizes.iter().map(format_bet_size_spec).collect::<Vec<_>>(),
            "donk_bet_sizes": action.flop.donk_bet_sizes.iter().map(format_bet_size_spec).collect::<Vec<_>>(),
        },
        "turn": {
            "first_bet_sizes": action.turn.first_bet_sizes.iter().map(format_bet_size_spec).collect::<Vec<_>>(),
            "donk_bet_sizes": action.turn.donk_bet_sizes.iter().map(format_bet_size_spec).collect::<Vec<_>>(),
        },
        "river": {
            "first_bet_sizes": action.river.first_bet_sizes.iter().map(format_bet_size_spec).collect::<Vec<_>>(),
            "donk_bet_sizes": action.river.donk_bet_sizes.iter().map(format_bet_size_spec).collect::<Vec<_>>(),
        },
        "raise": {
            "raise_multiplier": action.raise.raise_multiplier,
            "raise_sizes": action.raise.raise_sizes.iter().map(format_raise_size_spec).collect::<Vec<_>>(),
            "max_raises_per_street": action.raise.max_raises_per_street,
            "shove_spr_threshold": action.raise.shove_spr_threshold,
            "shove_commit_fraction": action.raise.shove_commit_fraction,
            "add_all_in_threshold": action.raise.add_all_in_threshold,
            "force_all_in_threshold": action.raise.force_all_in_threshold,
            "merging_threshold": action.raise.merging_threshold,
        },
    })
}

fn format_bet_size_spec(value: &BetSizeSpec) -> String {
    match value {
        BetSizeSpec::PotFraction(fraction) => format!("{fraction}p"),
        BetSizeSpec::Geometric {
            streets,
            max_pot_fraction,
        } => format!("geo:{streets}:{max_pot_fraction}"),
        BetSizeSpec::AllIn => "allin".to_string(),
    }
}

fn format_raise_size_spec(value: &RaiseSizeSpec) -> String {
    match value {
        RaiseSizeSpec::PotFraction(fraction) => format!("{fraction}p"),
        RaiseSizeSpec::StreetPotFraction(fraction) => format!("{fraction}sp"),
        RaiseSizeSpec::PreviousBetMultiplier(multiplier) => format!("{multiplier}x"),
        RaiseSizeSpec::Geometric {
            streets,
            max_pot_fraction,
        } => format!("geo:{streets}:{max_pot_fraction}"),
        RaiseSizeSpec::AllIn => "allin".to_string(),
    }
}

fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

fn solve_for_viewer(
    tree: PublicTree,
    request: FlopTreeRequest,
    options: &SolverOptions,
) -> Result<ViewerBundle, String> {
    info!(
        flop = %tree.spot.board,
        variant = %format_cfr_variant(options.variant),
        average_strategy = format_average_strategy(options.average_strategy),
        iterations = options.iterations,
        threads = options.threads,
        "viewer_solve_start"
    );
    let started = Instant::now();
    let mut solver =
        NodeLocalCfrSolver::new(tree, request.oop_range.clone(), request.ip_range.clone())?;
    let interval = if options.exploitability_interval > 0 {
        options.exploitability_interval
    } else if options.target_exploitability_bb100.is_some() {
        options.log_interval.max(16)
    } else {
        0
    };
    let mut completed = 0u32;
    let mut summary = solver.summary();
    let mut exploitability = None;
    while completed < options.iterations {
        let remaining = options.iterations - completed;
        let chunk = if interval > 0 {
            remaining.min(interval)
        } else {
            remaining
        };
        let chunk_start = completed;
        summary = solver.run_with_progress(
            RealCfrConfig {
                iterations: chunk,
                variant: options.variant,
                average_strategy: options.average_strategy,
            },
            |progress| {
                let global_iteration = chunk_start + progress.iteration;
                if options.log_interval > 0
                    && (global_iteration == 1
                        || global_iteration == options.iterations
                        || global_iteration % options.log_interval == 0)
                {
                    info!(
                        iteration = global_iteration,
                        terminal_evals = progress.terminal_evals,
                        iteration_ms = progress.elapsed_ms,
                        oop_pass_value = progress.oop_update_pass_value,
                        ip_pass_value = progress.ip_update_pass_value,
                        "viewer_solve_progress"
                    );
                }
            },
        )?;
        completed = summary.iterations;
        if interval > 0 {
            let current = solver.exploitability(options.threads)?;
            info!(
                iteration = completed,
                exploitability_bb_per_100 = current.exploitability_bb_per_100,
                "viewer_solve_exploitability"
            );
            let reached_target = options
                .target_exploitability_bb100
                .is_some_and(|target| current.exploitability_bb_per_100 <= target);
            exploitability = Some(current);
            if reached_target {
                break;
            }
        }
    }
    let snapshot = solver.solution_snapshot();
    info!(
        iterations = summary.iterations,
        nodes = snapshot.nodes.len(),
        storage_gib = summary.storage_gib,
        total_elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
        "viewer_solve_finish"
    );
    let solution = viewer_solution_from_snapshot(
        snapshot,
        request,
        summary,
        exploitability.map(|value| value.exploitability_bb_per_100),
        started.elapsed().as_secs_f64() * 1000.0,
    );
    Ok(ViewerBundle {
        solution,
        solver: Some(solver),
        resolver: None,
        strategy_evs: HashMap::new(),
        action_evs: HashMap::new(),
    })
}

#[derive(Debug, Clone, Serialize)]
struct ViewerSolution {
    summary: ViewerSummary,
    oop_combos: Vec<ViewerCombo>,
    ip_combos: Vec<ViewerCombo>,
    nodes: Vec<ViewerNode>,
    #[serde(skip)]
    oop_weights: Vec<ComboWeight>,
    #[serde(skip)]
    ip_weights: Vec<ComboWeight>,
}

struct ViewerBundle {
    solution: ViewerSolution,
    solver: Option<NodeLocalCfrSolver>,
    resolver: Option<ViewerDbResolver>,
    strategy_evs: HashMap<usize, ViewerStrategyEv>,
    action_evs: HashMap<usize, ViewerActionEv>,
}

#[derive(Debug, Clone)]
struct ViewerDbResolver {
    db_path: PathBuf,
    request: FlopTreeRequest,
    options: SolverOptions,
    enumerate_chance: bool,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerSummary {
    board: String,
    pot_bb: f32,
    effective_stack_bb: f32,
    first_player: String,
    iterations: u32,
    solver_elapsed_ms: f64,
    storage_gib: f64,
    exploitability_bb_per_100: Option<f32>,
    nodes: usize,
    decision_states: usize,
    action_slots: usize,
    oop_combos: usize,
    ip_combos: usize,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerCombo {
    index: usize,
    label: String,
    class: String,
    weight: f32,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerNode {
    id: usize,
    public_node: usize,
    board: String,
    street: String,
    pot_bb: f32,
    player: String,
    kind: String,
    children: Vec<usize>,
    actions: Vec<ViewerAction>,
    choices: Vec<ViewerBranch>,
    strategy: Option<ViewerStrategy>,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerAction {
    index: usize,
    label: String,
    child: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerBranch {
    label: String,
    child: usize,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerStrategy {
    player: String,
    combos: usize,
    actions: usize,
    action_major: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerCombos {
    oop: Vec<ViewerCombo>,
    ip: Vec<ViewerCombo>,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerEquity {
    board: String,
    pot_bb: f32,
    terminal_boards: usize,
    pair_weight: f64,
    oop_equity: f32,
    ip_equity: f32,
    oop_win_weight: f64,
    ip_win_weight: f64,
    tie_weight: f64,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerStrategyEv {
    board: String,
    pot_bb: f32,
    oop_ev_bb: f32,
    ip_ev_bb: f32,
    oop_weight: f32,
    ip_weight: f32,
    terminal_evals: usize,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerActionEv {
    board: String,
    pot_bb: f32,
    player: String,
    combos: usize,
    actions: usize,
    action_major_bb: Vec<f32>,
    terminal_evals: usize,
}

#[derive(Debug, Clone, Serialize)]
struct ViewerReach {
    oop: Vec<f32>,
    ip: Vec<f32>,
}

fn viewer_solution_from_snapshot(
    snapshot: NodeLocalSolutionSnapshot,
    request: FlopTreeRequest,
    summary: pokedr_core::NodeLocalCfrSummary,
    exploitability_bb_per_100: Option<f32>,
    solver_elapsed_ms: f64,
) -> ViewerSolution {
    let oop_combos = viewer_combos(&snapshot.oop_combos);
    let ip_combos = viewer_combos(&snapshot.ip_combos);
    let mut nodes = snapshot
        .nodes
        .into_iter()
        .map(|node| {
            let actions = node
                .actions
                .iter()
                .enumerate()
                .map(|(index, action)| ViewerAction {
                    index,
                    label: format_action(action),
                    child: node.children.get(index).copied(),
                })
                .collect::<Vec<_>>();
            let kind = match node.kind {
                NodeLocalSolutionNodeKind::Decision => "decision".to_string(),
                NodeLocalSolutionNodeKind::Chance => "chance".to_string(),
                NodeLocalSolutionNodeKind::Terminal { reason } => {
                    format!("terminal:{reason:?}").to_ascii_lowercase()
                }
            };
            ViewerNode {
                id: node.id,
                public_node: node.public_node,
                board: node.board.to_string(),
                street: format!("{:?}", node.street).to_ascii_lowercase(),
                pot_bb: node.pot as f32 / 100.0,
                player: format_player(node.player),
                kind,
                children: node.children,
                actions,
                choices: Vec::new(),
                strategy: node.strategy.map(|strategy| ViewerStrategy {
                    player: format_player(strategy.player),
                    combos: strategy.combos,
                    actions: strategy.actions,
                    action_major: strategy.action_major,
                }),
            }
        })
        .collect::<Vec<_>>();
    for index in 0..nodes.len() {
        let choices = if nodes[index].kind == "chance" {
            nodes[index]
                .children
                .iter()
                .filter_map(|child| {
                    nodes.get(*child).map(|node| ViewerBranch {
                        label: node.board.clone(),
                        child: *child,
                    })
                })
                .collect::<Vec<_>>()
        } else {
            nodes[index]
                .actions
                .iter()
                .filter_map(|action| {
                    action.child.map(|child| ViewerBranch {
                        label: action.label.clone(),
                        child,
                    })
                })
                .collect::<Vec<_>>()
        };
        nodes[index].choices = choices;
    }
    ViewerSolution {
        summary: ViewerSummary {
            board: request.board.to_string(),
            pot_bb: request.pot as f32 / 100.0,
            effective_stack_bb: request.effective_stack as f32 / 100.0,
            first_player: format_player(request.first_player),
            iterations: snapshot.iterations,
            solver_elapsed_ms,
            storage_gib: summary.storage_gib,
            exploitability_bb_per_100,
            nodes: nodes.len(),
            decision_states: summary.decision_states,
            action_slots: summary.action_slots,
            oop_combos: oop_combos.len(),
            ip_combos: ip_combos.len(),
        },
        oop_combos,
        ip_combos,
        oop_weights: snapshot.oop_combos,
        ip_weights: snapshot.ip_combos,
        nodes,
    }
}

fn viewer_combos(combos: &[ComboWeight]) -> Vec<ViewerCombo> {
    combos
        .iter()
        .enumerate()
        .map(|(index, combo)| ViewerCombo {
            index,
            label: format!("{}{}", combo.first, combo.second),
            class: combo_class(combo),
            weight: combo.weight,
        })
        .collect()
}

fn combo_class(combo: &ComboWeight) -> String {
    let (high, low) = if combo.first.rank.index() >= combo.second.rank.index() {
        (combo.first, combo.second)
    } else {
        (combo.second, combo.first)
    };
    let high_rank = high.to_string().chars().next().unwrap_or('?');
    let low_rank = low.to_string().chars().next().unwrap_or('?');
    if high.rank == low.rank {
        format!("{high_rank}{low_rank}")
    } else if high.suit == low.suit {
        format!("{high_rank}{low_rank}s")
    } else {
        format!("{high_rank}{low_rank}o")
    }
}

fn load_viewer_from_db(path: &PathBuf) -> Result<ViewerBundle, String> {
    let started = Instant::now();
    let connection = Connection::open(path).map_err(|error| {
        format!(
            "failed to open solution database {}: {error}",
            path.display()
        )
    })?;
    let phase = Instant::now();
    let metadata = load_db_metadata(&connection)?;
    info!(
        db = %path.display(),
        elapsed_ms = phase.elapsed().as_secs_f64() * 1000.0,
        "viewer_db_load_metadata"
    );
    let phase = Instant::now();
    let oop_weights = load_db_combo_weights(&connection, "oop")?;
    let ip_weights = load_db_combo_weights(&connection, "ip")?;
    let oop_combos = viewer_combos(&oop_weights);
    let ip_combos = viewer_combos(&ip_weights);
    info!(
        db = %path.display(),
        oop_combos = oop_combos.len(),
        ip_combos = ip_combos.len(),
        elapsed_ms = phase.elapsed().as_secs_f64() * 1000.0,
        "viewer_db_load_combos"
    );
    let phase = Instant::now();
    let strategy_evs = load_db_strategy_evs(&connection)?;
    info!(
        db = %path.display(),
        strategy_evs = strategy_evs.len(),
        elapsed_ms = phase.elapsed().as_secs_f64() * 1000.0,
        "viewer_db_load_strategy_evs"
    );
    let phase = Instant::now();
    let action_evs = load_db_action_evs(&connection)?;
    info!(
        db = %path.display(),
        action_evs = action_evs.len(),
        elapsed_ms = phase.elapsed().as_secs_f64() * 1000.0,
        "viewer_db_load_action_evs"
    );
    let board = metadata_required(&metadata, "flop")?.to_string();
    let pot = metadata_u32(&metadata, "pot")?;
    let effective_stack = metadata_u32(&metadata, "effective_stack")?;
    let first_player = metadata_required(&metadata, "first_player")?.to_string();
    let iterations = metadata_u32(&metadata, "iterations")?;
    let storage_gib = metadata_f64(&metadata, "storage_gib").unwrap_or(0.0);
    let request = FlopTreeRequest {
        board: Board::from_str(&board)?,
        pot,
        effective_stack,
        oop_range: RangeSpec::new(oop_weights.clone())?,
        ip_range: RangeSpec::new(ip_weights.clone())?,
        first_player: parse_player(&first_player)?,
        action_abstraction: parse_action_abstraction_json(metadata_required(
            &metadata,
            "action_abstraction_json",
        )?)?,
    };
    let options = SolverOptions {
        iterations,
        threads: metadata_usize(&metadata, "threads").unwrap_or_else(default_thread_count),
        log_interval: 0,
        exploitability_interval: 0,
        target_exploitability_bb100: None,
        variant: parse_formatted_cfr_variant(
            metadata
                .get("variant")
                .map(String::as_str)
                .unwrap_or("dcfr-plus(alpha=1.5,gamma=2)"),
        )?,
        average_strategy: parse_average_strategy(
            metadata
                .get("average_strategy")
                .map(String::as_str)
                .unwrap_or("reach-weighted"),
        )?,
    };
    let node_count = metadata_usize(&metadata, "states").unwrap_or(0);
    let strategy_ev_count = strategy_evs.len();
    let action_ev_count = action_evs.len();
    info!(
        db = %path.display(),
        nodes = node_count,
        strategy_evs = strategy_ev_count,
        action_evs = action_ev_count,
        elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
        "viewer_db_loaded"
    );
    let solution = ViewerSolution {
        summary: ViewerSummary {
            board,
            pot_bb: pot as f32 / 100.0,
            effective_stack_bb: effective_stack as f32 / 100.0,
            first_player,
            iterations,
            solver_elapsed_ms: 0.0,
            storage_gib,
            exploitability_bb_per_100: None,
            nodes: node_count,
            decision_states: metadata_usize(&metadata, "decision_states").unwrap_or(0),
            action_slots: metadata_usize(&metadata, "action_slots").unwrap_or(0),
            oop_combos: oop_combos.len(),
            ip_combos: ip_combos.len(),
        },
        oop_combos,
        ip_combos,
        nodes: Vec::new(),
        oop_weights,
        ip_weights,
    };
    Ok(ViewerBundle {
        solution,
        solver: None,
        resolver: Some(ViewerDbResolver {
            db_path: path.clone(),
            request,
            options,
            enumerate_chance: metadata
                .get("enumerate_chance")
                .is_some_and(|value| value == "true"),
        }),
        strategy_evs,
        action_evs,
    })
}

fn load_db_metadata(connection: &Connection) -> Result<HashMap<String, String>, String> {
    let mut statement = connection
        .prepare("SELECT key, value FROM metadata")
        .map_err(|error| format!("failed to read metadata: {error}"))?;
    let rows = statement
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })
        .map_err(|error| format!("failed to query metadata: {error}"))?;
    let mut metadata = HashMap::new();
    for row in rows {
        let (key, value) = row.map_err(|error| format!("failed to load metadata row: {error}"))?;
        metadata.insert(key, value);
    }
    Ok(metadata)
}

fn load_db_combo_weights(
    connection: &Connection,
    player: &str,
) -> Result<Vec<ComboWeight>, String> {
    let mut statement = connection
        .prepare(
            r#"
            SELECT first_card, second_card, weight
            FROM combos
            WHERE player = ?1
            ORDER BY combo_index
            "#,
        )
        .map_err(|error| format!("failed to prepare {player} combo query: {error}"))?;
    let rows = statement
        .query_map(params![player], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, f32>(2)?,
            ))
        })
        .map_err(|error| format!("failed to query {player} combos: {error}"))?;
    let mut combos = Vec::new();
    for row in rows {
        let (first, second, weight) =
            row.map_err(|error| format!("failed to load {player} combo row: {error}"))?;
        combos.push(ComboWeight {
            first: Card::from_str(&first)?,
            second: Card::from_str(&second)?,
            weight,
        });
    }
    Ok(combos)
}

fn load_db_node(connection: &Connection, id: usize) -> Result<ViewerNode, String> {
    let mut statement = connection
        .prepare(
            r#"
            SELECT id, public_node, street, board, pot_bb, player, kind, terminal_reason,
                   strategy_player, strategy_combos, strategy_actions, strategy_action_major_json
            FROM nodes
            WHERE id = ?1
            "#,
        )
        .map_err(|error| format!("failed to prepare node {id} query: {error}"))?;
    let mut rows = statement
        .query(params![id as i64])
        .map_err(|error| format!("failed to query node {id}: {error}"))?;
    let Some(row) = rows
        .next()
        .map_err(|error| format!("failed to load node {id}: {error}"))?
    else {
        return Err(format!("unknown node {id}"));
    };
    let mut node = viewer_node_from_row(row)?;
    attach_db_node_edges(connection, &mut node)?;
    Ok(node)
}

fn viewer_node_from_row(row: &rusqlite::Row<'_>) -> Result<ViewerNode, String> {
    let id = row
        .get::<_, i64>(0)
        .map_err(|error| format!("failed to read node id: {error}"))?;
    let public_node = row
        .get::<_, i64>(1)
        .map_err(|error| format!("failed to read node public id: {error}"))?;
    let street = row
        .get::<_, String>(2)
        .map_err(|error| format!("failed to read node street: {error}"))?;
    let board = row
        .get::<_, String>(3)
        .map_err(|error| format!("failed to read node board: {error}"))?;
    let pot_bb = row
        .get::<_, f32>(4)
        .map_err(|error| format!("failed to read node pot: {error}"))?;
    let player = row
        .get::<_, String>(5)
        .map_err(|error| format!("failed to read node player: {error}"))?;
    let kind = row
        .get::<_, String>(6)
        .map_err(|error| format!("failed to read node kind: {error}"))?;
    let terminal_reason = row
        .get::<_, Option<String>>(7)
        .map_err(|error| format!("failed to read node terminal reason: {error}"))?;
    let strategy_player = row
        .get::<_, Option<String>>(8)
        .map_err(|error| format!("failed to read node strategy player: {error}"))?;
    let strategy_combos = row
        .get::<_, Option<i64>>(9)
        .map_err(|error| format!("failed to read node strategy combos: {error}"))?
        .map(|value| db_usize(value, "nodes.strategy_combos"))
        .transpose()?;
    let strategy_actions = row
        .get::<_, Option<i64>>(10)
        .map_err(|error| format!("failed to read node strategy actions: {error}"))?
        .map(|value| db_usize(value, "nodes.strategy_actions"))
        .transpose()?;
    let strategy_json = row
        .get::<_, Option<String>>(11)
        .map_err(|error| format!("failed to read node strategy: {error}"))?;
    let id = db_usize(id, "nodes.id")?;
    let kind = if kind == "terminal" {
        terminal_reason
            .map(|reason| format!("terminal:{reason}"))
            .unwrap_or_else(|| "terminal".to_string())
    } else {
        kind
    };
    let strategy = match (
        strategy_player,
        strategy_combos,
        strategy_actions,
        strategy_json,
    ) {
        (Some(player), Some(combos), Some(actions), Some(json)) => Some(ViewerStrategy {
            player,
            combos,
            actions,
            action_major: serde_json::from_str(&json)
                .map_err(|error| format!("failed to parse strategy for node {id}: {error}"))?,
        }),
        _ => None,
    };
    Ok(ViewerNode {
        id,
        public_node: db_usize(public_node, "nodes.public_node")?,
        board,
        street,
        pot_bb,
        player,
        kind,
        children: Vec::new(),
        actions: Vec::new(),
        choices: Vec::new(),
        strategy,
    })
}

fn attach_db_node_edges(connection: &Connection, node: &mut ViewerNode) -> Result<(), String> {
    let mut statement = connection
        .prepare("SELECT child_id, label FROM edges WHERE parent_id = ?1 ORDER BY edge_index")
        .map_err(|error| format!("failed to prepare edge query for node {}: {error}", node.id))?;
    let rows = statement
        .query_map(params![node.id as i64], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })
        .map_err(|error| format!("failed to query edges for node {}: {error}", node.id))?;
    for row in rows {
        let (child, label) =
            row.map_err(|error| format!("failed to load edge for node {}: {error}", node.id))?;
        let child = db_usize(child, "edges.child_id")?;
        node.children.push(child);
        node.choices.push(ViewerBranch { label, child });
    }

    let mut statement = connection
        .prepare(
            "SELECT action_index, label, child_id FROM actions WHERE node_id = ?1 ORDER BY action_index",
        )
        .map_err(|error| format!("failed to prepare action query for node {}: {error}", node.id))?;
    let rows = statement
        .query_map(params![node.id as i64], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<i64>>(2)?,
            ))
        })
        .map_err(|error| format!("failed to query actions for node {}: {error}", node.id))?;
    let mut action_choices = Vec::new();
    for row in rows {
        let (index, label, child) =
            row.map_err(|error| format!("failed to load action for node {}: {error}", node.id))?;
        let child = child
            .map(|value| db_usize(value, "actions.child_id"))
            .transpose()?;
        if let Some(child) = child {
            action_choices.push(ViewerBranch {
                label: label.clone(),
                child,
            });
        }
        node.actions.push(ViewerAction {
            index: db_usize(index, "actions.action_index")?,
            label,
            child,
        });
    }
    if !action_choices.is_empty() {
        node.choices = action_choices;
    }
    Ok(())
}

fn load_db_strategy_evs(
    connection: &Connection,
) -> Result<HashMap<usize, ViewerStrategyEv>, String> {
    let mut statement = match connection.prepare(
        r#"
        SELECT node_id, board, pot_bb, oop_ev_bb, ip_ev_bb, oop_weight, ip_weight, terminal_evals
        FROM strategy_evs
        "#,
    ) {
        Ok(statement) => statement,
        Err(error) => {
            if matches!(error, rusqlite::Error::SqliteFailure(_, Some(ref message)) if message.contains("no such table"))
            {
                return Ok(HashMap::new());
            }
            return Err(format!("failed to prepare strategy EV query: {error}"));
        }
    };
    let rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, f32>(2)?,
                row.get::<_, f32>(3)?,
                row.get::<_, f32>(4)?,
                row.get::<_, f32>(5)?,
                row.get::<_, f32>(6)?,
                row.get::<_, i64>(7)?,
            ))
        })
        .map_err(|error| format!("failed to query strategy EV rows: {error}"))?;
    let mut values = HashMap::new();
    for row in rows {
        let (node_id, board, pot_bb, oop_ev_bb, ip_ev_bb, oop_weight, ip_weight, terminal_evals) =
            row.map_err(|error| format!("failed to load strategy EV row: {error}"))?;
        values.insert(
            db_usize(node_id, "strategy_evs.node_id")?,
            ViewerStrategyEv {
                board,
                pot_bb,
                oop_ev_bb,
                ip_ev_bb,
                oop_weight,
                ip_weight,
                terminal_evals: db_usize(terminal_evals, "strategy_evs.terminal_evals")?,
            },
        );
    }
    Ok(values)
}

fn load_db_action_evs(connection: &Connection) -> Result<HashMap<usize, ViewerActionEv>, String> {
    let mut statement = match connection.prepare(
        r#"
        SELECT node_id, board, pot_bb, player, combos, actions, action_major_bb_json, terminal_evals
        FROM action_evs
        "#,
    ) {
        Ok(statement) => statement,
        Err(error) => {
            if matches!(error, rusqlite::Error::SqliteFailure(_, Some(ref message)) if message.contains("no such table"))
            {
                return Ok(HashMap::new());
            }
            return Err(format!("failed to prepare action EV query: {error}"));
        }
    };
    let rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, f32>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, i64>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, i64>(7)?,
            ))
        })
        .map_err(|error| format!("failed to query action EV rows: {error}"))?;
    let mut values = HashMap::new();
    for row in rows {
        let (node_id, board, pot_bb, player, combos, actions, action_major_json, terminal_evals) =
            row.map_err(|error| format!("failed to load action EV row: {error}"))?;
        values.insert(
            db_usize(node_id, "action_evs.node_id")?,
            ViewerActionEv {
                board,
                pot_bb,
                player,
                combos: db_usize(combos, "action_evs.combos")?,
                actions: db_usize(actions, "action_evs.actions")?,
                action_major_bb: serde_json::from_str(&action_major_json).map_err(|error| {
                    format!("failed to parse action EV for node {node_id}: {error}")
                })?,
                terminal_evals: db_usize(terminal_evals, "action_evs.terminal_evals")?,
            },
        );
    }
    Ok(values)
}

fn db_usize(value: i64, field: &str) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("{field} value {value} is negative or too large"))
}

fn metadata_required<'a>(
    metadata: &'a HashMap<String, String>,
    key: &str,
) -> Result<&'a str, String> {
    metadata
        .get(key)
        .map(String::as_str)
        .ok_or_else(|| format!("solution database missing metadata {key:?}"))
}

fn metadata_u32(metadata: &HashMap<String, String>, key: &str) -> Result<u32, String> {
    metadata_required(metadata, key)?
        .parse::<u32>()
        .map_err(|error| format!("metadata {key:?} is not a u32: {error}"))
}

fn metadata_usize(metadata: &HashMap<String, String>, key: &str) -> Option<usize> {
    metadata.get(key).and_then(|value| value.parse().ok())
}

fn metadata_f64(metadata: &HashMap<String, String>, key: &str) -> Option<f64> {
    metadata.get(key).and_then(|value| value.parse().ok())
}

#[derive(Clone)]
struct ViewerState {
    solution: Arc<ViewerSolution>,
    solver: Arc<Mutex<Option<NodeLocalCfrSolver>>>,
    resolver: Option<ViewerDbResolver>,
    node_cache: Arc<Mutex<HashMap<usize, ViewerNode>>>,
    resolved_strategy_cache: Arc<Mutex<HashMap<usize, ViewerStrategy>>>,
    equity_cache: Arc<Mutex<HashMap<usize, ViewerEquity>>>,
    strategy_ev_cache: Arc<Mutex<HashMap<usize, ViewerStrategyEv>>>,
    action_ev_cache: Arc<Mutex<HashMap<usize, ViewerActionEv>>>,
    reach_cache: Arc<Mutex<HashMap<usize, ViewerReach>>>,
    lazy_ev_lock: Arc<Mutex<()>>,
}

fn serve_viewer(
    viewer: ViewerBundle,
    host: String,
    port: u16,
    assets: PathBuf,
) -> Result<(), String> {
    let state = ViewerState {
        solution: Arc::new(viewer.solution),
        solver: Arc::new(Mutex::new(viewer.solver)),
        resolver: viewer.resolver,
        node_cache: Arc::new(Mutex::new(HashMap::new())),
        resolved_strategy_cache: Arc::new(Mutex::new(HashMap::new())),
        equity_cache: Arc::new(Mutex::new(HashMap::new())),
        strategy_ev_cache: Arc::new(Mutex::new(viewer.strategy_evs)),
        action_ev_cache: Arc::new(Mutex::new(viewer.action_evs)),
        reach_cache: Arc::new(Mutex::new(HashMap::new())),
        lazy_ev_lock: Arc::new(Mutex::new(())),
    };
    let api = Router::new()
        .route("/combos", get(api_combos))
        .route("/equity/{id}", get(api_equity))
        .route("/reach/{id}", get(api_reach))
        .route("/strategy-ev/{id}", get(api_strategy_ev))
        .route("/action-ev/{id}", get(api_action_ev))
        .route("/summary", get(api_summary))
        .route("/node/{id}", get(api_node))
        .with_state(state);
    let app = Router::new().nest("/api", api).fallback_service(
        ServeDir::new(&assets).not_found_service(ServeFile::new(assets.join("index.html"))),
    );
    let address = format!("{host}:{port}");
    info!(url = %format!("http://{address}"), assets = %assets.display(), "viewer_listen");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("failed to create tokio runtime: {error}"))?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&address)
            .await
            .map_err(|error| format!("failed to bind viewer server at {address}: {error}"))?;
        axum::serve(listener, app)
            .await
            .map_err(|error| format!("viewer server failed: {error}"))
    })
}

async fn api_summary(State(state): State<ViewerState>) -> Json<ViewerSummary> {
    Json(state.solution.summary.clone())
}

async fn api_combos(State(state): State<ViewerState>) -> Json<ViewerCombos> {
    Json(ViewerCombos {
        oop: state.solution.oop_combos.clone(),
        ip: state.solution.ip_combos.clone(),
    })
}

fn viewer_node_for_state(state: &ViewerState, id: usize) -> Result<ViewerNode, String> {
    if let Some(cached) = state
        .node_cache
        .lock()
        .expect("node cache poisoned")
        .get(&id)
        .cloned()
    {
        return Ok(cached);
    }
    let node = if let Some(resolver) = &state.resolver {
        let connection = Connection::open(&resolver.db_path).map_err(|error| {
            format!(
                "failed to open solution database {}: {error}",
                resolver.db_path.display()
            )
        })?;
        load_db_node(&connection, id)?
    } else {
        state
            .solution
            .nodes
            .get(id)
            .cloned()
            .ok_or_else(|| format!("unknown node {id}"))?
    };
    state
        .node_cache
        .lock()
        .expect("node cache poisoned")
        .insert(id, node.clone());
    Ok(node)
}

async fn api_equity(Path(id): Path<usize>, State(state): State<ViewerState>) -> impl IntoResponse {
    if let Some(cached) = state
        .equity_cache
        .lock()
        .expect("equity cache poisoned")
        .get(&id)
    {
        return Json(cached.clone()).into_response();
    }
    let node = match viewer_node_for_state(&state, id) {
        Ok(node) => node,
        Err(error) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": error })),
            )
                .into_response();
        }
    };
    let board = match Board::from_str(&node.board) {
        Ok(board) => board,
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": error })),
            )
                .into_response();
        }
    };
    match raw_range_equity(
        &board,
        node.pot_bb,
        &state.solution.oop_weights,
        &state.solution.ip_weights,
    ) {
        Ok(equity) => {
            state
                .equity_cache
                .lock()
                .expect("equity cache poisoned")
                .insert(id, equity.clone());
            Json(equity).into_response()
        }
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": error })),
        )
            .into_response(),
    }
}

async fn api_reach(Path(id): Path<usize>, State(state): State<ViewerState>) -> impl IntoResponse {
    if let Some(cached) = state
        .reach_cache
        .lock()
        .expect("reach cache poisoned")
        .get(&id)
    {
        return Json(cached.clone()).into_response();
    }
    if state.resolver.is_some()
        && state
            .solver
            .lock()
            .expect("viewer solver poisoned")
            .is_none()
    {
        match db_viewer_reach_at_node(&state, id) {
            Ok(value) => {
                state
                    .reach_cache
                    .lock()
                    .expect("reach cache poisoned")
                    .insert(id, value.clone());
                return Json(value).into_response();
            }
            Err(error) => {
                let status = if error.contains("not stored in this database") {
                    StatusCode::CONFLICT
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                return (status, Json(serde_json::json!({ "error": error }))).into_response();
            }
        }
    }
    let result = ensure_viewer_solver(&state).and_then(|mut solver| {
        solver
            .as_mut()
            .expect("viewer solver must be initialized")
            .display_reach_at_node(id)
    });
    match result {
        Ok((oop, ip)) => {
            let value = ViewerReach { oop, ip };
            state
                .reach_cache
                .lock()
                .expect("reach cache poisoned")
                .insert(id, value.clone());
            Json(value).into_response()
        }
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": error })),
        )
            .into_response(),
    }
}

async fn api_strategy_ev(
    Path(id): Path<usize>,
    State(state): State<ViewerState>,
) -> impl IntoResponse {
    if let Some(cached) = state
        .strategy_ev_cache
        .lock()
        .expect("strategy EV cache poisoned")
        .get(&id)
    {
        return Json(cached.clone()).into_response();
    }
    if state.resolver.is_some()
        && state
            .solver
            .lock()
            .expect("viewer solver poisoned")
            .is_none()
    {
        let _lazy_guard = state.lazy_ev_lock.lock().expect("lazy EV lock poisoned");
        if let Some(cached) = state
            .strategy_ev_cache
            .lock()
            .expect("strategy EV cache poisoned")
            .get(&id)
        {
            return Json(cached.clone()).into_response();
        }
        match resolve_db_viewer_strategy_ev(&state, id) {
            Ok(value) => {
                state
                    .strategy_ev_cache
                    .lock()
                    .expect("strategy EV cache poisoned")
                    .insert(id, value.clone());
                return Json(value).into_response();
            }
            Err(error) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": error })),
                )
                    .into_response();
            }
        }
    }
    let result = ensure_viewer_solver(&state).and_then(|mut solver| {
        solver
            .as_mut()
            .expect("viewer solver must be initialized")
            .strategy_ev_at_node(id)
    });
    match result {
        Ok(ev) => {
            let value = ViewerStrategyEv {
                board: ev.board.to_string(),
                pot_bb: ev.pot as f32 / 100.0,
                oop_ev_bb: ev.oop_value / 100.0,
                ip_ev_bb: ev.ip_value / 100.0,
                oop_weight: ev.oop_weight,
                ip_weight: ev.ip_weight,
                terminal_evals: ev.terminal_evals,
            };
            state
                .strategy_ev_cache
                .lock()
                .expect("strategy EV cache poisoned")
                .insert(id, value.clone());
            Json(value).into_response()
        }
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": error })),
        )
            .into_response(),
    }
}

async fn api_action_ev(
    Path(id): Path<usize>,
    State(state): State<ViewerState>,
) -> impl IntoResponse {
    if let Some(cached) = state
        .action_ev_cache
        .lock()
        .expect("action EV cache poisoned")
        .get(&id)
    {
        return Json(cached.clone()).into_response();
    }
    if state.resolver.is_some()
        && state
            .solver
            .lock()
            .expect("viewer solver poisoned")
            .is_none()
    {
        match resolve_db_viewer_action_ev(&state, id) {
            Ok(value) => {
                state
                    .action_ev_cache
                    .lock()
                    .expect("action EV cache poisoned")
                    .insert(id, value.clone());
                return Json(value).into_response();
            }
            Err(error) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": error })),
                )
                    .into_response();
            }
        }
    }
    let result = ensure_viewer_solver(&state).and_then(|mut solver| {
        solver
            .as_mut()
            .expect("viewer solver must be initialized")
            .action_ev_at_node(id)
    });
    match result {
        Ok(ev) => {
            let value = ViewerActionEv {
                board: ev.board.to_string(),
                pot_bb: ev.pot as f32 / 100.0,
                player: format_player(ev.player),
                combos: ev.combos,
                actions: ev.actions,
                action_major_bb: ev
                    .action_major
                    .into_iter()
                    .map(|value| value / 100.0)
                    .collect(),
                terminal_evals: ev.terminal_evals,
            };
            state
                .action_ev_cache
                .lock()
                .expect("action EV cache poisoned")
                .insert(id, value.clone());
            Json(value).into_response()
        }
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": error })),
        )
            .into_response(),
    }
}

fn resolve_db_viewer_action_ev(state: &ViewerState, id: usize) -> Result<ViewerActionEv, String> {
    let resolver = state
        .resolver
        .as_ref()
        .ok_or_else(|| "viewer database resolver is not configured".to_string())?;
    let node = viewer_node_for_state(state, id)?;
    let ev = solve_viewer_subtree_action_ev(state, resolver, &node)?;
    Ok(ev)
}

async fn api_node(Path(id): Path<usize>, State(state): State<ViewerState>) -> impl IntoResponse {
    let mut node = match viewer_node_for_state(&state, id) {
        Ok(node) => node,
        Err(error) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": error })),
            )
                .into_response();
        }
    };
    if node.strategy.is_none() && node.kind == "decision" {
        if let Some(strategy) = state
            .resolved_strategy_cache
            .lock()
            .expect("resolved strategy cache poisoned")
            .get(&id)
            .cloned()
        {
            node.strategy = Some(strategy);
        } else {
            match resolve_viewer_node_strategy(&state, id) {
                Ok(Some(strategy)) => {
                    node.strategy = Some(strategy);
                }
                Ok(None) => {}
                Err(error) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(serde_json::json!({ "error": error })),
                    )
                        .into_response();
                }
            }
        }
    }
    Json(node).into_response()
}

type ViewerSolverGuard<'a> = std::sync::MutexGuard<'a, Option<NodeLocalCfrSolver>>;

fn ensure_viewer_solver(state: &ViewerState) -> Result<ViewerSolverGuard<'_>, String> {
    let mut guard = state.solver.lock().expect("viewer solver poisoned");
    if guard.is_none() {
        let resolver = state
            .resolver
            .as_ref()
            .ok_or_else(|| "viewer solver is not available for this database".to_string())?;
        info!(
            db = %resolver.db_path.display(),
            iterations = resolver.options.iterations,
            "viewer_lazy_solver_start"
        );
        let tree = build_tree(resolver.request.clone(), resolver.enumerate_chance)?;
        let solver = solve_flop(
            tree,
            resolver.request.oop_range.clone(),
            resolver.request.ip_range.clone(),
            resolver.options.iterations,
            resolver.options.threads,
            0,
            0,
            None,
            RealCfrConfig {
                iterations: resolver.options.iterations,
                variant: resolver.options.variant,
                average_strategy: resolver.options.average_strategy,
            },
        )?;
        *guard = Some(solver);
        info!(db = %resolver.db_path.display(), "viewer_lazy_solver_finish");
    }
    Ok(guard)
}

fn resolve_viewer_node_strategy(
    state: &ViewerState,
    id: usize,
) -> Result<Option<ViewerStrategy>, String> {
    let value = if let Some(resolver) = &state.resolver {
        let node = viewer_node_for_state(state, id)?;
        solve_viewer_subtree_root_strategy(state, resolver, &node)?
    } else {
        let mut solver = ensure_viewer_solver(state)?;
        let snapshot = solver
            .as_mut()
            .expect("viewer solver must be initialized")
            .solution_snapshot_until_street(Some(Street::River));
        let Some(node) = snapshot.nodes.into_iter().find(|node| node.id == id) else {
            return Ok(None);
        };
        let Some(strategy) = node.strategy else {
            return Ok(None);
        };
        Some(ViewerStrategy {
            player: format_player(strategy.player),
            combos: strategy.combos,
            actions: strategy.actions,
            action_major: strategy.action_major,
        })
    };
    let Some(value) = value else {
        return Ok(None);
    };
    state
        .resolved_strategy_cache
        .lock()
        .expect("resolved strategy cache poisoned")
        .insert(id, value.clone());
    Ok(Some(value))
}

fn resolve_db_viewer_strategy_ev(
    state: &ViewerState,
    id: usize,
) -> Result<ViewerStrategyEv, String> {
    let resolver = state
        .resolver
        .as_ref()
        .ok_or_else(|| "viewer database resolver is not available".to_string())?;
    let node = viewer_node_for_state(state, id)?;
    if id == 0 || (node.street != "river" && node.kind != "chance") {
        return Err(format!(
            "strategy EV for node {id} is not stored in this database"
        ));
    }
    if node.kind == "chance" {
        return Err(format!(
            "strategy EV for chance node {id} is not stored in this database"
        ));
    }
    solve_viewer_subtree_strategy_ev(state, resolver, &node)
}

fn viewer_strategy_ev_from_node_local(ev: &NodeLocalStrategyEv) -> ViewerStrategyEv {
    ViewerStrategyEv {
        board: ev.board.to_string(),
        pot_bb: ev.pot as f32 / 100.0,
        oop_ev_bb: ev.oop_value / 100.0,
        ip_ev_bb: ev.ip_value / 100.0,
        oop_weight: ev.oop_weight,
        ip_weight: ev.ip_weight,
        terminal_evals: ev.terminal_evals,
    }
}

fn solve_viewer_subtree_strategy_ev(
    state: &ViewerState,
    resolver: &ViewerDbResolver,
    root_node: &ViewerNode,
) -> Result<ViewerStrategyEv, String> {
    info!(
        db = %resolver.db_path.display(),
        root_public_node = root_node.public_node,
        root_node = root_node.id,
        iterations = resolver.options.iterations,
        "viewer_lazy_subtree_strategy_ev_start"
    );
    let solver = solve_viewer_subtree_solver(state, resolver, root_node)?;
    let ev = solver.strategy_ev_at_node(0)?;
    ensure_viewer_ev_board_matches(root_node, &ev.board)?;
    info!(
        db = %resolver.db_path.display(),
        root_public_node = root_node.public_node,
        root_node = root_node.id,
        "viewer_lazy_subtree_strategy_ev_finish"
    );
    Ok(viewer_strategy_ev_from_node_local(&ev))
}

fn solve_viewer_subtree_action_ev(
    state: &ViewerState,
    resolver: &ViewerDbResolver,
    root_node: &ViewerNode,
) -> Result<ViewerActionEv, String> {
    info!(
        db = %resolver.db_path.display(),
        root_public_node = root_node.public_node,
        root_node = root_node.id,
        iterations = resolver.options.iterations,
        "viewer_lazy_subtree_action_ev_start"
    );
    let solver = solve_viewer_subtree_solver(state, resolver, root_node)?;
    let snapshot = solver.solution_snapshot_until_street(Some(Street::River));
    let ev = solver.action_ev_at_node(0)?;
    ensure_viewer_ev_board_matches(root_node, &ev.board)?;
    info!(
        db = %resolver.db_path.display(),
        root_public_node = root_node.public_node,
        root_node = root_node.id,
        "viewer_lazy_subtree_action_ev_finish"
    );
    let action_major_bb =
        expand_subtree_action_ev(resolver, &ev, &snapshot.oop_combos, &snapshot.ip_combos)?;
    Ok(ViewerActionEv {
        board: ev.board.to_string(),
        pot_bb: ev.pot as f32 / 100.0,
        player: format_player(ev.player),
        combos: match ev.player {
            Player::Oop => resolver.request.oop_range.combos().len(),
            Player::Ip => resolver.request.ip_range.combos().len(),
        },
        actions: ev.actions,
        action_major_bb,
        terminal_evals: ev.terminal_evals,
    })
}

fn db_viewer_reach_at_node(state: &ViewerState, id: usize) -> Result<ViewerReach, String> {
    let path = if let Some(resolver) = &state.resolver {
        db_viewer_path(&resolver.db_path, id)?
    } else {
        let mut path = Vec::new();
        if !find_viewer_path(&state.solution.nodes, 0, id, &mut path) {
            return Err(format!("node {id} is not reachable from root"));
        }
        path
    };
    let mut oop = state
        .solution
        .oop_weights
        .iter()
        .map(|combo| combo.weight)
        .collect::<Vec<_>>();
    let mut ip = state
        .solution
        .ip_weights
        .iter()
        .map(|combo| combo.weight)
        .collect::<Vec<_>>();
    let root = viewer_node_for_state(state, 0)?;
    let board = Board::from_str(&root.board)?;
    zero_viewer_board_conflicts(&mut oop, &state.solution.oop_weights, &board);
    zero_viewer_board_conflicts(&mut ip, &state.solution.ip_weights, &board);
    for pair in path.windows(2) {
        let parent_id = pair[0];
        let child_id = pair[1];
        let parent = viewer_node_for_state(state, parent_id)?;
        let child = viewer_node_for_state(state, child_id)?;
        if parent.kind == "chance" {
            let board = Board::from_str(&child.board)?;
            zero_viewer_board_conflicts(&mut oop, &state.solution.oop_weights, &board);
            zero_viewer_board_conflicts(&mut ip, &state.solution.ip_weights, &board);
            continue;
        }
        if parent.kind != "decision" {
            continue;
        }
        let Some(action_index) = parent
            .actions
            .iter()
            .find(|action| action.child == Some(child_id))
            .map(|action| action.index)
        else {
            return Err(format!(
                "node {parent_id} has no action leading to child {child_id}"
            ));
        };
        let strategy = parent.strategy.clone().or_else(|| {
            state
                .resolved_strategy_cache
                .lock()
                .expect("resolved strategy cache poisoned")
                .get(&parent_id)
                .cloned()
        });
        let Some(strategy) = strategy else {
            return Err(format!(
                "node {parent_id} strategy is not available for DB reach propagation"
            ));
        };
        let reach = if strategy.player == "oop" {
            &mut oop
        } else {
            &mut ip
        };
        for (combo_index, value) in reach.iter_mut().enumerate() {
            let frequency = strategy
                .action_major
                .get(action_index * strategy.combos + combo_index)
                .copied()
                .unwrap_or(0.0);
            *value *= frequency;
        }
    }
    Ok(ViewerReach { oop, ip })
}

fn db_viewer_path(path: &PathBuf, target: usize) -> Result<Vec<usize>, String> {
    let connection = Connection::open(path).map_err(|error| {
        format!(
            "failed to open solution database {}: {error}",
            path.display()
        )
    })?;
    let mut reversed = vec![target];
    let mut current = target;
    while current != 0 {
        let parent = connection
            .query_row(
                "SELECT parent_id FROM edges WHERE child_id = ?1 LIMIT 1",
                params![current as i64],
                |row| row.get::<_, i64>(0),
            )
            .map_err(|error| format!("node {target} is not reachable from root: {error}"))?;
        current = db_usize(parent, "edges.parent_id")?;
        reversed.push(current);
    }
    reversed.reverse();
    Ok(reversed)
}

fn find_viewer_path(
    nodes: &[ViewerNode],
    current: usize,
    target: usize,
    path: &mut Vec<usize>,
) -> bool {
    path.push(current);
    if current == target {
        return true;
    }
    let Some(node) = nodes.get(current) else {
        path.pop();
        return false;
    };
    for child in &node.children {
        if find_viewer_path(nodes, *child, target, path) {
            return true;
        }
    }
    path.pop();
    false
}

fn zero_viewer_board_conflicts(reach: &mut [f32], combos: &[ComboWeight], board: &Board) {
    for (value, combo) in reach.iter_mut().zip(combos) {
        if board.contains(combo.first) || board.contains(combo.second) {
            *value = 0.0;
        }
    }
}

fn solve_viewer_subtree_root_strategy(
    state: &ViewerState,
    resolver: &ViewerDbResolver,
    root_node: &ViewerNode,
) -> Result<Option<ViewerStrategy>, String> {
    info!(
        db = %resolver.db_path.display(),
        root_public_node = root_node.public_node,
        root_node = root_node.id,
        iterations = resolver.options.iterations,
        "viewer_lazy_subtree_solver_start"
    );
    let solver = solve_viewer_subtree_solver(state, resolver, root_node)?;
    let snapshot = solver.solution_snapshot_until_street(Some(Street::River));
    let oop_combos = snapshot.oop_combos.clone();
    let ip_combos = snapshot.ip_combos.clone();
    let strategy = snapshot
        .nodes
        .into_iter()
        .next()
        .and_then(|node| node.strategy);
    info!(
        db = %resolver.db_path.display(),
        root_public_node = root_node.public_node,
        root_node = root_node.id,
        "viewer_lazy_subtree_solver_finish"
    );
    strategy
        .map(|strategy| expand_subtree_strategy(resolver, strategy, &oop_combos, &ip_combos))
        .transpose()
}

fn solve_viewer_subtree_solver(
    state: &ViewerState,
    resolver: &ViewerDbResolver,
    root_node: &ViewerNode,
) -> Result<NodeLocalCfrSolver, String> {
    let full_tree = build_tree(resolver.request.clone(), resolver.enumerate_chance)?;
    let mut subtree = public_subtree_from(&full_tree, root_node.public_node)?;
    if root_node.kind == "decision" && root_node.street == "river" {
        let exact_board = Board::from_str(&root_node.board)?;
        force_subtree_board(&mut subtree, exact_board);
    }
    validate_subtree_root_matches_viewer_node(&subtree, root_node)?;
    let reach = db_viewer_reach_at_node(state, root_node.id)?;
    let oop_range = range_from_reach(&state.solution.oop_weights, &reach.oop)?;
    let ip_range = range_from_reach(&state.solution.ip_weights, &reach.ip)?;
    let mut solver = NodeLocalCfrSolver::new(subtree, oop_range, ip_range)?;
    solver.run_with_progress(
        RealCfrConfig {
            iterations: resolver.options.iterations,
            variant: resolver.options.variant,
            average_strategy: resolver.options.average_strategy,
        },
        |_| {},
    )?;
    Ok(solver)
}

fn validate_subtree_root_matches_viewer_node(
    subtree: &PublicTree,
    root_node: &ViewerNode,
) -> Result<(), String> {
    let root = subtree
        .nodes
        .first()
        .ok_or_else(|| "subtree is empty".to_string())?;
    let root_board = root.state.board.to_string();
    if root_board != root_node.board {
        return Err(format!(
            "subtree root board mismatch for node {}: viewer={} subtree={}",
            root_node.id, root_node.board, root_board
        ));
    }
    let root_street = format_street(root.state.street);
    if root_street != root_node.street {
        return Err(format!(
            "subtree root street mismatch for node {}: viewer={} subtree={}",
            root_node.id, root_node.street, root_street
        ));
    }
    let root_player = format_player(root.state.player);
    if root_player != root_node.player {
        return Err(format!(
            "subtree root player mismatch for node {}: viewer={} subtree={}",
            root_node.id, root_node.player, root_player
        ));
    }
    Ok(())
}

fn ensure_viewer_ev_board_matches(root_node: &ViewerNode, board: &Board) -> Result<(), String> {
    let ev_board = board.to_string();
    ensure_viewer_strategy_ev_board_matches(root_node, &ev_board)
}

fn ensure_viewer_strategy_ev_board_matches(
    root_node: &ViewerNode,
    ev_board: &str,
) -> Result<(), String> {
    if ev_board != root_node.board {
        return Err(format!(
            "lazy subtree EV board mismatch for node {}: viewer={} ev={}",
            root_node.id, root_node.board, ev_board
        ));
    }
    Ok(())
}

fn force_subtree_board(tree: &mut PublicTree, board: Board) {
    tree.spot.board = board.clone();
    for node in &mut tree.nodes {
        node.state.board = board.clone();
    }
}

fn expand_subtree_strategy(
    resolver: &ViewerDbResolver,
    strategy: pokedr_core::NodeLocalStrategySnapshot,
    oop_subtree_combos: &[ComboWeight],
    ip_subtree_combos: &[ComboWeight],
) -> Result<ViewerStrategy, String> {
    let (source_combos, target_combos) = match strategy.player {
        Player::Oop => (oop_subtree_combos, resolver.request.oop_range.combos()),
        Player::Ip => (ip_subtree_combos, resolver.request.ip_range.combos()),
    };
    if strategy.combos != source_combos.len() {
        return Err(format!(
            "subtree strategy combo count mismatch: strategy={} source={}",
            strategy.combos,
            source_combos.len()
        ));
    }
    if strategy.action_major.len() != strategy.actions * strategy.combos {
        return Err(format!(
            "subtree strategy length mismatch: len={} actions={} combos={}",
            strategy.action_major.len(),
            strategy.actions,
            strategy.combos
        ));
    }
    let mut target_by_combo = HashMap::with_capacity(target_combos.len());
    for (index, combo) in target_combos.iter().enumerate() {
        target_by_combo.insert(combo_key(combo), index);
    }
    let mut source_to_target = Vec::with_capacity(source_combos.len());
    for combo in source_combos {
        let target = target_by_combo
            .get(&combo_key(combo))
            .copied()
            .ok_or_else(|| {
                format!(
                    "subtree combo {}{} is missing from viewer range",
                    combo.first, combo.second
                )
            })?;
        source_to_target.push(target);
    }
    let mut action_major = vec![0.0; strategy.actions * target_combos.len()];
    for action in 0..strategy.actions {
        let source_base = action * strategy.combos;
        let target_base = action * target_combos.len();
        for (source_index, target_index) in source_to_target.iter().copied().enumerate() {
            action_major[target_base + target_index] =
                strategy.action_major[source_base + source_index];
        }
    }
    Ok(ViewerStrategy {
        player: format_player(strategy.player),
        combos: target_combos.len(),
        actions: strategy.actions,
        action_major,
    })
}

fn expand_subtree_action_ev(
    resolver: &ViewerDbResolver,
    ev: &NodeLocalActionEv,
    oop_subtree_combos: &[ComboWeight],
    ip_subtree_combos: &[ComboWeight],
) -> Result<Vec<f32>, String> {
    let (source_combos, target_combos) = match ev.player {
        Player::Oop => (oop_subtree_combos, resolver.request.oop_range.combos()),
        Player::Ip => (ip_subtree_combos, resolver.request.ip_range.combos()),
    };
    if ev.combos != source_combos.len() {
        return Err(format!(
            "subtree action EV combo count mismatch: ev={} source={}",
            ev.combos,
            source_combos.len()
        ));
    }
    if ev.action_major.len() != ev.actions * ev.combos {
        return Err(format!(
            "subtree action EV length mismatch: len={} actions={} combos={}",
            ev.action_major.len(),
            ev.actions,
            ev.combos
        ));
    }
    let mut target_by_combo = HashMap::with_capacity(target_combos.len());
    for (index, combo) in target_combos.iter().enumerate() {
        target_by_combo.insert(combo_key(combo), index);
    }
    let mut source_to_target = Vec::with_capacity(source_combos.len());
    for combo in source_combos {
        let target = target_by_combo
            .get(&combo_key(combo))
            .copied()
            .ok_or_else(|| {
                format!(
                    "subtree combo {}{} is missing from viewer range",
                    combo.first, combo.second
                )
            })?;
        source_to_target.push(target);
    }
    let mut action_major = vec![0.0; ev.actions * target_combos.len()];
    for action in 0..ev.actions {
        let source_base = action * ev.combos;
        let target_base = action * target_combos.len();
        for (source_index, target_index) in source_to_target.iter().copied().enumerate() {
            action_major[target_base + target_index] =
                ev.action_major[source_base + source_index] / 100.0;
        }
    }
    Ok(action_major)
}

fn range_from_reach(combos: &[ComboWeight], reach: &[f32]) -> Result<RangeSpec, String> {
    if combos.len() != reach.len() {
        return Err(format!(
            "reach length {} does not match combo length {}",
            reach.len(),
            combos.len()
        ));
    }
    let reached = combos
        .iter()
        .zip(reach)
        .filter_map(|(combo, weight)| {
            if *weight > 0.0 {
                Some(ComboWeight {
                    first: combo.first,
                    second: combo.second,
                    weight: *weight,
                })
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    RangeSpec::new(reached)
}

fn combo_key(combo: &ComboWeight) -> (u8, u8) {
    let first = combo.first.index() as u8;
    let second = combo.second.index() as u8;
    if first <= second {
        (first, second)
    } else {
        (second, first)
    }
}

fn public_subtree_from(tree: &PublicTree, root: usize) -> Result<PublicTree, String> {
    let root_node = tree
        .nodes
        .get(root)
        .ok_or_else(|| format!("public node {root} is out of bounds"))?;
    let mut old_to_new = HashMap::new();
    let mut order = Vec::new();
    collect_public_subtree_order(tree, root, &mut old_to_new, &mut order)?;
    let mut nodes = Vec::with_capacity(order.len());
    for (new_id, old_id) in order.iter().copied().enumerate() {
        let old_node = &tree.nodes[old_id];
        let mut node = old_node.clone();
        node.id = new_id;
        node.children = old_node
            .children
            .iter()
            .map(|child| {
                old_to_new
                    .get(child)
                    .copied()
                    .ok_or_else(|| format!("subtree child {child} was not collected"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        nodes.push(node);
    }
    let mut spot = tree.spot.clone();
    spot.board = root_node.state.board.clone();
    spot.pot = root_node.state.pot;
    spot.first_player = root_node.state.player;
    Ok(PublicTree { spot, nodes })
}

fn collect_public_subtree_order(
    tree: &PublicTree,
    node: usize,
    old_to_new: &mut HashMap<usize, usize>,
    order: &mut Vec<usize>,
) -> Result<(), String> {
    if old_to_new.contains_key(&node) {
        return Ok(());
    }
    let new_id = order.len();
    old_to_new.insert(node, new_id);
    order.push(node);
    let public = tree
        .nodes
        .get(node)
        .ok_or_else(|| format!("public node {node} is out of bounds"))?;
    for child in &public.children {
        collect_public_subtree_order(tree, *child, old_to_new, order)?;
    }
    Ok(())
}

fn raw_range_equity(
    board: &Board,
    pot_bb: f32,
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
) -> Result<ViewerEquity, String> {
    let terminal_boards = viewer_terminal_boards(board)?;
    let mut oop_win_weight = 0.0f64;
    let mut ip_win_weight = 0.0f64;
    let mut tie_weight = 0.0f64;

    for terminal_board in &terminal_boards {
        let prepared = PreparedTerminalBoard::new(terminal_board)?;
        for oop in oop_combos {
            let Some(oop_index) = prepared.combo_index(oop.first, oop.second) else {
                continue;
            };
            for ip in ip_combos {
                if combos_collide(oop, ip) {
                    continue;
                }
                let Some(ip_index) = prepared.combo_index(ip.first, ip.second) else {
                    continue;
                };
                let weight = (oop.weight as f64) * (ip.weight as f64);
                if weight == 0.0 {
                    continue;
                }
                let oop_strength = prepared.strength(oop_index);
                let ip_strength = prepared.strength(ip_index);
                if oop_strength > ip_strength {
                    oop_win_weight += weight;
                } else if oop_strength < ip_strength {
                    ip_win_weight += weight;
                } else {
                    tie_weight += weight;
                }
            }
        }
    }

    let pair_weight = oop_win_weight + ip_win_weight + tie_weight;
    let oop_equity = if pair_weight > 0.0 {
        ((oop_win_weight + tie_weight * 0.5) / pair_weight) as f32
    } else {
        0.0
    };
    Ok(ViewerEquity {
        board: board.to_string(),
        pot_bb,
        terminal_boards: terminal_boards.len(),
        pair_weight,
        oop_equity,
        ip_equity: 1.0 - oop_equity,
        oop_win_weight,
        ip_win_weight,
        tie_weight,
    })
}

fn viewer_terminal_boards(board: &Board) -> Result<Vec<Board>, String> {
    match board.cards().len() {
        5 => Ok(vec![board.clone()]),
        4 => {
            let deck = board.remaining_deck();
            let mut boards = Vec::with_capacity(deck.len());
            for river in deck {
                boards.push(board.push(river)?);
            }
            Ok(boards)
        }
        3 => {
            let deck = board.remaining_deck();
            let mut boards = Vec::with_capacity(deck.len() * (deck.len() - 1) / 2);
            for turn in 0..deck.len() {
                for river in turn + 1..deck.len() {
                    boards.push(board.push(deck[turn])?.push(deck[river])?);
                }
            }
            Ok(boards)
        }
        other => Err(format!("equity board has invalid card count {other}")),
    }
}

fn combos_collide(left: &ComboWeight, right: &ComboWeight) -> bool {
    left.first == right.first
        || left.first == right.second
        || left.second == right.first
        || left.second == right.second
}

fn build_tree(request: FlopTreeRequest, enumerate_chance: bool) -> Result<PublicTree, String> {
    if enumerate_chance {
        let template = TreeTemplate {
            action_abstraction: request.action_abstraction.clone(),
            chance_expansion: ChanceExpansion::Enumerate,
        };
        let spot = Spot {
            board: request.board,
            pot: request.pot,
            effective_stack: request.effective_stack,
            oop_range: request.oop_range,
            ip_range: request.ip_range,
            first_player: request.first_player,
        };
        TreeBuilder::new(template)
            .map_err(|error| format!("{error:?}"))?
            .build(spot)
            .map_err(|error| format!("{error:?}"))
    } else {
        build_flop_tree(request).map_err(|error| format!("{error:?}"))
    }
}

fn print_tree_report(
    tree: &PublicTree,
    request: &FlopTreeRequest,
    chunk_mib: u32,
    print_nodes: usize,
) {
    let stats = tree.stats();
    let estimate = estimate_tree_work(
        tree,
        request.oop_range.combos().len(),
        request.ip_range.combos().len(),
    );
    println!("board={}", tree.spot.board);
    println!(
        "spot pot={:.2}bb effective_stack={:.2}bb first_player={:?} oop_combos={} ip_combos={}",
        tree.spot.pot as f32 / 100.0,
        tree.spot.effective_stack as f32 / 100.0,
        tree.spot.first_player,
        tree.spot.oop_range_combos,
        tree.spot.ip_range_combos,
    );
    println!(
        "tree nodes={} decisions={} chances={} terminals={} max_depth={}",
        stats.nodes, stats.decisions, stats.chances, stats.terminals, stats.max_depth
    );
    println!(
        "tree_by_street flop_decisions={} turn_decisions={} river_decisions={}",
        stats.decisions_by_street[0], stats.decisions_by_street[1], stats.decisions_by_street[2],
    );
    println!(
        "estimate private_infosets={} action_slots={} private_pairs={} terminal_pair_visits={} memory_regret_strategy_f32_mb={:.1}",
        estimate.private_infosets,
        estimate.action_slots,
        estimate.private_pairs,
        estimate.terminal_pair_visits,
        estimate.memory_regret_strategy_f32_mb
    );
    let plan = plan_cfr_work(
        tree,
        CfrStorageConfig {
            chunk_target_bytes: chunk_mib as u128 * 1024 * 1024,
            ..CfrStorageConfig::default()
        },
    );
    println!(
        "cfr_plan chunk_target_mib={} total_action_slots={} storage_gib={:.2} chunks={} max_chunk_mib={:.1}",
        chunk_mib,
        plan.total_action_slots,
        plan.storage_gib(),
        plan.total_chunks,
        plan.max_chunk_mib(),
    );
    for street in [Street::Flop, Street::Turn, Street::River] {
        let street_plan = plan.street[pokedr_core::plan::street_index(street)];
        println!(
            "cfr_plan_street street={street:?} decisions={} action_slots={} storage_gib={:.2} chunks={}",
            street_plan.decisions,
            street_plan.action_slots,
            street_plan.storage_gib(),
            street_plan.chunks,
        );
    }
    println!(
        "cfr_plan_terminal folds={} showdowns={} allins={} terminal_cfv_calls={} showdown_board_evals={} allin_board_evals={} private_pair_upper_bound={}",
        plan.terminals.fold_terminals,
        plan.terminals.showdown_terminals,
        plan.terminals.all_in_terminals,
        plan.terminals.terminal_cfv_calls,
        plan.terminals.showdown_board_evals,
        plan.terminals.all_in_board_evals,
        plan.terminals.terminal_private_pair_upper_bound,
    );
    for node in tree.nodes.iter().take(print_nodes) {
        print!(
            "node id={} street={:?} player={:?} pot={:.2}bb kind=",
            node.id,
            node.state.street,
            node.state.player,
            node.state.pot as f32 / 100.0
        );
        match &node.kind {
            PublicNodeKind::Decision { player, actions } => {
                let labels = actions.iter().map(format_action).collect::<Vec<_>>();
                println!(
                    "decision acting={player:?} actions=[{}] children={:?}",
                    labels.join(","),
                    node.children
                );
            }
            PublicNodeKind::Chance(chance) => {
                println!(
                    "chance next={:?} cards={} children={:?}",
                    chance.next_street,
                    chance.cards.len(),
                    node.children
                );
            }
            PublicNodeKind::Terminal { reason } => {
                println!("terminal reason={reason:?}");
            }
        }
    }
}

fn print_full_game_plan(config: &HuFullGameConfig, plan: &HuFullGamePlan) {
    println!("full_game_plan kind=hu-preflop-to-river");
    println!(
        "blinds sb={} bb={} ante={} stacks sb={:.2}bb bb={:.2}bb",
        config.small_blind,
        config.big_blind,
        config.ante,
        config.sb_stack as f32 / config.big_blind as f32,
        config.bb_stack as f32 / config.big_blind as f32,
    );
    println!(
        "ranges sb_combos={} bb_combos={}",
        config.sb_range.combos().len(),
        config.bb_range.combos().len()
    );
    println!(
        "preflop nodes={} decisions={} folds={} allins={} boundary_groups={} action_slots={} storage_gib={:.4}",
        plan.preflop.nodes,
        plan.preflop.decisions,
        plan.preflop.fold_terminals,
        plan.preflop.all_in_terminals,
        plan.preflop.postflop_boundaries.len(),
        plan.preflop.action_slots,
        plan.preflop.storage_gib(),
    );
    for (index, boundary) in plan.preflop.postflop_boundaries.iter().enumerate() {
        println!(
            "preflop_boundary index={} count={} pot={:.2}bb effective_stack={:.2}bb sb_commit={:.2}bb bb_commit={:.2}bb",
            index,
            boundary.count,
            boundary.pot as f32 / config.big_blind as f32,
            boundary.effective_stack as f32 / config.big_blind as f32,
            boundary.sb_commit as f32 / config.big_blind as f32,
            boundary.bb_commit as f32 / config.big_blind as f32,
        );
    }
    println!(
        "flop_isomorphism concrete_flops={} representative_flops={} compression={:.3}x",
        plan.flop_concrete,
        plan.flop_classes,
        plan.flop_concrete as f64 / plan.flop_classes as f64,
    );
    for (index, postflop) in plan.postflop.iter().enumerate() {
        println!(
            "postflop_boundary_plan index={} count={} representative_subgames={} chunks_per_representative={} total_chunks={} max_chunk_mib={:.2} sample_nodes={} sample_decisions={} flop_decisions={} turn_decisions={} river_decisions={} sample_chances={} sample_terminals={} sample_action_slots={} flop_action_slots={} turn_action_slots={} river_action_slots={} sample_storage_gib={:.4} total_storage_gib={:.4} terminal_cfv_calls={} terminal_pair_upper_bound={}",
            index,
            postflop.boundary.count,
            postflop.representative_subgames,
            postflop.chunks_per_representative,
            postflop.total_chunks,
            postflop.max_chunk_bytes as f64 / (1024.0 * 1024.0),
            postflop.representative_flop.nodes,
            postflop.representative_flop.decisions,
            postflop.representative_flop.decisions_by_street[0],
            postflop.representative_flop.decisions_by_street[1],
            postflop.representative_flop.decisions_by_street[2],
            postflop.representative_flop.chances,
            postflop.representative_flop.terminals,
            postflop.representative_flop.action_slots,
            postflop.representative_flop.action_slots_by_street[0],
            postflop.representative_flop.action_slots_by_street[1],
            postflop.representative_flop.action_slots_by_street[2],
            postflop.representative_flop.storage_gib(),
            postflop.storage_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            postflop.terminal_cfv_calls,
            postflop.terminal_pair_upper_bound,
        );
    }
    println!(
        "full_game representative_subgames={} total_action_slots={} total_storage_gib={:.3} compact_strategy_storage_gib={:.3}",
        plan.representative_subgames,
        plan.total_action_slots,
        plan.storage_gib(),
        plan.compact_strategy_storage_gib(),
    );
    println!(
        "full_game_streaming chunk_target_mib={:.2} postflop_chunks={} max_postflop_chunk_mib={:.2} max_resident_gib={:.4} disk_state_gib={:.3} read_write_gib_per_iter={:.3}",
        plan.streaming.chunk_target_bytes as f64 / (1024.0 * 1024.0),
        plan.streaming.postflop_chunks,
        plan.streaming.max_postflop_chunk_mib(),
        plan.streaming.max_resident_gib(),
        plan.streaming.disk_state_gib(),
        plan.streaming.read_write_gib_per_iteration(),
    );
    println!(
        "full_game_work terminal_cfv_calls_per_iter={} terminal_pair_upper_bound_per_iter={}",
        plan.terminal_cfv_calls_per_iteration, plan.terminal_pair_upper_bound_per_iteration,
    );
}

fn flop_tree_request(
    spot: &SpotOptions,
    action_abstraction: ActionAbstraction,
) -> Result<FlopTreeRequest, String> {
    Ok(FlopTreeRequest {
        board: Board::from_str(&spot.flop)?,
        pot: spot.pot,
        effective_stack: spot.effective_stack,
        oop_range: RangeSpec::from_str(&spot.oop_range)?,
        ip_range: RangeSpec::from_str(&spot.ip_range)?,
        first_player: parse_player(&spot.first_player)?,
        action_abstraction,
    })
}

fn parse_tree_preset(value: &str) -> Result<ActionAbstraction, String> {
    match value {
        "conservative" => Ok(ActionAbstraction::conservative_default()),
        "postflop-basic" | "postflop-solver-basic" => {
            Ok(ActionAbstraction::postflop_solver_basic())
        }
        other => Err(format!(
            "unknown tree preset {other:?}; expected conservative or postflop-basic"
        )),
    }
}

fn apply_tree_config_overrides(
    action: &mut ActionAbstraction,
    config: &TreeConfig,
) -> Result<(), String> {
    if let Some(min_bet) = config.min_bet {
        if min_bet == 0 {
            return Err("tree.min_bet must be greater than zero".to_string());
        }
        action.min_bet = min_bet;
    }
    if let Some(values) = &config.flop_first_bets {
        action.flop.first_bet_sizes = parse_bet_size_list("tree.flop_first_bets", values)?;
    }
    if let Some(values) = &config.flop_donk_bets {
        action.flop.donk_bet_sizes = parse_bet_size_list("tree.flop_donk_bets", values)?;
    }
    if let Some(values) = &config.turn_first_bets {
        action.turn.first_bet_sizes = parse_bet_size_list("tree.turn_first_bets", values)?;
    }
    if let Some(values) = &config.turn_donk_bets {
        action.turn.donk_bet_sizes = parse_bet_size_list("tree.turn_donk_bets", values)?;
    }
    if let Some(values) = &config.river_first_bets {
        action.river.first_bet_sizes = parse_bet_size_list("tree.river_first_bets", values)?;
    }
    if let Some(values) = &config.river_donk_bets {
        action.river.donk_bet_sizes = parse_bet_size_list("tree.river_donk_bets", values)?;
    }
    if let Some(raise_multiplier) = config.raise_multiplier {
        if !raise_multiplier.is_finite() || raise_multiplier <= 1.0 {
            return Err("tree.raise_multiplier must be finite and greater than 1.0".to_string());
        }
        action.raise.raise_multiplier = raise_multiplier;
    }
    if let Some(values) = &config.raise_sizes {
        action.raise.raise_sizes = parse_raise_size_list("tree.raise_sizes", values)?;
    }
    if let Some(value) = config.max_raises_per_street {
        action.raise.max_raises_per_street = value;
    }
    if let Some(value) = config.shove_spr_threshold {
        action.raise.shove_spr_threshold =
            validate_non_negative_finite("tree.shove_spr_threshold", value)?;
    }
    if let Some(value) = config.shove_commit_fraction {
        action.raise.shove_commit_fraction =
            validate_non_negative_finite("tree.shove_commit_fraction", value)?;
    }
    if let Some(value) = config.add_all_in_threshold {
        action.raise.add_all_in_threshold =
            validate_non_negative_finite("tree.add_all_in_threshold", value)?;
    }
    if let Some(value) = config.force_all_in_threshold {
        action.raise.force_all_in_threshold =
            validate_non_negative_finite("tree.force_all_in_threshold", value)?;
    }
    if let Some(value) = config.merging_threshold {
        action.raise.merging_threshold =
            validate_non_negative_finite("tree.merging_threshold", value)?;
    }
    Ok(())
}

fn parse_bet_size_list(field: &str, values: &[String]) -> Result<Vec<BetSizeSpec>, String> {
    values
        .iter()
        .map(|value| parse_bet_size(field, value))
        .collect()
}

fn parse_raise_size_list(field: &str, values: &[String]) -> Result<Vec<RaiseSizeSpec>, String> {
    values
        .iter()
        .map(|value| parse_raise_size(field, value))
        .collect()
}

fn parse_bet_size(field: &str, value: &str) -> Result<BetSizeSpec, String> {
    let normalized = value.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "allin" | "all-in" | "jam" | "shove" => Ok(BetSizeSpec::AllIn),
        "geo" | "geometric" => Ok(BetSizeSpec::Geometric {
            streets: 0,
            max_pot_fraction: f32::INFINITY,
        }),
        _ if normalized.starts_with("geo:") => {
            let (streets, max_pot_fraction) = parse_geometric_size(field, &normalized)?;
            Ok(BetSizeSpec::Geometric {
                streets,
                max_pot_fraction,
            })
        }
        _ => parse_pot_fraction(field, value).map(BetSizeSpec::PotFraction),
    }
}

fn parse_raise_size(field: &str, value: &str) -> Result<RaiseSizeSpec, String> {
    let normalized = value.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "allin" | "all-in" | "jam" | "shove" => Ok(RaiseSizeSpec::AllIn),
        "geo" | "geometric" => Ok(RaiseSizeSpec::Geometric {
            streets: 0,
            max_pot_fraction: f32::INFINITY,
        }),
        _ if normalized.starts_with("geo:") => {
            let (streets, max_pot_fraction) = parse_geometric_size(field, &normalized)?;
            Ok(RaiseSizeSpec::Geometric {
                streets,
                max_pot_fraction,
            })
        }
        _ if normalized.ends_with('x') => {
            let multiplier = parse_positive_f32(field, normalized.trim_end_matches('x'))?;
            if multiplier <= 1.0 {
                return Err(format!(
                    "{field} multiplier {value:?} must be greater than 1.0"
                ));
            }
            Ok(RaiseSizeSpec::PreviousBetMultiplier(multiplier))
        }
        _ => parse_pot_fraction(field, value).map(RaiseSizeSpec::PotFraction),
    }
}

fn parse_geometric_size(field: &str, value: &str) -> Result<(u8, f32), String> {
    let mut parts = value.split(':');
    let _geo = parts.next();
    let streets = parts
        .next()
        .ok_or_else(|| format!("{field} geometric size {value:?} missing street count"))?
        .parse::<u8>()
        .map_err(|_| format!("{field} geometric size {value:?} has invalid street count"))?;
    let raw_max_pot_fraction = parts
        .next()
        .ok_or_else(|| format!("{field} geometric size {value:?} missing max pot fraction"))?;
    let max_pot_fraction = if raw_max_pot_fraction == "inf" || raw_max_pot_fraction == "infinity" {
        f32::INFINITY
    } else {
        raw_max_pot_fraction
            .parse::<f32>()
            .map_err(|_| format!("{field} geometric size {value:?} has invalid max pot fraction"))?
    };
    if parts.next().is_some() || max_pot_fraction.is_nan() || max_pot_fraction <= 0.0 {
        return Err(format!("{field} geometric size {value:?} is invalid"));
    }
    Ok((streets, max_pot_fraction))
}

fn parse_action_abstraction_json(value: &str) -> Result<ActionAbstraction, String> {
    let root: serde_json::Value = serde_json::from_str(value)
        .map_err(|error| format!("failed to parse action abstraction metadata: {error}"))?;
    let min_bet = json_u32(&root, "min_bet")?;
    let flop = parse_street_template_json(&root, "flop")?;
    let turn = parse_street_template_json(&root, "turn")?;
    let river = parse_street_template_json(&root, "river")?;
    let raise = root
        .get("raise")
        .ok_or_else(|| "action abstraction missing raise section".to_string())?;
    Ok(ActionAbstraction {
        min_bet,
        flop,
        turn,
        river,
        raise: RaisePolicy {
            raise_multiplier: json_f32(raise, "raise_multiplier")?,
            raise_sizes: json_string_array(raise, "raise_sizes")?
                .iter()
                .map(|value| {
                    parse_raise_size("metadata.action_abstraction_json.raise_sizes", value)
                })
                .collect::<Result<Vec<_>, _>>()?,
            max_raises_per_street: json_u32(raise, "max_raises_per_street")? as u8,
            shove_spr_threshold: json_f32(raise, "shove_spr_threshold")?,
            shove_commit_fraction: json_f32(raise, "shove_commit_fraction")?,
            add_all_in_threshold: json_f32(raise, "add_all_in_threshold")?,
            force_all_in_threshold: json_f32(raise, "force_all_in_threshold")?,
            merging_threshold: json_f32(raise, "merging_threshold")?,
        },
    })
}

fn parse_street_template_json(
    root: &serde_json::Value,
    key: &str,
) -> Result<StreetTemplate, String> {
    let value = root
        .get(key)
        .ok_or_else(|| format!("action abstraction missing {key} section"))?;
    Ok(StreetTemplate {
        first_bet_sizes: json_string_array(value, "first_bet_sizes")?
            .iter()
            .map(|value| parse_bet_size("metadata.action_abstraction_json.first_bet_sizes", value))
            .collect::<Result<Vec<_>, _>>()?,
        donk_bet_sizes: json_string_array(value, "donk_bet_sizes")?
            .iter()
            .map(|value| parse_bet_size("metadata.action_abstraction_json.donk_bet_sizes", value))
            .collect::<Result<Vec<_>, _>>()?,
    })
}

fn json_string_array(value: &serde_json::Value, key: &str) -> Result<Vec<String>, String> {
    value
        .get(key)
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("action abstraction field {key:?} must be an array"))?
        .iter()
        .map(|entry| {
            entry
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("action abstraction field {key:?} must contain strings"))
        })
        .collect()
}

fn json_u32(value: &serde_json::Value, key: &str) -> Result<u32, String> {
    let raw = value
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("action abstraction field {key:?} must be an unsigned integer"))?;
    u32::try_from(raw).map_err(|_| format!("action abstraction field {key:?} exceeds u32"))
}

fn json_f32(value: &serde_json::Value, key: &str) -> Result<f32, String> {
    let raw = value
        .get(key)
        .and_then(serde_json::Value::as_f64)
        .ok_or_else(|| format!("action abstraction field {key:?} must be a number"))?;
    if !raw.is_finite() {
        return Err(format!("action abstraction field {key:?} must be finite"));
    }
    Ok(raw as f32)
}

fn parse_pot_fraction(field: &str, value: &str) -> Result<f32, String> {
    let normalized = value.trim().to_ascii_lowercase();
    let (number, divisor) = if let Some(percent) = normalized.strip_suffix('%') {
        (percent, 100.0)
    } else if let Some(pot) = normalized.strip_suffix('p') {
        (pot, 1.0)
    } else {
        (normalized.as_str(), 1.0)
    };
    let fraction = parse_positive_f32(field, number)? / divisor;
    if fraction <= 0.0 {
        return Err(format!(
            "{field} pot fraction {value:?} must be greater than zero"
        ));
    }
    Ok(fraction)
}

fn parse_positive_f32(field: &str, value: &str) -> Result<f32, String> {
    let parsed = value
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("{field} value {value:?} is not a number"))?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(format!(
            "{field} value {value:?} must be finite and positive"
        ));
    }
    Ok(parsed)
}

fn validate_non_negative_finite(field: &str, value: f32) -> Result<f32, String> {
    if !value.is_finite() || value < 0.0 {
        Err(format!("{field} must be finite and non-negative"))
    } else {
        Ok(value)
    }
}

#[derive(Debug, Clone, Copy)]
struct WorkEstimate {
    private_infosets: u128,
    action_slots: u128,
    private_pairs: u128,
    terminal_pair_visits: u128,
    memory_regret_strategy_f32_mb: f64,
}

fn estimate_tree_work(tree: &PublicTree, oop_combos: usize, ip_combos: usize) -> WorkEstimate {
    let mut private_infosets = 0u128;
    let mut action_slots = 0u128;
    let mut terminals = 0u128;
    for node in &tree.nodes {
        match &node.kind {
            PublicNodeKind::Decision { actions, .. } => {
                let combos = match node.state.player {
                    Player::Oop => oop_combos,
                    Player::Ip => ip_combos,
                } as u128;
                private_infosets += combos;
                action_slots += combos * actions.len() as u128;
            }
            PublicNodeKind::Terminal { .. } => terminals += 1,
            PublicNodeKind::Chance(_) => {}
        }
    }
    let private_pairs = oop_combos as u128 * ip_combos as u128;
    let terminal_pair_visits = terminals * private_pairs;
    let memory_regret_strategy_f32_mb = action_slots as f64 * 2.0 * 4.0 / (1024.0 * 1024.0);
    WorkEstimate {
        private_infosets,
        action_slots,
        private_pairs,
        terminal_pair_visits,
        memory_regret_strategy_f32_mb,
    }
}

fn parse_player(value: &str) -> Result<Player, String> {
    match value.to_ascii_lowercase().as_str() {
        "oop" => Ok(Player::Oop),
        "ip" => Ok(Player::Ip),
        _ => Err(format!("invalid player {value:?}; expected oop or ip")),
    }
}

fn format_player(player: Player) -> String {
    match player {
        Player::Oop => "oop",
        Player::Ip => "ip",
    }
    .to_string()
}

fn parse_street(value: &str) -> Result<Street, String> {
    match value.to_ascii_lowercase().as_str() {
        "flop" => Ok(Street::Flop),
        "turn" => Ok(Street::Turn),
        "river" => Ok(Street::River),
        _ => Err(format!(
            "invalid street {value:?}; expected flop, turn, or river"
        )),
    }
}

fn format_street(street: Street) -> &'static str {
    match street {
        Street::Flop => "flop",
        Street::Turn => "turn",
        Street::River => "river",
    }
}

fn parse_cfr_variant(
    value: &str,
    alpha: f32,
    beta: f32,
    gamma: f32,
) -> Result<RealCfrVariant, String> {
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(format!(
            "invalid dcfr alpha {alpha}; expected finite value >= 0"
        ));
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(format!(
            "invalid dcfr beta {beta}; expected finite value >= 0"
        ));
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return Err(format!(
            "invalid dcfr gamma {gamma}; expected finite value >= 0"
        ));
    }
    match value.to_ascii_lowercase().as_str() {
        "cfr-plus" | "cfr+" => Ok(RealCfrVariant::CfrPlus),
        "dcfr" => Ok(RealCfrVariant::Dcfr { alpha, beta, gamma }),
        "dcfr-plus" | "dcfr+" => Ok(RealCfrVariant::DcfrPlus { alpha, gamma }),
        "pcfr-plus" | "pcfr+" => Ok(RealCfrVariant::PcfrPlus { gamma }),
        "pdcfr-plus" | "pdcfr+" => Ok(RealCfrVariant::PdcfrPlus { alpha, gamma }),
        _ => Err(format!(
            "invalid CFR variant {value:?}; expected cfr-plus, dcfr, dcfr-plus, pcfr-plus, or pdcfr-plus"
        )),
    }
}

fn parse_formatted_cfr_variant(value: &str) -> Result<RealCfrVariant, String> {
    let normalized = value.trim().to_ascii_lowercase();
    if normalized == "cfr-plus" || normalized == "cfr+" {
        return Ok(RealCfrVariant::CfrPlus);
    }
    if normalized.starts_with("pdcfr-plus(") {
        let alpha = parse_named_f32(&normalized, "alpha").unwrap_or(2.3);
        let gamma = parse_named_f32(&normalized, "gamma").unwrap_or(5.0);
        return parse_cfr_variant("pdcfr-plus", alpha, 0.0, gamma);
    }
    if normalized.starts_with("pcfr-plus(") {
        let gamma = parse_named_f32(&normalized, "gamma").unwrap_or(2.0);
        return parse_cfr_variant("pcfr-plus", 1.5, 0.0, gamma);
    }
    if normalized.starts_with("dcfr-plus(") {
        let alpha = parse_named_f32(&normalized, "alpha").unwrap_or(1.5);
        let gamma = parse_named_f32(&normalized, "gamma").unwrap_or(2.0);
        return parse_cfr_variant("dcfr-plus", alpha, 0.0, gamma);
    }
    if normalized.starts_with("dcfr(") {
        let alpha = parse_named_f32(&normalized, "alpha").unwrap_or(1.5);
        let beta = parse_named_f32(&normalized, "beta").unwrap_or(0.0);
        let gamma = parse_named_f32(&normalized, "gamma").unwrap_or(2.0);
        return parse_cfr_variant("dcfr", alpha, beta, gamma);
    }
    parse_cfr_variant(&normalized, 1.5, 0.0, 2.0)
}

fn parse_named_f32(value: &str, name: &str) -> Option<f32> {
    value
        .trim_end_matches(')')
        .split(['(', ','])
        .find_map(|part| {
            let (key, raw) = part.split_once('=')?;
            if key.trim() == name {
                raw.trim().parse::<f32>().ok()
            } else {
                None
            }
        })
}

fn format_cfr_variant(variant: RealCfrVariant) -> String {
    match variant {
        RealCfrVariant::CfrPlus => "cfr-plus".to_string(),
        RealCfrVariant::Dcfr { alpha, beta, gamma } => {
            format!("dcfr(alpha={alpha},beta={beta},gamma={gamma})")
        }
        RealCfrVariant::DcfrPlus { alpha, gamma } => {
            format!("dcfr-plus(alpha={alpha},gamma={gamma})")
        }
        RealCfrVariant::PcfrPlus { gamma } => {
            format!("pcfr-plus(gamma={gamma})")
        }
        RealCfrVariant::PdcfrPlus { alpha, gamma } => {
            format!("pdcfr-plus(alpha={alpha},gamma={gamma})")
        }
    }
}

fn parse_average_strategy(value: &str) -> Result<RealCfrAverageStrategy, String> {
    match value.to_ascii_lowercase().as_str() {
        "reach-weighted" | "reach" | "standard" => Ok(RealCfrAverageStrategy::ReachWeighted),
        "local" | "local-unweighted" | "reference" => Ok(RealCfrAverageStrategy::Local),
        _ => Err(format!(
            "invalid average strategy {value:?}; expected reach-weighted or local"
        )),
    }
}

fn format_average_strategy(value: RealCfrAverageStrategy) -> &'static str {
    match value {
        RealCfrAverageStrategy::ReachWeighted => "reach-weighted",
        RealCfrAverageStrategy::Local => "local",
    }
}

fn format_action(action: &ActionKind) -> String {
    match action {
        ActionKind::Check => "check".to_string(),
        ActionKind::Bet { amount } => format!("bet:{:.2}bb", *amount as f32 / 100.0),
        ActionKind::Call { amount } => format!("call:{:.2}bb", *amount as f32 / 100.0),
        ActionKind::Fold => "fold".to_string(),
        ActionKind::Raise { to } => format!("raise_to:{:.2}bb", *to as f32 / 100.0),
        ActionKind::AllIn { to } => format!("allin_to:{:.2}bb", *to as f32 / 100.0),
    }
}
