use clap::Parser;
use pokedr_coach::config::CoachConfig;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "pokedr-mcp",
    version,
    about = "Agent-Native Poker Chase coaching MCP server backed by pokedr-gto"
)]
struct Cli {
    /// Optional TOML configuration file
    #[arg(long)]
    config: Option<PathBuf>,
    /// SQLite database path for attempt history and L2 solve cache
    #[arg(long)]
    db: Option<PathBuf>,
    /// PreflopFlopAvgNet (.pdrpfvn) model path (overrides embedded model)
    #[arg(long)]
    pfvn: Option<PathBuf>,
    /// Optional 3-way PreflopFlopAvgNet (.pdrpf3w) model path (overrides embedded model)
    #[arg(long)]
    pfvn_3w: Option<PathBuf>,
    /// Flop-End ValueNet (.pdrvn, e.g. PDRVN016-ICM) model path (overrides embedded model)
    #[arg(long)]
    flop_vnet: Option<PathBuf>,
    /// Optional 3-way Multiway Flop-End ValueNet (.pdrmwf) model path (overrides embedded model)
    #[arg(long)]
    mw_flop_vnet: Option<PathBuf>,
    /// Flop Critic (.pdrcr2) model path (overrides embedded model)
    #[arg(long)]
    flop_critic: Option<PathBuf>,
    /// Turn Critic (.pdrcr2) model path (overrides embedded model)
    #[arg(long)]
    turn_critic: Option<PathBuf>,
    /// Optional Turn-Root Safe ValueNet (.pdrvn) (overrides embedded model)
    #[arg(long)]
    safe_turn_vnet: Option<PathBuf>,
    /// Optional River-Root Safe ValueNet (.pdrvn) (overrides embedded model)
    #[arg(long)]
    safe_river_vnet: Option<PathBuf>,
    /// Rayon worker thread count
    #[arg(long)]
    threads: Option<usize>,
}

fn main() -> Result<(), String> {
    let cli = Cli::parse();
    let cfg = CoachConfig::load_with_overrides(
        cli.config.as_deref(),
        cli.db,
        cli.pfvn,
        cli.pfvn_3w,
        cli.flop_vnet,
        cli.mw_flop_vnet,
        cli.flop_critic,
        cli.turn_critic,
        cli.safe_turn_vnet,
        cli.safe_river_vnet,
        cli.threads,
    )?;
    pokedr_coach::run_mcp_stdio(cfg)
}
