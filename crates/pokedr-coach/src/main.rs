use clap::Parser;
use pokedr_coach::config::CoachConfig;
use pokedr_coach::mcp::run_mcp_loop;
use pokedr_coach::runtime::CoachRuntime;
use pokedr_coach::store::CoachStore;
use std::io::{self, BufReader, BufWriter};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "pokedr-mcp",
    about = "Agent-Native Poker Chase coaching MCP server backed by pokedr-gto"
)]
struct Cli {
    /// Optional TOML configuration file
    #[arg(long)]
    config: Option<PathBuf>,
    /// SQLite database path for attempt history and L2 solve cache
    #[arg(long)]
    db: Option<PathBuf>,
    /// PreflopFlopAvgNet (.pdrpfvn) model path
    #[arg(long)]
    pfvn: Option<PathBuf>,
    /// Flop-End ValueNet (.pdrvn, e.g. PDRVN016-ICM) model path
    #[arg(long)]
    flop_vnet: Option<PathBuf>,
    /// Flop Critic (.pdrcr2) model path
    #[arg(long)]
    flop_critic: Option<PathBuf>,
    /// Turn Critic (.pdrcr2) model path
    #[arg(long)]
    turn_critic: Option<PathBuf>,
    /// Optional Turn-Root Safe ValueNet (.pdrvn)
    #[arg(long)]
    safe_turn_vnet: Option<PathBuf>,
    /// Optional River-Root Safe ValueNet (.pdrvn)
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
        cli.flop_vnet,
        cli.flop_critic,
        cli.turn_critic,
        cli.safe_turn_vnet,
        cli.safe_river_vnet,
        cli.threads,
    )?;

    if let Some(n) = cfg.threads {
        if n > 0 {
            let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
        }
    }

    let store = CoachStore::open(&cfg.db_path)?;
    eprintln!(
        "[pokedr-mcp] starting stdio MCP server (db={}, pfvn={:?}, flop_vnet={:?})",
        cfg.db_path.display(),
        cfg.pfvn_path.as_ref().and_then(|p| p.file_name()),
        cfg.flop_vnet_path.as_ref().and_then(|p| p.file_name()),
    );

    let rt = CoachRuntime::start(cfg, store);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::new(stdin.lock());
    let writer = BufWriter::new(stdout.lock());
    run_mcp_loop(rt, reader, writer)
}
