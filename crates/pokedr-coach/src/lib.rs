pub mod config;
pub mod drill;
pub mod factsheet;
pub mod mcp;
pub mod meta;
pub mod preset;
pub mod runtime;
pub mod simplify;
pub mod spar;
pub mod spot;
pub mod store;

use std::io::{self, BufReader, BufWriter};

/// Start the stdio JSON-RPC 2.0 MCP server from a resolved [`config::CoachConfig`].
pub fn run_mcp_stdio(cfg: config::CoachConfig) -> Result<(), String> {
    if let Some(n) = cfg.threads {
        if n > 0 {
            let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
        }
    }

    let store = store::CoachStore::open(&cfg.db_path)?;
    let pfvn_lbl = cfg
        .pfvn_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .or_else(|| {
            pokedr_agent::embedded_models::pfvn_bytes().map(|(n, _)| format!("embedded:{n}"))
        });
    let flop_lbl = cfg
        .flop_vnet_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .or_else(|| {
            pokedr_agent::embedded_models::flop_vnet_bytes().map(|(n, _)| format!("embedded:{n}"))
        });
    eprintln!(
        "[pokedr-mcp] starting stdio MCP server (db={}, pfvn={:?}, flop_vnet={:?}, embedded={})",
        cfg.db_path.display(),
        pfvn_lbl,
        flop_lbl,
        pokedr_agent::embedded_models::IS_EMBEDDED,
    );

    let rt = runtime::CoachRuntime::start(cfg, store);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::new(stdin.lock());
    let writer = BufWriter::new(stdout.lock());
    mcp::run_mcp_loop(rt, reader, writer)
}
