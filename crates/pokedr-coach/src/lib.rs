pub mod config;
pub mod drill;
pub mod factsheet;
pub mod hand_history;
pub mod mcp;
pub mod meta;
pub mod multiway_postflop;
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
    let pfvn_3w_lbl = cfg
        .pfvn_3w_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .or_else(|| {
            pokedr_agent::embedded_models::pfvn_3w_bytes().map(|(n, _)| format!("embedded:{n}"))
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
    let mw_flop_lbl = cfg
        .mw_flop_vnet_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .or_else(|| {
            pokedr_agent::embedded_models::mw_flop_vnet_bytes()
                .map(|(n, _)| format!("embedded:{n}"))
        });
    eprintln!(
        "[pokedr-mcp] starting stdio MCP server (db={}, pfvn={:?}, pfvn_3w={:?}, flop_vnet={:?}, mw_flop_vnet={:?}, embedded={})",
        cfg.db_path.display(),
        pfvn_lbl,
        pfvn_3w_lbl,
        flop_lbl,
        mw_flop_lbl,
        pokedr_agent::embedded_models::IS_EMBEDDED,
    );

    let rt = runtime::CoachRuntime::start(cfg, store);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::new(stdin.lock());
    let writer = BufWriter::new(stdout.lock());
    mcp::run_mcp_loop(rt, reader, writer)
}

/// Run batch Hand History import & GTO/ICM/Rake review from CLI (`pokedr-cli review-hh`).
pub fn run_review_hh_cli(
    cfg: config::CoachConfig,
    req: &hand_history::ImportHhRequest,
    json_output: bool,
) -> Result<(), String> {
    if let Some(n) = cfg.threads {
        if n > 0 {
            let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
        }
    }
    let store = store::CoachStore::open(&cfg.db_path)?;
    let rt = runtime::CoachRuntime::start(cfg, store);
    let resp = hand_history::import_and_review_hh(&rt, req)?;

    if json_output {
        let s = serde_json::to_string_pretty(&resp).map_err(|e| format!("serialize error: {e}"))?;
        println!("{s}");
        return Ok(());
    }

    println!(
        "=== pokedr-gto Hand History Review ({} parsed, {} failed) ===",
        resp.hands_parsed, resp.hands_failed
    );
    for err in &resp.parse_errors {
        println!("  [parse error #{}] {}: {}", err.hand_index, err.snippet, err.error);
    }
    println!(
        "Decisions: total={}, analyzed={}, skipped_multiway={}, skipped_filter_or_limit={}, recorded={}",
        resp.decisions_total,
        resp.decisions_analyzed,
        resp.decisions_skipped_multiway,
        resp.decisions_skipped_filter_or_limit,
        resp.attempts_recorded
    );
    if let Some(ref sum) = resp.summary {
        println!(
            "Summary ({}): total_loss={:.3} {}, avg_loss={:.3} {} ({:.1} {}/100 dec) | blunders={} mistakes={} minor={} optimal={}",
            sum.ev_unit,
            sum.total_ev_loss,
            sum.ev_unit,
            sum.avg_ev_loss,
            sum.ev_unit,
            sum.ev_loss_per_100_decisions,
            sum.ev_unit,
            sum.blunders,
            sum.mistakes,
            sum.minor_or_indifferent,
            sum.optimal
        );
        for (st, stat) in &sum.by_street {
            println!(
                "  {:<8} n={:<3} total={:.3} {} avg={:.3} {} (blunders={}, mistakes={})",
                st, stat.decisions, stat.total_ev_loss, sum.ev_unit, stat.avg_ev_loss, sum.ev_unit, stat.blunders, stat.mistakes
            );
        }
    }
    println!();
    for h in &resp.hands {
        let board_s = if h.board.is_empty() {
            "-".to_string()
        } else {
            h.board.join(" ")
        };
        println!(
            "Hand #{} [{} / {} / {}-max] Hero={} {} | Board: {}",
            h.hand_id, h.site, h.resolved_preset, h.players, h.hero_seat, h.hero_hand, board_s
        );
        for d in &h.decisions {
            if let Some(ref reason) = d.skipped_reason {
                println!(
                    "  [{:<7}] pot={:.1}BB hero={:<20} -> SKIPPED ({})",
                    d.street, d.pot_bb, d.hero_actual_label, reason
                );
            } else if let Some(ref e) = d.error {
                println!(
                    "  [{:<7}] pot={:.1}BB hero={:<20} -> ERROR ({})",
                    d.street, d.pot_bb, d.hero_actual_label, e
                );
            } else {
                let best = d.best_action.as_deref().unwrap_or("-");
                let freq_pct = d.hero_action_freq.map(|f| f * 100.0).unwrap_or(0.0);
                let loss = d.ev_loss.unwrap_or(0.0);
                let sev = d.severity.as_deref().unwrap_or("-");
                println!(
                    "  [{:<7}] pot={:.1}BB hero={:<20} best={:<20} freq={:5.1}% loss={:.3}{} [{}]",
                    d.street, d.pot_bb, d.hero_actual_label, best, freq_pct, loss, d.ev_unit, sev
                );
            }
        }
    }
    Ok(())
}
