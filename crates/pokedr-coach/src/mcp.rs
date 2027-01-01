use crate::drill::{SpotGenRequest, generate_spot};
use crate::factsheet::{
    AnalyzeRequest, CompareOverrides, InspectQuery, analyze_spot, compare_spots,
    inspect_cached_spot,
};
use crate::hand_history::{ImportHhRequest, import_and_review_hh};
use crate::preset::{all_presets_resource_json, poker_chase_resource_json};
use crate::runtime::CoachRuntime;
use crate::spar::{PlayStartRequest, PlayStepRequest, start_spar_hand, step_spar_hand};
use crate::spot::Precision;
use crate::store::RecordAttemptInput;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::sync::Arc;

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

/// Run the newline-delimited JSON-RPC 2.0 MCP server loop over arbitrary reader/writer streams.
pub fn run_mcp_loop<R: BufRead, W: Write>(
    rt: Arc<CoachRuntime>,
    reader: R,
    mut writer: W,
) -> Result<(), String> {
    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("stdin read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_resp = JsonRpcResponse {
                    jsonrpc: "2.0",
                    id: Value::Null,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32700,
                        message: format!("Parse error: {e}"),
                    }),
                };
                write_json_line(&mut writer, &err_resp)?;
                continue;
            }
        };

        // Notifications have no `id` and must NOT produce a response.
        let Some(id) = req.id else {
            continue;
        };

        let resp = handle_request(&rt, id, &req.method, req.params);
        write_json_line(&mut writer, &resp)?;
    }
    Ok(())
}

fn write_json_line<W: Write>(writer: &mut W, resp: &JsonRpcResponse) -> Result<(), String> {
    let encoded = serde_json::to_string(resp).map_err(|e| format!("serialize error: {e}"))?;
    writer
        .write_all(encoded.as_bytes())
        .and_then(|_| writer.write_all(b"\n"))
        .and_then(|_| writer.flush())
        .map_err(|e| format!("stdout write error: {e}"))
}

fn handle_request(
    rt: &CoachRuntime,
    id: Value,
    method: &str,
    params: Value,
) -> JsonRpcResponse {
    match method {
        "initialize" => {
            let client_ver = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("2024-11-05");
            let negotiated = match client_ver {
                "2025-03-26" | "2024-11-05" => client_ver,
                _ => "2024-11-05",
            };
            ok_resp(
                id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {},
                        "resources": {}
                    },
                    "serverInfo": {
                        "name": "pokedr-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )
        }
        "ping" => ok_resp(id, json!({})),
        "tools/list" => ok_resp(id, json!({ "tools": tools_catalog() })),
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let res = dispatch_tool(rt, name, args);
            match res {
                Ok(val) => {
                    let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                    ok_resp(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "structuredContent": val,
                            "isError": false
                        }),
                    )
                }
                Err(msg) => ok_resp(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": msg }],
                        "isError": true
                    }),
                ),
            }
        }
        "resources/list" => ok_resp(
            id,
            json!({
                "resources": [
                    {
                        "uri": "pokedr://presets/all",
                        "name": "All Online Poker Site Presets",
                        "description": "Catalog of supported Cash/Fast-Fold (Ten-Four Normal 5%/4bb, Ten-Four Expert 5%/0.6bb, NL50, NL500, GGPoker, Unraked ChipEV) and SNG/MTT (Poker Chase Legend Base & Season) presets.",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "pokedr://presets/poker-chase",
                        "name": "Poker Chase Presets & Blind Schedule",
                        "description": "Exact Poker Chase Legend Match payouts (Base/Season), Lv1-16 blinds/antes, and equal-stack BF table.",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "pokedr://user/leaks",
                        "name": "User Leak Report",
                        "description": "Aggregated EV loss statistics across recorded coaching attempts.",
                        "mimeType": "application/json"
                    }
                ]
            }),
        ),
        "resources/read" => {
            let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
            match read_resource(rt, uri) {
                Ok(val) => {
                    let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                    ok_resp(
                        id,
                        json!({
                            "contents": [{
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": text
                            }]
                        }),
                    )
                }
                Err(msg) => err_resp(id, -32602, msg),
            }
        }
        other => err_resp(id, -32601, format!("Method not found: {other}")),
    }
}

fn read_resource(rt: &CoachRuntime, uri: &str) -> Result<Value, String> {
    match uri {
        "pokedr://presets/all" => Ok(all_presets_resource_json()),
        "pokedr://presets/poker-chase" => Ok(poker_chase_resource_json()),
        "pokedr://user/leaks" => {
            let rep = rt.store.leak_report(None, None, None)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }
        other => Err(format!("unknown resource uri: {other}")),
    }
}

fn dispatch_tool(rt: &CoachRuntime, name: &str, args: Value) -> Result<Value, String> {
    match name {
        "coach_status" => serde_json::to_value(rt.status()).map_err(|e| e.to_string()),
        "coach_spot_gen" => {
            let req: SpotGenRequest = serde_json::from_value(args)
                .map_err(|e| format!("invalid coach_spot_gen args: {e}"))?;
            let resp = generate_spot(rt, &req)?;
            serde_json::to_value(resp).map_err(|e| e.to_string())
        }
        "coach_analyze" => {
            let req: AnalyzeRequest = serde_json::from_value(args)
                .map_err(|e| format!("invalid coach_analyze args: {e}"))?;
            let fs = analyze_spot(rt, &req)?;
            serde_json::to_value(fs).map_err(|e| e.to_string())
        }
        "coach_inspect" => {
            #[derive(Deserialize)]
            struct InspectArgs {
                spot_id: String,
                query: InspectQuery,
            }
            let a: InspectArgs = serde_json::from_value(args)
                .map_err(|e| format!("invalid coach_inspect args: {e}"))?;
            inspect_cached_spot(rt, &a.spot_id, &a.query)
        }
        "coach_compare" => {
            #[derive(Deserialize)]
            struct CompareArgs {
                base_spot_id: String,
                overrides: CompareOverrides,
                #[serde(default)]
                precision: Precision,
            }
            let a: CompareArgs = serde_json::from_value(args)
                .map_err(|e| format!("invalid coach_compare args: {e}"))?;
            compare_spots(rt, &a.base_spot_id, &a.overrides, a.precision)
        }
        "coach_play_start" => {
            let req: PlayStartRequest = serde_json::from_value(args)
                .map_err(|e| format!("invalid coach_play_start args: {e}"))?;
            let resp = start_spar_hand(rt, &req)?;
            serde_json::to_value(resp).map_err(|e| e.to_string())
        }
        "coach_play_step" => {
            let req: PlayStepRequest = serde_json::from_value(args)
                .map_err(|e| format!("invalid coach_play_step args: {e}"))?;
            let resp = step_spar_hand(rt, &req)?;
            serde_json::to_value(resp).map_err(|e| e.to_string())
        }
        "coach_record_attempt" => {
            let inp: RecordAttemptInput = serde_json::from_value(args)
                .map_err(|e| format!("invalid coach_record_attempt args: {e}"))?;
            let res = rt.store.record_attempt(&inp)?;
            serde_json::to_value(res).map_err(|e| e.to_string())
        }
        "coach_leak_report" => {
            #[derive(Deserialize, Default)]
            struct LeakArgs {
                limit: Option<usize>,
                preset: Option<String>,
                theme: Option<String>,
            }
            let a: LeakArgs = serde_json::from_value(args)
                .map_err(|e| format!("invalid coach_leak_report args: {e}"))?;
            let rep = rt
                .store
                .leak_report(a.limit, a.preset.as_deref(), a.theme.as_deref())?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }
        "coach_import_hh" => {
            let req: ImportHhRequest = serde_json::from_value(args)
                .map_err(|e| format!("invalid coach_import_hh args: {e}"))?;
            let resp = import_and_review_hh(rt, &req)?;
            serde_json::to_value(resp).map_err(|e| e.to_string())
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

fn ok_resp(id: Value, result: Value) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: "2.0",
        id,
        result: Some(result),
        error: None,
    }
}

fn err_resp(id: Value, code: i32, message: String) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: "2.0",
        id,
        result: None,
        error: Some(JsonRpcError { code, message }),
    }
}

fn tools_catalog() -> Value {
    Value::Array(vec![
        json!({
            "name": "coach_status",
            "description": "Check model warmup status, loaded neural nets, RAM/disk cache stats, and SQLite attempt counts.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "coach_spot_gen",
            "description": "Generate an answer-free Poker Chase training spot (T1..T5, weakest leak transfer, or mixed). Returns spot_id, table state, and legal actions with NO solver EVs or frequencies.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "theme": {
                        "type": "string",
                        "enum": ["T1_deep_bf", "T2_mid_10_25bb", "T3_asym_stacks", "T4_postflop_icm", "T5_exploit", "weakest", "mixed"],
                        "default": "mixed"
                    },
                    "preset": {
                        "type": "string",
                        "enum": ["legend_base", "legend_season", "chipev"],
                        "default": "legend_base"
                    },
                    "street": { "type": "string", "enum": ["auto", "preflop", "postflop"] },
                    "players": { "type": "integer", "minimum": 2, "maximum": 6 },
                    "seed": { "type": "integer" }
                }
            }
        }),
        json!({
            "name": "coach_analyze",
            "description": "Solve a 2..9-max preflop (including 3-way flops when preflop_3way_v1.pdrpf3w is loaded) or HU / 3-way postflop spot across Cash/Fast-Fold (Ten-Four Normal 5%/4bb, Ten-Four Expert 5%/0.6bb, NL50, NL500, GGPoker, Unraked ChipEV) or ICM/FGS tournaments (Poker Chase Legend Base/Season or custom payouts) and return a grounded Fact Sheet JSON with EV, EV loss, physical EV decomposition, BF matrix, neighbor thresholds, range buckets, blocker/draw anatomy, and contrastive diffs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spot_id": { "type": "string" },
                    "spot": {
                        "type": "object",
                        "description": "Custom SpotInput when reviewing a real hand instead of a generated spot_id.",
                        "properties": {
                            "preset": {
                                "type": "string",
                                "description": "Format preset: legend_base, legend_season, t4_normal, t4_expert, cash_nl50, cash_nl500, gg_nl50, or chipev.",
                                "default": "legend_base"
                            },
                            "custom_payouts": { "type": "array", "items": { "type": "number" } },
                            "table": {
                                "type": "object",
                                "properties": {
                                    "stacks_bb": { "type": "array", "items": { "type": "number" } },
                                    "stacks": { "type": "array", "items": { "type": "integer" } },
                                    "level": { "type": "integer", "minimum": 1, "maximum": 16 },
                                    "sb": { "type": "integer" },
                                    "bb": { "type": "integer" },
                                    "ante": { "type": "integer" },
                                    "bb_ante": { "type": "integer" },
                                    "fgs_depth": { "type": "integer", "minimum": 0, "maximum": 2 },
                                    "allow_any_seat_limp": { "type": "boolean" },
                                    "max_flop_players": { "type": "integer", "minimum": 2, "maximum": 3, "description": "Max non-all-in players allowed to see a flop (2=HU, 3=3-way when 3-way model is loaded; auto-enabled on 3+ player tables when preflop_3way_v1.pdrpf3w is available)." },
                                    "rake_rate": { "type": "number", "description": "Fractional cash rake rate in [0.0, 1.0), e.g. 0.05 for 5%." },
                                    "rake_cap_bb": { "type": "number", "description": "Cash rake cap in BB, e.g. 4.0 (T4 Normal) or 0.6 (T4 Expert / NL500)." },
                                    "no_flop_no_drop": { "type": "boolean", "default": true },
                                    "open_size_bb": { "type": "number", "description": "Optional explicit preflop open sizing in BB (e.g. 2.5)." }
                                }
                            },
                            "hero": {
                                "type": "object",
                                "required": ["seat", "hand"],
                                "properties": {
                                    "seat": { "type": "string" },
                                    "hand": { "type": "string" }
                                }
                            },
                            "street": { "type": "string", "enum": ["preflop", "flop", "turn", "river"], "default": "preflop" },
                            "preflop_history": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "required": ["action"],
                                    "properties": {
                                        "seat": { "type": "string" },
                                        "action": { "type": "string" },
                                        "to_bb": { "type": "number" },
                                        "to_chips": { "type": "integer" }
                                    }
                                }
                            },
                            "postflop": {
                                "type": "object",
                                "properties": {
                                    "board": { "type": "array", "items": { "type": "string" } },
                                    "history": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "required": ["street", "action"],
                                            "properties": {
                                                "street": { "type": "string" },
                                                "seat": { "type": "string" },
                                                "action": { "type": "string" },
                                                "amount_bb": { "type": "number" },
                                                "amount_chips": { "type": "integer" },
                                                "amount_pct_pot": { "type": "number" }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    "hero_action": { "type": "string", "description": "Optional chosen action to grade against solver EV." },
                    "precision": { "type": "string", "enum": ["fast", "standard", "deep"], "default": "standard" },
                    "include_chipev_diff": { "type": "boolean", "default": true },
                    "include_static_icm_diff": { "type": "string", "enum": ["auto", "always", "never"], "default": "auto" },
                    "include_meta_matrix": { "type": "boolean", "default": true, "description": "Include 3-archetype ICM-comprehension Meta Payoff Matrix (gto_icm, overfold_reg, chipev_fish) and RP std-dev." }
                }
            }
        }),
        json!({
            "name": "coach_inspect",
            "description": "Sub-millisecond drill-down on a RAM-cached solved spot: query another hand, full 169 class grid, bucket breakdown, or a child decision node.",
            "inputSchema": {
                "type": "object",
                "required": ["spot_id", "query"],
                "properties": {
                    "spot_id": { "type": "string" },
                    "query": {
                        "type": "object",
                        "required": ["kind"],
                        "properties": {
                            "kind": { "type": "string", "enum": ["hand", "class_grid", "bucket_detail", "child_node"] },
                            "hand": { "type": "string" },
                            "bucket": { "type": "string" },
                            "node_key": { "type": "string" },
                            "action_taken": { "type": "string" }
                        }
                    }
                }
            }
        }),
        json!({
            "name": "coach_compare",
            "description": "What-if contrastive comparison and Node-Locking: re-solve a cached spot with overridden preset, fgs_depth, stacks_bb, board, hero_hand, allow_any_seat_limp, max_flop_players (2 vs 3), or opponent node_lock (gto_icm / overfold_reg / chipev_fish / mixed_2600 / custom fold_delta, call_delta, suppress_raises).",
            "inputSchema": {
                "type": "object",
                "required": ["base_spot_id", "overrides"],
                "properties": {
                    "base_spot_id": { "type": "string" },
                    "overrides": {
                        "type": "object",
                        "properties": {
                            "preset": { "type": "string" },
                            "fgs_depth": { "type": "integer", "minimum": 0, "maximum": 2 },
                            "stacks_bb": { "type": "array", "items": { "type": "number" } },
                            "board": { "type": "array", "items": { "type": "string" } },
                            "hero_hand": { "type": "string" },
                            "hero_seat": { "type": "string" },
                            "allow_any_seat_limp": { "type": "boolean" },
                            "max_flop_players": { "type": "integer", "minimum": 2, "maximum": 3 },
                            "rake_rate": { "type": "number" },
                            "rake_cap_bb": { "type": "number" },
                            "no_flop_no_drop": { "type": "boolean" },
                            "node_lock": {
                                "type": "object",
                                "properties": {
                                    "opponent_profile": { "type": "string", "enum": ["gto_icm", "overfold_reg", "chipev_fish", "mixed_2600", "custom"] },
                                    "target_node_key": { "type": "string" },
                                    "fold_delta": { "type": "number" },
                                    "call_delta": { "type": "number" },
                                    "suppress_raises": { "type": "boolean" }
                                }
                            }
                        }
                    },
                    "precision": { "type": "string", "enum": ["fast", "standard", "deep"], "default": "standard" }
                }
            }
        }),
        json!({
            "name": "coach_play_start",
            "description": "Start a full-hand Poker Chase sparring hand (3-6 players preflop -> HU postflop) against AI opponents of a chosen ICM meta profile (gto_icm / overfold_reg / chipev_fish / mixed_2600).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string", "enum": ["legend_base", "legend_season", "chipev"], "default": "legend_base" },
                    "players": { "type": "integer", "minimum": 3, "maximum": 6, "default": 6 },
                    "level": { "type": "integer", "minimum": 1, "maximum": 16 },
                    "stacks_bb": { "type": "array", "items": { "type": "number" } },
                    "hero_seat": { "type": "string" },
                    "opponent_meta": { "type": "string", "enum": ["gto_icm", "overfold_reg", "chipev_fish", "mixed_2600"], "default": "gto_icm" },
                    "seed": { "type": "integer" }
                }
            }
        }),
        json!({
            "name": "coach_play_step",
            "description": "Submit Hero's action in an active sparring hand. Advances AI opponents and streets until Hero's next decision or hand completion (returning full decisions_audit and worst_decision_spot_id).",
            "inputSchema": {
                "type": "object",
                "required": ["hand_id", "action"],
                "properties": {
                    "hand_id": { "type": "string" },
                    "action": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "coach_record_attempt",
            "description": "Persist a user's evaluated coaching attempt and reasoning bias tags into local SQLite for leak tracking and weakest-concept drill scheduling.",
            "inputSchema": {
                "type": "object",
                "required": ["spot_id", "theme", "concept_bucket", "street", "position", "stack_role", "eff_bb", "chosen_action", "best_action", "ev_loss_pt", "severity"],
                "properties": {
                    "spot_id": { "type": "string" },
                    "preset": { "type": "string", "default": "legend_base" },
                    "theme": { "type": "string" },
                    "concept_bucket": { "type": "string" },
                    "street": { "type": "string" },
                    "position": { "type": "string" },
                    "stack_role": { "type": "string" },
                    "eff_bb": { "type": "number" },
                    "chosen_action": { "type": "string" },
                    "best_action": { "type": "string" },
                    "ev_loss_pt": { "type": "number" },
                    "severity": { "type": "string" },
                    "bias_tags": { "type": "array", "items": { "type": "string" } },
                    "note": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "coach_leak_report",
            "description": "Aggregate recorded user attempts by concept bucket, theme, stack role, street, position, and bias tag with recent trend and estimated RP/game loss.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 5000 },
                    "preset": { "type": "string" },
                    "theme": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "coach_import_hh",
            "description": "Import and batch-review online poker hand histories (Ten-Four / T4, PokerStars Cash/Zoom/MTT, GGPoker Rush & Cash, KKPoker, PokerTracker/HM3 text exports) from raw text or a file/directory path. Extracts every Hero decision point across Preflop/Flop/Turn/River, solves HU and (when 3-way models are loaded) 3-way spots with exact NFND capped rake or ICM/FGS, flags 4-way+ (or unsupported 3-way) postflop spots honestly, and returns EV loss summary, top mistakes (with spot_id for coach_inspect/coach_compare), and optional SQLite leak logging.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Raw hand history text (single hand or multi-hand dump)." },
                    "path": { "type": "string", "description": "Path to a .txt/.hh hand history file or directory of hand history files." },
                    "preset": {
                        "type": "string",
                        "description": "Preset name or 'auto' (auto-detects t4_normal, t4_expert, cash_nl50, cash_nl500, gg_nl50, legend_base, legend_season, chipev).",
                        "default": "auto"
                    },
                    "custom_payouts": { "type": "array", "items": { "type": "number" } },
                    "rake_rate": { "type": "number" },
                    "rake_cap_bb": { "type": "number" },
                    "no_flop_no_drop": { "type": "boolean" },
                    "hero_name": { "type": "string", "description": "Optional Hero player name override if not inferred from 'Dealt to'." },
                    "analyze": { "type": "boolean", "default": true, "description": "If false, parse-only preview without running solver." },
                    "precision": { "type": "string", "enum": ["fast", "standard", "deep"], "default": "fast" },
                    "max_decisions": { "type": "integer", "minimum": 1, "maximum": 500, "default": 12 },
                    "streets": { "type": "array", "items": { "type": "string", "enum": ["preflop", "flop", "turn", "river"] } },
                    "min_pot_bb": { "type": "number" },
                    "record_attempts": { "type": "boolean", "default": false, "description": "Log all analyzed decisions into SQLite coach.db for coach_leak_report." }
                }
            }
        }),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CoachConfig;
    use crate::store::CoachStore;
    use std::io::Cursor;
    use std::time::Instant;

    #[test]
    fn mcp_initialize_and_tools_list_return_immediately_without_blocking() {
        let mut cfg = CoachConfig::default();
        cfg.pfvn_path = None;
        cfg.pfvn_3w_path = None;
        cfg.flop_vnet_path = None;
        cfg.mw_flop_vnet_path = None;
        cfg.flop_critic_path = None;
        cfg.turn_critic_path = None;
        cfg.safe_turn_vnet_path = None;
        cfg.safe_river_vnet_path = None;
        cfg.preflop_pack_path = None;
        cfg.preflop_policy_path = None;
        let store = CoachStore::open_in_memory().unwrap();
        let rt = CoachRuntime::start(cfg, store);

        let input = concat!(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#, "\n",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}"#, "\n",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#, "\n",
            r#"{"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"pokedr://presets/poker-chase"}}"#, "\n",
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"coach_spot_gen","arguments":{"theme":"T2_mid_10_25bb","seed":42}}}"#, "\n"
        );
        let t0 = Instant::now();
        let mut out = Vec::new();
        run_mcp_loop(rt, Cursor::new(input.as_bytes()), &mut out).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(elapsed_ms < 500.0, "MCP handshake took too long: {elapsed_ms}ms");

        let lines: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        // 4 responses (notification produces no response)
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], "pokedr-mcp");
        assert!(lines[0]["result"]["capabilities"].get("prompts").is_none());
        assert_eq!(lines[1]["result"]["tools"].as_array().unwrap().len(), 10);
        assert!(lines[2]["result"]["contents"][0]["text"].as_str().unwrap().contains("legend_base"));
        let spot_val = &lines[3]["result"]["structuredContent"];
        assert!(spot_val["spot_id"].as_str().unwrap().starts_with("sp_"));
        // Verify answer-free guarantee: no EV or frequency fields in spot_gen response
        assert!(spot_val.get("hero_decision").is_none());
        assert!(spot_val.get("bf_matrix").is_none());
    }
}
