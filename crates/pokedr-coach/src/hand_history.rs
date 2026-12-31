//! Universal Online Poker Hand History Parser & Batch GTO/ICM/Rake Review Engine.
//!
//! Supports standard text hand history formats exported by:
//! - **Ten-Four (T4)** (GTO Wizard / PokerStars-compatible text export; Normal 5%/4bb & Expert 5%/0.6bb)
//! - **PokerStars** (Cash / Zoom / MTT / SNG)
//! - **GGPoker** (Rush & Cash / Regular Cash / MTT)
//! - **KKPoker / PokerTracker / Hold'em Manager** (PokerStars-compatible text exports)
//!
//! Extracts every Hero decision point across Preflop, Flop, Turn, and River into canonical
//! `SpotInput` instances, solves them via `analyze_spot` (with exact NFND capped rake or ICM/FGS),
//! flags 3-way+ postflop nodes honestly as `multiway_postflop_out_of_scope`, and optionally
//! logs all reviewed decisions directly into SQLite (`coach.db`) for leak aggregation.

use crate::factsheet::{ActionEvalRow, AnalyzeRequest, analyze_spot};
use crate::preset::PayoutPreset;
use crate::runtime::CoachRuntime;
use crate::spot::{
    HeroSpec, PostflopActionInput, PostflopSpec, Precision, PreflopActionInput, SpotInput,
    SpotStreet, TableSpec, seat_names_for_n,
};
use crate::store::RecordAttemptInput;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportHhRequest {
    /// Raw hand history text (single hand or multi-hand dump). Either `text` or `path` is required.
    #[serde(default)]
    pub text: Option<String>,
    /// Path to a `.txt` hand history file or directory containing `.txt` files.
    #[serde(default)]
    pub path: Option<String>,
    /// Format preset (`"auto"`, `"t4_normal"`, `"t4_expert"`, `"cash_nl50"`, `"cash_nl500"`,
    /// `"gg_nl50"`, `"chipev"`, `"legend_base"`, `"legend_season"`). Defaults to `"auto"`.
    #[serde(default = "default_auto_preset")]
    pub preset: String,
    /// Optional explicit signed RP payouts (overrides `preset` when provided).
    #[serde(default)]
    pub custom_payouts: Option<Vec<f64>>,
    /// Optional explicit rake rate override (e.g. `0.05` for 5%).
    #[serde(default)]
    pub rake_rate: Option<f32>,
    /// Optional explicit rake cap override in BB (e.g. `4.0` for T4 Normal, `0.6` for T4 Expert).
    #[serde(default)]
    pub rake_cap_bb: Option<f32>,
    /// Optional No-Flop-No-Drop override (`true` by default).
    #[serde(default)]
    pub no_flop_no_drop: Option<bool>,
    /// Optional Hero player name override (if omitted, uses `Dealt to <Hero> [...]`).
    #[serde(default)]
    pub hero_name: Option<String>,
    /// If `true` (default), solve Hero decision points; if `false`, parse-only preview.
    #[serde(default = "default_true_hh")]
    pub analyze: bool,
    /// Solve precision (`"fast"`, `"standard"`, `"deep"`). Defaults to `"fast"` for batch speed.
    #[serde(default = "default_fast_precision")]
    pub precision: Precision,
    /// Max number of Hero decisions to solve in this call (default `12`; protects latency on huge dumps).
    #[serde(default)]
    pub max_decisions: Option<usize>,
    /// Optional filter to analyze only specific streets (e.g. `["preflop", "flop"]`).
    #[serde(default)]
    pub streets: Option<Vec<String>>,
    /// Optional filter: skip decisions with pot strictly below `min_pot_bb`.
    #[serde(default)]
    pub min_pot_bb: Option<f64>,
    /// If `true`, record every analyzed Hero decision into SQLite `coach.db` for `coach_leak_report`.
    #[serde(default)]
    pub record_attempts: bool,
}

fn default_auto_preset() -> String {
    "auto".to_string()
}
fn default_true_hh() -> bool {
    true
}
fn default_fast_precision() -> Precision {
    Precision::Fast
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedDecisionPoint {
    pub decision_index: usize,
    pub street: String,
    pub position: String,
    pub hero_hand: String,
    pub board: Vec<String>,
    pub pot_bb: f64,
    pub contenders_at_street: usize,
    pub hero_actual_action: String,
    pub hero_actual_label: String,
    pub multiway_postflop: bool,
    pub spot_input: SpotInput,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedHand {
    pub hand_id: String,
    pub site: String,
    pub is_tournament: bool,
    pub resolved_preset: String,
    pub players: usize,
    pub seat_names: Vec<String>,
    pub stacks_bb: Vec<f64>,
    pub sb_chips: u32,
    pub bb_chips: u32,
    pub ante_chips: u32,
    pub bb_ante_chips: u32,
    pub hero_name: String,
    pub hero_seat: String,
    pub hero_hand: String,
    pub board: Vec<String>,
    pub summary_total_pot_bb: Option<f64>,
    pub summary_rake_bb: Option<f64>,
    pub decisions: Vec<ParsedDecisionPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewedDecision {
    pub hand_id: String,
    pub decision_index: usize,
    pub street: String,
    pub position: String,
    pub hero_hand: String,
    pub board: Vec<String>,
    pub pot_bb: f64,
    pub hero_actual_action: String,
    pub hero_actual_label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spot_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_action: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_action: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hero_action_freq: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ev_loss: Option<f64>,
    pub ev_unit: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub severity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actions: Option<Vec<ActionEvalRow>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewedHand {
    pub hand_id: String,
    pub site: String,
    pub resolved_preset: String,
    pub players: usize,
    pub hero_seat: String,
    pub hero_hand: String,
    pub board: Vec<String>,
    pub summary_total_pot_bb: Option<f64>,
    pub summary_rake_bb: Option<f64>,
    pub decisions: Vec<ReviewedDecision>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreetReviewStat {
    pub decisions: usize,
    pub total_ev_loss: f64,
    pub avg_ev_loss: f64,
    pub blunders: usize,
    pub mistakes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopMistakeItem {
    pub hand_id: String,
    pub spot_id: String,
    pub street: String,
    pub position: String,
    pub hero_hand: String,
    pub board: Vec<String>,
    pub hero_action: String,
    pub best_action: String,
    pub ev_loss: f64,
    pub ev_unit: String,
    pub severity: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportHhSummary {
    pub ev_unit: String,
    pub total_ev_loss: f64,
    pub avg_ev_loss: f64,
    pub ev_loss_per_100_decisions: f64,
    pub blunders: usize,
    pub mistakes: usize,
    pub minor_or_indifferent: usize,
    pub optimal: usize,
    pub by_street: BTreeMap<String, StreetReviewStat>,
    pub top_mistakes: Vec<TopMistakeItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParseErrorItem {
    pub hand_index: usize,
    pub snippet: String,
    pub error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportHhResponse {
    pub hands_parsed: usize,
    pub hands_failed: usize,
    pub parse_errors: Vec<ParseErrorItem>,
    pub decisions_total: usize,
    pub decisions_analyzed: usize,
    pub decisions_skipped_multiway: usize,
    pub decisions_skipped_filter_or_limit: usize,
    pub attempts_recorded: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<ImportHhSummary>,
    pub hands: Vec<ReviewedHand>,
}

/// Split raw text (single or multi-hand file) into individual hand history blocks.
pub fn split_hand_blocks(raw: &str) -> Vec<String> {
    let cleaned = raw.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let mut blocks: Vec<String> = Vec::new();
    let mut cur: Vec<&str> = Vec::new();

    for line in cleaned.lines() {
        let trimmed = line.trim();
        if is_hand_header_line(trimmed) && !cur.is_empty() {
            let joined = cur.join("\n").trim().to_string();
            if !joined.is_empty() {
                blocks.push(joined);
            }
            cur.clear();
        }
        cur.push(line);
    }
    if !cur.is_empty() {
        let joined = cur.join("\n").trim().to_string();
        if !joined.is_empty() {
            blocks.push(joined);
        }
    }
    // If no standard headers were found, split on double blank lines as fallback.
    if blocks.len() <= 1 && !cleaned.trim().is_empty() {
        let mut by_blank: Vec<String> = Vec::new();
        let mut chunk: Vec<&str> = Vec::new();
        let mut blank_run = 0usize;
        for line in cleaned.lines() {
            if line.trim().is_empty() {
                blank_run += 1;
                if blank_run >= 2 && !chunk.is_empty() {
                    by_blank.push(chunk.join("\n").trim().to_string());
                    chunk.clear();
                }
            } else {
                blank_run = 0;
                chunk.push(line);
            }
        }
        if !chunk.is_empty() {
            by_blank.push(chunk.join("\n").trim().to_string());
        }
        if by_blank.len() > blocks.len() {
            return by_blank;
        }
    }
    blocks
}

fn is_hand_header_line(trimmed: &str) -> bool {
    let lo = trimmed.to_ascii_lowercase();
    let has_id = lo.contains("hand #") || lo.contains("tournament #");
    (lo.starts_with("pokerstars") && has_id)
        || lo.starts_with("poker hand #")
        || (lo.starts_with("ten-four") && has_id)
        || (lo.starts_with("tenfour") && has_id)
        || (lo.starts_with("t4 ") && has_id)
        || (lo.starts_with("ggpoker") && has_id)
        || (lo.starts_with("kkpoker") && has_id)
        || (lo.starts_with("poker chase") && has_id)
        || lo.starts_with("hand #")
        || lo.starts_with("tournament #")
}

#[derive(Debug, Clone)]
struct RawSeat {
    seat_num: usize,
    player_name: String,
    stack_raw: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseStreet {
    Setup,
    Preflop,
    Flop,
    Turn,
    River,
    Summary,
}

/// Parse a single standard PokerStars / Ten-Four / GGPoker / KKPoker text hand history block.
#[allow(clippy::too_many_arguments)]
pub fn parse_single_hand_text(
    block: &str,
    preset_req: &str,
    custom_payouts: Option<&[f64]>,
    rake_rate_ov: Option<f32>,
    rake_cap_bb_ov: Option<f32>,
    nfnd_ov: Option<bool>,
    hero_name_ov: Option<&str>,
) -> Result<ParsedHand, String> {
    let lines: Vec<&str> = block
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return Err("empty hand history block".to_string());
    }

    // 1. Parse header line
    let header = lines[0];
    let header_lo = header.to_ascii_lowercase();
    let site = if header_lo.contains("ten-four")
        || header_lo.contains("tenfour")
        || header_lo.starts_with("t4 ")
    {
        "ten_four"
    } else if header_lo.contains("pokerstars") {
        "pokerstars"
    } else if header_lo.contains("ggpoker")
        || header_lo.starts_with("poker hand #rc")
        || header_lo.starts_with("poker hand #hd")
        || header_lo.starts_with("poker hand #tm")
    {
        "ggpoker"
    } else if header_lo.contains("kkpoker") {
        "kkpoker"
    } else if header_lo.contains("poker chase") || header_lo.contains("pokerchase") {
        "poker_chase"
    } else {
        "generic"
    };
    let is_tournament = header_lo.contains("tournament #")
        || header_lo.contains("level ")
        || header_lo.contains("sit & go")
        || site == "poker_chase";

    let hand_id = extract_hand_id(header).unwrap_or_else(|| "unknown".to_string());
    let (mut sb_raw, mut bb_raw) = extract_header_blinds(header).unwrap_or((0.0, 0.0));

    // 2. First pass: collect table button, seats, posted blinds/antes, hero name & cards, summary rake/pot.
    let mut table_line_lo = String::new();
    let mut button_seat_num: Option<usize> = None;
    let mut raw_seats: Vec<RawSeat> = Vec::new();
    let mut sb_poster: Option<(String, f64)> = None;
    let mut bb_poster: Option<(String, f64)> = None;
    let mut ante_posts: Vec<(String, f64)> = Vec::new();
    let mut hero_name: Option<String> = hero_name_ov.map(|s| s.trim().to_string());
    let mut hero_cards_str: Option<String> = None;
    let mut summary_total_pot_raw: Option<f64> = None;
    let mut summary_rake_raw: Option<f64> = None;

    let mut in_setup = true;
    let mut in_summary = false;

    for &line in &lines[1..] {
        if line.starts_with("*** HOLE CARDS ***") {
            in_setup = false;
            continue;
        }
        if line.starts_with("*** SUMMARY ***") {
            in_setup = false;
            in_summary = true;
            continue;
        }
        if in_summary {
            if line.starts_with("Total pot ") {
                let (tp, rk) = parse_summary_pot_and_rake(line);
                if tp.is_some() {
                    summary_total_pot_raw = tp;
                }
                if rk.is_some() {
                    summary_rake_raw = rk;
                }
            }
            continue;
        }

        if line.starts_with("Dealt to ") {
            if let Some((pname, cards)) = parse_dealt_to_line(line) {
                if hero_name.is_none()
                    || hero_name
                        .as_deref()
                        .is_some_and(|h| h.eq_ignore_ascii_case(&pname))
                {
                    hero_name = Some(pname);
                    hero_cards_str = Some(cards);
                }
            }
            continue;
        }

        if !in_setup {
            continue;
        }

        if line.starts_with("Table ") {
            table_line_lo = line.to_ascii_lowercase();
            if let Some(btn) = extract_button_seat_num(line) {
                button_seat_num = Some(btn);
            }
            continue;
        }

        if line.starts_with("Seat ") {
            if let Some(seat) = parse_seat_line(line) {
                raw_seats.push(seat);
            }
            continue;
        }

        // Blind & ante postings
        if let Some((pname, rest)) = split_actor_action(line, &raw_seats) {
            let rlo = rest.to_ascii_lowercase();
            if rlo.starts_with("posts small blind") {
                if let Some(v) = parse_first_amount(&rest["posts small blind".len()..]) {
                    sb_poster = Some((pname.to_string(), v));
                    if sb_raw <= 0.0 {
                        sb_raw = v;
                    }
                }
            } else if rlo.starts_with("posts big blind") {
                if let Some(v) = parse_first_amount(&rest["posts big blind".len()..]) {
                    bb_poster = Some((pname.to_string(), v));
                    if bb_raw <= 0.0 {
                        bb_raw = v;
                    }
                }
            } else if rlo.starts_with("posts the ante") || rlo.starts_with("posts ante") {
                let after = if rlo.starts_with("posts the ante") {
                    &rest["posts the ante".len()..]
                } else {
                    &rest["posts ante".len()..]
                };
                if let Some(v) = parse_first_amount(after) {
                    ante_posts.push((pname.to_string(), v));
                }
            }
        }
    }

    if raw_seats.len() < 2 {
        return Err(format!(
            "hand #{hand_id}: expected at least 2 seated players, found {}",
            raw_seats.len()
        ));
    }
    if raw_seats.len() > 9 {
        return Err(format!(
            "hand #{hand_id}: at most 9 seated players supported, found {}",
            raw_seats.len()
        ));
    }
    if bb_raw <= 0.0 {
        return Err(format!(
            "hand #{hand_id}: could not determine big blind from header or blind posts"
        ));
    }
    if sb_raw <= 0.0 {
        sb_raw = bb_raw * 0.5;
    }

    // 3. Determine integer chip scaling so all chip amounts convert cleanly without rounding drift.
    let scale: f64 = if bb_raw >= 100.0 && (bb_raw - bb_raw.round()).abs() < 1e-6 {
        1.0
    } else if (sb_raw * 2.0 - bb_raw).abs() < 1e-4 * bb_raw {
        200.0 / bb_raw
    } else if (sb_raw * 3.0 - bb_raw).abs() < 1e-4 * bb_raw {
        300.0 / bb_raw
    } else {
        1000.0 / bb_raw
    };
    let to_chips = |raw_val: f64| -> u32 { (raw_val * scale).round().max(0.0) as u32 };

    let sb_chips = to_chips(sb_raw).max(1);
    let bb_chips = to_chips(bb_raw).max(2);

    // 4. Order seats into exact preflop action order `[UTG.., CO, BTN, SB, BB]` (or `[SB, BB]` for HU).
    raw_seats.sort_by_key(|s| s.seat_num);
    let ordered_seats = order_seats_preflop(
        &raw_seats,
        button_seat_num,
        sb_poster.as_ref().map(|x| x.0.as_str()),
        bb_poster.as_ref().map(|x| x.0.as_str()),
    );
    let n = ordered_seats.len();
    let seat_names = seat_names_for_n(n);

    // Determine individual ante vs BB ante
    let (ante_chips, bb_ante_chips) = if ante_posts.is_empty() {
        (0u32, 0u32)
    } else if ante_posts.len() == 1 && n >= 2 && ante_posts[0].0 == ordered_seats[n - 1].player_name {
        (0u32, to_chips(ante_posts[0].1))
    } else {
        // Take median / typical individual ante
        let mut vals: Vec<u32> = ante_posts.iter().map(|(_, v)| to_chips(*v)).collect();
        vals.sort();
        (vals[vals.len() / 2], 0u32)
    };

    // Identify Hero
    let hero_name_final = hero_name.ok_or_else(|| {
        format!("hand #{hand_id}: could not find `Dealt to <Hero> [...]` line (or pass hero_name)")
    })?;
    let hero_hand_str = hero_cards_str.ok_or_else(|| {
        format!("hand #{hand_id}: found hero {hero_name_final:?} but no hole cards `[..]`")
    })?;
    let hero_idx = ordered_seats
        .iter()
        .position(|s| s.player_name.eq_ignore_ascii_case(&hero_name_final))
        .ok_or_else(|| {
            format!("hand #{hand_id}: hero {hero_name_final:?} not found in Seat list")
        })?;

    let stacks: Vec<u32> = ordered_seats
        .iter()
        .map(|s| to_chips(s.stack_raw).max(1))
        .collect();
    let stacks_bb: Vec<f64> = stacks
        .iter()
        .map(|&s| ((s as f64 / bb_chips as f64) * 100.0).round() / 100.0)
        .collect();

    let summary_total_pot_bb =
        summary_total_pot_raw.map(|v| ((v / bb_raw) * 100.0).round() / 100.0);
    let summary_rake_bb = summary_rake_raw.map(|v| ((v / bb_raw) * 100.0).round() / 100.0);

    // Refine site from Table line (many GTO Wizard converters emit "PokerStars Hand #" on line 1).
    let site = if site == "pokerstars" || site == "generic" {
        if table_line_lo.contains("ten-four")
            || table_line_lo.contains("tenfour")
            || table_line_lo.contains("'t4")
            || table_line_lo.contains(" t4-")
        {
            "ten_four"
        } else if table_line_lo.contains("rushandcash") || table_line_lo.contains("ggpoker") {
            "ggpoker"
        } else if table_line_lo.contains("poker chase") || table_line_lo.contains("pokerchase") {
            "poker_chase"
        } else {
            site
        }
    } else {
        site
    };
    let meta_lo = format!("{header_lo} {table_line_lo}");

    // 5. Resolve format preset (`"auto"` infers from site / header / table / summary rake).
    let resolved_preset = resolve_hh_preset(
        preset_req,
        site,
        &meta_lo,
        is_tournament,
        bb_raw,
        summary_rake_bb,
        custom_payouts,
    )?;

    // 6. Second pass: replay actions street-by-street and snapshot every Hero decision point!
    let mut street = ParseStreet::Setup;
    let mut folded = vec![false; n];
    let mut allin = vec![false; n];
    let mut total_commits = vec![0u32; n];
    let mut street_commits = vec![0u32; n];

    // Apply forced blinds & antes
    let sb_idx = n - 2;
    let bb_idx = n - 1;
    for i in 0..n {
        if ante_chips > 0 {
            let a = ante_chips.min(stacks[i]);
            total_commits[i] += a;
        }
    }
    if bb_ante_chips > 0 {
        let rem_bb = stacks[bb_idx].saturating_sub(total_commits[bb_idx]);
        total_commits[bb_idx] += bb_ante_chips.min(rem_bb);
    }
    {
        let rem_sb = stacks[sb_idx].saturating_sub(total_commits[sb_idx]);
        let pay_sb = sb_chips.min(rem_sb);
        total_commits[sb_idx] += pay_sb;
        street_commits[sb_idx] = pay_sb;
        if total_commits[sb_idx] >= stacks[sb_idx] {
            allin[sb_idx] = true;
        }
    }
    {
        let rem_bb = stacks[bb_idx].saturating_sub(total_commits[bb_idx]);
        let pay_bb = bb_chips.min(rem_bb);
        total_commits[bb_idx] += pay_bb;
        street_commits[bb_idx] = pay_bb;
        if total_commits[bb_idx] >= stacks[bb_idx] {
            allin[bb_idx] = true;
        }
    }

    let mut highest_street_bet = street_commits.iter().copied().max().unwrap_or(0);
    let mut preflop_num_raises = 0u32;
    let mut preflop_history: Vec<PreflopActionInput> = Vec::new();
    let mut postflop_history: Vec<PostflopActionInput> = Vec::new();
    let mut board: Vec<String> = Vec::new();
    let mut contenders_at_street = n;
    let mut decisions: Vec<ParsedDecisionPoint> = Vec::new();
    let mut first_open_bb: Option<f32> = None;

    for &line in &lines[1..] {
        if line.starts_with("*** HOLE CARDS ***") {
            street = ParseStreet::Preflop;
            continue;
        }
        if line.starts_with("*** FLOP ***") {
            board = parse_board_cards_from_header(line, &board)?;
            street = ParseStreet::Flop;
            street_commits.fill(0);
            highest_street_bet = 0;
            contenders_at_street = folded.iter().filter(|&&f| !f).count();
            continue;
        }
        if line.starts_with("*** TURN ***") {
            board = parse_board_cards_from_header(line, &board)?;
            street = ParseStreet::Turn;
            street_commits.fill(0);
            highest_street_bet = 0;
            contenders_at_street = folded.iter().filter(|&&f| !f).count();
            continue;
        }
        if line.starts_with("*** RIVER ***") {
            board = parse_board_cards_from_header(line, &board)?;
            street = ParseStreet::River;
            street_commits.fill(0);
            highest_street_bet = 0;
            contenders_at_street = folded.iter().filter(|&&f| !f).count();
            continue;
        }
        if line.starts_with("*** SHOW DOWN ***")
            || line.starts_with("*** SHOWDOWN ***")
            || line.starts_with("*** FIRST FLOP ***")
            || line.starts_with("*** SUMMARY ***")
        {
            street = ParseStreet::Summary;
            continue;
        }
        if matches!(street, ParseStreet::Setup | ParseStreet::Summary) {
            continue;
        }
        if line.starts_with("Dealt to ")
            || line.starts_with("Uncalled bet")
            || line.contains(" collected ")
            || line.contains(" doesn't show ")
            || line.contains(" mucks hand")
            || line.contains(" shows [")
            || line.contains(" said, ")
            || line.contains(" timed out")
            || line.contains(" is disconnected")
            || line.contains(" is connected")
            || line.contains(" has returned")
        {
            continue;
        }

        let Some((actor_idx, rest)) = split_ordered_actor_action(line, &ordered_seats) else {
            continue;
        };
        if folded[actor_idx] {
            continue;
        }

        let rest_lo = rest.to_ascii_lowercase();
        let is_allin_tag = rest_lo.contains("and is all-in") || rest_lo.contains("is all-in");
        let pot_before: u32 = total_commits.iter().sum();
        let pot_bb_before = ((pot_before as f64 / bb_chips as f64) * 100.0).round() / 100.0;
        let rem_actor = stacks[actor_idx].saturating_sub(total_commits[actor_idx]);
        let to_call_actor = highest_street_bet.saturating_sub(street_commits[actor_idx]);

        // Parse action semantics for Preflop vs Postflop
        match street {
            ParseStreet::Preflop => {
                let (pf_input, hero_act_str, hero_label, new_commit_add, raised) =
                    if rest_lo.starts_with("folds") {
                        (
                            PreflopActionInput {
                                seat: Some(seat_names[actor_idx].clone()),
                                action: "fold".to_string(),
                                to_bb: None,
                                to_chips: None,
                            },
                            "fold".to_string(),
                            "Fold".to_string(),
                            0u32,
                            false,
                        )
                    } else if rest_lo.starts_with("checks") {
                        (
                            PreflopActionInput {
                                seat: Some(seat_names[actor_idx].clone()),
                                action: "check".to_string(),
                                to_bb: None,
                                to_chips: None,
                            },
                            "check".to_string(),
                            "Check".to_string(),
                            0u32,
                            false,
                        )
                    } else if rest_lo.starts_with("calls") {
                        let raw_amt = parse_first_amount(&rest["calls".len()..])
                            .map(to_chips)
                            .unwrap_or(to_call_actor.min(rem_actor));
                        let pay = raw_amt.min(rem_actor);
                        let is_limp = preflop_num_raises == 0 && highest_street_bet <= bb_chips;
                        let goes_allin = is_allin_tag || pay >= rem_actor;
                        let act_kind = if goes_allin && !is_limp {
                            "allin"
                        } else if is_limp {
                            "limp"
                        } else {
                            "call"
                        };
                        let label = if goes_allin {
                            format!("Call All-In ({:.1}BB)", pay as f64 / bb_chips as f64)
                        } else if is_limp {
                            "Limp".to_string()
                        } else {
                            format!("Call ({:.1}BB)", pay as f64 / bb_chips as f64)
                        };
                        (
                            PreflopActionInput {
                                seat: Some(seat_names[actor_idx].clone()),
                                action: act_kind.to_string(),
                                to_bb: None,
                                to_chips: None,
                            },
                            act_kind.to_string(),
                            label,
                            pay,
                            false,
                        )
                    } else if rest_lo.starts_with("raises") || rest_lo.starts_with("bets") {
                        let target_total = parse_raise_to_amount(rest, to_chips)
                            .unwrap_or(highest_street_bet + bb_chips);
                        let add = target_total
                            .saturating_sub(street_commits[actor_idx])
                            .min(rem_actor);
                        let final_street = street_commits[actor_idx] + add;
                        let final_bb = final_street as f64 / bb_chips as f64;
                        let goes_allin = is_allin_tag || add >= rem_actor;
                        let (act_kind, label) = if goes_allin {
                            (
                                "allin",
                                format!("AllIn({:.1}BB)", final_bb),
                            )
                        } else if preflop_num_raises == 0 {
                            if first_open_bb.is_none() {
                                first_open_bb = Some(final_bb as f32);
                            }
                            ("open", format!("Open({:.1}BB)", final_bb))
                        } else if preflop_num_raises == 1 {
                            ("3bet", format!("ThreeBet({:.1}BB)", final_bb))
                        } else {
                            ("4bet", format!("FourBet({:.1}BB)", final_bb))
                        };
                        let hero_str = if goes_allin {
                            "allin".to_string()
                        } else {
                            format!("{act_kind}({final_bb:.1}BB)")
                        };
                        (
                            PreflopActionInput {
                                seat: Some(seat_names[actor_idx].clone()),
                                action: act_kind.to_string(),
                                to_bb: Some((final_bb * 100.0).round() / 100.0),
                                to_chips: Some(final_street),
                            },
                            hero_str,
                            label,
                            add,
                            true,
                        )
                    } else {
                        continue;
                    };

                // Record Hero decision snapshot BEFORE mutating history!
                if actor_idx == hero_idx {
                    let spot_input = build_hh_spot_input(
                        &resolved_preset,
                        custom_payouts,
                        &stacks,
                        sb_chips,
                        bb_chips,
                        ante_chips,
                        bb_ante_chips,
                        rake_rate_ov,
                        rake_cap_bb_ov,
                        nfnd_ov,
                        first_open_bb,
                        &seat_names[hero_idx],
                        &hero_hand_str,
                        SpotStreet::Preflop,
                        &preflop_history,
                        None,
                    );
                    decisions.push(ParsedDecisionPoint {
                        decision_index: decisions.len(),
                        street: "preflop".to_string(),
                        position: seat_names[hero_idx].clone(),
                        hero_hand: hero_hand_str.clone(),
                        board: Vec::new(),
                        pot_bb: pot_bb_before,
                        contenders_at_street,
                        hero_actual_action: hero_act_str,
                        hero_actual_label: hero_label,
                        multiway_postflop: false,
                        spot_input,
                    });
                }

                // Mutate running state
                if pf_input.action == "fold" {
                    folded[actor_idx] = true;
                } else {
                    total_commits[actor_idx] += new_commit_add;
                    street_commits[actor_idx] += new_commit_add;
                    if street_commits[actor_idx] > highest_street_bet {
                        highest_street_bet = street_commits[actor_idx];
                    }
                    if total_commits[actor_idx] >= stacks[actor_idx] || is_allin_tag {
                        allin[actor_idx] = true;
                    }
                    if raised {
                        preflop_num_raises += 1;
                    }
                }
                preflop_history.push(pf_input);
            }
            ParseStreet::Flop | ParseStreet::Turn | ParseStreet::River => {
                let street_name = match street {
                    ParseStreet::Flop => "flop",
                    ParseStreet::Turn => "turn",
                    ParseStreet::River => "river",
                    _ => unreachable!(),
                };
                let spot_street = match street {
                    ParseStreet::Flop => SpotStreet::Flop,
                    ParseStreet::Turn => SpotStreet::Turn,
                    ParseStreet::River => SpotStreet::River,
                    _ => unreachable!(),
                };

                let (pf_act, hero_act_str, hero_label, add_chips) =
                    if rest_lo.starts_with("folds") {
                        (
                            PostflopActionInput {
                                street: street_name.to_string(),
                                seat: Some(seat_names[actor_idx].clone()),
                                action: "fold".to_string(),
                                amount_bb: None,
                                amount_chips: None,
                                amount_pct_pot: None,
                            },
                            "fold".to_string(),
                            "Fold".to_string(),
                            0u32,
                        )
                    } else if rest_lo.starts_with("checks") {
                        (
                            PostflopActionInput {
                                street: street_name.to_string(),
                                seat: Some(seat_names[actor_idx].clone()),
                                action: "check".to_string(),
                                amount_bb: None,
                                amount_chips: None,
                                amount_pct_pot: None,
                            },
                            "check".to_string(),
                            "Check".to_string(),
                            0u32,
                        )
                    } else if rest_lo.starts_with("calls") {
                        let raw_amt = parse_first_amount(&rest["calls".len()..])
                            .map(to_chips)
                            .unwrap_or(to_call_actor.min(rem_actor));
                        let pay = raw_amt.min(rem_actor);
                        (
                            PostflopActionInput {
                                street: street_name.to_string(),
                                seat: Some(seat_names[actor_idx].clone()),
                                action: "call".to_string(),
                                amount_bb: None,
                                amount_chips: None,
                                amount_pct_pot: None,
                            },
                            "call".to_string(),
                            format!("Call ({:.1}BB)", pay as f64 / bb_chips as f64),
                            pay,
                        )
                    } else if rest_lo.starts_with("bets") {
                        let raw_amt = parse_first_amount(&rest["bets".len()..])
                            .map(to_chips)
                            .unwrap_or(bb_chips);
                        let pay = raw_amt.min(rem_actor);
                        let final_street = street_commits[actor_idx] + pay;
                        let final_bb = final_street as f64 / bb_chips as f64;
                        let pct = if pot_before > 0 {
                            (100.0 * final_street as f64 / pot_before as f64).round() as u32
                        } else {
                            0
                        };
                        let goes_allin = is_allin_tag || pay >= rem_actor;
                        let (act_kind, hero_str, label) = if goes_allin {
                            (
                                "allin",
                                "allin".to_string(),
                                format!("AllIn({:.1}BB)", final_bb),
                            )
                        } else {
                            (
                                "bet",
                                format!("bet {:.2}bb", final_bb),
                                format!("Bet({pct}%p / {:.1}BB)", final_bb),
                            )
                        };
                        (
                            PostflopActionInput {
                                street: street_name.to_string(),
                                seat: Some(seat_names[actor_idx].clone()),
                                action: act_kind.to_string(),
                                amount_bb: Some((final_bb * 100.0).round() / 100.0),
                                amount_chips: Some(final_street),
                                amount_pct_pot: None,
                            },
                            hero_str,
                            label,
                            pay,
                        )
                    } else if rest_lo.starts_with("raises") {
                        let target_total = parse_raise_to_amount(rest, to_chips)
                            .unwrap_or(highest_street_bet.saturating_mul(2).max(bb_chips));
                        let pay = target_total
                            .saturating_sub(street_commits[actor_idx])
                            .min(rem_actor);
                        let final_street = street_commits[actor_idx] + pay;
                        let final_bb = final_street as f64 / bb_chips as f64;
                        let goes_allin = is_allin_tag || pay >= rem_actor;
                        let (act_kind, hero_str, label) = if goes_allin {
                            (
                                "allin",
                                "allin".to_string(),
                                format!("AllIn({:.1}BB)", final_bb),
                            )
                        } else {
                            (
                                "raise",
                                format!("raise {:.2}bb", final_bb),
                                format!("RaiseTo({:.1}BB)", final_bb),
                            )
                        };
                        (
                            PostflopActionInput {
                                street: street_name.to_string(),
                                seat: Some(seat_names[actor_idx].clone()),
                                action: act_kind.to_string(),
                                amount_bb: Some((final_bb * 100.0).round() / 100.0),
                                amount_chips: Some(final_street),
                                amount_pct_pot: None,
                            },
                            hero_str,
                            label,
                            pay,
                        )
                    } else {
                        continue;
                    };

                if actor_idx == hero_idx {
                    let multiway = contenders_at_street > 2;
                    let spot_input = build_hh_spot_input(
                        &resolved_preset,
                        custom_payouts,
                        &stacks,
                        sb_chips,
                        bb_chips,
                        ante_chips,
                        bb_ante_chips,
                        rake_rate_ov,
                        rake_cap_bb_ov,
                        nfnd_ov,
                        first_open_bb,
                        &seat_names[hero_idx],
                        &hero_hand_str,
                        spot_street,
                        &preflop_history,
                        Some(PostflopSpec {
                            board: board.clone(),
                            history: postflop_history.clone(),
                        }),
                    );
                    decisions.push(ParsedDecisionPoint {
                        decision_index: decisions.len(),
                        street: street_name.to_string(),
                        position: seat_names[hero_idx].clone(),
                        hero_hand: hero_hand_str.clone(),
                        board: board.clone(),
                        pot_bb: pot_bb_before,
                        contenders_at_street,
                        hero_actual_action: hero_act_str,
                        hero_actual_label: hero_label,
                        multiway_postflop: multiway,
                        spot_input,
                    });
                }

                if pf_act.action == "fold" {
                    folded[actor_idx] = true;
                } else {
                    total_commits[actor_idx] += add_chips;
                    street_commits[actor_idx] += add_chips;
                    if street_commits[actor_idx] > highest_street_bet {
                        highest_street_bet = street_commits[actor_idx];
                    }
                    if total_commits[actor_idx] >= stacks[actor_idx] || is_allin_tag {
                        allin[actor_idx] = true;
                    }
                }
                postflop_history.push(pf_act);
            }
            ParseStreet::Setup | ParseStreet::Summary => {}
        }
    }

    let hero_seat = seat_names[hero_idx].clone();
    Ok(ParsedHand {
        hand_id,
        site: site.to_string(),
        is_tournament,
        resolved_preset,
        players: n,
        seat_names,
        stacks_bb,
        sb_chips,
        bb_chips,
        ante_chips,
        bb_ante_chips,
        hero_name: hero_name_final,
        hero_seat,
        hero_hand: hero_hand_str,
        board,
        summary_total_pot_bb,
        summary_rake_bb,
        decisions,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_hh_spot_input(
    resolved_preset: &str,
    custom_payouts: Option<&[f64]>,
    stacks: &[u32],
    sb: u32,
    bb: u32,
    ante: u32,
    bb_ante: u32,
    rake_rate_ov: Option<f32>,
    rake_cap_bb_ov: Option<f32>,
    nfnd_ov: Option<bool>,
    open_size_bb: Option<f32>,
    hero_seat: &str,
    hero_hand: &str,
    street: SpotStreet,
    preflop_history: &[PreflopActionInput],
    postflop: Option<PostflopSpec>,
) -> SpotInput {
    SpotInput {
        preset: resolved_preset.to_string(),
        custom_payouts: custom_payouts.map(|p| p.to_vec()),
        table: TableSpec {
            stacks_bb: None,
            stacks: Some(stacks.to_vec()),
            level: None,
            sb: Some(sb),
            bb: Some(bb),
            ante: Some(ante),
            bb_ante: Some(bb_ante),
            fgs_depth: None,
            allow_any_seat_limp: None,
            rake_rate: rake_rate_ov,
            rake_cap_bb: rake_cap_bb_ov,
            no_flop_no_drop: nfnd_ov,
            open_size_bb,
            max_flop_players: None,
        },
        hero: HeroSpec {
            seat: hero_seat.to_string(),
            hand: hero_hand.to_string(),
        },
        street,
        preflop_history: preflop_history.to_vec(),
        postflop,
    }
}

fn resolve_hh_preset(
    preset_req: &str,
    site: &str,
    header_lo: &str,
    is_tournament: bool,
    bb_raw: f64,
    summary_rake_bb: Option<f64>,
    custom_payouts: Option<&[f64]>,
) -> Result<String, String> {
    if custom_payouts.is_some() {
        return Ok("custom".to_string());
    }
    let trimmed = preset_req.trim();
    if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
        // Validate preset name immediately
        let p = PayoutPreset::from_name(trimmed)?;
        return Ok(p.name);
    }
    if site == "ten_four" {
        if header_lo.contains("expert") {
            return Ok("t4_expert".to_string());
        }
        return Ok("t4_normal".to_string());
    }
    if site == "poker_chase" {
        if header_lo.contains("season") {
            return Ok("legend_season".to_string());
        }
        return Ok("legend_base".to_string());
    }
    if is_tournament {
        return Ok("chipev".to_string());
    }
    if site == "ggpoker" {
        return Ok("gg_nl50".to_string());
    }
    if let Some(rk_bb) = summary_rake_bb {
        if rk_bb > 0.0 {
            if rk_bb > 3.1 {
                return Ok("t4_normal".to_string());
            }
            if bb_raw >= 2.0 {
                return Ok("cash_nl500".to_string());
            }
            return Ok("cash_nl50".to_string());
        }
    }
    if site == "pokerstars" {
        if bb_raw >= 2.0 {
            return Ok("cash_nl500".to_string());
        }
        return Ok("cash_nl50".to_string());
    }
    Ok("chipev".to_string())
}

/// Import hand history text or file(s), optionally solve Hero decisions, and return structured review.
pub fn import_and_review_hh(
    rt: &CoachRuntime,
    req: &ImportHhRequest,
) -> Result<ImportHhResponse, String> {
    let raw_text = load_hh_text(req.text.as_deref(), req.path.as_deref())?;
    let blocks = split_hand_blocks(&raw_text);
    if blocks.is_empty() {
        return Err("no hand histories found in input".to_string());
    }

    let mut parsed_hands: Vec<ParsedHand> = Vec::new();
    let mut parse_errors: Vec<ParseErrorItem> = Vec::new();
    for (idx, blk) in blocks.iter().enumerate() {
        match parse_single_hand_text(
            blk,
            &req.preset,
            req.custom_payouts.as_deref(),
            req.rake_rate,
            req.rake_cap_bb,
            req.no_flop_no_drop,
            req.hero_name.as_deref(),
        ) {
            Ok(h) => parsed_hands.push(h),
            Err(e) => {
                let first_line = blk.lines().next().unwrap_or("").chars().take(90).collect();
                parse_errors.push(ParseErrorItem {
                    hand_index: idx,
                    snippet: first_line,
                    error: e,
                });
            }
        }
    }

    let street_filter: Option<Vec<String>> = req.streets.as_ref().map(|v| {
        v.iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    });
    let max_decisions = req.max_decisions.unwrap_or(12);

    let mut decisions_total = 0usize;
    let mut decisions_analyzed = 0usize;
    let mut decisions_skipped_multiway = 0usize;
    let mut decisions_skipped_filter_or_limit = 0usize;
    let mut attempts_recorded = 0usize;

    let mut total_ev_loss = 0.0f64;
    let mut blunders = 0usize;
    let mut mistakes = 0usize;
    let mut minor_or_indifferent = 0usize;
    let mut optimal = 0usize;
    let mut by_street_acc: BTreeMap<String, (usize, f64, usize, usize)> = BTreeMap::new();
    let mut top_mistakes: Vec<TopMistakeItem> = Vec::new();
    let mut summary_ev_unit = "bb".to_string();
    let mut reviewed_hands = Vec::with_capacity(parsed_hands.len());

    for hand in parsed_hands {
        let preset_unit = PayoutPreset::from_name(&hand.resolved_preset)
            .map(|p| p.ev_unit)
            .unwrap_or_else(|_| "bb".to_string());
        if decisions_analyzed == 0 {
            summary_ev_unit = preset_unit.clone();
        }
        let mut rev_decs = Vec::with_capacity(hand.decisions.len());

        let can_solve_3way_postflop =
            rt.has_3way_preflop_model() || rt.has_3way_postflop_model();
        for dec in hand.decisions {
            decisions_total += 1;

            let skip_multiway = dec.multiway_postflop
                && (dec.contenders_at_street > 3
                    || (dec.contenders_at_street == 3 && !can_solve_3way_postflop));
            if skip_multiway {
                decisions_skipped_multiway += 1;
                rev_decs.push(ReviewedDecision {
                    hand_id: hand.hand_id.clone(),
                    decision_index: dec.decision_index,
                    street: dec.street,
                    position: dec.position,
                    hero_hand: dec.hero_hand,
                    board: dec.board,
                    pot_bb: dec.pot_bb,
                    hero_actual_action: dec.hero_actual_action,
                    hero_actual_label: dec.hero_actual_label,
                    spot_id: None,
                    matched_action: None,
                    best_action: None,
                    hero_action_freq: None,
                    ev_loss: None,
                    ev_unit: preset_unit.clone(),
                    severity: None,
                    actions: None,
                    skipped_reason: Some(format!(
                        "multiway_postflop_out_of_scope ({}-way postflop)",
                        dec.contenders_at_street
                    )),
                    error: None,
                });
                continue;
            }

            let passes_street = street_filter
                .as_ref()
                .is_none_or(|allowed| allowed.iter().any(|s| s == &dec.street));
            let passes_pot = req
                .min_pot_bb
                .is_none_or(|min_p| dec.pot_bb >= min_p - 1e-9);

            if !req.analyze || !passes_street || !passes_pot || decisions_analyzed >= max_decisions {
                let reason = if !req.analyze {
                    "parse_only_mode"
                } else if !passes_street {
                    "filtered_by_street"
                } else if !passes_pot {
                    "filtered_by_min_pot_bb"
                } else {
                    "reached_max_decisions_limit"
                };
                if req.analyze {
                    decisions_skipped_filter_or_limit += 1;
                }
                rev_decs.push(ReviewedDecision {
                    hand_id: hand.hand_id.clone(),
                    decision_index: dec.decision_index,
                    street: dec.street,
                    position: dec.position,
                    hero_hand: dec.hero_hand,
                    board: dec.board,
                    pot_bb: dec.pot_bb,
                    hero_actual_action: dec.hero_actual_action,
                    hero_actual_label: dec.hero_actual_label,
                    spot_id: None,
                    matched_action: None,
                    best_action: None,
                    hero_action_freq: None,
                    ev_loss: None,
                    ev_unit: preset_unit.clone(),
                    severity: None,
                    actions: None,
                    skipped_reason: Some(reason.to_string()),
                    error: None,
                });
                continue;
            }

            let analyze_req = AnalyzeRequest {
                spot_id: None,
                spot: Some(dec.spot_input.clone()),
                hero_action: Some(dec.hero_actual_action.clone()),
                precision: req.precision,
                include_chipev_diff: false,
                include_static_icm_diff: "never".to_string(),
                include_meta_matrix: false,
            };
            match analyze_spot(rt, &analyze_req) {
                Ok(fs) => {
                    decisions_analyzed += 1;
                    let ev_unit = fs.table_dynamics.ev_unit.clone();
                    summary_ev_unit = ev_unit.clone();
                    let ev_loss = fs.hero_decision.ev_loss_pt.unwrap_or(0.0);
                    let sev = fs
                        .hero_decision
                        .severity
                        .clone()
                        .unwrap_or_else(|| "optimal".to_string());
                    let matched_action = fs.hero_decision.chosen_action.clone();
                    let hero_freq = matched_action.as_deref().and_then(|ma| {
                        fs.hero_decision
                            .actions
                            .iter()
                            .find(|r| r.action == ma)
                            .map(|r| r.freq)
                    });

                    total_ev_loss += ev_loss;
                    match sev.as_str() {
                        "blunder" => blunders += 1,
                        "mistake" => mistakes += 1,
                        "optimal" => optimal += 1,
                        _ => minor_or_indifferent += 1,
                    }
                    let st_entry = by_street_acc
                        .entry(dec.street.clone())
                        .or_insert((0, 0.0, 0, 0));
                    st_entry.0 += 1;
                    st_entry.1 += ev_loss;
                    if sev == "blunder" {
                        st_entry.2 += 1;
                    } else if sev == "mistake" {
                        st_entry.3 += 1;
                    }

                    if ev_loss > 0.0 {
                        top_mistakes.push(TopMistakeItem {
                            hand_id: hand.hand_id.clone(),
                            spot_id: fs.spot_id.clone(),
                            street: dec.street.clone(),
                            position: dec.position.clone(),
                            hero_hand: dec.hero_hand.clone(),
                            board: dec.board.clone(),
                            hero_action: matched_action
                                .clone()
                                .unwrap_or_else(|| dec.hero_actual_label.clone()),
                            best_action: fs.hero_decision.best_action.clone(),
                            ev_loss: round3(ev_loss),
                            ev_unit: ev_unit.clone(),
                            severity: sev.clone(),
                        });
                    }

                    if req.record_attempts {
                        let rec = RecordAttemptInput {
                            spot_id: fs.spot_id.clone(),
                            preset: fs.table_dynamics.preset.clone(),
                            theme: format!("hh_{}", hand.site),
                            concept_bucket: format!("{}_{}", dec.street, dec.position),
                            street: dec.street.clone(),
                            position: dec.position.clone(),
                            stack_role: fs.table_dynamics.hero_stack_role.clone(),
                            eff_bb: fs.table_dynamics.eff_bb,
                            chosen_action: matched_action
                                .clone()
                                .unwrap_or_else(|| dec.hero_actual_label.clone()),
                            best_action: fs.hero_decision.best_action.clone(),
                            ev_loss_pt: round3(ev_loss),
                            severity: sev.clone(),
                            bias_tags: vec![format!("hh_import:{}", hand.resolved_preset)],
                            note: Some(format!("Hand #{} ({})", hand.hand_id, dec.hero_actual_label)),
                        };
                        if rt.store.record_attempt(&rec).is_ok() {
                            attempts_recorded += 1;
                        }
                    }

                    rev_decs.push(ReviewedDecision {
                        hand_id: hand.hand_id.clone(),
                        decision_index: dec.decision_index,
                        street: dec.street,
                        position: dec.position,
                        hero_hand: dec.hero_hand,
                        board: dec.board,
                        pot_bb: dec.pot_bb,
                        hero_actual_action: dec.hero_actual_action,
                        hero_actual_label: dec.hero_actual_label,
                        spot_id: Some(fs.spot_id),
                        matched_action,
                        best_action: Some(fs.hero_decision.best_action),
                        hero_action_freq: hero_freq,
                        ev_loss: Some(round3(ev_loss)),
                        ev_unit,
                        severity: Some(sev),
                        actions: Some(fs.hero_decision.actions),
                        skipped_reason: None,
                        error: None,
                    });
                }
                Err(err) => {
                    // Check if Hero made a non-all-in preflop overcall into an unsupported multiway flop
                    // (3-way+ when no 3-way preflop model is loaded, or 4-way+ when 3-way is enabled).
                    let has_prior_caller = dec
                        .spot_input
                        .preflop_history
                        .iter()
                        .any(|s| s.action == "call" || s.action == "limp");
                    let is_multiway_overcall = dec.street == "preflop"
                        && dec.hero_actual_action == "call"
                        && has_prior_caller
                        && err.contains("did not match any legal action");
                    if is_multiway_overcall {
                        decisions_skipped_multiway += 1;
                    }
                    let overcall_scope = if rt.has_3way_preflop_model() {
                        "4-way+ flop"
                    } else {
                        "3-way+ flop"
                    };
                    rev_decs.push(ReviewedDecision {
                        hand_id: hand.hand_id.clone(),
                        decision_index: dec.decision_index,
                        street: dec.street,
                        position: dec.position,
                        hero_hand: dec.hero_hand,
                        board: dec.board,
                        pot_bb: dec.pot_bb,
                        hero_actual_action: dec.hero_actual_action,
                        hero_actual_label: dec.hero_actual_label,
                        spot_id: None,
                        matched_action: None,
                        best_action: None,
                        hero_action_freq: None,
                        ev_loss: None,
                        ev_unit: preset_unit.clone(),
                        severity: None,
                        actions: None,
                        skipped_reason: if is_multiway_overcall {
                            Some(format!("multiway_preflop_overcall_out_of_scope ({overcall_scope})"))
                        } else {
                            None
                        },
                        error: if is_multiway_overcall { None } else { Some(err) },
                    });
                }
            }
        }

        reviewed_hands.push(ReviewedHand {
            hand_id: hand.hand_id,
            site: hand.site,
            resolved_preset: hand.resolved_preset,
            players: hand.players,
            hero_seat: hand.hero_seat,
            hero_hand: hand.hero_hand,
            board: hand.board,
            summary_total_pot_bb: hand.summary_total_pot_bb,
            summary_rake_bb: hand.summary_rake_bb,
            decisions: rev_decs,
        });
    }

    top_mistakes.sort_by(|a, b| b.ev_loss.total_cmp(&a.ev_loss));
    top_mistakes.truncate(10);

    let summary = if req.analyze && decisions_analyzed > 0 {
        let mut by_street = BTreeMap::new();
        for (st, (cnt, loss, bl, mk)) in by_street_acc {
            by_street.insert(
                st,
                StreetReviewStat {
                    decisions: cnt,
                    total_ev_loss: round3(loss),
                    avg_ev_loss: round3(loss / cnt.max(1) as f64),
                    blunders: bl,
                    mistakes: mk,
                },
            );
        }
        let avg = total_ev_loss / decisions_analyzed as f64;
        Some(ImportHhSummary {
            ev_unit: summary_ev_unit,
            total_ev_loss: round3(total_ev_loss),
            avg_ev_loss: round3(avg),
            ev_loss_per_100_decisions: round2(avg * 100.0),
            blunders,
            mistakes,
            minor_or_indifferent,
            optimal,
            by_street,
            top_mistakes,
        })
    } else {
        None
    };

    Ok(ImportHhResponse {
        hands_parsed: reviewed_hands.len(),
        hands_failed: parse_errors.len(),
        parse_errors,
        decisions_total,
        decisions_analyzed,
        decisions_skipped_multiway,
        decisions_skipped_filter_or_limit,
        attempts_recorded,
        summary,
        hands: reviewed_hands,
    })
}

fn load_hh_text(text: Option<&str>, path: Option<&str>) -> Result<String, String> {
    if let Some(t) = text {
        if !t.trim().is_empty() {
            return Ok(t.to_string());
        }
    }
    let Some(p_str) = path else {
        return Err("either `text` or `path` must be provided".to_string());
    };
    let p = Path::new(p_str);
    if p.is_file() {
        return std::fs::read_to_string(p)
            .map_err(|e| format!("failed to read hand history file {}: {e}", p.display()));
    }
    if p.is_dir() {
        let mut files: Vec<_> = std::fs::read_dir(p)
            .map_err(|e| format!("failed to read directory {}: {e}", p.display()))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|fp| {
                fp.is_file()
                    && fp
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("txt") || e.eq_ignore_ascii_case("hh"))
            })
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("no .txt/.hh files found in directory {}", p.display()));
        }
        let mut combined = String::new();
        for fp in files {
            let content = std::fs::read_to_string(&fp)
                .map_err(|e| format!("failed to read {}: {e}", fp.display()))?;
            combined.push_str(&content);
            combined.push_str("\n\n");
        }
        return Ok(combined);
    }
    Err(format!("hand history path does not exist: {}", p.display()))
}

// ---------------------------------------------------------------------------
// Low-level text parsing helpers (zero external regex dependencies)
// ---------------------------------------------------------------------------

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}
fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn extract_hand_id(header: &str) -> Option<String> {
    let idx = header.find('#')?;
    let after = &header[idx + 1..];
    let end = after
        .find(|c: char| c == ':' || c == ',' || c.is_whitespace())
        .unwrap_or(after.len());
    let id = after[..end].trim();
    if id.is_empty() {
        None
    } else {
        Some(id.to_string())
    }
}

/// Extract `(sb, bb)` from the first `(<num>/<num>...)` parenthesized group in the header.
fn extract_header_blinds(header: &str) -> Option<(f64, f64)> {
    let mut search = header;
    while let Some(open) = search.find('(') {
        let rest = &search[open + 1..];
        let close = rest.find(')')?;
        let inner = &rest[..close];
        if let Some(slash) = inner.find('/') {
            let left = &inner[..slash];
            let right = &inner[slash + 1..];
            if let (Some(sb), Some(bb)) = (parse_last_amount(left), parse_first_amount(right)) {
                if sb > 0.0 && bb >= sb {
                    return Some((sb, bb));
                }
            }
        }
        search = &rest[close + 1..];
    }
    None
}

fn extract_button_seat_num(line: &str) -> Option<usize> {
    let lo = line.to_ascii_lowercase();
    let pos = lo.find("seat #")?;
    let after = &line[pos + 6..];
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<usize>().ok()
}

fn parse_seat_line(line: &str) -> Option<RawSeat> {
    // Format: `Seat 3: Player Name ($100.50 in chips)` (optional trailing `is sitting out`)
    let lo = line.to_ascii_lowercase();
    if lo.contains("is sitting out") || lo.contains("out of hand") {
        return None;
    }
    let after_seat = line.strip_prefix("Seat ")?;
    let colon = after_seat.find(':')?;
    let seat_num: usize = after_seat[..colon].trim().parse().ok()?;
    let rest = after_seat[colon + 1..].trim();
    let lparen = rest.rfind('(')?;
    let rparen = rest[lparen..].find(')')? + lparen;
    let player_name = rest[..lparen].trim().to_string();
    let inside = &rest[lparen + 1..rparen];
    if !inside.to_ascii_lowercase().contains("in chips") {
        return None;
    }
    let stack_raw = parse_first_amount(inside)?;
    if player_name.is_empty() || stack_raw <= 0.0 {
        return None;
    }
    Some(RawSeat {
        seat_num,
        player_name,
        stack_raw,
    })
}

fn parse_dealt_to_line(line: &str) -> Option<(String, String)> {
    // Format: `Dealt to HeroName [As Kd]`
    let rest = line.strip_prefix("Dealt to ")?;
    let lb = rest.rfind('[')?;
    let rb = rest[lb..].find(']')? + lb;
    let name = rest[..lb].trim().to_string();
    let cards_raw = rest[lb + 1..rb].trim();
    let cards = parse_card_tokens(cards_raw);
    if name.is_empty() || cards.len() != 2 {
        return None;
    }
    Some((name, format!("{}{}", cards[0], cards[1])))
}

fn parse_board_cards_from_header(line: &str, prev_board: &[String]) -> Result<Vec<String>, String> {
    let mut all_groups: Vec<Vec<String>> = Vec::new();
    let mut s = line;
    while let Some(lb) = s.find('[') {
        let after = &s[lb + 1..];
        let Some(rb) = after.find(']') else {
            break;
        };
        let toks = parse_card_tokens(&after[..rb]);
        if !toks.is_empty() {
            all_groups.push(toks);
        }
        s = &after[rb + 1..];
    }
    let mut combined: Vec<String> = Vec::new();
    for g in all_groups {
        combined.extend(g);
    }
    if combined.len() >= 3 {
        Ok(combined)
    } else if !combined.is_empty() && !prev_board.is_empty() {
        let mut out = prev_board.to_vec();
        out.extend(combined);
        Ok(out)
    } else {
        Err(format!("could not parse board cards from line {line:?}"))
    }
}

fn parse_card_tokens(raw: &str) -> Vec<String> {
    raw.split_whitespace()
        .filter_map(normalize_card_token)
        .collect()
}

fn normalize_card_token(tok: &str) -> Option<String> {
    let t = tok.trim().trim_matches(|c| c == ',' || c == '[' || c == ']');
    let t = if t.len() == 3 && t.starts_with("10") {
        format!("T{}", &t[2..])
    } else {
        t.to_string()
    };
    let chars: Vec<char> = t.chars().collect();
    if chars.len() != 2 {
        return None;
    }
    let r = chars[0].to_ascii_uppercase();
    let s = chars[1].to_ascii_lowercase();
    if matches!(
        r,
        'A' | 'K' | 'Q' | 'J' | 'T' | '9' | '8' | '7' | '6' | '5' | '4' | '3' | '2'
    ) && matches!(s, 's' | 'h' | 'd' | 'c')
    {
        Some(format!("{r}{s}"))
    } else {
        None
    }
}

fn parse_summary_pot_and_rake(line: &str) -> (Option<f64>, Option<f64>) {
    // e.g. `Total pot $12.50 | Rake $0.62` or `Total pot 25.00 Main pot 25.00 | Rake 1.25`
    let mut total_pot = None;
    let mut rake = None;
    for part in line.split('|') {
        let p = part.trim();
        let plo = p.to_ascii_lowercase();
        if plo.starts_with("total pot") {
            total_pot = parse_first_amount(&p["total pot".len()..]);
        } else if plo.starts_with("rake") {
            rake = parse_first_amount(&p["rake".len()..]);
        }
    }
    (total_pot, rake)
}

fn split_actor_action<'a>(line: &'a str, seats: &[RawSeat]) -> Option<(&'a str, &'a str)> {
    // Prefer exact match against known seat names (longest first, handles spaces/colons in player names).
    let mut best: Option<(&str, &str)> = None;
    for s in seats {
        if let Some(after) = line.strip_prefix(s.player_name.as_str()) {
            if let Some(rest) = after.strip_prefix(':') {
                if best.is_none_or(|(bn, _)| s.player_name.len() > bn.len()) {
                    best = Some((&line[..s.player_name.len()], rest.trim()));
                }
            }
        }
    }
    if best.is_some() {
        return best;
    }
    let colon = line.find(':')?;
    Some((line[..colon].trim(), line[colon + 1..].trim()))
}

fn split_ordered_actor_action<'a>(
    line: &'a str,
    ordered: &[RawSeat],
) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, usize, &str)> = None;
    for (i, s) in ordered.iter().enumerate() {
        if let Some(after) = line.strip_prefix(s.player_name.as_str()) {
            if let Some(rest) = after.strip_prefix(':') {
                if best.is_none_or(|(_, blen, _)| s.player_name.len() > blen) {
                    best = Some((i, s.player_name.len(), rest.trim()));
                }
            }
        }
    }
    best.map(|(i, _, rest)| (i, rest))
}

fn order_seats_preflop(
    sorted_seats: &[RawSeat],
    button_seat_num: Option<usize>,
    sb_name: Option<&str>,
    bb_name: Option<&str>,
) -> Vec<RawSeat> {
    let n = sorted_seats.len();
    // Anchor on exact BB poster when available (handles missing/dead buttons cleanly!).
    if let Some(bbn) = bb_name {
        if let Some(bb_pos) = sorted_seats
            .iter()
            .position(|s| s.player_name.eq_ignore_ascii_case(bbn))
        {
            // Preflop action order starts immediately clockwise after BB and ends at BB!
            let mut out = Vec::with_capacity(n);
            for step in 1..=n {
                out.push(sorted_seats[(bb_pos + step) % n].clone());
            }
            return out;
        }
    }
    // Otherwise anchor on button seat number!
    if let Some(btn_num) = button_seat_num {
        if n == 2 {
            // Heads-Up: BTN is SB (acts first preflop), other player is BB.
            let sb_pos = sorted_seats
                .iter()
                .position(|s| s.seat_num == btn_num)
                .or_else(|| {
                    sb_name.and_then(|sbn| {
                        sorted_seats
                            .iter()
                            .position(|s| s.player_name.eq_ignore_ascii_case(sbn))
                    })
                })
                .unwrap_or(0);
            return vec![
                sorted_seats[sb_pos].clone(),
                sorted_seats[1 - sb_pos].clone(),
            ];
        }
        // 3..=9-max: first seat strictly clockwise after button is SB, next is BB, next is UTG (first to act).
        let first_after_btn = sorted_seats
            .iter()
            .position(|s| s.seat_num > btn_num)
            .unwrap_or(0);
        let utg_pos = (first_after_btn + 2) % n;
        let mut out = Vec::with_capacity(n);
        for step in 0..n {
            out.push(sorted_seats[(utg_pos + step) % n].clone());
        }
        return out;
    }
    sorted_seats.to_vec()
}

fn parse_raise_to_amount<F: Fn(f64) -> u32>(rest: &str, to_chips: F) -> Option<u32> {
    let lo = rest.to_ascii_lowercase();
    if let Some(pos) = lo.find(" to ") {
        if let Some(v) = parse_first_amount(&rest[pos + 4..]) {
            return Some(to_chips(v));
        }
    }
    parse_first_amount(rest).map(to_chips)
}

fn parse_first_amount(s: &str) -> Option<f64> {
    let mut num = String::new();
    let mut started = false;
    for ch in s.chars() {
        if ch.is_ascii_digit() || (started && (ch == '.' || ch == ',')) {
            if ch != ',' {
                num.push(ch);
            }
            started = true;
        } else if started {
            break;
        }
    }
    num.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_last_amount(s: &str) -> Option<f64> {
    let mut last: Option<f64> = None;
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() || (!cur.is_empty() && (ch == '.' || ch == ',')) {
            if ch != ',' {
                cur.push(ch);
            }
        } else if !cur.is_empty() {
            if let Ok(v) = cur.parse::<f64>() {
                if v.is_finite() {
                    last = Some(v);
                }
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        if let Ok(v) = cur.parse::<f64>() {
            if v.is_finite() {
                last = Some(v);
            }
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_T4_NORMAL: &str = r#"Ten-Four Hand #900012345: Hold'em No Limit ($0.50/$1.00) - 2026/12/31 01:00:00 JST
Table 'T4-FastFold-1' 6-max Seat #3 is the button
Seat 1: VillainHJ ($100.00 in chips)
Seat 2: VillainCO ($100.00 in chips)
Seat 3: Hero ($100.00 in chips)
Seat 4: VillainSB ($100.00 in chips)
Seat 5: VillainBB ($100.00 in chips)
Seat 6: VillainUTG ($100.00 in chips)
VillainSB: posts small blind $0.50
VillainBB: posts big blind $1.00
*** HOLE CARDS ***
Dealt to Hero [As Kd]
VillainUTG: folds
VillainHJ: folds
VillainCO: folds
Hero: raises $1.50 to $2.50
VillainSB: folds
VillainBB: calls $1.50
*** FLOP *** [Qs 8c 3d]
VillainBB: checks
Hero: bets $1.80
VillainBB: calls $1.80
*** TURN *** [Qs 8c 3d] [2h]
VillainBB: checks
Hero: checks
*** RIVER *** [Qs 8c 3d 2h] [Jc]
VillainBB: checks
Hero: checks
*** SUMMARY ***
Total pot $9.10 | Rake $0.45
"#;

    const SAMPLE_GG_MULTIWAY: &str = r#"Poker Hand #RC12345678: Hold'em No Limit ($0.25/$0.50) - 2026/12/31 02:00:00
Table 'RushAndCash12' 6-max Seat #1 is the button
Seat 1: PlayerBTN ($50.00 in chips)
Seat 2: PlayerSB ($50.00 in chips)
Seat 3: Hero ($50.00 in chips)
Seat 4: PlayerUTG ($50.00 in chips)
Seat 5: PlayerHJ ($50.00 in chips)
Seat 6: PlayerCO ($50.00 in chips)
PlayerSB: posts small blind $0.25
Hero: posts big blind $0.50
*** HOLE CARDS ***
Dealt to Hero [9s 8s]
PlayerUTG: folds
PlayerHJ: folds
PlayerCO: raises $0.75 to $1.25
PlayerBTN: calls $1.25
PlayerSB: folds
Hero: calls $0.75
*** FLOP *** [Ts 7s 2d]
Hero: checks
PlayerCO: bets $1.30
PlayerBTN: folds
Hero: calls $1.30
*** SUMMARY ***
Total pot $6.60 | Rake $0.33
"#;

    const SAMPLE_HU_TOURNEY: &str = r#"PokerStars Tournament #555001, $10+$1 USD Hold'em No Limit - Level IV (280/560) - 2026/12/31
Table '555001 1' 2-max Seat #2 is the button
Seat 1: VillainBB (18000 in chips)
Seat 2: Hero (22000 in chips)
Hero: posts the ante 140
VillainBB: posts the ante 140
Hero: posts small blind 280
VillainBB: posts big blind 560
*** HOLE CARDS ***
Dealt to Hero [Ah 5h]
Hero: raises 560 to 1120
VillainBB: folds
Uncalled bet (560) returned to Hero
*** SUMMARY ***
Total pot 1400 | Rake 0
"#;

    #[test]
    fn parses_ten_four_6max_cash_and_all_4_hero_decisions() {
        let h = parse_single_hand_text(
            SAMPLE_T4_NORMAL,
            "auto",
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(h.hand_id, "900012345");
        assert_eq!(h.site, "ten_four");
        assert_eq!(h.resolved_preset, "t4_normal");
        assert_eq!(h.players, 6);
        assert_eq!(h.hero_seat, "BTN");
        assert_eq!(h.hero_hand, "AsKd");
        assert_eq!(h.bb_chips, 200);
        assert_eq!(h.sb_chips, 100);
        assert_eq!(h.ante_chips, 0);
        assert_eq!(h.board, vec!["Qs", "8c", "3d", "2h", "Jc"]);
        assert_eq!(h.summary_total_pot_bb, Some(9.1));
        assert_eq!(h.summary_rake_bb, Some(0.45));
        assert_eq!(h.decisions.len(), 4);
        assert_eq!(h.decisions[0].street, "preflop");
        assert_eq!(h.decisions[0].hero_actual_action, "open(2.5BB)");
        assert_eq!(h.decisions[1].street, "flop");
        assert_eq!(h.decisions[1].hero_actual_action, "bet 1.80bb");
        assert!(!h.decisions[1].multiway_postflop);
        assert_eq!(h.decisions[2].street, "turn");
        assert_eq!(h.decisions[3].street, "river");
    }

    #[test]
    fn parses_ggpoker_multiway_and_flags_multiway_postflop_honestly() {
        let h = parse_single_hand_text(
            SAMPLE_GG_MULTIWAY,
            "auto",
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(h.site, "ggpoker");
        assert_eq!(h.resolved_preset, "gg_nl50");
        assert_eq!(h.hero_seat, "BB");
        assert_eq!(h.decisions.len(), 3);
        // Preflop decision is valid 6-max preflop
        assert_eq!(h.decisions[0].street, "preflop");
        assert!(!h.decisions[0].multiway_postflop);
        // Flop decisions are 3-way -> flagged as multiway_postflop
        assert_eq!(h.decisions[1].street, "flop");
        assert!(h.decisions[1].multiway_postflop);
        assert_eq!(h.decisions[1].contenders_at_street, 3);
    }

    #[test]
    fn parses_hu_tournament_with_antes_and_multi_hand_splitting() {
        let combined = format!("{SAMPLE_T4_NORMAL}\n\n{SAMPLE_GG_MULTIWAY}\n\n{SAMPLE_HU_TOURNEY}");
        let blocks = split_hand_blocks(&combined);
        assert_eq!(blocks.len(), 3);

        let hu = parse_single_hand_text(
            &blocks[2],
            "auto",
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(hu.players, 2);
        assert_eq!(hu.hero_seat, "SB");
        assert_eq!(hu.sb_chips, 280);
        assert_eq!(hu.bb_chips, 560);
        assert_eq!(hu.ante_chips, 140);
        assert_eq!(hu.decisions.len(), 1);
        assert_eq!(hu.decisions[0].hero_actual_action, "open(2.0BB)");
    }
}
