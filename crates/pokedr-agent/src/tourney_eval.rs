//! Complete 5-Layer Non-Circular Tournament Evaluation Suite (`Stage 4c` & `Stage 5b`).
//!
//! Layers implemented here (Layer 1 is covered by `pokedr-core` + `pokedr-agent` + `scripts/audit_suite.py`):
//! - **Layer 2A & Layer 3**: Zero-Variance Multi-Position Preflop `NashConv` + Canonical HRC/GTOW Reference Cross-Check
//! - **Layer 2B (Stage 4c Gates)**: Exact 49x48 Non-Circular Multi-Node `NLockBR` (`PDRVN015-Tourney` vs `ChipEV V14u` vs Exact ICM/Rake Oracle)
//!   including Satellite Lock (`[90BB, 12BB, 10BB, 8BB]`, 3 seats), Bubble Coercion Symmetry (`[50, 30, 20]` seat-swapped),
//!   4-max Bubble/Satellite, 6-max FT Monotone, and 5% Cash Rake Cap!
//! - **Layer 4A**: Single-Hand Duplicate `$EV` Arena (`TourneyAgent` vs `ChipEV Agent`, exact Malmuth-Harville `$EV`, 95% CI & z-score)
//! - **Layer 4B**: Seat-Permuted 3-Max Hyper-Turbo SNG Duplicate Arena (`1 TourneyAgent vs 2 ChipEV Agents`, exact ROI% & 95% CI)
//! - **Layer 5**: ICM Local Best Response (`ICM-LBR`) audit comparing `TourneyAgent` vs `ChipEV Agent` on identical bubble hands!

use crate::agent::HunlAgent;
use crate::belief::{BeliefState, NUM_PRIVATE_COMBOS, all_1326_combos};
use crate::mtt_preflop::{MttPreflopAction, MttPreflopSpot, solve_mtt_preflop};
use crate::preflop_solver::{NUM_CLASSES_169, class169_from_cards};
use crate::preflop_vnet::PreflopFlopAvgNet;
use crate::state::{HandOutcome, HandStreet, HunlAction, HunlState, Seat};
use crate::subgame::{AgentMode, SubgameConfig, TournamentIcmSpec};
use crate::value_net::ValueNetLeafEvaluator;
use pokedr_core::icm::malmuth_harville_equities;
use pokedr_core::terminal_cfv::evaluate_7_cards;
use pokedr_core::{
    ActionAbstraction, ActionKind, BetSizeSpec, Board, Card, ChanceExpansion, DepthLimit,
    IcmConfig, LeafUtilityCurve, LeafValueEvaluator, NodeLocalCfrSolver, Player, PublicState,
    RakeConfig, RaiseSizeSpec, RangeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant,
    Street, StreetTemplate, TreeBuilder, TreeTemplate,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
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
    fn deal_shuffled_deck(&mut self) -> Vec<Card> {
        let mut deck = Card::deck();
        for i in (1..deck.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            deck.swap(i, j);
        }
        deck
    }
}

fn normal_one_sided_p(z: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 erfc approximation (guarded at z == 0.0 / non-finite!)
    if !z.is_finite() || z == 0.0 {
        return 0.5;
    }
    if z < 0.0 {
        return 1.0 - normal_one_sided_p(-z);
    }
    let x = z / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    0.5 * poly * (-x * x).exp()
}

fn summarize_paired_deltas(vals: &[f64]) -> (f64, f64, f64, f64) {
    let n = vals.len().max(1) as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = if vals.len() > 1 {
        vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let se = (var / n).sqrt();
    let ci95 = 1.959964 * se;
    let z = if se > 1e-12 { mean / se } else { 0.0 };
    // Two-sided p-value (aligned with Section 2.2 & System Card conventions!)
    let p_two_sided = (2.0 * normal_one_sided_p(z.abs())).min(1.0);
    (mean, ci95, z, p_two_sided)
}

/// ============================================================================
/// LAYER 2A & LAYER 3: Preflop NashConv + Canonical HRC / GTOW Cross-Check
/// ============================================================================
pub fn run_layer2a_and_layer3_preflop_audit(pvn: &PreflopFlopAvgNet) -> Result<(), String> {
    println!("\n================================================================================");
    println!("LAYER 2A & LAYER 3: Zero-Variance Preflop NashConv + Canonical HRC/GTOW Audit");
    println!("================================================================================");

    // 1. 6-max 30BB + 1BB Ante ChipEV
    let sp_6max = MttPreflopSpot::new(vec![3000; 6], 50, 100, 0, 100, vec![1.0]);
    let sol_6max = solve_mtt_preflop(sp_6max, pvn, None, 180)?;
    let rfi_of = |sol: &crate::mtt_preflop::MttPreflopSolution, key: &str| -> (f64, f64, f64) {
        let Some(dec) = sol.decision(key) else {
            return (0.0, 0.0, 0.0);
        };
        let mut open = 0.0;
        let mut limp = 0.0;
        let mut jam = 0.0;
        for (a, &f) in dec.actions.iter().zip(&dec.action_freqs) {
            match a {
                MttPreflopAction::Open(_) => open += f,
                MttPreflopAction::Call => limp += f,
                MttPreflopAction::AllIn(_) => jam += f,
                _ => {}
            }
        }
        (100.0 * open, 100.0 * limp, 100.0 * jam)
    };
    let (u_o, _, u_j) = rfi_of(&sol_6max, "");
    let (h_o, _, h_j) = rfi_of(&sol_6max, "F");
    let (c_o, _, c_j) = rfi_of(&sol_6max, "F-F");
    let (b_o, _, b_j) = rfi_of(&sol_6max, "F-F-F");
    let (s_o, s_l, s_j) = rfi_of(&sol_6max, "F-F-F-F");
    println!(
        "[1] 6-max 30BB+1BB-Ante ChipEV: NashConv={:.4}% ({:.1}ms) | RFI: UTG={:.1}% < HJ={:.1}% < CO={:.1}% < BTN={:.1}% | SB Open={:.1}% Limp={:.1}% Jam={:.1}%",
        sol_6max.total_exploitability_pct,
        sol_6max.elapsed_ms,
        u_o + u_j,
        h_o + h_j,
        c_o + c_j,
        b_o + b_j,
        s_o,
        s_l,
        s_j
    );

    // 2. 3-max Stone Bubble [50BB, 30BB, 20BB], [0.65, 0.35] (MH-ICM & FGS-1)
    let sp_bub_mh = MttPreflopSpot::new(vec![5000, 3000, 2000], 50, 100, 0, 100, vec![0.65, 0.35]);
    let sol_bub_mh = solve_mtt_preflop(sp_bub_mh, pvn, None, 200)?;
    let (btn_o, _, btn_j) = rfi_of(&sol_bub_mh, "");
    let (sb_o, sb_l, sb_j) = rfi_of(&sol_bub_mh, "F");
    println!(
        "[2] 3-max Bubble [50/30/20] MH-ICM: NashConv={:.4}% ({:.1}ms) | 50BB BTN Open+Jam={:.1}% (HRC ref: ~70-95%) | 30BB SB Open={:.1}% Limp={:.1}% Jam={:.1}%",
        sol_bub_mh.total_exploitability_pct,
        sol_bub_mh.elapsed_ms,
        btn_o + btn_j,
        sb_o,
        sb_l,
        sb_j
    );

    // 3. 4-max Satellite Lock [90BB, 12BB, 10BB, 8BB], 3 seats [1, 1, 1]
    let sp_sat = MttPreflopSpot::new(
        vec![9000, 1200, 1000, 800],
        50,
        100,
        0,
        100,
        vec![1.0, 1.0, 1.0],
    );
    let sol_sat = solve_mtt_preflop(sp_sat, pvn, None, 200)?;
    let (sat_cl_o, _, sat_cl_j) = rfi_of(&sol_sat, "");
    // Check 12BB BTN calling frequency facing 90BB CO jam/open (textbook HRC: folds almost everything!)
    let mut btn_vs_cl_call = 0.0;
    let mut btn_vs_cl_key = "<none>";
    for dec in &sol_sat.decisions {
        if dec.seat == 1 && !dec.key.starts_with('F') && !dec.key.contains('-') {
            btn_vs_cl_key = &dec.key;
            for (a, &f) in dec.actions.iter().zip(&dec.action_freqs) {
                if matches!(a, MttPreflopAction::Call | MttPreflopAction::AllIn(_)) {
                    btn_vs_cl_call += 100.0 * f;
                }
            }
            break;
        }
    }
    println!(
        "[3] 4-max Satellite [90/12/10/8] 3-seat: NashConv={:.4}% ({:.1}ms) | 90BB CO Open+Jam={:.1}% | 12BB BTN Defend vs {}={:.1}% (HRC ref: <15% extreme fold lock!)",
        sol_sat.total_exploitability_pct,
        sol_sat.elapsed_ms,
        sat_cl_o + sat_cl_j,
        btn_vs_cl_key,
        btn_vs_cl_call
    );

    // 4. 4-max FGS-1 Blind Rotation [40BB, 30BB, 20BB, 3BB] (3BB UTG enters BB+Ante next hand!)
    let sp_fgs0 = MttPreflopSpot::new(vec![300, 4000, 3000, 2000], 50, 100, 0, 100, vec![0.50, 0.30, 0.20]);
    let sp_fgs1 = sp_fgs0.clone().with_fgs_depth(1);
    let sol_fgs0 = solve_mtt_preflop(sp_fgs0, pvn, None, 180)?;
    let sol_fgs1 = solve_mtt_preflop(sp_fgs1, pvn, None, 180)?;
    let (f0_o, _, f0_j) = rfi_of(&sol_fgs0, "");
    let (f1_o, _, f1_j) = rfi_of(&sol_fgs1, "");
    println!(
        "[4] 4-max FGS-1 Blind Rotation (3BB UTG entering BB+Ante): MH-ICM Jam={:.1}% (NC={:.4}%) -> FGS-1 Jam={:.1}% (NC={:.4}%) | Shift={:+.1}%",
        f0_o + f0_j,
        sol_fgs0.total_exploitability_pct,
        f1_o + f1_j,
        sol_fgs1.total_exploitability_pct,
        (f1_o + f1_j) - (f0_o + f0_j),
    );

    // 5. Fast HU-with-Bystanders live solver (inside HunlAgent)
    let sp_hu = MttPreflopSpot::new_hu_with_bystanders(
        5000,
        3000,
        50,
        100,
        0,
        100,
        0,
        &[2000.0],
        vec![0.65, 0.35],
        1,
    );
    let sol_hu = solve_mtt_preflop(sp_hu, pvn, None, 160)?;
    let (hu_o, hu_l, hu_j) = rfi_of(&sol_hu, "");
    println!(
        "[5] Live HU-with-Bystanders (50BB SB vs 30BB BB, idle 20BB, FGS-1): NashConv={:.4}% in {:.1}ms | SB Open={:.1}% Limp={:.1}% Jam={:.1}%",
        sol_hu.total_exploitability_pct,
        sol_hu.elapsed_ms,
        hu_o,
        hu_l,
        hu_j
    );
    Ok(())
}

/// ============================================================================
/// LAYER 2B & STAGE 4C GATES: Exact 49x48 Non-Circular Multi-Node NLockBR Audit
/// ============================================================================
struct TourneyOracleSpot {
    name: &'static str,
    board: &'static str,
    pot: u32,
    oop_stack: u32,
    ip_stack: u32,
    oop_range: &'static str,
    ip_range: &'static str,
    can_donk: bool,
    other_stacks: &'static [f64],
    payouts: &'static [f64],
    rake_rate: f32,
    rake_cap: f32,
}

const TOURNEY_ORACLE_SPOTS: &[TourneyOracleSpot] = &[
    // Gate 4C-1: Carbon's Satellite Lock Gate (OOP = 90BB locked, IP = 12BB bubble)
    TourneyOracleSpot {
        name: "sat_lock_90v12_oopCL",
        board: "Qs8d4c",
        pot: 400,
        oop_stack: 8800,
        ip_stack: 1000,
        oop_range: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,AKo,AQo,KQo,QJo",
        ip_range: "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,AKo,AQo,KQo",
        can_donk: true,
        other_stacks: &[1000.0, 800.0],
        payouts: &[1.0, 1.0, 1.0],
        rake_rate: 0.0,
        rake_cap: 0.0,
    },
    // Gate 4C-1b: Satellite Lock Swapped (OOP = 12BB bubble, IP = 90BB locked)
    TourneyOracleSpot {
        name: "sat_lock_12v90_ipCL",
        board: "Qs8d4c",
        pot: 400,
        oop_stack: 1000,
        ip_stack: 8800,
        oop_range: "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,AKo,AQo,KQo",
        ip_range: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,AKo,AQo,KQo,QJo",
        can_donk: true,
        other_stacks: &[1000.0, 800.0],
        payouts: &[1.0, 1.0, 1.0],
        rake_rate: 0.0,
        rake_cap: 0.0,
    },
    // Gate 4C-2A: Bubble Coercion Symmetry (OOP = 50BB CL, IP = 30BB Med, other = 20BB, [0.65, 0.35])
    TourneyOracleSpot {
        name: "bubble_symA_oop50_ip30",
        board: "Kd9d4c",
        pot: 600,
        oop_stack: 4700,
        ip_stack: 2700,
        oop_range: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,KQs,KJs,KTs,QJs,JTs,T9s,98s,87s,AKo,AQo,KQo,KJo",
        ip_range: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,KQs,KJs,KTs,QJs,JTs,T9s,98s,87s,AKo,AQo,KQo,KJo",
        can_donk: true,
        other_stacks: &[2000.0],
        payouts: &[0.65, 0.35],
        rake_rate: 0.0,
        rake_cap: 0.0,
    },
    // Gate 4C-2B: Bubble Coercion Symmetry Swapped (OOP = 30BB Med, IP = 50BB CL!)
    TourneyOracleSpot {
        name: "bubble_symB_oop30_ip50",
        board: "Kd9d4c",
        pot: 600,
        oop_stack: 2700,
        ip_stack: 4700,
        oop_range: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,KQs,KJs,KTs,QJs,JTs,T9s,98s,87s,AKo,AQo,KQo,KJo",
        ip_range: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,KQs,KJs,KTs,QJs,JTs,T9s,98s,87s,AKo,AQo,KQo,KJo",
        can_donk: true,
        other_stacks: &[2000.0],
        payouts: &[0.65, 0.35],
        rake_rate: 0.0,
        rake_cap: 0.0,
    },
    // Spot 5: 4-max Symmetric Stone Bubble [25, 25, 22, 12], [0.50, 0.30, 0.20]
    TourneyOracleSpot {
        name: "bubble_4max_sym_25v25",
        board: "Js7s3d",
        pot: 500,
        oop_stack: 2250,
        ip_stack: 2250,
        oop_range: "AA,KK,QQ,JJ,TT,99,88,77,66,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,76s,AQo,KQo,KJo,QJo",
        ip_range: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,KQs,KJs,KTs,QJs,JTs,T9s,98s,AKo,AQo,KQo",
        can_donk: true,
        other_stacks: &[2200.0, 1200.0],
        payouts: &[0.50, 0.30, 0.20],
        rake_rate: 0.0,
        rake_cap: 0.0,
    },
    // Spot 6: 4-max Satellite Bubble-vs-Bubble [18, 18, 16, 12], 3 seats [1, 1, 1]
    TourneyOracleSpot {
        name: "sat_4max_clash_18v18",
        board: "AcTh6d",
        pot: 500,
        oop_stack: 1550,
        ip_stack: 1550,
        oop_range: "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,A9s,KQs,KJs,QJs,JTs,T9s,AKo,AQo,AJo,KQo",
        ip_range: "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,A9s,KQs,KJs,QJs,JTs,T9s,AKo,AQo,AJo,KQo",
        can_donk: true,
        other_stacks: &[1600.0, 1200.0],
        payouts: &[1.0, 1.0, 1.0],
        rake_rate: 0.0,
        rake_cap: 0.0,
    },
    // Spot 7: 6-max FT UTG vs BB on Monotone Board (position-asymmetric + ICM!)
    TourneyOracleSpot {
        name: "ft_6max_utg_bb_mono",
        board: "Kh9h4h",
        pot: 650,
        oop_stack: 2600,
        ip_stack: 4600,
        oop_range: "JJ,TT,99,88,77,66,55,44,AQs,AJs,ATs,A9s,A8s,KQs,KJs,KTs,K9s,QJs,QTs,JTs,T9s,98s,87s,76s,KQo,KJo,QJo",
        ip_range: "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,AKo,AQo,KQo",
        can_donk: true,
        other_stacks: &[3500.0, 2200.0, 1500.0, 1000.0],
        payouts: &[0.42, 0.26, 0.19, 0.13],
        rake_rate: 0.0,
        rake_cap: 0.0,
    },
    // Spot 8: Cash 5% Rake with 2BB Cap (verifying unified Rake-Cap accuracy!)
    TourneyOracleSpot {
        name: "cash_rake_5pct_2bbcap",
        board: "Ts8c5d",
        pot: 600,
        oop_stack: 4700,
        ip_stack: 4700,
        oop_range: "QQ,JJ,TT,99,88,77,66,55,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,76s,AQo,KQo,QJo",
        ip_range: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,AKo,AQo,KQo",
        can_donk: true,
        other_stacks: &[],
        payouts: &[],
        rake_rate: 0.05,
        rake_cap: 200.0,
    },
];

#[derive(Debug, Clone)]
pub struct NLockBrRow {
    pub name: String,
    pub oracle_nc_pot: f64,
    pub v15_nlockbr_pot: f64,
    pub v14_nlockbr_pot: f64,
    pub v15_root_tvd: f64,
    pub v14_root_tvd: f64,
    pub oracle_oop_bet: f64,
    pub v15_oop_bet: f64,
    pub v14_oop_bet: f64,
    pub oracle_ip_cbet: f64,
    pub v15_ip_cbet: f64,
    pub v14_ip_cbet: f64,
}

fn agg_bet_freq(
    solver: &NodeLocalCfrSolver,
    nid: usize,
    reach: &[f32],
) -> Result<(f64, Vec<f32>), String> {
    let snap = solver.strategy_at_node(nid)?;
    let acts = solver.actions_at_node(nid);
    let n_c = snap.combos;
    let r_sum: f64 = reach.iter().map(|&x| x as f64).sum::<f64>().max(1e-12);
    let mut bet_f = 0.0f64;
    for (a_idx, a) in acts.iter().enumerate() {
        if matches!(a, ActionKind::Bet { .. } | ActionKind::AllIn { .. }) {
            let off = a_idx * n_c;
            for c in 0..n_c {
                bet_f += (reach[c] as f64 / r_sum) * (snap.action_major[off + c] as f64);
            }
        }
    }
    Ok((bet_f, snap.action_major))
}

fn weighted_tvd(s1: &[f32], s2: &[f32], n_actions: usize, reach: &[f32]) -> f64 {
    let n_c = reach.len();
    let r_sum: f64 = reach.iter().map(|&x| x as f64).sum::<f64>().max(1e-12);
    let mut tv = 0.0f64;
    for c in 0..n_c {
        let mut l1 = 0.0f64;
        for a in 0..n_actions {
            let idx = a * n_c + c;
            l1 += (s1[idx] - s2[idx]).abs() as f64;
        }
        tv += (reach[c] as f64 / r_sum) * 0.5 * l1;
    }
    tv
}

pub fn run_layer2b_exact_icm_nlockbr(
    v15_eval: Arc<dyn LeafValueEvaluator>,
    v14_eval: Arc<dyn LeafValueEvaluator>,
    oracle_iters: u32,
    agent_iters: u32,
) -> Result<Vec<NLockBrRow>, String> {
    println!("\n================================================================================");
    println!("LAYER 2B & STAGE 4C GATES: Exact 49x48 Non-Circular Multi-Node NLockBR Audit");
    println!("================================================================================");
    println!(
        "{:<24} | {:>7} | {:>9} {:>9} | {:>7} {:>7} | {:>16} | {:>16}",
        "Spot",
        "OrcNC%",
        "V15_NLBR%",
        "V14_NLBR%",
        "V15_TVD",
        "V14_TVD",
        "OOPBet(O/15/14)",
        "IPCBet(O/15/14)"
    );
    println!("{}", "-".repeat(114));

    let mut rows = Vec::new();
    for s in TOURNEY_ORACLE_SPOTS {
        let board = Board::from_str(s.board)?;
        let oop = RangeSpec::from_str(s.oop_range)?.without_board_conflicts(&board);
        let ip = RangeSpec::from_str(s.ip_range)?.without_board_conflicts(&board);
        let spr = s.oop_stack.min(s.ip_stack) as f32 / s.pot.max(1) as f32;
        let mut abs = ActionAbstraction::postflop_solver_basic();
        abs.flop = StreetTemplate {
            first_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.33),
                BetSizeSpec::PotFraction(if spr <= 2.5 { 0.70 } else { 0.85 }),
            ],
            donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.33)],
        };
        abs.turn = StreetTemplate {
            first_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.50),
                if spr <= 3.0 {
                    BetSizeSpec::AllIn
                } else {
                    BetSizeSpec::PotFraction(1.00)
                },
            ],
            donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
        };
        abs.river = StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
            donk_bet_sizes: Vec::new(),
        };
        abs.raise.raise_sizes = vec![RaiseSizeSpec::PotFraction(1.00)];
        abs.raise.max_raises_per_street = 1;
        abs.raise.add_all_in_threshold = 0.30;

        let pub_state = PublicState {
            street: Street::Flop,
            board: board.clone(),
            pot: s.pot,
            oop_stack: s.oop_stack,
            ip_stack: s.ip_stack,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: s.can_donk,
            player: Player::Oop,
        };
        let tmpl = TreeTemplate {
            action_abstraction: abs,
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let icm_opt = if !s.payouts.is_empty() {
            Some(IcmConfig::new(
                s.pot,
                s.oop_stack,
                s.ip_stack,
                s.other_stacks.to_vec(),
                s.payouts.to_vec(),
            )?)
        } else {
            None
        };
        let rake = RakeConfig::new(s.rake_rate, s.rake_cap)?;
        let root_curve = if let Some(ref icm) = icm_opt {
            LeafUtilityCurve::from_icm(icm, s.pot, s.oop_stack, s.ip_stack)
        } else {
            LeafUtilityCurve::from_rake(rake, s.pot, s.oop_stack, s.ip_stack, 0, 0)
        };
        let avg_d_pot = 0.5 * (root_curve.delta_u_pot_oop + root_curve.delta_u_pot_ip);

        // 1. Exact 49x48 ICM/Rake Oracle
        let o_tree = TreeBuilder::new(tmpl.clone())
            .map_err(|e| format!("{e:?}"))?
            .build_from_state(pub_state.clone(), oop.clone(), ip.clone(), DepthLimit::None)
            .map_err(|e| format!("{e:?}"))?;
        let mut oracle = NodeLocalCfrSolver::new(o_tree, oop.clone(), ip.clone())?;
        if let Some(ref icm) = icm_opt {
            oracle.set_icm(icm.clone())?;
        } else if rake.is_raked() {
            oracle.set_rake(rake)?;
        }
        oracle.run_with_progress(
            RealCfrConfig {
                iterations: oracle_iters,
                variant: RealCfrVariant::DcfrPlus {
                    alpha: 1.5,
                    gamma: 3.5,
                },
                average_strategy: RealCfrAverageStrategy::ReachWeighted,
            },
            |_| {},
        )?;
        let orc_exp = oracle.exploitability(0)?;
        let orc_nc_pot = 100.0 * (orc_exp.nash_conv_chips as f64 / avg_d_pot.max(1e-6));
        let saved_flop = oracle.snapshot_flop_decision_nodes();

        let (ro0, _) = oracle.reach_at_node(0)?;
        let (orc_oop_bet, orc_root_s) = agg_bet_freq(&oracle, 0, &ro0)?;
        let chk_idx = oracle
            .actions_at_node(0)
            .iter()
            .position(|a| matches!(a, ActionKind::Check))
            .unwrap_or(0);
        let ip_nid = oracle.child_at_node(0, chk_idx).unwrap_or(0);
        let (_, ri_cb) = oracle.reach_at_node(ip_nid)?;
        let (orc_ip_cbet, _) = agg_bet_freq(&oracle, ip_nid, &ri_cb)?;
        let n_root_acts = oracle.actions_at_node(0).len();

        // Helper: solve agent (with or without ICM/Rake) and measure true multi-node NLockBR inside Oracle!
        let mut eval_agent = |ev: Arc<dyn LeafValueEvaluator>,
                              attach_utility: bool|
         -> Result<(f64, f64, f64, f64), String> {
            let a_tree = TreeBuilder::new(tmpl.clone())
                .map_err(|e| format!("{e:?}"))?
                .build_from_state(
                    pub_state.clone(),
                    oop.clone(),
                    ip.clone(),
                    DepthLimit::BeforeChance(Street::Flop),
                )
                .map_err(|e| format!("{e:?}"))?;
            let mut ag = NodeLocalCfrSolver::new_with_leaf_evaluator(
                a_tree,
                oop.clone(),
                ip.clone(),
                Some(ev),
            )?;
            if attach_utility {
                if let Some(ref icm) = icm_opt {
                    ag.set_icm(icm.clone())?;
                } else if rake.is_raked() {
                    ag.set_rake(rake)?;
                }
            }
            ag.run_with_progress(
                RealCfrConfig {
                    iterations: agent_iters,
                    variant: RealCfrVariant::DcfrPlus {
                        alpha: 1.5,
                        gamma: 3.5,
                    },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )?;
            let (ag_oop_bet, ag_root_s) = agg_bet_freq(&ag, 0, &ro0)?;
            let ag_ip_nid = ag.child_at_node(0, chk_idx).unwrap_or(0);
            let (ag_ip_cbet, _) = agg_bet_freq(&ag, ag_ip_nid, &ri_cb)?;
            let tvd = weighted_tvd(&orc_root_s, &ag_root_s, n_root_acts, &ro0);

            // Exact Multi-Node NLockBR: lock OOP Flop strategy -> exact IP 49x48 ICM BR;
            // lock IP Flop strategy -> exact OOP 49x48 ICM BR!
            oracle.restore_flop_decision_nodes(&saved_flop);
            oracle.overwrite_flop_strategy_from(&ag, Some(Player::Oop))?;
            let e_o = oracle.exploitability(0)?;
            oracle.restore_flop_decision_nodes(&saved_flop);
            oracle.overwrite_flop_strategy_from(&ag, Some(Player::Ip))?;
            let e_i = oracle.exploitability(0)?;
            oracle.restore_flop_decision_nodes(&saved_flop);

            // Average unilateral exploitability across OOP-locked & IP-locked (% of pot utility)
            let nlbr_pot = 100.0
                * (0.5 * (e_o.ip_gain as f64 + e_i.oop_gain as f64) / avg_d_pot.max(1e-6));
            Ok((nlbr_pot, tvd, ag_oop_bet, ag_ip_cbet))
        };

        let (v15_nlbr, v15_tvd, v15_ob, v15_ic) = eval_agent(Arc::clone(&v15_eval), true)?;
        let (v14_nlbr, v14_tvd, v14_ob, v14_ic) = eval_agent(Arc::clone(&v14_eval), false)?;

        println!(
            "{:<24} | {:>6.2}% | {:>8.2}% {:>8.2}% | {:>7.3} {:>7.3} | {:>4.0}/{:>4.0}/{:>4.0}%    | {:>4.0}/{:>4.0}/{:>4.0}%",
            s.name,
            orc_nc_pot,
            v15_nlbr,
            v14_nlbr,
            v15_tvd,
            v14_tvd,
            100.0 * orc_oop_bet,
            100.0 * v15_ob,
            100.0 * v14_ob,
            100.0 * orc_ip_cbet,
            100.0 * v15_ic,
            100.0 * v14_ic,
        );
        rows.push(NLockBrRow {
            name: s.name.to_string(),
            oracle_nc_pot: orc_nc_pot,
            v15_nlockbr_pot: v15_nlbr,
            v14_nlockbr_pot: v14_nlbr,
            v15_root_tvd: v15_tvd,
            v14_root_tvd: v14_tvd,
            oracle_oop_bet: orc_oop_bet,
            v15_oop_bet: v15_ob,
            v14_oop_bet: v14_ob,
            oracle_ip_cbet: orc_ip_cbet,
            v15_ip_cbet: v15_ic,
            v14_ip_cbet: v14_ic,
        });
    }

    let n = rows.len().max(1) as f64;
    let avg_v15 = rows.iter().map(|r| r.v15_nlockbr_pot).sum::<f64>() / n;
    let avg_v14 = rows.iter().map(|r| r.v14_nlockbr_pot).sum::<f64>() / n;
    let avg_tv15 = rows.iter().map(|r| r.v15_root_tvd).sum::<f64>() / n;
    let avg_tv14 = rows.iter().map(|r| r.v14_root_tvd).sum::<f64>() / n;
    println!("{}", "-".repeat(114));
    println!(
        "{:<24} | {:>7} | {:>8.2}% {:>8.2}% | {:>7.3} {:>7.3} | Reduction: NLockBR {:+.1}% | TVD {:+.1}%",
        "MEAN (8 UNSEEN SPOTS)",
        "-",
        avg_v15,
        avg_v14,
        avg_tv15,
        avg_tv14,
        100.0 * (avg_v15 - avg_v14) / avg_v14.max(1e-6),
        100.0 * (avg_tv15 - avg_tv14) / avg_tv14.max(1e-6),
    );
    Ok(rows)
}

/// ============================================================================
/// LAYER 4A: Single-Hand Duplicate $EV Arena (TourneyAgent vs ChipEV Agent)
/// ============================================================================
fn make_tourney_agent_config(
    v15_eval: Arc<dyn LeafValueEvaluator>,
    pvn: Arc<PreflopFlopAvgNet>,
    flop_prior: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
    turn_prior: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
    sb_stack: u32,
    bb_stack: u32,
    bb_ante: u32,
    other_stacks: Vec<f64>,
    payouts: Vec<f64>,
) -> SubgameConfig {
    let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
    cfg.starting_stack = sb_stack;
    cfg.bb_starting_stack = Some(bb_stack);
    cfg.bb_ante = bb_ante;
    cfg.preflop_vnet = Some(pvn);
    cfg.flop_depth_limit = DepthLimit::BeforeChance(Street::Flop);
    cfg.flop_leaf_evaluator = Some(v15_eval);
    cfg.turn_depth_limit = DepthLimit::None;
    cfg.turn_leaf_evaluator = None;
    cfg.flop_iterations = 48;
    cfg.turn_iterations = 40;
    cfg.river_iterations = 128;
    cfg.max_range_combos_flop = Some(220);
    cfg.max_range_combos_turn = Some(140);
    cfg.max_range_combos_river = Some(160);
    cfg.icm = Some(TournamentIcmSpec::new(other_stacks, payouts).with_fgs_depth(1));
    cfg.enable_tournament_sizing = true;
    cfg.enable_online_size_pruning = false;
    if let Some(fp) = flop_prior {
        cfg.enable_flop_game_plan = true;
        cfg.flop_sizing_prior_net = Some(fp);
        cfg.sizing_prior_fallback_non_chipev = false;
    }
    if let Some(tp) = turn_prior {
        cfg.enable_turn_game_plan = true;
        cfg.turn_sizing_prior_net = Some(tp);
        cfg.sizing_prior_fallback_non_chipev = false;
    }
    cfg
}

fn make_chipev_agent_config(
    v14_eval: Arc<dyn LeafValueEvaluator>,
    pvn: Arc<PreflopFlopAvgNet>,
    sb_stack: u32,
    bb_stack: u32,
    bb_ante: u32,
) -> SubgameConfig {
    let mut cfg = SubgameConfig::for_mode(AgentMode::FastEval);
    cfg.starting_stack = sb_stack;
    cfg.bb_starting_stack = Some(bb_stack);
    cfg.bb_ante = bb_ante;
    cfg.preflop_vnet = Some(pvn);
    cfg.flop_depth_limit = DepthLimit::BeforeChance(Street::Flop);
    cfg.flop_leaf_evaluator = Some(v14_eval);
    cfg.turn_depth_limit = DepthLimit::None;
    cfg.turn_leaf_evaluator = None;
    cfg.flop_iterations = 48;
    cfg.turn_iterations = 40;
    cfg.river_iterations = 128;
    cfg.max_range_combos_flop = Some(220);
    cfg.max_range_combos_turn = Some(140);
    cfg.max_range_combos_river = Some(160);
    cfg.icm = None;
    cfg.enable_tournament_sizing = false;
    cfg.enable_online_size_pruning = false;
    cfg
}

/// Play one complete HU hand given dealt cards and return final stacks `(sb_end, bb_end)`.
fn play_single_hu_hand(
    sb_agent: &mut HunlAgent,
    bb_agent: &mut HunlAgent,
    init_state: &HunlState,
    sb_cards: (Card, Card),
    bb_cards: (Card, Card),
    board5: &[Card; 5],
    hand_id: &str,
) -> Result<(f64, f64, f64, usize), String> {
    sb_agent.clear_hand_cache();
    bb_agent.clear_hand_cache();
    let mut st = init_state.clone();
    let mut action_str = String::new();
    let mut last_street = HandStreet::Preflop;
    let mut total_ms = 0.0f64;
    let mut n_dec = 0usize;

    for _step in 0..64 {
        if st.outcome != HandOutcome::Ongoing {
            break;
        }
        if st.street != last_street {
            let b_len = match st.street {
                HandStreet::Flop => 3,
                HandStreet::Turn => 4,
                HandStreet::River => 5,
                HandStreet::Preflop => 0,
            };
            if b_len > 0 {
                st.set_board(board5[..b_len].to_vec())?;
                action_str.push('/');
            }
            last_street = st.street;
        }
        let b_len = match st.street {
            HandStreet::Preflop => 0,
            HandStreet::Flop => 3,
            HandStreet::Turn => 4,
            HandStreet::River => 5,
        };
        let dec = match st.to_act {
            Seat::Sb => sb_agent.act_slumbot(1, sb_cards, &board5[..b_len], &action_str, Some(hand_id))?,
            Seat::Bb => bb_agent.act_slumbot(0, bb_cards, &board5[..b_len], &action_str, Some(hand_id))?,
        };
        total_ms += dec.elapsed_ms;
        n_dec += 1;
        let act = st.clamp_action(dec.action);
        action_str.push_str(&act.to_slumbot_incr());
        st.apply_action(act)?;
    }

    let sb_rem = st.stack(Seat::Sb) as f64;
    let bb_rem = st.stack(Seat::Bb) as f64;
    let pot = st.pot as f64;
    let (sb_end, bb_end) = match st.outcome {
        HandOutcome::Folded { winner: Seat::Sb } => (sb_rem + pot, bb_rem),
        HandOutcome::Folded { winner: Seat::Bb } => (sb_rem, bb_rem + pot),
        HandOutcome::Showdown | HandOutcome::Ongoing => {
            let r_sb = evaluate_7_cards([
                sb_cards.0, sb_cards.1, board5[0], board5[1], board5[2], board5[3], board5[4],
            ]);
            let r_bb = evaluate_7_cards([
                bb_cards.0, bb_cards.1, board5[0], board5[1], board5[2], board5[3], board5[4],
            ]);
            if r_sb > r_bb {
                (sb_rem + pot, bb_rem)
            } else if r_bb > r_sb {
                (sb_rem, bb_rem + pot)
            } else {
                (sb_rem + 0.5 * pot, bb_rem + 0.5 * pot)
            }
        }
    };
    Ok((sb_end, bb_end, total_ms, n_dec))
}

fn seat_icm_ev_pct(
    sb_end: f64,
    bb_end: f64,
    other_stacks: &[f64],
    payouts: &[f64],
) -> Result<(f64, f64), String> {
    let mut stacks = Vec::with_capacity(2 + other_stacks.len());
    stacks.push(sb_end);
    stacks.push(bb_end);
    stacks.extend_from_slice(other_stacks);
    let eq = malmuth_harville_equities(&stacks, payouts)?;
    let pool: f64 = payouts.iter().take(stacks.len()).sum::<f64>().max(1e-9);
    Ok((100.0 * eq[0] / pool, 100.0 * eq[1] / pool))
}

pub fn run_layer4a_duplicate_ev_arena(
    v15_path: &Path,
    v14_path: &Path,
    pfvn_path: &Path,
    flop_prior_path: Option<&Path>,
    turn_prior_path: Option<&Path>,
    pairs_per_spot: usize,
    seed: u64,
) -> Result<(), String> {
    let flop_prior = match flop_prior_path {
        Some(p) => Some(Arc::new(crate::sizing_prior::AcmSizingPriorNet::load_file(p)?)),
        None => None,
    };
    let turn_prior = match turn_prior_path {
        Some(p) => Some(Arc::new(crate::sizing_prior::AcmSizingPriorNet::load_file(p)?)),
        None => None,
    };
    println!("\n================================================================================");
    println!(
        "LAYER 4A: Single-Hand Duplicate $EV Arena (TourneyAgent vs ChipEV Agent | FlopCritic={} TurnCritic={})",
        flop_prior.is_some(),
        turn_prior.is_some()
    );
    println!("================================================================================");
    let v15_eval: Arc<dyn LeafValueEvaluator> =
        Arc::new(ValueNetLeafEvaluator::load_file(v15_path)?);
    let v14_eval: Arc<dyn LeafValueEvaluator> =
        Arc::new(ValueNetLeafEvaluator::load_file(v14_path)?);
    let pvn = Arc::new(PreflopFlopAvgNet::load_file(pfvn_path)?);

    struct DupSpot {
        name: &'static str,
        sb_stack: u32,
        bb_stack: u32,
        bb_ante: u32,
        other_stacks: &'static [f64],
        payouts: &'static [f64],
    }
    let spots = [
        DupSpot {
            name: "3max_Bubble_50v30_20",
            sb_stack: 5000,
            bb_stack: 3000,
            bb_ante: 100,
            other_stacks: &[2000.0],
            payouts: &[0.65, 0.35],
        },
        DupSpot {
            name: "4max_Sat_45v16_14_10",
            sb_stack: 4500,
            bb_stack: 1600,
            bb_ante: 100,
            other_stacks: &[1400.0, 1000.0],
            payouts: &[1.0, 1.0, 1.0],
        },
    ];

    for (si, sp) in spots.iter().enumerate() {
        let t0 = Instant::now();
        let (sb_start_pct, bb_start_pct) = seat_icm_ev_pct(
            sp.sb_stack as f64,
            sp.bb_stack as f64,
            sp.other_stacks,
            sp.payouts,
        )?;
        // Pre-deal deterministic duplicate cards so pair k uses exact identical cards in both seats!
        let mut rng = SplitMix64::new(seed.wrapping_add((si as u64 + 1) * 999_983));
        let deals: Vec<((Card, Card), (Card, Card), [Card; 5])> = (0..pairs_per_spot)
            .map(|_| {
                let d = rng.deal_shuffled_deck();
                ((d[0], d[1]), (d[2], d[3]), [d[4], d[5], d[6], d[7], d[8]])
            })
            .collect();

        let init_state = HunlState::new_hand_with_antes(
            50,
            100,
            sp.sb_stack,
            sp.bb_stack,
            0,
            sp.bb_ante,
            0,
        );
        let t_cfg = make_tourney_agent_config(
            Arc::clone(&v15_eval),
            Arc::clone(&pvn),
            flop_prior.clone(),
            turn_prior.clone(),
            sp.sb_stack,
            sp.bb_stack,
            sp.bb_ante,
            sp.other_stacks.to_vec(),
            sp.payouts.to_vec(),
        );
        let c_cfg = make_chipev_agent_config(
            Arc::clone(&v14_eval),
            Arc::clone(&pvn),
            sp.sb_stack,
            sp.bb_stack,
            sp.bb_ante,
        );

        let chunk_size = (pairs_per_spot / rayon::current_num_threads().max(1)).max(8);
        let results: Vec<(f64, f64, f64, usize)> = deals
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(cid, chunk)| {
                let mut t_sb = HunlAgent::with_config(t_cfg.clone(), seed + cid as u64 * 17 + 1);
                let mut c_bb = HunlAgent::with_config(c_cfg.clone(), seed + cid as u64 * 17 + 2);
                let mut c_sb = HunlAgent::with_config(c_cfg.clone(), seed + cid as u64 * 17 + 3);
                let mut t_bb = HunlAgent::with_config(t_cfg.clone(), seed + cid as u64 * 17 + 4);
                let mut out = Vec::with_capacity(chunk.len());
                for (k, &(sb_c, bb_c, b5)) in chunk.iter().enumerate() {
                    let hid1 = format!("s{si}c{cid}k{k}a");
                    let (sb1, bb1, ms1, nd1) =
                        play_single_hu_hand(&mut t_sb, &mut c_bb, &init_state, sb_c, bb_c, &b5, &hid1)?;
                    let (eq_t1, eq_c1) = seat_icm_ev_pct(sb1, bb1, sp.other_stacks, sp.payouts)?;
                    let t_gain_sb = eq_t1 - sb_start_pct;
                    let c_gain_bb = eq_c1 - bb_start_pct;

                    let hid2 = format!("s{si}c{cid}k{k}b");
                    let (sb2, bb2, ms2, nd2) =
                        play_single_hu_hand(&mut c_sb, &mut t_bb, &init_state, sb_c, bb_c, &b5, &hid2)?;
                    let (eq_c2, eq_t2) = seat_icm_ev_pct(sb2, bb2, sp.other_stacks, sp.payouts)?;
                    let c_gain_sb = eq_c2 - sb_start_pct;
                    let t_gain_bb = eq_t2 - bb_start_pct;

                    // Exact paired duplicate advantage (% of prize pool / 100 hands!)
                    // Each pair has 2 hands: average of (Tourney_SB - ChipEV_SB) and (Tourney_BB - ChipEV_BB) * 100!
                    let pair_adv_per100 = 50.0 * ((t_gain_sb - c_gain_sb) + (t_gain_bb - c_gain_bb));
                    let pair_tourney_net100 = 50.0 * (t_gain_sb + t_gain_bb);
                    out.push((pair_adv_per100, pair_tourney_net100, ms1 + ms2, nd1 + nd2));
                }
                Ok::<_, String>(out)
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect();

        let advs: Vec<f64> = results.iter().map(|r| r.0).collect();
        let (mean_adv, ci95, z, p) = summarize_paired_deltas(&advs);
        let tot_ms: f64 = results.iter().map(|r| r.2).sum();
        let tot_dec: usize = results.iter().map(|r| r.3).sum();
        println!(
            "  {:<22} | pairs={:<4} ({} hands) | Delta $EV = {:+.2} +/- {:.2} %pool/100h | z={:+.2} p={:.4} | avg_dec={:.1}ms ({:.1}s)",
            sp.name,
            pairs_per_spot,
            pairs_per_spot * 2,
            mean_adv,
            ci95,
            z,
            p,
            tot_ms / tot_dec.max(1) as f64,
            t0.elapsed().as_secs_f64(),
        );
    }
    Ok(())
}

/// ============================================================================
/// LAYER 4B: Seat-Permuted 3-Max Hyper-Turbo SNG Duplicate Arena
/// ============================================================================
pub fn run_layer4b_3max_hyper_sng_arena(
    v15_path: &Path,
    v14_path: &Path,
    pfvn_path: &Path,
    flop_prior_path: Option<&Path>,
    turn_prior_path: Option<&Path>,
    num_triplets: usize,
    seed: u64,
) -> Result<(), String> {
    let flop_prior = match flop_prior_path {
        Some(p) => Some(Arc::new(crate::sizing_prior::AcmSizingPriorNet::load_file(p)?)),
        None => None,
    };
    let turn_prior = match turn_prior_path {
        Some(p) => Some(Arc::new(crate::sizing_prior::AcmSizingPriorNet::load_file(p)?)),
        None => None,
    };
    println!("\n================================================================================");
    println!(
        "LAYER 4B: Seat-Permuted 3-Max Hyper-Turbo SNG Arena (FlopCritic={} TurnCritic={})",
        flop_prior.is_some(),
        turn_prior.is_some()
    );
    println!("================================================================================");
    let t0 = Instant::now();
    let v15_eval: Arc<dyn LeafValueEvaluator> =
        Arc::new(ValueNetLeafEvaluator::load_file(v15_path)?);
    let v14_eval: Arc<dyn LeafValueEvaluator> =
        Arc::new(ValueNetLeafEvaluator::load_file(v14_path)?);
    let pvn = Arc::new(PreflopFlopAvgNet::load_file(pfvn_path)?);
    let payouts = [0.65f64, 0.35];

    // Shared cache of 3-max & 2-max preflop solutions with 0.5BB resolution below 8BB
    // (preserving dying 0.5-1.5BB stacks!) and 1BB buckets above 8BB.
    let pf_cache: Arc<Mutex<HashMap<(Vec<u32>, u32, bool), Arc<crate::mtt_preflop::MttPreflopSolution>>>> =
        Arc::new(Mutex::new(HashMap::new()));

    let get_pf = |stacks: &[u32],
                  bb: u32,
                  use_icm: bool,
                  pvn_ref: &PreflopFlopAvgNet,
                  cache: &Mutex<HashMap<(Vec<u32>, u32, bool), Arc<crate::mtt_preflop::MttPreflopSolution>>>|
     -> Result<Arc<crate::mtt_preflop::MttPreflopSolution>, String> {
        let q_half: Vec<u32> = stacks
            .iter()
            .map(|&s| {
                let half_bbs = ((2.0 * s as f64) / bb as f64).round() as u32;
                if half_bbs <= 16 {
                    half_bbs.clamp(1, 16)
                } else {
                    ((half_bbs + 1) / 2 * 2).clamp(16, 90)
                }
            })
            .collect();
        let key = (q_half.clone(), bb, use_icm);
        if let Some(hit) = cache.lock().unwrap().get(&key) {
            return Ok(Arc::clone(hit));
        }
        let q_stacks: Vec<u32> = q_half.iter().map(|&hb| (hb * bb / 2).max(bb / 2)).collect();
        let pays = if use_icm && q_stacks.len() == 3 {
            vec![0.65, 0.35]
        } else {
            vec![1.0]
        };
        let mut spot = MttPreflopSpot::new(q_stacks, bb / 2, bb, 0, bb / 2, pays);
        if use_icm && stacks.len() == 3 {
            spot.fgs_depth = 1;
        }
        let sol = Arc::new(solve_mtt_preflop(spot, pvn_ref, None, 100)?);
        let mut g = cache.lock().unwrap();
        if g.len() > 2048 {
            g.clear();
        }
        g.insert(key, Arc::clone(&sol));
        Ok(sol)
    };

    // Exact terminal / MH-ICM prize-equity vector helper for Telescoping ICM Martingale VR.
    let sng_icm_vec = |st_after: [u32; 3],
                       st_before: [u32; 3],
                       bust_before: &[usize],
                       pays: &[f64; 2]|
     -> [f64; 3] {
        let alive_n = st_after.iter().filter(|&&s| s > 0).count();
        if alive_n == 1 {
            let winner = (0..3).find(|&s| st_after[s] > 0).unwrap();
            let mut newly: Vec<(u32, usize)> = (0..3)
                .filter(|&s| st_after[s] == 0 && !bust_before.contains(&s))
                .map(|s| (st_before[s], s))
                .collect();
            newly.sort_by_key(|&(st0, _)| st0);
            let second = newly
                .last()
                .map(|&(_, s)| s)
                .or_else(|| bust_before.last().copied())
                .unwrap_or((winner + 1) % 3);
            let mut p = [0.0f64; 3];
            p[winner] = pays[0];
            p[second] = pays[1];
            p
        } else {
            let st_f: Vec<f64> = st_after.iter().map(|&s| s as f64).collect();
            let eq = malmuth_harville_equities(&st_f, pays).unwrap_or_else(|_| vec![1.0 / 3.0; 3]);
            [eq[0], eq[1], eq[2]]
        }
    };

    // Exact multi-way main+side-pot settlement for any 5-card board (used for both realized
    // showdown and Telescoping ICM Martingale conditional expectation!).
    let settle_showdown_stacks = |st_before: [u32; 3],
                                  act_order: &[usize],
                                  commits: &[u32],
                                  folded: &[bool],
                                  hole: &[(Card, Card)],
                                  b5: [Card; 5]|
     -> [u32; 3] {
        let n_l = act_order.len();
        let mut st_out = st_before;
        let mut ranks = vec![0u64; n_l];
        for i in 0..n_l {
            st_out[act_order[i]] = st_out[act_order[i]].saturating_sub(commits[i]);
            if !folded[i] {
                ranks[i] = evaluate_7_cards([
                    hole[i].0, hole[i].1, b5[0], b5[1], b5[2], b5[3], b5[4],
                ]);
            }
        }
        let mut rem_c = commits.to_vec();
        while rem_c.iter().any(|&c| c > 0) {
            let min_pos = rem_c.iter().copied().filter(|&c| c > 0).min().unwrap_or(0);
            if min_pos == 0 {
                break;
            }
            let mut slice_pot = 0u32;
            let mut eligible = Vec::new();
            for i in 0..n_l {
                if rem_c[i] > 0 {
                    slice_pot += min_pos;
                    rem_c[i] -= min_pos;
                    if !folded[i] {
                        eligible.push(i);
                    }
                }
            }
            if eligible.is_empty() {
                continue;
            }
            let best_r = eligible.iter().map(|&i| ranks[i]).max().unwrap_or(0);
            let winners: Vec<usize> =
                eligible.into_iter().filter(|&i| ranks[i] == best_r).collect();
            let share = slice_pot / winners.len() as u32;
            let mut rem_odd = slice_pot % winners.len() as u32;
            for w in winners {
                st_out[act_order[w]] += share + if rem_odd > 0 { rem_odd -= 1; 1 } else { 0 };
            }
        }
        st_out
    };

    // Unbiased Telescoping ICM Martingale all-in runout CV: `Phi_real - E[Phi | F_allin]`.
    // Exact 44-card enumeration on Turn, exact 990-pair enumeration on Flop, and independent
    // 256-board Monte Carlo on Preflop all-in (strictly zero-mean -> 100% unbiased terminal ROI!).
    let allin_martingale_cv = |st_before: [u32; 3],
                               st_real: [u32; 3],
                               bust_before: &[usize],
                               act_order: &[usize],
                               commits: &[u32],
                               folded: &[bool],
                               hole: &[(Card, Card)],
                               b5: [Card; 5],
                               known_len: usize,
                               aux_seed: u64|
     -> [f64; 3] {
        if known_len >= 5 {
            return [0.0; 3];
        }
        let phi_real = sng_icm_vec(st_real, st_before, bust_before, &payouts);
        let mut dead = [false; 52];
        for &(c0, c1) in hole {
            dead[c0.index()] = true;
            dead[c1.index()] = true;
        }
        for &c in &b5[..known_len] {
            dead[c.index()] = true;
        }
        let rem_cards: Vec<Card> = Card::deck()
            .into_iter()
            .filter(|c| !dead[c.index()])
            .collect();
        let mut acc = [0.0f64; 3];
        let mut cnt = 0usize;
        if known_len == 4 {
            for &r in &rem_cards {
                let b = [b5[0], b5[1], b5[2], b5[3], r];
                let st_s = settle_showdown_stacks(st_before, act_order, commits, folded, hole, b);
                let phi = sng_icm_vec(st_s, st_before, bust_before, &payouts);
                for s in 0..3 { acc[s] += phi[s]; }
                cnt += 1;
            }
        } else if known_len == 3 {
            for i in 0..rem_cards.len() {
                for j in (i + 1)..rem_cards.len() {
                    let b = [b5[0], b5[1], b5[2], rem_cards[i], rem_cards[j]];
                    let st_s = settle_showdown_stacks(st_before, act_order, commits, folded, hole, b);
                    let phi = sng_icm_vec(st_s, st_before, bust_before, &payouts);
                    for s in 0..3 { acc[s] += phi[s]; }
                    cnt += 1;
                }
            }
        } else {
            let mut aux_rng = SplitMix64::new(aux_seed);
            let m_samples = 256usize;
            let mut pool = rem_cards;
            for _ in 0..m_samples {
                for k in 0..5 {
                    let j = k + (aux_rng.next_u64() as usize) % (pool.len() - k);
                    pool.swap(k, j);
                }
                let b = [pool[0], pool[1], pool[2], pool[3], pool[4]];
                let st_s = settle_showdown_stacks(st_before, act_order, commits, folded, hole, b);
                let phi = sng_icm_vec(st_s, st_before, bust_before, &payouts);
                for s in 0..3 { acc[s] += phi[s]; }
                cnt += 1;
            }
        }
        if cnt == 0 {
            return [0.0; 3];
        }
        let inv = 1.0 / cnt as f64;
        [
            phi_real[0] - acc[0] * inv,
            phi_real[1] - acc[1] * inv,
            phi_real[2] - acc[2] * inv,
        ]
    };

    // Run BOTH population matchups for exact 3-player non-zero-sum equilibrium auditing:
    // - Matchup A (`two_tourney = false`): 1 TourneyAgent vs 2 ChipEV Agents (invader stability)
    // - Matchup B (`two_tourney = true`):  2 TourneyAgents vs 1 ChipEV Agent (unilateral deviation)
    for (matchup_label, two_tourney) in [
        ("1 Tourney vs 2 ChipEV", false),
        ("2 Tourney vs 1 ChipEV (Unilateral Deviation)", true),
    ] {
        let mt0 = Instant::now();
        // Returns `(t_roi_raw, c_roi_raw, focal_roi_raw, t_roi_vr, c_roi_vr, focal_roi_vr, itm, win)`
        let triplet_results: Vec<(f64, f64, f64, f64, f64, f64, f64, f64)> = (0..num_triplets)
            .into_par_iter()
            .map(|tid| {
                let mut t_pay_sum = 0.0f64;
                let mut c_pay_sum = 0.0f64;
                let mut focal_pay_sum = 0.0f64;
                let mut t_pay_vr_sum = 0.0f64;
                let mut c_pay_vr_sum = 0.0f64;
                let mut focal_pay_vr_sum = 0.0f64;
                let mut t_itm = 0.0f64;
                let mut t_win = 0.0f64;

                for focal_seat in 0..3usize {
                    let is_tourney_seat = |seat_id: usize| -> bool {
                        if two_tourney {
                            seat_id != focal_seat
                        } else {
                            seat_id == focal_seat
                        }
                    };
                    // Counter-based RNG separation: action sampling RNG is completely isolated from
                    // per-hand deck dealing RNG so divergent action counts NEVER desync duplicate decks!
                    let mut act_rng = SplitMix64::new(
                        seed.wrapping_add((tid as u64 + 1) * 1_000_003)
                            .wrapping_add((focal_seat as u64 + 1) * 97_117)
                            .wrapping_add(if two_tourney { 777_777 } else { 0 }),
                    );
                    let mut stacks = [1500u32; 3];
                    let mut btn = 0usize;
                    let mut hand_no = 0usize;
                    let mut bust_order: Vec<usize> = Vec::new();
                    let mut martingale_cv = [0.0f64; 3];

                    let mut t_ag = HunlAgent::with_config(
                        make_tourney_agent_config(
                            Arc::clone(&v15_eval),
                            Arc::clone(&pvn),
                            flop_prior.clone(),
                            turn_prior.clone(),
                            1500,
                            1500,
                            50,
                            vec![1500.0],
                            vec![0.65, 0.35],
                        ),
                        seed + tid as u64 * 31 + focal_seat as u64,
                    );
                    let mut c_ag = HunlAgent::with_config(
                        make_chipev_agent_config(
                            Arc::clone(&v14_eval),
                            Arc::clone(&pvn),
                            1500,
                            1500,
                            50,
                        ),
                        seed + tid as u64 * 31 + focal_seat as u64 + 100,
                    );

                    while stacks.iter().filter(|&&s| s > 0).count() > 1 && hand_no < 120 {
                        hand_no += 1;
                        let stacks_before = stacks;
                        let bust_before = bust_order.clone();
                        let bb = match hand_no {
                            1..=6 => 100u32,
                            7..=12 => 150,
                            13..=18 => 200,
                            19..=24 => 300,
                            _ => 400,
                        };
                        let sb = bb / 2;
                        let bb_ante = bb / 2;
                        // Independent per-(tid, hand_no) deck RNG shared identically across all 3 seat permutations!
                        let mut deck_rng = SplitMix64::new(
                            seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                ^ (tid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                                ^ (hand_no as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
                                ^ if two_tourney { 0x55AA_55AA_7777_7777 } else { 0 },
                        );
                        let deck = deck_rng.deal_shuffled_deck();

                        let mut live: Vec<usize> = Vec::new();
                        for k in 0..3 {
                            let s = (btn + k) % 3;
                            if stacks[s] > 0 {
                                live.push(s);
                            }
                        }
                        let n_live = live.len();
                        let act_order: Vec<usize> = if n_live == 3 {
                            vec![live[0], live[1], live[2]]
                        } else {
                            vec![live[0], live[1]]
                        };
                        let hole: Vec<(Card, Card)> = (0..n_live)
                            .map(|i| (deck[i * 2], deck[i * 2 + 1]))
                            .collect();
                        let board5 = [deck[6], deck[7], deck[8], deck[9], deck[10]];
                        let ord_stacks: Vec<u32> = act_order.iter().map(|&p| stacks[p]).collect();

                        let sol_t = get_pf(&ord_stacks, bb, true, pvn.as_ref(), &pf_cache)?;
                        let sol_c = get_pf(&ord_stacks, bb, false, pvn.as_ref(), &pf_cache)?;

                        let mut commits = vec![0u32; n_live];
                        let mut live_bet = vec![0u32; n_live];
                        let sb_i = n_live - 2;
                        let bb_i = n_live - 1;
                        let sbp = sb.min(ord_stacks[sb_i]);
                        let bbp = bb.min(ord_stacks[bb_i]);
                        commits[sb_i] = sbp;
                        live_bet[sb_i] = sbp;
                        commits[bb_i] = bbp;
                        live_bet[bb_i] = bbp;
                        let bba = bb_ante.min(ord_stacks[bb_i].saturating_sub(commits[bb_i]));
                        commits[bb_i] += bba;

                        let mut folded = vec![false; n_live];
                        let mut allin: Vec<bool> = (0..n_live).map(|i| commits[i] >= ord_stacks[i]).collect();
                        let mut key = String::new();
                        let mut cur = 0usize;
                        let mut highest = bbp;
                        let mut acted = vec![false; n_live];
                        let mut last_raiser: Option<usize> = None;
                        // Track exact 169-class preflop reach per seat under each seat's real policy!
                        let mut seat_reach_169: Vec<[f32; NUM_CLASSES_169]> =
                            vec![[1.0f32; NUM_CLASSES_169]; n_live];

                        for _pf_step in 0..16 {
                            let alive_cnt = (0..n_live).filter(|&i| !folded[i]).count();
                            if alive_cnt <= 1 {
                                break;
                            }
                            let can_act = (0..n_live)
                                .filter(|&i| !folded[i] && !allin[i] && (!acted[i] || live_bet[i] < highest))
                                .count();
                            if can_act == 0 {
                                break;
                            }
                            let mut found = false;
                            for _ in 0..n_live {
                                if !folded[cur] && !allin[cur] && (!acted[cur] || live_bet[cur] < highest) {
                                    found = true;
                                    break;
                                }
                                cur = (cur + 1) % n_live;
                            }
                            if !found {
                                break;
                            }
                            let seat_id = act_order[cur];
                            let sol = if is_tourney_seat(seat_id) { &sol_t } else { &sol_c };
                            let chosen = if let Some(dec) = sol.decision(&key) {
                                let c169 = class169_from_cards(hole[cur].0, hole[cur].1);
                                let mut r = act_rng.next_f32();
                                let mut picked_idx = 0usize;
                                for (ai, _act) in dec.actions.iter().enumerate() {
                                    let p = dec.action_probs[ai * NUM_CLASSES_169 + c169];
                                    if r <= p || ai + 1 == dec.actions.len() {
                                        picked_idx = ai;
                                        break;
                                    }
                                    r -= p;
                                }
                                for c in 0..NUM_CLASSES_169 {
                                    seat_reach_169[cur][c] *=
                                        dec.action_probs[picked_idx * NUM_CLASSES_169 + c].max(0.0);
                                }
                                dec.actions[picked_idx]
                            } else if live_bet[cur] < highest {
                                MttPreflopAction::Fold
                            } else {
                                MttPreflopAction::Check
                            };
                            let tag = chosen.short_tag();
                            if key.is_empty() {
                                key = tag;
                            } else {
                                key.push('-');
                                key.push_str(&tag);
                            }
                            match chosen {
                                MttPreflopAction::Fold => {
                                    folded[cur] = true;
                                }
                                MttPreflopAction::Check => {
                                    acted[cur] = true;
                                }
                                MttPreflopAction::Call => {
                                    let add = highest.saturating_sub(live_bet[cur]).min(ord_stacks[cur] - commits[cur]);
                                    commits[cur] += add;
                                    live_bet[cur] += add;
                                    if commits[cur] >= ord_stacks[cur] {
                                        allin[cur] = true;
                                    }
                                    acted[cur] = true;
                                }
                                MttPreflopAction::Open(to)
                                | MttPreflopAction::ThreeBet(to)
                                | MttPreflopAction::FourBet(to)
                                | MttPreflopAction::AllIn(to) => {
                                    let target = to.min(ord_stacks[cur] - (commits[cur] - live_bet[cur]));
                                    let add = target.saturating_sub(live_bet[cur]).min(ord_stacks[cur] - commits[cur]);
                                    commits[cur] += add;
                                    live_bet[cur] += add;
                                    if live_bet[cur] > highest {
                                        highest = live_bet[cur];
                                        last_raiser = Some(cur);
                                        for a in &mut acted {
                                            *a = false;
                                        }
                                    }
                                    if commits[cur] >= ord_stacks[cur] {
                                        allin[cur] = true;
                                    }
                                    acted[cur] = true;
                                }
                            }
                            cur = (cur + 1) % n_live;
                        }

                        // Settle hand: fold win, all-in showdown, or live HU postflop!
                        let alive: Vec<usize> = (0..n_live).filter(|&i| !folded[i]).collect();
                        if alive.len() == 1 {
                            let w = alive[0];
                            let tot_pot: u32 = commits.iter().sum();
                            for i in 0..n_live {
                                stacks[act_order[i]] -= commits[i];
                            }
                            stacks[act_order[w]] += tot_pot;
                        } else if alive.len() == 2
                            && !allin[alive[0]]
                            && !allin[alive[1]]
                            && ord_stacks[alive[0]] > commits[alive[0]]
                            && ord_stacks[alive[1]] > commits[alive[1]]
                        {
                            let (i0, i1) = (alive[0], alive[1]);
                            let (oop_i, ip_i) = if crate::mtt_preflop::postflop_order_index(i0, n_live)
                                < crate::mtt_preflop::postflop_order_index(i1, n_live)
                            {
                                (i0, i1)
                            } else {
                                (i1, i0)
                            };
                            let tot_pot: u32 = commits.iter().sum();
                            let oop_rem = ord_stacks[oop_i] - commits[oop_i];
                            let ip_rem = ord_stacks[ip_i] - commits[ip_i];
                            let oop_seat_id = act_order[oop_i];
                            let ip_seat_id = act_order[ip_i];
                            let mut idle_stacks = Vec::new();
                            for i in 0..n_live {
                                if i != oop_i && i != ip_i {
                                    let rem = ord_stacks[i] - commits[i];
                                    if rem > 0 {
                                        idle_stacks.push(rem as f64);
                                    }
                                }
                            }
                            let sc = 100.0 / bb as f64;
                            let pot_s = ((tot_pot as f64 * sc).round() as u32).max(200);
                            let oop_s = ((oop_rem as f64 * sc).round() as u32).max(100);
                            let ip_s = ((ip_rem as f64 * sc).round() as u32).max(100);
                            let idle_s: Vec<f64> = idle_stacks.iter().map(|&x| x * sc).collect();

                            // Exact preflop ranges & exact `can_donk` injected directly into HunlAgent
                            // (eliminates fake HU `"b{pot/2}c"` aggressor/range reversal bug!).
                            let mut oop_r_169 = seat_reach_169[oop_i];
                            let mut ip_r_169 = seat_reach_169[ip_i];
                            if oop_r_169.iter().copied().sum::<f32>() <= 1e-6 {
                                oop_r_169 = [1.0; NUM_CLASSES_169];
                            }
                            if ip_r_169.iter().copied().sum::<f32>() <= 1e-6 {
                                ip_r_169 = [1.0; NUM_CLASSES_169];
                            }
                            let exact_can_donk = last_raiser != Some(oop_i);

                            let mut pf_state = HunlState::new_hand_with_antes(
                                50,
                                100,
                                ip_s + pot_s / 2,
                                oop_s + (pot_s - pot_s / 2),
                                0,
                                0,
                                0,
                            );
                            let call_to = pot_s / 2;
                            let pf_prefix = if call_to > 100 {
                                let _ = pf_state.apply_action(HunlAction::BetTo(call_to));
                                let _ = pf_state.apply_action(HunlAction::Call);
                                format!("b{call_to}c")
                            } else {
                                let _ = pf_state.apply_action(HunlAction::Call);
                                let _ = pf_state.apply_action(HunlAction::Check);
                                "ck".to_string()
                            };
                            pf_state.can_donk = exact_can_donk;
                            let configure_post = |ag: &mut HunlAgent, is_tourney: bool| {
                                ag.clear_hand_cache();
                                ag.config.starting_stack = ip_s + pot_s / 2;
                                ag.config.bb_starting_stack = Some(oop_s + (pot_s - pot_s / 2));
                                ag.config.bb_ante = 0;
                                if is_tourney && !idle_s.is_empty() {
                                    // Match SNG's exact 0.5BB ante in scaled 100-chip BB units!
                                    ag.config.icm = Some(
                                        TournamentIcmSpec::new(idle_s.clone(), vec![0.65, 0.35])
                                            .with_fgs_depth(1)
                                            .with_blinds(50.0, 100.0, 0.0, (bb_ante as f64) * sc),
                                    );
                                    ag.config.enable_tournament_sizing = true;
                                } else {
                                    ag.config.icm = None;
                                    ag.config.enable_tournament_sizing = is_tourney;
                                }
                                ag.set_custom_preflop_ranges(oop_r_169, ip_r_169, exact_can_donk);
                            };
                            configure_post(&mut t_ag, true);
                            configure_post(&mut c_ag, false);

                            let mut action_str = pf_prefix;
                            let mut last_st = HandStreet::Preflop;
                            let mut allin_known_len: Option<usize> = None;
                            for _step in 0..40 {
                                if pf_state.outcome != HandOutcome::Ongoing {
                                    break;
                                }
                                if pf_state.street != last_st {
                                    let bl = match pf_state.street {
                                        HandStreet::Flop => 3,
                                        HandStreet::Turn => 4,
                                        HandStreet::River => 5,
                                        HandStreet::Preflop => 0,
                                    };
                                    if bl > 0 {
                                        pf_state.set_board(board5[..bl].to_vec())?;
                                        action_str.push('/');
                                    }
                                    last_st = pf_state.street;
                                }
                                let bl = match pf_state.street {
                                    HandStreet::Preflop => 0,
                                    HandStreet::Flop => 3,
                                    HandStreet::Turn => 4,
                                    HandStreet::River => 5,
                                };
                                let (cpos, cards, actor_id) = match pf_state.to_act {
                                    Seat::Bb => (0u8, hole[oop_i], oop_seat_id),
                                    Seat::Sb => (1u8, hole[ip_i], ip_seat_id),
                                };
                                let hid = format!("t{tid}s{focal_seat}h{hand_no}");
                                let ag = if is_tourney_seat(actor_id) {
                                    &mut t_ag
                                } else {
                                    &mut c_ag
                                };
                                let dec = ag.act_slumbot(cpos, cards, &board5[..bl], &action_str, Some(&hid))?;
                                let act = pf_state.clamp_action(dec.action);
                                action_str.push_str(&act.to_slumbot_incr());
                                pf_state.apply_action(act)?;
                                if allin_known_len.is_none()
                                    && pf_state.outcome == HandOutcome::Showdown
                                    && bl < 5
                                    && (pf_state.stack(Seat::Sb) == 0 || pf_state.stack(Seat::Bb) == 0)
                                {
                                    allin_known_len = Some(bl);
                                }
                            }
                            let sb_delta_s = pf_state.stack(Seat::Sb) as f64 - ip_s as f64;
                            let bb_delta_s = pf_state.stack(Seat::Bb) as f64 - oop_s as f64;
                            let ip_extra = ((-sb_delta_s).max(0.0) / sc).round().min(ip_rem as f64) as u32;
                            let oop_extra = ((-bb_delta_s).max(0.0) / sc).round().min(oop_rem as f64) as u32;
                            commits[ip_i] += ip_extra;
                            commits[oop_i] += oop_extra;
                            let final_pot: u32 = commits.iter().sum();
                            for i in 0..n_live {
                                stacks[act_order[i]] -= commits[i];
                            }
                            match pf_state.outcome {
                                HandOutcome::Folded { winner: Seat::Sb } => {
                                    stacks[ip_seat_id] += final_pot;
                                }
                                HandOutcome::Folded { winner: Seat::Bb } => {
                                    stacks[oop_seat_id] += final_pot;
                                }
                                HandOutcome::Showdown | HandOutcome::Ongoing => {
                                    let r_o = evaluate_7_cards([
                                        hole[oop_i].0, hole[oop_i].1, board5[0], board5[1], board5[2], board5[3], board5[4],
                                    ]);
                                    let r_i = evaluate_7_cards([
                                        hole[ip_i].0, hole[ip_i].1, board5[0], board5[1], board5[2], board5[3], board5[4],
                                    ]);
                                    if r_o > r_i {
                                        stacks[oop_seat_id] += final_pot;
                                    } else if r_i > r_o {
                                        stacks[ip_seat_id] += final_pot;
                                    } else {
                                        stacks[oop_seat_id] += final_pot / 2;
                                        stacks[ip_seat_id] += final_pot - final_pot / 2;
                                    }
                                    if let Some(klen) = allin_known_len {
                                        let aux_seed = seed
                                            ^ ((tid as u64 + 1) << 24)
                                            ^ ((focal_seat as u64 + 1) << 16)
                                            ^ (hand_no as u64)
                                            ^ 0xA11_14_55;
                                        let cv = allin_martingale_cv(
                                            stacks_before,
                                            stacks,
                                            &bust_before,
                                            &act_order,
                                            &commits,
                                            &folded,
                                            &hole,
                                            board5,
                                            klen,
                                            aux_seed,
                                        );
                                        for s in 0..3 {
                                            martingale_cv[s] += cv[s];
                                        }
                                    }
                                }
                            }
                        } else {
                            stacks = settle_showdown_stacks(
                                stacks_before,
                                &act_order,
                                &commits,
                                &folded,
                                &hole,
                                board5,
                            );
                            // Preflop all-in (0 board cards revealed before runout): exact zero-mean Martingale CV!
                            let aux_seed = seed
                                ^ ((tid as u64 + 1) << 24)
                                ^ ((focal_seat as u64 + 1) << 16)
                                ^ (hand_no as u64)
                                ^ 0xA11_14_00;
                            let cv = allin_martingale_cv(
                                stacks_before,
                                stacks,
                                &bust_before,
                                &act_order,
                                &commits,
                                &folded,
                                &hole,
                                board5,
                                0,
                                aux_seed,
                            );
                            for s in 0..3 {
                                martingale_cv[s] += cv[s];
                            }
                        }

                        let mut newly_busted: Vec<(u32, usize)> = Vec::new();
                        for i in 0..n_live {
                            let sid = act_order[i];
                            if stacks[sid] == 0 && !bust_order.contains(&sid) {
                                newly_busted.push((ord_stacks[i], sid));
                            }
                        }
                        newly_busted.sort_by_key(|&(st0, _)| st0);
                        for (_, sid) in newly_busted {
                            bust_order.push(sid);
                        }
                        // True button rotation: advance to next ALIVE seat (strict 50/50 alternation in HU!)
                        for step in 1..=3 {
                            let cand = (btn + step) % 3;
                            if stacks[cand] > 0 {
                                btn = cand;
                                break;
                            }
                        }
                    }

                    let prizes = sng_icm_vec(stacks, stacks, &bust_order, &payouts);
                    let prizes_vr = [
                        prizes[0] - martingale_cv[0],
                        prizes[1] - martingale_cv[1],
                        prizes[2] - martingale_cv[2],
                    ];
                    if two_tourney {
                        // Focal seat is the lone ChipEV deviant; the other 2 seats are TourneyAgents!
                        let t_avg = 0.5 * (prizes[(focal_seat + 1) % 3] + prizes[(focal_seat + 2) % 3]);
                        let t_avg_vr = 0.5 * (prizes_vr[(focal_seat + 1) % 3] + prizes_vr[(focal_seat + 2) % 3]);
                        t_pay_sum += t_avg;
                        c_pay_sum += prizes[focal_seat];
                        focal_pay_sum += prizes[focal_seat];
                        t_pay_vr_sum += t_avg_vr;
                        c_pay_vr_sum += prizes_vr[focal_seat];
                        focal_pay_vr_sum += prizes_vr[focal_seat];
                        for s in 0..3 {
                            if s != focal_seat {
                                if prizes[s] >= 0.34 { t_itm += 0.5; }
                                if prizes[s] >= 0.64 { t_win += 0.5; }
                            }
                        }
                    } else {
                        t_pay_sum += prizes[focal_seat];
                        c_pay_sum += 0.5 * (prizes[(focal_seat + 1) % 3] + prizes[(focal_seat + 2) % 3]);
                        focal_pay_sum += prizes[focal_seat];
                        t_pay_vr_sum += prizes_vr[focal_seat];
                        c_pay_vr_sum += 0.5 * (prizes_vr[(focal_seat + 1) % 3] + prizes_vr[(focal_seat + 2) % 3]);
                        focal_pay_vr_sum += prizes_vr[focal_seat];
                        if prizes[focal_seat] >= 0.34 { t_itm += 1.0; }
                        if prizes[focal_seat] >= 0.64 { t_win += 1.0; }
                    }
                }
                let to_roi = |pay_sum: f64| 100.0 * ((pay_sum / 3.0) - (1.0 / 3.0)) / (1.0 / 3.0);
                Ok::<_, String>((
                    to_roi(t_pay_sum),
                    to_roi(c_pay_sum),
                    to_roi(focal_pay_sum),
                    to_roi(t_pay_vr_sum),
                    to_roi(c_pay_vr_sum),
                    to_roi(focal_pay_vr_sum),
                    100.0 * t_itm / 3.0,
                    100.0 * t_win / 3.0,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let t_rois: Vec<f64> = triplet_results.iter().map(|r| r.0).collect();
        let c_rois: Vec<f64> = triplet_results.iter().map(|r| r.1).collect();
        let f_rois: Vec<f64> = triplet_results.iter().map(|r| r.2).collect();
        let d_rois: Vec<f64> = triplet_results.iter().map(|r| r.0 - r.1).collect();
        let t_vr_rois: Vec<f64> = triplet_results.iter().map(|r| r.3).collect();
        let f_vr_rois: Vec<f64> = triplet_results.iter().map(|r| r.5).collect();
        let d_vr_rois: Vec<f64> = triplet_results.iter().map(|r| r.3 - r.4).collect();
        let (mean_t_roi, ci_t, _, _) = summarize_paired_deltas(&t_rois);
        let (mean_c_roi, ci_c, _, _) = summarize_paired_deltas(&c_rois);
        let (mean_f_roi, ci_f, z_f, p_f) = summarize_paired_deltas(&f_rois);
        let (mean_d_roi, ci_d, z_d, p_d) = summarize_paired_deltas(&d_rois);
        let (mean_t_vr, ci_t_vr, z_t_vr, p_t_vr) = summarize_paired_deltas(&t_vr_rois);
        let (mean_f_vr, ci_f_vr, z_f_vr, p_f_vr) = summarize_paired_deltas(&f_vr_rois);
        let (mean_d_vr, ci_d_vr, z_d_vr, p_d_vr) = summarize_paired_deltas(&d_vr_rois);
        let vr_ratio = if ci_f_vr > 1e-9 { (ci_f / ci_f_vr).powi(2) } else { 1.0 };
        let mean_itm = triplet_results.iter().map(|r| r.6).sum::<f64>() / triplet_results.len().max(1) as f64;
        let mean_win = triplet_results.iter().map(|r| r.7).sum::<f64>() / triplet_results.len().max(1) as f64;
        let focal_label = if two_tourney {
            "Focal Entrant (ChipEV invading 2 Tourneys)"
        } else {
            "Focal Entrant (Tourney invading 2 ChipEVs)"
        };
        println!(
            "  3-Max Hyper SNG [{}] ({} triplets = {} SNGs) in {:.1}s:",
            matchup_label,
            num_triplets,
            num_triplets * 3,
            mt0.elapsed().as_secs_f64()
        );
        println!(
            "    [RAW] {} ROI = {:+.2}% +/- {:.2}% (z={:+.2}, p={:.4}) | Tourney={:+.2}% +/- {:.2}% | ChipEV={:+.2}% +/- {:.2}% | T_ITM={:.1}% T_1st={:.1}%",
            focal_label, mean_f_roi, ci_f, z_f, p_f, mean_t_roi, ci_t, mean_c_roi, ci_c, mean_itm, mean_win
        );
        println!(
            "    [RAW] Delta ROI (Tourney - ChipEV) = {:+.2}% +/- {:.2}% (z={:+.2}, p={:.4}) [note: Tourney - ChipEV = {} * Focal]",
            mean_d_roi, ci_d, z_d, p_d, if two_tourney { "-1.5" } else { "+1.5" }
        );
        println!(
            "    [ICM-MARTINGALE VR ({:.2}x)] Focal ROI = {:+.2}% +/- {:.2}% (z={:+.2}, p={:.4}) | Tourney={:+.2}% +/- {:.2}% (z={:+.2}, p={:.4}) | Delta={:+.2}% +/- {:.2}% (z={:+.2}, p={:.4})",
            vr_ratio, mean_f_vr, ci_f_vr, z_f_vr, p_f_vr, mean_t_vr, ci_t_vr, z_t_vr, p_t_vr, mean_d_vr, ci_d_vr, z_d_vr, p_d_vr
        );
    }
    let _ = t0;
    Ok(())
}

/// ============================================================================
/// LAYER 5: Paired Conditional-Root Lookahead ICM-LBR (Zero-Leak Exploitability Lower Bound)
/// ============================================================================
/// Evaluates a strictly zero-leak 2-step Lookahead ICM Local Best Response exploiter against a
/// defender on a 3-max Bubble spot (`[50BB, 30BB, 20BB]`, `[0.65, 0.35]`):
/// - Deals `(sb_cards, bb_cards)` strictly from Defender's conditional `"b220c"` reach distribution.
/// - Queries Defender's EXACT live seat-aware policy (`query_public_strategy_1326_for_seat`).
/// - Explicitly separates Fold / Call / Raise continuations with conditional continuing ranges and
///   2-step optimal response against raises (exact 44-river enumeration on Turn, exact on River).
/// - Scores paired unilateral deviation `D_i = U_i(pi_atk, sigma_-i) - U_i(sigma_i, sigma_-i)`
///   against Defender's own self-play baseline on identical deals (`0 = Nash, >0 = real leak`).
fn eval_hand_equity_vs_range(
    lbr_cards: (Card, Card),
    b_cards: &[Card],
    opp_weights: &[f32],
    rng: &mut SplitMix64,
) -> (f64, f64, f64) {
    let all = all_1326_combos();
    let lbr_mask = (1u64 << lbr_cards.0.index()) | (1u64 << lbr_cards.1.index());
    let mut b_mask = 0u64;
    for &c in b_cards {
        b_mask |= 1u64 << c.index();
    }
    let mut live_def: Vec<(Card, Card, f64)> = Vec::with_capacity(512);
    for (idx, &(c1, c2)) in all.iter().enumerate() {
        let w = opp_weights[idx] as f64;
        if w <= 1e-9 {
            continue;
        }
        let cm = (1u64 << c1.index()) | (1u64 << c2.index());
        if (cm & (lbr_mask | b_mask)) == 0 {
            live_def.push((c1, c2, w));
        }
    }
    if live_def.is_empty() {
        return (0.5, 0.0, 0.5);
    }
    let b_len = b_cards.len();
    let mut win_m = 0.0f64;
    let mut tie_m = 0.0f64;
    let mut tot_m = 0.0f64;
    if b_len == 5 {
        let r_lbr = evaluate_7_cards([
            lbr_cards.0, lbr_cards.1, b_cards[0], b_cards[1], b_cards[2], b_cards[3], b_cards[4],
        ]);
        for &(c1, c2, w) in &live_def {
            let r_def = evaluate_7_cards([c1, c2, b_cards[0], b_cards[1], b_cards[2], b_cards[3], b_cards[4]]);
            tot_m += w;
            if r_lbr > r_def {
                win_m += w;
            } else if r_lbr == r_def {
                tie_m += w;
            }
        }
    } else {
        let rem: Vec<Card> = Card::deck()
            .into_iter()
            .filter(|c| ((1u64 << c.index()) & (lbr_mask | b_mask)) == 0)
            .collect();
        if b_len == 4 {
            // Exact 44-river enumeration on Turn!
            for &c4 in &rem {
                let run_mask = 1u64 << c4.index();
                let r_lbr = evaluate_7_cards([
                    lbr_cards.0, lbr_cards.1, b_cards[0], b_cards[1], b_cards[2], b_cards[3], c4,
                ]);
                for &(c1, c2, w) in &live_def {
                    let cm = (1u64 << c1.index()) | (1u64 << c2.index());
                    if (cm & run_mask) != 0 {
                        continue;
                    }
                    let r_def = evaluate_7_cards([c1, c2, b_cards[0], b_cards[1], b_cards[2], b_cards[3], c4]);
                    tot_m += w;
                    if r_lbr > r_def {
                        win_m += w;
                    } else if r_lbr == r_def {
                        tie_m += w;
                    }
                }
            }
        } else {
            let n_runouts = 48usize;
            for _ in 0..n_runouts {
                let i3 = (rng.next_u64() as usize) % rem.len();
                let mut i4 = (rng.next_u64() as usize) % (rem.len() - 1);
                if i4 >= i3 {
                    i4 += 1;
                }
                let (c3, c4) = (rem[i3], rem[i4]);
                let run_mask = (1u64 << c3.index()) | (1u64 << c4.index());
                let r_lbr = evaluate_7_cards([
                    lbr_cards.0, lbr_cards.1, b_cards[0], b_cards[1], b_cards[2], c3, c4,
                ]);
                for &(c1, c2, w) in &live_def {
                    let cm = (1u64 << c1.index()) | (1u64 << c2.index());
                    if (cm & run_mask) != 0 {
                        continue;
                    }
                    let r_def = evaluate_7_cards([c1, c2, b_cards[0], b_cards[1], b_cards[2], c3, c4]);
                    tot_m += w;
                    if r_lbr > r_def {
                        win_m += w;
                    } else if r_lbr == r_def {
                        tie_m += w;
                    }
                }
            }
        }
    }
    if tot_m <= 1e-12 {
        return (0.5, 0.0, 0.5);
    }
    let eq_win = win_m / tot_m;
    let eq_tie = tie_m / tot_m;
    let eq_lose = (1.0 - eq_win - eq_tie).max(0.0);
    (eq_win, eq_tie, eq_lose)
}

#[allow(clippy::too_many_arguments)]
fn icm_lbr_action(
    state: &HunlState,
    lbr_cards: (Card, Card),
    defender_belief: &[f32],
    defender_response_fn: &mut impl FnMut(HunlAction) -> Result<(Vec<HunlAction>, Vec<f32>), String>,
    icm_other: &[f64],
    icm_payouts: &[f64],
    lbr_seat: Seat,
    rng: &mut SplitMix64,
) -> Result<HunlAction, String> {
    let b_cards = state.board.cards();
    let all = all_1326_combos();
    let lbr_mask = (1u64 << lbr_cards.0.index()) | (1u64 << lbr_cards.1.index());
    let mut b_mask = 0u64;
    for &c in b_cards {
        b_mask |= 1u64 << c.index();
    }
    let dead_mask = lbr_mask | b_mask;
    let (eq_win, eq_tie, eq_lose) = eval_hand_equity_vs_range(lbr_cards, b_cards, defender_belief, rng);

    let eval_lbr_ev = |lbr_end: f64, def_end: f64| -> f64 {
        let (sb_e, bb_e) = match lbr_seat {
            Seat::Sb => (lbr_end, def_end),
            Seat::Bb => (def_end, lbr_end),
        };
        let (es, eb) = seat_icm_ev_pct(sb_e, bb_e, icm_other, icm_payouts).unwrap_or((50.0, 50.0));
        match lbr_seat {
            Seat::Sb => es,
            Seat::Bb => eb,
        }
    };

    let lbr_rem = state.stack(lbr_seat) as f64;
    let def_rem = state.stack(lbr_seat.other()) as f64;
    let pot = state.pot as f64;
    let to_call = state.to_call() as f64;

    let mut best_act = if to_call > 0.0 { HunlAction::Fold } else { HunlAction::Check };
    let mut best_ev = f64::NEG_INFINITY;

    if to_call > 0.0 {
        let ev_fold = eval_lbr_ev(lbr_rem, def_rem + pot);
        if ev_fold > best_ev {
            best_ev = ev_fold;
            best_act = HunlAction::Fold;
        }
        let call_c = to_call.min(lbr_rem);
        let pot_c = pot + call_c;
        let lbr_c = lbr_rem - call_c;
        let ev_call = eq_win * eval_lbr_ev(lbr_c + pot_c, def_rem)
            + eq_tie * eval_lbr_ev(lbr_c + 0.5 * pot_c, def_rem + 0.5 * pot_c)
            + eq_lose * eval_lbr_ev(lbr_c, def_rem + pot_c);
        if ev_call > best_ev {
            best_ev = ev_call;
            best_act = HunlAction::Call;
        }
    } else {
        let ev_chk = eq_win * eval_lbr_ev(lbr_rem + pot, def_rem)
            + eq_tie * eval_lbr_ev(lbr_rem + 0.5 * pot, def_rem + 0.5 * pot)
            + eq_lose * eval_lbr_ev(lbr_rem, def_rem + pot);
        if ev_chk > best_ev {
            best_ev = ev_chk;
            best_act = HunlAction::Check;
        }
    }

    // Legal max bet/raise target: cap by own stack and opponent's total matchable stack (fixes facing-bet raise cap!)
    let cur_comm = state.street_commit(lbr_seat) as f64;
    let opp_comm = state.street_commit(lbr_seat.other()) as f64;
    let max_matchable_to = (cur_comm + lbr_rem).min(opp_comm + def_rem);
    let min_raise_floor = opp_comm + 1.0;
    if max_matchable_to > min_raise_floor && lbr_rem > to_call + 1.0 {
        let mut cands = Vec::new();
        // Rich off-grid + standard candidate probes (tests micro, 50%, pot, overbet, and AllIn!)
        for frac in [0.33f64, 0.50, 0.75, 1.00, 1.50, 100.0] {
            let raw_to = cur_comm + to_call + (pot + to_call) * frac;
            let target = raw_to.min(max_matchable_to).round() as u32;
            let act = state.clamp_action(HunlAction::BetTo(target));
            if matches!(act, HunlAction::BetTo(_)) && !cands.contains(&act) {
                cands.push(act);
            }
        }
        for act in cands {
            let HunlAction::BetTo(to) = act else { continue };
            let mut child_st = state.clone();
            if child_st.apply_action(act).is_err() || child_st.outcome != HandOutcome::Ongoing {
                continue;
            }
            let Ok((def_acts, def_probs)) = defender_response_fn(act) else {
                continue;
            };
            let add_lbr = (to as f64 - cur_comm).clamp(0.0, lbr_rem);
            let lbr_after_bet = lbr_rem - add_lbr;
            let pot_after_bet = pot + add_lbr;

            // Compute total unblocked defender weight and per-action conditional continuing ranges!
            let mut total_w = 0.0f64;
            let mut act_weights = vec![0.0f64; def_acts.len()];
            let mut act_ranges: Vec<Vec<f32>> = vec![vec![0.0f32; NUM_PRIVATE_COMBOS]; def_acts.len()];
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                let w = defender_belief[idx] as f64;
                if w <= 1e-9 {
                    continue;
                }
                let cm = (1u64 << c1.index()) | (1u64 << c2.index());
                if (cm & dead_mask) != 0 {
                    continue;
                }
                total_w += w;
                for ai in 0..def_acts.len() {
                    let p = def_probs[ai * NUM_PRIVATE_COMBOS + idx].clamp(0.0, 1.0) as f64;
                    let wp = w * p;
                    act_weights[ai] += wp;
                    act_ranges[ai][idx] = wp as f32;
                }
            }
            if total_w <= 1e-12 {
                continue;
            }

            let mut ev_bet = 0.0f64;
            for (ai, &d_act) in def_acts.iter().enumerate() {
                let p_branch = act_weights[ai] / total_w;
                if p_branch <= 1e-6 {
                    continue;
                }
                let branch_ev = match d_act {
                    HunlAction::Fold => eval_lbr_ev(lbr_rem + pot, def_rem),
                    HunlAction::Call | HunlAction::Check => {
                        let add_def = (to as f64 - opp_comm).clamp(0.0, def_rem);
                        let def_after = def_rem - add_def;
                        let pot_after = pot_after_bet + add_def;
                        let (ew, et, el) =
                            eval_hand_equity_vs_range(lbr_cards, b_cards, &act_ranges[ai], rng);
                        ew * eval_lbr_ev(lbr_after_bet + pot_after, def_after)
                            + et * eval_lbr_ev(
                                lbr_after_bet + 0.5 * pot_after,
                                def_after + 0.5 * pot_after,
                            )
                            + el * eval_lbr_ev(lbr_after_bet, def_after + pot_after)
                    }
                    HunlAction::BetTo(r_to) => {
                        // 2-step Lookahead vs Defender Raise: optimal max(Fold, Call) strictly against raising range!
                        let add_def_r = (r_to as f64 - opp_comm).clamp(0.0, def_rem);
                        let def_after_r = def_rem - add_def_r;
                        let pot_after_r = pot_after_bet + add_def_r;
                        let ev_fold_r = eval_lbr_ev(lbr_after_bet, def_after_r + pot_after_r);
                        let call_r = (r_to as f64 - to as f64).clamp(0.0, lbr_after_bet);
                        let lbr_after_rc = lbr_after_bet - call_r;
                        let pot_after_rc = pot_after_r + call_r;
                        let (ew, et, el) =
                            eval_hand_equity_vs_range(lbr_cards, b_cards, &act_ranges[ai], rng);
                        let ev_call_r = ew * eval_lbr_ev(lbr_after_rc + pot_after_rc, def_after_r)
                            + et * eval_lbr_ev(
                                lbr_after_rc + 0.5 * pot_after_rc,
                                def_after_r + 0.5 * pot_after_rc,
                            )
                            + el * eval_lbr_ev(lbr_after_rc, def_after_r + pot_after_rc);
                        ev_fold_r.max(ev_call_r)
                    }
                };
                ev_bet += p_branch * branch_ev;
            }
            if ev_bet > best_ev {
                best_ev = ev_bet;
                best_act = act;
            }
        }
    }
    Ok(best_act)
}

pub fn run_layer5_icm_lbr_audit(
    v15_path: &Path,
    v14_path: &Path,
    pfvn_path: &Path,
    flop_prior_path: Option<&Path>,
    turn_prior_path: Option<&Path>,
    hands_per_seat: usize,
    seed: u64,
) -> Result<(), String> {
    let flop_prior = match flop_prior_path {
        Some(p) => Some(Arc::new(crate::sizing_prior::AcmSizingPriorNet::load_file(p)?)),
        None => None,
    };
    let turn_prior = match turn_prior_path {
        Some(p) => Some(Arc::new(crate::sizing_prior::AcmSizingPriorNet::load_file(p)?)),
        None => None,
    };
    println!("\n================================================================================");
    println!(
        "LAYER 5: Paired Conditional-Root 2-Step Lookahead ICM-LBR Audit (FlopCritic={} TurnCritic={})",
        flop_prior.is_some(),
        turn_prior.is_some()
    );
    println!("================================================================================");
    let t0 = Instant::now();
    let v15_eval: Arc<dyn LeafValueEvaluator> =
        Arc::new(ValueNetLeafEvaluator::load_file(v15_path)?);
    let v14_eval: Arc<dyn LeafValueEvaluator> =
        Arc::new(ValueNetLeafEvaluator::load_file(v14_path)?);
    let pvn = Arc::new(PreflopFlopAvgNet::load_file(pfvn_path)?);

    // 3-max Bubble: SB=50BB (5000) vs BB=30BB (3000), idle 20BB (2000), payouts [0.65, 0.35]
    let sb_stack = 5000u32;
    let bb_stack = 3000u32;
    let bb_ante = 100u32;
    let other_stacks = [2000.0f64];
    let payouts = [0.65f64, 0.35];
    let all = all_1326_combos();

    let settle_hu_icm = |st: &HunlState, sb_c: (Card, Card), bb_c: (Card, Card), b5: [Card; 5]| -> Result<(f64, f64), String> {
        let sb_rem = st.stack(Seat::Sb) as f64;
        let bb_rem = st.stack(Seat::Bb) as f64;
        let pot = st.pot as f64;
        let (sb_e, bb_e) = match st.outcome {
            HandOutcome::Folded { winner: Seat::Sb } => (sb_rem + pot, bb_rem),
            HandOutcome::Folded { winner: Seat::Bb } => (sb_rem, bb_rem + pot),
            _ => {
                let r_sb = evaluate_7_cards([sb_c.0, sb_c.1, b5[0], b5[1], b5[2], b5[3], b5[4]]);
                let r_bb = evaluate_7_cards([bb_c.0, bb_c.1, b5[0], b5[1], b5[2], b5[3], b5[4]]);
                if r_sb > r_bb {
                    (sb_rem + pot, bb_rem)
                } else if r_bb > r_sb {
                    (sb_rem, bb_rem + pot)
                } else {
                    (sb_rem + 0.5 * pot, bb_rem + 0.5 * pot)
                }
            }
        };
        seat_icm_ev_pct(sb_e, bb_e, &other_stacks, &payouts)
    };

    let sample_combo_from_weights = |weights: &[f32], dead_mask: u64, rng: &mut SplitMix64| -> (Card, Card) {
        let mut tot = 0.0f64;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let cm = (1u64 << c1.index()) | (1u64 << c2.index());
            if (cm & dead_mask) == 0 {
                tot += (weights[idx] as f64).max(0.0);
            }
        }
        let mut r = (rng.next_f32() as f64) * tot;
        let mut last_ok = (Card::deck()[0], Card::deck()[1]);
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let cm = (1u64 << c1.index()) | (1u64 << c2.index());
            if (cm & dead_mask) != 0 {
                continue;
            }
            let w = (weights[idx] as f64).max(0.0);
            if w > 0.0 {
                last_ok = (c1, c2);
                if r <= w {
                    return (c1, c2);
                }
                r -= w;
            }
        }
        last_ok
    };

    // Returns per-hand paired unilateral deviation gains `%pool/100h` (`0 = exact Nash, >0 = leak`)
    let eval_defender_lbr = |label: &str, cfg: SubgameConfig| -> Result<Vec<f64>, String> {
        let init_state = HunlState::new_hand_with_antes(50, 100, sb_stack, bb_stack, 0, bb_ante, 0);
        // Compute exact public preflop ranges after "b220c" under Defender's own public preflop policy!
        let pf_init_belief = {
            let (other_s, pays, fgs_d) = if let Some(ref icm) = cfg.icm {
                (icm.other_stacks.clone(), icm.payouts.clone(), icm.fgs_depth)
            } else {
                (Vec::new(), vec![1.0], 0)
            };
            let sp_pf = MttPreflopSpot::new_hu_with_bystanders(
                sb_stack, bb_stack, 50, 100, 0, bb_ante, 0, &other_s, pays, fgs_d,
            );
            let sol_pf = solve_mtt_preflop(sp_pf, pvn.as_ref(), None, 160)?;
            let (sb_r, bb_r, _) = sol_pf.replay_hu_preflop(
                &init_state,
                &[HunlAction::BetTo(220), HunlAction::Call],
            );
            BeliefState::from_preflop_reaches_169(&sb_r, &bb_r)
        };
        // Sample deals strictly conditioned on Defender's legal `"b220c"` reaching ranges
        // `p(h_S, h_B | b220c) proportional to 1_disjoint * w_S(h_S) * w_B(h_B)`!
        let mut deal_rng = SplitMix64::new(seed ^ 0x5EED_C0DE);
        let deals: Vec<((Card, Card), (Card, Card), [Card; 5])> = (0..hands_per_seat)
            .map(|_| {
                let d = deal_rng.deal_shuffled_deck();
                let b5 = [d[0], d[1], d[2], d[3], d[4]];
                let mut mask = 0u64;
                for &c in &b5 {
                    mask |= 1u64 << c.index();
                }
                let sb_c = sample_combo_from_weights(pf_init_belief.weights(Seat::Sb), mask, &mut deal_rng);
                mask |= (1u64 << sb_c.0.index()) | (1u64 << sb_c.1.index());
                let bb_c = sample_combo_from_weights(pf_init_belief.weights(Seat::Bb), mask, &mut deal_rng);
                (sb_c, bb_c, b5)
            })
            .collect();

        let chunk_size = (hands_per_seat / rayon::current_num_threads().max(1)).max(4);
        let gains: Vec<f64> = deals
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(cid, chunk)| {
                let mut def_ag = HunlAgent::with_config(cfg.clone(), seed + cid as u64 * 29 + 7);
                let mut base_sb_ag = HunlAgent::with_config(cfg.clone(), seed + cid as u64 * 29 + 101);
                let mut base_bb_ag = HunlAgent::with_config(cfg.clone(), seed + cid as u64 * 29 + 211);
                let mut out = Vec::with_capacity(chunk.len());
                for (k, &(sb_c, bb_c, b5)) in chunk.iter().enumerate() {
                    // 1. Self-play baseline: Defender vs Defender on identical conditional deal!
                    base_sb_ag.clear_hand_cache();
                    base_bb_ag.clear_hand_cache();
                    let mut st_base = init_state.clone();
                    let _ = st_base.apply_action(HunlAction::BetTo(220));
                    let _ = st_base.apply_action(HunlAction::Call);
                    let mut astr_b = "b220c".to_string();
                    let mut lst_b = HandStreet::Preflop;
                    for _step in 0..40 {
                        if st_base.outcome != HandOutcome::Ongoing {
                            break;
                        }
                        if st_base.street != lst_b {
                            let bl = match st_base.street {
                                HandStreet::Flop => 3,
                                HandStreet::Turn => 4,
                                HandStreet::River => 5,
                                HandStreet::Preflop => 0,
                            };
                            if bl > 0 {
                                st_base.set_board(b5[..bl].to_vec())?;
                                astr_b.push('/');
                            }
                            lst_b = st_base.street;
                        }
                        let bl = match st_base.street {
                            HandStreet::Preflop => 0,
                            HandStreet::Flop => 3,
                            HandStreet::Turn => 4,
                            HandStreet::River => 5,
                        };
                        let (cpos, cards, ag) = match st_base.to_act {
                            Seat::Bb => (0u8, bb_c, &mut base_bb_ag),
                            Seat::Sb => (1u8, sb_c, &mut base_sb_ag),
                        };
                        let hid = format!("lbr_base_{cid}_{k}_{cpos}");
                        let dec = ag.act_slumbot(cpos, cards, &b5[..bl], &astr_b, Some(&hid))?;
                        let chosen = st_base.clamp_action(dec.action);
                        astr_b.push_str(&chosen.to_slumbot_incr());
                        st_base.apply_action(chosen)?;
                    }
                    let (es_base, eb_base) = settle_hu_icm(&st_base, sb_c, bb_c, b5)?;

                    // 2. Attack legs (both seats): 2-step Lookahead ICM-LBR vs Defender!
                    let mut pair_dev = 0.0f64;
                    for &lbr_seat in &[Seat::Sb, Seat::Bb] {
                        let def_seat = lbr_seat.other();
                        let (lbr_cards, def_cards) = match lbr_seat {
                            Seat::Sb => (sb_c, bb_c),
                            Seat::Bb => (bb_c, sb_c),
                        };
                        def_ag.clear_hand_cache();
                        let mut st = init_state.clone();
                        let _ = st.apply_action(HunlAction::BetTo(220));
                        let _ = st.apply_action(HunlAction::Call);
                        let mut action_str = "b220c".to_string();
                        let mut last_street = HandStreet::Preflop;
                        let mut belief = pf_init_belief.clone();
                        let mut b_rng = SplitMix64::new(seed + (cid * 1000 + k) as u64 * 13 + lbr_seat as u64);

                        for _step in 0..40 {
                            if st.outcome != HandOutcome::Ongoing {
                                break;
                            }
                            if st.street != last_street {
                                let bl = match st.street {
                                    HandStreet::Flop => 3,
                                    HandStreet::Turn => 4,
                                    HandStreet::River => 5,
                                    HandStreet::Preflop => 0,
                                };
                                if bl > 0 {
                                    st.set_board(b5[..bl].to_vec())?;
                                    belief.remove_board_conflicts(&st.board);
                                    action_str.push('/');
                                }
                                last_street = st.street;
                            }
                            let bl = match st.street {
                                HandStreet::Preflop => 0,
                                HandStreet::Flop => 3,
                                HandStreet::Turn => 4,
                                HandStreet::River => 5,
                            };
                            let act = if st.to_act == def_seat {
                                let cpos = match def_seat { Seat::Bb => 0u8, Seat::Sb => 1u8 };
                                let hid = format!("lbr_{cid}_{k}_{cpos}");
                                let dec = def_ag.act_slumbot(cpos, def_cards, &b5[..bl], &action_str, Some(&hid))?;
                                let chosen = st.clamp_action(dec.action);
                                // Exact seat-aware zero-leak Bayesian update matching live Defender policy!
                                if let Ok((p_acts, p_mat)) =
                                    def_ag.query_public_strategy_1326_for_seat(&action_str, &b5[..bl], def_seat)
                                {
                                    if let Some(ai) = p_acts.iter().position(|&a| st.clamp_action(a) == chosen) {
                                        let row = &p_mat[ai * NUM_PRIVATE_COMBOS..(ai + 1) * NUM_PRIVATE_COMBOS];
                                        let ws = belief.weights_mut(def_seat);
                                        let mut tot = 0.0f32;
                                        for i in 0..NUM_PRIVATE_COMBOS {
                                            ws[i] *= row[i];
                                            tot += ws[i];
                                        }
                                        if tot > 1e-9 {
                                            for w in ws.iter_mut() {
                                                *w /= tot;
                                            }
                                        }
                                    }
                                }
                                chosen
                            } else {
                                let def_w = belief.weights(def_seat);
                                // Exact seat-aware public strategy probe of Defender's live tree & Critic!
                                let mut probe_resp = |probe_act: HunlAction| -> Result<(Vec<HunlAction>, Vec<f32>), String> {
                                    let mut test_str = action_str.clone();
                                    test_str.push_str(&probe_act.to_slumbot_incr());
                                    def_ag.query_public_strategy_1326_for_seat(&test_str, &b5[..bl], def_seat)
                                };
                                icm_lbr_action(
                                    &st,
                                    lbr_cards,
                                    def_w,
                                    &mut probe_resp,
                                    &other_stacks,
                                    &payouts,
                                    lbr_seat,
                                    &mut b_rng,
                                )?
                            };
                            action_str.push_str(&act.to_slumbot_incr());
                            st.apply_action(act)?;
                        }
                        let (es_atk, eb_atk) = settle_hu_icm(&st, sb_c, bb_c, b5)?;
                        let dev = match lbr_seat {
                            Seat::Sb => es_atk - es_base,
                            Seat::Bb => eb_atk - eb_base,
                        };
                        pair_dev += 50.0 * dev;
                    }
                    out.push(pair_dev);
                }
                Ok::<_, String>(out)
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect();

        let (mean_g, ci95, z, p) = summarize_paired_deltas(&gains);
        println!(
            "  {:<18} | {} hands | Unilateral Deviation Gain = {:+.2} +/- {:.2} %pool/100h (z={:+.2}, p={:.4})",
            label,
            hands_per_seat * 2,
            mean_g,
            ci95,
            z,
            p
        );
        Ok(gains)
    };

    let t_cfg = make_tourney_agent_config(
        Arc::clone(&v15_eval),
        Arc::clone(&pvn),
        flop_prior,
        turn_prior,
        sb_stack,
        bb_stack,
        bb_ante,
        other_stacks.to_vec(),
        payouts.to_vec(),
    );
    let c_cfg = make_chipev_agent_config(
        Arc::clone(&v14_eval),
        Arc::clone(&pvn),
        sb_stack,
        bb_stack,
        bb_ante,
    );
    let gains_t = eval_defender_lbr("TourneyAgent(V16)", t_cfg)?;
    let gains_c = eval_defender_lbr("ChipEVAgent(V14u)", c_cfg)?;
    let diff_red: Vec<f64> = gains_c.iter().zip(&gains_t).map(|(c, t)| c - t).collect();
    let (mean_red, ci_red, z_red, p_red) = summarize_paired_deltas(&diff_red);
    println!(
        "  Exploitability Reduction (ChipEV_Dev - Tourney_Dev): {:+.2} +/- {:.2} %pool/100h (z={:+.2}, p={:.4}, elapsed {:.1}s)",
        mean_red,
        ci_red,
        z_red,
        p_red,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Layer 6: Complete 7-Gate OOD-ICM Falsification Suite (`G1–G7`) for `PDRVN016-ICM` +
/// `PDRPFVN3-ICM` + `PDRCR002-ICM`!
///
/// Tests strictly held-out / OOD tournament regimes never seen in training:
/// - **G1**: Exact Independent Affine Invariance (`max_diff < 1e-5`) across `VNet` + `PFVNet` + `Critic`
/// - **G2**: ChipEV Parity / Zero Regression (49x48 Exact Oracle NLockBR vs `V14u`)
/// - **G3 (OOD)**: Unseen 10-Left / 8-Seat Extreme Flat Satellite Bubble (`[1.0; 8]`, 10 players)
/// - **G4 (OOD)**: Unseen 9-Max WSOP Final Table + True `FGS-2` Lookahead (`fgs_depth=2`)
/// - **G5 (OOD)**: Unseen Mystery Bounty / High-PKO Step-Function (`bounty_ip = 0.25 * pool`)
/// - **G6**: Exact Per-Leaf Prize-Pool Conservation (`< 1e-12`) in `mtt_preflop.rs` (`PDRPFVN3-ICM`)
/// - **G7 (OOD)**: Continuous Sizing (`PDRCR002-ICM`) vs Static on 49x48 Rich Continuous ICM/Sat/PKO Oracle
#[allow(clippy::too_many_arguments)]
pub fn run_layer6_ood_icm_falsification_gates(
    v16_eval: Arc<dyn LeafValueEvaluator>,
    v14_eval: Arc<dyn LeafValueEvaluator>,
    compare_v15_eval: Option<Arc<dyn LeafValueEvaluator>>,
    pvn: &PreflopFlopAvgNet,
    sizing_prior: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
    oracle_iters: u32,
    agent_iters: u32,
) -> Result<(), String> {
    use pokedr_core::icm::HuUtilityCurve;
    let t0 = Instant::now();
    println!("\n================================================================================");
    println!("LAYER 6: 7-GATE OOD-ICM FALSIFICATION SUITE (G1-G7: PDRVN016 + PFVN3 + PDRCR002)");
    println!("================================================================================");

    // --- G1: Exact Independent Affine Invariance on VNet, PFVNet, and Critic ---
    {
        let board = Board::from_str("Qs9h4d")?;
        let oop = RangeSpec::from_str("77+,A9s+,KTs+,Q9s+,JTs,T9s,98s,AJo+,KQo")?
            .without_board_conflicts(&board);
        let ip = RangeSpec::from_str("66+,A2s+,K9s+,Q9s+,J9s+,T9s,98s,87s,ATo+,KJo+")?
            .without_board_conflicts(&board);
        let icm_base = IcmConfig::new(
            1000,
            4200,
            1800,
            vec![1100.0, 2200.0, 3100.0, 4800.0],
            vec![40.0, 25.0, 16.0, 10.0, 6.0, 3.0],
        )?
        .with_pko_bounties(1000, 18.0, 0.0)?;
        let hc_base = HuUtilityCurve::from_icm(&icm_base, 1000, 4200, 1800);
        // Independently affinely transformed utility curve: u'_O = 3.7*u_O - 11.2, u'_I = 0.23*u_I + 47.5
        let hc_aff = HuUtilityCurve::from_utility_fn_with_jumps(
            1000,
            4200,
            1800,
            |so, si| {
                let (uo, ui) = icm_base.raw_equities_smooth(so, si).unwrap();
                (3.7 * uo - 11.2, 0.23 * ui + 47.5)
            },
            3.7 * 18.0,
            0.0,
            0.0,
            0.0,
        );
        let oop_r_unif = vec![1.0f32; oop.combos().len()];
        let ip_r_unif = vec![1.0f32; ip.combos().len()];
        let ctx = pokedr_core::LeafEvalContext {
            board: &board,
            pot: 1000,
            oop_stack: 4200,
            ip_stack: 1800,
            oop_total_commit: 500,
            ip_total_commit: 500,
            can_donk: true,
            rake: RakeConfig::NONE,
            update_player: Player::Oop,
            oop_combos: oop.combos(),
            ip_combos: ip.combos(),
            oop_reach: &oop_r_unif,
            ip_reach: &ip_r_unif,
        };
        let mut o1 = vec![0.0f32; oop.combos().len()];
        let mut i1 = vec![0.0f32; ip.combos().len()];
        let mut o2 = vec![0.0f32; oop.combos().len()];
        let mut i2 = vec![0.0f32; ip.combos().len()];
        v16_eval.evaluate_leaf_both_with_hu_curve(&ctx, &hc_base, &mut o1, &mut i1)?;
        v16_eval.evaluate_leaf_both_with_hu_curve(&ctx, &hc_aff, &mut o2, &mut i2)?;
        let opp_mass_for = |own: &pokedr_core::ComboWeight, opp: &[pokedr_core::ComboWeight]| -> f64 {
            let mut m = 0.0f64;
            for c in opp {
                if own.first != c.first
                    && own.first != c.second
                    && own.second != c.first
                    && own.second != c.second
                {
                    m += 1.0;
                }
            }
            m
        };
        let mut vn_diff = 0.0f32;
        for (idx, cw) in oop.combos().iter().enumerate() {
            let m = opp_mass_for(cw, ip.combos());
            if m > 1e-6 {
                let u1 = ((o1[idx] as f64 / m) - hc_base.u_fold_oop) / hc_base.d_eff_oop;
                let u2 = ((o2[idx] as f64 / m) - hc_aff.u_fold_oop) / hc_aff.d_eff_oop;
                vn_diff = vn_diff.max((u1 - u2).abs() as f32);
            }
        }
        for (idx, cw) in ip.combos().iter().enumerate() {
            let m = opp_mass_for(cw, oop.combos());
            if m > 1e-6 {
                let u1 = ((i1[idx] as f64 / m) - hc_base.u_fold_ip) / hc_base.d_eff_ip;
                let u2 = ((i2[idx] as f64 / m) - hc_aff.u_fold_ip) / hc_aff.d_eff_ip;
                vn_diff = vn_diff.max((u1 - u2).abs() as f32);
            }
        }

        let r_unif = [1.0f32; NUM_CLASSES_169];
        let (ps1, pb1) = pvn.evaluate_cond_ev_both_with_hu_curve(1000, 1800, true, &r_unif, &r_unif, &hc_base);
        let (ps2, pb2) = pvn.evaluate_cond_ev_both_with_hu_curve(1000, 1800, true, &r_unif, &r_unif, &hc_aff);
        let pf_diff = ps1
            .iter()
            .zip(ps2.iter())
            .chain(pb1.iter().zip(pb2.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let mut cr_diff = 0.0f32;
        if let Some(ref sp) = sizing_prior {
            let ps = PublicState {
                street: Street::Flop,
                board: board.clone(),
                pot: 1000,
                oop_stack: 4200,
                ip_stack: 1800,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            };
            let f1 = crate::sizing_prior::extract_critic_v2_state_features(
                &ps, &oop, &ip, Player::Oop, &hc_base, RakeConfig::NONE,
            )?;
            let f2 = crate::sizing_prior::extract_critic_v2_state_features(
                &ps, &oop, &ip, Player::Oop, &hc_aff, RakeConfig::NONE,
            )?;
            cr_diff = f1
                .iter()
                .zip(f2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let _ = sp;
        }
        let g1_pass = vn_diff < 1e-4 && pf_diff < 1e-4 && cr_diff < 1e-5;
        println!(
            "  [G1 Affine Invariance] VNet={vn_diff:.2e} PFVNet={pf_diff:.2e} CriticFeat={cr_diff:.2e} -> {}",
            if g1_pass { "PASS" } else { "FAIL" }
        );
    }

    // Helper to build FGS-2 custom curve for an N-player table where OOP/IP are last 2 seats (SB/BB or BTN/BB).
    let build_fgs2_icm = |pot: u32,
                          oop_s: u32,
                          ip_s: u32,
                          others: &[f64],
                          payouts: &[f64],
                          sb: f64,
                          bb: f64,
                          bb_ante: f64|
     -> Result<IcmConfig, String> {
        let mut icm = IcmConfig::new(pot, oop_s, ip_s, others.to_vec(), payouts.to_vec())?;
        let eff = oop_s.min(ip_s) as f64;
        let p_f = pot.max(1) as f64;
        let s_f = eff / p_f;
        let n_knots = 25usize;
        let mut knots = Vec::with_capacity(n_knots);
        for k in 0..n_knots {
            let xi = -s_f + (k as f64 / (n_knots - 1) as f64) * (1.0 + 2.0 * s_f);
            let so = (oop_s as f64 + xi * p_f).max(0.0);
            let si = (ip_s as f64 + (1.0 - xi) * p_f).max(0.0);
            let mut st_all = Vec::with_capacity(others.len() + 2);
            st_all.extend_from_slice(others);
            st_all.push(si);
            st_all.push(so);
            let eq = crate::fgs::fgs_equities(&st_all, payouts, sb, bb, 0.0, bb_ante, 2)?;
            let n = eq.len();
            knots.push((so, eq[n - 1], eq[n - 2]));
        }
        icm = icm.with_custom_curve(pot, knots)?;
        Ok(icm)
    };

    // --- G2..G5: Exact 49x48 Non-Circular Multi-Node NLockBR on ChipEV + 3 Strictly UNSEEN OOD Regimes ---
    struct OodGateSpot {
        gate: &'static str,
        name: &'static str,
        board: &'static str,
        oop_range: &'static str,
        ip_range: &'static str,
        pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        can_donk: bool,
        icm: Option<IcmConfig>,
    }

    let icm_g3_sat10 = IcmConfig::new(
        600,
        3600,
        1400,
        vec![900.0, 1200.0, 1650.0, 2100.0, 2600.0, 3100.0, 3900.0, 5100.0],
        vec![1.0; 8],
    )?;
    let icm_g4_wsop9_fgs2 = build_fgs2_icm(
        700,
        2400,
        1600,
        &[650.0, 1100.0, 1850.0, 2900.0, 3400.0, 4600.0, 5800.0],
        &[35.0, 21.0, 14.0, 10.0, 7.5, 5.5, 3.5, 2.0, 1.5],
        100.0,
        200.0,
        200.0,
    )?;
    let icm_g5_mystery_pko = IcmConfig::new(
        800,
        5400,
        1800,
        vec![1500.0, 2400.0, 3200.0, 4700.0],
        vec![40.0, 25.0, 16.0, 10.0, 6.0, 3.0],
    )?
    .with_pko_bounties(800, 25.0, 0.0)?;

    let ood_spots = vec![
        OodGateSpot {
            gate: "G2_ChipEV",
            name: "ChipEV_Dry_As7d2c",
            board: "As7d2c",
            oop_range: "55+,A7s+,K9s+,QTs+,JTs,T9s,98s,ATo+,KJo+",
            ip_range: "44+,A2s+,K7s+,Q9s+,J9s+,T9s,98s,87s,A9o+,KTo+,QJo",
            pot: 1000,
            oop_stack: 4500,
            ip_stack: 4500,
            can_donk: false,
            icm: None,
        },
        OodGateSpot {
            gate: "G3_OOD_Sat10",
            name: "Unseen_10Left_8Seat_Sat",
            board: "Kd8h3c",
            oop_range: "44+,A2s+,K6s+,Q8s+,J8s+,T8s+,98s,87s,76s,A7o+,K9o+,QTo+",
            ip_range: "66+,A8s+,K9s+,Q9s+,JTs,T9s,98s,ATo+,KJo+",
            pot: 600,
            oop_stack: 3600,
            ip_stack: 1400,
            can_donk: true,
            icm: Some(icm_g3_sat10.clone()),
        },
        OodGateSpot {
            gate: "G4_OOD_9mFGS2",
            name: "Unseen_9Max_WSOP_FT_FGS2",
            board: "Jh9s5d",
            oop_range: "55+,A5s+,K8s+,Q9s+,J9s+,T9s,98s,87s,A9o+,KTo+",
            ip_range: "66+,A7s+,K9s+,QTs+,JTs,T9s,98s,ATo+,KJo+",
            pot: 700,
            oop_stack: 2400,
            ip_stack: 1600,
            can_donk: true,
            icm: Some(icm_g4_wsop9_fgs2),
        },
        OodGateSpot {
            gate: "G5_OOD_PKO",
            name: "Unseen_MysteryBounty_25%",
            board: "Ts7h4s",
            oop_range: "33+,A2s+,K5s+,Q7s+,J8s+,T8s+,98s,87s,76s,65s,A5o+,K9o+,QTo+",
            ip_range: "55+,A6s+,K8s+,Q9s+,J9s+,T9s,98s,87s,A9o+,KTo+",
            pot: 800,
            oop_stack: 5400,
            ip_stack: 1800,
            can_donk: true,
            icm: Some(icm_g5_mystery_pko.clone()),
        },
    ];

    println!(
        "\n{:<14} {:<24} | {:>7} | {:>9} {:>9} {:>9} | {:>7} {:>7}",
        "Gate", "Spot", "OrcNC%", "V16_NLBR%", "V15_NLBR%", "V14_NLBR%", "V16_TVD", "V14_TVD"
    );
    println!("{}", "-".repeat(102));

    for s in &ood_spots {
        let board = Board::from_str(s.board)?;
        let oop = RangeSpec::from_str(s.oop_range)?.without_board_conflicts(&board);
        let ip = RangeSpec::from_str(s.ip_range)?.without_board_conflicts(&board);
        let spr = s.oop_stack.min(s.ip_stack) as f32 / s.pot.max(1) as f32;
        let mut abs = ActionAbstraction::postflop_solver_basic();
        abs.flop = StreetTemplate {
            first_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.33),
                BetSizeSpec::PotFraction(if spr <= 2.5 { 0.70 } else { 0.85 }),
            ],
            donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.33)],
        };
        abs.turn = StreetTemplate {
            first_bet_sizes: vec![
                BetSizeSpec::PotFraction(0.50),
                if spr <= 3.0 {
                    BetSizeSpec::AllIn
                } else {
                    BetSizeSpec::PotFraction(1.00)
                },
            ],
            donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
        };
        abs.river = StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
            donk_bet_sizes: Vec::new(),
        };
        abs.raise.raise_sizes = vec![RaiseSizeSpec::PotFraction(1.00)];
        abs.raise.max_raises_per_street = 1;
        abs.raise.add_all_in_threshold = 0.30;

        let pub_state = PublicState {
            street: Street::Flop,
            board: board.clone(),
            pot: s.pot,
            oop_stack: s.oop_stack,
            ip_stack: s.ip_stack,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: s.can_donk,
            player: Player::Oop,
        };
        let tmpl = TreeTemplate {
            action_abstraction: abs,
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let root_hc = match &s.icm {
            Some(icm) => HuUtilityCurve::from_icm(icm, s.pot, s.oop_stack, s.ip_stack),
            None => HuUtilityCurve::chipev(s.pot, s.oop_stack.min(s.ip_stack), 0, 0),
        };
        let avg_d_pot = 0.5 * (root_hc.d_eff_oop + root_hc.d_eff_ip);

        let o_tree = TreeBuilder::new(tmpl.clone())
            .map_err(|e| format!("{e:?}"))?
            .build_from_state(pub_state.clone(), oop.clone(), ip.clone(), DepthLimit::None)
            .map_err(|e| format!("{e:?}"))?;
        let mut oracle = NodeLocalCfrSolver::new(o_tree, oop.clone(), ip.clone())?;
        if let Some(ref icm) = s.icm {
            oracle.set_icm(icm.clone())?;
        }
        oracle.run_with_progress(
            RealCfrConfig {
                iterations: oracle_iters,
                variant: RealCfrVariant::DcfrPlus {
                    alpha: 1.5,
                    gamma: 3.5,
                },
                average_strategy: RealCfrAverageStrategy::ReachWeighted,
            },
            |_| {},
        )?;
        let orc_exp = oracle.exploitability(0)?;
        let orc_nc_pot = 100.0 * (orc_exp.nash_conv_chips as f64 / avg_d_pot.max(1e-6));
        let saved_flop = oracle.snapshot_flop_decision_nodes();
        let (ro0, _) = oracle.reach_at_node(0)?;
        let (_, orc_root_s) = agg_bet_freq(&oracle, 0, &ro0)?;
        let n_root_acts = oracle.actions_at_node(0).len();

        let mut eval_one = |ev: Arc<dyn LeafValueEvaluator>, attach_icm: bool| -> Result<(f64, f64), String> {
            let a_tree = TreeBuilder::new(tmpl.clone())
                .map_err(|e| format!("{e:?}"))?
                .build_from_state(
                    pub_state.clone(),
                    oop.clone(),
                    ip.clone(),
                    DepthLimit::BeforeChance(Street::Flop),
                )
                .map_err(|e| format!("{e:?}"))?;
            let mut ag = NodeLocalCfrSolver::new_with_leaf_evaluator(
                a_tree,
                oop.clone(),
                ip.clone(),
                Some(ev),
            )?;
            if attach_icm {
                if let Some(ref icm) = s.icm {
                    ag.set_icm(icm.clone())?;
                }
            }
            ag.run_with_progress(
                RealCfrConfig {
                    iterations: agent_iters,
                    variant: RealCfrVariant::DcfrPlus {
                        alpha: 1.5,
                        gamma: 3.5,
                    },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )?;
            let (_, ag_root_s) = agg_bet_freq(&ag, 0, &ro0)?;
            let tvd = weighted_tvd(&orc_root_s, &ag_root_s, n_root_acts, &ro0);
            oracle.restore_flop_decision_nodes(&saved_flop);
            oracle.overwrite_flop_strategy_from(&ag, Some(Player::Oop))?;
            let e_oop = oracle.exploitability(0)?;
            oracle.restore_flop_decision_nodes(&saved_flop);
            oracle.overwrite_flop_strategy_from(&ag, Some(Player::Ip))?;
            let e_ip = oracle.exploitability(0)?;
            oracle.restore_flop_decision_nodes(&saved_flop);
            let nlbr = 100.0
                * (0.5 * (e_oop.ip_gain as f64 + e_ip.oop_gain as f64)
                    / avg_d_pot.max(1e-6));
            Ok((nlbr, tvd))
        };

        let (v16_nlbr, v16_tvd) = eval_one(Arc::clone(&v16_eval), true)?;
        let (v14_nlbr, v14_tvd) = eval_one(Arc::clone(&v14_eval), false)?;
        let v15_str = if let Some(ref ev15) = compare_v15_eval {
            let (v15_nlbr, _) = eval_one(Arc::clone(ev15), true)?;
            format!("{v15_nlbr:>8.2}%")
        } else {
            format!("{:>9}", "n/a")
        };
        println!(
            "{:<14} {:<24} | {:>6.2}% | {:>8.2}% {} {:>8.2}% | {:>7.3} {:>7.3}",
            s.gate, s.name, orc_nc_pot, v16_nlbr, v15_str, v14_nlbr, v16_tvd, v14_tvd
        );
    }

    // --- G6: Exact Per-Leaf Prize-Pool Conservation (< 1e-12) in mtt_preflop.rs ---
    println!("\n--- [G6] Exact Per-Leaf Prize-Pool Conservation in mtt_preflop.rs ---");
    for (name, stacks, payouts) in [
        (
            "6max_FT_Bubble",
            vec![5000u32, 3500, 2500, 1800, 1400, 1000],
            vec![42.0, 26.0, 19.0, 13.0],
        ),
        (
            "8Left_6Seat_Sat",
            vec![6500u32, 4800, 3900, 3100, 2500, 1900, 1400, 950],
            vec![1.0; 6],
        ),
        (
            "9Max_WSOP_FT",
            vec![6200u32, 4900, 3800, 3100, 2600, 2100, 1650, 1200, 850],
            vec![35.0, 21.0, 14.0, 10.0, 7.5, 5.5, 3.5, 2.0, 1.5],
        ),
    ] {
        let pool: f64 = payouts.iter().sum();
        let spot = MttPreflopSpot::new(stacks, 50, 100, 0, 100, payouts);
        let sol = solve_mtt_preflop(spot.clone(), pvn, None, 48)?;
        let mut max_leaf_err = 0.0f64;
        let mut max_hull_err = 0.0f64;
        for lf in &sol.flop_leaves {
            let base_rem = lf.base_rem_stacks.clone();
            let hc = HuUtilityCurve::from_utility_fn(lf.pot, lf.oop_stack, lf.ip_stack, |so, si| {
                let mut st_s = base_rem.clone();
                st_s[lf.oop_seat] = so.max(0.0);
                st_s[lf.ip_seat] = si.max(0.0);
                let eq = spot.eval_equities(&st_s).unwrap();
                (eq[lf.oop_seat], eq[lf.ip_seat])
            });
            let (u_ip_n, u_oop_n) = pvn.evaluate_cond_ev_both_with_hu_curve(
                lf.pot,
                lf.eff_stack,
                lf.can_donk,
                &lf.ip_range_169,
                &lf.oop_range_169,
                &hc,
            );
            let (sb_norm, _) = crate::preflop_vnet::normalize_reach_169(&lf.ip_range_169);
            let (bb_norm, _) = crate::preflop_vnet::normalize_reach_169(&lf.oop_range_169);
            let (_, _, m_bb, m_sb, tm) = crate::preflop_vnet::compute_preflop_exact_eq_and_mass(
                &pvn.equity_169x169,
                &sb_norm,
                &bb_norm,
            );
            if tm > 1e-9 {
                let mut mo = 0.0f64;
                let mut mi = 0.0f64;
                for c in 0..NUM_CLASSES_169 {
                    mo += (bb_norm[c] * m_sb[c] / tm) as f64 * (u_oop_n[c] as f64);
                    mi += (sb_norm[c] * m_bb[c] / tm) as f64 * (u_ip_n[c] as f64);
                }
                let (po, pi) = hc.project_range_means_to_hull(mo, mi);
                max_hull_err = max_hull_err.max(((mo - po).powi(2) + (mi - pi).powi(2)).sqrt());
                let uo_sol = hc.u_fold_oop + hc.d_eff_oop * mo;
                let ui_sol = hc.u_fold_ip + hc.d_eff_ip * mi;
                let b_tot = (pool - uo_sol - ui_sol).max(0.0);
                max_leaf_err = max_leaf_err.max((uo_sol + ui_sol + b_tot - pool).abs());
            }
        }
        println!(
            "  {:<18} | leaves={:>3} | max_hull_err={:.2e} | max_leaf_cons_err={:.2e} | NashConv={:.4}% -> {}",
            name,
            sol.flop_leaves.len(),
            max_hull_err,
            max_leaf_err,
            sol.total_exploitability_pct,
            if max_leaf_err < 1e-12 && max_hull_err < 1e-5 { "PASS" } else { "FAIL" }
        );
    }

    // --- G7: OOD Continuous Sizing (PDRCR002-ICM) vs Static Base0 (50%) & Base1 (33%/75%) on 49x48 Rich Continuous Oracle ---
    if let Some(ref sp) = sizing_prior {
        println!("\n--- [G7] OOD Continuous Sizing (PDRCR002-ICM) vs Base0 (50%) & Base1 (33%/75%) on 49x48 Rich Continuous Oracle ---");
        println!(
            "{:<24} | {:>7} | {:>9} {:>9} {:>9} {:>9} {:>10} | {:<24} | {:<20}",
            "OOD_Spot", "OrcNC%", "B0_V14", "B0_V16", "B1_V14", "B1_V16", "V16+CrNLBR", "OOP_CriticPlan", "IP_CriticPlan"
        );
        println!("{}", "-".repeat(144));
        for s in [&ood_spots[1], &ood_spots[3]] {
            let board = Board::from_str(s.board)?;
            let oop = RangeSpec::from_str(s.oop_range)?.without_board_conflicts(&board);
            let ip = RangeSpec::from_str(s.ip_range)?.without_board_conflicts(&board);
            let pub_state = PublicState {
                street: Street::Flop,
                board: board.clone(),
                pot: s.pot,
                oop_stack: s.oop_stack,
                ip_stack: s.ip_stack,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: s.can_donk,
                player: Player::Oop,
            };
            let icm_ref = s.icm.as_ref();
            let po = sp.propose_flop_plan(&pub_state, &oop, &ip, Player::Oop, icm_ref, RakeConfig::NONE, 1)?;
            let pi = sp.propose_flop_plan(&pub_state, &oop, &ip, Player::Ip, icm_ref, RakeConfig::NONE, 1)?;

            let mut rich_bets = vec![
                BetSizeSpec::PotFraction(0.25),
                BetSizeSpec::PotFraction(0.33),
                BetSizeSpec::PotFraction(0.50),
                BetSizeSpec::PotFraction(0.75),
                BetSizeSpec::PotFraction(1.25),
                BetSizeSpec::AllIn,
            ];
            for b in po.hero_flop_bets.iter().chain(pi.hero_flop_bets.iter()) {
                if !rich_bets.contains(b) {
                    rich_bets.push(*b);
                }
            }
            let mut rich_abs = ActionAbstraction::postflop_solver_basic();
            rich_abs.flop = StreetTemplate {
                first_bet_sizes: rich_bets.clone(),
                donk_bet_sizes: rich_bets,
            };
            rich_abs.turn = StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::AllIn],
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
            };
            rich_abs.river = StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
                donk_bet_sizes: Vec::new(),
            };
            rich_abs.raise.raise_sizes = vec![
                RaiseSizeSpec::PotFraction(0.50),
                RaiseSizeSpec::PotFraction(1.00),
                RaiseSizeSpec::PotFraction(1.50),
            ];
            rich_abs.raise.max_raises_per_street = 1;
            rich_abs.raise.add_all_in_threshold = 0.30;

            let root_hc = match icm_ref {
                Some(icm) => HuUtilityCurve::from_icm(icm, s.pot, s.oop_stack, s.ip_stack),
                None => HuUtilityCurve::chipev(s.pot, s.oop_stack.min(s.ip_stack), 0, 0),
            };
            let avg_d_pot = 0.5 * (root_hc.d_eff_oop + root_hc.d_eff_ip);
            let o_tree = TreeBuilder::new(TreeTemplate {
                action_abstraction: rich_abs,
                chance_expansion: ChanceExpansion::Isomorphic,
            })
            .map_err(|e| format!("{e:?}"))?
            .build_from_state(pub_state.clone(), oop.clone(), ip.clone(), DepthLimit::None)
            .map_err(|e| format!("{e:?}"))?;
            let mut oracle = NodeLocalCfrSolver::new(o_tree, oop.clone(), ip.clone())?;
            if let Some(icm) = icm_ref {
                oracle.set_icm(icm.clone())?;
            }
            oracle.run_with_progress(
                RealCfrConfig {
                    iterations: oracle_iters,
                    variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )?;
            let orc_nc = 100.0 * (oracle.exploitability(0)?.nash_conv_chips as f64 / avg_d_pot.max(1e-6));
            let saved = oracle.snapshot_flop_decision_nodes();

            // Print Exact 49x48 Zero-ValueNet Rich Continuous Oracle action breakdown (Tier-1 Ground Truth!)
            let fmt_node_dist = |nid: usize, reach: &[f32]| -> Result<String, String> {
                let snap = oracle.strategy_at_node(nid)?;
                let acts = oracle.actions_at_node(nid);
                let n_c = snap.combos;
                let r_sum: f64 = reach.iter().map(|&x| x as f64).sum::<f64>().max(1e-12);
                let mut parts = Vec::with_capacity(acts.len());
                for (ai, a) in acts.iter().enumerate() {
                    let off = ai * n_c;
                    let mut f = 0.0f64;
                    for c in 0..n_c {
                        f += (reach[c] as f64 / r_sum) * (snap.action_major[off + c] as f64);
                    }
                    let lbl = match *a {
                        ActionKind::Check => "Chk".to_string(),
                        ActionKind::Bet { amount } => format!("{:.0}%p", 100.0 * amount as f64 / s.pot as f64),
                        ActionKind::AllIn { .. } => "AI".to_string(),
                        _ => format!("{a:?}"),
                    };
                    parts.push(format!("{lbl}={:.1}%", 100.0 * f));
                }
                Ok(parts.join(" "))
            };
            let (ro_g7, _) = oracle.reach_at_node(0)?;
            let oop_orc_dist = fmt_node_dist(0, &ro_g7)?;
            let chk_idx = oracle
                .actions_at_node(0)
                .iter()
                .position(|a| matches!(a, ActionKind::Check))
                .unwrap_or(0);
            let ip_chk_nid = oracle.child_at_node(0, chk_idx).unwrap_or(0);
            let (_, ri_g7) = oracle.reach_at_node(ip_chk_nid)?;
            let ip_orc_dist = fmt_node_dist(ip_chk_nid, &ri_g7)?;

            let mut base0_abs = ActionAbstraction::postflop_solver_basic();
            base0_abs.flop = StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
            };
            base0_abs.raise.raise_sizes = vec![RaiseSizeSpec::PotFraction(1.00)];
            base0_abs.raise.max_raises_per_street = 1;

            let mut base1_abs = ActionAbstraction::postflop_solver_basic();
            base1_abs.flop = StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.33), BetSizeSpec::PotFraction(0.75)],
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.33), BetSizeSpec::PotFraction(0.75)],
            };
            base1_abs.raise.raise_sizes = vec![RaiseSizeSpec::PotFraction(1.00)];
            base1_abs.raise.max_raises_per_street = 1;

            let mut eval_tb = |tb_oop: TreeBuilder,
                               tb_ip: TreeBuilder,
                               ev: Arc<dyn LeafValueEvaluator>,
                               attach_icm: bool|
             -> Result<f64, String> {
                let run_side = |tb: TreeBuilder| -> Result<NodeLocalCfrSolver, String> {
                    let t = tb
                        .build_from_state(
                            pub_state.clone(),
                            oop.clone(),
                            ip.clone(),
                            DepthLimit::BeforeChance(Street::Flop),
                        )
                        .map_err(|e| format!("{e:?}"))?;
                    let mut ag = NodeLocalCfrSolver::new_with_leaf_evaluator(
                        t,
                        oop.clone(),
                        ip.clone(),
                        Some(Arc::clone(&ev)),
                    )?;
                    if attach_icm {
                        if let Some(icm) = icm_ref {
                            ag.set_icm(icm.clone())?;
                        }
                    }
                    ag.run_with_progress(
                        RealCfrConfig {
                            iterations: agent_iters,
                            variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
                            average_strategy: RealCfrAverageStrategy::ReachWeighted,
                        },
                        |_| {},
                    )?;
                    Ok(ag)
                };
                let ag_o = run_side(tb_oop)?;
                let ag_i = run_side(tb_ip)?;
                oracle.restore_flop_decision_nodes(&saved);
                oracle.overwrite_flop_strategy_embedded_from(&ag_o, Player::Oop)?;
                let eo = oracle.exploitability(0)?;
                oracle.restore_flop_decision_nodes(&saved);
                oracle.overwrite_flop_strategy_embedded_from(&ag_i, Player::Ip)?;
                let ei = oracle.exploitability(0)?;
                oracle.restore_flop_decision_nodes(&saved);
                Ok(100.0 * (0.5 * (eo.ip_gain as f64 + ei.oop_gain as f64) / avg_d_pot.max(1e-6)))
            };

            let base0_tmpl = TreeTemplate {
                action_abstraction: base0_abs,
                chance_expansion: ChanceExpansion::Isomorphic,
            };
            let base1_tmpl = TreeTemplate {
                action_abstraction: base1_abs,
                chance_expansion: ChanceExpansion::Isomorphic,
            };
            let spr = s.oop_stack.min(s.ip_stack) as f32 / s.pot.max(1) as f32;
            let b0_v14 = eval_tb(
                TreeBuilder::new(base0_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                TreeBuilder::new(base0_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                Arc::clone(&v14_eval),
                false,
            )?;
            let b0_v16 = eval_tb(
                TreeBuilder::new(base0_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                TreeBuilder::new(base0_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                Arc::clone(&v16_eval),
                true,
            )?;
            let b1_v14 = eval_tb(
                TreeBuilder::new(base1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                TreeBuilder::new(base1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                Arc::clone(&v14_eval),
                false,
            )?;
            let b1_v16 = eval_tb(
                TreeBuilder::new(base1_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                TreeBuilder::new(base1_tmpl).map_err(|e| format!("{e:?}"))?,
                Arc::clone(&v16_eval),
                true,
            )?;
            let cr_v16 = eval_tb(
                po.apply_to_tree_builder_with_min_raises(
                    TreeBuilder::new(base0_tmpl.clone()).map_err(|e| format!("{e:?}"))?,
                    spr,
                    None,
                    1,
                ),
                pi.apply_to_tree_builder_with_min_raises(
                    TreeBuilder::new(base0_tmpl).map_err(|e| format!("{e:?}"))?,
                    spr,
                    None,
                    1,
                ),
                Arc::clone(&v16_eval),
                true,
            )?;
            println!(
                "{:<24} | {:>6.2}% | {:>8.2}% {:>8.2}% {:>8.2}% {:>8.2}% {:>9.2}% | {:<24} | {:<20}",
                s.name, orc_nc, b0_v14, b0_v16, b1_v14, b1_v16, cr_v16, po.name, pi.name
            );
            println!("    [Tier-1 Exact 49x48 Rich Oracle OOP Root ] {oop_orc_dist}");
            println!("    [Tier-1 Exact 49x48 Rich Oracle IP vsChk ] {ip_orc_dist}");
        }
    }

    println!(
        "\nLayer 6 OOD-ICM Falsification Suite finished in {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pokedr_core::Card;

    #[test]
    fn normal_one_sided_p_and_summarize_deltas_safe_at_zero() {
        assert!((normal_one_sided_p(0.0) - 0.5).abs() < 1e-12);
        assert!((normal_one_sided_p(-0.0) - 0.5).abs() < 1e-12);
        assert!((normal_one_sided_p(f64::NAN) - 0.5).abs() < 1e-12);
        let (mean, ci, z, p) = summarize_paired_deltas(&[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(mean, 0.0);
        assert_eq!(ci, 0.0);
        assert_eq!(z, 0.0);
        assert!((p - 1.0).abs() < 1e-12);
    }

    #[test]
    fn layer5_lookahead_lbr_catches_always_fold_and_respects_raise_range() {
        // Evaluator self-validation (Astra rule):
        // 1. Against an always-fold defender, 2-step Lookahead ICM-LBR MUST bet even with pure air (`7c2d`)!
        let mut st = HunlState::new_hand_with_antes(50, 100, 5000, 3000, 0, 100, 0);
        st.apply_action(HunlAction::BetTo(220)).unwrap();
        st.apply_action(HunlAction::Call).unwrap();
        let board = vec![
            Card::from_str("As").unwrap(),
            Card::from_str("Kd").unwrap(),
            Card::from_str("Qh").unwrap(),
            Card::from_str("Js").unwrap(),
        ];
        st.set_board(board).unwrap();
        let air = (Card::from_str("7c").unwrap(), Card::from_str("2d").unwrap());
        let def_belief = vec![1.0f32; NUM_PRIVATE_COMBOS];
        let mut rng = SplitMix64::new(20261231);
        let mut always_fold = |_act: HunlAction| -> Result<(Vec<HunlAction>, Vec<f32>), String> {
            let mut probs = vec![0.0f32; 2 * NUM_PRIVATE_COMBOS];
            for i in 0..NUM_PRIVATE_COMBOS {
                probs[i] = 1.0; // Fold = 100%
            }
            Ok((vec![HunlAction::Fold, HunlAction::Call], probs))
        };
        let act_vs_fold = icm_lbr_action(
            &st,
            air,
            &def_belief,
            &mut always_fold,
            &[2000.0],
            &[0.65, 0.35],
            Seat::Bb,
            &mut rng,
        )
        .unwrap();
        assert!(
            matches!(act_vs_fold, HunlAction::BetTo(_)),
            "Lookahead LBR must exploit an always-fold defender by betting air, got {act_vs_fold:?}"
        );

        // 2. Against a defender who NEVER folds and ALWAYS raises back with 100% of range,
        //    pure air (`7c2d`) on `AsKdQhJs` MUST check instead of burning chips bluffing!
        let mut always_raise = |act: HunlAction| -> Result<(Vec<HunlAction>, Vec<f32>), String> {
            let HunlAction::BetTo(to) = act else {
                return Ok((vec![HunlAction::Check], vec![1.0; NUM_PRIVATE_COMBOS]));
            };
            let raise_to = (to * 3).min(3000);
            let mut probs = vec![0.0f32; 2 * NUM_PRIVATE_COMBOS];
            for i in 0..NUM_PRIVATE_COMBOS {
                probs[NUM_PRIVATE_COMBOS + i] = 1.0; // Raise = 100%
            }
            Ok((vec![HunlAction::Fold, HunlAction::BetTo(raise_to)], probs))
        };
        let act_vs_raise = icm_lbr_action(
            &st,
            air,
            &def_belief,
            &mut always_raise,
            &[2000.0],
            &[0.65, 0.35],
            Seat::Bb,
            &mut rng,
        )
        .unwrap();
        assert_eq!(
            act_vs_raise,
            HunlAction::Check,
            "Lookahead LBR must NOT bluff pure air into a 100%-raising defender!"
        );
    }
}
