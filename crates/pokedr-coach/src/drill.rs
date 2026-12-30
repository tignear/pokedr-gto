use crate::preset::{LEGEND_TOTAL_CHIPS, blind_level};
use crate::runtime::{CoachRuntime, GeneratedSpotRecord};
use crate::spot::{
    CanonicalSpot, HeroSpec, PostflopActionInput, PostflopSpec, PreflopActionInput, PublicSummary,
    SpotInput, SpotStreet, TableSpec, format_mtt_action,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotGenRequest {
    /// `"T1_deep_bf"`, `"T2_mid_10_25bb"`, `"T3_asym_stacks"`, `"T4_postflop_icm"`, `"weakest"`, `"mixed"`.
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_preset")]
    pub preset: String,
    #[serde(default)]
    pub street: Option<String>,
    #[serde(default)]
    pub players: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
}

fn default_theme() -> String {
    "mixed".to_string()
}
fn default_preset() -> String {
    "legend_base".to_string()
}

/// Answer-free generated spot payload returned by `coach_spot_gen`.
/// Strictly excludes solver frequencies, EVs, and BF answers so the user reasons first.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedSpotResponse {
    pub spot_id: String,
    pub theme: String,
    pub concept_bucket: String,
    pub spot: SpotInput,
    pub legal_actions: Vec<String>,
    pub public_summary: PublicSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub table_meta_profile: Option<String>,
}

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

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        let idx = (self.next_u64() as usize) % items.len();
        &items[idx]
    }

    fn jitter_pct(&mut self, base: u32, max_pct: i32) -> u32 {
        let span = (2 * max_pct + 1) as u64;
        let delta = (self.next_u64() % span) as i32 - max_pct;
        let factor = 1.0 + (delta as f64 / 100.0);
        ((base as f64 * factor).round().max(1.0)) as u32
    }
}

pub fn generate_spot(
    rt: &CoachRuntime,
    req: &SpotGenRequest,
) -> Result<GeneratedSpotResponse, String> {
    let seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(20261230)
    });
    let mut rng = SplitMix64::new(seed);

    let (resolved_theme, transfer_hint) = resolve_theme(rt, &req.theme, &req.preset, &mut rng);

    let (concept_bucket, spot_input, pot_chips, to_call_chips, legal_actions, table_meta_profile) =
        match resolved_theme.as_str() {
            "T1_deep_bf" => {
                let (c, s, p, tc, l) = gen_t1_deep_bf(&req.preset, req.players, &mut rng)?;
                (c, s, p, tc, l, None)
            }
            "T2_mid_10_25bb" => {
                let (c, s, p, tc, l) =
                    gen_t2_mid_10_25bb(&req.preset, req.players, transfer_hint.as_deref(), &mut rng)?;
                (c, s, p, tc, l, None)
            }
            "T3_asym_stacks" => {
                let (c, s, p, tc, l) = gen_t3_asym_stacks(&req.preset, req.players, &mut rng)?;
                (c, s, p, tc, l, None)
            }
            "T4_postflop_icm" => {
                let (c, s, p, tc, l) = gen_t4_postflop_icm(&req.preset, req.players, &mut rng)?;
                (c, s, p, tc, l, None)
            }
            "T5_exploit" => {
                let meta = (*rng.pick(&["chipev_fish", "overfold_reg", "mixed_2600"])).to_string();
                let (c, s, p, tc, l) = if rng.next_u64() % 2 == 0 {
                    gen_t2_mid_10_25bb(&req.preset, req.players, None, &mut rng)?
                } else {
                    gen_t3_asym_stacks(&req.preset, req.players, &mut rng)?
                };
                (format!("T5_meta_{meta}:{c}"), s, p, tc, l, Some(meta))
            }
            _ => {
                let (c, s, p, tc, l) = gen_t2_mid_10_25bb(&req.preset, req.players, None, &mut rng)?;
                (c, s, p, tc, l, None)
            }
        };

    let canonical = CanonicalSpot::from_input(spot_input.clone())?;
    let public_summary = canonical.public_summary(pot_chips, to_call_chips);

    rt.remember_generated_spot(GeneratedSpotRecord {
        spot_id: canonical.spot_id.clone(),
        theme: resolved_theme.clone(),
        concept_bucket: concept_bucket.clone(),
        canonical: canonical.clone(),
    });

    Ok(GeneratedSpotResponse {
        spot_id: canonical.spot_id,
        theme: resolved_theme,
        concept_bucket,
        spot: spot_input,
        legal_actions,
        public_summary,
        table_meta_profile,
    })
}

fn resolve_theme(
    rt: &CoachRuntime,
    raw_theme: &str,
    preset: &str,
    rng: &mut SplitMix64,
) -> (String, Option<String>) {
    match raw_theme.trim().to_ascii_lowercase().as_str() {
        "t1" | "t1_deep_bf" | "deep" => ("T1_deep_bf".to_string(), None),
        "t2" | "t2_mid_10_25bb" | "mid" | "10_25bb" => ("T2_mid_10_25bb".to_string(), None),
        "t3" | "t3_asym_stacks" | "asym" | "bubble" => ("T3_asym_stacks".to_string(), None),
        "t4" | "t4_postflop_icm" | "postflop" => ("T4_postflop_icm".to_string(), None),
        "t5" | "t5_exploit" | "exploit" | "meta" => ("T5_exploit".to_string(), None),
        "weakest" => {
            if let Some((theme, concept)) = rt.store.weakest_concept(Some(preset)) {
                (theme, Some(concept))
            } else {
                let choices = ["T1_deep_bf", "T2_mid_10_25bb", "T3_asym_stacks", "T4_postflop_icm", "T5_exploit"];
                ((*rng.pick(&choices)).to_string(), None)
            }
        }
        _ => {
            let choices = ["T1_deep_bf", "T2_mid_10_25bb", "T3_asym_stacks", "T4_postflop_icm", "T5_exploit"];
            ((*rng.pick(&choices)).to_string(), None)
        }
    }
}

/// Normalize positive chip weights to sum to Poker Chase Legend total (`120,000` chips).
fn normalize_stacks_to_total(raw: &[u32], total: u32, min_stack: u32) -> Vec<u32> {
    let sum: f64 = raw.iter().map(|&x| x as f64).sum::<f64>().max(1.0);
    let mut out: Vec<u32> = raw
        .iter()
        .map(|&x| ((x as f64 / sum) * total as f64).round().max(min_stack as f64) as u32)
        .collect();
    let cur: i64 = out.iter().map(|&x| x as i64).sum();
    let diff = total as i64 - cur;
    if let Some(first) = out.first_mut() {
        *first = (*first as i64 + diff).max(min_stack as i64) as u32;
    }
    out
}

/// T1: Early/Mid 6-max or 5-max (35-100BB) — BF=2.14 from Hand 1 vs 3.0BB dead money!
fn gen_t1_deep_bf(
    preset: &str,
    players_opt: Option<usize>,
    rng: &mut SplitMix64,
) -> Result<(String, SpotInput, u32, u32, Vec<String>), String> {
    let n = players_opt.unwrap_or(6).clamp(5, 6);
    let level = *rng.pick(&[1u8, 2, 3, 4]);
    let bl = blind_level(level)?;
    let raw: Vec<u32> = (0..n).map(|_| rng.jitter_pct(20_000, 22)).collect();
    let stacks = normalize_stacks_to_total(&raw, LEGEND_TOTAL_CHIPS, bl.bb * 10);

    let scenario = rng.next_u64() % 3;
    let (concept, hero_seat, hand, history, pot, to_call, legal) = match scenario {
        0 => {
            // BTN facing CO 2.2x open at 50-100BB with BF ~ 2.14
            let hands = ["AJo", "KQo", "A5s", "TT", "99", "KJs", "QJs", "A9s", "77"];
            let mut h = Vec::new();
            for _ in 0..(n - 4) {
                h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            }
            let open_to = (2.2 * bl.bb as f64).round() as u32;
            h.push(PreflopActionInput { seat: None, action: "open".into(), to_bb: Some(2.2), to_chips: None });
            let pot = bl.sb + bl.bb + bl.ante * n as u32 + open_to;
            let tb3 = (open_to as f64 * 3.0 / bl.bb as f64 * 10.0).round() / 10.0;
            (
                "T1:btn_vs_co_open:deep_bf".to_string(),
                "BTN",
                *rng.pick(&hands),
                h,
                pot,
                open_to,
                vec!["Fold".into(), "Call".into(), format!("ThreeBet({tb3:.1}BB)")],
            )
        }
        1 => {
            // BB defending wide vs BTN 2.2x open with 3.0BB dead money
            let hands = ["K7o", "Q8s", "J9o", "T7s", "86s", "54s", "A4o", "65s", "97s", "K5s"];
            let mut h = Vec::new();
            for _ in 0..(n - 3) {
                h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            }
            let open_to = (2.2 * bl.bb as f64).round() as u32;
            h.push(PreflopActionInput { seat: None, action: "open".into(), to_bb: Some(2.2), to_chips: None });
            h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            let pot = bl.sb + bl.bb + bl.ante * n as u32 + open_to;
            let to_call = open_to.saturating_sub(bl.bb);
            (
                "T1:bb_vs_btn_open:deep_3bb_pot".to_string(),
                "BB",
                *rng.pick(&hands),
                h,
                pot,
                to_call,
                vec!["Fold".into(), "Call".into(), "ThreeBet(7.9BB)".into()],
            )
        }
        _ => {
            // CO facing BTN 3-bet after opening (testing ICM 4-bet/call/fold vs ChipEV)
            let hands = ["AQo", "AJs", "JJ", "TT", "KQs", "A5s", "88", "AKo"];
            let mut h = Vec::new();
            for _ in 0..(n - 4) {
                h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            }
            h.push(PreflopActionInput { seat: None, action: "open".into(), to_bb: Some(2.2), to_chips: None });
            h.push(PreflopActionInput { seat: None, action: "3bet".into(), to_bb: Some(6.6), to_chips: None });
            h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            let open_to = (2.2 * bl.bb as f64).round() as u32;
            let tb_to = (6.6 * bl.bb as f64).round() as u32;
            let pot = bl.sb + bl.bb + bl.ante * n as u32 + open_to + tb_to;
            (
                "T1:co_vs_btn_3bet:deep_bf".to_string(),
                "CO",
                *rng.pick(&hands),
                h,
                pot,
                tb_to.saturating_sub(open_to),
                vec!["Fold".into(), "Call".into(), "FourBet(15.5BB)".into()],
            )
        }
    };

    let spot = SpotInput {
        preset: preset.to_string(),
        custom_payouts: None,
        table: TableSpec {
            stacks_bb: None,
            stacks: Some(stacks),
            level: Some(level),
            sb: Some(bl.sb),
            bb: Some(bl.bb),
            ante: Some(bl.ante),
            bb_ante: Some(0),
            fgs_depth: Some(0),
            allow_any_seat_limp: Some(false),
            ..TableSpec::default()
        },
        hero: HeroSpec {
            seat: hero_seat.to_string(),
            hand: hand.to_string(),
        },
        street: SpotStreet::Preflop,
        preflop_history: history,
        postflop: None,
    };
    Ok((concept, spot, pot, to_call, legal))
}

/// T2: 10-25BB Full Tree (Open 2x / Limp / Call / Small-3B / Jam) + FGS-1!
fn gen_t2_mid_10_25bb(
    preset: &str,
    players_opt: Option<usize>,
    _hint: Option<&str>,
    rng: &mut SplitMix64,
) -> Result<(String, SpotInput, u32, u32, Vec<String>), String> {
    let n = players_opt.unwrap_or(6).clamp(4, 6);
    let level = *rng.pick(&[6u8, 7]);
    let bl = blind_level(level)?;
    let raw: Vec<u32> = (0..n).map(|_| rng.jitter_pct(20_000, 28)).collect();
    let stacks = normalize_stacks_to_total(&raw, LEGEND_TOTAL_CHIPS, bl.bb * 9);

    let scenario = rng.next_u64() % 4;
    let (concept, hero_seat, hand, history, pot, to_call, allow_limp) = match scenario {
        0 => {
            // BTN unopened at 13-22BB: Open(2.0BB) vs Limp vs AllIn vs Fold
            let hands = ["A5o", "K9s", "Q8s", "66", "55", "A7o", "KTo", "J9s", "44", "A2s"];
            let mut h = Vec::new();
            for _ in 0..(n - 3) {
                h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            }
            let pot = bl.sb + bl.bb + bl.ante * n as u32;
            ("T2:btn_rfi:12_22bb_fgs".to_string(), "BTN", *rng.pick(&hands), h, pot, bl.bb, true)
        }
        1 => {
            // BTN facing CO 2.0BB open at 14-22BB: Call vs Small-3B vs Jam vs Fold
            let hands = ["A5s", "A4s", "88", "77", "AJo", "KQs", "KJs", "QJs", "ATs", "AA", "KK"];
            let mut h = Vec::new();
            for _ in 0..(n - 4) {
                h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            }
            h.push(PreflopActionInput { seat: None, action: "open".into(), to_bb: Some(2.0), to_chips: None });
            let pot = bl.sb + bl.bb + bl.ante * n as u32 + 2 * bl.bb;
            ("T2:btn_vs_co_open:14_22bb_small3b".to_string(), "BTN", *rng.pick(&hands), h, pot, 2 * bl.bb, false)
        }
        2 => {
            // SB unopened vs BB at 12-22BB: Limp vs Open(2.0BB) vs Jam vs Fold
            let hands = ["K6o", "Q7s", "J8o", "96s", "A3o", "55", "T7s", "K4s", "75s", "A8o"];
            let mut h = Vec::new();
            for _ in 0..(n - 2) {
                h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            }
            let pot = bl.sb + bl.bb + bl.ante * n as u32;
            ("T2:sb_bvb:12_22bb_limp_open_jam".to_string(), "SB", *rng.pick(&hands), h, pot, bl.bb - bl.sb, false)
        }
        _ => {
            // BB vs BTN 2.0BB open at 12-22BB (massive 20% pot odds vs ICM risk)
            let hands = ["K8o", "Q9o", "J8s", "T8s", "66", "A9o", "A3s", "76s", "K5s", "97s"];
            let mut h = Vec::new();
            for _ in 0..(n - 3) {
                h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            }
            h.push(PreflopActionInput { seat: None, action: "open".into(), to_bb: Some(2.0), to_chips: None });
            h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
            let pot = bl.sb + bl.bb + bl.ante * n as u32 + 2 * bl.bb;
            ("T2:bb_vs_btn_open:12_22bb_fgs".to_string(), "BB", *rng.pick(&hands), h, pot, bl.bb, false)
        }
    };

    let spot = SpotInput {
        preset: preset.to_string(),
        custom_payouts: None,
        table: TableSpec {
            stacks_bb: None,
            stacks: Some(stacks.clone()),
            level: Some(level),
            sb: Some(bl.sb),
            bb: Some(bl.bb),
            ante: Some(bl.ante),
            bb_ante: Some(0),
            fgs_depth: Some(1),
            allow_any_seat_limp: Some(allow_limp),
            ..TableSpec::default()
        },
        hero: HeroSpec {
            seat: hero_seat.to_string(),
            hand: hand.to_string(),
        },
        street: SpotStreet::Preflop,
        preflop_history: history,
        postflop: None,
    };

    let legal = preview_preflop_legal_actions(&spot)?;
    Ok((concept, spot, pot, to_call, legal))
}

/// T3: 3-max / 4-max / 5-max Asymmetric Stacks (CL Coercion vs Medium Stack Clash vs Shorty Survival).
fn gen_t3_asym_stacks(
    preset: &str,
    players_opt: Option<usize>,
    rng: &mut SplitMix64,
) -> Result<(String, SpotInput, u32, u32, Vec<String>), String> {
    let n = players_opt.unwrap_or_else(|| *rng.pick(&[3usize, 4, 4, 5])).clamp(3, 5);
    let level = match n {
        3 => *rng.pick(&[8u8, 9]),
        4 => *rng.pick(&[7u8, 8]),
        _ => *rng.pick(&[6u8, 7]),
    };
    let bl = blind_level(level)?;
    let template: Vec<u32> = match n {
        3 => vec![64_000, 42_000, 14_000],
        4 => vec![50_000, 34_000, 26_000, 10_000],
        _ => vec![44_000, 28_000, 22_000, 18_000, 8_000],
    };
    // Rotate template so different seats hold CL / shorty
    let rot = (rng.next_u64() as usize) % n;
    let raw: Vec<u32> = (0..n)
        .map(|i| rng.jitter_pct(template[(i + rot) % n], 10))
        .collect();
    let stacks = normalize_stacks_to_total(&raw, LEGEND_TOTAL_CHIPS, bl.bb * 4);

    let scenario = rng.next_u64() % 2;
    let (concept, hero_seat, hand, history, pot, to_call) = if scenario == 0 {
        // BTN unopened with asymmetric stacks behind
        let hands = ["K8s", "Q9s", "A4o", "55", "J9s", "T8s", "K7o", "A9o", "76s"];
        let mut h = Vec::new();
        for _ in 0..(n - 3) {
            h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
        }
        let pot = bl.sb + bl.bb + bl.ante * n as u32;
        (format!("T3:asym_{n}max_btn_rfi"), "BTN", *rng.pick(&hands), h, pot, bl.bb)
    } else {
        // BB facing SB open/shove pressure
        let hands = ["A8o", "KTs", "QJo", "77", "66", "A5s", "K9o", "JTs", "ATo"];
        let mut h = Vec::new();
        for _ in 0..(n - 2) {
            h.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
        }
        h.push(PreflopActionInput { seat: None, action: "open".into(), to_bb: Some(2.0), to_chips: None });
        let pot = bl.sb + bl.bb + bl.ante * n as u32 + 2 * bl.bb;
        (format!("T3:asym_{n}max_bb_vs_sb"), "BB", *rng.pick(&hands), h, pot, bl.bb)
    };

    let spot = SpotInput {
        preset: preset.to_string(),
        custom_payouts: None,
        table: TableSpec {
            stacks_bb: None,
            stacks: Some(stacks),
            level: Some(level),
            sb: Some(bl.sb),
            bb: Some(bl.bb),
            ante: Some(bl.ante),
            bb_ante: Some(0),
            fgs_depth: Some(1),
            allow_any_seat_limp: Some(false),
            ..TableSpec::default()
        },
        hero: HeroSpec {
            seat: hero_seat.to_string(),
            hand: hand.to_string(),
        },
        street: SpotStreet::Preflop,
        preflop_history: history,
        postflop: None,
    };
    let legal = preview_preflop_legal_actions(&spot)?;
    Ok((concept, spot, pot, to_call, legal))
}

/// T4: High-BF Low/Mid-SPR Postflop ICM (BTN vs BB SRP Flop / Turn / River).
fn gen_t4_postflop_icm(
    preset: &str,
    players_opt: Option<usize>,
    rng: &mut SplitMix64,
) -> Result<(String, SpotInput, u32, u32, Vec<String>), String> {
    let n = players_opt.unwrap_or_else(|| *rng.pick(&[4usize, 5, 6])).clamp(3, 6);
    let level = match n {
        3 | 4 => 7u8,
        _ => 6u8,
    };
    let bl = blind_level(level)?;
    let raw: Vec<u32> = match n {
        4 => vec![44_000, 34_000, 30_000, 12_000],
        5 => vec![34_000, 28_000, 26_000, 22_000, 10_000],
        _ => vec![26_000, 22_000, 20_000, 24_000, 16_000, 12_000],
    };
    let stacks = normalize_stacks_to_total(&raw, LEGEND_TOTAL_CHIPS, bl.bb * 7);

    // BTN opens 2.0BB -> SB folds -> BB calls -> HU Flop!
    let mut pf_hist = Vec::new();
    for _ in 0..(n - 3) {
        pf_hist.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
    }
    pf_hist.push(PreflopActionInput { seat: None, action: "open".into(), to_bb: Some(2.0), to_chips: None });
    pf_hist.push(PreflopActionInput { seat: None, action: "fold".into(), to_bb: None, to_chips: None });
    pf_hist.push(PreflopActionInput { seat: None, action: "call".into(), to_bb: None, to_chips: None });

    let flop_pot = bl.sb + 2 * bl.bb + 2 * bl.bb + bl.ante * n as u32;
    let scenario = rng.next_u64() % 3;

    let (concept, hero_seat, hand, street, board, pf_actions, to_call, legal) = match scenario {
        0 => {
            // Flop: BTN IP C-bet decision after BB check on dry/semi-wet board
            let boards: [(&[&str], &[&str]); 3] = [
                (&["Ks", "7d", "4c"], &["KhJh", "AhQd", "QsJs", "9d9c", "Ad5d"]),
                (&["Qh", "9s", "5s"], &["KdQc", "AsTs", "JdTd", "8h8d", "Ac4c"]),
                (&["As", "8d", "3c"], &["KdQd", "Ah6h", "Tc9c", "JhJd", "7s6s"]),
            ];
            let (b, hands) = rng.pick(&boards);
            (
                "T4:flop_ip_cbet_icm".to_string(),
                "BTN",
                (*rng.pick(hands)).to_string(),
                SpotStreet::Flop,
                b.iter().map(|s| (*s).to_string()).collect(),
                vec![PostflopActionInput {
                    street: "flop".into(),
                    seat: Some("BB".into()),
                    action: "check".into(),
                    amount_bb: None,
                    amount_chips: None,
                    amount_pct_pot: None,
                }],
                0u32,
                vec!["Check".into(), "Bet(25%p)".into(), "Bet(50%p)".into(), "Bet(75%p)".into()],
            )
        }
        1 => {
            // Flop: BB OOP facing BTN 33% C-bet under high BF
            let boards: [(&[&str], &[&str]); 2] = [
                (&["Kd", "8c", "5s"], &["Kh9h", "8h7h", "Ad5d", "7s6s", "QcTc"]),
                (&["Js", "7h", "4s"], &["Jd9d", "8s6s", "7c6c", "As5c", "Ts9s"]),
            ];
            let (b, hands) = rng.pick(&boards);
            let cbet = (0.33 * flop_pot as f64).round() as u32;
            (
                "T4:flop_bb_vs_cbet_icm".to_string(),
                "BB",
                (*rng.pick(hands)).to_string(),
                SpotStreet::Flop,
                b.iter().map(|s| (*s).to_string()).collect(),
                vec![
                    PostflopActionInput {
                        street: "flop".into(),
                        seat: Some("BB".into()),
                        action: "check".into(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "flop".into(),
                        seat: Some("BTN".into()),
                        action: "bet".into(),
                        amount_bb: None,
                        amount_chips: Some(cbet),
                        amount_pct_pot: None,
                    },
                ],
                cbet,
                vec!["Fold".into(), "Call".into(), "Raise".into()],
            )
        }
        _ => {
            // Turn: Exact 48-river Turn decision after Flop x/b33/c -> Turn check
            let boards: [(&[&str], &[&str]); 2] = [
                (&["Qs", "8d", "4c", "6s"], &["QdJd", "AsTs", "9h7h", "KdTc", "8h7s"]),
                (&["Jd", "7c", "3s", "Ah"], &["Ac9c", "KhQd", "JdTd", "9s8s", "7h6h"]),
            ];
            let (b, hands) = rng.pick(&boards);
            let cbet = (0.33 * flop_pot as f64).round() as u32;
            (
                "T4:turn_ip_barrel_icm".to_string(),
                "BTN",
                (*rng.pick(hands)).to_string(),
                SpotStreet::Turn,
                b.iter().map(|s| (*s).to_string()).collect(),
                vec![
                    PostflopActionInput {
                        street: "flop".into(),
                        seat: Some("BB".into()),
                        action: "check".into(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "flop".into(),
                        seat: Some("BTN".into()),
                        action: "bet".into(),
                        amount_bb: None,
                        amount_chips: Some(cbet),
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "flop".into(),
                        seat: Some("BB".into()),
                        action: "call".into(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                    PostflopActionInput {
                        street: "turn".into(),
                        seat: Some("BB".into()),
                        action: "check".into(),
                        amount_bb: None,
                        amount_chips: None,
                        amount_pct_pot: None,
                    },
                ],
                0u32,
                vec!["Check".into(), "Bet(50%p)".into(), "Bet(100%p)".into(), "AllIn".into()],
            )
        }
    };

    let spot = SpotInput {
        preset: preset.to_string(),
        custom_payouts: None,
        table: TableSpec {
            stacks_bb: None,
            stacks: Some(stacks),
            level: Some(level),
            sb: Some(bl.sb),
            bb: Some(bl.bb),
            ante: Some(bl.ante),
            bb_ante: Some(0),
            fgs_depth: Some(1),
            allow_any_seat_limp: Some(false),
            ..TableSpec::default()
        },
        hero: HeroSpec {
            seat: hero_seat.to_string(),
            hand,
        },
        street,
        preflop_history: pf_hist,
        postflop: Some(PostflopSpec {
            board,
            history: pf_actions,
        }),
    };
    Ok((concept, spot, flop_pot, to_call, legal))
}

/// Fast structural preview of exact legal preflop actions without running CFR.
fn preview_preflop_legal_actions(spot_input: &SpotInput) -> Result<Vec<String>, String> {
    let canonical = CanonicalSpot::from_input(spot_input.clone())?;
    let mtt = canonical.build_mtt_spot(None, Some(0), Some(2));
    let n = mtt.num_players();
    let (_, mut live_bets) = mtt.posted_commits_and_live();
    let mut num_raises = 0u8;
    for step in &spot_input.preflop_history {
        let a = step.action.trim().to_ascii_lowercase();
        if a.starts_with("open") || a.starts_with("3b") || a.starts_with("4b") {
            num_raises += 1;
            if let Some(tb) = step.to_bb {
                let target = (tb * canonical.bb as f64).round() as u32;
                if let Some(last) = live_bets.last_mut() {
                    *last = (*last).max(target);
                }
            }
        }
    }
    let hero_s = canonical.stacks[canonical.hero_seat];
    let hero_bb = hero_s as f64 / canonical.bb as f64;
    let max_other = canonical
        .stacks
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != canonical.hero_seat)
        .map(|(_, &s)| s)
        .max()
        .unwrap_or(hero_s);
    let eff_bb = hero_s.min(max_other) as f64 / canonical.bb as f64;
    let mut out = vec!["Fold".to_string()];
    if num_raises == 0 {
        if canonical.hero_seat == n - 2 || canonical.allow_any_seat_limp {
            out.push("Call".to_string());
        }
        out.push(format_mtt_action(
            pokedr_agent::MttPreflopAction::Open((mtt.open_size_bb * canonical.bb as f32).round() as u32),
            canonical.bb,
        ));
        if eff_bb <= 18.0 || hero_s > canonical.stacks.iter().copied().min().unwrap_or(hero_s) {
            out.push(format!("AllIn({hero_bb:.1}BB)"));
        }
    } else {
        out.push("Call".to_string());
        if eff_bb >= 10.5 {
            let mult = if canonical.hero_seat == n - 1 || canonical.hero_seat == n - 2 {
                if eff_bb <= 18.0 { 2.5 } else { 2.9 }
            } else if eff_bb <= 18.0 {
                2.2
            } else {
                2.45
            };
            out.push(format!("ThreeBet({:.1}BB)", 2.0 * mult));
        }
        if eff_bb <= 35.0 {
            out.push(format!("AllIn({hero_bb:.1}BB)"));
        }
    }
    Ok(out)
}
