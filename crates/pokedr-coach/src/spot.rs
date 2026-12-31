use crate::preset::{PayoutPreset, blind_level};
use pokedr_agent::{
    HandClass169, HunlAction, MttPreflopAction, MttPreflopSpot, MttPreflopStopConfig,
    class169_from_cards, class169_index, class169_label,
};
use pokedr_core::{Board, Card, RakeConfig, Rank, Suit};
use serde::{Deserialize, Serialize};
use std::str::FromStr;
use std::time::Duration;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    Fast,
    #[default]
    Standard,
    Deep,
}

impl Precision {
    /// Safety upper bound on preflop CFR iterations (prefer [`Self::preflop_stop_config`]).
    pub fn preflop_iterations(self) -> u32 {
        match self {
            Self::Fast => 160,
            Self::Standard => 240,
            Self::Deep => 400,
        }
    }

    /// Convergence-based preflop stopping config: stop once exact total NashConv (`% of prize
    /// pool`) drops below the tier's target, with iteration and wall-clock safety upper bounds.
    pub fn preflop_stop_config(self) -> MttPreflopStopConfig {
        match self {
            Self::Fast => {
                MttPreflopStopConfig::until_converged(0.03, 160, Some(Duration::from_secs(15)))
            }
            Self::Standard => {
                MttPreflopStopConfig::until_converged(0.01, 240, Some(Duration::from_secs(45)))
            }
            Self::Deep => {
                MttPreflopStopConfig::until_converged(0.004, 400, Some(Duration::from_secs(120)))
            }
        }
    }

    pub fn preflop_max_allin(self) -> usize {
        match self {
            Self::Fast => 2,
            Self::Standard | Self::Deep => 3,
        }
    }

    /// Per-street `(flop, turn, river)` convergence target as a fraction of the street-start pot.
    pub fn postflop_target_pot_fracs(self) -> (f32, f32, f32) {
        match self {
            Self::Fast => (0.006, 0.005, 0.0015),
            Self::Standard => (0.003, 0.0025, 0.0005),
            Self::Deep => (0.0015, 0.001, 0.0002),
        }
    }

    /// Safety upper bound on `(flop, turn, river)` CFR iterations; solves stop earlier as soon as
    /// [`Self::postflop_target_pot_fracs`] or [`Self::postflop_budgets_ms`] is reached.
    pub fn postflop_fixed_iters(self) -> (u32, u32, u32) {
        match self {
            Self::Fast => (256, 256, 512),
            Self::Standard => (512, 512, 1024),
            Self::Deep => (1024, 1024, 2048),
        }
    }

    /// Safety upper bound on past-street belief replay iterations (stops earlier on convergence).
    pub fn postflop_replay_max_iters(self) -> u32 {
        match self {
            Self::Fast => 128,
            Self::Standard => 320,
            Self::Deep => 640,
        }
    }

    pub fn postflop_budgets_ms(self) -> (u64, u64, u64) {
        match self {
            Self::Fast => (2_000, 3_000, 1_500),
            Self::Standard => (8_000, 12_000, 4_000),
            Self::Deep => (25_000, 30_000, 10_000),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Standard => "standard",
            Self::Deep => "deep",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpotStreet {
    #[default]
    Preflop,
    Flop,
    Turn,
    River,
}

impl SpotStreet {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Preflop => "preflop",
            Self::Flop => "flop",
            Self::Turn => "turn",
            Self::River => "river",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TableSpec {
    /// Starting stacks in BB in preflop action order `[UTG.., CO, BTN, SB, BB]`.
    #[serde(default)]
    pub stacks_bb: Option<Vec<f64>>,
    /// Optional exact chip stacks in preflop action order (takes precedence if `stacks_bb` is None).
    #[serde(default)]
    pub stacks: Option<Vec<u32>>,
    #[serde(default)]
    pub level: Option<u8>,
    #[serde(default)]
    pub sb: Option<u32>,
    #[serde(default)]
    pub bb: Option<u32>,
    #[serde(default)]
    pub ante: Option<u32>,
    #[serde(default)]
    pub bb_ante: Option<u32>,
    /// Optional FGS depth (`0`, `1`, or `2`). Defaults to `1` when avg_bb <= 25 (non-ChipEV), else `0`.
    #[serde(default)]
    pub fgs_depth: Option<u8>,
    /// Enable non-SB limping in unopened pots (useful for high-ICM 10-20BB spots).
    #[serde(default)]
    pub allow_any_seat_limp: Option<bool>,
    /// Optional cash-game rake rate in `[0.0, 1.0)` (overrides preset default, e.g. `0.05` for 5%).
    #[serde(default)]
    pub rake_rate: Option<f32>,
    /// Optional cash-game rake cap in BB (overrides preset default, e.g. `4.0` for T4 Normal, `0.6` for T4 Expert).
    #[serde(default)]
    pub rake_cap_bb: Option<f32>,
    /// Optional "No Flop, No Drop" toggle (defaults to preset's `default_no_flop_no_drop`, usually `true`).
    #[serde(default)]
    pub no_flop_no_drop: Option<bool>,
    /// Optional explicit preflop open size in BB (e.g. `2.5` for 100BB cash; defaults to observed open or solver default).
    #[serde(default)]
    pub open_size_bb: Option<f32>,
    /// Optional max non-all-in players reaching the Flop (`2` = HU-only, `3` = 3-way multiway).
    /// Defaults to `3` automatically on `>= 3`-player tables when a `.pdrpf3w` model is loaded, else `2`.
    #[serde(default)]
    pub max_flop_players: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroSpec {
    /// Seat name (`"UTG"`, `"HJ"`, `"CO"`, `"BTN"`, `"SB"`, `"BB"`) or numeric index (`"0"`..`"5"`).
    pub seat: String,
    /// Exact 2-card hand (`"As5s"`) or preflop 169-class notation (`"A5s"`, `"KQo"`, `"88"`).
    pub hand: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreflopActionInput {
    #[serde(default)]
    pub seat: Option<String>,
    /// `"fold"`, `"check"`, `"call"`, `"limp"`, `"open"`, `"3bet"`, `"4bet"`, `"allin"`, `"jam"`.
    pub action: String,
    #[serde(default)]
    pub to_bb: Option<f64>,
    #[serde(default)]
    pub to_chips: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostflopActionInput {
    /// `"flop"`, `"turn"`, `"river"`.
    pub street: String,
    #[serde(default)]
    pub seat: Option<String>,
    /// `"check"`, `"call"`, `"fold"`, `"bet"`, `"raise"`, `"allin"`.
    pub action: String,
    #[serde(default)]
    pub amount_bb: Option<f64>,
    #[serde(default)]
    pub amount_chips: Option<u32>,
    #[serde(default)]
    pub amount_pct_pot: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostflopSpec {
    pub board: Vec<String>,
    #[serde(default)]
    pub history: Vec<PostflopActionInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotInput {
    #[serde(default = "default_preset_name")]
    pub preset: String,
    /// Optional custom signed RP payouts (overrides `preset` when provided).
    #[serde(default)]
    pub custom_payouts: Option<Vec<f64>>,
    pub table: TableSpec,
    pub hero: HeroSpec,
    #[serde(default)]
    pub street: SpotStreet,
    #[serde(default)]
    pub preflop_history: Vec<PreflopActionInput>,
    #[serde(default)]
    pub postflop: Option<PostflopSpec>,
}

fn default_preset_name() -> String {
    "legend_base".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublicSummary {
    pub players: usize,
    pub seat_names: Vec<String>,
    pub stacks_bb: Vec<f64>,
    pub bb: u32,
    pub sb: u32,
    pub ante: u32,
    pub pot_bb: f64,
    pub to_call_bb: f64,
    pub pot_odds_pct: Option<f64>,
    pub eff_bb: f64,
    pub avg_bb: f64,
    pub orbit_cost_bb: f64,
    pub hero_seat: String,
    pub hero_seat_index: usize,
    pub hero_stack_bb: f64,
    pub hero_stack_role: String,
}

#[derive(Debug, Clone)]
pub struct CanonicalSpot {
    pub spot_id: String,
    pub input: SpotInput,
    pub preset: PayoutPreset,
    pub stacks: Vec<u32>,
    pub sb: u32,
    pub bb: u32,
    pub ante: u32,
    pub bb_ante: u32,
    pub rake: RakeConfig,
    pub rake_cap_bb: f32,
    pub fgs_depth: u8,
    pub allow_any_seat_limp: bool,
    pub max_flop_players: Option<usize>,
    pub seat_names: Vec<String>,
    pub hero_seat: usize,
    pub hero_cards: (Card, Card),
    pub hero_class169: usize,
    pub board: Option<Board>,
    pub street: SpotStreet,
}

impl CanonicalSpot {
    pub fn from_input(input: SpotInput) -> Result<Self, String> {
        let preset = if let Some(ref custom) = input.custom_payouts {
            PayoutPreset::custom(custom.clone())?
        } else {
            PayoutPreset::from_name(&input.preset)?
        };

        let lvl = match input.table.level {
            Some(l) => Some(blind_level(l)?),
            None => None,
        };
        let bb = input
            .table
            .bb
            .or_else(|| lvl.map(|x| x.bb))
            .unwrap_or(200)
            .max(2);
        let sb = input
            .table
            .sb
            .or_else(|| lvl.map(|x| x.sb))
            .unwrap_or(bb / 2);
        let ante = input
            .table
            .ante
            .or_else(|| lvl.map(|x| x.ante))
            .unwrap_or_else(|| {
                if preset.default_ante_bb > 0.0 {
                    ((bb as f64 * preset.default_ante_bb).round() as u32).max(1)
                } else {
                    0
                }
            });
        let bb_ante = input.table.bb_ante.unwrap_or(0);

        let rake_rate = input.table.rake_rate.unwrap_or(preset.default_rake_rate);
        let rake_cap_bb = input
            .table
            .rake_cap_bb
            .unwrap_or(preset.default_rake_cap_bb);
        let no_flop_no_drop = input
            .table
            .no_flop_no_drop
            .unwrap_or(preset.default_no_flop_no_drop);
        let rake = if rake_rate > 0.0 && rake_cap_bb > 0.0 {
            RakeConfig::new(rake_rate, rake_cap_bb * bb as f32)?
                .with_no_flop_no_drop(no_flop_no_drop)
        } else if rake_rate > 0.0 && rake_cap_bb.is_infinite() {
            RakeConfig::new(rake_rate, f32::INFINITY)?.with_no_flop_no_drop(no_flop_no_drop)
        } else {
            RakeConfig::NONE
        };

        let stacks: Vec<u32> = if let Some(ref s_bb) = input.table.stacks_bb {
            s_bb.iter()
                .map(|&x| {
                    if !x.is_finite() || x <= 0.0 {
                        Err(format!("invalid stack_bb {x}"))
                    } else {
                        Ok((x * bb as f64).round().max(1.0) as u32)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?
        } else if let Some(ref s_ch) = input.table.stacks {
            if s_ch.iter().any(|&x| x == 0) {
                return Err("all table stacks must be > 0".to_string());
            }
            s_ch.clone()
        } else {
            return Err("either table.stacks_bb or table.stacks must be provided".to_string());
        };

        let n = stacks.len();
        if !(2..=9).contains(&n) {
            return Err(format!("solver supports 2..=9 players, got {n}"));
        }

        let avg_bb =
            (stacks.iter().map(|&s| s as f64).sum::<f64>() / n as f64) / bb as f64;
        let fgs_depth = input.table.fgs_depth.unwrap_or_else(|| {
            if !preset.is_chipev && avg_bb <= 25.0 {
                1
            } else {
                0
            }
        });
        let allow_any_seat_limp = input.table.allow_any_seat_limp.unwrap_or(false);
        let max_flop_players = match input.table.max_flop_players {
            Some(m) if !(2..=3).contains(&m) => {
                return Err(format!("table.max_flop_players must be 2 or 3, got {m}"));
            }
            other => other,
        };

        let seat_names = seat_names_for_n(n);
        let hero_seat = parse_seat_name(&input.hero.seat, &seat_names)?;

        let board = if let Some(ref pf) = input.postflop {
            let mut cards = Vec::with_capacity(pf.board.len());
            for cs in &pf.board {
                let c = Card::from_str(cs.trim())
                    .map_err(|e| format!("invalid board card {cs:?}: {e}"))?;
                cards.push(c);
            }
            if !cards.is_empty() {
                Some(Board::new(cards)?)
            } else {
                None
            }
        } else {
            None
        };

        let street = match (&board, input.street) {
            (Some(b), _) => match b.cards().len() {
                3 => SpotStreet::Flop,
                4 => SpotStreet::Turn,
                5 => SpotStreet::River,
                other => {
                    return Err(format!(
                        "postflop board must have 3, 4, or 5 cards, got {other}"
                    ));
                }
            },
            (None, SpotStreet::Preflop) => SpotStreet::Preflop,
            (None, s) => {
                return Err(format!(
                    "street is {:?} but postflop.board is missing",
                    s
                ));
            }
        };

        let hero_cards = parse_hero_hand(&input.hero.hand, board.as_ref())?;
        let hero_class169 = class169_from_cards(hero_cards.0, hero_cards.1);

        let mut spot = Self {
            spot_id: String::new(),
            input,
            preset,
            stacks,
            sb,
            bb,
            ante,
            bb_ante,
            rake,
            rake_cap_bb: if rake.is_raked() { rake_cap_bb } else { 0.0 },
            fgs_depth,
            allow_any_seat_limp,
            max_flop_players,
            seat_names,
            hero_seat,
            hero_cards,
            hero_class169,
            board,
            street,
        };
        spot.spot_id = spot.compute_spot_id();
        Ok(spot)
    }

    /// Resolve effective `max_flop_players` (`2` or `3`): explicit `TableSpec.max_flop_players`
    /// takes precedence (clamped to `2` on 2-player tables); otherwise automatically enables `3`
    /// on `>= 3`-player tables whenever a `.pdrpf3w` 3-way preflop model is loaded.
    pub fn resolved_max_flop_players(&self, has_3way_preflop_model: bool) -> usize {
        if self.stacks.len() < 3 {
            return 2;
        }
        match self.max_flop_players {
            Some(m) => m.clamp(2, 3),
            None => {
                if has_3way_preflop_model {
                    3
                } else {
                    2
                }
            }
        }
    }

    /// Count leading unopened folds in `preflop_history` that can be safely folded upfront via
    /// `MttPreflopSpot::initial_folded_seats` (deducting their individual ante into `dead_pot`),
    /// dramatically shrinking 5-max / 6-max trees for late-position and postflop spots.
    pub fn leading_prunable_folds(&self) -> usize {
        let n = self.stacks.len();
        // Keep at least 3 active seats on 3..=9-max tables so `MttPreflopSpot::postflop_order_index_for_spot`
        // preserves ring-table postflop order (`SB = OOP, BB = IP`) instead of flipping to 2-player HU
        // order (`BB = OOP, SB/BTN = IP`).
        let max_prune = if n >= 3 { n - 3 } else { 0 };
        let mut k = 0usize;
        for step in &self.input.preflop_history {
            if k >= max_prune {
                break;
            }
            let a = step.action.trim().to_ascii_lowercase();
            if a != "f" && !a.starts_with("fold") {
                break;
            }
            if let Some(ref seat_str) = step.seat {
                if let Ok(idx) = parse_seat_name(seat_str, &self.seat_names) {
                    if idx != k {
                        break;
                    }
                }
            }
            // Only prune if seat remains strictly alive after posting individual ante
            if self.stacks[k] <= self.ante {
                break;
            }
            k += 1;
        }
        k
    }

    pub fn build_mtt_spot(
        &self,
        preset_override: Option<&PayoutPreset>,
        fgs_override: Option<u8>,
        max_allin_override: Option<usize>,
    ) -> MttPreflopSpot {
        let mf = self.resolved_max_flop_players(false);
        self.build_mtt_spot_with_max_flop(preset_override, fgs_override, max_allin_override, mf)
    }

    pub fn build_mtt_spot_with_max_flop(
        &self,
        preset_override: Option<&PayoutPreset>,
        fgs_override: Option<u8>,
        max_allin_override: Option<usize>,
        max_flop_players: usize,
    ) -> MttPreflopSpot {
        // Normalize all preflop chip units to `PREFLOP_NORM_BB = 1000` (0.001 BB resolution),
        // eliminating integer rounding and ULP drift across arbitrary blind units (e.g. `bb=100`,
        // `$0.50/$1` `bb=200`, tournament `bb=560/2000`) while maximizing preflop tree cache hits.
        const PREFLOP_NORM_BB: u32 = 1000;
        let scale = PREFLOP_NORM_BB as f64 / self.bb.max(1) as f64;
        let scale_u32 = |chips: u32| -> u32 { (chips as f64 * scale).round() as u32 };
        let norm_sb = if self.sb > 0 { scale_u32(self.sb).max(1) } else { 0 };
        let norm_ante = if self.ante > 0 { scale_u32(self.ante).max(1) } else { 0 };
        let norm_bb_ante = if self.bb_ante > 0 { scale_u32(self.bb_ante).max(1) } else { 0 };

        let p = preset_override.unwrap_or(&self.preset);
        let fgs = fgs_override.unwrap_or(self.fgs_depth);
        let payouts = p.solver_payouts_for(self.stacks.len());
        let k = self.leading_prunable_folds();
        let mut stacks: Vec<u32> = self
            .stacks
            .iter()
            .map(|&s| scale_u32(s).max(1))
            .collect();
        let mut dead_pot = 0u32;
        for s in stacks.iter_mut().take(k) {
            let ia = norm_ante.min(*s);
            *s -= ia;
            dead_pot += ia;
        }
        let mut spot = MttPreflopSpot::new(
            stacks,
            norm_sb,
            PREFLOP_NORM_BB,
            norm_ante,
            norm_bb_ante,
            payouts,
        )
        .with_fgs_depth(fgs)
        .with_stack_adaptive_3bet(true)
        .with_allow_any_seat_limp(self.allow_any_seat_limp);
        // Adapt open size to explicit TableSpec override or observed preflop open in history (e.g. 2.5BB T4/Cash).
        let inferred_open_bb = self.input.table.open_size_bb.or_else(|| {
            for step in &self.input.preflop_history {
                let a = step.action.trim().to_ascii_lowercase();
                if a.starts_with("open") || a == "raise" {
                    let sz = step
                        .to_bb
                        .or_else(|| step.to_chips.map(|c| c as f64 / self.bb as f64));
                    if let Some(v) = sz {
                        if (2.0..=4.5).contains(&v) {
                            return Some(v as f32);
                        }
                    }
                    break;
                }
            }
            None
        });
        if let Some(open_bb) = inferred_open_bb {
            if open_bb.is_finite() && (2.0..=4.5).contains(&open_bb) {
                spot.open_size_bb = open_bb;
            }
        } else if matches!(p.name.as_str(), "t4_normal" | "t4_expert") {
            spot.open_size_bb = 2.5;
        }
        // High-rake NFND cash formats (T4 Normal / Expert) play raise-or-fold from SB unless a limp
        // actually occurred in preflop_history.
        if matches!(p.name.as_str(), "t4_normal" | "t4_expert") && !self.allow_any_seat_limp {
            let mut saw_raise = false;
            let mut has_unopened_limp = false;
            for st in &self.input.preflop_history {
                let a = st.action.trim().to_ascii_lowercase();
                if a == "limp" || (!saw_raise && (a == "call" || a == "c")) {
                    has_unopened_limp = true;
                    break;
                }
                if a.starts_with("open")
                    || a == "raise"
                    || a.starts_with("3bet")
                    || a.starts_with("4bet")
                    || a.contains("allin")
                {
                    saw_raise = true;
                }
            }
            if !has_unopened_limp {
                spot.allow_sb_limp = false;
            }
        }
        // Apply rake unless an explicit unraked preset override was requested.
        let effective_rake = if let Some(ov) = preset_override {
            if ov.default_rake_rate > 0.0 && ov.default_rake_cap_bb > 0.0 {
                RakeConfig::new(
                    ov.default_rake_rate,
                    ov.default_rake_cap_bb * PREFLOP_NORM_BB as f32,
                )
                .unwrap_or(RakeConfig::NONE)
                .with_no_flop_no_drop(ov.default_no_flop_no_drop)
            } else {
                RakeConfig::NONE
            }
        } else if self.rake.is_raked() {
            let norm_cap = if self.rake_cap_bb.is_infinite() {
                f32::INFINITY
            } else if self.rake_cap_bb > 0.0 {
                self.rake_cap_bb * PREFLOP_NORM_BB as f32
            } else {
                (self.rake.cap as f64 * scale) as f32
            };
            RakeConfig::new(self.rake.rate, norm_cap)
                .unwrap_or(RakeConfig::NONE)
                .with_no_flop_no_drop(self.rake.no_flop_no_drop)
        } else {
            RakeConfig::NONE
        };
        spot.rake = effective_rake;
        spot.initial_folded_seats = k;
        spot.dead_pot = dead_pot;
        let mf = if self.stacks.len() < 3 {
            2
        } else {
            max_flop_players.clamp(2, 3)
        };
        spot.max_flop_players = mf;
        if let Some(ma) = max_allin_override {
            spot.max_allin_players = ma.clamp(2, 3).max(mf);
        } else {
            spot.max_allin_players = spot.max_allin_players.max(mf);
        }
        spot
    }

    pub fn hero_stack_role(&self) -> &'static str {
        let hs = self.stacks[self.hero_seat];
        let max_s = self.stacks.iter().copied().max().unwrap_or(hs);
        let min_s = self.stacks.iter().copied().min().unwrap_or(hs);
        if max_s.saturating_sub(min_s) as f64 <= 0.12 * max_s.max(1) as f64 {
            return "even";
        }
        let max_other = self
            .stacks
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != self.hero_seat)
            .map(|(_, &s)| s)
            .max()
            .unwrap_or(hs);
        let min_other = self
            .stacks
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != self.hero_seat)
            .map(|(_, &s)| s)
            .min()
            .unwrap_or(hs);
        if hs > max_other {
            "cl"
        } else if hs < min_other {
            "short"
        } else if (hs as f64) >= 1.15 * (self.avg_stack() as f64) {
            "covering"
        } else if (hs as f64) <= 0.85 * (self.avg_stack() as f64) {
            "covered"
        } else {
            "mid"
        }
    }

    pub fn avg_stack(&self) -> f64 {
        self.stacks.iter().map(|&s| s as f64).sum::<f64>() / self.stacks.len().max(1) as f64
    }

    pub fn public_summary(&self, pot_chips: u32, to_call_chips: u32) -> PublicSummary {
        let bb_f = self.bb as f64;
        let stacks_bb: Vec<f64> = self
            .stacks
            .iter()
            .map(|&s| ((s as f64 / bb_f) * 10.0).round() / 10.0)
            .collect();
        let hero_s = self.stacks[self.hero_seat];
        let max_other = self
            .stacks
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != self.hero_seat)
            .map(|(_, &s)| s)
            .max()
            .unwrap_or(hero_s);
        let eff_bb = ((hero_s.min(max_other) as f64 / bb_f) * 10.0).round() / 10.0;
        let avg_bb = ((self.avg_stack() / bb_f) * 10.0).round() / 10.0;
        let pot_bb = ((pot_chips as f64 / bb_f) * 100.0).round() / 100.0;
        let to_call_bb = ((to_call_chips as f64 / bb_f) * 100.0).round() / 100.0;
        let pot_odds_pct = if to_call_chips > 0 {
            let pct = 100.0 * to_call_chips as f64 / (pot_chips as f64 + to_call_chips as f64);
            Some((pct * 10.0).round() / 10.0)
        } else {
            None
        };
        let orbit_cost_bb =
            ((self.sb + self.bb + self.ante * self.stacks.len() as u32 + self.bb_ante) as f64
                / bb_f
                * 100.0)
                .round()
                / 100.0;
        PublicSummary {
            players: self.stacks.len(),
            seat_names: self.seat_names.clone(),
            stacks_bb,
            bb: self.bb,
            sb: self.sb,
            ante: self.ante,
            pot_bb,
            to_call_bb,
            pot_odds_pct,
            eff_bb,
            avg_bb,
            orbit_cost_bb,
            hero_seat: self.seat_names[self.hero_seat].clone(),
            hero_seat_index: self.hero_seat,
            hero_stack_bb: ((hero_s as f64 / bb_f) * 10.0).round() / 10.0,
            hero_stack_role: self.hero_stack_role().to_string(),
        }
    }

    pub fn compute_spot_id(&self) -> String {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&mut h, self.preset.name.as_bytes());
        for &p in &self.preset.solver_payouts {
            mix(&mut h, &p.to_bits().to_le_bytes());
        }
        for &s in &self.stacks {
            mix(&mut h, &s.to_le_bytes());
        }
        mix(&mut h, &self.sb.to_le_bytes());
        mix(&mut h, &self.bb.to_le_bytes());
        mix(&mut h, &self.ante.to_le_bytes());
        mix(&mut h, &self.bb_ante.to_le_bytes());
        mix(&mut h, &self.rake.rate.to_bits().to_le_bytes());
        mix(&mut h, &self.rake.cap.to_bits().to_le_bytes());
        mix(&mut h, &[self.rake.no_flop_no_drop as u8]);
        mix(
            &mut h,
            &[
                self.fgs_depth,
                self.allow_any_seat_limp as u8,
                self.max_flop_players.unwrap_or(0) as u8,
                self.hero_seat as u8,
            ],
        );
        mix(&mut h, &[self.hero_cards.0.index() as u8, self.hero_cards.1.index() as u8]);
        mix(&mut h, self.street.as_str().as_bytes());
        if let Ok(s) = serde_json::to_string(&self.input.preflop_history) {
            mix(&mut h, s.as_bytes());
        }
        if let Some(ref pf) = self.input.postflop {
            if let Ok(s) = serde_json::to_string(pf) {
                mix(&mut h, s.as_bytes());
            }
        }
        format!("sp_{h:016x}")
    }
}

pub fn seat_names_for_n(n: usize) -> Vec<String> {
    match n {
        2 => vec!["SB", "BB"],
        3 => vec!["BTN", "SB", "BB"],
        4 => vec!["CO", "BTN", "SB", "BB"],
        5 => vec!["HJ", "CO", "BTN", "SB", "BB"],
        6 => vec!["UTG", "HJ", "CO", "BTN", "SB", "BB"],
        7 => vec!["UTG", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
        8 => vec!["UTG", "UTG+1", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
        9 => vec!["UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
        _ => (0..n).map(|_| "S").collect(),
    }
    .into_iter()
    .map(str::to_string)
    .collect()
}

pub fn parse_seat_name(raw: &str, seat_names: &[String]) -> Result<usize, String> {
    let trimmed = raw.trim();
    if let Ok(idx) = trimmed.parse::<usize>() {
        if idx < seat_names.len() {
            return Ok(idx);
        }
    }
    let up = trimmed.to_ascii_uppercase();
    if let Some(pos) = seat_names.iter().position(|s| s.eq_ignore_ascii_case(&up)) {
        return Ok(pos);
    }
    // Accept common aliases: BU/D/DEALER -> BTN (or SB in 2-handed HU), LJ/MP -> HJ in 6-max, EP -> UTG
    let norm = match up.as_str() {
        "BU" | "D" | "DEALER" | "BTN" => {
            if seat_names.len() == 2 {
                "SB"
            } else {
                "BTN"
            }
        }
        "LJ" | "MP" | "MP1" => "HJ",
        "EP" | "EP1" => "UTG",
        other => other,
    };
    seat_names
        .iter()
        .position(|s| s.eq_ignore_ascii_case(norm))
        .ok_or_else(|| {
            format!(
                "unknown seat {raw:?} for {}-handed table (valid: {:?})",
                seat_names.len(),
                seat_names
            )
        })
}

pub fn parse_hero_hand(raw: &str, board: Option<&Board>) -> Result<(Card, Card), String> {
    let s = raw.trim().replace(' ', "");
    if s.len() == 4 {
        let c1 = Card::from_str(&s[0..2]).map_err(|e| format!("invalid card 1 in {raw:?}: {e}"))?;
        let c2 = Card::from_str(&s[2..4]).map_err(|e| format!("invalid card 2 in {raw:?}: {e}"))?;
        if c1 == c2 {
            return Err(format!("duplicate cards in hand {raw:?}"));
        }
        if let Some(b) = board {
            if b.contains(c1) || b.contains(c2) {
                return Err(format!("hero hand {raw:?} collides with board {b}"));
            }
        }
        return Ok((c1, c2));
    }
    // Preflop 169-class notation: "AA", "AKs", "AKo", "T9s", "55"
    let chars: Vec<char> = s.chars().collect();
    if chars.len() == 2 || chars.len() == 3 {
        let r1 = parse_rank_char(chars[0])?;
        let r2 = parse_rank_char(chars[1])?;
        let suited = match chars.get(2) {
            None => {
                if r1 != r2 {
                    return Err(format!(
                        "non-pair class {raw:?} must specify 's' or 'o' (e.g. A5s, A5o)"
                    ));
                }
                false
            }
            Some(&'s') | Some(&'S') => {
                if r1 == r2 {
                    return Err(format!("pocket pair {raw:?} cannot be suited"));
                }
                true
            }
            Some(&'o') | Some(&'O') => false,
            Some(other) => {
                return Err(format!("invalid suitedness suffix {other:?} in {raw:?}"));
            }
        };
        let suits = Suit::all();
        for &s1 in &suits {
            for &s2 in &suits {
                if suited && s1 != s2 {
                    continue;
                }
                if !suited && s1 == s2 {
                    continue;
                }
                let c1 = Card { rank: r1, suit: s1 };
                let c2 = Card { rank: r2, suit: s2 };
                if c1 == c2 {
                    continue;
                }
                if board.is_some_and(|b| b.contains(c1) || b.contains(c2)) {
                    continue;
                }
                return Ok((c1, c2));
            }
        }
        return Err(format!("no non-colliding combo available for {raw:?}"));
    }
    Err(format!(
        "invalid hero hand {raw:?} (expected 4-char cards like 'As5s' or class like 'A5s')"
    ))
}

fn parse_rank_char(ch: char) -> Result<Rank, String> {
    let idx = match ch.to_ascii_uppercase() {
        '2' => 0,
        '3' => 1,
        '4' => 2,
        '5' => 3,
        '6' => 4,
        '7' => 5,
        '8' => 6,
        '9' => 7,
        'T' => 8,
        'J' => 9,
        'Q' => 10,
        'K' => 11,
        'A' => 12,
        other => return Err(format!("invalid rank char {other:?}")),
    };
    Ok(Rank::all()[idx])
}

pub fn parse_class169_label(raw: &str) -> Result<usize, String> {
    let (c1, c2) = parse_hero_hand(raw, None)?;
    Ok(class169_from_cards(c1, c2))
}

pub fn format_mtt_action(act: MttPreflopAction, bb: u32) -> String {
    let bb_f = bb.max(1) as f64;
    match act {
        MttPreflopAction::Fold => "Fold".to_string(),
        MttPreflopAction::Check => "Check".to_string(),
        MttPreflopAction::Call => "Call".to_string(),
        MttPreflopAction::Open(to) => format!("Open({:.1}BB)", to as f64 / bb_f),
        MttPreflopAction::ThreeBet(to) => format!("ThreeBet({:.1}BB)", to as f64 / bb_f),
        MttPreflopAction::FourBet(to) => format!("FourBet({:.1}BB)", to as f64 / bb_f),
        MttPreflopAction::AllIn(to) => format!("AllIn({:.1}BB)", to as f64 / bb_f),
    }
}

pub fn match_preflop_action_str(
    raw: &str,
    actions: &[MttPreflopAction],
    bb: u32,
) -> Option<usize> {
    let s = raw.trim().to_ascii_lowercase();
    // Exact formatted match or short_tag match first
    for (i, &a) in actions.iter().enumerate() {
        if format_mtt_action(a, bb).to_ascii_lowercase() == s
            || a.short_tag().to_ascii_lowercase() == s
        {
            return Some(i);
        }
    }
    if s == "f" || s.starts_with("fold") {
        return actions.iter().position(|a| matches!(a, MttPreflopAction::Fold));
    }
    if s == "k" || s == "x" || s.starts_with("check") {
        return actions.iter().position(|a| matches!(a, MttPreflopAction::Check));
    }
    if s == "c" || s.starts_with("call") || s.starts_with("limp") || s.starts_with("flat") {
        if let Some(i) = actions.iter().position(|a| matches!(a, MttPreflopAction::Call)) {
            return Some(i);
        }
        // Short-stack all-in call is represented as `AllIn(_)` in `MttPreflopAction`.
        if s == "c" || s.starts_with("call") {
            return actions.iter().position(|a| matches!(a, MttPreflopAction::AllIn(_)));
        }
        return None;
    }
    if s.contains("allin")
        || s.contains("all-in")
        || s.contains("all_in")
        || s.contains("shove")
        || s.contains("jam")
        || s.contains("push")
        || s.starts_with('a')
    {
        return actions.iter().position(|a| matches!(a, MttPreflopAction::AllIn(_)));
    }
    if s.starts_with("open") || s.starts_with("min") || s.starts_with("raise") || s.starts_with('o') {
        if let Some(i) = actions.iter().position(|a| matches!(a, MttPreflopAction::Open(_))) {
            return Some(i);
        }
        if s.starts_with("raise") {
            if let Some(i) = actions
                .iter()
                .position(|a| matches!(a, MttPreflopAction::ThreeBet(_)))
                .or_else(|| actions.iter().position(|a| matches!(a, MttPreflopAction::FourBet(_))))
                .or_else(|| actions.iter().position(|a| matches!(a, MttPreflopAction::AllIn(_))))
            {
                return Some(i);
            }
        }
    }
    if s.starts_with("3b") || s.starts_with("three") {
        if let Some(i) = actions
            .iter()
            .position(|a| matches!(a, MttPreflopAction::ThreeBet(_)))
            .or_else(|| actions.iter().position(|a| matches!(a, MttPreflopAction::AllIn(_))))
        {
            return Some(i);
        }
    }
    if s.starts_with("4b") || s.starts_with("four") {
        if let Some(i) = actions
            .iter()
            .position(|a| matches!(a, MttPreflopAction::FourBet(_)))
            .or_else(|| actions.iter().position(|a| matches!(a, MttPreflopAction::AllIn(_))))
        {
            return Some(i);
        }
    }
    // Numeric fallback: match nearest raise target in BB
    let num_str: String = s
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if let Ok(val) = num_str.parse::<f64>() {
        let target_chips = if val <= 200.0 {
            (val * bb as f64).round() as u32
        } else {
            val.round() as u32
        };
        let mut best: Option<(usize, u32)> = None;
        for (i, &a) in actions.iter().enumerate() {
            let to = match a {
                MttPreflopAction::Open(t)
                | MttPreflopAction::ThreeBet(t)
                | MttPreflopAction::FourBet(t)
                | MttPreflopAction::AllIn(t) => t,
                _ => continue,
            };
            let diff = to.abs_diff(target_chips);
            if best.is_none_or(|(_, bd)| diff < bd) {
                best = Some((i, diff));
            }
        }
        return best.map(|(i, _)| i);
    }
    None
}

pub fn format_postflop_action(act: HunlAction, bb: u32, pot: u32, to_call: u32, max_to: u32) -> String {
    let bb_f = bb.max(1) as f64;
    match act {
        HunlAction::Fold => "Fold".to_string(),
        HunlAction::Check => "Check".to_string(),
        HunlAction::Call => "Call".to_string(),
        HunlAction::BetTo(to) => {
            if to >= max_to && max_to > 0 {
                format!("AllIn({:.1}BB)", to as f64 / bb_f)
            } else if to_call == 0 {
                let pct = if pot > 0 {
                    (100.0 * to as f64 / pot as f64).round() as u32
                } else {
                    0
                };
                format!("Bet({pct}%p / {:.1}BB)", to as f64 / bb_f)
            } else {
                format!("RaiseTo({:.1}BB)", to as f64 / bb_f)
            }
        }
    }
}

pub fn match_postflop_action_str(
    raw: &str,
    actions: &[HunlAction],
    bb: u32,
    pot: u32,
    to_call: u32,
    max_to: u32,
) -> Option<usize> {
    let s = raw.trim().to_ascii_lowercase();
    for (i, &a) in actions.iter().enumerate() {
        if format_postflop_action(a, bb, pot, to_call, max_to).to_ascii_lowercase() == s
            || a.to_slumbot_incr().to_ascii_lowercase() == s
        {
            return Some(i);
        }
    }
    if s == "f" || s.starts_with("fold") {
        return actions.iter().position(|a| matches!(a, HunlAction::Fold));
    }
    if s == "k" || s == "x" || s.starts_with("check") {
        return actions.iter().position(|a| matches!(a, HunlAction::Check));
    }
    if s == "c" || s.starts_with("call") {
        return actions.iter().position(|a| matches!(a, HunlAction::Call));
    }
    if s.contains("allin") || s.contains("all-in") || s.contains("jam") || s.contains("shove") {
        return actions
            .iter()
            .enumerate()
            .filter_map(|(i, a)| match a {
                HunlAction::BetTo(t) => Some((i, *t)),
                _ => None,
            })
            .max_by_key(|&(_, t)| t)
            .map(|(i, _)| i);
    }
    // Parse numeric bet size (% pot or BB or chips)
    let is_pct = s.contains('%') || s.ends_with('p');
    let num_str: String = s
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if let Ok(val) = num_str.parse::<f64>() {
        let target_chips = if is_pct {
            let frac = if val > 5.0 { val / 100.0 } else { val };
            (frac * pot as f64).round() as u32
        } else if s.contains("bb") || val <= 200.0 {
            (val * bb as f64).round() as u32
        } else {
            val.round() as u32
        };
        let mut best: Option<(usize, u32)> = None;
        for (i, &a) in actions.iter().enumerate() {
            if let HunlAction::BetTo(t) = a {
                let diff = t.abs_diff(target_chips);
                if best.is_none_or(|(_, bd)| diff < bd) {
                    best = Some((i, diff));
                }
            }
        }
        return best.map(|(i, _)| i);
    }
    // Generic "bet" / "raise" fallback -> first BetTo action
    if s.starts_with("bet") || s.starts_with("raise") || s.starts_with('b') {
        return actions.iter().position(|a| matches!(a, HunlAction::BetTo(_)));
    }
    None
}

/// Return adjacent 169-hand classes around `class_idx` (e.g., for `A5s`: `A6s`, `A4s`, `A3s`, `A5o`, `K5s`).
pub fn neighbor_classes_169(class_idx: usize) -> Vec<usize> {
    let hc = pokedr_agent::class169_from_index(class_idx);
    let mut out = Vec::new();
    let mut push_unique = |cand: HandClass169| {
        let idx = class169_index(cand);
        if idx != class_idx && !out.contains(&idx) {
            out.push(idx);
        }
    };
    if hc.is_pair() {
        for delta in [1i8, -1, 2, -2] {
            let r = hc.high as i8 + delta;
            if (0..=12).contains(&r) {
                push_unique(HandClass169 { high: r as u8, low: r as u8, suited: false });
            }
        }
        // Comparable broadway/ace
        if hc.high >= 5 && hc.high < 12 {
            push_unique(HandClass169 { high: 12, low: hc.high, suited: true });
        }
    } else {
        // Adjacent kicker (same high, same suitedness)
        for delta in [1i8, -1, 2, -2] {
            let nl = hc.low as i8 + delta;
            if nl >= 0 && (nl as u8) < hc.high {
                push_unique(HandClass169 { high: hc.high, low: nl as u8, suited: hc.suited });
            }
        }
        // Opposite suitedness
        push_unique(HandClass169 { high: hc.high, low: hc.low, suited: !hc.suited });
        // Adjacent high rank
        for delta in [1i8, -1] {
            let nh = hc.high as i8 + delta;
            if nh <= 12 && nh > hc.low as i8 {
                push_unique(HandClass169 { high: nh as u8, low: hc.low, suited: hc.suited });
            }
        }
    }
    let _ = class169_label(class_idx);
    out.truncate(6);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hand_classes_and_exact_cards() {
        let (c1, c2) = parse_hero_hand("A5s", None).unwrap();
        assert_eq!(class169_label(class169_from_cards(c1, c2)), "A5s");
        let board = Board::from_str("AsKd7c").unwrap();
        let (a, b) = parse_hero_hand("A5s", Some(&board)).unwrap();
        assert!(!board.contains(a) && !board.contains(b));
        assert_eq!(class169_label(class169_from_cards(a, b)), "A5s");
    }

    #[test]
    fn neighbor_classes_sensible_for_a5s() {
        let a5s = parse_class169_label("A5s").unwrap();
        let nbrs: Vec<String> = neighbor_classes_169(a5s)
            .into_iter()
            .map(class169_label)
            .collect();
        assert!(nbrs.contains(&"A6s".to_string()));
        assert!(nbrs.contains(&"A4s".to_string()));
        assert!(nbrs.contains(&"A5o".to_string()));
    }

    #[test]
    fn sixmax_sb_vs_bb_pruning_preserves_ring_postflop_order_and_t4_defaults() {
        let make_spot = |history: Vec<PreflopActionInput>| {
            CanonicalSpot::from_input(SpotInput {
                preset: "t4_normal".to_string(),
                custom_payouts: None,
                table: TableSpec {
                    stacks_bb: Some(vec![100.0; 6]),
                    stacks: None,
                    level: None,
                    sb: Some(50),
                    bb: Some(100),
                    ante: Some(0),
                    bb_ante: Some(0),
                    fgs_depth: None,
                    allow_any_seat_limp: None,
                    rake_rate: None,
                    rake_cap_bb: None,
                    no_flop_no_drop: None,
                    open_size_bb: None,
                    max_flop_players: None,
                },
                hero: HeroSpec {
                    seat: "SB".to_string(),
                    hand: "AsKd".to_string(),
                },
                street: SpotStreet::Preflop,
                preflop_history: history,
                postflop: None,
            })
            .unwrap()
        };

        let folds = ["UTG", "HJ", "CO", "BTN"]
            .into_iter()
            .map(|s| PreflopActionInput {
                seat: Some(s.to_string()),
                action: "fold".to_string(),
                to_bb: None,
                to_chips: None,
            })
            .collect::<Vec<_>>();
        let canonical = make_spot(folds);
        assert_eq!(canonical.leading_prunable_folds(), 3);
        let mtt = canonical.build_mtt_spot(None, None, Some(2));
        assert_eq!(mtt.initial_folded_seats, 3);
        // SB (seat 4) must remain OOP (0) and BB (seat 5) IP (1), NOT HU-inverted!
        assert_eq!(mtt.postflop_order_index_for_spot(mtt.sb_seat()), 0);
        assert_eq!(mtt.postflop_order_index_for_spot(mtt.bb_seat()), 1);
        assert!(!mtt.allow_sb_limp);
        assert!((mtt.open_size_bb - 2.5).abs() < 1e-6);

        // If an explicit SB limp appears in history, allow_sb_limp stays enabled.
        let mut with_limp = ["UTG", "HJ", "CO", "BTN"]
            .into_iter()
            .map(|s| PreflopActionInput {
                seat: Some(s.to_string()),
                action: "fold".to_string(),
                to_bb: None,
                to_chips: None,
            })
            .collect::<Vec<_>>();
        with_limp.push(PreflopActionInput {
            seat: Some("SB".to_string()),
            action: "limp".to_string(),
            to_bb: None,
            to_chips: None,
        });
        let limped = make_spot(with_limp);
        assert!(limped.build_mtt_spot(None, None, Some(2)).allow_sb_limp);
    }

    #[test]
    fn build_mtt_spot_is_invariant_to_chip_unit_scale() {
        let mk = |bb: u32| {
            CanonicalSpot::from_input(SpotInput {
                preset: "t4_normal".to_string(),
                custom_payouts: None,
                table: TableSpec {
                    stacks_bb: None,
                    stacks: Some(vec![100 * bb; 6]),
                    level: None,
                    sb: Some(bb / 2),
                    bb: Some(bb),
                    ante: Some(0),
                    bb_ante: Some(0),
                    fgs_depth: None,
                    allow_any_seat_limp: None,
                    rake_rate: None,
                    rake_cap_bb: None,
                    no_flop_no_drop: None,
                    open_size_bb: Some(2.5),
                    max_flop_players: None,
                },
                hero: HeroSpec {
                    seat: "UTG".to_string(),
                    hand: "ThAh".to_string(),
                },
                street: SpotStreet::Preflop,
                preflop_history: vec![],
                postflop: None,
            })
            .unwrap()
            .build_mtt_spot(None, None, Some(2))
        };
        let s100 = mk(100);
        let s200 = mk(200);
        let s560 = mk(560);
        assert_eq!(s100.big_blind, 1000);
        assert_eq!(s100.stacks, s200.stacks);
        assert_eq!(s100.stacks, s560.stacks);
        assert_eq!(s100.small_blind, s200.small_blind);
        assert_eq!(s100.small_blind, s560.small_blind);
        assert_eq!(s100.big_blind, s200.big_blind);
        assert_eq!(s100.big_blind, s560.big_blind);
        assert_eq!(s100.rake, s200.rake);
        assert_eq!(s100.rake, s560.rake);
    }
}
