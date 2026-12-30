use pokedr_agent::fgs::tournament_equities;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindLevel {
    pub level: u8,
    pub sb: u32,
    pub bb: u32,
    pub ante: u32,
}

/// Official Poker Chase Legend Match / Rank Match blind schedule (Lv1..Lv16, 25% BB individual ante).
pub const POKER_CHASE_BLINDS: [BlindLevel; 16] = [
    BlindLevel { level: 1,  sb: 100,   bb: 200,   ante: 50 },
    BlindLevel { level: 2,  sb: 140,   bb: 280,   ante: 70 },
    BlindLevel { level: 3,  sb: 200,   bb: 400,   ante: 100 },
    BlindLevel { level: 4,  sb: 280,   bb: 560,   ante: 140 },
    BlindLevel { level: 5,  sb: 390,   bb: 780,   ante: 200 },
    BlindLevel { level: 6,  sb: 550,   bb: 1100,  ante: 280 },
    BlindLevel { level: 7,  sb: 820,   bb: 1640,  ante: 410 },
    BlindLevel { level: 8,  sb: 1250,  bb: 2500,  ante: 630 },
    BlindLevel { level: 9,  sb: 1900,  bb: 3800,  ante: 950 },
    BlindLevel { level: 10, sb: 2850,  bb: 5700,  ante: 1400 },
    BlindLevel { level: 11, sb: 4300,  bb: 8600,  ante: 2200 },
    BlindLevel { level: 12, sb: 6500,  bb: 13000, ante: 3200 },
    BlindLevel { level: 13, sb: 9800,  bb: 19600, ante: 4900 },
    BlindLevel { level: 14, sb: 14750, bb: 29500, ante: 7400 },
    BlindLevel { level: 15, sb: 22150, bb: 44300, ante: 11000 },
    BlindLevel { level: 16, sb: 30000, bb: 60000, ante: 15000 },
];

pub const LEGEND_STARTING_CHIPS: u32 = 20_000;
pub const LEGEND_TOTAL_CHIPS: u32 = 120_000;

pub fn blind_level(level: u8) -> Result<BlindLevel, String> {
    if !(1..=16).contains(&level) {
        return Err(format!("Poker Chase blind level must be 1..=16, got {level}"));
    }
    Ok(POKER_CHASE_BLINDS[(level - 1) as usize])
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PayoutPreset {
    pub name: String,
    /// Raw signed rank-point payouts for 1st..Nth (e.g. `[+35, +21, +7, -7, -21, -35]`).
    pub raw_rp_payouts: Vec<f64>,
    /// Exact affine-shifted non-negative payouts passed to ICM/FGS solvers (`raw - min`).
    pub solver_payouts: Vec<f64>,
    /// Additive offset added back to solver utility to recover signed RP (`rp = u + rp_offset`).
    pub rp_offset: f64,
    pub is_chipev: bool,
}

impl PayoutPreset {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "legend_base" | "base" | "poker_chase_base" => Ok(Self::legend_base()),
            "legend_season" | "season" | "poker_chase_season" => Ok(Self::legend_season()),
            "chipev" | "cev" => Ok(Self::chipev()),
            other => Err(format!(
                "unknown preset {other:?} (expected legend_base, legend_season, or chipev)"
            )),
        }
    }

    pub fn legend_base() -> Self {
        Self {
            name: "legend_base".to_string(),
            raw_rp_payouts: vec![35.0, 21.0, 7.0, -7.0, -21.0, -35.0],
            solver_payouts: vec![70.0, 56.0, 42.0, 28.0, 14.0, 0.0],
            rp_offset: -35.0,
            is_chipev: false,
        }
    }

    pub fn legend_season() -> Self {
        Self {
            name: "legend_season".to_string(),
            raw_rp_payouts: vec![40.0, 15.0, 3.0, 0.0, -18.0, -40.0],
            solver_payouts: vec![80.0, 55.0, 43.0, 40.0, 22.0, 0.0],
            rp_offset: -40.0,
            is_chipev: false,
        }
    }

    pub fn chipev() -> Self {
        Self {
            name: "chipev".to_string(),
            raw_rp_payouts: vec![1.0],
            solver_payouts: vec![1.0],
            rp_offset: 0.0,
            is_chipev: true,
        }
    }

    pub fn custom(raw_rp_payouts: Vec<f64>) -> Result<Self, String> {
        if raw_rp_payouts.is_empty() {
            return Err("custom payouts cannot be empty".to_string());
        }
        let min_p = raw_rp_payouts
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let shift = if min_p < 0.0 { -min_p } else { 0.0 };
        let solver_payouts: Vec<f64> = raw_rp_payouts.iter().map(|&p| p + shift).collect();
        Ok(Self {
            name: "custom".to_string(),
            raw_rp_payouts,
            solver_payouts,
            rp_offset: -shift,
            is_chipev: false,
        })
    }

    /// Active payouts slice for `n_players` surviving seats (places `1..=n_players`).
    pub fn solver_payouts_for(&self, n_players: usize) -> Vec<f64> {
        if self.is_chipev {
            vec![1.0]
        } else {
            self.solver_payouts
                .iter()
                .copied()
                .take(n_players.max(1))
                .collect()
        }
    }

    /// Convert preflop solver utility `u` (in `solver_payouts` coordinates) to signed RP (`pt`).
    pub fn preflop_u_to_rp(&self, u: f64) -> f64 {
        u + self.rp_offset
    }

    /// Convert postflop `IcmConfig`-scaled EV to signed RP (`pt`).
    /// Note: `IcmConfig::{oop_baseline, ip_baseline}` are already multiplied by `utility_scale`.
    pub fn postflop_icm_ev_to_rp(&self, scaled_ev: f64, utility_scale: f64, baseline: f64) -> f64 {
        if utility_scale.abs() <= 1e-18 {
            return self.rp_offset;
        }
        ((scaled_ev + baseline) / utility_scale) + self.rp_offset
    }

    /// Convert postflop `IcmConfig`-scaled EV difference (`best - chosen`) to `ev_loss_pt`.
    pub fn postflop_icm_loss_to_pt(&self, scaled_diff: f64, utility_scale: f64) -> f64 {
        if utility_scale.abs() <= 1e-18 {
            0.0
        } else {
            (scaled_diff / utility_scale).max(0.0)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpponentBfEntry {
    pub seat: String,
    pub seat_index: usize,
    pub stack_bb: f64,
    pub bf: f64,
    pub req_eq_pct: f64,
    pub shift_vs_chipev_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EqualStackBfRef {
    pub players: usize,
    pub bf: f64,
    pub req_eq_pct: f64,
    pub orbit_cost_bb: f64,
}

/// Compute exact pairwise Bubble Factor matrix `BF[i][j]` for live seats in action order.
/// Uses Malmuth-Harville (`fgs_depth == 0`) or exact FGS (`fgs_depth > 0`).
pub fn compute_bf_matrix(
    stacks: &[f64],
    payouts: &[f64],
    sb: f64,
    bb: f64,
    ante: f64,
    bb_ante: f64,
    fgs_depth: u8,
) -> Result<Vec<Vec<f64>>, String> {
    let n = stacks.len();
    let base_eq = tournament_equities(stacks, payouts, sb, bb, ante, bb_ante, fgs_depth)?;
    let mut mat = vec![vec![1.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                mat[i][j] = 1.0;
                continue;
            }
            let eff = stacks[i].min(stacks[j]);
            if eff <= 0.0 {
                mat[i][j] = 1.0;
                continue;
            }
            let mut win_s = stacks.to_vec();
            win_s[i] += eff;
            win_s[j] = (win_s[j] - eff).max(0.0);
            let mut lose_s = stacks.to_vec();
            lose_s[i] = (lose_s[i] - eff).max(0.0);
            lose_s[j] += eff;

            let eq_win = tournament_equities(&win_s, payouts, sb, bb, ante, bb_ante, fgs_depth)?;
            let eq_lose = tournament_equities(&lose_s, payouts, sb, bb, ante, bb_ante, fgs_depth)?;
            let gain = eq_win[i] - base_eq[i];
            let loss = base_eq[i] - eq_lose[i];
            mat[i][j] = if gain > 1e-12 {
                (loss / gain).clamp(0.5, 99.9)
            } else if loss > 1e-12 {
                99.9
            } else {
                1.0
            };
        }
    }
    Ok(mat)
}

pub fn bf_to_req_eq_pct(bf: f64) -> f64 {
    100.0 * bf / (bf + 1.0)
}

/// Pure-data JSON snapshot exposed via MCP Resource `pokedr://presets/poker-chase`.
pub fn poker_chase_resource_json() -> serde_json::Value {
    let base = PayoutPreset::legend_base();
    let season = PayoutPreset::legend_season();
    let mut equal_refs = Vec::new();
    for players in [6usize, 5, 4, 3, 2] {
        let stacks = vec![20_000.0; players];
        let payouts = base.solver_payouts_for(players);
        let bf = compute_bf_matrix(&stacks, &payouts, 100.0, 200.0, 50.0, 0.0, 0)
            .ok()
            .and_then(|m| m.first().and_then(|r| r.get(1)).copied())
            .unwrap_or(1.0);
        equal_refs.push(EqualStackBfRef {
            players,
            bf: (bf * 1000.0).round() / 1000.0,
            req_eq_pct: (bf_to_req_eq_pct(bf) * 10.0).round() / 10.0,
            orbit_cost_bb: 1.5 + 0.25 * players as f64,
        });
    }
    serde_json::json!({
        "game": "Poker Chase Legend Match (6-max Hyper-Turbo SNG)",
        "starting_chips": LEGEND_STARTING_CHIPS,
        "total_chips_6max": LEGEND_TOTAL_CHIPS,
        "level_duration_minutes": 4,
        "individual_ante_ratio_bb": 0.25,
        "presets": {
            "legend_base": base,
            "legend_season": season,
            "chipev": PayoutPreset::chipev(),
        },
        "equal_stack_bf_reference_legend_base": equal_refs,
        "blind_schedule": POKER_CHASE_BLINDS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legend_base_exact_equal_stack_bubble_factors() {
        let base = PayoutPreset::legend_base();
        let expected = [
            (6usize, 15.0 / 7.0),
            (5, 2.0),
            (4, 1.8),
            (3, 1.5),
            (2, 1.0),
        ];
        for (n, want) in expected {
            let stacks = vec![20_000.0; n];
            let payouts = base.solver_payouts_for(n);
            let mat = compute_bf_matrix(&stacks, &payouts, 100.0, 200.0, 50.0, 0.0, 0).unwrap();
            let got = mat[0][1];
            assert!(
                (got - want).abs() < 1e-9,
                "n={n}: expected BF={want:.6}, got {got:.6}"
            );
        }
    }

    #[test]
    fn legend_base_rp_shift_exactness() {
        let base = PayoutPreset::legend_base();
        assert!((base.preflop_u_to_rp(70.0) - 35.0).abs() < 1e-12);
        assert!((base.preflop_u_to_rp(35.0) - 0.0).abs() < 1e-12);
        assert!((base.preflop_u_to_rp(0.0) - (-35.0)).abs() < 1e-12);

        // Verify postflop IcmConfig scaled baseline conversion: folding at root -> scaled_ev == 0
        // must yield signed RP strictly within [-35, +35].
        let icm = pokedr_core::IcmConfig::new(
            600,
            19_700,
            19_700,
            vec![20_000.0; 4],
            base.solver_payouts_for(6),
        )
        .unwrap();
        let fold_rp = base.postflop_icm_ev_to_rp(0.0, icm.utility_scale, icm.oop_baseline);
        assert!(
            (-35.0..=35.0).contains(&fold_rp),
            "postflop fold_rp out of bounds: {fold_rp}"
        );
    }
}
