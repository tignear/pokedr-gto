//! Exact Malmuth-Harville Independent Chip Model (ICM) utilities for tournament poker.
//!
//! Provides exact `O(N * 2^N)` bitmask DP Malmuth-Harville equity evaluation (handles both
//! bubble structures `payouts.len() < N` and in-the-money final tables `payouts.len() == N`,
//! including simultaneous eliminations where one player drops to `0` chips) and `IcmConfig`
//! for exact ICM postflop/preflop Nash equilibrium solving inside `NodeLocalCfrSolver`.

/// Compute exact Malmuth-Harville ICM prize equities for `stacks` under descending `payouts`.
///
/// Rules handled cleanly:
/// - Players with `stack <= 0.0` are treated as busted on this hand and split the lowest
///   occupied finishing places `n_alive..n_total` equally (receiving `0.0` if those places
///   are outside the money).
/// - Surviving players (`stack > 0.0`) compete via exact Malmuth-Harville proportional
///   selection for `&payouts[0..n_alive.min(payouts.len())]`.
/// - Total equity across all players always equals `sum(payouts[0..n_total.min(payouts.len())])`.
pub fn malmuth_harville_equities(stacks: &[f64], payouts: &[f64]) -> Result<Vec<f64>, String> {
    let n_total = stacks.len();
    if n_total == 0 {
        return Ok(Vec::new());
    }
    for (i, &s) in stacks.iter().enumerate() {
        if !s.is_finite() || s < 0.0 {
            return Err(format!("invalid ICM stack[{i}] = {s} (expected finite >= 0)"));
        }
    }
    for (i, &p) in payouts.iter().enumerate() {
        if !p.is_finite() || p < 0.0 {
            return Err(format!("invalid ICM payout[{i}] = {p} (expected finite >= 0)"));
        }
    }

    let alive: Vec<(usize, f64)> = stacks
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, s)| s > 0.0)
        .collect();
    let n_alive = alive.len();
    let mut eq = vec![0.0f64; n_total];

    // Assign busted players (stack == 0) the average payout of places `n_alive..n_total`.
    let n_busted = n_total - n_alive;
    if n_busted > 0 {
        let mut busted_pool = 0.0f64;
        for place in n_alive..n_total {
            if let Some(&p) = payouts.get(place) {
                busted_pool += p;
            }
        }
        let share = busted_pool / n_busted as f64;
        for (i, &s) in stacks.iter().enumerate() {
            if s <= 0.0 {
                eq[i] = share;
            }
        }
    }

    if n_alive == 0 || payouts.is_empty() {
        return Ok(eq);
    }
    if n_alive == 1 {
        eq[alive[0].0] = payouts[0];
        return Ok(eq);
    }
    if n_alive > 14 {
        return Err(format!(
            "exact Malmuth-Harville bitmask DP supports up to 14 live players (got {n_alive})"
        ));
    }

    let k_paid = n_alive.min(payouts.len());
    let total_chips: f64 = alive.iter().map(|&(_, s)| s).sum();
    let n_masks = 1usize << n_alive;

    // Precompute subset chip sums in O(2^n).
    let mut sum_chips = vec![0.0f64; n_masks];
    for mask in 1..n_masks {
        let lsb = mask.trailing_zeros() as usize;
        sum_chips[mask] = sum_chips[mask ^ (1 << lsb)] + alive[lsb].1;
    }

    // Forward bitmask DP: `dp[mask]` = probability that the exact subset `mask` placed in `0..popcount(mask)`.
    let mut dp = vec![0.0f64; n_masks];
    dp[0] = 1.0;

    for mask in 0..n_masks {
        let prob_mask = dp[mask];
        if prob_mask == 0.0 {
            continue;
        }
        let place = mask.count_ones() as usize;
        if place >= k_paid {
            continue;
        }
        let rem = total_chips - sum_chips[mask];
        if rem <= 0.0 {
            continue;
        }
        let inv_rem = 1.0 / rem;
        let pay = payouts[place];
        let need_next = place + 1 < k_paid;

        let mut avail = ((n_masks - 1) ^ mask) as u32;
        while avail != 0 {
            let i = avail.trailing_zeros() as usize;
            avail &= avail - 1;
            let p_i = prob_mask * (alive[i].1 * inv_rem);
            eq[alive[i].0] += p_i * pay;
            if need_next {
                dp[mask | (1 << i)] += p_i;
            }
        }
    }

    Ok(eq)
}

/// Tournament ICM configuration for a 2-player (OOP vs IP) subgame embedded in an `N`-player table.
///
/// `oop_root_stack` and `ip_root_stack` are each player's remaining stack at the subgame root
/// (matching `PublicState::{oop_stack, ip_stack}`), while `other_stacks` are the stacks of all
/// other live (folded/idle) players at the table.
///
/// At any terminal `(pot, oop_commit, ip_commit)`:
/// - Total chips on the table `oop_root_stack + ip_root_stack + root_pot + sum(other_stacks)`
///   is strictly conserved across Fold, Win, Tie, and Lose outcomes.
/// - Utilities are shifted by an optional constant baseline `(u_base_oop, u_base_ip)` and scaled
///   by `utility_scale` (default `total_chips / total_payout`, putting ICM utilities on a
///   chip-equivalent scale so CFR convergence tolerances match ChipEV seamlessly).
#[derive(Debug, Clone, PartialEq)]
pub struct IcmConfig {
    pub oop_root_stack: f64,
    pub ip_root_stack: f64,
    pub other_stacks: Vec<f64>,
    pub payouts: Vec<f64>,
    pub utility_scale: f64,
    /// Constant baseline utility subtracted from OOP's raw scaled ICM equity (does not alter Nash).
    pub oop_baseline: f64,
    /// Constant baseline utility subtracted from IP's raw scaled ICM equity (does not alter Nash).
    pub ip_baseline: f64,
}

impl IcmConfig {
    /// Construct an `IcmConfig` for a subgame starting at `(root_pot, oop_root_stack, ip_root_stack)`
    /// with idle table stacks `other_stacks` and descending prize `payouts`.
    ///
    /// Scales utilities to chip-equivalent units (`total_table_chips / total_payout_pool`) and
    /// sets the constant baseline to each player's stack-before-winning equity (if both folded
    /// their root stack into dead air, zero-centered at each player's current root stack equity).
    pub fn new(
        root_pot: u32,
        oop_root_stack: u32,
        ip_root_stack: u32,
        other_stacks: Vec<f64>,
        payouts: Vec<f64>,
    ) -> Result<Self, String> {
        let total_payout: f64 = payouts.iter().sum();
        if !total_payout.is_finite() || total_payout <= 0.0 {
            return Err("ICM payouts must have positive finite sum".to_string());
        }
        let n_players = 2 + other_stacks.len();
        let total_table_chips = oop_root_stack as f64
            + ip_root_stack as f64
            + root_pot as f64
            + other_stacks.iter().sum::<f64>();
        if !total_table_chips.is_finite() || total_table_chips <= 0.0 {
            return Err("ICM total table chips must be positive and finite".to_string());
        }
        let active_payout_pool: f64 = payouts.iter().take(n_players).sum();
        let utility_scale = if active_payout_pool > 0.0 {
            total_table_chips / active_payout_pool
        } else {
            1.0
        };

        // Baseline: each player's ICM equity if they simply fold immediately at the root
        // (receiving 0 of `root_pot`, with the opponent receiving `root_pot`), so losing the
        // root pot yields ~0 baseline and winning/splitting yields positive chip-equivalent utility.
        let mut cfg = Self {
            oop_root_stack: oop_root_stack as f64,
            ip_root_stack: ip_root_stack as f64,
            other_stacks,
            payouts,
            utility_scale,
            oop_baseline: 0.0,
            ip_baseline: 0.0,
        };
        cfg.validate()?;
        let (u_o_fold, _) = cfg.raw_equities(oop_root_stack as f64, ip_root_stack as f64 + root_pot as f64)?;
        let (_, u_i_fold) = cfg.raw_equities(oop_root_stack as f64 + root_pot as f64, ip_root_stack as f64)?;
        cfg.oop_baseline = u_o_fold * utility_scale;
        cfg.ip_baseline = u_i_fold * utility_scale;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.oop_root_stack.is_finite() || self.oop_root_stack < 0.0 {
            return Err(format!("invalid oop_root_stack {}", self.oop_root_stack));
        }
        if !self.ip_root_stack.is_finite() || self.ip_root_stack < 0.0 {
            return Err(format!("invalid ip_root_stack {}", self.ip_root_stack));
        }
        if !self.utility_scale.is_finite() || self.utility_scale <= 0.0 {
            return Err(format!("invalid utility_scale {}", self.utility_scale));
        }
        let mut probe = Vec::with_capacity(2 + self.other_stacks.len());
        probe.push(self.oop_root_stack);
        probe.push(self.ip_root_stack);
        probe.extend_from_slice(&self.other_stacks);
        let _ = malmuth_harville_equities(&probe, &self.payouts)?;
        Ok(())
    }

    /// Raw (unscaled, unshifted) Malmuth-Harville ICM equities `(u_oop, u_ip)` for final stacks
    /// `(oop_end_stack, ip_end_stack)`.
    pub fn raw_equities(&self, oop_end_stack: f64, ip_end_stack: f64) -> Result<(f64, f64), String> {
        let mut stacks = Vec::with_capacity(2 + self.other_stacks.len());
        stacks.push(oop_end_stack.max(0.0));
        stacks.push(ip_end_stack.max(0.0));
        stacks.extend_from_slice(&self.other_stacks);
        let eq = malmuth_harville_equities(&stacks, &self.payouts)?;
        Ok((eq[0], eq[1]))
    }

    /// Scaled & baseline-shifted ICM terminal utilities `(u_oop, u_ip)` for final stacks.
    #[inline]
    pub fn terminal_utilities(&self, oop_end_stack: f64, ip_end_stack: f64) -> (f32, f32) {
        let (uo, ui) = self
            .raw_equities(oop_end_stack, ip_end_stack)
            .expect("validated IcmConfig cannot fail equity evaluation");
        (
            (uo * self.utility_scale - self.oop_baseline) as f32,
            (ui * self.utility_scale - self.ip_baseline) as f32,
        )
    }

    /// Compute the exact Bubble Factors `(BF_oop, BF_ip)` for a clash risking `risk_chips`
    /// starting from current pre-hand stacks `(oop_stack, ip_stack)` (ignoring any dead pot).
    pub fn bubble_factors(
        oop_stack: f64,
        ip_stack: f64,
        other_stacks: &[f64],
        payouts: &[f64],
        risk_chips: f64,
    ) -> Result<(f64, f64), String> {
        let risk = risk_chips.min(oop_stack).min(ip_stack);
        if risk <= 0.0 {
            return Ok((1.0, 1.0));
        }
        let mut base = Vec::with_capacity(2 + other_stacks.len());
        base.push(oop_stack);
        base.push(ip_stack);
        base.extend_from_slice(other_stacks);
        let eq0 = malmuth_harville_equities(&base, payouts)?;

        let mut o_win = base.clone();
        o_win[0] = oop_stack + risk;
        o_win[1] = (ip_stack - risk).max(0.0);
        let eq_ow = malmuth_harville_equities(&o_win, payouts)?;

        let mut i_win = base;
        i_win[0] = (oop_stack - risk).max(0.0);
        i_win[1] = ip_stack + risk;
        let eq_iw = malmuth_harville_equities(&i_win, payouts)?;

        let bf_oop = (eq0[0] - eq_iw[0]) / (eq_ow[0] - eq0[0]).max(1e-12);
        let bf_ip = (eq0[1] - eq_ow[1]) / (eq_iw[1] - eq0[1]).max(1e-12);
        Ok((bf_oop, bf_ip))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malmuth_harville_matches_textbook_3max_bubble_and_conserves_payouts() {
        // Textbook 3-player bubble: stacks [50, 30, 20], payouts [0.65, 0.35]
        let eq = malmuth_harville_equities(&[50.0, 30.0, 20.0], &[0.65, 0.35]).unwrap();
        assert!((eq[0] - 0.443750).abs() < 1e-9, "eq[0]={}", eq[0]);
        assert!((eq[1] - 0.326250).abs() < 1e-9, "eq[1]={}", eq[1]);
        assert!((eq[2] - 0.230000).abs() < 1e-9, "eq[2]={}", eq[2]);
        assert!((eq.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // Busting the short stack on the bubble leaves top 2 ITM splitting [0.65, 0.35]
        let eq_bust = malmuth_harville_equities(&[70.0, 30.0, 0.0], &[0.65, 0.35]).unwrap();
        assert_eq!(eq_bust[2], 0.0);
        assert!((eq_bust[0] - (0.7 * 0.65 + 0.3 * 0.35)).abs() < 1e-9);
        assert!((eq_bust[1] - (0.3 * 0.65 + 0.7 * 0.35)).abs() < 1e-9);
        assert!((eq_bust.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // 3-way ITM [0.50, 0.30, 0.20]: busted player locks in 3rd place (0.20)
        let eq_itm = malmuth_harville_equities(&[70.0, 30.0, 0.0], &[0.50, 0.30, 0.20]).unwrap();
        assert!((eq_itm[2] - 0.20).abs() < 1e-12);
        assert!((eq_itm[0] - (0.7 * 0.50 + 0.3 * 0.30)).abs() < 1e-9);
        assert!((eq_itm[1] - (0.3 * 0.50 + 0.7 * 0.30)).abs() < 1e-9);
        assert!((eq_itm.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // Bubble factors on [50, 30, 20] vs [0.65, 0.35]: medium stack (30) risking full stack
        // against chip leader (50) has much higher BF than chip leader!
        let (bf_cl, bf_med) =
            IcmConfig::bubble_factors(50.0, 30.0, &[20.0], &[0.65, 0.35], 30.0).unwrap();
        assert!(bf_med > bf_cl && bf_cl > 1.0, "bf_cl={bf_cl:.3} bf_med={bf_med:.3}");
        // Verify exact closed-form:
        // CL wins (80,0,20): CL eq = 0.8*0.65 + 0.2*0.35 = 0.590, Med eq = 0.0
        // Med wins (20,60,20): CL eq = 0.2*0.65 + (0.6*0.5 + 0.2*0.25)*0.35 = 0.2525, Med eq = 0.6*0.65 + (0.2*0.75 + 0.2*0.75)*0.35 = 0.495
        // BF_med = (0.32625 - 0.0) / (0.495 - 0.32625) = 0.32625 / 0.16875 = 1.9333...
        assert!((bf_med - 1.9333333).abs() < 1e-5, "bf_med={bf_med}");
    }

    #[test]
    fn two_player_winner_take_all_icm_equals_exact_chipev() {
        // Pure 2-player HU (no other stacks): ICM must be strictly linear in chips (BF = 1.0)
        let (bf_o, bf_i) = IcmConfig::bubble_factors(1200.0, 800.0, &[], &[1.0], 800.0).unwrap();
        assert!((bf_o - 1.0).abs() < 1e-9);
        assert!((bf_i - 1.0).abs() < 1e-9);
    }
}
