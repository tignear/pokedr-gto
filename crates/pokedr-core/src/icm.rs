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
    // Exact constant-payout short-circuit (Astra R9 P1-3): when every finishing place `0..n_total`
    // pays identically `p0`, every player (alive or busted) is mathematically guaranteed exact `p0`
    // with zero bitmask-DP rounding drift!
    if payouts.len() >= n_total {
        let p0 = payouts[0];
        if payouts[..n_total]
            .iter()
            .all(|&p| (p - p0).abs() <= 1e-15 * p0.abs())
        {
            return Ok(vec![p0; n_total]);
        }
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
        // Use exact precomputed complement sum `sum_chips[comp]` instead of `total_chips - sum_chips[mask]`
        // to eliminate catastrophic cancellation when a dust stack is smaller than `ulp(total_chips)`!
        let comp = (n_masks - 1) ^ mask;
        let rem = sum_chips[comp];
        if rem <= 0.0 {
            continue;
        }
        let inv_rem = 1.0 / rem;
        let pay = payouts[place];
        let need_next = place + 1 < k_paid;

        let mut avail = comp as u32;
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
    /// Optional PKO / Mystery Bounty raw equity bonus awarded to OOP strictly upon busting IP (`si == 0`).
    pub pko_bounty_oop: f64,
    /// Optional PKO / Mystery Bounty raw equity bonus awarded to IP strictly upon busting OOP (`so == 0`).
    pub pko_bounty_ip: f64,
    /// Optional precomputed 1D smooth equity table `(oop_end_stack, u_oop, u_ip)` (e.g., FGS-1/2),
    /// sorted ascending by `oop_end_stack`, enabling O(log K) exact FGS terminal & leaf lookups!
    pub custom_curve: Option<Vec<(f64, f64, f64)>>,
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
            pko_bounty_oop: 0.0,
            pko_bounty_ip: 0.0,
            custom_curve: None,
        };
        cfg.validate()?;
        let (u_o_fold, _) = cfg.raw_equities(oop_root_stack as f64, ip_root_stack as f64 + root_pot as f64)?;
        let (_, u_i_fold) = cfg.raw_equities(oop_root_stack as f64 + root_pot as f64, ip_root_stack as f64)?;
        cfg.oop_baseline = u_o_fold * utility_scale;
        cfg.ip_baseline = u_i_fold * utility_scale;
        Ok(cfg)
    }

    /// Attach PKO / Mystery Bounty step bonuses (in raw equity units, same scale as `payouts`),
    /// awarded strictly when the opponent ends at 0 chips.
    pub fn with_pko_bounties(
        mut self,
        root_pot: u32,
        bounty_oop: f64,
        bounty_ip: f64,
    ) -> Result<Self, String> {
        self.pko_bounty_oop = bounty_oop.max(0.0);
        self.pko_bounty_ip = bounty_ip.max(0.0);
        let (u_o_fold, _) = self.raw_equities(
            self.oop_root_stack,
            self.ip_root_stack + root_pot as f64,
        )?;
        let (_, u_i_fold) = self.raw_equities(
            self.oop_root_stack + root_pot as f64,
            self.ip_root_stack,
        )?;
        self.oop_baseline = u_o_fold * self.utility_scale;
        self.ip_baseline = u_i_fold * self.utility_scale;
        Ok(self)
    }

    /// Attach a precomputed 1D smooth equity table `(oop_end_stack, u_oop, u_ip)` (e.g., FGS-1/2).
    pub fn with_custom_curve(
        mut self,
        root_pot: u32,
        knots: Vec<(f64, f64, f64)>,
    ) -> Result<Self, String> {
        if knots.len() < 2 {
            return Err("custom_curve requires at least 2 knots".to_string());
        }
        for w in knots.windows(2) {
            if !w[0].0.is_finite() || !w[1].0.is_finite() || w[1].0 <= w[0].0 {
                return Err("custom_curve knots must be strictly increasing and finite".to_string());
            }
        }
        self.custom_curve = Some(knots);
        let (u_o_fold, _) = self.raw_equities(
            self.oop_root_stack,
            self.ip_root_stack + root_pot as f64,
        )?;
        let (_, u_i_fold) = self.raw_equities(
            self.oop_root_stack + root_pot as f64,
            self.ip_root_stack,
        )?;
        self.oop_baseline = u_o_fold * self.utility_scale;
        self.ip_baseline = u_i_fold * self.utility_scale;
        Ok(self)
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

    /// Smooth (excluding PKO boundary step bonuses) raw equities `(u_oop, u_ip)` from either
    /// `custom_curve` (FGS-1/2) or exact Malmuth-Harville ICM.
    pub fn raw_equities_smooth(
        &self,
        oop_end_stack: f64,
        ip_end_stack: f64,
    ) -> Result<(f64, f64), String> {
        let so = oop_end_stack.max(0.0);
        if let Some(ref knots) = self.custom_curve {
            let n = knots.len();
            if so <= knots[0].0 {
                return Ok((knots[0].1, knots[0].2));
            }
            if so >= knots[n - 1].0 {
                return Ok((knots[n - 1].1, knots[n - 1].2));
            }
            let idx = knots.partition_point(|k| k.0 <= so).saturating_sub(1).min(n - 2);
            let (x0, o0, i0) = knots[idx];
            let (x1, o1, i1) = knots[idx + 1];
            let t = ((so - x0) / (x1 - x0).max(1e-12)).clamp(0.0, 1.0);
            return Ok((o0 + t * (o1 - o0), i0 + t * (i1 - i0)));
        }
        let mut stacks = Vec::with_capacity(2 + self.other_stacks.len());
        stacks.push(so);
        stacks.push(ip_end_stack.max(0.0));
        stacks.extend_from_slice(&self.other_stacks);
        let eq = malmuth_harville_equities(&stacks, &self.payouts)?;
        Ok((eq[0], eq[1]))
    }

    /// Raw (unscaled, unshifted) equities `(u_oop, u_ip)` including any exact PKO boundary step bonus.
    pub fn raw_equities(&self, oop_end_stack: f64, ip_end_stack: f64) -> Result<(f64, f64), String> {
        let (mut uo, mut ui) = self.raw_equities_smooth(oop_end_stack, ip_end_stack)?;
        if self.pko_bounty_oop > 0.0 && ip_end_stack <= 1e-9 {
            uo += self.pko_bounty_oop;
        }
        if self.pko_bounty_ip > 0.0 && oop_end_stack <= 1e-9 {
            ui += self.pko_bounty_ip;
        }
        Ok((uo, ui))
    }

    /// Scaled & baseline-shifted smooth terminal utilities in `f64` (excluding PKO step jumps).
    #[inline]
    pub fn terminal_utilities_f64_smooth(&self, oop_end_stack: f64, ip_end_stack: f64) -> (f64, f64) {
        let (uo, ui) = self
            .raw_equities_smooth(oop_end_stack, ip_end_stack)
            .expect("validated IcmConfig cannot fail equity evaluation");
        (
            uo * self.utility_scale - self.oop_baseline,
            ui * self.utility_scale - self.ip_baseline,
        )
    }

    /// Scaled & baseline-shifted terminal utilities in `f64` (including any PKO step bonuses).
    #[inline]
    pub fn terminal_utilities_f64(&self, oop_end_stack: f64, ip_end_stack: f64) -> (f64, f64) {
        let (uo, ui) = self
            .raw_equities(oop_end_stack, ip_end_stack)
            .expect("validated IcmConfig cannot fail equity evaluation");
        (
            uo * self.utility_scale - self.oop_baseline,
            ui * self.utility_scale - self.ip_baseline,
        )
    }

    /// Scaled & baseline-shifted ICM terminal utilities `(u_oop, u_ip)` for final stacks.
    #[inline]
    pub fn terminal_utilities(&self, oop_end_stack: f64, ip_end_stack: f64) -> (f32, f32) {
        let (uo, ui) = self.terminal_utilities_f64(oop_end_stack, ip_end_stack);
        (uo as f32, ui as f32)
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
        let n_tot = 2 + other_stacks.len();
        let mut base = Vec::with_capacity(n_tot);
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

        // Scale-invariant BF denominator floor (Carbon R10 P1-D): scales with prize pool and
        // preserves exact `1.0` on flat payouts instead of collapsing to `0.0`!
        let pool_scale = payouts.iter().take(n_tot).sum::<f64>().abs().max(1e-300);
        let bf_eps = 1e-12 * pool_scale;
        let loss_o = (eq0[0] - eq_iw[0]).max(0.0);
        let gain_o = (eq_ow[0] - eq0[0]).max(0.0);
        let bf_oop = if loss_o <= bf_eps && gain_o <= bf_eps {
            1.0
        } else {
            loss_o / gain_o.max(bf_eps)
        };
        let loss_i = (eq0[1] - eq_ow[1]).max(0.0);
        let gain_i = (eq_iw[1] - eq0[1]).max(0.0);
        let bf_ip = if loss_i <= bf_eps && gain_i <= bf_eps {
            1.0
        } else {
            loss_i / gain_i.max(bf_eps)
        };
        Ok((bf_oop, bf_ip))
    }
}

/// Dimension of each player's dual-scale dimensionless risk-curvature deviation vector `kappa_p`:
/// - 5 pot-scaled anchors (`xi in {-1.0, -0.5, 0.5 [Tie], +1.5, +2.5}` clamped to `[-s, 1+s]`)
/// - 5 stack-ratio anchors (`delta in {-0.25S, -0.50S, -1.00S, +0.50S, +1.00S}` -> `xi = delta/P` or `1 + delta/P`)
/// - 1 effective log Bubble Factor `ln(BF_eff_p)` (clamped to `[-1.5, 3.0]`, identically `0.0` in ChipEV)
pub const KAPPA_DIM: usize = 11;

/// Precomputed per-leaf general-utility geometry (`PDRVN015-Tourney` / Carbon design).
///
/// Decouples postflop ValueNet evaluation completely from upstream table stacks, payouts, FGS
/// lookahead, satellites, PKO curves, or cash rake caps:
/// - All coordinates are normalized per-player so `Fold = 0.0` and `Win leaf_pot = 1.0`.
/// - Equilibrium combo values always satisfy `0.0 <= u_tilde_p <= u_max_p` (check/fold guarantees `>= 0`).
/// - In zero-rake ChipEV, `kappa_oop == 0`, `kappa_ip == 0`, `w_oop == w_ip == 0.5`,
///   `u_tie_oop == u_tie_ip == 0.5`, `s_min == s_max == 0.5`, and `c_sd == 0.5`,
///   making `PDRVN015` bit-compatible with `PDRVN014`'s zero-sum projection!
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeafUtilityCurve {
    pub kappa_oop: [f32; KAPPA_DIM],
    pub kappa_ip: [f32; KAPPA_DIM],
    pub w_oop: f32,
    pub w_ip: f32,
    pub u_tie_oop: f32,
    pub u_tie_ip: f32,
    pub u_min_oop: f32,
    pub u_max_oop: f32,
    pub u_min_ip: f32,
    pub u_max_ip: f32,
    /// Exact feasible interval `[s_min, s_max]` of `w_oop * u_tilde_o(xi) + w_ip * u_tilde_i(1 - xi)`
    /// over `xi in [-s, 1 + s]` (`s_min == s_max == 0.5` in zero-rake ChipEV).
    pub s_min: f32,
    pub s_max: f32,
    /// Exact affine map from pot-normalized `u_tilde_p` back to `NodeLocalCfrSolver` terminal utility scale:
    /// `u_solver = u_fold_p + delta_u_pot_p * u_tilde_p`.
    pub u_fold_oop: f64,
    pub u_fold_ip: f64,
    pub delta_u_pot_oop: f64,
    pub delta_u_pot_ip: f64,
    pub is_chipev: bool,
}

impl LeafUtilityCurve {
    /// Exact zero-rake ChipEV identity curve (`kappa == 0`, `w == 0.5`, `s_min == s_max == 0.5`).
    pub fn chipev(leaf_pot: u32, eff_stack: u32, oop_total_commit: u32, ip_total_commit: u32) -> Self {
        let p = leaf_pot.max(1) as f64;
        let s = (eff_stack as f64 / p) as f32;
        Self {
            kappa_oop: [0.0; KAPPA_DIM],
            kappa_ip: [0.0; KAPPA_DIM],
            w_oop: 0.5,
            w_ip: 0.5,
            u_tie_oop: 0.5,
            u_tie_ip: 0.5,
            u_min_oop: 0.0,
            u_max_oop: 1.0 + s,
            u_min_ip: 0.0,
            u_max_ip: 1.0 + s,
            s_min: 0.5,
            s_max: 0.5,
            u_fold_oop: -(oop_total_commit as f64),
            u_fold_ip: -(ip_total_commit as f64),
            delta_u_pot_oop: p,
            delta_u_pot_ip: p,
            is_chipev: true,
        }
    }

    /// Construct from ANY two-player terminal utility function `u_fn(oop_end_stack, ip_end_stack) -> (u_o, u_i)`
    /// in solver utility scale (supports Malmuth-Harville ICM, FGS-1/2, Satellites, Rake Cap, or custom curves!).
    pub fn from_utility_fn(
        leaf_pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        u_fn: impl Fn(f64, f64) -> (f64, f64),
    ) -> Self {
        Self::from_utility_fn_with_scale(leaf_pot, oop_stack, ip_stack, u_fn, 0.0, 0.0)
    }

    /// Strictly `[Utility]`-dimensional scale-aware constructor (Carbon R10 P1-C): NEVER mixes
    /// `[Chips]` dimension `leaf_pot` or arbitrary `1.0` into flatness detection, preserving exact
    /// positive affine invariance `U -> a * U` at all scales AND catching centered flat `IcmConfig`
    /// rounding noise via `scale_hint_o`/`scale_hint_i`!
    pub fn from_utility_fn_with_scale(
        leaf_pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        u_fn: impl Fn(f64, f64) -> (f64, f64),
        scale_hint_o: f64,
        scale_hint_i: f64,
    ) -> Self {
        let p = leaf_pot.max(1) as f64;
        let eff = oop_stack.min(ip_stack) as f64;
        let s = eff / p;
        let so0 = oop_stack as f64;
        let si0 = ip_stack as f64;

        // Scale-free f64 normalization (NO unscaled chip tiebreaker -> exact affine invariance!).
        let eval_raw = |so: f64, si: f64| -> (f64, f64) { u_fn(so.max(0.0), si.max(0.0)) };

        // Fold/Win endpoints:
        // - OOP folds (xi_o = 0, xi_i = 1): final stacks `(so0, si0 + p)`
        // - IP folds  (xi_o = 1, xi_i = 0): final stacks `(so0 + p, si0)`
        let (u_o_fold, u_i_win) = eval_raw(so0, si0 + p);
        let (u_o_win, u_i_fold) = eval_raw(so0 + p, si0);
        let mut span_o = (u_o_win - u_o_fold).abs();
        let mut span_i = (u_i_win - u_i_fold).abs();
        let mut max_abs_o = u_o_fold.abs().max(u_o_win.abs()).max(scale_hint_o);
        let mut max_abs_i = u_i_fold.abs().max(u_i_win.abs()).max(scale_hint_i);
        for &xi in &[-s, -0.5 * s, 0.5, 1.0 + 0.5 * s, 1.0 + s] {
            let (so, si) = if (xi - (-s)).abs() < 1e-12 {
                ((so0 - eff).max(0.0), si0 + p + eff)
            } else if (xi - (1.0 + s)).abs() < 1e-12 {
                (so0 + p + eff, (si0 - eff).max(0.0))
            } else {
                (so0 + xi * p, si0 + (1.0 - xi) * p)
            };
            let (uo, ui) = eval_raw(so, si);
            span_o = span_o.max((uo - u_o_fold).abs());
            span_i = span_i.max((ui - u_i_fold).abs());
            max_abs_o = max_abs_o.max(uo.abs());
            max_abs_i = max_abs_i.max(ui.abs());
        }
        // Pure `[Utility]`-dimensional flatness detection (Carbon R10 P1-C & Astra R9 P2-1):
        // preserves exact positive affine invariance AND exact constant utility on centered flat curves!
        let flat_o = span_o == 0.0 || (max_abs_o > 0.0 && span_o <= 1e-12 * max_abs_o);
        let flat_i = span_i == 0.0 || (max_abs_i > 0.0 && span_i <= 1e-12 * max_abs_i);
        let d_o = if flat_o {
            0.0
        } else {
            (u_o_win - u_o_fold).max(1e-6 * span_o)
        };
        let d_i = if flat_i {
            0.0
        } else {
            (u_i_win - u_i_fold).max(1e-6 * span_i)
        };
        let d_sum = d_o + d_i;
        let (w_oop, w_ip) = if d_sum > 0.0 {
            ((d_o / d_sum) as f32, (d_i / d_sum) as f32)
        } else {
            (0.5f32, 0.5f32)
        };

        // Pot-normalized helper: OOP chip share `xi_o in [-s, 1+s]` means `so = so0 + xi_o * p`, `si = si0 + (1 - xi_o) * p`.
        let u_tilde_o = |xi_o: f64| -> f64 {
            let x = xi_o.clamp(-s, 1.0 + s);
            if flat_o {
                return 0.0;
            }
            let (uo, _) = eval_raw(so0 + x * p, si0 + (1.0 - x) * p);
            (uo - u_o_fold) / d_o
        };
        let u_tilde_i = |xi_i: f64| -> f64 {
            let x = xi_i.clamp(-s, 1.0 + s);
            if flat_i {
                return 0.0;
            }
            let (_, ui) = eval_raw(so0 + (1.0 - x) * p, si0 + x * p);
            (ui - u_i_fold) / d_i
        };

        // Weighted sum `w_o * u_tilde_o(xi) + w_i * u_tilde_i(1 - xi)` at any OOP outcome `xi`.
        let weighted_sum_at_xi_o = |xi_o: f64| -> f64 {
            let x = xi_o.clamp(-s, 1.0 + s);
            (w_oop as f64) * u_tilde_o(x) + (w_ip as f64) * u_tilde_i(1.0 - x)
        };

        let u_tie_oop = u_tilde_o(0.5) as f32;
        let u_tie_ip = u_tilde_i(0.5) as f32;
        let u_min_oop = 0.0f32;
        let u_max_oop = if flat_o { 0.0 } else { u_tilde_o(1.0 + s).max(1.0) as f32 };
        let u_min_ip = 0.0f32;
        let u_max_ip = if flat_i { 0.0 } else { u_tilde_i(1.0 + s).max(1.0) as f32 };

        // Sample exact feasible `[s_min, s_max]` of `weighted_sum(xi)` across `xi in [-s, 1 + s]`.
        let probe_xis = [
            -s,
            -0.5 * s,
            -0.25 * s,
            0.0,
            0.5,
            1.0,
            1.0 + 0.25 * s,
            1.0 + 0.5 * s,
            1.0 + s,
        ];
        let mut s_min = f64::INFINITY;
        let mut s_max = f64::NEG_INFINITY;
        for &xi in &probe_xis {
            let v = weighted_sum_at_xi_o(xi);
            s_min = s_min.min(v);
            s_max = s_max.max(v);
        }
        // Equilibrium values satisfy `0 <= u_tilde_p <= u_max_p`, so the exact feasible
        // conservation interval for `w_o * E[u_o] + w_i * E[u_i]` is `[max(0, s_min), min(w_o*u_max_o + w_i*u_max_i, s_max)]`.
        let box_s_max = (w_oop as f64) * (u_max_oop as f64) + (w_ip as f64) * (u_max_ip as f64);
        let s_min = s_min.max(0.0);
        let s_max = s_max.min(box_s_max).max(s_min);

        // Build 11-dim dual-scale dimensionless risk-curvature deviation vector `kappa_p`:
        // Identically 0.0 in zero-rake ChipEV across ALL SPRs!
        let build_kappa = |ut: &dyn Fn(f64) -> f64| -> [f32; KAPPA_DIM] {
            let mut k = [0.0f32; KAPPA_DIM];
            // 5 pot-scaled anchors (clamped to legal `[-s, 1+s]` so out-of-stack anchors still stay smooth)
            let pot_anchors = [-1.0f64, -0.5, 0.5, 1.5, 2.5];
            for (idx, &a) in pot_anchors.iter().enumerate() {
                let xi = a.clamp(-s, 1.0 + s);
                let val = ut(xi);
                let dev = (val - xi) / xi.abs().max(0.5);
                k[idx] = dev.clamp(-3.0, 3.0) as f32;
            }
            // 5 stack-ratio anchors (`-0.25S, -0.50S, -1.00S, +0.50S, +1.00S` -> `xi = -f*s` or `1 + f*s`)
            let stack_anchors = [-0.25 * s, -0.50 * s, -1.00 * s, 1.0 + 0.50 * s, 1.0 + 1.00 * s];
            for (idx, &xi) in stack_anchors.iter().enumerate() {
                let val = ut(xi);
                let dev = (val - xi) / xi.abs().max(0.5);
                k[5 + idx] = dev.clamp(-3.0, 3.0) as f32;
            }
            // 11th dim: effective log Bubble Factor over full effective-stack clash around 0.5 midpoint
            let gain = (ut(1.0 + s) - ut(0.5)).max(1e-9);
            let loss = (ut(0.5) - ut(-s)).max(1e-9);
            let ln_bf = (loss / gain).ln().clamp(-1.5, 3.0);
            k[10] = ln_bf as f32;
            k
        };

        let kappa_oop = build_kappa(&u_tilde_o);
        let kappa_ip = build_kappa(&u_tilde_i);

        let max_k = kappa_oop
            .iter()
            .chain(kappa_ip.iter())
            .map(|x| x.abs())
            .fold(0.0f32, f32::max);
        let is_chipev = !flat_o
            && !flat_i
            && max_k < 1e-5
            && (w_oop - 0.5).abs() < 1e-5
            && (s_max - s_min).abs() < 1e-5
            && (s_min - 0.5).abs() < 1e-5;

        Self {
            kappa_oop,
            kappa_ip,
            w_oop,
            w_ip,
            u_tie_oop,
            u_tie_ip,
            u_min_oop,
            u_max_oop,
            u_min_ip,
            u_max_ip,
            s_min: s_min as f32,
            s_max: s_max as f32,
            u_fold_oop: u_o_fold,
            u_fold_ip: u_i_fold,
            delta_u_pot_oop: d_o,
            delta_u_pot_ip: d_i,
            is_chipev,
        }
    }

    /// Precompute exact Malmuth-Harville ICM `LeafUtilityCurve` for a specific leaf node (`< 5 µs`).
    pub fn from_icm(icm: &IcmConfig, leaf_pot: u32, oop_stack: u32, ip_stack: u32) -> Self {
        let base_scale = icm
            .payouts
            .first()
            .copied()
            .unwrap_or(0.0)
            .abs()
            * icm.utility_scale;
        let scale_o = icm.oop_baseline.abs().max(base_scale);
        let scale_i = icm.ip_baseline.abs().max(base_scale);
        Self::from_utility_fn_with_scale(
            leaf_pot,
            oop_stack,
            ip_stack,
            |so, si| icm.terminal_utilities_f64(so, si),
            scale_o,
            scale_i,
        )
    }

    /// Precompute exact Malmuth-Harville ICM `LeafUtilityCurve` at a node with total commits
    /// `(oop_total_commit, ip_total_commit)` using the TRUE unclamped tournament stacks
    /// `(icm.oop_root_stack - oc, icm.ip_root_stack - ic)`.
    ///
    /// CRITICAL: `PublicTree` clamps `node.oop_stack / node.ip_stack` to the effective stack
    /// `min(oop, ip)` for betting actions, so callers inside `NodeLocalCfrSolver` or dataset
    /// generators MUST use this method (never `node.oop_stack / node.ip_stack`) so `u_fold_p`,
    /// `delta_u_pot_p`, `w_p`, and `kappa_p` match the exact unclamped terminal utilities!
    pub fn from_icm_at_commit(
        icm: &IcmConfig,
        leaf_pot: u32,
        oop_total_commit: u32,
        ip_total_commit: u32,
    ) -> Self {
        let true_oop_stack = (icm.oop_root_stack - oop_total_commit as f64)
            .max(0.0)
            .round() as u32;
        let true_ip_stack = (icm.ip_root_stack - ip_total_commit as f64)
            .max(0.0)
            .round() as u32;
        Self::from_icm(icm, leaf_pot, true_oop_stack, true_ip_stack)
    }

    /// Precompute exact Cash-Game Rake-Cap `LeafUtilityCurve` for a specific leaf node.
    pub fn from_rake(
        rake: crate::RakeConfig,
        leaf_pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        oop_total_commit: u32,
        ip_total_commit: u32,
    ) -> Self {
        if !rake.is_raked() {
            return Self::chipev(leaf_pot, oop_stack.min(ip_stack), oop_total_commit, ip_total_commit);
        }
        let so0 = oop_stack as f64;
        let si0 = ip_stack as f64;
        let p0 = leaf_pot as f64;
        let oc = oop_total_commit as f64;
        let ic = ip_total_commit as f64;
        Self::from_utility_fn(leaf_pot, oop_stack, ip_stack, |so, si| {
            // Net extra chips wagered beyond `leaf_pot`: `delta = max(so0 - so, si0 - si, 0)`.
            let extra = (so0 - so).max(si0 - si).max(0.0);
            let final_pot = (p0 + 2.0 * extra).round() as u32;
            let r = rake.rake_for_pot(final_pot, false) as f64;
            // Winner pays full rake; on exact chop (`so - so0 == si - si0`) split rake 50/50.
            let gain_o = so - so0;
            let gain_i = si - si0;
            let (ro, ri) = if (gain_o - gain_i).abs() < 1e-6 {
                (0.5 * r, 0.5 * r)
            } else if gain_o > gain_i {
                (r, 0.0)
            } else {
                (0.0, r)
            };
            (gain_o - oc - ro, gain_i - ic - ri)
        })
    }

    /// Pack the 23-dim global tournament risk feature `[kappa_oop[11], kappa_ip[11], w_oop - w_ip]`.
    #[inline]
    pub fn risk_global_23(&self) -> [f32; 2 * KAPPA_DIM + 1] {
        let mut out = [0.0f32; 2 * KAPPA_DIM + 1];
        out[..KAPPA_DIM].copy_from_slice(&self.kappa_oop);
        out[KAPPA_DIM..2 * KAPPA_DIM].copy_from_slice(&self.kappa_ip);
        out[2 * KAPPA_DIM] = self.w_oop - self.w_ip;
        out
    }

    /// Pack Role-Ordered 22-dim `[kappa_own[11], kappa_opp[11]]`.
    #[inline]
    pub fn risk_role_22(&self, is_oop: bool) -> [f32; 2 * KAPPA_DIM] {
        let mut out = [0.0f32; 2 * KAPPA_DIM];
        if is_oop {
            out[..KAPPA_DIM].copy_from_slice(&self.kappa_oop);
            out[KAPPA_DIM..].copy_from_slice(&self.kappa_ip);
        } else {
            out[..KAPPA_DIM].copy_from_slice(&self.kappa_ip);
            out[KAPPA_DIM..].copy_from_slice(&self.kappa_oop);
        }
        out
    }

    /// Exact showdown baseline conservation sum `C_SD = w_oop * mean_eq_o + w_ip * mean_eq_i`,
    /// clamped into `[s_min, s_max]`. In ChipEV, `C_SD == 0.5` identically!
    #[inline]
    pub fn c_sd(&self, mean_eq_o: f32, mean_eq_i: f32) -> f32 {
        (self.w_oop * mean_eq_o + self.w_ip * mean_eq_i).clamp(self.s_min, self.s_max)
    }

    /// Exact zero-centered showdown-relative bystander/rake tax `tau_sd` from raw head logit `raw_tau`
    /// and `s_gate = spr / (spr + c_tau) in [0, 1]`. Guarantees `c_sd - tau_sd in [s_min, s_max]`,
    /// `tau_sd == 0` at `SPR = 0` or `raw_tau = 0`, and `tau_sd == 0` identically in ChipEV!
    #[inline]
    pub fn tau_from_raw(&self, mean_eq_o: f32, mean_eq_i: f32, raw_tau: f32, s_gate: f32) -> f32 {
        let c_sd = self.c_sd(mean_eq_o, mean_eq_i);
        let z = raw_tau.tanh();
        if z >= 0.0 {
            s_gate * z * (c_sd - self.s_min).max(0.0)
        } else {
            s_gate * z * (self.s_max - c_sd).max(0.0)
        }
    }

    /// Map pot-normalized conditional utility `u_tilde_p` to solver CFV (`opp_mass * (u_fold + d_p * u_tilde)`).
    #[inline]
    pub fn to_solver_cfv_oop(&self, u_tilde_oop: f32, opp_mass: f32) -> f32 {
        (opp_mass as f64 * (self.u_fold_oop + self.delta_u_pot_oop * u_tilde_oop as f64)) as f32
    }

    #[inline]
    pub fn to_solver_cfv_ip(&self, u_tilde_ip: f32, opp_mass: f32) -> f32 {
        (opp_mass as f64 * (self.u_fold_ip + self.delta_u_pot_ip * u_tilde_ip as f64)) as f32
    }
}

/// Exact KKT scale-weighted box-clamped bystander conservation projection (`proj_tourney_cons`).
///
/// Projects raw pot-normalized predictions `(pred_oop, pred_ip)` onto the exact conservation
/// hyperplane:
///   `w_oop * E[u_oop] + w_ip * E[u_ip] = target_sum` (`= c_sd - tau_pred`)
/// subject to per-player box bounds `[u_min_p, u_max_p]`, minimizing unweighted L2 distortion
/// in pot-normalized space so shifts scale proportionally to `(w_oop, w_ip)`!
///
/// - In zero-rake ChipEV (`w_o = w_i = 0.5, target_sum = 0.5`), this reduces
///   **identically** to `PDRVN014`'s `proj_zs` (`E[V_O] + E[V_I] = 1.0`).
/// - In extreme satellites (`w_o = 1e-3, w_i = 0.999`), shifts on the locked big stack attenuate
///   automatically by `1e-3`, preserving exact EV ordering AND global prize-pool conservation!
pub fn project_tourney_cons(
    pred_oop: &mut [f32],
    pred_ip: &mut [f32],
    weight_oop: &[f32],
    weight_ip: &[f32],
    pair_mass: f32,
    curve: &LeafUtilityCurve,
    target_sum: f32,
) {
    if pair_mass <= 1e-12 {
        return;
    }
    let pm = pair_mass as f64;
    let wo = curve.w_oop as f64;
    let wi = curve.w_ip as f64;
    let target = (target_sum as f64) * pm;
    let lo_o = curve.u_min_oop as f64;
    let hi_o = curve.u_max_oop as f64;
    let lo_i = curve.u_min_ip as f64;
    let hi_i = curve.u_max_ip as f64;

    let eval_sum = |lam: f64| -> f64 {
        let mut s = 0.0f64;
        for (&p, &w) in pred_oop.iter().zip(weight_oop.iter()) {
            if w > 0.0 {
                let v = (p as f64 - lam * wo).clamp(lo_o, hi_o);
                s += (w as f64) * wo * v;
            }
        }
        for (&p, &w) in pred_ip.iter().zip(weight_ip.iter()) {
            if w > 0.0 {
                let v = (p as f64 - lam * wi).clamp(lo_i, hi_i);
                s += (w as f64) * wi * v;
            }
        }
        s
    };

    // Check fast-path analytical shift if unclamped solution stays strictly inside box.
    let mut raw_sum = 0.0f64;
    let mut denom = 0.0f64;
    for (&p, &w) in pred_oop.iter().zip(weight_oop.iter()) {
        if w > 0.0 {
            raw_sum += (w as f64) * wo * (p as f64);
            denom += (w as f64) * wo * wo;
        }
    }
    for (&p, &w) in pred_ip.iter().zip(weight_ip.iter()) {
        if w > 0.0 {
            raw_sum += (w as f64) * wi * (p as f64);
            denom += (w as f64) * wi * wi;
        }
    }
    if denom <= 1e-18 {
        return;
    }
    let lam0 = (raw_sum - target) / denom;
    let mut all_inside = true;
    for (&p, &w) in pred_oop.iter().zip(weight_oop.iter()) {
        if w > 0.0 {
            let v = p as f64 - lam0 * wo;
            if v < lo_o || v > hi_o {
                all_inside = false;
                break;
            }
        }
    }
    if all_inside {
        for (&p, &w) in pred_ip.iter().zip(weight_ip.iter()) {
            if w > 0.0 {
                let v = p as f64 - lam0 * wi;
                if v < lo_i || v > hi_i {
                    all_inside = false;
                    break;
                }
            }
        }
    }
    let lam = if all_inside {
        lam0
    } else {
        // Monotone decreasing `eval_sum(lam)`: bracket & bisect in 28 steps (~1e-8 precision).
        let mut lo = lam0 - 1.0;
        let mut hi = lam0 + 1.0;
        for _ in 0..16 {
            if eval_sum(lo) >= target {
                break;
            }
            lo -= (hi - lo).max(1.0);
        }
        for _ in 0..16 {
            if eval_sum(hi) <= target {
                break;
            }
            hi += (hi - lo).max(1.0);
        }
        for _ in 0..28 {
            let mid = 0.5 * (lo + hi);
            if eval_sum(mid) > target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    for p in pred_oop.iter_mut() {
        *p = (*p as f64 - lam * wo).clamp(lo_o, hi_o) as f32;
    }
    for p in pred_ip.iter_mut() {
        *p = (*p as f64 - lam * wi).clamp(lo_i, hi_i) as f32;
    }
}

/// Dimension of `PDRVN016-ICM` unbounded risk-curvature deviation vector `kappa_v16`:
/// - 5 pot-scaled anchors `asinh((ut(xi) - xi) / max(|xi|, 0.5))`
/// - 5 stack-ratio anchors `asinh((ut(xi) - xi) / max(|xi|, 0.5))`
/// - 1 unbounded `asinh(ln BF_call(s))`
/// - 1 tie curvature `ut(0.5) - 0.5`
/// - 1 KO bounty boundary step `asinh(ut(1+s) - ut((1+s)^-))`
/// - 1 bust cliff boundary step `asinh(ut((-s)^+) - ut(-s))`
pub const KAPPA_V16_DIM: usize = 14;

/// Dimension of `PDRCR002-ICM` state-tower curve shape vector `kappa_cr12`:
/// 5 pot-scaled anchors + 5 stack-ratio anchors + `delta_KO` + `delta_bust`.
pub const KAPPA_CR_DIM: usize = 12;

/// Number of knots in `HuUtilityCurve` (65 evenly-spaced interior/endpoint knots over `[-s, 1+s]`).
pub const HU_CURVE_KNOTS: usize = 65;

/// Unified 1D Two-Player Utility Curve Oracle `(u_O(Delta), u_I(Delta))` over `Delta in [-S_eff, P + S_eff]`.
///
/// Exact sufficient statistic for ANY 2-player postflop subgame regardless of upstream table size
/// (2..9-max), payout structure (ChipEV, MH-ICM, FGS-1/2, Satellites, PKO/Mystery Bounty, or Capped Rake):
/// - **Strictly independently affine-invariant**: normalized in `f64` with NO unscaled chip tiebreaker
///   and NO cross-player `w_O / w_I` mixing in any curve primitive. Under `(u_O, u_I) -> (a_O u_O + b_O, a_I u_I + b_I)`:
///   - Power-of-2 scales `(2^{k_O}, 0, 2^{k_I}, 0)`: literally `0.000000` (0 ULPs) after `f32` cast.
///   - Arbitrary adversarial `(a_O, b_O, a_I, b_I)`: `< 1e-6` worst-case.
/// - **Explicit boundary one-sided limits**: preserves sharp PKO/Mystery Bounty KO jump `delta_KO` at
///   `xi = 1 + s` and bust cliff `delta_bust` at `xi = -s` without any smoothing artifacts.
/// - **2D Convex Hull `conv(Gamma)`**: exact physical bystander feasibility without fragile `w_O / w_I`
///   Lagrange blowup, reducing identically to ChipEV zero-sum `E[V_O] + E[V_I] = 1` when `Gamma` is linear!
#[derive(Debug, Clone)]
pub struct HuUtilityCurve {
    /// Effective stack-to-pot ratio `s = eff_stack / pot`.
    pub spr: f64,
    /// Normalized OOP curve knots `u_tilde_O(xi_k)` for `xi_k = -s + (k / 64) * (1 + 2s)`.
    /// Knot `0` is exact `-s` (bust), knot `64` is exact `1 + s` (all-in win / KO).
    pub u_o_knots: [f64; HU_CURVE_KNOTS],
    /// Normalized IP curve knots `u_tilde_I(xi_k)` for IP's own chip share `xi_k in [-s, 1 + s]`.
    pub u_i_knots: [f64; HU_CURVE_KNOTS],
    /// Continuous one-sided limit at `xi = (-s)^+` (just surviving without busting).
    pub u_o_bust_plus: f64,
    pub u_i_bust_plus: f64,
    /// Continuous one-sided limit at `xi = (1 + s)^-` (winning max pot without triggering KO step).
    pub u_o_ko_minus: f64,
    pub u_i_ko_minus: f64,
    /// Exact affine map back to solver utility units: `u_solver_p = u_fold_p + d_eff_p * u_tilde_p`.
    pub u_fold_oop: f64,
    pub u_fold_ip: f64,
    pub d_eff_oop: f64,
    pub d_eff_ip: f64,
    pub is_chipev: bool,
    /// Precomputed 2D convex hull vertices `(u_tilde_O, u_tilde_I)` of `Gamma` (CCW order).
    pub hull_2d: Vec<(f64, f64)>,
}

impl HuUtilityCurve {
    /// Exact zero-rake ChipEV linear curve (`u_tilde_p(xi) == xi` everywhere).
    pub fn chipev(leaf_pot: u32, eff_stack: u32, oop_total_commit: u32, ip_total_commit: u32) -> Self {
        let p = leaf_pot.max(1) as f64;
        let s = eff_stack as f64 / p;
        let mut u_o = [0.0f64; HU_CURVE_KNOTS];
        let mut u_i = [0.0f64; HU_CURVE_KNOTS];
        let step = (1.0 + 2.0 * s) / ((HU_CURVE_KNOTS - 1) as f64);
        for k in 0..HU_CURVE_KNOTS {
            let xi = -s + (k as f64) * step;
            u_o[k] = xi;
            u_i[k] = xi;
        }
        Self {
            spr: s,
            u_o_knots: u_o,
            u_i_knots: u_i,
            u_o_bust_plus: -s,
            u_i_bust_plus: -s,
            u_o_ko_minus: 1.0 + s,
            u_i_ko_minus: 1.0 + s,
            u_fold_oop: -(oop_total_commit as f64),
            u_fold_ip: -(ip_total_commit as f64),
            d_eff_oop: p,
            d_eff_ip: p,
            is_chipev: true,
            hull_2d: vec![(-s, 1.0 + s), (1.0 + s, -s)],
        }
    }

    /// Construct from ANY smooth 2-player utility function `u_fn(oop_end_stack, ip_end_stack) -> (u_o, u_i)`.
    pub fn from_utility_fn(
        leaf_pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        u_fn: impl Fn(f64, f64) -> (f64, f64),
    ) -> Self {
        Self::from_utility_fn_with_jumps(leaf_pot, oop_stack, ip_stack, u_fn, 0.0, 0.0, 0.0, 0.0)
    }

    /// Construct from ANY 2-player utility function PLUS explicit raw boundary discontinuity jumps
    /// (in the same solver utility units as `u_fn`!):
    /// - `ko_jump_o / ko_jump_i`: step bonus added strictly at exact `xi_p = 1 + s` (PKO / Mystery Bounty KO!)
    /// - `bust_drop_o / bust_drop_i`: extra cliff drop strictly at exact `xi_p = -s` (bust penalty!)
    #[allow(clippy::too_many_arguments)]
    pub fn from_utility_fn_with_jumps(
        leaf_pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        u_fn: impl Fn(f64, f64) -> (f64, f64),
        ko_jump_o: f64,
        ko_jump_i: f64,
        bust_drop_o: f64,
        bust_drop_i: f64,
    ) -> Self {
        Self::from_utility_fn_with_jumps_and_scale(
            leaf_pot,
            oop_stack,
            ip_stack,
            u_fn,
            ko_jump_o,
            ko_jump_i,
            bust_drop_o,
            bust_drop_i,
            0.0,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_utility_fn_with_jumps_and_scale(
        leaf_pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        u_fn: impl Fn(f64, f64) -> (f64, f64),
        ko_jump_o: f64,
        ko_jump_i: f64,
        bust_drop_o: f64,
        bust_drop_i: f64,
        scale_hint_o: f64,
        scale_hint_i: f64,
    ) -> Self {
        Self::from_utility_fn_with_jumps_and_scale_ex(
            leaf_pot,
            oop_stack,
            ip_stack,
            u_fn,
            ko_jump_o,
            ko_jump_i,
            bust_drop_o,
            bust_drop_i,
            scale_hint_o,
            scale_hint_i,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_utility_fn_with_jumps_and_scale_ex(
        leaf_pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        u_fn: impl Fn(f64, f64) -> (f64, f64),
        ko_jump_o: f64,
        ko_jump_i: f64,
        bust_drop_o: f64,
        bust_drop_i: f64,
        scale_hint_o: f64,
        scale_hint_i: f64,
        coarse_grid: bool,
    ) -> Self {
        let p = leaf_pot.max(1) as f64;
        let eff = oop_stack.min(ip_stack) as f64;
        let s = eff / p;
        let so0 = oop_stack as f64;
        let si0 = ip_stack as f64;

        let eval_cont = |xi_o: f64| -> (f64, f64) {
            let so = (so0 + xi_o * p).max(0.0);
            let si = (si0 + (1.0 - xi_o) * p).max(0.0);
            u_fn(so, si)
        };

        let (u_o_fold, u_i_win) = eval_cont(0.0);
        let (u_o_win, u_i_fold) = eval_cont(1.0);

        let mut raw_o = [0.0f64; HU_CURVE_KNOTS];
        let mut raw_i = [0.0f64; HU_CURVE_KNOTS];
        let step = (1.0 + 2.0 * s) / ((HU_CURVE_KNOTS - 1) as f64);
        let mut span_o = (u_o_win - u_o_fold).abs();
        let mut span_i = (u_i_win - u_i_fold).abs();

        let stride = if coarse_grid { 4usize } else { 1usize };
        let mut k = 0usize;
        loop {
            let (uo, ui) = if k == 0 {
                // Exact bust endpoint `xi_o = -s`: zero float cancellation dust on OOP stack!
                u_fn((so0 - eff).max(0.0), si0 + p + eff)
            } else if k == HU_CURVE_KNOTS - 1 {
                // Exact KO endpoint `xi_o = 1 + s`: zero float cancellation dust on IP stack!
                u_fn(so0 + p + eff, (si0 - eff).max(0.0))
            } else {
                let xi_o = -s + (k as f64) * step;
                eval_cont(xi_o)
            };
            raw_o[k] = uo;
            // IP's own chip share at OOP's `xi_o` is `xi_i = 1 - xi_o`, which corresponds to knot `64 - k`.
            raw_i[HU_CURVE_KNOTS - 1 - k] = ui;
            span_o = span_o.max((uo - u_o_fold).abs());
            span_i = span_i.max((ui - u_i_fold).abs());
            if k == HU_CURVE_KNOTS - 1 {
                break;
            }
            k = (k + stride).min(HU_CURVE_KNOTS - 1);
        }
        if stride > 1 {
            let mut a = 0usize;
            while a < HU_CURVE_KNOTS - 1 {
                let b = (a + stride).min(HU_CURVE_KNOTS - 1);
                let den = (b - a) as f64;
                let (ao, bo) = (raw_o[a], raw_o[b]);
                let (ai, bi) = (
                    raw_i[HU_CURVE_KNOTS - 1 - a],
                    raw_i[HU_CURVE_KNOTS - 1 - b],
                );
                for m in (a + 1)..b {
                    let t = (m - a) as f64 / den;
                    raw_o[m] = ao + t * (bo - ao);
                    raw_i[HU_CURVE_KNOTS - 1 - m] = ai + t * (bi - ai);
                }
                a = b;
            }
        }
        // Record continuous one-sided limits before applying boundary jumps
        let raw_o_bust_plus = raw_o[0];
        let raw_o_ko_minus = raw_o[HU_CURVE_KNOTS - 1];
        let raw_i_bust_plus = raw_i[0];
        let raw_i_ko_minus = raw_i[HU_CURVE_KNOTS - 1];

        // Apply exact boundary jumps strictly at endpoint knots `0` (-s) and `64` (1+s)
        raw_o[0] -= bust_drop_o;
        raw_o[HU_CURVE_KNOTS - 1] += ko_jump_o;
        raw_i[0] -= bust_drop_i;
        raw_i[HU_CURVE_KNOTS - 1] += ko_jump_i;
        span_o = span_o
            .max((raw_o[0] - u_o_fold).abs())
            .max((raw_o[HU_CURVE_KNOTS - 1] - u_o_fold).abs());
        span_i = span_i
            .max((raw_i[0] - u_i_fold).abs())
            .max((raw_i[HU_CURVE_KNOTS - 1] - u_i_fold).abs());

        // Scale-aware flatness detection (Astra R9 P1-3): use the underlying utility magnitude
        // (including subtracted baseline `scale_hint` for centered `IcmConfig`) so float noise around
        // zero-centered flat utilities can never blow up into a fake 1e6-range normalized curve!
        let max_abs_o = raw_o.iter().fold(u_o_fold.abs(), |m, &v| m.max(v.abs())).max(scale_hint_o);
        let max_abs_i = raw_i.iter().fold(u_i_fold.abs(), |m, &v| m.max(v.abs())).max(scale_hint_i);
        let flat_o = span_o == 0.0 || (max_abs_o > 0.0 && span_o <= 1e-12 * max_abs_o);
        let flat_i = span_i == 0.0 || (max_abs_i > 0.0 && span_i <= 1e-12 * max_abs_i);
        let d_o_eff = if flat_o {
            0.0
        } else {
            (u_o_win - u_o_fold).max(1e-6 * span_o)
        };
        let d_i_eff = if flat_i {
            0.0
        } else {
            (u_i_win - u_i_fold).max(1e-6 * span_i)
        };

        let mut u_o = [0.0f64; HU_CURVE_KNOTS];
        let mut u_i = [0.0f64; HU_CURVE_KNOTS];
        let mut max_lin_dev = 0.0f64;
        for k in 0..HU_CURVE_KNOTS {
            let xi = -s + (k as f64) * step;
            u_o[k] = if flat_o {
                0.0
            } else {
                (raw_o[k] - u_o_fold) / d_o_eff
            };
            u_i[k] = if flat_i {
                0.0
            } else {
                (raw_i[k] - u_i_fold) / d_i_eff
            };
            max_lin_dev = max_lin_dev
                .max((u_o[k] - xi).abs())
                .max((u_i[k] - xi).abs());
        }
        let u_o_bust_plus = if flat_o {
            0.0
        } else {
            (raw_o_bust_plus - u_o_fold) / d_o_eff
        };
        let u_o_ko_minus = if flat_o {
            0.0
        } else {
            (raw_o_ko_minus - u_o_fold) / d_o_eff
        };
        let u_i_bust_plus = if flat_i {
            0.0
        } else {
            (raw_i_bust_plus - u_i_fold) / d_i_eff
        };
        let u_i_ko_minus = if flat_i {
            0.0
        } else {
            (raw_i_ko_minus - u_i_fold) / d_i_eff
        };
        max_lin_dev = max_lin_dev
            .max((u_o_bust_plus - (-s)).abs())
            .max((u_o_ko_minus - (1.0 + s)).abs())
            .max((u_i_bust_plus - (-s)).abs())
            .max((u_i_ko_minus - (1.0 + s)).abs());
        // A flat/constant tournament utility curve (e.g., locked equal payouts `[1, 1]`) is NEVER ChipEV!
        let is_chipev = !flat_o && !flat_i && max_lin_dev < 1e-6;

        // Build exact 2D convex hull of `Gamma = {(u_tilde_O(xi), u_tilde_I(1 - xi))}`
        // Always include exact `xi in {0.0, 0.5, 1.0}` fold/tie anchors so deep-SPR 65-knot spacing
        // NEVER clips off exact `(0, 1)` or `(1, 0)` fold endpoints (Neon P2-3)!
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(HU_CURVE_KNOTS + 6);
        for k in 0..HU_CURVE_KNOTS {
            pts.push((u_o[k], u_i[HU_CURVE_KNOTS - 1 - k]));
        }
        pts.push((0.0, if flat_i { 0.0 } else { (u_i_win - u_i_fold) / d_i_eff }));
        pts.push((if flat_o { 0.0 } else { (u_o_win - u_o_fold) / d_o_eff }, 0.0));
        let (u_o_half, u_i_half) = eval_cont(0.5);
        pts.push((
            if flat_o { 0.0 } else { (u_o_half - u_o_fold) / d_o_eff },
            if flat_i { 0.0 } else { (u_i_half - u_i_fold) / d_i_eff },
        ));
        // Include one-sided boundary limit points as well
        pts.push((u_o_bust_plus, u_i_ko_minus));
        pts.push((u_o_ko_minus, u_i_bust_plus));
        let hull_2d = convex_hull_2d_monotone_chain(pts);

        Self {
            spr: s,
            u_o_knots: u_o,
            u_i_knots: u_i,
            u_o_bust_plus,
            u_i_bust_plus,
            u_o_ko_minus,
            u_i_ko_minus,
            u_fold_oop: u_o_fold,
            u_fold_ip: u_i_fold,
            d_eff_oop: d_o_eff,
            d_eff_ip: d_i_eff,
            is_chipev,
            hull_2d,
        }
    }

    pub fn from_icm(icm: &IcmConfig, leaf_pot: u32, oop_stack: u32, ip_stack: u32) -> Self {
        let eff = oop_stack.min(ip_stack);
        // PKO KO step occurs strictly at `xi_p = 1 + s` when winning all-in busts opponent (`opp_stack == eff`).
        let ko_o = if eff > 0 && ip_stack == eff && icm.pko_bounty_oop > 0.0 {
            icm.pko_bounty_oop * icm.utility_scale
        } else {
            0.0
        };
        let ko_i = if eff > 0 && oop_stack == eff && icm.pko_bounty_ip > 0.0 {
            icm.pko_bounty_ip * icm.utility_scale
        } else {
            0.0
        };
        let base_scale = icm
            .payouts
            .first()
            .copied()
            .unwrap_or(0.0)
            .abs()
            * icm.utility_scale;
        let scale_o = icm.oop_baseline.abs().max(base_scale);
        let scale_i = icm.ip_baseline.abs().max(base_scale);
        Self::from_utility_fn_with_jumps_and_scale(
            leaf_pot,
            oop_stack,
            ip_stack,
            |so, si| icm.terminal_utilities_f64_smooth(so, si),
            ko_o,
            ko_i,
            0.0,
            0.0,
            scale_o,
            scale_i,
        )
    }

    pub fn from_icm_at_commit(
        icm: &IcmConfig,
        leaf_pot: u32,
        oop_total_commit: u32,
        ip_total_commit: u32,
    ) -> Self {
        let true_oop_stack = (icm.oop_root_stack - oop_total_commit as f64)
            .max(0.0)
            .round() as u32;
        let true_ip_stack = (icm.ip_root_stack - ip_total_commit as f64)
            .max(0.0)
            .round() as u32;
        Self::from_icm(icm, leaf_pot, true_oop_stack, true_ip_stack)
    }

    pub fn from_rake(
        rake: crate::RakeConfig,
        leaf_pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        oop_total_commit: u32,
        ip_total_commit: u32,
    ) -> Self {
        if !rake.is_raked() {
            return Self::chipev(leaf_pot, oop_stack.min(ip_stack), oop_total_commit, ip_total_commit);
        }
        let so0 = oop_stack as f64;
        let si0 = ip_stack as f64;
        let p0 = leaf_pot as f64;
        let oc = oop_total_commit as f64;
        let ic = ip_total_commit as f64;
        Self::from_utility_fn(leaf_pot, oop_stack, ip_stack, |so, si| {
            let extra = (so0 - so).max(si0 - si).max(0.0);
            let final_pot = (p0 + 2.0 * extra).round() as u32;
            let r = rake.rake_for_pot(final_pot, false) as f64;
            let gain_o = so - so0;
            let gain_i = si - si0;
            let (ro, ri) = if (gain_o - gain_i).abs() < 1e-6 {
                (0.5 * r, 0.5 * r)
            } else if gain_o > gain_i {
                (r, 0.0)
            } else {
                (0.0, r)
            };
            (gain_o - oc - ro, gain_i - ic - ri)
        })
    }

    /// Evaluate pot-normalized `u_tilde_p(xi)` for player `is_oop` at `xi in [-s, 1 + s]`.
    /// Uses continuous one-sided limits for interior interpolation and exact endpoint knots at `-s` and `1 + s`.
    #[inline]
    pub fn u_tilde(&self, is_oop: bool, xi: f64) -> f64 {
        let s = self.spr;
        let x = xi.clamp(-s, 1.0 + s);
        if self.is_chipev {
            return x;
        }
        let (knots, bust_plus, ko_minus) = if is_oop {
            (&self.u_o_knots, self.u_o_bust_plus, self.u_o_ko_minus)
        } else {
            (&self.u_i_knots, self.u_i_bust_plus, self.u_i_ko_minus)
        };
        let span = 1.0 + 2.0 * s;
        if span <= 1e-12 {
            return knots[0];
        }
        if x <= -s + 1e-12 {
            return knots[0];
        }
        if x >= 1.0 + s - 1e-12 {
            return knots[HU_CURVE_KNOTS - 1];
        }
        let pos = ((x + s) / span) * ((HU_CURVE_KNOTS - 1) as f64);
        let idx = (pos.floor() as usize).min(HU_CURVE_KNOTS - 2);
        let t = (pos - idx as f64).clamp(0.0, 1.0);
        // Interior segments touching endpoints interpolate from continuous limits (`bust_plus`, `ko_minus`)
        // so PKO/bust step jumps happen strictly AT the boundary, never bleeding into interior sizes!
        let y0 = if idx == 0 { bust_plus } else { knots[idx] };
        let y1 = if idx + 1 == HU_CURVE_KNOTS - 1 {
            ko_minus
        } else {
            knots[idx + 1]
        };
        y0 + t * (y1 - y0)
    }

    #[inline]
    pub fn is_flat_oop(&self) -> bool {
        self.d_eff_oop <= 0.0
    }

    #[inline]
    pub fn is_flat_ip(&self) -> bool {
        self.d_eff_ip <= 0.0
    }

    #[inline]
    pub fn is_flat(&self, is_oop: bool) -> bool {
        if is_oop {
            self.is_flat_oop()
        } else {
            self.is_flat_ip()
        }
    }

    #[inline]
    pub fn u_max(&self, is_oop: bool) -> f64 {
        if self.is_flat(is_oop) {
            return 0.0;
        }
        let v = if is_oop {
            self.u_o_knots[HU_CURVE_KNOTS - 1]
        } else {
            self.u_i_knots[HU_CURVE_KNOTS - 1]
        };
        v.max(1.0)
    }

    #[inline]
    pub fn u_ko_minus(&self, is_oop: bool) -> f64 {
        if is_oop {
            self.u_o_ko_minus
        } else {
            self.u_i_ko_minus
        }
    }

    /// Raw KO bounty step `u_tilde_p(1+s) - u_tilde_p((1+s)^-)` (`0.0` for all smooth games).
    #[inline]
    pub fn delta_ko_raw(&self, is_oop: bool) -> f64 {
        if self.is_chipev {
            return 0.0;
        }
        let (end, minus) = if is_oop {
            (self.u_o_knots[HU_CURVE_KNOTS - 1], self.u_o_ko_minus)
        } else {
            (self.u_i_knots[HU_CURVE_KNOTS - 1], self.u_i_ko_minus)
        };
        (end - minus).max(0.0)
    }

    /// Unbounded smooth KO step feature `asinh(delta_ko_raw)` (`0.0` in ChipEV/MH-ICM).
    #[inline]
    pub fn delta_ko(&self, is_oop: bool) -> f64 {
        self.delta_ko_raw(is_oop).asinh()
    }

    /// Unbounded smooth bust cliff feature `asinh(u_tilde_p((-s)^+) - u_tilde_p(-s))` (`0.0` in smooth games).
    #[inline]
    pub fn delta_bust(&self, is_oop: bool) -> f64 {
        if self.is_chipev {
            return 0.0;
        }
        let (bust, plus) = if is_oop {
            (self.u_o_knots[0], self.u_o_bust_plus)
        } else {
            (self.u_i_knots[0], self.u_i_bust_plus)
        };
        (plus - bust).max(0.0).asinh()
    }

    /// Smooth satellite ceiling slope `alpha_ceil_p = (u_tilde_p((1+s)^-) - 1.0) / max(s, 1e-4)`
    /// (`1.0` identically in ChipEV; `~0.004` on a locked 90BB satellite stack!).
    #[inline]
    pub fn alpha_ceil(&self, is_oop: bool) -> f64 {
        if self.is_chipev || self.spr <= 1e-6 {
            return 1.0;
        }
        ((self.u_ko_minus(is_oop) - 1.0).max(0.0)) / self.spr.max(1e-4)
    }

    /// Primitive 1: Exact Local Call-vs-Fold Bubble Factor `asinh(ln BF_call_p(f))` (`0.0` in ChipEV!).
    #[inline]
    pub fn ell_bf_call(&self, is_oop: bool, f_raw: f64) -> f64 {
        if self.is_chipev || self.spr <= 1e-6 || f_raw <= 1e-6 {
            return 0.0;
        }
        let f = f_raw.clamp(1e-4_f64.min(self.spr), self.spr);
        let loss_per_chip = (-self.u_tilde(is_oop, -f)).max(1e-12) / f;
        let gain_per_chip = self.u_tilde(is_oop, 1.0 + f).max(1e-12) / (1.0 + f);
        let bf = (loss_per_chip / gain_per_chip).clamp(1e-4, 1e4);
        bf.ln().asinh()
    }

    /// Primitive 2: Exact Local Calling Risk Premium `eq_call_p(f) - f/(1+2f)` (`0.0` in ChipEV!).
    #[inline]
    pub fn calling_risk_premium(&self, is_oop: bool, f_raw: f64) -> f64 {
        if self.is_chipev || self.spr <= 1e-6 || f_raw <= 1e-6 {
            return 0.0;
        }
        let f = f_raw.clamp(1e-4_f64.min(self.spr), self.spr);
        let u_win = self.u_tilde(is_oop, 1.0 + f);
        let u_lose = self.u_tilde(is_oop, -f);
        let denom = (u_win - u_lose).max(1e-12);
        let eq_call = (-u_lose / denom).clamp(0.0, 1.0);
        eq_call - (f / (1.0 + 2.0 * f))
    }

    /// Primitive 3: Exact Local Satellite Ceiling / Bounty Slope Deviation `asinh((u(1+f) - 1)/f - 1)` (`0.0` in ChipEV!).
    #[inline]
    pub fn sigma_sat(&self, is_oop: bool, f_raw: f64) -> f64 {
        if self.is_chipev || self.spr <= 1e-6 || f_raw <= 1e-6 {
            return 0.0;
        }
        let f = f_raw.clamp(1e-4_f64.min(self.spr), self.spr);
        let slope = (self.u_tilde(is_oop, 1.0 + f) - 1.0) / f;
        (slope - 1.0).asinh()
    }

    /// Primitive 4: Strictly Affine-Invariant Per-Player Local Concavity Tax (`0.0` in ChipEV!).
    #[inline]
    pub fn c_tax(&self, is_oop: bool, f_raw: f64) -> f64 {
        if self.is_chipev || self.spr <= 1e-6 || f_raw <= 1e-6 {
            return 0.0;
        }
        let f = f_raw.clamp(1e-4_f64.min(self.spr), self.spr);
        let mid = 0.5 * (self.u_tilde(is_oop, 1.0 + f) + self.u_tilde(is_oop, -f));
        let u_half = self.u_tilde(is_oop, 0.5);
        (mid - u_half) / (0.5 + f)
    }

    /// `PDRCR002-ICM` 12-dim unbounded `asinh` state curve shape vector (`0.0` identically in ChipEV!).
    pub fn kappa_cr12(&self, is_oop: bool) -> [f32; KAPPA_CR_DIM] {
        if self.is_chipev {
            return [0.0; KAPPA_CR_DIM];
        }
        let s = self.spr;
        let mut out = [0.0f32; KAPPA_CR_DIM];
        let pot_anchors = [-1.0f64, -0.5, 0.5, 1.5, 2.5];
        for (i, &a) in pot_anchors.iter().enumerate() {
            let xi = a.clamp(-s, 1.0 + s);
            let dev = (self.u_tilde(is_oop, xi) - xi) / xi.abs().max(0.5);
            out[i] = dev.asinh() as f32;
        }
        let stack_anchors = [-0.25 * s, -0.50 * s, -s, 1.0 + 0.50 * s, 1.0 + s];
        for (i, &xi) in stack_anchors.iter().enumerate() {
            let dev = (self.u_tilde(is_oop, xi) - xi) / xi.abs().max(0.5);
            out[5 + i] = dev.asinh() as f32;
        }
        out[10] = self.delta_ko(is_oop) as f32;
        out[11] = self.delta_bust(is_oop) as f32;
        out
    }

    /// `PDRVN016-ICM` 14-dim unbounded `asinh` risk vector (`0.0` identically in ChipEV!).
    pub fn kappa_v16(&self, is_oop: bool) -> [f32; KAPPA_V16_DIM] {
        if self.is_chipev {
            return [0.0; KAPPA_V16_DIM];
        }
        let c12 = self.kappa_cr12(is_oop);
        let mut out = [0.0f32; KAPPA_V16_DIM];
        out[..10].copy_from_slice(&c12[..10]);
        out[10] = self.ell_bf_call(is_oop, self.spr) as f32;
        out[11] = (self.u_tilde(is_oop, 0.5) - 0.5) as f32;
        out[12] = c12[10];
        out[13] = c12[11];
        out
    }

    /// Global 28-dim strictly independently affine-invariant risk vector `[kappa_oop(14), kappa_ip(14)]`.
    #[inline]
    pub fn risk_global_28(&self) -> [f32; 2 * KAPPA_V16_DIM] {
        let mut out = [0.0f32; 2 * KAPPA_V16_DIM];
        out[..KAPPA_V16_DIM].copy_from_slice(&self.kappa_v16(true));
        out[KAPPA_V16_DIM..].copy_from_slice(&self.kappa_v16(false));
        out
    }

    /// Role-ordered 28-dim risk vector `[kappa_own(14), kappa_opp(14)]`.
    #[inline]
    pub fn risk_role_28(&self, is_oop: bool) -> [f32; 2 * KAPPA_V16_DIM] {
        let mut out = [0.0f32; 2 * KAPPA_V16_DIM];
        let ko = self.kappa_v16(true);
        let ki = self.kappa_v16(false);
        if is_oop {
            out[..KAPPA_V16_DIM].copy_from_slice(&ko);
            out[KAPPA_V16_DIM..].copy_from_slice(&ki);
        } else {
            out[..KAPPA_V16_DIM].copy_from_slice(&ki);
            out[KAPPA_V16_DIM..].copy_from_slice(&ko);
        }
        out
    }

    /// Map pot-normalized conditional utility `u_tilde_p` to solver CFV (`opp_mass * (u_fold + d_eff * u_tilde)`).
    #[inline]
    pub fn to_solver_cfv_oop(&self, u_tilde_oop: f32, opp_mass: f32) -> f32 {
        (opp_mass as f64 * (self.u_fold_oop + self.d_eff_oop * u_tilde_oop as f64)) as f32
    }

    #[inline]
    pub fn to_solver_cfv_ip(&self, u_tilde_ip: f32, opp_mass: f32) -> f32 {
        (opp_mass as f64 * (self.u_fold_ip + self.d_eff_ip * u_tilde_ip as f64)) as f32
    }

    /// Project a 2D range-mean utility pair `(bar_v_O, bar_v_I)` onto the exact feasible region
    /// Exact box-clipped feasible 2D payoff convex hull `conv(Gamma) ∩ ([0, u_max_O] x [0, u_max_I])`
    /// in CCW order (used identically by Rust projection and `.pdrtc2` serialization; Neon P1-1!).
    pub fn clipped_hull_2d(&self) -> Vec<(f64, f64)> {
        if self.is_flat_oop() && self.is_flat_ip() {
            return vec![(0.0, 0.0)];
        }
        let hi_o = self.u_max(true);
        let hi_i = self.u_max(false);
        let mut clipped = clip_polygon_to_box(&self.hull_2d, 0.0, hi_o, 0.0, hi_i);
        clipped.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-12 && (a.1 - b.1).abs() < 1e-12);
        if clipped.len() >= 2 {
            let first = clipped[0];
            let last = *clipped.last().unwrap();
            if (first.0 - last.0).abs() < 1e-12 && (first.1 - last.1).abs() < 1e-12 {
                clipped.pop();
            }
        }
        clipped
    }

    /// `K = conv(Gamma) \cap ([0, u_max_O] x [0, u_max_I])` in unweighted `(u_tilde_O, u_tilde_I)` space!
    /// - Strictly independently affine-invariant (zero dependence on `w_O, w_I`).
    /// - Reduces identically to `bar_v_O + bar_v_I = 1.0` in ChipEV!
    pub fn project_range_means_to_hull(&self, v_o: f64, v_i: f64) -> (f64, f64) {
        if self.is_flat_oop() && self.is_flat_ip() {
            return (0.0, 0.0);
        }
        let hi_o = self.u_max(true);
        let hi_i = self.u_max(false);
        if self.is_chipev {
            // Exact orthogonal projection onto segment `x + y = 1` clipped to `[0, hi_o] x [0, hi_i]`.
            let diff = 0.5 * (v_o + v_i - 1.0);
            let xo = (v_o - diff).clamp(0.0, hi_o.min(1.0));
            return (xo, 1.0 - xo);
        }
        // Clip hull polygon to box `[0, hi_o] x [0, hi_i]` via Sutherland-Hodgman, then project!
        let poly = self.clipped_hull_2d();
        if poly.is_empty() {
            return (v_o.clamp(0.0, hi_o), v_i.clamp(0.0, hi_i));
        }
        let (px, py) = if point_in_convex_polygon((v_o, v_i), &poly) {
            (v_o, v_i)
        } else {
            nearest_point_on_polygon_boundary((v_o, v_i), &poly)
        };
        (px.clamp(0.0, hi_o), py.clamp(0.0, hi_i))
    }

    /// Decoupled 1D box-clamped translation shifting `(pred_oop, pred_ip)` so their weighted means
    /// hit exact `conv(Gamma)` projection `(target_o, target_i)` while preserving per-combo box bounds
    /// `[0, u_max_p]` and strict independent affine invariance!
    pub fn project_combos_to_conv_gamma(
        &self,
        pred_oop: &mut [f32],
        pred_ip: &mut [f32],
        weight_oop: &[f32],
        weight_ip: &[f32],
        pair_mass: f32,
    ) {
        if pair_mass <= 1e-12 {
            return;
        }
        let pm = pair_mass as f64;
        let hi_o = self.u_max(true);
        let hi_i = self.u_max(false);
        let mut mean_o = 0.0f64;
        for (&p, &w) in pred_oop.iter().zip(weight_oop.iter()) {
            mean_o += (w as f64) * (p as f64).clamp(0.0, hi_o);
        }
        mean_o /= pm;
        let mut mean_i = 0.0f64;
        for (&p, &w) in pred_ip.iter().zip(weight_ip.iter()) {
            mean_i += (w as f64) * (p as f64).clamp(0.0, hi_i);
        }
        mean_i /= pm;
        let (tgt_o, tgt_i) = self.project_range_means_to_hull(mean_o, mean_i);
        shift_1d_box_clamped(pred_oop, weight_oop, pm, tgt_o, 0.0, hi_o);
        shift_1d_box_clamped(pred_ip, weight_ip, pm, tgt_i, 0.0, hi_i);
    }
}

fn shift_1d_box_clamped(
    preds: &mut [f32],
    weights: &[f32],
    pair_mass: f64,
    target_mean: f64,
    lo: f64,
    hi: f64,
) {
    let target = target_mean * pair_mass;
    let eval = |delta: f64| -> f64 {
        let mut s = 0.0f64;
        for (&p, &w) in preds.iter().zip(weights.iter()) {
            if w > 0.0 {
                s += (w as f64) * (p as f64 + delta).clamp(lo, hi);
            }
        }
        s
    };
    let cur = eval(0.0);
    if (cur - target).abs() <= 1e-9 * pair_mass {
        for p in preds.iter_mut() {
            *p = (*p as f64).clamp(lo, hi) as f32;
        }
        return;
    }
    let delta0 = target_mean - cur / pair_mass;
    let mut all_in = true;
    for (&p, &w) in preds.iter().zip(weights.iter()) {
        if w > 0.0 {
            let v = p as f64 + delta0;
            if v < lo || v > hi {
                all_in = false;
                break;
            }
        }
    }
    let delta = if all_in {
        delta0
    } else {
        let mut d_lo = delta0 - (hi - lo).max(1.0);
        let mut d_hi = delta0 + (hi - lo).max(1.0);
        for _ in 0..12 {
            if eval(d_lo) <= target {
                break;
            }
            d_lo -= (d_hi - d_lo).max(1.0);
        }
        for _ in 0..12 {
            if eval(d_hi) >= target {
                break;
            }
            d_hi += (d_hi - d_lo).max(1.0);
        }
        for _ in 0..32 {
            let mid = 0.5 * (d_lo + d_hi);
            if eval(mid) < target {
                d_lo = mid;
            } else {
                d_hi = mid;
            }
        }
        0.5 * (d_lo + d_hi)
    };
    for p in preds.iter_mut() {
        *p = (*p as f64 + delta).clamp(lo, hi) as f32;
    }
}

fn cross_2d(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

fn convex_hull_2d_monotone_chain(mut pts: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-12 && (a.1 - b.1).abs() < 1e-12);
    if pts.len() <= 2 {
        return pts;
    }
    let mut lower: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross_2d(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 1e-12 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross_2d(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 1e-12 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn clip_polygon_halfplane(
    poly: &[(f64, f64)],
    inside: impl Fn((f64, f64)) -> bool,
    intersect: impl Fn((f64, f64), (f64, f64)) -> (f64, f64),
) -> Vec<(f64, f64)> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let mut s = *poly.last().unwrap();
    let mut s_in = inside(s);
    for &e in poly {
        let e_in = inside(e);
        if e_in {
            if !s_in {
                out.push(intersect(s, e));
            }
            out.push(e);
        } else if s_in {
            out.push(intersect(s, e));
        }
        s = e;
        s_in = e_in;
    }
    out
}

fn clip_polygon_to_box(
    poly: &[(f64, f64)],
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
) -> Vec<(f64, f64)> {
    let p = clip_polygon_halfplane(
        poly,
        |q| q.0 >= xmin - 1e-12,
        |a, b| {
            let t = (xmin - a.0) / (b.0 - a.0);
            (xmin, a.1 + t * (b.1 - a.1))
        },
    );
    let p = clip_polygon_halfplane(
        &p,
        |q| q.0 <= xmax + 1e-12,
        |a, b| {
            let t = (xmax - a.0) / (b.0 - a.0);
            (xmax, a.1 + t * (b.1 - a.1))
        },
    );
    let p = clip_polygon_halfplane(
        &p,
        |q| q.1 >= ymin - 1e-12,
        |a, b| {
            let t = (ymin - a.1) / (b.1 - a.1);
            (a.0 + t * (b.0 - a.0), ymin)
        },
    );
    clip_polygon_halfplane(
        &p,
        |q| q.1 <= ymax + 1e-12,
        |a, b| {
            let t = (ymax - a.1) / (b.1 - a.1);
            (a.0 + t * (b.0 - a.0), ymax)
        },
    )
}

fn point_in_convex_polygon(pt: (f64, f64), poly: &[(f64, f64)]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    // Carbon R9 P1-1 / Astra R9 P2-2 / Neon P2-2:
    // 1. Reject 1D collinear / zero-area degenerate polygons (`area2.abs() <= 1e-12`),
    // 2. Enforce exact bounding-box inclusion (prevents thin-sliver leaks like `(1.8, -0.8)`!),
    // 3. Scale half-plane tolerance by edge length (`-1e-11 * edge_len`).
    let mut area2 = 0.0f64;
    let mut xmin = poly[0].0;
    let mut xmax = poly[0].0;
    let mut ymin = poly[0].1;
    let mut ymax = poly[0].1;
    for &(x, y) in &poly[1..] {
        xmin = xmin.min(x);
        xmax = xmax.max(x);
        ymin = ymin.min(y);
        ymax = ymax.max(y);
    }
    if pt.0 < xmin - 1e-11 || pt.0 > xmax + 1e-11 || pt.1 < ymin - 1e-11 || pt.1 > ymax + 1e-11 {
        return false;
    }
    for i in 1..(poly.len() - 1) {
        area2 += cross_2d(poly[0], poly[i], poly[i + 1]);
    }
    if area2.abs() <= 1e-12 {
        return false;
    }
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let edge_len = (b.0 - a.0).hypot(b.1 - a.1).max(1e-12);
        if cross_2d(a, b, pt) < -1e-11 * edge_len {
            return false;
        }
    }
    true
}

fn nearest_point_on_polygon_boundary(pt: (f64, f64), poly: &[(f64, f64)]) -> (f64, f64) {
    if poly.len() == 1 {
        return poly[0];
    }
    let mut best = poly[0];
    let mut best_d2 = f64::INFINITY;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let len2 = dx * dx + dy * dy;
        let t = if len2 <= 1e-18 {
            0.0
        } else {
            (((pt.0 - a.0) * dx + (pt.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
        };
        let q = (a.0 + t * dx, a.1 + t * dy);
        let d2 = (pt.0 - q.0).powi(2) + (pt.1 - q.1).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            best = q;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hu_utility_curve_g1_independent_affine_invariance_and_conv_gamma() {
        // 1. Extreme satellite bubble [90BB, 12BB, 10BB, 8BB], 3 seats [1, 1, 1] + PKO step jump!
        let sat = IcmConfig::new(400, 8_800, 1_000, vec![1_000.0, 800.0], vec![1.0, 1.0, 1.0]).unwrap();
        let base = HuUtilityCurve::from_utility_fn_with_jumps(
            400,
            8_800,
            1_000,
            |so, si| sat.raw_equities(so, si).unwrap(),
            0.08,
            0.0,
            0.0,
            0.03,
        );
        // (a) Independent power-of-2 scaling `(a_O = 2^13, a_I = 2^-9, b = 0)`: MUST BE 0.000000 (0 ULPs)!
        let ao_p2 = (1u64 << 13) as f64;
        let ai_p2 = 1.0 / ((1u64 << 9) as f64);
        let scaled_p2 = HuUtilityCurve::from_utility_fn_with_jumps(
            400,
            8_800,
            1_000,
            |so, si| {
                let (uo, ui) = sat.raw_equities(so, si).unwrap();
                (ao_p2 * uo, ai_p2 * ui)
            },
            ao_p2 * 0.08,
            0.0,
            0.0,
            ai_p2 * 0.03,
        );
        assert_eq!(base.kappa_v16(true), scaled_p2.kappa_v16(true), "power-of-2 affine OOP kappa must be bit-exact 0 ULPs");
        assert_eq!(base.kappa_v16(false), scaled_p2.kappa_v16(false), "power-of-2 affine IP kappa must be bit-exact 0 ULPs");
        for f in [0.15, 0.33, 0.75, 1.5, 2.5] {
            for is_oop in [true, false] {
                assert_eq!(base.ell_bf_call(is_oop, f) as f32, scaled_p2.ell_bf_call(is_oop, f) as f32);
                assert_eq!(base.calling_risk_premium(is_oop, f) as f32, scaled_p2.calling_risk_premium(is_oop, f) as f32);
                assert_eq!(base.sigma_sat(is_oop, f) as f32, scaled_p2.sigma_sat(is_oop, f) as f32);
                assert_eq!(base.c_tax(is_oop, f) as f32, scaled_p2.c_tax(is_oop, f) as f32);
            }
        }
        // (b) Arbitrary adversarial `(a_O = 7.319, b_O = +1342.7, a_I = 0.00137, b_I = -88.4)`: `< 1e-6`!
        let (ao, bo, ai, bi) = (7.319f64, 1342.7f64, 0.00137f64, -88.4f64);
        let adv = HuUtilityCurve::from_utility_fn_with_jumps(
            400,
            8_800,
            1_000,
            |so, si| {
                let (uo, ui) = sat.raw_equities(so, si).unwrap();
                (ao * uo + bo, ai * ui + bi)
            },
            ao * 0.08,
            0.0,
            0.0,
            ai * 0.03,
        );
        for (a, b) in base.kappa_v16(true).iter().zip(adv.kappa_v16(true).iter()) {
            assert!((a - b).abs() < 1e-6, "adversarial OOP kappa diff {a} vs {b}");
        }
        for (a, b) in base.kappa_v16(false).iter().zip(adv.kappa_v16(false).iter()) {
            assert!((a - b).abs() < 1e-6, "adversarial IP kappa diff {a} vs {b}");
        }
        // Verify ChipEV identity: all curve primitives identically 0.0!
        let ce = HuUtilityCurve::chipev(1000, 5000, 500, 500);
        assert!(ce.is_chipev);
        assert_eq!(ce.kappa_v16(true), [0.0; KAPPA_V16_DIM]);
        assert_eq!(ce.kappa_cr12(false), [0.0; KAPPA_CR_DIM]);
        assert_eq!(ce.ell_bf_call(true, 0.75), 0.0);
        assert_eq!(ce.calling_risk_premium(false, 1.5), 0.0);
        assert_eq!(ce.sigma_sat(true, 1.0), 0.0);
        assert_eq!(ce.c_tax(false, 0.5), 0.0);
        // Verify conv(Gamma) projection reduces to exact zero-sum in ChipEV
        let mut po = vec![0.40f32, 0.60, 0.80];
        let mut pi = vec![0.50f32, 0.60, 0.70];
        let w = vec![1.0f32 / 3.0; 3];
        ce.project_combos_to_conv_gamma(&mut po, &mut pi, &w, &w, 1.0);
        let mo: f32 = po.iter().zip(&w).map(|(p, x)| p * x).sum();
        let mi: f32 = pi.iter().zip(&w).map(|(p, x)| p * x).sum();
        assert!((mo + mi - 1.0).abs() < 1e-6, "ChipEV conv(Gamma) sum={}", mo + mi);
        // Verify satellite conv(Gamma) projection keeps bystander feasibility & ordering!
        let mut po_s = vec![0.30f32, 0.50, 0.70];
        let mut pi_s = vec![0.60f32, 0.75, 0.90];
        base.project_combos_to_conv_gamma(&mut po_s, &mut pi_s, &w, &w, 1.0);
        assert!(po_s[0] < po_s[1] && po_s[1] < po_s[2]);
        assert!(pi_s[0] < pi_s[1] && pi_s[1] < pi_s[2]);

        // Astra R8 P0-1: Flat tournament utility curve (`payouts=[1, 1]` or one-sided locked ticket)
        // MUST preserve exact constant utility (`d_eff == 0`, `is_chipev == false`, `u_max == 0`,
        // `project_range_means_to_hull -> (0, 0)`), NEVER substituting linear ChipEV!
        let flat_both = HuUtilityCurve::from_utility_fn(200, 1900, 1900, |_, _| (1.0, 1.0));
        assert!(!flat_both.is_chipev);
        assert!(flat_both.is_flat_oop() && flat_both.is_flat_ip());
        assert_eq!(flat_both.d_eff_oop, 0.0);
        assert_eq!(flat_both.d_eff_ip, 0.0);
        assert_eq!(flat_both.u_max(true), 0.0);
        assert_eq!(flat_both.u_max(false), 0.0);
        assert_eq!(flat_both.project_range_means_to_hull(0.7, 0.6), (0.0, 0.0));
        assert_eq!(flat_both.to_solver_cfv_oop(0.99, 1.0), 1.0);
        assert_eq!(flat_both.to_solver_cfv_ip(0.99, 1.0), 1.0);

        let flat_one = HuUtilityCurve::from_utility_fn(200, 1900, 1900, |_, si| (1.0, si / 4000.0));
        assert!(!flat_one.is_chipev);
        assert!(flat_one.is_flat_oop() && !flat_one.is_flat_ip());
        assert_eq!(flat_one.d_eff_oop, 0.0);
        assert!(flat_one.d_eff_ip > 0.0);
        let (pfo, pfi) = flat_one.project_range_means_to_hull(0.8, 0.5);
        assert_eq!(pfo, 0.0);
        assert!((pfi - 0.5).abs() < 1e-12);
        // Carbon R9 P1-1 & Astra R9 P2-2: Collinear 1D hull endpoints MUST clamp strictly!
        assert_eq!(flat_one.project_range_means_to_hull(0.0, -5.0), (0.0, 0.0));
        let (c_o, c_i) = flat_one.project_range_means_to_hull(0.0, 999.0);
        assert_eq!(c_o, 0.0);
        assert!((c_i - 10.5).abs() < 1e-12, "expected 10.5, got {c_i}");
        // 2-player constant-sum nonlinear FGS-like collinear hull: (1.8, -0.8) MUST clamp to (1.0, 0.0)!
        let hu_nl = HuUtilityCurve::from_utility_fn(200, 200, 4000, |so, _si| {
            let t = (so / 4400.0).powi(2);
            (0.35 + 0.30 * t, 0.65 - 0.30 * t)
        });
        assert!(!hu_nl.is_chipev);
        let (nl_o, nl_i) = hu_nl.project_range_means_to_hull(1.8, -0.8);
        assert!(
            (nl_o - 1.0).abs() < 1e-12 && nl_i.abs() < 1e-12,
            "2p nonlinear collinear hull failed to clamp (1.8, -0.8): got ({nl_o}, {nl_i})"
        );

        // Astra R9 P1-3: Centered `IcmConfig::new` flat payouts at `0.1`, `1.0`, `1e8` AND
        // one-sided PKO bounty on flat payouts MUST stay exactly flat on flat seat(s)!
        for &pay in &[0.1f64, 1.0, 1e8] {
            let cfg_f = IcmConfig::new(200, 1900, 1900, vec![2000.0], vec![pay, pay, pay]).unwrap();
            let hc_f = HuUtilityCurve::from_icm(&cfg_f, 200, 1900, 1900);
            assert!(
                hc_f.is_flat_oop() && hc_f.is_flat_ip() && !hc_f.is_chipev,
                "centered IcmConfig flat pay={pay} failed: d_o={} d_i={}",
                hc_f.d_eff_oop,
                hc_f.d_eff_ip
            );
            assert_eq!(hc_f.u_max(true), 0.0);
            assert!(hc_f.u_o_knots.iter().all(|&x| x == 0.0));
        }
        let cfg_pko1 = IcmConfig::new(200, 1900, 1900, vec![2000.0], vec![0.1, 0.1, 0.1])
            .unwrap()
            .with_pko_bounties(200, 0.05, 0.0)
            .unwrap();
        let hc_pko1 = HuUtilityCurve::from_icm(&cfg_pko1, 200, 1900, 1900);
        assert!(
            !hc_pko1.is_flat_oop() && hc_pko1.is_flat_ip(),
            "one-sided PKO bounty on flat payout must keep OOP non-flat and IP flat!"
        );
        // Astra R9 P2-1: Legacy `LeafUtilityCurve` flat preservation!
        let lc_flat = LeafUtilityCurve::from_utility_fn(200, 1900, 1900, |_, _| (1.0, 1.0));
        assert!(!lc_flat.is_chipev);
        assert!((lc_flat.to_solver_cfv_oop(0.5, 1.0) - 1.0).abs() < 1e-6);
        assert!((lc_flat.to_solver_cfv_ip(0.5, 1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn leaf_utility_curve_chipev_identity_and_satellite_lock_kkt_stability() {
        // 1. ChipEV zero-curvature identity: kappa == 0, w == 0.5, tau == 0, c_leaf0 == 0.5
        let icm_hu = IcmConfig::new(400, 1800, 1800, vec![], vec![1.0]).unwrap();
        let c_hu = LeafUtilityCurve::from_icm(&icm_hu, 400, 1800, 1800);
        assert!(c_hu.is_chipev, "2-player WTA must satisfy is_chipev=true");
        for k in c_hu.kappa_oop.iter().chain(c_hu.kappa_ip.iter()) {
            assert!(k.abs() < 1e-5, "ChipEV kappa must be 0, got {k}");
        }
        assert!((c_hu.w_oop - 0.5).abs() < 1e-5);
        assert!((c_hu.s_min - 0.5).abs() < 1e-5 && (c_hu.s_max - 0.5).abs() < 1e-5);
        assert!(c_hu.tau_from_raw(0.6, 0.4, 2.5, 0.8).abs() < 1e-6);

        // 2. Carbon's Satellite Lock Gate: [90BB, 12BB, 10BB, 8BB], 3 equal seats [1, 1, 1]
        // OOP=90BB (nearly locked ticket, tiny marginal pot value) vs IP=12BB (bubble seat)!
        let sat = IcmConfig::new(
            400,
            8_800,
            1_000,
            vec![1_000.0, 800.0],
            vec![1.0, 1.0, 1.0],
        )
        .unwrap();
        let c_sat = LeafUtilityCurve::from_icm(&sat, 400, 8_800, 1_000);
        assert!(!c_sat.is_chipev);
        assert!(
            c_sat.w_oop < 0.08 && c_sat.w_ip > 0.92,
            "Locked 90BB satellite stack must have tiny KKT weight w_oop={:.4} vs w_ip={:.4}",
            c_sat.w_oop,
            c_sat.w_ip
        );
        // Perturb IP predictions by +0.05 pot and verify KKT projection barely touches OOP (<0.005p!)
        let mut po = vec![0.30f32, 0.50, 0.70];
        let mut pi = vec![0.40f32, 0.55, 0.75];
        let po_orig = po.clone();
        let w = vec![1.0f32 / 3.0; 3];
        let c_sd = c_sat.c_sd(0.5, 0.5);
        let tau = c_sat.tau_from_raw(0.5, 0.5, 0.3, 0.7);
        let target_sum = c_sd - tau;
        project_tourney_cons(&mut po, &mut pi, &w, &w, 1.0, &c_sat, target_sum);
        // Verify exact EV ordering on locked 90BB stack is 100% preserved & shift is tiny!
        assert!(po[0] < po[1] && po[1] < po[2]);
        for i in 0..3 {
            assert!(
                (po[i] - po_orig[i]).abs() < 0.02,
                "KKT weighted projection must NOT blow up locked 90BB stack! orig={} proj={}",
                po_orig[i],
                po[i]
            );
        }
        // Verify exact weighted conservation sum == c_sd - tau_pred!
        let sum_o: f32 = po.iter().zip(&w).map(|(p, x)| p * x).sum();
        let sum_i: f32 = pi.iter().zip(&w).map(|(p, x)| p * x).sum();
        let lhs = c_sat.w_oop * sum_o + c_sat.w_ip * sum_i;
        let rhs = target_sum;
        assert!(
            (lhs - rhs).abs() < 1e-5,
            "KKT conservation violated: lhs={lhs:.6} rhs={rhs:.6}"
        );
    }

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

        // Dust stack smaller than `ulp(total_chips)` must NEVER suffer catastrophic cancellation!
        let eq_dust = malmuth_harville_equities(&[4200.0, 1800.0, 1e-13], &[1.0, 1.0, 1.0]).unwrap();
        for s in 0..3 {
            assert!(
                (eq_dust[s] - 1.0).abs() < 1e-12,
                "dust-stack MH catastrophic cancellation seat {s}: got {:?}",
                eq_dust
            );
        }
        assert!((eq_dust.iter().sum::<f64>() - 3.0).abs() < 1e-12);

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

        // Carbon R10 P1-D: `IcmConfig::bubble_factors` scale invariance at `1e-13` and flat payouts `[1, 1]`!
        let (bf_cl_1, bf_med_1) =
            IcmConfig::bubble_factors(50.0, 30.0, &[20.0], &[0.65, 0.35], 30.0).unwrap();
        let (bf_cl_tiny, bf_med_tiny) =
            IcmConfig::bubble_factors(50.0, 30.0, &[20.0], &[0.65e-13, 0.35e-13], 30.0).unwrap();
        assert!(
            (bf_cl_tiny - bf_cl_1).abs() < 1e-9 && (bf_med_tiny - bf_med_1).abs() < 1e-9,
            "R10 P1-D tiny-scale BF mismatch: ({bf_cl_tiny}, {bf_med_tiny}) vs ({bf_cl_1}, {bf_med_1})"
        );
        let (bf_fl_o, bf_fl_i) =
            IcmConfig::bubble_factors(50.0, 30.0, &[], &[1.0, 1.0], 30.0).unwrap();
        assert!((bf_fl_o - 1.0).abs() < 1e-12 && (bf_fl_i - 1.0).abs() < 1e-12);

        // Carbon R10 P1-C: `LeafUtilityCurve` strict `[Utility]`-dimensional affine invariance & centered flat!
        let lc_small = LeafUtilityCurve::from_utility_fn(
            10_000,
            50_000,
            50_000,
            |so, si| (1e-14 * so, 1e-14 * si),
        );
        assert!(
            lc_small.is_chipev && (lc_small.delta_u_pot_oop - 1e-10).abs() < 1e-22 && (lc_small.u_max_oop - 6.0).abs() < 1e-5,
            "R10 P1-C small-utility LeafUtilityCurve collapsed: {lc_small:?}"
        );
        let mut icm_big_flat =
            IcmConfig::new(100, 500, 500, vec![], vec![1e8, 1e8]).unwrap();
        icm_big_flat.utility_scale = 1000.0;
        icm_big_flat.oop_baseline = 1e11;
        icm_big_flat.ip_baseline = 1e11;
        // Inject 1-ULP (~2e-5) interpolation noise onto a centered 1e11 flat curve!
        icm_big_flat.custom_curve = Some(vec![
            (0.0, 1e8, 1e8),
            (500.0, 1e8 + 2e-8, 1e8 - 2e-8),
            (1100.0, 1e8, 1e8),
        ]);
        let lc_big_flat = LeafUtilityCurve::from_icm(&icm_big_flat, 100, 500, 500);
        assert_eq!(lc_big_flat.delta_u_pot_oop, 0.0, "R10 P1-C centered 1e11 flat LeafUtilityCurve must stay flat");
        assert_eq!(lc_big_flat.delta_u_pot_ip, 0.0);
        assert_eq!(lc_big_flat.u_max_oop, 0.0);
        assert!(!lc_big_flat.is_chipev);

        // Neon P2-2: Thin sliver polygon `area2 = 5e-12` MUST reject exterior `(1.8, -0.8)`!
        let sliver = vec![(0.0, 1.0), (0.5, 0.5 - 5e-12), (1.0, 0.0)];
        assert!(
            !point_in_convex_polygon((1.8, -0.8), &sliver),
            "Neon P2-2: thin sliver must reject exterior point (1.8, -0.8)"
        );
        let q_sl = nearest_point_on_polygon_boundary((1.8, -0.8), &sliver);
        assert!((q_sl.0 - 1.0).abs() < 1e-12 && q_sl.1.abs() < 1e-12);

        // Neon P2-3: Deep-SPR (`SPR=22.5`) satellite hull MUST preserve exact `(1, 0)` and `(0, 1)` fold endpoints!
        let icm_deep_sat =
            IcmConfig::new(200, 4500, 4500, vec![4500.0, 500.0], vec![1.0, 1.0, 1.0]).unwrap();
        let hc_deep_sat = HuUtilityCurve::from_icm(&icm_deep_sat, 200, 4500, 4500);
        let (po1, pi1) = hc_deep_sat.project_range_means_to_hull(1.0, 0.0);
        let (po2, pi2) = hc_deep_sat.project_range_means_to_hull(0.0, 1.0);
        assert!(
            (po1 - 1.0).abs() < 1e-9 && pi1.abs() < 1e-9 && po2.abs() < 1e-9 && (pi2 - 1.0).abs() < 1e-9,
            "Neon P2-3 deep-SPR satellite clipped fold points: ({po1}, {pi1}), ({po2}, {pi2})"
        );
    }
}
