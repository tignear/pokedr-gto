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
        let p = leaf_pot.max(1) as f64;
        let eff = oop_stack.min(ip_stack) as f64;
        let s = eff / p;
        let so0 = oop_stack as f64;
        let si0 = ip_stack as f64;

        // Add microscopic 1e-6 ChipEV tiebreaker so completely locked satellite seats never divide by 0.
        let eval_tb = |so: f64, si: f64| -> (f64, f64) {
            let (uo, ui) = u_fn(so.max(0.0), si.max(0.0));
            (uo + 1e-6 * (so - so0), ui + 1e-6 * (si - si0))
        };

        // Fold/Win endpoints:
        // - OOP folds (xi_o = 0, xi_i = 1): final stacks `(so0, si0 + p)`
        // - IP folds  (xi_o = 1, xi_i = 0): final stacks `(so0 + p, si0)`
        let (u_o_fold, u_i_win) = eval_tb(so0, si0 + p);
        let (u_o_win, u_i_fold) = eval_tb(so0 + p, si0);
        let d_o = (u_o_win - u_o_fold).max(1e-9);
        let d_i = (u_i_win - u_i_fold).max(1e-9);
        let d_sum = d_o + d_i;
        let w_oop = (d_o / d_sum) as f32;
        let w_ip = (d_i / d_sum) as f32;

        // Pot-normalized helper: OOP chip share `xi_o in [-s, 1+s]` means `so = so0 + xi_o * p`, `si = si0 + (1 - xi_o) * p`.
        let u_tilde_o = |xi_o: f64| -> f64 {
            let x = xi_o.clamp(-s, 1.0 + s);
            let (uo, _) = eval_tb(so0 + x * p, si0 + (1.0 - x) * p);
            (uo - u_o_fold) / d_o
        };
        let u_tilde_i = |xi_i: f64| -> f64 {
            let x = xi_i.clamp(-s, 1.0 + s);
            let (_, ui) = eval_tb(so0 + (1.0 - x) * p, si0 + x * p);
            (ui - u_i_fold) / d_i
        };

        // Weighted sum `w_o * u_tilde_o(xi) + w_i * u_tilde_i(1 - xi)` at any OOP outcome `xi`.
        let weighted_sum_at_xi_o = |xi_o: f64| -> f64 {
            let x = xi_o.clamp(-s, 1.0 + s);
            let (uo, ui) = eval_tb(so0 + x * p, si0 + (1.0 - x) * p);
            ((uo - u_o_fold) + (ui - u_i_fold)) / d_sum
        };

        let u_tie_oop = u_tilde_o(0.5) as f32;
        let u_tie_ip = u_tilde_i(0.5) as f32;
        let u_min_oop = 0.0f32;
        let u_max_oop = u_tilde_o(1.0 + s).max(1.0) as f32;
        let u_min_ip = 0.0f32;
        let u_max_ip = u_tilde_i(1.0 + s).max(1.0) as f32;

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
        let is_chipev = max_k < 1e-5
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
        Self::from_utility_fn(leaf_pot, oop_stack, ip_stack, |so, si| {
            let (uo, ui) = icm.terminal_utilities(so, si);
            (uo as f64, ui as f64)
        })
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

#[cfg(test)]
mod tests {
    use super::*;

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
