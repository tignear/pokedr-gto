//! Stage 3: Full 2..=9-max Multi-Position Tournament Preflop Range Solver (`mtt_preflop.rs`).
//!
//! Solves realistic multi-player tournament preflop trees (`Fold / Limp / Open / Call / 3-Bet /
//! 4-Bet / Squeeze / All-In`) with BB-Ante, arbitrary asymmetric stacks, Malmuth-Harville ICM or
//! Future Game Simulation (`FGS-1 / FGS-2`), using:
//! - Microsecond 1,755-Flop-integrated `PreflopFlopAvgNet` (`PDRPFVN2`) + concavity-adjusted ICM
//!   mapping at every non-all-in HU Flop leaf (automatically keeping postflop strictly HU while
//!   supporting full multi-way Squeeze & 3-Way All-In lines!),
//! - Exact blocker-aware `169x169` win/tie/lose + side-pot ICM/FGS evaluation at 2-Way All-Ins,
//! - Exact 13-ordering sorted prefix-sum 3-Way side-pot ICM/FGS evaluation at 3-Way All-Ins,
//! - Exact per-player unilateral Best-Response `NashConv` (`% of prize pool`) auditing!
//!
//! Also exports reached HU Flop leaves as `(pot, eff_stack, dead_pot, can_donk, oop_169, ip_169)`
//! for seeding Stage 4 (`PDRVN015-Tourney`) with authentic MTT position-asymmetric ranges
//! (`UTG vs BB`, `CO vs BB`, `BTN vs BB`, `SB vs BB`, `HJ vs BTN 3BP`, etc.).

use crate::fgs::{terminal_tournament_equities, tournament_equities};
use crate::icm_preflop::{
    Deck52Geometry, Exact3WayClassTable, IcmPreflopSpot, eval_2opp_joint_prob_52,
    eval_3way_showdown_exact, eval_allin2_active_3player_exact, eval_allin2_bystander_exact,
    exact_antisym_eq_tp,
};
use crate::multiway_preflop_vnet::{
    MultiwayPreflopFlopAvgNet, compute_3way_preflop_exact_anchor,
};
use crate::preflop_solver::{
    NUM_CLASSES_169, PreflopEquityTable, class169_combo_count, class169_label,
    compute_preflop_equity_table,
};
use crate::preflop_vnet::PreflopFlopAvgNet;
use pokedr_core::{
    HuUtilityCurve, MultiwayBountyJumps3, MultiwayUtilitySurface3, NUM_3WAY_SHOWDOWN_OUTCOMES,
    RakeConfig, settle_side_pots_3way_exact, showdown_rank_groups_3way,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Action kinds inside the multi-position MTT preflop tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MttPreflopAction {
    Fold,
    Check,
    Call,
    Open(u32),
    ThreeBet(u32),
    FourBet(u32),
    AllIn(u32),
}

impl MttPreflopAction {
    pub fn short_tag(self) -> String {
        match self {
            Self::Fold => "F".into(),
            Self::Check => "K".into(),
            Self::Call => "C".into(),
            Self::Open(to) => format!("O{to}"),
            Self::ThreeBet(to) => format!("3B{to}"),
            Self::FourBet(to) => format!("4B{to}"),
            Self::AllIn(to) => format!("A{to}"),
        }
    }
}

/// Configuration for a `2..=9`-player multi-position MTT preflop range solve.
#[derive(Debug, Clone)]
pub struct MttPreflopSpot {
    /// Starting stacks in preflop action order (`[UTG, ..., CO, BTN, SB, BB]`).
    pub stacks: Vec<u32>,
    pub small_blind: u32,
    pub big_blind: u32,
    pub ante: u32,
    pub sb_ante: u32,
    pub bb_ante: u32,
    /// Number of leading seats (`0..initial_folded_seats`) already folded before action begins
    /// (enables O(3ms) HU-with-bystanders tournament preflop equilibrium solving inside `HunlAgent`).
    pub initial_folded_seats: usize,
    /// Extra dead chips already in the pot from folded seats (preserved in chip conservation).
    pub dead_pot: u32,
    /// Descending prize payouts (use `[1.0]` for pure ChipEV / Winner-Take-All).
    pub payouts: Vec<f64>,
    /// Lookahead horizon (`0` = static Malmuth-Harville ICM, `1` = FGS-1, `2` = FGS-2).
    pub fgs_depth: u8,
    /// Standard open size in big blinds (e.g. `2.2` for >=25BB, `2.0` for <25BB).
    pub open_size_bb: f32,
    /// Optional per-seat open size in BB (indexed by seat `0..N`), overriding `open_size_bb`.
    pub open_sizes_by_seat: Option<Vec<f32>>,
    /// Optional per-seat multi-size open menu in BB (indexed by seat `0..N`). When a seat's
    /// entry is non-empty, all valid distinct open sizes in that list are offered simultaneously.
    pub multi_open_sizes_by_seat: Option<Vec<Vec<f32>>>,
    /// IP 3-bet multiplier over the open size (default `3.0`).
    pub three_bet_mult_ip: f32,
    /// OOP 3-bet multiplier over the open size (default `3.6`).
    pub three_bet_mult_oop: f32,
    /// Optional small ICM 3-bet multiplier over the open size (e.g. `2.05` for click-back / ~4.5BB
    /// small 3-bets alongside the standard IP/OOP 3-bet size). `None` keeps single-size 3-bet trees.
    pub small_three_bet_mult: Option<f32>,
    /// 4-bet multiplier over the 3-bet size (default `2.35`).
    pub four_bet_mult: f32,
    /// Allow SB limp when folded to SB (standard in modern MTT & HU).
    pub allow_sb_limp: bool,
    /// Allow non-BB seats (e.g. BTN/CO under heavy ICM) to limp in an unopened pot.
    pub allow_any_seat_limp: bool,
    /// Use stack-adaptive smaller non-all-in 3-bet sizing at 10-25BB (e.g. 2.2x-2.5x IP, 2.5x-2.9x OOP).
    pub stack_adaptive_3bet: bool,
    /// Max simultaneous all-in players (`2` or `3`, default `3`).
    pub max_allin_players: usize,
    /// Optional cash-game capped rake (default `RakeConfig::NONE`, standard NFND when raked).
    pub rake: RakeConfig,
    /// Max non-all-in players reaching the Flop (`2` = HU-only Flops, `3` = full 3-way multiway `Flop3`!).
    /// Defaults to `2` for backwards-compatible A/B comparison; must satisfy `2..=3` and `<= max_allin_players`.
    pub max_flop_players: usize,
}

impl MttPreflopSpot {
    pub fn new(
        stacks: Vec<u32>,
        small_blind: u32,
        big_blind: u32,
        ante: u32,
        bb_ante: u32,
        payouts: Vec<f64>,
    ) -> Self {
        let avg_bb = (stacks.iter().map(|&s| s as f64).sum::<f64>()
            / stacks.len().max(1) as f64)
            / big_blind.max(1) as f64;
        Self {
            stacks,
            small_blind,
            big_blind,
            ante,
            sb_ante: 0,
            bb_ante,
            initial_folded_seats: 0,
            dead_pot: 0,
            payouts,
            fgs_depth: 0,
            open_size_bb: if avg_bb >= 28.0 { 2.2 } else { 2.0 },
            open_sizes_by_seat: None,
            multi_open_sizes_by_seat: None,
            three_bet_mult_ip: 3.0,
            three_bet_mult_oop: 3.6,
            small_three_bet_mult: None,
            four_bet_mult: 2.35,
            allow_sb_limp: true,
            allow_any_seat_limp: false,
            stack_adaptive_3bet: false,
            max_allin_players: 3,
            rake: RakeConfig::NONE,
            max_flop_players: 2,
        }
    }

    /// Construct a 2-active-player HU-in-a-Tournament preflop spot (`SB vs BB` with idle folded
    /// bystanders `other_stacks`), solving to `< 0.005%` NashConv in ~3ms with full ICM/FGS-1!
    #[allow(clippy::too_many_arguments)]
    pub fn new_hu_with_bystanders(
        sb_stack: u32,
        bb_stack: u32,
        small_blind: u32,
        big_blind: u32,
        sb_ante: u32,
        bb_ante: u32,
        dead_pot: u32,
        other_stacks: &[f64],
        payouts: Vec<f64>,
        fgs_depth: u8,
    ) -> Self {
        let stacks_other: Vec<u32> = other_stacks
            .iter()
            .map(|&s| (s.round().max(1.0)) as u32)
            .collect();
        let initial_folded_seats = stacks_other.len();
        let mut stacks = stacks_other;
        stacks.push(sb_stack.max(1));
        stacks.push(bb_stack.max(1));
        let eff_bb = sb_stack.min(bb_stack) as f64 / big_blind.max(1) as f64;
        Self {
            stacks,
            small_blind,
            big_blind,
            ante: 0,
            sb_ante,
            bb_ante,
            initial_folded_seats,
            dead_pot,
            payouts,
            fgs_depth,
            open_size_bb: if eff_bb >= 28.0 { 2.2 } else { 2.0 },
            open_sizes_by_seat: None,
            multi_open_sizes_by_seat: None,
            three_bet_mult_ip: 3.0,
            three_bet_mult_oop: 3.6,
            small_three_bet_mult: None,
            four_bet_mult: 2.35,
            allow_sb_limp: true,
            allow_any_seat_limp: false,
            stack_adaptive_3bet: false,
            max_allin_players: 2,
            rake: RakeConfig::NONE,
            max_flop_players: 2,
        }
    }

    pub fn with_rake(mut self, rake: RakeConfig) -> Self {
        self.rake = rake;
        self
    }

    #[inline]
    pub fn is_raked_cash(&self) -> bool {
        self.rake.is_raked()
    }

    #[inline]
    pub fn total_table_chips(&self) -> f64 {
        (self.stacks.iter().map(|&s| s as f64).sum::<f64>() + self.dead_pot as f64).max(1.0)
    }

    pub fn with_max_flop_players(mut self, max_flop_players: usize) -> Self {
        self.max_flop_players = max_flop_players;
        self
    }
    pub fn with_fgs_depth(mut self, depth: u8) -> Self {
        self.fgs_depth = depth;
        self
    }

    pub fn with_allow_any_seat_limp(mut self, enabled: bool) -> Self {
        self.allow_any_seat_limp = enabled;
        self
    }

    pub fn with_stack_adaptive_3bet(mut self, enabled: bool) -> Self {
        self.stack_adaptive_3bet = enabled;
        self
    }

    pub fn with_small_three_bet_mult(mut self, mult: Option<f32>) -> Self {
        self.small_three_bet_mult = mult.filter(|m| m.is_finite() && *m > 1.0);
        self
    }

    pub fn num_players(&self) -> usize {
        self.stacks.len()
    }

    pub fn sb_seat(&self) -> usize {
        self.stacks.len() - 2
    }

    pub fn bb_seat(&self) -> usize {
        self.stacks.len() - 1
    }

    /// Postflop action-order index for this spot (`0 = OOP / first to act`, larger = IP).
    /// Crucially distinguishes true 2-active-player HU-with-bystanders (`BB = OOP, SB/BTN = IP`,
    /// matching `HunlState` and `HunlAgent`) from `3..=9-max` tables (`SB = OOP, BB = 1, ..., BTN = IP`).
    #[inline]
    pub fn postflop_order_index_for_spot(&self, seat: usize) -> usize {
        let n = self.stacks.len();
        let n_active = n.saturating_sub(self.initial_folded_seats);
        if n_active == 2 {
            if seat == self.bb_seat() { 0 } else { 1 }
        } else {
            postflop_order_index(seat, n)
        }
    }

    pub fn seat_names(&self) -> Vec<String> {
        IcmPreflopSpot::new(
            self.stacks.clone(),
            self.small_blind,
            self.big_blind,
            self.ante,
            self.bb_ante,
            self.payouts.clone(),
        )
        .seat_names()
    }

    pub fn validate(&self) -> Result<(), String> {
        let n = self.stacks.len();
        if !(2..=9).contains(&n) {
            return Err(format!("MTT preflop solver supports 2..=9 players (got {n})"));
        }
        if self.stacks.iter().any(|&s| s == 0) {
            return Err("all live seats must have positive starting stack".into());
        }
        if self.big_blind == 0 {
            return Err("big_blind must be > 0".into());
        }
        let pay_sum: f64 = self.payouts.iter().sum();
        if !pay_sum.is_finite() || pay_sum <= 0.0 {
            return Err("payouts must have positive finite sum".into());
        }
        self.rake.validate()?;
        if !(2..=3).contains(&self.max_flop_players) {
            return Err(format!(
                "max_flop_players must be 2 or 3 (got {})",
                self.max_flop_players
            ));
        }
        if self.max_flop_players > self.max_allin_players {
            return Err(format!(
                "max_flop_players ({}) cannot exceed max_allin_players ({})",
                self.max_flop_players, self.max_allin_players
            ));
        }
        let max_contenders = self.max_allin_players.clamp(2, 3);
        let (total, live, _, _) = self.posted_commits_split();
        let highest = live.iter().copied().max().unwrap_or(0);
        let unavoidable_root = (self.initial_folded_seats..n)
            .filter(|&i| total[i] >= self.stacks[i] || live[i] >= highest)
            .count();
        if unavoidable_root > max_contenders {
            return Err(format!(
                "MTT preflop solver supports at most {max_contenders} simultaneous showdown contenders (got {unavoidable_root} unavoidable forced/matched seats at root for stacks={:?})",
                self.stacks
            ));
        }
        Ok(())
    }

    pub fn eval_equities(&self, final_stacks: &[f64]) -> Result<Vec<f64>, String> {
        tournament_equities(
            final_stacks,
            &self.payouts,
            self.small_blind as f64,
            self.big_blind as f64,
            self.ante as f64,
            self.bb_ante as f64,
            self.fgs_depth,
        )
    }

    /// Evaluate terminal hand-end tournament equities using hand-start `self.stacks` so unequal
    /// simultaneous eliminations rank strictly by starting stack (`[2000,1500,1000] -> [0.65,0.35,0]`).
    pub fn eval_terminal_equities(&self, final_stacks: &[f64]) -> Result<Vec<f64>, String> {
        let start_f: Vec<f64> = self.stacks.iter().map(|&s| s as f64).collect();
        terminal_tournament_equities(
            final_stacks,
            &start_f,
            &self.payouts,
            self.small_blind as f64,
            self.big_blind as f64,
            self.ante as f64,
            self.bb_ante as f64,
            self.fgs_depth,
        )
    }

    /// Evaluate terminal hand-end utilities with optional cash-game capped rake (NFND-aware).
    /// When `self.rake` is unraked, delegates identically to `eval_terminal_equities`.
    /// When raked, deducts exact capped rake proportionally from pot winner(s) and normalizes
    /// by initial `total_table_chips()` (never re-normalizing rake back to the table!).
    pub fn eval_terminal_with_rake(
        &self,
        final_stacks: &[f64],
        total_commits: &[u32],
        live_bets: &[u32],
        is_preflop_uncontested: bool,
    ) -> Result<Vec<f64>, String> {
        if !self.rake.is_raked() {
            return self.eval_terminal_equities(final_stacks);
        }
        let n = self.stacks.len();
        let total_in_pot: u32 = total_commits
            .iter()
            .sum::<u32>()
            .saturating_add(self.dead_pot);
        // Compute uncalled excess live bet (returned uncontested, never raked).
        let mut top1 = 0u32;
        let mut top1_idx = None;
        let mut top2 = 0u32;
        for (i, &b) in live_bets.iter().enumerate() {
            if b > top1 {
                top2 = top1;
                top1 = b;
                top1_idx = Some(i);
            } else if b > top2 {
                top2 = b;
            }
        }
        let uncalled = top1.saturating_sub(top2);
        let contested_pot = total_in_pot.saturating_sub(uncalled);
        let rake_chips = self
            .rake
            .rake_for_pot(contested_pot, is_preflop_uncontested) as f64;

        let mut fs_after = final_stacks.to_vec();
        if rake_chips > 0.0 {
            let mut won = vec![0.0f64; n];
            let mut sum_won = 0.0f64;
            for s in 0..n {
                let mut pre = self.stacks[s].saturating_sub(total_commits[s]) as f64;
                if top1_idx == Some(s) && uncalled > 0 {
                    pre += uncalled as f64;
                }
                let w = (final_stacks[s] - pre).max(0.0);
                won[s] = w;
                sum_won += w;
            }
            if sum_won > 1e-9 {
                for s in 0..n {
                    if won[s] > 0.0 {
                        fs_after[s] = (fs_after[s] - rake_chips * (won[s] / sum_won)).max(0.0);
                    }
                }
            }
        }
        let total_table = self.total_table_chips();
        Ok(fs_after.into_iter().map(|s| s / total_table).collect())
    }

    /// Forced blinds + antes in TDA posting order, strictly separating live bets, individual
    /// per-player antes, and communal dead antes (BBA / SB ante / dead pot).
    /// Returns `(total_commits, live_street_bets, individual_antes, communal_dead_commits)`.
    pub fn posted_commits_split(&self) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let n = self.stacks.len();
        let mut total = vec![0u32; n];
        let mut live = vec![0u32; n];
        let mut indiv_antes = vec![0u32; n];
        let mut communal_dead = vec![0u32; n];
        let sb = self.sb_seat();
        let bb = self.bb_seat();
        let sb_post = self.small_blind.min(self.stacks[sb]);
        let bb_post = self.big_blind.min(self.stacks[bb]);
        total[sb] = sb_post;
        live[sb] = sb_post;
        total[bb] = bb_post;
        live[bb] = bb_post;
        let sb_rem = self.stacks[sb].saturating_sub(total[sb]);
        let sba = self.sb_ante.min(sb_rem);
        total[sb] += sba;
        communal_dead[sb] += sba;
        for i in self.initial_folded_seats..n {
            let rem = self.stacks[i].saturating_sub(total[i]);
            let ia = self.ante.min(rem);
            total[i] += ia;
            indiv_antes[i] += ia;
        }
        let bb_rem = self.stacks[bb].saturating_sub(total[bb]);
        let bba = self.bb_ante.min(bb_rem);
        total[bb] += bba;
        communal_dead[bb] += bba;
        (total, live, indiv_antes, communal_dead)
    }

    /// Forced blinds + antes in TDA posting order (tracks live street bet separately from dead ante).
    /// Returns `(total_commits, live_street_bets)`.
    pub fn posted_commits_and_live(&self) -> (Vec<u32>, Vec<u32>) {
        let (total, live, _, _) = self.posted_commits_split();
        (total, live)
    }
}

/// Postflop action-order index (`0 = first to act / OOP`, `N-1 = last to act / IP`).
#[inline]
pub fn postflop_order_index(seat: usize, n: usize) -> usize {
    if n == 2 {
        // HU: BB (1) is OOP (0), SB/BTN (0) is IP (1).
        if seat == 1 { 0 } else { 1 }
    } else {
        // 3..=9-max: SB (N-2) -> 0, BB (N-1) -> 1, UTG (0) -> 2, ..., BTN (N-3) -> N-1.
        let sb = n - 2;
        (seat + n - sb) % n
    }
}

#[derive(Debug, Clone)]
struct HuFlopLeafMeta {
    oop: usize,
    ip: usize,
    pot: u32,
    eff_stack: u32,
    oop_rem: u32,
    ip_rem: u32,
    can_donk: bool,
    /// Exact ICM/FGS utilities `[0..N]` when `oop` wins `pot` (0 extra), `ip` wins `pot` (0 extra),
    /// `oop` wins `pot + risk_extra` (ip loses `risk_extra`), `ip` wins `pot + risk_extra`.
    u_oop_win: Vec<f64>,
    u_ip_win: Vec<f64>,
    u_oop_win_extra: Vec<f64>,
    u_ip_win_extra: Vec<f64>,
    /// True full-effective-stack bust-risk Bubble Factors `(BF_oop, BF_ip)` (not truncated at
    /// `2.5 * pot`, so 30BB/20BB stacks facing a 50BB coverer see their exact elimination risk!).
    bf_oop_allin: f64,
    bf_ip_allin: f64,
    risk_r: f64,
    risk_frac: f64,
    /// Exact unified 65-knot 1D `HuUtilityCurve` + 2D `conv(Gamma)` hull for `PDRPFVN3-ICM`!
    hu_curve: HuUtilityCurve,
    /// Exact conserved table prize pool `sum_s u_s` at this HU flop leaf!
    total_pool: f64,
    /// Exact remaining stacks `[0..N]` of all seats (including folded bystanders after blinds/antes/folds).
    base_rem: Vec<f64>,
    /// True when solving a raked cash spot (bystanders keep constant utility, no rake refund).
    is_raked_cash: bool,
}

#[derive(Debug, Clone)]
struct Flop3LeafMeta {
    /// Active 3 seats strictly sorted in postflop action order `[OOP, MID, IP]`.
    seats: [usize; 3],
    pot: u32,
    rem_stacks: [u32; 3],
    /// Exact 3-player utility surface & `conv(Gamma_3)` 3D hull for `PDRPFVN3_3W`!
    surface: MultiwayUtilitySurface3,
    /// Exact normalized 13-outcome check-down utilities `[0, 0, 0]` extra commits.
    u13_checkdown: [[f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES],
    /// Exact `[0..N]` utilities when active seat `k` (`0..3`) wins `pot` with 0 extra chips.
    u_seat_win: [Vec<f64>; 3],
    /// Effective-stack-weighted blend of all 3 pairwise all-ins (weights `min(S_a, S_b)`) and
    /// the 3-way all-in (weight `min(S_0, S_1, S_2)`) for `N >= 5` bystander clash allocation.
    u_clash_avg: Vec<f64>,
    /// Exact conserved table prize pool `sum_s u_s` at this 3-way flop leaf.
    total_pool: f64,
    /// Exact remaining stacks `[0..N]` of all seats after preflop commits/blinds/antes/folds.
    base_rem: Vec<f64>,
    /// True when solving a raked cash spot (bystanders keep constant utility, no rake refund).
    is_raked_cash: bool,
}

/// Shared exact bystander utility allocation at a `Flop3` leaf (used identically by CFR
/// backup and by independent Gate `M5`/`G6` conservation verification!).
fn allocate_flop3_leaf_bystander_utilities(
    meta: &Flop3LeafMeta,
    n_players: usize,
    mean_u: [f64; 3],
) -> Vec<f64> {
    let mut u_by = vec![0.0f64; n_players];
    if n_players <= 3 {
        return u_by;
    }
    let [p0, p1, p2] = meta.seats;
    let is_active = |s: usize| s == p0 || s == p1 || s == p2;
    let surf = &meta.surface;
    // Astra P0-3 all-flat / raked-cash bypass: never inject 1-ULP subtraction noise or rake refunds!
    if meta.is_raked_cash || (surf.flat[0] && surf.flat[1] && surf.flat[2]) {
        for s in 0..n_players {
            if !is_active(s) {
                u_by[s] = meta.u_seat_win[0][s];
            }
        }
        return u_by;
    }
    let pool_scale = meta.total_pool.abs().max(1e-300);
    let b_total = (meta.total_pool - (mean_u[0] + mean_u[1] + mean_u[2])).max(0.0);
    if n_players == 4 {
        for s in 0..n_players {
            if !is_active(s) {
                u_by[s] = b_total;
            }
        }
        return u_by;
    }
    // `N >= 5`: compute active-seat pot-share weights `w_win[0..3]` for base bystander utility,
    // and blend toward effective-stack-weighted `u_clash_avg` to conserve `b_total` exactly!
    let mut w_win = [0.0f64; 3];
    let mut w_sum = 0.0f64;
    for k in 0..3 {
        let wk = if !surf.flat[k] {
            ((mean_u[k] - surf.u_fold[k]) / surf.d_eff[k]).clamp(0.0, 1.0)
        } else {
            1.0 / 3.0
        };
        w_win[k] = wk;
        w_sum += wk;
    }
    if w_sum > 1e-12 {
        for wk in &mut w_win {
            *wk /= w_sum;
        }
    } else {
        w_win = [1.0 / 3.0; 3];
    }

    let mut b_base = vec![0.0f64; n_players];
    let mut b_delta = vec![0.0f64; n_players];
    let mut sum_base = 0.0f64;
    let mut sum_delta = 0.0f64;
    for s in 0..n_players {
        if is_active(s) {
            continue;
        }
        let ub = w_win[0] * meta.u_seat_win[0][s]
            + w_win[1] * meta.u_seat_win[1][s]
            + w_win[2] * meta.u_seat_win[2][s];
        let uc = meta.u_clash_avg[s];
        b_base[s] = ub;
        b_delta[s] = (uc - ub).max(0.0);
        sum_base += ub;
        sum_delta += b_delta[s];
    }
    if sum_delta > 1e-12 * pool_scale {
        let lam = ((b_total - sum_base) / sum_delta).clamp(0.0, 2.0);
        let mut cur = 0.0f64;
        for s in 0..n_players {
            if !is_active(s) {
                u_by[s] = (b_base[s] + lam * b_delta[s]).max(0.0);
                cur += u_by[s];
            }
        }
        if cur > 1e-15 * pool_scale {
            let scale = b_total / cur;
            for s in 0..n_players {
                if !is_active(s) {
                    u_by[s] *= scale;
                }
            }
        }
    } else if sum_base > 1e-15 * pool_scale {
        let scale = b_total / sum_base;
        for s in 0..n_players {
            if !is_active(s) {
                u_by[s] = b_base[s] * scale;
            }
        }
    } else if b_total > 0.0 {
        let share = b_total / (n_players - 3) as f64;
        for s in 0..n_players {
            if !is_active(s) {
                u_by[s] = share;
            }
        }
    }
    u_by
}

/// Build the effective-stack-weighted clash bystander equity vector for a `Flop3` leaf.
fn build_flop3_clash_avg(
    spot: &MttPreflopSpot,
    base_rem: &[f64],
    seats: [usize; 3],
    pot: u32,
    rem_stacks: [u32; 3],
) -> Result<Vec<f64>, String> {
    let n = spot.num_players();
    let mut acc = vec![0.0f64; n];
    let mut w_tot = 0.0f64;

    // 3 pairwise all-in clashes weighted by `min(S_a, S_b)`
    for &(a, b) in &[(0usize, 1usize), (0, 2), (1, 2)] {
        let eff = rem_stacks[a].min(rem_stacks[b]) as f64;
        if eff <= 0.0 {
            continue;
        }
        let mut s_aw = base_rem.to_vec();
        s_aw[seats[a]] += pot as f64 + eff;
        s_aw[seats[b]] = (s_aw[seats[b]] - eff).max(0.0);
        let mut s_bw = base_rem.to_vec();
        s_bw[seats[b]] += pot as f64 + eff;
        s_bw[seats[a]] = (s_bw[seats[a]] - eff).max(0.0);
        let u_aw = spot.eval_terminal_equities(&s_aw)?;
        let u_bw = spot.eval_terminal_equities(&s_bw)?;
        for s in 0..n {
            acc[s] += eff * 0.5 * (u_aw[s] + u_bw[s]);
        }
        w_tot += eff;
    }

    // 3-way all-in clash weighted by `S_{(1)} = min(S_0, S_1, S_2)` over the 6 strict rankings
    let s_min = rem_stacks[0].min(rem_stacks[1]).min(rem_stacks[2]) as f64;
    if s_min > 0.0 {
        let mut u_3w = vec![0.0f64; n];
        for o in 0..6usize {
            let rg = showdown_rank_groups_3way(o);
            let fs3 = settle_side_pots_3way_exact(pot, rem_stacks, rem_stacks, rg);
            let mut st_all = base_rem.to_vec();
            for k in 0..3 {
                st_all[seats[k]] = fs3[k];
            }
            let eq = spot.eval_terminal_equities(&st_all)?;
            for s in 0..n {
                u_3w[s] += eq[s] / 6.0;
            }
        }
        for s in 0..n {
            acc[s] += s_min * u_3w[s];
        }
        w_tot += s_min;
    }

    if w_tot > 0.0 {
        for v in &mut acc {
            *v /= w_tot;
        }
    } else {
        // Fallback if all stacks are 0: uniform check-down win average
        for k in 0..3 {
            let mut st = base_rem.to_vec();
            st[seats[k]] += pot as f64;
            let eq = spot.eval_terminal_equities(&st)?;
            for s in 0..n {
                acc[s] += eq[s] / 3.0;
            }
        }
    }
    Ok(acc)
}

/// Shared exact bystander utility allocation at an `HuFlop` leaf (used identically by CFR
/// backup and by independent Gate G6 conservation verification!).
fn allocate_hu_leaf_bystander_utilities(
    meta: &HuFlopLeafMeta,
    n_players: usize,
    mean_uo: f64,
    mean_ui: f64,
) -> Vec<f64> {
    let mut u_by = vec![0.0f64; n_players];
    if n_players <= 2 {
        return u_by;
    }
    let oop = meta.oop;
    let ip = meta.ip;
    let hc = &meta.hu_curve;
    // Neon P2-1: On flat-utility leaves (`is_flat_oop && is_flat_ip`), bypass `total_pool - mean_uo - mean_ui`
    // subtraction entirely so 1-ULP decimal-scale rounding (`0.4 - 0.1 - 0.1`) NEVER injects non-zero
    // bystander regrets into flat tournaments!
    if meta.is_raked_cash || (hc.is_flat_oop() && hc.is_flat_ip()) {
        for s in 0..n_players {
            if s != oop && s != ip {
                u_by[s] = meta.u_oop_win[s];
            }
        }
        return u_by;
    }
    // Neon P1-3: Match `audit_mtt_leaf_g6_backup` (`pool.abs()`) with `.max(1e-300)` instead of `.max(1e-30)`!
    let pool_scale = meta.total_pool.abs().max(1e-300);
    let b_total = (meta.total_pool - mean_uo - mean_ui).max(0.0);
    let e_bar = if !hc.is_flat_oop() {
        ((mean_uo - hc.u_fold_oop) / hc.d_eff_oop).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let mut b_base = vec![0.0f64; n_players];
    let mut b_delta = vec![0.0f64; n_players];
    let mut sum_base = 0.0f64;
    let mut sum_delta = 0.0f64;
    for s in 0..n_players {
        if s == oop || s == ip {
            continue;
        }
        let ub = e_bar * meta.u_oop_win[s] + (1.0 - e_bar) * meta.u_ip_win[s];
        let uc = 0.5 * (meta.u_oop_win_extra[s] + meta.u_ip_win_extra[s]);
        b_base[s] = ub;
        b_delta[s] = (uc - ub).max(0.0);
        sum_base += ub;
        sum_delta += b_delta[s];
    }
    if sum_delta > 1e-12 * pool_scale {
        let lam = ((b_total - sum_base) / sum_delta).clamp(0.0, 2.0);
        let mut cur = 0.0f64;
        for s in 0..n_players {
            if s != oop && s != ip {
                u_by[s] = (b_base[s] + lam * b_delta[s]).max(0.0);
                cur += u_by[s];
            }
        }
        if cur > 1e-15 * pool_scale {
            let scale = b_total / cur;
            for s in 0..n_players {
                if s != oop && s != ip {
                    u_by[s] *= scale;
                }
            }
        }
    } else if sum_base > 1e-15 * pool_scale {
        let scale = b_total / sum_base;
        for s in 0..n_players {
            if s != oop && s != ip {
                u_by[s] = b_base[s] * scale;
            }
        }
    } else if b_total > 0.0 {
        let share = b_total / (n_players - 2) as f64;
        for s in 0..n_players {
            if s != oop && s != ip {
                u_by[s] = share;
            }
        }
    }
    u_by
}

/// Independent, non-tautological Gate G6 audit of every reached `HuFlop` leaf in an
/// `MttPreflopSolution` backed by `PDRPFVN3-ICM` (`supports_hu_utility_curve() == true`).
///
/// Independently reconstructs each leaf's `HuUtilityCurve` and 4 extreme terminal vectors from
/// `lf.base_rem_stacks`, re-evaluates `pvn` in `f64`-weighted means, and certifies:
/// 1. `(mo, mi)` lies strictly inside `conv(Gamma)` (`hull_err < 1e-5`);
/// 2. Direct CFR-exported leaf conservation (`|lf.leaf_mean_uo + lf.leaf_mean_ui + sum_s u_by[s] - pool| < 1e-12 * pool`);
/// 3. Non-negativity (`u_by[s] >= -1e-12`) and active-seat bystander zero (`u_by[oop] == u_by[ip] == 0`);
/// 4. **Per-seat independent bystander parity**: every seat `s` matches independently reconstructed
///    `expected_by[s]` to `< 1e-10 * pool` (catching swapped or misassigned bystander utilities!);
/// 5. **Independent re-evaluation parity**: `f32`-range re-evaluated `(uo_sol, ui_sol)` matches
///    directly observed `f64` CFR `(lf.leaf_mean_uo, lf.leaf_mean_ui)` to `< 1e-4 * pool`.
///
/// Returns `Ok((max_hull_err, max_cons_err, max_seat_err))` or `Err(diagnostic)` on ANY violation.
pub fn audit_mtt_leaf_g6_backup(
    spot: &MttPreflopSpot,
    pvn: &PreflopFlopAvgNet,
    sol: &MttPreflopSolution,
) -> Result<(f64, f64, f64), String> {
    audit_mtt_leaf_g6_backup_with_3way_net(spot, pvn, None, sol)
}

/// Independent Gate `G6` + Gate `M5` audit of EVERY reached `HuFlop` AND `Flop3` leaf in an
/// `MttPreflopSolution`, certifying `< 1e-12 * Pool` conservation, `conv(Gamma)` / `conv(Gamma_3)`
/// hull feasibility, 1-to-1 tree bijection, policy-reconstructed ranges, and per-seat bystander parity.
pub fn audit_mtt_leaf_g6_backup_with_3way_net(
    spot: &MttPreflopSpot,
    pvn: &PreflopFlopAvgNet,
    pvn_3w: Option<&MultiwayPreflopFlopAvgNet>,
    sol: &MttPreflopSolution,
) -> Result<(f64, f64, f64), String> {
    if !pvn.supports_hu_utility_curve() {
        return Err("audit_mtt_leaf_g6_backup requires PDRPFVN3-ICM (supports_hu_utility_curve() == true)".to_string());
    }
    let n = spot.num_players();
    let pool: f64 = spot.payouts.iter().take(n).sum();
    if !pool.is_finite() || pool <= 0.0 {
        return Err(format!("G6 invalid non-finite/non-positive pool: {pool}"));
    }
    let pool_scale = pool.abs();
    let mut class_prob = [0.0f64; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        class_prob[c] = class169_combo_count(c) as f64 / 1326.0;
    }

    // Astra R6 P1-5: Independently reconstruct the EXACT expected HU Flop leaf set from `spot`
    // via `build_mtt_tree` and require a 1-to-1 bijection (catching missing, extra, or duplicated
    // leaves as well as corrupted leaf metadata or ranges!).
    spot.validate()?;
    let (total_commits, live_bets) = spot.posted_commits_and_live();
    let folded_init: u16 = if spot.initial_folded_seats > 0 {
        ((1u32 << spot.initial_folded_seats) - 1) as u16
    } else {
        0u16
    };
    let mut allin_init = 0u16;
    for p in spot.initial_folded_seats..n {
        if total_commits[p] >= spot.stacks[p] {
            allin_init |= 1u16 << p;
        }
    }
    let highest_live_init = live_bets.iter().copied().max().unwrap_or(0);
    let root_st = BuildState {
        next_seat: spot.initial_folded_seats.min(n.saturating_sub(1)),
        total_commits,
        live_bets,
        folded: folded_init,
        allin: allin_init,
        acted_since_raise: 0,
        highest_live_bet: highest_live_init,
        last_full_raise_bet: highest_live_init,
        last_full_raise_inc: spot.big_blind,
        cannot_reopen_mask: 0,
        num_raises: 0,
        last_raiser: None,
        caller_count: 0,
    };
    let mut expected_nodes: Vec<MttTreeNode> = Vec::new();
    build_mtt_tree(&mut expected_nodes, spot, root_st, String::new())?;
    finalize_flop3_nodes(&mut expected_nodes, spot)?;
    let mut expected_hu_meta: HashMap<String, (usize, usize, u32, u32, u32, u32, bool, Vec<f64>)> =
        HashMap::new();
    let mut expected_f3_meta: HashMap<String, Flop3LeafMeta> = HashMap::new();
    for nd in &expected_nodes {
        match &nd.kind {
            MttNodeKind::HuFlop(meta) => {
                expected_hu_meta.insert(
                    nd.key.clone(),
                    (
                        meta.oop,
                        meta.ip,
                        meta.pot,
                        meta.eff_stack,
                        meta.oop_rem,
                        meta.ip_rem,
                        meta.can_donk,
                        meta.base_rem.clone(),
                    ),
                );
            }
            MttNodeKind::Flop3(meta) => {
                expected_f3_meta.insert(nd.key.clone(), meta.clone());
            }
            _ => {}
        }
    }

    let mut max_hull_err = 0.0f64;
    let mut max_cons_err = 0.0f64;
    let mut max_seat_err = 0.0f64;
    let mut audited = 0usize;
    let mut seen_keys: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(sol.flop_leaves.len());

    for lf in &sol.flop_leaves {
        if !seen_keys.insert(lf.key.as_str()) {
            return Err(format!("G6 duplicate exported HU flop leaf key {:?}", lf.key));
        }
        let exp_meta = expected_hu_meta.get(&lf.key).ok_or_else(|| {
            format!("G6 unexpected exported HU flop leaf key {:?} not in rebuilt spot tree", lf.key)
        })?;
        // Reject non-finite, negative, or active-seat-polluted fields UNCONDITIONALLY on EVERY leaf
        // (including zero-reach leaves; Astra R5 P1-3B, R6 P1-5, R8 P1-7)!
        if !lf.reach_prob.is_finite()
            || lf.reach_prob < 0.0
            || !lf.leaf_mean_uo.is_finite()
            || lf.leaf_mean_uo < -1e-12 * pool_scale
            || !lf.leaf_mean_ui.is_finite()
            || lf.leaf_mean_ui < -1e-12 * pool_scale
            || lf
                .leaf_bystander_u
                .iter()
                .any(|&u| !u.is_finite() || u < -1e-12 * pool_scale)
            || lf.base_rem_stacks.iter().any(|s| !s.is_finite() || *s < 0.0)
            || lf.oop_range_169.iter().any(|r| !r.is_finite() || *r < 0.0)
            || lf.ip_range_169.iter().any(|r| !r.is_finite() || *r < 0.0)
        {
            return Err(format!(
                "G6 leaf {} contains non-finite or negative exported values/ranges (reach={}, uo={}, ui={}, byst={:?})",
                lf.key, lf.reach_prob, lf.leaf_mean_uo, lf.leaf_mean_ui, lf.leaf_bystander_u
            ));
        }
        if lf.base_rem_stacks.len() != n || lf.leaf_bystander_u.len() != n {
            return Err(format!(
                "G6 leaf {} shape mismatch: base_rem={} bystander_u={} expected n={n}",
                lf.key,
                lf.base_rem_stacks.len(),
                lf.leaf_bystander_u.len()
            ));
        }
        // Astra R9 P2-3: Validate active seat bounds BEFORE indexing `lf.leaf_bystander_u`!
        if lf.oop_seat >= n || lf.ip_seat >= n || lf.oop_seat == lf.ip_seat {
            return Err(format!(
                "G6 leaf {} invalid active seat indices (oop={} ip={} n={n})",
                lf.key, lf.oop_seat, lf.ip_seat
            ));
        }
        if !(lf.leaf_bystander_u[lf.oop_seat].abs() < 1e-12 * pool_scale
            && lf.leaf_bystander_u[lf.ip_seat].abs() < 1e-12 * pool_scale)
        {
            return Err(format!(
                "G6 leaf {} non-zero bystander entry on active seats (oop={} ip={}): {:?}",
                lf.key, lf.oop_seat, lf.ip_seat, lf.leaf_bystander_u
            ));
        }
        if (lf.oop_seat, lf.ip_seat, lf.pot, lf.eff_stack, lf.oop_stack, lf.ip_stack, lf.can_donk)
            != (exp_meta.0, exp_meta.1, exp_meta.2, exp_meta.3, exp_meta.4, exp_meta.5, exp_meta.6)
            || lf
                .base_rem_stacks
                .iter()
                .zip(exp_meta.7.iter())
                .any(|(a, b)| !((a - b).abs() < 1e-6))
        {
            return Err(format!(
                "G6 leaf {} metadata mismatch against independently rebuilt tree",
                lf.key
            ));
        }

        // Independently reconstruct expected leaf reach probability directly from `sol.decisions`
        // along `lf.key` so zeroing `lf.reach_prob` cannot mask a corrupted leaf (Astra R5 P1-3A)!
        let mut seat_reaches = vec![[1.0f64; NUM_CLASSES_169]; n];
        let mut cur_key = String::new();
        for tag in lf.key.split('-').filter(|t| !t.is_empty()) {
            let dec = sol.decision(&cur_key).ok_or_else(|| {
                format!(
                    "G6 leaf {} missing parent decision at key={cur_key:?} while verifying reach",
                    lf.key
                )
            })?;
            let a_idx = dec
                .actions
                .iter()
                .position(|a| a.short_tag() == tag)
                .ok_or_else(|| {
                    format!(
                        "G6 leaf {} action tag {tag:?} not found at decision {cur_key:?}",
                        lf.key
                    )
                })?;
            let off = a_idx * NUM_CLASSES_169;
            for c in 0..NUM_CLASSES_169 {
                let p = dec.action_probs[off + c] as f64;
                if !p.is_finite() || !(0.0..=1.0001).contains(&p) {
                    return Err(format!(
                        "G6 leaf {} non-finite/out-of-range action prob {p} at {cur_key:?}",
                        lf.key
                    ));
                }
                seat_reaches[dec.seat][c] *= p;
            }
            if cur_key.is_empty() {
                cur_key.push_str(tag);
            } else {
                cur_key.push('-');
                cur_key.push_str(tag);
            }
        }
        let mut expected_reach = 1.0f64;
        let mut seat_masses = vec![0.0f64; n];
        for s in 0..n {
            let mut m_s = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                m_s += class_prob[c] * seat_reaches[s][c];
            }
            seat_masses[s] = m_s;
            expected_reach *= m_s;
        }
        // Astra R8 P1-7: Strict reach verification — when reconstructed reach is zero/negligible
        // (`<= 1e-12`), reject any positive exported reach `> 1e-12` (never mask under `1e-4` tol!).
        // Astra R8 P1-7 & R9 P1-7B: Strict reach verification — when reconstructed reach is
        // structurally zero or `<= 1e-12`, explicitly require `lf.reach_prob <= 1e-12` (rejecting
        // e.g. `expected = 8e-13, exported = 1.6e-12`) BEFORE any zero-reach skip!
        let structurally_zero = seat_masses.iter().any(|&m| m <= 1e-18);
        if structurally_zero || expected_reach <= 1e-12 {
            if !(lf.reach_prob <= 1e-12 && (lf.reach_prob - expected_reach).abs() <= 1e-12) {
                return Err(format!(
                    "G6 leaf {} zero/near-zero reach_prob mismatch: exported={:.6e} vs policy-reconstructed={:.6e} (must be <= 1e-12)",
                    lf.key, lf.reach_prob, expected_reach
                ));
            }
        } else {
            let reach_tol = (1e-4 * expected_reach).max(1e-12);
            if !((lf.reach_prob - expected_reach).abs() <= reach_tol) {
                return Err(format!(
                    "G6 leaf {} reach_prob mismatch: exported={:.6e} vs policy-reconstructed={:.6e} (tol={reach_tol:.1e})",
                    lf.key, lf.reach_prob, expected_reach
                ));
            }
        }
        // Astra R7-7 & R9 P1-7A: ALWAYS validate BOTH exported 169-class OOP/IP ranges against
        // policy-reconstructed reaches BEFORE any zero-reach skip! When a seat has structurally
        // zero reach (`<= 1e-18`), require exact zero support (`<= 1e-12`, NEVER `tol = 0.002`)!
        let oop_zero = seat_masses[lf.oop_seat] <= 1e-18;
        let ip_zero = seat_masses[lf.ip_seat] <= 1e-18;
        let mo_rec = seat_masses[lf.oop_seat].max(1e-12);
        let mi_rec = seat_masses[lf.ip_seat].max(1e-12);
        for c in 0..NUM_CLASSES_169 {
            if oop_zero {
                if !((lf.oop_range_169[c] as f64).abs() <= 1e-12) {
                    return Err(format!(
                        "G6 zero-reach OOP leaf {} oop_range_169[{c}] must be 0.0, got {:.6e}",
                        lf.key, lf.oop_range_169[c]
                    ));
                }
            } else {
                let exp_o = seat_reaches[lf.oop_seat][c] / mo_rec;
                let tol_o = if exp_o <= 1e-12 {
                    1e-9
                } else {
                    2e-3 * exp_o.abs().max(1e-3)
                };
                if !((lf.oop_range_169[c] as f64 - exp_o).abs() < tol_o) {
                    return Err(format!(
                        "G6 leaf {} oop_range_169[{c}] mismatch: exported={:.6} vs reconstructed={exp_o:.6}",
                        lf.key, lf.oop_range_169[c]
                    ));
                }
            }
            if ip_zero {
                if !((lf.ip_range_169[c] as f64).abs() <= 1e-12) {
                    return Err(format!(
                        "G6 zero-reach IP leaf {} ip_range_169[{c}] must be 0.0, got {:.6e}",
                        lf.key, lf.ip_range_169[c]
                    ));
                }
            } else {
                let exp_i = seat_reaches[lf.ip_seat][c] / mi_rec;
                let tol_i = if exp_i <= 1e-12 {
                    1e-9
                } else {
                    2e-3 * exp_i.abs().max(1e-3)
                };
                if !((lf.ip_range_169[c] as f64 - exp_i).abs() < tol_i) {
                    return Err(format!(
                        "G6 leaf {} ip_range_169[{c}] mismatch: exported={:.6} vs reconstructed={exp_i:.6}",
                        lf.key, lf.ip_range_169[c]
                    ));
                }
            }
        }
        // Astra R8 P1-7: Enforce explicit legal utility representation on zero/near-zero reach leaves!
        // - Structurally zero-reach (`any seat mass <= 1e-18`): exported utilities MUST be exact zeros.
        // - Near-zero reach (`<= 1e-12` but all seats > 1e-18): exported utilities MUST be either
        //   exact zeros OR exact pool-conserving utilities (`|uo + ui + sum(by) - pool| < 1e-12 * pool`).
        if structurally_zero || expected_reach <= 1e-12 {
            let zero_tol = 1e-12 * pool_scale;
            let is_all_zero = lf.leaf_mean_uo.abs() <= zero_tol
                && lf.leaf_mean_ui.abs() <= zero_tol
                && lf.leaf_bystander_u.iter().all(|&u| u.abs() <= zero_tol);
            if structurally_zero {
                if !is_all_zero {
                    return Err(format!(
                        "G6 structurally zero-reach leaf {} MUST export zero utilities (got uo={:.6} ui={:.6} byst={:?})",
                        lf.key, lf.leaf_mean_uo, lf.leaf_mean_ui, lf.leaf_bystander_u
                    ));
                }
            } else if !is_all_zero {
                let by_sum_z: f64 = lf.leaf_bystander_u.iter().sum();
                let cons_z = (lf.leaf_mean_uo + lf.leaf_mean_ui + by_sum_z - pool).abs();
                if !(cons_z < 1e-12 * pool_scale) {
                    return Err(format!(
                        "G6 near-zero-reach leaf {} non-zero utilities fail conservation: err={cons_z:.3e} (uo={:.6} ui={:.6} by_sum={:.6} pool={:.6})",
                        lf.key, lf.leaf_mean_uo, lf.leaf_mean_ui, by_sum_z, pool
                    ));
                }
            }
            continue;
        }

        let base_rem = &lf.base_rem_stacks;
        // Independently construct exact uninterpolated `HuUtilityCurve` directly from
        // `spot.eval_equities` (even when `fgs_depth > 0`, never duplicating 17-point coarse
        // interpolation so any shared FGS interpolation bug is caught; Astra R5 P1-3C)!
        let hc_exact = HuUtilityCurve::from_utility_fn(lf.pot, lf.oop_stack, lf.ip_stack, |so, si| {
            let mut st_s = base_rem.clone();
            st_s[lf.oop_seat] = so.max(0.0);
            st_s[lf.ip_seat] = si.max(0.0);
            let eq = spot.eval_equities(&st_s).expect("validated spot equities");
            (eq[lf.oop_seat], eq[lf.ip_seat])
        });

        let (u_ip_n, u_oop_n) = pvn.evaluate_cond_ev_both_with_hu_curve(
            lf.pot,
            lf.eff_stack,
            lf.can_donk,
            &lf.ip_range_169,
            &lf.oop_range_169,
            &hc_exact,
        );
        let (sb_norm, _) = crate::preflop_vnet::normalize_reach_169(&lf.ip_range_169);
        let (bb_norm, _) = crate::preflop_vnet::normalize_reach_169(&lf.oop_range_169);
        let (_, _, m_bb, m_sb, tm) = crate::preflop_vnet::compute_preflop_exact_eq_and_mass(
            &pvn.equity_169x169,
            &sb_norm,
            &bb_norm,
        );
        if !(tm > 1e-9) {
            return Err(format!("G6 reached leaf {} has degenerate opponent mass tm={tm}", lf.key));
        }
        let mut mo_num = 0.0f64;
        let mut mo_den = 0.0f64;
        let mut mi_num = 0.0f64;
        let mut mi_den = 0.0f64;
        for c in 0..NUM_CLASSES_169 {
            let wo = (bb_norm[c] as f64) * (m_sb[c] as f64);
            let wi = (sb_norm[c] as f64) * (m_bb[c] as f64);
            mo_num += wo * (u_oop_n[c] as f64);
            mo_den += wo;
            mi_num += wi * (u_ip_n[c] as f64);
            mi_den += wi;
        }
        let mo_2p = mo_num / mo_den.max(1e-18);
        let mi_2p = mi_num / mi_den.max(1e-18);
        // For `N == 3`, active means use the exact 52-card 3-player joint private-hand measure
        // projected onto `conv(Gamma)` (matching `eval_mtt_terminals` and sibling terminals)!
        let (mo, mi) = if n == 3 {
            let sb = 3 - lf.oop_seat - lf.ip_seat;
            let p_opp_o = eval_2opp_joint_prob_52(&seat_reaches[lf.ip_seat], &seat_reaches[sb]);
            let p_opp_i = eval_2opp_joint_prob_52(&seat_reaches[lf.oop_seat], &seat_reaches[sb]);
            let mut s_no = 0.0f64;
            let mut s_wo = 0.0f64;
            let mut s_ni = 0.0f64;
            let mut s_wi = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                let wo = class_prob[c] * seat_reaches[lf.oop_seat][c] * p_opp_o[c];
                let wi = class_prob[c] * seat_reaches[lf.ip_seat][c] * p_opp_i[c];
                s_no += wo * (u_oop_n[c] as f64);
                s_wo += wo;
                s_ni += wi * (u_ip_n[c] as f64);
                s_wi += wi;
            }
            if s_wo > 1e-18 && s_wi > 1e-18 {
                hc_exact.project_range_means_to_hull(s_no / s_wo, s_ni / s_wi)
            } else {
                hc_exact.project_range_means_to_hull(mo_2p, mi_2p)
            }
        } else {
            hc_exact.project_range_means_to_hull(mo_2p, mi_2p)
        };

        // 1. Hull feasibility check on BOTH raw 2p re-evaluated AND directly exported active means (< 1e-5, NaN-safe!)
        //    For flat tournament utility curves (`d_eff == 0`, Astra R8 P0-1), explicitly certify
        //    exact constant utility `leaf_mean == u_fold` to `< 1e-12 * pool_scale`!
        if hc_exact.is_flat_oop() && !((lf.leaf_mean_uo - hc_exact.u_fold_oop).abs() < 1e-12 * pool_scale) {
            return Err(format!(
                "G6 flat-OOP leaf {} violated exact constant utility: exported={:.12} vs u_fold={:.12}",
                lf.key, lf.leaf_mean_uo, hc_exact.u_fold_oop
            ));
        }
        if hc_exact.is_flat_ip() && !((lf.leaf_mean_ui - hc_exact.u_fold_ip).abs() < 1e-12 * pool_scale) {
            return Err(format!(
                "G6 flat-IP leaf {} violated exact constant utility: exported={:.12} vs u_fold={:.12}",
                lf.key, lf.leaf_mean_ui, hc_exact.u_fold_ip
            ));
        }
        let (po, pi) = hc_exact.project_range_means_to_hull(mo_2p, mi_2p);
        let hull_err_re = ((mo_2p - po).powi(2) + (mi_2p - pi).powi(2)).sqrt();
        let exp_mo = if !hc_exact.is_flat_oop() {
            (lf.leaf_mean_uo - hc_exact.u_fold_oop) / hc_exact.d_eff_oop
        } else {
            0.0
        };
        let exp_mi = if !hc_exact.is_flat_ip() {
            (lf.leaf_mean_ui - hc_exact.u_fold_ip) / hc_exact.d_eff_ip
        } else {
            0.0
        };
        let (epo, epi) = hc_exact.project_range_means_to_hull(exp_mo, exp_mi);
        let hull_err_exp = ((exp_mo - epo).powi(2) + (exp_mi - epi).powi(2)).sqrt();
        let hull_err = hull_err_re.max(hull_err_exp);
        let hull_tol = if spot.fgs_depth > 0 { 1e-3 } else { 1e-5 };
        if !(hull_err < hull_tol) {
            return Err(format!(
                "G6 leaf {} exited conv(Gamma): hull_err_re={hull_err_re:.3e} hull_err_exp={hull_err_exp:.3e} (tol={hull_tol:.1e})",
                lf.key
            ));
        }
        max_hull_err = max_hull_err.max(hull_err);

        // 2. Direct CFR-exported leaf conservation (`< 1e-12 * pool` for ALL player counts `N >= 2`; Astra R8 P1-2)!
        let by_sum: f64 = lf.leaf_bystander_u.iter().sum();
        let cons_err = (lf.leaf_mean_uo + lf.leaf_mean_ui + by_sum - pool).abs();
        let cons_tol = 1e-12 * pool_scale;
        if !(cons_err < cons_tol) {
            return Err(format!(
                "G6 leaf {} conservation error {cons_err:.3e} >= {cons_tol:.1e} (uo={:.6} ui={:.6} by_sum={:.6} pool={:.6})",
                lf.key, lf.leaf_mean_uo, lf.leaf_mean_ui, by_sum, pool
            ));
        }
        max_cons_err = max_cons_err.max(cons_err);

        // 3. Independent re-evaluation parity on active-seat means (NaN-safe; exact uninterpolated FGS vs 17-pt!)
        let uo_sol = hc_exact.u_fold_oop + hc_exact.d_eff_oop * mo;
        let ui_sol = hc_exact.u_fold_ip + hc_exact.d_eff_ip * mi;
        let reeval_err = (uo_sol - lf.leaf_mean_uo).abs().max((ui_sol - lf.leaf_mean_ui).abs());
        let reeval_tol = if spot.fgs_depth > 0 {
            1e-3 * pool_scale
        } else {
            1e-4 * pool_scale
        };
        if !(reeval_err < reeval_tol) {
            return Err(format!(
                "G6 leaf {} active-seat re-eval mismatch {reeval_err:.3e} >= {reeval_tol:.1e} (uo_sol={uo_sol:.6} vs {:.6}, ui_sol={ui_sol:.6} vs {:.6})",
                lf.key, lf.leaf_mean_uo, lf.leaf_mean_ui
            ));
        }

        // 4. Independent per-seat bystander reconstruction (catches swapped or misassigned bystanders!)
        if n > 2 {
            let mut s_ow = base_rem.clone();
            s_ow[lf.oop_seat] += lf.pot as f64;
            let mut s_iw = base_rem.clone();
            s_iw[lf.ip_seat] += lf.pot as f64;
            let risk_extra = lf.eff_stack as f64;
            let mut s_owe = s_ow.clone();
            s_owe[lf.oop_seat] += risk_extra;
            s_owe[lf.ip_seat] = (s_owe[lf.ip_seat] - risk_extra).max(0.0);
            let mut s_iwe = s_iw.clone();
            s_iwe[lf.ip_seat] += risk_extra;
            s_iwe[lf.oop_seat] = (s_iwe[lf.oop_seat] - risk_extra).max(0.0);

            let u_ow = spot.eval_terminal_equities(&s_ow)?;
            let u_iw = spot.eval_terminal_equities(&s_iw)?;
            let u_owe = spot.eval_terminal_equities(&s_owe)?;
            let u_iwe = spot.eval_terminal_equities(&s_iwe)?;

            let b_total = (pool - lf.leaf_mean_uo - lf.leaf_mean_ui).max(0.0);
            let e_bar = if !hc_exact.is_flat_oop() {
                ((lf.leaf_mean_uo - hc_exact.u_fold_oop) / hc_exact.d_eff_oop).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let mut b_base = vec![0.0f64; n];
            let mut b_delta = vec![0.0f64; n];
            let mut sum_base = 0.0f64;
            let mut sum_delta = 0.0f64;
            for s in 0..n {
                if s == lf.oop_seat || s == lf.ip_seat {
                    continue;
                }
                let ub = e_bar * u_ow[s] + (1.0 - e_bar) * u_iw[s];
                let uc = 0.5 * (u_owe[s] + u_iwe[s]);
                b_base[s] = ub;
                b_delta[s] = (uc - ub).max(0.0);
                sum_base += ub;
                sum_delta += b_delta[s];
            }
            let mut exp_by = vec![0.0f64; n];
            if sum_delta > 1e-12 * pool_scale {
                let lam = ((b_total - sum_base) / sum_delta).clamp(0.0, 2.0);
                let mut cur = 0.0f64;
                for s in 0..n {
                    if s != lf.oop_seat && s != lf.ip_seat {
                        exp_by[s] = (b_base[s] + lam * b_delta[s]).max(0.0);
                        cur += exp_by[s];
                    }
                }
                if cur > 1e-15 * pool_scale {
                    let sc = b_total / cur;
                    for s in 0..n {
                        if s != lf.oop_seat && s != lf.ip_seat {
                            exp_by[s] *= sc;
                        }
                    }
                }
            } else if sum_base > 1e-15 * pool_scale {
                let sc = b_total / sum_base;
                for s in 0..n {
                    if s != lf.oop_seat && s != lf.ip_seat {
                        exp_by[s] = b_base[s] * sc;
                    }
                }
            } else if b_total > 0.0 {
                let share = b_total / (n - 2) as f64;
                for s in 0..n {
                    if s != lf.oop_seat && s != lf.ip_seat {
                        exp_by[s] = share;
                    }
                }
            }
            let seat_tol = if spot.fgs_depth > 0 {
                1e-4 * pool_scale
            } else {
                1e-10 * pool_scale
            };
            for s in 0..n {
                let err_s = (lf.leaf_bystander_u[s] - exp_by[s]).abs();
                if !(err_s < seat_tol) {
                    return Err(format!(
                        "G6 leaf {} seat {s} bystander utility mismatch: got={:.8} expected={:.8} (err={err_s:.3e})",
                        lf.key, lf.leaf_bystander_u[s], exp_by[s]
                    ));
                }
                max_seat_err = max_seat_err.max(err_s);
            }
        }
        audited += 1;
    }

    if seen_keys.len() != expected_hu_meta.len() {
        let missing: Vec<&String> = expected_hu_meta
            .keys()
            .filter(|k| !seen_keys.contains(k.as_str()))
            .take(5)
            .collect();
        return Err(format!(
            "G6 leaf set incomplete: exported {} vs expected {} HU flop leaves (e.g. missing {missing:?})",
            seen_keys.len(),
            expected_hu_meta.len()
        ));
    }
    if audited == 0 && !expected_hu_meta.is_empty() {
        return Err("G6 audit found 0 reached HU flop leaves to verify".to_string());
    }

    // Independent Gate `M5` / `G6` audit of EVERY `Flop3` leaf (1-to-1 bijection, ranges,
    // `conv(Gamma_3)` 3D hull feasibility, `< 1e-12 * Pool` conservation, & bystander parity)!
    let mut seen_f3_keys: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(sol.flop3_leaves.len());
    for lf3 in &sol.flop3_leaves {
        if !seen_f3_keys.insert(lf3.key.as_str()) {
            return Err(format!("G6/M5 duplicate exported Flop3 leaf key {:?}", lf3.key));
        }
        let exp_meta = expected_f3_meta.get(&lf3.key).ok_or_else(|| {
            format!(
                "G6/M5 unexpected exported Flop3 leaf key {:?} not in rebuilt spot tree",
                lf3.key
            )
        })?;
        if !lf3.reach_prob.is_finite()
            || lf3.reach_prob < 0.0
            || lf3
                .leaf_mean_u
                .iter()
                .any(|&u| !u.is_finite() || u < -1e-12 * pool_scale)
            || lf3
                .leaf_bystander_u
                .iter()
                .any(|&u| !u.is_finite() || u < -1e-12 * pool_scale)
            || lf3.base_rem_stacks.iter().any(|s| !s.is_finite() || *s < 0.0)
            || lf3
                .ranges_169
                .iter()
                .any(|rr| rr.iter().any(|r| !r.is_finite() || *r < 0.0))
        {
            return Err(format!(
                "G6/M5 Flop3 leaf {} contains non-finite or negative exported fields",
                lf3.key
            ));
        }
        if lf3.base_rem_stacks.len() != n || lf3.leaf_bystander_u.len() != n {
            return Err(format!(
                "G6/M5 Flop3 leaf {} shape mismatch (expected n={n})",
                lf3.key
            ));
        }
        if lf3.seats != exp_meta.seats
            || lf3.pot != exp_meta.pot
            || lf3.rem_stacks != exp_meta.rem_stacks
            || lf3
                .base_rem_stacks
                .iter()
                .zip(exp_meta.base_rem.iter())
                .any(|(a, b)| !((a - b).abs() < 1e-6))
        {
            return Err(format!(
                "G6/M5 Flop3 leaf {} metadata mismatch against independently rebuilt tree",
                lf3.key
            ));
        }
        for &pk in &lf3.seats {
            if !(lf3.leaf_bystander_u[pk].abs() < 1e-12 * pool_scale) {
                return Err(format!(
                    "G6/M5 Flop3 leaf {} non-zero bystander entry on active seat {pk}",
                    lf3.key
                ));
            }
        }
        let mut seat_reaches = vec![[1.0f64; NUM_CLASSES_169]; n];
        let mut cur_key = String::new();
        for tag in lf3.key.split('-').filter(|t| !t.is_empty()) {
            let dec = sol.decision(&cur_key).ok_or_else(|| {
                format!(
                    "G6/M5 Flop3 leaf {} missing parent decision at key={cur_key:?}",
                    lf3.key
                )
            })?;
            let a_idx = dec
                .actions
                .iter()
                .position(|a| a.short_tag() == tag)
                .ok_or_else(|| {
                    format!(
                        "G6/M5 Flop3 leaf {} action tag {tag:?} not found at {cur_key:?}",
                        lf3.key
                    )
                })?;
            let off = a_idx * NUM_CLASSES_169;
            for c in 0..NUM_CLASSES_169 {
                let p = dec.action_probs[off + c] as f64;
                seat_reaches[dec.seat][c] *= p;
            }
            if cur_key.is_empty() {
                cur_key.push_str(tag);
            } else {
                cur_key.push('-');
                cur_key.push_str(tag);
            }
        }
        let mut expected_reach = 1.0f64;
        let mut seat_masses = vec![0.0f64; n];
        for s in 0..n {
            let mut m_s = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                m_s += class_prob[c] * seat_reaches[s][c];
            }
            seat_masses[s] = m_s;
            expected_reach *= m_s;
        }
        let structurally_zero = seat_masses.iter().any(|&m| m <= 1e-18);
        if structurally_zero || expected_reach <= 1e-12 {
            if !(lf3.reach_prob <= 1e-12 && (lf3.reach_prob - expected_reach).abs() <= 1e-12) {
                return Err(format!(
                    "G6/M5 Flop3 leaf {} zero/near-zero reach_prob mismatch: exported={:.6e} vs {:.6e}",
                    lf3.key, lf3.reach_prob, expected_reach
                ));
            }
            let zero_tol = 1e-12 * pool_scale;
            let is_all_zero = lf3.leaf_mean_u.iter().all(|&u| u.abs() <= zero_tol)
                && lf3.leaf_bystander_u.iter().all(|&u| u.abs() <= zero_tol);
            if structurally_zero && !is_all_zero {
                return Err(format!(
                    "G6/M5 structurally zero-reach Flop3 leaf {} MUST export zeros",
                    lf3.key
                ));
            }
            if !structurally_zero && !is_all_zero {
                let sum_a: f64 = lf3.leaf_mean_u.iter().sum();
                let sum_b: f64 = lf3.leaf_bystander_u.iter().sum();
                let cons_z = (sum_a + sum_b - pool).abs();
                if !(cons_z < 1e-12 * pool_scale) {
                    return Err(format!(
                        "G6/M5 near-zero Flop3 leaf {} conservation error {cons_z:.3e}",
                        lf3.key
                    ));
                }
            }
            continue;
        }

        // 1. Direct CFR-exported 3-way leaf conservation (`< 1e-12 * Pool`)!
        let sum_active: f64 = lf3.leaf_mean_u.iter().sum();
        let sum_byst: f64 = lf3.leaf_bystander_u.iter().sum();
        let cons_err = (sum_active + sum_byst - pool).abs();
        if !(cons_err < 1e-12 * pool_scale) {
            return Err(format!(
                "G6/M5 Flop3 leaf {} conservation error {cons_err:.3e} >= {:.1e} (u={:?} by_sum={:.6} pool={:.6})",
                lf3.key,
                1e-12 * pool_scale,
                lf3.leaf_mean_u,
                sum_byst,
                pool
            ));
        }
        max_cons_err = max_cons_err.max(cons_err);

        // 2. Exact `conv(Gamma_3)` 3D hull feasibility check on exported active means!
        let surf = &exp_meta.surface;
        let mut exp_m = [0.0f64; 3];
        for k in 0..3 {
            if surf.flat[k] {
                if !((lf3.leaf_mean_u[k] - surf.u_fold[k]).abs() < 1e-12 * pool_scale) {
                    return Err(format!(
                        "G6/M5 flat Flop3 leaf {} seat {k} violated constant utility: {:.12} vs {:.12}",
                        lf3.key, lf3.leaf_mean_u[k], surf.u_fold[k]
                    ));
                }
                exp_m[k] = 0.0;
            } else {
                exp_m[k] = (lf3.leaf_mean_u[k] - surf.u_fold[k]) / surf.d_eff[k];
            }
        }
        let proj_m = surf.project_range_means_to_hull_3d(exp_m);
        let hull_err = ((exp_m[0] - proj_m[0]).powi(2)
            + (exp_m[1] - proj_m[1]).powi(2)
            + (exp_m[2] - proj_m[2]).powi(2))
        .sqrt();
        let hull_tol = if spot.fgs_depth > 0 { 1e-3 } else { 1e-5 };
        if !(hull_err < hull_tol) {
            return Err(format!(
                "G6/M5 Flop3 leaf {} exited conv(Gamma_3): hull_err={hull_err:.3e} (tol={hull_tol:.1e})",
                lf3.key
            ));
        }
        max_hull_err = max_hull_err.max(hull_err);

        // 3. Independent re-evaluation parity on active-seat means!
        let [p0, p1, p2] = lf3.seats;
        let p_opp = [
            eval_2opp_joint_prob_52(&seat_reaches[p1], &seat_reaches[p2]),
            eval_2opp_joint_prob_52(&seat_reaches[p0], &seat_reaches[p2]),
            eval_2opp_joint_prob_52(&seat_reaches[p0], &seat_reaches[p1]),
        ];
        let u_norm_3 = if let Some(net3) = pvn_3w {
            net3.evaluate_cond_ev_3way(surf, &lf3.ranges_169, &exp_meta.u13_checkdown).0
        } else {
            let mut r64 = [[0.0f64; NUM_CLASSES_169]; 3];
            for k in 0..3 {
                for c in 0..NUM_CLASSES_169 {
                    r64[k][c] = lf3.ranges_169[k][c] as f64;
                }
            }
            compute_3way_preflop_exact_anchor(&r64, &exp_meta.u13_checkdown).1
        };
        let mut m_re = [0.0f64; 3];
        for k in 0..3 {
            let pk = lf3.seats[k];
            let mut sn = 0.0f64;
            let mut sw = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                let w = class_prob[c] * seat_reaches[pk][c] * p_opp[k][c];
                sn += w * (u_norm_3[k][c] as f64);
                sw += w;
            }
            m_re[k] = if sw > 1e-18 { sn / sw } else { 0.0 };
        }
        let p_re = surf.project_range_means_to_hull_3d(m_re);
        let reeval_tol = if spot.fgs_depth > 0 {
            1e-3 * pool_scale
        } else {
            1e-4 * pool_scale
        };
        for k in 0..3 {
            let u_re = if surf.flat[k] {
                surf.u_fold[k]
            } else {
                surf.u_fold[k] + surf.d_eff[k] * p_re[k]
            };
            let err_k = (u_re - lf3.leaf_mean_u[k]).abs();
            if !(err_k < reeval_tol) {
                return Err(format!(
                    "G6/M5 Flop3 leaf {} seat {k} re-eval mismatch {err_k:.3e} >= {reeval_tol:.1e}",
                    lf3.key
                ));
            }
        }

        // 4. Independent per-seat bystander parity!
        if n > 3 {
            let exp_by = allocate_flop3_leaf_bystander_utilities(exp_meta, n, lf3.leaf_mean_u);
            let seat_tol = if spot.fgs_depth > 0 {
                1e-4 * pool_scale
            } else {
                1e-10 * pool_scale
            };
            for s in 0..n {
                let err_s = (lf3.leaf_bystander_u[s] - exp_by[s]).abs();
                if !(err_s < seat_tol) {
                    return Err(format!(
                        "G6/M5 Flop3 leaf {} seat {s} bystander mismatch: got={:.8} exp={:.8}",
                        lf3.key, lf3.leaf_bystander_u[s], exp_by[s]
                    ));
                }
                max_seat_err = max_seat_err.max(err_s);
            }
        }
    }
    if seen_f3_keys.len() != expected_f3_meta.len() {
        return Err(format!(
            "G6/M5 Flop3 leaf set incomplete: exported {} vs expected {}",
            seen_f3_keys.len(),
            expected_f3_meta.len()
        ));
    }

    Ok((max_hull_err, max_cons_err, max_seat_err))
}

#[derive(Debug, Clone)]
enum MttNodeKind {
    Decision {
        seat: usize,
        actions: Vec<MttPreflopAction>,
        children: Vec<usize>,
    },
    Deterministic {
        winner: usize,
        u: Vec<f64>,
        /// When `winner` shoved all-in and seats in `fmask` folded directly to the shove,
        /// matches the exact 3-seat `AllIn2(winner, k)` bystander measure for clean telescoping!
        allin_shover: Option<(usize, u16)>,
    },
    AllIn2 {
        p0: usize,
        p1: usize,
        u_p0_wins: Vec<f64>,
        u_p1_wins: Vec<f64>,
        u_tie: Vec<f64>,
        p0_busts_on_lose: bool,
        p1_busts_on_lose: bool,
    },
    AllIn3 {
        p0: usize,
        p1: usize,
        p2: usize,
        u_outcomes: Vec<Vec<f64>>,
        busts_by_outcome: Vec<[bool; 3]>,
    },
    HuFlop(HuFlopLeafMeta),
    Flop3Pending {
        seats: [usize; 3],
        pot: u32,
        rem_stacks: [u32; 3],
        base_rem: Vec<f64>,
    },
    Flop3(Flop3LeafMeta),
}

/// Build `Flop3LeafMeta` for every `Flop3Pending` node in parallel via rayon (16x faster on 6..9-max!).
fn finalize_flop3_nodes(nodes: &mut [MttTreeNode], spot: &MttPreflopSpot) -> Result<(), String> {
    let n = spot.num_players();
    let fast_coarse = spot.fgs_depth >= 1 || n >= 7;
    let build_one = |nd: &mut MttTreeNode| -> Result<(), String> {
        let (s3, pot, rem_stacks, base_rem) = match &nd.kind {
            MttNodeKind::Flop3Pending {
                seats,
                pot,
                rem_stacks,
                base_rem,
            } => (*seats, *pot, *rem_stacks, base_rem.clone()),
            _ => return Ok(()),
        };
        let is_raked_cash = spot.rake.is_raked();
        let mut u_seat_win = [Vec::new(), Vec::new(), Vec::new()];
        if is_raked_cash {
            let total_table = spot.total_table_chips();
            let r_pot = spot.rake.rake_for_pot_f64(pot as f64, false);
            for k in 0..3 {
                let mut u_k: Vec<f64> = base_rem.iter().map(|&s| s / total_table).collect();
                u_k[s3[k]] = (base_rem[s3[k]] + pot as f64 - r_pot).max(0.0) / total_table;
                u_seat_win[k] = u_k;
            }
        } else {
            for k in 0..3 {
                let mut st_k = base_rem.clone();
                st_k[s3[k]] += pot as f64;
                u_seat_win[k] = spot.eval_terminal_equities(&st_k)?;
            }
        }
        let total_pool: f64 = u_seat_win[0].iter().sum();
        let u_clash_avg = if is_raked_cash {
            u_seat_win[0].clone()
        } else {
            build_flop3_clash_avg(spot, &base_rem, s3, pot, rem_stacks)?
        };
        let surface = if is_raked_cash {
            let total_table = spot.total_table_chips();
            let r0 = [rem_stacks[0] as f64, rem_stacks[1] as f64, rem_stacks[2] as f64];
            let p0_f = pot as f64;
            let rake = spot.rake;
            MultiwayUtilitySurface3::from_smooth_utility_fn(
                pot,
                rem_stacks,
                |st3| {
                    let mut loss_sum = 0.0f64;
                    let mut gain = [0.0f64; 3];
                    let mut gain_sum = 0.0f64;
                    for k in 0..3 {
                        let d = st3[k] - r0[k];
                        if d < 0.0 {
                            loss_sum += -d;
                        } else {
                            gain[k] = d;
                            gain_sum += d;
                        }
                    }
                    let final_pot = p0_f + 2.0 * loss_sum;
                    let r = rake.rake_for_pot_f64(final_pot, false);
                    let mut out = [0.0f64; 3];
                    for k in 0..3 {
                        let rk = if gain_sum > 1e-9 && gain[k] > 0.0 {
                            r * (gain[k] / gain_sum)
                        } else {
                            0.0
                        };
                        out[k] = (st3[k] - rk).max(0.0) / total_table;
                    }
                    out
                },
                MultiwayBountyJumps3::default(),
                [1.0; 3],
                fast_coarse,
            )
        } else {
            MultiwayUtilitySurface3::from_smooth_utility_fn(
                pot,
                rem_stacks,
                |st3| {
                    let mut st_all = base_rem.clone();
                    st_all[s3[0]] = st3[0].max(0.0);
                    st_all[s3[1]] = st3[1].max(0.0);
                    st_all[s3[2]] = st3[2].max(0.0);
                    let eq = spot
                        .eval_equities(&st_all)
                        .expect("validated spot equities cannot fail");
                    [eq[s3[0]], eq[s3[1]], eq[s3[2]]]
                },
                MultiwayBountyJumps3::default(),
                [total_pool; 3],
                fast_coarse,
            )
        };
        let mut u13_checkdown = [[0.0f64; 3]; NUM_3WAY_SHOWDOWN_OUTCOMES];
        let total_table = spot.total_table_chips();
        let r_pot = if is_raked_cash {
            spot.rake.rake_for_pot_f64(pot as f64, false)
        } else {
            0.0
        };
        for o in 0..NUM_3WAY_SHOWDOWN_OUTCOMES {
            let top = showdown_rank_groups_3way(o)[0];
            if is_raked_cash {
                let net_sh = (pot as f64 - r_pot).max(0.0) / top.len() as f64;
                for k in 0..3 {
                    let won_k = if top.contains(&k) { net_sh } else { 0.0 };
                    let uk = (rem_stacks[k] as f64 + won_k) / total_table;
                    u13_checkdown[o][k] = if surface.flat[k] {
                        0.0
                    } else {
                        (uk - surface.u_fold[k]) / surface.d_eff[k]
                    };
                }
            } else {
                let mut st_o = base_rem.clone();
                let sh = pot as f64 / top.len() as f64;
                for &w in top {
                    st_o[s3[w]] += sh;
                }
                let eq = spot.eval_terminal_equities(&st_o)?;
                for k in 0..3 {
                    u13_checkdown[o][k] = if surface.flat[k] {
                        0.0
                    } else {
                        (eq[s3[k]] - surface.u_fold[k]) / surface.d_eff[k]
                    };
                }
            }
        }
        nd.kind = MttNodeKind::Flop3(Flop3LeafMeta {
            seats: s3,
            pot,
            rem_stacks,
            surface,
            u13_checkdown,
            u_seat_win,
            u_clash_avg,
            total_pool,
            base_rem,
            is_raked_cash,
        });
        Ok(())
    };
    let n_pending = nodes
        .iter()
        .filter(|nd| matches!(nd.kind, MttNodeKind::Flop3Pending { .. }))
        .count();
    if n_pending >= 4 && rayon::current_thread_index().is_none() {
        nodes.par_iter_mut().try_for_each(build_one)
    } else {
        nodes.iter_mut().try_for_each(build_one)
    }
}

#[derive(Debug, Clone)]
struct MttTreeNode {
    key: String,
    kind: MttNodeKind,
    /// Action-major regrets `[num_actions * 169]`.
    regrets: Vec<f64>,
    /// Action-major average strategy sums `[num_actions * 169]`.
    strat_sum: Vec<f64>,
}

#[derive(Debug, Clone)]
struct BuildState {
    next_seat: usize,
    total_commits: Vec<u32>,
    live_bets: Vec<u32>,
    folded: u16,
    allin: u16,
    acted_since_raise: u16,
    highest_live_bet: u32,
    /// Last full bet/raise live level (for Poker TDA Rule 49-A/B reopening semantics).
    last_full_raise_bet: u32,
    /// Last full-raise increment (`>= big_blind`).
    last_full_raise_inc: u32,
    /// Bitmask of seats that have already acted at or since `last_full_raise_bet` and therefore
    /// CANNOT reopen betting when facing only an incomplete short all-in raise (`< last_full_raise_inc`).
    cannot_reopen_mask: u16,
    num_raises: u8,
    last_raiser: Option<usize>,
    caller_count: usize,
}

fn precompute_3way_mtt_outcomes(
    spot: &MttPreflopSpot,
    total_commits: &[u32],
    live_commits: &[u32],
    indiv_antes: &[u32],
    communal_dead: &[u32],
    p0: usize,
    p1: usize,
    p2: usize,
) -> Result<(Vec<Vec<f64>>, Vec<[bool; 3]>), String> {
    let orders: [&[&[usize]]; 13] = [
        &[&[p0], &[p1], &[p2]],
        &[&[p0], &[p2], &[p1]],
        &[&[p1], &[p0], &[p2]],
        &[&[p1], &[p2], &[p0]],
        &[&[p2], &[p0], &[p1]],
        &[&[p2], &[p1], &[p0]],
        &[&[p0, p1], &[p2]],
        &[&[p0, p2], &[p1]],
        &[&[p1, p2], &[p0]],
        &[&[p0], &[p1, p2]],
        &[&[p1], &[p0, p2]],
        &[&[p2], &[p0, p1]],
        &[&[p0, p1, p2]],
    ];
    let mut out = Vec::with_capacity(13);
    let mut busts = Vec::with_capacity(13);
    for ord in orders {
        let mut fs = crate::icm_preflop::settle_side_pots_exact(
            &spot.stacks,
            live_commits,
            indiv_antes,
            communal_dead,
            ord,
        );
        if spot.dead_pot > 0 && !ord.is_empty() && !ord[0].is_empty() {
            let share = spot.dead_pot as f64 / ord[0].len() as f64;
            for &w in ord[0] {
                fs[w] += share;
            }
        }
        busts.push([fs[p0] <= 1e-9, fs[p1] <= 1e-9, fs[p2] <= 1e-9]);
        out.push(spot.eval_terminal_with_rake(&fs, total_commits, live_commits, false)?);
    }
    Ok((out, busts))
}

fn find_next_actor(st: &BuildState, n: usize) -> Option<usize> {
    for step in 0..n {
        let s = (st.next_seat + step) % n;
        let bit = 1u16 << s;
        if (st.folded & bit) == 0 && (st.allin & bit) == 0 && (st.acted_since_raise & bit) == 0 {
            return Some(s);
        }
    }
    None
}

/// Lightweight public decision-node state snapshot extracted directly from `build_mtt_tree`
/// (zero terminal ICM/Flop evaluations, `< 0.05 ms` per 6-max tree) for exact bit-identical
/// feature encoding in `PDRPFM01` training data generation and live amortized inference!
#[derive(Debug, Clone)]
pub struct MttDecisionNodeContext {
    pub key: String,
    pub seat: usize,
    pub actions: Vec<MttPreflopAction>,
    pub total_commits: Vec<u32>,
    pub live_bets: Vec<u32>,
    pub folded: u16,
    pub allin: u16,
    pub acted_since_raise: u16,
    pub highest_live_bet: u32,
    pub cannot_reopen_mask: u16,
    pub num_raises: u8,
    pub last_raiser: Option<usize>,
    pub caller_count: usize,
    /// Per legal action: true if taking this action immediately closes preflop betting.
    pub action_is_closing: Vec<bool>,
    /// Per legal action: true if taking this action leads directly to a 3-way non-all-in Flop.
    pub action_leads_to_flop3: Vec<bool>,
}

/// Extract exact public decision-node contexts for EVERY decision node in `spot` (`< 0.05 ms`),
/// using the exact same tree topology and legal-action logic as `solve_mtt_preflop`.
pub fn extract_mtt_decision_contexts(
    spot: &MttPreflopSpot,
) -> Result<Vec<MttDecisionNodeContext>, String> {
    spot.validate()?;
    let n = spot.num_players();
    let (total_commits, live_bets) = spot.posted_commits_and_live();
    let folded_init: u16 = if spot.initial_folded_seats > 0 {
        ((1u32 << spot.initial_folded_seats) - 1) as u16
    } else {
        0u16
    };
    let mut allin_init = 0u16;
    for p in spot.initial_folded_seats..n {
        if total_commits[p] >= spot.stacks[p] {
            allin_init |= 1u16 << p;
        }
    }
    let highest_live_init = live_bets.iter().copied().max().unwrap_or(0);
    let root_st = BuildState {
        next_seat: spot.initial_folded_seats.min(n.saturating_sub(1)),
        total_commits,
        live_bets,
        folded: folded_init,
        allin: allin_init,
        acted_since_raise: 0,
        highest_live_bet: highest_live_init,
        last_full_raise_bet: highest_live_init,
        last_full_raise_inc: spot.big_blind,
        cannot_reopen_mask: 0,
        num_raises: 0,
        last_raiser: None,
        caller_count: 0,
    };
    let mut dummy_nodes = Vec::new();
    let mut out = Vec::new();
    build_mtt_tree_impl(&mut dummy_nodes, spot, root_st, String::new(), Some(&mut out))?;
    Ok(out)
}

fn build_mtt_tree(
    nodes: &mut Vec<MttTreeNode>,
    spot: &MttPreflopSpot,
    st: BuildState,
    key: String,
) -> Result<usize, String> {
    build_mtt_tree_impl(nodes, spot, st, key, None)
}

fn build_mtt_tree_impl(
    nodes: &mut Vec<MttTreeNode>,
    spot: &MttPreflopSpot,
    st: BuildState,
    key: String,
    mut ctx_only: Option<&mut Vec<MttDecisionNodeContext>>,
) -> Result<usize, String> {
    let n = spot.num_players();
    let live_seats: Vec<usize> = (0..n).filter(|&p| (st.folded & (1u16 << p)) == 0).collect();

    // Terminal 1: Sole survivor wins uncontested pot!
    let (_, posted_live, indiv_antes, communal_dead) = spot.posted_commits_split();
    if live_seats.len() <= 1 {
        if ctx_only.is_some() {
            return Ok(0);
        }
        let winner = live_seats.first().copied().unwrap_or(spot.bb_seat());
        let mut fs = crate::icm_preflop::settle_side_pots_exact(
            &spot.stacks,
            &st.live_bets,
            &indiv_antes,
            &communal_dead,
            &[&[winner]],
        );
        if spot.dead_pot > 0 {
            fs[winner] += spot.dead_pot as f64;
        }
        let u = spot.eval_terminal_with_rake(&fs, &st.total_commits, &st.live_bets, true)?;
        let allin_shover = if (st.allin & (1u16 << winner)) != 0 {
            let fmask = st.acted_since_raise & !(1u16 << winner);
            if fmask != 0 { Some((winner, fmask)) } else { None }
        } else {
            None
        };
        let id = nodes.len();
        nodes.push(MttTreeNode {
            key,
            kind: MttNodeKind::Deterministic {
                winner,
                u,
                allin_shover,
            },
            regrets: Vec::new(),
            strat_sum: Vec::new(),
        });
        return Ok(id);
    }

    let next_actor = find_next_actor(&st, n);
    let can_act_count = live_seats
        .iter()
        .filter(|&&p| (st.allin & (1u16 << p)) == 0)
        .count();
    let active_allin_count = live_seats
        .iter()
        .filter(|&&p| (st.allin & (1u16 << p)) != 0)
        .count();

    // Check if betting round is closed!
    let closed = next_actor.is_none()
        || (can_act_count <= 1
            && next_actor
                .map(|s| st.live_bets[s] >= st.highest_live_bet)
                .unwrap_or(true));

    if closed {
        if ctx_only.is_some() {
            return Ok(0);
        }
        // Exact 3-player non-all-in 3-Way Flop Leaf (`Flop3`, zero preflop side pots)!
        // Materialized in parallel by `finalize_flop3_nodes` right after tree build.
        if active_allin_count == 0 && live_seats.len() == 3 {
            let mut s3 = [live_seats[0], live_seats[1], live_seats[2]];
            s3.sort_by_key(|&s| spot.postflop_order_index_for_spot(s));
            let pot: u32 = st
                .total_commits
                .iter()
                .sum::<u32>()
                .saturating_add(spot.dead_pot);
            let base_rem: Vec<f64> = (0..n)
                .map(|p| spot.stacks[p].saturating_sub(st.total_commits[p]) as f64)
                .collect();
            let rem_stacks = [
                spot.stacks[s3[0]].saturating_sub(st.total_commits[s3[0]]),
                spot.stacks[s3[1]].saturating_sub(st.total_commits[s3[1]]),
                spot.stacks[s3[2]].saturating_sub(st.total_commits[s3[2]]),
            ];
            let id = nodes.len();
            nodes.push(MttTreeNode {
                key,
                kind: MttNodeKind::Flop3Pending {
                    seats: s3,
                    pot,
                    rem_stacks,
                    base_rem,
                },
                regrets: Vec::new(),
                strat_sum: Vec::new(),
            });
            return Ok(id);
        }

        // Any all-in contender -> exact showdown (2-way or 3-way)!
        if active_allin_count > 0 || live_seats.len() >= 3 {
            if live_seats.len() > 3 {
                return Err(format!(
                    "mtt_preflop internal invariant violated: {}-way showdown at key={key:?} (max 3 contenders)",
                    live_seats.len()
                ));
            }
            if live_seats.len() == 2 {
                let (p0, p1) = (live_seats[0], live_seats[1]);
                let mut fs0 = crate::icm_preflop::settle_side_pots_exact(
                    &spot.stacks,
                    &st.live_bets,
                    &indiv_antes,
                    &communal_dead,
                    &[&[p0], &[p1]],
                );
                let mut fs1 = crate::icm_preflop::settle_side_pots_exact(
                    &spot.stacks,
                    &st.live_bets,
                    &indiv_antes,
                    &communal_dead,
                    &[&[p1], &[p0]],
                );
                let mut fst = crate::icm_preflop::settle_side_pots_exact(
                    &spot.stacks,
                    &st.live_bets,
                    &indiv_antes,
                    &communal_dead,
                    &[&[p0, p1]],
                );
                if spot.dead_pot > 0 {
                    let dp = spot.dead_pot as f64;
                    fs0[p0] += dp;
                    fs1[p1] += dp;
                    fst[p0] += 0.5 * dp;
                    fst[p1] += 0.5 * dp;
                }
                let u0 = spot.eval_terminal_with_rake(&fs0, &st.total_commits, &st.live_bets, false)?;
                let u1 = spot.eval_terminal_with_rake(&fs1, &st.total_commits, &st.live_bets, false)?;
                let ut = spot.eval_terminal_with_rake(&fst, &st.total_commits, &st.live_bets, false)?;
                let p0_busts_on_lose = fs1[p0] <= 1e-9;
                let p1_busts_on_lose = fs0[p1] <= 1e-9;
                let id = nodes.len();
                nodes.push(MttTreeNode {
                    key,
                    kind: MttNodeKind::AllIn2 {
                        p0,
                        p1,
                        u_p0_wins: u0,
                        u_p1_wins: u1,
                        u_tie: ut,
                        p0_busts_on_lose,
                        p1_busts_on_lose,
                    },
                    regrets: Vec::new(),
                    strat_sum: Vec::new(),
                });
                return Ok(id);
            } else {
                let (p0, p1, p2) = (live_seats[0], live_seats[1], live_seats[2]);
                let (u_outcomes, busts_by_outcome) = precompute_3way_mtt_outcomes(
                    spot,
                    &st.total_commits,
                    &st.live_bets,
                    &indiv_antes,
                    &communal_dead,
                    p0,
                    p1,
                    p2,
                )?;
                let id = nodes.len();
                nodes.push(MttTreeNode {
                    key,
                    kind: MttNodeKind::AllIn3 {
                        p0,
                        p1,
                        p2,
                        u_outcomes,
                        busts_by_outcome,
                    },
                    regrets: Vec::new(),
                    strat_sum: Vec::new(),
                });
                return Ok(id);
            }
        }

        // Exact 2-player non-all-in HU Flop Leaf!
        let (a, b) = (live_seats[0], live_seats[1]);
        let (oop, ip) = if spot.postflop_order_index_for_spot(a)
            < spot.postflop_order_index_for_spot(b)
        {
            (a, b)
        } else {
            (b, a)
        };
        let pot: u32 = st
            .total_commits
            .iter()
            .sum::<u32>()
            .saturating_add(spot.dead_pot);
        let oop_rem = spot.stacks[oop].saturating_sub(st.total_commits[oop]);
        let ip_rem = spot.stacks[ip].saturating_sub(st.total_commits[ip]);
        let eff_stack = oop_rem.min(ip_rem);
        let spr = eff_stack as f64 / pot.max(1) as f64;
        // Postflop `can_donk = true` if OOP was not the last preflop aggressor (standard convention).
        let can_donk = st.last_raiser != Some(oop);

        // Precompute exact 4-point ICM/FGS curve for concavity-adjusted HU Flop evaluation.
        let base_rem: Vec<f64> = (0..n)
            .map(|p| spot.stacks[p].saturating_sub(st.total_commits[p]) as f64)
            .collect();
        let mut s_ow = base_rem.clone();
        s_ow[oop] += pot as f64;
        let mut s_iw = base_rem.clone();
        s_iw[ip] += pot as f64;

        // Full effective-stack clash risk: use `eff_stack` directly (not truncated at `2.5 * pot`)
        // so 20BB/30BB stacks facing a 50BB coverer experience their true `0BB` bust concavity,
        // AND `risk_frac` decreases monotonically with SPR (low-SPR 3B pots stack off at ~50-70%,
        // deep-SPR SRPs at ~15-30%; prevents low-SPR non-all-in 3-bets from becoming ICM-free havens!).
        let risk_extra = eff_stack as f64;
        let mut s_owe = s_ow.clone();
        s_owe[oop] += risk_extra;
        s_owe[ip] = (s_owe[ip] - risk_extra).max(0.0);
        let mut s_iwe = s_iw.clone();
        s_iwe[ip] += risk_extra;
        s_iwe[oop] = (s_iwe[oop] - risk_extra).max(0.0);

        let (u_oop_win, u_ip_win, u_oop_win_extra, u_ip_win_extra) = if spot.rake.is_raked() {
            let total_table = spot.total_table_chips();
            let r_pot = spot.rake.rake_for_pot_f64(pot as f64, false);
            let r_ex = spot
                .rake
                .rake_for_pot_f64(pot as f64 + 2.0 * risk_extra, false);
            let mut u_ow: Vec<f64> = s_ow.iter().map(|&s| s / total_table).collect();
            u_ow[oop] = (s_ow[oop] - r_pot).max(0.0) / total_table;
            let mut u_iw: Vec<f64> = s_iw.iter().map(|&s| s / total_table).collect();
            u_iw[ip] = (s_iw[ip] - r_pot).max(0.0) / total_table;
            let mut u_owe: Vec<f64> = s_owe.iter().map(|&s| s / total_table).collect();
            u_owe[oop] = (s_owe[oop] - r_ex).max(0.0) / total_table;
            let mut u_iwe: Vec<f64> = s_iwe.iter().map(|&s| s / total_table).collect();
            u_iwe[ip] = (s_iwe[ip] - r_ex).max(0.0) / total_table;
            (u_ow, u_iw, u_owe, u_iwe)
        } else {
            (
                spot.eval_terminal_equities(&s_ow)?,
                spot.eval_terminal_equities(&s_iw)?,
                spot.eval_terminal_equities(&s_owe)?,
                spot.eval_terminal_equities(&s_iwe)?,
            )
        };

        let total_pool: f64 = u_oop_win.iter().sum();
        let pool_scale = total_pool.abs().max(1e-300);
        let bf_eps = 1e-12 * pool_scale;

        // Full effective-stack elimination-risk Bubble Factors (scale-invariant; Carbon R10 P1-D!).
        let (bf_oop_allin, bf_ip_allin) = if eff_stack > 0 {
            let u_mid_o = 0.5 * (u_ip_win[oop] + u_oop_win[oop]);
            let u_mid_i = 0.5 * (u_oop_win[ip] + u_ip_win[ip]);
            let loss_o = (u_mid_o - u_ip_win_extra[oop]).max(0.0);
            let gain_o = (u_oop_win_extra[oop] - u_mid_o).max(0.0);
            let bf_o = if loss_o <= bf_eps && gain_o <= bf_eps {
                1.0
            } else {
                (loss_o / gain_o.max(bf_eps)).clamp(0.5, 25.0)
            };
            let loss_i = (u_mid_i - u_oop_win_extra[ip]).max(0.0);
            let gain_i = (u_ip_win_extra[ip] - u_mid_i).max(0.0);
            let bf_i = if loss_i <= bf_eps && gain_i <= bf_eps {
                1.0
            } else {
                (loss_i / gain_i.max(bf_eps)).clamp(0.5, 25.0)
            };
            (bf_o, bf_i)
        } else {
            (1.0, 1.0)
        };

        // True postflop all-in clash likelihood decreases BOTH with SPR (deep SRPs rarely stack off
        // 100% of stacks; low-SPR 3BPs stack off frequently) AND with `min(BF_oop, BF_ip)` (when
        // BOTH contenders are bubble-locked — e.g. 30BB SB vs 20BB BB — they play small-pot poker
        // instead of suicidally clashing and handing a fake bystander windfall to a folding BTN!).
        let min_bf = bf_oop_allin.min(bf_ip_allin).max(1.0);
        let risk_frac = if risk_extra > 1e-6 {
            (0.55 / ((1.0 + 1.5 * spr) * min_bf)).clamp(0.015, 0.55)
        } else {
            0.0
        };
        let hu_curve = if spot.rake.is_raked() {
            let total_table = spot.total_table_chips();
            let so0 = oop_rem as f64;
            let si0 = ip_rem as f64;
            let p0 = pot as f64;
            let rake = spot.rake;
            HuUtilityCurve::from_utility_fn(pot, oop_rem, ip_rem, |so, si| {
                let extra = (so0 - so).max(si0 - si).max(0.0);
                let r = rake.rake_for_pot_f64(p0 + 2.0 * extra, false);
                let gain_o = so - so0;
                let gain_i = si - si0;
                let tie_eps = 1e-9 * p0.max(1.0);
                let (ro, ri) = if (gain_o - gain_i).abs() <= tie_eps {
                    (0.5 * r, 0.5 * r)
                } else if gain_o > gain_i {
                    (r, 0.0)
                } else {
                    (0.0, r)
                };
                ((so - ro) / total_table, (si - ri) / total_table)
            })
        } else if spot.fgs_depth <= 1 {
            // Exact uninterpolated curve for MH-ICM (`fgs_depth == 0`) AND production FGS-1
            // (`fgs_depth == 1`, ~1ms/leaf), eliminating 17-pt fold/elimination-kink interpolation
            // drift on deep/3-bet Bubble FGS-1 pots!
            HuUtilityCurve::from_utility_fn(pot, oop_rem, ip_rem, |so, si| {
                let mut st_s = base_rem.clone();
                st_s[oop] = so.max(0.0);
                st_s[ip] = si.max(0.0);
                let eq = spot
                    .eval_equities(&st_s)
                    .expect("validated spot equities cannot fail");
                (eq[oop], eq[ip])
            })
        } else {
            let p_f = pot.max(1) as f64;
            let s_f = eff_stack as f64 / p_f;
            let n_coarse = 33usize;
            let mut xis: Vec<f64> = (0..n_coarse)
                .map(|k| -s_f + (k as f64 / (n_coarse - 1) as f64) * (1.0 + 2.0 * s_f))
                .collect();
            for &anc in &[0.0f64, 0.5, 1.0] {
                if anc >= -s_f && anc <= 1.0 + s_f {
                    xis.push(anc);
                }
            }
            xis.sort_by(|a, b| a.total_cmp(b));
            xis.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
            let mut coarse: Vec<(f64, f64, f64)> = Vec::with_capacity(xis.len());
            for xi in xis {
                let so = (oop_rem as f64 + xi * p_f).max(0.0);
                let si = (ip_rem as f64 + (1.0 - xi) * p_f).max(0.0);
                let mut st_s = base_rem.clone();
                st_s[oop] = so;
                st_s[ip] = si;
                let eq = spot.eval_equities(&st_s)?;
                coarse.push((so, eq[oop], eq[ip]));
            }
            HuUtilityCurve::from_utility_fn(pot, oop_rem, ip_rem, |so, _si| {
                if so <= coarse[0].0 {
                    return (coarse[0].1, coarse[0].2);
                }
                let last = coarse.len() - 1;
                if so >= coarse[last].0 {
                    return (coarse[last].1, coarse[last].2);
                }
                let idx = coarse.partition_point(|c| c.0 <= so).saturating_sub(1).min(last - 1);
                let (x0, o0, i0) = coarse[idx];
                let (x1, o1, i1) = coarse[idx + 1];
                let t = ((so - x0) / (x1 - x0).max(1e-12)).clamp(0.0, 1.0);
                (o0 + t * (o1 - o0), i0 + t * (i1 - i0))
            })
        };

        let id = nodes.len();
        nodes.push(MttTreeNode {
            key,
            kind: MttNodeKind::HuFlop(HuFlopLeafMeta {
                oop,
                ip,
                pot,
                eff_stack,
                oop_rem,
                ip_rem,
                can_donk,
                u_oop_win,
                u_ip_win,
                u_oop_win_extra,
                u_ip_win_extra,
                bf_oop_allin,
                bf_ip_allin,
                risk_r: if risk_extra > 1e-6 {
                    risk_extra / pot.max(1) as f64
                } else {
                    1.0
                },
                risk_frac,
                hu_curve,
                total_pool,
                base_rem,
                is_raked_cash: spot.rake.is_raked(),
            }),
            regrets: Vec::new(),
            strat_sum: Vec::new(),
        });
        return Ok(id);
    }

    let seat = next_actor.unwrap();
    let bit = 1u16 << seat;
    let rem = spot.stacks[seat].saturating_sub(st.total_commits[seat]);
    let to_call = st.highest_live_bet.saturating_sub(st.live_bets[seat]);
    let bb = spot.big_blind;
    let max_live_to = st.live_bets[seat] + rem;
    let dead_ante_seat = st.total_commits[seat].saturating_sub(st.live_bets[seat]);

    // Effective remaining stack against the deepest other live seat.
    let max_opp_live = live_seats
        .iter()
        .filter(|&&p| p != seat)
        .map(|&p| spot.stacks[p].saturating_sub(st.total_commits[p]) + st.live_bets[p])
        .max()
        .unwrap_or(0);
    let eff_live = max_live_to.min(max_opp_live);

    let mut actions: Vec<MttPreflopAction> = Vec::with_capacity(4);
    let max_contenders = spot.max_allin_players.clamp(2, 3);
    // Astra R8 P1-1: Prospective-wager contender admission matching `icm_preflop.rs`!
    // Given a prospective live bet level `new_highest_live >= st.highest_live_bet`, the other live
    // seats unavoidably committed at that bet level are those ALREADY `allin` OR with
    // `live_bets[p] >= new_highest_live`. Any non-all-in seat with `live_bets[p] < new_highest_live`
    // faces a positive call and CAN fold — so raising/shoving over BB (e.g. SB iso-shoving 2000 on
    // `[40, 40, 2000, 2000]`) leaves BB foldable (`other_committed_at(2000) == 2 < 3`), while
    // calling `100` keeps BB committed (`other_committed_at(100) == 3 >= 3`, properly suppressed)!
    // Induction invariant: every valid state satisfies `committed(st) <= max_contenders`, and every
    // non-fold action requires `other_committed_at(new_highest) < max_contenders`, so NO terminal
    // can ever exceed `max_contenders` contenders!
    let other_committed_at = |new_highest_live: u32| -> usize {
        live_seats
            .iter()
            .filter(|&&p| {
                p != seat
                    && ((st.allin & (1u16 << p)) != 0 || st.live_bets[p] >= new_highest_live)
            })
            .count()
    };
    let other_committed_call = other_committed_at(st.highest_live_bet);
    // Certified Rev 3 Universal Prior-Investor Reservation Rule (Astra P0-4 & P1-R2-2, Carbon P0-8(1)):
    // On EVERY `to_call > 0` node (`num_raises >= 0`, including double incomplete short all-ins!),
    // reserve slots for live non-allin seats that already voluntarily invested chips beyond their
    // forced blind (`live_bets[p] > posted_live[p]`) and still have yet to act (`acted == 0`), so
    // downstream cold-callers can NEVER lock a prior voluntary investor out of calling with `AA`!
    let pending_prior_investors = live_seats
        .iter()
        .filter(|&&p| {
            p != seat
                && (st.allin & (1u16 << p)) == 0
                && (st.acted_since_raise & (1u16 << p)) == 0
                && st.live_bets[p] < st.highest_live_bet
                && st.live_bets[p] > posted_live[p]
        })
        .count();
    let is_cold_call = st.live_bets[seat] <= posted_live[seat];
    let effective_committed_for_call =
        other_committed_call + if is_cold_call { pending_prior_investors } else { 0 };
    let max_callers_for_flop = spot.max_flop_players.clamp(2, 3).saturating_sub(1);
    // Astra R9 P1-1 (Poker TDA Rule 49-A/B): An incomplete short all-in raise (< last_full_raise_inc)
    // does NOT reopen betting for any seat that already acted on or since `last_full_raise_bet`!
    let can_raise = (st.cannot_reopen_mask & bit) == 0;
    // General TDA Rule 43 min-raise level (Carbon R10 P2-1): `highest_live_bet + max(last_full_raise_inc, bb)`.
    let min_full_raise_to = st
        .highest_live_bet
        .saturating_add(st.last_full_raise_inc.max(bb));
    let is_facing_allin_level = live_seats
        .iter()
        .any(|&p| (st.allin & (1u16 << p)) != 0 && st.live_bets[p] >= st.highest_live_bet)
        || st
            .last_raiser
            .map(|r| (st.allin & (1u16 << r)) != 0)
            .unwrap_or(false);

    if can_act_count == 1 && to_call > 0 {
        // Every other live seat is ALREADY all-in: only Fold or Call/AllIn-Call is legal!
        actions.push(MttPreflopAction::Fold);
        if effective_committed_for_call < max_contenders {
            if rem <= to_call {
                actions.push(MttPreflopAction::AllIn(max_live_to));
            } else {
                actions.push(MttPreflopAction::Call);
            }
        }
    } else if st.num_raises == 0 {
        // Unopened pot (or SB limped into BB option, or sub-min-raise short-stack all-ins).
        if to_call > 0 {
            actions.push(MttPreflopAction::Fold);
            if rem <= to_call {
                if effective_committed_for_call < max_contenders {
                    actions.push(MttPreflopAction::AllIn(max_live_to));
                }
            } else if effective_committed_for_call < max_contenders
                && ((((seat == spot.sb_seat() && spot.allow_sb_limp)
                    || (seat != spot.bb_seat() && spot.allow_any_seat_limp))
                    && st.caller_count == 0)
                    || active_allin_count + 1 == max_contenders
                    || is_facing_allin_level)
            {
                // Allow SB limp in unopened pot, legal flat call when `max_contenders - 1` seats
                // are already forced all-in, OR calling an incomplete short all-in over the blinds.
                actions.push(MttPreflopAction::Call);
            }
        } else {
            // BB option facing SB limp (or check)
            actions.push(MttPreflopAction::Check);
        }

        // Open / Iso-raise size(s) (gated on `can_raise`!)
        let mut open_mults: Vec<f32> = if to_call == 0 && seat == spot.bb_seat() {
            vec![3.0] // BB iso-raise vs SB limp
        } else if let Some(multi) = spot
            .multi_open_sizes_by_seat
            .as_ref()
            .and_then(|v| v.get(seat))
            .filter(|m| !m.is_empty())
        {
            multi.clone()
        } else if let Some(&seat_open) = spot
            .open_sizes_by_seat
            .as_ref()
            .and_then(|v| v.get(seat))
            .filter(|v| v.is_finite() && **v >= 2.0)
        {
            vec![seat_open]
        } else {
            vec![spot.open_size_bb]
        };
        open_mults.sort_by(|a, b| a.total_cmp(b));
        let mut open_tos: Vec<u32> = Vec::with_capacity(open_mults.len());
        for om in open_mults {
            if !om.is_finite() || om <= 0.0 {
                continue;
            }
            let open_to = ((om * bb as f32).round() as u32).max(min_full_raise_to);
            if !open_tos.contains(&open_to) {
                open_tos.push(open_to);
            }
        }
        let min_open_to = open_tos
            .iter()
            .copied()
            .min()
            .unwrap_or(((spot.open_size_bb * bb as f32).round() as u32).max(min_full_raise_to));
        for &open_to in &open_tos {
            if can_raise
                && other_committed_at(open_to) < max_contenders
                && active_allin_count + 1 < max_contenders
                && open_to < max_live_to
                && open_to < (eff_live as f32 * 0.60) as u32
            {
                actions.push(MttPreflopAction::Open(open_to));
            }
        }
        let open_to = min_open_to;
        // Direct open-shove when short-stacked (<= 18 BB effective or open commits stack),
        // OR when covering an opponent at <= 30 BB effective, OR as a legal isolation shove when
        // `active_allin_count + 1 == max_contenders` (matching `icm_preflop.rs` on `[40,40,2000,2000]`)!
        let min_opp_live = live_seats
            .iter()
            .filter(|&&p| p != seat)
            .map(|&p| spot.stacks[p].saturating_sub(st.total_commits[p]) + st.live_bets[p])
            .min()
            .unwrap_or(u32::MAX);
        let is_cover_shove = max_live_to > min_opp_live && eff_live <= 30 * bb;
        let is_cap_iso_shove = active_allin_count + 1 == max_contenders;
        if can_raise
            && (eff_live <= 18 * bb
                || is_cover_shove
                || is_cap_iso_shove
                || open_to >= (eff_live as f32 * 0.60) as u32)
            && max_live_to > st.highest_live_bet
            && other_committed_at(max_live_to) < max_contenders
            && active_allin_count < max_contenders
        {
            actions.push(MttPreflopAction::AllIn(max_live_to));
        }
    } else if st.num_raises == 1 {
        // Facing a single open-raise (possibly with 1..=2 flat callers -> multiway / squeeze spot,
        // or an incomplete short all-in raise over the open!).
        actions.push(MttPreflopAction::Fold);

        if is_facing_allin_level {
            // Facing open-shove or short all-in over-raise: can call up to `max_contenders` (with prior-investor reservation),
            // OR iso-shove ONLY if `can_raise` (betting is open for `seat`) and `can_act_count > 1`!
            if effective_committed_for_call < max_contenders {
                if rem <= to_call {
                    actions.push(MttPreflopAction::AllIn(max_live_to));
                } else {
                    actions.push(MttPreflopAction::Call);
                }
            }
            if can_raise
                && can_act_count > 1
                && max_live_to > st.highest_live_bet
                && other_committed_at(max_live_to) < max_contenders
                && active_allin_count < max_contenders
            {
                actions.push(MttPreflopAction::AllIn(max_live_to));
            }
        } else {
            // Short-stack all-in call (`rem <= to_call`) is ALWAYS legal up to `max_contenders`.
            // Non-all-in flat call allowed up to `max_callers_for_flop` (`1` for HU, `2` for 3-way `Flop3`!).
            if rem <= to_call {
                if effective_committed_for_call < max_contenders {
                    actions.push(MttPreflopAction::AllIn(max_live_to));
                }
            } else if st.caller_count < max_callers_for_flop
                && effective_committed_for_call < max_contenders
            {
                actions.push(MttPreflopAction::Call);
            }
            // 3-Bet / Squeeze
            let is_ip = st
                .last_raiser
                .map(|r| {
                    spot.postflop_order_index_for_spot(seat)
                        > spot.postflop_order_index_for_spot(r)
                })
                .unwrap_or(false);
            let eff_bb_3b = eff_live as f32 / bb.max(1) as f32;
            let mult = if spot.stack_adaptive_3bet {
                if eff_bb_3b <= 18.0 {
                    if is_ip { 2.2 } else { 2.5 }
                } else if eff_bb_3b <= 26.0 {
                    if is_ip { 2.45 } else { 2.9 }
                } else if is_ip {
                    spot.three_bet_mult_ip
                } else {
                    spot.three_bet_mult_oop
                }
            } else if is_ip {
                spot.three_bet_mult_ip
            } else {
                spot.three_bet_mult_oop
            };
            let squeeze_bonus = (st.caller_count.min(2) as u32) * st.highest_live_bet;
            let three_bet_to = ((st.highest_live_bet as f32 * mult).round() as u32 + squeeze_bonus)
                .max(min_full_raise_to);
            let commit_frac_3b = if spot.stack_adaptive_3bet { 0.52 } else { 0.58 };
            let allow_non_allin_3b = if spot.stack_adaptive_3bet {
                eff_bb_3b >= 10.5 && three_bet_to < (eff_live as f32 * commit_frac_3b) as u32
            } else {
                three_bet_to < (eff_live as f32 * commit_frac_3b) as u32
            };
            let allow_4way_squeeze = st.caller_count < 2 || n <= 6;
            if let Some(small_mult) = spot.small_three_bet_mult {
                if small_mult.is_finite() && small_mult > 1.0 {
                    let small_to = ((st.highest_live_bet as f32 * small_mult).round() as u32
                        + squeeze_bonus)
                        .max(min_full_raise_to);
                    if can_raise
                        && allow_4way_squeeze
                        && other_committed_at(small_to) < max_contenders
                        && active_allin_count + 1 < max_contenders
                        && small_to < max_live_to
                        && small_to < (eff_live as f32 * commit_frac_3b) as u32
                        && small_to < three_bet_to
                    {
                        actions.push(MttPreflopAction::ThreeBet(small_to));
                    }
                }
            }
            if can_raise
                && allow_4way_squeeze
                && other_committed_at(three_bet_to) < max_contenders
                && active_allin_count + 1 < max_contenders
                && three_bet_to < max_live_to
                && allow_non_allin_3b
            {
                actions.push(MttPreflopAction::ThreeBet(three_bet_to));
            }
            // 3-Bet All-In jam (<= 35 BB effective or 3-bet commits stack or cap iso-shove)
            if can_raise
                && allow_4way_squeeze
                && (eff_live <= 35 * bb
                    || active_allin_count + 1 == max_contenders
                    || !allow_non_allin_3b)
                && max_live_to > st.highest_live_bet
                && other_committed_at(max_live_to) < max_contenders
                && active_allin_count < max_contenders
            {
                actions.push(MttPreflopAction::AllIn(max_live_to));
            }
        }
    } else if st.num_raises == 2 {
        // Facing a 3-Bet (or Squeeze / 3-Bet Jam).
        actions.push(MttPreflopAction::Fold);

        if is_facing_allin_level {
            if effective_committed_for_call < max_contenders {
                if rem <= to_call {
                    actions.push(MttPreflopAction::AllIn(max_live_to));
                } else {
                    actions.push(MttPreflopAction::Call);
                }
            }
            if can_raise
                && can_act_count > 1
                && max_live_to > st.highest_live_bet
                && other_committed_at(max_live_to) < max_contenders
                && active_allin_count < max_contenders
            {
                actions.push(MttPreflopAction::AllIn(max_live_to));
            }
        } else {
            // Flat-call 3-bet: short-stack all-in call allowed whenever `effective_committed_for_call < max_contenders`;
            // non-all-in flat call allows 3-way pots when `max_flop_players >= 3`, or exact legacy HU closing when `== 2`.
            let other_unacted = live_seats.iter().any(|&p| {
                p != seat
                    && (st.allin & (1u16 << p)) == 0
                    && (st.acted_since_raise & (1u16 << p)) == 0
            });
            let can_flat_3bet = if spot.max_flop_players >= 3 {
                st.caller_count < max_callers_for_flop
                    && effective_committed_for_call < max_contenders
                    && (!is_cold_call || n <= 6)
            } else {
                !other_unacted
                    && st.caller_count == 0
                    && effective_committed_for_call < max_contenders
            };
            if rem <= to_call {
                if effective_committed_for_call < max_contenders {
                    actions.push(MttPreflopAction::AllIn(max_live_to));
                }
            } else if can_flat_3bet {
                actions.push(MttPreflopAction::Call);
            }
            // 4-Bet (deep enough: >= 45 BB effective)
            let four_bet_to = ((st.highest_live_bet as f32 * spot.four_bet_mult).round() as u32)
                .max(min_full_raise_to);
            if can_raise
                && other_committed_at(four_bet_to) < max_contenders
                && active_allin_count + 1 < max_contenders
                && eff_live >= 45 * bb
                && four_bet_to < max_live_to
                && four_bet_to < (eff_live as f32 * 0.55) as u32
            {
                actions.push(MttPreflopAction::FourBet(four_bet_to));
            }
            if can_raise
                && max_live_to > st.highest_live_bet
                && other_committed_at(max_live_to) < max_contenders
                && active_allin_count < max_contenders
            {
                actions.push(MttPreflopAction::AllIn(max_live_to));
            }
        }
    } else {
        // Facing 4-Bet+ / All-In: Fold / Call (if HU closing or short all-in) / All-In
        actions.push(MttPreflopAction::Fold);
        let other_unacted = live_seats.iter().any(|&p| {
            p != seat
                && (st.allin & (1u16 << p)) == 0
                && (st.acted_since_raise & (1u16 << p)) == 0
        });
        if is_facing_allin_level {
            if effective_committed_for_call < max_contenders {
                if rem <= to_call {
                    actions.push(MttPreflopAction::AllIn(max_live_to));
                } else {
                    actions.push(MttPreflopAction::Call);
                }
            }
            if can_raise
                && can_act_count > 1
                && max_live_to > st.highest_live_bet
                && other_committed_at(max_live_to) < max_contenders
                && active_allin_count < max_contenders
            {
                actions.push(MttPreflopAction::AllIn(max_live_to));
            }
        } else {
            if rem <= to_call {
                if effective_committed_for_call < max_contenders {
                    actions.push(MttPreflopAction::AllIn(max_live_to));
                }
            } else if !other_unacted
                && st.caller_count == 0
                && effective_committed_for_call < max_contenders
            {
                actions.push(MttPreflopAction::Call);
            }
            if can_raise
                && max_live_to > st.highest_live_bet
                && other_committed_at(max_live_to) < max_contenders
                && active_allin_count < max_contenders
            {
                actions.push(MttPreflopAction::AllIn(max_live_to));
            }
        }
    }

    // Ensure at least 1 action exists.
    if actions.is_empty() {
        actions.push(MttPreflopAction::Fold);
    }

    let n_acts = actions.len();
    let id = if ctx_only.is_none() {
        let id = nodes.len();
        nodes.push(MttTreeNode {
            key: key.clone(),
            kind: MttNodeKind::Decision {
                seat,
                actions: actions.clone(),
                children: vec![0; n_acts],
            },
            regrets: vec![0.0; n_acts * NUM_CLASSES_169],
            strat_sum: vec![0.0; n_acts * NUM_CLASSES_169],
        });
        id
    } else {
        0
    };

    let mut next_states: Vec<BuildState> = Vec::with_capacity(n_acts);
    let mut act_closing = Vec::with_capacity(n_acts);
    let mut act_flop3 = Vec::with_capacity(n_acts);
    for act in &actions {
        let mut ns = st.clone();
        ns.next_seat = (seat + 1) % n;
        match *act {
            MttPreflopAction::Fold => {
                ns.folded |= bit;
                ns.acted_since_raise |= bit;
                ns.cannot_reopen_mask |= bit;
            }
            MttPreflopAction::Check => {
                ns.acted_since_raise |= bit;
                ns.cannot_reopen_mask |= bit;
            }
            MttPreflopAction::Call => {
                let pay = to_call.min(rem);
                ns.total_commits[seat] += pay;
                ns.live_bets[seat] += pay;
                ns.acted_since_raise |= bit;
                ns.cannot_reopen_mask |= bit;
                if ns.total_commits[seat] >= spot.stacks[seat] {
                    ns.allin |= bit;
                } else if ns.num_raises > 0 {
                    ns.caller_count += 1;
                }
            }
            MttPreflopAction::Open(to)
            | MttPreflopAction::ThreeBet(to)
            | MttPreflopAction::FourBet(to) => {
                let prev_highest_live = st.highest_live_bet;
                let target_live = to.min(max_live_to);
                let new_total = (dead_ante_seat + target_live).min(spot.stacks[seat]);
                ns.total_commits[seat] = new_total;
                ns.live_bets[seat] = target_live;
                ns.highest_live_bet = prev_highest_live.max(target_live);
                // Poker TDA Rule 43 & 49-A/B (Neon P1-2): A legal raise over `prev_highest_live`
                // raises by `step_inc = target_live - prev_highest_live` (NEVER subtracting an earlier
                // `last_full_raise_bet` across an incomplete short all-in, which would inflate
                // `last_full_raise_inc` and illegally lock out subsequent full raises!).
                let step_inc = target_live.saturating_sub(prev_highest_live);
                let cum_inc = target_live.saturating_sub(ns.last_full_raise_bet);
                if step_inc >= ns.last_full_raise_inc || cum_inc >= ns.last_full_raise_inc {
                    ns.last_full_raise_inc = ns.last_full_raise_inc.max(step_inc);
                    ns.last_full_raise_bet = target_live;
                    ns.cannot_reopen_mask = bit;
                } else {
                    ns.cannot_reopen_mask |= bit;
                }
                ns.num_raises = ns.num_raises.saturating_add(1);
                ns.last_raiser = Some(seat);
                ns.acted_since_raise = bit;
                ns.caller_count = 0;
                if new_total >= spot.stacks[seat] {
                    ns.allin |= bit;
                }
            }
            MttPreflopAction::AllIn(_) => {
                let prev_highest_live = st.highest_live_bet;
                ns.total_commits[seat] = spot.stacks[seat];
                ns.live_bets[seat] = max_live_to;
                ns.allin |= bit;
                if max_live_to > prev_highest_live {
                    ns.highest_live_bet = max_live_to;
                    ns.acted_since_raise = bit;
                    let step_inc = max_live_to.saturating_sub(prev_highest_live);
                    let cum_inc = max_live_to.saturating_sub(ns.last_full_raise_bet);
                    if cum_inc >= ns.last_full_raise_inc {
                        // Full (or cumulative full, TDA Rule 49-A/B) all-in raise reopens betting!
                        // New min-raise increment is `max(last_full_raise_inc, step_inc)` (never inflated
                        // across a preceding incomplete short all-in; Neon P1-2)!
                        ns.last_full_raise_inc = ns.last_full_raise_inc.max(step_inc);
                        ns.last_full_raise_bet = max_live_to;
                        ns.cannot_reopen_mask = bit;
                        ns.num_raises = ns.num_raises.saturating_add(1);
                        ns.last_raiser = Some(seat);
                        ns.caller_count = 0;
                    } else {
                        // Incomplete short all-in raise (< last_full_raise_inc): forces live seats
                        // to Fold/Call, NEVER reopens raising for seats already in `cannot_reopen_mask`!
                        ns.cannot_reopen_mask |= bit;
                    }
                } else {
                    ns.acted_since_raise |= bit;
                    ns.cannot_reopen_mask |= bit;
                }
            }
        }
        if ctx_only.is_some() {
            let live_after = (0..n).filter(|&p| (ns.folded & (1u16 << p)) == 0).count();
            let can_act_after = (0..n)
                .filter(|&p| (ns.folded & (1u16 << p)) == 0 && (ns.allin & (1u16 << p)) == 0)
                .count();
            let allin_after = live_after.saturating_sub(can_act_after);
            let next_after = find_next_actor(&ns, n);
            let is_cl = live_after <= 1
                || next_after.is_none()
                || (can_act_after <= 1
                    && next_after
                        .map(|s| ns.live_bets[s] >= ns.highest_live_bet)
                        .unwrap_or(true));
            act_closing.push(is_cl);
            act_flop3.push(is_cl && allin_after == 0 && live_after == 3);
        }
        next_states.push(ns);
    }

    if let Some(ref mut out) = ctx_only {
        out.push(MttDecisionNodeContext {
            key: key.clone(),
            seat,
            actions: actions.clone(),
            total_commits: st.total_commits.clone(),
            live_bets: st.live_bets.clone(),
            folded: st.folded,
            allin: st.allin,
            acted_since_raise: st.acted_since_raise,
            highest_live_bet: st.highest_live_bet,
            cannot_reopen_mask: st.cannot_reopen_mask,
            num_raises: st.num_raises,
            last_raiser: st.last_raiser,
            caller_count: st.caller_count,
            action_is_closing: act_closing,
            action_leads_to_flop3: act_flop3,
        });
    }

    let mut children = Vec::with_capacity(n_acts);
    for (act, ns) in actions.iter().zip(next_states.into_iter()) {
        let child_key = if key.is_empty() {
            act.short_tag()
        } else {
            format!("{key}-{}", act.short_tag())
        };
        let cid = build_mtt_tree_impl(nodes, spot, ns, child_key, ctx_only.as_deref_mut())?;
        children.push(cid);
    }

    if ctx_only.is_none() {
        nodes[id].kind = MttNodeKind::Decision {
            seat,
            actions,
            children,
        };
    }
    Ok(id)
}

#[allow(dead_code)]
#[inline]
fn current_multi_strat(regrets: &[f64], n_acts: usize) -> Vec<[f64; NUM_CLASSES_169]> {
    let mut probs = vec![[1.0 / n_acts as f64; NUM_CLASSES_169]; n_acts];
    for c in 0..NUM_CLASSES_169 {
        let mut s = 0.0f64;
        for a in 0..n_acts {
            s += regrets[a * NUM_CLASSES_169 + c].max(0.0);
        }
        // Carbon R10 P1-D: Strictly scale-invariant `s > 0.0` across all positive payout units!
        if s > 0.0 {
            for a in 0..n_acts {
                probs[a][c] = regrets[a * NUM_CLASSES_169 + c].max(0.0) / s;
            }
        }
    }
    probs
}

#[inline]
fn average_multi_strat(strat_sum: &[f64], n_acts: usize) -> Vec<[f64; NUM_CLASSES_169]> {
    let mut probs = vec![[1.0 / n_acts as f64; NUM_CLASSES_169]; n_acts];
    for c in 0..NUM_CLASSES_169 {
        let mut s = 0.0f64;
        for a in 0..n_acts {
            s += strat_sum[a * NUM_CLASSES_169 + c].max(0.0);
        }
        if s > 0.0 {
            for a in 0..n_acts {
                probs[a][c] = strat_sum[a * NUM_CLASSES_169 + c].max(0.0) / s;
            }
        }
    }
    probs
}

/// Evaluate all terminal leaves across `0..nodes.len()` (parallelized over leaves when beneficial!).
///
/// `Deterministic`, `AllIn2`, and `AllIn3` terminal payoffs are already shifted by `-u_floor[s]`
/// prior to CFR, while `HuFlop` leaves subtract `u_floor[s]` immediately before multiplying by
/// card-removal reach weights (Astra R9 P0-1 shift-invariance decomposition!).
fn eval_mtt_terminals(
    nodes: &[MttTreeNode],
    reaches: &[Vec<[f64; NUM_CLASSES_169]>],
    masses: &[Vec<f64>],
    eq_table: &PreflopEquityTable,
    pvn: &PreflopFlopAvgNet,
    pvn_3w: Option<&MultiwayPreflopFlopAvgNet>,
    u_floor: &[f64],
    vals: &mut [Vec<[f64; NUM_CLASSES_169]>],
) {
    let n_players = reaches[0].len();
    let mut class_prob = [0.0f64; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        class_prob[c] = class169_combo_count(c) as f64 / 1326.0;
    }
    let n_heavy = nodes
        .iter()
        .filter(|nd| {
            matches!(
                nd.kind,
                MttNodeKind::AllIn3 { .. } | MttNodeKind::HuFlop(_) | MttNodeKind::Flop3(_)
            )
        })
        .count();

    let eval_one = |(nid, val_node): (usize, &mut Vec<[f64; NUM_CLASSES_169]>)| {
        let node = &nodes[nid];
        let r_node = &reaches[nid];
        let m_node = &masses[nid];

        let prod_excl_2 = |a: usize, b: usize| -> f64 {
            let mut p = 1.0f64;
            for k in 0..n_players {
                if k != a && k != b {
                    p *= m_node[k];
                }
            }
            p
        };

        let compute_m_excl_for_seat = |j: usize| -> [f64; NUM_CLASSES_169] {
            let rj = &r_node[j];
            let mut out = [0.0f64; NUM_CLASSES_169];
            for a in 0..NUM_CLASSES_169 {
                let row = a * NUM_CLASSES_169;
                let inv_1225_wa = 1.0 / (1225.0 * class169_combo_count(a) as f64);
                let mut mj = 0.0f64;
                for b in 0..NUM_CLASSES_169 {
                    let rb = rj[b];
                    if rb > 0.0 {
                        mj += eq_table.pair_weight[row + b] as f64 * rb;
                    }
                }
                out[a] = mj * inv_1225_wa;
            }
            out
        };

        match &node.kind {
            MttNodeKind::Decision { .. } | MttNodeKind::Flop3Pending { .. } => {}
            MttNodeKind::Deterministic {
                u, allin_shover, ..
            } => {
                if n_players == 3 {
                    let p0 = eval_2opp_joint_prob_52(&r_node[1], &r_node[2]);
                    let p1 = eval_2opp_joint_prob_52(&r_node[0], &r_node[2]);
                    let p2 = eval_2opp_joint_prob_52(&r_node[0], &r_node[1]);
                    for a in 0..NUM_CLASSES_169 {
                        val_node[0][a] = p0[a] * u[0];
                        val_node[1][a] = p1[a] * u[1];
                        val_node[2][a] = p2[a] * u[2];
                    }
                } else {
                    let m_excl: Vec<[f64; NUM_CLASSES_169]> =
                        (0..n_players).map(compute_m_excl_for_seat).collect();
                    let delta_wk: Option<(usize, u16, Vec<[f64; NUM_CLASSES_169]>)> =
                        if n_players >= 4 {
                            allin_shover.map(|(w, fmask)| {
                                let mut deltas = vec![[0.0f64; NUM_CLASSES_169]; n_players];
                                for k in 0..n_players {
                                    if k != w && (fmask & (1u16 << k)) != 0 {
                                        let p_wk = eval_2opp_joint_prob_52(&r_node[w], &r_node[k]);
                                        for a in 0..NUM_CLASSES_169 {
                                            deltas[k][a] = p_wk[a] - m_excl[w][a] * m_excl[k][a];
                                        }
                                    }
                                }
                                (w, fmask, deltas)
                            })
                        } else {
                            None
                        };
                    for s in 0..n_players {
                        let us = u[s];
                        for a in 0..NUM_CLASSES_169 {
                            let mut prod = 1.0f64;
                            for j in 0..n_players {
                                if j != s {
                                    prod *= m_excl[j][a];
                                }
                            }
                            if let Some((w, fmask, ref deltas)) = delta_wk {
                                if s != w {
                                    for k in 0..n_players {
                                        if k != s && k != w && (fmask & (1u16 << k)) != 0 {
                                            let mut rest = 1.0f64;
                                            for j in 0..n_players {
                                                if j != s && j != w && j != k {
                                                    rest *= m_excl[j][a];
                                                }
                                            }
                                            prod += deltas[k][a] * rest;
                                        }
                                    }
                                }
                            }
                            val_node[s][a] = prod.max(0.0) * us;
                        }
                    }
                }
            }
            MttNodeKind::AllIn2 {
                p0,
                p1,
                u_p0_wins,
                u_p1_wins,
                u_tie,
                ..
            } => {
                let (p0, p1) = (*p0, *p1);
                // Astra R6 P1-3: Only shortcut globally when >= 2 distinct seats have zero reach
                // so a unique zero-reach folded bystander keeps its exact counterfactual Fold EV!
                let n_zero_all = (0..n_players).filter(|&j| m_node[j] <= 1e-18).count();
                if n_zero_all >= 2 {
                    for s in 0..n_players {
                        val_node[s].fill(0.0);
                    }
                    return;
                }
                let r0 = &r_node[p0];
                let r1 = &r_node[p1];

                if n_players == 3 {
                    // Exact 52-card 3-seat joint distribution across active `(p0, p1)` & folded
                    // bystander `sb` (Astra R7-2 & R7-3)!
                    let sb = 3 - p0 - p1;
                    if m_node[p1] > 1e-18 && m_node[sb] > 1e-18 {
                        val_node[p0] = eval_allin2_active_3player_exact(
                            r1,
                            &r_node[sb],
                            eq_table,
                            u_p0_wins[p0],
                            u_p1_wins[p0],
                            u_tie[p0],
                        );
                    } else {
                        val_node[p0].fill(0.0);
                    }
                    if m_node[p0] > 1e-18 && m_node[sb] > 1e-18 {
                        val_node[p1] = eval_allin2_active_3player_exact(
                            r0,
                            &r_node[sb],
                            eq_table,
                            u_p1_wins[p1],
                            u_p0_wins[p1],
                            u_tie[p1],
                        );
                    } else {
                        val_node[p1].fill(0.0);
                    }
                    if m_node[p0] > 1e-18 && m_node[p1] > 1e-18 {
                        val_node[sb] = eval_allin2_bystander_exact(
                            r0,
                            r1,
                            eq_table,
                            u_p0_wins[sb],
                            u_p1_wins[sb],
                            u_tie[sb],
                        );
                    } else {
                        val_node[sb].fill(0.0);
                    }
                    return;
                }

                // `m_excl[p0]` / `m_excl[p1]` are never read below (only other seats' exclusion masses).
                let m_excl: Vec<[f64; NUM_CLASSES_169]> = (0..n_players)
                    .map(|j| {
                        if j == p0 || j == p1 {
                            [0.0f64; NUM_CLASSES_169]
                        } else {
                            compute_m_excl_for_seat(j)
                        }
                    })
                    .collect();
                let ext_live_for_active = prod_excl_2(p0, p1) > 1e-18;

                // Active player p0 (only depends on OTHER seats' reach, NEVER zeroed by m_node[p0]!)
                if ext_live_for_active && m_node[p1] > 1e-18 {
                    for a in 0..NUM_CLASSES_169 {
                        let row = a * NUM_CLASSES_169;
                        let inv_1225_wa = 1.0 / (1225.0 * class169_combo_count(a) as f64);
                        let mut other_a = 1.0f64;
                        for j in 0..n_players {
                            if j != p0 && j != p1 {
                                other_a *= m_excl[j][a];
                            }
                        }
                        let mut sum_u = 0.0f64;
                        for b in 0..NUM_CLASSES_169 {
                            let rb = r1[b];
                            if rb <= 0.0 {
                                continue;
                            }
                            let pw = eq_table.pair_weight[row + b] as f64 * rb;
                            let (eq, tie) = exact_antisym_eq_tp(eq_table, a, b);
                            let du = u_p0_wins[p0] - u_p1_wins[p0];
                            let tb = u_tie[p0] - 0.5 * (u_p0_wins[p0] + u_p1_wins[p0]);
                            let u_ab = u_p1_wins[p0] + eq * du + tie * tb;
                            sum_u += pw * u_ab;
                        }
                        val_node[p0][a] = other_a * sum_u * inv_1225_wa;
                    }
                } else {
                    val_node[p0].fill(0.0);
                }
                // Active player p1 (only depends on OTHER seats' reach, NEVER zeroed by m_node[p1]!)
                if ext_live_for_active && m_node[p0] > 1e-18 {
                    for b in 0..NUM_CLASSES_169 {
                        let row = b * NUM_CLASSES_169;
                        let inv_1225_wb = 1.0 / (1225.0 * class169_combo_count(b) as f64);
                        let mut other_b = 1.0f64;
                        for j in 0..n_players {
                            if j != p0 && j != p1 {
                                other_b *= m_excl[j][b];
                            }
                        }
                        let mut sum_u = 0.0f64;
                        for a in 0..NUM_CLASSES_169 {
                            let ra = r0[a];
                            if ra <= 0.0 {
                                continue;
                            }
                            let pw = eq_table.pair_weight[row + a] as f64 * ra;
                            let (eq, tie) = exact_antisym_eq_tp(eq_table, b, a);
                            let du = u_p1_wins[p1] - u_p0_wins[p1];
                            let tb = u_tie[p1] - 0.5 * (u_p0_wins[p1] + u_p1_wins[p1]);
                            let u_ba = u_p0_wins[p1] + eq * du + tie * tb;
                            sum_u += pw * u_ba;
                        }
                        val_node[p1][b] = other_b * sum_u * inv_1225_wb;
                    }
                } else {
                    val_node[p1].fill(0.0);
                }

                // Folded bystanders (`N >= 4`): exact 3-seat mutual exclusion against `(p0, p1)`!
                if n_players > 2 && m_node[p0] > 1e-18 && m_node[p1] > 1e-18 {
                    // The exact bystander kernel is linear in `(u_p0_wins, u_p1_wins, u_tie)`. A folded
                    // bystander's utility is usually showdown-independent (cash / ChipEV), so evaluate
                    // the unit kernel once and scale it instead of re-running it per bystander.
                    let mut unit_kernel: Option<[f64; NUM_CLASSES_169]> = None;
                    for s in 0..n_players {
                        if s == p0 || s == p1 {
                            continue;
                        }
                        let (uw0, uw1, ut) = (u_p0_wins[s], u_p1_wins[s], u_tie[s]);
                        let byst_exact = if uw0 == uw1 && uw1 == ut {
                            let unit = unit_kernel.get_or_insert_with(|| {
                                eval_allin2_bystander_exact(r0, r1, eq_table, 1.0, 1.0, 1.0)
                            });
                            let mut scaled = [0.0f64; NUM_CLASSES_169];
                            for a in 0..NUM_CLASSES_169 {
                                scaled[a] = unit[a] * uw0;
                            }
                            scaled
                        } else {
                            eval_allin2_bystander_exact(r0, r1, eq_table, uw0, uw1, ut)
                        };
                        for a in 0..NUM_CLASSES_169 {
                            let mut ext_s = 1.0f64;
                            for j in 0..n_players {
                                if j != p0 && j != p1 && j != s {
                                    ext_s *= m_excl[j][a];
                                }
                            }
                            val_node[s][a] = ext_s * byst_exact[a];
                        }
                    }
                } else {
                    for s in 0..n_players {
                        if s != p0 && s != p1 {
                            val_node[s].fill(0.0);
                        }
                    }
                }
            }
            MttNodeKind::AllIn3 {
                p0,
                p1,
                p2,
                u_outcomes,
                ..
            } => {
                let (p0, p1, p2) = (*p0, *p1, *p2);
                // Astra R6 P1-3: Global shortcut only when >= 2 distinct seats have zero reach!
                let n_zero_all = (0..n_players).filter(|&j| m_node[j] <= 1e-18).count();
                if n_zero_all >= 2 {
                    for s in 0..n_players {
                        val_node[s].fill(0.0);
                    }
                    return;
                }
                // Astra R7-2: Exact preflop-marginal-preserving, conditionally-normalized 3-way
                // evaluation — matching sibling Deterministic, AllIn2, and HuFlop terminals!
                let (cfv_joint, byst_joint) = eval_3way_showdown_exact(
                    &r_node[p0],
                    &r_node[p1],
                    &r_node[p2],
                    u_outcomes,
                    p0,
                    p1,
                    p2,
                );
                if n_players == 3 {
                    val_node[p0] = cfv_joint[0];
                    val_node[p1] = cfv_joint[1];
                    val_node[p2] = cfv_joint[2];
                } else {
                    let m_excl: Vec<[f64; NUM_CLASSES_169]> =
                        (0..n_players).map(compute_m_excl_for_seat).collect();
                    for c in 0..NUM_CLASSES_169 {
                        let mut ext_act = 1.0f64;
                        for j in 0..n_players {
                            if j != p0 && j != p1 && j != p2 {
                                ext_act *= m_excl[j][c];
                            }
                        }
                        val_node[p0][c] = ext_act * cfv_joint[0][c];
                        val_node[p1][c] = ext_act * cfv_joint[1][c];
                        val_node[p2][c] = ext_act * cfv_joint[2][c];
                    }
                    for s in 0..n_players {
                        if s == p0 || s == p1 || s == p2 {
                            continue;
                        }
                        let us = byst_joint[s];
                        for c in 0..NUM_CLASSES_169 {
                            let mut ext_s = 1.0f64;
                            for j in 0..n_players {
                                if j != p0 && j != p1 && j != p2 && j != s {
                                    ext_s *= m_excl[j][c];
                                }
                            }
                            val_node[s][c] = ext_s * us;
                        }
                    }
                }
            }
            MttNodeKind::HuFlop(meta) => {
                let (oop, ip) = (meta.oop, meta.ip);
                // Astra R6 P1-3: Global shortcut only when >= 2 distinct seats have zero reach so a
                // unique zero-reach active seat OR folded bystander keeps its exact counterfactual EV!
                let n_zero_all = (0..n_players).filter(|&j| m_node[j] <= 1e-18).count();
                if n_zero_all >= 2 {
                    for s in 0..n_players {
                        val_node[s].fill(0.0);
                    }
                    return;
                }
                let r_oop = &r_node[oop];
                let r_ip = &r_node[ip];
                let mut ip_f32 = [1.0f32; NUM_CLASSES_169];
                let mut oop_f32 = [1.0f32; NUM_CLASSES_169];
                if m_node[ip] > 1e-18 {
                    for c in 0..NUM_CLASSES_169 {
                        ip_f32[c] = (r_ip[c] / m_node[ip]) as f32;
                    }
                }
                if m_node[oop] > 1e-18 {
                    for c in 0..NUM_CLASSES_169 {
                        oop_f32[c] = (r_oop[c] / m_node[oop]) as f32;
                    }
                }
                // Native `PDRPFVN3-ICM` path: direct 1,755-Flop curve-conditioned utilities + exact
                // prize-pool-conserving `conv(Gamma)` bystander allocation (`|sum EV - Pool| < 1e-12`, Gate G6)!
                if pvn.supports_hu_utility_curve() {
                    let hc = &meta.hu_curve;
                    let (u_ip_norm, u_oop_norm) = pvn.evaluate_cond_ev_both_with_hu_curve(
                        meta.pot,
                        meta.eff_stack,
                        meta.can_donk,
                        &ip_f32,
                        &oop_f32,
                        hc,
                    );
                    if n_players == 3 {
                        // Exact 52-card 3-player joint private-hand measure across `(oop, ip, sb)`
                        // with exact `conv(Gamma)` projection on the 3-player joint range means!
                        let sb = 3 - oop - ip;
                        let p_opp_o = eval_2opp_joint_prob_52(r_ip, &r_node[sb]);
                        let p_opp_i = eval_2opp_joint_prob_52(r_oop, &r_node[sb]);
                        let p_opp_s = eval_2opp_joint_prob_52(r_oop, r_ip);
                        let mut sum_no = 0.0f64;
                        let mut sum_wo = 0.0f64;
                        let mut sum_ni = 0.0f64;
                        let mut sum_wi = 0.0f64;
                        for c in 0..NUM_CLASSES_169 {
                            let wo = class_prob[c] * r_oop[c] * p_opp_o[c];
                            let wi = class_prob[c] * r_ip[c] * p_opp_i[c];
                            sum_no += wo * (u_oop_norm[c] as f64);
                            sum_wo += wo;
                            sum_ni += wi * (u_ip_norm[c] as f64);
                            sum_wi += wi;
                        }
                        let (do3, di3, mean_uo, mean_ui) = if sum_wo > 1e-18 && sum_wi > 1e-18 {
                            let mo3 = sum_no / sum_wo;
                            let mi3 = sum_ni / sum_wi;
                            let (po3, pi3) = hc.project_range_means_to_hull(mo3, mi3);
                            (
                                po3 - mo3,
                                pi3 - mi3,
                                hc.u_fold_oop + hc.d_eff_oop * po3,
                                hc.u_fold_ip + hc.d_eff_ip * pi3,
                            )
                        } else {
                            // Single-seat zero-reach fallback (preserves counterfactual EV for folded bystander!)
                            let m_excl_ip = compute_m_excl_for_seat(ip);
                            let m_excl_oop = compute_m_excl_for_seat(oop);
                            let mut s_uo = 0.0f64;
                            let mut s_wo2 = 0.0f64;
                            let mut s_ui = 0.0f64;
                            let mut s_wi2 = 0.0f64;
                            for c in 0..NUM_CLASSES_169 {
                                let u_a = hc.u_fold_oop + hc.d_eff_oop * (u_oop_norm[c] as f64);
                                let u_b = hc.u_fold_ip + hc.d_eff_ip * (u_ip_norm[c] as f64);
                                let w_a = class_prob[c] * r_oop[c] * m_excl_ip[c];
                                let w_b = class_prob[c] * r_ip[c] * m_excl_oop[c];
                                s_uo += w_a * u_a;
                                s_wo2 += w_a;
                                s_ui += w_b * u_b;
                                s_wi2 += w_b;
                            }
                            let muo = if s_wo2 > 1e-18 {
                                s_uo / s_wo2
                            } else {
                                0.5 * (meta.u_oop_win[oop] + meta.u_ip_win[oop])
                            };
                            let mui = if s_wi2 > 1e-18 {
                                s_ui / s_wi2
                            } else {
                                0.5 * (meta.u_oop_win[ip] + meta.u_ip_win[ip])
                            };
                            (0.0, 0.0, muo, mui)
                        };
                        for c in 0..NUM_CLASSES_169 {
                            val_node[oop][c] = p_opp_o[c]
                                * (hc.u_fold_oop + hc.d_eff_oop * (u_oop_norm[c] as f64 + do3)
                                    - u_floor[oop]);
                            val_node[ip][c] = p_opp_i[c]
                                * (hc.u_fold_ip + hc.d_eff_ip * (u_ip_norm[c] as f64 + di3)
                                    - u_floor[ip]);
                        }
                        let u_by = allocate_hu_leaf_bystander_utilities(meta, 3, mean_uo, mean_ui);
                        let us = u_by[sb] - u_floor[sb];
                        for c in 0..NUM_CLASSES_169 {
                            val_node[sb][c] = p_opp_s[c] * us;
                        }
                        return;
                    }
                    let m_excl: Vec<[f64; NUM_CLASSES_169]> =
                        (0..n_players).map(compute_m_excl_for_seat).collect();
                    if n_players == 2 {
                        // Astra R8 P1-2 & P0-1: Exact `f64` `conv(Gamma)` projection + exact 2-player
                        // prize-pool closure (`< 1e-14 * Pool`, zero `f32` rounding residual, exact flat preservation)!
                        let mut sum_no = 0.0f64;
                        let mut sum_wo = 0.0f64;
                        let mut sum_ni = 0.0f64;
                        let mut sum_wi = 0.0f64;
                        for c in 0..NUM_CLASSES_169 {
                            let wo = class_prob[c] * r_oop[c] * m_excl[ip][c];
                            let wi = class_prob[c] * r_ip[c] * m_excl[oop][c];
                            sum_no += wo * (u_oop_norm[c] as f64);
                            sum_wo += wo;
                            sum_ni += wi * (u_ip_norm[c] as f64);
                            sum_wi += wi;
                        }
                        let (shift_uo, shift_ui) = if sum_wo > 1e-18 && sum_wi > 1e-18 {
                            let mo2 = sum_no / sum_wo;
                            let mi2 = sum_ni / sum_wi;
                            let (po2, pi2) = hc.project_range_means_to_hull(mo2, mi2);
                            let mut so = hc.d_eff_oop * (po2 - mo2);
                            let mut si = hc.d_eff_ip * (pi2 - mi2);
                            let uo_proj = hc.u_fold_oop + hc.d_eff_oop * po2;
                            let ui_proj = hc.u_fold_ip + hc.d_eff_ip * pi2;
                            if !meta.is_raked_cash {
                                let pool_err = meta.total_pool - (uo_proj + ui_proj);
                                match (hc.is_flat_oop(), hc.is_flat_ip()) {
                                    (true, true) => {}
                                    (true, false) => si += pool_err,
                                    (false, true) => so += pool_err,
                                    (false, false) => {
                                        so += 0.5 * pool_err;
                                        si += 0.5 * pool_err;
                                    }
                                }
                            }
                            (so, si)
                        } else {
                            (0.0, 0.0)
                        };
                        for c in 0..NUM_CLASSES_169 {
                            let u_a = hc.u_fold_oop + hc.d_eff_oop * (u_oop_norm[c] as f64) + shift_uo;
                            let u_b = hc.u_fold_ip + hc.d_eff_ip * (u_ip_norm[c] as f64) + shift_ui;
                            val_node[oop][c] = m_excl[ip][c] * (u_a - u_floor[oop]);
                            val_node[ip][c] = m_excl[oop][c] * (u_b - u_floor[ip]);
                        }
                        return;
                    }
                    // Neon P2-7: Exact `f64` `conv(Gamma)` hull re-projection on `N >= 4` `HuFlop`
                    // (matching `N == 2` and `N == 3`) so 1-ULP `f32` overshoot can never exceed
                    // `total_pool` on dust-bystander tables!
                    let mut sum_no = 0.0f64;
                    let mut sum_wo = 0.0f64;
                    let mut sum_ni = 0.0f64;
                    let mut sum_wi = 0.0f64;
                    for c in 0..NUM_CLASSES_169 {
                        let wo = class_prob[c] * r_oop[c] * m_excl[ip][c];
                        let wi = class_prob[c] * r_ip[c] * m_excl[oop][c];
                        sum_no += wo * (u_oop_norm[c] as f64);
                        sum_wo += wo;
                        sum_ni += wi * (u_ip_norm[c] as f64);
                        sum_wi += wi;
                    }
                    let (do4, di4, mean_uo, mean_ui) = if sum_wo > 1e-18 && sum_wi > 1e-18 {
                        let mo4 = sum_no / sum_wo;
                        let mi4 = sum_ni / sum_wi;
                        let (po4, pi4) = hc.project_range_means_to_hull(mo4, mi4);
                        (
                            if hc.is_flat_oop() { 0.0 } else { po4 - mo4 },
                            if hc.is_flat_ip() { 0.0 } else { pi4 - mi4 },
                            if hc.is_flat_oop() {
                                hc.u_fold_oop
                            } else {
                                hc.u_fold_oop + hc.d_eff_oop * po4
                            },
                            if hc.is_flat_ip() {
                                hc.u_fold_ip
                            } else {
                                hc.u_fold_ip + hc.d_eff_ip * pi4
                            },
                        )
                    } else {
                        (
                            0.0,
                            0.0,
                            if hc.is_flat_oop() {
                                hc.u_fold_oop
                            } else {
                                0.5 * (meta.u_oop_win[oop] + meta.u_ip_win[oop])
                            },
                            if hc.is_flat_ip() {
                                hc.u_fold_ip
                            } else {
                                0.5 * (meta.u_oop_win[ip] + meta.u_ip_win[ip])
                            },
                        )
                    };
                    for a in 0..NUM_CLASSES_169 {
                        let mut reach_opp = 1.0f64;
                        for j in 0..n_players {
                            if j != oop {
                                reach_opp *= m_excl[j][a];
                            }
                        }
                        let u_a = hc.u_fold_oop + hc.d_eff_oop * (u_oop_norm[a] as f64 + do4);
                        val_node[oop][a] = reach_opp * (u_a - u_floor[oop]);
                    }
                    for b in 0..NUM_CLASSES_169 {
                        let mut reach_opp = 1.0f64;
                        for j in 0..n_players {
                            if j != ip {
                                reach_opp *= m_excl[j][b];
                            }
                        }
                        let u_b = hc.u_fold_ip + hc.d_eff_ip * (u_ip_norm[b] as f64 + di4);
                        val_node[ip][b] = reach_opp * (u_b - u_floor[ip]);
                    }
                    let u_by = allocate_hu_leaf_bystander_utilities(
                        meta, n_players, mean_uo, mean_ui,
                    );
                    for s in 0..n_players {
                        if s == oop || s == ip {
                            continue;
                        }
                        let us = u_by[s] - u_floor[s];
                        for a in 0..NUM_CLASSES_169 {
                            let mut reach_s = 1.0f64;
                            for j in 0..n_players {
                                if j != s {
                                    reach_s *= m_excl[j][a];
                                }
                            }
                            val_node[s][a] = reach_s * us;
                        }
                    }
                    return;
                }

                // Legacy `PDRPFVN1/2` fallback: 1,755-Flop-integrated conditional ChipEV pot shares + concavity mapping!
                let hc_leg = &meta.hu_curve;
                let m_excl: Vec<[f64; NUM_CLASSES_169]> =
                    (0..n_players).map(compute_m_excl_for_seat).collect();
                let (cond_ip, cond_oop) = if hc_leg.is_flat_oop() && hc_leg.is_flat_ip() {
                    ([0.0f32; NUM_CLASSES_169], [0.0f32; NUM_CLASSES_169])
                } else {
                    pvn.evaluate_cond_ev_both(
                        meta.pot,
                        meta.eff_stack,
                        meta.can_donk,
                        &ip_f32,
                        &oop_f32,
                    )
                };

                let map_utility = |e: f64, u0: f64, u1: f64, u_win_ex: f64, u_lose_ex: f64| -> f64 {
                    let lin = if e <= 1.0 {
                        (1.0 - e) * u0 + e * u1
                    } else {
                        let slope = (u_win_ex - u1) / meta.risk_r.max(1e-6);
                        u1 + (e - 1.0) * slope
                    };
                    let u_mid = 0.5 * (u0 + u1);
                    let concavity_drop = (u_mid - 0.5 * (u_lose_ex + u_win_ex)).max(0.0);
                    let e_var = (e * (1.0 - e)).clamp(0.0, 0.25);
                    lin - 4.0 * meta.risk_frac * e_var * concavity_drop
                };

                let spr_f = meta.eff_stack as f64 / meta.pot.max(1) as f64;
                let coercion_to_oop = 0.22
                    * (spr_f / (spr_f + 0.5))
                    * (meta.bf_ip_allin / meta.bf_oop_allin).ln().clamp(-2.0, 2.0);

                if n_players == 2 {
                    // Astra R8 P1-2 & P1-3: Exact `f64` conservation & flat-utility preservation on 2p legacy HuFlop!
                    let mut u_oop_arr = [0.0f64; NUM_CLASSES_169];
                    let mut u_ip_arr = [0.0f64; NUM_CLASSES_169];
                    let mut sum_uo = 0.0f64;
                    let mut sum_wo = 0.0f64;
                    let mut sum_ui = 0.0f64;
                    let mut sum_wi = 0.0f64;
                    for c in 0..NUM_CLASSES_169 {
                        let u_a = if hc_leg.is_flat_oop() {
                            hc_leg.u_fold_oop
                        } else {
                            let e = (cond_oop[c] as f64 + coercion_to_oop).clamp(0.0, 1.0 + spr_f);
                            map_utility(
                                e,
                                meta.u_ip_win[oop],
                                meta.u_oop_win[oop],
                                meta.u_oop_win_extra[oop],
                                meta.u_ip_win_extra[oop],
                            )
                        };
                        let u_b = if hc_leg.is_flat_ip() {
                            hc_leg.u_fold_ip
                        } else {
                            let e = (cond_ip[c] as f64 - coercion_to_oop).clamp(0.0, 1.0 + spr_f);
                            map_utility(
                                e,
                                meta.u_oop_win[ip],
                                meta.u_ip_win[ip],
                                meta.u_ip_win_extra[ip],
                                meta.u_oop_win_extra[ip],
                            )
                        };
                        u_oop_arr[c] = u_a;
                        u_ip_arr[c] = u_b;
                        let wo = class_prob[c] * r_oop[c] * m_excl[ip][c];
                        let wi = class_prob[c] * r_ip[c] * m_excl[oop][c];
                        sum_uo += wo * u_a;
                        sum_wo += wo;
                        sum_ui += wi * u_b;
                        sum_wi += wi;
                    }
                    let (du_o, du_i) = if sum_wo > 1e-18 && sum_wi > 1e-18 {
                        let err = meta.total_pool - (sum_uo / sum_wo + sum_ui / sum_wi);
                        match (hc_leg.is_flat_oop(), hc_leg.is_flat_ip()) {
                            (true, true) => (0.0, 0.0),
                            (true, false) => (0.0, err),
                            (false, true) => (err, 0.0),
                            (false, false) => (0.5 * err, 0.5 * err),
                        }
                    } else {
                        (0.0, 0.0)
                    };
                    for c in 0..NUM_CLASSES_169 {
                        val_node[oop][c] = m_excl[ip][c] * (u_oop_arr[c] + du_o - u_floor[oop]);
                        val_node[ip][c] = m_excl[oop][c] * (u_ip_arr[c] + du_i - u_floor[ip]);
                    }
                    return;
                }

                if n_players == 3 {
                    // Astra R8 P1-3 & P0-1: Exact 3-player joint conservation (`< 1e-14 * Pool`) on legacy HuFlop!
                    let sb = 3 - oop - ip;
                    let p_opp_o = eval_2opp_joint_prob_52(r_ip, &r_node[sb]);
                    let p_opp_i = eval_2opp_joint_prob_52(r_oop, &r_node[sb]);
                    let p_opp_s = eval_2opp_joint_prob_52(r_oop, r_ip);
                    let mut u_oop_arr = [0.0f64; NUM_CLASSES_169];
                    let mut u_ip_arr = [0.0f64; NUM_CLASSES_169];
                    let mut sum_uo = 0.0f64;
                    let mut sum_wo = 0.0f64;
                    let mut sum_ui = 0.0f64;
                    let mut sum_wi = 0.0f64;
                    for c in 0..NUM_CLASSES_169 {
                        let u_a = if hc_leg.is_flat_oop() {
                            hc_leg.u_fold_oop
                        } else {
                            let e = (cond_oop[c] as f64 + coercion_to_oop).clamp(0.0, 1.0 + spr_f);
                            map_utility(
                                e,
                                meta.u_ip_win[oop],
                                meta.u_oop_win[oop],
                                meta.u_oop_win_extra[oop],
                                meta.u_ip_win_extra[oop],
                            )
                        };
                        let u_b = if hc_leg.is_flat_ip() {
                            hc_leg.u_fold_ip
                        } else {
                            let e = (cond_ip[c] as f64 - coercion_to_oop).clamp(0.0, 1.0 + spr_f);
                            map_utility(
                                e,
                                meta.u_oop_win[ip],
                                meta.u_ip_win[ip],
                                meta.u_ip_win_extra[ip],
                                meta.u_oop_win_extra[ip],
                            )
                        };
                        u_oop_arr[c] = u_a;
                        u_ip_arr[c] = u_b;
                        let wo = class_prob[c] * r_oop[c] * p_opp_o[c];
                        let wi = class_prob[c] * r_ip[c] * p_opp_i[c];
                        sum_uo += wo * u_a;
                        sum_wo += wo;
                        sum_ui += wi * u_b;
                        sum_wi += wi;
                    }
                    let (du_o, du_i, mean_uo, mean_ui) = if sum_wo > 1e-18 && sum_wi > 1e-18 {
                        let raw_uo = sum_uo / sum_wo;
                        let raw_ui = sum_ui / sum_wi;
                        let mo3 = if !hc_leg.is_flat_oop() {
                            (raw_uo - hc_leg.u_fold_oop) / hc_leg.d_eff_oop
                        } else {
                            0.0
                        };
                        let mi3 = if !hc_leg.is_flat_ip() {
                            (raw_ui - hc_leg.u_fold_ip) / hc_leg.d_eff_ip
                        } else {
                            0.0
                        };
                        let (po3, pi3) = hc_leg.project_range_means_to_hull(mo3, mi3);
                        let puo = hc_leg.u_fold_oop + hc_leg.d_eff_oop * po3;
                        let pui = hc_leg.u_fold_ip + hc_leg.d_eff_ip * pi3;
                        (puo - raw_uo, pui - raw_ui, puo, pui)
                    } else {
                        // Single-seat zero-reach fallback
                        let mut s_uo2 = 0.0f64;
                        let mut s_wo2 = 0.0f64;
                        let mut s_ui2 = 0.0f64;
                        let mut s_wi2 = 0.0f64;
                        for c in 0..NUM_CLASSES_169 {
                            let wa = class_prob[c] * r_oop[c] * m_excl[ip][c];
                            let wb = class_prob[c] * r_ip[c] * m_excl[oop][c];
                            s_uo2 += wa * u_oop_arr[c];
                            s_wo2 += wa;
                            s_ui2 += wb * u_ip_arr[c];
                            s_wi2 += wb;
                        }
                        let muo = if s_wo2 > 1e-18 {
                            s_uo2 / s_wo2
                        } else if hc_leg.is_flat_oop() {
                            hc_leg.u_fold_oop
                        } else {
                            0.5 * (meta.u_oop_win[oop] + meta.u_ip_win[oop])
                        };
                        let mui = if s_wi2 > 1e-18 {
                            s_ui2 / s_wi2
                        } else if hc_leg.is_flat_ip() {
                            hc_leg.u_fold_ip
                        } else {
                            0.5 * (meta.u_oop_win[ip] + meta.u_ip_win[ip])
                        };
                        (0.0, 0.0, muo, mui)
                    };
                    for c in 0..NUM_CLASSES_169 {
                        val_node[oop][c] = p_opp_o[c] * (u_oop_arr[c] + du_o - u_floor[oop]);
                        val_node[ip][c] = p_opp_i[c] * (u_ip_arr[c] + du_i - u_floor[ip]);
                    }
                    let u_by = allocate_hu_leaf_bystander_utilities(meta, 3, mean_uo, mean_ui);
                    let us = u_by[sb] - u_floor[sb];
                    for c in 0..NUM_CLASSES_169 {
                        val_node[sb][c] = p_opp_s[c] * us;
                    }
                    return;
                }

                // Active player OOP (exact blocker-consistent `m_excl` across ALL N-1 other seats!)
                let mut oop_ev_sum = 0.0f64;
                let mut oop_w_sum = 0.0f64;
                for a in 0..NUM_CLASSES_169 {
                    let mut reach_opp = 1.0f64;
                    for j in 0..n_players {
                        if j != oop {
                            reach_opp *= m_excl[j][a];
                        }
                    }
                    let (e, u_a) = if hc_leg.is_flat_oop() {
                        (0.5, hc_leg.u_fold_oop)
                    } else {
                        let e = (cond_oop[a] as f64 + coercion_to_oop).clamp(0.0, 1.0 + spr_f);
                        let u_a = map_utility(
                            e,
                            meta.u_ip_win[oop],
                            meta.u_oop_win[oop],
                            meta.u_oop_win_extra[oop],
                            meta.u_ip_win_extra[oop],
                        );
                        (e, u_a)
                    };
                    val_node[oop][a] = reach_opp * (u_a - u_floor[oop]);
                    let w_a = class_prob[a] * r_oop[a] * m_excl[ip][a];
                    oop_ev_sum += w_a * e;
                    oop_w_sum += w_a;
                }
                // Active player IP
                for b in 0..NUM_CLASSES_169 {
                    let mut reach_opp = 1.0f64;
                    for j in 0..n_players {
                        if j != ip {
                            reach_opp *= m_excl[j][b];
                        }
                    }
                    let u_b = if hc_leg.is_flat_ip() {
                        hc_leg.u_fold_ip
                    } else {
                        let e = (cond_ip[b] as f64 - coercion_to_oop).clamp(0.0, 1.0 + spr_f);
                        map_utility(
                            e,
                            meta.u_oop_win[ip],
                            meta.u_ip_win[ip],
                            meta.u_ip_win_extra[ip],
                            meta.u_oop_win_extra[ip],
                        )
                    };
                    val_node[ip][b] = reach_opp * (u_b - u_floor[ip]);
                }

                // Folded bystanders: receive exact complementary ICM tax!
                let e_bar = if oop_w_sum > 1e-18 {
                    (oop_ev_sum / oop_w_sum).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let clash_p = (4.0 * e_bar * (1.0 - e_bar) * meta.risk_frac).clamp(0.0, 0.70);
                for s in 0..n_players {
                    if s == oop || s == ip {
                        continue;
                    }
                    let u_base = e_bar * meta.u_oop_win[s] + (1.0 - e_bar) * meta.u_ip_win[s];
                    let u_clash =
                        0.5 * (meta.u_oop_win_extra[s] + meta.u_ip_win_extra[s]);
                    let us = (1.0 - clash_p) * u_base + clash_p * u_clash - u_floor[s];
                    for a in 0..NUM_CLASSES_169 {
                        let mut reach_s = 1.0f64;
                        for j in 0..n_players {
                            if j != s {
                                reach_s *= m_excl[j][a];
                            }
                        }
                        val_node[s][a] = reach_s * us;
                    }
                }
            }
            MttNodeKind::Flop3(meta) => {
                // Certified Rev 3 `Flop3` evaluation:
                // - Single-seat zero-reach guard (shortcut ONLY when >= 2 seats have zero reach!),
                // - Exact 52-card 3-seat joint measure INSIDE `PDRPFVN3_3W` & `conv(Gamma_3)` 3D projection,
                // - `N == 3`: exact `p_opp_52` outer weight; `N >= 4`: uniform factorized outer weight
                //   `prod_{j != s} m_excl[j][c]` across ALL N seats (Astra P0-R2-1 & Carbon P0-8(2))!
                let n_zero_all = (0..n_players).filter(|&j| m_node[j] <= 1e-18).count();
                if n_zero_all >= 2 {
                    for s in 0..n_players {
                        val_node[s].fill(0.0);
                    }
                    return;
                }
                let [p0, p1, p2] = meta.seats;
                let surf = &meta.surface;
                let p_opp = [
                    eval_2opp_joint_prob_52(&r_node[p1], &r_node[p2]),
                    eval_2opp_joint_prob_52(&r_node[p0], &r_node[p2]),
                    eval_2opp_joint_prob_52(&r_node[p0], &r_node[p1]),
                ];
                let mut r_f32 = [[1.0f32; NUM_CLASSES_169]; 3];
                let mut r_f64_fb = [[1.0f64; NUM_CLASSES_169]; 3];
                for k in 0..3 {
                    let pk = meta.seats[k];
                    if m_node[pk] > 1e-18 {
                        let inv_m = 1.0 / m_node[pk];
                        for c in 0..NUM_CLASSES_169 {
                            let v = r_node[pk][c] * inv_m;
                            r_f64_fb[k][c] = v;
                            r_f32[k][c] = v as f32;
                        }
                    }
                }
                let u_norm_3: [[f32; NUM_CLASSES_169]; 3] = if let Some(net3) = pvn_3w {
                    net3.evaluate_cond_ev_3way(surf, &r_f32, &meta.u13_checkdown).0
                } else {
                    compute_3way_preflop_exact_anchor(&r_f64_fb, &meta.u13_checkdown).1
                };

                // Exact `f64` 3-player joint range means over `(p0, p1, p2)` + `conv(Gamma_3)` 3D projection!
                let mut sum_n = [0.0f64; 3];
                let mut sum_w = [0.0f64; 3];
                for k in 0..3 {
                    let pk = meta.seats[k];
                    for c in 0..NUM_CLASSES_169 {
                        let w = class_prob[c] * r_node[pk][c] * p_opp[k][c];
                        sum_n[k] += w * (u_norm_3[k][c] as f64);
                        sum_w[k] += w;
                    }
                }
                let (delta, mean_u) =
                    if sum_w[0] > 1e-18 && sum_w[1] > 1e-18 && sum_w[2] > 1e-18 {
                        let m_raw = [
                            sum_n[0] / sum_w[0],
                            sum_n[1] / sum_w[1],
                            sum_n[2] / sum_w[2],
                        ];
                        let p_proj = surf.project_range_means_to_hull_3d(m_raw);
                        let mut d = [0.0f64; 3];
                        let mut mu = [0.0f64; 3];
                        for k in 0..3 {
                            if surf.flat[k] {
                                d[k] = 0.0;
                                mu[k] = surf.u_fold[k];
                            } else {
                                d[k] = p_proj[k] - m_raw[k];
                                mu[k] = surf.u_fold[k] + surf.d_eff[k] * p_proj[k];
                            }
                        }
                        (d, mu)
                    } else {
                        // Single-seat zero-reach fallback: preserves finite counterfactual EV on the zero seat!
                        let p_fb = [
                            eval_2opp_joint_prob_52(&r_f64_fb[1], &r_f64_fb[2]),
                            eval_2opp_joint_prob_52(&r_f64_fb[0], &r_f64_fb[2]),
                            eval_2opp_joint_prob_52(&r_f64_fb[0], &r_f64_fb[1]),
                        ];
                        let mut m_fb = [0.0f64; 3];
                        for k in 0..3 {
                            let mut sn = 0.0f64;
                            let mut sw = 0.0f64;
                            for c in 0..NUM_CLASSES_169 {
                                let w = class_prob[c] * r_f64_fb[k][c] * p_fb[k][c];
                                sn += w * (u_norm_3[k][c] as f64);
                                sw += w;
                            }
                            m_fb[k] = if sw > 1e-18 { sn / sw } else { 1.0 / 3.0 };
                        }
                        let p_proj = surf.project_range_means_to_hull_3d(m_fb);
                        let mut mu = [0.0f64; 3];
                        for k in 0..3 {
                            mu[k] = if surf.flat[k] {
                                surf.u_fold[k]
                            } else {
                                surf.u_fold[k] + surf.d_eff[k] * p_proj[k]
                            };
                        }
                        ([0.0f64; 3], mu)
                    };

                if n_players == 3 {
                    for k in 0..3 {
                        let pk = meta.seats[k];
                        let uf = surf.u_fold[k];
                        let de = surf.d_eff[k];
                        let dk = delta[k];
                        let fl = u_floor[pk];
                        for c in 0..NUM_CLASSES_169 {
                            let u_raw = if surf.flat[k] {
                                uf
                            } else {
                                uf + de * (u_norm_3[k][c] as f64 + dk)
                            };
                            val_node[pk][c] = p_opp[k][c] * (u_raw - fl);
                        }
                    }
                    return;
                }

                // `N >= 4`: Uniform factorized outer reach weight `prod_{j != s} m_excl[j][c]`
                // across ALL `N` seats (BOTH active 3 seats AND folded bystanders — Astra P0-R2-1)!
                let m_excl: Vec<[f64; NUM_CLASSES_169]> =
                    (0..n_players).map(compute_m_excl_for_seat).collect();
                for k in 0..3 {
                    let pk = meta.seats[k];
                    let uf = surf.u_fold[k];
                    let de = surf.d_eff[k];
                    let dk = delta[k];
                    let fl = u_floor[pk];
                    for c in 0..NUM_CLASSES_169 {
                        let mut reach_opp = 1.0f64;
                        for j in 0..n_players {
                            if j != pk {
                                reach_opp *= m_excl[j][c];
                            }
                        }
                        let u_raw = if surf.flat[k] {
                            uf
                        } else {
                            uf + de * (u_norm_3[k][c] as f64 + dk)
                        };
                        val_node[pk][c] = reach_opp * (u_raw - fl);
                    }
                }
                let u_by = allocate_flop3_leaf_bystander_utilities(meta, n_players, mean_u);
                for s in 0..n_players {
                    if s == p0 || s == p1 || s == p2 {
                        continue;
                    }
                    let us = u_by[s] - u_floor[s];
                    for c in 0..NUM_CLASSES_169 {
                        let mut reach_s = 1.0f64;
                        for j in 0..n_players {
                            if j != s {
                                reach_s *= m_excl[j][c];
                            }
                        }
                        val_node[s][c] = reach_s * us;
                    }
                }
            }
        }
    };

    if n_heavy >= 4 && rayon::current_thread_index().is_none() {
        let _ = Deck52Geometry::global();
        if nodes
            .iter()
            .any(|nd| matches!(nd.kind, MttNodeKind::AllIn3 { .. } | MttNodeKind::Flop3(_)))
        {
            let _ = Exact3WayClassTable::global();
        }
        vals.par_iter_mut().enumerate().for_each(eval_one);
    } else {
        vals.iter_mut().enumerate().for_each(eval_one);
    }
}

/// Summary of a solved decision node in the multi-position MTT preflop equilibrium.
#[derive(Debug, Clone)]
pub struct MttDecisionSummary {
    pub key: String,
    pub seat: usize,
    pub seat_name: String,
    pub actions: Vec<MttPreflopAction>,
    /// Combo-weighted overall frequency per action.
    pub action_freqs: Vec<f64>,
    /// Action-major class probabilities `[num_actions * 169]`.
    pub action_probs: Vec<f32>,
    /// Action-major conditional expected utility `Q(c, a)` in `payouts` units `[num_actions * 169]`.
    pub action_ev_169: Vec<f64>,
    /// Action-major conditional standard deviation of tournament utility `Std(U | c, a)` in `payouts` units `[num_actions * 169]`.
    pub action_ev_std_169: Vec<f32>,
    /// Action-major conditional probability that taking action `a` wins uncontested preflop `[num_actions * 169]`.
    pub action_fold_all_prob_169: Vec<f32>,
    /// Action-major conditional probability that taking action `a` busts the acting seat preflop `[num_actions * 169]`.
    pub action_bust_prob_169: Vec<f32>,
    /// Acting seat's reaching weights per class `[169]` at this decision node.
    pub seat_reach_169: [f32; NUM_CLASSES_169],
    pub reach_prob: f64,
}

/// Extracted reached HU Flop leaf for downstream postflop solving or Stage 4 training data.
#[derive(Debug, Clone)]
pub struct MttReachedFlopLeaf {
    pub key: String,
    pub oop_seat: usize,
    pub ip_seat: usize,
    pub oop_name: String,
    pub ip_name: String,
    pub pot: u32,
    pub eff_stack: u32,
    pub oop_stack: u32,
    pub ip_stack: u32,
    pub can_donk: bool,
    pub reach_prob: f64,
    pub oop_range_169: [f32; NUM_CLASSES_169],
    pub ip_range_169: [f32; NUM_CLASSES_169],
    /// Exact remaining stacks `[0..N]` of all seats after all preflop commits/blinds/antes/folds.
    pub base_rem_stacks: Vec<f64>,
    /// Actual conditional OOP/IP mean utilities and per-seat bystander utilities `[0..N]`
    /// computed by the CFR leaf evaluator (enables non-tautological Gate G6 conservation checks!).
    pub leaf_mean_uo: f64,
    pub leaf_mean_ui: f64,
    pub leaf_bystander_u: Vec<f64>,
}

/// Extracted reached 3-Way Flop (`Flop3`) leaf for downstream 3-way postflop solving or Gate `M5`/`G6` audit.
#[derive(Debug, Clone)]
pub struct MttReachedFlop3Leaf {
    pub key: String,
    /// Active 3 seats in strict postflop order `[OOP, MID, IP]`.
    pub seats: [usize; 3],
    pub seat_names: [String; 3],
    pub pot: u32,
    pub rem_stacks: [u32; 3],
    pub reach_prob: f64,
    pub ranges_169: [[f32; NUM_CLASSES_169]; 3],
    pub base_rem_stacks: Vec<f64>,
    /// Directly observed per-seat active mean utilities `[OOP, MID, IP]` from the live CFR backup.
    pub leaf_mean_u: [f64; 3],
    /// Directly observed per-seat bystander utilities `[0..N]` (`0.0` on active seats).
    pub leaf_bystander_u: Vec<f64>,
}

/// Complete output of `solve_mtt_preflop` / `solve_mtt_preflop_with_3way_net`.
#[derive(Debug, Clone)]
pub struct MttPreflopSolution {
    pub spot: MttPreflopSpot,
    pub iterations: u32,
    pub num_tree_nodes: usize,
    pub num_decision_nodes: usize,
    pub num_hu_flop_leaves: usize,
    pub num_flop3_leaves: usize,
    pub elapsed_ms: f64,
    pub seat_names: Vec<String>,
    pub starting_equities: Vec<f64>,
    pub eq_ev: Vec<f64>,
    pub br_ev: Vec<f64>,
    /// Per-player unilateral Best-Response gain as `% of total prize pool`.
    pub exploitability_pct_of_pool: Vec<f64>,
    pub total_exploitability_pct: f64,
    pub decisions: Vec<MttDecisionSummary>,
    pub by_key: HashMap<String, usize>,
    pub flop_leaves: Vec<MttReachedFlopLeaf>,
    pub flop3_leaves: Vec<MttReachedFlop3Leaf>,
}

impl MttPreflopSolution {
    pub fn decision(&self, key: &str) -> Option<&MttDecisionSummary> {
        self.by_key.get(key).map(|&i| &self.decisions[i])
    }

    /// Certify that two solutions (e.g. Tournament FGS-1 vs ChipEV in Layer 4B) share the EXACT
    /// same decision-tree action topology: identical keys, acting seats, and action lists!
    pub fn assert_same_action_topology(&self, other: &Self) -> Result<(), String> {
        if self.decisions.len() != other.decisions.len() {
            return Err(format!(
                "MTT preflop topology mismatch: {} decisions vs {}",
                self.decisions.len(),
                other.decisions.len()
            ));
        }
        for d in &self.decisions {
            let od = other.decision(&d.key).ok_or_else(|| {
                format!(
                    "MTT preflop topology mismatch: key={:?} (seat={}) missing in peer solution",
                    d.key, d.seat
                )
            })?;
            if d.seat != od.seat || d.actions != od.actions {
                return Err(format!(
                    "MTT preflop topology mismatch at key={:?}: seat {}/{} actions {:?} vs {:?}",
                    d.key, d.seat, od.seat, d.actions, od.actions
                ));
            }
        }
        Ok(())
    }

    pub fn format_summary(&self) -> String {
        let mut s = String::new();
        let pool: f64 = self
            .spot
            .payouts
            .iter()
            .take(self.spot.num_players())
            .sum();
        s.push_str(&format!(
            "=== {}-Max MTT Preflop Equilibrium (fgs_depth={}, max_flop={}, iters={}, nodes={} [dec={}, hu_flop={}, flop3={}], elapsed={:.1}ms) ===\n",
            self.spot.num_players(),
            self.spot.fgs_depth,
            self.spot.max_flop_players,
            self.iterations,
            self.num_tree_nodes,
            self.num_decision_nodes,
            self.num_hu_flop_leaves,
            self.num_flop3_leaves,
            self.elapsed_ms,
        ));
        s.push_str(&format!(
            "  Total NashConv Exploitability = {:.4}% of prize pool (sum_ev={:.6} vs pool={:.6})\n",
            self.total_exploitability_pct,
            self.eq_ev.iter().sum::<f64>(),
            pool
        ));
        for i in 0..self.spot.num_players() {
            s.push_str(&format!(
                "  {:5} ({:5.1}BB): start={:.4} eq_ev={:.4} ({:+.4}) br_gain={:.4}%\n",
                self.seat_names[i],
                self.spot.stacks[i] as f64 / self.spot.big_blind as f64,
                self.starting_equities[i],
                self.eq_ev[i],
                self.eq_ev[i] - self.starting_equities[i],
                self.exploitability_pct_of_pool[i],
            ));
        }
        s.push_str("  Unopened RFI / First-In Frequencies:\n");
        let mut cur_key = String::new();
        for seat in 0..self.spot.num_players().saturating_sub(1) {
            if let Some(dec) = self.decision(&cur_key) {
                let parts: Vec<String> = dec
                    .actions
                    .iter()
                    .zip(&dec.action_freqs)
                    .map(|(a, &f)| format!("{}={:.1}%", a.short_tag(), 100.0 * f))
                    .collect();
                s.push_str(&format!(
                    "    {:5} [key={:12}] (reach={:5.1}%): {}\n",
                    dec.seat_name,
                    if dec.key.is_empty() { "<root>" } else { &dec.key },
                    100.0 * dec.reach_prob,
                    parts.join("  ")
                ));
            }
            if seat == 0 {
                cur_key = "F".to_string();
            } else {
                cur_key.push_str("-F");
            }
        }
        s
    }

    pub fn format_decision_top_hands(&self, key: &str, act_idx: usize) -> String {
        let Some(dec) = self.decision(key) else {
            return "<missing>".into();
        };
        if act_idx >= dec.actions.len() {
            return "<bad act>".into();
        }
        let off = act_idx * NUM_CLASSES_169;
        let mut items: Vec<(usize, f32)> = (0..NUM_CLASSES_169)
            .map(|c| (c, dec.action_probs[off + c]))
            .filter(|&(_, p)| p >= 0.50)
            .collect();
        items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        items
            .into_iter()
            .take(18)
            .map(|(c, p)| format!("{}({:.0}%)", class169_label(c), 100.0 * p))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Map an `MttPreflopAction` to a concrete `HunlAction` at the given `HunlState`.
    fn mtt_action_to_hunl(act: MttPreflopAction, st: &crate::state::HunlState) -> crate::state::HunlAction {
        use crate::state::HunlAction;
        match act {
            MttPreflopAction::Fold => HunlAction::Fold,
            MttPreflopAction::Check => HunlAction::Check,
            MttPreflopAction::Call => HunlAction::Call,
            MttPreflopAction::Open(to)
            | MttPreflopAction::ThreeBet(to)
            | MttPreflopAction::FourBet(to)
            | MttPreflopAction::AllIn(to) => st.clamp_action(HunlAction::BetTo(to)),
        }
    }

    /// Match a `HunlAction` to an index in `dec.actions` using canonical `mtt_action_to_hunl`
    /// clamping first (matching short-stack `AllIn(150)` facing 200 to `HunlAction::Call`!),
    /// falling back to nearest `BetTo` target for off-tree raise sizes.
    fn match_hunl_action_index(
        dec: &MttDecisionSummary,
        st: &crate::state::HunlState,
        act: crate::state::HunlAction,
    ) -> Option<usize> {
        use crate::state::HunlAction;
        let canonical = st.clamp_action(act);
        if let Some(idx) = dec
            .actions
            .iter()
            .position(|&ma| Self::mtt_action_to_hunl(ma, st) == canonical)
        {
            return Some(idx);
        }
        match canonical {
            HunlAction::Fold => dec.actions.iter().position(|a| matches!(a, MttPreflopAction::Fold)),
            HunlAction::Check => dec.actions.iter().position(|a| matches!(a, MttPreflopAction::Check)),
            HunlAction::Call => dec.actions.iter().position(|a| matches!(a, MttPreflopAction::Call)),
            HunlAction::BetTo(to) => {
                let mut best: Option<(usize, u32)> = None;
                for (idx, &ma) in dec.actions.iter().enumerate() {
                    let target = match ma {
                        MttPreflopAction::Open(x)
                        | MttPreflopAction::ThreeBet(x)
                        | MttPreflopAction::FourBet(x)
                        | MttPreflopAction::AllIn(x) => x,
                        _ => continue,
                    };
                    let diff = target.abs_diff(to);
                    if best.is_none_or(|(_, bd)| diff < bd) {
                        best = Some((idx, diff));
                    }
                }
                best.map(|(i, _)| i)
            }
        }
    }

    /// Replay an observed HU preflop action sequence using exact threshold purification (`min_prob`,
    /// e.g. `0.05`) matching `HunlAgent::sample_action_purified` so conditional reaching ranges
    /// agree with the actual executed policy (Gate `R2-G6` / Astra P0-4).
    pub fn replay_hu_preflop_purified(
        &self,
        init_state: &crate::state::HunlState,
        actions: &[crate::state::HunlAction],
        min_prob: f32,
    ) -> Result<([f32; NUM_CLASSES_169], [f32; NUM_CLASSES_169]), String> {
        use crate::state::Seat;
        let mut sb_r = [1.0f32; NUM_CLASSES_169];
        let mut bb_r = [1.0f32; NUM_CLASSES_169];
        let mut st = init_state.clone();
        let mut key = String::new();

        for &act in actions {
            let dec = self
                .decision(&key)
                .ok_or_else(|| format!("preflop root action {act:?} unreachable at key={key:?}"))?;
            let a_idx = Self::match_hunl_action_index(dec, &st, act)
                .ok_or_else(|| format!("preflop action {act:?} has no matching branch at key={key:?}"))?;

            let n_act = dec.actions.len();
            let target_r = match st.to_act {
                Seat::Sb => &mut sb_r,
                Seat::Bb => &mut bb_r,
            };
            let mut mass = 0.0f32;
            for c in 0..NUM_CLASSES_169 {
                let mut max_p = 0.0f32;
                for ai in 0..n_act {
                    max_p = max_p.max(dec.action_probs[ai * NUM_CLASSES_169 + c].max(0.0));
                }
                let thresh = if max_p >= min_prob { min_prob } else { 0.0 };
                let mut tot = 0.0f32;
                for ai in 0..n_act {
                    let v = dec.action_probs[ai * NUM_CLASSES_169 + c].max(0.0);
                    if v >= thresh {
                        tot += v;
                    }
                }
                let raw_p = dec.action_probs[a_idx * NUM_CLASSES_169 + c].max(0.0);
                let pur_p = if tot > 0.0 {
                    if raw_p >= thresh { raw_p / tot } else { 0.0 }
                } else if a_idx == 0 {
                    1.0
                } else {
                    0.0
                };
                target_r[c] *= pur_p;
                mass += target_r[c];
            }
            if mass <= 1e-9 {
                return Err(format!(
                    "preflop action {act:?} at key={key:?} has zero purified reaching mass"
                ));
            }
            let tag = dec.actions[a_idx].short_tag();
            if key.is_empty() {
                key = tag;
            } else {
                key.push('-');
                key.push_str(&tag);
            }
            st.apply_action(act)?;
        }
        Ok((sb_r, bb_r))
    }

    pub fn replay_hu_preflop(
        &self,
        init_state: &crate::state::HunlState,
        actions: &[crate::state::HunlAction],
    ) -> (
        [f32; NUM_CLASSES_169],
        [f32; NUM_CLASSES_169],
        Option<(crate::state::Seat, Vec<(crate::state::HunlAction, [f32; NUM_CLASSES_169])>)>,
    ) {
        use crate::state::Seat;
        let mut sb_r = [1.0f32; NUM_CLASSES_169];
        let mut bb_r = [1.0f32; NUM_CLASSES_169];
        let mut st = init_state.clone();
        let mut key = String::new();

        for &act in actions {
            if let Some(dec) = self.decision(&key) {
                if let Some(a_idx) = Self::match_hunl_action_index(dec, &st, act) {
                    let off = a_idx * NUM_CLASSES_169;
                    let target_r = match st.to_act {
                        Seat::Sb => &mut sb_r,
                        Seat::Bb => &mut bb_r,
                    };
                    let mut any_pos = false;
                    for c in 0..NUM_CLASSES_169 {
                        target_r[c] *= dec.action_probs[off + c];
                        if target_r[c] > 1e-9 {
                            any_pos = true;
                        }
                    }
                    if !any_pos {
                        target_r.fill(1.0);
                    }
                    let tag = dec.actions[a_idx].short_tag();
                    if key.is_empty() {
                        key = tag;
                    } else {
                        key.push('-');
                        key.push_str(&tag);
                    }
                }
            }
            if st.apply_action(act).is_err() {
                break;
            }
        }

        let live = self.decision(&key).map(|dec| {
            let actor = if dec.seat == self.spot.sb_seat() {
                Seat::Sb
            } else {
                Seat::Bb
            };
            let mut out_acts = Vec::with_capacity(dec.actions.len());
            for (a_idx, &ma) in dec.actions.iter().enumerate() {
                let ha = Self::mtt_action_to_hunl(ma, &st);
                let mut probs = [0.0f32; NUM_CLASSES_169];
                let off = a_idx * NUM_CLASSES_169;
                probs.copy_from_slice(&dec.action_probs[off..off + NUM_CLASSES_169]);
                out_acts.push((ha, probs));
            }
            (actor, out_acts)
        });
        (sb_r, bb_r, live)
    }
}

/// Strategy lock specification for `solve_mtt_preflop_locked`.
/// Any decision node whose `key` is present in `locked_by_key` uses that fixed action-major
/// `[num_actions * 169]` strategy throughout DCFR+ (zero regret or average-strategy updates),
/// while all unlocked nodes converge to exact Best Response / equilibrium against locked seats.
#[derive(Debug, Clone, Default)]
pub struct MttNodeLock {
    pub locked_by_key: HashMap<String, Vec<f32>>,
}

impl MttNodeLock {
    /// Extract every decision node's equilibrium strategy from `sol`, optionally excluding `exclude_seat`
    /// (so `exclude_seat` = Hero can Best-Respond while all opponents stay locked!).
    pub fn from_solution_excluding_seat(sol: &MttPreflopSolution, exclude_seat: Option<usize>) -> Self {
        let mut locked_by_key = HashMap::new();
        for dec in &sol.decisions {
            if exclude_seat == Some(dec.seat) {
                continue;
            }
            locked_by_key.insert(dec.key.clone(), dec.action_probs.clone());
        }
        Self { locked_by_key }
    }

    /// Extract ONLY a single decision node (e.g. Hero's root node locked to a simplified rule).
    pub fn single_node(key: String, action_probs: Vec<f32>) -> Self {
        let mut locked_by_key = HashMap::new();
        locked_by_key.insert(key, action_probs);
        Self { locked_by_key }
    }

    /// Linearly blend two locks (`(1 - weight_b) * a + weight_b * b`) for continuous ICM awareness interpolation.
    pub fn blend(a: &Self, b: &Self, weight_b: f32) -> Self {
        let wb = weight_b.clamp(0.0, 1.0);
        let wa = 1.0 - wb;
        let mut locked_by_key = HashMap::new();
        for (k, pa) in &a.locked_by_key {
            if let Some(pb) = b.locked_by_key.get(k) {
                if pa.len() == pb.len() {
                    let blended: Vec<f32> = pa
                        .iter()
                        .zip(pb.iter())
                        .map(|(&x, &y)| wa * x + wb * y)
                        .collect();
                    locked_by_key.insert(k.clone(), blended);
                    continue;
                }
            }
            locked_by_key.insert(k.clone(), pa.clone());
        }
        Self { locked_by_key }
    }

    /// Shift non-Hero seats' Fold / Call probabilities at matching nodes (or all non-Hero nodes if `node_key_filter` is None)
    /// while re-normalizing each 169-class distribution cleanly to sum to 1.0.
    pub fn from_solution_with_shift(
        sol: &MttPreflopSolution,
        exclude_seat: Option<usize>,
        node_key_filter: Option<&str>,
        fold_delta: f32,
        call_delta: f32,
        suppress_raises: bool,
    ) -> Self {
        let mut locked_by_key = HashMap::new();
        for dec in &sol.decisions {
            if exclude_seat == Some(dec.seat) {
                continue;
            }
            let apply_shift = node_key_filter.is_none_or(|f| f == dec.key);
            if !apply_shift {
                locked_by_key.insert(dec.key.clone(), dec.action_probs.clone());
                continue;
            }
            let n_acts = dec.actions.len();
            let fold_idx = dec.actions.iter().position(|a| matches!(a, MttPreflopAction::Fold));
            let call_idx = dec.actions.iter().position(|a| matches!(a, MttPreflopAction::Call));
            let is_raise: Vec<bool> = dec
                .actions
                .iter()
                .map(|a| {
                    matches!(
                        a,
                        MttPreflopAction::ThreeBet(_)
                            | MttPreflopAction::FourBet(_)
                            | MttPreflopAction::AllIn(_)
                    )
                })
                .collect();
            // Facing an open/bet when both Fold and Call exist (do not suppress unopened opens/shoves).
            let facing_raise = fold_idx.is_some()
                && call_idx.is_some()
                && !dec.actions.iter().any(|a| matches!(a, MttPreflopAction::Open(_)));
            let mut probs = dec.action_probs.clone();
            for c in 0..NUM_CLASSES_169 {
                let mut row = vec![0.0f32; n_acts];
                for a in 0..n_acts {
                    row[a] = probs[a * NUM_CLASSES_169 + c].max(0.0);
                }
                if suppress_raises && facing_raise {
                    let mut moved = 0.0f32;
                    for a in 0..n_acts {
                        if is_raise[a] {
                            moved += row[a];
                            row[a] = 0.0;
                        }
                    }
                    if moved > 0.0 {
                        if let Some(ci) = call_idx {
                            row[ci] += moved;
                        }
                    }
                }
                if let Some(fi) = fold_idx {
                    if fold_delta.abs() > 1e-6 {
                        let new_f = (row[fi] + fold_delta).clamp(0.0, 1.0);
                        let rem_old: f32 = row.iter().enumerate().filter(|&(i, _)| i != fi).map(|(_, &v)| v).sum();
                        let rem_new = (1.0 - new_f).max(0.0);
                        row[fi] = new_f;
                        if rem_old > 1e-9 {
                            let scale = rem_new / rem_old;
                            for (i, v) in row.iter_mut().enumerate() {
                                if i != fi {
                                    *v *= scale;
                                }
                            }
                        } else if n_acts > 1 {
                            let share = rem_new / (n_acts - 1) as f32;
                            for (i, v) in row.iter_mut().enumerate() {
                                if i != fi {
                                    *v = share;
                                }
                            }
                        }
                    }
                }
                if let Some(ci) = call_idx {
                    if call_delta.abs() > 1e-6 {
                        let new_c = (row[ci] + call_delta).clamp(0.0, 1.0);
                        let rem_old: f32 = row.iter().enumerate().filter(|&(i, _)| i != ci).map(|(_, &v)| v).sum();
                        let rem_new = (1.0 - new_c).max(0.0);
                        row[ci] = new_c;
                        if rem_old > 1e-9 {
                            let scale = rem_new / rem_old;
                            for (i, v) in row.iter_mut().enumerate() {
                                if i != ci {
                                    *v *= scale;
                                }
                            }
                        } else if n_acts > 1 {
                            let share = rem_new / (n_acts - 1) as f32;
                            for (i, v) in row.iter_mut().enumerate() {
                                if i != ci {
                                    *v = share;
                                }
                            }
                        }
                    }
                }
                let s: f32 = row.iter().sum();
                if s > 1e-9 {
                    for a in 0..n_acts {
                        probs[a * NUM_CLASSES_169 + c] = row[a] / s;
                    }
                }
            }
            locked_by_key.insert(dec.key.clone(), probs);
        }
        Self { locked_by_key }
    }
}

/// Solve an `N`-player (`2..=9`) multi-position MTT preflop equilibrium using DCFR+ and `PDRPFVN2/3`.
pub fn solve_mtt_preflop(
    spot: MttPreflopSpot,
    pvn: &PreflopFlopAvgNet,
    eq_table: Option<&PreflopEquityTable>,
    iterations: u32,
) -> Result<MttPreflopSolution, String> {
    solve_mtt_preflop_locked_with_3way_net(spot, pvn, None, eq_table, iterations, None)
}

/// Solve an `N`-player MTT preflop equilibrium with optional per-node strategy locks (`MttNodeLock`).
pub fn solve_mtt_preflop_locked(
    spot: MttPreflopSpot,
    pvn: &PreflopFlopAvgNet,
    eq_table: Option<&PreflopEquityTable>,
    iterations: u32,
    node_lock: Option<&MttNodeLock>,
) -> Result<MttPreflopSolution, String> {
    solve_mtt_preflop_locked_with_3way_net(spot, pvn, None, eq_table, iterations, node_lock)
}

/// Solve an `N`-player (`2..=9`) multi-position MTT preflop equilibrium supporting both 2-way
/// (`PDRPFVN3-ICM`) and full 3-way multiway (`PDRPFVN3_3W` when `spot.max_flop_players == 3`) Flops!
pub fn solve_mtt_preflop_with_3way_net(
    spot: MttPreflopSpot,
    pvn: &PreflopFlopAvgNet,
    pvn_3w: Option<&MultiwayPreflopFlopAvgNet>,
    eq_table: Option<&PreflopEquityTable>,
    iterations: u32,
) -> Result<MttPreflopSolution, String> {
    solve_mtt_preflop_locked_with_3way_net(spot, pvn, pvn_3w, eq_table, iterations, None)
}

/// Stopping criteria for [`solve_mtt_preflop_with_stop`].
///
/// Convergence is measured by exact total `NashConv` (`% of prize pool`, summed over unlocked
/// seats). `max_iterations` and `max_elapsed` serve as real-time safety upper bounds.
#[derive(Debug, Clone, Copy)]
pub struct MttPreflopStopConfig {
    /// Safety upper bound on CFR iterations.
    pub max_iterations: u32,
    /// Minimum CFR iterations before convergence or wall-clock early stop may trigger.
    pub min_iterations: u32,
    /// Stop when exact unlocked `NashConv` (`% of prize pool`) <= target. `None` runs fixed iters.
    pub target_exploitability_pct: Option<f64>,
    /// Iterations between exact `NashConv` checks (`0` disables periodic checks).
    pub check_interval: u32,
    /// Optional wall-clock safety cap (checked after `min_iterations`).
    pub max_elapsed: Option<Duration>,
}

impl MttPreflopStopConfig {
    /// Fixed iteration count (no early stop).
    pub fn fixed(iterations: u32) -> Self {
        let iters = iterations.max(1);
        Self {
            max_iterations: iters,
            min_iterations: iters,
            target_exploitability_pct: None,
            check_interval: 0,
            max_elapsed: None,
        }
    }

    /// Stop once exact total `NashConv` (`% of prize pool`) <= `target_exploitability_pct`,
    /// bounded by `max_iterations` and optional `max_elapsed` for real-time responsiveness.
    pub fn until_converged(
        target_exploitability_pct: f64,
        max_iterations: u32,
        max_elapsed: Option<Duration>,
    ) -> Self {
        let max_iters = max_iterations.max(1);
        Self {
            max_iterations: max_iters,
            min_iterations: 20.min(max_iters),
            target_exploitability_pct: Some(target_exploitability_pct),
            check_interval: 20,
            max_elapsed,
        }
    }
}

/// Unified `N`-player (`2..=9`) MTT preflop solver supporting BOTH optional 3-way multiway Flop
/// leaves (`PDRPFVN3_3W`) AND optional per-node strategy locks (`MttNodeLock`).
pub fn solve_mtt_preflop_locked_with_3way_net(
    spot: MttPreflopSpot,
    pvn: &PreflopFlopAvgNet,
    pvn_3w: Option<&MultiwayPreflopFlopAvgNet>,
    eq_table: Option<&PreflopEquityTable>,
    iterations: u32,
    node_lock: Option<&MttNodeLock>,
) -> Result<MttPreflopSolution, String> {
    solve_mtt_preflop_with_stop(
        spot,
        pvn,
        pvn_3w,
        eq_table,
        MttPreflopStopConfig::fixed(iterations),
        node_lock,
    )
}

/// Strategy-based warm-start specification for [`solve_mtt_preflop_with_stop_and_warm_start`].
///
/// Uses **Optimistic Multiplicative Weights Update (`OMWU`)** initialized at the exact Bregman
/// origin `z_0 = ln((1 - eps) * sigma^(0) + eps * explore_prior)`:
/// - Zero initialization shock: iteration 1 plays `sigma^(0)` directly (preserving mixed hands
///   and exact near-Nash equilibria without Regret Matching's 0/1 bang-bang jump!).
/// - Strictly scale- and affine-invariant step size calibrated per decision node from exact
///   Pass-0 EV spans (`eta / node_ev_scale`), achieving rapid `~O(1/T)` convergence on shifted
///   stacks, shifted ICM payouts, `MttNodeLock`, and amortized `PDRPFM01` neural policies!
#[derive(Debug, Clone)]
pub struct MttPreflopWarmStart {
    /// Exact decision-key map: `key -> (actions, action_major_probs [n_acts * 169])`.
    pub by_key: HashMap<String, (Vec<MttPreflopAction>, Vec<f32>)>,
    /// Action-kind canonicalized fallback map (`"F-O2200-3B6600" -> "F-O-3B"`) for cross-stack
    /// or cross-sizing warm-starting when exact chip amounts shifted.
    pub by_kind_key: HashMap<String, (Vec<MttPreflopAction>, Vec<f32>)>,
    /// Number of leading folded seats in the source solution (`0` for full 6-max blueprints).
    pub source_initial_folded_seats: usize,
    /// Dimensionless OMWU step size `eta` (scaled automatically by each node's EV span; default `2.5`).
    pub omwu_eta: f64,
    /// Small mixing weight toward cold-start strength prior at `t = 0` so zero-prob actions can
    /// wake up immediately under `MttNodeLock` or large stack shifts (default `0.005`).
    pub explore_mix: f64,
    /// Short exploration tremble horizon (default `4`).
    pub tremble_iters: u32,
}

fn canonicalize_action_kind_key(key: &str) -> String {
    if key.is_empty() {
        return String::new();
    }
    key.split('-')
        .map(|tok| {
            if tok.starts_with("3B") {
                "3B"
            } else if tok.starts_with("4B") {
                "4B"
            } else if tok.starts_with('O') {
                "O"
            } else if tok.starts_with('A') {
                "A"
            } else {
                tok
            }
        })
        .collect::<Vec<_>>()
        .join("-")
}

#[inline]
fn mtt_action_kind_discriminant(a: MttPreflopAction) -> u8 {
    match a {
        MttPreflopAction::Fold => 0,
        MttPreflopAction::Check => 1,
        MttPreflopAction::Call => 2,
        MttPreflopAction::Open(_) => 3,
        MttPreflopAction::ThreeBet(_) => 4,
        MttPreflopAction::FourBet(_) => 5,
        MttPreflopAction::AllIn(_) => 6,
    }
}

#[inline]
fn mtt_action_target_chips(a: MttPreflopAction) -> u32 {
    match a {
        MttPreflopAction::Open(t)
        | MttPreflopAction::ThreeBet(t)
        | MttPreflopAction::FourBet(t)
        | MttPreflopAction::AllIn(t) => t,
        _ => 0,
    }
}

impl MttPreflopWarmStart {
    /// Construct a warm-start directly from any solved `MttPreflopSolution`.
    pub fn from_solution(sol: &MttPreflopSolution) -> Self {
        let mut by_key = HashMap::with_capacity(sol.decisions.len());
        let mut by_kind_key = HashMap::with_capacity(sol.decisions.len());
        for d in &sol.decisions {
            by_key.insert(d.key.clone(), (d.actions.clone(), d.action_probs.clone()));
            let ck = canonicalize_action_kind_key(&d.key);
            by_kind_key
                .entry(ck)
                .or_insert_with(|| (d.actions.clone(), d.action_probs.clone()));
        }
        Self {
            by_key,
            by_kind_key,
            source_initial_folded_seats: sol.spot.initial_folded_seats,
            omwu_eta: 2.5,
            explore_mix: 0.005,
            tremble_iters: 4,
        }
    }

    pub fn with_omwu_eta(mut self, eta: f64) -> Self {
        self.omwu_eta = eta.max(0.05);
        self
    }

    pub fn with_explore_mix(mut self, mix: f64) -> Self {
        self.explore_mix = mix.clamp(1e-5, 0.25);
        self
    }

    pub fn with_tremble_iters(mut self, iters: u32) -> Self {
        self.tremble_iters = iters;
        self
    }

    /// Align stored warm-start action probabilities to `target_actions` at `target_key`.
    /// Handles exact matches, pruned leading-fold prefix translation, and cross-sizing kind alignment.
    pub fn lookup_aligned(
        &self,
        target_key: &str,
        target_initial_folded_seats: usize,
        target_actions: &[MttPreflopAction],
    ) -> Option<Vec<[f64; NUM_CLASSES_169]>> {
        let lookup_key = if self.source_initial_folded_seats < target_initial_folded_seats {
            let diff = target_initial_folded_seats - self.source_initial_folded_seats;
            let prefix = vec!["F"; diff].join("-");
            if target_key.is_empty() {
                prefix
            } else {
                format!("{prefix}-{target_key}")
            }
        } else if self.source_initial_folded_seats > target_initial_folded_seats {
            let diff = self.source_initial_folded_seats - target_initial_folded_seats;
            let prefix = vec!["F"; diff].join("-");
            if target_key == prefix {
                String::new()
            } else if let Some(rest) = target_key.strip_prefix(&format!("{prefix}-")) {
                rest.to_string()
            } else {
                return None;
            }
        } else {
            target_key.to_string()
        };

        let (src_acts, src_probs) = self
            .by_key
            .get(&lookup_key)
            .or_else(|| self.by_kind_key.get(&canonicalize_action_kind_key(&lookup_key)))?;

        let n_tgt = target_actions.len();
        let n_src = src_acts.len();
        if n_tgt == 0 || n_src == 0 || src_probs.len() != n_src * NUM_CLASSES_169 {
            return None;
        }

        // Fast exact-action-list path
        if src_acts.as_slice() == target_actions {
            let mut out = vec![[0.0f64; NUM_CLASSES_169]; n_tgt];
            for c in 0..NUM_CLASSES_169 {
                let mut sum = 0.0f64;
                for a in 0..n_tgt {
                    let p = (src_probs[a * NUM_CLASSES_169 + c] as f64).max(0.0);
                    out[a][c] = p;
                    sum += p;
                }
                if sum > 1e-12 {
                    let inv = 1.0 / sum;
                    for a in 0..n_tgt {
                        out[a][c] *= inv;
                    }
                } else {
                    let u = 1.0 / n_tgt as f64;
                    for a in 0..n_tgt {
                        out[a][c] = u;
                    }
                }
            }
            return Some(out);
        }

        // Cross-sizing alignment: map each source action to its closest same-kind target action,
        // PLUS handle the critical covering-vs-covered shove equivalence (`[Fold, AllIn]` <-> `[Fold, Call]`
        // when stack symmetry breaks by even 1 chip!).
        let src_has_call = src_acts.iter().any(|a| matches!(a, MttPreflopAction::Call));
        let tgt_has_call = target_actions.iter().any(|a| matches!(a, MttPreflopAction::Call));
        let src_has_allin = src_acts.iter().any(|a| matches!(a, MttPreflopAction::AllIn(_)));
        let tgt_has_allin = target_actions.iter().any(|a| matches!(a, MttPreflopAction::AllIn(_)));

        let mut out = vec![[0.0f64; NUM_CLASSES_169]; n_tgt];
        let mut mapped_any = false;
        for (sa, &s_act) in src_acts.iter().enumerate() {
            let s_kind = mtt_action_kind_discriminant(s_act);
            let s_chip = mtt_action_target_chips(s_act) as f64;
            let mut best_ta: Option<(usize, f64)> = None;
            for (ta, &t_act) in target_actions.iter().enumerate() {
                if mtt_action_kind_discriminant(t_act) == s_kind {
                    let d = (mtt_action_target_chips(t_act) as f64 - s_chip).abs();
                    if best_ta.map_or(true, |(_, bd)| d < bd) {
                        best_ta = Some((ta, d));
                    }
                }
            }
            // Covering vs covered facing-all-in equivalence:
            // - Source `[Fold, AllIn]` (equal/covered) -> Target `[Fold, Call]` or `[Fold, Call, AllIn]` (covering)
            // - Source `[Fold, Call]` (covering) -> Target `[Fold, AllIn]` (equal/covered)
            if best_ta.is_none() {
                if matches!(s_act, MttPreflopAction::AllIn(_)) && !src_has_call && tgt_has_call {
                    if let Some(ta) = target_actions
                        .iter()
                        .position(|a| matches!(a, MttPreflopAction::Call))
                    {
                        best_ta = Some((ta, 0.0));
                    }
                } else if matches!(s_act, MttPreflopAction::Call) && !src_has_allin && tgt_has_allin
                {
                    if let Some(ta) = target_actions
                        .iter()
                        .position(|a| matches!(a, MttPreflopAction::AllIn(_)))
                    {
                        best_ta = Some((ta, 0.0));
                    }
                }
            } else if matches!(s_act, MttPreflopAction::AllIn(_))
                && !src_has_call
                && tgt_has_call
                && tgt_has_allin
                && src_acts.len() == 2
            {
                // Facing an all-in shove with 3+ players left: equal-stack source had only `[Fold, AllIn]`,
                // while covering-stack target has `[Fold, Call, AllIn]` — put the shove-call mass onto `Call`!
                if let Some(ta) = target_actions
                    .iter()
                    .position(|a| matches!(a, MttPreflopAction::Call))
                {
                    best_ta = Some((ta, 0.0));
                }
            }
            if let Some((ta, _)) = best_ta {
                mapped_any = true;
                for c in 0..NUM_CLASSES_169 {
                    out[ta][c] += (src_probs[sa * NUM_CLASSES_169 + c] as f64).max(0.0);
                }
            }
        }
        if !mapped_any {
            return None;
        }
        for c in 0..NUM_CLASSES_169 {
            let mut sum = 0.0f64;
            for a in 0..n_tgt {
                sum += out[a][c];
            }
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                for a in 0..n_tgt {
                    out[a][c] *= inv;
                }
            } else {
                let u = 1.0 / n_tgt as f64;
                for a in 0..n_tgt {
                    out[a][c] = u;
                }
            }
        }
        Some(out)
    }
}

/// Unified `N`-player (`2..=9`) MTT preflop solver with convergence-based stopping
/// (`MttPreflopStopConfig`), optional 3-way multiway Flop leaves, and optional node locks.
pub fn solve_mtt_preflop_with_stop(
    spot: MttPreflopSpot,
    pvn: &PreflopFlopAvgNet,
    pvn_3w: Option<&MultiwayPreflopFlopAvgNet>,
    eq_table: Option<&PreflopEquityTable>,
    stop: MttPreflopStopConfig,
    node_lock: Option<&MttNodeLock>,
) -> Result<MttPreflopSolution, String> {
    solve_mtt_preflop_with_stop_and_warm_start(spot, pvn, pvn_3w, eq_table, stop, node_lock, None)
}

/// Unified `N`-player (`2..=9`) MTT preflop solver with convergence-based stopping,
/// optional 3-way multiway Flop leaves, optional node locks, AND optional strategy warm-start
/// (`MttPreflopWarmStart`, from `PDRMPB01` blueprint, `base_gto`, or `PDRPFM01` amortized policy).
pub fn solve_mtt_preflop_with_stop_and_warm_start(
    spot: MttPreflopSpot,
    pvn: &PreflopFlopAvgNet,
    pvn_3w: Option<&MultiwayPreflopFlopAvgNet>,
    eq_table: Option<&PreflopEquityTable>,
    stop: MttPreflopStopConfig,
    node_lock: Option<&MttNodeLock>,
    warm_start: Option<&MttPreflopWarmStart>,
) -> Result<MttPreflopSolution, String> {
    let t0 = Instant::now();
    spot.validate()?;
    let n = spot.num_players();
    let owned_eq;
    let eq_table = match eq_table {
        Some(t) => t,
        None => {
            owned_eq = compute_preflop_equity_table(4_000, 2026_1228);
            &owned_eq
        }
    };

    let (total_commits, live_bets) = spot.posted_commits_and_live();
    let posted_commits = total_commits.clone();
    let folded_init: u16 = if spot.initial_folded_seats > 0 {
        ((1u32 << spot.initial_folded_seats) - 1) as u16
    } else {
        0u16
    };
    let mut allin_init = 0u16;
    for p in spot.initial_folded_seats..n {
        if total_commits[p] >= spot.stacks[p] {
            allin_init |= 1u16 << p;
        }
    }
    let highest_live_init = live_bets.iter().copied().max().unwrap_or(0);
    let root_st = BuildState {
        next_seat: spot.initial_folded_seats.min(n.saturating_sub(1)),
        total_commits,
        live_bets,
        folded: folded_init,
        allin: allin_init,
        acted_since_raise: 0,
        highest_live_bet: highest_live_init,
        last_full_raise_bet: highest_live_init,
        last_full_raise_inc: spot.big_blind,
        cannot_reopen_mask: 0,
        num_raises: 0,
        last_raiser: None,
        caller_count: 0,
    };

    let mut nodes: Vec<MttTreeNode> = Vec::new();
    build_mtt_tree(&mut nodes, &spot, root_st, String::new())?;
    finalize_flop3_nodes(&mut nodes, &spot)?;
    let n_nodes = nodes.len();

    // Astra R9 P0-1: Exact shift-invariance constant-baseline decomposition `U(z, s) = u_floor[s] + Delta_U(z, s)`!
    // Factoring out every seat's guaranteed baseline utility before card-removal multiplication makes
    // EVERY flat tournament (`N = 2..=9`, both `PDRPFVN3-ICM` and legacy `PDRPFVN1/2`, arbitrary scale)
    // evaluate `Delta_U == 0.0` identically (`sum_ev == N * p0`, `NashConv == 0.0000%`), AND eliminates
    // `N >= 4` ChipEV/Cash folded-bystander card-removal drift (where leaving `u_floor = 0` multiplied
    // 100BB stacks by 5-way independent card-removal error, biasing UTG Fold EV by ~-0.18 BB)!
    let is_flat_payouts = spot.payouts.len() >= n && {
        let p0 = spot.payouts[0];
        let p_scale = p0.abs().max(1e-300);
        spot.payouts[..n]
            .iter()
            .all(|&p| (p - p0).abs() <= 1e-15 * p_scale)
    };
    let is_single_payout_cash = spot.payouts.len() == 1 || spot.is_raked_cash();
    let u_floor: Vec<f64> = if is_flat_payouts {
        vec![spot.payouts[0]; n]
    } else if is_single_payout_cash {
        let total_table = spot.total_table_chips();
        let scale = if spot.is_raked_cash() {
            1.0
        } else {
            spot.payouts[0]
        };
        (0..n)
            .map(|s| {
                let fold_stack = spot.stacks[s].saturating_sub(posted_commits[s]) as f64;
                scale * (fold_stack / total_table)
            })
            .collect()
    } else {
        let mut uf = vec![f64::INFINITY; n];
        for nd in &nodes {
            match &nd.kind {
                MttNodeKind::Decision { .. } | MttNodeKind::Flop3Pending { .. } => {}
                MttNodeKind::Deterministic { u, .. } => {
                    for s in 0..n {
                        uf[s] = uf[s].min(u[s]);
                    }
                }
                MttNodeKind::AllIn2 {
                    u_p0_wins,
                    u_p1_wins,
                    u_tie,
                    ..
                } => {
                    for s in 0..n {
                        uf[s] = uf[s]
                            .min(u_p0_wins[s])
                            .min(u_p1_wins[s])
                            .min(u_tie[s]);
                    }
                }
                MttNodeKind::AllIn3 { u_outcomes, .. } => {
                    for uo in u_outcomes {
                        for s in 0..n {
                            uf[s] = uf[s].min(uo[s]);
                        }
                    }
                }
                MttNodeKind::HuFlop(meta) => {
                    for s in 0..n {
                        uf[s] = uf[s]
                            .min(meta.u_oop_win[s])
                            .min(meta.u_ip_win[s])
                            .min(meta.u_oop_win_extra[s])
                            .min(meta.u_ip_win_extra[s]);
                    }
                    uf[meta.oop] = uf[meta.oop].min(meta.hu_curve.u_fold_oop);
                    uf[meta.ip] = uf[meta.ip].min(meta.hu_curve.u_fold_ip);
                }
                MttNodeKind::Flop3(meta) => {
                    for s in 0..n {
                        uf[s] = uf[s]
                            .min(meta.u_seat_win[0][s])
                            .min(meta.u_seat_win[1][s])
                            .min(meta.u_seat_win[2][s])
                            .min(meta.u_clash_avg[s]);
                    }
                    for k in 0..3 {
                        let pk = meta.seats[k];
                        let u_lo = meta.surface.u_fold[k]
                            + meta.surface.d_eff[k] * meta.surface.u_min[k];
                        uf[pk] = uf[pk].min(meta.surface.u_fold[k]).min(u_lo);
                    }
                }
            }
        }
        for v in &mut uf {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        uf
    };
    if u_floor.iter().any(|&v| v != 0.0) {
        for nd in &mut nodes {
            match &mut nd.kind {
                MttNodeKind::Deterministic { u, .. } => {
                    for s in 0..n {
                        u[s] -= u_floor[s];
                    }
                }
                MttNodeKind::AllIn2 {
                    u_p0_wins,
                    u_p1_wins,
                    u_tie,
                    ..
                } => {
                    for s in 0..n {
                        u_p0_wins[s] -= u_floor[s];
                        u_p1_wins[s] -= u_floor[s];
                        u_tie[s] -= u_floor[s];
                    }
                }
                MttNodeKind::AllIn3 { u_outcomes, .. } => {
                    for uo in u_outcomes {
                        for s in 0..n {
                            uo[s] -= u_floor[s];
                        }
                    }
                }
                MttNodeKind::Decision { .. }
                | MttNodeKind::Flop3Pending { .. }
                | MttNodeKind::HuFlop(_)
                | MttNodeKind::Flop3(_) => {}
            }
        }
    }

    let mut class_prob = [0.0f64; NUM_CLASSES_169];
    for c in 0..NUM_CLASSES_169 {
        class_prob[c] = class169_combo_count(c) as f64 / 1326.0;
    }

    let mut reaches = vec![vec![[1.0f64; NUM_CLASSES_169]; n]; n_nodes];
    let mut masses = vec![vec![1.0f64; n]; n_nodes];
    let mut vals = vec![vec![[0.0f64; NUM_CLASSES_169]; n]; n_nodes];

    let iters = stop.max_iterations.max(1);
    let min_iters = stop.min_iterations.clamp(1, iters);
    let pool: f64 = spot.payouts.iter().take(n).sum::<f64>().max(1e-300);
    let alpha = 1.5f64;
    let gamma = 3.5f64;
    /// Upper bound on the per-iteration decay of the opponent-mass running mean used to
    /// normalize regrets (see the regret update).
    const OPP_MASS_SMOOTH_MAX_DECAY: f64 = 0.5;
    // Per-node DCFR-discounted running average of the scalar opponent reach mass
    // `prod_{j!=seat} m[j]` as (numerator, denominator); see the regret update below.
    let mut opp_mass_acc = vec![(0.0f64, 0.0f64); n_nodes];

    // Pre-resolve node locks by `nid` for zero-hash-lookup hot-loop access.
    let locked_by_nid: Vec<Option<Vec<[f64; NUM_CLASSES_169]>>> = nodes
        .iter()
        .map(|nd| {
            let lk = node_lock?;
            let MttNodeKind::Decision { ref children, .. } = nd.kind else {
                return None;
            };
            let n_acts = children.len();
            let raw = lk.locked_by_key.get(&nd.key)?;
            if raw.len() != n_acts * NUM_CLASSES_169 {
                return None;
            }
            let mut strat = vec![[0.0f64; NUM_CLASSES_169]; n_acts];
            for c in 0..NUM_CLASSES_169 {
                let mut sum = 0.0f64;
                for a in 0..n_acts {
                    let v = (raw[a * NUM_CLASSES_169 + c] as f64).max(0.0);
                    strat[a][c] = v;
                    sum += v;
                }
                if sum > 1e-12 {
                    let inv = 1.0 / sum;
                    for a in 0..n_acts {
                        strat[a][c] *= inv;
                    }
                } else {
                    let unif = 1.0 / n_acts as f64;
                    for a in 0..n_acts {
                        strat[a][c] = unif;
                    }
                }
            }
            Some(strat)
        })
        .collect();

    // Precompute each hand class's raw equity vs a uniform random hand and per-node
    // strength-weighted prior distributions. Using this prior as both the zero-regret initial
    // strategy (iter 1) and the decaying first-half exploration floor prevents 6-max deep-stack
    // off-path belief collapse (where uniform 33% 4-bet / 33% 100BB cold-allin initialization
    // across 4+ behind seats traps HJ vs UTG or BTN vs CO 3-bets at 0.0%).
    let mut class_agg_tremble_w = [0.0f64; NUM_CLASSES_169];
    for a in 0..NUM_CLASSES_169 {
        let row = a * NUM_CLASSES_169;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for b in 0..NUM_CLASSES_169 {
            let pw = eq_table.pair_weight[row + b] as f64;
            let (eq, _) = exact_antisym_eq_tp(eq_table, a, b);
            num += pw * eq;
            den += pw;
        }
        let raw_eq = if den > 0.0 { num / den } else { 0.5 };
        // Strong top ~15% hands get positive aggressive exploration weight (AA ~1.0, TT/AQs ~0.25, trash = 0.0).
        let x = ((raw_eq - 0.59) / 0.26).clamp(0.0, 1.0);
        class_agg_tremble_w[a] = x * x;
    }
    let explore_prior_by_nid: Vec<Option<Vec<[f64; NUM_CLASSES_169]>>> = nodes
        .iter()
        .map(|nd| {
            let MttNodeKind::Decision { ref actions, .. } = nd.kind else {
                return None;
            };
            let n_acts = actions.len();
            if is_flat_payouts {
                return Some(vec![[1.0 / n_acts as f64; NUM_CLASSES_169]; n_acts]);
            }
            // Facing an all-in shove: only `[Fold, AllIn]` or `[Fold, Call, AllIn]`; strong hands
            // must defend immediately so iter-1/2 cold-shoves with trash never see free fold equity!
            let is_facing_shove_call_only = n_acts == 2
                && matches!(actions[0], MttPreflopAction::Fold)
                && matches!(actions[1], MttPreflopAction::AllIn(_));
            let mut pr = vec![[0.0f64; NUM_CLASSES_169]; n_acts];
            for c in 0..NUM_CLASSES_169 {
                let aw = class_agg_tremble_w[c];
                let mut sum_w = 0.0f64;
                for (a, act) in actions.iter().enumerate() {
                    let w = match act {
                        MttPreflopAction::Fold | MttPreflopAction::Check => 1.0,
                        MttPreflopAction::Call => 0.15 + 1.50 * aw,
                        MttPreflopAction::Open(_) => 1.20 * aw,
                        MttPreflopAction::ThreeBet(_) => 1.00 * aw,
                        MttPreflopAction::FourBet(_) => 0.40 * aw,
                        MttPreflopAction::AllIn(_) => {
                            if is_facing_shove_call_only {
                                4.00 * aw
                            } else {
                                0.15 * aw
                            }
                        }
                    };
                    pr[a][c] = w;
                    sum_w += w;
                }
                if sum_w > 1e-12 {
                    let inv = 1.0 / sum_w;
                    for a in 0..n_acts {
                        pr[a][c] *= inv;
                    }
                } else {
                    let unif = 1.0 / n_acts as f64;
                    for a in 0..n_acts {
                        pr[a][c] = unif;
                    }
                }
            }
            Some(pr)
        })
        .collect();

    let mut ws_matched_nodes = 0usize;
    let ws_prior_by_nid: Vec<Option<Vec<[f64; NUM_CLASSES_169]>>> = if let Some(ws) = warm_start {
        if is_flat_payouts {
            vec![None; n_nodes]
        } else {
            nodes
                .iter()
                .map(|nd| {
                    let MttNodeKind::Decision { ref actions, .. } = nd.kind else {
                        return None;
                    };
                    let matched =
                        ws.lookup_aligned(&nd.key, spot.initial_folded_seats, actions);
                    if matched.is_some() {
                        ws_matched_nodes += 1;
                    }
                    matched
                })
                .collect()
        }
    } else {
        vec![None; n_nodes]
    };
    let prior_by_nid: Vec<Option<Vec<[f64; NUM_CLASSES_169]>>> = (0..n_nodes)
        .map(|nid| {
            ws_prior_by_nid[nid]
                .clone()
                .or_else(|| explore_prior_by_nid[nid].clone())
        })
        .collect();

    let mut seat_has_lock = vec![false; n];
    for (nid, lk) in locked_by_nid.iter().enumerate() {
        if lk.is_some() {
            if let MttNodeKind::Decision { seat, .. } = nodes[nid].kind {
                seat_has_lock[seat] = true;
            }
        }
    }
    let has_any_unlocked_seat = seat_has_lock.iter().any(|&locked| !locked);
    let has_any_locked_seat = seat_has_lock.iter().any(|&locked| locked);

    // Optimistic Multiplicative Weights Update (`OMWU`) Warm-Start Setup:
    // Run ONE Pass-0 evaluation under `sigma^(0)` to measure exact unlocked Pass-0 exploitability
    // `exp0_pct` and each decision node's exact EV scale `node_ev_scale[nid]` (strictly scale- and
    // affine-invariant!).
    // - When `sigma^(0)` is within the local convergence basin (`exp0_pct <= 0.65%`, e.g. nearby
    //   blueprint, `PDRPFM01` amortized neural policy, or `MttNodeLock` refinement from `base_gto`),
    //   activate OMWU (`z_0 = ln((1 - eps) * sigma^(0) + eps * explore)`) for `5x–10x` faster
    //   convergence with zero initialization shock.
    // - When a fallback nearest-neighbor blueprint is too far (`!has_any_locked_seat && exp0_pct > 0.65%`),
    //   automatically fall back to cold-start DCFR+ so a distant prior NEVER slows convergence!
    let mut omwu_active = false;
    let mut omwu_eta = 2.5f64;
    let mut omwu_node_scale: Vec<f64> = Vec::new();
    let mut omwu_last_adv: Vec<Vec<f64>> = Vec::new();
    if let Some(ws) = warm_start.filter(|_| ws_matched_nodes > 0 && !is_flat_payouts) {
        // Pass 0 under `sigma^(0)` for exact `exp0_pct`, scale-invariant step calibration & `opp_mass_acc`!
        for s in 0..n {
            reaches[0][s].fill(1.0);
            masses[0][s] = 1.0;
        }
        for nid in 0..n_nodes {
            if let MttNodeKind::Decision {
                seat,
                ref children,
                ..
            } = nodes[nid].kind
            {
                let strat = match &locked_by_nid[nid] {
                    Some(lk) => lk,
                    None => prior_by_nid[nid].as_ref().unwrap(),
                };
                for (a, &cid) in children.iter().enumerate() {
                    for s in 0..n {
                        if s == seat {
                            let mut m = 0.0f64;
                            for c in 0..NUM_CLASSES_169 {
                                let rc = reaches[nid][seat][c] * strat[a][c];
                                reaches[cid][seat][c] = rc;
                                m += class_prob[c] * rc;
                            }
                            masses[cid][seat] = m;
                        } else {
                            reaches[cid][s] = reaches[nid][s];
                            masses[cid][s] = masses[nid][s];
                        }
                    }
                }
            }
        }
        eval_mtt_terminals(
            &nodes, &reaches, &masses, eq_table, pvn, pvn_3w, &u_floor, &mut vals,
        );
        let mut br0 = vals.clone();
        for nid in (0..n_nodes).rev() {
            if let MttNodeKind::Decision {
                seat,
                ref children,
                ..
            } = nodes[nid].kind
            {
                let children_ids: Vec<usize> = children.clone();
                let strat = match &locked_by_nid[nid] {
                    Some(lk) => lk,
                    None => prior_by_nid[nid].as_ref().unwrap(),
                };
                for s in 0..n {
                    vals[nid][s].fill(0.0);
                    br0[nid][s].fill(if s == seat { f64::NEG_INFINITY } else { 0.0 });
                }
                for (a, &cid) in children_ids.iter().enumerate() {
                    for s in 0..n {
                        if s == seat {
                            for c in 0..NUM_CLASSES_169 {
                                vals[nid][seat][c] += strat[a][c] * vals[cid][seat][c];
                                if br0[cid][seat][c] > br0[nid][seat][c] {
                                    br0[nid][seat][c] = br0[cid][seat][c];
                                }
                            }
                        } else {
                            for c in 0..NUM_CLASSES_169 {
                                vals[nid][s][c] += vals[cid][s][c];
                                br0[nid][s][c] += br0[cid][s][c];
                            }
                        }
                    }
                }
            }
        }
        let mut exp0_pct = 0.0f64;
        for s in 0..n {
            if seat_has_lock[s] {
                continue;
            }
            let mut d_eq = 0.0f64;
            let mut d_br = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                d_eq += class_prob[c] * vals[0][s][c];
                d_br += class_prob[c] * br0[0][s][c];
            }
            exp0_pct += ((d_br - d_eq).max(0.0) / pool) * 100.0;
        }

        // Scale the OMWU local-basin threshold with active seat count `n` (since `exp0_pct` sums
        // per-seat best-response gaps across all `n` players: 0.45%/seat = 0.90% HU, 2.70% 6-max).
        // Also honor explicit 1-iteration zero-shot policy evaluation (`iters == 1`) directly.
        let basin_limit = if has_any_locked_seat {
            (0.60 * (n as f64)).max(1.20)
        } else {
            (0.45 * (n as f64)).max(0.50)
        };
        if iters == 1 || exp0_pct <= basin_limit {
            omwu_active = true;
            omwu_eta = ws.omwu_eta;
            omwu_node_scale = vec![(pool / n.max(1) as f64).max(1e-18); n_nodes];
            omwu_last_adv = nodes
                .iter()
                .map(|nd| vec![0.0f64; nd.regrets.len()])
                .collect();
            let eps = if has_any_locked_seat {
                ws.explore_mix.max(0.025)
            } else {
                ws.explore_mix
            };
            for nid in 0..n_nodes {
                if locked_by_nid[nid].is_some() {
                    continue;
                }
                if let MttNodeKind::Decision {
                    seat,
                    ref children,
                    ..
                } = nodes[nid].kind
                {
                    let children_ids: Vec<usize> = children.clone();
                    let n_acts = children_ids.len();
                    let strat = prior_by_nid[nid].as_ref().unwrap();
                    let mut opp_mass = 1.0f64;
                    for j in 0..n {
                        if j != seat {
                            opp_mass *= masses[nid][j];
                        }
                    }
                    opp_mass_acc[nid] = (opp_mass, 1.0);
                    let inv_opp = if opp_mass > 1e-15 { 1.0 / opp_mass } else { 0.0 };
                    let mut max_span = 0.0f64;
                    for c in 0..NUM_CLASSES_169 {
                        let mut v_max = f64::NEG_INFINITY;
                        let mut v_min = f64::INFINITY;
                        for &cid in &children_ids {
                            let vc = vals[cid][seat][c] * inv_opp;
                            if vc > v_max {
                                v_max = vc;
                            }
                            if vc < v_min {
                                v_min = vc;
                            }
                        }
                        max_span = max_span.max((v_max - v_min).max(0.0));
                    }
                    omwu_node_scale[nid] =
                        max_span.max(0.02 * pool / n.max(1) as f64).max(1e-18);

                    let exp_pr = explore_prior_by_nid[nid].as_ref().unwrap();
                    let node_mut = &mut nodes[nid];
                    for c in 0..NUM_CLASSES_169 {
                        let mut z_max = f64::NEG_INFINITY;
                        for a in 0..n_acts {
                            let p = ((1.0 - eps) * strat[a][c] + eps * exp_pr[a][c]).max(1e-6);
                            let z = p.ln();
                            node_mut.regrets[a * NUM_CLASSES_169 + c] = z;
                            if z > z_max {
                                z_max = z;
                            }
                        }
                        for a in 0..n_acts {
                            node_mut.regrets[a * NUM_CLASSES_169 + c] -= z_max;
                        }
                    }
                }
            }
        }
    }

    // Closure evaluating the current average strategy, exact per-player Best-Response, and
    // NashConv (`% of prize pool`). Reuses `reaches`, `masses`, `vals` in place so a converging
    // periodic check avoids a duplicate final pass.
    let eval_avg_and_nashconv = |nodes: &[MttTreeNode],
                                 reaches: &mut [Vec<[f64; NUM_CLASSES_169]>],
                                 masses: &mut [Vec<f64>],
                                 vals: &mut [Vec<[f64; NUM_CLASSES_169]>]| {
        for s in 0..n {
            reaches[0][s].fill(1.0);
            masses[0][s] = 1.0;
        }
        let mut avg_strats: Vec<Option<Vec<[f64; NUM_CLASSES_169]>>> = vec![None; n_nodes];
        for nid in 0..n_nodes {
            if let MttNodeKind::Decision {
                seat,
                ref children,
                ..
            } = nodes[nid].kind
            {
                let n_acts = children.len();
                let strat = match &locked_by_nid[nid] {
                    Some(lk) => lk.clone(),
                    None => average_multi_strat(&nodes[nid].strat_sum, n_acts),
                };
                for (a, &cid) in children.iter().enumerate() {
                    for s in 0..n {
                        if s == seat {
                            let mut m = 0.0f64;
                            for c in 0..NUM_CLASSES_169 {
                                let rc = reaches[nid][seat][c] * strat[a][c];
                                reaches[cid][seat][c] = rc;
                                m += class_prob[c] * rc;
                            }
                            masses[cid][seat] = m;
                        } else {
                            reaches[cid][s] = reaches[nid][s];
                            masses[cid][s] = masses[nid][s];
                        }
                    }
                }
                avg_strats[nid] = Some(strat);
            }
        }

        eval_mtt_terminals(
            nodes, reaches, masses, eq_table, pvn, pvn_3w, &u_floor, vals,
        );

        let mut br_vals = vals.to_vec();
        for nid in (0..n_nodes).rev() {
            if let MttNodeKind::Decision {
                seat,
                ref children,
                ..
            } = nodes[nid].kind
            {
                let strat = avg_strats[nid].as_ref().unwrap();
                for s in 0..n {
                    vals[nid][s].fill(0.0);
                    if s != seat {
                        br_vals[nid][s].fill(0.0);
                    } else {
                        br_vals[nid][seat].fill(f64::NEG_INFINITY);
                    }
                }
                for (a, &cid) in children.iter().enumerate() {
                    for s in 0..n {
                        if s == seat {
                            for c in 0..NUM_CLASSES_169 {
                                vals[nid][seat][c] += strat[a][c] * vals[cid][seat][c];
                                if br_vals[cid][seat][c] > br_vals[nid][seat][c] {
                                    br_vals[nid][seat][c] = br_vals[cid][seat][c];
                                }
                            }
                        } else {
                            for c in 0..NUM_CLASSES_169 {
                                vals[nid][s][c] += vals[cid][s][c];
                                br_vals[nid][s][c] += br_vals[cid][s][c];
                            }
                        }
                    }
                }
            }
        }

        let mut eq_ev = vec![0.0f64; n];
        let mut br_ev = vec![0.0f64; n];
        let mut exp_pct = vec![0.0f64; n];
        let mut unlocked_exp_pct = 0.0f64;
        for s in 0..n {
            let mut d_eq = 0.0f64;
            let mut d_br = 0.0f64;
            for c in 0..NUM_CLASSES_169 {
                d_eq += class_prob[c] * vals[0][s][c];
                d_br += class_prob[c] * br_vals[0][s][c];
            }
            eq_ev[s] = u_floor[s] + d_eq;
            br_ev[s] = u_floor[s] + d_br;
            exp_pct[s] = ((br_ev[s] - eq_ev[s]).max(0.0) / pool) * 100.0;
            if !seat_has_lock[s] {
                unlocked_exp_pct += exp_pct[s];
            }
        }
        let total_exploitability_pct: f64 = exp_pct.iter().sum();
        (
            avg_strats,
            br_vals,
            eq_ev,
            br_ev,
            exp_pct,
            total_exploitability_pct,
            unlocked_exp_pct,
        )
    };

    // When stopping on convergence (or OMWU warm-started), keep the exploration tremble phase short
    // and independent of the `max_iterations` safety cap so large caps don't delay convergence.
    let tremble_end = if let Some(ws) = warm_start.filter(|_| omwu_active) {
        (iters / 2).min(ws.tremble_iters)
    } else if stop.target_exploitability_pct.is_some() {
        (iters / 2).min(30)
    } else {
        iters / 2
    };
    let mut completed_iters = 0u32;
    let mut final_eval = None;

    for iter in 1..=iters {
        completed_iters = iter;
        let t = iter as f64;
        let w_pos = t.powf(alpha) / (t.powf(alpha) + 1.0);
        let w_avg = if omwu_active {
            (t / (t + 1.0)).powf(2.0)
        } else {
            (t / (t + 1.0)).powf(gamma)
        };
        // Decaying trembling-hand exploration floor on forward reaches (never added to `strat_sum`):
        // guarantees downstream defenders behind 3-bets/squeezes always receive realistic strong-biased
        // reach so they converge to realistic ~95% folds instead of freezing at 50%+ cold-4bet jams!
        let tremble = if iter <= tremble_end {
            0.03 / (1.0 + 0.12 * t)
        } else {
            0.0
        };

        // Top-down forward reach propagation (nodes are in pre-order: parent < child!).
        for s in 0..n {
            reaches[0][s].fill(1.0);
            masses[0][s] = 1.0;
        }
        let mut iter_strats: Vec<Option<Vec<[f64; NUM_CLASSES_169]>>> = vec![None; n_nodes];
        for nid in 0..n_nodes {
            if let MttNodeKind::Decision {
                seat,
                ref children,
                ..
            } = nodes[nid].kind
            {
                let n_acts = children.len();
                let is_locked = locked_by_nid[nid].is_some();
                let explore_prior = explore_prior_by_nid[nid].as_ref().unwrap();
                let prior = if omwu_active {
                    prior_by_nid[nid].as_ref().unwrap()
                } else {
                    explore_prior
                };
                let strat = match &locked_by_nid[nid] {
                    Some(lk) => lk.clone(),
                    None if omwu_active => {
                        let z_vec = &nodes[nid].regrets;
                        let last_adv = &omwu_last_adv[nid];
                        let mut probs = vec![[0.0f64; NUM_CLASSES_169]; n_acts];
                        for c in 0..NUM_CLASSES_169 {
                            let mut m = f64::NEG_INFINITY;
                            for a in 0..n_acts {
                                let idx = a * NUM_CLASSES_169 + c;
                                let v = z_vec[idx] + last_adv[idx];
                                if v > m {
                                    m = v;
                                }
                            }
                            let mut sum = 0.0f64;
                            for a in 0..n_acts {
                                let idx = a * NUM_CLASSES_169 + c;
                                let e = (z_vec[idx] + last_adv[idx] - m).clamp(-40.0, 0.0).exp();
                                probs[a][c] = e;
                                sum += e;
                            }
                            let inv = 1.0 / sum.max(1e-18);
                            for a in 0..n_acts {
                                probs[a][c] *= inv;
                            }
                        }
                        probs
                    }
                    None => {
                        let regrets = &nodes[nid].regrets;
                        let mut probs = prior.clone();
                        for c in 0..NUM_CLASSES_169 {
                            let mut s = 0.0f64;
                            for a in 0..n_acts {
                                s += regrets[a * NUM_CLASSES_169 + c].max(0.0);
                            }
                            if s > 0.0 {
                                let inv = 1.0 / s;
                                for a in 0..n_acts {
                                    probs[a][c] = regrets[a * NUM_CLASSES_169 + c].max(0.0) * inv;
                                }
                            }
                        }
                        probs
                    }
                };
                let tr = if is_locked { 0.0 } else { tremble };
                for (a, &cid) in children.iter().enumerate() {
                    for s in 0..n {
                        if s == seat {
                            let mut m = 0.0f64;
                            for c in 0..NUM_CLASSES_169 {
                                let p_prop = if tr > 0.0 {
                                    (1.0 - tr) * strat[a][c] + tr * explore_prior[a][c]
                                } else {
                                    strat[a][c]
                                };
                                let rc = reaches[nid][seat][c] * p_prop;
                                reaches[cid][seat][c] = rc;
                                m += class_prob[c] * rc;
                            }
                            masses[cid][seat] = m;
                        } else {
                            reaches[cid][s] = reaches[nid][s];
                            masses[cid][s] = masses[nid][s];
                        }
                    }
                }
                iter_strats[nid] = Some(strat);
            }
        }

        // Evaluate all terminals (Fold / 2-way AllIn / 3-way AllIn / HU Flop PDRPFVN2!)
        eval_mtt_terminals(
        &nodes, &reaches, &masses, eq_table, pvn, pvn_3w, &u_floor, &mut vals,
    );

        // Bottom-up counterfactual value backup + conditional-reach-normalized DCFR+ update.
        for nid in (0..n_nodes).rev() {
            if let MttNodeKind::Decision {
                seat,
                ref children,
                ..
            } = nodes[nid].kind
            {
                let children_ids: Vec<usize> = children.clone();
                let n_acts = children_ids.len();
                let strat = iter_strats[nid].as_ref().unwrap();
                for s in 0..n {
                    vals[nid][s].fill(0.0);
                }
                for (a, &cid) in children_ids.iter().enumerate() {
                    for s in 0..n {
                        if s == seat {
                            for c in 0..NUM_CLASSES_169 {
                                vals[nid][seat][c] += strat[a][c] * vals[cid][seat][c];
                            }
                        } else {
                            for c in 0..NUM_CLASSES_169 {
                                vals[nid][s][c] += vals[cid][s][c];
                            }
                        }
                    }
                }
                // Skip regret & average-strategy updates on locked nodes!
                if locked_by_nid[nid].is_some() {
                    continue;
                }
                // Normalize local instantaneous regret by scalar opponent reach mass `prod_{j!=seat} m[j]`
                // so deep/low-reach subtrees learn in constant conditional-EV units and cannot get frozen
                // by stale regret accumulated when upstream opponent reach was 100x larger.
                let mut opp_mass = 1.0f64;
                for j in 0..n {
                    if j != seat {
                        opp_mass *= masses[nid][j];
                    }
                }
                // Normalize by a DCFR-discounted running mean of the opponent mass, NOT by this
                // iteration's `opp_mass`. Dividing each iteration's regret by its own instantaneous
                // `opp_mass` weights iterations by `1 / pi_-i` instead of `pi_-i`: iterations where
                // opponents rarely reach this node get amplified, so the regrets (and the current
                // strategy) oscillate from iteration to iteration and the average strategy keeps
                // junk hands (e.g. CO 3-betting / cold-calling 72o in a UTG-open pot). A smoothed
                // scalar keeps the same overall scale for the shared regret tables while preserving
                // the correct relative weighting between iterations. The memory is kept short
                // (decay <= OPP_MASS_SMOOTH_MAX_DECAY, ~2 iterations) so it damps the
                // iteration-to-iteration swings without lagging behind genuine reach trends
                // (a long DCFR-length memory starved shrinking off-path 3-bet nodes).
                let acc = &mut opp_mass_acc[nid];
                let decay = w_avg.min(OPP_MASS_SMOOTH_MAX_DECAY);
                acc.0 = acc.0 * decay + opp_mass;
                acc.1 = acc.1 * decay + 1.0;
                let smooth_mass = acc.0 / acc.1;
                let inv_opp = if smooth_mass > 1e-15 {
                    1.0 / smooth_mass
                } else {
                    0.0
                };
                // Update regrets (DCFR+) or log-potentials (warm-start OMWU) and reach-weighted
                // average strategy for `seat`.
                let node_mut = &mut nodes[nid];
                if omwu_active {
                    let eta_scaled = omwu_eta / omwu_node_scale[nid];
                    let last_adv = &mut omwu_last_adv[nid];
                    for c in 0..NUM_CLASSES_169 {
                        let mut z_max = f64::NEG_INFINITY;
                        for a in 0..n_acts {
                            let cid = children_ids[a];
                            let idx = a * NUM_CLASSES_169 + c;
                            let adv = ((vals[cid][seat][c] - vals[nid][seat][c]) * inv_opp * eta_scaled)
                                .clamp(-4.0, 4.0);
                            let z_new = (node_mut.regrets[idx] + adv).max(-20.0);
                            node_mut.regrets[idx] = z_new;
                            last_adv[idx] = adv;
                            if z_new > z_max {
                                z_max = z_new;
                            }
                            node_mut.strat_sum[idx] = node_mut.strat_sum[idx] * w_avg
                                + reaches[nid][seat][c] * strat[a][c];
                        }
                        for a in 0..n_acts {
                            let idx = a * NUM_CLASSES_169 + c;
                            node_mut.regrets[idx] = (node_mut.regrets[idx] - z_max).max(-20.0);
                        }
                    }
                } else {
                    for a in 0..n_acts {
                        let cid = children_ids[a];
                        let off = a * NUM_CLASSES_169;
                        for c in 0..NUM_CLASSES_169 {
                            let inst = (vals[cid][seat][c] - vals[nid][seat][c]) * inv_opp;
                            let prev_r = node_mut.regrets[off + c];
                            let disc_r = if prev_r > 0.0 { prev_r * w_pos } else { 0.0 };
                            node_mut.regrets[off + c] = (disc_r + inst).max(0.0);

                            node_mut.strat_sum[off + c] = node_mut.strat_sum[off + c] * w_avg
                                + reaches[nid][seat][c] * strat[a][c];
                        }
                    }
                }
            }
        }

        if iter >= min_iters {
            if let Some(limit) = stop.max_elapsed {
                if t0.elapsed() >= limit {
                    break;
                }
            }
            if let Some(target) = stop.target_exploitability_pct {
                if has_any_unlocked_seat
                    && stop.check_interval > 0
                    && iter % stop.check_interval == 0
                    && iter < iters
                {
                    let res = eval_avg_and_nashconv(&nodes, &mut reaches, &mut masses, &mut vals);
                    if res.6 <= target {
                        final_eval = Some(res);
                        break;
                    }
                }
            }
        }
    }

    // Final forward pass with average strategies to compute equilibrium EVs, reaches & exact NashConv!
    let (avg_strats, _br_vals, eq_ev, br_ev, exp_pct, total_exploitability_pct, _) = final_eval
        .unwrap_or_else(|| eval_avg_and_nashconv(&nodes, &mut reaches, &mut masses, &mut vals));

    let seat_names = spot.seat_names();
    let starting_equities = spot.eval_equities(
        &spot.stacks.iter().map(|&x| x as f64).collect::<Vec<_>>(),
    )?;

    // Compute exact per-node/per-seat/per-class fold-all and preflop-bust counterfactual weights
    // in two fast passes (parallel over non-zero-reach terminals + linear bottom-up backup).
    let compute_opp_prob_at = |nid: usize, seat: usize| -> [f64; NUM_CLASSES_169] {
        let m_node = &masses[nid];
        for j in 0..n {
            if j != seat && m_node[j] <= 1e-18 {
                return [0.0f64; NUM_CLASSES_169];
            }
        }
        let r_node = &reaches[nid];
        if n == 3 {
            let mut others = [0usize; 2];
            let mut oi = 0usize;
            for j in 0..3 {
                if j != seat {
                    others[oi] = j;
                    oi += 1;
                }
            }
            eval_2opp_joint_prob_52(&r_node[others[0]], &r_node[others[1]])
        } else {
            let mut out = [1.0f64; NUM_CLASSES_169];
            for j in 0..n {
                if j == seat {
                    continue;
                }
                let rj = &r_node[j];
                // Unacted seats have uniform reach 1.0 -> exact conditional mass is identically 1.0.
                if (m_node[j] - 1.0).abs() <= 1e-12 && rj.iter().all(|&x| (x - 1.0).abs() <= 1e-12)
                {
                    continue;
                }
                for a in 0..NUM_CLASSES_169 {
                    let row = a * NUM_CLASSES_169;
                    let inv_1225_wa = 1.0 / (1225.0 * class169_combo_count(a) as f64);
                    let mut mj = 0.0f64;
                    for b in 0..NUM_CLASSES_169 {
                        let rb = rj[b];
                        if rb > 0.0 {
                            mj += eq_table.pair_weight[row + b] as f64 * rb;
                        }
                    }
                    out[a] *= mj * inv_1225_wa;
                }
            }
            out
        }
    };

    let mut fold_win_cf = vec![vec![[0.0f64; NUM_CLASSES_169]; n]; n_nodes];
    let mut bust_cf = vec![vec![[0.0f64; NUM_CLASSES_169]; n]; n_nodes];
    let mut val_sq_cf = vec![vec![[0.0f64; NUM_CLASSES_169]; n]; n_nodes];

    // Phase A: Parallel evaluation of terminal nodes (skipping zero-reach branches).
    fold_win_cf
        .par_iter_mut()
        .zip(bust_cf.par_iter_mut())
        .zip(val_sq_cf.par_iter_mut())
        .enumerate()
        .for_each(|(nid, ((fw_node, bs_node), sq_node))| match &nodes[nid].kind {
            MttNodeKind::Decision { .. } | MttNodeKind::Flop3Pending { .. } => {}
            MttNodeKind::HuFlop(_) | MttNodeKind::Flop3(_) => {
                // Lower-bound leaf second moment from conditional leaf mean `vals[nid][s][c] / op`.
                for s in 0..n {
                    let opp_s = compute_opp_prob_at(nid, s);
                    for c in 0..NUM_CLASSES_169 {
                        let op = opp_s[c];
                        if op > 1e-18 {
                            let d = vals[nid][s][c] / op;
                            sq_node[s][c] = op * d * d;
                        }
                    }
                }
            }
            MttNodeKind::Deterministic { winner, u, .. } => {
                let opp_w = compute_opp_prob_at(nid, *winner);
                fw_node[*winner] = opp_w;
                for s in 0..n {
                    let opp_s = if s == *winner {
                        opp_w
                    } else {
                        compute_opp_prob_at(nid, s)
                    };
                    let u2 = u[s] * u[s];
                    for c in 0..NUM_CLASSES_169 {
                        sq_node[s][c] = opp_s[c] * u2;
                    }
                }
            }
            MttNodeKind::AllIn2 {
                p0,
                p1,
                u_p0_wins,
                u_p1_wins,
                u_tie,
                p0_busts_on_lose,
                p1_busts_on_lose,
                ..
            } => {
                let (p0, p1) = (*p0, *p1);
                let n_zero = (0..n).filter(|&k| masses[nid][k] <= 1e-18).count();
                if n_zero >= 2 {
                    return;
                }
                let mut rest_active = 1.0f64;
                for k in 0..n {
                    if k != p0 && k != p1 {
                        rest_active *= masses[nid][k];
                    }
                }
                let r0 = &reaches[nid][p0];
                let r1 = &reaches[nid][p1];
                if rest_active > 1e-18 && masses[nid][p1] > 1e-18 {
                    let u0_w2 = u_p0_wins[p0] * u_p0_wins[p0];
                    let u0_l2 = u_p1_wins[p0] * u_p1_wins[p0];
                    let u0_t2 = u_tie[p0] * u_tie[p0];
                    for a in 0..NUM_CLASSES_169 {
                        let row = a * NUM_CLASSES_169;
                        let inv = rest_active / (1225.0 * class169_combo_count(a) as f64);
                        let mut acc_bust = 0.0f64;
                        let mut acc_sq = 0.0f64;
                        for b in 0..NUM_CLASSES_169 {
                            let rb = r1[b];
                            if rb > 0.0 {
                                let pw = eq_table.pair_weight[row + b] as f64 * rb;
                                let (eq_a, tp_a) = exact_antisym_eq_tp(eq_table, a, b);
                                let p_win = (eq_a - 0.5 * tp_a).clamp(0.0, 1.0);
                                let p_lose = (1.0 - eq_a - 0.5 * tp_a).clamp(0.0, 1.0);
                                let p_tie = tp_a.clamp(0.0, 1.0);
                                if *p0_busts_on_lose {
                                    acc_bust += pw * p_lose;
                                }
                                acc_sq += pw * (p_win * u0_w2 + p_lose * u0_l2 + p_tie * u0_t2);
                            }
                        }
                        if *p0_busts_on_lose {
                            bs_node[p0][a] = acc_bust * inv;
                        }
                        sq_node[p0][a] = acc_sq * inv;
                    }
                }
                if rest_active > 1e-18 && masses[nid][p0] > 1e-18 {
                    let u1_w2 = u_p1_wins[p1] * u_p1_wins[p1];
                    let u1_l2 = u_p0_wins[p1] * u_p0_wins[p1];
                    let u1_t2 = u_tie[p1] * u_tie[p1];
                    for b in 0..NUM_CLASSES_169 {
                        let row = b * NUM_CLASSES_169;
                        let inv = rest_active / (1225.0 * class169_combo_count(b) as f64);
                        let mut acc_bust = 0.0f64;
                        let mut acc_sq = 0.0f64;
                        for a in 0..NUM_CLASSES_169 {
                            let ra = r0[a];
                            if ra > 0.0 {
                                let pw = eq_table.pair_weight[row + a] as f64 * ra;
                                let (eq_b, tp_b) = exact_antisym_eq_tp(eq_table, b, a);
                                let p_win = (eq_b - 0.5 * tp_b).clamp(0.0, 1.0);
                                let p_lose = (1.0 - eq_b - 0.5 * tp_b).clamp(0.0, 1.0);
                                let p_tie = tp_b.clamp(0.0, 1.0);
                                if *p1_busts_on_lose {
                                    acc_bust += pw * p_lose;
                                }
                                acc_sq += pw * (p_win * u1_w2 + p_lose * u1_l2 + p_tie * u1_t2);
                            }
                        }
                        if *p1_busts_on_lose {
                            bs_node[p1][b] = acc_bust * inv;
                        }
                        sq_node[p1][b] = acc_sq * inv;
                    }
                }
                if n > 2 && masses[nid][p0] > 1e-18 && masses[nid][p1] > 1e-18 {
                    for s in 0..n {
                        if s == p0 || s == p1 {
                            continue;
                        }
                        let mut rest_s = 1.0f64;
                        for k in 0..n {
                            if k != p0 && k != p1 && k != s {
                                rest_s *= masses[nid][k];
                            }
                        }
                        if rest_s <= 1e-18 {
                            continue;
                        }
                        let byst_sq = eval_allin2_bystander_exact(
                            r0,
                            r1,
                            eq_table,
                            u_p0_wins[s] * u_p0_wins[s],
                            u_p1_wins[s] * u_p1_wins[s],
                            u_tie[s] * u_tie[s],
                        );
                        for c in 0..NUM_CLASSES_169 {
                            sq_node[s][c] = rest_s * byst_sq[c];
                        }
                    }
                }
            }
            MttNodeKind::AllIn3 {
                p0,
                p1,
                p2,
                u_outcomes,
                busts_by_outcome,
                ..
            } => {
                let n_zero = (0..n).filter(|&k| masses[nid][k] <= 1e-18).count();
                if n_zero >= 2 {
                    return;
                }
                let seats3 = [*p0, *p1, *p2];
                let mut rest_active = 1.0f64;
                for k in 0..n {
                    if k != *p0 && k != *p1 && k != *p2 {
                        rest_active *= masses[nid][k];
                    }
                }
                let u_bust: Vec<Vec<f64>> = busts_by_outcome
                    .iter()
                    .map(|b| {
                        let mut v = vec![0.0f64; n];
                        for idx in 0..3 {
                            if b[idx] {
                                v[seats3[idx]] = 1.0;
                            }
                        }
                        v
                    })
                    .collect();
                let u_sq: Vec<Vec<f64>> = u_outcomes
                    .iter()
                    .map(|uo| uo.iter().map(|&x| x * x).collect())
                    .collect();
                let (cfv_bust, _) = eval_3way_showdown_exact(
                    &reaches[nid][*p0],
                    &reaches[nid][*p1],
                    &reaches[nid][*p2],
                    &u_bust,
                    *p0,
                    *p1,
                    *p2,
                );
                let (cfv_sq, byst_sq) = eval_3way_showdown_exact(
                    &reaches[nid][*p0],
                    &reaches[nid][*p1],
                    &reaches[nid][*p2],
                    &u_sq,
                    *p0,
                    *p1,
                    *p2,
                );
                if rest_active > 1e-18 {
                    for idx in 0..3 {
                        for c in 0..NUM_CLASSES_169 {
                            bs_node[seats3[idx]][c] = rest_active * cfv_bust[idx][c];
                            sq_node[seats3[idx]][c] = rest_active * cfv_sq[idx][c];
                        }
                    }
                }
                if n > 3 && masses[nid][*p0] > 1e-18 && masses[nid][*p1] > 1e-18 && masses[nid][*p2] > 1e-18 {
                    for s in 0..n {
                        if s == *p0 || s == *p1 || s == *p2 {
                            continue;
                        }
                        let mut rest_s = 1.0f64;
                        for k in 0..n {
                            if k != *p0 && k != *p1 && k != *p2 && k != s {
                                rest_s *= masses[nid][k];
                            }
                        }
                        if rest_s <= 1e-18 {
                            continue;
                        }
                        for c in 0..NUM_CLASSES_169 {
                            sq_node[s][c] = rest_s * byst_sq[s];
                        }
                    }
                }
            }
        });

    // Phase B: Fast linear bottom-up backup through decision nodes.
    for nid in (0..n_nodes).rev() {
        if let MttNodeKind::Decision { seat, children, .. } = &nodes[nid].kind {
            let strat = avg_strats[nid].as_ref().unwrap();
            for (a, &cid) in children.iter().enumerate() {
                for s in 0..n {
                    if s == *seat {
                        for c in 0..NUM_CLASSES_169 {
                            fold_win_cf[nid][s][c] += strat[a][c] * fold_win_cf[cid][s][c];
                            bust_cf[nid][s][c] += strat[a][c] * bust_cf[cid][s][c];
                            val_sq_cf[nid][s][c] += strat[a][c] * val_sq_cf[cid][s][c];
                        }
                    } else {
                        for c in 0..NUM_CLASSES_169 {
                            fold_win_cf[nid][s][c] += fold_win_cf[cid][s][c];
                            bust_cf[nid][s][c] += bust_cf[cid][s][c];
                            val_sq_cf[nid][s][c] += val_sq_cf[cid][s][c];
                        }
                    }
                }
            }
        }
    }

    // Phase C: Parallel extraction of per-decision conditional EVs, std-devs, and outcome summaries.
    let decision_nids: Vec<usize> = nodes
        .iter()
        .enumerate()
        .filter_map(|(nid, nd)| matches!(nd.kind, MttNodeKind::Decision { .. }).then_some(nid))
        .collect();
    let decisions: Vec<MttDecisionSummary> = decision_nids
        .par_iter()
        .map(|&nid| {
            let node = &nodes[nid];
            let mut reach_prob = 1.0f64;
            for s in 0..n {
                reach_prob *= masses[nid][s];
            }
            let MttNodeKind::Decision {
                seat,
                actions,
                children,
            } = &node.kind
            else {
                unreachable!();
            };
            let strat = avg_strats[nid].as_ref().unwrap();
            let n_acts = actions.len();
            let mut action_freqs = vec![0.0f64; n_acts];
            let mut action_probs = vec![0.0f32; n_acts * NUM_CLASSES_169];
            let mut action_ev_169 = vec![0.0f64; n_acts * NUM_CLASSES_169];
            let mut action_ev_std_169 = vec![0.0f32; n_acts * NUM_CLASSES_169];
            let mut action_fold_all_prob_169 = vec![0.0f32; n_acts * NUM_CLASSES_169];
            let mut action_bust_prob_169 = vec![0.0f32; n_acts * NUM_CLASSES_169];
            let r_seat = &reaches[nid][*seat];
            let mut seat_reach_169 = [0.0f32; NUM_CLASSES_169];
            for c in 0..NUM_CLASSES_169 {
                seat_reach_169[c] = r_seat[c] as f32;
            }
            let m_seat = masses[nid][*seat].max(1e-18);
            let opp_prob = compute_opp_prob_at(nid, *seat);
            for a in 0..n_acts {
                let cid = children[a];
                let mut num = 0.0f64;
                let off = a * NUM_CLASSES_169;
                for c in 0..NUM_CLASSES_169 {
                    let p = strat[a][c];
                    action_probs[off + c] = p as f32;
                    num += class_prob[c] * r_seat[c] * p;
                    let op = opp_prob[c];
                    if op > 1e-18 {
                        let d_ev = vals[cid][*seat][c] / op;
                        let d_sq = val_sq_cf[cid][*seat][c] / op;
                        action_ev_169[off + c] = u_floor[*seat] + d_ev;
                        action_ev_std_169[off + c] = (d_sq - d_ev * d_ev).max(0.0).sqrt() as f32;
                        action_fold_all_prob_169[off + c] =
                            (fold_win_cf[cid][*seat][c] / op).clamp(0.0, 1.0) as f32;
                        action_bust_prob_169[off + c] =
                            (bust_cf[cid][*seat][c] / op).clamp(0.0, 1.0) as f32;
                    } else {
                        action_ev_169[off + c] = u_floor[*seat];
                    }
                }
                action_freqs[a] = num / m_seat;
            }
            MttDecisionSummary {
                key: node.key.clone(),
                seat: *seat,
                seat_name: seat_names[*seat].clone(),
                actions: actions.clone(),
                action_freqs,
                action_probs,
                action_ev_169,
                action_ev_std_169,
                action_fold_all_prob_169,
                action_bust_prob_169,
                seat_reach_169,
                reach_prob,
            }
        })
        .collect();
    let mut by_key = HashMap::with_capacity(decisions.len());
    for (idx, dec) in decisions.iter().enumerate() {
        by_key.insert(dec.key.clone(), idx);
    }

    let mut flop_leaves = Vec::new();
    let mut flop3_leaves = Vec::new();
    for (nid, node) in nodes.iter().enumerate() {
        let mut reach_prob = 1.0f64;
        for s in 0..n {
            reach_prob *= masses[nid][s];
        }
        match &node.kind {
            MttNodeKind::HuFlop(meta) => {
                let mut oop_r = [0.0f32; NUM_CLASSES_169];
                let mut ip_r = [0.0f32; NUM_CLASSES_169];
                if masses[nid][meta.oop] > 1e-18 {
                    let mo = masses[nid][meta.oop].max(1e-12);
                    for c in 0..NUM_CLASSES_169 {
                        oop_r[c] = (reaches[nid][meta.oop][c] / mo) as f32;
                    }
                }
                if masses[nid][meta.ip] > 1e-18 {
                    let mi = masses[nid][meta.ip].max(1e-12);
                    for c in 0..NUM_CLASSES_169 {
                        ip_r[c] = (reaches[nid][meta.ip][c] / mi) as f32;
                    }
                }
                // Directly observe the ACTUAL per-seat CFR backup values `vals[nid][s]` written by
                // `eval_mtt_terminals` (ZERO recomputation of `pvn` or `allocate_hu_leaf_bystander_utilities`),
                // making Gate G6 a strictly independent audit of the live CFR backup!
                let any_zero_seat = masses[nid].iter().any(|&m| m <= 1e-18);
                let (leaf_mean_uo, leaf_mean_ui, leaf_bystander_u) = if any_zero_seat || reach_prob <= 1e-18 {
                    (0.0, 0.0, vec![0.0f64; n])
                } else if n == 3 {
                    let sb = 3 - meta.oop - meta.ip;
                    let p_opp_o = eval_2opp_joint_prob_52(&reaches[nid][meta.ip], &reaches[nid][sb]);
                    let p_opp_i = eval_2opp_joint_prob_52(&reaches[nid][meta.oop], &reaches[nid][sb]);
                    let p_opp_s = eval_2opp_joint_prob_52(&reaches[nid][meta.oop], &reaches[nid][meta.ip]);
                    let mut num_o = 0.0f64;
                    let mut den_o = 0.0f64;
                    let mut num_i = 0.0f64;
                    let mut den_i = 0.0f64;
                    let mut num_s = 0.0f64;
                    let mut den_s = 0.0f64;
                    for c in 0..NUM_CLASSES_169 {
                        let ro = class_prob[c] * reaches[nid][meta.oop][c];
                        let ri = class_prob[c] * reaches[nid][meta.ip][c];
                        let rs = class_prob[c] * reaches[nid][sb][c];
                        num_o += ro * vals[nid][meta.oop][c];
                        den_o += ro * p_opp_o[c];
                        num_i += ri * vals[nid][meta.ip][c];
                        den_i += ri * p_opp_i[c];
                        num_s += rs * vals[nid][sb][c];
                        den_s += rs * p_opp_s[c];
                    }
                    let mut by_u = vec![0.0f64; 3];
                    by_u[sb] = if den_s > 1e-18 {
                        u_floor[sb] + num_s / den_s
                    } else {
                        0.0
                    };
                    (
                        if den_o > 1e-18 {
                            u_floor[meta.oop] + num_o / den_o
                        } else {
                            0.0
                        },
                        if den_i > 1e-18 {
                            u_floor[meta.ip] + num_i / den_i
                        } else {
                            0.0
                        },
                        by_u,
                    )
                } else {
                    let mut m_excl = vec![[0.0f64; NUM_CLASSES_169]; n];
                    for s in 0..n {
                        let rs = &reaches[nid][s];
                        for a in 0..NUM_CLASSES_169 {
                            let row = a * NUM_CLASSES_169;
                            let inv_1225_wa = 1.0 / (1225.0 * class169_combo_count(a) as f64);
                            let mut acc = 0.0f64;
                            for b in 0..NUM_CLASSES_169 {
                                let rb = rs[b];
                                if rb > 0.0 {
                                    acc += eq_table.pair_weight[row + b] as f64 * rb;
                                }
                            }
                            m_excl[s][a] = acc * inv_1225_wa;
                        }
                    }
                    let mut sum_uo = 0.0f64;
                    let mut sum_wo = 0.0f64;
                    let mut sum_ui = 0.0f64;
                    let mut sum_wi = 0.0f64;
                    for c in 0..NUM_CLASSES_169 {
                        let mut reach_opp_o = 1.0f64;
                        let mut reach_opp_i = 1.0f64;
                        for j in 0..n {
                            if j != meta.oop {
                                reach_opp_o *= m_excl[j][c];
                            }
                            if j != meta.ip {
                                reach_opp_i *= m_excl[j][c];
                            }
                        }
                        if reach_opp_o > 1e-18 {
                            let u_c = u_floor[meta.oop] + vals[nid][meta.oop][c] / reach_opp_o;
                            let w_c = class_prob[c] * reaches[nid][meta.oop][c] * m_excl[meta.ip][c];
                            sum_uo += w_c * u_c;
                            sum_wo += w_c;
                        }
                        if reach_opp_i > 1e-18 {
                            let u_c = u_floor[meta.ip] + vals[nid][meta.ip][c] / reach_opp_i;
                            let w_c = class_prob[c] * reaches[nid][meta.ip][c] * m_excl[meta.oop][c];
                            sum_ui += w_c * u_c;
                            sum_wi += w_c;
                        }
                    }
                    let leaf_mean_uo = if sum_wo > 1e-18 { sum_uo / sum_wo } else { 0.0 };
                    let leaf_mean_ui = if sum_wi > 1e-18 { sum_ui / sum_wi } else { 0.0 };
                    let mut leaf_bystander_u = vec![0.0f64; n];
                    for s in 0..n {
                        if s == meta.oop || s == meta.ip {
                            continue;
                        }
                        let mut num = 0.0f64;
                        let mut den = 0.0f64;
                        for c in 0..NUM_CLASSES_169 {
                            let mut reach_s = 1.0f64;
                            for j in 0..n {
                                if j != s {
                                    reach_s *= m_excl[j][c];
                                }
                            }
                            if reach_s > 1e-18 {
                                let u_c = u_floor[s] + vals[nid][s][c] / reach_s;
                                let w_c = class_prob[c] * reaches[nid][s][c];
                                num += w_c * u_c;
                                den += w_c;
                            }
                        }
                        leaf_bystander_u[s] = if den > 1e-18 { num / den } else { 0.0 };
                    }
                    (leaf_mean_uo, leaf_mean_ui, leaf_bystander_u)
                };
                flop_leaves.push(MttReachedFlopLeaf {
                    key: node.key.clone(),
                    oop_seat: meta.oop,
                    ip_seat: meta.ip,
                    oop_name: seat_names[meta.oop].clone(),
                    ip_name: seat_names[meta.ip].clone(),
                    pot: meta.pot,
                    eff_stack: meta.eff_stack,
                    oop_stack: meta.oop_rem, // true unclamped postflop remaining stack for exact ICM/PKO!
                    ip_stack: meta.ip_rem,
                    can_donk: meta.can_donk,
                    reach_prob,
                    oop_range_169: oop_r,
                    ip_range_169: ip_r,
                    base_rem_stacks: meta.base_rem.clone(),
                    leaf_mean_uo,
                    leaf_mean_ui,
                    leaf_bystander_u,
                });
            }
            MttNodeKind::Flop3(meta) => {
                let mut ranges_169 = [[0.0f32; NUM_CLASSES_169]; 3];
                for k in 0..3 {
                    let pk = meta.seats[k];
                    if masses[nid][pk] > 1e-18 {
                        let mk = masses[nid][pk].max(1e-12);
                        for c in 0..NUM_CLASSES_169 {
                            ranges_169[k][c] = (reaches[nid][pk][c] / mk) as f32;
                        }
                    }
                }
                let any_zero_seat = masses[nid].iter().any(|&m| m <= 1e-18);
                let (leaf_mean_u, leaf_bystander_u) = if any_zero_seat || reach_prob <= 1e-18 {
                    ([0.0f64; 3], vec![0.0f64; n])
                } else {
                    let [p0, p1, p2] = meta.seats;
                    let p_opp = [
                        eval_2opp_joint_prob_52(&reaches[nid][p1], &reaches[nid][p2]),
                        eval_2opp_joint_prob_52(&reaches[nid][p0], &reaches[nid][p2]),
                        eval_2opp_joint_prob_52(&reaches[nid][p0], &reaches[nid][p1]),
                    ];
                    if n == 3 {
                        let mut mu = [0.0f64; 3];
                        for k in 0..3 {
                            let pk = meta.seats[k];
                            let mut num = 0.0f64;
                            let mut den = 0.0f64;
                            for c in 0..NUM_CLASSES_169 {
                                let rk = class_prob[c] * reaches[nid][pk][c];
                                num += rk * vals[nid][pk][c];
                                den += rk * p_opp[k][c];
                            }
                            mu[k] = if den > 1e-18 {
                                u_floor[pk] + num / den
                            } else {
                                0.0
                            };
                        }
                        (mu, vec![0.0f64; 3])
                    } else {
                        // Carbon's exact Gate `M5` direct-backup reconstruction on `N >= 4`:
                        // divide `vals[nid][s][c]` by outer factorized `prod_{j != s} m_excl[j][c]`
                        // to recover exact conditional `u_c`, then average active seats over the
                        // exact internal 3-seat joint measure `class_prob[c] * r[pk][c] * p_opp[k][c]`!
                        let mut m_excl = vec![[0.0f64; NUM_CLASSES_169]; n];
                        for s in 0..n {
                            let rs = &reaches[nid][s];
                            for a in 0..NUM_CLASSES_169 {
                                let row = a * NUM_CLASSES_169;
                                let inv_1225_wa = 1.0 / (1225.0 * class169_combo_count(a) as f64);
                                let mut acc = 0.0f64;
                                for b in 0..NUM_CLASSES_169 {
                                    let rb = rs[b];
                                    if rb > 0.0 {
                                        acc += eq_table.pair_weight[row + b] as f64 * rb;
                                    }
                                }
                                m_excl[s][a] = acc * inv_1225_wa;
                            }
                        }
                        let mut mu = [0.0f64; 3];
                        for k in 0..3 {
                            let pk = meta.seats[k];
                            let mut num = 0.0f64;
                            let mut den = 0.0f64;
                            for c in 0..NUM_CLASSES_169 {
                                let mut reach_opp = 1.0f64;
                                for j in 0..n {
                                    if j != pk {
                                        reach_opp *= m_excl[j][c];
                                    }
                                }
                                if reach_opp > 1e-18 {
                                    let u_c = u_floor[pk] + vals[nid][pk][c] / reach_opp;
                                    let w_c = class_prob[c] * reaches[nid][pk][c] * p_opp[k][c];
                                    num += w_c * u_c;
                                    den += w_c;
                                }
                            }
                            mu[k] = if den > 1e-18 { num / den } else { 0.0 };
                        }
                        let mut by_u = vec![0.0f64; n];
                        for s in 0..n {
                            if s == p0 || s == p1 || s == p2 {
                                continue;
                            }
                            let mut num = 0.0f64;
                            let mut den = 0.0f64;
                            for c in 0..NUM_CLASSES_169 {
                                let mut reach_s = 1.0f64;
                                for j in 0..n {
                                    if j != s {
                                        reach_s *= m_excl[j][c];
                                    }
                                }
                                if reach_s > 1e-18 {
                                    let u_c = u_floor[s] + vals[nid][s][c] / reach_s;
                                    let w_c = class_prob[c] * reaches[nid][s][c];
                                    num += w_c * u_c;
                                    den += w_c;
                                }
                            }
                            by_u[s] = if den > 1e-18 { num / den } else { 0.0 };
                        }
                        (mu, by_u)
                    }
                };
                flop3_leaves.push(MttReachedFlop3Leaf {
                    key: node.key.clone(),
                    seats: meta.seats,
                    seat_names: [
                        seat_names[meta.seats[0]].clone(),
                        seat_names[meta.seats[1]].clone(),
                        seat_names[meta.seats[2]].clone(),
                    ],
                    pot: meta.pot,
                    rem_stacks: meta.rem_stacks,
                    reach_prob,
                    ranges_169,
                    base_rem_stacks: meta.base_rem.clone(),
                    leaf_mean_u,
                    leaf_bystander_u,
                });
            }
            _ => {}
        }
    }

    Ok(MttPreflopSolution {
        spot,
        iterations: completed_iters,
        num_tree_nodes: n_nodes,
        num_decision_nodes: decisions.len(),
        num_hu_flop_leaves: flop_leaves.len(),
        num_flop3_leaves: flop3_leaves.len(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        seat_names,
        starting_equities,
        eq_ev,
        br_ev,
        exploitability_pct_of_pool: exp_pct,
        total_exploitability_pct,
        decisions,
        by_key,
        flop_leaves,
        flop3_leaves,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn six_max_mtt_preflop_converges_and_exhibits_position_widening_and_bubble_asymmetry() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let pvn_path = root.join("work/models/preflop_flop_avg_v4.pdrpfvn");
        if !pvn_path.exists() {
            return;
        }
        let pvn = PreflopFlopAvgNet::load_file(&pvn_path).unwrap();
        let eq_tbl = compute_preflop_equity_table(4_000, 2026_1228);

        // 1. 6-max 30BB ChipEV with 1BB BB-Ante: check tight UTG -> wide BTN positional widening!
        let spot_cev = MttPreflopSpot::new(
            vec![3_000; 6],
            50,
            100,
            0,
            100,
            vec![1.0],
        );
        let sol_cev = solve_mtt_preflop(spot_cev, &pvn, Some(&eq_tbl), 300).unwrap();
        println!("\n{}", sol_cev.format_summary());
        assert!(
            sol_cev.total_exploitability_pct < 0.05,
            "6-max 30BB ChipEV NashConv should be < 0.05% of pool, got {:.4}%",
            sol_cev.total_exploitability_pct
        );
        // Extract RFI (non-fold) frequencies: UTG("") < HJ("F") < CO("F-F") < BTN("F-F-F")
        let rfi = |sol: &MttPreflopSolution, key: &str| -> f64 {
            let dec = sol.decision(key).unwrap();
            let fold_f = dec
                .actions
                .iter()
                .zip(&dec.action_freqs)
                .find(|(a, _)| matches!(a, MttPreflopAction::Fold))
                .map(|(_, &f)| f)
                .unwrap_or(0.0);
            1.0 - fold_f
        };
        let utg_rfi = rfi(&sol_cev, "");
        let hj_rfi = rfi(&sol_cev, "F");
        let co_rfi = rfi(&sol_cev, "F-F");
        let btn_rfi = rfi(&sol_cev, "F-F-F");
        println!(
            "6-max 30BB+Ante RFI: UTG={:.1}% HJ={:.1}% CO={:.1}% BTN={:.1}%",
            100.0 * utg_rfi,
            100.0 * hj_rfi,
            100.0 * co_rfi,
            100.0 * btn_rfi
        );
        assert!(
            utg_rfi < co_rfi && co_rfi < btn_rfi && btn_rfi > 0.35,
            "Position widening violated: UTG={utg_rfi:.3} CO={co_rfi:.3} BTN={btn_rfi:.3}"
        );
        assert!(
            sol_cev.num_hu_flop_leaves >= 15,
            "Expected rich HU Flop leaves across positions, got {}",
            sol_cev.num_hu_flop_leaves
        );

        // 2. 4-max Bubble ICM + FGS-1: CL on BTN (50BB) vs Med on SB/BB (20BB) with 3BB Short at UTG!
        let spot_bub = MttPreflopSpot::new(
            vec![300, 5_000, 2_000, 2_000], // UTG=3BB short, BTN=50BB CL, SB=20BB Med, BB=20BB Med
            50,
            100,
            0,
            100,
            vec![0.50, 0.30, 0.20], // 3 paid -> strict bubble!
        )
        .with_fgs_depth(1);
        let sol_bub = solve_mtt_preflop(spot_bub, &pvn, Some(&eq_tbl), 180).unwrap();
        println!("\n{}", sol_bub.format_summary());
        assert!(
            sol_bub.total_exploitability_pct < 0.25,
            "4-max Bubble FGS-1 NashConv should be < 0.25% of pool, got {:.4}%",
            sol_bub.total_exploitability_pct
        );
        let btn_cl_rfi = rfi(&sol_bub, "F");
        println!("4-max Bubble CL BTN RFI = {:.1}%", 100.0 * btn_cl_rfi);
        assert!(
            btn_cl_rfi > 0.50,
            "50BB CL on BTN facing two 20BB Bubble Hostages + 3BB short must open VERY wide (>50%), got {:.1}%",
            100.0 * btn_cl_rfi
        );
    }

    #[test]
    fn pdrpfvn3_g1_g2_and_g6_exact_prize_pool_conservation_gate() {
        use crate::preflop_vnet::{PreflopIcmAdapterV3, PDRPFVN3_MAGIC};
        use crate::value_net::WeightCodec;

        let eq_tbl = compute_preflop_equity_table(1_500, 2026_1601);
        let base_v2 = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);
        let mut v3_zero = base_v2.clone();
        v3_zero.version = 3;
        v3_zero.icm_v3 = Some(PreflopIcmAdapterV3::zero_init(v3_zero.global_h, v3_zero.combo_h));

        // 1. F32 + BF16 roundtrip
        let mut buf = Vec::new();
        v3_zero.write_to(&mut buf).unwrap();
        assert_eq!(&buf[..8], PDRPFVN3_MAGIC);
        let v3_rt = PreflopFlopAvgNet::read_from(&mut &buf[..]).unwrap();
        assert!(v3_rt.supports_hu_utility_curve());
        let mut buf_q = Vec::new();
        v3_zero.write_quantized_to(&mut buf_q, WeightCodec::Bf16).unwrap();
        let v3_q = PreflopFlopAvgNet::read_from(&mut &buf_q[..]).unwrap();
        assert!(v3_q.supports_hu_utility_curve());

        // 2. G2 ChipEV identity vs PDRPFVN2
        let sb_r = [0.6f32; NUM_CLASSES_169];
        let bb_r = [0.8f32; NUM_CLASSES_169];
        let (s2, b2) = base_v2.evaluate_cond_ev_both(1000, 4000, true, &sb_r, &bb_r);
        let ce_hc = HuUtilityCurve::chipev(1000, 4000, 500, 500);
        let (s3, b3) = v3_rt.evaluate_cond_ev_both_with_hu_curve(1000, 4000, true, &sb_r, &bb_r, &ce_hc);
        let max_g2 = s2
            .iter()
            .zip(&s3)
            .chain(b2.iter().zip(&b3))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_g2 < 1e-6, "PDRPFVN3 G2 ChipEV parity failed: {max_g2:.2e}");

        // 3. G1 independent affine invariance on NON-ZERO V3 adapter + PKO jump
        let mut v3_nz = v3_zero;
        let mut st = 0x3333_2026u64;
        let mut rng_f = |sc: f32| -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((st >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * sc
        };
        if let Some(ref mut ta) = v3_nz.icm_v3 {
            for w in &mut ta.g_risk_proj.weight { *w = rng_f(0.08); }
            for w in &mut ta.c1_ada_risk.weight { *w = rng_f(0.08); }
            for w in &mut ta.dom_risk.weight { *w = rng_f(0.08); }
            for w in &mut ta.dec_ada_risk.weight { *w = rng_f(0.08); }
            for w in &mut ta.nzs_transfer_sb.weight { *w = rng_f(0.08); }
            for w in &mut ta.nzs_transfer_bb.weight { *w = rng_f(0.08); }
            for w in &mut ta.ko_head.weight { *w = rng_f(0.12); }
            ta.ko_head.bias[0] = 0.2;
            ta.c_ko_raw = 0.3;
        }
        let base_fn = |so: f64, si: f64| -> (f64, f64) {
            let eq = pokedr_core::malmuth_harville_equities(
                &[so, si, 1_500.0, 4_200.0],
                &[0.50, 0.30, 0.20],
            )
            .unwrap();
            (eq[0], eq[1])
        };
        let hc1 = HuUtilityCurve::from_utility_fn_with_jumps(
            1000, 5000, 2500, base_fn, 0.15, 0.0, 0.01, 0.02,
        );
        let hc2 = HuUtilityCurve::from_utility_fn_with_jumps(
            1000,
            5000,
            2500,
            |so, si| {
                let (o, i) = base_fn(so, si);
                (64.0 * o, 0.0625 * i)
            },
            64.0 * 0.15,
            0.0,
            64.0 * 0.01,
            0.0625 * 0.02,
        );
        let (a_s, a_b) = v3_nz.evaluate_cond_ev_both_with_hu_curve(1000, 2500, true, &sb_r, &bb_r, &hc1);
        let (b_s, b_b) = v3_nz.evaluate_cond_ev_both_with_hu_curve(1000, 2500, true, &sb_r, &bb_r, &hc2);
        let max_g1 = a_s
            .iter()
            .zip(&b_s)
            .chain(a_b.iter().zip(&b_b))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_g1 < 1e-6, "PDRPFVN3 G1 independent affine invariance failed: {max_g1:.2e}");

        // 4. G6 EXACT PER-LEAF PRIZE-POOL CONSERVATION (`< 1e-12`) + FULL-TREE EQUILIBRIUM AUDIT!
        // Verify directly at every HU Flop leaf that `mean_uo + mean_ui + sum_by == total_pool` to `< 1e-12`,
        // AND that the full multi-way tree converges to `< 0.10%` exploitability with true asymmetric stacks!
        for (name, stacks, payouts) in [
            ("5max_sat", vec![8_000, 4_000, 2_200, 1_800, 1_200], vec![1.0, 1.0, 1.0]),
            ("6max_bub", vec![5_000, 3_500, 2_500, 1_800, 1_400, 1_000], vec![0.42, 0.26, 0.19, 0.13]),
        ] {
            let pool: f64 = payouts.iter().sum();
            let spot = MttPreflopSpot::new(stacks, 50, 100, 0, 100, payouts);
            let sol_v2 = solve_mtt_preflop(spot.clone(), &base_v2, Some(&eq_tbl), 16).unwrap();
            let sol_v3 = solve_mtt_preflop(spot.clone(), &v3_nz, Some(&eq_tbl), 16).unwrap();
            let ev_sum_v2: f64 = sol_v2.eq_ev.iter().sum();
            let ev_sum_v3: f64 = sol_v3.eq_ev.iter().sum();
            // Full independent Gate G6 per-leaf & per-seat CFR backup audit (shared with production CLI):
            let (max_hull_err, max_leaf_err, max_seat_err) =
                audit_mtt_leaf_g6_backup(&spot, &v3_nz, &sol_v3)
                    .unwrap_or_else(|e| panic!("G6 audit failed on {name}: {e}"));
            println!(
                "G6 {name}: max_hull_err={max_hull_err:.2e} max_leaf_err={max_leaf_err:.2e} max_seat_err={max_seat_err:.2e} | v2_sum_err={:.2e} v3_sum_err={:.2e} v3_exp={:.4}%",
                (ev_sum_v2 - pool).abs(),
                (ev_sum_v3 - pool).abs(),
                sol_v3.total_exploitability_pct
            );
            assert!(
                max_leaf_err < 1e-12 * pool.max(1.0) && max_seat_err < 1e-10 * pool.max(1.0),
                "G6 per-leaf/per-seat audit violated on {name}: leaf={max_leaf_err:.2e} seat={max_seat_err:.2e}"
            );
            assert!(
                (ev_sum_v3 - pool).abs() < 1e-2 * pool,
                "G6 tree sum EV drift too large on {name}: |{ev_sum_v3} - {pool}|"
            );
            assert!(
                sol_v3.flop_leaves.iter().any(|lf| lf.oop_stack != lf.ip_stack),
                "Expected true unclamped asymmetric `(oop_stack, ip_stack)` on {name} HU flop leaves!"
            );

            // Astra Round-4 P1-4 mutation test: swapping two unequal bystander seats MUST be
            // caught and rejected by `audit_mtt_leaf_g6_backup` (even though sum & nonnegativity hold!).
            let mut mutated = sol_v3.clone();
            let mut swapped = false;
            for lf in &mut mutated.flop_leaves {
                if lf.reach_prob <= 1e-12 {
                    continue;
                }
                let by_seats: Vec<usize> = (0..spot.num_players())
                    .filter(|&s| s != lf.oop_seat && s != lf.ip_seat)
                    .collect();
                if let Some((&s1, &s2)) = by_seats.iter().find_map(|a| {
                    by_seats
                        .iter()
                        .find(|&&b| (lf.leaf_bystander_u[*a] - lf.leaf_bystander_u[b]).abs() > 1e-3)
                        .map(|b| (a, b))
                }) {
                    lf.leaf_bystander_u.swap(s1, s2);
                    swapped = true;
                    break;
                }
            }
            assert!(swapped, "expected at least one leaf with unequal bystanders on {name}");
            let mut_err = audit_mtt_leaf_g6_backup(&spot, &v3_nz, &mutated)
                .expect_err("G6 audit MUST reject swapped unequal bystander utilities!");
            assert!(
                mut_err.contains("bystander utility mismatch"),
                "unexpected mutation error on {name}: {mut_err}"
            );

            // Astra Round-5 P1-3A mutation test: zeroing `reach_prob` to mask swapped bystanders MUST fail!
            let mut masked = mutated.clone();
            for lf in &mut masked.flop_leaves {
                if lf.reach_prob > 1e-12 {
                    lf.reach_prob = 0.0;
                    break;
                }
            }
            let mask_err = audit_mtt_leaf_g6_backup(&spot, &v3_nz, &masked)
                .expect_err("G6 audit MUST reject reach_prob masking!");
            assert!(
                mask_err.contains("reach_prob mismatch"),
                "unexpected reach-mask error on {name}: {mask_err}"
            );
        }

        // Astra Round-5 P1-3B, P1-3C & Round-6 P1-5:
        // 1. Non-finite `NaN` active means on a 2-player HU leaf MUST be rejected!
        let hu_sp = MttPreflopSpot::new(vec![3000, 3000], 50, 100, 0, 100, vec![1.0]);
        let hu_sol_clean = solve_mtt_preflop(hu_sp.clone(), &v3_nz, Some(&eq_tbl), 6).unwrap();
        audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_sol_clean).unwrap();
        let mut hu_nan = hu_sol_clean.clone();
        hu_nan.flop_leaves[0].leaf_mean_uo = f64::NAN;
        hu_nan.flop_leaves[0].leaf_mean_ui = f64::NAN;
        let nan_err = audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_nan)
            .expect_err("G6 audit MUST reject NaN active means on 2-player HU leaves!");
        assert!(nan_err.contains("non-finite"), "unexpected NaN error: {nan_err}");

        // Astra R6 P1-5 mutations:
        // (a) Duplicating a leaf (`flop_leaves[1] = flop_leaves[0].clone()`) MUST be rejected!
        let mut hu_dup = hu_sol_clean.clone();
        assert!(hu_dup.flop_leaves.len() >= 2);
        hu_dup.flop_leaves[1] = hu_dup.flop_leaves[0].clone();
        let dup_err = audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_dup)
            .expect_err("G6 audit MUST reject duplicated HU leaves!");
        assert!(dup_err.contains("duplicate"), "unexpected dup error: {dup_err}");

        // (b) Deleting a leaf MUST be rejected!
        let mut hu_del = hu_sol_clean.clone();
        hu_del.flop_leaves.pop();
        let del_err = audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_del)
            .expect_err("G6 audit MUST reject missing/deleted HU leaves!");
        assert!(del_err.contains("incomplete"), "unexpected delete error: {del_err}");

        // (c) Corrupting exported 169-class ranges (`NaN` or mismatched uniform range) MUST be rejected!
        let mut hu_rnan = hu_sol_clean.clone();
        hu_rnan.flop_leaves[0].oop_range_169[0] = f32::NAN;
        let rnan_err = audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_rnan)
            .expect_err("G6 audit MUST reject NaN exported range!");
        assert!(rnan_err.contains("non-finite"), "unexpected range NaN error: {rnan_err}");

        let mut hu_rtamp = hu_sol_clean.clone();
        let reached_idx = hu_rtamp
            .flop_leaves
            .iter()
            .position(|lf| lf.reach_prob > 1e-6 && lf.oop_range_169.iter().any(|&x| (x - 1.0).abs() > 0.05))
            .expect("expected a non-uniform reached HU leaf");
        hu_rtamp.flop_leaves[reached_idx].oop_range_169 = [1.0; NUM_CLASSES_169];
        let rtamp_err = audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_rtamp)
            .expect_err("G6 audit MUST reject range tampering vs reconstructed policy!");
        assert!(rtamp_err.contains("oop_range_169"), "unexpected range tamper error: {rtamp_err}");

        // (d) Astra R7-7 mutation: Corrupting `ip_range_169` on a ZERO-REACH leaf (`O220-C` after
        //     shifting all Call probability at `O220` to Fold) MUST be rejected before skipping!
        let mut hu_zero_corrupt = hu_sol_clean.clone();
        let dec_o220 = hu_zero_corrupt
            .decisions
            .iter_mut()
            .find(|d| d.key == "O220")
            .expect("expected O220 decision");
        let fold_ai = dec_o220.actions.iter().position(|a| a.short_tag() == "F").unwrap();
        let call_ai = dec_o220.actions.iter().position(|a| a.short_tag() == "C").unwrap();
        for c in 0..NUM_CLASSES_169 {
            let p_call = dec_o220.action_probs[call_ai * NUM_CLASSES_169 + c];
            dec_o220.action_probs[fold_ai * NUM_CLASSES_169 + c] += p_call;
            dec_o220.action_probs[call_ai * NUM_CLASSES_169 + c] = 0.0;
        }
        let lf_o220c = hu_zero_corrupt
            .flop_leaves
            .iter_mut()
            .find(|lf| lf.key == "O220-C")
            .expect("expected O220-C leaf");
        lf_o220c.reach_prob = 0.0;
        lf_o220c.ip_range_169 = [123.0; NUM_CLASSES_169];
        let zcorr_err = audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_zero_corrupt)
            .expect_err("R7-7: G6 audit MUST reject finite range corruption even on zero-reach leaves!");
        assert!(
            zcorr_err.contains("ip_range_169") || zcorr_err.contains("oop_range_169"),
            "unexpected R7-7 zero-reach corruption error: {zcorr_err}"
        );

        // (e) Astra R8 P1-7 mutations on structurally zero-reach `O220-C`:
        //     - Positive fake `reach_prob = 5e-5` MUST be rejected!
        //     - Negative finite utilities (`-123.0`) or positive non-zero utilities (`456.0`) MUST be rejected!
        //     - Valid zero-reach leaf (`reach_prob = 0.0`, `oop_range_169 = [0]`, zero utilities) MUST PASS!
        let mut hu_zero_valid = hu_zero_corrupt.clone();
        {
            let lf = hu_zero_valid.flop_leaves.iter_mut().find(|l| l.key == "O220-C").unwrap();
            lf.reach_prob = 0.0;
            lf.ip_range_169 = hu_sol_clean.flop_leaves.iter().find(|l| l.key == "O220-C").unwrap().ip_range_169;
            lf.oop_range_169 = [0.0; NUM_CLASSES_169];
            lf.leaf_mean_uo = 0.0;
            lf.leaf_mean_ui = 0.0;
            lf.leaf_bystander_u.fill(0.0);
        }
        audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_zero_valid)
            .expect("canonical structurally zero-reach leaf with exact zeros must pass G6");
        let mut hu_z_reach = hu_zero_valid.clone();
        hu_z_reach.flop_leaves.iter_mut().find(|l| l.key == "O220-C").unwrap().reach_prob = 5e-5;
        assert!(
            audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_z_reach).is_err(),
            "R8 P1-7: fake positive reach_prob=5e-5 on zero-reach leaf MUST fail!"
        );
        let mut hu_z_neg = hu_zero_valid.clone();
        {
            let lf = hu_z_neg.flop_leaves.iter_mut().find(|l| l.key == "O220-C").unwrap();
            lf.leaf_mean_uo = -123.0;
            lf.leaf_mean_ui = 456.0;
            lf.leaf_bystander_u[0] = -999.0;
        }
        assert!(
            audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_z_neg).is_err(),
            "R8 P1-7: negative/corrupted finite utilities on zero-reach leaf MUST fail!"
        );
        let mut hu_z_pos = hu_zero_valid.clone();
        hu_z_pos.flop_leaves.iter_mut().find(|l| l.key == "O220-C").unwrap().leaf_mean_ui = 0.5;
        assert!(
            audit_mtt_leaf_g6_backup(&hu_sp, &v3_nz, &hu_z_pos).is_err(),
            "R8 P1-7: non-zero positive utility on structurally zero-reach leaf MUST fail!"
        );

        // (f) Astra R8 P0-1: Flat tournament utility HuFlop regressions (`[2000,2000] payouts=[1,1]`,
        //     `[2000,2000,2000] payouts=[0.1,0.1,0.1]`, `[2000,2000,2000] payouts=[1,1,1]`) MUST preserve
        //     EXACT per-seat equity, `< 1e-12 * pool` conservation, and `0.0000%` NashConv (NO fake equity!)
        //     under BOTH `PDRPFVN3-ICM` AND legacy `v2` nets!
        for (label, stacks, payouts) in [
            ("hu_flat_1_1", vec![2000, 2000], vec![1.0, 1.0]),
            ("3p_flat_01", vec![2000, 2000, 2000], vec![0.1, 0.1, 0.1]),
            ("3p_flat_1", vec![2000, 2000, 2000], vec![1.0, 1.0, 1.0]),
        ] {
            let sp = MttPreflopSpot::new(stacks.clone(), 50, 100, 0, 0, payouts.clone());
            let pool_exp: f64 = payouts.iter().sum();
            let sol_v3 = solve_mtt_preflop(sp.clone(), &v3_nz, Some(&eq_tbl), 5).unwrap();
            assert!(sol_v3.num_hu_flop_leaves > 0, "{label} must exercise non-all-in HuFlop leaves");
            assert!(
                (sol_v3.eq_ev.iter().sum::<f64>() - pool_exp).abs() < 1e-12 * pool_exp,
                "R8 P0-1 {label} v3 pool conservation failed: sum={:.12} vs pool={pool_exp}",
                sol_v3.eq_ev.iter().sum::<f64>()
            );
            assert!(
                sol_v3.total_exploitability_pct < 1e-8,
                "R8 P0-1 {label} v3 fictitious exploitability: {:.3e}%",
                sol_v3.total_exploitability_pct
            );
            for (s, &p_exp) in payouts.iter().enumerate() {
                assert!(
                    (sol_v3.eq_ev[s] - p_exp).abs() < 1e-12 * pool_exp,
                    "R8 P0-1 {label} v3 seat {s} equity={:.12} vs exact {p_exp}",
                    sol_v3.eq_ev[s]
                );
            }
            audit_mtt_leaf_g6_backup(&sp, &v3_nz, &sol_v3)
                .expect("R8 P0-1 flat-utility solution must pass G6");
            // Also verify legacy v2 path!
            let sol_v2 = solve_mtt_preflop(sp, &base_v2, Some(&eq_tbl), 5).unwrap();
            assert!(
                (sol_v2.eq_ev.iter().sum::<f64>() - pool_exp).abs() < 1e-12 * pool_exp
                    && sol_v2.total_exploitability_pct < 1e-8,
                "R8 P0-1 {label} legacy v2 failed: sum={:.12} exp={:.3e}%",
                sol_v2.eq_ev.iter().sum::<f64>(),
                sol_v2.total_exploitability_pct
            );
        }

        // (g) Astra R8 P1-2: Ordinary 2-player HU conservation `< 1e-12 * Pool` at large scale `1e9`
        //     for `[50,100]`, `[100,100]`, and `[2000,2000]` (with HuFlop leaves!) under BOTH v3 & legacy v2!
        let big_pool = 1_000_000_000.0;
        for stacks in [vec![50, 100], vec![100, 100], vec![2000, 2000]] {
            let sp = MttPreflopSpot::new(stacks.clone(), 50, 100, 0, 0, vec![big_pool]);
            let sol3 = solve_mtt_preflop(sp.clone(), &v3_nz, Some(&eq_tbl), 5).unwrap();
            let err3 = (sol3.eq_ev.iter().sum::<f64>() - big_pool).abs() / big_pool;
            assert!(
                err3 < 1e-12,
                "R8 P1-2 HU {stacks:?} v3 rel_err={err3:.3e} >= 1e-12"
            );
            audit_mtt_leaf_g6_backup(&sp, &v3_nz, &sol3).expect("R8 P1-2 HU G6 must pass < 1e-12");
            let sol2 = solve_mtt_preflop(sp, &base_v2, Some(&eq_tbl), 5).unwrap();
            let err2 = (sol2.eq_ev.iter().sum::<f64>() - big_pool).abs() / big_pool;
            assert!(
                err2 < 1e-12,
                "R8 P1-2 HU {stacks:?} legacy v2 rel_err={err2:.3e} >= 1e-12"
            );
        }

        // (h) Astra R8 P1-3: Legacy 3-player HuFlop `[2000,2000,2000]` bubble `[0.65,0.35]` MUST conserve `< 1e-12`!
        let sp_leg3 = MttPreflopSpot::new(vec![2000, 2000, 2000], 50, 100, 0, 0, vec![0.65, 0.35]);
        let sol_leg3 = solve_mtt_preflop(sp_leg3, &base_v2, Some(&eq_tbl), 5).unwrap();
        let err_leg3 = (sol_leg3.eq_ev.iter().sum::<f64>() - 1.0).abs();
        assert!(
            err_leg3 < 1e-12,
            "R8 P1-3 legacy 3-player HuFlop violated exact conservation: err={err_leg3:.3e}"
        );

        // (i) Astra R8 P1-1: MTT and ICM cross-builder parity on `[40,40,2000,2000]` & `[10,10,2000,2000]` ante 10!
        //     After CO and BTN both shove short (`A40-A40`), SB MUST retain legal isolation shove `A2000`
        //     (leaving BB foldable!) while flat `Call` remains suppressed (preventing 4-way showdown)!
        let sp_iso = MttPreflopSpot::new(vec![40, 40, 2000, 2000], 50, 100, 0, 0, vec![1.0]);
        let sol_iso = solve_mtt_preflop(sp_iso, &v3_nz, Some(&eq_tbl), 3).unwrap();
        let dec_iso = sol_iso
            .decision("A40-A40")
            .expect("R8 P1-1 [40,40,2000,2000] must retain SB decision A40-A40");
        assert!(
            dec_iso.actions.iter().any(|a| matches!(a, MttPreflopAction::AllIn(2000))),
            "R8 P1-1 [40,40,2000,2000] SB at A40-A40 must have legal AllIn(2000) iso-shove: {:?}",
            dec_iso.actions
        );
        assert!(
            !dec_iso.actions.iter().any(|a| matches!(a, MttPreflopAction::Call)),
            "R8 P1-1 [40,40,2000,2000] SB at A40-A40 must NOT flat-call into 4-way: {:?}",
            dec_iso.actions
        );
        let sp_iso_ante = MttPreflopSpot::new(vec![10, 10, 2000, 2000], 50, 100, 10, 0, vec![1.0]);
        let sol_iso_ante = solve_mtt_preflop(sp_iso_ante, &v3_nz, Some(&eq_tbl), 2).unwrap();
        let dec_iso_ante = sol_iso_ante
            .decision("")
            .expect("R8 P1-1 [10,10,2000,2000] ante 10 must retain SB root decision after 2 forced-ante all-ins");
        assert!(
            dec_iso_ante.actions.iter().any(|a| matches!(a, MttPreflopAction::AllIn(_))),
            "R8 P1-1 [10,10,2000,2000] ante 10 SB must have legal AllIn iso-shove: {:?}",
            dec_iso_ante.actions
        );

        // Astra R6 P0-2 & R7-2 MTT exact 3-player conservation regressions:
        // (1) All-forced `[10, 60, 110]` ante 10 WTA `[1.0]`!
        let sp_mtt_all3 = MttPreflopSpot::new(vec![10, 60, 110], 50, 100, 10, 0, vec![1.0]);
        let sol_mtt_all3 = solve_mtt_preflop(sp_mtt_all3, &v3_nz, Some(&eq_tbl), 1).unwrap();
        let sum_mtt_all3: f64 = sol_mtt_all3.eq_ev.iter().sum();
        assert!(
            (sum_mtt_all3 - 1.0).abs() < 1e-12,
            "MTT all-forced [10,60,110] violated exact conservation: sum={sum_mtt_all3}"
        );
        for (i, &exp_c) in [10.0f64, 60.0, 110.0].iter().enumerate() {
            assert!(
                (sol_mtt_all3.eq_ev[i] - exp_c / 180.0).abs() < 1e-12,
                "MTT all-forced seat {i}: got {:.12} vs exp {:.12}",
                sol_mtt_all3.eq_ev[i],
                exp_c / 180.0
            );
        }
        // (2) Astra R7-2a: `[100, 50, 100]` bb_ante=0 payouts=`[1, 1, 1]` after 100 iters!
        //     Constant utility MUST give exact `sum_ev = 3.000000000000` and exact `1.0` per seat!
        let sp_r7_const = MttPreflopSpot::new(vec![100, 50, 100], 50, 100, 0, 0, vec![1.0, 1.0, 1.0]);
        let sol_r7_const = solve_mtt_preflop(sp_r7_const, &v3_nz, Some(&eq_tbl), 100).unwrap();
        let sum_r7_const: f64 = sol_r7_const.eq_ev.iter().sum();
        assert!(
            (sum_r7_const - 3.0).abs() < 1e-12,
            "R7-2a MTT [100,50,100] payouts=[1,1,1] violated exact conservation: sum={sum_r7_const:.12}"
        );
        for s in 0..3 {
            assert!(
                (sol_r7_const.eq_ev[s] - 1.0).abs() < 1e-12,
                "R7-2a constant utility seat {s} must be exact 1.0, got {:.12}",
                sol_r7_const.eq_ev[s]
            );
        }
        // (3) Astra R7-2b: `[100, 50, 100]` bb_ante=0 WTA `[1.0]` multi-iteration conservation!
        let sp_r7_wta = MttPreflopSpot::new(vec![100, 50, 100], 50, 100, 0, 0, vec![1.0]);
        let sol_r7_wta = solve_mtt_preflop(sp_r7_wta, &v3_nz, Some(&eq_tbl), 25).unwrap();
        let sum_r7_wta: f64 = sol_r7_wta.eq_ev.iter().sum();
        assert!(
            (sum_r7_wta - 1.0).abs() < 1e-12,
            "R7-2b MTT [100,50,100] WTA [1.0] violated exact conservation: sum={sum_r7_wta:.12}"
        );

        // Astra R6 P1-3 & R7-3: Zero-own-reach folded bystander counterfactuals in MTT `AllIn2`,
        // including exact `AA/AA/AA == 0.0` and `KK/AA/AA == 0.4 * 6 / (1225 * 1128)`!
        let nd_a2 = MttTreeNode {
            key: "F".to_string(),
            kind: MttNodeKind::AllIn2 {
                p0: 1,
                p1: 2,
                u_p0_wins: vec![0.4, 0.4, 0.2],
                u_p1_wins: vec![0.4, 0.0, 0.6],
                u_tie: vec![0.4, 0.2, 0.4],
                p0_busts_on_lose: true,
                p1_busts_on_lose: false,
            },
            regrets: Vec::new(),
            strat_sum: Vec::new(),
        };
        let r_b2 = vec![vec![
            [0.0f64; NUM_CLASSES_169],
            [1.0f64; NUM_CLASSES_169],
            [1.0f64; NUM_CLASSES_169],
        ]];
        let m_b2 = vec![vec![0.0, 1.0, 1.0]];
        let mut v_b2 = vec![vec![[0.0f64; NUM_CLASSES_169]; 3]];
        eval_mtt_terminals(&[nd_a2.clone()], &r_b2, &m_b2, &eq_tbl, &v3_nz, None, &[0.0; 3], &mut v_b2);
        for c in 0..NUM_CLASSES_169 {
            assert!(
                (v_b2[0][0][c] - 0.4).abs() < 1e-12,
                "MTT zero-reach folded bystander in AllIn2 must get 0.4, got {}",
                v_b2[0][0][c]
            );
            assert_eq!(v_b2[0][1][c], 0.0);
            assert_eq!(v_b2[0][2][c], 0.0);
        }
        let aa_cls = (0..NUM_CLASSES_169).find(|&c| class169_label(c) == "AA").unwrap();
        let kk_cls = (0..NUM_CLASSES_169).find(|&c| class169_label(c) == "KK").unwrap();
        let mut only_aa = [0.0f64; NUM_CLASSES_169];
        only_aa[aa_cls] = 1.0;
        let aa_mass = 6.0 / 1326.0;
        let r_aa = vec![vec![[0.0f64; NUM_CLASSES_169], only_aa, only_aa]];
        let m_aa = vec![vec![0.0, aa_mass, aa_mass]];
        let mut v_aa = vec![vec![[0.0f64; NUM_CLASSES_169]; 3]];
        eval_mtt_terminals(&[nd_a2], &r_aa, &m_aa, &eq_tbl, &v3_nz, None, &[0.0; 3], &mut v_aa);
        assert_eq!(v_aa[0][0][aa_cls], 0.0, "R7-3 MTT AA/AA/AA bystander must be exact 0.0");
        let exp_kk = 0.4 * 6.0 / (1225.0 * 1128.0);
        assert!(
            (v_aa[0][0][kk_cls] - exp_kk).abs() < 1e-15,
            "R7-3 MTT KK/AA/AA bystander mismatch: got {:.12e} vs {exp_kk:.12e}",
            v_aa[0][0][kk_cls]
        );

        // 2. FGS-1 G6 audit (independent uninterpolated FGS curve verification)!
        let fgs_sp = MttPreflopSpot::new(
            vec![5000, 3000, 2000],
            50,
            100,
            0,
            100,
            vec![0.65, 0.35],
        )
        .with_fgs_depth(1);
        let fgs_sol = solve_mtt_preflop(fgs_sp.clone(), &v3_nz, Some(&eq_tbl), 6).unwrap();
        audit_mtt_leaf_g6_backup(&fgs_sp, &v3_nz, &fgs_sol)
            .expect("G6 FGS-1 independent audit must pass!");
    }

    #[test]
    fn hu_with_bystanders_uses_true_hu_postflop_order_and_exact_leaf_bystanders() {
        let eq_tbl = compute_preflop_equity_table(400, 2026_1231);
        let base_v2 = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);

        // 1. HU-with-bystanders MUST match HunlState/HunlAgent: BB = OOP, SB/BTN = IP!
        let hu_spot = MttPreflopSpot::new_hu_with_bystanders(
            5_000,
            3_000,
            50,
            100,
            0,
            100,
            0,
            &[2_000.0],
            vec![0.65, 0.35],
            0,
        );
        assert_eq!(hu_spot.postflop_order_index_for_spot(hu_spot.bb_seat()), 0);
        assert_eq!(hu_spot.postflop_order_index_for_spot(hu_spot.sb_seat()), 1);
        let hu_sol = solve_mtt_preflop(hu_spot.clone(), &base_v2, Some(&eq_tbl), 8).unwrap();
        assert!(!hu_sol.flop_leaves.is_empty());
        for lf in &hu_sol.flop_leaves {
            assert_eq!(lf.oop_seat, hu_spot.bb_seat(), "HU leaf {} must have BB as OOP", lf.key);
            assert_eq!(lf.ip_seat, hu_spot.sb_seat(), "HU leaf {} must have SB as IP", lf.key);
            assert!((lf.base_rem_stacks[0] - 2_000.0).abs() < 1e-6);
        }

        // 2. 3-max Bubble [5000, 3000, 2000]: exact remaining bystander stacks after blinds/antes!
        let sp3 = MttPreflopSpot::new(vec![5_000, 3_000, 2_000], 50, 100, 0, 100, vec![0.65, 0.35]);
        let sol3 = solve_mtt_preflop(sp3.clone(), &base_v2, Some(&eq_tbl), 8).unwrap();
        let lf_o220_fc = sol3
            .flop_leaves
            .iter()
            .find(|lf| lf.key == "O220-F-C")
            .expect("expected O220-F-C leaf");
        // BTN committed 220 (rem 4780), SB folded blind 50 (rem 2950!), BB called 220 + 100 ante (rem 1680)
        assert_eq!(lf_o220_fc.base_rem_stacks, vec![4780.0, 2950.0, 1680.0]);
        let lf_f_sb_bb = sol3
            .flop_leaves
            .iter()
            .find(|lf| lf.key.starts_with("F-") && lf.oop_seat == 1 && lf.ip_seat == 2)
            .expect("expected F- SB vs BB leaf");
        // Folded BTN MUST retain full 5000 bystander stack (never 0 / never ChipEV!)
        assert!((lf_f_sb_bb.base_rem_stacks[0] - 5000.0).abs() < 1e-6);

        // 3. Gate R2-G3: FGS-1 seat-order parity between `mtt_preflop` and `TournamentIcmSpec::build_icm_config`!
        let sp3_fgs = sp3.with_fgs_depth(1);
        let sol3_fgs = solve_mtt_preflop(sp3_fgs.clone(), &base_v2, Some(&eq_tbl), 6).unwrap();
        let lf_fgs = sol3_fgs
            .flop_leaves
            .iter()
            .find(|lf| lf.key == "O220-F-C")
            .expect("expected O220-F-C FGS leaf");
        let other_fgs: Vec<f64> = (0..lf_fgs.base_rem_stacks.len())
            .filter(|&s| s != lf_fgs.oop_seat && s != lf_fgs.ip_seat && lf_fgs.base_rem_stacks[s] > 0.0)
            .map(|s| lf_fgs.base_rem_stacks[s])
            .collect();
        let spec_fgs = crate::subgame::TournamentIcmSpec::new(other_fgs, vec![0.65, 0.35])
            .with_fgs_depth(1)
            .with_blinds(50.0, 100.0, 0.0, 100.0)
            .with_table_seat_order(lf_fgs.base_rem_stacks.clone(), lf_fgs.oop_seat, lf_fgs.ip_seat);
        let icm_built = spec_fgs
            .build_icm_config(lf_fgs.pot, lf_fgs.oop_stack, lf_fgs.ip_stack)
            .unwrap();
        let hc_built = HuUtilityCurve::from_icm(&icm_built, lf_fgs.pot, lf_fgs.oop_stack, lf_fgs.ip_stack);
        // Independently evaluate FGS at exact original table positions `[BTN(ip=0), SB(by=1), BB(oop=2)]`:
        for frac in [0.0f64, 0.25, 0.5, 0.75, 1.0] {
            let s_pair = lf_fgs.oop_stack as f64 + lf_fgs.ip_stack as f64 + lf_fgs.pot as f64;
            let so = s_pair * frac;
            let si = s_pair - so;
            let mut st_orig = lf_fgs.base_rem_stacks.clone();
            st_orig[lf_fgs.oop_seat] = so;
            st_orig[lf_fgs.ip_seat] = si;
            let eq_ref = sp3_fgs.eval_equities(&st_orig).unwrap();
            let (uo_b, ui_b) = icm_built.raw_equities_smooth(so, si).unwrap();
            assert!(
                (uo_b - eq_ref[lf_fgs.oop_seat]).abs() < 1e-4
                    && (ui_b - eq_ref[lf_fgs.ip_seat]).abs() < 1e-4,
                "FGS seat-order mismatch at frac={frac}: built=({uo_b:.6},{ui_b:.6}) vs ref=({:.6},{:.6})",
                eq_ref[lf_fgs.oop_seat],
                eq_ref[lf_fgs.ip_seat]
            );
        }
        assert!(hc_built.d_eff_oop > 1e-6 && hc_built.d_eff_ip > 1e-6);

        // Also check HU-with-bystanders default FGS order `[idle, SB(IP), BB(OOP)]`!
        let hu_fgs_spot = MttPreflopSpot::new_hu_with_bystanders(
            5_000, 3_000, 50, 100, 0, 100, 0, &[2_000.0], vec![0.65, 0.35], 1,
        );
        let spec_hu = crate::subgame::TournamentIcmSpec::new(vec![2_000.0], vec![0.65, 0.35])
            .with_fgs_depth(1)
            .with_blinds(50.0, 100.0, 0.0, 100.0);
        let icm_hu = spec_hu.build_icm_config(540, 2680, 4780).unwrap();
        let eq_hu_ref = hu_fgs_spot.eval_equities(&[2000.0, 4780.0 + 540.0, 2680.0]).unwrap();
        let (uo_h, ui_h) = icm_hu.raw_equities_smooth(2680.0, 4780.0 + 540.0).unwrap();
        assert!(
            (uo_h - eq_hu_ref[2]).abs() < 1e-4 && (ui_h - eq_hu_ref[1]).abs() < 1e-4,
            "HU-with-bystanders default FGS order mismatch: built=({uo_h:.6},{ui_h:.6}) vs ref=({:.6},{:.6})",
            eq_hu_ref[2], eq_hu_ref[1]
        );
    }

    #[test]
    fn short_stack_bb_allin_call_highest_sync_and_no_4way_showdown_drop() {
        // Astra Round-4 P0-1 & P0-2 regressions:
        let eq_tbl = compute_preflop_equity_table(200, 2026_1231);
        let base_v2 = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);

        // 1. P0-1a: `[2000, 2300, 200]`, 50/100 BBA 50, `open_size_bb = 2.0`:
        //    After `O200-C`, BB has 50 remaining facing 100 to call (`caller_count == 1`).
        //    BB MUST have legal `[Fold, AllIn(150)]` — NEVER forced Fold-only!
        let mut sp_bb = MttPreflopSpot::new(vec![2000, 2300, 200], 50, 100, 0, 50, vec![0.65, 0.35]);
        sp_bb.open_size_bb = 2.0;
        let sol_bb = solve_mtt_preflop(sp_bb, &base_v2, Some(&eq_tbl), 6).unwrap();
        let dec_bb = sol_bb
            .decision("O200-C")
            .expect("expected O200-C decision for short-stack BB");
        assert_eq!(dec_bb.seat, 2);
        assert!(
            dec_bb.actions.contains(&MttPreflopAction::Fold),
            "O200-C BB must include Fold: {:?}",
            dec_bb.actions
        );
        assert!(
            dec_bb
                .actions
                .iter()
                .any(|a| matches!(a, MttPreflopAction::AllIn(150))),
            "O200-C short-stack BB MUST include AllIn(150), got {:?}",
            dec_bb.actions
        );

        // 2. P0-1b: `[2000, 2450, 50]`, 50/100 BBA 50:
        //    BB posts 50 live (all-in, 0 BBA remaining), SB posts 50 live -> `highest_live_bet == 50`!
        //    When BTN folds (`F`), SB has `to_call == 0` and BB is already all-in, so the hand
        //    closes directly into `AllIn2` with NO SB decision node at key `"F"`!
        let sp_ante_only = MttPreflopSpot::new(vec![2000, 2450, 50], 50, 100, 0, 50, vec![0.65, 0.35]);
        let sol_ao = solve_mtt_preflop(sp_ante_only, &base_v2, Some(&eq_tbl), 6).unwrap();
        assert!(
            sol_ao.decision("F").is_none(),
            "after BTN folds on [2000,2450,50] (highest_live_bet=50), SB must NOT get a fold decision!"
        );

        // 3. P0-2 & P2-4: `[2500, 2500, 2200, 1200]`, 50/100 BBA 100 (actual harvesting spot!):
        //    Test BOTH explicit 2.2x (`Open(220)`) AND 2.0x (`Open(200)`) open sizings!
        let mut sp_4max_22 = MttPreflopSpot::new(
            vec![2500, 2500, 2200, 1200],
            50,
            100,
            0,
            100,
            vec![1.0, 1.0, 1.0],
        );
        sp_4max_22.open_size_bb = 2.2;
        let sol_4max_22 = solve_mtt_preflop(sp_4max_22.clone(), &base_v2, Some(&eq_tbl), 6)
            .expect("4-max 2.2x harvesting spot must build & solve without 4-way error!");
        assert!(
            sol_4max_22.decision("").unwrap().actions.contains(&MttPreflopAction::Open(220)),
            "first 4-max test must exercise 2.2x open"
        );
        let mut sp_4max_2x = sp_4max_22;
        sp_4max_2x.open_size_bb = 2.0;
        let sol_4max_2x = solve_mtt_preflop(sp_4max_2x, &base_v2, Some(&eq_tbl), 6)
            .expect("4-max 2.0x open spot must strictly prevent 4-way showdowns!");
        assert!(
            sol_4max_2x.decision("").unwrap().actions.contains(&MttPreflopAction::Open(200)),
            "second 4-max test must exercise 2.0x open"
        );

        // 4. Astra R5 P0-1: Layer 4B Tournament FGS-1 vs ChipEV MUST share exact action topology!
        for stacks in [vec![1900, 450, 2150], vec![2000, 1900, 600]] {
            let sp_t = MttPreflopSpot::new(stacks.clone(), 50, 100, 0, 50, vec![0.65, 0.35])
                .with_fgs_depth(1);
            let sp_c = MttPreflopSpot::new(stacks.clone(), 50, 100, 0, 50, vec![1.0]);
            let sol_t = solve_mtt_preflop(sp_t, &base_v2, Some(&eq_tbl), 4).unwrap();
            let sol_c = solve_mtt_preflop(sp_c, &base_v2, Some(&eq_tbl), 4).unwrap();
            sol_t
                .assert_same_action_topology(&sol_c)
                .unwrap_or_else(|e| panic!("Layer 4B topology mismatch on {stacks:?}: {e}"));
        }

        // 5. Astra R5 P0-2 / Carbon P0-A: Unopened short calls & forced roots MUST NEVER produce 4-way errors!
        for stacks in [
            vec![80, 90, 2000, 2000],
            vec![80, 80, 90, 2000],
            vec![40, 40, 2450, 50],
        ] {
            let sp = MttPreflopSpot::new(stacks.clone(), 50, 100, 0, 50, vec![0.50, 0.30, 0.20]);
            let sol = solve_mtt_preflop(sp, &base_v2, Some(&eq_tbl), 4)
                .unwrap_or_else(|e| panic!("unopened short-stack spot {stacks:?} failed: {e}"));
            assert!(!sol.decisions.is_empty());
        }
        // Unavoidable 4-way roots MUST be rejected cleanly by `validate()`!
        let sp_forced4a = MttPreflopSpot::new(vec![10, 10, 50, 100], 50, 100, 10, 0, vec![0.5, 0.3, 0.2]);
        assert!(solve_mtt_preflop(sp_forced4a, &base_v2, Some(&eq_tbl), 2).is_err());
        let sp_forced4b = MttPreflopSpot::new(vec![10, 10, 10, 2000], 50, 100, 10, 0, vec![0.5, 0.3, 0.2]);
        assert!(solve_mtt_preflop(sp_forced4b, &base_v2, Some(&eq_tbl), 2).is_err());

        // 6. Astra R5 P1-1: Deep non-blind CO facing two forced blinds MUST NOT be Fold-only!
        let sp_2forced = MttPreflopSpot::new(vec![4000, 4000, 50, 100], 50, 100, 0, 50, vec![0.5, 0.3, 0.2]);
        let sol_2f = solve_mtt_preflop(sp_2forced, &base_v2, Some(&eq_tbl), 4).unwrap();
        let co_dec = sol_2f.decision("").expect("expected CO root decision");
        assert!(
            co_dec.actions.contains(&MttPreflopAction::Call),
            "CO facing 2 forced blinds must have Call (not Fold-only), got {:?}",
            co_dec.actions
        );

        // 7. Astra R5 P2-1: External `dead_pot` without bystanders MUST be included in Flop pot!
        let sp_dp = MttPreflopSpot::new_hu_with_bystanders(
            1000, 1000, 50, 100, 0, 0, 100, &[], vec![1.0], 0,
        );
        let sol_dp = solve_mtt_preflop(sp_dp, &base_v2, Some(&eq_tbl), 4).unwrap();
        let lf_ck = sol_dp
            .flop_leaves
            .iter()
            .find(|lf| lf.key == "C-K")
            .expect("expected HU C-K flop leaf");
        assert_eq!(lf_ck.pot, 300, "HU dead_pot=100 + 100 + 100 must yield Flop pot 300");

        // 8. Astra R5 P2-3: HU replay MUST match short-stack `AllIn(150)` facing 200 to `HunlAction::Call`!
        let sp_short_hu = MttPreflopSpot::new_hu_with_bystanders(
            1000, 200, 50, 100, 0, 50, 0, &[2000.0], vec![0.65, 0.35], 0,
        );
        let sol_shu = solve_mtt_preflop(sp_short_hu, &base_v2, Some(&eq_tbl), 6).unwrap();
        let st_shu = crate::state::HunlState::new_hand_with_antes(50, 100, 1000, 200, 0, 50, 0);
        let res_shu = sol_shu.replay_hu_preflop_purified(
            &st_shu,
            &[crate::state::HunlAction::BetTo(200), crate::state::HunlAction::Call],
            0.0,
        );
        assert!(
            res_shu.is_ok(),
            "HU replay must map HunlAction::Call to short-stack AllIn(150), got: {:?}",
            res_shu
        );

        // 9. Astra R9 P1-1 (Poker TDA Rule 49-A/B): Incomplete short all-in raises MUST NOT reopen
        //    betting for seats that already acted on the last full raise, while unacted seats &
        //    cumulative full raises (>= last_full_raise_inc) DO reopen!
        //    (a) `[2000, 2000, 250]` 50/100: BTN opens O200 (+100), SB calls C, BB shoves A250 (+50 < +100).
        //        Neither BTN (`O200-C-A250`) nor SB (`O200-C-A250-C`) may raise/shove `A2000`!
        let sp_tda_a = MttPreflopSpot::new(vec![2000, 2000, 250], 50, 100, 0, 0, vec![0.65, 0.35]);
        let sol_tda_a = solve_mtt_preflop(sp_tda_a, &base_v2, Some(&eq_tbl), 6).unwrap();
        let d_btn = sol_tda_a
            .decision("O200-C-A250")
            .expect("expected BTN facing BB incomplete A250");
        assert_eq!(
            d_btn.actions,
            vec![MttPreflopAction::Fold, MttPreflopAction::Call],
            "TDA 49-A: BTN at O200-C-A250 must ONLY have [Fold, Call], got {:?}",
            d_btn.actions
        );
        let d_sb = sol_tda_a
            .decision("O200-C-A250-C")
            .expect("expected SB facing BTN call of BB incomplete A250");
        assert_eq!(
            d_sb.actions,
            vec![MttPreflopAction::Fold, MttPreflopAction::Call],
            "TDA 49-A: SB at O200-C-A250-C must ONLY have [Fold, Call], got {:?}",
            d_sb.actions
        );
        //    (b) TDA 49-B cumulative full raise `[2000, 2000, 250, 300]`:
        //        UTG O200 (+100), BTN C, SB A250 (+50, incomplete -> BB unacted CAN raise!),
        //        BB A300 (cum +100 >= +100 -> REOPENS for UTG!).
        let sp_tda_b = MttPreflopSpot::new(
            vec![2000, 2000, 250, 300],
            50,
            100,
            0,
            0,
            vec![0.50, 0.30, 0.20],
        );
        let sol_tda_b = solve_mtt_preflop(sp_tda_b, &base_v2, Some(&eq_tbl), 4).unwrap();
        let d_bb_unacted = sol_tda_b
            .decision("O200-C-A250")
            .expect("expected unacted BB facing O200-C-A250");
        assert!(
            d_bb_unacted.actions.contains(&MttPreflopAction::AllIn(300)),
            "TDA 49-A: unacted BB facing incomplete A250 must still be allowed to shove A300, got {:?}",
            d_bb_unacted.actions
        );
        let d_utg_reopen = sol_tda_b
            .decision("O200-C-A250-A300")
            .expect("expected UTG facing cumulative full raise A250+A300");
        assert!(
            d_utg_reopen.actions.contains(&MttPreflopAction::AllIn(2000)),
            "TDA 49-B: cumulative full raise O200-C-A250-A300 (+100) MUST reopen for UTG, got {:?}",
            d_utg_reopen.actions
        );
        //    (c) Sub-cumulative double short all-in `[2000, 2000, 240, 280]`:
        //        `280 - 200 = 80 < 100` -> STILL does NOT reopen for UTG!
        let sp_tda_sub = MttPreflopSpot::new(
            vec![2000, 2000, 240, 280],
            50,
            100,
            0,
            0,
            vec![0.50, 0.30, 0.20],
        );
        let sol_tda_sub = solve_mtt_preflop(sp_tda_sub, &base_v2, Some(&eq_tbl), 4).unwrap();
        let d_utg_locked = sol_tda_sub
            .decision("O200-C-A240-A280")
            .expect("expected UTG facing sub-cumulative A240-A280");
        assert!(
            !d_utg_locked.actions.contains(&MttPreflopAction::AllIn(2000)),
            "TDA 49-B: sub-cumulative O200-C-A240-A280 (+80 < +100) must NOT reopen for UTG, got {:?}",
            d_utg_locked.actions
        );
        //    (d) Astra R8 P1-1 regression preserved: `[40, 40, 2000, 2000]` `A40-A40` still gives SB [F, A2000] (no Call)!
        let sp_40 = MttPreflopSpot::new(
            vec![40, 40, 2000, 2000],
            50,
            100,
            0,
            0,
            vec![0.50, 0.30, 0.20],
        );
        let sol_40 = solve_mtt_preflop(sp_40, &base_v2, Some(&eq_tbl), 4).unwrap();
        let d_sb40 = sol_40.decision("A40-A40").expect("expected SB at A40-A40");
        assert_eq!(
            d_sb40.actions,
            vec![MttPreflopAction::Fold, MttPreflopAction::AllIn(2000)],
            "[40,40,2000,2000] A40-A40 must offer [F, A2000] only, got {:?}",
            d_sb40.actions
        );
        //    (e) Neon P1-2 + Astra P0-4: Incomplete short all-in followed by unacted seat's legal
        //        min-raise MUST set `last_full_raise_inc = max(inc, step_inc)` so a subsequent legal
        //        full raise (`+110` or `+151`) DOES reopen betting (no forced AA fold), while Astra
        //        P0-4 Prior-Investor Reservation prevents downstream cold-callers from locking a
        //        prior voluntary investor (`O240`) out of calling!
        for (stacks, key_check) in [
            (vec![140, 2000, 2000, 350], "A140-O240-C-A350"),
            (vec![199, 2000, 2000, 450], "A199-O299-C-A450"),
            (vec![140, 2000, 2000, 350], "A140-O240-C-A350-F"),
        ] {
            let sp_n = MttPreflopSpot::new(stacks.clone(), 50, 100, 0, 0, vec![0.50, 0.30, 0.20]);
            let sol_n = solve_mtt_preflop(sp_n, &base_v2, Some(&eq_tbl), 4).unwrap();
            let dec = sol_n
                .decision(key_check)
                .unwrap_or_else(|| panic!("expected decision {key_check} on {stacks:?}"));
            assert!(
                dec.actions.contains(&MttPreflopAction::AllIn(2000))
                    || key_check.ends_with("-F"),
                "Neon P1-2: legal full raise after short all-in+min-raise MUST reopen at {key_check} on {stacks:?}, got {:?}",
                dec.actions
            );
            assert!(
                dec.actions.contains(&MttPreflopAction::Call),
                "Astra P0-4: prior investor must retain Call at {key_check} on {stacks:?}, got {:?}",
                dec.actions
            );
        }
        // Verify Astra P0-4 explicitly blocks BB cold-call on `[140, 2000, 350, 2000]` `A140-O240-A350`
        // (which would otherwise lock prior investor BTN `O240` out of calling with AA!).
        {
            let sp_res =
                MttPreflopSpot::new(vec![140, 2000, 350, 2000], 50, 100, 0, 0, vec![0.50, 0.30, 0.20]);
            let sol_res = solve_mtt_preflop(sp_res, &base_v2, Some(&eq_tbl), 4).unwrap();
            let d_bb = sol_res
                .decision("A140-O240-A350")
                .expect("expected BB decision at A140-O240-A350");
            assert!(
                !d_bb.actions.contains(&MttPreflopAction::Call),
                "Astra P0-4: BB cold-call at A140-O240-A350 must be blocked to reserve BTN prior-investor Call, got {:?}",
                d_bb.actions
            );
            let d_btn = sol_res
                .decision("A140-O240-A350-F")
                .expect("expected BTN decision at A140-O240-A350-F");
            assert!(
                d_btn.actions.contains(&MttPreflopAction::Call),
                "Astra P0-4: BTN prior investor must retain Call at A140-O240-A350-F, got {:?}",
                d_btn.actions
            );
        }
    }

    #[test]
    fn r9_flat_n4_plus_exact_and_g6_strict_bounds_zero_reach() {
        let eq_tbl = compute_preflop_equity_table(400, 2026_1231);
        let base_v2 = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);
        let v3_nz = {
            let mut m = base_v2.clone();
            m.version = 3;
            let mut ta = crate::preflop_vnet::PreflopIcmAdapterV3::zero_init(m.global_h, m.combo_h);
            for (i, w) in ta.nzs_transfer_sb.weight.iter_mut().enumerate() {
                *w = ((i % 7) as f32 - 3.0) * 0.02;
            }
            for (i, w) in ta.nzs_transfer_bb.weight.iter_mut().enumerate() {
                *w = ((i % 5) as f32 - 2.0) * 0.02;
            }
            m.icm_v3 = Some(ta);
            m
        };

        // 1. Astra R9 P0-1: 4-player & 6-player flat tournaments MUST yield EXACT `p0` per seat,
        //    EXACT `sum_ev == N * p0`, and EXACT `0.0000%` NashConv on BOTH `PDRPFVN3-ICM` AND legacy `v2`!
        for (stacks, payouts) in [
            (vec![2000, 2000, 2000, 2000], vec![1.0; 4]),
            (vec![2000, 2000, 2000, 2000], vec![1e8; 4]),
            (vec![2000, 1500, 1000, 500], vec![0.1; 4]),
            (vec![2000, 2000, 2000, 2000, 2000, 2000], vec![0.5; 6]),
        ] {
            let n = stacks.len();
            let p0 = payouts[0];
            let pool = p0 * n as f64;
            let sp = MttPreflopSpot::new(stacks.clone(), 50, 100, 0, 0, payouts.clone());
            for (tag, net) in [("PFVN3", &v3_nz), ("legacy_v2", &base_v2)] {
                let sol = solve_mtt_preflop(sp.clone(), net, Some(&eq_tbl), 12).unwrap();
                let sum_ev: f64 = sol.eq_ev.iter().sum();
                assert!(
                    (sum_ev - pool).abs() <= 1e-12 * pool,
                    "R9 P0-1 {tag} N={n} flat p0={p0:e}: sum_ev={sum_ev:.12e} != pool={pool:.12e}"
                );
                assert!(
                    sol.total_exploitability_pct <= 1e-10,
                    "R9 P0-1 {tag} N={n} flat p0={p0:e}: NashConv={:.8}% > 0",
                    sol.total_exploitability_pct
                );
                for s in 0..n {
                    assert!(
                        (sol.eq_ev[s] - p0).abs() <= 1e-12 * p0,
                        "R9 P0-1 {tag} N={n} flat seat {s}: eq={:.12e} != {p0:.12e}",
                        sol.eq_ev[s]
                    );
                }
                if tag == "PFVN3" {
                    audit_mtt_leaf_g6_backup(&sp, net, &sol).unwrap_or_else(|e| {
                        panic!("R9 P0-1 PFVN3 N={n} flat p0={p0:e} G6 audit failed: {e}")
                    });
                }
            }
        }

        // 2. Astra R9 P2-3 & P1-7A/B: G6 bounds check (no panic) + strict zero-reach range & reach checks!
        let sp3 = MttPreflopSpot::new(vec![2000, 2000, 2000], 50, 100, 0, 50, vec![0.65, 0.35]);
        let sol3 = solve_mtt_preflop(sp3.clone(), &v3_nz, Some(&eq_tbl), 8).unwrap();
        audit_mtt_leaf_g6_backup(&sp3, &v3_nz, &sol3).expect("clean sol3 G6 must pass");

        // (a) P2-3: out-of-bounds `oop_seat = n` MUST return `Err(...)` (NOT panic!)
        let mut bad_seat = sol3.clone();
        bad_seat.flop_leaves[0].oop_seat = 3;
        assert!(
            audit_mtt_leaf_g6_backup(&sp3, &v3_nz, &bad_seat).is_err(),
            "R9 P2-3: oop_seat = n must return Err without panicking"
        );

        // (b) P1-7A: structurally zero-reach seat with `oop_range_169.fill(0.001)` MUST be rejected!
        let mut bad_zrange = sol3.clone();
        let target_key = bad_zrange.flop_leaves[0].key.clone();
        let first_tag = target_key.split('-').next().unwrap().to_string();
        {
            let root_idx = bad_zrange.by_key[""];
            let root_dec = &mut bad_zrange.decisions[root_idx];
            let a_idx = root_dec
                .actions
                .iter()
                .position(|a| a.short_tag() == first_tag)
                .unwrap();
            let other_idx = if a_idx == 0 { 1 } else { 0 };
            for c in 0..NUM_CLASSES_169 {
                let old = root_dec.action_probs[a_idx * NUM_CLASSES_169 + c];
                root_dec.action_probs[a_idx * NUM_CLASSES_169 + c] = 0.0;
                root_dec.action_probs[other_idx * NUM_CLASSES_169 + c] += old;
            }
        }
        for lf in &mut bad_zrange.flop_leaves {
            if lf.key == target_key || lf.key.starts_with(&format!("{first_tag}-")) {
                lf.reach_prob = 0.0;
                lf.leaf_mean_uo = 0.0;
                lf.leaf_mean_ui = 0.0;
                lf.leaf_bystander_u.fill(0.0);
                lf.oop_range_169.fill(0.0);
                lf.ip_range_169.fill(0.0);
            }
        }
        // Corrupt the zero-reach leaf's range with small 0.001 noise (previously slipped past `tol = 0.002`!)
        let lf0 = &mut bad_zrange.flop_leaves[0];
        lf0.oop_range_169.fill(0.001);
        lf0.ip_range_169.fill(0.001);
        assert!(
            audit_mtt_leaf_g6_backup(&sp3, &v3_nz, &bad_zrange).is_err(),
            "R9 P1-7A: zero-reach leaf with 0.001 range corruption MUST be rejected!"
        );

        // (c) P1-7B: near-zero `expected_reach = 8e-13`, `exported = 1.6e-12` MUST be rejected!
        let mut bad_zreach = bad_zrange.clone();
        bad_zreach.flop_leaves[0].oop_range_169.fill(0.0);
        bad_zreach.flop_leaves[0].ip_range_169.fill(0.0);
        // Set tiny positive reach `expected_reach ~ 8e-13` on root branch by setting root action prob to ~8e-13
        {
            let root_idx = bad_zreach.by_key[""];
            let root_dec = &mut bad_zreach.decisions[root_idx];
            let a_idx = root_dec
                .actions
                .iter()
                .position(|a| a.short_tag() == first_tag)
                .unwrap();
            let other_idx = if a_idx == 0 { 1 } else { 0 };
            for c in 0..NUM_CLASSES_169 {
                root_dec.action_probs[a_idx * NUM_CLASSES_169 + c] = 8e-13_f32;
                root_dec.action_probs[other_idx * NUM_CLASSES_169 + c] =
                    (root_dec.action_probs[other_idx * NUM_CLASSES_169 + c] - 8e-13_f32).max(0.0);
            }
        }
        bad_zreach.flop_leaves[0].reach_prob = 1.6e-12;
        assert!(
            audit_mtt_leaf_g6_backup(&sp3, &v3_nz, &bad_zreach).is_err(),
            "R9 P1-7B: near-zero leaf with exported reach_prob=1.6e-12 > 1e-12 MUST be rejected!"
        );

        // 3. Carbon R10 P1-D: Positive payout scaling (`payouts -> a * payouts` at `2^-60`, `1e-10`, `1e-18`)
        //    MUST yield identical equilibrium frequencies, normalized EVs, and NashConv on BOTH `PFVN3` and legacy `v2`!
        let sp_sc1 = MttPreflopSpot::new(vec![5000, 3000, 2000], 50, 100, 0, 0, vec![0.65, 0.35]);
        for &(a, ev_tol) in &[
            (2.0_f64.powi(-60), 1e-12_f64),
            (1e-10_f64, 1e-6_f64),
            (1e-18_f64, 1e-6_f64),
        ] {
            let sp_sca = MttPreflopSpot::new(
                vec![5000, 3000, 2000],
                50,
                100,
                0,
                0,
                vec![0.65 * a, 0.35 * a],
            );
            for (tag, net) in [("PFVN3", &v3_nz), ("legacy_v2", &base_v2)] {
                let s1 = solve_mtt_preflop(sp_sc1.clone(), net, Some(&eq_tbl), 10).unwrap();
                let sa = solve_mtt_preflop(sp_sca.clone(), net, Some(&eq_tbl), 10).unwrap();
                for s in 0..3 {
                    assert!(
                        (sa.eq_ev[s] / a - s1.eq_ev[s]).abs() < ev_tol,
                        "R10 P1-D {tag} scale={a:.1e} seat {s}: {:.12} vs {:.12} (tol={ev_tol:.1e})",
                        sa.eq_ev[s] / a,
                        s1.eq_ev[s]
                    );
                }
                let f1 = &s1.decision("").unwrap().action_freqs;
                let fa = &sa.decision("").unwrap().action_freqs;
                for (x, y) in f1.iter().zip(fa.iter()) {
                    assert!(
                        (x - y).abs() < 1e-5,
                        "R10 P1-D {tag} scale={a:.1e} root freq diverged: {fa:?} vs {f1:?}"
                    );
                }
            }
        }

        // 4. Neon P1-3 & P2-1: Ultra-small non-flat scale (`1e-45`) preserves exact equilibrium & G6,
        //    AND flat `N=4` payouts at `0.1`, `0.3`, `1.0` stay exact uniform with ZERO 1-ULP drift!
        let sp_4ref = MttPreflopSpot::new(vec![2000, 1500, 1000, 500], 50, 100, 0, 0, vec![0.65, 0.35]);
        let sp_4tiny = MttPreflopSpot::new(vec![2000, 1500, 1000, 500], 50, 100, 0, 0, vec![0.65e-45, 0.35e-45]);
        let sol_4ref = solve_mtt_preflop(sp_4ref, &v3_nz, Some(&eq_tbl), 8).unwrap();
        let sol_4tiny = solve_mtt_preflop(sp_4tiny.clone(), &v3_nz, Some(&eq_tbl), 8).unwrap();
        audit_mtt_leaf_g6_backup(&sp_4tiny, &v3_nz, &sol_4tiny)
            .expect("Neon P1-3: 1e-45 4-max bubble MUST pass G6 without 1e-30 floor contradiction!");
        for (x, y) in sol_4ref
            .decision("")
            .unwrap()
            .action_freqs
            .iter()
            .zip(sol_4tiny.decision("").unwrap().action_freqs.iter())
        {
            assert!(
                (x - y).abs() < 1e-5,
                "Neon P1-3 1e-45 4-max bubble root freq diverged: {x:.6} vs {y:.6}"
            );
        }
        for &p_flat in &[0.1_f64, 0.3_f64, 1.0_f64] {
            let sp_fl = MttPreflopSpot::new(vec![2000; 4], 50, 100, 0, 0, vec![p_flat; 4]);
            let sol_fl = solve_mtt_preflop(sp_fl, &v3_nz, Some(&eq_tbl), 10).unwrap();
            let f0 = sol_fl.decision("").unwrap().action_freqs[0];
            assert!(
                (f0 - 0.5).abs() < 1e-9,
                "Neon P2-1 flat N=4 p={p_flat} drifted off exact 0.5 uniform: CO F={f0:.6}"
            );
        }
    }

    #[test]
    fn small_icm_three_bet_option_conserves_utility_and_passes_g6_audit() {
        let eq_tbl = compute_preflop_equity_table(400, 2026_1231);
        let mut pvn = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);
        pvn.version = 3;
        pvn.icm_v3 = Some(crate::preflop_vnet::PreflopIcmAdapterV3::zero_init(
            pvn.global_h,
            pvn.combo_h,
        ));
        let spot = MttPreflopSpot::new(
            vec![5000, 3500, 2000],
            50,
            100,
            0,
            100,
            vec![0.65, 0.35],
        )
        .with_small_three_bet_mult(Some(2.05));
        let sol =
            solve_mtt_preflop(spot.clone(), &pvn, Some(&eq_tbl), 25).expect("solve with small 3-bet");
        let sum_ev: f64 = sol.eq_ev.iter().sum();
        assert!(
            (sum_ev - 1.0).abs() < 1e-12,
            "3-max with small 3-bet must conserve pool exactly: sum_ev={sum_ev:.15}"
        );
        let has_dual_3b = sol.decisions.iter().any(|d| {
            d.actions
                .iter()
                .filter(|a| matches!(a, MttPreflopAction::ThreeBet(_)))
                .count()
                >= 2
        });
        assert!(
            has_dual_3b,
            "expected decision nodes with both small and standard 3-bet sizes"
        );
        audit_mtt_leaf_g6_backup(&spot, &pvn, &sol)
            .expect("G6 audit must pass cleanly with dual 3-bet sizes");
    }

    #[test]
    fn raked_cash_preflop_nfnd_reduces_table_ev_and_preserves_bystanders() {
        let eq_tbl = compute_preflop_equity_table(400, 2026_1231);
        let mut pvn = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);
        pvn.version = 3;
        pvn.icm_v3 = Some(crate::preflop_vnet::PreflopIcmAdapterV3::zero_init(
            pvn.global_h,
            pvn.combo_h,
        ));
        // 3-max 100BB cash: BTN vs SB vs BB (zero ante)
        let base_spot = MttPreflopSpot::new(vec![10_000, 10_000, 10_000], 50, 100, 0, 0, vec![1.0]);
        let raked_spot = base_spot
            .clone()
            .with_rake(RakeConfig::new(0.05, 400.0).unwrap());

        let sol_unraked =
            solve_mtt_preflop(base_spot, &pvn, Some(&eq_tbl), 30).expect("unraked solve");
        let sol_raked =
            solve_mtt_preflop(raked_spot.clone(), &pvn, Some(&eq_tbl), 30).expect("raked solve");

        let sum_unraked: f64 = sol_unraked.eq_ev.iter().sum();
        let sum_raked: f64 = sol_raked.eq_ev.iter().sum();
        assert!(
            (sum_unraked - 1.0).abs() < 1e-12,
            "unraked 3-max cash must conserve 1.0: {sum_unraked}"
        );
        assert!(
            sum_raked < 0.9999 && sum_raked > 0.95,
            "raked 3-max cash must lose exact rake to house: sum_raked={sum_raked}"
        );
        // Verify NFND on uncontested preflop fold win: zero rake charged when everyone folds to BB
        let fs_walk = vec![10_000.0, 9_950.0, 10_050.0];
        let u_walk = raked_spot
            .eval_terminal_with_rake(&fs_walk, &[0, 50, 100], &[0, 50, 100], true)
            .unwrap();
        let sum_walk: f64 = u_walk.iter().sum();
        assert!(
            (sum_walk - 1.0).abs() < 1e-12,
            "NFND uncontested walk must charge 0 rake: sum={sum_walk}"
        );
        // Verify showdown all-in charges exact capped rake (5% of 200BB = 10BB -> capped at 4BB = 400 chips)
        let fs_ai = vec![10_000.0, 20_000.0, 0.0];
        let u_ai = raked_spot
            .eval_terminal_with_rake(&fs_ai, &[0, 10_000, 10_000], &[0, 10_000, 10_000], false)
            .unwrap();
        assert!((u_ai[0] - 10_000.0 / 30_000.0).abs() < 1e-12, "bystander unaffected");
        assert!((u_ai[1] - 19_600.0 / 30_000.0).abs() < 1e-12, "winner pays 4BB cap");
        assert!((u_ai[2] - 0.0).abs() < 1e-12, "loser keeps 0");
    }

    #[test]
    fn cash_6max_zero_fold_drift_and_no_offpath_3bet_collapse() {
        let eq_tbl = compute_preflop_equity_table(400, 2026_1231);
        let mut pvn = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);
        pvn.version = 3;
        pvn.icm_v3 = Some(crate::preflop_vnet::PreflopIcmAdapterV3::zero_init(
            pvn.global_h,
            pvn.combo_h,
        ));
        let bb = 100u32;
        let mut spot = MttPreflopSpot::new(vec![100 * bb; 6], 50, bb, 0, 0, vec![1.0])
            .with_rake(RakeConfig::new(0.05, 4.0 * bb as f32).unwrap().with_no_flop_no_drop(true))
            .with_fgs_depth(0)
            .with_allow_any_seat_limp(false);
        spot.allow_sb_limp = false;
        spot.open_sizes_by_seat = Some(vec![2.5, 2.5, 2.5, 2.5, 3.0, 3.0]);
        spot.three_bet_mult_ip = 3.6;
        spot.three_bet_mult_oop = 4.6;
        spot.four_bet_mult = 2.25;
        spot.max_allin_players = 2;

        // 100 = coach preflop iteration cap. At ~35 iterations HJ's 3-bet is still a transient
        // (it is ~4% from ~60 iterations on with the smoothed regret normalization).
        let sol = solve_mtt_preflop(spot, &pvn, Some(&eq_tbl), 100).expect("6-max cash solve");
        let scale = sol.spot.total_table_chips() / sol.spot.big_blind as f64;

        // 1. Per-seat open sizing & exact zero bystander card-removal drift on Fold EVs
        let expected_rfi = [
            ("", 0usize, 250u32, 0.0f64),
            ("F", 1, 250, 0.0),
            ("F-F", 2, 250, 0.0),
            ("F-F-F", 3, 250, 0.0),
            ("F-F-F-F", 4, 300, -0.5),
        ];
        for (key, seat, exp_open, exp_fold_bb) in expected_rfi {
            let dec = sol.decision(key).expect("missing RFI node");
            assert!(
                dec.actions.contains(&MttPreflopAction::Open(exp_open)),
                "seat {} expected Open({exp_open}), got {:?}",
                dec.seat_name,
                dec.actions
            );
            let su = sol.starting_equities[seat];
            for c in 0..NUM_CLASSES_169 {
                let fold_ev_bb = (dec.action_ev_169[c] - su) * scale;
                assert!(
                    (fold_ev_bb - exp_fold_bb).abs() < 1e-6,
                    "seat {} class {c} Fold EV drifted: {fold_ev_bb:.8} vs {exp_fold_bb:.4}",
                    dec.seat_name
                );
            }
        }

        // 2. Neither HJ vs UTG nor BTN vs CO 3-bet collapses into 0% off-path cold-allin trap
        for (key, label) in [("O250", "HJ vs UTG"), ("F-F-O250", "BTN vs CO")] {
            let dec = sol.decision(key).expect("missing vs-open node");
            let tb_idx = dec
                .actions
                .iter()
                .position(|a| matches!(a, MttPreflopAction::ThreeBet(_)))
                .expect("expected 3-bet action");
            let tb_freq = dec.action_freqs[tb_idx];
            assert!(
                tb_freq > 0.015,
                "{label} 3-bet collapsed to {:.2}% (actions={:?}, freqs={:?})",
                tb_freq * 100.0,
                dec.actions,
                dec.action_freqs
            );
        }
    }

    #[test]
    fn raked_preflop_is_scale_invariant_across_chip_units() {
        let eq_tbl = compute_preflop_equity_table(400, 2026_1231);
        let mut pvn = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);
        pvn.version = 3;
        pvn.icm_v3 = Some(crate::preflop_vnet::PreflopIcmAdapterV3::zero_init(
            pvn.global_h,
            pvn.combo_h,
        ));
        let mk = |bb: u32| {
            let mut spot = MttPreflopSpot::new(vec![100 * bb; 3], bb / 2, bb, 0, 0, vec![1.0])
                .with_rake(
                    RakeConfig::new(0.05, 4.0 * bb as f32)
                        .unwrap()
                        .with_no_flop_no_drop(true),
                )
                .with_fgs_depth(0)
                .with_stack_adaptive_3bet(true)
                .with_allow_any_seat_limp(false);
            spot.open_size_bb = 2.5;
            spot.allow_sb_limp = false;
            spot.max_allin_players = 2;
            spot
        };
        let sol200 = solve_mtt_preflop(mk(200), &pvn, Some(&eq_tbl), 30).unwrap();
        let sol400 = solve_mtt_preflop(mk(400), &pvn, Some(&eq_tbl), 30).unwrap();
        assert_eq!(sol200.decisions.len(), sol400.decisions.len());
        let scale200 = sol200.spot.total_table_chips() / 200.0;
        let scale400 = sol400.spot.total_table_chips() / 400.0;
        for (d2, d4) in sol200.decisions.iter().zip(sol400.decisions.iter()) {
            assert_eq!(d2.actions.len(), d4.actions.len());
            for (&f2, &f4) in d2.action_freqs.iter().zip(d4.action_freqs.iter()) {
                assert!(
                    (f2 - f4).abs() < 1e-10,
                    "freq drift at {} vs {}: {f2} vs {f4}",
                    d2.key,
                    d4.key
                );
            }
            let su2 = sol200.starting_equities[d2.seat];
            let su4 = sol400.starting_equities[d4.seat];
            for (&e2, &e4) in d2.action_ev_169.iter().zip(d4.action_ev_169.iter()) {
                let bb2 = (e2 - su2) * scale200;
                let bb4 = (e4 - su4) * scale400;
                assert!(
                    (bb2 - bb4).abs() < 1e-9,
                    "EV drift at {} vs {}: {bb2} vs {bb4}",
                    d2.key,
                    d4.key
                );
            }
        }
    }

    #[test]
    fn gate_m5_flop3_g6_conservation_nonzero_telescoping_aa_non_lockout_and_g1() {
        use std::str::FromStr;
        let eq_tbl = compute_preflop_equity_table(300, 2026_1231);
        let mut pvn = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);
        pvn.version = 3;
        pvn.icm_v3 = Some(crate::preflop_vnet::PreflopIcmAdapterV3::zero_init(
            pvn.global_h,
            pvn.combo_h,
        ));
        let pvn_3w = MultiwayPreflopFlopAvgNet::neutral_test_model(&eq_tbl);

        // 0. Validation gate: `max_flop_players` must be in 2..=3 and `<= max_allin_players`!
        let mut bad_sp = MttPreflopSpot::new(vec![3000; 4], 50, 100, 0, 100, vec![0.65, 0.35]);
        bad_sp.max_allin_players = 2;
        bad_sp.max_flop_players = 3;
        assert!(
            bad_sp.validate().is_err(),
            "max_flop_players > max_allin_players MUST fail validate()"
        );
        bad_sp.max_flop_players = 4;
        assert!(
            bad_sp.validate().is_err(),
            "max_flop_players == 4 MUST fail validate()"
        );

        // 1. Gate M5 G6 per-leaf conservation (`< 1e-12 * Pool`) across 3-max, 6-max FT,
        //    6-max `legend_season`, 7-seat Sat, 9-max WSOP FT, and flat payouts!
        let regimes: Vec<(&str, MttPreflopSpot)> = vec![
            (
                "3max_bubble",
                MttPreflopSpot::new(vec![5000, 3500, 2000], 50, 100, 0, 100, vec![0.65, 0.35])
                    .with_max_flop_players(3),
            ),
            (
                "6max_ft",
                MttPreflopSpot::new(
                    vec![3000, 2800, 3500, 4200, 2500, 3200],
                    50,
                    100,
                    0,
                    100,
                    vec![60.0, 45.0, 30.0, 22.0, 15.0, 8.0],
                )
                .with_max_flop_players(3),
            ),
            (
                "6max_legend_season",
                MttPreflopSpot::new(
                    vec![20000; 6],
                    300,
                    600,
                    150,
                    0,
                    vec![80.0, 55.0, 43.0, 40.0, 22.0, 0.0],
                )
                .with_max_flop_players(3),
            ),
            (
                "7seat_sat",
                MttPreflopSpot::new(
                    vec![4000, 3200, 2600, 5100, 1800, 2900, 3400],
                    50,
                    100,
                    0,
                    100,
                    vec![100.0; 5],
                )
                .with_max_flop_players(3),
            ),
            (
                "9max_wsop_ft",
                MttPreflopSpot::new(
                    vec![4000, 3500, 3000, 4500, 2800, 3200, 5000, 2400, 3600],
                    50,
                    100,
                    0,
                    100,
                    vec![1000.0, 600.0, 420.0, 300.0, 220.0, 170.0, 130.0, 100.0, 80.0],
                )
                .with_max_flop_players(3),
            ),
            (
                "4max_flat_100",
                MttPreflopSpot::new(vec![3000; 4], 50, 100, 0, 100, vec![100.0; 4])
                    .with_max_flop_players(3),
            ),
        ];
        for (name, sp) in &regimes {
            let t_reg = Instant::now();
            let sol = solve_mtt_preflop_with_3way_net(
                sp.clone(),
                &pvn,
                Some(&pvn_3w),
                Some(&eq_tbl),
                if sp.num_players() >= 7 { 3 } else if sp.num_players() == 6 { 5 } else { 10 },
            )
            .unwrap_or_else(|e| panic!("M5 solve failed on {name}: {e}"));
            let ms_solve = t_reg.elapsed().as_secs_f64() * 1000.0;
            assert!(
                sol.num_flop3_leaves > 0,
                "M5 {name} must generate > 0 Flop3 leaves (got 0)"
            );
            let t_aud = Instant::now();
            let (hull_e, cons_e, seat_e) =
                audit_mtt_leaf_g6_backup_with_3way_net(sp, &pvn, Some(&pvn_3w), &sol)
                    .unwrap_or_else(|e| panic!("M5/G6 audit failed on {name}: {e}"));
            let ms_aud = t_aud.elapsed().as_secs_f64() * 1000.0;
            let pool: f64 = sp.payouts.iter().take(sp.num_players()).sum();
            eprintln!(
                "[Gate M5 {name}] nodes={} hu={} flop3={} solve={ms_solve:.0}ms audit={ms_aud:.0}ms hull={hull_e:.2e} cons={cons_e:.2e} seat={seat_e:.2e}",
                sol.num_tree_nodes, sol.num_hu_flop_leaves, sol.num_flop3_leaves
            );
            assert!(cons_e < 1e-12 * pool.abs(), "M5 {name} cons_e={cons_e:.3e}");
            if *name == "4max_flat_100" {
                assert!(sol.total_exploitability_pct < 1e-10);
                for &ev in &sol.eq_ev {
                    assert!((ev - 100.0).abs() < 1e-11, "flat EV={ev} != 100.0");
                }
            }
        }

        // 2. Astra P0-R2-1 Non-Zero Constant-Payoff Telescoping Test (`u_floor = 0, U_s === 100.0`!):
        //    Specifically includes `CO = KK, BTN = KK, SB = Fold, BB = AA` across `N = 3, 4, 6`!
        let kk_idx = crate::preflop_solver::class169_from_cards(
            pokedr_core::Card::from_str("Ks").unwrap(),
            pokedr_core::Card::from_str("Kh").unwrap(),
        );
        let aa_idx = crate::preflop_solver::class169_from_cards(
            pokedr_core::Card::from_str("As").unwrap(),
            pokedr_core::Card::from_str("Ah").unwrap(),
        );
        for &n_p in &[3usize, 4, 6] {
            let sp = MttPreflopSpot::new(vec![3000; n_p], 50, 100, 0, 100, vec![100.0; n_p])
                .with_max_flop_players(3);
            let (total_c, live_b) = sp.posted_commits_and_live();
            let hi = live_b.iter().copied().max().unwrap_or(0);
            let root_st = BuildState {
                next_seat: 0,
                total_commits: total_c,
                live_bets: live_b,
                folded: 0,
                allin: 0,
                acted_since_raise: 0,
                highest_live_bet: hi,
                last_full_raise_bet: hi,
                last_full_raise_inc: sp.big_blind,
                cannot_reopen_mask: 0,
                num_raises: 0,
                last_raiser: None,
                caller_count: 0,
            };
            let mut nodes = Vec::new();
            build_mtt_tree(&mut nodes, &sp, root_st, String::new()).unwrap();
            finalize_flop3_nodes(&mut nodes, &sp).unwrap();
            let n_nodes = nodes.len();
            let mut class_prob = [0.0f64; NUM_CLASSES_169];
            for c in 0..NUM_CLASSES_169 {
                class_prob[c] = class169_combo_count(c) as f64 / 1326.0;
            }
            let mut reaches = vec![vec![[1.0f64; NUM_CLASSES_169]; n_p]; n_nodes];
            let mut masses = vec![vec![1.0f64; n_p]; n_nodes];
            let mut strats: Vec<Option<Vec<[f64; NUM_CLASSES_169]>>> = vec![None; n_nodes];
            for nid in 0..n_nodes {
                if let MttNodeKind::Decision {
                    seat,
                    ref actions,
                    ref children,
                } = nodes[nid].kind
                {
                    let na = actions.len();
                    let mut st_p = vec![[0.0f64; NUM_CLASSES_169]; na];
                    let co_seat = n_p.saturating_sub(4);
                    let btn_seat = n_p.saturating_sub(3);
                    let sb_seat = n_p - 2;
                    for c in 0..NUM_CLASSES_169 {
                        if n_p >= 4
                            && seat == co_seat
                            && nodes[nid].key.chars().all(|ch| ch == 'F' || ch == '-')
                        {
                            if c == kk_idx {
                                if let Some(oi) = actions
                                    .iter()
                                    .position(|a| matches!(a, MttPreflopAction::Open(_)))
                                {
                                    st_p[oi][c] = 1.0;
                                    continue;
                                }
                            }
                            st_p[0][c] = 1.0;
                        } else if n_p >= 4
                            && seat == btn_seat
                            && actions.contains(&MttPreflopAction::Call)
                            && c == kk_idx
                        {
                            let ci = actions
                                .iter()
                                .position(|a| *a == MttPreflopAction::Call)
                                .unwrap();
                            st_p[ci][c] = 1.0;
                        } else if n_p >= 4
                            && seat == sb_seat
                            && actions.contains(&MttPreflopAction::Fold)
                        {
                            st_p[0][c] = 1.0;
                        } else {
                            let mut sw = 0.0f64;
                            for a in 0..na {
                                let w = 0.1 + (((nid * 31 + c * 17 + a * 13) % 97) as f64) / 97.0;
                                st_p[a][c] = w;
                                sw += w;
                            }
                            for a in 0..na {
                                st_p[a][c] /= sw;
                            }
                        }
                    }
                    for (a, &cid) in children.iter().enumerate() {
                        for s in 0..n_p {
                            if s == seat {
                                let mut m = 0.0f64;
                                for c in 0..NUM_CLASSES_169 {
                                    let rc = reaches[nid][seat][c] * st_p[a][c];
                                    reaches[cid][seat][c] = rc;
                                    m += class_prob[c] * rc;
                                }
                                masses[cid][seat] = m;
                            } else {
                                reaches[cid][s] = reaches[nid][s];
                                masses[cid][s] = masses[nid][s];
                            }
                        }
                    }
                    strats[nid] = Some(st_p);
                }
            }
            // Critically: pass `u_floor = [0.0; n_p]` so every terminal evaluates non-zero `U === 100.0`!
            let mut vals = vec![vec![[0.0f64; NUM_CLASSES_169]; n_p]; n_nodes];
            eval_mtt_terminals(
                &nodes,
                &reaches,
                &masses,
                &eq_tbl,
                &pvn,
                Some(&pvn_3w),
                &vec![0.0; n_p],
                &mut vals,
            );
            // Track which subtrees contain `AllIn2`/`AllIn3`/`allin_shover` (on `N >= 4`, legacy
            // `AllIn2` uses 3-seat exact bystander measure vs factorized active measure; on `N == 3`
            // ALL subtrees telescope to `< 1e-11`, and on `N >= 4` ALL `Deterministic/HuFlop/Flop3`
            // subtrees MUST telescope to `< 1e-11` across all 169 classes, incl. `CO=KK, BTN=KK, BB=AA`!).
            let mut has_allin_subtree = vec![false; n_nodes];
            for nid in (0..n_nodes).rev() {
                has_allin_subtree[nid] = match &nodes[nid].kind {
                    MttNodeKind::AllIn2 { .. } | MttNodeKind::AllIn3 { .. } => true,
                    MttNodeKind::Deterministic { allin_shover, .. } => allin_shover.is_some(),
                    MttNodeKind::Decision { children, .. } => {
                        children.iter().any(|&cid| has_allin_subtree[cid])
                    }
                    _ => false,
                };
            }
            let mut checked_bb_overcall = false;
            let mut checked_flop3_nodes = 0usize;
            for nid in (0..n_nodes).rev() {
                if let MttNodeKind::Decision {
                    seat,
                    ref actions,
                    ref children,
                } = nodes[nid].kind
                {
                    let st_p = strats[nid].as_ref().unwrap();
                    if let (Some(fi), Some(ci)) = (
                        actions.iter().position(|a| *a == MttPreflopAction::Fold),
                        actions.iter().position(|a| *a == MttPreflopAction::Call),
                    ) {
                        let f_cid = children[fi];
                        let c_cid = children[ci];
                        let check_strict = n_p == 3 || (!has_allin_subtree[f_cid] && !has_allin_subtree[c_cid]);
                        if check_strict {
                            if matches!(nodes[c_cid].kind, MttNodeKind::Flop3(_)) {
                                checked_flop3_nodes += 1;
                            }
                            for c in 0..NUM_CLASSES_169 {
                                let ev_f = vals[f_cid][seat][c];
                                let ev_c = vals[c_cid][seat][c];
                                let diff = (ev_c - ev_f).abs();
                                assert!(
                                    diff < 1e-11,
                                    "Astra P0-R2-1 telescoping FAILED on N={n_p} key={:?} seat={seat} c={c}: ev_c={ev_c:.12} ev_f={ev_f:.12} diff={diff:.3e}",
                                    nodes[nid].key
                                );
                                if seat == n_p - 1
                                    && c == aa_idx
                                    && ev_f.abs() > 1e-6
                                    && matches!(nodes[c_cid].kind, MttNodeKind::Flop3(_))
                                {
                                    checked_bb_overcall = true;
                                }
                            }
                        }
                    }
                    for s in 0..n_p {
                        vals[nid][s].fill(0.0);
                    }
                    for (a, &cid) in children.iter().enumerate() {
                        for s in 0..n_p {
                            if s == seat {
                                for c in 0..NUM_CLASSES_169 {
                                    vals[nid][seat][c] += st_p[a][c] * vals[cid][seat][c];
                                }
                            } else {
                                for c in 0..NUM_CLASSES_169 {
                                    vals[nid][s][c] += vals[cid][s][c];
                                }
                            }
                        }
                    }
                }
            }
            assert!(
                checked_bb_overcall && checked_flop3_nodes > 0,
                "Expected non-zero BB=AA overcall into Flop3 check on N={n_p} (checked_flop3_nodes={checked_flop3_nodes})"
            );
            eprintln!(
                "[Gate M5 Telescoping N={n_p}] PASS (<1e-11 across all 169 classes, flop3_nodes={checked_flop3_nodes}, BB=AA vs CO=KK/BTN=KK verified!)"
            );
        }

        // 3. Exact `AA` Non-Lockout Tests across ALL 3 adversarial prior-investor sequences!
        let check_no_prior_investor_lockout = |label: &str, sp: &MttPreflopSpot| {
            let (total_c, live_b) = sp.posted_commits_and_live();
            let hi = live_b.iter().copied().max().unwrap_or(0);
            let root_st = BuildState {
                next_seat: 0,
                total_commits: total_c,
                live_bets: live_b,
                folded: 0,
                allin: 0,
                acted_since_raise: 0,
                highest_live_bet: hi,
                last_full_raise_bet: hi,
                last_full_raise_inc: sp.big_blind,
                cannot_reopen_mask: 0,
                num_raises: 0,
                last_raiser: None,
                caller_count: 0,
            };
            let mut nodes = Vec::new();
            build_mtt_tree(&mut nodes, sp, root_st, String::new())
                .unwrap_or_else(|e| panic!("build_mtt_tree failed on {label}: {e}"));
            let max_c = sp.max_allin_players.clamp(2, 3);
            let mut found_fold_only = None;
            for nd in &nodes {
                if let MttNodeKind::Decision { seat, actions, .. } = &nd.kind {
                    if actions.len() == 1 && actions[0] == MttPreflopAction::Fold {
                        let n_p = sp.num_players();
                        let (_, posted_l) = sp.posted_commits_and_live();
                        let mut live_now = posted_l.clone();
                        let mut actor = 0usize;
                        let mut highest = live_now.iter().copied().max().unwrap_or(0);
                        let mut folded_m = 0u16;
                        for tag in nd.key.split('-').filter(|t| !t.is_empty()) {
                            while (folded_m & (1u16 << actor)) != 0 {
                                actor = (actor + 1) % n_p;
                            }
                            if tag == "F" {
                                folded_m |= 1u16 << actor;
                            } else if tag == "C" {
                                live_now[actor] = highest;
                            } else if let Some(rest) = tag
                                .strip_prefix("3B")
                                .or_else(|| tag.strip_prefix("4B"))
                                .or_else(|| tag.strip_prefix('O'))
                                .or_else(|| tag.strip_prefix('A'))
                            {
                                if let Ok(v) = rest.parse::<u32>() {
                                    live_now[actor] = v;
                                    highest = highest.max(v);
                                }
                            }
                            actor = (actor + 1) % n_p;
                        }
                        let live_voluntary = (0..n_p)
                            .filter(|&p| {
                                (folded_m & (1u16 << p)) == 0 && live_now[p] > posted_l[p]
                            })
                            .count();
                        // Whenever `<= max_contenders` live players have voluntarily invested, NO
                        // prior voluntary investor may EVER be locked out (Fold-only with AA)!
                        if live_now[*seat] > posted_l[*seat] && live_voluntary <= max_c {
                            found_fold_only = Some((nd.key.clone(), *seat, live_voluntary));
                            break;
                        }
                    }
                }
            }
            assert!(
                found_fold_only.is_none(),
                "Prior voluntary investor locked out (Fold-only with AA!) on {label}: {found_fold_only:?}"
            );
            nodes
        };
        // (a) Double incomplete short all-ins on `num_raises == 0`: UTG(150) AI -> CO Call -> BTN(180) AI -> SB/BB -> CO
        let n_a = check_no_prior_investor_lockout(
            "double_incomplete_short_ai",
            &MttPreflopSpot::new(
                vec![150, 3000, 180, 3000, 3000],
                50,
                100,
                0,
                0,
                vec![0.5, 0.3, 0.2],
            )
            .with_max_flop_players(3),
        );
        let sb_after_2ai = n_a.iter().find(|nd| nd.key == "A150-C-A180").expect("A150-C-A180 node");
        if let MttNodeKind::Decision { actions, .. } = &sb_after_2ai.kind {
            assert!(
                !actions.contains(&MttPreflopAction::Call),
                "SB cold-call MUST be blocked to reserve CO's slot on A150-C-A180: {actions:?}"
            );
        }
        let co_after_2ai = n_a
            .iter()
            .find(|nd| nd.key == "A150-C-A180-F-F")
            .expect("A150-C-A180-F-F CO node");
        if let MttNodeKind::Decision { actions, .. } = &co_after_2ai.kind {
            assert!(
                actions.contains(&MttPreflopAction::Call),
                "CO prior investor MUST be able to call with AA on A150-C-A180-F-F: {actions:?}"
            );
        }
        // (b) Open + incomplete short all-in: CO Open -> BTN(260) AI -> SB Call -> BB -> CO
        let mut sp_b =
            MttPreflopSpot::new(vec![3000, 260, 3000, 3000], 50, 100, 0, 0, vec![0.65, 0.35])
                .with_max_flop_players(3);
        sp_b.open_size_bb = 2.2;
        let n_b = check_no_prior_investor_lockout("open_plus_short_ai", &sp_b);
        let bb_after_open_ai = n_b
            .iter()
            .find(|nd| nd.key == "O220-A260-C")
            .expect("O220-A260-C BB node");
        if let MttNodeKind::Decision { actions, .. } = &bb_after_open_ai.kind {
            assert!(
                !actions.contains(&MttPreflopAction::Call),
                "BB cold-call MUST be blocked to reserve CO's slot on O220-A260-C: {actions:?}"
            );
        }
        let co_after_open_ai = n_b
            .iter()
            .find(|nd| nd.key == "O220-A260-C-F")
            .expect("O220-A260-C-F CO node");
        if let MttNodeKind::Decision { actions, .. } = &co_after_open_ai.kind {
            assert!(
                actions.contains(&MttPreflopAction::Call),
                "CO prior investor MUST be able to call with AA on O220-A260-C-F: {actions:?}"
            );
        }
        // (c) Open + 3B + cold-call: CO Open -> BTN 3B -> SB Cold-Call -> BB -> CO -> Flop3!
        let n_c = check_no_prior_investor_lockout(
            "open_3b_cold_call",
            &MttPreflopSpot::new(vec![3000; 4], 50, 100, 0, 100, vec![0.65, 0.35])
                .with_max_flop_players(3),
        );
        let bb_after_3b_cc = n_c
            .iter()
            .find(|nd| nd.key == "O220-3B660-C")
            .expect("O220-3B660-C BB node");
        if let MttNodeKind::Decision { actions, .. } = &bb_after_3b_cc.kind {
            assert!(
                !actions.contains(&MttPreflopAction::Call),
                "BB cold-call MUST be blocked to reserve CO's slot on O220-3B660-C: {actions:?}"
            );
        }
        let co_after_3b_cc = n_c
            .iter()
            .find(|nd| nd.key == "O220-3B660-C-F")
            .expect("O220-3B660-C-F CO node");
        if let MttNodeKind::Decision { actions, .. } = &co_after_3b_cc.kind {
            assert!(
                actions.contains(&MttPreflopAction::Call),
                "CO prior investor MUST be able to call with AA on O220-3B660-C-F: {actions:?}"
            );
        }
        let f3_3bp = n_c
            .iter()
            .find(|nd| nd.key == "O220-3B660-C-F-C")
            .expect("O220-3B660-C-F-C Flop3 leaf");
        assert!(
            matches!(f3_3bp.kind, MttNodeKind::Flop3(_) | MttNodeKind::Flop3Pending { .. }),
            "O220-3B660-C-F-C MUST route to Flop3!"
        );

        // 4. Gate M3 `G1` scale invariance on `solve_mtt_preflop_with_3way_net` with `Flop3`!
        let sp_base = MttPreflopSpot::new(
            vec![4500, 3200, 2400, 5000],
            50,
            100,
            0,
            100,
            vec![0.50, 0.30, 0.20],
        )
        .with_max_flop_players(3);
        let sp_scaled = MttPreflopSpot::new(
            vec![4500, 3200, 2400, 5000],
            50,
            100,
            0,
            100,
            vec![500_000.0, 300_000.0, 200_000.0],
        )
        .with_max_flop_players(3);
        let sol_b =
            solve_mtt_preflop_with_3way_net(sp_base, &pvn, Some(&pvn_3w), Some(&eq_tbl), 15)
                .unwrap();
        let sol_s =
            solve_mtt_preflop_with_3way_net(sp_scaled, &pvn, Some(&pvn_3w), Some(&eq_tbl), 15)
                .unwrap();
        for (a, b) in sol_b
            .decision("")
            .unwrap()
            .action_freqs
            .iter()
            .zip(sol_s.decision("").unwrap().action_freqs.iter())
        {
            assert!(
                (a - b).abs() < 1e-5,
                "Gate M3 G1 drift on Flop3 root: {a} vs {b}"
            );
        }
    }

    #[test]
    fn preflop_stop_config_stops_early_on_nashconv_target() {
        let eq_tbl = compute_preflop_equity_table(400, 2026_1231);
        let pvn = PreflopFlopAvgNet::neutral_test_model(&eq_tbl);
        // Compact 3-max 15BB spot converges rapidly well below max_iterations=200.
        let spot = MttPreflopSpot::new(
            vec![1_500, 1_500, 1_500],
            50,
            100,
            0,
            100,
            vec![0.5, 0.3, 0.2],
        );
        let target = 0.05; // 0.05% of prize pool
        let stop = MttPreflopStopConfig::until_converged(target, 200, None);
        let sol =
            solve_mtt_preflop_with_stop(spot, &pvn, None, Some(&eq_tbl), stop, None).unwrap();
        assert!(
            sol.iterations < 200,
            "expected early stop before 200 iters, ran {} (exp={:.4}%)",
            sol.iterations,
            sol.total_exploitability_pct
        );
        assert!(
            sol.total_exploitability_pct <= target,
            "stopped with exp={:.4}% > target={:.4}%",
            sol.total_exploitability_pct,
            target
        );
    }
}
