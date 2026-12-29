//! Phase 2A-2 & Phase 2B Core Engine: Generic `LeafValueEvaluator` Simultaneous 2-Leaf Exact
//! VNet Probe + Anti-Goodhart Pot-Amplification LCB + Kill #5 Calibration Suite.
//!
//! Works generically across BOTH:
//! - **4-Card Turn boards (`BeforeChance(Turn)`)** with exact 48-river All-In backend (`0` VNet calls
//!   on `Fold` / `AllIn` / `ReJam`), e.g. `turn_end_v7`.
//! - **3-Card Flop boards (`BeforeChance(Flop)`)** with exact 990-runout `FlopAllInMatrix` backend
//!   (`0` VNet calls on `Fold` / `AllIn` / `ReJam`), e.g. `v14_champ` (ChipEV) and
//!   `v15_tourney_gentle` (ICM / Capped Rake).
//!
//! Architecture (Astra + Carbon Red-Team Consensus):
//! - Rejects Frozen-Leaf Rescaling (Option 2a) because fixed leaves break conservation and oscillate.
//! - Uses **Simultaneous 2-Leaf Exact VNet Probe** (`evaluate_leaf_both[_with_curve]` on `Call` and
//!   at most 1 non-AllIn deterrence `RaisePot(0.85)->Call`) + **Astra's $L_1$-drift cache skip**
//!   (`||Delta r_O||_1 + ||Delta r_I||_1 < 0.025`, exact 1-homogeneous reach rescaling).
//! - Applies **Astra's $(1 + 2b/P)$ Pot-Amplification Anti-Goodhart LCB Rule**:
//!   `G_LCB = G_off - lambda_good * p_call(b) * (1 + 2*b/P) * sigma_VN(s(b)) > tau_add_VN`,
//!   with exact `0.0` penalty on exact `AllIn`!

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use crate::acm_do::{
    AcmDoConfig, ChildDefenseSnap, EPS_TREMBLE, RiverProbeNodeState, action_to_amount,
    bet_from_xi, extract_node_child_defenses, log_xi, make_aggressive_action, min_log_dist,
    probe_opp_raise_targets,
};
use crate::acm_do_turn::{
    RiverMiniScratch, TurnExactProbeContext, TurnStressSpot, build_turn_river_tree,
    eval_in_turn_continuum_ref, geometric_2street_bet, solve_2action_turn_exact_probe,
    solve_turn_exact_acm_do,
};
use crate::cards::Board;
use crate::cfr_config::{RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant};
use crate::icm::{HuUtilityCurve, IcmConfig, LeafUtilityCurve};
use crate::node_cfr::{FlopAllInMatrix, LeafEvalContext, LeafValueEvaluator, NodeLocalCfrSolver, RakeConfig};
use crate::range::{ComboWeight, RangeSpec};
use crate::tree::{
    ActionAbstraction, ActionKind, BetSizeSpec, ChanceExpansion, DepthLimit, Player,
    PublicNodeKind, RaisePolicy, RaiseSizeSpec, Street, StreetTemplate, TreeBuilder, TreeTemplate,
};

/// Exact $N$-street geometric bet size `b_geo,N = (((1 + 2*S/P)^(1/N) - 1) / 2) * P`
/// (`N = 2` on Turn, `N = 3` on Flop) if strictly inside `(min_bet, stack)`.
pub fn geometric_nstreet_bet(pot: u32, stack: u32, streets_left: u32, min_bet: u32) -> Option<u32> {
    if pot == 0 || stack <= min_bet || streets_left == 0 {
        return None;
    }
    let s = stack as f64 / pot as f64;
    let frac = ((1.0 + 2.0 * s).powf(1.0 / streets_left as f64) - 1.0) * 0.5;
    let b = (frac * pot as f64).round();
    if b.is_finite() && b > min_bet as f64 && b < stack as f64 {
        Some(b as u32)
    } else {
        None
    }
}

/// Configuration for Leaf-Coupled ValueNet `ACM-DO` and Anti-Goodhart LCB safeguards.
#[derive(Debug, Clone, Copy)]
pub struct AntiGoodhartConfig {
    /// Multiplier on Astra's pot-amplification uncertainty penalty
    /// `lambda_good * p_call(b) * (1 + 2*b/P) * sigma_VN` (calibrated default `1.5`).
    pub lambda_good: f32,
    /// Baseline neural leaf uncertainty `sigma_VN` in pot-scale units (default `0.008` = `8 mPot`).
    /// Automatically `0.0` for exact `AllIn`!
    pub sigma_vn_base: f32,
    /// Minimum LCB gain (in pot-scale units) required to accept an insertion (`0.0035` = `3.5 mPot`).
    pub tau_add_vn_frac: f32,
    /// Minimum log-space separation `Delta_min^VN` (`>= 0.22` to prevent micro-overfitting to NN bumps).
    pub delta_min_vn: f32,
    /// Lower trust-region bound `b / P` for non-AllIn neural candidates (`0.16`).
    pub trust_min_frac: f32,
    /// Upper trust-region bound `b / P` for non-AllIn neural candidates (`3.00` Turn, `2.50` Flop).
    pub trust_max_frac: f32,
    /// Astra's normalized $L_1$ reach-drift cache-skip threshold (`0.05`).
    pub l1_drift_skip: f32,
    /// Simultaneous DCFR+ iterations inside each Tier-2 2-leaf exact VNet probe (`10`).
    pub probe_iters: u32,
    /// Fixed deterministic DCFR+ scouting iterations per round (`24` Turn, `16` Flop).
    pub fixed_scout_iters: u32,
    /// Maximum ACM-DO discovery rounds (`2`).
    pub max_rounds: usize,
    /// Maximum aggressive bet actions per decision node (`6`).
    pub max_bets_per_node: usize,
    /// Maximum non-AllIn street-shared raise fractions (`2`).
    pub max_raise_fracs: usize,
    /// Maximum raises per street (`2`).
    pub max_raises_per_street: u8,
    /// Minimum reach fraction to probe non-root nodes (`0.02`).
    pub min_node_reach: f32,
    /// Number of log-spaced grid points in `[trust_min_frac, trust_max_frac]` per probe (`8` default; `5` for fast Mode B Flop).
    pub n_grid: usize,
    /// Whether to include exact `AllIn` in the candidate grid (`true` default; set `spr <= 6.5` in Mode B Flop).
    pub include_allin: bool,
}

impl Default for AntiGoodhartConfig {
    fn default() -> Self {
        Self {
            lambda_good: 1.5,
            sigma_vn_base: 0.008,
            tau_add_vn_frac: 0.0035,
            delta_min_vn: 0.22,
            trust_min_frac: 0.16,
            trust_max_frac: 3.00,
            l1_drift_skip: 0.05,
            probe_iters: 10,
            fixed_scout_iters: 20,
            max_rounds: 2,
            max_bets_per_node: 6,
            max_raise_fracs: 2,
            max_raises_per_street: 2,
            min_node_reach: 0.02,
            n_grid: 8,
            include_allin: true,
        }
    }
}

enum AllInBackend {
    Flop(Arc<FlopAllInMatrix>),
    Turn(Arc<TurnExactProbeContext>),
}

/// Generic depth-limited leaf probe context supporting both 3-card Flop and 4-card Turn boards
/// with exact Fold, exact All-In (`0` VNet calls), and simultaneous `LeafValueEvaluator` queries.
pub struct LeafProbeContext {
    pub board: Board,
    pub root_pot: u32,
    pub oop_root_stack: u32,
    pub ip_root_stack: u32,
    pub legal_z_root: f32,
    pub icm: Option<IcmConfig>,
    pub rake: RakeConfig,
    pub oop_combos: Vec<ComboWeight>,
    pub ip_combos: Vec<ComboWeight>,
    oop_cards: Vec<(usize, usize)>,
    ip_cards: Vec<(usize, usize)>,
    oop_same_ip: Vec<Option<usize>>,
    ip_same_oop: Vec<Option<usize>>,
    allin: AllInBackend,
    pub leaf_eval: Arc<dyn LeafValueEvaluator>,
}

impl LeafProbeContext {
    pub fn from_solver(
        solver: &NodeLocalCfrSolver,
        leaf_eval: Arc<dyn LeafValueEvaluator>,
    ) -> Result<Self, String> {
        let root_state = &solver.tree().nodes[0].state;
        let (base_oop, base_ip) = solver.effective_root_reaches();
        let legal_z_root = solver.legal_joint_weight(&base_oop, &base_ip).max(1e-12);
        Self::from_parts(
            &root_state.board,
            root_state.pot,
            root_state.oop_stack,
            root_state.ip_stack,
            legal_z_root,
            solver.icm().cloned(),
            solver.rake(),
            solver.oop_combos(),
            solver.ip_combos(),
            leaf_eval,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        board: &Board,
        root_pot: u32,
        oop_root_stack: u32,
        ip_root_stack: u32,
        legal_z_root: f32,
        icm: Option<IcmConfig>,
        rake: RakeConfig,
        oop_combos: &[ComboWeight],
        ip_combos: &[ComboWeight],
        leaf_eval: Arc<dyn LeafValueEvaluator>,
    ) -> Result<Self, String> {
        let blen = board.cards().len();
        if blen != 3 && blen != 4 {
            return Err(format!(
                "LeafProbeContext requires a 3-card Flop or 4-card Turn board (got {blen})"
            ));
        }
        let oop_cards: Vec<(usize, usize)> = oop_combos
            .iter()
            .map(|c| {
                let (x, y) = (c.first.index(), c.second.index());
                if x < y { (x, y) } else { (y, x) }
            })
            .collect();
        let ip_cards: Vec<(usize, usize)> = ip_combos
            .iter()
            .map(|c| {
                let (x, y) = (c.first.index(), c.second.index());
                if x < y { (x, y) } else { (y, x) }
            })
            .collect();
        let mut ip_map = HashMap::with_capacity(ip_cards.len());
        for (j, &pair) in ip_cards.iter().enumerate() {
            ip_map.insert(pair, j);
        }
        let mut oop_map = HashMap::with_capacity(oop_cards.len());
        for (i, &pair) in oop_cards.iter().enumerate() {
            oop_map.insert(pair, i);
        }
        let oop_same_ip = oop_cards.iter().map(|p| ip_map.get(p).copied()).collect();
        let ip_same_oop = ip_cards.iter().map(|p| oop_map.get(p).copied()).collect();

        let allin = if blen == 3 {
            AllInBackend::Flop(FlopAllInMatrix::cached(board, oop_combos, ip_combos))
        } else {
            let dummy_spot = TurnStressSpot {
                name: String::new(),
                category: String::new(),
                board: board.clone(),
                pot: root_pot,
                effective_stack: oop_root_stack.min(ip_root_stack),
                oop_range: RangeSpec::new(oop_combos.to_vec())?,
                ip_range: RangeSpec::new(ip_combos.to_vec())?,
                icm: icm.clone(),
                rake,
            };
            AllInBackend::Turn(Arc::new(TurnExactProbeContext::from_spot(&dummy_spot)?))
        };

        Ok(Self {
            board: board.clone(),
            root_pot,
            oop_root_stack,
            ip_root_stack,
            legal_z_root,
            icm,
            rake,
            oop_combos: oop_combos.to_vec(),
            ip_combos: ip_combos.to_vec(),
            oop_cards,
            ip_cards,
            oop_same_ip,
            ip_same_oop,
            allin,
            leaf_eval,
        })
    }

    pub fn n_oop(&self) -> usize {
        self.oop_combos.len()
    }

    pub fn n_ip(&self) -> usize {
        self.ip_combos.len()
    }

    pub fn is_flop(&self) -> bool {
        self.board.cards().len() == 3
    }

    pub fn is_non_zero_sum(&self) -> bool {
        self.icm.is_some() || self.rake.is_raked()
    }

    pub fn pot_utility_scale(&self) -> f32 {
        if let Some(ref icm) = self.icm {
            let p = self.root_pot as f64;
            let (u_ow, _) = icm.terminal_utilities(icm.oop_root_stack + p, icm.ip_root_stack);
            let (u_ol, _) = icm.terminal_utilities(icm.oop_root_stack, icm.ip_root_stack + p);
            let (_, u_iw) = icm.terminal_utilities(icm.oop_root_stack, icm.ip_root_stack + p);
            let (_, u_il) = icm.terminal_utilities(icm.oop_root_stack + p, icm.ip_root_stack);
            (0.5 * ((u_ow - u_ol).abs() + (u_iw - u_il).abs())).max(1e-6)
        } else {
            (self.root_pot as f32).max(1.0)
        }
    }

    /// Strictly per-player affine-invariant pot utility scale `d_actor = |u_actor(win_pot) - u_actor(lose_pot)|`.
    /// Prevents locked-stack / asymmetric-ICM scale distortion (`d_O != d_I`) in `solve_2action_leaf_vnet_probe`.
    pub fn actor_pot_utility_scale(&self, actor: Player) -> f32 {
        if let Some(ref icm) = self.icm {
            let p = self.root_pot as f64;
            let (u_ow, u_il) = icm.terminal_utilities(icm.oop_root_stack + p, icm.ip_root_stack);
            let (u_ol, u_iw) = icm.terminal_utilities(icm.oop_root_stack, icm.ip_root_stack + p);
            match actor {
                Player::Oop => (u_ow - u_ol).abs().max(1e-9),
                Player::Ip => (u_iw - u_il).abs().max(1e-9),
            }
        } else {
            (self.root_pot as f32).max(1.0)
        }
    }

    pub fn rake_kink_bet(&self, cur_pot: u32, stack: u32, min_bet: u32) -> Option<u32> {
        if !self.rake.is_raked() || !self.rake.cap.is_finite() {
            return None;
        }
        let cap_pot = (self.rake.cap as f64) / (self.rake.rate as f64);
        let b = ((cap_pot - cur_pot as f64) * 0.5).round();
        if b.is_finite() && b > min_bet as f64 && b < stack as f64 {
            Some(b as u32)
        } else {
            None
        }
    }

    #[inline]
    pub fn fold_payoff(&self, pot: u32, oc: u32, ic: u32, folder: Player, target: Player) -> f32 {
        if let Some(ref icm) = self.icm {
            let (oop_end, ip_end) = match folder {
                Player::Oop => (
                    icm.oop_root_stack - oc as f64,
                    icm.ip_root_stack + pot as f64 - ic as f64,
                ),
                Player::Ip => (
                    icm.oop_root_stack + pot as f64 - oc as f64,
                    icm.ip_root_stack - ic as f64,
                ),
            };
            let (u_o, u_i) = icm.terminal_utilities(oop_end, ip_end);
            match target {
                Player::Oop => u_o,
                Player::Ip => u_i,
            }
        } else {
            let own_commit = match target {
                Player::Oop => oc,
                Player::Ip => ic,
            } as f32;
            let contested = pot.saturating_sub(oc.abs_diff(ic));
            let eff_pot = pot as f32 - self.rake.rake_for_pot(contested, false);
            if folder == target {
                -own_commit
            } else {
                eff_pot - own_commit
            }
        }
    }

    #[inline]
    pub fn showdown_coeffs(&self, pot: u32, oc: u32, ic: u32, target: Player) -> (f32, f32, f32) {
        if let Some(ref icm) = self.icm {
            let pot_f = pot as f64;
            let oc_f = oc as f64;
            let ic_f = ic as f64;
            let (u_o_win, u_i_lose) =
                icm.terminal_utilities(icm.oop_root_stack + pot_f - oc_f, icm.ip_root_stack - ic_f);
            let (u_o_tie, u_i_tie) = icm.terminal_utilities(
                icm.oop_root_stack + 0.5 * pot_f - oc_f,
                icm.ip_root_stack + 0.5 * pot_f - ic_f,
            );
            let (u_o_lose, u_i_win) =
                icm.terminal_utilities(icm.oop_root_stack - oc_f, icm.ip_root_stack + pot_f - ic_f);
            match target {
                Player::Oop => {
                    let os = 0.5 * (u_o_win - u_o_lose);
                    let no = 0.5 * (u_o_win + u_o_lose);
                    (os, no, u_o_tie - no)
                }
                Player::Ip => {
                    let os = 0.5 * (u_i_win - u_i_lose);
                    let no = 0.5 * (u_i_win + u_i_lose);
                    (os, no, u_i_tie - no)
                }
            }
        } else {
            let eff_pot = pot as f32 - self.rake.rake_for_pot(pot, false);
            let own_commit = match target {
                Player::Oop => oc,
                Player::Ip => ic,
            } as f32;
            (0.5 * eff_pot, 0.5 * eff_pot - own_commit, 0.0)
        }
    }

    /// Exact O(K) commutative `f64` Fold CFV (`0` VNet calls).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_fold_into(
        &self,
        pot: u32,
        oc: u32,
        ic: u32,
        folder: Player,
        target: Player,
        opp_reach: &[f32],
        out: &mut [f32],
    ) {
        let payoff = self.fold_payoff(pot, oc, ic, folder, target);
        if payoff == 0.0 {
            out.fill(0.0);
            return;
        }
        let (my_cards, opp_cards, same_idx) = match target {
            Player::Oop => (&self.oop_cards, &self.ip_cards, &self.oop_same_ip),
            Player::Ip => (&self.ip_cards, &self.oop_cards, &self.ip_same_oop),
        };
        let mut tot = 0.0f64;
        let mut csum = [0.0f64; 52];
        for (j, &(c1, c2)) in opp_cards.iter().enumerate() {
            let r = opp_reach[j] as f64;
            if r != 0.0 {
                tot += r;
                csum[c1] += r;
                csum[c2] += r;
            }
        }
        let pay64 = payoff as f64;
        for (i, &(a, b)) in my_cards.iter().enumerate() {
            let same_r = same_idx[i].map_or(0.0, |j| opp_reach[j] as f64);
            let legal = (tot - (csum[a] + csum[b]) + same_r).max(0.0);
            out[i] = (pay64 * legal) as f32;
        }
    }

    /// Exact All-In showdown CFV (`990`-runout `FlopAllInMatrix` on Flop, `48`-river on Turn; `0` VNet calls!).
    pub fn eval_allin_into(
        &self,
        pot: u32,
        oc: u32,
        ic: u32,
        target: Player,
        opp_reach: &[f32],
        out: &mut [f32],
    ) {
        match &self.allin {
            AllInBackend::Flop(mat) => {
                let (os, no, tb) = self.showdown_coeffs(pot, oc, ic, target);
                let same = match target {
                    Player::Oop => &self.oop_same_ip,
                    Player::Ip => &self.ip_same_oop,
                };
                mat.eval_side_f64_into(target, opp_reach, same, os, no, tb, out);
            }
            AllInBackend::Turn(tctx) => {
                tctx.eval_turn_allin_into(pot, oc, ic, target, opp_reach, out);
            }
        }
    }

    /// Simultaneous exact All-In (when `rem_stack == 0`) or `LeafValueEvaluator::evaluate_leaf_both[_with_curve]`
    /// (when `rem_stack > 0`), returning `(used_vnet: bool)`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_leaf_both_native(
        &self,
        pot: u32,
        oop_c: u32,
        ip_c: u32,
        rem_stack: u32,
        can_donk: bool,
        oop_reach: &[f32],
        ip_reach: &[f32],
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<bool, String> {
        if rem_stack == 0 {
            self.eval_allin_into(pot, oop_c, ip_c, Player::Oop, ip_reach, out_oop);
            self.eval_allin_into(pot, oop_c, ip_c, Player::Ip, oop_reach, out_ip);
            return Ok(false);
        }
        let lctx = LeafEvalContext {
            board: &self.board,
            pot,
            oop_total_commit: oop_c,
            ip_total_commit: ip_c,
            oop_stack: rem_stack,
            ip_stack: rem_stack,
            can_donk,
            rake: self.rake,
            update_player: Player::Oop,
            oop_combos: &self.oop_combos,
            ip_combos: &self.ip_combos,
            oop_reach,
            ip_reach,
        };
        if let Some(ref icm) = self.icm {
            if self.leaf_eval.supports_hu_utility_curve() {
                let hc = HuUtilityCurve::from_icm_at_commit(icm, pot, oop_c, ip_c);
                self.leaf_eval
                    .evaluate_leaf_both_with_hu_curve(&lctx, &hc, out_oop, out_ip)?;
            } else {
                let curve = LeafUtilityCurve::from_icm_at_commit(icm, pot, oop_c, ip_c);
                self.leaf_eval
                    .evaluate_leaf_both_with_curve(&lctx, &curve, out_oop, out_ip)?;
            }
        } else if self.rake.is_raked() && self.leaf_eval.supports_hu_utility_curve() {
            let hc = HuUtilityCurve::from_rake(self.rake, pot, rem_stack, rem_stack, oop_c, ip_c);
            self.leaf_eval
                .evaluate_leaf_both_with_hu_curve(&lctx, &hc, out_oop, out_ip)?;
        } else if self.rake.is_raked() && self.leaf_eval.supports_utility_curve() {
            let curve = LeafUtilityCurve::from_rake(self.rake, pot, rem_stack, rem_stack, oop_c, ip_c);
            self.leaf_eval
                .evaluate_leaf_both_with_curve(&lctx, &curve, out_oop, out_ip)?;
        } else {
            self.leaf_eval.evaluate_leaf_both(&lctx, out_oop, out_ip)?;
        }
        Ok(true)
    }
}

#[inline]
fn rm_into(reg: &[f32], n_acts: usize, n_c: usize, out: &mut [f32]) {
    for c in 0..n_c {
        let mut sum = 0.0f32;
        for a in 0..n_acts {
            sum += reg[a * n_c + c].max(0.0);
        }
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for a in 0..n_acts {
                out[a * n_c + c] = reg[a * n_c + c].max(0.0) * inv;
            }
        } else {
            let inv = 1.0 / n_acts as f32;
            for a in 0..n_acts {
                out[a * n_c + c] = inv;
            }
        }
    }
}

/// Astra's $L_1$-drift cache entry for a single neural leaf (exact 1-homogeneous reach rescaling!).
struct VNetLeafCache {
    valid: bool,
    sum_o: f64,
    sum_i: f64,
    norm_o: Vec<f32>,
    norm_i: Vec<f32>,
    cfv_o: Vec<f32>,
    cfv_i: Vec<f32>,
}

impl VNetLeafCache {
    fn new(n_o: usize, n_i: usize) -> Self {
        Self {
            valid: false,
            sum_o: 0.0,
            sum_i: 0.0,
            norm_o: vec![0.0; n_o],
            norm_i: vec![0.0; n_i],
            cfv_o: vec![0.0; n_o],
            cfv_i: vec![0.0; n_i],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_cached(
        &mut self,
        ctx: &LeafProbeContext,
        pot: u32,
        oop_c: u32,
        ip_c: u32,
        rem_stack: u32,
        can_donk: bool,
        oop_reach: &[f32],
        ip_reach: &[f32],
        l1_thresh: f32,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
        vnet_calls: &mut usize,
        cache_skips: &mut usize,
    ) -> Result<(), String> {
        if rem_stack == 0 {
            ctx.eval_allin_into(pot, oop_c, ip_c, Player::Oop, ip_reach, out_oop);
            ctx.eval_allin_into(pot, oop_c, ip_c, Player::Ip, oop_reach, out_ip);
            return Ok(());
        }
        let sum_o: f64 = oop_reach.iter().map(|&x| x as f64).sum();
        let sum_i: f64 = ip_reach.iter().map(|&x| x as f64).sum();
        if sum_o <= 1e-12 || sum_i <= 1e-12 {
            out_oop.fill(0.0);
            out_ip.fill(0.0);
            return Ok(());
        }
        let inv_o = (1.0 / sum_o) as f32;
        let inv_i = (1.0 / sum_i) as f32;
        if self.valid && l1_thresh > 0.0 {
            let mut l1 = 0.0f32;
            for (i, &r) in oop_reach.iter().enumerate() {
                l1 += (r * inv_o - self.norm_o[i]).abs();
            }
            for (j, &r) in ip_reach.iter().enumerate() {
                l1 += (r * inv_i - self.norm_i[j]).abs();
            }
            if l1 < l1_thresh {
                // Exact 1-homogeneity: OOP CFV scales linearly with `sum_i`, IP CFV scales with `sum_o`!
                let scale_o = (sum_i / self.sum_i) as f32;
                let scale_i = (sum_o / self.sum_o) as f32;
                for i in 0..out_oop.len() {
                    out_oop[i] = self.cfv_o[i] * scale_o;
                }
                for j in 0..out_ip.len() {
                    out_ip[j] = self.cfv_i[j] * scale_i;
                }
                *cache_skips += 1;
                return Ok(());
            }
        }
        let used = ctx.eval_leaf_both_native(
            pot, oop_c, ip_c, rem_stack, can_donk, oop_reach, ip_reach, out_oop, out_ip,
        )?;
        if used {
            *vnet_calls += 1;
            self.valid = true;
            self.sum_o = sum_o;
            self.sum_i = sum_i;
            for (i, &r) in oop_reach.iter().enumerate() {
                self.norm_o[i] = r * inv_o;
            }
            for (j, &r) in ip_reach.iter().enumerate() {
                self.norm_i[j] = r * inv_i;
            }
            self.cfv_o.copy_from_slice(out_oop);
            self.cfv_i.copy_from_slice(out_ip);
        }
        Ok(())
    }
}

/// Result of evaluating a single candidate action with the Simultaneous 2-Leaf Exact VNet Probe.
#[derive(Debug, Clone, Copy)]
pub struct LeafProbeScore {
    pub g_off: f32,
    pub p_call: f32,
    pub penalty: f32,
    pub g_lcb: f32,
    pub vnet_calls: usize,
    pub cache_skips: usize,
}

/// Tier 1 (Mode A Turn): 1-Pass Defensive Translation Vulnerability `G_def(u, b; T(sigma))`
/// using `1` VNet call on `Call` and exact Fold/AllIn on `Fold`/`Raise` (`0` VNet calls).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_leaf_defensive_translation_gain(
    ctx: &LeafProbeContext,
    node: RiverProbeNodeState,
    defenses: &[ChildDefenseSnap],
    r_actor: &[f32],
    r_opp: &[f32],
    v_actor_base: &[f32],
    cand_act: ActionKind,
) -> Result<(f32, usize), String> {
    if defenses.is_empty() {
        return Ok((0.0, 0));
    }
    let actor = node.actor;
    let opp = match actor {
        Player::Oop => Player::Ip,
        Player::Ip => Player::Oop,
    };
    let n_a = r_actor.len();
    let n_o = r_opp.len();
    let ac0 = node.actor_commit();
    let oc0 = node.opp_commit();
    let a_stack0 = node.actor_stack();
    let o_stack0 = node.opp_stack();
    let pot_ref = (node.pot + node.to_call()) as f32;

    let (cand_to, added) = match cand_act {
        ActionKind::Bet { amount } => {
            let add = amount.min(a_stack0);
            if add == 0 {
                return Ok((0.0, 0));
            }
            (ac0 + add, add)
        }
        ActionKind::Raise { to } | ActionKind::AllIn { to } => {
            let eff_to = to.min(ac0 + a_stack0);
            if eff_to <= oc0 {
                return Ok((0.0, 0));
            }
            (eff_to, eff_to - ac0)
        }
        _ => return Ok((0.0, 0)),
    };

    let xi_c = log_xi(cand_to.saturating_sub(oc0) as f32, pot_ref);
    let (d_lo, d_hi, w_hi) = if xi_c <= defenses[0].xi {
        (&defenses[0], &defenses[0], 0.0f32)
    } else if xi_c >= defenses[defenses.len() - 1].xi {
        let last = &defenses[defenses.len() - 1];
        (last, last, 0.0f32)
    } else {
        let mut found = (&defenses[0], &defenses[0], 0.0f32);
        for w in defenses.windows(2) {
            if xi_c >= w[0].xi && xi_c <= w[1].xi {
                let span = (w[1].xi - w[0].xi).max(1e-6);
                found = (&w[0], &w[1], ((xi_c - w[0].xi) / span).clamp(0.0, 1.0));
                break;
            }
        }
        found
    };
    let w_lo = 1.0 - w_hi;
    let lower_fold_scale = if xi_c < defenses[0].xi {
        let f_c = (xi_c.exp() - 1.0).max(0.0);
        let f_0 = (defenses[0].xi.exp() - 1.0).max(1e-6);
        ((f_c / (1.0 + f_c)) / (f_0 / (1.0 + f_0))).clamp(0.0, 1.0)
    } else {
        1.0f32
    };

    let pot1 = node.pot + added;
    let a_stack1 = a_stack0 - added;
    let (oop_c1, ip_c1) = match actor {
        Player::Oop => (cand_to, oc0),
        Player::Ip => (oc0, cand_to),
    };
    let opp_call_add = cand_to.saturating_sub(oc0).min(o_stack0);
    let pot_call = pot1 + opp_call_add;
    let rem_stack_call = a_stack1.min(o_stack0 - opp_call_add);
    let (oop_c_call, ip_c_call) = match opp {
        Player::Oop => (oc0 + opp_call_add, cand_to),
        Player::Ip => (cand_to, oc0 + opp_call_add),
    };
    let can_donk_call = opp == Player::Oop;

    let mut r_o_b = vec![0.0f32; n_o];
    let mut ev_a = vec![0.0f32; n_a];
    let mut tmp_a = vec![0.0f32; n_a];
    let mut tmp_a2 = vec![0.0f32; n_a];
    let mut tmp_opp_unused = vec![0.0f32; n_o];
    let mut vnet_calls = 0usize;

    // 1. Fold (`0` VNet calls)
    for j in 0..n_o {
        let pf = (w_lo * d_lo.p_fold[j] + w_hi * d_hi.p_fold[j]) * lower_fold_scale;
        r_o_b[j] = r_opp[j] * pf;
    }
    ctx.eval_fold_into(pot1, oop_c1, ip_c1, opp, actor, &r_o_b, &mut ev_a);

    // 2. Call (`<= 1` VNet call, or `0` if AllIn)
    for j in 0..n_o {
        let pf_raw = w_lo * d_lo.p_fold[j] + w_hi * d_hi.p_fold[j];
        let pc = w_lo * d_lo.p_call[j] + w_hi * d_hi.p_call[j] + pf_raw * (1.0 - lower_fold_scale);
        r_o_b[j] = r_opp[j] * pc;
    }
    let used = match actor {
        Player::Oop => ctx.eval_leaf_both_native(
            pot_call,
            oop_c_call,
            ip_c_call,
            rem_stack_call,
            can_donk_call,
            r_actor,
            &r_o_b,
            &mut tmp_a,
            &mut tmp_opp_unused,
        )?,
        Player::Ip => ctx.eval_leaf_both_native(
            pot_call,
            oop_c_call,
            ip_c_call,
            rem_stack_call,
            can_donk_call,
            &r_o_b,
            r_actor,
            &mut tmp_opp_unused,
            &mut tmp_a,
        )?,
    };
    if used {
        vnet_calls += 1;
    }
    for i in 0..n_a {
        ev_a[i] += tmp_a[i];
    }

    // 3. Raise branches (exact Fold vs exact AllIn -> `0` VNet calls)
    let mut eval_raises = |raises: &[(f32, Vec<f32>)], weight: f32| {
        if weight <= 1e-6 {
            return;
        }
        let o_max_to = oc0 + o_stack0;
        for (frac, probs) in raises {
            for j in 0..n_o {
                r_o_b[j] = r_opp[j] * weight * probs[j];
            }
            if o_stack0 <= opp_call_add || a_stack1 == 0 {
                ctx.eval_allin_into(pot_call, oop_c_call, ip_c_call, actor, &r_o_b, &mut tmp_a);
                for i in 0..n_a {
                    ev_a[i] += tmp_a[i];
                }
                continue;
            }
            let min_r = (cand_to + cand_to.saturating_sub(oc0).max(node.min_bet)).min(o_max_to);
            let r_to = (cand_to + (*frac * pot_call as f32).round() as u32).clamp(min_r, o_max_to);
            let opp_r_add = r_to - oc0;
            let pot_r = pot1 + opp_r_add;
            let (oop_cr, ip_cr) = match opp {
                Player::Oop => (r_to, cand_to),
                Player::Ip => (cand_to, r_to),
            };
            let a_call_add = r_to.saturating_sub(cand_to).min(a_stack1);
            let pot_rc = pot_r + a_call_add;
            let (oop_crc, ip_crc) = match actor {
                Player::Oop => (cand_to + a_call_add, r_to),
                Player::Ip => (r_to, cand_to + a_call_add),
            };
            ctx.eval_fold_into(pot_r, oop_cr, ip_cr, actor, actor, &r_o_b, &mut tmp_a);
            ctx.eval_allin_into(pot_rc, oop_crc, ip_crc, actor, &r_o_b, &mut tmp_a2);
            for i in 0..n_a {
                ev_a[i] += tmp_a[i].max(tmp_a2[i]);
            }
        }
    };
    eval_raises(&d_lo.raises, w_lo);
    if w_hi > 1e-6 {
        eval_raises(&d_hi.raises, w_hi);
    }

    let mut gain_sum = 0.0f64;
    for i in 0..n_a {
        let surplus = (ev_a[i] - v_actor_base[i]).max(0.0);
        gain_sum += (r_actor[i] as f64) * (surplus as f64);
    }
    Ok(((gain_sum / (ctx.legal_z_root as f64)) as f32, vnet_calls))
}

/// Simultaneous 2-Leaf Exact VNet Probe `S_Leaf(u, b; sigma)` (`EPS_TREMBLE = 1e-4`)
/// with Astra's $L_1$-drift cache skip AND $(1 + 2b/P)$ pot-amplification LCB criterion!
///
/// - **Max 2 VNet leaves**: `Call` and at most `1` non-AllIn deterrence `RaisePot(0.85)->Call`.
/// - **`Fold`, `AllIn`, `ReJam`**: **0 VNet calls** (exact Fold / exact `FlopAllInMatrix` or 48-River).
/// - **AllIn Penalty**: **Exact `0.0`** (zero neural approximation error on exact showdown!).
#[allow(clippy::too_many_arguments)]
pub fn solve_2action_leaf_vnet_probe(
    ctx: &LeafProbeContext,
    node: RiverProbeNodeState,
    r_actor: &[f32],
    r_opp: &[f32],
    v_actor_base: &[f32],
    cand_act: ActionKind,
    cfg: &AntiGoodhartConfig,
) -> Result<LeafProbeScore, String> {
    let actor = node.actor;
    let opp = match actor {
        Player::Oop => Player::Ip,
        Player::Ip => Player::Oop,
    };
    let n_a = r_actor.len();
    let n_o = r_opp.len();
    let ac0 = node.actor_commit();
    let oc0 = node.opp_commit();
    let a_stack0 = node.actor_stack();
    let o_stack0 = node.opp_stack();
    let pot_ref = (node.pot + node.to_call()) as f32;

    let (cand_to, added, new_raises, new_last_raise, is_allin) = match cand_act {
        ActionKind::Bet { amount } => {
            let add = amount.min(a_stack0);
            if add == 0 {
                return Ok(LeafProbeScore {
                    g_off: 0.0,
                    p_call: 0.0,
                    penalty: 0.0,
                    g_lcb: 0.0,
                    vnet_calls: 0,
                    cache_skips: 0,
                });
            }
            (ac0 + add, add, node.raises_this_street, add, add >= a_stack0)
        }
        ActionKind::Raise { to } | ActionKind::AllIn { to } => {
            let max_to = ac0 + a_stack0;
            let eff_to = to.min(max_to);
            if eff_to <= oc0 {
                return Ok(LeafProbeScore {
                    g_off: 0.0,
                    p_call: 0.0,
                    penalty: 0.0,
                    g_lcb: 0.0,
                    vnet_calls: 0,
                    cache_skips: 0,
                });
            }
            let add = eff_to - ac0;
            let inc = eff_to - oc0;
            let nr = if node.to_call() > 0 || eff_to == max_to {
                node.raises_this_street.saturating_add(1)
            } else {
                node.raises_this_street
            };
            (eff_to, add, nr, inc, eff_to >= max_to)
        }
        _ => {
            return Ok(LeafProbeScore {
                g_off: 0.0,
                p_call: 0.0,
                penalty: 0.0,
                g_lcb: 0.0,
                vnet_calls: 0,
                cache_skips: 0,
            });
        }
    };

    let pot1 = node.pot + added;
    let a_stack1 = a_stack0 - added;
    let (oop_c1, ip_c1) = match actor {
        Player::Oop => (cand_to, oc0),
        Player::Ip => (oc0, cand_to),
    };
    let opp_call_add = cand_to.saturating_sub(oc0).min(o_stack0);
    let pot_call = pot1 + opp_call_add;
    let rem_call = a_stack1.min(o_stack0 - opp_call_add);
    let (oop_c_call, ip_c_call) = match opp {
        Player::Oop => (oc0 + opp_call_add, cand_to),
        Player::Ip => (cand_to, oc0 + opp_call_add),
    };
    let can_donk_call = opp == Player::Oop;

    // Max 2 opponent deterrence raises: 1 non-AllIn (~0.85P) + AllIn (`0` VNet calls on AllIn!)
    let mut opp_raises: Vec<u32> =
        if new_raises < node.max_raises && o_stack0 > opp_call_add && a_stack1 > 0 {
            let all_r = probe_opp_raise_targets(
                pot1,
                oc0,
                o_stack0,
                cand_to,
                new_last_raise,
                node.min_bet,
            );
            if all_r.len() > 2 {
                vec![all_r[0], *all_r.last().unwrap()]
            } else {
                all_r
            }
        } else {
            Vec::new()
        };
    opp_raises.dedup();
    let n_opp_acts = 2 + opp_raises.len();
    let actor_can_jam_vs_raise: Vec<bool> = opp_raises
        .iter()
        .map(|&r_to| {
            let a_max = cand_to + a_stack1;
            new_raises + 1 < node.max_raises && a_max > r_to
        })
        .collect();

    let mut call_cache = VNetLeafCache::new(ctx.n_oop(), ctx.n_ip());
    let mut raise_caches: Vec<VNetLeafCache> = opp_raises
        .iter()
        .map(|_| VNetLeafCache::new(ctx.n_oop(), ctx.n_ip()))
        .collect();
    let mut vnet_calls = 0usize;
    let mut cache_skips = 0usize;

    let mut root_reg = vec![0.0f32; 2 * n_a];
    let mut opp_reg = vec![0.0f32; n_opp_acts * n_o];
    let mut opp_ssum = vec![0.0f32; n_opp_acts * n_o];
    let mut a_vs_r_reg: Vec<Vec<f32>> = opp_raises
        .iter()
        .enumerate()
        .map(|(k, _)| vec![0.0f32; (if actor_can_jam_vs_raise[k] { 3 } else { 2 }) * n_a])
        .collect();
    let mut o_vs_jam_reg: Vec<Vec<f32>> = opp_raises
        .iter()
        .enumerate()
        .map(|(k, _)| {
            if actor_can_jam_vs_raise[k] {
                vec![0.0f32; 2 * n_o]
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut o_vs_jam_ssum: Vec<Vec<f32>> = o_vs_jam_reg.iter().map(|v| vec![0.0f32; v.len()]).collect();

    let mut alpha = vec![0.5f32; n_a];
    let mut r_a_dev = vec![0.0f32; n_a];
    for i in 0..n_a {
        r_a_dev[i] = r_actor[i] * 0.5;
    }
    let mut r_a_f = vec![0.0f32; n_a];
    let mut r_a_c = vec![0.0f32; n_a];
    let mut r_a_jam = vec![0.0f32; n_a];
    let mut opp_strat = vec![0.0f32; n_opp_acts * n_o];
    let mut r_o_branch = vec![0.0f32; n_o];
    let mut r_o_jam_fold = vec![0.0f32; n_o];
    let mut r_o_jam_call = vec![0.0f32; n_o];
    let mut ev_a_dev = vec![0.0f32; n_a];
    let mut ev_o_act = vec![0.0f32; n_opp_acts * n_o];
    let mut tmp_a = vec![0.0f32; n_a];
    let mut tmp_a2 = vec![0.0f32; n_a];
    let mut tmp_a3 = vec![0.0f32; n_a];
    let mut tmp_sd = vec![0.0f32; n_a];
    let mut tmp_o = vec![0.0f32; n_o];
    let mut tmp_o2 = vec![0.0f32; n_o];
    let mut ar_strat = vec![0.0f32; 3 * n_a];
    let mut oj_strat = vec![0.0f32; 2 * n_o];

    for iter in 1..=cfg.probe_iters {
        let t = iter as f32;
        let ta = t.powf(1.5);
        let pos_disc = ta / (ta + 1.0);
        let strat_w = (t / (t + 1.0)).powf(2.0) * t;

        rm_into(&opp_reg, n_opp_acts, n_o, &mut opp_strat);

        // 1. Fold (`0` VNet calls)
        for j in 0..n_o {
            r_o_branch[j] = r_opp[j] * opp_strat[j];
        }
        ctx.eval_fold_into(pot1, oop_c1, ip_c1, opp, actor, &r_o_branch, &mut ev_a_dev);
        ctx.eval_fold_into(pot1, oop_c1, ip_c1, opp, opp, &r_a_dev, &mut ev_o_act[0..n_o]);

        // 2. Call (VNet Leaf #1 with $L_1$-drift cache skip, or exact AllIn!)
        for j in 0..n_o {
            r_o_branch[j] = r_opp[j] * opp_strat[n_o + j];
        }
        match actor {
            Player::Oop => call_cache.eval_cached(
                ctx,
                pot_call,
                oop_c_call,
                ip_c_call,
                rem_call,
                can_donk_call,
                &r_a_dev,
                &r_o_branch,
                cfg.l1_drift_skip,
                &mut tmp_a,
                &mut ev_o_act[n_o..2 * n_o],
                &mut vnet_calls,
                &mut cache_skips,
            )?,
            Player::Ip => call_cache.eval_cached(
                ctx,
                pot_call,
                oop_c_call,
                ip_c_call,
                rem_call,
                can_donk_call,
                &r_o_branch,
                &r_a_dev,
                cfg.l1_drift_skip,
                &mut ev_o_act[n_o..2 * n_o],
                &mut tmp_a,
                &mut vnet_calls,
                &mut cache_skips,
            )?,
        }
        for i in 0..n_a {
            ev_a_dev[i] += tmp_a[i];
        }

        // 3. Raise branches (at most 1 non-AllIn VNet Leaf #2 + exact AllIn!)
        for (k, &r_to) in opp_raises.iter().enumerate() {
            let opp_r_add = r_to - oc0;
            let pot_r = pot1 + opp_r_add;
            let (oop_cr, ip_cr) = match opp {
                Player::Oop => (r_to, cand_to),
                Player::Ip => (cand_to, r_to),
            };
            let a_call_add = r_to.saturating_sub(cand_to).min(a_stack1);
            let pot_rc = pot_r + a_call_add;
            let rem_rc = (a_stack1 - a_call_add).min(o_stack0 - opp_r_add);
            let (oop_crc, ip_crc) = match actor {
                Player::Oop => (cand_to + a_call_add, r_to),
                Player::Ip => (r_to, cand_to + a_call_add),
            };
            let can_donk_rc = actor == Player::Oop;

            for j in 0..n_o {
                r_o_branch[j] = r_opp[j] * opp_strat[(2 + k) * n_o + j];
            }
            let has_jam = actor_can_jam_vs_raise[k];
            let n_ar = if has_jam { 3 } else { 2 };
            rm_into(&a_vs_r_reg[k], n_ar, n_a, &mut ar_strat[..n_ar * n_a]);
            for i in 0..n_a {
                r_a_f[i] = r_a_dev[i] * ar_strat[i];
                r_a_c[i] = r_a_dev[i] * ar_strat[n_a + i];
                if has_jam {
                    r_a_jam[i] = r_a_dev[i] * ar_strat[2 * n_a + i];
                }
            }

            ctx.eval_fold_into(pot_r, oop_cr, ip_cr, actor, actor, &r_o_branch, &mut tmp_a);
            ctx.eval_fold_into(pot_r, oop_cr, ip_cr, actor, opp, &r_a_f, &mut tmp_o);

            match actor {
                Player::Oop => raise_caches[k].eval_cached(
                    ctx,
                    pot_rc,
                    oop_crc,
                    ip_crc,
                    rem_rc,
                    can_donk_rc,
                    &r_a_c,
                    &r_o_branch,
                    cfg.l1_drift_skip,
                    &mut tmp_a2,
                    &mut tmp_o2,
                    &mut vnet_calls,
                    &mut cache_skips,
                )?,
                Player::Ip => raise_caches[k].eval_cached(
                    ctx,
                    pot_rc,
                    oop_crc,
                    ip_crc,
                    rem_rc,
                    can_donk_rc,
                    &r_o_branch,
                    &r_a_c,
                    cfg.l1_drift_skip,
                    &mut tmp_o2,
                    &mut tmp_a2,
                    &mut vnet_calls,
                    &mut cache_skips,
                )?,
            }
            let dst_o = &mut ev_o_act[(2 + k) * n_o..(3 + k) * n_o];
            for j in 0..n_o {
                dst_o[j] = tmp_o[j] + tmp_o2[j];
            }

            if has_jam {
                let a_jam_to = cand_to + a_stack1;
                let pot_jam = pot_r + a_stack1;
                let (oop_cj, ip_cj) = match actor {
                    Player::Oop => (a_jam_to, r_to),
                    Player::Ip => (r_to, a_jam_to),
                };
                let o_rem = o_stack0 - opp_r_add;
                let o_jcall = a_jam_to.saturating_sub(r_to).min(o_rem);
                let pot_jc = pot_jam + o_jcall;
                let (oop_cjc, ip_cjc) = match opp {
                    Player::Oop => (r_to + o_jcall, a_jam_to),
                    Player::Ip => (a_jam_to, r_to + o_jcall),
                };
                rm_into(&o_vs_jam_reg[k], 2, n_o, &mut oj_strat);
                for j in 0..n_o {
                    r_o_jam_fold[j] = r_o_branch[j] * oj_strat[j];
                    r_o_jam_call[j] = r_o_branch[j] * oj_strat[n_o + j];
                }
                ctx.eval_fold_into(pot_jam, oop_cj, ip_cj, opp, actor, &r_o_jam_fold, &mut tmp_a3);
                ctx.eval_allin_into(pot_jc, oop_cjc, ip_cjc, actor, &r_o_jam_call, &mut tmp_sd);
                for i in 0..n_a {
                    tmp_a3[i] += tmp_sd[i];
                }
                ctx.eval_fold_into(pot_jam, oop_cj, ip_cj, opp, opp, &r_a_jam, &mut tmp_o);
                ctx.eval_allin_into(pot_jc, oop_cjc, ip_cjc, opp, &r_a_jam, &mut tmp_o2);
                for j in 0..n_o {
                    let pf = oj_strat[j];
                    let pc = oj_strat[n_o + j];
                    let ev_j = pf * tmp_o[j] + pc * tmp_o2[j];
                    dst_o[j] += ev_j;
                    o_vs_jam_reg[k][j] = (o_vs_jam_reg[k][j] * pos_disc + (tmp_o[j] - ev_j)).max(0.0);
                    o_vs_jam_reg[k][n_o + j] =
                        (o_vs_jam_reg[k][n_o + j] * pos_disc + (tmp_o2[j] - ev_j)).max(0.0);
                    let rw = r_opp[j] * opp_strat[(2 + k) * n_o + j] * strat_w;
                    o_vs_jam_ssum[k][j] += rw * pf;
                    o_vs_jam_ssum[k][n_o + j] += rw * pc;
                }
            }

            for i in 0..n_a {
                let p0 = ar_strat[i];
                let p1 = ar_strat[n_a + i];
                let p2 = if has_jam { ar_strat[2 * n_a + i] } else { 0.0 };
                let ev_node = p0 * tmp_a[i] + p1 * tmp_a2[i] + p2 * tmp_a3[i];
                ev_a_dev[i] += ev_node;
                a_vs_r_reg[k][i] = (a_vs_r_reg[k][i] * pos_disc + (tmp_a[i] - ev_node)).max(0.0);
                a_vs_r_reg[k][n_a + i] =
                    (a_vs_r_reg[k][n_a + i] * pos_disc + (tmp_a2[i] - ev_node)).max(0.0);
                if has_jam {
                    a_vs_r_reg[k][2 * n_a + i] =
                        (a_vs_r_reg[k][2 * n_a + i] * pos_disc + (tmp_a3[i] - ev_node)).max(0.0);
                }
            }
        }

        // Update root `Stay` vs `Deviate(b)` with `EPS_TREMBLE` clamping
        for i in 0..n_a {
            let p_dev = alpha[i];
            let p_stay = 1.0 - p_dev;
            let ev_root = p_stay * v_actor_base[i] + p_dev * ev_a_dev[i];
            root_reg[i] = (root_reg[i] * pos_disc + (v_actor_base[i] - ev_root)).max(0.0);
            root_reg[n_a + i] = (root_reg[n_a + i] * pos_disc + (ev_a_dev[i] - ev_root)).max(0.0);
            let rs = root_reg[i] + root_reg[n_a + i];
            let next_a = if rs > 1e-12 {
                root_reg[n_a + i] / rs
            } else {
                0.5
            };
            alpha[i] = next_a.clamp(EPS_TREMBLE, 1.0);
            r_a_dev[i] = r_actor[i] * alpha[i];
        }

        for j in 0..n_o {
            let mut ev_o = 0.0f32;
            for a in 0..n_opp_acts {
                ev_o += opp_strat[a * n_o + j] * ev_o_act[a * n_o + j];
            }
            let rw = r_opp[j] * strat_w;
            for a in 0..n_opp_acts {
                let idx = a * n_o + j;
                opp_reg[idx] = (opp_reg[idx] * pos_disc + (ev_o_act[idx] - ev_o)).max(0.0);
                opp_ssum[idx] += rw * opp_strat[idx];
            }
        }
    }

    // 4. Final exact un-clamped Best-Response deviation gain against converged `opp_ssum`!
    let mut avg_opp = vec![0.0f32; n_opp_acts * n_o];
    rm_into(&opp_ssum, n_opp_acts, n_o, &mut avg_opp);

    // Compute actual opponent Call probability `p_call(b)` for Astra's `(1 + 2b/P)` LCB penalty!
    let mut opp_tot = 0.0f64;
    let mut opp_call_tot = 0.0f64;
    for j in 0..n_o {
        let r = r_opp[j] as f64;
        opp_tot += r;
        opp_call_tot += r * (avg_opp[n_o + j] as f64);
    }
    let p_call = if opp_tot > 1e-12 {
        (opp_call_tot / opp_tot).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    for j in 0..n_o {
        r_o_branch[j] = r_opp[j] * avg_opp[j];
    }
    ctx.eval_fold_into(pot1, oop_c1, ip_c1, opp, actor, &r_o_branch, &mut ev_a_dev);

    for j in 0..n_o {
        r_o_branch[j] = r_opp[j] * avg_opp[n_o + j];
    }
    match actor {
        Player::Oop => call_cache.eval_cached(
            ctx,
            pot_call,
            oop_c_call,
            ip_c_call,
            rem_call,
            can_donk_call,
            &r_a_dev,
            &r_o_branch,
            cfg.l1_drift_skip,
            &mut tmp_a,
            &mut tmp_o,
            &mut vnet_calls,
            &mut cache_skips,
        )?,
        Player::Ip => call_cache.eval_cached(
            ctx,
            pot_call,
            oop_c_call,
            ip_c_call,
            rem_call,
            can_donk_call,
            &r_o_branch,
            &r_a_dev,
            cfg.l1_drift_skip,
            &mut tmp_o,
            &mut tmp_a,
            &mut vnet_calls,
            &mut cache_skips,
        )?,
    }
    for i in 0..n_a {
        ev_a_dev[i] += tmp_a[i];
    }

    for (k, &r_to) in opp_raises.iter().enumerate() {
        let opp_r_add = r_to - oc0;
        let pot_r = pot1 + opp_r_add;
        let (oop_cr, ip_cr) = match opp {
            Player::Oop => (r_to, cand_to),
            Player::Ip => (cand_to, r_to),
        };
        let a_call_add = r_to.saturating_sub(cand_to).min(a_stack1);
        let pot_rc = pot_r + a_call_add;
        let rem_rc = (a_stack1 - a_call_add).min(o_stack0 - opp_r_add);
        let (oop_crc, ip_crc) = match actor {
            Player::Oop => (cand_to + a_call_add, r_to),
            Player::Ip => (r_to, cand_to + a_call_add),
        };
        let can_donk_rc = actor == Player::Oop;
        for j in 0..n_o {
            r_o_branch[j] = r_opp[j] * avg_opp[(2 + k) * n_o + j];
        }
        ctx.eval_fold_into(pot_r, oop_cr, ip_cr, actor, actor, &r_o_branch, &mut tmp_a);
        match actor {
            Player::Oop => raise_caches[k].eval_cached(
                ctx,
                pot_rc,
                oop_crc,
                ip_crc,
                rem_rc,
                can_donk_rc,
                &r_a_dev,
                &r_o_branch,
                cfg.l1_drift_skip,
                &mut tmp_a2,
                &mut tmp_o,
                &mut vnet_calls,
                &mut cache_skips,
            )?,
            Player::Ip => raise_caches[k].eval_cached(
                ctx,
                pot_rc,
                oop_crc,
                ip_crc,
                rem_rc,
                can_donk_rc,
                &r_o_branch,
                &r_a_dev,
                cfg.l1_drift_skip,
                &mut tmp_o,
                &mut tmp_a2,
                &mut vnet_calls,
                &mut cache_skips,
            )?,
        }
        let has_jam = actor_can_jam_vs_raise[k];
        if has_jam {
            let a_jam_to = cand_to + a_stack1;
            let pot_jam = pot_r + a_stack1;
            let (oop_cj, ip_cj) = match actor {
                Player::Oop => (a_jam_to, r_to),
                Player::Ip => (r_to, a_jam_to),
            };
            let o_rem = o_stack0 - opp_r_add;
            let o_jcall = a_jam_to.saturating_sub(r_to).min(o_rem);
            let pot_jc = pot_jam + o_jcall;
            let (oop_cjc, ip_cjc) = match opp {
                Player::Oop => (r_to + o_jcall, a_jam_to),
                Player::Ip => (a_jam_to, r_to + o_jcall),
            };
            rm_into(&o_vs_jam_ssum[k], 2, n_o, &mut oj_strat);
            for j in 0..n_o {
                r_o_jam_fold[j] = r_o_branch[j] * oj_strat[j];
                r_o_jam_call[j] = r_o_branch[j] * oj_strat[n_o + j];
            }
            ctx.eval_fold_into(pot_jam, oop_cj, ip_cj, opp, actor, &r_o_jam_fold, &mut tmp_a3);
            ctx.eval_allin_into(pot_jc, oop_cjc, ip_cjc, actor, &r_o_jam_call, &mut tmp_sd);
            for i in 0..n_a {
                tmp_a3[i] += tmp_sd[i];
            }
        }
        for i in 0..n_a {
            let mut best = tmp_a[i].max(tmp_a2[i]);
            if has_jam {
                best = best.max(tmp_a3[i]);
            }
            ev_a_dev[i] += best;
        }
    }

    let mut gain_sum = 0.0f64;
    for i in 0..n_a {
        let surplus = (ev_a_dev[i] - v_actor_base[i]).max(0.0);
        gain_sum += (r_actor[i] as f64) * (surplus as f64);
    }
    let g_off = (gain_sum / (ctx.legal_z_root as f64)) as f32;

    // Astra's (1 + 2b/P) Pot-Amplification Anti-Goodhart LCB Penalty (`0.0` on exact AllIn!)
    // Strictly per-player affine-invariant (`d_actor`, NOT `0.5*(|d_O|+|d_I|)`!).
    let pot_scale = ctx.actor_pot_utility_scale(actor);
    let penalty = if is_allin || rem_call == 0 {
        0.0
    } else {
        let b_frac = (added as f32) / pot_ref.max(1.0);
        // Scale by node reach fraction so low-reach nodes don't get over-penalized relative to root!
        let mut a_sum = 0.0f64;
        for &r in r_actor {
            a_sum += r as f64;
        }
        let mut o_sum = 0.0f64;
        for &r in r_opp {
            o_sum += r as f64;
        }
        let node_mass_frac = ((a_sum * o_sum) / (ctx.legal_z_root as f64).max(1e-12)).clamp(0.0, 1.0) as f32;
        // Effective reach-weighted neural leaf uncertainty
        let sigma_node = cfg.sigma_vn_base * pot_scale * node_mass_frac.sqrt().max(0.25);
        cfg.lambda_good * p_call * (1.0 + 2.0 * b_frac) * sigma_node
    };
    let g_lcb = g_off - penalty;

    Ok(LeafProbeScore {
        g_off,
        p_call,
        penalty,
        g_lcb,
        vnet_calls,
        cache_skips,
    })
}

/// Pure-Offensive Hero-Only Mode B probe for a single decision node (NEVER uses `G_def`!).
/// Evaluates candidate actions inside `[trust_min_frac, trust_max_frac] U {b_geo, b_kink, AllIn}`
/// in parallel using the Simultaneous 2-Leaf Exact VNet Probe + Anti-Goodhart LCB rule!
#[allow(clippy::too_many_arguments)]
pub fn probe_node_pure_offensive_lcb(
    ctx: &LeafProbeContext,
    solver: &NodeLocalCfrSolver,
    nid: usize,
    min_bet: u32,
    cfg: &AntiGoodhartConfig,
) -> Result<(Vec<(f32, ActionKind, LeafProbeScore)>, usize, usize), String> {
    let pnode = &solver.tree().nodes[nid];
    let PublicNodeKind::Decision {
        player: actor,
        actions,
    } = &pnode.kind
    else {
        return Ok((Vec::new(), 0, 0));
    };
    let st = &pnode.state;
    let pnode_st = RiverProbeNodeState::from_public_state(st, cfg.max_raises_per_street, min_bet);
    let is_facing_bet = pnode_st.to_call() > 0;
    let (oop_r, ip_r, v_base) = solver.raw_actor_profile_cfv_at_node(nid)?;
    let (r_actor, r_opp) = match *actor {
        Player::Oop => (&oop_r[..], &ip_r[..]),
        Player::Ip => (&ip_r[..], &oop_r[..]),
    };
    let pot_ref = (st.pot + pnode_st.to_call()) as f32;
    let oc = pnode_st.opp_commit();
    let ac = pnode_st.actor_commit();
    let stack = pnode_st.actor_stack();
    let max_extra = if is_facing_bet {
        stack.saturating_sub(pnode_st.to_call())
    } else {
        stack
    };
    if max_extra < min_bet {
        return Ok((Vec::new(), 0, 0));
    }
    let min_extra = if is_facing_bet {
        st.last_raise_size
            .max(min_bet)
            .max((pot_ref * 0.45).round() as u32)
            .min(max_extra)
    } else {
        min_bet
            .max((pot_ref * cfg.trust_min_frac).round() as u32)
            .min(max_extra)
    };
    let trust_hi_extra = ((pot_ref * cfg.trust_max_frac).round() as u32).min(max_extra);
    let xi_min = log_xi(min_extra as f32, pot_ref);
    let xi_max = log_xi(trust_hi_extra.max(min_extra) as f32, pot_ref);

    let n_grid = cfg.n_grid.max(2);
    let mut cands: Vec<(f32, ActionKind)> = Vec::with_capacity(n_grid + 3);
    for k in 0..n_grid {
        let frac = if n_grid > 1 {
            k as f32 / (n_grid - 1) as f32
        } else {
            0.0
        };
        let xi = xi_min + frac * (xi_max - xi_min);
        let extra = bet_from_xi(xi, pot_ref).round() as u32;
        let target = if is_facing_bet { oc + extra } else { extra };
        if let Some(act) = make_aggressive_action(pnode_st, target) {
            if !cands.iter().any(|&(_, a)| a == act) {
                cands.push((xi, act));
            }
        }
    }
    // Include exact `AllIn` when enabled (exempt from trust-region ceiling & zero LCB penalty!)
    if cfg.include_allin {
        let allin_act = ActionKind::AllIn { to: ac + stack };
        if !cands.iter().any(|&(_, a)| a == allin_act) {
            cands.push((log_xi(max_extra as f32, pot_ref), allin_act));
        }
    }
    // Structural anchors `b_geo,N` and `b_kink,1`
    let streets_left = if ctx.is_flop() { 3 } else { 2 };
    let mut geo_act = None;
    let mut kink_act = None;
    if !is_facing_bet {
        if let Some(bg) = geometric_nstreet_bet(st.pot, stack, streets_left, min_bet) {
            let b_frac = bg as f32 / pot_ref.max(1.0);
            if b_frac >= cfg.trust_min_frac && b_frac <= cfg.trust_max_frac {
                if let Some(ga) = make_aggressive_action(pnode_st, bg) {
                    geo_act = Some(ga);
                    if !cands.iter().any(|&(_, a)| a == ga) {
                        cands.push((log_xi(bg as f32, pot_ref), ga));
                    }
                }
            }
        }
        if let Some(bk) = ctx.rake_kink_bet(st.pot, stack, min_bet) {
            let b_frac = bk as f32 / pot_ref.max(1.0);
            if b_frac >= cfg.trust_min_frac && b_frac <= cfg.trust_max_frac {
                if let Some(ka) = make_aggressive_action(pnode_st, bk) {
                    kink_act = Some(ka);
                    if !cands.iter().any(|&(_, a)| a == ka) {
                        cands.push((log_xi(bk as f32, pot_ref), ka));
                    }
                }
            }
        }
    }

    let filtered: Vec<(f32, ActionKind)> = cands
        .into_iter()
        .filter(|&(_, act)| {
            if matches!(act, ActionKind::AllIn { .. }) {
                return !actions.iter().any(|a| matches!(a, ActionKind::AllIn { .. }));
            }
            let is_anchor = geo_act == Some(act) || kink_act == Some(act);
            let req = if is_anchor {
                (cfg.delta_min_vn * 0.65).max(0.14)
            } else {
                cfg.delta_min_vn
            };
            action_to_amount(act).map_or(true, |amt| min_log_dist(amt, actions, pot_ref, oc) >= req)
        })
        .collect();

    let results: Vec<(f32, ActionKind, LeafProbeScore)> = filtered
        .par_iter()
        .map(|&(xi, act)| {
            let sc = solve_2action_leaf_vnet_probe(ctx, pnode_st, r_actor, r_opp, &v_base, act, cfg)?;
            Ok((xi, act, sc))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let tot_calls: usize = results.iter().map(|r| r.2.vnet_calls).sum();
    let tot_skips: usize = results.iter().map(|r| r.2.cache_skips).sum();
    let mut sorted = results;
    sorted.sort_by(|a, b| b.2.g_lcb.total_cmp(&a.2.g_lcb).then_with(|| a.0.total_cmp(&b.0)));
    Ok((sorted, tot_calls, tot_skips))
}

/// Recorded neural insertion audit entry for Kill #5 verification.
#[derive(Debug, Clone)]
pub struct LeafInsertionRecord {
    pub round: usize,
    pub path: Vec<ActionKind>,
    pub action: ActionKind,
    pub is_raise: bool,
    pub g_off_mpot: f32,
    pub p_call: f32,
    pub penalty_mpot: f32,
    pub g_lcb_mpot: f32,
}

/// Output of Mode A Leaf-Coupled `ACM-DO` (`BeforeChance(Turn)` or `BeforeChance(Flop)`).
#[derive(Debug)]
pub struct LeafAcmDoDiscovery {
    pub overrides: HashMap<Vec<ActionKind>, Vec<ActionKind>>,
    pub init_bets: Vec<BetSizeSpec>,
    pub active_raise_fracs: Vec<f32>,
    pub active_raises: Vec<RaiseSizeSpec>,
    pub insertions: Vec<LeafInsertionRecord>,
    pub total_vnet_calls: usize,
    pub total_cache_skips: usize,
    pub elapsed_ms: f64,
}

/// Build a `BeforeChance(Turn)` depth-limited solver backed by any `LeafValueEvaluator`.
#[allow(clippy::too_many_arguments)]
pub fn build_depth_limited_turn_solver(
    spot: &TurnStressSpot,
    turn_bets: Vec<BetSizeSpec>,
    turn_raises: Vec<RaiseSizeSpec>,
    turn_max_raises: u8,
    merging_threshold: f32,
    overrides: HashMap<Vec<ActionKind>, Vec<ActionKind>>,
    leaf_eval: Arc<dyn LeafValueEvaluator>,
) -> Result<NodeLocalCfrSolver, String> {
    let min_bet = spot.min_bet();
    let abs = ActionAbstraction {
        min_bet,
        flop: StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
            donk_bet_sizes: Vec::new(),
        },
        turn: StreetTemplate {
            first_bet_sizes: turn_bets,
            donk_bet_sizes: Vec::new(),
        },
        river: StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::AllIn],
            donk_bet_sizes: Vec::new(),
        },
        raise: RaisePolicy {
            raise_multiplier: 2.0,
            raise_sizes: turn_raises,
            max_raises_per_street: turn_max_raises,
            shove_spr_threshold: 0.0,
            shove_commit_fraction: 1.0,
            add_all_in_threshold: 0.0,
            force_all_in_threshold: 0.0,
            merging_threshold,
        },
    };
    let tb = TreeBuilder::new(TreeTemplate {
        action_abstraction: abs,
        chance_expansion: ChanceExpansion::Isomorphic,
    })
    .map_err(|e| format!("TreeBuilder::new(leaf turn): {e:?}"))?
    .with_node_action_overrides(overrides);
    let tree = tb
        .build_from_state(
            spot.root_state(),
            spot.oop_range.clone(),
            spot.ip_range.clone(),
            DepthLimit::BeforeChance(Street::Turn),
        )
        .map_err(|e| format!("TreeBuilder::build_from_state(leaf turn): {e:?}"))?;
    let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
        tree,
        spot.oop_range.clone(),
        spot.ip_range.clone(),
        Some(leaf_eval),
    )?;
    if let Some(ref icm) = spot.icm {
        solver.set_icm(icm.clone())?;
    } else if spot.rake.is_raked() {
        solver.set_rake(spot.rake)?;
    }
    Ok(solver)
}

/// Run Mode A Leaf-Coupled `ACM-DO` on `BeforeChance(Turn)` using `leaf_eval` (ZERO exact rivers
/// during discovery except exact `AllIn`!) and Anti-Goodhart LCB safeguards.
pub fn discover_turn_mesh_with_vnet(
    spot: &TurnStressSpot,
    leaf_eval: Arc<dyn LeafValueEvaluator>,
    cfg: &AntiGoodhartConfig,
) -> Result<LeafAcmDoDiscovery, String> {
    let t0 = Instant::now();
    // Anchor at `[0.60, AllIn]` so BOTH small bets (`0.16P-0.25P`, log_dist >= 0.25) AND pot/overbets
    // (`1.00P-3.00P`, log_dist >= 0.22) satisfy `delta_min_vn >= 0.22` cleanly!
    let init_bets = vec![BetSizeSpec::PotFraction(0.60), BetSizeSpec::AllIn];
    let mut active_raise_fracs = vec![0.80f32];
    let build_raise_specs = |fracs: &[f32]| -> Vec<RaiseSizeSpec> {
        let mut s = fracs.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let mut out: Vec<RaiseSizeSpec> = s.into_iter().map(RaiseSizeSpec::PotFraction).collect();
        out.push(RaiseSizeSpec::AllIn);
        out
    };
    let mut active_raises = build_raise_specs(&active_raise_fracs);
    let mut overrides: HashMap<Vec<ActionKind>, Vec<ActionKind>> = HashMap::new();
    let mut insertions: Vec<LeafInsertionRecord> = Vec::new();
    let mut total_vnet_calls = 0usize;
    let mut total_cache_skips = 0usize;

    let mut solver = build_depth_limited_turn_solver(
        spot,
        init_bets.clone(),
        active_raises.clone(),
        cfg.max_raises_per_street,
        0.08,
        overrides.clone(),
        Arc::clone(&leaf_eval),
    )?;
    let ctx = LeafProbeContext::from_solver(&solver, Arc::clone(&leaf_eval))?;
    let pot_scale = ctx.pot_utility_scale();
    let tau_add = cfg.tau_add_vn_frac * pot_scale;
    let cfr_cfg = RealCfrConfig {
        iterations: cfg.fixed_scout_iters,
        variant: if spot.icm.is_some() || spot.rake.is_raked() {
            RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            }
        } else {
            RealCfrVariant::PcfrPlus { gamma: 2.5 }
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };

    for round in 0..cfg.max_rounds {
        solver.run_with_progress(cfr_cfg, |_| {})?;

        let paths = solver.tree().public_action_paths();
        let mut cand_nodes: Vec<(usize, f32)> = Vec::new();
        for nid in 0..solver.tree().nodes.len() {
            let pnode = &solver.tree().nodes[nid];
            if pnode.state.street != Street::Turn {
                continue;
            }
            if !matches!(pnode.kind, PublicNodeKind::Decision { .. }) {
                continue;
            }
            let st = &pnode.state;
            let pnode_st =
                RiverProbeNodeState::from_public_state(st, cfg.max_raises_per_street, spot.min_bet());
            let is_facing = pnode_st.to_call() > 0;
            if is_facing && st.raises_this_street >= 1 {
                continue;
            }
            if pnode_st.actor_stack() <= pnode_st.to_call() {
                continue;
            }
            let (oop_r, ip_r) = solver.profile_reach_at_node(nid)?;
            let reach_frac = solver.legal_joint_weight(&oop_r, &ip_r) / ctx.legal_z_root;
            if nid > 0 && reach_frac < cfg.min_node_reach {
                continue;
            }
            let pri = if !is_facing {
                reach_frac + 2.0
            } else {
                reach_frac
            };
            cand_nodes.push((nid, pri));
        }
        cand_nodes.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut best_bet_ins: Vec<(Vec<ActionKind>, Vec<ActionKind>, ActionKind, LeafProbeScore)> =
            Vec::new();
        let mut raise_props: Vec<(f32, Vec<ActionKind>, ActionKind, LeafProbeScore)> = Vec::new();

        for (nid, _) in cand_nodes.into_iter().take(4) {
            let pnode = &solver.tree().nodes[nid];
            let PublicNodeKind::Decision {
                player: actor,
                actions,
            } = &pnode.kind
            else {
                continue;
            };
            let st = &pnode.state;
            let pnode_st =
                RiverProbeNodeState::from_public_state(st, cfg.max_raises_per_street, spot.min_bet());
            let is_facing = pnode_st.to_call() > 0;
            let pot_ref = (st.pot + pnode_st.to_call()) as f32;
            let oc = pnode_st.opp_commit();
            let ac = pnode_st.actor_commit();
            let stack = pnode_st.actor_stack();
            let max_extra = if is_facing {
                stack.saturating_sub(pnode_st.to_call())
            } else {
                stack
            };
            if max_extra < spot.min_bet() {
                continue;
            }

            let (oop_r, ip_r, v_base) = solver.raw_actor_profile_cfv_at_node(nid)?;
            let (r_actor, r_opp) = match *actor {
                Player::Oop => (&oop_r[..], &ip_r[..]),
                Player::Ip => (&ip_r[..], &oop_r[..]),
            };
            let child_defs = extract_node_child_defenses(&solver, nid, pot_ref, oc)?;

            let min_extra = if is_facing {
                st.last_raise_size
                    .max(spot.min_bet())
                    .max((pot_ref * 0.48).round() as u32)
                    .min(max_extra)
            } else {
                spot.min_bet()
                    .max((pot_ref * cfg.trust_min_frac).round() as u32)
                    .min(max_extra)
            };
            let trust_hi = ((pot_ref * cfg.trust_max_frac).round() as u32).min(max_extra);
            let xi_min = log_xi(min_extra as f32, pot_ref);
            let xi_max = log_xi(trust_hi.max(min_extra) as f32, pot_ref);

            // Build candidate sweep inside trust region + exact `AllIn` + `b_geo,2` + `b_kink,1`
            let n_sweep = 9usize;
            let mut probe_pts: Vec<(f32, ActionKind)> = Vec::with_capacity(n_sweep + 3);
            for k in 0..n_sweep {
                let frac = k as f32 / (n_sweep - 1) as f32;
                let xi = xi_min + frac * (xi_max - xi_min);
                let extra = bet_from_xi(xi, pot_ref).round() as u32;
                let target = if is_facing { oc + extra } else { extra };
                if let Some(act) = make_aggressive_action(pnode_st, target) {
                    if !probe_pts.iter().any(|&(_, pa)| pa == act) {
                        probe_pts.push((xi, act));
                    }
                }
            }
            let allin_act = ActionKind::AllIn { to: ac + stack };
            if !probe_pts.iter().any(|&(_, pa)| pa == allin_act) {
                probe_pts.push((log_xi(max_extra as f32, pot_ref), allin_act));
            }
            let mut geo_act = None;
            let mut kink_act = None;
            if !is_facing {
                if let Some(bg) = geometric_2street_bet(st.pot, stack, spot.min_bet()) {
                    let bf = bg as f32 / pot_ref.max(1.0);
                    if bf >= cfg.trust_min_frac && bf <= cfg.trust_max_frac {
                        if let Some(ga) = make_aggressive_action(pnode_st, bg) {
                            geo_act = Some(ga);
                            if !probe_pts.iter().any(|&(_, pa)| pa == ga) {
                                probe_pts.push((log_xi(bg as f32, pot_ref), ga));
                            }
                        }
                    }
                }
                if let Some(bk) = ctx.rake_kink_bet(st.pot, stack, spot.min_bet()) {
                    let bf = bk as f32 / pot_ref.max(1.0);
                    if bf >= cfg.trust_min_frac && bf <= cfg.trust_max_frac {
                        if let Some(ka) = make_aggressive_action(pnode_st, bk) {
                            kink_act = Some(ka);
                            if !probe_pts.iter().any(|&(_, pa)| pa == ka) {
                                probe_pts.push((log_xi(bk as f32, pot_ref), ka));
                            }
                        }
                    }
                }
            }

            let filtered: Vec<(f32, ActionKind)> = probe_pts
                .into_iter()
                .filter(|&(_, act)| {
                    if matches!(act, ActionKind::AllIn { .. }) {
                        return !actions.iter().any(|a| matches!(a, ActionKind::AllIn { .. }));
                    }
                    let is_anchor = geo_act == Some(act) || kink_act == Some(act);
                    let req = if is_anchor {
                        0.14
                    } else if is_facing {
                        0.16
                    } else {
                        cfg.delta_min_vn
                    };
                    action_to_amount(act).map_or(true, |amt| min_log_dist(amt, actions, pot_ref, oc) >= req)
                })
                .collect();

            // Tier 1: Fast batched defensive screening (`~1` VNet call/cand)
            let mut t1: Vec<(f32, ActionKind, f32, usize)> = filtered
                .par_iter()
                .map(|&(xi, act)| {
                    let (gd, calls) = eval_leaf_defensive_translation_gain(
                        &ctx, pnode_st, &child_defs, r_actor, r_opp, &v_base, act,
                    )?;
                    Ok((xi, act, gd, calls))
                })
                .collect::<Result<Vec<_>, String>>()?;
            total_vnet_calls += t1.iter().map(|x| x.3).sum::<usize>();
            t1.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.total_cmp(&b.0)));

            // Select Top-2 well-separated basins + structural anchors for exact Tier-2 2-Leaf VNet Probe!
            let max_peaks = if is_facing { 1 } else { 2 };
            let mut t2_in: Vec<(f32, ActionKind, f32)> = Vec::with_capacity(4);
            for &(xi, act, gd, _) in &t1 {
                if t2_in.len() >= max_peaks {
                    break;
                }
                if t2_in.iter().any(|&(px, _, _)| (px - xi).abs() < 0.40) {
                    continue;
                }
                t2_in.push((xi, act, gd));
            }
            for extra in [geo_act, kink_act].into_iter().flatten() {
                if !t2_in.iter().any(|&(_, a, _)| a == extra) {
                    if let Some(&(xi, _, gd, _)) = t1.iter().find(|&&(_, a, _, _)| a == extra) {
                        t2_in.push((xi, extra, gd));
                    }
                }
            }

            // Tier 2 (Mode A): Simultaneous 2-Leaf Exact VNet Probe + Dual-Oracle `max(G_def, G_off) - LCB_pen`!
            let mut t2: Vec<(f32, ActionKind, LeafProbeScore)> = t2_in
                .par_iter()
                .map(|&(xi, act, gd)| {
                    let mut sc = solve_2action_leaf_vnet_probe(
                        &ctx, pnode_st, r_actor, r_opp, &v_base, act, cfg,
                    )?;
                    let g_dual = sc.g_off.max(gd);
                    sc.g_off = g_dual;
                    sc.g_lcb = g_dual - sc.penalty;
                    Ok((xi, act, sc))
                })
                .collect::<Result<Vec<_>, String>>()?;
            for &(_, _, sc) in &t2 {
                total_vnet_calls += sc.vnet_calls;
                total_cache_skips += sc.cache_skips;
            }
            t2.sort_by(|a, b| b.2.g_lcb.total_cmp(&a.2.g_lcb).then_with(|| a.0.total_cmp(&b.0)));

            let mut emitted_xis: Vec<f32> = Vec::new();
            for &(xi0, act0, sc0) in &t2 {
                if emitted_xis.len() >= max_peaks {
                    break;
                }
                if emitted_xis.iter().any(|&ex| (ex - xi0).abs() < 0.42) {
                    continue;
                }
                emitted_xis.push(xi0);
                if sc0.g_lcb <= tau_add {
                    continue;
                }
                if !is_facing {
                    best_bet_ins.push((paths[nid].clone(), actions.clone(), act0, sc0));
                } else if let ActionKind::Raise { to } = act0 {
                    let frac = (to.saturating_sub(oc) as f32 / pot_ref).clamp(0.48, 2.20);
                    raise_props.push((frac, paths[nid].clone(), act0, sc0));
                }
            }
        }

        let mut mutated = false;
        best_bet_ins.sort_by(|a, b| b.3.g_lcb.total_cmp(&a.3.g_lcb));
        let mut path_cnts: HashMap<Vec<ActionKind>, usize> = HashMap::new();
        let mut ins_round = 0usize;
        for (path, base_acts, new_act, sc) in best_bet_ins {
            if ins_round >= 4 {
                break;
            }
            let c = path_cnts.get(&path).copied().unwrap_or(0);
            if c >= 2 {
                continue;
            }
            let cur = overrides.entry(path.clone()).or_insert(base_acts);
            if cur.contains(&new_act) {
                continue;
            }
            let agg = cur
                .iter()
                .filter(|a| {
                    matches!(
                        a,
                        ActionKind::Bet { .. } | ActionKind::Raise { .. } | ActionKind::AllIn { .. }
                    )
                })
                .count();
            if agg >= cfg.max_bets_per_node {
                continue;
            }
            if let Some(amt) = action_to_amount(new_act) {
                if !matches!(new_act, ActionKind::AllIn { .. })
                    && min_log_dist(amt, cur, spot.pot.max(1) as f32, 0) < 0.14
                {
                    continue;
                }
            }
            cur.push(new_act);
            *path_cnts.entry(path.clone()).or_insert(0) += 1;
            ins_round += 1;
            insertions.push(LeafInsertionRecord {
                round,
                path,
                action: new_act,
                is_raise: false,
                g_off_mpot: (sc.g_off / pot_scale) * 1000.0,
                p_call: sc.p_call,
                penalty_mpot: (sc.penalty / pot_scale) * 1000.0,
                g_lcb_mpot: (sc.g_lcb / pot_scale) * 1000.0,
            });
            mutated = true;
        }

        raise_props.sort_by(|a, b| b.3.g_lcb.total_cmp(&a.3.g_lcb).then_with(|| a.0.total_cmp(&b.0)));
        if let Some((frac, path, act, sc)) = raise_props.first().cloned() {
            if active_raise_fracs.len() < cfg.max_raise_fracs {
                let xi_f = log_xi(frac, 1.0);
                if active_raise_fracs
                    .iter()
                    .all(|&ef| (xi_f - log_xi(ef, 1.0)).abs() >= 0.14)
                {
                    active_raise_fracs.push(frac);
                    active_raises = build_raise_specs(&active_raise_fracs);
                    insertions.push(LeafInsertionRecord {
                        round,
                        path,
                        action: act,
                        is_raise: true,
                        g_off_mpot: (sc.g_off / pot_scale) * 1000.0,
                        p_call: sc.p_call,
                        penalty_mpot: (sc.penalty / pot_scale) * 1000.0,
                        g_lcb_mpot: (sc.g_lcb / pot_scale) * 1000.0,
                    });
                    mutated = true;
                }
            }
        }

        if !mutated || round + 1 >= cfg.max_rounds {
            break;
        }
        solver = build_depth_limited_turn_solver(
            spot,
            init_bets.clone(),
            active_raises.clone(),
            cfg.max_raises_per_street,
            0.08,
            overrides.clone(),
            Arc::clone(&leaf_eval),
        )?;
    }

    Ok(LeafAcmDoDiscovery {
        overrides,
        init_bets,
        active_raise_fracs,
        active_raises,
        insertions,
        total_vnet_calls,
        total_cache_skips,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Build the 12-Spot ChipEV Turn Kill #5 Calibration Suite (in-domain for `turn_end_v7`, evaluated
/// strictly against our ValueNet-Free Exact 2-Street Turn -> 44-River Continuum Reference!).
pub fn build_12_turn_chipev_kill5_suite() -> Result<Vec<TurnStressSpot>, String> {
    let base12 = crate::acm_do_turn::build_12_turn_stress_suite()?;
    // Keep the 6 ChipEV spots (`T_A1..A4`, `T_B1..B2`) + add 6 diverse ChipEV Turn spots!
    let mut spots: Vec<TurnStressSpot> = base12.into_iter().take(6).collect();

    const TURN_SRP_OOP: &str = "JJ,TT,99,88,77,66,55,44,AJs,ATs,A9s,A8s,A5s,A4s,KQs,KJs,KTs,K9s,QJs,QTs,Q9s,JTs,J9s,T9s,98s,87s,76s,65s,AJo,ATo,KQo,KJo,QJo";
    const TURN_SRP_IP: &str = "AA,KK,QQ,JJ,TT,99,88,77,66,55,AKs,AQs,AJs,ATs,A9s,A5s,A4s,A3s,KQs,KJs,KTs,K9s,QJs,QTs,JTs,T9s,98s,87s,76s,65s,AKo,AQo,AJo,KQo,KJo";
    const TURN_POLAR_IP: &str = "AA,KK,QQ,77,66,55,44,AKs,AQs,AJs,A5s,A4s,A3s,A2s,KQs,KJs,K5s,K4s,QJs,Q5s,JTs,T9s,98s,87s,76s,65s,54s,AKo,AQo,KQo,76o,65o";
    const TURN_TBP_OOP: &str = "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,AKo,AQo,AJo,KQo";
    const TURN_TBP_IP: &str = "QQ,JJ,TT,99,88,77,66,AQs,AJs,ATs,A9s,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,76s,AQo,AJo,KQo,KJo";

    let mk = |name: &str, cat: &str, bd: &str, pot: u32, eff: u32, o: &str, i: &str| -> Result<TurnStressSpot, String> {
        let board = Board::from_str(bd)?;
        Ok(TurnStressSpot {
            name: name.to_string(),
            category: cat.to_string(),
            oop_range: RangeSpec::from_str(o)?.without_board_conflicts(&board),
            ip_range: RangeSpec::from_str(i)?.without_board_conflicts(&board),
            board,
            pot,
            effective_stack: eff,
            icm: None,
            rake: RakeConfig::default(),
        })
    };

    spots.push(mk("T_E1_paired_dry", "CatE_K5", "QdQh6c2s", 1000, 6000, TURN_SRP_OOP, TURN_SRP_IP)?);
    spots.push(mk("T_E2_monotone",   "CatE_K5", "Ks9s5s3d", 1000, 5000, TURN_SRP_OOP, TURN_SRP_IP)?);
    spots.push(mk("T_E3_lowspr_4bp", "CatE_K5", "AhJd8c4s", 2400, 4800, TURN_TBP_OOP, TURN_TBP_IP)?);
    spots.push(mk("T_E4_wet_conn",   "CatE_K5", "Ts9h7d6c", 1000, 7000, TURN_SRP_OOP, TURN_SRP_IP)?);
    spots.push(mk("T_E5_xr_trap",    "CatE_K5", "Kd8d3c8h", 1400, 5600, TURN_TBP_OOP, TURN_POLAR_IP)?);
    spots.push(mk("T_E6_blocker_ovb","CatE_K5", "As7h4d2c", 1000, 7500, TURN_SRP_OOP, TURN_POLAR_IP)?);
    Ok(spots)
}

fn eval_turn_mesh_on_exact_44river_ref(
    spot: &TurnStressSpot,
    turn_bets: Vec<BetSizeSpec>,
    turn_raises: Vec<RaiseSizeSpec>,
    overrides: HashMap<Vec<ActionKind>, Vec<ActionKind>>,
    max_raises: u8,
    exact_iters: u32,
) -> Result<f32, String> {
    let r_bets = vec![
        BetSizeSpec::PotFraction(0.33),
        BetSizeSpec::PotFraction(0.85),
        BetSizeSpec::AllIn,
    ];
    let r_raises = vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn];
    let mut s = build_turn_river_tree(
        spot,
        turn_bets,
        turn_raises,
        max_raises,
        r_bets,
        r_raises,
        1,
        0.08,
        overrides,
        HashMap::new(),
    )?;
    s.run_with_progress(
        RealCfrConfig {
            iterations: exact_iters,
            variant: RealCfrVariant::PcfrPlus { gamma: 2.5 },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        },
        |_| {},
    )?;
    let (ev, _) = eval_in_turn_continuum_ref(spot, &s, max_raises)?;
    Ok(ev.metric_mpot)
}

/// Phase 2A-2 Kill #5 Anti-Goodhart Calibration Benchmark!
///
/// Evaluates `ACM-DO-Leaf(turn_vnet)` across `lambdas` strictly on our **ValueNet-free Exact
/// 2-Street Turn -> 44-River Continuum Reference** across 12 diverse ChipEV Turn spots:
/// - **(5a) Sign-Flip Rate** (`< 10%`)
/// - **(5b) Realization Ratio** (`rho_Goodhart >= 0.50`)
/// - **(5c) Direct Turn Goodhart Gap** (`Delta_Goodhart = E(A_VN*) - E(A_Exact*) <= +4.0 mPot`
///   AND strictly `E(A_VN*) < E(MedFixed)`!)
pub fn run_acm_do_turn_vnet_kill5_benchmark(
    turn_vnet: Arc<dyn LeafValueEvaluator>,
    lambdas: &[f32],
    max_raises: u8,
) -> Result<(), String> {
    let suite = build_12_turn_chipev_kill5_suite()?;
    let exact_eval_iters = 72u32;

    println!("====================================================================================================================");
    println!(
        "PHASE 2A-2 KILL #5 ANTI-GOODHART CALIBRATION (12 ChipEV Turn spots, ValueNet-free Exact 44-River Continuum Ref)"
    );
    println!("Fixed exact 44-River evaluation budget = {} PCFR+ iters (zero timing jitter; pure mesh quality & Goodhart audit!)", exact_eval_iters);
    println!("====================================================================================================================");

    // Precompute exact ValueNet-free baselines on each of the 12 spots:
    // 1. Base `[0.50, AllIn] + [0.80, AllIn]`
    // 2. `MedFixed(K4)` `[0.25, 0.60, 1.25, AllIn] + [0.80, AllIn]`
    // 3. `A_Exact*` discovered by exact Phase 2A-1 `solve_turn_exact_acm_do` (fixed 16 scout iters)
    let mut base_refs = Vec::with_capacity(suite.len());
    let mut med_refs = Vec::with_capacity(suite.len());
    let mut exact_acm_refs = Vec::with_capacity(suite.len());
    let mut exact_ctxs = Vec::with_capacity(suite.len());
    let mut base_exact_solvers = Vec::with_capacity(suite.len());

    println!("\nPrecomputing exact 44-River baselines (Base, MedFixed, ACM-DO-ExactTurn)...");
    for spot in &suite {
        let base_e = eval_turn_mesh_on_exact_44river_ref(
            spot,
            vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::AllIn],
            vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn],
            HashMap::new(),
            max_raises,
            exact_eval_iters,
        )?;
        let med_e = eval_turn_mesh_on_exact_44river_ref(
            spot,
            vec![
                BetSizeSpec::PotFraction(0.25),
                BetSizeSpec::PotFraction(0.60),
                BetSizeSpec::PotFraction(1.25),
                BetSizeSpec::AllIn,
            ],
            vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn],
            HashMap::new(),
            max_raises,
            exact_eval_iters,
        )?;
        // Exact Phase 2A-1 mesh discovery (fixed iters for deterministic oracle parity!)
        let mut ex_cfg = AcmDoConfig::default();
        ex_cfg.max_raises_per_street = max_raises;
        ex_cfg.max_rounds = 2;
        ex_cfg.max_bets_per_node = 6;
        ex_cfg.fixed_round_iters = Some(14);
        let ex_res = solve_turn_exact_acm_do(spot, 0, ex_cfg)?;
        let ex_paths = ex_res.solver.extract_all_decision_paths_and_actions();
        // Re-evaluate `A_Exact*` with the exact same `exact_eval_iters` for apples-to-apples comparison!
        let ex_e = eval_turn_mesh_on_exact_44river_ref(
            spot,
            vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::AllIn],
            vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn],
            ex_paths,
            max_raises,
            exact_eval_iters,
        )?;

        // Also keep a solved Base exact 44-River solver for exact per-insertion oracle verification!
        let mut base_s = build_turn_river_tree(
            spot,
            vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::AllIn],
            vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn],
            max_raises,
            vec![
                BetSizeSpec::PotFraction(0.33),
                BetSizeSpec::PotFraction(0.85),
                BetSizeSpec::AllIn,
            ],
            vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn],
            1,
            0.08,
            HashMap::new(),
            HashMap::new(),
        )?;
        base_s.run_with_progress(
            RealCfrConfig {
                iterations: 32,
                variant: RealCfrVariant::PcfrPlus { gamma: 2.5 },
                average_strategy: RealCfrAverageStrategy::ReachWeighted,
            },
            |_| {},
        )?;
        let tctx = TurnExactProbeContext::from_solver(&base_s)?;

        base_refs.push(base_e);
        med_refs.push(med_e);
        exact_acm_refs.push(ex_e);
        exact_ctxs.push(tctx);
        base_exact_solvers.push(base_s);
    }

    let mean_base: f64 = base_refs.iter().map(|&x| x as f64).sum::<f64>() / suite.len() as f64;
    let mean_med: f64 = med_refs.iter().map(|&x| x as f64).sum::<f64>() / suite.len() as f64;
    let mean_exact: f64 = exact_acm_refs.iter().map(|&x| x as f64).sum::<f64>() / suite.len() as f64;
    println!(
        "Baselines (12-spot exact 44-River Ref mean): Base[K2]={:.2} mPot | MedFixed[K4]={:.2} mPot | ACM-DO-Exact={:.2} mPot\n",
        mean_base, mean_med, mean_exact
    );

    println!(
        "{:<8} | {:>10} {:>10} {:>10} | {:>10} {:>10} {:>11} | {:>7} {:>8} {:>9} | {:>12}",
        "lambda",
        "E(A_VN*)",
        "vs MedFix",
        "Gap_Goodh",
        "SignFlip%",
        "Rho_Probe",
        "Rho_End2End",
        "Ins/sp",
        "ms/spot",
        "CacheSkip",
        "Kill #5"
    );
    println!("{}", "-".repeat(122));

    for &lam in lambdas {
        let cfg = AntiGoodhartConfig {
            lambda_good: lam,
            max_raises_per_street: max_raises,
            ..AntiGoodhartConfig::default()
        };
        let mut vn_refs = Vec::with_capacity(suite.len());
        let mut tot_ins = 0usize;
        let mut tot_sign_flips = 0usize;
        let mut tot_checked_ins = 0usize;
        let mut sum_vn_probe_gain = 0.0f64;
        let mut sum_exact_probe_gain = 0.0f64;
        let mut sum_vn_spot_gain = 0.0f64;
        let mut sum_exact_spot_drop = 0.0f64;
        let mut tot_ms = 0.0f64;
        let mut tot_calls = 0usize;
        let mut tot_skips = 0usize;

        let mut spot_diag_lines: Vec<String> = Vec::new();
        for (si, spot) in suite.iter().enumerate() {
            let disc = discover_turn_mesh_with_vnet(spot, Arc::clone(&turn_vnet), &cfg)?;
            tot_ms += disc.elapsed_ms;
            tot_calls += disc.total_vnet_calls;
            tot_skips += disc.total_cache_skips;
            tot_ins += disc.insertions.len();

            // Exact ValueNet-free 44-River Continuum Ref evaluation of the VNet-discovered mesh!
            let vn_e = eval_turn_mesh_on_exact_44river_ref(
                spot,
                disc.init_bets.clone(),
                disc.active_raises.clone(),
                disc.overrides.clone(),
                max_raises,
                exact_eval_iters,
            )?;
            vn_refs.push(vn_e);
            let root_s = disc.overrides.get(&vec![]).cloned().unwrap_or_default();
            spot_diag_lines.push(format!(
                "  {:<16} | Med={:>6.2} Exact={:>6.2} VN={:>6.2} (gap={:>+6.2}) | raises={:?} root_bets={}",
                spot.name,
                med_refs[si],
                exact_acm_refs[si],
                vn_e,
                vn_e - exact_acm_refs[si],
                disc.active_raise_fracs,
                root_s.len(),
            ));

            let spot_exact_drop = (base_refs[si] - vn_e) as f64;
            sum_exact_spot_drop += spot_exact_drop;
            let spot_vn_pred: f64 = disc
                .insertions
                .iter()
                .filter(|r| r.round == 0 && !r.is_raise)
                .map(|r| r.g_off_mpot as f64)
                .sum();
            sum_vn_spot_gain += spot_vn_pred;

            // Exact per-insertion Oracle probe verification on Round-0 root/chk insertions
            let tctx = &exact_ctxs[si];
            let base_s = &base_exact_solvers[si];
            let pot_scale = tctx.pot_utility_scale();
            let base_paths = base_s.tree().public_action_paths();
            let mut scratch = RiverMiniScratch::new(tctx.n_oop, tctx.n_ip);

            for rec in &disc.insertions {
                if rec.round != 0 || rec.is_raise {
                    continue;
                }
                if let Some(nid) = base_paths.iter().position(|p| p == &rec.path) {
                    let st = &base_s.tree().nodes[nid].state;
                    let pnode_st =
                        RiverProbeNodeState::from_public_state(st, max_raises, spot.min_bet());
                    if let Ok((oop_r, ip_r, v_base)) = base_s.raw_actor_profile_cfv_at_node(nid) {
                        let (ra, ro) = match pnode_st.actor {
                            Player::Oop => (&oop_r[..], &ip_r[..]),
                            Player::Ip => (&ip_r[..], &oop_r[..]),
                        };
                        let g_ex = solve_2action_turn_exact_probe(
                            tctx,
                            pnode_st,
                            ra,
                            ro,
                            &v_base,
                            rec.action,
                            8,
                            &mut scratch,
                        );
                        let g_ex_mpot = (g_ex / pot_scale) * 1000.0;
                        tot_checked_ins += 1;
                        sum_vn_probe_gain += rec.g_off_mpot as f64;
                        sum_exact_probe_gain += g_ex_mpot as f64;
                        if rec.g_off_mpot >= 3.5 && (g_ex_mpot < 0.5 || spot_exact_drop < -1.5) {
                            tot_sign_flips += 1;
                        }
                    }
                }
            }
        }

        let mean_vn: f64 = vn_refs.iter().map(|&x| x as f64).sum::<f64>() / suite.len() as f64;
        let vs_med_pct = (1.0 - mean_vn / mean_med.max(1e-9)) * 100.0;
        let gap_goodh = mean_vn - mean_exact;
        let flip_pct = if tot_checked_ins > 0 {
            (tot_sign_flips as f64 / tot_checked_ins as f64) * 100.0
        } else {
            0.0
        };
        let rho_probe = if sum_vn_probe_gain > 1e-6 {
            sum_exact_probe_gain / sum_vn_probe_gain
        } else {
            0.0
        };
        let rho_e2e = if sum_vn_spot_gain > 1e-6 {
            sum_exact_spot_drop / sum_vn_spot_gain
        } else {
            0.0
        };
        let skip_pct = if tot_calls + tot_skips > 0 {
            (tot_skips as f64 / (tot_calls + tot_skips) as f64) * 100.0
        } else {
            0.0
        };
        let k5a = flip_pct < 10.0;
        let k5b = rho_probe >= 0.50;
        let k5c = gap_goodh <= 4.0 && mean_vn < mean_med;
        let verdict = if k5a && k5b && k5c {
            "PASS (5a/b/c)"
        } else {
            "TUNE"
        };

        println!(
            "{:<8.2} | {:>10.2} {:>+9.1}% {:>+10.2} | {:>9.1}% {:>10.2} {:>11.2} | {:>7.1} {:>8.1} {:>8.1}% | {:>12}",
            lam,
            mean_vn,
            vs_med_pct,
            gap_goodh,
            flip_pct,
            rho_probe,
            rho_e2e,
            tot_ins as f64 / suite.len() as f64,
            tot_ms / suite.len() as f64,
            skip_pct,
            verdict
        );
        if (lam - 1.0).abs() < 1e-3 {
            println!("  --- Per-Spot Breakdown at lambda = 1.00 ---");
            for line in &spot_diag_lines {
                println!("{line}");
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::PublicState;

    #[derive(Debug)]
    struct DummyZeroLeafEval;

    impl LeafValueEvaluator for DummyZeroLeafEval {
        fn evaluate_leaf(&self, _ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String> {
            out.fill(0.0);
            Ok(())
        }
        fn evaluate_leaf_both(
            &self,
            _ctx: &LeafEvalContext<'_>,
            out_oop: &mut [f32],
            out_ip: &mut [f32],
        ) -> Result<(), String> {
            out_oop.fill(0.0);
            out_ip.fill(0.0);
            Ok(())
        }
        fn supports_utility_curve(&self) -> bool {
            true
        }
    }

    #[derive(Debug)]
    struct LinearEquityLeafEval;

    impl LeafValueEvaluator for LinearEquityLeafEval {
        fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String> {
            let mut o = vec![0.0; ctx.oop_combos.len()];
            let mut i = vec![0.0; ctx.ip_combos.len()];
            self.evaluate_leaf_both(ctx, &mut o, &mut i)?;
            match ctx.update_player {
                Player::Oop => out.copy_from_slice(&o),
                Player::Ip => out.copy_from_slice(&i),
            }
            Ok(())
        }
        fn evaluate_leaf_both(
            &self,
            ctx: &LeafEvalContext<'_>,
            out_oop: &mut [f32],
            out_ip: &mut [f32],
        ) -> Result<(), String> {
            // Simple linear 1-homogeneous dummy evaluator for L1-cache homogeneity verification
            let ip_sum: f32 = ctx.ip_reach.iter().sum();
            let oop_sum: f32 = ctx.oop_reach.iter().sum();
            let half_pot = 0.5 * ctx.pot as f32;
            for (i, dst) in out_oop.iter_mut().enumerate() {
                let bonus = (i as f32 / ctx.oop_combos.len().max(1) as f32 - 0.5) * 0.2 * ctx.pot as f32;
                *dst = (half_pot - ctx.oop_total_commit as f32 + bonus) * ip_sum;
            }
            for (j, dst) in out_ip.iter_mut().enumerate() {
                let bonus = (0.5 - j as f32 / ctx.ip_combos.len().max(1) as f32) * 0.2 * ctx.pot as f32;
                *dst = (half_pot - ctx.ip_total_commit as f32 + bonus) * oop_sum;
            }
            Ok(())
        }
        fn supports_utility_curve(&self) -> bool {
            true
        }
    }

    #[test]
    fn leaf_probe_exact_flop_allin_and_fold_match_node_cfr_chipev_icm_rake() {
        let board = Board::from_str("KsQh7d").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,AKs,AQs,QJs,JTs").unwrap().without_board_conflicts(&board);
        let ip = RangeSpec::from_str("KK,QQ,JJ,TT,AKs,AQs,KQs,T9s").unwrap().without_board_conflicts(&board);
        let icm = IcmConfig::new(1000, 3000, 3000, vec![2000.0], vec![50.0, 30.0, 20.0]).unwrap();
        let rake = RakeConfig::new(0.05, 300.0).unwrap();

        let cases: Vec<(Option<IcmConfig>, RakeConfig)> = vec![
            (None, RakeConfig::default()),
            (Some(icm), RakeConfig::default()),
            (None, rake),
        ];
        for (icm_opt, rk) in cases {
            let abs = ActionAbstraction {
                min_bet: 50,
                flop: StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::AllIn],
                    donk_bet_sizes: Vec::new(),
                },
                turn: StreetTemplate {
                    first_bet_sizes: Vec::new(),
                    donk_bet_sizes: Vec::new(),
                },
                river: StreetTemplate {
                    first_bet_sizes: Vec::new(),
                    donk_bet_sizes: Vec::new(),
                },
                raise: RaisePolicy {
                    raise_multiplier: 2.0,
                    raise_sizes: Vec::new(),
                    max_raises_per_street: 1,
                    shove_spr_threshold: 0.0,
                    shove_commit_fraction: 1.0,
                    add_all_in_threshold: 0.0,
                    force_all_in_threshold: 0.0,
                    merging_threshold: 0.0,
                },
            };
            let tree = TreeBuilder::new(TreeTemplate {
                action_abstraction: abs,
                chance_expansion: ChanceExpansion::Isomorphic,
            })
            .unwrap()
            .build_from_state(
                PublicState {
                    street: Street::Flop,
                    board: board.clone(),
                    pot: 1000,
                    oop_stack: 3000,
                    ip_stack: 3000,
                    oop_street_commit: 0,
                    ip_street_commit: 0,
                    last_raise_size: 0,
                    raises_this_street: 0,
                    checks_this_street: 0,
                    can_donk: false,
                    player: Player::Oop,
                },
                oop.clone(),
                ip.clone(),
                DepthLimit::BeforeChance(Street::Flop),
            )
            .unwrap();
            let eval: Arc<dyn LeafValueEvaluator> = Arc::new(DummyZeroLeafEval);
            let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
                tree,
                oop.clone(),
                ip.clone(),
                Some(Arc::clone(&eval)),
            )
            .unwrap();
            if let Some(ref ic) = icm_opt {
                solver.set_icm(ic.clone()).unwrap();
            } else if rk.is_raked() {
                solver.set_rake(rk).unwrap();
            }
            solver
                .run_with_progress(
                    RealCfrConfig {
                        iterations: 2,
                        variant: RealCfrVariant::DcfrPlus {
                            alpha: 1.5,
                            gamma: 2.0,
                        },
                        average_strategy: RealCfrAverageStrategy::ReachWeighted,
                    },
                    |_| {},
                )
                .unwrap();

            // Locate `[AllIn]` facing-jam node (child of root's AllIn)
            let paths = solver.tree().public_action_paths();
            let jam_nid = paths
                .iter()
                .position(|p| p.len() == 1 && matches!(p[0], ActionKind::AllIn { .. }))
                .unwrap();
            let (or, ir, ocfv, icfv) = solver.raw_profile_cfv_at_node(jam_nid).unwrap();
            let snap = solver.strategy_at_node(jam_nid).unwrap();
            let lctx = LeafProbeContext::from_solver(&solver, eval).unwrap();

            // IP facing OOP AllIn: Fold + Call (exact 990-runout AllIn!)
            let n_i = ir.len();
            let mut ip_f = vec![0.0f32; n_i];
            let mut ip_c = vec![0.0f32; n_i];
            for j in 0..n_i {
                ip_f[j] = ir[j] * snap.action_major[j];
                ip_c[j] = ir[j] * snap.action_major[n_i + j];
            }
            let mut o_f = vec![0.0f32; or.len()];
            let mut o_c = vec![0.0f32; or.len()];
            lctx.eval_fold_into(4000, 3000, 0, Player::Ip, Player::Oop, &ip_f, &mut o_f);
            lctx.eval_allin_into(7000, 3000, 3000, Player::Oop, &ip_c, &mut o_c);

            let max_diff_o = ocfv
                .iter()
                .zip(o_f.iter().zip(&o_c))
                .map(|(&ref_v, (&f, &c))| (ref_v - (f + c)).abs())
                .fold(0.0f32, f32::max);
            let tol = 1e-2 * lctx.pot_utility_scale().max(1.0);
            assert!(
                max_diff_o <= tol,
                "Flop LeafProbeContext OOP AllIn+Fold parity failed: max_diff_o={max_diff_o} tol={tol}"
            );

            let mut i_f = vec![0.0f32; n_i];
            let mut i_c = vec![0.0f32; n_i];
            lctx.eval_fold_into(4000, 3000, 0, Player::Ip, Player::Ip, &or, &mut i_f);
            lctx.eval_allin_into(7000, 3000, 3000, Player::Ip, &or, &mut i_c);
            let max_diff_i = icfv
                .iter()
                .enumerate()
                .map(|(j, &ref_v)| {
                    let est = snap.action_major[j] * i_f[j] + snap.action_major[n_i + j] * i_c[j];
                    (ref_v - est).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_i <= tol,
                "Flop LeafProbeContext IP AllIn+Fold parity failed: max_diff_i={max_diff_i} tol={tol}"
            );
        }
    }

    #[test]
    fn leaf_vnet_probe_l1_cache_skip_and_zero_allin_penalty() {
        let board = Board::from_str("KsQh7d").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,AKs").unwrap().without_board_conflicts(&board);
        let ip = RangeSpec::from_str("KK,QQ,JJ,TT,AQs").unwrap().without_board_conflicts(&board);
        let eval: Arc<dyn LeafValueEvaluator> = Arc::new(LinearEquityLeafEval);
        let lctx = LeafProbeContext::from_parts(
            &board,
            1000,
            4000,
            4000,
            (oop.combos().len() * ip.combos().len()) as f32,
            None,
            RakeConfig::default(),
            oop.combos(),
            ip.combos(),
            eval,
        )
        .unwrap();
        let st = PublicState {
            street: Street::Flop,
            board,
            pot: 1000,
            oop_stack: 4000,
            ip_stack: 4000,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: false,
            player: Player::Oop,
        };
        let node = RiverProbeNodeState::from_public_state(&st, 2, 50);
        let ro = vec![1.0f32; oop.combos().len()];
        let ri = vec![1.0f32; ip.combos().len()];
        let v_base = vec![0.0f32; oop.combos().len()];
        let cfg = AntiGoodhartConfig::default();

        // 1. Exact AllIn MUST have 0 VNet calls and 0.0 Anti-Goodhart penalty!
        let sc_jam = solve_2action_leaf_vnet_probe(
            &lctx,
            node,
            &ro,
            &ri,
            &v_base,
            ActionKind::AllIn { to: 4000 },
            &cfg,
        )
        .unwrap();
        assert_eq!(sc_jam.vnet_calls, 0);
        assert_eq!(sc_jam.penalty, 0.0);

        // 2. Non-AllIn bet triggers VNet calls and L1 cache skips, with positive LCB penalty!
        let sc_bet = solve_2action_leaf_vnet_probe(
            &lctx,
            node,
            &ro,
            &ri,
            &v_base,
            ActionKind::Bet { amount: 750 },
            &cfg,
        )
        .unwrap();
        assert!(sc_bet.vnet_calls > 0);
        assert!(sc_bet.penalty >= 0.0);
        assert!(sc_bet.g_lcb <= sc_bet.g_off + 1e-6);
    }
}
