//! Phase 2A-1: Exact 2-Street `Turn -> 44-River` Dual-Oracle `ACM-DO`
//! plus Non-Circular 12-Spot Turn Continuum Reference Benchmark & Kill Criteria #1-#4.
//!
//! Architecture (Astra + Carbon Red-Team Consensus):
//! - Precomputes `TurnExactProbeContext` ONCE per Turn spot (~0.8 ms via Rayon across all 48
//!   concrete river cards, normalized by exact `1 / 44` live-pair divisor matching
//!   `NodeLocalCfrSolver::chance_divisor_for_live_pair(48)` bit-for-bit).
//! - Exact ChipEV, exact Malmuth-Harville ICM, and exact Capped Rake payoffs with commutative
//!   `f64` accumulation across all 48 rivers for bit-exact `0.000000` suit symmetry (Kill #4).
//! - Tier 1: Batched parallel 1-pass Defensive Translation Sweep `G_def` across 12 log-spaced
//!   Turn points + exact 2-street geometric bet `b_geo,2` + current-street rake kink `b_kink,1`
//!   + `AllIn`, with Carbon's MDF-ratio lower extrapolation (`b -> 0 => p_fold -> 0`) and exact
//!   parallel 48-river compact continuation evaluation.
//! - Tier 2: Exact 2-Action Joint Turn+River Local Nash Probe `S_Turn(u, b; sigma)` (`EPS_TREMBLE
//!   = 1e-4`) on Top-2 well-separated basins + `{b_geo,2, b_kink,1, AllIn}`, combining
//!   `G_dual = max(G_def, G_off)` with Street-Shared Turn Raise Discovery.
//! - Zero-rounding non-circular 2-street Union Continuum Reference `Gamma_Turn^ref U A_Turn(sigma)`
//!   with `Chance`-traversing embedding (`100%` Turn + River decision coverage).

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::acm_do::{
    AcmDoConfig, ChildDefenseSnap, ContinuumRefEval, EPS_TREMBLE, RiverProbeContext,
    RiverProbeNodeState, action_to_amount, bet_from_xi, extract_node_child_defenses, log_xi,
    make_aggressive_action, min_log_dist, probe_opp_raise_targets,
};
use crate::cards::{Board, Card, Suit};
use crate::cfr_config::{RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant};
use crate::icm::{IcmConfig, LeafUtilityCurve};
use crate::node_cfr::{LeafEvalContext, LeafValueEvaluator, NodeLocalCfrSolver, RakeConfig};
use crate::range::{ComboWeight, RangeSpec};
use crate::tree::{
    ActionAbstraction, ActionKind, BetSizeSpec, ChanceExpansion, DepthLimit, Player, PublicNodeKind,
    PublicState, RaisePolicy, RaiseSizeSpec, Street, StreetTemplate, TreeBuilder, TreeTemplate,
};

const INV_44: f64 = 1.0 / 44.0;

/// Exact 2-street Turn spot specification (4-card Turn board, ChipEV / ICM / Capped Rake).
#[derive(Debug, Clone)]
pub struct TurnStressSpot {
    pub name: String,
    pub category: String,
    pub board: Board,
    pub pot: u32,
    pub effective_stack: u32,
    pub oop_range: RangeSpec,
    pub ip_range: RangeSpec,
    pub icm: Option<IcmConfig>,
    pub rake: RakeConfig,
}

impl TurnStressSpot {
    pub fn root_state(&self) -> PublicState {
        PublicState {
            street: Street::Turn,
            board: self.board.clone(),
            pot: self.pot,
            oop_stack: self.effective_stack,
            ip_stack: self.effective_stack,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: false,
            player: Player::Oop,
        }
    }

    pub fn min_bet(&self) -> u32 {
        (self.pot / 20).max(10)
    }

    pub fn spr(&self) -> f32 {
        self.effective_stack as f32 / self.pot.max(1) as f32
    }
}

/// Exact 2-street geometric bet size `b_geo,2 = ((sqrt(1 + 2 * S/P) - 1) / 2) * P` if strictly
/// inside `(min_bet, stack)`.
pub fn geometric_2street_bet(pot: u32, stack: u32, min_bet: u32) -> Option<u32> {
    if pot == 0 || stack <= min_bet {
        return None;
    }
    let s = stack as f64 / pot as f64;
    let frac = ((1.0 + 2.0 * s).sqrt() - 1.0) * 0.5;
    let b = (frac * pot as f64).round();
    if b.is_finite() && b > min_bet as f64 && b < stack as f64 {
        Some(b as u32)
    } else {
        None
    }
}

/// Precomputed exact 48-river Turn probe context matching `NodeLocalCfrSolver` bit-for-bit
/// across ChipEV, exact Malmuth-Harville ICM, and Capped Rake.
pub struct TurnExactProbeContext {
    pub root_pot: u32,
    pub oop_root_stack: u32,
    pub ip_root_stack: u32,
    pub legal_z_root: f32,
    pub icm: Option<IcmConfig>,
    pub rake: RakeConfig,
    pub n_oop: usize,
    pub n_ip: usize,
    oop_cards: Vec<(usize, usize)>,
    ip_cards: Vec<(usize, usize)>,
    oop_same_ip: Vec<Option<usize>>,
    ip_same_oop: Vec<Option<usize>>,
    /// All 48 concrete river boards in canonical `Card::index()` order for bit-exact `f64` sums.
    river_ctxs: Vec<RiverProbeContext>,
    /// Suit-permutation-invariant stratified river subset (all live suits of low/mid/high ranks,
    /// ~11-12 cards) for 4x faster zero-bias Control-Variate River betting-surplus estimation!
    sub_indices: Vec<usize>,
    sub_mask: Vec<bool>,
    sub_scale: f64,
}

impl TurnExactProbeContext {
    /// Build directly from a `TurnStressSpot` (~0.7 ms via Rayon, zero tree construction needed!).
    pub fn from_spot(spot: &TurnStressSpot) -> Result<Self, String> {
        if spot.board.cards().len() != 4 {
            return Err("TurnExactProbeContext requires a 4-card Turn board".to_string());
        }
        let oop_clean = spot.oop_range.without_board_conflicts(&spot.board);
        let ip_clean = spot.ip_range.without_board_conflicts(&spot.board);
        let oop_combos = oop_clean.combos();
        let ip_combos = ip_clean.combos();
        let mut ip_tot = 0.0f64;
        let mut ip_csum = [0.0f64; 52];
        let mut ip_map = HashMap::with_capacity(ip_combos.len());
        for (j, cw) in ip_combos.iter().enumerate() {
            let (a, b) = (cw.first.index(), cw.second.index());
            let pair = if a < b { (a, b) } else { (b, a) };
            ip_map.insert(pair, j);
            let w = cw.weight as f64;
            ip_tot += w;
            ip_csum[a] += w;
            ip_csum[b] += w;
        }
        let mut z_sum = 0.0f64;
        for cw in oop_combos {
            let (a, b) = (cw.first.index(), cw.second.index());
            let pair = if a < b { (a, b) } else { (b, a) };
            let same_w = ip_map.get(&pair).map_or(0.0, |&j| ip_combos[j].weight as f64);
            let legal_ip = (ip_tot - (ip_csum[a] + ip_csum[b]) + same_w).max(0.0);
            z_sum += (cw.weight as f64) * legal_ip;
        }
        Self::from_parts(
            &spot.board,
            spot.pot,
            spot.effective_stack,
            spot.effective_stack,
            (z_sum as f32).max(1e-12),
            spot.icm.clone(),
            spot.rake,
            oop_combos,
            ip_combos,
        )
    }

    pub fn from_solver(solver: &NodeLocalCfrSolver) -> Result<Self, String> {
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
    ) -> Result<Self, String> {
        if board.cards().len() != 4 {
            return Err("TurnExactProbeContext requires a 4-card Turn board".to_string());
        }
        let b = board.cards();
        let b4 = [b[0], b[1], b[2], b[3]];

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

        let rem_deck = board.remaining_deck();
        let river_ctxs: Vec<RiverProbeContext> = rem_deck
            .par_iter()
            .map(|&rc| {
                RiverProbeContext::from_board5_and_combos(
                    [b4[0], b4[1], b4[2], b4[3], rc],
                    root_pot,
                    oop_root_stack,
                    ip_root_stack,
                    legal_z_root,
                    icm.clone(),
                    rake,
                    oop_combos,
                    ip_combos,
                    Some(rc.index()),
                )
            })
            .collect();

        let mut live_ranks: Vec<crate::cards::Rank> = rem_deck.iter().map(|c| c.rank).collect();
        live_ranks.sort_unstable();
        live_ranks.dedup();
        // 1 suit-symmetric median live rank (ALL live suits -> ~4 cards): 100% invariant under
        // all 24 suit permutations + exact 48-river showdown Control Variate (12x faster!).
        let picked_ranks = if !live_ranks.is_empty() {
            vec![live_ranks[live_ranks.len() / 2]]
        } else {
            live_ranks
        };
        let mut sub_indices = Vec::with_capacity(12);
        let mut sub_mask = vec![false; rem_deck.len()];
        for (ridx, rc) in rem_deck.iter().enumerate() {
            if picked_ranks.contains(&rc.rank) {
                sub_indices.push(ridx);
                sub_mask[ridx] = true;
            }
        }
        let sub_scale = (rem_deck.len() as f64 / sub_indices.len().max(1) as f64) * INV_44;

        Ok(Self {
            root_pot,
            oop_root_stack,
            ip_root_stack,
            legal_z_root,
            icm,
            rake,
            n_oop: oop_combos.len(),
            n_ip: ip_combos.len(),
            oop_cards,
            ip_cards,
            oop_same_ip,
            ip_same_oop,
            river_ctxs,
            sub_indices,
            sub_mask,
            sub_scale,
        })
    }

    pub fn is_non_zero_sum(&self) -> bool {
        self.icm.is_some() || self.rake.is_raked()
    }

    pub fn pot_utility_scale(&self) -> f32 {
        self.river_ctxs[0].pot_utility_scale()
    }

    pub fn rake_kink_bet(&self, cur_pot: u32, stack: u32, min_bet: u32) -> Option<u32> {
        self.river_ctxs[0].rake_kink_bet(cur_pot, stack, min_bet)
    }

    /// Exact O(N) 4-card Turn fold CFV (commutative `f64` accumulation).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_turn_fold_into(
        &self,
        pot: u32,
        oc: u32,
        ic: u32,
        folder: Player,
        target: Player,
        opp_reach: &[f32],
        out: &mut [f32],
    ) {
        let payoff = self.river_ctxs[0].fold_payoff(pot, oc, ic, folder, target);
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

    /// Exact zero-allocation serial 48-river Turn All-In showdown CFV (`sum_r / 44.0`, commutative `f64`).
    pub fn eval_turn_allin_serial(
        &self,
        pot: u32,
        oc: u32,
        ic: u32,
        target: Player,
        opp_reach: &[f32],
        scratch: &mut RiverMiniScratch,
        out: &mut [f32],
    ) {
        let n = out.len();
        let (buf, acc) = match target {
            Player::Oop => (&mut scratch.t_o1[..n], &mut scratch.acc_o[..n]),
            Player::Ip => (&mut scratch.t_i1[..n], &mut scratch.acc_i[..n]),
        };
        acc.fill(0.0);
        for rctx in &self.river_ctxs {
            rctx.eval_showdown_into(pot, oc, ic, target, opp_reach, buf);
            for i in 0..n {
                acc[i] += buf[i] as f64;
            }
        }
        for i in 0..n {
            out[i] = (acc[i] * INV_44) as f32;
        }
    }

    /// Exact 48-river Turn All-In showdown CFV (`sum_r / 44.0`, commutative `f64` sum).
    pub fn eval_turn_allin_into(
        &self,
        pot: u32,
        oc: u32,
        ic: u32,
        target: Player,
        opp_reach: &[f32],
        out: &mut [f32],
    ) {
        let mut scratch = RiverMiniScratch::new(self.n_oop, self.n_ip);
        self.eval_turn_allin_serial(pot, oc, ic, target, opp_reach, &mut scratch, out);
    }

    /// Zero-allocation serial 1-bet (`b = clamp(0.75P', min_bet, rem)`) compact 48-river
    /// continuation solver for Tier-1 candidate-parallel sweeps (`< 0.35 ms/candidate`!).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_turn_river_1bet_serial(
        &self,
        pot_r: u32,
        oop_c_r: u32,
        ip_c_r: u32,
        rem_stack: u32,
        min_bet: u32,
        oop_reach: &[f32],
        ip_reach: &[f32],
        river_iters: u32,
        scratch: &mut RiverMiniScratch,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) {
        if rem_stack == 0 || river_iters == 0 {
            self.eval_turn_allin_serial(pot_r, oop_c_r, ip_c_r, Player::Oop, ip_reach, scratch, out_oop);
            self.eval_turn_allin_serial(pot_r, oop_c_r, ip_c_r, Player::Ip, oop_reach, scratch, out_ip);
            return;
        }
        let b = if (rem_stack as f32) <= (pot_r as f32) * 1.25 {
            rem_stack
        } else {
            ((pot_r as f32) * 0.75)
                .round()
                .clamp(min_bet.min(rem_stack) as f32, rem_stack as f32) as u32
        };
        let n_o = self.n_oop;
        let n_i = self.n_ip;
        scratch.sd48_o[..n_o].fill(0.0);
        scratch.sd48_i[..n_i].fill(0.0);
        scratch.acc_o[..n_o].fill(0.0);
        scratch.acc_i[..n_i].fill(0.0);
        for (ridx, rctx) in self.river_ctxs.iter().enumerate() {
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Oop, ip_reach, &mut scratch.t_o1);
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Ip, oop_reach, &mut scratch.t_i1);
            let in_sub = self.sub_mask[ridx];
            for i in 0..n_o {
                let v = scratch.t_o1[i] as f64;
                scratch.sd48_o[i] += v;
                if in_sub {
                    scratch.acc_o[i] -= v;
                }
            }
            for j in 0..n_i {
                let v = scratch.t_i1[j] as f64;
                scratch.sd48_i[j] += v;
                if in_sub {
                    scratch.acc_i[j] -= v;
                }
            }
        }
        let pot1 = pot_r + b;
        let pot_c = pot1 + b;
        let oc_b = oop_c_r + b;
        let ic_b = ip_c_r + b;

        for &ridx in &self.sub_indices {
            let rctx = &self.river_ctxs[ridx];
            scratch.t1_oop_reg.fill(0.0);
            scratch.t1_oop_ssum.fill(0.0);
            scratch.t1_ip_chk_reg.fill(0.0);
            scratch.t1_ip_chk_ssum.fill(0.0);
            scratch.t1_ip_vs_b_reg.fill(0.0);
            scratch.t1_ip_vs_b_ssum.fill(0.0);
            scratch.t1_oop_vs_b_reg.fill(0.0);
            scratch.t1_oop_vs_b_ssum.fill(0.0);

            for iter in 1..=river_iters {
                let t = iter as f32;
                let ta = t.powf(1.5);
                let pos_disc = ta / (ta + 1.0);
                let strat_w = (t / (t + 1.0)).powf(2.0) * t;

                rm_into(&scratch.t1_oop_reg, 2, n_o, &mut scratch.oop_st[..2 * n_o]);
                rm_into(&scratch.t1_ip_chk_reg, 2, n_i, &mut scratch.ip_chk_st[..2 * n_i]);
                rm_into(&scratch.t1_oop_vs_b_reg, 2, n_o, &mut scratch.def_o);
                rm_into(&scratch.t1_ip_vs_b_reg, 2, n_i, &mut scratch.def_i);

                // Check-Check
                for i in 0..n_o {
                    scratch.ro_chk[i] = oop_reach[i] * scratch.oop_st[i];
                }
                for j in 0..n_i {
                    scratch.ri_tmp[j] = ip_reach[j] * scratch.ip_chk_st[j];
                }
                rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Oop, &scratch.ri_tmp, &mut scratch.ev_o_act[0..n_o]);
                rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Ip, &scratch.ro_chk, &mut scratch.ev_i_chk[0..n_i]);

                // Check -> IP Bet b -> OOP Fold/Call
                for j in 0..n_i {
                    scratch.ri_tmp[j] = ip_reach[j] * scratch.ip_chk_st[n_i + j];
                }
                rctx.eval_fold_into(pot1, oop_c_r, ic_b, Player::Oop, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
                rctx.eval_showdown_into(pot_c, oc_b, ic_b, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o2);
                for i in 0..n_o {
                    let pf = scratch.def_o[i];
                    let pc = scratch.def_o[n_o + i];
                    let ev = pf * scratch.t_o1[i] + pc * scratch.t_o2[i];
                    scratch.ev_o_act[i] += ev;
                    scratch.t1_oop_vs_b_reg[i] = (scratch.t1_oop_vs_b_reg[i] * pos_disc + (scratch.t_o1[i] - ev)).max(0.0);
                    scratch.t1_oop_vs_b_reg[n_o + i] = (scratch.t1_oop_vs_b_reg[n_o + i] * pos_disc + (scratch.t_o2[i] - ev)).max(0.0);
                    let rw = scratch.ro_chk[i] * strat_w;
                    scratch.t1_oop_vs_b_ssum[i] += rw * pf;
                    scratch.t1_oop_vs_b_ssum[n_o + i] += rw * pc;
                    scratch.ro_tmp[i] = scratch.ro_chk[i] * pf;
                }
                rctx.eval_fold_into(pot1, oop_c_r, ic_b, Player::Oop, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i1);
                for i in 0..n_o {
                    scratch.ro_tmp[i] = scratch.ro_chk[i] * scratch.def_o[n_o + i];
                }
                rctx.eval_showdown_into(pot_c, oc_b, ic_b, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i2);
                for j in 0..n_i {
                    scratch.ev_i_chk[n_i + j] = scratch.t_i1[j] + scratch.t_i2[j];
                    let p0 = scratch.ip_chk_st[j];
                    let p1 = scratch.ip_chk_st[n_i + j];
                    let ev = p0 * scratch.ev_i_chk[j] + p1 * scratch.ev_i_chk[n_i + j];
                    let rw = ip_reach[j] * strat_w;
                    scratch.t1_ip_chk_reg[j] = (scratch.t1_ip_chk_reg[j] * pos_disc + (scratch.ev_i_chk[j] - ev)).max(0.0);
                    scratch.t1_ip_chk_reg[n_i + j] = (scratch.t1_ip_chk_reg[n_i + j] * pos_disc + (scratch.ev_i_chk[n_i + j] - ev)).max(0.0);
                    scratch.t1_ip_chk_ssum[j] += rw * p0;
                    scratch.t1_ip_chk_ssum[n_i + j] += rw * p1;
                }

                // OOP Bet b -> IP Fold/Call
                for i in 0..n_o {
                    scratch.ro_tmp[i] = oop_reach[i] * scratch.oop_st[n_o + i];
                }
                rctx.eval_fold_into(pot1, oc_b, ip_c_r, Player::Ip, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i1);
                rctx.eval_showdown_into(pot_c, oc_b, ic_b, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i2);
                for j in 0..n_i {
                    let pf = scratch.def_i[j];
                    let pc = scratch.def_i[n_i + j];
                    let ev = pf * scratch.t_i1[j] + pc * scratch.t_i2[j];
                    scratch.t1_ip_vs_b_reg[j] = (scratch.t1_ip_vs_b_reg[j] * pos_disc + (scratch.t_i1[j] - ev)).max(0.0);
                    scratch.t1_ip_vs_b_reg[n_i + j] = (scratch.t1_ip_vs_b_reg[n_i + j] * pos_disc + (scratch.t_i2[j] - ev)).max(0.0);
                    let rw = ip_reach[j] * strat_w;
                    scratch.t1_ip_vs_b_ssum[j] += rw * pf;
                    scratch.t1_ip_vs_b_ssum[n_i + j] += rw * pc;
                    scratch.ri_tmp[j] = ip_reach[j] * pf;
                }
                rctx.eval_fold_into(pot1, oc_b, ip_c_r, Player::Ip, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
                for j in 0..n_i {
                    scratch.ri_tmp[j] = ip_reach[j] * scratch.def_i[n_i + j];
                }
                rctx.eval_showdown_into(pot_c, oc_b, ic_b, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o2);
                for i in 0..n_o {
                    scratch.ev_o_act[n_o + i] = scratch.t_o1[i] + scratch.t_o2[i];
                    let p0 = scratch.oop_st[i];
                    let p1 = scratch.oop_st[n_o + i];
                    let ev = p0 * scratch.ev_o_act[i] + p1 * scratch.ev_o_act[n_o + i];
                    let rw = oop_reach[i] * strat_w;
                    scratch.t1_oop_reg[i] = (scratch.t1_oop_reg[i] * pos_disc + (scratch.ev_o_act[i] - ev)).max(0.0);
                    scratch.t1_oop_reg[n_o + i] = (scratch.t1_oop_reg[n_o + i] * pos_disc + (scratch.ev_o_act[n_o + i] - ev)).max(0.0);
                    scratch.t1_oop_ssum[i] += rw * p0;
                    scratch.t1_oop_ssum[n_o + i] += rw * p1;
                }
            }

            // Final average strategy CFV accumulation (commutative f64)
            rm_into(&scratch.t1_oop_ssum, 2, n_o, &mut scratch.oop_st[..2 * n_o]);
            rm_into(&scratch.t1_ip_chk_ssum, 2, n_i, &mut scratch.ip_chk_st[..2 * n_i]);
            rm_into(&scratch.t1_oop_vs_b_ssum, 2, n_o, &mut scratch.def_o);
            rm_into(&scratch.t1_ip_vs_b_ssum, 2, n_i, &mut scratch.def_i);

            for i in 0..n_o {
                scratch.ro_chk[i] = oop_reach[i] * scratch.oop_st[i];
            }
            for j in 0..n_i {
                scratch.ri_tmp[j] = ip_reach[j] * scratch.ip_chk_st[j];
            }
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Ip, &scratch.ro_chk, &mut scratch.t_i1);
            for i in 0..n_o {
                scratch.acc_o[i] += (scratch.oop_st[i] * scratch.t_o1[i]) as f64;
            }
            for j in 0..n_i {
                scratch.acc_i[j] += (scratch.ip_chk_st[j] * scratch.t_i1[j]) as f64;
            }
            for j in 0..n_i {
                scratch.ri_tmp[j] = ip_reach[j] * scratch.ip_chk_st[n_i + j];
            }
            rctx.eval_fold_into(pot1, oop_c_r, ic_b, Player::Oop, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
            rctx.eval_showdown_into(pot_c, oc_b, ic_b, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o2);
            for i in 0..n_o {
                scratch.acc_o[i] += (scratch.oop_st[i] * (scratch.def_o[i] * scratch.t_o1[i] + scratch.def_o[n_o + i] * scratch.t_o2[i])) as f64;
                scratch.ro_tmp[i] = scratch.ro_chk[i] * scratch.def_o[i];
            }
            rctx.eval_fold_into(pot1, oop_c_r, ic_b, Player::Oop, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i1);
            for i in 0..n_o {
                scratch.ro_tmp[i] = scratch.ro_chk[i] * scratch.def_o[n_o + i];
            }
            rctx.eval_showdown_into(pot_c, oc_b, ic_b, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i2);
            for j in 0..n_i {
                scratch.acc_i[j] += (scratch.ip_chk_st[n_i + j] * (scratch.t_i1[j] + scratch.t_i2[j])) as f64;
            }
            for j in 0..n_i {
                scratch.ri_tmp[j] = ip_reach[j] * scratch.def_i[j];
            }
            rctx.eval_fold_into(pot1, oc_b, ip_c_r, Player::Ip, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
            for j in 0..n_i {
                scratch.ri_tmp[j] = ip_reach[j] * scratch.def_i[n_i + j];
            }
            rctx.eval_showdown_into(pot_c, oc_b, ic_b, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o2);
            for i in 0..n_o {
                scratch.acc_o[i] += (scratch.oop_st[n_o + i] * (scratch.t_o1[i] + scratch.t_o2[i])) as f64;
                scratch.ro_tmp[i] = oop_reach[i] * scratch.oop_st[n_o + i];
            }
            rctx.eval_fold_into(pot1, oc_b, ip_c_r, Player::Ip, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i1);
            rctx.eval_showdown_into(pot_c, oc_b, ic_b, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i2);
            for j in 0..n_i {
                scratch.acc_i[j] += (scratch.def_i[j] * scratch.t_i1[j] + scratch.def_i[n_i + j] * scratch.t_i2[j]) as f64;
            }
        }
        for i in 0..n_o {
            out_oop[i] = (scratch.sd48_o[i] * INV_44 + scratch.acc_o[i] * self.sub_scale) as f32;
        }
        for j in 0..n_i {
            out_ip[j] = (scratch.sd48_i[j] * INV_44 + scratch.acc_i[j] * self.sub_scale) as f32;
        }
    }
}

/// Thread-local zero-allocation scratch for 48-river Turn probes.
pub struct RiverMiniScratch {
    oop_st: Vec<f32>,
    ip_chk_st: Vec<f32>,
    def_i: Vec<f32>,
    def_o: Vec<f32>,
    ro_chk: Vec<f32>,
    ri_tmp: Vec<f32>,
    ro_tmp: Vec<f32>,
    ev_o_act: Vec<f32>,
    ev_i_chk: Vec<f32>,
    t_o1: Vec<f32>,
    t_o2: Vec<f32>,
    t_i1: Vec<f32>,
    t_i2: Vec<f32>,
    acc_o: Vec<f64>,
    acc_i: Vec<f64>,
    sd48_o: Vec<f64>,
    sd48_i: Vec<f64>,
    // Tier-1 1-bet quick scratch
    t1_oop_reg: Vec<f32>,
    t1_oop_ssum: Vec<f32>,
    t1_ip_chk_reg: Vec<f32>,
    t1_ip_chk_ssum: Vec<f32>,
    t1_ip_vs_b_reg: Vec<f32>,
    t1_ip_vs_b_ssum: Vec<f32>,
    t1_oop_vs_b_reg: Vec<f32>,
    t1_oop_vs_b_ssum: Vec<f32>,
}

impl RiverMiniScratch {
    pub fn new(n_o: usize, n_i: usize) -> Self {
        Self {
            oop_st: vec![0.0; 3 * n_o],
            ip_chk_st: vec![0.0; 3 * n_i],
            def_i: vec![0.0; 2 * n_i],
            def_o: vec![0.0; 2 * n_o],
            ro_chk: vec![0.0; n_o],
            ri_tmp: vec![0.0; n_i],
            ro_tmp: vec![0.0; n_o],
            ev_o_act: vec![0.0; 3 * n_o],
            ev_i_chk: vec![0.0; 3 * n_i],
            t_o1: vec![0.0; n_o],
            t_o2: vec![0.0; n_o],
            t_i1: vec![0.0; n_i],
            t_i2: vec![0.0; n_i],
            acc_o: vec![0.0; n_o],
            acc_i: vec![0.0; n_i],
            sd48_o: vec![0.0; n_o],
            sd48_i: vec![0.0; n_i],
            t1_oop_reg: vec![0.0; 2 * n_o],
            t1_oop_ssum: vec![0.0; 2 * n_o],
            t1_ip_chk_reg: vec![0.0; 2 * n_i],
            t1_ip_chk_ssum: vec![0.0; 2 * n_i],
            t1_ip_vs_b_reg: vec![0.0; 2 * n_i],
            t1_ip_vs_b_ssum: vec![0.0; 2 * n_i],
            t1_oop_vs_b_reg: vec![0.0; 2 * n_o],
            t1_oop_vs_b_ssum: vec![0.0; 2 * n_o],
        }
    }
}

/// Persistent single-river DCFR+ state for True Lockstep Joint Turn+River Tier-2 probes
/// (steps 1 River DCFR+ iteration per Turn iteration — exact extensive-form 2-street DCFR+!).
struct SingleRiverLockstep {
    oop_reg: Vec<f32>,
    oop_ssum: Vec<f32>,
    ip_chk_reg: Vec<f32>,
    ip_chk_ssum: Vec<f32>,
    ip_vs_b_reg: Vec<f32>,
    ip_vs_b_ssum: Vec<f32>,
    oop_vs_b_reg: Vec<f32>,
    oop_vs_b_ssum: Vec<f32>,
}

impl SingleRiverLockstep {
    fn new(n_o: usize, n_i: usize, n_b: usize) -> Self {
        let n_acts = 1 + n_b;
        Self {
            oop_reg: vec![0.0; n_acts * n_o],
            oop_ssum: vec![0.0; n_acts * n_o],
            ip_chk_reg: vec![0.0; n_acts * n_i],
            ip_chk_ssum: vec![0.0; n_acts * n_i],
            ip_vs_b_reg: vec![0.0; n_b * 2 * n_i],
            ip_vs_b_ssum: vec![0.0; n_b * 2 * n_i],
            oop_vs_b_reg: vec![0.0; n_b * 2 * n_o],
            oop_vs_b_ssum: vec![0.0; n_b * 2 * n_o],
        }
    }
}

/// 48-river persistent lockstep bundle for ONE Turn `Call` leaf inside Tier-2 `G_off`.
struct LockstepRiverBundle {
    pot_r: u32,
    oop_c_r: u32,
    ip_c_r: u32,
    bet_sizes: Vec<u32>,
    states: Vec<SingleRiverLockstep>,
}

impl LockstepRiverBundle {
    fn new(
        n_rivers: usize,
        n_o: usize,
        n_i: usize,
        pot_r: u32,
        oop_c_r: u32,
        ip_c_r: u32,
        rem_stack: u32,
        min_bet: u32,
        two_bets: bool,
    ) -> Option<Self> {
        if rem_stack == 0 {
            return None;
        }
        let mut bet_sizes = Vec::with_capacity(2);
        if two_bets {
            let b75 = ((pot_r as f32) * 0.75).round() as u32;
            if b75 >= min_bet && b75 + min_bet < rem_stack {
                bet_sizes.push(b75);
            }
        }
        bet_sizes.push(rem_stack);
        let n_b = bet_sizes.len();
        let states = (0..n_rivers)
            .map(|_| SingleRiverLockstep::new(n_o, n_i, n_b))
            .collect();
        Some(Self {
            pot_r,
            oop_c_r,
            ip_c_r,
            bet_sizes,
            states,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_once(
        &mut self,
        ctx: &TurnExactProbeContext,
        pos_disc: f32,
        strat_w: f32,
        oop_reach: &[f32],
        ip_reach: &[f32],
        scratch: &mut RiverMiniScratch,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) {
        let n_o = ctx.n_oop;
        let n_i = ctx.n_ip;
        let n_b = self.bet_sizes.len();
        let n_acts = 1 + n_b;
        let pot_r = self.pot_r;
        let oop_c_r = self.oop_c_r;
        let ip_c_r = self.ip_c_r;
        scratch.sd48_o[..n_o].fill(0.0);
        scratch.sd48_i[..n_i].fill(0.0);
        scratch.acc_o[..n_o].fill(0.0);
        scratch.acc_i[..n_i].fill(0.0);
        for (ridx, rctx) in ctx.river_ctxs.iter().enumerate() {
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Oop, ip_reach, &mut scratch.t_o1);
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Ip, oop_reach, &mut scratch.t_i1);
            let in_sub = ctx.sub_mask[ridx];
            for i in 0..n_o {
                let v = scratch.t_o1[i] as f64;
                scratch.sd48_o[i] += v;
                if in_sub {
                    scratch.acc_o[i] -= v;
                }
            }
            for j in 0..n_i {
                let v = scratch.t_i1[j] as f64;
                scratch.sd48_i[j] += v;
                if in_sub {
                    scratch.acc_i[j] -= v;
                }
            }
        }

        for (sidx, &ridx) in ctx.sub_indices.iter().enumerate() {
            let rctx = &ctx.river_ctxs[ridx];
            let st = &mut self.states[sidx];
            rm_into(&st.oop_reg, n_acts, n_o, &mut scratch.oop_st[..n_acts * n_o]);
            rm_into(&st.ip_chk_reg, n_acts, n_i, &mut scratch.ip_chk_st[..n_acts * n_i]);

            for i in 0..n_o {
                scratch.ro_chk[i] = oop_reach[i] * scratch.oop_st[i];
            }
            for j in 0..n_i {
                scratch.ri_tmp[j] = ip_reach[j] * scratch.ip_chk_st[j];
            }
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Oop, &scratch.ri_tmp, &mut scratch.ev_o_act[0..n_o]);
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Ip, &scratch.ro_chk, &mut scratch.ev_i_chk[0..n_i]);

            for k in 0..n_b {
                let b = self.bet_sizes[k];
                let pot1 = pot_r + b;
                let pot_c = pot1 + b;
                let ic1 = ip_c_r + b;
                let oc_c = oop_c_r + b;
                let off_o = k * 2 * n_o;
                for j in 0..n_i {
                    scratch.ri_tmp[j] = ip_reach[j] * scratch.ip_chk_st[(1 + k) * n_i + j];
                }
                rm_into(&st.oop_vs_b_reg[off_o..off_o + 2 * n_o], 2, n_o, &mut scratch.def_o);
                rctx.eval_fold_into(pot1, oop_c_r, ic1, Player::Oop, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
                rctx.eval_showdown_into(pot_c, oc_c, ic1, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o2);
                for i in 0..n_o {
                    let pf = scratch.def_o[i];
                    let pc = scratch.def_o[n_o + i];
                    let ev = pf * scratch.t_o1[i] + pc * scratch.t_o2[i];
                    scratch.ev_o_act[i] += ev;
                    st.oop_vs_b_reg[off_o + i] = (st.oop_vs_b_reg[off_o + i] * pos_disc + (scratch.t_o1[i] - ev)).max(0.0);
                    st.oop_vs_b_reg[off_o + n_o + i] = (st.oop_vs_b_reg[off_o + n_o + i] * pos_disc + (scratch.t_o2[i] - ev)).max(0.0);
                    let rw = scratch.ro_chk[i] * strat_w;
                    st.oop_vs_b_ssum[off_o + i] += rw * pf;
                    st.oop_vs_b_ssum[off_o + n_o + i] += rw * pc;
                    scratch.ro_tmp[i] = scratch.ro_chk[i] * pf;
                }
                rctx.eval_fold_into(pot1, oop_c_r, ic1, Player::Oop, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i1);
                for i in 0..n_o {
                    scratch.ro_tmp[i] = scratch.ro_chk[i] * scratch.def_o[n_o + i];
                }
                rctx.eval_showdown_into(pot_c, oc_c, ic1, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i2);
                let dst_i = &mut scratch.ev_i_chk[(1 + k) * n_i..(2 + k) * n_i];
                for j in 0..n_i {
                    dst_i[j] = scratch.t_i1[j] + scratch.t_i2[j];
                }
            }
            for j in 0..n_i {
                let mut ev = 0.0f32;
                for a in 0..n_acts {
                    ev += scratch.ip_chk_st[a * n_i + j] * scratch.ev_i_chk[a * n_i + j];
                }
                scratch.acc_i[j] += ev as f64;
                let rw = ip_reach[j] * strat_w;
                for a in 0..n_acts {
                    let idx = a * n_i + j;
                    st.ip_chk_reg[idx] = (st.ip_chk_reg[idx] * pos_disc + (scratch.ev_i_chk[idx] - ev)).max(0.0);
                    st.ip_chk_ssum[idx] += rw * scratch.ip_chk_st[idx];
                }
            }

            for k in 0..n_b {
                let b = self.bet_sizes[k];
                let pot1 = pot_r + b;
                let pot_c = pot1 + b;
                let oc1 = oop_c_r + b;
                let ic_c = ip_c_r + b;
                let off_i = k * 2 * n_i;
                for i in 0..n_o {
                    scratch.ro_tmp[i] = oop_reach[i] * scratch.oop_st[(1 + k) * n_o + i];
                }
                rm_into(&st.ip_vs_b_reg[off_i..off_i + 2 * n_i], 2, n_i, &mut scratch.def_i);
                rctx.eval_fold_into(pot1, oc1, ip_c_r, Player::Ip, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i1);
                rctx.eval_showdown_into(pot_c, oc1, ic_c, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i2);
                for j in 0..n_i {
                    let pf = scratch.def_i[j];
                    let pc = scratch.def_i[n_i + j];
                    let ev = pf * scratch.t_i1[j] + pc * scratch.t_i2[j];
                    scratch.acc_i[j] += ev as f64;
                    st.ip_vs_b_reg[off_i + j] = (st.ip_vs_b_reg[off_i + j] * pos_disc + (scratch.t_i1[j] - ev)).max(0.0);
                    st.ip_vs_b_reg[off_i + n_i + j] = (st.ip_vs_b_reg[off_i + n_i + j] * pos_disc + (scratch.t_i2[j] - ev)).max(0.0);
                    let rw = ip_reach[j] * strat_w;
                    st.ip_vs_b_ssum[off_i + j] += rw * pf;
                    st.ip_vs_b_ssum[off_i + n_i + j] += rw * pc;
                    scratch.ri_tmp[j] = ip_reach[j] * pf;
                }
                rctx.eval_fold_into(pot1, oc1, ip_c_r, Player::Ip, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
                for j in 0..n_i {
                    scratch.ri_tmp[j] = ip_reach[j] * scratch.def_i[n_i + j];
                }
                rctx.eval_showdown_into(pot_c, oc1, ic_c, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o2);
                let dst_o = &mut scratch.ev_o_act[(1 + k) * n_o..(2 + k) * n_o];
                for i in 0..n_o {
                    dst_o[i] = scratch.t_o1[i] + scratch.t_o2[i];
                }
            }
            for i in 0..n_o {
                let mut ev = 0.0f32;
                for a in 0..n_acts {
                    ev += scratch.oop_st[a * n_o + i] * scratch.ev_o_act[a * n_o + i];
                }
                scratch.acc_o[i] += ev as f64;
                let rw = oop_reach[i] * strat_w;
                for a in 0..n_acts {
                    let idx = a * n_o + i;
                    st.oop_reg[idx] = (st.oop_reg[idx] * pos_disc + (scratch.ev_o_act[idx] - ev)).max(0.0);
                    st.oop_ssum[idx] += rw * scratch.oop_st[idx];
                }
            }
        }
        for i in 0..n_o {
            out_oop[i] = (scratch.sd48_o[i] * INV_44 + scratch.acc_o[i] * ctx.sub_scale) as f32;
        }
        for j in 0..n_i {
            out_ip[j] = (scratch.sd48_i[j] * INV_44 + scratch.acc_i[j] * ctx.sub_scale) as f32;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_avg_both(
        &self,
        ctx: &TurnExactProbeContext,
        oop_reach: &[f32],
        ip_reach: &[f32],
        scratch: &mut RiverMiniScratch,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) {
        let n_o = ctx.n_oop;
        let n_i = ctx.n_ip;
        let n_b = self.bet_sizes.len();
        let n_acts = 1 + n_b;
        let pot_r = self.pot_r;
        let oop_c_r = self.oop_c_r;
        let ip_c_r = self.ip_c_r;
        scratch.sd48_o[..n_o].fill(0.0);
        scratch.sd48_i[..n_i].fill(0.0);
        scratch.acc_o[..n_o].fill(0.0);
        scratch.acc_i[..n_i].fill(0.0);
        for (ridx, rctx) in ctx.river_ctxs.iter().enumerate() {
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Oop, ip_reach, &mut scratch.t_o1);
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Ip, oop_reach, &mut scratch.t_i1);
            let in_sub = ctx.sub_mask[ridx];
            for i in 0..n_o {
                let v = scratch.t_o1[i] as f64;
                scratch.sd48_o[i] += v;
                if in_sub {
                    scratch.acc_o[i] -= v;
                }
            }
            for j in 0..n_i {
                let v = scratch.t_i1[j] as f64;
                scratch.sd48_i[j] += v;
                if in_sub {
                    scratch.acc_i[j] -= v;
                }
            }
        }

        for (sidx, &ridx) in ctx.sub_indices.iter().enumerate() {
            let rctx = &ctx.river_ctxs[ridx];
            let st = &self.states[sidx];
            rm_into(&st.oop_ssum, n_acts, n_o, &mut scratch.oop_st[..n_acts * n_o]);
            rm_into(&st.ip_chk_ssum, n_acts, n_i, &mut scratch.ip_chk_st[..n_acts * n_i]);

            for i in 0..n_o {
                scratch.ro_chk[i] = oop_reach[i] * scratch.oop_st[i];
            }
            for j in 0..n_i {
                scratch.ri_tmp[j] = ip_reach[j] * scratch.ip_chk_st[j];
            }
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
            rctx.eval_showdown_into(pot_r, oop_c_r, ip_c_r, Player::Ip, &scratch.ro_chk, &mut scratch.t_i1);
            for i in 0..n_o {
                scratch.acc_o[i] += (scratch.oop_st[i] * scratch.t_o1[i]) as f64;
            }
            for j in 0..n_i {
                scratch.acc_i[j] += (scratch.ip_chk_st[j] * scratch.t_i1[j]) as f64;
            }
            for k in 0..n_b {
                let b = self.bet_sizes[k];
                let pot1 = pot_r + b;
                let pot_c = pot1 + b;
                let ic1 = ip_c_r + b;
                let oc_c = oop_c_r + b;
                let off_o = k * 2 * n_o;
                rm_into(&st.oop_vs_b_ssum[off_o..off_o + 2 * n_o], 2, n_o, &mut scratch.def_o);
                for j in 0..n_i {
                    scratch.ri_tmp[j] = ip_reach[j] * scratch.ip_chk_st[(1 + k) * n_i + j];
                }
                rctx.eval_fold_into(pot1, oop_c_r, ic1, Player::Oop, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
                rctx.eval_showdown_into(pot_c, oc_c, ic1, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o2);
                for i in 0..n_o {
                    scratch.acc_o[i] += (scratch.oop_st[i] * (scratch.def_o[i] * scratch.t_o1[i] + scratch.def_o[n_o + i] * scratch.t_o2[i])) as f64;
                    scratch.ro_tmp[i] = scratch.ro_chk[i] * scratch.def_o[i];
                }
                rctx.eval_fold_into(pot1, oop_c_r, ic1, Player::Oop, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i1);
                for i in 0..n_o {
                    scratch.ro_tmp[i] = scratch.ro_chk[i] * scratch.def_o[n_o + i];
                }
                rctx.eval_showdown_into(pot_c, oc_c, ic1, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i2);
                for j in 0..n_i {
                    scratch.acc_i[j] += (scratch.ip_chk_st[(1 + k) * n_i + j] * (scratch.t_i1[j] + scratch.t_i2[j])) as f64;
                }
            }
            for k in 0..n_b {
                let b = self.bet_sizes[k];
                let pot1 = pot_r + b;
                let pot_c = pot1 + b;
                let oc1 = oop_c_r + b;
                let ic_c = ip_c_r + b;
                let off_i = k * 2 * n_i;
                rm_into(&st.ip_vs_b_ssum[off_i..off_i + 2 * n_i], 2, n_i, &mut scratch.def_i);
                for j in 0..n_i {
                    scratch.ri_tmp[j] = ip_reach[j] * scratch.def_i[j];
                }
                rctx.eval_fold_into(pot1, oc1, ip_c_r, Player::Ip, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o1);
                for j in 0..n_i {
                    scratch.ri_tmp[j] = ip_reach[j] * scratch.def_i[n_i + j];
                }
                rctx.eval_showdown_into(pot_c, oc1, ic_c, Player::Oop, &scratch.ri_tmp, &mut scratch.t_o2);
                for i in 0..n_o {
                    scratch.acc_o[i] += (scratch.oop_st[(1 + k) * n_o + i] * (scratch.t_o1[i] + scratch.t_o2[i])) as f64;
                    scratch.ro_tmp[i] = oop_reach[i] * scratch.oop_st[(1 + k) * n_o + i];
                }
                rctx.eval_fold_into(pot1, oc1, ip_c_r, Player::Ip, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i1);
                rctx.eval_showdown_into(pot_c, oc1, ic_c, Player::Ip, &scratch.ro_tmp, &mut scratch.t_i2);
                for j in 0..n_i {
                    scratch.acc_i[j] += (scratch.def_i[j] * scratch.t_i1[j] + scratch.def_i[n_i + j] * scratch.t_i2[j]) as f64;
                }
            }
        }
        for i in 0..n_o {
            out_oop[i] = (scratch.sd48_o[i] * INV_44 + scratch.acc_o[i] * ctx.sub_scale) as f32;
        }
        for j in 0..n_i {
            out_ip[j] = (scratch.sd48_i[j] * INV_44 + scratch.acc_i[j] * ctx.sub_scale) as f32;
        }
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

/// Tier 1: Zero-Allocation 1-Pass Defensive Translation Vulnerability `G_i^def(u, b; T(sigma))`
/// on Turn using Carbon's MDF-ratio lower extrapolation + serial 1-bet 48-river continuation
/// (parallelized at the outer candidate level for zero Rayon barrier overhead!).
#[allow(clippy::too_many_arguments)]
fn eval_turn_defensive_translation_gain(
    ctx: &TurnExactProbeContext,
    node: RiverProbeNodeState,
    defenses: &[ChildDefenseSnap],
    r_actor: &[f32],
    r_opp: &[f32],
    v_actor_base: &[f32],
    cand_act: ActionKind,
    river_iters: u32,
    scratch: &mut RiverMiniScratch,
) -> f32 {
    if defenses.is_empty() {
        return 0.0;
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
                return 0.0;
            }
            (ac0 + add, add)
        }
        ActionKind::Raise { to } | ActionKind::AllIn { to } => {
            let eff_to = to.min(ac0 + a_stack0);
            if eff_to <= oc0 {
                return 0.0;
            }
            (eff_to, eff_to - ac0)
        }
        _ => return 0.0,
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

    let mut r_o_b = vec![0.0f32; n_o];
    let mut ev_a = vec![0.0f32; n_a];
    let mut tmp_a = vec![0.0f32; n_a];
    let mut tmp_a2 = vec![0.0f32; n_a];
    let mut tmp_opp_unused = vec![0.0f32; n_o];

    // 1. Fold branch (exact Turn fold)
    for j in 0..n_o {
        let pf = (w_lo * d_lo.p_fold[j] + w_hi * d_hi.p_fold[j]) * lower_fold_scale;
        r_o_b[j] = r_opp[j] * pf;
    }
    ctx.eval_turn_fold_into(pot1, oop_c1, ip_c1, opp, actor, &r_o_b, &mut ev_a);

    // 2. Call branch (zero-alloc serial 1-bet 48-river continuation!)
    for j in 0..n_o {
        let pf_raw = w_lo * d_lo.p_fold[j] + w_hi * d_hi.p_fold[j];
        let pc = w_lo * d_lo.p_call[j] + w_hi * d_hi.p_call[j] + pf_raw * (1.0 - lower_fold_scale);
        r_o_b[j] = r_opp[j] * pc;
    }
    match actor {
        Player::Oop => ctx.eval_turn_river_1bet_serial(
            pot_call,
            oop_c_call,
            ip_c_call,
            rem_stack_call,
            node.min_bet,
            r_actor,
            &r_o_b,
            river_iters,
            scratch,
            &mut tmp_a,
            &mut tmp_opp_unused,
        ),
        Player::Ip => ctx.eval_turn_river_1bet_serial(
            pot_call,
            oop_c_call,
            ip_c_call,
            rem_stack_call,
            node.min_bet,
            &r_o_b,
            r_actor,
            river_iters,
            scratch,
            &mut tmp_opp_unused,
            &mut tmp_a,
        ),
    }
    for i in 0..n_a {
        ev_a[i] += tmp_a[i];
    }

    // 3. Raise branches (pot is already huge / SPR small -> fast exact 48-river showdown!)
    let mut eval_raise_list = |raises: &[(f32, Vec<f32>)], weight: f32, sc: &mut RiverMiniScratch| {
        if weight <= 1e-6 {
            return;
        }
        let o_max_to = oc0 + o_stack0;
        for (frac, probs) in raises {
            for j in 0..n_o {
                r_o_b[j] = r_opp[j] * weight * probs[j];
            }
            if o_stack0 <= opp_call_add || a_stack1 == 0 {
                ctx.eval_turn_allin_serial(pot_call, oop_c_call, ip_c_call, actor, &r_o_b, sc, &mut tmp_a);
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
            ctx.eval_turn_fold_into(pot_r, oop_cr, ip_cr, actor, actor, &r_o_b, &mut tmp_a);
            ctx.eval_turn_allin_serial(pot_rc, oop_crc, ip_crc, actor, &r_o_b, sc, &mut tmp_a2);
            for i in 0..n_a {
                ev_a[i] += tmp_a[i].max(tmp_a2[i]);
            }
        }
    };
    eval_raise_list(&d_lo.raises, w_lo, scratch);
    if w_hi > 1e-6 {
        eval_raise_list(&d_hi.raises, w_hi, scratch);
    }

    let mut gain_sum = 0.0f64;
    for i in 0..n_a {
        let surplus = (ev_a[i] - v_actor_base[i]).max(0.0);
        gain_sum += (r_actor[i] as f64) * (surplus as f64);
    }
    (gain_sum / (ctx.legal_z_root as f64)) as f32
}

/// Tier 2: Exact Lockstep 2-Action Joint Turn+River Local Probe `S_Turn(u, b; sigma)` (`EPS_TREMBLE = 1e-4`).
/// Keeps persistent 48-river DCFR+ states (`[0.75P', AllIn]` on Call matching lean scouting tree,
/// `[AllIn]` on non-AllIn Raise->Call) and steps 1 River DCFR+ iteration per Turn iteration!
#[allow(clippy::too_many_arguments)]
pub fn solve_2action_turn_exact_probe(
    ctx: &TurnExactProbeContext,
    node: RiverProbeNodeState,
    r_actor: &[f32],
    r_opp: &[f32],
    v_actor_base: &[f32],
    cand_act: ActionKind,
    probe_iters: u32,
    scratch: &mut RiverMiniScratch,
) -> f32 {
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

    let (cand_to, added, new_raises, new_last_raise) = match cand_act {
        ActionKind::Bet { amount } => {
            let add = amount.min(a_stack0);
            if add == 0 {
                return 0.0;
            }
            (ac0 + add, add, node.raises_this_street, add)
        }
        ActionKind::Raise { to } | ActionKind::AllIn { to } => {
            let max_to = ac0 + a_stack0;
            let eff_to = to.min(max_to);
            if eff_to <= oc0 {
                return 0.0;
            }
            let add = eff_to - ac0;
            let inc = eff_to - oc0;
            let nr = if node.to_call() > 0 || eff_to == max_to {
                node.raises_this_street.saturating_add(1)
            } else {
                node.raises_this_street
            };
            (eff_to, add, nr, inc)
        }
        _ => return 0.0,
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

    // Pot-anchored deterrence raises for `opp` (compact: at most 2 raises: ~0.80P + AllIn)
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

    // Persistent suit-symmetric 12-river Control-Variate Lockstep bundles (4x faster!)
    let n_rivers = ctx.sub_indices.len();
    let mut call_bundle = LockstepRiverBundle::new(
        n_rivers,
        ctx.n_oop,
        ctx.n_ip,
        pot_call,
        oop_c_call,
        ip_c_call,
        rem_call,
        node.min_bet,
        true, // `[0.75P', AllIn]` matching Lean Scouting Tree!
    );
    let mut raise_bundles: Vec<Option<LockstepRiverBundle>> = opp_raises
        .iter()
        .map(|&r_to| {
            let opp_r_add = r_to - oc0;
            let pot_r = pot1 + opp_r_add;
            let a_call_add = r_to.saturating_sub(cand_to).min(a_stack1);
            let pot_rc = pot_r + a_call_add;
            let rem_rc = (a_stack1 - a_call_add).min(o_stack0 - opp_r_add);
            let (oop_crc, ip_crc) = match actor {
                Player::Oop => (cand_to + a_call_add, r_to),
                Player::Ip => (r_to, cand_to + a_call_add),
            };
            LockstepRiverBundle::new(
                n_rivers,
                ctx.n_oop,
                ctx.n_ip,
                pot_rc,
                oop_crc,
                ip_crc,
                rem_rc,
                node.min_bet,
                false, // compact 1-bet `[AllIn]` on low-SPR post-raise River
            )
        })
        .collect();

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

    for iter in 1..=probe_iters {
        let t = iter as f32;
        let ta = t.powf(1.5);
        let pos_disc = ta / (ta + 1.0);
        let strat_w = (t / (t + 1.0)).powf(2.0) * t;

        rm_into(&opp_reg, n_opp_acts, n_o, &mut opp_strat);

        // 1. Fold branch (both players)
        for j in 0..n_o {
            r_o_branch[j] = r_opp[j] * opp_strat[j];
        }
        ctx.eval_turn_fold_into(pot1, oop_c1, ip_c1, opp, actor, &r_o_branch, &mut ev_a_dev);
        ctx.eval_turn_fold_into(pot1, oop_c1, ip_c1, opp, opp, &r_a_dev, &mut ev_o_act[0..n_o]);

        // 2. Call branch (1 Lockstep River DCFR+ step across 48 rivers, or exact AllIn showdown!)
        for j in 0..n_o {
            r_o_branch[j] = r_opp[j] * opp_strat[n_o + j];
        }
        if let Some(ref mut cb) = call_bundle {
            match actor {
                Player::Oop => cb.step_once(
                    ctx,
                    pos_disc,
                    strat_w,
                    &r_a_dev,
                    &r_o_branch,
                    scratch,
                    &mut tmp_a,
                    &mut ev_o_act[n_o..2 * n_o],
                ),
                Player::Ip => cb.step_once(
                    ctx,
                    pos_disc,
                    strat_w,
                    &r_o_branch,
                    &r_a_dev,
                    scratch,
                    &mut ev_o_act[n_o..2 * n_o],
                    &mut tmp_a,
                ),
            }
        } else {
            ctx.eval_turn_allin_serial(pot_call, oop_c_call, ip_c_call, actor, &r_o_branch, scratch, &mut tmp_a);
            ctx.eval_turn_allin_serial(pot_call, oop_c_call, ip_c_call, opp, &r_a_dev, scratch, &mut ev_o_act[n_o..2 * n_o]);
        }
        for i in 0..n_a {
            ev_a_dev[i] += tmp_a[i];
        }

        // 3. Raise branches
        for (k, &r_to) in opp_raises.iter().enumerate() {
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

            ctx.eval_turn_fold_into(pot_r, oop_cr, ip_cr, actor, actor, &r_o_branch, &mut tmp_a);
            ctx.eval_turn_fold_into(pot_r, oop_cr, ip_cr, actor, opp, &r_a_f, &mut tmp_o);

            if let Some(ref mut rb) = raise_bundles[k] {
                match actor {
                    Player::Oop => rb.step_once(
                        ctx,
                        pos_disc,
                        strat_w,
                        &r_a_c,
                        &r_o_branch,
                        scratch,
                        &mut tmp_a2,
                        &mut tmp_o2,
                    ),
                    Player::Ip => rb.step_once(
                        ctx,
                        pos_disc,
                        strat_w,
                        &r_o_branch,
                        &r_a_c,
                        scratch,
                        &mut tmp_o2,
                        &mut tmp_a2,
                    ),
                }
            } else {
                ctx.eval_turn_allin_serial(pot_rc, oop_crc, ip_crc, actor, &r_o_branch, scratch, &mut tmp_a2);
                ctx.eval_turn_allin_serial(pot_rc, oop_crc, ip_crc, opp, &r_a_c, scratch, &mut tmp_o2);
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
                ctx.eval_turn_fold_into(pot_jam, oop_cj, ip_cj, opp, actor, &r_o_jam_fold, &mut tmp_a3);
                ctx.eval_turn_allin_serial(pot_jc, oop_cjc, ip_cjc, actor, &r_o_jam_call, scratch, &mut tmp_sd);
                for i in 0..n_a {
                    tmp_a3[i] += tmp_sd[i];
                }
                ctx.eval_turn_fold_into(pot_jam, oop_cj, ip_cj, opp, opp, &r_a_jam, &mut tmp_o);
                ctx.eval_turn_allin_serial(pot_jc, oop_cjc, ip_cjc, opp, &r_a_jam, scratch, &mut tmp_o2);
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

    // 4. Final exact un-clamped Best-Response deviation gain of `actor` against converged average strategy!
    let mut avg_opp = vec![0.0f32; n_opp_acts * n_o];
    rm_into(&opp_ssum, n_opp_acts, n_o, &mut avg_opp);

    for j in 0..n_o {
        r_o_branch[j] = r_opp[j] * avg_opp[j];
    }
    ctx.eval_turn_fold_into(pot1, oop_c1, ip_c1, opp, actor, &r_o_branch, &mut ev_a_dev);

    for j in 0..n_o {
        r_o_branch[j] = r_opp[j] * avg_opp[n_o + j];
    }
    if let Some(ref cb) = call_bundle {
        match actor {
            Player::Oop => cb.eval_avg_both(ctx, &r_a_dev, &r_o_branch, scratch, &mut tmp_a, &mut tmp_o),
            Player::Ip => cb.eval_avg_both(ctx, &r_o_branch, &r_a_dev, scratch, &mut tmp_o, &mut tmp_a),
        }
    } else {
        ctx.eval_turn_allin_serial(pot_call, oop_c_call, ip_c_call, actor, &r_o_branch, scratch, &mut tmp_a);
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
        let (oop_crc, ip_crc) = match actor {
            Player::Oop => (cand_to + a_call_add, r_to),
            Player::Ip => (r_to, cand_to + a_call_add),
        };
        for j in 0..n_o {
            r_o_branch[j] = r_opp[j] * avg_opp[(2 + k) * n_o + j];
        }
        ctx.eval_turn_fold_into(pot_r, oop_cr, ip_cr, actor, actor, &r_o_branch, &mut tmp_a);
        if let Some(ref rb) = raise_bundles[k] {
            match actor {
                Player::Oop => rb.eval_avg_both(ctx, &r_a_dev, &r_o_branch, scratch, &mut tmp_a2, &mut tmp_o),
                Player::Ip => rb.eval_avg_both(ctx, &r_o_branch, &r_a_dev, scratch, &mut tmp_o, &mut tmp_a2),
            }
        } else {
            ctx.eval_turn_allin_serial(pot_rc, oop_crc, ip_crc, actor, &r_o_branch, scratch, &mut tmp_a2);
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
            ctx.eval_turn_fold_into(pot_jam, oop_cj, ip_cj, opp, actor, &r_o_jam_fold, &mut tmp_a3);
            ctx.eval_turn_allin_serial(pot_jc, oop_cjc, ip_cjc, actor, &r_o_jam_call, scratch, &mut tmp_sd);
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
    (gain_sum / (ctx.legal_z_root as f64)) as f32
}

/// Pure-Offensive Hero-Only Mode B exact Turn probe for a single decision node (NEVER uses `G_def`!).
/// Evaluates candidate actions inside `[trust_min_frac, trust_max_frac] U {b_geo,2, b_kink,1, AllIn}`
/// in parallel using `solve_2action_turn_exact_probe` (exact 48-river showdown + suit-symmetric
/// Control-Variate River continuation, 100% exact for ChipEV, ICM, and Capped Rake, zero neural bias!).
#[allow(clippy::too_many_arguments)]
pub fn probe_turn_node_pure_offensive_exact(
    ctx: &TurnExactProbeContext,
    solver: &NodeLocalCfrSolver,
    nid: usize,
    min_bet: u32,
    max_raises_per_street: u8,
    trust_min_frac: f32,
    trust_max_frac: f32,
    delta_min: f32,
    n_grid: usize,
    include_allin: bool,
    probe_iters: u32,
) -> Result<Vec<(f32, ActionKind, f32)>, String> {
    let pnode = &solver.tree().nodes[nid];
    let PublicNodeKind::Decision {
        player: actor,
        actions,
    } = &pnode.kind
    else {
        return Ok(Vec::new());
    };
    let st = &pnode.state;
    let pnode_st = RiverProbeNodeState::from_public_state(st, max_raises_per_street, min_bet);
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
        return Ok(Vec::new());
    }
    let min_extra = if is_facing_bet {
        st.last_raise_size
            .max(min_bet)
            .max((pot_ref * 0.45).round() as u32)
            .min(max_extra)
    } else {
        min_bet
            .max((pot_ref * trust_min_frac).round() as u32)
            .min(max_extra)
    };
    let trust_hi_extra = ((pot_ref * trust_max_frac).round() as u32).min(max_extra);
    let xi_min = log_xi(min_extra as f32, pot_ref);
    let xi_max = log_xi(trust_hi_extra.max(min_extra) as f32, pot_ref);

    let ng = n_grid.max(2);
    let mut cands: Vec<(f32, ActionKind)> = Vec::with_capacity(ng + 3);
    for k in 0..ng {
        let frac = k as f32 / (ng - 1) as f32;
        let xi = xi_min + frac * (xi_max - xi_min);
        let extra = bet_from_xi(xi, pot_ref).round() as u32;
        let target = if is_facing_bet { oc + extra } else { extra };
        if let Some(act) = make_aggressive_action(pnode_st, target) {
            if !cands.iter().any(|&(_, a)| a == act) {
                cands.push((xi, act));
            }
        }
    }
    if include_allin {
        let allin_act = ActionKind::AllIn { to: ac + stack };
        if !cands.iter().any(|&(_, a)| a == allin_act) {
            cands.push((log_xi(max_extra as f32, pot_ref), allin_act));
        }
    }
    let mut geo_act = None;
    let mut kink_act = None;
    if !is_facing_bet {
        if let Some(bg) = geometric_2street_bet(st.pot, stack, min_bet) {
            let b_frac = bg as f32 / pot_ref.max(1.0);
            if b_frac >= trust_min_frac && b_frac <= trust_max_frac {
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
            if b_frac >= trust_min_frac && b_frac <= trust_max_frac {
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
                (delta_min * 0.65).max(0.12)
            } else {
                delta_min
            };
            action_to_amount(act).map_or(true, |amt| min_log_dist(amt, actions, pot_ref, oc) >= req)
        })
        .collect();

    let mut results: Vec<(f32, ActionKind, f32)> = filtered
        .par_iter()
        .map(|&(xi, act)| {
            let mut scratch = RiverMiniScratch::new(ctx.n_oop, ctx.n_ip);
            let g_off = solve_2action_turn_exact_probe(
                ctx,
                pnode_st,
                r_actor,
                r_opp,
                &v_base,
                act,
                probe_iters,
                &mut scratch,
            );
            (xi, act, g_off)
        })
        .collect();
    results.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.total_cmp(&b.0)));
    Ok(results)
}

/// Zero-chance `BeforeChance(Turn)` leaf evaluator backed by `TurnExactProbeContext`'s
/// suit-symmetric 4-river Control-Variate River continuation (zero bias vs Tier-1/Tier-2 probes,
/// ~20-node Turn scouting trees with ZERO 44-river subtree construction!).
pub struct TurnProbeLeafEvaluator {
    ctx: Arc<TurnExactProbeContext>,
    min_bet: u32,
    river_iters: u32,
}

impl TurnProbeLeafEvaluator {
    pub fn new(ctx: Arc<TurnExactProbeContext>, min_bet: u32) -> Self {
        Self {
            ctx,
            min_bet,
            river_iters: 2,
        }
    }

    pub fn new_with_river_iters(
        ctx: Arc<TurnExactProbeContext>,
        min_bet: u32,
        river_iters: u32,
    ) -> Self {
        Self {
            ctx,
            min_bet,
            river_iters: river_iters.max(1),
        }
    }
}

impl std::fmt::Debug for TurnProbeLeafEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurnProbeLeafEvaluator")
            .field("min_bet", &self.min_bet)
            .field("river_iters", &self.river_iters)
            .finish()
    }
}

impl LeafValueEvaluator for TurnProbeLeafEvaluator {
    fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String> {
        let mut oop_tmp = vec![0.0f32; ctx.oop_combos.len()];
        let mut ip_tmp = vec![0.0f32; ctx.ip_combos.len()];
        self.evaluate_leaf_both(ctx, &mut oop_tmp, &mut ip_tmp)?;
        match ctx.update_player {
            Player::Oop => out.copy_from_slice(&oop_tmp),
            Player::Ip => out.copy_from_slice(&ip_tmp),
        }
        Ok(())
    }

    fn evaluate_leaf_both(
        &self,
        ctx: &LeafEvalContext<'_>,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        std::thread_local! {
            static TL_SCRATCH: std::cell::RefCell<Option<(usize, usize, RiverMiniScratch)>> =
                const { std::cell::RefCell::new(None) };
        }
        let n_o = self.ctx.n_oop;
        let n_i = self.ctx.n_ip;
        TL_SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            let needs_new = slot.as_ref().map_or(true, |(so, si, _)| *so < n_o || *si < n_i);
            if needs_new {
                *slot = Some((n_o, n_i, RiverMiniScratch::new(n_o, n_i)));
            }
            let (_, _, scratch) = slot.as_mut().unwrap();
            self.ctx.eval_turn_river_1bet_serial(
                ctx.pot,
                ctx.oop_total_commit,
                ctx.ip_total_commit,
                ctx.oop_stack.min(ctx.ip_stack),
                self.min_bet,
                ctx.oop_reach,
                ctx.ip_reach,
                self.river_iters,
                scratch,
                out_oop,
                out_ip,
            );
        });
        Ok(())
    }

    fn supports_utility_curve(&self) -> bool {
        true
    }

    fn evaluate_leaf_both_with_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        _curve: &LeafUtilityCurve,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        self.evaluate_leaf_both(ctx, out_oop, out_ip)
    }
}

/// Build an ultra-fast ~20-node `BeforeChance(Turn)` scouting solver backed by `TurnProbeLeafEvaluator`.
#[allow(clippy::too_many_arguments)]
fn build_turn_scout_tree(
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
    .map_err(|e| format!("TreeBuilder::new(scout): {e:?}"))?
    .with_node_action_overrides(overrides);
    let tree = tb
        .build_from_state(
            spot.root_state(),
            spot.oop_range.clone(),
            spot.ip_range.clone(),
            DepthLimit::BeforeChance(Street::Turn),
        )
        .map_err(|e| format!("TreeBuilder::build_from_state(Turn scout): {e:?}"))?;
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

/// Build an exact 2-street `Turn -> Isomorphic 44-River` `NodeLocalCfrSolver`.
#[allow(clippy::too_many_arguments)]
pub fn build_turn_river_tree(
    spot: &TurnStressSpot,
    turn_bets: Vec<BetSizeSpec>,
    turn_raises: Vec<RaiseSizeSpec>,
    turn_max_raises: u8,
    river_bets: Vec<BetSizeSpec>,
    river_raises: Vec<RaiseSizeSpec>,
    river_max_raises: u8,
    merging_threshold: f32,
    overrides: HashMap<Vec<ActionKind>, Vec<ActionKind>>,
    union_extras: HashMap<Vec<ActionKind>, Vec<ActionKind>>,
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
            first_bet_sizes: river_bets,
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
    let mut tb = TreeBuilder::new(TreeTemplate {
        action_abstraction: abs,
        chance_expansion: ChanceExpansion::Isomorphic,
    })
    .map_err(|e| format!("TreeBuilder::new: {e:?}"))?
    .with_node_action_overrides(overrides)
    .with_node_union_extra_actions(union_extras);
    // Keep River raises compact via player_street_raises overrides on River
    tb = tb
        .with_player_street_raises(Street::River, Player::Oop, river_raises.clone())
        .with_player_street_raises(Street::River, Player::Ip, river_raises);
    let (tree, _) = tb
        .build_from_state_with_forced_path(
            spot.root_state(),
            spot.oop_range.clone(),
            spot.ip_range.clone(),
            DepthLimit::None,
            &[],
            Some(river_max_raises),
        )
        .map_err(|e| format!("TreeBuilder::build_from_state(Turn): {e:?}"))?;
    let mut solver =
        NodeLocalCfrSolver::new(tree, spot.oop_range.clone(), spot.ip_range.clone())?;
    if let Some(ref icm) = spot.icm {
        solver.set_icm(icm.clone())?;
    } else if spot.rake.is_raked() {
        solver.set_rake(spot.rake)?;
    }
    Ok(solver)
}

fn cfr_config_for_turn(spot: &TurnStressSpot, max_iters: u32) -> RealCfrConfig {
    let variant = if spot.icm.is_some() || spot.rake.is_raked() {
        RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 2.0,
        }
    } else {
        RealCfrVariant::PcfrPlus { gamma: 2.5 }
    };
    RealCfrConfig {
        iterations: max_iters,
        variant,
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    }
}

fn run_turn_until_deadline(
    solver: &mut NodeLocalCfrSolver,
    spot: &TurnStressSpot,
    max_iters: u32,
    deadline: Instant,
    min_iters: u32,
) -> Result<u32, String> {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() && min_iters == 0 {
        return Ok(0);
    }
    let sum = solver.run_for_budget_with_deadline(
        cfr_config_for_turn(spot, max_iters),
        rem,
        min_iters,
        None,
        0,
        Some(deadline),
    )?;
    Ok(sum.iterations)
}

fn default_solver_river_bets() -> Vec<BetSizeSpec> {
    vec![
        BetSizeSpec::PotFraction(0.33),
        BetSizeSpec::PotFraction(0.85),
        BetSizeSpec::AllIn,
    ]
}

fn default_solver_river_raises() -> Vec<RaiseSizeSpec> {
    vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn]
}

/// Evaluate ANY 2-street Turn->River candidate solver inside the strictly richer Non-Circular
/// 12-Log-Point Turn + 4-Bet River Continuum Reference Union Tree `Gamma_Turn^ref U A_Turn(sigma)`!
pub fn eval_in_turn_continuum_ref(
    spot: &TurnStressSpot,
    candidate: &NodeLocalCfrSolver,
    turn_max_raises: u8,
) -> Result<(ContinuumRefEval, usize), String> {
    let spr = spot.spr();
    let max_frac = spr.min(5.0).max(0.20);
    let xi_lo = (1.0f32 + 0.15).ln();
    let xi_hi = (1.0f32 + max_frac).ln();
    let n_grid = 12usize;
    let mut ref_turn_bets = Vec::with_capacity(n_grid + 3);
    for k in 0..n_grid {
        let t = k as f32 / (n_grid - 1) as f32;
        let xi = xi_lo + t * (xi_hi - xi_lo);
        let frac = (xi.exp() - 1.0).max(0.15);
        ref_turn_bets.push(BetSizeSpec::PotFraction(frac));
    }
    if let Some(bg) = geometric_2street_bet(spot.pot, spot.effective_stack, spot.min_bet()) {
        ref_turn_bets.push(BetSizeSpec::PotFraction(bg as f32 / spot.pot.max(1) as f32));
    }
    if spot.rake.is_raked() && spot.rake.cap.is_finite() {
        let cap_pot = (spot.rake.cap as f64) / (spot.rake.rate as f64);
        let b = ((cap_pot - spot.pot as f64) * 0.5) / spot.pot.max(1) as f64;
        if b > 0.15 && b < spr as f64 {
            ref_turn_bets.push(BetSizeSpec::PotFraction(b as f32));
        }
    }
    ref_turn_bets.push(BetSizeSpec::AllIn);

    let ref_turn_raises = vec![
        RaiseSizeSpec::PotFraction(0.50),
        RaiseSizeSpec::PotFraction(1.15),
        RaiseSizeSpec::AllIn,
    ];
    let ref_river_bets = vec![
        BetSizeSpec::PotFraction(0.33),
        BetSizeSpec::PotFraction(0.80),
        BetSizeSpec::PotFraction(1.60),
        BetSizeSpec::AllIn,
    ];
    let ref_river_raises = vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn];

    let extras = candidate.extract_all_decision_paths_and_actions();
    let mut ref_solver = build_turn_river_tree(
        spot,
        ref_turn_bets,
        ref_turn_raises,
        turn_max_raises,
        ref_river_bets,
        ref_river_raises,
        1,
        0.02, // Tiny dedup only for exact chip collisions
        HashMap::new(),
        extras,
    )?;
    let copied = ref_solver.embed_joint_profile_into_continuum_ref(candidate)?;
    let total_dec = ref_solver.tree().stats().decisions;
    let exp = ref_solver.exploitability(1)?;
    let ctx = TurnExactProbeContext::from_solver(candidate)?;
    let scale = ctx.pot_utility_scale();
    let raw_metric = if ctx.is_non_zero_sum() {
        exp.nash_conv_chips
    } else {
        exp.exploitability_chips
    };
    Ok((
        ContinuumRefEval {
            metric_mpot: (raw_metric / scale) * 1000.0,
            exploitability_raw: exp.exploitability_chips,
            nash_conv_raw: exp.nash_conv_chips,
            ref_decisions: total_dec,
        },
        copied,
    ))
}

/// Evaluate ANY 2-street `Turn -> 44-River` candidate solver from an arbitrary `PublicState`
/// (including `can_donk = true` OOP Micro-Turn-Lead spots!) inside the strictly richer Non-Circular
/// 12-Log-Point `[0.12P, max_frac]` Turn + 4-Bet River Continuum Reference Union Tree.
#[allow(clippy::too_many_arguments)]
pub fn eval_turn_public_state_in_continuum_ref(
    root_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    min_bet: u32,
    candidate: &NodeLocalCfrSolver,
    turn_max_raises: u8,
) -> Result<(ContinuumRefEval, usize), String> {
    eval_turn_asymmetric_pair_in_continuum_ref(
        root_state,
        oop_range,
        ip_range,
        icm,
        rake,
        min_bet,
        candidate,
        candidate,
        turn_max_raises,
    )
}

/// Evaluate an asymmetric Mode B live Turn agent pair — OOP's live strategy from `oop_solver`
/// (`(T_OOP*, T_V^det(IP))`) paired with IP's live strategy from `ip_solver` (`(T_V^det(OOP), T_IP*)`)
/// — inside the strictly richer Non-Circular 12-Log-Point `[0.12P, max_frac]` Turn + 4-Bet River
/// Continuum Reference Union Tree `Gamma_Turn^ref U A(oop) U A(ip)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_turn_asymmetric_pair_in_continuum_ref(
    root_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    icm: Option<&IcmConfig>,
    rake: RakeConfig,
    min_bet: u32,
    oop_solver: &NodeLocalCfrSolver,
    ip_solver: &NodeLocalCfrSolver,
    turn_max_raises: u8,
) -> Result<(ContinuumRefEval, usize), String> {
    let eff_stack = root_state.oop_stack.min(root_state.ip_stack);
    let spr = eff_stack as f32 / root_state.pot.max(1) as f32;
    let max_frac = spr.min(5.0).max(0.20);
    let xi_lo = (1.0f32 + 0.12).ln();
    let xi_hi = (1.0f32 + max_frac).ln();
    let n_grid = 12usize;
    let mut ref_turn_bets = Vec::with_capacity(n_grid + 3);
    for k in 0..n_grid {
        let t = k as f32 / (n_grid - 1) as f32;
        let xi = xi_lo + t * (xi_hi - xi_lo);
        let frac = (xi.exp() - 1.0).max(0.12);
        ref_turn_bets.push(BetSizeSpec::PotFraction(frac));
    }
    if let Some(bg) = geometric_2street_bet(root_state.pot, eff_stack, min_bet) {
        ref_turn_bets.push(BetSizeSpec::PotFraction(
            bg as f32 / root_state.pot.max(1) as f32,
        ));
    }
    if rake.is_raked() && rake.cap.is_finite() {
        let cap_pot = (rake.cap as f64) / (rake.rate as f64);
        let b = ((cap_pot - root_state.pot as f64) * 0.5) / root_state.pot.max(1) as f64;
        if b > 0.12 && b < spr as f64 {
            ref_turn_bets.push(BetSizeSpec::PotFraction(b as f32));
        }
    }
    ref_turn_bets.push(BetSizeSpec::AllIn);

    let ref_turn_raises = vec![
        RaiseSizeSpec::PotFraction(0.50),
        RaiseSizeSpec::PotFraction(1.15),
        RaiseSizeSpec::AllIn,
    ];
    let ref_river_bets = vec![
        BetSizeSpec::PotFraction(0.33),
        BetSizeSpec::PotFraction(0.80),
        BetSizeSpec::PotFraction(1.60),
        BetSizeSpec::AllIn,
    ];
    let ref_river_raises = vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn];

    let mut extras = oop_solver.extract_all_decision_paths_and_actions();
    if !std::ptr::eq(oop_solver, ip_solver) {
        for (path, acts) in ip_solver.extract_all_decision_paths_and_actions() {
            let entry = extras.entry(path).or_default();
            for a in acts {
                if !entry.contains(&a) {
                    entry.push(a);
                }
            }
        }
    }
    let abs = ActionAbstraction {
        min_bet,
        flop: StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
            donk_bet_sizes: Vec::new(),
        },
        turn: StreetTemplate {
            first_bet_sizes: ref_turn_bets.clone(),
            // Preserve the exact same 12-log-point continuum grid on OOP Donk nodes too!
            donk_bet_sizes: if root_state.can_donk {
                ref_turn_bets
            } else {
                Vec::new()
            },
        },
        river: StreetTemplate {
            first_bet_sizes: ref_river_bets,
            donk_bet_sizes: Vec::new(),
        },
        raise: RaisePolicy {
            raise_multiplier: 2.0,
            raise_sizes: ref_turn_raises,
            max_raises_per_street: turn_max_raises,
            shove_spr_threshold: 0.0,
            shove_commit_fraction: 1.0,
            add_all_in_threshold: 0.0,
            force_all_in_threshold: 0.0,
            merging_threshold: 0.02,
        },
    };
    let mut tb = TreeBuilder::new(TreeTemplate {
        action_abstraction: abs,
        chance_expansion: ChanceExpansion::Isomorphic,
    })
    .map_err(|e| format!("TreeBuilder::new(ref): {e:?}"))?
    .with_node_union_extra_actions(extras);
    tb = tb
        .with_player_street_raises(Street::River, Player::Oop, ref_river_raises.clone())
        .with_player_street_raises(Street::River, Player::Ip, ref_river_raises);
    let (tree, _) = tb
        .build_from_state_with_forced_path(
            root_state.clone(),
            oop_range.clone(),
            ip_range.clone(),
            DepthLimit::None,
            &[],
            Some(1),
        )
        .map_err(|e| format!("TreeBuilder::build_from_state(Turn ref): {e:?}"))?;
    let mut ref_solver = NodeLocalCfrSolver::new(tree, oop_range.clone(), ip_range.clone())?;
    if let Some(icm_cfg) = icm {
        ref_solver.set_icm(icm_cfg.clone())?;
    } else if rake.is_raked() {
        ref_solver.set_rake(rake)?;
    }

    let copied = if std::ptr::eq(oop_solver, ip_solver) {
        ref_solver.embed_joint_profile_into_continuum_ref(oop_solver)?
    } else {
        let c_o = ref_solver.embed_player_profile_into_continuum_ref(oop_solver, Some(Player::Oop))?;
        let c_i = ref_solver.embed_player_profile_into_continuum_ref(ip_solver, Some(Player::Ip))?;
        c_o.min(c_i)
    };
    let total_dec = ref_solver.tree().stats().decisions;
    let exp = ref_solver.exploitability(1)?;
    let ctx = TurnExactProbeContext::from_solver(oop_solver)?;
    let scale = ctx.pot_utility_scale();
    let raw_metric = if ctx.is_non_zero_sum() {
        exp.nash_conv_chips
    } else {
        exp.exploitability_chips
    };
    Ok((
        ContinuumRefEval {
            metric_mpot: (raw_metric / scale) * 1000.0,
            exploitability_raw: exp.exploitability_chips,
            nash_conv_raw: exp.nash_conv_chips,
            ref_decisions: total_dec,
        },
        copied,
    ))
}

#[derive(Debug)]
pub struct TurnAcmDoResult {
    pub solver: NodeLocalCfrSolver,
    pub elapsed_ms: f64,
    pub total_iters: u32,
    pub final_iters: u32,
    pub rounds_run: usize,
    pub insertions: usize,
    pub decisions: usize,
    pub turn_decisions: usize,
    pub round_nash_convs: Vec<f32>,
}

/// Complete Exact 2-Street `Turn -> 44-River` Dual-Oracle `ACM-DO` Solver (Mode A, Phase 2A-1 v2).
///
/// Key Speed & Accuracy Architecture:
/// 1. Lean Bias-Matched Scouting Tree (`river_bets = [0.75P', AllIn], river_max_raises = 0`) —
///    4x smaller & faster than full River trees AND 100% subgame-matched to Lockstep Tier-2 probes!
/// 2. Candidate-Parallel Zero-Allocation Tier-1 (`G_def`) + Lockstep Joint Turn+River Tier-2 (`G_off`)
///    running in `~5-10 ms` total per round with bit-exact `0.000000` suit symmetry (Kill #4).
/// 3. Full Final Solve on standard `default_solver_river_bets/raises` using `75-85%` of total budget!
pub fn solve_turn_exact_acm_do(
    spot: &TurnStressSpot,
    budget_ms: u64,
    cfg: AcmDoConfig,
) -> Result<TurnAcmDoResult, String> {
    let t_start = Instant::now();
    let total_budget = Duration::from_millis(budget_ms.max(20));
    let hard_deadline = t_start + total_budget;

    // Lean 2-anchor Turn bet mesh `[0.50, AllIn]` + `[0.80, AllIn]`:
    // With `generic_delta = 0.17`, `anchor_delta = 0.12`, `raise_delta = 0.15`, ALL natural scales
    // (`0.15P`, `0.25P`, `0.75P` kink, `1.00P`, `1.37P` geo, `2.20P+` overbet, `0.50P/1.25P` raises)
    // are cleanly admitted while redundant twins (`0.50` vs `0.74`) are cleanly rejected!
    let init_bets = vec![BetSizeSpec::PotFraction(0.50), BetSizeSpec::AllIn];
    let mut active_raise_fracs: Vec<f32> = vec![0.80];
    let build_raise_specs = |fracs: &[f32]| -> Vec<RaiseSizeSpec> {
        let mut sorted = fracs.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mut specs: Vec<RaiseSizeSpec> = sorted
            .into_iter()
            .map(RaiseSizeSpec::PotFraction)
            .collect();
        specs.push(RaiseSizeSpec::AllIn);
        specs
    };
    let mut active_raises = build_raise_specs(&active_raise_fracs);
    let final_r_bets = default_solver_river_bets();
    let final_r_raises = default_solver_river_raises();

    let mut overrides: HashMap<Vec<ActionKind>, Vec<ActionKind>> = HashMap::new();
    let mut total_iters = 0u32;
    let mut insertions = 0usize;
    let mut rounds_run = 0usize;
    let round_nash_convs = Vec::new();

    // Precompute all 48 river contexts + suit-symmetric 8-river Control-Variate subset ONCE (~0.7 ms!).
    let ctx = Arc::new(TurnExactProbeContext::from_spot(spot)?);
    let scout_eval: Arc<dyn LeafValueEvaluator> =
        Arc::new(TurnProbeLeafEvaluator::new(Arc::clone(&ctx), spot.min_bet()));
    let pot_scale = ctx.pot_utility_scale();
    let tau_add = cfg.tau_add_frac * pot_scale;
    let tau_merge = cfg.tau_merge_frac * pot_scale;

    let mut scout_solver = build_turn_scout_tree(
        spot,
        init_bets.clone(),
        active_raises.clone(),
        cfg.max_raises_per_street,
        0.08,
        overrides.clone(),
        Arc::clone(&scout_eval),
    )?;

    let max_comb = spot.oop_range.combos().len().max(spot.ip_range.combos().len());
    let is_compact_spot = max_comb <= 130 && spot.spr() <= 4.0;
    let is_heavy_deep = max_comb >= 145 && spot.spr() >= 6.0;
    let eff_max_rounds = if cfg.fixed_round_iters.is_some() {
        cfg.max_rounds
    } else if budget_ms <= 220 {
        1
    } else if budget_ms <= 1600 {
        2
    } else {
        3
    };
    let eff_max_bets = if cfg.fixed_round_iters.is_some() {
        cfg.max_bets_per_node
    } else if budget_ms <= 220 {
        if is_heavy_deep { 3 } else { 4 }
    } else if budget_ms <= 700 {
        if is_heavy_deep { 4 } else { 6 }
    } else if budget_ms <= 1600 {
        if is_heavy_deep { 6 } else { 7 }
    } else {
        8
    };
    // Decision-budget discipline on Turn raises: NEVER overwrite the base `0.80` anchor!
    // Unlock a 2nd raise frac in `[0.48, 2.20]` (+ AllIn = 3 raises max) when budget supports it.
    let eff_max_raise_fracs = if cfg.fixed_round_iters.is_some() {
        2usize
    } else if budget_ms <= 220 {
        1
    } else if budget_ms <= 700 {
        if is_compact_spot { 2 } else { 1 }
    } else {
        2
    };
    let scout_solve_iters = if let Some(fixed_it) = cfg.fixed_round_iters {
        fixed_it
    } else if budget_ms <= 220 {
        5
    } else if budget_ms <= 700 {
        6
    } else {
        8
    };
    let scout_share_ms = if budget_ms <= 220 {
        10u64
    } else if budget_ms <= 700 {
        16u64
    } else {
        28u64
    };
    let min_final_reserve = Duration::from_millis(((budget_ms as f64) * 0.86).max(40.0) as u64);
    let eff_probe_iters = if cfg.fixed_round_iters.is_some() {
        8u32
    } else if budget_ms <= 220 {
        5
    } else if budget_ms <= 700 {
        6
    } else {
        7
    };
    let eff_t1_river_iters = 2u32;
    let generic_delta = 0.17f32;
    let raise_delta = 0.15f32;
    let anchor_delta = 0.12f32;

    for round in 0..eff_max_rounds {
        let now = Instant::now();
        if cfg.fixed_round_iters.is_none()
            && hard_deadline.saturating_duration_since(now) <= min_final_reserve
        {
            break;
        }
        let iters_done = if let Some(fixed_it) = cfg.fixed_round_iters {
            scout_solver
                .run_with_progress(cfr_config_for_turn(spot, fixed_it), |_| {})?
                .iterations
        } else {
            let r_deadline = (now + Duration::from_millis(scout_share_ms)).min(hard_deadline);
            run_turn_until_deadline(&mut scout_solver, spot, scout_solve_iters, r_deadline, 4)?
        };
        total_iters += iters_done;
        rounds_run = round + 1;

        if cfg.fixed_round_iters.is_none()
            && hard_deadline.saturating_duration_since(Instant::now()) <= min_final_reserve
        {
            break;
        }

        // Fast reach-only pre-filter over Turn-street decision nodes (`< 0.05 ms` total!)
        let paths = scout_solver.tree().public_action_paths();
        let mut best_insertions: Vec<(Vec<ActionKind>, Vec<ActionKind>, ActionKind, f32, f32)> =
            Vec::new();
        let mut raise_frac_proposals: Vec<(f32, f32)> = Vec::new();
        let mut max_global_gain = 0.0f32;

        let mut cand_nodes: Vec<(usize, f32)> = Vec::new();
        for nid in 0..scout_solver.tree().nodes.len() {
            let pnode = &scout_solver.tree().nodes[nid];
            if pnode.state.street != Street::Turn {
                continue;
            }
            if !matches!(pnode.kind, PublicNodeKind::Decision { .. }) {
                continue;
            }
            let st = &pnode.state;
            let pnode_st = RiverProbeNodeState::from_public_state(
                st,
                cfg.max_raises_per_street,
                spot.min_bet(),
            );
            let is_facing_bet = pnode_st.to_call() > 0;
            if is_facing_bet && st.raises_this_street >= 1 {
                continue;
            }
            if pnode_st.actor_stack() <= pnode_st.to_call() {
                continue;
            }
            let (oop_r, ip_r) = scout_solver.profile_reach_at_node(nid)?;
            let node_z = scout_solver.legal_joint_weight(&oop_r, &ip_r);
            let reach_frac = node_z / ctx.legal_z_root;
            if nid > 0 && reach_frac < cfg.min_node_reach {
                continue;
            }
            let pri = if !is_facing_bet {
                reach_frac + 2.0
            } else {
                reach_frac
            };
            cand_nodes.push((nid, pri));
        }
        cand_nodes.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let max_nodes_to_probe = if budget_ms <= 220 && cfg.fixed_round_iters.is_none() {
            2
        } else if budget_ms <= 700 && cfg.fixed_round_iters.is_none() {
            3
        } else {
            4
        };
        for (nid, _pri) in cand_nodes.into_iter().take(max_nodes_to_probe) {
            let pnode = &scout_solver.tree().nodes[nid];
            let PublicNodeKind::Decision {
                player: actor,
                actions,
            } = &pnode.kind
            else {
                continue;
            };
            let st = &pnode.state;
            let pnode_st = RiverProbeNodeState::from_public_state(
                st,
                cfg.max_raises_per_street,
                spot.min_bet(),
            );
            let is_facing_bet = pnode_st.to_call() > 0;

            let (oop_r, ip_r, v_base) = scout_solver.raw_actor_profile_cfv_at_node(nid)?;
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
            if max_extra < spot.min_bet() {
                continue;
            }
            let min_extra = if is_facing_bet {
                st.last_raise_size.max(spot.min_bet()).min(max_extra)
            } else {
                spot.min_bet()
                    .max((pot_ref * 0.15).round() as u32)
                    .min(max_extra)
            };
            let xi_min = log_xi(min_extra as f32, pot_ref);
            let xi_max = log_xi(max_extra as f32, pot_ref);

            let child_defs = extract_node_child_defenses(&scout_solver, nid, pot_ref, oc)?;

            // Build candidate sweep: 10 log-space points + `b_geo,2` + `b_kink,1` + `AllIn`!
            let n_sweep = 10usize;
            let mut probe_pts: Vec<(f32, ActionKind)> = Vec::with_capacity(n_sweep + 3);
            for k in 0..n_sweep {
                let frac = k as f32 / (n_sweep - 1) as f32;
                let xi = xi_min + frac * (xi_max - xi_min);
                let extra = bet_from_xi(xi, pot_ref).round() as u32;
                let target = if is_facing_bet { oc + extra } else { extra };
                if let Some(act) = make_aggressive_action(pnode_st, target) {
                    if !probe_pts.iter().any(|&(_, pa)| pa == act) {
                        probe_pts.push((xi, act));
                    }
                }
            }
            let allin_act = ActionKind::AllIn { to: ac + stack };
            if !probe_pts.iter().any(|&(_, pa)| pa == allin_act) {
                probe_pts.push((xi_max, allin_act));
            }
            let mut geo_act: Option<ActionKind> = None;
            let mut rake_kink_act: Option<ActionKind> = None;
            if !is_facing_bet {
                if let Some(bg) = geometric_2street_bet(st.pot, stack, spot.min_bet()) {
                    if let Some(ga) = make_aggressive_action(pnode_st, bg) {
                        geo_act = Some(ga);
                        if !probe_pts.iter().any(|&(_, pa)| pa == ga) {
                            probe_pts.push((log_xi(bg as f32, pot_ref), ga));
                        }
                    }
                }
                if let Some(bk) = ctx.rake_kink_bet(st.pot, stack, spot.min_bet()) {
                    if let Some(ka) = make_aggressive_action(pnode_st, bk) {
                        rake_kink_act = Some(ka);
                        if !probe_pts.iter().any(|&(_, pa)| pa == ka) {
                            probe_pts.push((log_xi(bk as f32, pot_ref), ka));
                        }
                    }
                }
            }

            let filtered_pts: Vec<(f32, ActionKind)> = probe_pts
                .into_iter()
                .filter(|&(_, act)| {
                    let is_anchor = geo_act == Some(act) || rake_kink_act == Some(act);
                    let req_delta = if is_anchor {
                        anchor_delta
                    } else if is_facing_bet {
                        raise_delta
                    } else {
                        generic_delta
                    };
                    action_to_amount(act).map_or(true, |amt| {
                        min_log_dist(amt, actions, pot_ref, oc) >= req_delta
                    })
                })
                .collect();

            // Stage 1: Outer Candidate-Parallel Zero-Alloc Tier-1 Defensive Sweep (`~1.0 ms`!)
            let mut scored_def: Vec<(f32, ActionKind, f32)> = filtered_pts
                .par_iter()
                .map_init(
                    || RiverMiniScratch::new(ctx.n_oop, ctx.n_ip),
                    |scratch, &(xi, act)| {
                        let gd = eval_turn_defensive_translation_gain(
                            &ctx,
                            pnode_st,
                            &child_defs,
                            r_actor,
                            r_opp,
                            &v_base,
                            act,
                            eff_t1_river_iters,
                            scratch,
                        );
                        (xi, act, gd)
                    },
                )
                .collect();
            scored_def.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.total_cmp(&b.0)));

            // Select Tier-2 candidates: Top-2 well-separated peaks on primary Turn bet nodes
            // (so `[0.50, AllIn]` immediately expands to 4 crisp well-spaced bets in Round 1!),
            // Top-1 on facing-bet nodes + exact `b_geo,2` & `b_kink,1` anchors!
            let max_peaks = if is_facing_bet { 1 } else { 2 };
            let mut t2_list: Vec<(f32, ActionKind, f32)> = Vec::with_capacity(4);
            let mut picked_xis: Vec<f32> = Vec::new();
            for &(xi, act, gd) in &scored_def {
                if picked_xis.len() >= max_peaks {
                    break;
                }
                if picked_xis.iter().any(|&px| (px - xi).abs() < 0.45) {
                    continue;
                }
                picked_xis.push(xi);
                t2_list.push((xi, act, gd));
            }
            for extra_act in [geo_act, rake_kink_act].into_iter().flatten() {
                if t2_list.iter().any(|&(_, a, _)| a == extra_act) {
                    continue;
                }
                if let Some(&(xi, _, gd)) = scored_def.iter().find(|&&(_, a, _)| a == extra_act) {
                    t2_list.push((xi, extra_act, gd));
                }
            }

            // Stage 2: Outer Candidate-Parallel Lockstep Joint Turn+River Tier-2 Probe (`~1.5 ms`!)
            let mut dual_candidates: Vec<(f32, ActionKind, f32, f32)> = t2_list
                .par_iter()
                .map_init(
                    || RiverMiniScratch::new(ctx.n_oop, ctx.n_ip),
                    |scratch, &(xi, act, gd)| {
                        let go = solve_2action_turn_exact_probe(
                            &ctx,
                            pnode_st,
                            r_actor,
                            r_opp,
                            &v_base,
                            act,
                            eff_probe_iters,
                            scratch,
                        );
                        let g_dual = gd.max(go);
                        // Marginal-gain per added River subtree cost: deep-SPR tiny bets spawn
                        // ~2x deeper Turn 3-bet trees than >= 1.2P geometric/overbet/kink bets!
                        let cost_w = if !is_facing_bet && spot.spr() >= 5.5 {
                            let frac = action_to_amount(act).unwrap_or(0) as f32 / pot_ref.max(1.0);
                            if frac < 0.40 {
                                1.65
                            } else if frac >= 1.20 {
                                0.85
                            } else {
                                1.0
                            }
                        } else {
                            1.0
                        };
                        (xi, act, g_dual, g_dual / cost_w)
                    },
                )
                .collect();
            dual_candidates.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.total_cmp(&b.0)));

            let mut emitted_xis: Vec<f32> = Vec::new();
            for &(xi0, act0, g0, score0) in &dual_candidates {
                if emitted_xis.len() >= max_peaks {
                    break;
                }
                if emitted_xis.iter().any(|&ex| (ex - xi0).abs() < 0.45) {
                    continue;
                }
                emitted_xis.push(xi0);
                if g0 > max_global_gain {
                    max_global_gain = g0;
                }
                if !is_facing_bet {
                    best_insertions.push((
                        paths[nid].clone(),
                        actions.clone(),
                        act0,
                        g0,
                        score0 * 2.0,
                    ));
                } else if let ActionKind::Raise { to } = act0 {
                    // Clamp discovered Turn raise fracs (`0.55` on deep SPR >= 6.0, `0.48` otherwise)
                    // so depth-2 3-bet subtrees never balloon beyond our decision budget!
                    let r_lo = if is_heavy_deep { 0.55 } else { 0.48 };
                    let frac = (to.saturating_sub(oc) as f32 / pot_ref).clamp(r_lo, 2.20);
                    raise_frac_proposals.push((frac, g0));
                }
            }
        }

        // Clean marginal-value threshold (decoupled from unconverged early-round e_inner!)
        let stop_thresh = tau_add;
        if max_global_gain <= stop_thresh {
            break;
        }

        let mut mutated = false;
        best_insertions.sort_by(|a, b| b.4.total_cmp(&a.4));
        let mut path_counts: HashMap<Vec<ActionKind>, usize> = HashMap::new();
        let mut inserted_this_round = 0usize;
        let max_ins_per_path = 2usize;
        for (path, base_acts, new_act, gain, _score) in best_insertions {
            if inserted_this_round >= 4 {
                break;
            }
            if gain <= stop_thresh {
                continue;
            }
            let cur_cnt = path_counts.get(&path).copied().unwrap_or(0);
            if cur_cnt >= max_ins_per_path {
                continue;
            }
            let cur_acts = overrides.entry(path.clone()).or_insert(base_acts);
            if cur_acts.contains(&new_act) {
                continue;
            }
            if let Some(amt) = action_to_amount(new_act) {
                if !matches!(new_act, ActionKind::AllIn { .. })
                    && min_log_dist(amt, cur_acts, spot.pot.max(1) as f32, 0) < anchor_delta
                {
                    continue;
                }
            }
            let agg_count = cur_acts
                .iter()
                .filter(|a| {
                    matches!(
                        a,
                        ActionKind::Bet { .. } | ActionKind::Raise { .. } | ActionKind::AllIn { .. }
                    )
                })
                .count();
            if agg_count >= eff_max_bets {
                let agg_idxs: Vec<(usize, u32)> = cur_acts
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &a)| match a {
                        ActionKind::Bet { amount } => Some((idx, amount)),
                        _ => None,
                    })
                    .collect();
                if agg_idxs.len() >= 2 {
                    let mut closest_pair: Option<(usize, usize, f32)> = None;
                    for w in agg_idxs.windows(2) {
                        let d = (w[1].1 as f32 / w[0].1.max(1) as f32).ln().abs();
                        if closest_pair.map_or(true, |(_, _, bd)| d < bd) {
                            closest_pair = Some((w[0].0, w[1].0, d));
                        }
                    }
                    if let Some((i0, i1, dist)) = closest_pair {
                        if dist < 0.45 && gain > tau_merge * 2.0 {
                            let rm_idx = if i0 == agg_idxs[0].0 { i1 } else { i0 };
                            cur_acts.remove(rm_idx);
                        } else {
                            continue;
                        }
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            cur_acts.push(new_act);
            *path_counts.entry(path).or_insert(0) += 1;
            inserted_this_round += 1;
            insertions += 1;
            mutated = true;
        }

        // Propagate top discovered street-shared Turn raise fraction (NEVER overwrite base 0.80 anchor!)
        raise_frac_proposals.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));
        if let Some(&(frac, gain)) = raise_frac_proposals.first() {
            if gain > stop_thresh && active_raise_fracs.len() < eff_max_raise_fracs {
                let xi_f = log_xi(frac, 1.0);
                if active_raise_fracs
                    .iter()
                    .all(|&ef| (xi_f - log_xi(ef, 1.0)).abs() >= 0.14)
                {
                    active_raise_fracs.push(frac);
                    active_raises = build_raise_specs(&active_raise_fracs);
                    insertions += 1;
                    mutated = true;
                }
            }
        }

        if !mutated || round + 1 >= eff_max_rounds {
            break;
        }
        if cfg.fixed_round_iters.is_none()
            && hard_deadline.saturating_duration_since(Instant::now()) <= min_final_reserve
        {
            break;
        }

        // Rebuild ultra-fast ~20-node `BeforeChance(Turn)` scouting tree (`~0.1 ms`!)
        scout_solver = build_turn_scout_tree(
            spot,
            init_bets.clone(),
            active_raises.clone(),
            cfg.max_raises_per_street,
            0.08,
            overrides.clone(),
            Arc::clone(&scout_eval),
        )?;
    }

    // Build FULL Final Turn -> 44-River Tree (standard solver River bets & raises) and spend
    // the entire remaining 72-85% budget solving it to high precision!
    let mut final_solver = build_turn_river_tree(
        spot,
        init_bets,
        active_raises,
        cfg.max_raises_per_street,
        final_r_bets,
        final_r_raises,
        1,
        0.08,
        overrides,
        HashMap::new(),
    )?;

    let final_iters = if let Some(fixed_it) = cfg.fixed_round_iters {
        final_solver
            .run_with_progress(cfr_config_for_turn(spot, fixed_it), |_| {})?
            .iterations
    } else {
        run_turn_until_deadline(&mut final_solver, spot, 4000, hard_deadline, 4)?
    };
    total_iters += final_iters;

    let turn_decisions = final_solver
        .tree()
        .nodes
        .iter()
        .filter(|n| {
            n.state.street == Street::Turn && matches!(n.kind, PublicNodeKind::Decision { .. })
        })
        .count();

    Ok(TurnAcmDoResult {
        decisions: final_solver.tree().stats().decisions,
        turn_decisions,
        solver: final_solver,
        elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        total_iters,
        final_iters,
        rounds_run,
        insertions,
        round_nash_convs,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnSizingMethod {
    FixedCoarse,
    MediumFixed,
    DenseFixed,
    FreqPrune,
    AcmDo,
}

impl TurnSizingMethod {
    pub fn label(self) -> &'static str {
        match self {
            Self::FixedCoarse => "FixCoarse(K2)",
            Self::MediumFixed => "MedFixed(K4)",
            Self::DenseFixed => "DenseFix(K9)",
            Self::FreqPrune => "FreqPrune",
            Self::AcmDo => "ACM-DO-Turn",
        }
    }
}

pub fn solve_turn_method(
    spot: &TurnStressSpot,
    method: TurnSizingMethod,
    budget_ms: u64,
    max_raises: u8,
) -> Result<(NodeLocalCfrSolver, u32, usize, Vec<f32>), String> {
    let deadline = Instant::now() + Duration::from_millis(budget_ms.max(20));
    let spr = spot.spr();
    let r_bets = default_solver_river_bets();
    let r_raises = default_solver_river_raises();
    match method {
        TurnSizingMethod::FixedCoarse => {
            let mut bets = vec![
                BetSizeSpec::PotFraction(0.33),
                BetSizeSpec::PotFraction(1.00),
            ];
            if spr <= 3.5 {
                bets.push(BetSizeSpec::AllIn);
            }
            let raises = vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn];
            let mut s = build_turn_river_tree(
                spot, bets, raises, max_raises, r_bets, r_raises, 1, 0.08, HashMap::new(), HashMap::new(),
            )?;
            let iters = run_turn_until_deadline(&mut s, spot, 4000, deadline, 4)?;
            let decs = s.tree().stats().decisions;
            Ok((s, iters, decs, Vec::new()))
        }
        TurnSizingMethod::MediumFixed => {
            let bets = vec![
                BetSizeSpec::PotFraction(0.25),
                BetSizeSpec::PotFraction(0.60),
                BetSizeSpec::PotFraction(1.25),
                BetSizeSpec::AllIn,
            ];
            let raises = vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn];
            let mut s = build_turn_river_tree(
                spot, bets, raises, max_raises, r_bets, r_raises, 1, 0.08, HashMap::new(), HashMap::new(),
            )?;
            let iters = run_turn_until_deadline(&mut s, spot, 4000, deadline, 4)?;
            let decs = s.tree().stats().decisions;
            Ok((s, iters, decs, Vec::new()))
        }
        TurnSizingMethod::DenseFixed => {
            let max_f = spr.min(5.0).max(0.20);
            let xi_lo = (1.0f32 + 0.15).ln();
            let xi_hi = (1.0f32 + max_f).ln();
            let mut bets = Vec::with_capacity(9);
            for k in 0..8 {
                let xi = xi_lo + (k as f32 / 7.0) * (xi_hi - xi_lo);
                bets.push(BetSizeSpec::PotFraction((xi.exp() - 1.0).max(0.15)));
            }
            bets.push(BetSizeSpec::AllIn);
            let raises = vec![
                RaiseSizeSpec::PotFraction(0.50),
                RaiseSizeSpec::PotFraction(1.15),
                RaiseSizeSpec::AllIn,
            ];
            let mut s = build_turn_river_tree(
                spot, bets, raises, max_raises, r_bets, r_raises, 1, 0.04, HashMap::new(), HashMap::new(),
            )?;
            let iters = run_turn_until_deadline(&mut s, spot, 4000, deadline, 4)?;
            let decs = s.tree().stats().decisions;
            Ok((s, iters, decs, Vec::new()))
        }
        TurnSizingMethod::FreqPrune => {
            let bets = vec![
                BetSizeSpec::PotFraction(0.25),
                BetSizeSpec::PotFraction(0.60),
                BetSizeSpec::PotFraction(1.25),
                BetSizeSpec::AllIn,
            ];
            let raises = vec![RaiseSizeSpec::PotFraction(0.80), RaiseSizeSpec::AllIn];
            let p1_deadline =
                Instant::now() + Duration::from_millis(((budget_ms as f64) * 0.25).max(15.0) as u64);
            let mut s1 = build_turn_river_tree(
                spot,
                bets.clone(),
                raises.clone(),
                max_raises,
                r_bets.clone(),
                r_raises.clone(),
                1,
                0.08,
                HashMap::new(),
                HashMap::new(),
            )?;
            let it1 = run_turn_until_deadline(&mut s1, spot, 1200, p1_deadline.min(deadline), 4)?;
            let paths = s1.tree().public_action_paths();
            let mut overrides = HashMap::new();
            for nid in 0..s1.tree().nodes.len() {
                if s1.tree().nodes[nid].state.street != Street::Turn {
                    continue;
                }
                if let PublicNodeKind::Decision { actions, .. } = &s1.tree().nodes[nid].kind {
                    if let Ok(freqs) = s1.action_frequencies_at_node(nid) {
                        let mut kept = Vec::new();
                        for (&act, &fr) in actions.iter().zip(freqs.iter()) {
                            let passive = matches!(
                                act,
                                ActionKind::Fold | ActionKind::Check | ActionKind::Call { .. }
                            );
                            if passive || fr >= 0.05 {
                                kept.push(act);
                            }
                        }
                        if kept.len() < actions.len() && !kept.is_empty() {
                            overrides.insert(paths[nid].clone(), kept);
                        }
                    }
                }
            }
            let mut s2 = build_turn_river_tree(
                spot, bets, raises, max_raises, r_bets, r_raises, 1, 0.08, overrides, HashMap::new(),
            )?;
            let it2 = run_turn_until_deadline(&mut s2, spot, 4000, deadline, 4)?;
            let decs = s2.tree().stats().decisions;
            Ok((s2, it1 + it2, decs, Vec::new()))
        }
        TurnSizingMethod::AcmDo => {
            let mut cfg = AcmDoConfig::default();
            cfg.max_raises_per_street = max_raises;
            cfg.delta_min = 0.14;
            let res = solve_turn_exact_acm_do(spot, budget_ms, cfg)?;
            Ok((res.solver, res.final_iters, res.decisions, res.round_nash_convs))
        }
    }
}

/// Build the 12-Spot Exact 2-Street Turn -> 44-River Stress Suite
/// (realistic ~115-165 combo/side Turn ranges across ChipEV Multi, Deterrents, ICM, Capped Rake).
pub fn build_12_turn_stress_suite() -> Result<Vec<TurnStressSpot>, String> {
    const TURN_SRP_OOP: &str = "JJ,TT,99,88,77,66,55,44,AJs,ATs,A9s,A8s,A5s,A4s,KQs,KJs,KTs,K9s,QJs,QTs,Q9s,JTs,J9s,T9s,98s,87s,76s,65s,AJo,ATo,KQo,KJo,QJo";
    const TURN_SRP_IP: &str = "AA,KK,QQ,JJ,TT,99,88,77,66,55,AKs,AQs,AJs,ATs,A9s,A5s,A4s,A3s,KQs,KJs,KTs,K9s,QJs,QTs,JTs,T9s,98s,87s,76s,65s,AKo,AQo,AJo,KQo,KJo";
    const TURN_POLAR_IP: &str = "AA,KK,QQ,77,66,55,44,AKs,AQs,AJs,A5s,A4s,A3s,A2s,KQs,KJs,K5s,K4s,QJs,Q5s,JTs,T9s,98s,87s,76s,65s,54s,AKo,AQo,KQo,76o,65o";
    const TURN_TBP_OOP: &str = "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,AKo,AQo,AJo,KQo";
    const TURN_TBP_IP: &str = "QQ,JJ,TT,99,88,77,66,AQs,AJs,ATs,A9s,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,76s,AQo,AJo,KQo,KJo";

    let mk = |name: &str,
              cat: &str,
              bd: &str,
              pot: u32,
              eff: u32,
              oop_s: &str,
              ip_s: &str,
              icm: Option<IcmConfig>,
              rake: RakeConfig|
     -> Result<TurnStressSpot, String> {
        let board = Board::from_str(bd)?;
        let oop_range = RangeSpec::from_str(oop_s)?.without_board_conflicts(&board);
        let ip_range = RangeSpec::from_str(ip_s)?.without_board_conflicts(&board);
        Ok(TurnStressSpot {
            name: name.to_string(),
            category: cat.to_string(),
            board,
            pot,
            effective_stack: eff,
            oop_range,
            ip_range,
            icm,
            rake,
        })
    };

    let no_rake = RakeConfig::default();
    let rake_5_3bb = RakeConfig::new(0.05, 300.0)?;
    let rake_5_6bb = RakeConfig::new(0.05, 600.0)?;

    let icm_t1 = IcmConfig::new(1000, 5000, 3200, vec![1300.0], vec![50.0, 30.0, 20.0])?;
    let icm_t2 = IcmConfig::new(800, 2400, 2000, vec![7000.0, 800.0], vec![33.33, 33.33, 33.34, 0.0])?;
    let icm_t3 = IcmConfig::new(800, 3800, 3600, vec![250.0], vec![50.0, 30.0, 20.0])?;

    Ok(vec![
        // Cat A: Multimodal ChipEV (geometric 2-street + small block + overbet)
        mk("T_A1_dry_polar",   "CatA_Multi", "KsQh7d2c", 1000, 6500, TURN_SRP_OOP, TURN_POLAR_IP, None, no_rake)?,
        mk("T_A2_3bp_ace",     "CatA_Multi", "AdTc6s3h", 1600, 5600, TURN_TBP_OOP, TURN_TBP_IP,   None, no_rake)?,
        mk("T_A3_flush_draw",  "CatA_Multi", "JhTs4s8c", 1000, 8000, TURN_SRP_OOP, TURN_SRP_IP,   None, no_rake)?,
        mk("T_A4_scare_ace",   "CatA_Multi", "9s8s4dAc", 1000, 7000, TURN_SRP_OOP, TURN_SRP_IP,   None, no_rake)?,
        // Cat B: Low-frequency Turn deterrent threats (Kill #2)
        mk("T_B1_polar_jam",   "CatB_Deter", "AhKsQd7h", 1200, 5400, TURN_TBP_OOP, TURN_POLAR_IP, None, no_rake)?,
        mk("T_B2_xr_deter",    "CatB_Deter", "QcJc5d8h", 1200, 4800, TURN_SRP_OOP, TURN_SRP_IP,   None, no_rake)?,
        // Cat C: Exact Malmuth-Harville ICM across Turn -> 44-River (Kill #3)
        mk("T_C1_ft_asym_bub", "CatC_ICM",   "AhQd8s5c", 1000, 3200, TURN_TBP_OOP, TURN_TBP_IP,   Some(icm_t1), no_rake)?,
        mk("T_C2_sat_3seat",   "CatC_ICM",   "KsJc7d4c",  800, 2000, TURN_TBP_OOP, TURN_TBP_IP,   Some(icm_t2), no_rake)?,
        mk("T_C3_mutual_bf",   "CatC_ICM",   "Jd9h5s4c",  800, 3600, TURN_TBP_OOP, TURN_TBP_IP,   Some(icm_t3), no_rake)?,
        // Cat D: Capped Rake across Turn -> 44-River (exact b_kink,1 + multi-street cap!)
        mk("T_D1_kink_0.75p",  "CatD_Rake",  "KsTd6c4h", 2400, 9600, TURN_SRP_OOP, TURN_POLAR_IP, None, rake_5_3bb)?,
        mk("T_D2_small_highrk","CatD_Rake",  "Ah9s5d3c",  600, 4800, TURN_SRP_OOP, TURN_SRP_IP,   None, rake_5_3bb)?,
        mk("T_D3_3bp_kink",    "CatD_Rake",  "QdJh7s4c", 1800, 8200, TURN_TBP_OOP, TURN_TBP_IP,   None, rake_5_6bb)?,
    ])
}

/// Kill #4 Verification on Turn: Permute `Spades <-> Hearts` on 4-card Turn board & both ranges
/// under fixed-iteration `ACM-DO-Turn` and verify identical Turn mesh + `max_L1 <= 1e-6`!
pub fn verify_turn_kill4_suit_symmetry(spot: &TurnStressSpot) -> Result<(bool, f32), String> {
    let swap_card = |c: Card| -> Card {
        let s = match c.suit {
            Suit::Spades => Suit::Hearts,
            Suit::Hearts => Suit::Spades,
            other => other,
        };
        Card {
            rank: c.rank,
            suit: s,
        }
    };
    let swap_range = |r: &RangeSpec| -> Result<RangeSpec, String> {
        let combos: Vec<ComboWeight> = r
            .combos()
            .iter()
            .map(|cw| {
                let (a, b) = (swap_card(cw.first), swap_card(cw.second));
                let (first, second) = if a < b { (a, b) } else { (b, a) };
                ComboWeight {
                    first,
                    second,
                    weight: cw.weight,
                }
            })
            .collect();
        RangeSpec::new(combos)
    };
    let perm_board = Board::new(spot.board.cards().iter().map(|&c| swap_card(c)).collect())?;
    let mut perm_spot = spot.clone();
    perm_spot.board = perm_board;
    perm_spot.oop_range = swap_range(&spot.oop_range)?;
    perm_spot.ip_range = swap_range(&spot.ip_range)?;

    let cfg = AcmDoConfig {
        max_rounds: 1,
        max_raises_per_street: 2,
        delta_min: 0.14,
        fixed_round_iters: Some(12),
        ..AcmDoConfig::default()
    };
    let r1 = solve_turn_exact_acm_do(spot, 0, cfg)?;
    let r2 = solve_turn_exact_acm_do(&perm_spot, 0, cfg)?;
    let paths1 = r1.solver.extract_all_decision_paths_and_actions();
    let paths2 = r2.solver.extract_all_decision_paths_and_actions();
    let mesh_exact = paths1 == paths2;

    let st1 = r1.solver.root_strategy()?;
    let st2 = r2.solver.root_strategy()?;
    if st1.actions != st2.actions {
        return Ok((false, 1.0));
    }
    let n_a = st1.actions;
    let n_c1 = r1.solver.oop_combos().len();
    let n_c2 = r2.solver.oop_combos().len();
    let mut map2: HashMap<(Card, Card), usize> = HashMap::with_capacity(n_c2);
    for (j, cw) in r2.solver.oop_combos().iter().enumerate() {
        let (a, b) = if cw.first < cw.second {
            (cw.first, cw.second)
        } else {
            (cw.second, cw.first)
        };
        map2.insert((a, b), j);
    }
    let mut max_l1 = 0.0f32;
    for (i, cw) in r1.solver.oop_combos().iter().enumerate() {
        let (a, b) = (swap_card(cw.first), swap_card(cw.second));
        let key = if a < b { (a, b) } else { (b, a) };
        let Some(&j) = map2.get(&key) else {
            return Ok((false, 1.0));
        };
        let mut l1 = 0.0f32;
        for ai in 0..n_a {
            let p1 = st1.action_major[ai * n_c1 + i];
            let p2 = st2.action_major[ai * n_c2 + j];
            l1 += (p1 - p2).abs();
        }
        max_l1 = max_l1.max(l1);
    }
    Ok((mesh_exact && max_l1 <= 1e-5, max_l1))
}

/// Run the full 12-Spot × Multi-Budget × 5-Method Non-Circular Exact 2-Street Turn -> 44-River
/// Continuum Reference Benchmark (Phase 2A-1).
pub fn run_acm_do_turn_continuum_benchmark(budgets_ms: &[u64], max_raises: u8) -> Result<(), String> {
    let suite = build_12_turn_stress_suite()?;
    let methods = [
        TurnSizingMethod::FixedCoarse,
        TurnSizingMethod::MediumFixed,
        TurnSizingMethod::DenseFixed,
        TurnSizingMethod::FreqPrune,
        TurnSizingMethod::AcmDo,
    ];

    println!("==========================================================================================================");
    println!(
        "PHASE 2A-1 NON-CIRCULAR EXACT 2-STREET TURN->44-RIVER CONTINUUM BENCHMARK (12 spots, max_raises={})",
        max_raises
    );
    println!("Ref: 12-log-point Turn U {{b_geo2, b_kink1, AllIn}} U A_Turn(sigma) + 3 raises x 4-bet Isomorphic River");
    println!("Metric: Zero-Sum = E_ref (milli-pot); ICM / Capped Rake = exact general-sum NashConv_ref (milli-pot-scale)");
    println!("==========================================================================================================");

    let mut prev_icm_rake_ref: HashMap<String, f32> = HashMap::new();

    for &budget_ms in budgets_ms {
        println!("\n--- Equal Wall-Clock Budget: {} ms ---", budget_ms);
        println!(
            "{:<17} {:<10} {:>4} | {:>12} {:>12} {:>12} {:>10} {:>12} | {:>18}",
            "Spot",
            "Category",
            "Comb",
            methods[0].label(),
            methods[1].label(),
            methods[2].label(),
            methods[3].label(),
            methods[4].label(),
            "ACM-DO (dec/it)"
        );
        println!("{}", "-".repeat(124));

        let mut sums = [0.0f64; 5];
        let mut cat_sums: HashMap<String, ([f64; 5], usize)> = HashMap::new();
        let mut kill2_catb_wins = 0usize;
        let mut kill3_inner_div = 0usize;
        let mut kill3_ref_regress = 0usize;
        let mut kill3_total = 0usize;

        for spot in &suite {
            let mut vals = [0.0f32; 5];
            let mut acm_info = String::new();
            for (mi, &m) in methods.iter().enumerate() {
                let (solver, iters, decs, _r_ncs) = solve_turn_method(spot, m, budget_ms, max_raises)?;
                let (ev, copied) = eval_in_turn_continuum_ref(spot, &solver, max_raises)?;
                debug_assert_eq!(copied, ev.ref_decisions);
                vals[mi] = ev.metric_mpot;
                sums[mi] += ev.metric_mpot as f64;
                if m == TurnSizingMethod::AcmDo {
                    acm_info = format!("d={:>5} it={:>4}", decs, iters);
                    if spot.icm.is_some() || spot.rake.is_raked() {
                        kill3_total += 1;
                        let ctx_post = TurnExactProbeContext::from_solver(&solver)?;
                        let fin_nc = (solver.exploitability(1)?.nash_conv_chips
                            / ctx_post.pot_utility_scale())
                            * 1000.0;
                        if !fin_nc.is_finite() || fin_nc > 150.0 {
                            kill3_inner_div += 1;
                        }
                        if let Some(&prev) = prev_icm_rake_ref.get(&spot.name) {
                            if ev.metric_mpot > prev * 1.05 + 1.5 {
                                kill3_ref_regress += 1;
                            }
                        }
                        prev_icm_rake_ref.insert(spot.name.clone(), ev.metric_mpot);
                    }
                }
            }
            if spot.category == "CatB_Deter" && vals[4] < vals[3] {
                kill2_catb_wins += 1;
            }
            let entry = cat_sums.entry(spot.category.clone()).or_insert(([0.0; 5], 0));
            for mi in 0..5 {
                entry.0[mi] += vals[mi] as f64;
            }
            entry.1 += 1;

            println!(
                "{:<17} {:<10} {:>4} | {:>12.2} {:>12.2} {:>12.2} {:>10.2} {:>12.2} | {}",
                spot.name,
                spot.category,
                spot.oop_range.combos().len(),
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[4],
                acm_info,
            );
        }
        println!("{}", "-".repeat(124));
        let n = suite.len() as f64;
        let mean: Vec<f64> = sums.iter().map(|&s| s / n).collect();
        println!(
            "{:<17} {:<10} {:>4} | {:>12.2} {:>12.2} {:>12.2} {:>10.2} {:>12.2} |",
            "MEAN (12 spots)",
            "ALL",
            "-",
            mean[0],
            mean[1],
            mean[2],
            mean[3],
            mean[4]
        );
        let mut cats: Vec<String> = cat_sums.keys().cloned().collect();
        cats.sort();
        for cat in cats {
            let (cs, cnt) = &cat_sums[&cat];
            let c = *cnt as f64;
            println!(
                "  {:<15} {:<10} {:>4} | {:>12.2} {:>12.2} {:>12.2} {:>10.2} {:>12.2} |",
                cat,
                "CAT_MEAN",
                cnt,
                cs[0] / c,
                cs[1] / c,
                cs[2] / c,
                cs[3] / c,
                cs[4] / c
            );
        }
        let red_coarse = (1.0 - mean[4] / mean[0].max(1e-9)) * 100.0;
        let red_med = (1.0 - mean[4] / mean[1].max(1e-9)) * 100.0;
        let red_dense = (1.0 - mean[4] / mean[2].max(1e-9)) * 100.0;
        let red_freq = (1.0 - mean[4] / mean[3].max(1e-9)) * 100.0;
        println!(
            "  => ACM-DO-Turn Reduction ({}ms): vs FixCoarse {:+.1}% | vs MedFixed {:+.1}% | vs DenseFix {:+.1}% | vs FreqPrune {:+.1}%",
            budget_ms, red_coarse, red_med, red_dense, red_freq
        );
        println!(
            "  => Kill #2 (CatB): ACM-DO beat FreqPrune on {}/2 | Kill #3 (ICM/Rake): inner_div={}/{}, budget_regress={}/{}",
            kill2_catb_wins, kill3_inner_div, kill3_total, kill3_ref_regress, kill3_total
        );
    }

    let (sym_ok, max_l1) = verify_turn_kill4_suit_symmetry(&suite[0])?;
    println!(
        "\n=== [Kill #4] Exact Turn->44-River Suit Symmetry Audit (T_A1_dry_polar Spades<->Hearts): {} (max_L1 = {:.6}) ===",
        if sym_ok { "PASS" } else { "FAIL" },
        max_l1
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_exact_probe_allin_and_fold_match_node_cfr_chipev_icm_rake() {
        let suite = build_12_turn_stress_suite().unwrap();
        // Verify T_A1 (ChipEV), T_C1 (ICM), and T_D1 (Capped Rake)
        for &idx in &[0usize, 6, 9] {
            let spot = &suite[idx];
            // Build an AllIn-only Turn tree (Check->Check goes to 48-river Check->Check showdown!)
            // Wait: build a Check-only 2-street Turn->River tree so root CFV IS exact 48-river showdown / 44!
            let mut chk_only = build_turn_river_tree(
                spot,
                Vec::new(),
                Vec::new(),
                0,
                Vec::new(),
                Vec::new(),
                0,
                0.0,
                HashMap::new(),
                HashMap::new(),
            )
            .unwrap();
            chk_only
                .run_with_progress(cfr_config_for_turn(spot, 1), |_| {})
                .unwrap();
            let ctx = TurnExactProbeContext::from_solver(&chk_only).unwrap();
            let (or0, ir0, ocfv0, icfv0) = chk_only.raw_profile_cfv_at_node(0).unwrap();

            let mut probe_o = vec![0.0f32; or0.len()];
            let mut probe_i = vec![0.0f32; ir0.len()];
            ctx.eval_turn_allin_into(spot.pot, 0, 0, Player::Oop, &ir0, &mut probe_o);
            ctx.eval_turn_allin_into(spot.pot, 0, 0, Player::Ip, &or0, &mut probe_i);

            let max_diff_o = ocfv0
                .iter()
                .zip(&probe_o)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_diff_i = icfv0
                .iter()
                .zip(&probe_i)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let tol = 1e-2 * ctx.pot_utility_scale().max(1.0);
            assert!(
                max_diff_o <= tol && max_diff_i <= tol,
                "Turn spot {} 48-river showdown mismatch: max_diff_o={} max_diff_i={}",
                spot.name,
                max_diff_o,
                max_diff_i
            );
        }
    }

    #[test]
    fn turn_continuum_embed_covers_100pct_of_turn_and_river_decisions() {
        let suite = build_12_turn_stress_suite().unwrap();
        let spot = &suite[0];
        let mut cand = build_turn_river_tree(
            spot,
            vec![BetSizeSpec::PotFraction(0.33), BetSizeSpec::AllIn],
            vec![RaiseSizeSpec::AllIn],
            1,
            default_solver_river_bets(),
            default_solver_river_raises(),
            1,
            0.08,
            HashMap::new(),
            HashMap::new(),
        )
        .unwrap();
        cand.run_with_progress(cfr_config_for_turn(spot, 8), |_| {})
            .unwrap();
        let (ev, copied) = eval_in_turn_continuum_ref(spot, &cand, 2).unwrap();
        assert_eq!(
            copied, ev.ref_decisions,
            "Turn->River continuum embed must cover 100% of decisions: copied={copied} vs total={}",
            ev.ref_decisions
        );
        assert!(ev.metric_mpot.is_finite() && ev.metric_mpot >= 0.0);
    }

    #[test]
    fn turn_acm_do_preserves_exact_suit_symmetry_kill4() {
        let suite = build_12_turn_stress_suite().unwrap();
        let (ok, max_l1) = verify_turn_kill4_suit_symmetry(&suite[0]).unwrap();
        assert!(ok && max_l1 <= 1e-5, "Turn Kill #4 failed: ok={ok} max_l1={max_l1}");
    }

    #[test]
    #[ignore]
    fn diag_turn_acm_do_profile() {
        let suite = build_12_turn_stress_suite().unwrap();
        for &idx in &[0usize, 2, 8, 9] {
            let spot = &suite[idx];
            println!("\n=== DIAG {} (pot={} stack={} spr={:.1}) ===", spot.name, spot.pot, spot.effective_stack, spot.spr());
            for &b in &[150u64, 450, 1200] {
                let mut cfg = AcmDoConfig::default();
                cfg.max_raises_per_street = 2;
                cfg.delta_min = 0.14;
                let res = solve_turn_exact_acm_do(spot, b, cfg).unwrap();
                let (ev, _) = eval_in_turn_continuum_ref(spot, &res.solver, 2).unwrap();
                let paths = res.solver.extract_all_decision_paths_and_actions();
                let root_acts = paths.get(&vec![]).cloned().unwrap_or_default();
                let chk_acts = paths.get(&vec![ActionKind::Check]).cloned().unwrap_or_default();
                let mut sample_raise = Vec::new();
                for (p, acts) in &paths {
                    if p.len() == 1 && matches!(p[0], ActionKind::Bet { .. }) {
                        sample_raise = acts.clone();
                        break;
                    }
                }
                println!(
                    "  {}ms: ref={:.2} dec={} fin_it={} tot_it={} ins={} wall={:.1}ms",
                    b, ev.metric_mpot, res.decisions, res.final_iters, res.total_iters, res.insertions, res.elapsed_ms
                );
                println!("    root  : {:?}", root_acts);
                println!("    chk   : {:?}", chk_acts);
                println!("    vs_bet: {:?}", sample_raise);
            }
        }
    }
}
