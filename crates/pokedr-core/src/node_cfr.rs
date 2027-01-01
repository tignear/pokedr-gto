use crate::cards::{Board, Card};
use crate::icm::{HuUtilityCurve, IcmConfig, LeafUtilityCurve};
use crate::isomorphism::{all_suit_permutations, private_combo_permutation_indices};
use crate::range::{ComboWeight, RangeSpec};
use crate::terminal_cfv::{
    PreparedTerminalBoard, terminal_side_values_prefix_blocker_sorted_board_targets_into,
};
use crate::tree::{ActionKind, Player, PublicNodeKind, PublicTree, Street, TerminalReason};
use crate::{RealCfrAverageStrategy, RealCfrConfig, RealCfrExploitability, RealCfrVariant};
use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::collections::{BTreeMap, HashMap};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

/// Exact cash-game rake specification for `NodeLocalCfrSolver`.
///
/// At any terminal node with awarded pot `P` (in chips), the house removes
/// `R(P) = min(P * rate, cap)` (or `0` on preflop folds when `no_flop_no_drop` is true):
/// - Fold winner receives `(P - R) - own_commit`, folder receives `-own_commit`.
/// - Showdown/All-In payoff for outcome `s ∈ {-1, 0, +1}` is strictly linear in `s`:
///   `payoff(s) = ((P - R) / 2) * s + ((P - R) / 2 - own_commit)`,
///   preserving exact conservation `V_OOP + V_IP = root_pot - E[R]` at zero extra showdown passes.
/// - When `rate == 0.0` or `cap == 0.0` (`RakeConfig::NONE`), payoffs are bit-identical to
///   exact zero-sum poker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RakeConfig {
    /// Fractional rake removed from the awarded pot (e.g., `0.05` for 5%), in `[0.0, 1.0)`.
    pub rate: f32,
    /// Maximum rake in chips (same units as `pot`; e.g., `300.0` = 3 BB when `BB=100`).
    /// Use `f32::INFINITY` for uncapped rake, or `0.0` for zero rake.
    pub cap: f32,
    /// Standard "No Flop, No Drop": if `true`, preflop folds (`board.is_empty()`) incur zero rake.
    pub no_flop_no_drop: bool,
}

impl RakeConfig {
    pub const NONE: Self = Self {
        rate: 0.0,
        cap: 0.0,
        no_flop_no_drop: true,
    };

    pub fn new(rate: f32, cap: f32) -> Result<Self, String> {
        let cfg = Self {
            rate,
            cap,
            no_flop_no_drop: true,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn with_no_flop_no_drop(mut self, enabled: bool) -> Self {
        self.no_flop_no_drop = enabled;
        self
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.rate.is_finite() || self.rate < 0.0 || self.rate >= 1.0 {
            return Err(format!(
                "invalid rake rate {} (expected finite value in [0.0, 1.0))",
                self.rate
            ));
        }
        if self.cap.is_nan() || self.cap < 0.0 {
            return Err(format!(
                "invalid rake cap {} (expected non-negative value or +inf)",
                self.cap
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn is_raked(&self) -> bool {
        self.rate > 0.0 && self.cap > 0.0
    }

    #[inline]
    pub fn rake_for_pot(&self, pot: u32, is_preflop_fold: bool) -> f32 {
        self.rake_for_pot_f64(pot as f64, is_preflop_fold) as f32
    }

    /// Exact continuous `f64` capped rake without integer-chip rounding, preserving strict
    /// chip-unit scale invariance across continuous utility-curve knot evaluations.
    #[inline]
    pub fn rake_for_pot_f64(&self, pot: f64, is_preflop_fold: bool) -> f64 {
        if !self.is_raked() || (self.no_flop_no_drop && is_preflop_fold) {
            return 0.0;
        }
        (pot.max(0.0) * (self.rate as f64)).min(self.cap as f64)
    }

    /// Right-derivative `dR/dP` at total pot `pot` (`rate` while uncapped, `0.0` once capped or disabled).
    #[inline]
    pub fn marginal_rate_for_pot(&self, pot: u32, is_preflop_fold: bool) -> f32 {
        if !self.is_raked() || (self.no_flop_no_drop && is_preflop_fold) {
            return 0.0;
        }
        if (pot as f64) * (self.rate as f64) < (self.cap as f64) {
            self.rate
        } else {
            0.0
        }
    }
}

impl Default for RakeConfig {
    fn default() -> Self {
        Self::NONE
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LeafEvalContext<'a> {
    pub board: &'a Board,
    pub pot: u32,
    pub oop_total_commit: u32,
    pub ip_total_commit: u32,
    pub oop_stack: u32,
    pub ip_stack: u32,
    /// Whether OOP has donk-bet legality at this continuation boundary (true iff OOP called an IP
    /// bet/raise on the closing street, false after check-check or IP calling an OOP bet/raise).
    pub can_donk: bool,
    pub rake: RakeConfig,
    pub update_player: Player,
    pub oop_combos: &'a [ComboWeight],
    pub ip_combos: &'a [ComboWeight],
    pub oop_reach: &'a [f32],
    pub ip_reach: &'a [f32],
}

pub trait LeafValueEvaluator: Send + Sync + std::fmt::Debug {
    fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String>;

    /// Evaluate both OOP and IP counterfactual values simultaneously in a single forward pass.
    fn evaluate_leaf_both(
        &self,
        ctx: &LeafEvalContext<'_>,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        let mut oop_ctx = *ctx;
        oop_ctx.update_player = Player::Oop;
        self.evaluate_leaf(&oop_ctx, out_oop)?;
        let mut ip_ctx = *ctx;
        ip_ctx.update_player = Player::Ip;
        self.evaluate_leaf(&ip_ctx, out_ip)
    }

    /// Whether this evaluator supports general non-zero-sum `LeafUtilityCurve` conditioning
    /// (e.g. `PDRVN015-Tourney` for ICM / FGS / Satellite / Cash Rake Cap).
    fn supports_utility_curve(&self) -> bool {
        false
    }

    /// Evaluate a single player's counterfactual values under an explicit `LeafUtilityCurve`.
    fn evaluate_leaf_with_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &LeafUtilityCurve,
        out: &mut [f32],
    ) -> Result<(), String> {
        if curve.is_chipev {
            return self.evaluate_leaf(ctx, out);
        }
        let mut oop_tmp = vec![0.0f32; ctx.oop_combos.len()];
        let mut ip_tmp = vec![0.0f32; ctx.ip_combos.len()];
        self.evaluate_leaf_both_with_curve(ctx, curve, &mut oop_tmp, &mut ip_tmp)?;
        match ctx.update_player {
            Player::Oop => out.copy_from_slice(&oop_tmp),
            Player::Ip => out.copy_from_slice(&ip_tmp),
        }
        Ok(())
    }

    /// Evaluate both OOP and IP counterfactual values simultaneously under an explicit
    /// `LeafUtilityCurve`, returning values directly in the solver's native utility scale.
    fn evaluate_leaf_both_with_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        _curve: &LeafUtilityCurve,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        self.evaluate_leaf_both(ctx, out_oop, out_ip)
    }

    /// Whether this evaluator supports unified `HuUtilityCurve` conditioning (`PDRVN016-ICM`,
    /// strictly independently affine-invariant with Curve-Native GameHead + PKO step + `conv(Gamma)`).
    fn supports_hu_utility_curve(&self) -> bool {
        false
    }

    /// Evaluate a single player's counterfactual values under an explicit `HuUtilityCurve`.
    fn evaluate_leaf_with_hu_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        curve: &HuUtilityCurve,
        out: &mut [f32],
    ) -> Result<(), String> {
        if curve.is_chipev {
            return self.evaluate_leaf(ctx, out);
        }
        let mut oop_tmp = vec![0.0f32; ctx.oop_combos.len()];
        let mut ip_tmp = vec![0.0f32; ctx.ip_combos.len()];
        self.evaluate_leaf_both_with_hu_curve(ctx, curve, &mut oop_tmp, &mut ip_tmp)?;
        match ctx.update_player {
            Player::Oop => out.copy_from_slice(&oop_tmp),
            Player::Ip => out.copy_from_slice(&ip_tmp),
        }
        Ok(())
    }

    /// Evaluate both OOP and IP counterfactual values simultaneously under an explicit
    /// `HuUtilityCurve`, returning values directly in the solver's native utility scale.
    fn evaluate_leaf_both_with_hu_curve(
        &self,
        ctx: &LeafEvalContext<'_>,
        _curve: &HuUtilityCurve,
        out_oop: &mut [f32],
        out_ip: &mut [f32],
    ) -> Result<(), String> {
        self.evaluate_leaf_both(ctx, out_oop, out_ip)
    }
}

#[derive(Debug, Clone)]
pub struct SafeSubgameConstraint {
    pub constrained_player: Player,
    pub alt_values: Vec<f32>,
}

#[derive(Debug, Clone)]
enum SafeGadgetKind {
    Bounded {
        min_enter_prob: f32,
        enter_regret: Vec<f32>,
        take_alt_regret: Vec<f32>,
        enter_strategy_sum: Vec<f32>,
        take_alt_strategy_sum: Vec<f32>,
    },
    /// Exact Moravcik et al. (AAAI 2016) Maxmargin Safe Subgame Solving:
    /// Villain selects a simplex distribution `q ∈ Δ(active)` (`sum q_k = 1`) over live combos
    /// to maximize conditional margin `u_enter_j(sigma_H) - u_alt_j`. Effective Villain reach is
    /// `r_V_eff[j] = (q_k / M_j) * hero_total_mass`, yielding an exact constant-sum zero-sum game
    /// with ZERO blocker bias and ZERO enter-mass collapse (even on strictly dominated off-tree bets).
    Maxmargin {
        hero_compat_mass: Vec<f32>,
        hero_total_mass: f32,
        u_alt: Vec<f32>,
        active_indices: Vec<usize>,
        prior_q: Vec<f32>,
        regret: Vec<f32>,
        strategy_sum: Vec<f32>,
    },
}

#[derive(Debug, Clone)]
struct SafeGadgetState {
    constraint: SafeSubgameConstraint,
    kind: SafeGadgetKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeLocalCfrSummary {
    pub iterations: u32,
    pub states: usize,
    pub decision_states: usize,
    pub action_slots: usize,
    pub terminal_evals: usize,
    pub elapsed_ms: f64,
    pub oop_update_pass_value: f32,
    pub ip_update_pass_value: f32,
    pub storage_gib: f64,
    pub scratch_allocations: usize,
    pub terminal_cache_hits: usize,
    pub terminal_cache_misses: usize,
    pub terminal_calls: usize,
    pub terminal_ns: u64,
    pub fold_calls: usize,
    pub fold_ns: u64,
    pub showdown_calls: usize,
    pub showdown_ns: u64,
    pub showdown_only_calls: usize,
    pub showdown_only_ns: u64,
    pub allin_calls: usize,
    pub allin_ns: u64,
    pub allin_flop_calls: usize,
    pub allin_flop_ns: u64,
    pub allin_turn_calls: usize,
    pub allin_turn_ns: u64,
    pub allin_river_calls: usize,
    pub allin_river_ns: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeLocalCfrIterationSummary {
    pub iteration: u32,
    pub terminal_evals: usize,
    pub elapsed_ms: f64,
    pub oop_update_pass_value: f32,
    pub ip_update_pass_value: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NodeLocalStrategyEv {
    pub board: Board,
    pub pot: u32,
    pub oop_value: f32,
    pub ip_value: f32,
    pub oop_weight: f32,
    pub ip_weight: f32,
    pub terminal_evals: usize,
}

/// How downstream non-AllIn `Raise { to }` actions react when perturbing a bet/raise size `b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DownstreamRaiseSensitivity {
    /// True NLHE / fixed street-pot-anchored raise grid (`RaiseSizeSpec::StreetPotFraction` + `AllIn`):
    /// interior raises (`to > min_raise_to`) have `d(to)/db = 0`, while binding min-raises
    /// (`to <= min_raise_to`) follow exact min-raise sensitivity.
    FixedGrid { min_bet: u32 },
    /// Legacy proportional-multiplier raise tree (`RaiseSizeSpec::PreviousBetMultiplier(m)`):
    /// interior raises move with slope `m * d(opp_commit)/db`, binding min-raises follow min-raise.
    ProportionalMultiplier { multiplier: f32, min_bet: u32 },
}

/// Exact 1-pass Envelope-Theorem derivative of the zero-sum saddle-point value (including active
/// `Bounded` / `Maxmargin` Safe Re-Solving Gadgets) with respect to a single non-AllIn bet or raise
/// action size at a decision node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BetEnvelopeGradient {
    pub decision_node: usize,
    pub action_index: usize,
    pub actor: Player,
    pub action: ActionKind,
    /// Action bet amount (or raise-to street commitment) divided by root pot (`b = chips / P_0`).
    pub bet_fraction: f64,
    /// `d(U_actor* / P_0) / db = d(U_actor_chips*) / d(b_chips)` in pot-normalized units.
    pub d_actor_ev_db: f64,
    /// Log-space derivative `d(U_actor* / P_0) / d[ln(1 + b)] = (1 + b) * d_actor_ev_db`.
    pub d_actor_ev_dlog1p_b: f64,
    /// Same derivative signed from OOP's perspective (`+d_actor_ev_db` for OOP, `-d_actor_ev_db` for IP).
    pub d_oop_ev_db: f64,
    pub terminal_evals: usize,
}

/// Exact 1-pass Scaling Envelope-Theorem Sobolev label `dV_O* / d[ln(1 + s)]` for zero-rake
/// threshold-free, non-geometric fixed-pot-fraction + explicit-AllIn trees (`s = S_0 / P_0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StackScalingSobolevGradient {
    pub root_pot: u32,
    pub effective_stack: u32,
    pub spr: f64,
    /// `d(V_O*) / ds` in pot-normalized units (dimensionless = `d(U_O_chips*) / d(S_0_chips)`).
    pub d_oop_ev_dspr: f64,
    /// Log-space derivative `d(V_O*) / d[ln(1 + s)] = (1 + s) * d(V_O*) / ds`.
    pub d_oop_ev_dlog1p_spr: f64,
    pub allin_terminal_evals: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NodeLocalActionEv {
    pub board: Board,
    pub pot: u32,
    pub player: Player,
    pub combos: usize,
    pub actions: usize,
    pub action_major: Vec<f32>,
    pub terminal_evals: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NodeLocalPrivateValues {
    pub board: Board,
    pub pot: u32,
    pub oop_values: Vec<f32>,
    pub ip_values: Vec<f32>,
    pub oop_reach: Vec<f32>,
    pub ip_reach: Vec<f32>,
    pub terminal_evals: usize,
}

#[derive(Debug, Clone)]
struct NodeLocalStrategyEvComponents {
    board: Board,
    pot: u32,
    oop_raw: f32,
    ip_raw: f32,
    oop_weight: f32,
    ip_weight: f32,
    terminal_evals: usize,
}

#[derive(Debug, Clone)]
pub struct NodeLocalSolutionSnapshot {
    pub iterations: u32,
    pub oop_combos: Vec<ComboWeight>,
    pub ip_combos: Vec<ComboWeight>,
    pub nodes: Vec<NodeLocalSolutionNode>,
}

#[derive(Debug, Clone)]
pub struct NodeLocalSolutionNode {
    pub id: usize,
    pub public_node: usize,
    pub board: Board,
    pub street: Street,
    pub pot: u32,
    pub player: Player,
    pub kind: NodeLocalSolutionNodeKind,
    pub children: Vec<usize>,
    pub actions: Vec<ActionKind>,
    pub strategy: Option<NodeLocalStrategySnapshot>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeLocalSolutionNodeKind {
    Decision,
    Chance,
    Terminal { reason: TerminalReason },
}

#[derive(Debug, Clone)]
pub struct NodeLocalStrategySnapshot {
    pub player: Player,
    pub combos: usize,
    pub actions: usize,
    pub action_major: Vec<f32>,
}

/// Exact converged Nash CFVs and reach distributions at an internal Flop->Turn chance node.
#[derive(Debug, Clone)]
pub struct FlopChanceNodeCfv {
    pub node_index: usize,
    pub board: Board,
    pub pot: u32,
    pub oop_stack: u32,
    pub ip_stack: u32,
    pub oop_total_commit: u32,
    pub ip_total_commit: u32,
    pub can_donk: bool,
    pub oop_reach: Vec<f32>,
    pub ip_reach: Vec<f32>,
    /// Raw root-scale CFVs at this node (`E[oop_cfv] + E[ip_cfv] == root_pot * pair_mass`).
    pub oop_cfv: Vec<f32>,
    pub ip_cfv: Vec<f32>,
    /// Exact 1-pass Scaling Envelope-Theorem Sobolev derivative `dV_O* / d[ln(1 + s)]` for the
    /// continuation subgame rooted at this chance node (exact when Turn/River subtrees use
    /// threshold-free, non-geometric pot-fraction + explicit AllIn sizings).
    pub d_oop_ev_dlog1p_spr: f32,
}

#[derive(Debug)]
pub(crate) struct FlopAllInMatrix {
    n_o: usize,
    n_i: usize,
    oop_live: Vec<bool>,
    ip_live: Vec<bool>,
    oop_cards: Vec<(usize, usize)>,
    ip_cards: Vec<(usize, usize)>,
    /// Row-major `[n_o, n_i]` exact 1,176-runout OOP equity (`0.0` for conflicting/dead pairs).
    eq_oop: Vec<f32>,
    /// Row-major `[n_o, n_i]` exact 1,176-runout tie probability (`0.0` for conflicting/dead pairs).
    tie_oop: Vec<f32>,
}

impl FlopAllInMatrix {
    pub(crate) fn cached(
        board: &Board,
        oop_combos: &[ComboWeight],
        ip_combos: &[ComboWeight],
    ) -> Arc<Self> {
        let board_key = board
            .cards()
            .iter()
            .fold(0u64, |acc, c| acc | (1u64 << c.index()));
        let hash_seq = |combos: &[ComboWeight], seed: u64| -> u64 {
            let mut h = seed ^ (combos.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for cw in combos {
                let v = ((cw.first.index() as u64) << 8) | (cw.second.index() as u64);
                h = (h ^ v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            }
            h ^ (h >> 31)
        };
        let key = (
            board_key,
            hash_seq(oop_combos, 0xA5A5_5A5A_1234_5678),
            hash_seq(ip_combos, 0xD6E8_FEB8_6659_FD93),
        );
        static CACHE: OnceLock<RwLock<HashMap<(u64, u64, u64), Arc<FlopAllInMatrix>>>> =
            OnceLock::new();
        let lock = CACHE.get_or_init(|| RwLock::new(HashMap::with_capacity(32)));
        if let Ok(guard) = lock.read() {
            if let Some(hit) = guard.get(&key) {
                return Arc::clone(hit);
            }
        }
        let built = Arc::new(Self::build(board, oop_combos, ip_combos));
        if let Ok(mut guard) = lock.write() {
            if guard.len() >= 32 {
                guard.clear();
            }
            guard.insert(key, Arc::clone(&built));
        }
        built
    }

    fn build(board: &Board, oop_combos: &[ComboWeight], ip_combos: &[ComboWeight]) -> Self {
        let cards = board.cards();
        debug_assert_eq!(cards.len(), 3);
        let (b0, b1, b2) = (cards[0], cards[1], cards[2]);
        let n_o = oop_combos.len();
        let n_i = ip_combos.len();
        let mut oop_live = vec![false; n_o];
        let mut ip_live = vec![false; n_i];
        let mut oop_cards = Vec::with_capacity(n_o);
        let mut ip_cards = Vec::with_capacity(n_i);

        let mut union_map = vec![u32::MAX; 52 * 52];
        let mut active_holes: Vec<(Card, Card)> = Vec::with_capacity(n_o + n_i);
        let mut active_c1: Vec<u8> = Vec::with_capacity(n_o + n_i);
        let mut active_c2: Vec<u8> = Vec::with_capacity(n_o + n_i);
        let mut oop_u = vec![usize::MAX; n_o];
        let mut ip_u = vec![usize::MAX; n_i];

        for (i, cw) in oop_combos.iter().enumerate() {
            let c1 = cw.first.index();
            let c2 = cw.second.index();
            oop_cards.push((c1, c2));
            if board.contains(cw.first) || board.contains(cw.second) {
                continue;
            }
            oop_live[i] = true;
            let (lo, hi) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
            let key = lo * 52 + hi;
            let pos = if union_map[key] == u32::MAX {
                let p = active_holes.len();
                union_map[key] = p as u32;
                active_holes.push((cw.first, cw.second));
                active_c1.push(c1 as u8);
                active_c2.push(c2 as u8);
                p
            } else {
                union_map[key] as usize
            };
            oop_u[i] = pos;
        }
        for (j, cw) in ip_combos.iter().enumerate() {
            let c1 = cw.first.index();
            let c2 = cw.second.index();
            ip_cards.push((c1, c2));
            if board.contains(cw.first) || board.contains(cw.second) {
                continue;
            }
            ip_live[j] = true;
            let (lo, hi) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
            let key = lo * 52 + hi;
            let pos = if union_map[key] == u32::MAX {
                let p = active_holes.len();
                union_map[key] = p as u32;
                active_holes.push((cw.first, cw.second));
                active_c1.push(c1 as u8);
                active_c2.push(c2 as u8);
                p
            } else {
                union_map[key] as usize
            };
            ip_u[j] = pos;
        }

        let n_u = active_holes.len();
        let mut eq_oop = vec![0.0f32; n_o * n_i];
        let mut tie_oop = vec![0.0f32; n_o * n_i];
        if n_o > 0 && n_i > 0 && n_u > 1 {
            let rem = board.remaining_deck();
            let mut runout_pairs: Vec<(Card, Card)> =
                Vec::with_capacity(rem.len() * rem.len().saturating_sub(1) / 2);
            for a in 0..rem.len() {
                for b in (a + 1)..rem.len() {
                    runout_pairs.push((rem[a], rem[b]));
                }
            }
            let n_r = runout_pairs.len();
            let mut all_s = vec![0u32; n_r * n_u];
            all_s
                .par_chunks_mut(n_u)
                .enumerate()
                .for_each(|(r, row)| {
                    let (ta, rb) = runout_pairs[r];
                    let ta_idx = ta.index() as u8;
                    let rb_idx = rb.index() as u8;
                    crate::terminal_cfv::evaluate_7_cards_batch(
                        [b0, b1, b2, ta, rb],
                        &active_holes,
                        row,
                    );
                    for u in 0..n_u {
                        let c1 = active_c1[u];
                        let c2 = active_c2[u];
                        if c1 == ta_idx || c2 == ta_idx || c1 == rb_idx || c2 == rb_idx {
                            row[u] = 0;
                        }
                    }
                });
            let upper_rows: Vec<Vec<u32>> = (0..n_u)
                .into_par_iter()
                .map(|u| {
                    let len = n_u - (u + 1);
                    let mut acc = vec![0u32; len];
                    let mut r_off = 0usize;
                    for _ in 0..n_r {
                        let su = unsafe { *all_s.get_unchecked(r_off + u) };
                        if su != 0 {
                            let row_v = &all_s[r_off + u + 1..r_off + n_u];
                            for (dst, &sv) in acc.iter_mut().zip(row_v.iter()) {
                                let live = (sv != 0) as u32;
                                let is_tie = (su == sv) as u32;
                                let w = (((su > sv) as u32) << 1) | is_tie;
                                *dst += live * ((is_tie << 16) | w);
                            }
                        }
                        r_off += n_u;
                    }
                    acc
                })
                .collect();

            const INV_1980: f32 = 1.0 / 1980.0;
            const INV_990: f32 = 1.0 / 990.0;
            for i in 0..n_o {
                if !oop_live[i] {
                    continue;
                }
                let (oc1, oc2) = oop_cards[i];
                let u = oop_u[i];
                let e_row = &mut eq_oop[i * n_i..(i + 1) * n_i];
                let t_row = &mut tie_oop[i * n_i..(i + 1) * n_i];
                for j in 0..n_i {
                    if !ip_live[j] {
                        continue;
                    }
                    let (ic1, ic2) = ip_cards[j];
                    if oc1 != ic1 && oc1 != ic2 && oc2 != ic1 && oc2 != ic2 {
                        let v = ip_u[j];
                        let (w_x2, tie_cnt) = if u < v {
                            let packed = upper_rows[u][v - (u + 1)];
                            (packed & 0xFFFF, packed >> 16)
                        } else {
                            let packed = upper_rows[v][u - (v + 1)];
                            (1980u32.saturating_sub(packed & 0xFFFF), packed >> 16)
                        };
                        e_row[j] = w_x2 as f32 * INV_1980;
                        t_row[j] = tie_cnt as f32 * INV_990;
                    }
                }
            }
        }
        Self {
            n_o,
            n_i,
            oop_live,
            ip_live,
            oop_cards,
            ip_cards,
            eq_oop,
            tie_oop,
        }
    }

    /// Commutative `f64` exact 990-runout Flop All-In CFV evaluation (ChipEV, ICM, or Capped Rake).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_side_f64_into(
        &self,
        target: Player,
        opp_reach: &[f32],
        same_combo_indices: &[Option<usize>],
        outcome_scale: f32,
        net_offset: f32,
        tie_bonus: f32,
        out: &mut [f32],
    ) {
        let n_o = self.n_o;
        let n_i = self.n_i;
        let os64 = outcome_scale as f64;
        let no64 = net_offset as f64;
        let tb64 = tie_bonus as f64;
        let win_scale = 2.0 * os64;
        match target {
            Player::Oop => {
                let lose_pay = no64 - os64;
                let mut ip_tot = 0.0f64;
                let mut ip_card = [0.0f64; 52];
                for j in 0..n_i {
                    if !self.ip_live[j] {
                        continue;
                    }
                    let w = opp_reach[j] as f64;
                    if w != 0.0 {
                        let (c1, c2) = self.ip_cards[j];
                        ip_tot += w;
                        ip_card[c1] += w;
                        ip_card[c2] += w;
                    }
                }
                if ip_tot <= 0.0 {
                    out.fill(0.0);
                    return;
                }
                for i in 0..n_o {
                    if !self.oop_live[i] {
                        out[i] = 0.0;
                        continue;
                    }
                    let (c1, c2) = self.oop_cards[i];
                    let same = same_combo_indices[i].map_or(0.0, |j| opp_reach[j] as f64);
                    let compat = (ip_tot - (ip_card[c1] + ip_card[c2]) + same).max(0.0);
                    let e_row = &self.eq_oop[i * n_i..(i + 1) * n_i];
                    let mut eq_sum = 0.0f64;
                    for j in 0..n_i {
                        eq_sum += (e_row[j] as f64) * (opp_reach[j] as f64);
                    }
                    let mut val = lose_pay * compat + win_scale * eq_sum;
                    if tb64 != 0.0 {
                        let t_row = &self.tie_oop[i * n_i..(i + 1) * n_i];
                        let mut tie_sum = 0.0f64;
                        for j in 0..n_i {
                            tie_sum += (t_row[j] as f64) * (opp_reach[j] as f64);
                        }
                        val += tb64 * tie_sum;
                    }
                    out[i] = val as f32;
                }
            }
            Player::Ip => {
                let win_pay = os64 + no64;
                let mut oop_tot = 0.0f64;
                let mut oop_card = [0.0f64; 52];
                let mut eq_acc = vec![0.0f64; n_i];
                let mut tie_acc = if tb64 != 0.0 {
                    vec![0.0f64; n_i]
                } else {
                    Vec::new()
                };
                for i in 0..n_o {
                    if !self.oop_live[i] {
                        continue;
                    }
                    let w = opp_reach[i] as f64;
                    if w != 0.0 {
                        let (c1, c2) = self.oop_cards[i];
                        oop_tot += w;
                        oop_card[c1] += w;
                        oop_card[c2] += w;
                        let e_row = &self.eq_oop[i * n_i..(i + 1) * n_i];
                        for j in 0..n_i {
                            eq_acc[j] += (e_row[j] as f64) * w;
                        }
                        if tb64 != 0.0 {
                            let t_row = &self.tie_oop[i * n_i..(i + 1) * n_i];
                            for j in 0..n_i {
                                tie_acc[j] += (t_row[j] as f64) * w;
                            }
                        }
                    }
                }
                if oop_tot <= 0.0 {
                    out.fill(0.0);
                    return;
                }
                for j in 0..n_i {
                    if !self.ip_live[j] {
                        out[j] = 0.0;
                        continue;
                    }
                    let (c1, c2) = self.ip_cards[j];
                    let same = same_combo_indices[j].map_or(0.0, |i| opp_reach[i] as f64);
                    let compat = (oop_tot - (oop_card[c1] + oop_card[c2]) + same).max(0.0);
                    let mut val = win_pay * compat - win_scale * eq_acc[j];
                    if tb64 != 0.0 {
                        val += tb64 * tie_acc[j];
                    }
                    out[j] = val as f32;
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct NodeLocalCfrSolver {
    tree: PublicTree,
    oop_combos: Vec<ComboWeight>,
    ip_combos: Vec<ComboWeight>,
    nodes: Vec<NodeLocalNodeCell>,
    node_by_key: BTreeMap<(usize, u64), usize>,
    terminal_cache_index_by_key: BTreeMap<u64, usize>,
    terminal_cache: Vec<NodeLocalTerminalCache>,
    flop_allin_matrix: Option<Arc<FlopAllInMatrix>>,
    has_leaf_nodes: bool,
    fold_cache_index_by_key: BTreeMap<u64, usize>,
    fold_cache: Vec<NodeLocalFoldCache>,
    combo_permutations: BTreeMap<u8, ComboPermutationMaps>,
    oop_same_ip_combo_indices: Vec<Option<usize>>,
    ip_same_oop_combo_indices: Vec<Option<usize>>,
    completed_iterations: u32,
    action_slots: usize,
    decision_states: usize,
    profile_enabled: bool,
    profile: NodeLocalProfile,
    scratch_pools: Vec<Mutex<Vec<NodeLocalScratch>>>,
    terminal_side_cache_enabled: bool,
    leaf_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
    simultaneous_leaf_updates: bool,
    safe_gadget: Option<SafeGadgetState>,
    rake: RakeConfig,
    icm: Option<IcmConfig>,
    /// Precomputed per-node `LeafUtilityCurve` for curve-capable evaluators (`PDRVN015-Tourney`),
    /// eliminating per-iteration `O(N 2^N)` ICM DP overhead inside CFR!
    leaf_utility_curves: Vec<Option<LeafUtilityCurve>>,
    /// Precomputed per-node `HuUtilityCurve` for unified `PDRVN016-ICM` evaluators!
    leaf_hu_curves: Vec<Option<HuUtilityCurve>>,
    /// Precomputed per-node ICM fold/showdown payoffs (`O(1)` lookup inside CFR instead of
    /// recomputing `O(N 2^N)` Malmuth-Harville DP on every terminal on every iteration!).
    icm_fold_cache: Vec<(f32, f32)>,
    icm_showdown_cache: Vec<[(f32, f32, f32); 2]>,
}

#[derive(Debug, Default)]
struct NodeLocalProfile {
    scratch_allocations: AtomicUsize,
    terminal_cache_hits: AtomicUsize,
    terminal_cache_misses: AtomicUsize,
    terminal_calls: AtomicUsize,
    terminal_ns: AtomicU64,
    fold_calls: AtomicUsize,
    fold_ns: AtomicU64,
    showdown_calls: AtomicUsize,
    showdown_ns: AtomicU64,
    showdown_only_calls: AtomicUsize,
    showdown_only_ns: AtomicU64,
    allin_calls: AtomicUsize,
    allin_ns: AtomicU64,
    allin_flop_calls: AtomicUsize,
    allin_flop_ns: AtomicU64,
    allin_turn_calls: AtomicUsize,
    allin_turn_ns: AtomicU64,
    allin_river_calls: AtomicUsize,
    allin_river_ns: AtomicU64,
}

impl NodeLocalProfile {
    fn reset(&self) {
        self.scratch_allocations.store(0, Ordering::Relaxed);
        self.terminal_cache_hits.store(0, Ordering::Relaxed);
        self.terminal_cache_misses.store(0, Ordering::Relaxed);
        self.terminal_calls.store(0, Ordering::Relaxed);
        self.terminal_ns.store(0, Ordering::Relaxed);
        self.fold_calls.store(0, Ordering::Relaxed);
        self.fold_ns.store(0, Ordering::Relaxed);
        self.showdown_calls.store(0, Ordering::Relaxed);
        self.showdown_ns.store(0, Ordering::Relaxed);
        self.showdown_only_calls.store(0, Ordering::Relaxed);
        self.showdown_only_ns.store(0, Ordering::Relaxed);
        self.allin_calls.store(0, Ordering::Relaxed);
        self.allin_ns.store(0, Ordering::Relaxed);
        self.allin_flop_calls.store(0, Ordering::Relaxed);
        self.allin_flop_ns.store(0, Ordering::Relaxed);
        self.allin_turn_calls.store(0, Ordering::Relaxed);
        self.allin_turn_ns.store(0, Ordering::Relaxed);
        self.allin_river_calls.store(0, Ordering::Relaxed);
        self.allin_river_ns.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug)]
#[repr(transparent)]
struct NodeLocalNodeCell(UnsafeCell<NodeLocalNode>);

unsafe impl Send for NodeLocalNodeCell {}
unsafe impl Sync for NodeLocalNodeCell {}

impl NodeLocalNodeCell {
    fn new(node: NodeLocalNode) -> Self {
        Self(UnsafeCell::new(node))
    }

    fn get(&self) -> &NodeLocalNode {
        unsafe { &*self.0.get() }
    }

    fn get_mut(&self) -> &mut NodeLocalNode {
        unsafe { &mut *self.0.get() }
    }
}

#[derive(Debug)]
struct NodeLocalNode {
    public_node: usize,
    board: Board,
    pot: u32,
    oop_total_commit: u32,
    ip_total_commit: u32,
    oop_stack: u32,
    ip_stack: u32,
    can_donk: bool,
    kind: NodeLocalKind,
    children: Vec<usize>,
    chance_concrete_events: usize,
    chance_permutation_codes: Vec<Vec<u8>>,
    terminal_cache_indices: Vec<usize>,
    fold_cache_index: Option<usize>,
    regrets: Vec<f32>,
    last_regret: Vec<f32>,
    strategy_sum: Vec<f32>,
    /// Optional frozen action-major `[actions * acting_combos]` strategy for general Node-Locking.
    locked_strategy: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeLocalKind {
    Terminal {
        reason: TerminalReason,
        folding_player: Player,
    },
    Chance,
    Decision {
        player: Player,
        actions: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeLocalEvaluationMode {
    Profile,
    BestResponse,
}

#[derive(Debug, Clone)]
struct ComboPermutationMaps {
    oop_source_to_target: Vec<usize>,
    ip_source_to_target: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
struct PreparedComboTarget {
    range_index: u16,
    board_index: u16,
    strength: u64,
    first_card: u8,
    second_card: u8,
}

#[derive(Debug, Clone, Copy)]
struct PreparedRiverTarget {
    strength: u64,
    range_index: u16,
    first_card: u8,
    second_card: u8,
}

#[derive(Debug, Clone, Copy)]
struct PreparedLiveTarget {
    range_index: u16,
    first_card: u8,
    second_card: u8,
}

#[derive(Debug, Clone, Copy)]
struct ActiveRiverOpp {
    strength: u64,
    reach: f64,
    first_card: u8,
    second_card: u8,
}

#[derive(Debug)]
struct NodeLocalScratch {
    strategies: Vec<f32>,
    denominators: Vec<f32>,
    child_values: Vec<f32>,
    action_values: Vec<f32>,
    next_oop: Vec<f32>,
    next_ip: Vec<f32>,
    chance_acc: Vec<f64>,
    chance_all_children: Vec<f32>,
    active_river_opp: Vec<ActiveRiverOpp>,
    terminal_oop_live: Vec<f32>,
    terminal_ip_live: Vec<f32>,
    terminal_values: Vec<f32>,
    terminal_counts: Vec<f32>,
    side_cache: NodeLocalTerminalSideCache,
}

#[derive(Debug, Clone)]
struct NodeLocalTerminalCache {
    prepared: Arc<PreparedTerminalBoard>,
    oop_targets: Vec<PreparedComboTarget>,
    ip_targets: Vec<PreparedComboTarget>,
    oop_targets_sorted: Vec<PreparedComboTarget>,
    ip_targets_sorted: Vec<PreparedComboTarget>,
    oop_river_targets_sorted: Vec<PreparedRiverTarget>,
    ip_river_targets_sorted: Vec<PreparedRiverTarget>,
    oop_board_targets_sorted: Vec<u16>,
    ip_board_targets_sorted: Vec<u16>,
}

#[derive(Debug, Clone)]
struct NodeLocalFoldCache {
    oop_live_targets: Vec<PreparedLiveTarget>,
    ip_live_targets: Vec<PreparedLiveTarget>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NodeLocalTerminalSide {
    Oop,
    Ip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct NodeLocalTerminalSideCacheKey {
    cache_index: usize,
    side: NodeLocalTerminalSide,
    reach_hash: u64,
}

#[derive(Debug, Clone)]
struct NodeLocalTerminalSideCacheEntry {
    signature: Vec<(u16, u32)>,
    values: Vec<f32>,
}

#[derive(Debug, Default)]
struct NodeLocalTerminalSideCache {
    entries: HashMap<NodeLocalTerminalSideCacheKey, Vec<NodeLocalTerminalSideCacheEntry>>,
}

struct PooledNodeLocalScratch<'a> {
    solver: &'a NodeLocalCfrSolver,
    scratch: Option<NodeLocalScratch>,
}

impl<'a> PooledNodeLocalScratch<'a> {
    fn new(solver: &'a NodeLocalCfrSolver) -> Self {
        Self {
            solver,
            scratch: Some(solver.take_worker_scratch()),
        }
    }
}

impl Deref for PooledNodeLocalScratch<'_> {
    type Target = NodeLocalScratch;

    fn deref(&self) -> &Self::Target {
        self.scratch
            .as_ref()
            .expect("pooled node-local scratch was already returned")
    }
}

impl DerefMut for PooledNodeLocalScratch<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.scratch
            .as_mut()
            .expect("pooled node-local scratch was already returned")
    }
}

impl Drop for PooledNodeLocalScratch<'_> {
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take() {
            self.solver.return_worker_scratch(scratch);
        }
    }
}

impl NodeLocalCfrSolver {
    pub fn new(
        tree: PublicTree,
        oop_range: RangeSpec,
        ip_range: RangeSpec,
    ) -> Result<Self, String> {
        Self::new_with_leaf_evaluator(tree, oop_range, ip_range, None)
    }

    pub fn new_with_leaf_evaluator(
        tree: PublicTree,
        oop_range: RangeSpec,
        ip_range: RangeSpec,
        leaf_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
    ) -> Result<Self, String> {
        let oop_range = oop_range.without_board_conflicts(&tree.spot.board);
        let ip_range = ip_range.without_board_conflicts(&tree.spot.board);
        let oop_combos = oop_range.combos().to_vec();
        let ip_combos = ip_range.combos().to_vec();
        if oop_combos.is_empty() || ip_combos.is_empty() {
            return Err(
                "node-local CFR ranges must contain live combos on the public board".into(),
            );
        }
        let combo_permutations = all_suit_permutations()
            .into_iter()
            .filter_map(|permutation| {
                let oop_source_to_target =
                    private_combo_permutation_indices(&oop_combos, permutation)?;
                let ip_source_to_target =
                    private_combo_permutation_indices(&ip_combos, permutation)?;
                Some((
                    permutation.code(),
                    ComboPermutationMaps {
                        oop_source_to_target,
                        ip_source_to_target,
                    },
                ))
            })
            .collect::<BTreeMap<_, _>>();
        let oop_same_ip_combo_indices = same_combo_indices(&oop_combos, &ip_combos);
        let ip_same_oop_combo_indices = same_combo_indices(&ip_combos, &oop_combos);
        let terminal_side_cache_enabled = std::env::var_os("POKEDR_NODE_CFR_TERMINAL_SIDE_CACHE")
            .is_some_and(|value| value == "1");
        let has_leaf_nodes = leaf_evaluator.is_some()
            && tree.nodes.iter().any(|n| {
                matches!(
                    n.kind,
                    PublicNodeKind::Terminal {
                        reason: TerminalReason::Leaf
                    }
                )
            });
        let needs_flop_allin_matrix = tree.spot.board.cards().len() == 3
            && tree.nodes.iter().any(|n| {
                n.state.board.cards().len() == 3
                    && match n.kind {
                        PublicNodeKind::Terminal { reason } => match reason {
                            TerminalReason::Showdown | TerminalReason::AllIn => true,
                            TerminalReason::Leaf => leaf_evaluator.is_none(),
                            TerminalReason::Fold => false,
                        },
                        _ => false,
                    }
            });
        let needs_terminal_boards = tree.nodes.iter().any(|n| {
            let is_non_flop =
                n.state.board.cards().len() >= 4 || n.state.street != crate::Street::Flop;
            is_non_flop
                && match n.kind {
                    PublicNodeKind::Terminal { reason } => match reason {
                        TerminalReason::Showdown | TerminalReason::AllIn => true,
                        TerminalReason::Leaf => leaf_evaluator.is_none(),
                        TerminalReason::Fold => false,
                    },
                    _ => false,
                }
        });
        let flop_allin_matrix = if needs_flop_allin_matrix {
            Some(FlopAllInMatrix::cached(
                &tree.spot.board,
                &oop_combos,
                &ip_combos,
            ))
        } else {
            None
        };
        let has_river_terminal = tree.nodes.iter().any(|n| {
            matches!(
                n.kind,
                PublicNodeKind::Terminal {
                    reason: TerminalReason::Showdown | TerminalReason::AllIn | TerminalReason::Leaf
                }
            ) && n.state.board.cards().len() == 5
        });
        let terminal_boards = if needs_terminal_boards {
            terminal_boards(&tree.spot.board)?
        } else {
            Vec::new()
        };
        let built_caches: Vec<(u64, NodeLocalTerminalCache)> = terminal_boards
            .par_iter()
            .map(|board| {
                let prepared = PreparedTerminalBoard::cached(board)?;
                let mut oop_targets_sorted = prepared_combo_targets(&prepared, &oop_combos);
                let mut ip_targets_sorted = prepared_combo_targets(&prepared, &ip_combos);
                let (oop_targets, ip_targets, oop_board_targets_sorted, ip_board_targets_sorted) =
                    if terminal_side_cache_enabled {
                        let ot = oop_targets_sorted.clone();
                        let it = ip_targets_sorted.clone();
                        let mut ob = prepared_board_targets(&ot);
                        let mut ib = prepared_board_targets(&it);
                        prepared.sort_indices_by_strength(&mut ob);
                        prepared.sort_indices_by_strength(&mut ib);
                        (ot, it, ob, ib)
                    } else {
                        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
                    };
                sort_combo_targets_by_strength(&prepared, &mut oop_targets_sorted);
                sort_combo_targets_by_strength(&prepared, &mut ip_targets_sorted);
                let (oop_river_targets_sorted, ip_river_targets_sorted) = if has_river_terminal {
                    (
                        prepared_river_targets(&prepared, &oop_targets_sorted),
                        prepared_river_targets(&prepared, &ip_targets_sorted),
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                Ok::<_, String>((
                    unordered_board_key(board),
                    NodeLocalTerminalCache {
                        prepared,
                        oop_targets,
                        ip_targets,
                        oop_targets_sorted,
                        ip_targets_sorted,
                        oop_river_targets_sorted,
                        ip_river_targets_sorted,
                        oop_board_targets_sorted,
                        ip_board_targets_sorted,
                    },
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut terminal_cache_index_by_key = BTreeMap::new();
        let mut terminal_cache = Vec::with_capacity(built_caches.len());
        for (key, cache) in built_caches {
            terminal_cache_index_by_key.insert(key, terminal_cache.len());
            terminal_cache.push(cache);
        }
        let mut solver = Self {
            tree,
            oop_combos,
            ip_combos,
            nodes: Vec::new(),
            node_by_key: BTreeMap::new(),
            terminal_cache_index_by_key,
            terminal_cache,
            flop_allin_matrix,
            has_leaf_nodes,
            fold_cache_index_by_key: BTreeMap::new(),
            fold_cache: Vec::new(),
            combo_permutations,
            oop_same_ip_combo_indices,
            ip_same_oop_combo_indices,
            completed_iterations: 0,
            action_slots: 0,
            decision_states: 0,
            profile_enabled: std::env::var_os("POKEDR_NODE_CFR_PROFILE").is_some(),
            profile: NodeLocalProfile::default(),
            scratch_pools: (0..rayon::current_num_threads())
                .map(|_| Mutex::new(Vec::new()))
                .collect(),
            terminal_side_cache_enabled,
            leaf_evaluator,
            simultaneous_leaf_updates: true,
            safe_gadget: None,
            rake: RakeConfig::NONE,
            icm: None,
            leaf_utility_curves: Vec::new(),
            leaf_hu_curves: Vec::new(),
            icm_fold_cache: Vec::new(),
            icm_showdown_cache: Vec::new(),
        };
        let board = solver.tree.spot.board.clone();
        solver.collect_node(0, &board)?;
        Ok(solver)
    }

    pub fn set_rake(&mut self, rake: RakeConfig) -> Result<(), String> {
        rake.validate()?;
        if self.completed_iterations > 0 {
            return Err(
                "cannot change rake after CFR iterations have already been executed".into(),
            );
        }
        if rake.is_raked() && self.icm.is_some() {
            return Err("cannot combine non-zero rake with tournament ICM".into());
        }
        self.rake = rake;
        self.rebuild_leaf_utility_curves();
        Ok(())
    }

    pub fn with_rake(mut self, rake: RakeConfig) -> Result<Self, String> {
        self.set_rake(rake)?;
        Ok(self)
    }

    pub fn rake(&self) -> RakeConfig {
        self.rake
    }

    fn rebuild_leaf_utility_curves(&mut self) {
        let n = self.nodes.len();
        // 1. Precompute O(1) per-node ICM Fold & Showdown payoffs (memoized by `(pot, oc, ic)`
        // so a 200k-node tree runs Malmuth-Harville DP only ~25 times instead of 30M times!).
        if let Some(ref icm) = self.icm {
            let mut fold_memo: BTreeMap<(u32, u32, u32, u8), (f32, f32)> = BTreeMap::new();
            let mut sd_memo: BTreeMap<(u32, u32, u32), [(f32, f32, f32); 2]> = BTreeMap::new();
            let mut f_cache = vec![(0.0f32, 0.0f32); n];
            let mut s_cache = vec![[(0.0f32, 0.0f32, 0.0f32); 2]; n];
            for (nid, cell) in self.nodes.iter().enumerate() {
                let node = cell.get();
                if let NodeLocalKind::Terminal {
                    reason,
                    folding_player,
                } = node.kind
                {
                    match reason {
                        TerminalReason::Fold => {
                            let fp_tag = match folding_player {
                                Player::Oop => 0u8,
                                Player::Ip => 1u8,
                            };
                            let key = (node.pot, node.oop_total_commit, node.ip_total_commit, fp_tag);
                            let pair = *fold_memo.entry(key).or_insert_with(|| {
                                let (oop_end, ip_end) = match folding_player {
                                    Player::Oop => (
                                        icm.oop_root_stack - node.oop_total_commit as f64,
                                        icm.ip_root_stack + node.pot as f64 - node.ip_total_commit as f64,
                                    ),
                                    Player::Ip => (
                                        icm.oop_root_stack + node.pot as f64 - node.oop_total_commit as f64,
                                        icm.ip_root_stack - node.ip_total_commit as f64,
                                    ),
                                };
                                icm.terminal_utilities(oop_end, ip_end)
                            });
                            f_cache[nid] = pair;
                        }
                        TerminalReason::Showdown | TerminalReason::AllIn => {
                            let key = (node.pot, node.oop_total_commit, node.ip_total_commit);
                            let entry = *sd_memo.entry(key).or_insert_with(|| {
                                let pot_f64 = node.pot as f64;
                                let oc = node.oop_total_commit as f64;
                                let ic = node.ip_total_commit as f64;
                                let (u_o_win, u_i_lose) = icm.terminal_utilities(
                                    icm.oop_root_stack + pot_f64 - oc,
                                    icm.ip_root_stack - ic,
                                );
                                let (u_o_tie, u_i_tie) = icm.terminal_utilities(
                                    icm.oop_root_stack + 0.5 * pot_f64 - oc,
                                    icm.ip_root_stack + 0.5 * pot_f64 - ic,
                                );
                                let (u_o_lose, u_i_win) = icm.terminal_utilities(
                                    icm.oop_root_stack - oc,
                                    icm.ip_root_stack + pot_f64 - ic,
                                );
                                let oop_os = 0.5 * (u_o_win - u_o_lose);
                                let oop_no = 0.5 * (u_o_win + u_o_lose);
                                let oop_tb = u_o_tie - oop_no;
                                let ip_os = 0.5 * (u_i_win - u_i_lose);
                                let ip_no = 0.5 * (u_i_win + u_i_lose);
                                let ip_tb = u_i_tie - ip_no;
                                [(oop_os, oop_no, oop_tb), (ip_os, ip_no, ip_tb)]
                            });
                            s_cache[nid] = entry;
                        }
                        TerminalReason::Leaf => {}
                    }
                }
            }
            self.icm_fold_cache = f_cache;
            self.icm_showdown_cache = s_cache;
        } else {
            self.icm_fold_cache.clear();
            self.icm_showdown_cache.clear();
        }

        let supports_hu = self
            .leaf_evaluator
            .as_ref()
            .is_some_and(|e| e.supports_hu_utility_curve());
        let supports = self
            .leaf_evaluator
            .as_ref()
            .is_some_and(|e| e.supports_utility_curve() || e.supports_hu_utility_curve());
        if !supports || (self.icm.is_none() && !self.rake.is_raked()) {
            self.leaf_utility_curves.clear();
            self.leaf_hu_curves.clear();
            return;
        }
        let mut curves = if supports_hu { Vec::new() } else { vec![None; n] };
        let mut hu_curves = if supports_hu { vec![None; n] } else { Vec::new() };
        for (nid, cell) in self.nodes.iter().enumerate() {
            let node = cell.get();
            if matches!(
                node.kind,
                NodeLocalKind::Terminal {
                    reason: TerminalReason::Leaf,
                    ..
                }
            ) {
                if supports_hu {
                    let hc = if let Some(ref icm) = self.icm {
                        HuUtilityCurve::from_icm_at_commit(
                            icm,
                            node.pot,
                            node.oop_total_commit,
                            node.ip_total_commit,
                        )
                    } else {
                        HuUtilityCurve::from_rake(
                            self.rake,
                            node.pot,
                            node.oop_stack,
                            node.ip_stack,
                            node.oop_total_commit,
                            node.ip_total_commit,
                        )
                    };
                    hu_curves[nid] = Some(hc);
                } else {
                    let c = if let Some(ref icm) = self.icm {
                        LeafUtilityCurve::from_icm_at_commit(
                            icm,
                            node.pot,
                            node.oop_total_commit,
                            node.ip_total_commit,
                        )
                    } else {
                        LeafUtilityCurve::from_rake(
                            self.rake,
                            node.pot,
                            node.oop_stack,
                            node.ip_stack,
                            node.oop_total_commit,
                            node.ip_total_commit,
                        )
                    };
                    curves[nid] = Some(c);
                }
            }
        }
        self.leaf_utility_curves = curves;
        self.leaf_hu_curves = hu_curves;
    }

    /// Attach an exact Malmuth-Harville tournament ICM payoff model to this subgame solver.
    /// Requires `completed_iterations == 0`, zero rake, no zero-sum safe subgame gadget, and either
    /// `DepthLimit::None` or a curve-capable tournament ValueNet (`supports_utility_curve() == true`).
    pub fn set_icm(&mut self, icm: IcmConfig) -> Result<(), String> {
        icm.validate()?;
        if self.completed_iterations > 0 {
            return Err(
                "cannot change ICM after CFR iterations have already been executed".into(),
            );
        }
        if self.rake.is_raked() {
            return Err("cannot combine tournament ICM with non-zero cash-game rake".into());
        }
        if self.has_leaf_nodes
            && !self
                .leaf_evaluator
                .as_ref()
                .is_some_and(|e| e.supports_utility_curve())
        {
            return Err(
                "exact ICM requires DepthLimit::None or a utility-curve-capable ValueNet (PDRVN015-Tourney)"
                    .into(),
            );
        }
        if self.safe_gadget.is_some() {
            return Err(
                "cannot combine non-zero-sum tournament ICM with zero-sum safe subgame gadgets (Bounded/Maxmargin); use street-anchored solving instead"
                    .into(),
            );
        }
        self.icm = Some(icm);
        self.rebuild_leaf_utility_curves();
        Ok(())
    }

    pub fn with_icm(mut self, icm: IcmConfig) -> Result<Self, String> {
        self.set_icm(icm)?;
        Ok(self)
    }

    pub fn icm(&self) -> Option<&IcmConfig> {
        self.icm.as_ref()
    }

    pub fn set_simultaneous_leaf_updates(&mut self, enabled: bool) {
        self.simultaneous_leaf_updates = enabled;
    }

    pub fn set_safe_subgame_constraint(
        &mut self,
        constraint: SafeSubgameConstraint,
    ) -> Result<(), String> {
        self.set_bounded_safe_subgame_constraint(constraint, 0.0)
    }

    /// Attach a Brown & Sandholm safe subgame constraint with a lower bound `min_enter_prob ∈ [0, 1]`
    /// on Villain's `Enter` probability (`p_enter ∈ [min_enter_prob, 1.0]`). Using `min_enter_prob > 0`
    /// (e.g. `0.75`) prevents approximate ValueNet noise from ever deleting Villain's nuts/bluffs
    /// while still boosting adversarial reach on combos where `v_enter > v_alt`.
    pub fn set_bounded_safe_subgame_constraint(
        &mut self,
        constraint: SafeSubgameConstraint,
        min_enter_prob: f32,
    ) -> Result<(), String> {
        if self.icm.is_some() {
            return Err(
                "safe subgame gadgets (Bounded/Maxmargin) assume zero-sum duality and cannot be combined with non-zero-sum tournament ICM; use street-anchored solving instead"
                    .into(),
            );
        }
        let expected_len = match constraint.constrained_player {
            Player::Oop => self.oop_combos.len(),
            Player::Ip => self.ip_combos.len(),
        };
        if constraint.alt_values.len() != expected_len {
            return Err(format!(
                "safe subgame alt_values length {} does not match {:?} combo count {}",
                constraint.alt_values.len(),
                constraint.constrained_player,
                expected_len
            ));
        }
        self.safe_gadget = Some(SafeGadgetState {
            constraint,
            kind: SafeGadgetKind::Bounded {
                min_enter_prob: min_enter_prob.clamp(0.0, 1.0),
                enter_regret: vec![0.0; expected_len],
                take_alt_regret: vec![0.0; expected_len],
                enter_strategy_sum: vec![0.0; expected_len],
                take_alt_strategy_sum: vec![0.0; expected_len],
            },
        });
        Ok(())
    }

    /// Attach an exact Moravcik et al. (AAAI 2016) Maxmargin safe subgame constraint.
    /// Eliminates `CFR-D` zero-enter-mass degeneracy on strictly dominated off-tree bets while
    /// maintaining exact zero-sum safety (`min_{sigma_H} max_j (u_enter_j - u_alt_j)`).
    pub fn set_maxmargin_safe_subgame_constraint(
        &mut self,
        constraint: SafeSubgameConstraint,
    ) -> Result<(), String> {
        if self.icm.is_some() {
            return Err(
                "safe subgame gadgets (Bounded/Maxmargin) assume zero-sum duality and cannot be combined with non-zero-sum tournament ICM; use street-anchored solving instead"
                    .into(),
            );
        }
        let (vil_combos, hero_combos, same_indices) = match constraint.constrained_player {
            Player::Oop => (
                &self.oop_combos,
                &self.ip_combos,
                &self.oop_same_ip_combo_indices,
            ),
            Player::Ip => (
                &self.ip_combos,
                &self.oop_combos,
                &self.ip_same_oop_combo_indices,
            ),
        };
        let expected_len = vil_combos.len();
        if constraint.alt_values.len() != expected_len {
            return Err(format!(
                "safe subgame alt_values length {} does not match {:?} combo count {}",
                constraint.alt_values.len(),
                constraint.constrained_player,
                expected_len
            ));
        }
        let root_board = &self.nodes[0].get().board;
        let hero_reach: Vec<f32> = hero_combos
            .iter()
            .map(|c| {
                if root_board.contains(c.first) || root_board.contains(c.second) {
                    0.0
                } else {
                    c.weight
                }
            })
            .collect();
        let hero_total_mass: f32 = hero_reach.iter().sum();
        if hero_total_mass <= 1e-12 {
            return self.set_bounded_safe_subgame_constraint(constraint, 0.0);
        }
        let mut hero_compat_mass = vec![0.0f32; expected_len];
        opponent_weights_for_fast_into(
            &hero_reach,
            same_indices,
            &live_combo_targets(vil_combos, root_board),
            &live_combo_targets(hero_combos, root_board),
            1.0,
            &mut hero_compat_mass,
        );
        let max_vil_w = vil_combos
            .iter()
            .filter(|c| !root_board.contains(c.first) && !root_board.contains(c.second))
            .map(|c| c.weight)
            .fold(0.0f32, f32::max);
        let min_vil_w = (max_vil_w * 1e-5).max(0.0);
        let min_m = hero_total_mass * 1e-4;
        let mut active_indices = Vec::new();
        let mut active_weights = Vec::new();
        let mut u_alt = vec![0.0f32; expected_len];
        for (j, cw) in vil_combos.iter().enumerate() {
            let mj = hero_compat_mass[j];
            if mj > min_m {
                u_alt[j] = constraint.alt_values[j] / mj;
                if !root_board.contains(cw.first)
                    && !root_board.contains(cw.second)
                    && cw.weight > min_vil_w
                {
                    active_indices.push(j);
                    active_weights.push(cw.weight);
                }
            }
        }
        if active_indices.is_empty() {
            return self.set_bounded_safe_subgame_constraint(constraint, 0.0);
        }
        let sum_w: f32 = active_weights.iter().sum();
        let prior_q: Vec<f32> = if sum_w > 1e-12 {
            active_weights.iter().map(|&w| w / sum_w).collect()
        } else {
            vec![1.0 / active_indices.len() as f32; active_indices.len()]
        };
        let n_act = active_indices.len();
        self.safe_gadget = Some(SafeGadgetState {
            constraint,
            kind: SafeGadgetKind::Maxmargin {
                hero_compat_mass,
                hero_total_mass,
                u_alt,
                active_indices,
                prior_q,
                regret: vec![0.0; n_act],
                strategy_sum: vec![0.0; n_act],
            },
        });
        Ok(())
    }

    pub fn oop_combos(&self) -> &[ComboWeight] {
        &self.oop_combos
    }

    pub fn tree(&self) -> &PublicTree {
        &self.tree
    }

    pub fn has_leaf_nodes(&self) -> bool {
        self.has_leaf_nodes
    }

    pub fn ip_combos(&self) -> &[ComboWeight] {
        &self.ip_combos
    }

    pub fn root_player(&self) -> Option<Player> {
        self.player_at_node(0)
    }

    pub fn player_at_node(&self, node_index: usize) -> Option<Player> {
        let public = self.tree.nodes.get(node_index)?;
        match &public.kind {
            PublicNodeKind::Decision { player, .. } => Some(*player),
            _ => None,
        }
    }

    pub fn root_actions(&self) -> &[ActionKind] {
        self.actions_at_node(0)
    }

    pub fn actions_at_node(&self, node_index: usize) -> &[ActionKind] {
        match self.tree.nodes.get(node_index).map(|node| &node.kind) {
            Some(PublicNodeKind::Decision { actions, .. }) => actions,
            _ => &[],
        }
    }

    pub fn child_at_node(&self, node_index: usize, action_index: usize) -> Option<usize> {
        let node = self.nodes.get(node_index)?.get();
        node.children.get(action_index).copied()
    }

    pub fn is_chance_node(&self, node_index: usize) -> bool {
        self.nodes
            .get(node_index)
            .is_some_and(|n| matches!(n.get().kind, NodeLocalKind::Chance))
    }

    pub fn root_strategy(&self) -> Result<NodeLocalStrategySnapshot, String> {
        self.strategy_at_node(0)
    }

    /// Reset regrets, strategy sums, completed iteration counter, and node locks so the same
    /// prebuilt tree + caches can be re-solved cleanly under a new Node-Lock or ICM curve.
    pub fn reset_for_nodelock(&mut self) {
        self.completed_iterations = 0;
        for cell in &mut self.nodes {
            let nd = cell.get_mut();
            nd.regrets.fill(0.0);
            nd.last_regret.fill(0.0);
            nd.strategy_sum.fill(0.0);
            nd.locked_strategy = None;
        }
    }

    /// Freeze a single decision node to a normalized action-major `[actions * acting_combos]` strategy.
    pub fn lock_node_strategy(
        &mut self,
        node_index: usize,
        mut action_major: Vec<f32>,
    ) -> Result<(), String> {
        let node = self
            .nodes
            .get_mut(node_index)
            .ok_or_else(|| format!("unknown node {node_index}"))?
            .get_mut();
        let NodeLocalKind::Decision { player, actions } = node.kind else {
            return Err(format!("node {node_index} is not a decision node"));
        };
        let combos = match player {
            Player::Oop => self.oop_combos.len(),
            Player::Ip => self.ip_combos.len(),
        };
        if action_major.len() != actions * combos {
            return Err(format!(
                "lock_node_strategy len mismatch at node {node_index}: got {}, expected {}",
                action_major.len(),
                actions * combos
            ));
        }
        // Normalize per combo so every locked distribution sums cleanly to 1.0.
        let unif = 1.0 / actions.max(1) as f32;
        for c in 0..combos {
            let mut sum = 0.0f32;
            for a in 0..actions {
                let v = action_major[a * combos + c].max(0.0);
                action_major[a * combos + c] = v;
                sum += v;
            }
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                for a in 0..actions {
                    action_major[a * combos + c] *= inv;
                }
            } else {
                for a in 0..actions {
                    action_major[a * combos + c] = unif;
                }
            }
        }
        node.strategy_sum.clone_from(&action_major);
        node.locked_strategy = Some(action_major);
        Ok(())
    }

    /// Extract normalized average strategies `(node_index, action_major)` for every decision node of `player`.
    pub fn extract_player_strategies(&self, player: Player) -> Vec<(usize, Vec<f32>)> {
        let mut out = Vec::new();
        for (nid, cell) in self.nodes.iter().enumerate() {
            let nd = cell.get();
            if let NodeLocalKind::Decision {
                player: p,
                actions,
            } = nd.kind
            {
                if p == player && actions > 1 {
                    if let Ok(snap) = self.strategy_at_node(nid) {
                        out.push((nid, snap.action_major));
                    }
                }
            }
        }
        out
    }

    /// Extract shifted strategies for every decision node of `player` (coherent overfold / loose-call /
    /// no-raise Villain lock).
    pub fn extract_player_strategies_shifted(
        &self,
        player: Player,
        fold_delta: f32,
        call_delta: f32,
        suppress_raises: bool,
    ) -> Vec<(usize, Vec<f32>)> {
        let mut out = Vec::new();
        for (nid, cell) in self.nodes.iter().enumerate() {
            let nd = cell.get();
            let NodeLocalKind::Decision {
                player: p,
                actions,
            } = nd.kind
            else {
                continue;
            };
            if p != player || actions <= 1 {
                continue;
            }
            let Ok(snap) = self.strategy_at_node(nid) else {
                continue;
            };
            let act_kinds = self.actions_at_node(nid);
            let combos = snap.combos;
            let mut probs = snap.action_major;
            let fold_idx = act_kinds.iter().position(|a| matches!(a, ActionKind::Fold));
            let call_idx = act_kinds.iter().position(|a| matches!(a, ActionKind::Call { .. }));
            let is_raise: Vec<bool> = act_kinds
                .iter()
                .map(|a| matches!(a, ActionKind::Raise { .. } | ActionKind::AllIn { .. }))
                .collect();
            let facing_bet = fold_idx.is_some();

            for c in 0..combos {
                let mut row = vec![0.0f32; actions];
                for a in 0..actions {
                    row[a] = probs[a * combos + c].max(0.0);
                }
                if suppress_raises && facing_bet {
                    let mut moved = 0.0f32;
                    for a in 0..actions {
                        if is_raise[a] {
                            moved += row[a];
                            row[a] = 0.0;
                        }
                    }
                    if moved > 0.0 {
                        if let Some(ci) = call_idx {
                            row[ci] += moved;
                        } else if let Some(fi) = fold_idx {
                            row[fi] += moved;
                        }
                    }
                }
                if let Some(fi) = fold_idx {
                    if fold_delta.abs() > 1e-6 {
                        let new_f = (row[fi] + fold_delta).clamp(0.0, 1.0);
                        let rem_old: f32 = row
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| i != fi)
                            .map(|(_, &v)| v)
                            .sum();
                        let rem_new = (1.0 - new_f).max(0.0);
                        row[fi] = new_f;
                        if rem_old > 1e-9 {
                            let scale = rem_new / rem_old;
                            for (i, v) in row.iter_mut().enumerate() {
                                if i != fi {
                                    *v *= scale;
                                }
                            }
                        } else if let Some(ci) = call_idx {
                            row[ci] = rem_new;
                        }
                    }
                }
                if let Some(ci) = call_idx {
                    if call_delta.abs() > 1e-6 {
                        let new_c = (row[ci] + call_delta).clamp(0.0, 1.0);
                        let rem_old: f32 = row
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| i != ci)
                            .map(|(_, &v)| v)
                            .sum();
                        let rem_new = (1.0 - new_c).max(0.0);
                        row[ci] = new_c;
                        if rem_old > 1e-9 {
                            let scale = rem_new / rem_old;
                            for (i, v) in row.iter_mut().enumerate() {
                                if i != ci {
                                    *v *= scale;
                                }
                            }
                        } else if let Some(fi) = fold_idx {
                            row[fi] = rem_new;
                        }
                    }
                }
                let s: f32 = row.iter().sum();
                if s > 1e-9 {
                    for a in 0..actions {
                        probs[a * combos + c] = row[a] / s;
                    }
                }
            }
            out.push((nid, probs));
        }
        out
    }

    /// Apply a batch of `(node_index, action_major)` node locks.
    pub fn apply_node_locks(&mut self, locks: &[(usize, Vec<f32>)]) -> Result<usize, String> {
        let mut applied = 0usize;
        for (nid, probs) in locks {
            self.lock_node_strategy(*nid, probs.clone())?;
            applied += 1;
        }
        Ok(applied)
    }

    pub fn clear_node_locks(&mut self) {
        for cell in &mut self.nodes {
            cell.get_mut().locked_strategy = None;
        }
    }

    /// Snapshot `(node_index, strategy_sum, regrets)` of all Flop-street decision nodes
    /// (used for zero-re-solve exact `NLockBR` evaluation against a solved 49x48 exact oracle).
    pub fn snapshot_flop_decision_nodes(&self) -> Vec<(usize, Vec<f32>, Vec<f32>)> {
        let mut out = Vec::new();
        for (nid, cell) in self.nodes.iter().enumerate() {
            let nd = cell.get();
            if nd.board.cards().len() == 3 && matches!(nd.kind, NodeLocalKind::Decision { .. }) {
                out.push((nid, nd.strategy_sum.clone(), nd.regrets.clone()));
            }
        }
        out
    }

    /// Restore Flop-street decision node buffers previously saved by [`Self::snapshot_flop_decision_nodes`].
    pub fn restore_flop_decision_nodes(&mut self, saved: &[(usize, Vec<f32>, Vec<f32>)]) {
        for (nid, ss, reg) in saved {
            if let Some(cell) = self.nodes.get_mut(*nid) {
                let nd = cell.get_mut();
                nd.strategy_sum.clone_from(ss);
                nd.regrets.clone_from(reg);
            }
        }
    }

    /// Overwrite all Flop-street decision nodes (for `target_player`, or both players if `None`)
    /// with the exact normalized average strategy from `other` (e.g., a depth-limited `BeforeChance(Flop)`
    /// ValueNet solver built from the same root `PublicState` and `ActionAbstraction`), enabling
    /// exact non-circular multi-node `NLockBR` inside the full 49x48 exact tree!
    pub fn overwrite_flop_strategy_from(
        &mut self,
        other: &Self,
        target_player: Option<Player>,
    ) -> Result<usize, String> {
        let mut stack = vec![(0usize, 0usize)];
        let mut copied = 0usize;
        while let Some((o_nid, a_nid)) = stack.pop() {
            let (o_kind, o_board_len, o_children) = {
                let nd = self.nodes[o_nid].get();
                (nd.kind, nd.board.cards().len(), nd.children.clone())
            };
            let (a_kind, a_board_len, a_children) = {
                let nd = other.nodes[a_nid].get();
                (nd.kind, nd.board.cards().len(), nd.children.clone())
            };
            if o_board_len != 3 || a_board_len != 3 {
                continue;
            }
            if let (
                NodeLocalKind::Decision {
                    player: o_pl,
                    actions: o_acts,
                },
                NodeLocalKind::Decision {
                    player: a_pl,
                    actions: a_acts,
                },
            ) = (o_kind, a_kind)
            {
                if o_pl != a_pl || o_acts != a_acts {
                    return Err(format!(
                        "Flop tree mismatch at ({o_nid}, {a_nid}): ({o_pl:?},{o_acts}) vs ({a_pl:?},{a_acts})"
                    ));
                }
                if target_player.is_none() || target_player == Some(o_pl) {
                    let snap = other.strategy_at_node(a_nid)?;
                    let nd = self.nodes[o_nid].get_mut();
                    if nd.strategy_sum.len() != snap.action_major.len() {
                        return Err(format!(
                            "strategy_sum len mismatch at node {o_nid}: {} vs {}",
                            nd.strategy_sum.len(),
                            snap.action_major.len()
                        ));
                    }
                    nd.strategy_sum.copy_from_slice(&snap.action_major);
                    nd.regrets.fill(0.0);
                    copied += 1;
                }
                for (&oc, &ac) in o_children.iter().zip(a_children.iter()) {
                    stack.push((oc, ac));
                }
            }
        }
        Ok(copied)
    }

    /// Embed a pruned/asymmetric `hero` Flop strategy from `other` (which may have fewer Hero
    /// bet/donk/raise branches than `self`) into a richer reference tree `self` (e.g. a 6-size
    /// 49x48 Full-Tree Rich Oracle) for exact non-circular minimax / NLockBR evaluation.
    ///
    /// - At `hero` Flop decision nodes: every `other` Hero action maps to its exact matching
    ///   action in `self` (or nearest compatible same-kind action if sizes differ slightly);
    ///   any `self` Hero branch NOT present in `other` receives exact `0.0` probability!
    /// - At opponent Flop decision nodes: opponent strategies are left untouched and every
    ///   opponent branch in `self` recurses into the exact (or nearest same-kind) opponent
    ///   branch in `other` so Hero's defense is evaluated across ALL Rich-Oracle villain attacks.
    pub fn overwrite_flop_strategy_embedded_from(
        &mut self,
        other: &Self,
        hero: Player,
    ) -> Result<usize, String> {
        fn match_action_index(needle: ActionKind, haystack: &[ActionKind]) -> Option<usize> {
            if let Some(idx) = haystack.iter().position(|&a| a == needle) {
                return Some(idx);
            }
            let amount_of = |a: ActionKind| -> Option<(u8, f32)> {
                match a {
                    ActionKind::Fold => Some((0, 0.0)),
                    ActionKind::Check => Some((1, 0.0)),
                    ActionKind::Call { amount } => Some((2, amount as f32)),
                    ActionKind::Bet { amount } => Some((3, amount as f32)),
                    ActionKind::Raise { to } => Some((4, to as f32)),
                    ActionKind::AllIn { to } => Some((4, to as f32)),
                }
            };
            let (nk, na) = amount_of(needle)?;
            let mut best: Option<(usize, f32)> = None;
            for (i, &cand) in haystack.iter().enumerate() {
                let Some((ck, ca)) = amount_of(cand) else {
                    continue;
                };
                // Allow Bet <-> AllIn and Raise <-> AllIn fallback when stack commits
                let compat = ck == nk
                    || (nk == 3 && matches!(cand, ActionKind::AllIn { .. }))
                    || (matches!(needle, ActionKind::AllIn { .. }) && (ck == 3 || ck == 4));
                if !compat {
                    continue;
                }
                let diff = if na > 0.0 && ca > 0.0 {
                    (ca / na).ln().abs()
                } else {
                    (ca - na).abs()
                };
                if best.map_or(true, |(_, bd)| diff < bd) {
                    best = Some((i, diff));
                }
            }
            if let Some((i, _)) = best {
                return Some(i);
            }
            // If `other` had a Raise/3-Bet at a raise-capped Oracle node `[Fold, Call]`,
            // map that aggressive continuation onto `Call` (NEVER drop it or turn it into Fold!).
            if nk == 4 {
                if let Some(ci) = haystack.iter().position(|a| matches!(a, ActionKind::Call { .. })) {
                    return Some(ci);
                }
            }
            // If `other` had a Bet at a Check-only node, fall back to Check.
            if nk == 3 {
                if let Some(ki) = haystack.iter().position(|a| matches!(a, ActionKind::Check)) {
                    return Some(ki);
                }
            }
            None
        }

        let mut stack = vec![(0usize, 0usize)];
        let mut copied = 0usize;
        while let Some((o_nid, a_nid)) = stack.pop() {
            let (o_kind, o_board_len, o_children) = {
                let nd = self.nodes[o_nid].get();
                (nd.kind, nd.board.cards().len(), nd.children.clone())
            };
            let o_actions = self.actions_at_node(o_nid).to_vec();
            let (a_kind, a_board_len, a_children) = {
                let nd = other.nodes[a_nid].get();
                (nd.kind, nd.board.cards().len(), nd.children.clone())
            };
            let a_actions = other.actions_at_node(a_nid).to_vec();
            if o_board_len != 3 || a_board_len != 3 {
                continue;
            }
            if let (
                NodeLocalKind::Decision {
                    player: o_pl,
                    actions: o_n_acts,
                },
                NodeLocalKind::Decision {
                    player: a_pl,
                    actions: a_n_acts,
                },
            ) = (o_kind, a_kind)
            {
                if o_pl != a_pl {
                    return Err(format!(
                        "Flop embedded player mismatch at ({o_nid}, {a_nid}): {o_pl:?} vs {a_pl:?}"
                    ));
                }
                if o_pl == hero {
                    let snap = other.strategy_at_node(a_nid)?;
                    let n_combos = snap.action_major.len() / a_n_acts.max(1);
                    let mut embedded = vec![0.0f32; o_n_acts * n_combos];
                    let mut matched_pairs = Vec::with_capacity(a_n_acts);
                    for (ai, &a_act) in a_actions.iter().enumerate() {
                        if let Some(oi) = match_action_index(a_act, &o_actions) {
                            let src = &snap.action_major[ai * n_combos..(ai + 1) * n_combos];
                            let dst = &mut embedded[oi * n_combos..(oi + 1) * n_combos];
                            for c in 0..n_combos {
                                dst[c] += src[c];
                            }
                            matched_pairs.push((o_children[oi], a_children[ai]));
                        }
                    }
                    // Guard against any combo ending up all-zero; prefer Check/Call over Fold!
                    let safe_fallback = o_actions
                        .iter()
                        .position(|a| matches!(a, ActionKind::Check | ActionKind::Call { .. }))
                        .unwrap_or(0);
                    for c in 0..n_combos {
                        let mut s = 0.0f32;
                        for oi in 0..o_n_acts {
                            s += embedded[oi * n_combos + c];
                        }
                        if s <= 1e-12 && o_n_acts > 0 {
                            embedded[safe_fallback * n_combos + c] = 1.0;
                        }
                    }
                    let nd = self.nodes[o_nid].get_mut();
                    if nd.strategy_sum.len() != embedded.len() {
                        return Err(format!(
                            "embedded strategy_sum len mismatch at node {o_nid}: {} vs {}",
                            nd.strategy_sum.len(),
                            embedded.len()
                        ));
                    }
                    nd.strategy_sum.copy_from_slice(&embedded);
                    nd.regrets.fill(0.0);
                    copied += 1;
                    for pair in matched_pairs {
                        stack.push(pair);
                    }
                } else {
                    for (oi, &o_act) in o_actions.iter().enumerate() {
                        if let Some(ai) = match_action_index(o_act, &a_actions) {
                            stack.push((o_children[oi], a_children[ai]));
                        }
                    }
                }
            }
        }
        Ok(copied)
    }

    /// Extract every root-street decision node's `(public_action_path -> actions)` mapping for
    /// building exact zero-rounding Union Continuum Reference Trees `Gamma_ref U A(sigma)`.
    pub fn extract_all_decision_paths_and_actions(
        &self,
    ) -> std::collections::HashMap<Vec<ActionKind>, Vec<ActionKind>> {
        let root_street = self.tree.nodes[0].state.street;
        let paths = self.tree.public_action_paths();
        let mut out = std::collections::HashMap::new();
        for (nid, pnode) in self.tree.nodes.iter().enumerate() {
            if pnode.state.street != root_street {
                continue;
            }
            if let PublicNodeKind::Decision { actions, .. } = &pnode.kind {
                out.insert(paths[nid].clone(), actions.clone());
            }
        }
        out
    }

    /// Compute exact un-centered profile counterfactual values `(oop_reach, ip_reach, oop_cfv, ip_cfv)`
    /// at `node_index` (valid for ChipEV, ICM, and Capped Rake without zero-sum distortion).
    pub fn raw_profile_cfv_at_node(
        &self,
        node_index: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let (oop_reach, ip_reach) = self.profile_reach_at_node(node_index)?;
        let mut scratch = NodeLocalScratch::new(self);
        let mut oop_cfv = vec![0.0f32; self.oop_combos.len()];
        let mut ip_cfv = vec![0.0f32; self.ip_combos.len()];
        self.evaluate_side_into(
            node_index,
            Player::Oop,
            &oop_reach,
            &ip_reach,
            NodeLocalEvaluationMode::Profile,
            &mut oop_cfv,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        self.evaluate_side_into(
            node_index,
            Player::Ip,
            &ip_reach,
            &oop_reach,
            NodeLocalEvaluationMode::Profile,
            &mut ip_cfv,
            &mut scratch,
        )?;
        Ok((oop_reach, ip_reach, oop_cfv, ip_cfv))
    }

    /// Compute exact un-centered profile counterfactual values `(oop_reach, ip_reach, actor_cfv)`
    /// for ONLY the acting player at `node_index` (2x faster than `raw_profile_cfv_at_node`).
    pub fn raw_actor_profile_cfv_at_node(
        &self,
        node_index: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let player = match self.tree.nodes[node_index].kind {
            PublicNodeKind::Decision { player, .. } => player,
            _ => return Err(format!("node {node_index} is not a decision node")),
        };
        let (oop_reach, ip_reach) = self.profile_reach_at_node(node_index)?;
        let mut scratch = NodeLocalScratch::new(self);
        let (my_reach, opp_reach, len) = match player {
            Player::Oop => (&oop_reach, &ip_reach, self.oop_combos.len()),
            Player::Ip => (&ip_reach, &oop_reach, self.ip_combos.len()),
        };
        let mut cfv = vec![0.0f32; len];
        self.evaluate_side_into(
            node_index,
            player,
            my_reach,
            opp_reach,
            NodeLocalEvaluationMode::Profile,
            &mut cfv,
            &mut scratch,
        )?;
        Ok((oop_reach, ip_reach, cfv))
    }

    /// Compute reach-weighted average action frequencies at `node_index` (sums to 1.0).
    pub fn action_frequencies_at_node(&self, node_index: usize) -> Result<Vec<f32>, String> {
        let snap = self.strategy_at_node(node_index)?;
        let (oop_r, ip_r) = self.profile_reach_at_node(node_index)?;
        let reach = match snap.player {
            Player::Oop => &oop_r,
            Player::Ip => &ip_r,
        };
        let n_acts = snap.actions;
        let n_c = reach.len();
        let mut freqs = vec![0.0f32; n_acts];
        let mut tot = 0.0f32;
        for c in 0..n_c {
            let r = reach[c];
            if r <= 0.0 {
                continue;
            }
            tot += r;
            for a in 0..n_acts {
                freqs[a] += r * snap.action_major[a * n_c + c];
            }
        }
        if tot > 1e-12 {
            for f in &mut freqs {
                *f /= tot;
            }
        }
        Ok(freqs)
    }

    /// Embed BOTH players' average strategies from `other` into `self` (a Union Continuum
    /// Reference Tree `Gamma_ref U A(other)` on the same root street) with:
    /// - Exact zero-rounding mapping for all on-tree actions present in `other`;
    /// - Exact `0.0` mass on unused reference actions;
    /// - Fair log-space (`xi = ln(1 + b/P)`) linear defense interpolation for unseen off-tree
    ///   opponent bet/raise sizes in `Gamma_ref \ A(other)`.
    /// After calling this, `self.exploitability(1)` yields exact non-circular `E_ref` (zero-sum)
    /// and `NashConv_ref` (ICM / Capped Rake).
    pub fn embed_joint_profile_into_continuum_ref(&mut self, other: &Self) -> Result<usize, String> {
        self.embed_player_profile_into_continuum_ref(other, None)
    }

    /// Embed either both players (`only_player = None`) or a single player's live strategy
    /// (`only_player = Some(Player::Oop | Player::Ip)`) from `other` into this Continuum Reference
    /// solver, enabling exact zero-artifact evaluation of Mode B Asymmetric Minimax Game-Plans
    /// `(T_OOP*, T_V^det)` and `(T_V^det, T_IP*)`!
    pub fn embed_player_profile_into_continuum_ref(
        &mut self,
        other: &Self,
        only_player: Option<Player>,
    ) -> Result<usize, String> {
        fn action_amt(a: ActionKind) -> Option<(u8, f32)> {
            match a {
                ActionKind::Fold => Some((0, 0.0)),
                ActionKind::Check => Some((1, 0.0)),
                ActionKind::Call { amount } => Some((2, amount as f32)),
                ActionKind::Bet { amount } => Some((3, amount as f32)),
                ActionKind::Raise { to } => Some((4, to as f32)),
                ActionKind::AllIn { to } => Some((4, to as f32)),
            }
        }
        fn map_act(needle: ActionKind, haystack: &[ActionKind]) -> Option<usize> {
            if let Some(i) = haystack.iter().position(|&a| a == needle) {
                return Some(i);
            }
            let (nk, na) = action_amt(needle)?;
            let mut best: Option<(usize, f32)> = None;
            for (i, &cand) in haystack.iter().enumerate() {
                let Some((ck, ca)) = action_amt(cand) else {
                    continue;
                };
                let compat = ck == nk
                    || (nk == 3 && matches!(cand, ActionKind::AllIn { .. }))
                    || (matches!(needle, ActionKind::AllIn { .. }) && (ck == 3 || ck == 4));
                if !compat {
                    continue;
                }
                let diff = if na > 0.0 && ca > 0.0 {
                    (ca / na).ln().abs()
                } else {
                    (ca - na).abs()
                };
                if best.map_or(true, |(_, bd)| diff < bd) {
                    best = Some((i, diff));
                }
            }
            if let Some((i, _)) = best {
                return Some(i);
            }
            if nk == 4 {
                if let Some(ci) = haystack
                    .iter()
                    .position(|a| matches!(a, ActionKind::Call { .. }))
                {
                    return Some(ci);
                }
            }
            if nk == 3 {
                if let Some(ki) = haystack.iter().position(|a| matches!(a, ActionKind::Check)) {
                    return Some(ki);
                }
            }
            None
        }
        fn bracket_aggressive(
            target: ActionKind,
            other_acts: &[ActionKind],
            pot: f32,
        ) -> Option<(usize, usize, f32)> {
            let (tk, ta) = action_amt(target)?;
            if tk < 3 {
                return None;
            }
            let xi_t = (1.0 + ta / pot.max(1.0)).ln();
            let mut aggs: Vec<(usize, f32)> = Vec::new();
            for (i, &a) in other_acts.iter().enumerate() {
                if let Some((ck, ca)) = action_amt(a) {
                    let compat = ck == tk
                        || (tk == 3 && matches!(a, ActionKind::AllIn { .. }))
                        || (matches!(target, ActionKind::AllIn { .. }) && (ck == 3 || ck == 4));
                    if compat {
                        aggs.push((i, (1.0 + ca / pot.max(1.0)).ln()));
                    }
                }
            }
            if aggs.is_empty() {
                return None;
            }
            aggs.sort_by(|a, b| a.1.total_cmp(&b.1));
            if xi_t <= aggs[0].1 {
                return Some((aggs[0].0, aggs[0].0, 0.0));
            }
            let last = aggs.len() - 1;
            if xi_t >= aggs[last].1 {
                return Some((aggs[last].0, aggs[last].0, 0.0));
            }
            for w in aggs.windows(2) {
                if xi_t >= w[0].1 && xi_t <= w[1].1 {
                    let span = (w[1].1 - w[0].1).max(1e-6);
                    let alpha = ((xi_t - w[0].1) / span).clamp(0.0, 1.0);
                    return Some((w[0].0, w[1].0, alpha));
                }
            }
            Some((aggs[last].0, aggs[last].0, 0.0))
        }
        fn write_embedded_node(
            dst_solver: &mut NodeLocalCfrSolver,
            o_nid: usize,
            other: &NodeLocalCfrSolver,
            a_lo: usize,
            a_hi: usize,
            w_hi: f32,
            only_player: Option<Player>,
        ) -> Result<bool, String> {
            let (o_kind, o_actions) = {
                let nd = dst_solver.nodes[o_nid].get();
                (nd.kind, dst_solver.actions_at_node(o_nid).to_vec())
            };
            let NodeLocalKind::Decision {
                player: o_pl,
                actions: o_n_acts,
            } = o_kind
            else {
                return Ok(false);
            };
            if let Some(want_pl) = only_player {
                if o_pl != want_pl {
                    return Ok(true);
                }
            }
            let lo_kind = other.nodes[a_lo].get().kind;
            let NodeLocalKind::Decision {
                player: lo_pl,
                actions: lo_n_acts,
            } = lo_kind
            else {
                return Ok(false);
            };
            if o_pl != lo_pl {
                return Ok(false);
            }
            let snap_lo = other.strategy_at_node(a_lo)?;
            let lo_acts = other.actions_at_node(a_lo);
            let n_combos = snap_lo.action_major.len() / lo_n_acts.max(1);
            let mut embedded = vec![0.0f32; o_n_acts * n_combos];

            let use_interp = a_lo != a_hi
                && w_hi > 1e-6
                && matches!(
                    other.nodes[a_hi].get().kind,
                    NodeLocalKind::Decision { player: hp, .. } if hp == o_pl
                );
            let w_lo = if use_interp { 1.0 - w_hi } else { 1.0 };
            for (ai, &a_act) in lo_acts.iter().enumerate() {
                if let Some(oi) = map_act(a_act, &o_actions) {
                    let src = &snap_lo.action_major[ai * n_combos..(ai + 1) * n_combos];
                    let dst = &mut embedded[oi * n_combos..(oi + 1) * n_combos];
                    for c in 0..n_combos {
                        dst[c] += w_lo * src[c];
                    }
                }
            }
            if use_interp {
                let snap_hi = other.strategy_at_node(a_hi)?;
                let hi_acts = other.actions_at_node(a_hi);
                for (ai, &a_act) in hi_acts.iter().enumerate() {
                    if let Some(oi) = map_act(a_act, &o_actions) {
                        let src = &snap_hi.action_major[ai * n_combos..(ai + 1) * n_combos];
                        let dst = &mut embedded[oi * n_combos..(oi + 1) * n_combos];
                        for c in 0..n_combos {
                            dst[c] += w_hi * src[c];
                        }
                    }
                }
            }
            let safe_fb = o_actions
                .iter()
                .position(|a| matches!(a, ActionKind::Check | ActionKind::Call { .. }))
                .unwrap_or(0);
            // Carbon Red-Team MDF-ratio lower extrapolation: when `o_nid` faces a strictly smaller
            // bet fraction than `other`'s clamped lower boundary `a_lo` (`a_lo == a_hi`), scale down
            // `Fold` probability by `(f_o/(1+f_o)) / (f_lo/(1+f_lo))` and shift freed mass to `Call`
            // so `b -> 0 => p_fold -> 0` (eliminating flat-clamp lower-edge bias!).
            if a_lo == a_hi {
                if let (Some(fold_oi), Some(call_oi)) = (
                    o_actions.iter().position(|a| matches!(a, ActionKind::Fold)),
                    o_actions
                        .iter()
                        .position(|a| matches!(a, ActionKind::Call { .. })),
                ) {
                    let o_nd = dst_solver.nodes[o_nid].get();
                    let lo_nd = other.nodes[a_lo].get();
                    let o_tc = o_nd.oop_total_commit.abs_diff(o_nd.ip_total_commit);
                    let lo_tc = lo_nd.oop_total_commit.abs_diff(lo_nd.ip_total_commit);
                    let o_base = o_nd.pot.saturating_sub(o_tc).max(1) as f32;
                    let lo_base = lo_nd.pot.saturating_sub(lo_tc).max(1) as f32;
                    let f_o = o_tc as f32 / o_base;
                    let f_lo = lo_tc as f32 / lo_base;
                    if f_o > 0.0 && f_lo > 0.0 && f_o < f_lo * 0.999 {
                        let mdf_o = f_o / (1.0 + f_o);
                        let mdf_lo = f_lo / (1.0 + f_lo);
                        let scale = (mdf_o / mdf_lo).clamp(0.0, 1.0);
                        for c in 0..n_combos {
                            let pf = embedded[fold_oi * n_combos + c];
                            let new_pf = pf * scale;
                            embedded[fold_oi * n_combos + c] = new_pf;
                            embedded[call_oi * n_combos + c] += pf - new_pf;
                        }
                    }
                }
            }
            for c in 0..n_combos {
                let mut s = 0.0f32;
                for oi in 0..o_n_acts {
                    s += embedded[oi * n_combos + c];
                }
                if s > 1e-12 {
                    let inv = 1.0 / s;
                    for oi in 0..o_n_acts {
                        embedded[oi * n_combos + c] *= inv;
                    }
                } else if o_n_acts > 0 {
                    embedded[safe_fb * n_combos + c] = 1.0;
                }
            }
            let nd = dst_solver.nodes[o_nid].get_mut();
            if nd.strategy_sum.len() != embedded.len() {
                return Err(format!(
                    "continuum embed len mismatch at node {o_nid}: {} vs {}",
                    nd.strategy_sum.len(),
                    embedded.len()
                ));
            }
            nd.strategy_sum.copy_from_slice(&embedded);
            nd.regrets.fill(0.0);
            Ok(true)
        }

        // Pre-index all Decision nodes in `other` by `(street, player, is_facing_bet)` with their
        // `(board_cards, log_bet_to_pot)` so multi-street Turn->River trees NEVER mix Turn and
        // River fallback nodes, and 100% of Decision nodes in `self` are cleanly populated!
        let street_idx_of = |s: crate::tree::Street| -> usize {
            match s {
                crate::tree::Street::Flop => 0,
                crate::tree::Street::Turn => 1,
                crate::tree::Street::River => 2,
            }
        };
        let mut fallback_nodes: [[[Vec<(usize, f32, u64)>; 2]; 2]; 3] = Default::default();
        let board_sig = |b: &Board| -> u64 {
            let mut h = 0u64;
            for &c in b.cards() {
                h |= 1u64 << c.index();
            }
            h
        };
        for nid in 0..other.nodes.len() {
            let nd = other.nodes[nid].get();
            if let NodeLocalKind::Decision { player, .. } = nd.kind {
                let acts = other.actions_at_node(nid);
                let is_facing = acts.iter().any(|a| matches!(a, ActionKind::Fold));
                let s_idx = street_idx_of(other.tree.nodes[nid].state.street);
                let p_idx = match player {
                    Player::Oop => 0,
                    Player::Ip => 1,
                };
                let to_call = nd.oop_total_commit.abs_diff(nd.ip_total_commit);
                let base_pot = nd.pot.saturating_sub(to_call).max(1) as f32;
                let xi = (1.0 + to_call as f32 / base_pot).ln();
                fallback_nodes[s_idx][p_idx][is_facing as usize].push((
                    nid,
                    xi,
                    board_sig(&nd.board),
                ));
            }
        }
        let closest_fallback =
            |dst: &NodeLocalCfrSolver, o_child: usize| -> Option<(usize, usize, f32)> {
                let nd = dst.nodes[o_child].get();
                let NodeLocalKind::Decision { player, .. } = nd.kind else {
                    return None;
                };
                let acts = dst.actions_at_node(o_child);
                let is_facing = acts.iter().any(|a| matches!(a, ActionKind::Fold));
                let s_idx = street_idx_of(dst.tree.nodes[o_child].state.street);
                let p_idx = match player {
                    Player::Oop => 0,
                    Player::Ip => 1,
                };
                let pool = &fallback_nodes[s_idx][p_idx][is_facing as usize];
                if pool.is_empty() {
                    return None;
                }
                let want_sig = board_sig(&nd.board);
                let has_same_board = pool.iter().any(|&(_, _, sig)| sig == want_sig);
                let to_call = nd.oop_total_commit.abs_diff(nd.ip_total_commit);
                let base_pot = nd.pot.saturating_sub(to_call).max(1) as f32;
                let xi = (1.0 + to_call as f32 / base_pot).ln();
                let mut best_lo: Option<(usize, f32)> = None;
                let mut best_hi: Option<(usize, f32)> = None;
                for &(nid, nxi, sig) in pool {
                    if has_same_board && sig != want_sig {
                        continue;
                    }
                    if nxi <= xi && best_lo.map_or(true, |(_, bx)| nxi > bx) {
                        best_lo = Some((nid, nxi));
                    }
                    if nxi >= xi && best_hi.map_or(true, |(_, bx)| nxi < bx) {
                        best_hi = Some((nid, nxi));
                    }
                }
                match (best_lo, best_hi) {
                    (Some((lo, xlo)), Some((hi, xhi))) if lo != hi && (xhi - xlo) > 1e-6 => {
                        Some((lo, hi, ((xi - xlo) / (xhi - xlo)).clamp(0.0, 1.0)))
                    }
                    (Some((lo, _)), _) => Some((lo, lo, 0.0)),
                    (None, Some((hi, _))) => Some((hi, hi, 0.0)),
                    (None, None) => None,
                }
            };

        // Stack items: (o_nid, a_lo, a_hi, w_hi)
        let mut stack = vec![(0usize, 0usize, 0usize, 0.0f32)];
        let mut copied = 0usize;
        while let Some((o_nid, a_lo, a_hi, w_hi)) = stack.pop() {
            let (o_pot, o_children) = {
                let nd = self.nodes[o_nid].get();
                (nd.pot as f32, nd.children.clone())
            };
            let o_actions = self.actions_at_node(o_nid).to_vec();
            if !write_embedded_node(self, o_nid, other, a_lo, a_hi, w_hi, only_player)? {
                continue;
            }
            copied += 1;
            // Choose primary template node in `other` for descending children; try both `a_pri`
            // and `a_sec` before falling back to `closest_fallback` so 100% of Decision nodes
            // across ALL streets (including across `Chance` nodes!) are cleanly populated!
            let (a_pri, a_sec) = if w_hi >= 0.5 && a_hi != a_lo {
                (a_hi, a_lo)
            } else {
                (a_lo, a_hi)
            };
            let find_child_in =
                |parent_a: usize, o_act: ActionKind, want_pl: Player| -> Option<(usize, usize, f32)> {
                    let a_children = &other.nodes[parent_a].get().children;
                    let a_actions = other.actions_at_node(parent_a);
                    let is_dec = |nid: usize| {
                        matches!(
                            other.nodes[nid].get().kind,
                            NodeLocalKind::Decision { player, .. } if player == want_pl
                        )
                    };
                    if let Some(exact_ai) = a_actions.iter().position(|&a| a == o_act) {
                        let c = a_children[exact_ai];
                        if is_dec(c) {
                            return Some((c, c, 0.0));
                        }
                    }
                    if let Some((lo_i, hi_i, alpha)) = bracket_aggressive(o_act, a_actions, o_pot) {
                        let clo = a_children[lo_i];
                        let chi = a_children[hi_i];
                        match (is_dec(clo), is_dec(chi)) {
                            (true, true) => return Some((clo, chi, alpha)),
                            (true, false) => return Some((clo, clo, 0.0)),
                            (false, true) => return Some((chi, chi, 0.0)),
                            (false, false) => {}
                        }
                    }
                    if let Some(near_i) = map_act(o_act, a_actions) {
                        let c = a_children[near_i];
                        if is_dec(c) {
                            return Some((c, c, 0.0));
                        }
                    }
                    None
                };
            let find_chance_child_in = |parent_a: usize, o_act: ActionKind| -> Option<usize> {
                let a_children = &other.nodes[parent_a].get().children;
                let a_actions = other.actions_at_node(parent_a);
                let target_kind = match o_act {
                    ActionKind::Check => 1u8,
                    ActionKind::Call { .. } => 2u8,
                    _ => 0u8,
                };
                if let Some(ai) = a_actions.iter().position(|&a| {
                    matches!(
                        (target_kind, a),
                        (1, ActionKind::Check) | (2, ActionKind::Call { .. })
                    )
                }) {
                    let c = a_children[ai];
                    if matches!(other.nodes[c].get().kind, NodeLocalKind::Chance) {
                        return Some(c);
                    }
                }
                None
            };
            for (oi, &o_act) in o_actions.iter().enumerate() {
                let o_child = o_children[oi];
                match self.nodes[o_child].get().kind {
                    NodeLocalKind::Decision { player: want_pl, .. } => {
                        if let Some((clo, chi, alpha)) = find_child_in(a_pri, o_act, want_pl)
                            .or_else(|| {
                                if a_sec != a_pri {
                                    find_child_in(a_sec, o_act, want_pl)
                                } else {
                                    None
                                }
                            })
                            .or_else(|| closest_fallback(self, o_child))
                        {
                            stack.push((o_child, clo, chi, alpha));
                        }
                    }
                    NodeLocalKind::Chance => {
                        // Traverse across Chance (e.g. Turn -> 44 isomorphic Rivers), preserving
                        // `(lo, hi, w_hi)` interpolation for off-tree Turn bet pots!
                        let ch_lo = find_chance_child_in(a_lo, o_act);
                        let ch_hi = if a_hi != a_lo {
                            find_chance_child_in(a_hi, o_act)
                        } else {
                            ch_lo
                        };
                        let o_ch_children = self.nodes[o_child].get().children.clone();
                        for (ci, &o_next) in o_ch_children.iter().enumerate() {
                            if !matches!(
                                self.nodes[o_next].get().kind,
                                NodeLocalKind::Decision { .. }
                            ) {
                                continue;
                            }
                            let c_lo = ch_lo
                                .and_then(|ch| other.nodes[ch].get().children.get(ci).copied())
                                .filter(|&n| {
                                    matches!(
                                        other.nodes[n].get().kind,
                                        NodeLocalKind::Decision { .. }
                                    )
                                });
                            let c_hi = ch_hi
                                .and_then(|ch| other.nodes[ch].get().children.get(ci).copied())
                                .filter(|&n| {
                                    matches!(
                                        other.nodes[n].get().kind,
                                        NodeLocalKind::Decision { .. }
                                    )
                                });
                            match (c_lo, c_hi) {
                                (Some(lo), Some(hi)) => {
                                    let alpha = if lo == hi { 0.0 } else { w_hi };
                                    stack.push((o_next, lo, hi, alpha));
                                }
                                (Some(lo), None) => stack.push((o_next, lo, lo, 0.0)),
                                (None, Some(hi)) => stack.push((o_next, hi, hi, 0.0)),
                                (None, None) => {
                                    if let Some((lo, hi, alpha)) = closest_fallback(self, o_next) {
                                        stack.push((o_next, lo, hi, alpha));
                                    }
                                }
                            }
                        }
                    }
                    NodeLocalKind::Terminal { .. } => {}
                }
            }
        }
        Ok(copied)
    }

    pub fn strategy_at_node(&self, node_index: usize) -> Result<NodeLocalStrategySnapshot, String> {
        let node = self
            .nodes
            .get(node_index)
            .ok_or_else(|| format!("solver has no node {node_index}"))?
            .get();
        let NodeLocalKind::Decision { player, actions } = node.kind else {
            return Err(format!("node {node_index} is not a decision node"));
        };
        let combos = match player {
            Player::Oop => self.oop_combos.len(),
            Player::Ip => self.ip_combos.len(),
        };
        let mut action_major = Vec::new();
        if actions == 1 {
            action_major.resize(combos, 1.0);
        } else {
            let mut denominators = Vec::new();
            average_strategies_action_major_into(
                &node.strategy_sum,
                combos,
                actions,
                &mut action_major,
                &mut denominators,
            );
            // Subgame-perfect zero-reach guard:
            // Only fall back to instantaneous `reg_strat` when `strategy_sum` is literally zero
            // (`denominators[c] <= 1e-12`). Using `reg_strat` for `own_r < 0.01 * root_w` caused
            // catastrophic 0% <-> 100% last-iterate CFR+ oscillation on River raises (calling 4.5x
            // raises with Ace-high or 4th pair!), whereas `eff_r = own_reach.max(1e-6 * root_w)`
            // below accumulates a smooth, converged DCFR+ time-average for every combo!
            if node.regrets.len() == combos * actions {
                let any_zero = denominators.iter().any(|&d| d <= 1e-12);
                if any_zero {
                    let mut reg_strat = Vec::new();
                    let mut reg_denoms = Vec::new();
                    current_strategies_action_major_into(
                        &node.regrets,
                        combos,
                        actions,
                        &mut reg_strat,
                        &mut reg_denoms,
                    );
                    for c in 0..combos {
                        if denominators[c] <= 1e-12 && reg_denoms[c] > 1e-12 {
                            for a in 0..actions {
                                action_major[a * combos + c] = reg_strat[a * combos + c];
                            }
                        }
                    }
                }
            }
        }
        Ok(NodeLocalStrategySnapshot {
            player,
            combos,
            actions,
            action_major,
        })
    }

    pub fn summary(&self) -> NodeLocalCfrSummary {
        let mut board_cards = 0usize;
        let mut public_nodes = 0usize;
        for node in &self.nodes {
            let node = node.get();
            board_cards += node.board.cards().len();
            public_nodes = public_nodes.wrapping_add(node.public_node);
        }
        std::hint::black_box((board_cards, public_nodes));
        NodeLocalCfrSummary {
            iterations: self.completed_iterations,
            states: self.nodes.len(),
            decision_states: self.decision_states,
            action_slots: self.action_slots,
            terminal_evals: 0,
            elapsed_ms: 0.0,
            oop_update_pass_value: 0.0,
            ip_update_pass_value: 0.0,
            storage_gib: self.storage_gib(),
            scratch_allocations: self.profile.scratch_allocations.load(Ordering::Relaxed),
            terminal_cache_hits: self.profile.terminal_cache_hits.load(Ordering::Relaxed),
            terminal_cache_misses: self.profile.terminal_cache_misses.load(Ordering::Relaxed),
            terminal_calls: self.profile.terminal_calls.load(Ordering::Relaxed),
            terminal_ns: self.profile.terminal_ns.load(Ordering::Relaxed),
            fold_calls: self.profile.fold_calls.load(Ordering::Relaxed),
            fold_ns: self.profile.fold_ns.load(Ordering::Relaxed),
            showdown_calls: self.profile.showdown_calls.load(Ordering::Relaxed),
            showdown_ns: self.profile.showdown_ns.load(Ordering::Relaxed),
            showdown_only_calls: self.profile.showdown_only_calls.load(Ordering::Relaxed),
            showdown_only_ns: self.profile.showdown_only_ns.load(Ordering::Relaxed),
            allin_calls: self.profile.allin_calls.load(Ordering::Relaxed),
            allin_ns: self.profile.allin_ns.load(Ordering::Relaxed),
            allin_flop_calls: self.profile.allin_flop_calls.load(Ordering::Relaxed),
            allin_flop_ns: self.profile.allin_flop_ns.load(Ordering::Relaxed),
            allin_turn_calls: self.profile.allin_turn_calls.load(Ordering::Relaxed),
            allin_turn_ns: self.profile.allin_turn_ns.load(Ordering::Relaxed),
            allin_river_calls: self.profile.allin_river_calls.load(Ordering::Relaxed),
            allin_river_ns: self.profile.allin_river_ns.load(Ordering::Relaxed),
        }
    }

    pub fn storage_gib(&self) -> f64 {
        self.action_slots as f64 * 2.0 * std::mem::size_of::<f32>() as f64
            / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn solution_snapshot(&self) -> NodeLocalSolutionSnapshot {
        self.solution_snapshot_until_street(None)
    }

    pub fn solution_snapshot_until_street(
        &self,
        max_street: Option<Street>,
    ) -> NodeLocalSolutionSnapshot {
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for (id, node_cell) in self.nodes.iter().enumerate() {
            let node = node_cell.get();
            let public_node = &self.tree.nodes[node.public_node];
            let (kind, actions, strategy) = match &node.kind {
                NodeLocalKind::Decision { player, actions } => {
                    let public_actions = match &public_node.kind {
                        PublicNodeKind::Decision { actions, .. } => actions.clone(),
                        _ => Vec::new(),
                    };
                    let strategy = if max_street
                        .is_some_and(|max_street| public_node.state.street > max_street)
                    {
                        None
                    } else {
                        let combos = match player {
                            Player::Oop => self.oop_combos.len(),
                            Player::Ip => self.ip_combos.len(),
                        };
                        let mut action_major = Vec::new();
                        if *actions == 1 {
                            action_major.resize(combos, 1.0);
                        } else {
                            let mut denominators = Vec::new();
                            average_strategies_action_major_into(
                                &node.strategy_sum,
                                combos,
                                *actions,
                                &mut action_major,
                                &mut denominators,
                            );
                        }
                        Some(NodeLocalStrategySnapshot {
                            player: *player,
                            combos,
                            actions: *actions,
                            action_major,
                        })
                    };
                    (
                        NodeLocalSolutionNodeKind::Decision,
                        public_actions,
                        strategy,
                    )
                }
                NodeLocalKind::Chance => (NodeLocalSolutionNodeKind::Chance, Vec::new(), None),
                NodeLocalKind::Terminal { reason, .. } => (
                    NodeLocalSolutionNodeKind::Terminal { reason: *reason },
                    Vec::new(),
                    None,
                ),
            };
            nodes.push(NodeLocalSolutionNode {
                id,
                public_node: node.public_node,
                board: node.board.clone(),
                street: public_node.state.street,
                pot: node.pot,
                player: public_node.state.player,
                kind,
                children: node.children.clone(),
                actions,
                strategy,
            });
        }
        NodeLocalSolutionSnapshot {
            iterations: self.completed_iterations,
            oop_combos: self.oop_combos.clone(),
            ip_combos: self.ip_combos.clone(),
            nodes,
        }
    }

    fn worker_scratch_pool_index(&self) -> usize {
        if self.scratch_pools.is_empty() {
            return 0;
        }
        rayon::current_thread_index().unwrap_or(0) % self.scratch_pools.len()
    }

    fn take_worker_scratch(&self) -> NodeLocalScratch {
        let pool_index = self.worker_scratch_pool_index();
        if let Some(scratch) = self.scratch_pools[pool_index]
            .lock()
            .expect("node-local scratch pool lock was poisoned")
            .pop()
        {
            scratch
        } else {
            NodeLocalScratch::new(self)
        }
    }

    fn return_worker_scratch(&self, scratch: NodeLocalScratch) {
        let pool_index = self.worker_scratch_pool_index();
        self.scratch_pools[pool_index]
            .lock()
            .expect("node-local scratch pool lock was poisoned")
            .push(scratch);
    }

    fn clear_worker_terminal_side_caches(&self) {
        for pool in &self.scratch_pools {
            let mut scratches = pool
                .lock()
                .expect("node-local scratch pool lock was poisoned");
            for scratch in scratches.iter_mut() {
                scratch.side_cache.entries.clear();
            }
        }
    }

    pub fn run_with_progress(
        &mut self,
        config: RealCfrConfig,
        mut progress: impl FnMut(NodeLocalCfrIterationSummary),
    ) -> Result<NodeLocalCfrSummary, String> {
        self.run_internal(config, None, None, config.iterations, None, 0, None, &mut progress)
    }

    pub fn run_for_budget(
        &mut self,
        config: RealCfrConfig,
        max_elapsed: Duration,
        min_iterations: u32,
        target_exploitability_bb100: Option<f32>,
        check_interval: u32,
    ) -> Result<NodeLocalCfrSummary, String> {
        self.run_for_budget_with_deadline(
            config,
            max_elapsed,
            min_iterations,
            target_exploitability_bb100,
            check_interval,
            None,
        )
    }

    pub fn run_for_budget_with_deadline(
        &mut self,
        config: RealCfrConfig,
        max_elapsed: Duration,
        min_iterations: u32,
        target_exploitability_bb100: Option<f32>,
        check_interval: u32,
        hard_deadline: Option<Instant>,
    ) -> Result<NodeLocalCfrSummary, String> {
        self.run_for_budget_with_deadline_and_check_node(
            config,
            max_elapsed,
            min_iterations,
            target_exploitability_bb100,
            check_interval,
            hard_deadline,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_for_budget_with_deadline_and_check_node(
        &mut self,
        config: RealCfrConfig,
        max_elapsed: Duration,
        min_iterations: u32,
        target_exploitability_chips: Option<f32>,
        check_interval: u32,
        hard_deadline: Option<Instant>,
        check_node_target: Option<(usize, f32)>,
    ) -> Result<NodeLocalCfrSummary, String> {
        self.run_internal(
            config,
            Some(max_elapsed),
            hard_deadline,
            min_iterations.min(config.iterations),
            target_exploitability_chips,
            check_interval,
            check_node_target,
            &mut |_| {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_internal(
        &mut self,
        config: RealCfrConfig,
        max_elapsed: Option<Duration>,
        hard_deadline: Option<Instant>,
        min_iterations: u32,
        target_exploitability_chips: Option<f32>,
        check_interval: u32,
        check_node_target: Option<(usize, f32)>,
        progress: &mut impl FnMut(NodeLocalCfrIterationSummary),
    ) -> Result<NodeLocalCfrSummary, String> {
        if self.profile_enabled {
            self.profile.reset();
        }
        let started_all = Instant::now();
        let oop_weight = self
            .oop_combos
            .iter()
            .map(|combo| combo.weight)
            .sum::<f32>();
        let ip_weight = self.ip_combos.iter().map(|combo| combo.weight).sum::<f32>();
        let oop_root_reach = self
            .oop_combos
            .iter()
            .map(|combo| combo.weight)
            .collect::<Vec<_>>();
        let ip_root_reach = self
            .ip_combos
            .iter()
            .map(|combo| combo.weight)
            .collect::<Vec<_>>();
        let mut oop_effective_reach = oop_root_reach.clone();
        let mut ip_effective_reach = ip_root_reach.clone();
        let mut gadget_enter_probs = Vec::new();
        let mut root_oop = vec![0.0; self.oop_combos.len()];
        let mut root_ip = vec![0.0; self.ip_combos.len()];
        let mut root_oop_scratch = NodeLocalScratch::new(self);
        let mut root_ip_scratch = NodeLocalScratch::new(self);
        let mut terminal_evals = 0usize;

        // Flat-parallel simultaneous fast path for chance-free ValueNet depth-limited trees
        // (`BeforeChance(Flop)` / `BeforeChance(Turn)`): computes BOTH OOP & IP CFVs in ONE
        // neural forward pass per leaf inside a single flat Rayon par_iter (zero nested joins,
        // zero mutex cache contention, 2x fewer forward passes per iteration!).
        let has_chance = self
            .nodes
            .iter()
            .any(|n| matches!(n.get().kind, NodeLocalKind::Chance));
        let simul_disabled = std::env::var("POKEDR_SIMUL_CFR")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let use_simul = self.leaf_evaluator.is_some()
            && !has_chance
            && self.simultaneous_leaf_updates
            && !simul_disabled;

        let n_nodes = self.nodes.len();
        let n_oop = self.oop_combos.len();
        let n_ip = self.ip_combos.len();
        let mut topo: Vec<usize> = Vec::new();
        let mut heavy_terms: Vec<usize> = Vec::new();
        let mut fold_terms: Vec<usize> = Vec::new();
        let mut oop_reaches: Vec<Vec<f32>> = Vec::new();
        let mut ip_reaches: Vec<Vec<f32>> = Vec::new();
        let mut oop_vals: Vec<Vec<f32>> = Vec::new();
        let mut ip_vals: Vec<Vec<f32>> = Vec::new();
        let mut node_strats: Vec<Vec<f32>> = Vec::new();
        let mut term_oop_outs: Vec<Vec<f32>> = Vec::new();
        let mut term_ip_outs: Vec<Vec<f32>> = Vec::new();
        let mut sim_action_values: Vec<f32> = Vec::new();
        let mut sim_denoms: Vec<f32> = Vec::new();

        if use_simul {
            let mut stack = vec![0usize];
            while let Some(nid) = stack.pop() {
                topo.push(nid);
                let node = self.nodes[nid].get();
                match node.kind {
                    NodeLocalKind::Decision { .. } => {
                        for &ch in node.children.iter().rev() {
                            stack.push(ch);
                        }
                    }
                    NodeLocalKind::Terminal { reason, .. } => {
                        if matches!(reason, TerminalReason::Fold) {
                            fold_terms.push(nid);
                        } else {
                            heavy_terms.push(nid);
                        }
                    }
                    NodeLocalKind::Chance => {}
                }
            }
            oop_reaches = vec![vec![0.0; n_oop]; n_nodes];
            ip_reaches = vec![vec![0.0; n_ip]; n_nodes];
            oop_vals = vec![vec![0.0; n_oop]; n_nodes];
            ip_vals = vec![vec![0.0; n_ip]; n_nodes];
            node_strats = vec![Vec::new(); n_nodes];
            term_oop_outs = vec![vec![0.0; n_oop]; heavy_terms.len()];
            term_ip_outs = vec![vec![0.0; n_ip]; heavy_terms.len()];
        }

        for iteration in 1..=config.iterations {
            let started = Instant::now();
            self.completed_iterations += 1;
            self.clear_worker_terminal_side_caches();
            root_oop_scratch.side_cache.entries.clear();
            root_ip_scratch.side_cache.entries.clear();
            terminal_evals = 0;
            let average_weight = self.completed_iterations as f32;
            if let Some(gadget) = &self.safe_gadget {
                match &gadget.kind {
                    SafeGadgetKind::Bounded {
                        min_enter_prob,
                        enter_regret,
                        take_alt_regret,
                        ..
                    } => {
                        let len = enter_regret.len();
                        let floor = *min_enter_prob;
                        let span = 1.0 - floor;
                        gadget_enter_probs.resize(len, floor + 0.5 * span);
                        for i in 0..len {
                            let e = enter_regret[i].max(0.0);
                            let a = take_alt_regret[i].max(0.0);
                            let denom = e + a;
                            let raw_p = if denom > 0.0 { e / denom } else { 0.5 };
                            gadget_enter_probs[i] = floor + span * raw_p;
                        }
                        match gadget.constraint.constrained_player {
                            Player::Oop => {
                                for i in 0..len {
                                    oop_effective_reach[i] =
                                        oop_root_reach[i] * gadget_enter_probs[i];
                                }
                                ip_effective_reach.copy_from_slice(&ip_root_reach);
                            }
                            Player::Ip => {
                                oop_effective_reach.copy_from_slice(&oop_root_reach);
                                for i in 0..len {
                                    ip_effective_reach[i] =
                                        ip_root_reach[i] * gadget_enter_probs[i];
                                }
                            }
                        }
                    }
                    SafeGadgetKind::Maxmargin {
                        hero_compat_mass,
                        hero_total_mass,
                        active_indices,
                        prior_q,
                        regret,
                        ..
                    } => {
                        let n_act = active_indices.len();
                        gadget_enter_probs.resize(n_act, 0.0);
                        let denom: f32 = regret.iter().map(|&r| r.max(0.0)).sum();
                        if denom > 1e-12 {
                            let inv = 1.0 / denom;
                            for k in 0..n_act {
                                gadget_enter_probs[k] = regret[k].max(0.0) * inv;
                            }
                        } else {
                            gadget_enter_probs.copy_from_slice(prior_q);
                        }
                        match gadget.constraint.constrained_player {
                            Player::Oop => {
                                oop_effective_reach.fill(0.0);
                                for (k, &j) in active_indices.iter().enumerate() {
                                    oop_effective_reach[j] =
                                        (gadget_enter_probs[k] / hero_compat_mass[j])
                                            * *hero_total_mass;
                                }
                                ip_effective_reach.copy_from_slice(&ip_root_reach);
                            }
                            Player::Ip => {
                                oop_effective_reach.copy_from_slice(&oop_root_reach);
                                ip_effective_reach.fill(0.0);
                                for (k, &j) in active_indices.iter().enumerate() {
                                    ip_effective_reach[j] =
                                        (gadget_enter_probs[k] / hero_compat_mass[j])
                                            * *hero_total_mass;
                                }
                            }
                        }
                    }
                }
            }
            let (oop_in, ip_in) = if self.safe_gadget.is_some() {
                (oop_effective_reach.as_slice(), ip_effective_reach.as_slice())
            } else {
                (oop_root_reach.as_slice(), ip_root_reach.as_slice())
            };
            if use_simul {
                // 1. Forward pass: compute current strategies & push reaches down topological order.
                oop_reaches[0].copy_from_slice(oop_in);
                ip_reaches[0].copy_from_slice(ip_in);
                let is_pcfr = is_predictive_variant(config.variant);
                let pred_discount = predictive_regret_discount(config.variant, average_weight);
                for &nid in &topo {
                    let node = self.nodes[nid].get();
                    let NodeLocalKind::Decision { player, actions } = node.kind else {
                        continue;
                    };
                    let acting_combos = match player {
                        Player::Oop => n_oop,
                        Player::Ip => n_ip,
                    };
                    let strat = &mut node_strats[nid];
                    if let Some(ref locked) = node.locked_strategy {
                        strat.resize(locked.len(), 0.0);
                        strat.copy_from_slice(locked);
                    } else if is_pcfr && node.last_regret.len() == node.regrets.len() {
                        current_strategies_predictive_action_major_into(
                            &node.regrets,
                            &node.last_regret,
                            pred_discount,
                            acting_combos,
                            actions,
                            strat,
                            &mut sim_denoms,
                        );
                    } else {
                        current_strategies_action_major_into(
                            &node.regrets,
                            acting_combos,
                            actions,
                            strat,
                            &mut sim_denoms,
                        );
                    }
                    for action in 0..actions {
                        let child = node.children[action];
                        match player {
                            Player::Oop => {
                                // Safe disjoint borrow via index copy
                                let parent_oop = oop_reaches[nid].as_ptr();
                                let parent_ip = ip_reaches[nid].as_ptr();
                                // Safety: tree is acyclic, so child != nid.
                                let (p_oop, p_ip) = unsafe {
                                    (
                                        std::slice::from_raw_parts(parent_oop, n_oop),
                                        std::slice::from_raw_parts(parent_ip, n_ip),
                                    )
                                };
                                strategy_reach_action_major_into(
                                    &mut oop_reaches[child],
                                    p_oop,
                                    strat,
                                    acting_combos,
                                    actions,
                                    action,
                                );
                                ip_reaches[child].copy_from_slice(p_ip);
                            }
                            Player::Ip => {
                                let parent_oop = oop_reaches[nid].as_ptr();
                                let parent_ip = ip_reaches[nid].as_ptr();
                                let (p_oop, p_ip) = unsafe {
                                    (
                                        std::slice::from_raw_parts(parent_oop, n_oop),
                                        std::slice::from_raw_parts(parent_ip, n_ip),
                                    )
                                };
                                oop_reaches[child].copy_from_slice(p_oop);
                                strategy_reach_action_major_into(
                                    &mut ip_reaches[child],
                                    p_ip,
                                    strat,
                                    acting_combos,
                                    actions,
                                    action,
                                );
                            }
                        }
                    }
                }

                // 2a. Cheap Fold terminals sequentially (~1us each).
                for &nid in &fold_terms {
                    let node = self.nodes[nid].get();
                    let NodeLocalKind::Terminal { folding_player, .. } = node.kind else {
                        continue;
                    };
                    self.fold_side_into(
                        nid,
                        node,
                        node.pot,
                        Player::Oop,
                        folding_player,
                        &oop_reaches[nid],
                        &ip_reaches[nid],
                        &mut oop_vals[nid],
                    );
                    self.fold_side_into(
                        nid,
                        node,
                        node.pot,
                        Player::Ip,
                        folding_player,
                        &oop_reaches[nid],
                        &ip_reaches[nid],
                        &mut ip_vals[nid],
                    );
                }

                // 2b. Heavy Leaf / AllIn / Showdown terminals:
                // - Main-thread call (live play / eval): ONE flat Rayon par_iter across all cores!
                // - Already inside a Rayon worker (dataset gen / self-play): tight sequential loop
                //   with zero nested work-stealing, zero scratch lock contention, hot L1/L2 cache!
                let evaluator = self
                    .leaf_evaluator
                    .as_ref()
                    .expect("use_simul requires leaf_evaluator");
                let run_inner_par =
                    rayon::current_thread_index().is_none() && heavy_terms.len() > 1;
                if run_inner_par {
                    let eval_counts: Result<Vec<usize>, String> = heavy_terms
                        .par_iter()
                        .zip(term_oop_outs.par_iter_mut())
                        .zip(term_ip_outs.par_iter_mut())
                        .map_init(
                            || PooledNodeLocalScratch::new(self),
                            |local_scratch, ((&nid, out_oop), out_ip)| {
                                let node = self.nodes[nid].get();
                                let NodeLocalKind::Terminal {
                                    reason,
                                    folding_player,
                                } = node.kind
                                else {
                                    return Ok(0);
                                };
                                let started_t = self.profile_enabled.then(Instant::now);
                                let cnt = if matches!(reason, TerminalReason::Leaf) {
                                    let ctx = LeafEvalContext {
                                        board: &node.board,
                                        pot: node.pot,
                                        oop_total_commit: node.oop_total_commit,
                                        ip_total_commit: node.ip_total_commit,
                                        oop_stack: node.oop_stack,
                                        ip_stack: node.ip_stack,
                                        can_donk: node.can_donk,
                                        rake: self.rake,
                                        update_player: Player::Oop,
                                        oop_combos: &self.oop_combos,
                                        ip_combos: &self.ip_combos,
                                        oop_reach: &oop_reaches[nid],
                                        ip_reach: &ip_reaches[nid],
                                    };
                                    if let Some(hc) =
                                        self.leaf_hu_curves.get(nid).and_then(|c| c.as_ref())
                                    {
                                        evaluator.evaluate_leaf_both_with_hu_curve(
                                            &ctx, hc, out_oop, out_ip,
                                        )?;
                                    } else if let Some(curve) =
                                        self.leaf_utility_curves.get(nid).and_then(|c| c.as_ref())
                                    {
                                        evaluator.evaluate_leaf_both_with_curve(
                                            &ctx, curve, out_oop, out_ip,
                                        )?;
                                    } else {
                                        evaluator.evaluate_leaf_both(&ctx, out_oop, out_ip)?;
                                    }
                                    1
                                } else {
                                    let c1 = self.terminal_side_into(
                                        nid,
                                        Player::Oop,
                                        reason,
                                        folding_player,
                                        &oop_reaches[nid],
                                        &ip_reaches[nid],
                                        out_oop,
                                        local_scratch,
                                    )?;
                                    let c2 = self.terminal_side_into(
                                        nid,
                                        Player::Ip,
                                        reason,
                                        folding_player,
                                        &oop_reaches[nid],
                                        &ip_reaches[nid],
                                        out_ip,
                                        local_scratch,
                                    )?;
                                    c1 + c2
                                };
                                if let Some(st) = started_t {
                                    self.profile.terminal_calls.fetch_add(1, Ordering::Relaxed);
                                    self.profile.terminal_ns.fetch_add(
                                        st.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                                        Ordering::Relaxed,
                                    );
                                }
                                Ok(cnt)
                            },
                        )
                        .collect();
                    terminal_evals += eval_counts?.into_iter().sum::<usize>();
                } else {
                    for (k, &nid) in heavy_terms.iter().enumerate() {
                        let node = self.nodes[nid].get();
                        let NodeLocalKind::Terminal {
                            reason,
                            folding_player,
                        } = node.kind
                        else {
                            continue;
                        };
                        let started_t = self.profile_enabled.then(Instant::now);
                        let out_oop = &mut term_oop_outs[k];
                        let out_ip = &mut term_ip_outs[k];
                        let cnt = if matches!(reason, TerminalReason::Leaf) {
                            let ctx = LeafEvalContext {
                                board: &node.board,
                                pot: node.pot,
                                oop_total_commit: node.oop_total_commit,
                                ip_total_commit: node.ip_total_commit,
                                oop_stack: node.oop_stack,
                                ip_stack: node.ip_stack,
                                can_donk: node.can_donk,
                                rake: self.rake,
                                update_player: Player::Oop,
                                oop_combos: &self.oop_combos,
                                ip_combos: &self.ip_combos,
                                oop_reach: &oop_reaches[nid],
                                ip_reach: &ip_reaches[nid],
                            };
                            if let Some(hc) =
                                self.leaf_hu_curves.get(nid).and_then(|c| c.as_ref())
                            {
                                evaluator.evaluate_leaf_both_with_hu_curve(
                                    &ctx, hc, out_oop, out_ip,
                                )?;
                            } else if let Some(curve) =
                                self.leaf_utility_curves.get(nid).and_then(|c| c.as_ref())
                            {
                                evaluator.evaluate_leaf_both_with_curve(
                                    &ctx, curve, out_oop, out_ip,
                                )?;
                            } else {
                                evaluator.evaluate_leaf_both(&ctx, out_oop, out_ip)?;
                            }
                            1
                        } else {
                            let c1 = self.terminal_side_into(
                                nid,
                                Player::Oop,
                                reason,
                                folding_player,
                                &oop_reaches[nid],
                                &ip_reaches[nid],
                                out_oop,
                                &mut root_oop_scratch,
                            )?;
                            let c2 = self.terminal_side_into(
                                nid,
                                Player::Ip,
                                reason,
                                folding_player,
                                &oop_reaches[nid],
                                &ip_reaches[nid],
                                out_ip,
                                &mut root_ip_scratch,
                            )?;
                            c1 + c2
                        };
                        if let Some(st) = started_t {
                            self.profile.terminal_calls.fetch_add(1, Ordering::Relaxed);
                            self.profile.terminal_ns.fetch_add(
                                st.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                                Ordering::Relaxed,
                            );
                        }
                        terminal_evals += cnt;
                    }
                }
                for (k, &nid) in heavy_terms.iter().enumerate() {
                    oop_vals[nid].copy_from_slice(&term_oop_outs[k]);
                    ip_vals[nid].copy_from_slice(&term_ip_outs[k]);
                }

                // 3. Backward pass in reverse topological order: update BOTH OOP & IP simultaneously!
                let factors = NodeLocalUpdateFactors::new(
                    config.variant,
                    average_weight,
                    config.average_strategy,
                );
                for &nid in topo.iter().rev() {
                    let (player, actions, children_slice_len) = {
                        let node = self.nodes[nid].get();
                        match node.kind {
                            NodeLocalKind::Decision { player, actions } => {
                                (player, actions, node.children.len())
                            }
                            _ => continue,
                        }
                    };
                    debug_assert_eq!(actions, children_slice_len);
                    let strat = &node_strats[nid];
                    match player {
                        Player::Oop => {
                            // IP does not act here: sum children's IP values.
                            ip_vals[nid].fill(0.0);
                            sim_action_values.resize(actions * n_oop, 0.0);
                            for action in 0..actions {
                                let child = self.nodes[nid].get().children[action];
                                // Safety: child != nid in acyclic tree.
                                let ch_ip = unsafe {
                                    std::slice::from_raw_parts(ip_vals[child].as_ptr(), n_ip)
                                };
                                add_slice(&mut ip_vals[nid], ch_ip);
                                sim_action_values[action * n_oop..(action + 1) * n_oop]
                                    .copy_from_slice(&oop_vals[child]);
                            }
                            combine_acting_action_major_values(
                                &mut oop_vals[nid],
                                &sim_action_values,
                                strat,
                                actions,
                            );
                            let node_mut = self.nodes[nid].get_mut();
                            if node_mut.locked_strategy.is_none() {
                                if is_pcfr && node_mut.last_regret.len() != node_mut.regrets.len() {
                                    node_mut.last_regret.resize(node_mut.regrets.len(), 0.0);
                                }
                                apply_node_local_updates_action_major(
                                    &mut node_mut.regrets,
                                    &mut node_mut.last_regret,
                                    &mut node_mut.strategy_sum,
                                    &sim_action_values,
                                    &oop_vals[nid],
                                    strat,
                                    &oop_reaches[nid],
                                    &self.oop_combos,
                                    n_oop,
                                    actions,
                                    &factors,
                                );
                            }
                        }
                        Player::Ip => {
                            // OOP does not act here: sum children's OOP values.
                            oop_vals[nid].fill(0.0);
                            sim_action_values.resize(actions * n_ip, 0.0);
                            for action in 0..actions {
                                let child = self.nodes[nid].get().children[action];
                                let ch_oop = unsafe {
                                    std::slice::from_raw_parts(oop_vals[child].as_ptr(), n_oop)
                                };
                                add_slice(&mut oop_vals[nid], ch_oop);
                                sim_action_values[action * n_ip..(action + 1) * n_ip]
                                    .copy_from_slice(&ip_vals[child]);
                            }
                            combine_acting_action_major_values(
                                &mut ip_vals[nid],
                                &sim_action_values,
                                strat,
                                actions,
                            );
                            let node_mut = self.nodes[nid].get_mut();
                            if node_mut.locked_strategy.is_none() {
                                if is_pcfr && node_mut.last_regret.len() != node_mut.regrets.len() {
                                    node_mut.last_regret.resize(node_mut.regrets.len(), 0.0);
                                }
                                apply_node_local_updates_action_major(
                                    &mut node_mut.regrets,
                                    &mut node_mut.last_regret,
                                    &mut node_mut.strategy_sum,
                                    &sim_action_values,
                                    &ip_vals[nid],
                                    strat,
                                    &ip_reaches[nid],
                                    &self.ip_combos,
                                    n_ip,
                                    actions,
                                    &factors,
                                );
                            }
                        }
                    }
                }
                root_oop.copy_from_slice(&oop_vals[0]);
                root_ip.copy_from_slice(&ip_vals[0]);
            } else {
                terminal_evals += self.traverse_update_side_into(
                    0,
                    Player::Oop,
                    oop_in,
                    ip_in,
                    average_weight,
                    config,
                    &mut root_oop,
                    &mut root_oop_scratch,
                )?;
                terminal_evals += self.traverse_update_side_into(
                    0,
                    Player::Ip,
                    oop_in,
                    ip_in,
                    average_weight,
                    config,
                    &mut root_ip,
                    &mut root_ip_scratch,
                )?;
            }
            if let Some(gadget) = &mut self.safe_gadget {
                let factors = NodeLocalUpdateFactors::new(
                    config.variant,
                    average_weight,
                    config.average_strategy,
                );
                let (enter_vals, base_reach) = match gadget.constraint.constrained_player {
                    Player::Oop => (&root_oop, &oop_root_reach),
                    Player::Ip => (&root_ip, &ip_root_reach),
                };
                match &mut gadget.kind {
                    SafeGadgetKind::Bounded {
                        min_enter_prob,
                        enter_regret,
                        take_alt_regret,
                        enter_strategy_sum,
                        take_alt_strategy_sum,
                    } => {
                        let min_enter = min_enter_prob.clamp(0.0, 1.0);
                        for i in 0..enter_vals.len() {
                            let p_enter = gadget_enter_probs[i];
                            let p_alt = 1.0 - p_enter;
                            let v_enter = enter_vals[i];
                            let v_alt = gadget.constraint.alt_values[i];
                            let ev = p_enter * v_enter + p_alt * v_alt;
                            // Constrained simplex [min_enter, 1.0]: extreme points are p=1 (v_enter)
                            // and p=min_enter (v_min = min_enter * v_enter + (1 - min_enter) * v_alt).
                            let v_min = min_enter * v_enter + (1.0 - min_enter) * v_alt;
                            let r_enter = v_enter - ev;
                            let r_alt = v_min - ev;
                            enter_regret[i] =
                                update_single_regret(enter_regret[i], r_enter, &factors);
                            take_alt_regret[i] =
                                update_single_regret(take_alt_regret[i], r_alt, &factors);
                            let w = match config.average_strategy {
                                RealCfrAverageStrategy::ReachWeighted => {
                                    factors.iteration_weight * base_reach[i]
                                }
                                RealCfrAverageStrategy::Local => factors.iteration_weight,
                            };
                            let (strat_discount, strat_add_weight) = match factors.variant {
                                RealCfrVariant::CfrPlus => (1.0, w),
                                RealCfrVariant::Dcfr { .. }
                                | RealCfrVariant::DcfrPlus { .. }
                                | RealCfrVariant::PcfrPlus { .. }
                                | RealCfrVariant::PdcfrPlus { .. } => {
                                    let base = match config.average_strategy {
                                        RealCfrAverageStrategy::ReachWeighted => base_reach[i],
                                        RealCfrAverageStrategy::Local => 1.0,
                                    };
                                    (factors.strategy_discount, base)
                                }
                            };
                            enter_strategy_sum[i] = enter_strategy_sum[i] * strat_discount
                                + strat_add_weight * p_enter;
                            take_alt_strategy_sum[i] = take_alt_strategy_sum[i] * strat_discount
                                + strat_add_weight * p_alt;
                        }
                    }
                    SafeGadgetKind::Maxmargin {
                        hero_compat_mass,
                        u_alt,
                        active_indices,
                        regret,
                        strategy_sum,
                        ..
                    } => {
                        let mut ev = 0.0f32;
                        for (k, &j) in active_indices.iter().enumerate() {
                            let u_k = enter_vals[j] / hero_compat_mass[j] - u_alt[j];
                            ev += gadget_enter_probs[k] * u_k;
                        }
                        let (strat_discount, strat_add_weight) = match factors.variant {
                            RealCfrVariant::CfrPlus => (1.0, factors.iteration_weight),
                            RealCfrVariant::Dcfr { .. }
                            | RealCfrVariant::DcfrPlus { .. }
                            | RealCfrVariant::PcfrPlus { .. }
                            | RealCfrVariant::PdcfrPlus { .. } => (factors.strategy_discount, 1.0),
                        };
                        for (k, &j) in active_indices.iter().enumerate() {
                            let u_k = enter_vals[j] / hero_compat_mass[j] - u_alt[j];
                            regret[k] = update_single_regret(regret[k], u_k - ev, &factors);
                            strategy_sum[k] = strategy_sum[k] * strat_discount
                                + strat_add_weight * gadget_enter_probs[k];
                        }
                    }
                }
            }
            progress(NodeLocalCfrIterationSummary {
                iteration,
                terminal_evals,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                oop_update_pass_value: weighted_average(
                    &root_oop,
                    &self.oop_combos,
                    oop_weight,
                    ip_weight,
                ),
                ip_update_pass_value: weighted_average(
                    &root_ip,
                    &self.ip_combos,
                    ip_weight,
                    oop_weight,
                ),
            });
            if iteration >= min_iterations {
                if let (Some(target), true) = (
                    target_exploitability_chips,
                    check_interval > 0 && iteration % check_interval == 0,
                ) {
                    if let Ok(exp) = self.exploitability(0) {
                        if exp.exploitability_chips <= target {
                            let node_ok = match check_node_target {
                                Some((nid, node_target)) if nid > 0 => self
                                    .conditional_node_exploitability(nid)
                                    .map(|ce| ce <= node_target)
                                    .unwrap_or(false),
                                _ => true,
                            };
                            if node_ok {
                                break;
                            }
                        }
                    }
                }
                if let Some(limit) = max_elapsed {
                    if started_all.elapsed() >= limit {
                        break;
                    }
                }
            }
            // Enforce external DecisionBudget hard deadline strictly outside `min_iterations`
            // (once a non-uniform convergence floor has completed: <=8 iters for heavy multi-street/
            // neural trees, <=64 iters for pure exact River trees which take only ~4-12ms) so live
            // play never overshoots its deadline AND River never outputs an 8-iter hallucination!
            if let Some(dl) = hard_deadline {
                let is_fast_exact_river = !has_chance && self.leaf_evaluator.is_none();
                let is_small_neural_fb =
                    !has_chance && self.leaf_evaluator.is_some() && self.nodes.len() <= 24;
                let hard_floor = if is_fast_exact_river || is_small_neural_fb || min_iterations >= 64 {
                    min_iterations.clamp(1, 64)
                } else if min_iterations >= 32 {
                    min_iterations.clamp(1, 32)
                } else {
                    min_iterations.clamp(1, 16)
                };
                if iteration >= hard_floor && Instant::now() >= dl {
                    break;
                }
            }
        }
        Ok(NodeLocalCfrSummary {
            iterations: self.completed_iterations,
            states: self.nodes.len(),
            decision_states: self.decision_states,
            action_slots: self.action_slots,
            terminal_evals,
            elapsed_ms: started_all.elapsed().as_secs_f64() * 1000.0,
            oop_update_pass_value: weighted_average(
                &root_oop,
                &self.oop_combos,
                oop_weight,
                ip_weight,
            ),
            ip_update_pass_value: weighted_average(
                &root_ip,
                &self.ip_combos,
                ip_weight,
                oop_weight,
            ),
            storage_gib: self.storage_gib(),
            scratch_allocations: self.profile.scratch_allocations.load(Ordering::Relaxed),
            terminal_cache_hits: self.profile.terminal_cache_hits.load(Ordering::Relaxed),
            terminal_cache_misses: self.profile.terminal_cache_misses.load(Ordering::Relaxed),
            terminal_calls: self.profile.terminal_calls.load(Ordering::Relaxed),
            terminal_ns: self.profile.terminal_ns.load(Ordering::Relaxed),
            fold_calls: self.profile.fold_calls.load(Ordering::Relaxed),
            fold_ns: self.profile.fold_ns.load(Ordering::Relaxed),
            showdown_calls: self.profile.showdown_calls.load(Ordering::Relaxed),
            showdown_ns: self.profile.showdown_ns.load(Ordering::Relaxed),
            showdown_only_calls: self.profile.showdown_only_calls.load(Ordering::Relaxed),
            showdown_only_ns: self.profile.showdown_only_ns.load(Ordering::Relaxed),
            allin_calls: self.profile.allin_calls.load(Ordering::Relaxed),
            allin_ns: self.profile.allin_ns.load(Ordering::Relaxed),
            allin_flop_calls: self.profile.allin_flop_calls.load(Ordering::Relaxed),
            allin_flop_ns: self.profile.allin_flop_ns.load(Ordering::Relaxed),
            allin_turn_calls: self.profile.allin_turn_calls.load(Ordering::Relaxed),
            allin_turn_ns: self.profile.allin_turn_ns.load(Ordering::Relaxed),
            allin_river_calls: self.profile.allin_river_calls.load(Ordering::Relaxed),
            allin_river_ns: self.profile.allin_river_ns.load(Ordering::Relaxed),
        })
    }

    /// Effective root reaches `(oop_reach, ip_reach)` accounting for any active Safe Gadget's
    /// converged `enter_strategy` on the constrained player.
    pub fn effective_root_reaches(&self) -> (Vec<f32>, Vec<f32>) {
        let mut oop_r: Vec<f32> = self.oop_combos.iter().map(|c| c.weight).collect();
        let mut ip_r: Vec<f32> = self.ip_combos.iter().map(|c| c.weight).collect();
        if let Some(g) = &self.safe_gadget {
            let target = match g.constraint.constrained_player {
                Player::Oop => &mut oop_r,
                Player::Ip => &mut ip_r,
            };
            match &g.kind {
                SafeGadgetKind::Bounded {
                    enter_strategy_sum,
                    take_alt_strategy_sum,
                    ..
                } => {
                    for (i, w) in target.iter_mut().enumerate() {
                        let es = enter_strategy_sum[i];
                        let ts = take_alt_strategy_sum[i];
                        let p_enter = if es + ts > 1e-12 {
                            (es / (es + ts)).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        *w *= p_enter;
                    }
                }
                SafeGadgetKind::Maxmargin {
                    hero_compat_mass,
                    hero_total_mass,
                    active_indices,
                    prior_q,
                    strategy_sum,
                    ..
                } => {
                    let sum_s: f32 = strategy_sum.iter().sum();
                    target.fill(0.0);
                    for (k, &j) in active_indices.iter().enumerate() {
                        let avg_q = if sum_s > 1e-12 {
                            strategy_sum[k] / sum_s
                        } else {
                            prior_q[k]
                        };
                        target[j] = (avg_q / hero_compat_mass[j]) * *hero_total_mass;
                    }
                }
            }
        }
        (oop_r, ip_r)
    }

    pub fn exploitability(&self, _threads: usize) -> Result<RealCfrExploitability, String> {
        let base_oop: Vec<f32> = self.oop_combos.iter().map(|c| c.weight).collect();
        let base_ip: Vec<f32> = self.ip_combos.iter().map(|c| c.weight).collect();
        let mut scratch = NodeLocalScratch::new(self);
        let mut profile_oop = vec![0.0; self.oop_combos.len()];
        let mut profile_ip = vec![0.0; self.ip_combos.len()];
        let mut oop_br = vec![0.0; self.oop_combos.len()];
        let mut ip_br = vec![0.0; self.ip_combos.len()];

        if let Some(g) = &self.safe_gadget {
            let (eff_oop, eff_ip) = self.effective_root_reaches();
            match &g.kind {
                SafeGadgetKind::Bounded {
                    min_enter_prob,
                    enter_strategy_sum,
                    take_alt_strategy_sum,
                    ..
                } => {
                    let min_enter = min_enter_prob.clamp(0.0, 1.0);
                    let legal_z = self.legal_joint_weight(&base_oop, &base_ip);
                    match g.constraint.constrained_player {
                        Player::Ip => {
                            self.evaluate_side_into(
                                0,
                                Player::Oop,
                                &base_oop,
                                &eff_ip,
                                NodeLocalEvaluationMode::Profile,
                                &mut profile_oop,
                                &mut scratch,
                            )?;
                            scratch.side_cache.entries.clear();
                            self.evaluate_side_into(
                                0,
                                Player::Oop,
                                &base_oop,
                                &eff_ip,
                                NodeLocalEvaluationMode::BestResponse,
                                &mut oop_br,
                                &mut scratch,
                            )?;
                            scratch.side_cache.entries.clear();
                            self.evaluate_side_into(
                                0,
                                Player::Ip,
                                &base_ip,
                                &base_oop,
                                NodeLocalEvaluationMode::Profile,
                                &mut profile_ip,
                                &mut scratch,
                            )?;
                            scratch.side_cache.entries.clear();
                            self.evaluate_side_into(
                                0,
                                Player::Ip,
                                &base_ip,
                                &base_oop,
                                NodeLocalEvaluationMode::BestResponse,
                                &mut ip_br,
                                &mut scratch,
                            )?;
                            for i in 0..self.ip_combos.len() {
                                let es = enter_strategy_sum[i];
                                let ts = take_alt_strategy_sum[i];
                                let p_enter = if es + ts > 1e-12 {
                                    (es / (es + ts)).clamp(0.0, 1.0)
                                } else {
                                    0.5
                                };
                                let v_alt = g.constraint.alt_values[i];
                                profile_ip[i] = p_enter * profile_ip[i] + (1.0 - p_enter) * v_alt;
                                let v_min_br = min_enter * ip_br[i] + (1.0 - min_enter) * v_alt;
                                ip_br[i] = ip_br[i].max(v_min_br);
                            }
                        }
                        Player::Oop => {
                            self.evaluate_side_into(
                                0,
                                Player::Ip,
                                &base_ip,
                                &eff_oop,
                                NodeLocalEvaluationMode::Profile,
                                &mut profile_ip,
                                &mut scratch,
                            )?;
                            scratch.side_cache.entries.clear();
                            self.evaluate_side_into(
                                0,
                                Player::Ip,
                                &base_ip,
                                &eff_oop,
                                NodeLocalEvaluationMode::BestResponse,
                                &mut ip_br,
                                &mut scratch,
                            )?;
                            scratch.side_cache.entries.clear();
                            self.evaluate_side_into(
                                0,
                                Player::Oop,
                                &base_oop,
                                &base_ip,
                                NodeLocalEvaluationMode::Profile,
                                &mut profile_oop,
                                &mut scratch,
                            )?;
                            scratch.side_cache.entries.clear();
                            self.evaluate_side_into(
                                0,
                                Player::Oop,
                                &base_oop,
                                &base_ip,
                                NodeLocalEvaluationMode::BestResponse,
                                &mut oop_br,
                                &mut scratch,
                            )?;
                            for i in 0..self.oop_combos.len() {
                                let es = enter_strategy_sum[i];
                                let ts = take_alt_strategy_sum[i];
                                let p_enter = if es + ts > 1e-12 {
                                    (es / (es + ts)).clamp(0.0, 1.0)
                                } else {
                                    0.5
                                };
                                let v_alt = g.constraint.alt_values[i];
                                profile_oop[i] = p_enter * profile_oop[i] + (1.0 - p_enter) * v_alt;
                                let v_min_br = min_enter * oop_br[i] + (1.0 - min_enter) * v_alt;
                                oop_br[i] = oop_br[i].max(v_min_br);
                            }
                        }
                    }
                    let profile_oop_value = reach_weighted_average_z(&profile_oop, &base_oop, legal_z);
                    let profile_ip_value = reach_weighted_average_z(&profile_ip, &base_ip, legal_z);
                    let oop_best_response_value = reach_weighted_average_z(&oop_br, &base_oop, legal_z);
                    let ip_best_response_value = reach_weighted_average_z(&ip_br, &base_ip, legal_z);
                    let oop_gain = (oop_best_response_value - profile_oop_value).max(0.0);
                    let ip_gain = (ip_best_response_value - profile_ip_value).max(0.0);
                    let nash_conv_chips = oop_gain + ip_gain;
                    let exploitability_chips = nash_conv_chips * 0.5;
                    return Ok(RealCfrExploitability {
                        profile_oop_value,
                        profile_ip_value,
                        oop_best_response_value,
                        ip_best_response_value,
                        oop_gain,
                        ip_gain,
                        nash_conv_chips,
                        exploitability_chips,
                        exploitability_bb_per_100: exploitability_chips,
                    });
                }
                SafeGadgetKind::Maxmargin {
                    hero_compat_mass,
                    hero_total_mass,
                    u_alt,
                    active_indices,
                    prior_q,
                    strategy_sum,
                    ..
                } => {
                    let sum_s: f32 = strategy_sum.iter().sum();
                    let (profile_oop_value, oop_best_response_value, profile_ip_value, ip_best_response_value) =
                        match g.constraint.constrained_player {
                            Player::Ip => {
                                self.evaluate_side_into(
                                    0,
                                    Player::Oop,
                                    &base_oop,
                                    &eff_ip,
                                    NodeLocalEvaluationMode::Profile,
                                    &mut profile_oop,
                                    &mut scratch,
                                )?;
                                scratch.side_cache.entries.clear();
                                self.evaluate_side_into(
                                    0,
                                    Player::Oop,
                                    &base_oop,
                                    &eff_ip,
                                    NodeLocalEvaluationMode::BestResponse,
                                    &mut oop_br,
                                    &mut scratch,
                                )?;
                                scratch.side_cache.entries.clear();
                                self.evaluate_side_into(
                                    0,
                                    Player::Ip,
                                    &eff_ip,
                                    &base_oop,
                                    NodeLocalEvaluationMode::Profile,
                                    &mut profile_ip,
                                    &mut scratch,
                                )?;
                                scratch.side_cache.entries.clear();
                                self.evaluate_side_into(
                                    0,
                                    Player::Ip,
                                    &eff_ip,
                                    &base_oop,
                                    NodeLocalEvaluationMode::BestResponse,
                                    &mut ip_br,
                                    &mut scratch,
                                )?;
                                let h_prof = reach_weighted_average_z(&profile_oop, &base_oop, *hero_total_mass);
                                let h_br = reach_weighted_average_z(&oop_br, &base_oop, *hero_total_mass);
                                let mut v_prof = 0.0f32;
                                let mut v_br = f32::NEG_INFINITY;
                                for (k, &j) in active_indices.iter().enumerate() {
                                    let avg_q = if sum_s > 1e-12 { strategy_sum[k] / sum_s } else { prior_q[k] };
                                    v_prof += avg_q * (profile_ip[j] / hero_compat_mass[j] - u_alt[j]);
                                    v_br = v_br.max(ip_br[j] / hero_compat_mass[j] - u_alt[j]);
                                }
                                (h_prof, h_br, v_prof, v_br)
                            }
                            Player::Oop => {
                                self.evaluate_side_into(
                                    0,
                                    Player::Ip,
                                    &base_ip,
                                    &eff_oop,
                                    NodeLocalEvaluationMode::Profile,
                                    &mut profile_ip,
                                    &mut scratch,
                                )?;
                                scratch.side_cache.entries.clear();
                                self.evaluate_side_into(
                                    0,
                                    Player::Ip,
                                    &base_ip,
                                    &eff_oop,
                                    NodeLocalEvaluationMode::BestResponse,
                                    &mut ip_br,
                                    &mut scratch,
                                )?;
                                scratch.side_cache.entries.clear();
                                self.evaluate_side_into(
                                    0,
                                    Player::Oop,
                                    &eff_oop,
                                    &base_ip,
                                    NodeLocalEvaluationMode::Profile,
                                    &mut profile_oop,
                                    &mut scratch,
                                )?;
                                scratch.side_cache.entries.clear();
                                self.evaluate_side_into(
                                    0,
                                    Player::Oop,
                                    &eff_oop,
                                    &base_ip,
                                    NodeLocalEvaluationMode::BestResponse,
                                    &mut oop_br,
                                    &mut scratch,
                                )?;
                                let h_prof = reach_weighted_average_z(&profile_ip, &base_ip, *hero_total_mass);
                                let h_br = reach_weighted_average_z(&ip_br, &base_ip, *hero_total_mass);
                                let mut v_prof = 0.0f32;
                                let mut v_br = f32::NEG_INFINITY;
                                for (k, &j) in active_indices.iter().enumerate() {
                                    let avg_q = if sum_s > 1e-12 { strategy_sum[k] / sum_s } else { prior_q[k] };
                                    v_prof += avg_q * (profile_oop[j] / hero_compat_mass[j] - u_alt[j]);
                                    v_br = v_br.max(oop_br[j] / hero_compat_mass[j] - u_alt[j]);
                                }
                                (v_prof, v_br, h_prof, h_br)
                            }
                        };
                    let oop_gain = (oop_best_response_value - profile_oop_value).max(0.0);
                    let ip_gain = (ip_best_response_value - profile_ip_value).max(0.0);
                    let nash_conv_chips = oop_gain + ip_gain;
                    let exploitability_chips = nash_conv_chips * 0.5;
                    return Ok(RealCfrExploitability {
                        profile_oop_value,
                        profile_ip_value,
                        oop_best_response_value,
                        ip_best_response_value,
                        oop_gain,
                        ip_gain,
                        nash_conv_chips,
                        exploitability_chips,
                        exploitability_bb_per_100: exploitability_chips,
                    });
                }
            }
        }

        let (oop_root_reach, ip_root_reach) = (base_oop, base_ip);
        self.evaluate_side_into(
            0,
            Player::Oop,
            &oop_root_reach,
            &ip_root_reach,
            NodeLocalEvaluationMode::Profile,
            &mut profile_oop,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        self.evaluate_side_into(
            0,
            Player::Ip,
            &ip_root_reach,
            &oop_root_reach,
            NodeLocalEvaluationMode::Profile,
            &mut profile_ip,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        self.evaluate_side_into(
            0,
            Player::Oop,
            &oop_root_reach,
            &ip_root_reach,
            NodeLocalEvaluationMode::BestResponse,
            &mut oop_br,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        self.evaluate_side_into(
            0,
            Player::Ip,
            &ip_root_reach,
            &oop_root_reach,
            NodeLocalEvaluationMode::BestResponse,
            &mut ip_br,
            &mut scratch,
        )?;

        let legal_z = self.legal_joint_weight(&oop_root_reach, &ip_root_reach);
        let profile_oop_value = reach_weighted_average_z(&profile_oop, &oop_root_reach, legal_z);
        let profile_ip_value = reach_weighted_average_z(&profile_ip, &ip_root_reach, legal_z);
        let oop_best_response_value = reach_weighted_average_z(&oop_br, &oop_root_reach, legal_z);
        let ip_best_response_value = reach_weighted_average_z(&ip_br, &ip_root_reach, legal_z);
        let oop_gain = (oop_best_response_value - profile_oop_value).max(0.0);
        let ip_gain = (ip_best_response_value - profile_ip_value).max(0.0);
        let nash_conv_chips = oop_gain + ip_gain;
        let exploitability_chips = nash_conv_chips * 0.5;
        Ok(RealCfrExploitability {
            profile_oop_value,
            profile_ip_value,
            oop_best_response_value,
            ip_best_response_value,
            oop_gain,
            ip_gain,
            nash_conv_chips,
            exploitability_chips,
            exploitability_bb_per_100: exploitability_chips,
        })
    }

    /// Exact legal (non-colliding) joint reach mass `Z_legal = sum_{i,j: i ∩ j = ∅} r_O(i) r_I(j)`
    /// computed in O(N) via inclusion-exclusion.
    pub fn legal_joint_weight(&self, oop_reach: &[f32], ip_reach: &[f32]) -> f32 {
        let mut ip_total = 0.0f64;
        let mut ip_card = [0.0f64; 52];
        for (cw, &r) in self.ip_combos.iter().zip(ip_reach) {
            let rf = r as f64;
            if rf <= 0.0 {
                continue;
            }
            ip_total += rf;
            ip_card[cw.first.index()] += rf;
            ip_card[cw.second.index()] += rf;
        }
        let mut z = 0.0f64;
        for (idx, (cw, &ro)) in self.oop_combos.iter().zip(oop_reach).enumerate() {
            let rof = ro as f64;
            if rof <= 0.0 {
                continue;
            }
            let same = self
                .oop_same_ip_combo_indices
                .get(idx)
                .and_then(|opt| *opt)
                .map(|j| ip_reach[j] as f64)
                .unwrap_or(0.0);
            let compat = (ip_total - ip_card[cw.first.index()] - ip_card[cw.second.index()] + same)
                .max(0.0);
            z += rof * compat;
        }
        z as f32
    }

    /// True conditional subgame exploitability (in bb/100 = chips/hand) rooted at `node_index`,
    /// conditioned on the profile reaches arriving at `node_index` and normalized by `Z_legal`.
    /// Prevents low-reach branches (`0.2%-1%`) from hiding giant conditional mistakes behind a
    /// tiny street-root exploitability number (Astra Round-4 Q1.1).
    pub fn conditional_node_exploitability(&self, node_index: usize) -> Result<f32, String> {
        if node_index == 0 && self.safe_gadget.is_some() {
            return Ok(self.exploitability(1)?.exploitability_bb_per_100);
        }
        let (oop_reach, ip_reach) = self.profile_reach_at_node(node_index)?;
        let legal_z = self.legal_joint_weight(&oop_reach, &ip_reach);
        if legal_z <= 1e-12 {
            return Ok(0.0);
        }
        let mut scratch = NodeLocalScratch::new(self);
        let mut prof_oop = vec![0.0; self.oop_combos.len()];
        let mut prof_ip = vec![0.0; self.ip_combos.len()];
        let mut br_oop = vec![0.0; self.oop_combos.len()];
        let mut br_ip = vec![0.0; self.ip_combos.len()];

        self.evaluate_side_into(
            node_index,
            Player::Oop,
            &oop_reach,
            &ip_reach,
            NodeLocalEvaluationMode::Profile,
            &mut prof_oop,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        self.evaluate_side_into(
            node_index,
            Player::Ip,
            &ip_reach,
            &oop_reach,
            NodeLocalEvaluationMode::Profile,
            &mut prof_ip,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        self.evaluate_side_into(
            node_index,
            Player::Oop,
            &oop_reach,
            &ip_reach,
            NodeLocalEvaluationMode::BestResponse,
            &mut br_oop,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        self.evaluate_side_into(
            node_index,
            Player::Ip,
            &ip_reach,
            &oop_reach,
            NodeLocalEvaluationMode::BestResponse,
            &mut br_ip,
            &mut scratch,
        )?;

        let p_oop = reach_weighted_average_z(&prof_oop, &oop_reach, legal_z);
        let p_ip = reach_weighted_average_z(&prof_ip, &ip_reach, legal_z);
        let b_oop = reach_weighted_average_z(&br_oop, &oop_reach, legal_z);
        let b_ip = reach_weighted_average_z(&br_ip, &ip_reach, legal_z);
        let gain_oop = (b_oop - p_oop).max(0.0);
        let gain_ip = (b_ip - p_ip).max(0.0);
        Ok(0.5 * (gain_oop + gain_ip))
    }

    pub fn strategy_ev_at_node(&self, node_index: usize) -> Result<NodeLocalStrategyEv, String> {
        let components = self.strategy_ev_components_at_node(node_index)?;
        let zero_sum_oop = (components.oop_raw - components.ip_raw) * 0.5;
        Ok(NodeLocalStrategyEv {
            board: components.board,
            pot: components.pot,
            oop_value: zero_sum_oop,
            ip_value: -zero_sum_oop,
            oop_weight: components.oop_weight,
            ip_weight: components.ip_weight,
            terminal_evals: components.terminal_evals,
        })
    }

    /// Unshifted raw strategy expected values `(oop_raw, ip_raw)` at `node_index`.
    /// Works identically for zero-sum ChipEV (`oop_raw + ip_raw == pot`) and non-zero-sum
    /// ICM/Rake games (unlike `strategy_ev_at_node`, which projects onto zero-sum!).
    pub fn raw_strategy_ev_at_node(&self, node_index: usize) -> Result<(f32, f32), String> {
        let components = self.strategy_ev_components_at_node(node_index)?;
        Ok((components.oop_raw, components.ip_raw))
    }

    /// Unshifted raw average-strategy EV at the root for a single `player` (2x faster than
    /// `raw_strategy_ev_at_node(0)` when only Hero's root EV is needed, e.g. Pass-1 Game-Plan!).
    pub fn raw_player_strategy_ev_at_root(&self, player: Player) -> Result<f32, String> {
        let (oop_reach, ip_reach) = self.profile_reach_at_node(0)?;
        let (own_r, opp_r) = match player {
            Player::Oop => (&oop_reach, &ip_reach),
            Player::Ip => (&ip_reach, &oop_reach),
        };
        let mut scratch = NodeLocalScratch::new(self);
        let mut profile = vec![0.0f32; own_r.len()];
        self.evaluate_side_into(
            0,
            player,
            own_r,
            opp_r,
            NodeLocalEvaluationMode::Profile,
            &mut profile,
            &mut scratch,
        )?;
        let legal_z = self.legal_joint_weight(&oop_reach, &ip_reach);
        Ok(reach_weighted_average_z(&profile, own_r, legal_z))
    }

    pub fn action_ev_at_node(&self, node_index: usize) -> Result<NodeLocalActionEv, String> {
        let node = self
            .nodes
            .get(node_index)
            .ok_or_else(|| format!("unknown node {node_index}"))?
            .get();
        let NodeLocalKind::Decision { player, actions } = node.kind else {
            return Err(format!("node {node_index} is not a decision node"));
        };
        let combos = match player {
            Player::Oop => self.oop_combos.len(),
            Player::Ip => self.ip_combos.len(),
        };
        let (oop_reach, ip_reach) = self.profile_reach_at_node(node_index)?;
        let (own_reach, opponent_reach) = match player {
            Player::Oop => (&oop_reach, &ip_reach),
            Player::Ip => (&ip_reach, &oop_reach),
        };
        let mut scratch = NodeLocalScratch::new(self);
        let mut action_major = vec![0.0; combos * actions];
        let mut terminal_evals = 0usize;
        let track_own = self.leaf_evaluator.is_some() && actions > 1;
        let mut strategies = Vec::new();
        let mut denominators = Vec::new();
        let mut child_own = Vec::new();
        if track_own {
            average_strategies_action_major_into(
                &node.strategy_sum,
                combos,
                actions,
                &mut strategies,
                &mut denominators,
            );
            child_own.resize(own_reach.len(), 0.0);
        }
        for action in 0..actions {
            scratch.side_cache.entries.clear();
            let eval_own = if track_own {
                strategy_reach_action_major_into(
                    &mut child_own,
                    own_reach,
                    &strategies,
                    combos,
                    actions,
                    action,
                );
                child_own.as_slice()
            } else {
                own_reach
            };
            terminal_evals += self.evaluate_side_into(
                node.children[action],
                player,
                eval_own,
                opponent_reach,
                NodeLocalEvaluationMode::Profile,
                &mut action_major[action * combos..(action + 1) * combos],
                &mut scratch,
            )?;
        }
        let mut opponent_weights = vec![0.0; combos];
        match player {
            Player::Oop => opponent_weights_for_fast_into(
                &ip_reach,
                &self.oop_same_ip_combo_indices,
                &live_combo_targets(&self.oop_combos, &node.board),
                &live_combo_targets(&self.ip_combos, &node.board),
                1.0,
                &mut opponent_weights,
            ),
            Player::Ip => opponent_weights_for_fast_into(
                &oop_reach,
                &self.ip_same_oop_combo_indices,
                &live_combo_targets(&self.ip_combos, &node.board),
                &live_combo_targets(&self.oop_combos, &node.board),
                1.0,
                &mut opponent_weights,
            ),
        }
        for action in 0..actions {
            let row = &mut action_major[action * combos..(action + 1) * combos];
            for (value, weight) in row.iter_mut().zip(&opponent_weights) {
                if *weight > 0.0 {
                    *value /= *weight;
                } else {
                    // Zero compatible opponent mass: mark unavailable (`NaN`) rather than `0.0`
                    // so Q-AIVAT never treats unnormalized zero as a valid conditional solver EV!
                    *value = f32::NAN;
                }
            }
        }
        Ok(NodeLocalActionEv {
            board: node.board.clone(),
            pot: node.pot,
            player,
            combos,
            actions,
            action_major,
            terminal_evals,
        })
    }

    /// Raw root counterfactual values `(oop_cfv, ip_cfv)` under the current average strategy,
    /// in the solver's native root chip/reach scale (suitable for `SafeSubgameConstraint` and
    /// Value Network CFV supervision targets).
    pub fn root_cfv(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
        let oop_root_reach: Vec<f32> = self.oop_combos.iter().map(|c| c.weight).collect();
        let ip_root_reach: Vec<f32> = self.ip_combos.iter().map(|c| c.weight).collect();
        let mut scratch = NodeLocalScratch::new(self);
        let mut oop_cfv = vec![0.0; self.oop_combos.len()];
        let mut ip_cfv = vec![0.0; self.ip_combos.len()];
        self.evaluate_side_into(
            0,
            Player::Oop,
            &oop_root_reach,
            &ip_root_reach,
            NodeLocalEvaluationMode::Profile,
            &mut oop_cfv,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        self.evaluate_side_into(
            0,
            Player::Ip,
            &ip_root_reach,
            &oop_root_reach,
            NodeLocalEvaluationMode::Profile,
            &mut ip_cfv,
            &mut scratch,
        )?;
        Ok((oop_cfv, ip_cfv))
    }

    /// Normalization denominator and effective root reaches matching `exploitability()` across
    /// unconstrained, `Bounded`, and `Maxmargin` safe-resolving games.
    fn saddle_normalization_denominator(&self) -> (f64, Vec<f32>, Vec<f32>) {
        let (eff_oop, eff_ip) = self.effective_root_reaches();
        let denom = match &self.safe_gadget {
            Some(g) => match &g.kind {
                SafeGadgetKind::Bounded { .. } => {
                    let base_oop: Vec<f32> = self.oop_combos.iter().map(|c| c.weight).collect();
                    let base_ip: Vec<f32> = self.ip_combos.iter().map(|c| c.weight).collect();
                    self.legal_joint_weight(&base_oop, &base_ip) as f64
                }
                SafeGadgetKind::Maxmargin {
                    hero_total_mass, ..
                } => *hero_total_mass as f64,
            },
            None => self.legal_joint_weight(&eff_oop, &eff_ip) as f64,
        };
        (denom, eff_oop, eff_ip)
    }

    /// Exact 1-pass Scaling Envelope-Theorem Sobolev derivative `dV_O* / d[ln(1 + s)]` where
    /// `s = effective_stack / root_pot` and `V_O* = U_O* / root_pot`.
    ///
    /// Exact for zero-rake trees built without stack-dependent thresholds or `Geometric` sizings
    /// (i.e. fixed pot-fraction / street-pot-fraction / multiplier bets/raises + explicit `AllIn`),
    /// where only `TerminalReason::AllIn` showdowns depend on effective stack `S_0` with exact
    /// partial derivative `2 * Eq_O - 1`. Automatically respects `effective_root_reaches()` for
    /// active `Bounded` / `Maxmargin` gadgets and exact suit-isomorphic chance nodes.
    pub fn stack_scaling_sobolev_gradient(&self) -> Result<StackScalingSobolevGradient, String> {
        if self.leaf_evaluator.is_some() {
            return Err(
                "stack_scaling_sobolev_gradient requires an exact terminal tree (no neural leaf evaluator)"
                    .to_string(),
            );
        }
        let root_state = &self.tree.nodes[0].state;
        let root_pot = root_state.pot;
        let effective_stack = root_state.oop_stack.min(root_state.ip_stack);
        if root_pot == 0 {
            return Err("root pot must be non-zero".to_string());
        }
        let spr = effective_stack as f64 / root_pot as f64;
        let (denom, eff_oop, eff_ip) = self.saddle_normalization_denominator();
        if denom <= 1e-12 {
            return Ok(StackScalingSobolevGradient {
                root_pot,
                effective_stack,
                spr,
                d_oop_ev_dspr: 0.0,
                d_oop_ev_dlog1p_spr: 0.0,
                allin_terminal_evals: 0,
            });
        }
        let mut has_allin = vec![false; self.nodes.len()];
        self.mark_allin_descendants(0, &mut has_allin);
        let mut out_oop = vec![0.0f32; self.oop_combos.len()];
        let mut scratch = NodeLocalScratch::new(self);
        let allin_terminal_evals = self.evaluate_stack_deriv_side_into(
            0,
            &eff_oop,
            &eff_ip,
            &has_allin,
            &mut out_oop,
            &mut scratch,
        )?;
        let mut num = 0.0f64;
        for (&r, &v) in eff_oop.iter().zip(&out_oop) {
            num += (r as f64) * (v as f64);
        }
        let d_oop_ev_dspr = num / denom;
        let d_oop_ev_dlog1p_spr = (1.0 + spr) * d_oop_ev_dspr;
        Ok(StackScalingSobolevGradient {
            root_pot,
            effective_stack,
            spr,
            d_oop_ev_dspr,
            d_oop_ev_dlog1p_spr,
            allin_terminal_evals,
        })
    }

    fn mark_allin_descendants(&self, node_index: usize, has_allin: &mut [bool]) -> bool {
        let node = self.nodes[node_index].get();
        let flag = match node.kind {
            NodeLocalKind::Terminal { reason, .. } => {
                reason == TerminalReason::AllIn
                    || (reason == TerminalReason::Showdown
                        && (node.oop_stack == 0 || node.ip_stack == 0))
            }
            NodeLocalKind::Chance | NodeLocalKind::Decision { .. } => {
                let mut any = false;
                for &child in &node.children {
                    if self.mark_allin_descendants(child, has_allin) {
                        any = true;
                    }
                }
                any
            }
        };
        has_allin[node_index] = flag;
        flag
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_stack_deriv_side_into(
        &self,
        node_index: usize,
        oop_reach: &[f32],
        ip_reach: &[f32],
        has_allin: &[bool],
        out: &mut [f32],
        scratch: &mut NodeLocalScratch,
    ) -> Result<usize, String> {
        if !has_allin[node_index] {
            out.fill(0.0);
            return Ok(0);
        }
        let node = self.nodes[node_index].get();
        match node.kind {
            NodeLocalKind::Terminal { reason, .. } => {
                let is_allin = reason == TerminalReason::AllIn
                    || (reason == TerminalReason::Showdown
                        && (node.oop_stack == 0 || node.ip_stack == 0));
                if !is_allin {
                    out.fill(0.0);
                    return Ok(0);
                }
                let mr = self.rake.marginal_rate_for_pot(node.pot, false);
                self.showdown_side_linear_into(
                    node_index,
                    Player::Oop,
                    1.0 - mr,
                    -mr,
                    0.0,
                    oop_reach,
                    ip_reach,
                    out,
                    scratch,
                )
            }
            NodeLocalKind::Chance => {
                out.fill(0.0);
                let chance_weight = 1.0 / chance_divisor_for_live_pair(node.chance_concrete_events);
                let target_len = out.len();
                if should_parallel_node(node, target_len) {
                    let n_children = node.children.len();
                    let mut all_child_values = vec![0.0f32; n_children * target_len];
                    let evals_per_child = all_child_values
                        .par_chunks_mut(target_len)
                        .enumerate()
                        .map_init(
                            || PooledNodeLocalScratch::new(self),
                            |local_scratch, (action_index, child_out)| {
                                let child = node.children[action_index];
                                self.evaluate_stack_deriv_side_into(
                                    child,
                                    oop_reach,
                                    ip_reach,
                                    has_allin,
                                    child_out,
                                    local_scratch,
                                )
                            },
                        )
                        .collect::<Result<Vec<usize>, String>>()?;
                    for (action_index, child_values) in
                        all_child_values.chunks_exact(target_len).enumerate()
                    {
                        if !has_allin[node.children[action_index]] {
                            continue;
                        }
                        for code in &node.chance_permutation_codes[action_index] {
                            let maps = self.combo_permutations.get(code).ok_or_else(|| {
                                "chance isomorphism permutation is missing combo maps".to_string()
                            })?;
                            add_permuted_scaled_slice(
                                out,
                                child_values,
                                &maps.oop_source_to_target,
                                chance_weight,
                            );
                        }
                    }
                    return Ok(evals_per_child.into_iter().sum());
                }
                let mut child_values = std::mem::take(&mut scratch.child_values);
                child_values.resize(target_len, 0.0);
                let mut terminal_evals = 0usize;
                for (action_index, child) in node.children.iter().copied().enumerate() {
                    if !has_allin[child] {
                        continue;
                    }
                    terminal_evals += self.evaluate_stack_deriv_side_into(
                        child,
                        oop_reach,
                        ip_reach,
                        has_allin,
                        &mut child_values,
                        scratch,
                    )?;
                    for code in &node.chance_permutation_codes[action_index] {
                        let maps = self.combo_permutations.get(code).ok_or_else(|| {
                            "chance isomorphism permutation is missing combo maps".to_string()
                        })?;
                        add_permuted_scaled_slice(
                            out,
                            &child_values,
                            &maps.oop_source_to_target,
                            chance_weight,
                        );
                    }
                }
                scratch.child_values = child_values;
                Ok(terminal_evals)
            }
            NodeLocalKind::Decision { player, actions } => {
                if actions == 1 {
                    return self.evaluate_stack_deriv_side_into(
                        node.children[0],
                        oop_reach,
                        ip_reach,
                        has_allin,
                        out,
                        scratch,
                    );
                }
                let acting_combos = match player {
                    Player::Oop => self.oop_combos.len(),
                    Player::Ip => self.ip_combos.len(),
                };
                let mut strategies = std::mem::take(&mut scratch.strategies);
                let mut denominators = std::mem::take(&mut scratch.denominators);
                average_strategies_action_major_into(
                    &node.strategy_sum,
                    acting_combos,
                    actions,
                    &mut strategies,
                    &mut denominators,
                );
                let target_len = out.len();
                let mut action_values = std::mem::take(&mut scratch.action_values);
                action_values.resize(actions * target_len, 0.0);
                let terminal_evals = match player {
                    Player::Oop => {
                        let mut evals = 0usize;
                        for action in 0..actions {
                            let child = node.children[action];
                            let slice = &mut action_values[action * target_len..(action + 1) * target_len];
                            if !has_allin[child] {
                                slice.fill(0.0);
                                continue;
                            }
                            evals += self.evaluate_stack_deriv_side_into(
                                child,
                                oop_reach,
                                ip_reach,
                                has_allin,
                                slice,
                                scratch,
                            )?;
                        }
                        combine_acting_action_major_values(out, &action_values, &strategies, actions);
                        evals
                    }
                    Player::Ip => {
                        let mut next_ip = std::mem::take(&mut scratch.next_ip);
                        next_ip.resize(ip_reach.len(), 0.0);
                        let mut evals = 0usize;
                        for action in 0..actions {
                            let child = node.children[action];
                            let slice = &mut action_values[action * target_len..(action + 1) * target_len];
                            if !has_allin[child] {
                                slice.fill(0.0);
                                continue;
                            }
                            strategy_reach_action_major_into(
                                &mut next_ip,
                                ip_reach,
                                &strategies,
                                acting_combos,
                                actions,
                                action,
                            );
                            evals += self.evaluate_stack_deriv_side_into(
                                child,
                                oop_reach,
                                &next_ip,
                                has_allin,
                                slice,
                                scratch,
                            )?;
                        }
                        scratch.next_ip = next_ip;
                        combine_nonacting_action_major_values(out, &action_values, actions);
                        evals
                    }
                };
                scratch.action_values = action_values;
                scratch.strategies = strategies;
                scratch.denominators = denominators;
                Ok(terminal_evals)
            }
        }
    }

    /// Exact 1-pass Envelope-Theorem gradients `d(U_actor* / P_0) / db` for every non-AllIn
    /// `Bet { amount }` and `Raise { to }` action at `decision_node` on the root street (supports
    /// OOP opening bets, IP bets after check, facing-bet raises, and active `Bounded` / `Maxmargin`
    /// Safe Re-Solving Gadgets via `effective_root_reaches()`).
    pub fn bet_envelope_gradients_at_node(
        &self,
        decision_node: usize,
        sensitivity: DownstreamRaiseSensitivity,
    ) -> Result<Vec<BetEnvelopeGradient>, String> {
        if self.leaf_evaluator.is_some() {
            return Err(
                "bet_envelope_gradients_at_node currently requires an exact terminal tree (no neural leaf evaluator)"
                    .to_string(),
            );
        }
        let node = self
            .nodes
            .get(decision_node)
            .ok_or_else(|| format!("unknown node {decision_node}"))?
            .get();
        let NodeLocalKind::Decision { player: actor, actions: n_actions } = node.kind else {
            return Err(format!("node {decision_node} is not a decision node"));
        };
        let pub_node = &self.tree.nodes[node.public_node];
        let PublicNodeKind::Decision { actions: pub_actions, .. } = &pub_node.kind else {
            return Err(format!("public node {} is not a decision node", node.public_node));
        };
        if pub_actions.len() != n_actions {
            return Err("public action count mismatch".to_string());
        }
        let root_pot = self.tree.nodes[0].state.pot;
        if root_pot == 0 {
            return Err("root pot must be non-zero".to_string());
        }
        let (denom, _, _) = self.saddle_normalization_denominator();
        let (oop_at_node, ip_at_node) = self.profile_reach_at_node(decision_node)?;

        let acting_combos = match actor {
            Player::Oop => self.oop_combos.len(),
            Player::Ip => self.ip_combos.len(),
        };
        let mut strategies = Vec::new();
        let mut denominators = Vec::new();
        if n_actions == 1 {
            uniform_strategies_action_major_into(acting_combos, 1, &mut strategies);
        } else if node.strategy_sum.len() == acting_combos * n_actions {
            average_strategies_action_major_into(
                &node.strategy_sum,
                acting_combos,
                n_actions,
                &mut strategies,
                &mut denominators,
            );
        } else {
            uniform_strategies_action_major_into(acting_combos, n_actions, &mut strategies);
        }

        let mut scratch = NodeLocalScratch::new(self);
        let mut out_oop = vec![0.0f32; self.oop_combos.len()];
        let mut child_actor_reach = vec![0.0f32; acting_combos];
        let mut results = Vec::new();

        for (action_index, &action) in pub_actions.iter().enumerate() {
            let bet_chips = match action {
                ActionKind::Bet { amount } => amount,
                ActionKind::Raise { to } => to,
                _ => continue,
            };
            let bet_fraction = bet_chips as f64 / root_pot as f64;
            if denom <= 1e-12 {
                results.push(BetEnvelopeGradient {
                    decision_node,
                    action_index,
                    actor,
                    action,
                    bet_fraction,
                    d_actor_ev_db: 0.0,
                    d_actor_ev_dlog1p_b: 0.0,
                    d_oop_ev_db: 0.0,
                    terminal_evals: 0,
                });
                continue;
            }
            let (child_oop, child_ip, dot_c_o, dot_c_i) = match actor {
                Player::Oop => {
                    strategy_reach_action_major_into(
                        &mut child_actor_reach,
                        &oop_at_node,
                        &strategies,
                        acting_combos,
                        n_actions,
                        action_index,
                    );
                    (child_actor_reach.as_slice(), ip_at_node.as_slice(), 1.0f32, 0.0f32)
                }
                Player::Ip => {
                    strategy_reach_action_major_into(
                        &mut child_actor_reach,
                        &ip_at_node,
                        &strategies,
                        acting_combos,
                        n_actions,
                        action_index,
                    );
                    (oop_at_node.as_slice(), child_actor_reach.as_slice(), 0.0f32, 1.0f32)
                }
            };
            scratch.side_cache.entries.clear();
            let child = node.children[action_index];
            let terminal_evals = self.evaluate_commit_deriv_side_into(
                child,
                dot_c_o,
                dot_c_i,
                1.0,
                sensitivity,
                child_oop,
                child_ip,
                &mut out_oop,
                &mut scratch,
            )?;
            let mut num = 0.0f64;
            for (&r, &v) in child_oop.iter().zip(&out_oop) {
                num += (r as f64) * (v as f64);
            }
            let d_oop_ev_db = num / denom;
            let d_actor_ev_db = match actor {
                Player::Oop => d_oop_ev_db,
                Player::Ip => -d_oop_ev_db,
            };
            results.push(BetEnvelopeGradient {
                decision_node,
                action_index,
                actor,
                action,
                bet_fraction,
                d_actor_ev_db,
                d_actor_ev_dlog1p_b: (1.0 + bet_fraction) * d_actor_ev_db,
                d_oop_ev_db,
                terminal_evals,
            });
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_commit_deriv_side_into(
        &self,
        node_index: usize,
        dot_c_o: f32,
        dot_c_i: f32,
        dot_last_raise: f32,
        sensitivity: DownstreamRaiseSensitivity,
        oop_reach: &[f32],
        ip_reach: &[f32],
        out: &mut [f32],
        scratch: &mut NodeLocalScratch,
    ) -> Result<usize, String> {
        if dot_c_o == 0.0 && dot_c_i == 0.0 && dot_last_raise == 0.0 {
            out.fill(0.0);
            return Ok(0);
        }
        let node = self.nodes[node_index].get();
        match node.kind {
            NodeLocalKind::Terminal {
                reason,
                folding_player,
            } => match reason {
                TerminalReason::Fold => {
                    let is_preflop_fold = node.board.cards().is_empty();
                    let contested_pot = node
                        .pot
                        .saturating_sub(node.oop_total_commit.abs_diff(node.ip_total_commit));
                    let mr = self.rake.marginal_rate_for_pot(contested_pot, is_preflop_fold);
                    // Uncalled chips are returned rake-free; contested pot is `P_0 + 2 * c_folder`.
                    let payoff = match folding_player {
                        Player::Oop => -dot_c_o,
                        Player::Ip => (1.0 - 2.0 * mr) * dot_c_i,
                    };
                    self.fold_side_payoff_into(
                        node,
                        Player::Oop,
                        payoff,
                        oop_reach,
                        ip_reach,
                        out,
                    );
                    Ok(0)
                }
                TerminalReason::Showdown | TerminalReason::AllIn => {
                    let mr = self.rake.marginal_rate_for_pot(node.pot, false);
                    let dot_p_eff = (1.0 - mr) * (dot_c_o + dot_c_i);
                    let outcome_scale = 0.5 * dot_p_eff;
                    let net_offset = 0.5 * dot_p_eff - dot_c_o;
                    self.showdown_side_linear_into(
                        node_index,
                        Player::Oop,
                        outcome_scale,
                        net_offset,
                        0.0,
                        oop_reach,
                        ip_reach,
                        out,
                        scratch,
                    )
                }
                TerminalReason::Leaf => Err(
                    "bet_envelope_gradients_at_node does not support Leaf terminals yet".to_string(),
                ),
            },
            NodeLocalKind::Chance => Err(
                "bet_envelope_gradients_at_node does not yet traverse cross-street Chance nodes"
                    .to_string(),
            ),
            NodeLocalKind::Decision { player, actions } => {
                let pub_node = &self.tree.nodes[node.public_node];
                let PublicNodeKind::Decision {
                    actions: pub_actions,
                    ..
                } = &pub_node.kind
                else {
                    return Err("public node kind mismatch".to_string());
                };
                let step_dots = |act: ActionKind| -> (f32, f32, f32) {
                    match act {
                        ActionKind::Fold | ActionKind::Check => (dot_c_o, dot_c_i, dot_last_raise),
                        ActionKind::Call { .. } => match player {
                            Player::Oop => (dot_c_i, dot_c_i, 0.0),
                            Player::Ip => (dot_c_o, dot_c_o, 0.0),
                        },
                        ActionKind::AllIn { .. } => match player {
                            Player::Oop => (0.0, dot_c_i, 0.0),
                            Player::Ip => (dot_c_o, 0.0, 0.0),
                        },
                        ActionKind::Raise { to } => {
                            let state = &pub_node.state;
                            let (opp_commit, dot_opp) = match player {
                                Player::Oop => (state.ip_street_commit, dot_c_i),
                                Player::Ip => (state.oop_street_commit, dot_c_o),
                            };
                            let (min_bet, prop_mult) = match sensitivity {
                                DownstreamRaiseSensitivity::FixedGrid { min_bet } => (min_bet, None),
                                DownstreamRaiseSensitivity::ProportionalMultiplier {
                                    multiplier,
                                    min_bet,
                                } => (min_bet, Some(multiplier)),
                            };
                            let min_raise_to = opp_commit + state.last_raise_size.max(min_bet);
                            let dot_to = if to <= min_raise_to {
                                if state.last_raise_size >= min_bet {
                                    dot_opp + dot_last_raise
                                } else {
                                    dot_opp
                                }
                            } else if let Some(m) = prop_mult {
                                m * dot_opp
                            } else {
                                0.0
                            };
                            let dot_new_lr = dot_to - dot_opp;
                            match player {
                                Player::Oop => (dot_to, dot_c_i, dot_new_lr),
                                Player::Ip => (dot_c_o, dot_to, dot_new_lr),
                            }
                        }
                        ActionKind::Bet { .. } => (dot_c_o, dot_c_i, dot_last_raise),
                    }
                };
                if actions == 1 {
                    let (nc_o, nc_i, n_lr) = step_dots(pub_actions[0]);
                    return self.evaluate_commit_deriv_side_into(
                        node.children[0],
                        nc_o,
                        nc_i,
                        n_lr,
                        sensitivity,
                        oop_reach,
                        ip_reach,
                        out,
                        scratch,
                    );
                }
                let acting_combos = match player {
                    Player::Oop => self.oop_combos.len(),
                    Player::Ip => self.ip_combos.len(),
                };
                let mut strategies = std::mem::take(&mut scratch.strategies);
                let mut denominators = std::mem::take(&mut scratch.denominators);
                average_strategies_action_major_into(
                    &node.strategy_sum,
                    acting_combos,
                    actions,
                    &mut strategies,
                    &mut denominators,
                );
                let target_len = out.len();
                let mut action_values = std::mem::take(&mut scratch.action_values);
                action_values.resize(actions * target_len, 0.0);
                let terminal_evals = match player {
                    Player::Oop => {
                        let mut evals = 0usize;
                        for (action, &act) in pub_actions.iter().enumerate() {
                            let (nc_o, nc_i, n_lr) = step_dots(act);
                            evals += self.evaluate_commit_deriv_side_into(
                                node.children[action],
                                nc_o,
                                nc_i,
                                n_lr,
                                sensitivity,
                                oop_reach,
                                ip_reach,
                                &mut action_values[action * target_len..(action + 1) * target_len],
                                scratch,
                            )?;
                        }
                        combine_acting_action_major_values(out, &action_values, &strategies, actions);
                        evals
                    }
                    Player::Ip => {
                        let mut next_ip = std::mem::take(&mut scratch.next_ip);
                        next_ip.resize(ip_reach.len(), 0.0);
                        let mut evals = 0usize;
                        for (action, &act) in pub_actions.iter().enumerate() {
                            let (nc_o, nc_i, n_lr) = step_dots(act);
                            strategy_reach_action_major_into(
                                &mut next_ip,
                                ip_reach,
                                &strategies,
                                acting_combos,
                                actions,
                                action,
                            );
                            evals += self.evaluate_commit_deriv_side_into(
                                node.children[action],
                                nc_o,
                                nc_i,
                                n_lr,
                                sensitivity,
                                oop_reach,
                                &next_ip,
                                &mut action_values[action * target_len..(action + 1) * target_len],
                                scratch,
                            )?;
                        }
                        scratch.next_ip = next_ip;
                        combine_nonacting_action_major_values(out, &action_values, actions);
                        evals
                    }
                };
                scratch.action_values = action_values;
                scratch.strategies = strategies;
                scratch.denominators = denominators;
                Ok(terminal_evals)
            }
        }
    }

    /// Extract exact converged Nash CFVs and reach distributions at every reached Flop->Turn
    /// chance node (`board.len() == 3`, `oop_stack > 0`, `ip_stack > 0`) in a solved full-tree
    /// Flop-to-River game (`DepthLimit::None`), for zero-bootstrap-error `Flop-End` distillation.
    pub fn flop_chance_nodes_cfv(
        &self,
        min_reach_frac: f32,
    ) -> Result<Vec<FlopChanceNodeCfv>, String> {
        self.street_chance_nodes_cfv(3, min_reach_frac)
    }

    /// Extract exact converged Nash CFVs and reach distributions at every reached street-closing
    /// `Chance` node with `board.cards().len() == target_board_len` (`3` = Flop->Turn `Flop-End`,
    /// `4` = Turn->River `Turn-End`) where both stacks remain positive (`oop_stack > 0 && ip_stack > 0`).
    /// Enables zero-extra-solve Intermediate-Node CFV Harvesting (`3-5x` free samples per tree!).
    pub fn street_chance_nodes_cfv(
        &self,
        target_board_len: usize,
        min_reach_frac: f32,
    ) -> Result<Vec<FlopChanceNodeCfv>, String> {
        let root_oop_sum: f32 = self.oop_combos.iter().map(|c| c.weight).sum();
        let root_ip_sum: f32 = self.ip_combos.iter().map(|c| c.weight).sum();
        let min_oop = root_oop_sum * min_reach_frac.max(1e-6);
        let min_ip = root_ip_sum * min_reach_frac.max(1e-6);
        let mut scratch = NodeLocalScratch::new(self);
        let mut has_allin = vec![false; self.nodes.len()];
        self.mark_allin_descendants(0, &mut has_allin);
        let mut d_oop_buf = vec![0.0f32; self.oop_combos.len()];
        let mut out = Vec::new();
        for node_index in 0..self.nodes.len() {
            let node = self.nodes[node_index].get();
            if !matches!(node.kind, NodeLocalKind::Chance)
                || node.board.cards().len() != target_board_len
                || node.oop_stack == 0
                || node.ip_stack == 0
            {
                continue;
            }
            let (oop_reach, ip_reach) = self.profile_reach_at_node(node_index)?;
            let oop_sum: f32 = oop_reach.iter().sum();
            let ip_sum: f32 = ip_reach.iter().sum();
            if oop_sum < min_oop || ip_sum < min_ip {
                continue;
            }
            let mut oop_cfv = vec![0.0; self.oop_combos.len()];
            let mut ip_cfv = vec![0.0; self.ip_combos.len()];
            scratch.side_cache.entries.clear();
            self.evaluate_side_into(
                node_index,
                Player::Oop,
                &oop_reach,
                &ip_reach,
                NodeLocalEvaluationMode::Profile,
                &mut oop_cfv,
                &mut scratch,
            )?;
            scratch.side_cache.entries.clear();
            self.evaluate_side_into(
                node_index,
                Player::Ip,
                &ip_reach,
                &oop_reach,
                NodeLocalEvaluationMode::Profile,
                &mut ip_cfv,
                &mut scratch,
            )?;
            let d_oop_ev_dlog1p_spr = if self.leaf_evaluator.is_none()
                && self.icm.is_none()
                && node.pot > 0
            {
                let legal_z = self.legal_joint_weight(&oop_reach, &ip_reach) as f64;
                if legal_z > 1e-12 {
                    scratch.side_cache.entries.clear();
                    self.evaluate_stack_deriv_side_into(
                        node_index,
                        &oop_reach,
                        &ip_reach,
                        &has_allin,
                        &mut d_oop_buf,
                        &mut scratch,
                    )?;
                    let mut num = 0.0f64;
                    for (&r, &v) in oop_reach.iter().zip(&d_oop_buf) {
                        num += (r as f64) * (v as f64);
                    }
                    let eff_s = node.oop_stack.min(node.ip_stack) as f64;
                    let spr = eff_s / (node.pot as f64);
                    ((1.0 + spr) * (num / legal_z)) as f32
                } else {
                    0.0
                }
            } else {
                f32::NAN
            };
            out.push(FlopChanceNodeCfv {
                node_index,
                board: node.board.clone(),
                pot: node.pot,
                oop_stack: node.oop_stack,
                ip_stack: node.ip_stack,
                oop_total_commit: node.oop_total_commit,
                ip_total_commit: node.ip_total_commit,
                can_donk: node.can_donk,
                oop_reach,
                ip_reach,
                oop_cfv,
                ip_cfv,
                d_oop_ev_dlog1p_spr,
            });
        }
        Ok(out)
    }

    pub fn private_values_at_node(
        &self,
        node_index: usize,
    ) -> Result<NodeLocalPrivateValues, String> {
        let node = self
            .nodes
            .get(node_index)
            .ok_or_else(|| format!("unknown node {node_index}"))?
            .get();
        let (oop_reach, ip_reach) = self.profile_reach_at_node(node_index)?;
        let mut scratch = NodeLocalScratch::new(self);
        let mut oop_values = vec![0.0; self.oop_combos.len()];
        let mut ip_values = vec![0.0; self.ip_combos.len()];
        let oop_terminal_evals = self.evaluate_side_into(
            node_index,
            Player::Oop,
            &oop_reach,
            &ip_reach,
            NodeLocalEvaluationMode::Profile,
            &mut oop_values,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        let ip_terminal_evals = self.evaluate_side_into(
            node_index,
            Player::Ip,
            &ip_reach,
            &oop_reach,
            NodeLocalEvaluationMode::Profile,
            &mut ip_values,
            &mut scratch,
        )?;
        let mut oop_opponent_weights = vec![0.0; self.oop_combos.len()];
        opponent_weights_for_fast_into(
            &ip_reach,
            &self.oop_same_ip_combo_indices,
            &live_combo_targets(&self.oop_combos, &node.board),
            &live_combo_targets(&self.ip_combos, &node.board),
            1.0,
            &mut oop_opponent_weights,
        );
        let mut ip_opponent_weights = vec![0.0; self.ip_combos.len()];
        opponent_weights_for_fast_into(
            &oop_reach,
            &self.ip_same_oop_combo_indices,
            &live_combo_targets(&self.ip_combos, &node.board),
            &live_combo_targets(&self.oop_combos, &node.board),
            1.0,
            &mut ip_opponent_weights,
        );
        for (value, weight) in oop_values.iter_mut().zip(&oop_opponent_weights) {
            if *weight > 0.0 {
                *value /= *weight;
            }
        }
        for (value, weight) in ip_values.iter_mut().zip(&ip_opponent_weights) {
            if *weight > 0.0 {
                *value /= *weight;
            }
        }
        let oop_weight = oop_reach.iter().sum::<f32>();
        let ip_weight = ip_reach.iter().sum::<f32>();
        if oop_weight > 0.0 && ip_weight > 0.0 {
            let oop_average = oop_values
                .iter()
                .zip(&oop_reach)
                .map(|(value, reach)| value * reach)
                .sum::<f32>()
                / oop_weight;
            let ip_average = ip_values
                .iter()
                .zip(&ip_reach)
                .map(|(value, reach)| value * reach)
                .sum::<f32>()
                / ip_weight;
            let zero_sum_oop = (oop_average - ip_average) * 0.5;
            let zero_sum_ip = -zero_sum_oop;
            let oop_offset = zero_sum_oop - oop_average;
            let ip_offset = zero_sum_ip - ip_average;
            for value in &mut oop_values {
                *value += oop_offset;
            }
            for value in &mut ip_values {
                *value += ip_offset;
            }
        }
        Ok(NodeLocalPrivateValues {
            board: node.board.clone(),
            pot: node.pot,
            oop_values,
            ip_values,
            oop_reach,
            ip_reach,
            terminal_evals: oop_terminal_evals + ip_terminal_evals,
        })
    }

    pub fn reach_at_node(&self, node_index: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.profile_reach_at_node(node_index)
    }

    /// Compute exact Counterfactual Best-Response Value `B_j^0 = max_{sigma_V} v_V(s, j; sigma_H^0, sigma_V)`
    /// for `br_player` at `node_index` against the opponent's fixed average strategy using explicit
    /// `(oop_reach, ip_reach)` at `node_index` (needed for provably sound Brown-Sandholm / Burch et al.
    /// Continual Safe Re-Solving Parent Safety Certificates!).
    pub fn best_response_cfv_at_node(
        &self,
        node_index: usize,
        br_player: Player,
        oop_reach: &[f32],
        ip_reach: &[f32],
    ) -> Result<Vec<f32>, String> {
        let out_len = match br_player {
            Player::Oop => self.oop_combos.len(),
            Player::Ip => self.ip_combos.len(),
        };
        let mut scratch = NodeLocalScratch::new(self);
        let mut br_out = vec![0.0f32; out_len];
        let (own_r, opp_r) = match br_player {
            Player::Oop => (oop_reach, ip_reach),
            Player::Ip => (ip_reach, oop_reach),
        };
        self.evaluate_side_into(
            node_index,
            br_player,
            own_r,
            opp_r,
            NodeLocalEvaluationMode::BestResponse,
            &mut br_out,
            &mut scratch,
        )?;
        Ok(br_out)
    }

    /// Exact cross-street Parent-to-Child Continual Safe Re-Solving bridge:
    /// given a `Chance` node `chance_node_id` (e.g., Turn -> River) and the concrete dealt
    /// `next_card`, resolve its suit-isomorphic canonical child, compute `br_player`'s exact
    /// conditional Best-Response CFV shifted to the child street's root chip scale
    /// (`u_child = u_parent + parent_commit(br_player)`), and un-permute back to concrete combos.
    pub fn chance_child_conditional_br_cfv(
        &self,
        chance_node_id: usize,
        next_card: Card,
        br_player: Player,
    ) -> Result<Vec<f32>, String> {
        let node = self
            .nodes
            .get(chance_node_id)
            .ok_or_else(|| format!("unknown chance node {chance_node_id}"))?
            .get();
        if !matches!(node.kind, NodeLocalKind::Chance) {
            return Err(format!("node {chance_node_id} is not a chance node"));
        }
        let public = self
            .tree
            .nodes
            .get(node.public_node)
            .ok_or_else(|| format!("missing public node {}", node.public_node))?;
        let PublicNodeKind::Chance(chance) = &public.kind else {
            return Err(format!("public node {} is not a chance node", node.public_node));
        };
        let perms = all_suit_permutations();
        let mut matched: Option<(usize, u8)> = None;
        'outer: for (c_idx, (&rep_card, codes)) in chance
            .cards
            .iter()
            .zip(node.chance_permutation_codes.iter())
            .enumerate()
        {
            for &code in codes {
                if let Some(perm) = perms.iter().find(|p| p.code() == code) {
                    if perm.apply_card(next_card) == rep_card {
                        matched = Some((c_idx, code));
                        break 'outer;
                    }
                }
            }
        }
        let Some((c_idx, perm_code)) = matched else {
            return Err(format!(
                "chance node {chance_node_id} has no isomorphic child matching card {next_card}"
            ));
        };
        let child_nid = node.children[c_idx];
        let child_node = self.nodes[child_nid].get();
        let maps = self
            .combo_permutations
            .get(&perm_code)
            .ok_or_else(|| format!("missing combo permutation map for code {perm_code}"))?;

        let (oop_parent, ip_parent) = self.profile_reach_at_node(chance_node_id)?;
        let mut child_oop = vec![0.0f32; self.oop_combos.len()];
        let mut child_ip = vec![0.0f32; self.ip_combos.len()];
        add_scaled_permuted_reach_to_target(
            &mut child_oop,
            &oop_parent,
            &maps.oop_source_to_target,
            1.0,
        );
        add_scaled_permuted_reach_to_target(
            &mut child_ip,
            &ip_parent,
            &maps.ip_source_to_target,
            1.0,
        );
        zero_board_conflicts_into(&mut child_oop, &self.oop_combos, &child_node.board);
        zero_board_conflicts_into(&mut child_ip, &self.ip_combos, &child_node.board);

        let child_br_cfv =
            self.best_response_cfv_at_node(child_nid, br_player, &child_oop, &child_ip)?;
        let (vil_combos, opp_combos, opp_r, same_map, src_to_tgt, commit_shift) = match br_player {
            Player::Oop => (
                &self.oop_combos,
                &self.ip_combos,
                &child_ip,
                &self.oop_same_ip_combo_indices,
                &maps.oop_source_to_target,
                child_node.oop_total_commit as f32,
            ),
            Player::Ip => (
                &self.ip_combos,
                &self.oop_combos,
                &child_oop,
                &self.ip_same_oop_combo_indices,
                &maps.ip_source_to_target,
                child_node.ip_total_commit as f32,
            ),
        };
        let mut opp_total = 0.0f32;
        let mut opp_card = [0.0f32; 52];
        for (cw, &rw) in opp_combos.iter().zip(opp_r.iter()) {
            opp_total += rw;
            opp_card[cw.first.index()] += rw;
            opp_card[cw.second.index()] += rw;
        }
        let mut cond_canonical = vec![0.0f32; vil_combos.len()];
        for (t, (cw, &bv)) in vil_combos.iter().zip(child_br_cfv.iter()).enumerate() {
            if child_node.board.contains(cw.first) || child_node.board.contains(cw.second) {
                continue;
            }
            let same = same_map[t].map(|j| opp_r[j]).unwrap_or(0.0);
            let m = (opp_total
                - opp_card[cw.first.index()]
                - opp_card[cw.second.index()]
                + same)
                .max(0.0);
            cond_canonical[t] = if m > 1e-9 { (bv / m) + commit_shift } else { 0.0 };
        }
        let mut cond_concrete = vec![0.0f32; vil_combos.len()];
        for (src, &tgt) in src_to_tgt.iter().enumerate() {
            cond_concrete[src] = cond_canonical[tgt];
        }
        Ok(cond_concrete)
    }

    /// Capture a converged full-tree equilibrium snapshot for `hero`, storing:
    /// - Hero's exact equilibrium profile counterfactual value `V_H*(u, h)` at every Hero decision node,
    /// - Exact converged leaf/chance counterfactual utilities `v_H*(l, h)` (with Villain's equilibrium
    ///   reach `pi_V*(l)` already baked in).
    ///
    /// Enables exact, strictly monotone (`P_1 ⊆ P_2 => V(P_1) <= V(P_2)`), mathematically Braess-free
    /// evaluation of any candidate subset action menu `P ⊆ T_full` in `< 0.05 ms` via
    /// [`Self::eval_restricted_menu_ev`]!
    pub fn capture_full_tree_hero_snapshot(
        &self,
        hero: Player,
    ) -> Result<FullTreeHeroSnapshot, String> {
        let base_oop: Vec<f32> = self.oop_combos.iter().map(|c| c.weight).collect();
        let base_ip: Vec<f32> = self.ip_combos.iter().map(|c| c.weight).collect();
        let legal_z = self.legal_joint_weight(&base_oop, &base_ip);
        let (own_root, opp_root) = match hero {
            Player::Oop => (&base_oop, &base_ip),
            Player::Ip => (&base_ip, &base_oop),
        };
        let n_combos = own_root.len();
        let n_nodes = self.nodes.len();
        let mut hero_node_profile_cfv: Vec<Vec<f32>> = vec![Vec::new(); n_nodes];
        let mut leaf_cfv: Vec<Vec<f32>> = vec![Vec::new(); n_nodes];
        let mut scratch = NodeLocalScratch::new(self);
        let mut root_out = vec![0.0f32; n_combos];

        self.capture_profile_side_into(
            0,
            hero,
            own_root,
            opp_root,
            &mut root_out,
            &mut hero_node_profile_cfv,
            &mut leaf_cfv,
            &mut scratch,
        )?;
        let full_profile_ev = reach_weighted_average_z(&root_out, own_root, legal_z);
        Ok(FullTreeHeroSnapshot {
            hero,
            n_combos,
            legal_z,
            base_hero_reach: own_root.clone(),
            full_profile_ev,
            hero_node_profile_cfv,
            leaf_cfv,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_profile_side_into(
        &self,
        node_index: usize,
        hero: Player,
        own_reach: &[f32],
        opponent_reach: &[f32],
        out: &mut [f32],
        hero_node_profile_cfv: &mut [Vec<f32>],
        leaf_cfv: &mut [Vec<f32>],
        scratch: &mut NodeLocalScratch,
    ) -> Result<(), String> {
        let node = self.nodes[node_index].get();
        match node.kind {
            NodeLocalKind::Terminal { .. } | NodeLocalKind::Chance => {
                self.evaluate_side_into(
                    node_index,
                    hero,
                    own_reach,
                    opponent_reach,
                    NodeLocalEvaluationMode::Profile,
                    out,
                    scratch,
                )?;
                leaf_cfv[node_index] = out.to_vec();
                Ok(())
            }
            NodeLocalKind::Decision { player, actions } => {
                if actions == 1 {
                    self.capture_profile_side_into(
                        node.children[0],
                        hero,
                        own_reach,
                        opponent_reach,
                        out,
                        hero_node_profile_cfv,
                        leaf_cfv,
                        scratch,
                    )?;
                    if player == hero {
                        hero_node_profile_cfv[node_index] = out.to_vec();
                    }
                    return Ok(());
                }
                let acting_combos = match player {
                    Player::Oop => self.oop_combos.len(),
                    Player::Ip => self.ip_combos.len(),
                };
                let mut strategies = vec![0.0f32; actions * acting_combos];
                let mut denominators = vec![0.0f32; acting_combos];
                average_strategies_action_major_into(
                    &node.strategy_sum,
                    acting_combos,
                    actions,
                    &mut strategies,
                    &mut denominators,
                );
                let target_len = out.len();
                let mut action_values = vec![0.0f32; actions * target_len];
                if player == hero {
                    let track_own = self.leaf_evaluator.is_some();
                    let mut next_own = if track_own {
                        vec![0.0f32; own_reach.len()]
                    } else {
                        Vec::new()
                    };
                    for action in 0..actions {
                        let child_own = if track_own {
                            strategy_reach_action_major_into(
                                &mut next_own,
                                own_reach,
                                &strategies,
                                acting_combos,
                                actions,
                                action,
                            );
                            next_own.as_slice()
                        } else {
                            own_reach
                        };
                        self.capture_profile_side_into(
                            node.children[action],
                            hero,
                            child_own,
                            opponent_reach,
                            &mut action_values[action * target_len..(action + 1) * target_len],
                            hero_node_profile_cfv,
                            leaf_cfv,
                            scratch,
                        )?;
                    }
                    combine_acting_action_major_values(out, &action_values, &strategies, actions);
                    hero_node_profile_cfv[node_index] = out.to_vec();
                    Ok(())
                } else {
                    let mut next_opponent = vec![0.0f32; opponent_reach.len()];
                    for action in 0..actions {
                        strategy_reach_action_major_into(
                            &mut next_opponent,
                            opponent_reach,
                            &strategies,
                            acting_combos,
                            actions,
                            action,
                        );
                        self.capture_profile_side_into(
                            node.children[action],
                            hero,
                            own_reach,
                            &next_opponent,
                            &mut action_values[action * target_len..(action + 1) * target_len],
                            hero_node_profile_cfv,
                            leaf_cfv,
                            scratch,
                        )?;
                    }
                    combine_nonacting_action_major_values(out, &action_values, actions);
                    Ok(())
                }
            }
        }
    }

    /// Evaluate Hero's Nash-consistent restricted Best-Response EV `V_H(P | sigma_V*)` for a
    /// candidate subset action menu `allowed_public_actions[public_node_id][action_idx]` against
    /// a converged [`FullTreeHeroSnapshot`] in `< 0.05 ms`!
    ///
    /// Guarantees:
    /// 1. Exact full-tree identity: `allowed = all true => V == snap.full_profile_ev` (`0`-ULP).
    /// 2. Strict subset monotonicity: `P_1 ⊆ P_2 => V(P_1) <= V(P_2)` pointwise per combo (Braess-free!).
    /// 3. Zero off-path dead-branch hallucination: every action value at Hero node `u` is capped at
    ///    `snap.hero_node_profile_cfv[u][h]`, which holds with equality on exact Nash equilibria.
    pub fn eval_restricted_menu_ev(
        &self,
        snap: &FullTreeHeroSnapshot,
        allowed_public_actions: &[Vec<bool>],
    ) -> Result<f32, String> {
        let mut root_out = vec![0.0f32; snap.n_combos];
        self.eval_restricted_menu_node(0, snap, allowed_public_actions, &mut root_out)?;
        Ok(reach_weighted_average_z(
            &root_out,
            &snap.base_hero_reach,
            snap.legal_z,
        ))
    }

    fn eval_restricted_menu_node(
        &self,
        node_index: usize,
        snap: &FullTreeHeroSnapshot,
        allowed_public_actions: &[Vec<bool>],
        out: &mut [f32],
    ) -> Result<(), String> {
        if !snap.leaf_cfv[node_index].is_empty() {
            out.copy_from_slice(&snap.leaf_cfv[node_index]);
            return Ok(());
        }
        let node = self.nodes[node_index].get();
        match node.kind {
            NodeLocalKind::Decision { player, actions } => {
                if player == snap.hero {
                    let cap = &snap.hero_node_profile_cfv[node_index];
                    let mask = allowed_public_actions
                        .get(node.public_node)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);
                    out.fill(f32::NEG_INFINITY);
                    let mut child_buf = vec![0.0f32; snap.n_combos];
                    let mut any_allowed = false;
                    for action in 0..actions {
                        if !mask.get(action).copied().unwrap_or(false) {
                            continue;
                        }
                        any_allowed = true;
                        self.eval_restricted_menu_node(
                            node.children[action],
                            snap,
                            allowed_public_actions,
                            &mut child_buf,
                        )?;
                        for h in 0..snap.n_combos {
                            let q = child_buf[h].min(cap[h]);
                            if q > out[h] {
                                out[h] = q;
                            }
                        }
                    }
                    if !any_allowed && actions > 0 {
                        self.eval_restricted_menu_node(
                            node.children[0],
                            snap,
                            allowed_public_actions,
                            &mut child_buf,
                        )?;
                        for h in 0..snap.n_combos {
                            out[h] = child_buf[h].min(cap[h]);
                        }
                    }
                    Ok(())
                } else {
                    out.fill(0.0);
                    let mut child_buf = vec![0.0f32; snap.n_combos];
                    for action in 0..actions {
                        self.eval_restricted_menu_node(
                            node.children[action],
                            snap,
                            allowed_public_actions,
                            &mut child_buf,
                        )?;
                        for h in 0..snap.n_combos {
                            out[h] += child_buf[h];
                        }
                    }
                    Ok(())
                }
            }
            _ => Err(format!(
                "FullTreeHeroSnapshot missing leaf_cfv at node {node_index}"
            )),
        }
    }
}

/// Converged full-tree equilibrium snapshot for a single `hero` player, used for exact, strictly
/// monotone, Braess-free evaluation of arbitrary candidate subset menus `P ⊆ T_full`.
#[derive(Debug, Clone)]
pub struct FullTreeHeroSnapshot {
    pub hero: Player,
    pub n_combos: usize,
    pub legal_z: f32,
    pub base_hero_reach: Vec<f32>,
    pub full_profile_ev: f32,
    pub hero_node_profile_cfv: Vec<Vec<f32>>,
    pub leaf_cfv: Vec<Vec<f32>>,
}

impl NodeLocalCfrSolver {

    pub fn display_reach_at_node(&self, node_index: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.profile_reach_at_node_with_chance_scale(node_index, false)
    }

    fn strategy_ev_components_at_node(
        &self,
        node_index: usize,
    ) -> Result<NodeLocalStrategyEvComponents, String> {
        let node = self
            .nodes
            .get(node_index)
            .ok_or_else(|| format!("unknown node {node_index}"))?
            .get();
        let (oop_reach, ip_reach) = self.profile_reach_at_node(node_index)?;
        let oop_weight = oop_reach.iter().sum::<f32>();
        let ip_weight = ip_reach.iter().sum::<f32>();
        let mut scratch = NodeLocalScratch::new(self);
        let mut profile_oop = vec![0.0; self.oop_combos.len()];
        let mut profile_ip = vec![0.0; self.ip_combos.len()];
        let oop_terminal_evals = self.evaluate_side_into(
            node_index,
            Player::Oop,
            &oop_reach,
            &ip_reach,
            NodeLocalEvaluationMode::Profile,
            &mut profile_oop,
            &mut scratch,
        )?;
        scratch.side_cache.entries.clear();
        let ip_terminal_evals = self.evaluate_side_into(
            node_index,
            Player::Ip,
            &ip_reach,
            &oop_reach,
            NodeLocalEvaluationMode::Profile,
            &mut profile_ip,
            &mut scratch,
        )?;
        let legal_z = self.legal_joint_weight(&oop_reach, &ip_reach);
        let oop_raw = reach_weighted_average_z(&profile_oop, &oop_reach, legal_z);
        let ip_raw = reach_weighted_average_z(&profile_ip, &ip_reach, legal_z);
        Ok(NodeLocalStrategyEvComponents {
            board: node.board.clone(),
            pot: node.pot,
            oop_raw,
            ip_raw,
            oop_weight,
            ip_weight,
            terminal_evals: oop_terminal_evals + ip_terminal_evals,
        })
    }

    pub fn profile_reach_at_node(&self, target_node: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.profile_reach_at_node_with_chance_scale(target_node, true)
    }

    fn profile_reach_at_node_with_chance_scale(
        &self,
        target_node: usize,
        include_public_chance_probability: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if target_node >= self.nodes.len() {
            return Err(format!("unknown node {target_node}"));
        }
        let root = self.nodes[0].get();
        let (eff_oop, eff_ip) = self.effective_root_reaches();
        let mut oop_reach: Vec<f32> = self
            .oop_combos
            .iter()
            .zip(&eff_oop)
            .map(|(c, &w)| if root.board.contains(c.first) || root.board.contains(c.second) { 0.0 } else { w })
            .collect();
        let mut ip_reach: Vec<f32> = self
            .ip_combos
            .iter()
            .zip(&eff_ip)
            .map(|(c, &w)| if root.board.contains(c.first) || root.board.contains(c.second) { 0.0 } else { w })
            .collect();
        let mut node_index = 0usize;
        let mut strategies = Vec::new();
        let mut denominators = Vec::new();
        while node_index != target_node {
            let node = self.nodes[node_index].get();
            let Some(action_index) = child_index_on_path(&node.children, target_node) else {
                return Err(format!(
                    "node {target_node} is not reachable from node {node_index}"
                ));
            };
            match node.kind {
                NodeLocalKind::Terminal { .. } => {
                    return Err(format!(
                        "node {target_node} is below terminal node {node_index}"
                    ));
                }
                NodeLocalKind::Chance => {
                    let child = node.children[action_index];
                    let child_board = &self.nodes[child].get().board;
                    let chance_weight = if include_public_chance_probability {
                        1.0 / chance_divisor_for_live_pair(node.chance_concrete_events)
                    } else {
                        1.0 / node.chance_permutation_codes[action_index].len().max(1) as f32
                    };
                    let mut next_oop = vec![0.0; oop_reach.len()];
                    let mut next_ip = vec![0.0; ip_reach.len()];
                    for code in &node.chance_permutation_codes[action_index] {
                        let maps = self.combo_permutations.get(code).ok_or_else(|| {
                            "chance isomorphism permutation is missing combo maps".to_string()
                        })?;
                        add_scaled_permuted_reach_to_target(
                            &mut next_oop,
                            &oop_reach,
                            &maps.oop_source_to_target,
                            chance_weight,
                        );
                        add_scaled_permuted_reach_to_target(
                            &mut next_ip,
                            &ip_reach,
                            &maps.ip_source_to_target,
                            chance_weight,
                        );
                    }
                    zero_board_conflicts_into(&mut next_oop, &self.oop_combos, child_board);
                    zero_board_conflicts_into(&mut next_ip, &self.ip_combos, child_board);
                    oop_reach = next_oop;
                    ip_reach = next_ip;
                    node_index = child;
                }
                NodeLocalKind::Decision { player, actions } => {
                    let acting_combos = match player {
                        Player::Oop => self.oop_combos.len(),
                        Player::Ip => self.ip_combos.len(),
                    };
                    if node.strategy_sum.len() == acting_combos * actions {
                        average_strategies_action_major_into(
                            &node.strategy_sum,
                            acting_combos,
                            actions,
                            &mut strategies,
                            &mut denominators,
                        );
                    } else if node.regrets.len() == acting_combos * actions {
                        current_strategies_action_major_into(
                            &node.regrets,
                            acting_combos,
                            actions,
                            &mut strategies,
                            &mut denominators,
                        );
                    } else {
                        uniform_strategies_action_major_into(
                            acting_combos,
                            actions,
                            &mut strategies,
                        );
                    }
                    match player {
                        Player::Oop => {
                            let mut next_oop = vec![0.0; oop_reach.len()];
                            strategy_reach_action_major_into(
                                &mut next_oop,
                                &oop_reach,
                                &strategies,
                                acting_combos,
                                actions,
                                action_index,
                            );
                            oop_reach = next_oop;
                        }
                        Player::Ip => {
                            let mut next_ip = vec![0.0; ip_reach.len()];
                            strategy_reach_action_major_into(
                                &mut next_ip,
                                &ip_reach,
                                &strategies,
                                acting_combos,
                                actions,
                                action_index,
                            );
                            ip_reach = next_ip;
                        }
                    }
                    node_index = node.children[action_index];
                }
            }
        }
        Ok((oop_reach, ip_reach))
    }

    #[allow(clippy::too_many_arguments)]
    fn traverse_update_side_into(
        &self,
        node_index: usize,
        update_player: Player,
        oop_reach: &[f32],
        ip_reach: &[f32],
        average_weight: f32,
        config: RealCfrConfig,
        out: &mut [f32],
        scratch: &mut NodeLocalScratch,
    ) -> Result<usize, String> {
        let node = self.nodes[node_index].get();
        match node.kind {
            NodeLocalKind::Terminal {
                reason,
                folding_player,
            } => {
                if self.profile_enabled {
                    self.profile.terminal_calls.fetch_add(1, Ordering::Relaxed);
                    let started = Instant::now();
                    let result = self.terminal_side_into(
                        node_index,
                        update_player,
                        reason,
                        folding_player,
                        oop_reach,
                        ip_reach,
                        out,
                        scratch,
                    );
                    self.profile.terminal_ns.fetch_add(
                        started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                        Ordering::Relaxed,
                    );
                    result
                } else {
                    self.terminal_side_into(
                        node_index,
                        update_player,
                        reason,
                        folding_player,
                        oop_reach,
                        ip_reach,
                        out,
                        scratch,
                    )
                }
            }
            NodeLocalKind::Chance => {
                let cw64 = 1.0 / (chance_divisor_for_live_pair(node.chance_concrete_events) as f64);
                let target_len = out.len();
                let mut acc = std::mem::take(&mut scratch.chance_acc);
                acc.resize(target_len, 0.0);
                acc.fill(0.0);
                if should_parallel_node(node, target_len) {
                    let n_children = node.children.len();
                    let mut all_child_values = std::mem::take(&mut scratch.chance_all_children);
                    all_child_values.resize(n_children * target_len, 0.0);
                    let evals_per_child = all_child_values
                        .par_chunks_mut(target_len)
                        .enumerate()
                        .map_init(
                            || PooledNodeLocalScratch::new(self),
                            |local_scratch, (action_index, child_out)| {
                                let child = node.children[action_index];
                                self.traverse_update_side_into(
                                    child,
                                    update_player,
                                    oop_reach,
                                    ip_reach,
                                    average_weight,
                                    config,
                                    child_out,
                                    local_scratch,
                                )
                            },
                        )
                        .collect::<Result<Vec<usize>, String>>()?;
                    // Commutative f64 child summation: guarantees bit-exact identical trajectories
                    // across any RAYON_NUM_THREADS AND across suit permutations (Kill #4 = 0.000000)!
                    for (action_index, child_values) in
                        all_child_values.chunks_exact(target_len).enumerate()
                    {
                        for code in &node.chance_permutation_codes[action_index] {
                            let maps = self.combo_permutations.get(code).ok_or_else(|| {
                                "chance isomorphism permutation is missing combo maps".to_string()
                            })?;
                            let source_to_target = match update_player {
                                Player::Oop => &maps.oop_source_to_target,
                                Player::Ip => &maps.ip_source_to_target,
                            };
                            add_permuted_slice_f64(&mut acc, child_values, source_to_target);
                        }
                    }
                    for i in 0..target_len {
                        out[i] = (acc[i] * cw64) as f32;
                    }
                    scratch.chance_acc = acc;
                    scratch.chance_all_children = all_child_values;
                    return Ok(evals_per_child.into_iter().sum());
                }
                scratch.child_values.resize(target_len, 0.0);
                let mut terminal_evals = 0usize;
                for (action_index, child) in node.children.iter().copied().enumerate() {
                    let mut child_values = std::mem::take(&mut scratch.child_values);
                    terminal_evals += self.traverse_update_side_into(
                        child,
                        update_player,
                        oop_reach,
                        ip_reach,
                        average_weight,
                        config,
                        &mut child_values,
                        scratch,
                    )?;
                    for code in &node.chance_permutation_codes[action_index] {
                        let maps = self.combo_permutations.get(code).ok_or_else(|| {
                            "chance isomorphism permutation is missing combo maps".to_string()
                        })?;
                        let source_to_target = match update_player {
                            Player::Oop => &maps.oop_source_to_target,
                            Player::Ip => &maps.ip_source_to_target,
                        };
                        add_permuted_slice_f64(&mut acc, &child_values, source_to_target);
                    }
                    scratch.child_values = child_values;
                }
                for i in 0..target_len {
                    out[i] = (acc[i] * cw64) as f32;
                }
                scratch.chance_acc = acc;
                Ok(terminal_evals)
            }
            NodeLocalKind::Decision { player, actions } => {
                if actions == 1 {
                    return self.traverse_update_side_into(
                        node.children[0],
                        update_player,
                        oop_reach,
                        ip_reach,
                        average_weight,
                        config,
                        out,
                        scratch,
                    );
                }
                let acting_combos = match player {
                    Player::Oop => self.oop_combos.len(),
                    Player::Ip => self.ip_combos.len(),
                };
                let target_len = out.len();
                let mut strategies = std::mem::take(&mut scratch.strategies);
                let mut denominators = std::mem::take(&mut scratch.denominators);
                let node_ref = self.nodes[node_index].get();
                if let Some(ref locked) = node_ref.locked_strategy {
                    strategies.resize(locked.len(), 0.0);
                    strategies.copy_from_slice(locked);
                } else if is_predictive_variant(config.variant)
                    && node_ref.last_regret.len() == node_ref.regrets.len()
                {
                    let pred_discount = predictive_regret_discount(config.variant, average_weight);
                    current_strategies_predictive_action_major_into(
                        &node_ref.regrets,
                        &node_ref.last_regret,
                        pred_discount,
                        acting_combos,
                        actions,
                        &mut strategies,
                        &mut denominators,
                    );
                } else {
                    current_strategies_action_major_into(
                        &node_ref.regrets,
                        acting_combos,
                        actions,
                        &mut strategies,
                        &mut denominators,
                    );
                }
                if player != update_player {
                    out.fill(0.0);
                    let own_has_pos = match update_player {
                        Player::Oop => slice_has_positive(oop_reach),
                        Player::Ip => slice_has_positive(ip_reach),
                    };
                    if should_parallel_node(node, target_len) {
                        let results = match player {
                            Player::Oop => (0..actions)
                                .into_par_iter()
                                .map_init(
                                    || PooledNodeLocalScratch::new(self),
                                    |local_scratch, action| {
                                        let mut child_values = vec![0.0; target_len];
                                        let mut next_oop = vec![0.0; oop_reach.len()];
                                        strategy_reach_action_major_into(
                                            &mut next_oop,
                                            oop_reach,
                                            &strategies,
                                            acting_combos,
                                            actions,
                                            action,
                                        );
                                        if !own_has_pos && !slice_has_positive(&next_oop) {
                                            return Ok::<_, String>((child_values, 0));
                                        }
                                        let terminal_evals = self.traverse_update_side_into(
                                            node.children[action],
                                            update_player,
                                            &next_oop,
                                            ip_reach,
                                            average_weight,
                                            config,
                                            &mut child_values,
                                            local_scratch,
                                        )?;
                                        Ok::<_, String>((child_values, terminal_evals))
                                    },
                                )
                                .collect::<Result<Vec<_>, _>>(),
                            Player::Ip => (0..actions)
                                .into_par_iter()
                                .map_init(
                                    || PooledNodeLocalScratch::new(self),
                                    |local_scratch, action| {
                                        let mut child_values = vec![0.0; target_len];
                                        let mut next_ip = vec![0.0; ip_reach.len()];
                                        strategy_reach_action_major_into(
                                            &mut next_ip,
                                            ip_reach,
                                            &strategies,
                                            acting_combos,
                                            actions,
                                            action,
                                        );
                                        if !own_has_pos && !slice_has_positive(&next_ip) {
                                            return Ok::<_, String>((child_values, 0));
                                        }
                                        let terminal_evals = self.traverse_update_side_into(
                                            node.children[action],
                                            update_player,
                                            oop_reach,
                                            &next_ip,
                                            average_weight,
                                            config,
                                            &mut child_values,
                                            local_scratch,
                                        )?;
                                        Ok::<_, String>((child_values, terminal_evals))
                                    },
                                )
                                .collect::<Result<Vec<_>, _>>(),
                        }?;
                        let mut terminal_evals = 0usize;
                        for (child_values, child_terminal_evals) in results {
                            terminal_evals += child_terminal_evals;
                            add_slice(out, &child_values);
                        }
                        scratch.strategies = strategies;
                        scratch.denominators = denominators;
                        return Ok(terminal_evals);
                    }
                    let mut terminal_evals = 0usize;
                    let mut child_values = std::mem::take(&mut scratch.child_values);
                    child_values.resize(target_len, 0.0);
                    match player {
                        Player::Oop => {
                            let mut next_oop = std::mem::take(&mut scratch.next_oop);
                            next_oop.resize(oop_reach.len(), 0.0);
                            for action in 0..actions {
                                let child = self.nodes[node_index].get().children[action];
                                strategy_reach_action_major_into(
                                    &mut next_oop,
                                    oop_reach,
                                    &strategies,
                                    acting_combos,
                                    actions,
                                    action,
                                );
                                if !own_has_pos && !slice_has_positive(&next_oop) {
                                    continue;
                                }
                                terminal_evals += self.traverse_update_side_into(
                                    child,
                                    update_player,
                                    &next_oop,
                                    ip_reach,
                                    average_weight,
                                    config,
                                    &mut child_values,
                                    scratch,
                                )?;
                                add_slice(out, &child_values);
                            }
                            scratch.next_oop = next_oop;
                        }
                        Player::Ip => {
                            let mut next_ip = std::mem::take(&mut scratch.next_ip);
                            next_ip.resize(ip_reach.len(), 0.0);
                            for action in 0..actions {
                                let child = self.nodes[node_index].get().children[action];
                                strategy_reach_action_major_into(
                                    &mut next_ip,
                                    ip_reach,
                                    &strategies,
                                    acting_combos,
                                    actions,
                                    action,
                                );
                                if !own_has_pos && !slice_has_positive(&next_ip) {
                                    continue;
                                }
                                terminal_evals += self.traverse_update_side_into(
                                    child,
                                    update_player,
                                    oop_reach,
                                    &next_ip,
                                    average_weight,
                                    config,
                                    &mut child_values,
                                    scratch,
                                )?;
                                add_slice(out, &child_values);
                            }
                            scratch.next_ip = next_ip;
                        }
                    }
                    scratch.child_values = child_values;
                    scratch.strategies = strategies;
                    scratch.denominators = denominators;
                    return Ok(terminal_evals);
                }

                let mut action_values = std::mem::take(&mut scratch.action_values);
                action_values.resize(actions * target_len, 0.0);
                let terminal_evals = if should_parallel_node(node, target_len) {
                    match player {
                        Player::Oop => action_values
                            .par_chunks_mut(target_len)
                            .enumerate()
                            .map_init(
                                || PooledNodeLocalScratch::new(self),
                                |local_scratch, (action, action_out)| {
                                    let next_oop = if config.average_strategy
                                        == RealCfrAverageStrategy::ReachWeighted
                                        || self.leaf_evaluator.is_some()
                                    {
                                        let mut next_oop = vec![0.0; oop_reach.len()];
                                        strategy_reach_action_major_into(
                                            &mut next_oop,
                                            oop_reach,
                                            &strategies,
                                            acting_combos,
                                            actions,
                                            action,
                                        );
                                        next_oop
                                    } else {
                                        Vec::new()
                                    };
                                    let child_oop = if config.average_strategy
                                        == RealCfrAverageStrategy::ReachWeighted
                                        || self.leaf_evaluator.is_some()
                                    {
                                        &next_oop
                                    } else {
                                        oop_reach
                                    };
                                    self.traverse_update_side_into(
                                        node.children[action],
                                        update_player,
                                        child_oop,
                                        ip_reach,
                                        average_weight,
                                        config,
                                        action_out,
                                        local_scratch,
                                    )
                                },
                            )
                            .collect::<Result<Vec<_>, _>>()?
                            .into_iter()
                            .sum(),
                        Player::Ip => action_values
                            .par_chunks_mut(target_len)
                            .enumerate()
                            .map_init(
                                || PooledNodeLocalScratch::new(self),
                                |local_scratch, (action, action_out)| {
                                    let next_ip = if config.average_strategy
                                        == RealCfrAverageStrategy::ReachWeighted
                                        || self.leaf_evaluator.is_some()
                                    {
                                        let mut next_ip = vec![0.0; ip_reach.len()];
                                        strategy_reach_action_major_into(
                                            &mut next_ip,
                                            ip_reach,
                                            &strategies,
                                            acting_combos,
                                            actions,
                                            action,
                                        );
                                        next_ip
                                    } else {
                                        Vec::new()
                                    };
                                    let child_ip = if config.average_strategy
                                        == RealCfrAverageStrategy::ReachWeighted
                                        || self.leaf_evaluator.is_some()
                                    {
                                        &next_ip
                                    } else {
                                        ip_reach
                                    };
                                    self.traverse_update_side_into(
                                        node.children[action],
                                        update_player,
                                        oop_reach,
                                        child_ip,
                                        average_weight,
                                        config,
                                        action_out,
                                        local_scratch,
                                    )
                                },
                            )
                            .collect::<Result<Vec<_>, _>>()?
                            .into_iter()
                            .sum(),
                    }
                } else {
                    let mut terminal_evals = 0usize;
                    match player {
                        Player::Oop => {
                            let mut next_oop = std::mem::take(&mut scratch.next_oop);
                            next_oop.resize(oop_reach.len(), 0.0);
                            for action in 0..actions {
                                let child = self.nodes[node_index].get().children[action];
                                let child_oop = if config.average_strategy
                                    == RealCfrAverageStrategy::ReachWeighted
                                    || self.leaf_evaluator.is_some()
                                {
                                    strategy_reach_action_major_into(
                                        &mut next_oop,
                                        oop_reach,
                                        &strategies,
                                        acting_combos,
                                        actions,
                                        action,
                                    );
                                    &next_oop
                                } else {
                                    oop_reach
                                };
                                terminal_evals += self.traverse_update_side_into(
                                    child,
                                    update_player,
                                    child_oop,
                                    ip_reach,
                                    average_weight,
                                    config,
                                    &mut action_values
                                        [action * target_len..(action + 1) * target_len],
                                    scratch,
                                )?;
                            }
                            scratch.next_oop = next_oop;
                        }
                        Player::Ip => {
                            let mut next_ip = std::mem::take(&mut scratch.next_ip);
                            next_ip.resize(ip_reach.len(), 0.0);
                            for action in 0..actions {
                                let child = self.nodes[node_index].get().children[action];
                                let child_ip = if config.average_strategy
                                    == RealCfrAverageStrategy::ReachWeighted
                                    || self.leaf_evaluator.is_some()
                                {
                                    strategy_reach_action_major_into(
                                        &mut next_ip,
                                        ip_reach,
                                        &strategies,
                                        acting_combos,
                                        actions,
                                        action,
                                    );
                                    &next_ip
                                } else {
                                    ip_reach
                                };
                                terminal_evals += self.traverse_update_side_into(
                                    child,
                                    update_player,
                                    oop_reach,
                                    child_ip,
                                    average_weight,
                                    config,
                                    &mut action_values
                                        [action * target_len..(action + 1) * target_len],
                                    scratch,
                                )?;
                            }
                            scratch.next_ip = next_ip;
                        }
                    }
                    terminal_evals
                };
                combine_acting_action_major_values(out, &action_values, &strategies, actions);
                let own_reach = match player {
                    Player::Oop => oop_reach,
                    Player::Ip => ip_reach,
                };
                let factors = NodeLocalUpdateFactors::new(
                    config.variant,
                    average_weight,
                    config.average_strategy,
                );
                let node_mut = self.nodes[node_index].get_mut();
                if node_mut.locked_strategy.is_none() {
                    if is_predictive_variant(config.variant)
                        && node_mut.last_regret.len() != node_mut.regrets.len()
                    {
                        node_mut.last_regret.resize(node_mut.regrets.len(), 0.0);
                    }
                    let root_combos = match player {
                        Player::Oop => &self.oop_combos,
                        Player::Ip => &self.ip_combos,
                    };
                    apply_node_local_updates_action_major(
                        &mut node_mut.regrets,
                        &mut node_mut.last_regret,
                        &mut node_mut.strategy_sum,
                        &action_values,
                        out,
                        &strategies,
                        own_reach,
                        root_combos,
                        acting_combos,
                        actions,
                        &factors,
                    );
                }
                scratch.action_values = action_values;
                scratch.strategies = strategies;
                scratch.denominators = denominators;
                Ok(terminal_evals)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_side_into(
        &self,
        node_index: usize,
        value_player: Player,
        own_reach: &[f32],
        opponent_reach: &[f32],
        mode: NodeLocalEvaluationMode,
        out: &mut [f32],
        scratch: &mut NodeLocalScratch,
    ) -> Result<usize, String> {
        let node = self.nodes[node_index].get();
        match node.kind {
            NodeLocalKind::Terminal {
                reason,
                folding_player,
            } => {
                let (oop_reach, ip_reach) = match value_player {
                    Player::Oop => (own_reach, opponent_reach),
                    Player::Ip => (opponent_reach, own_reach),
                };
                self.terminal_side_into(
                    node_index,
                    value_player,
                    reason,
                    folding_player,
                    oop_reach,
                    ip_reach,
                    out,
                    scratch,
                )
            }
            NodeLocalKind::Chance => {
                let cw64 = 1.0 / (chance_divisor_for_live_pair(node.chance_concrete_events) as f64);
                let target_len = out.len();
                let mut acc = vec![0.0f64; target_len];
                if should_parallel_node(node, target_len) {
                    let n_children = node.children.len();
                    let mut all_child_values = vec![0.0f32; n_children * target_len];
                    let evals_per_child = all_child_values
                        .par_chunks_mut(target_len)
                        .enumerate()
                        .map_init(
                            || PooledNodeLocalScratch::new(self),
                            |local_scratch, (action_index, child_out)| {
                                let child = node.children[action_index];
                                self.evaluate_side_into(
                                    child,
                                    value_player,
                                    own_reach,
                                    opponent_reach,
                                    mode,
                                    child_out,
                                    local_scratch,
                                )
                            },
                        )
                        .collect::<Result<Vec<usize>, String>>()?;
                    for (action_index, child_values) in
                        all_child_values.chunks_exact(target_len).enumerate()
                    {
                        for code in &node.chance_permutation_codes[action_index] {
                            let maps = self.combo_permutations.get(code).ok_or_else(|| {
                                "chance isomorphism permutation is missing combo maps".to_string()
                            })?;
                            let source_to_target = match value_player {
                                Player::Oop => &maps.oop_source_to_target,
                                Player::Ip => &maps.ip_source_to_target,
                            };
                            add_permuted_slice_f64(&mut acc, child_values, source_to_target);
                        }
                    }
                    for i in 0..target_len {
                        out[i] = (acc[i] * cw64) as f32;
                    }
                    return Ok(evals_per_child.into_iter().sum());
                }
                let mut child_values = std::mem::take(&mut scratch.child_values);
                child_values.resize(out.len(), 0.0);
                let mut terminal_evals = 0usize;
                for (action_index, child) in node.children.iter().copied().enumerate() {
                    terminal_evals += self.evaluate_side_into(
                        child,
                        value_player,
                        own_reach,
                        opponent_reach,
                        mode,
                        &mut child_values,
                        scratch,
                    )?;
                    for code in &node.chance_permutation_codes[action_index] {
                        let maps = self.combo_permutations.get(code).ok_or_else(|| {
                            "chance isomorphism permutation is missing combo maps".to_string()
                        })?;
                        let source_to_target = match value_player {
                            Player::Oop => &maps.oop_source_to_target,
                            Player::Ip => &maps.ip_source_to_target,
                        };
                        add_permuted_slice_f64(&mut acc, &child_values, source_to_target);
                    }
                }
                for i in 0..target_len {
                    out[i] = (acc[i] * cw64) as f32;
                }
                scratch.child_values = child_values;
                Ok(terminal_evals)
            }
            NodeLocalKind::Decision { player, actions } => {
                if actions == 1 {
                    return self.evaluate_side_into(
                        node.children[0],
                        value_player,
                        own_reach,
                        opponent_reach,
                        mode,
                        out,
                        scratch,
                    );
                }
                let acting_combos = match player {
                    Player::Oop => self.oop_combos.len(),
                    Player::Ip => self.ip_combos.len(),
                };
                let mut strategies = std::mem::take(&mut scratch.strategies);
                let mut denominators = std::mem::take(&mut scratch.denominators);
                average_strategies_action_major_into(
                    &node.strategy_sum,
                    acting_combos,
                    actions,
                    &mut strategies,
                    &mut denominators,
                );

                let target_len = out.len();
                let mut action_values = std::mem::take(&mut scratch.action_values);
                action_values.resize(actions * target_len, 0.0);
                let track_own = self.leaf_evaluator.is_some();
                if player == value_player {
                    let terminal_evals = if should_parallel_node(node, target_len) {
                        action_values
                            .par_chunks_mut(target_len)
                            .enumerate()
                            .map_init(
                                || PooledNodeLocalScratch::new(self),
                                |local_scratch, (action, action_out)| {
                                    if track_own {
                                        let mut next_own = vec![0.0; own_reach.len()];
                                        strategy_reach_action_major_into(
                                            &mut next_own,
                                            own_reach,
                                            &strategies,
                                            acting_combos,
                                            actions,
                                            action,
                                        );
                                        self.evaluate_side_into(
                                            node.children[action],
                                            value_player,
                                            &next_own,
                                            opponent_reach,
                                            mode,
                                            action_out,
                                            local_scratch,
                                        )
                                    } else {
                                        self.evaluate_side_into(
                                            node.children[action],
                                            value_player,
                                            own_reach,
                                            opponent_reach,
                                            mode,
                                            action_out,
                                            local_scratch,
                                        )
                                    }
                                },
                            )
                            .collect::<Result<Vec<_>, _>>()?
                            .into_iter()
                            .sum()
                    } else {
                        let mut next_own = if track_own {
                            match player {
                                Player::Oop => std::mem::take(&mut scratch.next_oop),
                                Player::Ip => std::mem::take(&mut scratch.next_ip),
                            }
                        } else {
                            Vec::new()
                        };
                        if track_own {
                            next_own.resize(own_reach.len(), 0.0);
                        }
                        let mut terminal_evals = 0usize;
                        for action in 0..actions {
                            let child_own = if track_own {
                                strategy_reach_action_major_into(
                                    &mut next_own,
                                    own_reach,
                                    &strategies,
                                    acting_combos,
                                    actions,
                                    action,
                                );
                                next_own.as_slice()
                            } else {
                                own_reach
                            };
                            terminal_evals += self.evaluate_side_into(
                                node.children[action],
                                value_player,
                                child_own,
                                opponent_reach,
                                mode,
                                &mut action_values[action * target_len..(action + 1) * target_len],
                                scratch,
                            )?;
                        }
                        if track_own {
                            match player {
                                Player::Oop => scratch.next_oop = next_own,
                                Player::Ip => scratch.next_ip = next_own,
                            }
                        }
                        terminal_evals
                    };
                    match mode {
                        NodeLocalEvaluationMode::Profile => combine_acting_action_major_values(
                            out,
                            &action_values,
                            &strategies,
                            actions,
                        ),
                        NodeLocalEvaluationMode::BestResponse => {
                            combine_best_response_action_major_values(out, &action_values, actions)
                        }
                    }
                    scratch.action_values = action_values;
                    scratch.strategies = strategies;
                    scratch.denominators = denominators;
                    return Ok(terminal_evals);
                }

                let terminal_evals = if should_parallel_node(node, target_len) {
                    let results = (0..actions)
                        .into_par_iter()
                        .map_init(
                            || PooledNodeLocalScratch::new(self),
                            |local_scratch, action| {
                                let mut child_values = vec![0.0; target_len];
                                let mut next_opponent = vec![0.0; opponent_reach.len()];
                                strategy_reach_action_major_into(
                                    &mut next_opponent,
                                    opponent_reach,
                                    &strategies,
                                    acting_combos,
                                    actions,
                                    action,
                                );
                                let terminal_evals = self.evaluate_side_into(
                                    node.children[action],
                                    value_player,
                                    own_reach,
                                    &next_opponent,
                                    mode,
                                    &mut child_values,
                                    local_scratch,
                                )?;
                                Ok::<_, String>((action, child_values, terminal_evals))
                            },
                        )
                        .collect::<Result<Vec<_>, _>>()?;
                    let mut terminal_evals = 0usize;
                    for (action, child_values, child_terminal_evals) in results {
                        terminal_evals += child_terminal_evals;
                        action_values[action * target_len..(action + 1) * target_len]
                            .copy_from_slice(&child_values);
                    }
                    terminal_evals
                } else {
                    let mut next_opponent = match player {
                        Player::Oop => std::mem::take(&mut scratch.next_oop),
                        Player::Ip => std::mem::take(&mut scratch.next_ip),
                    };
                    next_opponent.resize(opponent_reach.len(), 0.0);
                    let mut terminal_evals = 0usize;
                    for action in 0..actions {
                        strategy_reach_action_major_into(
                            &mut next_opponent,
                            opponent_reach,
                            &strategies,
                            acting_combos,
                            actions,
                            action,
                        );
                        terminal_evals += self.evaluate_side_into(
                            node.children[action],
                            value_player,
                            own_reach,
                            &next_opponent,
                            mode,
                            &mut action_values[action * target_len..(action + 1) * target_len],
                            scratch,
                        )?;
                    }
                    match player {
                        Player::Oop => scratch.next_oop = next_opponent,
                        Player::Ip => scratch.next_ip = next_opponent,
                    }
                    terminal_evals
                };
                combine_nonacting_action_major_values(out, &action_values, actions);
                scratch.action_values = action_values;
                scratch.strategies = strategies;
                scratch.denominators = denominators;
                Ok(terminal_evals)
            }
        }
    }

    fn collect_node(&mut self, public_node: usize, board: &Board) -> Result<usize, String> {
        let key = (public_node, ordered_board_key(board));
        if let Some(index) = self.node_by_key.get(&key) {
            return Ok(*index);
        }

        let index = self.nodes.len();
        self.node_by_key.insert(key, index);
        self.nodes.push(NodeLocalNodeCell::new(NodeLocalNode {
            public_node,
            board: board.clone(),
            pot: 0,
            oop_total_commit: 0,
            ip_total_commit: 0,
            oop_stack: 0,
            ip_stack: 0,
            can_donk: false,
            kind: NodeLocalKind::Terminal {
                reason: TerminalReason::Showdown,
                folding_player: Player::Oop,
            },
            children: Vec::new(),
            chance_concrete_events: 0,
            chance_permutation_codes: Vec::new(),
            terminal_cache_indices: Vec::new(),
            fold_cache_index: None,
            regrets: Vec::new(),
            last_regret: Vec::new(),
            strategy_sum: Vec::new(),
            locked_strategy: None,
        }));

        let public = self
            .tree
            .nodes
            .get(public_node)
            .ok_or_else(|| "public node index is out of bounds".to_string())?
            .clone();

        let kind;
        let mut children = Vec::new();
        let mut chance_concrete_events = 0usize;
        let mut chance_permutation_codes = Vec::new();
        let mut terminal_cache_indices = Vec::new();
        let mut fold_cache_index = None;
        let mut regrets = Vec::new();
        let mut strategy_sum = Vec::new();

        match public.kind {
            PublicNodeKind::Terminal { reason } => {
                kind = NodeLocalKind::Terminal {
                    reason,
                    folding_player: public.state.player,
                };
                match reason {
                    TerminalReason::Fold => {
                        fold_cache_index = Some(self.fold_cache_index(board));
                    }
                    TerminalReason::Showdown => {
                        if board.cards().len() >= 4 {
                            for terminal_board in terminal_boards(board)? {
                                let index = self
                                    .terminal_cache_index_by_key
                                    .get(&unordered_board_key(&terminal_board))
                                    .copied()
                                    .ok_or_else(|| "terminal board is outside cache".to_string())?;
                                terminal_cache_indices.push(index);
                            }
                        }
                    }
                    TerminalReason::AllIn => {
                        if board.cards().len() >= 4 {
                            for terminal_board in terminal_boards(board)? {
                                let index = self
                                    .terminal_cache_index_by_key
                                    .get(&unordered_board_key(&terminal_board))
                                    .copied()
                                    .ok_or_else(|| "terminal board is outside cache".to_string())?;
                                terminal_cache_indices.push(index);
                            }
                        }
                    }
                    TerminalReason::Leaf => {
                        if self.leaf_evaluator.is_none() && board.cards().len() >= 4 {
                            for terminal_board in terminal_boards(board)? {
                                let index = self
                                    .terminal_cache_index_by_key
                                    .get(&unordered_board_key(&terminal_board))
                                    .copied()
                                    .ok_or_else(|| "terminal board is outside cache".to_string())?;
                                terminal_cache_indices.push(index);
                            }
                        }
                    }
                }
            }
            PublicNodeKind::Chance(chance) => {
                kind = NodeLocalKind::Chance;
                if public.children.len() != chance.cards.len()
                    || chance.child_permutation_codes.len() != chance.cards.len()
                {
                    return Err("chance node has inconsistent child metadata".to_string());
                }
                chance_concrete_events = chance
                    .child_permutation_codes
                    .iter()
                    .map(Vec::len)
                    .sum::<usize>();
                for ((child, card), permutation_codes) in public
                    .children
                    .iter()
                    .copied()
                    .zip(chance.cards.iter().copied())
                    .zip(chance.child_permutation_codes)
                {
                    children.push(self.collect_node(child, &board.push(card)?)?);
                    chance_permutation_codes.push(permutation_codes);
                }
            }
            PublicNodeKind::Decision { player, actions } => {
                kind = NodeLocalKind::Decision {
                    player,
                    actions: actions.len(),
                };
                for child in public.children {
                    children.push(self.collect_node(child, board)?);
                }
                if !actions.is_empty() {
                    let combos = match player {
                        Player::Oop => self.oop_combos.len(),
                        Player::Ip => self.ip_combos.len(),
                    };
                    let slots = combos * actions.len();
                    regrets.resize(slots, 0.0);
                    strategy_sum.resize(slots, 0.0);
                    if actions.len() > 1 {
                        self.action_slots += slots;
                        self.decision_states += 1;
                    }
                }
            }
        }

        let root_oop_stack = self.tree.nodes[0].state.oop_stack;
        let root_ip_stack = self.tree.nodes[0].state.ip_stack;
        let node = self.nodes[index].get_mut();
        node.pot = public.state.pot;
        node.oop_total_commit = root_oop_stack.saturating_sub(public.state.oop_stack);
        node.ip_total_commit = root_ip_stack.saturating_sub(public.state.ip_stack);
        node.oop_stack = public.state.oop_stack;
        node.ip_stack = public.state.ip_stack;
        node.can_donk = public.state.can_donk;
        node.kind = kind;
        node.children = children;
        node.chance_concrete_events = chance_concrete_events;
        node.chance_permutation_codes = chance_permutation_codes;
        node.terminal_cache_indices = terminal_cache_indices;
        node.fold_cache_index = fold_cache_index;
        node.regrets = regrets;
        node.strategy_sum = strategy_sum;
        Ok(index)
    }

    fn fold_cache_index(&mut self, board: &Board) -> usize {
        let key = ordered_board_key(board);
        if let Some(index) = self.fold_cache_index_by_key.get(&key) {
            return *index;
        }
        let index = self.fold_cache.len();
        self.fold_cache_index_by_key.insert(key, index);
        self.fold_cache.push(NodeLocalFoldCache {
            oop_live_targets: live_combo_targets(&self.oop_combos, board),
            ip_live_targets: live_combo_targets(&self.ip_combos, board),
        });
        index
    }

    #[allow(clippy::too_many_arguments)]
    fn terminal_side_into(
        &self,
        node_index: usize,
        update_player: Player,
        reason: TerminalReason,
        folding_player: Player,
        oop_reach: &[f32],
        ip_reach: &[f32],
        out: &mut [f32],
        scratch: &mut NodeLocalScratch,
    ) -> Result<usize, String> {
        let node = self.nodes[node_index].get();
        match reason {
            TerminalReason::Fold => {
                if self.profile_enabled {
                    self.profile.fold_calls.fetch_add(1, Ordering::Relaxed);
                }
                let started = self.profile_enabled.then(Instant::now);
                self.fold_side_into(
                    node_index,
                    node,
                    node.pot,
                    update_player,
                    folding_player,
                    oop_reach,
                    ip_reach,
                    out,
                );
                if let Some(started) = started {
                    self.profile.fold_ns.fetch_add(
                        started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                        Ordering::Relaxed,
                    );
                }
                Ok(0)
            }
            TerminalReason::Leaf => {
                if let Some(evaluator) = &self.leaf_evaluator {
                    let ctx = LeafEvalContext {
                        board: &node.board,
                        pot: node.pot,
                        oop_total_commit: node.oop_total_commit,
                        ip_total_commit: node.ip_total_commit,
                        oop_stack: node.oop_stack,
                        ip_stack: node.ip_stack,
                        can_donk: node.can_donk,
                        rake: self.rake,
                        update_player,
                        oop_combos: &self.oop_combos,
                        ip_combos: &self.ip_combos,
                        oop_reach,
                        ip_reach,
                    };
                    if let Some(hc) = self
                        .leaf_hu_curves
                        .get(node_index)
                        .and_then(|c| c.as_ref())
                    {
                        evaluator.evaluate_leaf_with_hu_curve(&ctx, hc, out)?;
                    } else if let Some(curve) = self
                        .leaf_utility_curves
                        .get(node_index)
                        .and_then(|c| c.as_ref())
                    {
                        evaluator.evaluate_leaf_with_curve(&ctx, curve, out)?;
                    } else {
                        evaluator.evaluate_leaf(&ctx, out)?;
                    }
                    Ok(1)
                } else {
                    self.showdown_side_into(
                        node_index,
                        node.pot,
                        update_player,
                        oop_reach,
                        ip_reach,
                        out,
                        scratch,
                    )
                }
            }
            TerminalReason::Showdown | TerminalReason::AllIn => {
                if self.profile_enabled {
                    self.profile.showdown_calls.fetch_add(1, Ordering::Relaxed);
                    match reason {
                        TerminalReason::Showdown => {
                            self.profile
                                .showdown_only_calls
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        TerminalReason::AllIn => {
                            self.profile.allin_calls.fetch_add(1, Ordering::Relaxed);
                            match node.board.cards().len() {
                                3 => {
                                    self.profile
                                        .allin_flop_calls
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                4 => {
                                    self.profile
                                        .allin_turn_calls
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                5 => {
                                    self.profile
                                        .allin_river_calls
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                _ => {}
                            }
                        }
                        TerminalReason::Fold | TerminalReason::Leaf => {}
                    }
                }
                let started = self.profile_enabled.then(Instant::now);
                let result = self.showdown_side_into(
                    node_index,
                    node.pot,
                    update_player,
                    oop_reach,
                    ip_reach,
                    out,
                    scratch,
                );
                if let Some(started) = started {
                    let elapsed_ns = started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
                    self.profile
                        .showdown_ns
                        .fetch_add(elapsed_ns, Ordering::Relaxed);
                    match reason {
                        TerminalReason::Showdown => {
                            self.profile
                                .showdown_only_ns
                                .fetch_add(elapsed_ns, Ordering::Relaxed);
                        }
                        TerminalReason::AllIn => {
                            self.profile
                                .allin_ns
                                .fetch_add(elapsed_ns, Ordering::Relaxed);
                            match node.board.cards().len() {
                                3 => {
                                    self.profile
                                        .allin_flop_ns
                                        .fetch_add(elapsed_ns, Ordering::Relaxed);
                                }
                                4 => {
                                    self.profile
                                        .allin_turn_ns
                                        .fetch_add(elapsed_ns, Ordering::Relaxed);
                                }
                                5 => {
                                    self.profile
                                        .allin_river_ns
                                        .fetch_add(elapsed_ns, Ordering::Relaxed);
                                }
                                _ => {}
                            }
                        }
                        TerminalReason::Fold | TerminalReason::Leaf => {}
                    }
                }
                result
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_side_into(
        &self,
        node_index: usize,
        node: &NodeLocalNode,
        pot: u32,
        update_player: Player,
        folding_player: Player,
        oop_reach: &[f32],
        ip_reach: &[f32],
        out: &mut [f32],
    ) {
        let payoff = if self.icm.is_some() {
            let (u_o, u_i) = self.icm_fold_cache[node_index];
            match update_player {
                Player::Oop => u_o,
                Player::Ip => u_i,
            }
        } else {
            let update_commit = match update_player {
                Player::Oop => node.oop_total_commit,
                Player::Ip => node.ip_total_commit,
            } as f32;
            let is_preflop_fold = node.board.cards().is_empty();
            // Uncalled chips are returned rake-free; only the contested (matched) pot is raked.
            let contested_pot =
                pot.saturating_sub(node.oop_total_commit.abs_diff(node.ip_total_commit));
            let eff_pot = pot as f32 - self.rake.rake_for_pot(contested_pot, is_preflop_fold);
            if folding_player == update_player {
                -update_commit
            } else {
                eff_pot - update_commit
            }
        };
        self.fold_side_payoff_into(node, update_player, payoff, oop_reach, ip_reach, out);
    }

    fn fold_side_payoff_into(
        &self,
        node: &NodeLocalNode,
        update_player: Player,
        payoff: f32,
        oop_reach: &[f32],
        ip_reach: &[f32],
        out: &mut [f32],
    ) {
        if payoff == 0.0 {
            out.fill(0.0);
            return;
        }
        let fold_cache = node
            .fold_cache_index
            .and_then(|index| self.fold_cache.get(index))
            .expect("fold terminal node is missing fold cache");
        match update_player {
            Player::Oop => opponent_weights_for_fast_into(
                ip_reach,
                &self.oop_same_ip_combo_indices,
                &fold_cache.oop_live_targets,
                &fold_cache.ip_live_targets,
                payoff,
                out,
            ),
            Player::Ip => opponent_weights_for_fast_into(
                oop_reach,
                &self.ip_same_oop_combo_indices,
                &fold_cache.ip_live_targets,
                &fold_cache.oop_live_targets,
                payoff,
                out,
            ),
        }
    }

    fn showdown_side_into(
        &self,
        node_index: usize,
        pot: u32,
        update_player: Player,
        oop_reach: &[f32],
        ip_reach: &[f32],
        out: &mut [f32],
        scratch: &mut NodeLocalScratch,
    ) -> Result<usize, String> {
        let node = self.nodes[node_index].get();
        let (outcome_scale, net_offset, tie_bonus) = if self.icm.is_some() {
            let pair = self.icm_showdown_cache[node_index];
            match update_player {
                Player::Oop => pair[0],
                Player::Ip => pair[1],
            }
        } else {
            let eff_pot = pot as f32 - self.rake.rake_for_pot(pot, false);
            let own_commit = match update_player {
                Player::Oop => node.oop_total_commit,
                Player::Ip => node.ip_total_commit,
            } as f32;
            (eff_pot * 0.5, eff_pot * 0.5 - own_commit, 0.0)
        };
        self.showdown_side_linear_into(
            node_index,
            update_player,
            outcome_scale,
            net_offset,
            tie_bonus,
            oop_reach,
            ip_reach,
            out,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn showdown_side_linear_into(
        &self,
        node_index: usize,
        update_player: Player,
        outcome_scale: f32,
        net_offset: f32,
        tie_bonus: f32,
        oop_reach: &[f32],
        ip_reach: &[f32],
        out: &mut [f32],
        scratch: &mut NodeLocalScratch,
    ) -> Result<usize, String> {
        out.fill(0.0);
        if outcome_scale == 0.0 && net_offset == 0.0 && tie_bonus == 0.0 {
            return Ok(0);
        }
        let node = self.nodes[node_index].get();
        if node.board.cards().len() == 3 {
            if let Some(m) = &self.flop_allin_matrix {
                let win_scale = 2.0 * outcome_scale;
                let n_o = m.n_o;
                let n_i = m.n_i;
                match update_player {
                    Player::Oop => {
                        let base_offset = net_offset - outcome_scale;
                        let mut ip_tot = 0.0f32;
                        let mut ip_card = [0.0f32; 52];
                        for j in 0..n_i {
                            if !m.ip_live[j] {
                                continue;
                            }
                            let w = ip_reach[j];
                            if w != 0.0 {
                                let (c1, c2) = m.ip_cards[j];
                                ip_tot += w;
                                ip_card[c1] += w;
                                ip_card[c2] += w;
                            }
                        }
                        if ip_tot > 0.0 {
                            for i in 0..n_o {
                                if !m.oop_live[i] {
                                    continue;
                                }
                                let (c1, c2) = m.oop_cards[i];
                                let same = self.oop_same_ip_combo_indices[i]
                                    .map_or(0.0, |j| ip_reach[j]);
                                let compat = (ip_tot - ip_card[c1] - ip_card[c2] + same).max(0.0);
                                let row = &m.eq_oop[i * n_i..(i + 1) * n_i];
                                let mut win_mass = 0.0f32;
                                for j in 0..n_i {
                                    win_mass += row[j] * ip_reach[j];
                                }
                                let mut val = win_scale * win_mass + base_offset * compat;
                                if tie_bonus != 0.0 {
                                    let trow = &m.tie_oop[i * n_i..(i + 1) * n_i];
                                    let mut tie_mass = 0.0f32;
                                    for j in 0..n_i {
                                        tie_mass += trow[j] * ip_reach[j];
                                    }
                                    val += tie_bonus * tie_mass;
                                }
                                out[i] = val;
                            }
                        }
                    }
                    Player::Ip => {
                        let win_pay = outcome_scale + net_offset;
                        let mut oop_tot = 0.0f32;
                        let mut oop_card = [0.0f32; 52];
                        let mut tie_acc = if tie_bonus != 0.0 {
                            vec![0.0f32; n_i]
                        } else {
                            Vec::new()
                        };
                        for i in 0..n_o {
                            if !m.oop_live[i] {
                                continue;
                            }
                            let w = oop_reach[i];
                            if w != 0.0 {
                                let (c1, c2) = m.oop_cards[i];
                                oop_tot += w;
                                oop_card[c1] += w;
                                oop_card[c2] += w;
                                let row = &m.eq_oop[i * n_i..(i + 1) * n_i];
                                for j in 0..n_i {
                                    out[j] += row[j] * w;
                                }
                                if tie_bonus != 0.0 {
                                    let trow = &m.tie_oop[i * n_i..(i + 1) * n_i];
                                    for j in 0..n_i {
                                        tie_acc[j] += trow[j] * w;
                                    }
                                }
                            }
                        }
                        if oop_tot > 0.0 {
                            for j in 0..n_i {
                                if !m.ip_live[j] {
                                    out[j] = 0.0;
                                    continue;
                                }
                                let (c1, c2) = m.ip_cards[j];
                                let same = self.ip_same_oop_combo_indices[j]
                                    .map_or(0.0, |i| oop_reach[i]);
                                let compat =
                                    (oop_tot - oop_card[c1] - oop_card[c2] + same).max(0.0);
                                let mut val = win_pay * compat - win_scale * out[j];
                                if tie_bonus != 0.0 {
                                    val += tie_bonus * tie_acc[j];
                                }
                                out[j] = val;
                            }
                        }
                    }
                }
                return Ok(1);
            }
        }
        let cache_indices = &node.terminal_cache_indices;
        if self.terminal_side_cache_enabled && tie_bonus == 0.0 {
            scratch.terminal_counts.resize(out.len(), 0.0);
            scratch.terminal_counts.fill(0.0);
            for cache_index in cache_indices {
                let cache = &self.terminal_cache[*cache_index];
                let prepared = &cache.prepared;
                let (opponent_reach, own_targets, board_targets) = match update_player {
                    Player::Oop => {
                        scratch
                            .terminal_ip_live
                            .resize(prepared.combos().len(), 0.0);
                        reach_on_targets_into(
                            &cache.ip_targets,
                            ip_reach,
                            &mut scratch.terminal_ip_live,
                        );
                        (
                            &scratch.terminal_ip_live,
                            &cache.oop_targets,
                            &cache.oop_board_targets_sorted,
                        )
                    }
                    Player::Ip => {
                        scratch
                            .terminal_oop_live
                            .resize(prepared.combos().len(), 0.0);
                        reach_on_targets_into(
                            &cache.oop_targets,
                            oop_reach,
                            &mut scratch.terminal_oop_live,
                        );
                        (
                            &scratch.terminal_oop_live,
                            &cache.ip_targets,
                            &cache.ip_board_targets_sorted,
                        )
                    }
                };
                terminal_side_cached_values(
                    &mut scratch.side_cache,
                    *cache_index,
                    match update_player {
                        Player::Oop => NodeLocalTerminalSide::Oop,
                        Player::Ip => NodeLocalTerminalSide::Ip,
                    },
                    prepared,
                    opponent_reach,
                    board_targets,
                    &mut scratch.terminal_values,
                    self.profile_enabled.then_some(&self.profile),
                )?;
                for target in own_targets {
                    let range_index = target.range_index as usize;
                    out[range_index] +=
                        scratch.terminal_values[target.board_index as usize] * outcome_scale;
                    scratch.terminal_counts[range_index] += 1.0;
                }
                add_terminal_net_offset(
                    opponent_reach,
                    match update_player {
                        Player::Oop => &cache.ip_targets,
                        Player::Ip => &cache.oop_targets,
                    },
                    own_targets,
                    match update_player {
                        Player::Oop => &self.oop_same_ip_combo_indices,
                        Player::Ip => &self.ip_same_oop_combo_indices,
                    },
                    net_offset,
                    out,
                );
            }
            let divisor = terminal_runout_count_for_live_combo(node.board.cards().len());
            for (value, count) in out.iter_mut().zip(&scratch.terminal_counts) {
                if *count > 0.0 {
                    *value /= divisor;
                }
            }
        } else {
            if node.board.cards().len() == 5 {
                let cache_index = cache_indices
                    .first()
                    .copied()
                    .ok_or_else(|| "river terminal node is missing terminal cache".to_string())?;
                let cache = &self.terminal_cache[cache_index];
                match update_player {
                    Player::Oop => {
                        terminal_side_river_targets_sorted_accumulate_with_scratch(
                            &cache.ip_river_targets_sorted,
                            ip_reach,
                            &cache.oop_river_targets_sorted,
                            &self.oop_same_ip_combo_indices,
                            outcome_scale,
                            net_offset,
                            tie_bonus,
                            out,
                            &mut scratch.active_river_opp,
                        );
                    }
                    Player::Ip => {
                        terminal_side_river_targets_sorted_accumulate_with_scratch(
                            &cache.oop_river_targets_sorted,
                            oop_reach,
                            &cache.ip_river_targets_sorted,
                            &self.ip_same_oop_combo_indices,
                            outcome_scale,
                            net_offset,
                            tie_bonus,
                            out,
                            &mut scratch.active_river_opp,
                        );
                    }
                }
            } else {
                let mut acc = vec![0.0f64; out.len()];
                for cache_index in cache_indices {
                    let cache = &self.terminal_cache[*cache_index];
                    match update_player {
                        Player::Oop => {
                            terminal_side_range_targets_sorted_accumulate_f64(
                                &cache.ip_targets_sorted,
                                ip_reach,
                                &cache.oop_targets_sorted,
                                &self.oop_same_ip_combo_indices,
                                outcome_scale,
                                net_offset,
                                tie_bonus,
                                &mut acc,
                            );
                        }
                        Player::Ip => {
                            terminal_side_range_targets_sorted_accumulate_f64(
                                &cache.oop_targets_sorted,
                                oop_reach,
                                &cache.ip_targets_sorted,
                                &self.ip_same_oop_combo_indices,
                                outcome_scale,
                                net_offset,
                                tie_bonus,
                                &mut acc,
                            );
                        }
                    }
                }
                let divisor = terminal_runout_count_for_live_combo(node.board.cards().len()) as f64;
                for (dst, &v) in out.iter_mut().zip(&acc) {
                    *dst = (v / divisor) as f32;
                }
                return Ok(cache_indices.len());
            }
            let divisor = terminal_runout_count_for_live_combo(node.board.cards().len());
            for value in out {
                *value /= divisor;
            }
        }
        Ok(cache_indices.len())
    }
}

fn ordered_board_key(board: &Board) -> u64 {
    board
        .cards()
        .iter()
        .fold(0u64, |key, card| (key << 6) | card.index() as u64)
}

fn should_parallel_node(node: &NodeLocalNode, value_len: usize) -> bool {
    node.board.cards().len() < 5 && node.children.len() > 1 && value_len >= 16
}

#[inline(always)]
fn slice_has_positive(slice: &[f32]) -> bool {
    slice.iter().any(|&v| v > 0.0)
}

#[inline(always)]
fn is_predictive_variant(variant: RealCfrVariant) -> bool {
    matches!(
        variant,
        RealCfrVariant::PcfrPlus { .. } | RealCfrVariant::PdcfrPlus { .. }
    )
}

#[inline(always)]
fn predictive_regret_discount(variant: RealCfrVariant, iteration_weight: f32) -> f32 {
    match variant {
        RealCfrVariant::PdcfrPlus { alpha, .. } => {
            dcfr_discount_for_exponent(iteration_weight, alpha)
        }
        _ => 1.0,
    }
}

impl NodeLocalScratch {
    fn new(solver: &NodeLocalCfrSolver) -> Self {
        if solver.profile_enabled {
            solver
                .profile
                .scratch_allocations
                .fetch_add(1, Ordering::Relaxed);
        }
        let prepared_len = solver
            .terminal_cache
            .first()
            .map(|c| c.prepared.combos().len())
            .unwrap_or(0);
        Self {
            strategies: Vec::new(),
            denominators: Vec::new(),
            child_values: Vec::new(),
            action_values: Vec::new(),
            next_oop: Vec::new(),
            next_ip: Vec::new(),
            chance_acc: Vec::new(),
            chance_all_children: Vec::new(),
            active_river_opp: Vec::new(),
            terminal_oop_live: vec![0.0; prepared_len],
            terminal_ip_live: vec![0.0; prepared_len],
            terminal_values: vec![0.0; prepared_len],
            terminal_counts: Vec::new(),
            side_cache: NodeLocalTerminalSideCache::default(),
        }
    }
}

fn current_strategies_predictive_action_major_into(
    regrets: &[f32],
    last_regret: &[f32],
    regret_discount: f32,
    combos: usize,
    actions: usize,
    strategies: &mut Vec<f32>,
    denominators: &mut Vec<f32>,
) {
    strategies.resize(regrets.len(), 0.0);
    denominators.resize(combos, 0.0);
    denominators.fill(0.0);
    if regret_discount == 1.0 {
        for ((strategy, &regret), &pred) in strategies
            .iter_mut()
            .zip(regrets)
            .zip(last_regret)
        {
            *strategy = (regret + pred).max(0.0);
        }
    } else {
        for ((strategy, &regret), &pred) in strategies
            .iter_mut()
            .zip(regrets)
            .zip(last_regret)
        {
            *strategy = (regret * regret_discount + pred).max(0.0);
        }
    }
    for action in 0..actions {
        for (denominator, strategy) in denominators
            .iter_mut()
            .zip(&strategies[action * combos..(action + 1) * combos])
        {
            *denominator += *strategy;
        }
    }
    let uniform = 1.0 / actions as f32;
    for action in 0..actions {
        for (strategy, denominator) in strategies[action * combos..(action + 1) * combos]
            .iter_mut()
            .zip(denominators.iter().copied())
        {
            *strategy = if denominator > 0.0 {
                *strategy / denominator
            } else {
                uniform
            };
        }
    }
}

fn current_strategies_action_major_into(
    regrets: &[f32],
    combos: usize,
    actions: usize,
    strategies: &mut Vec<f32>,
    denominators: &mut Vec<f32>,
) {
    strategies.resize(regrets.len(), 0.0);
    denominators.resize(combos, 0.0);
    denominators.fill(0.0);
    for (strategy, regret) in strategies.iter_mut().zip(regrets) {
        *strategy = regret.max(0.0);
    }
    for action in 0..actions {
        for (denominator, strategy) in denominators
            .iter_mut()
            .zip(&strategies[action * combos..(action + 1) * combos])
        {
            *denominator += *strategy;
        }
    }
    let uniform = 1.0 / actions as f32;
    for action in 0..actions {
        for (strategy, denominator) in strategies[action * combos..(action + 1) * combos]
            .iter_mut()
            .zip(denominators.iter().copied())
        {
            *strategy = if denominator > 0.0 {
                *strategy / denominator
            } else {
                uniform
            };
        }
    }
}

fn average_strategies_action_major_into(
    strategy_sum: &[f32],
    combos: usize,
    actions: usize,
    strategies: &mut Vec<f32>,
    denominators: &mut Vec<f32>,
) {
    strategies.resize(strategy_sum.len(), 0.0);
    denominators.resize(combos, 0.0);
    denominators.fill(0.0);
    strategies.copy_from_slice(strategy_sum);
    for action in 0..actions {
        let row = &strategies[action * combos..(action + 1) * combos];
        for (denominator, value) in denominators.iter_mut().zip(row) {
            *denominator += *value;
        }
    }
    let uniform = 1.0 / actions as f32;
    for action in 0..actions {
        let row = &mut strategies[action * combos..(action + 1) * combos];
        for (strategy, denominator) in row.iter_mut().zip(denominators.iter().copied()) {
            if denominator > 0.0 {
                *strategy /= denominator;
            } else {
                *strategy = uniform;
            }
        }
    }
}

fn uniform_strategies_action_major_into(combos: usize, actions: usize, strategies: &mut Vec<f32>) {
    let uniform = 1.0 / actions as f32;
    strategies.resize(combos * actions, uniform);
    strategies.fill(uniform);
}

fn strategy_reach_action_major_into(
    out: &mut [f32],
    reach: &[f32],
    strategies: &[f32],
    combos: usize,
    _actions: usize,
    action: usize,
) {
    let row = &strategies[action * combos..(action + 1) * combos];
    for ((out, reach), strategy) in out.iter_mut().zip(reach).zip(row) {
        *out = *reach * *strategy;
    }
}

fn combine_acting_action_major_values(
    out: &mut [f32],
    action_values: &[f32],
    strategies: &[f32],
    actions: usize,
) {
    out.fill(0.0);
    let combos = out.len();
    for action in 0..actions {
        let value_row = &action_values[action * combos..(action + 1) * combos];
        let strategy_row = &strategies[action * combos..(action + 1) * combos];
        for ((out, value), strategy) in out.iter_mut().zip(value_row).zip(strategy_row) {
            *out += *value * *strategy;
        }
    }
}

fn combine_best_response_action_major_values(
    out: &mut [f32],
    action_values: &[f32],
    actions: usize,
) {
    let combos = out.len();
    for combo in 0..combos {
        let mut best = f32::NEG_INFINITY;
        for action in 0..actions {
            best = best.max(action_values[action * combos + combo]);
        }
        out[combo] = best;
    }
}

fn combine_nonacting_action_major_values(out: &mut [f32], action_values: &[f32], actions: usize) {
    let combos = out.len();
    for combo in 0..combos {
        let mut value = 0.0;
        for action in 0..actions {
            value += action_values[action * combos + combo];
        }
        out[combo] = value;
    }
}

fn add_slice(out: &mut [f32], input: &[f32]) {
    for (out, input) in out.iter_mut().zip(input) {
        *out += *input;
    }
}

fn add_permuted_slice_f64(out: &mut [f64], input: &[f32], source_to_target: &[usize]) {
    for (source, target) in source_to_target.iter().copied().enumerate() {
        out[source] += input[target] as f64;
    }
}

fn add_permuted_scaled_slice(
    out: &mut [f32],
    input: &[f32],
    source_to_target: &[usize],
    scale: f32,
) {
    for (source, target) in source_to_target.iter().copied().enumerate() {
        out[source] += input[target] * scale;
    }
}

fn add_scaled_permuted_reach_to_target(
    out: &mut [f32],
    input: &[f32],
    source_to_target: &[usize],
    scale: f32,
) {
    for (source, target) in source_to_target.iter().copied().enumerate() {
        out[target] += input[source] * scale;
    }
}

fn zero_board_conflicts_into(reach: &mut [f32], combos: &[ComboWeight], board: &Board) {
    for (value, combo) in reach.iter_mut().zip(combos) {
        if board.contains(combo.first) || board.contains(combo.second) {
            *value = 0.0;
        }
    }
}

fn child_index_on_path(children: &[usize], target: usize) -> Option<usize> {
    if children.is_empty() {
        return None;
    }
    let index = children.partition_point(|child| *child <= target);
    if index == 0 {
        return None;
    }
    Some(index - 1)
}

#[derive(Debug, Clone, Copy)]
struct NodeLocalUpdateFactors {
    variant: RealCfrVariant,
    average_strategy: RealCfrAverageStrategy,
    positive_regret_discount: f32,
    negative_regret_discount: f32,
    strategy_discount: f32,
    iteration_weight: f32,
}

impl NodeLocalUpdateFactors {
    fn new(
        variant: RealCfrVariant,
        iteration_weight: f32,
        average_strategy: RealCfrAverageStrategy,
    ) -> Self {
        let (positive_regret_discount, negative_regret_discount, strategy_discount) = match variant
        {
            RealCfrVariant::CfrPlus => (1.0, 1.0, 1.0),
            RealCfrVariant::Dcfr { alpha, beta, gamma } => (
                dcfr_discount_for_exponent(iteration_weight, alpha),
                dcfr_discount_for_exponent(iteration_weight, beta),
                dcfr_strategy_discount(iteration_weight, gamma),
            ),
            RealCfrVariant::DcfrPlus { alpha, gamma } => (
                dcfr_discount_for_exponent(iteration_weight, alpha),
                dcfr_discount_for_exponent(iteration_weight, 0.0),
                dcfr_strategy_discount(iteration_weight, gamma),
            ),
            RealCfrVariant::PcfrPlus { gamma } => {
                (1.0, 1.0, dcfr_strategy_discount(iteration_weight, gamma))
            }
            RealCfrVariant::PdcfrPlus { alpha, gamma } => (
                dcfr_discount_for_exponent(iteration_weight, alpha),
                1.0,
                dcfr_strategy_discount(iteration_weight, gamma),
            ),
        };
        Self {
            variant,
            average_strategy,
            positive_regret_discount,
            negative_regret_discount,
            strategy_discount,
            iteration_weight,
        }
    }
}

fn update_single_regret(current: f32, delta: f32, factors: &NodeLocalUpdateFactors) -> f32 {
    match factors.variant {
        RealCfrVariant::CfrPlus => (current + delta).max(0.0),
        RealCfrVariant::Dcfr { .. } => {
            let discounted = if current >= 0.0 {
                current * factors.positive_regret_discount
            } else {
                current * factors.negative_regret_discount
            };
            discounted + delta
        }
        RealCfrVariant::DcfrPlus { .. } => {
            let discounted = current.max(0.0) * factors.positive_regret_discount;
            (discounted + delta).max(0.0)
        }
        RealCfrVariant::PcfrPlus { .. } => (current + delta).max(0.0),
        RealCfrVariant::PdcfrPlus { .. } => {
            let discounted = current.max(0.0) * factors.positive_regret_discount;
            (discounted + delta).max(0.0)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_node_local_updates_action_major(
    regrets: &mut [f32],
    last_regret: &mut [f32],
    strategy_sum: &mut [f32],
    action_values: &[f32],
    node_values: &[f32],
    strategies: &[f32],
    own_reach: &[f32],
    root_combos: &[ComboWeight],
    combos: usize,
    actions: usize,
    factors: &NodeLocalUpdateFactors,
) {
    match factors.variant {
        RealCfrVariant::CfrPlus => {
            for action in 0..actions {
                let offset = action * combos;
                let regret_row = &mut regrets[offset..offset + combos];
                let strategy_sum_row = &mut strategy_sum[offset..offset + combos];
                let action_value_row = &action_values[offset..offset + combos];
                let strategy_row = &strategies[offset..offset + combos];
                match factors.average_strategy {
                    RealCfrAverageStrategy::ReachWeighted => {
                        for c in 0..combos {
                            regret_row[c] =
                                (regret_row[c] + action_value_row[c] - node_values[c]).max(0.0);
                            let eff_r = if root_combos[c].weight <= 0.0 {
                                1.0
                            } else {
                                own_reach[c].max(1e-6 * root_combos[c].weight)
                            };
                            strategy_sum_row[c] +=
                                factors.iteration_weight * eff_r * strategy_row[c];
                        }
                    }
                    RealCfrAverageStrategy::Local => {
                        for ((((regret, strategy_sum), &action_value), &node_value), &strategy) in
                            regret_row
                                .iter_mut()
                                .zip(strategy_sum_row)
                                .zip(action_value_row)
                                .zip(node_values)
                                .zip(strategy_row)
                        {
                            *regret = (*regret + action_value - node_value).max(0.0);
                            *strategy_sum += factors.iteration_weight * strategy;
                        }
                    }
                }
            }
        }
        RealCfrVariant::Dcfr { .. } => {
            for action in 0..actions {
                let offset = action * combos;
                let regret_row = &mut regrets[offset..offset + combos];
                let strategy_sum_row = &mut strategy_sum[offset..offset + combos];
                let action_value_row = &action_values[offset..offset + combos];
                let strategy_row = &strategies[offset..offset + combos];
                match factors.average_strategy {
                    RealCfrAverageStrategy::ReachWeighted => {
                        for c in 0..combos {
                            let r = regret_row[c];
                            let regret_discount = if r >= 0.0 {
                                factors.positive_regret_discount
                            } else {
                                factors.negative_regret_discount
                            };
                            regret_row[c] =
                                r * regret_discount + action_value_row[c] - node_values[c];
                            let eff_r = if root_combos[c].weight <= 0.0 {
                                1.0
                            } else {
                                own_reach[c].max(1e-6 * root_combos[c].weight)
                            };
                            strategy_sum_row[c] = strategy_sum_row[c] * factors.strategy_discount
                                + eff_r * strategy_row[c];
                        }
                    }
                    RealCfrAverageStrategy::Local => {
                        for ((((regret, strategy_sum), &action_value), &node_value), &strategy) in
                            regret_row
                                .iter_mut()
                                .zip(strategy_sum_row)
                                .zip(action_value_row)
                                .zip(node_values)
                                .zip(strategy_row)
                        {
                            let regret_discount = if *regret >= 0.0 {
                                factors.positive_regret_discount
                            } else {
                                factors.negative_regret_discount
                            };
                            *regret = *regret * regret_discount + action_value - node_value;
                            *strategy_sum = *strategy_sum * factors.strategy_discount + strategy;
                        }
                    }
                }
            }
        }
        RealCfrVariant::DcfrPlus { .. } => {
            for action in 0..actions {
                let offset = action * combos;
                let regret_row = &mut regrets[offset..offset + combos];
                let strategy_sum_row = &mut strategy_sum[offset..offset + combos];
                let action_value_row = &action_values[offset..offset + combos];
                let strategy_row = &strategies[offset..offset + combos];
                match factors.average_strategy {
                    RealCfrAverageStrategy::ReachWeighted => {
                        for c in 0..combos {
                            regret_row[c] = (regret_row[c] * factors.positive_regret_discount
                                + action_value_row[c]
                                - node_values[c])
                                .max(0.0);
                            let eff_r = if root_combos[c].weight <= 0.0 {
                                1.0
                            } else {
                                own_reach[c].max(1e-6 * root_combos[c].weight)
                            };
                            strategy_sum_row[c] = strategy_sum_row[c] * factors.strategy_discount
                                + eff_r * strategy_row[c];
                        }
                    }
                    RealCfrAverageStrategy::Local => {
                        for ((((regret, strategy_sum), &action_value), &node_value), &strategy) in
                            regret_row
                                .iter_mut()
                                .zip(strategy_sum_row)
                                .zip(action_value_row)
                                .zip(node_values)
                                .zip(strategy_row)
                        {
                            *regret = (*regret * factors.positive_regret_discount + action_value
                                - node_value)
                                .max(0.0);
                            *strategy_sum = *strategy_sum * factors.strategy_discount + strategy;
                        }
                    }
                }
            }
        }
        RealCfrVariant::PcfrPlus { .. } | RealCfrVariant::PdcfrPlus { .. } => {
            let pos_disc = factors.positive_regret_discount;
            for action in 0..actions {
                let offset = action * combos;
                let regret_row = &mut regrets[offset..offset + combos];
                let last_row = &mut last_regret[offset..offset + combos];
                let strategy_sum_row = &mut strategy_sum[offset..offset + combos];
                let action_value_row = &action_values[offset..offset + combos];
                let strategy_row = &strategies[offset..offset + combos];
                match factors.average_strategy {
                    RealCfrAverageStrategy::ReachWeighted => {
                        for c in 0..combos {
                            let inst = action_value_row[c] - node_values[c];
                            regret_row[c] = (regret_row[c] * pos_disc + inst).max(0.0);
                            last_row[c] = inst;
                            let eff_r = if root_combos[c].weight <= 0.0 {
                                1.0
                            } else {
                                own_reach[c].max(1e-6 * root_combos[c].weight)
                            };
                            strategy_sum_row[c] = strategy_sum_row[c] * factors.strategy_discount
                                + eff_r * strategy_row[c];
                        }
                    }
                    RealCfrAverageStrategy::Local => {
                        for (((((regret, last), strategy_sum), &action_value), &node_value), &strategy)
                            in regret_row
                                .iter_mut()
                                .zip(last_row.iter_mut())
                                .zip(strategy_sum_row)
                                .zip(action_value_row)
                                .zip(node_values)
                                .zip(strategy_row)
                        {
                            let inst = action_value - node_value;
                            *regret = (*regret * pos_disc + inst).max(0.0);
                            *last = inst;
                            *strategy_sum = *strategy_sum * factors.strategy_discount + strategy;
                        }
                    }
                }
            }
        }
    }
}

fn dcfr_discount_for_exponent(iteration: f32, exponent: f32) -> f32 {
    let powered = iteration.powf(exponent.max(0.0));
    powered / (powered + 1.0)
}

fn dcfr_strategy_discount(iteration: f32, gamma: f32) -> f32 {
    (iteration / (iteration + 1.0)).powf(gamma.max(0.0))
}

fn opponent_weights_for_fast_into(
    opponent_reach: &[f32],
    same_combo_indices: &[Option<usize>],
    own_live_targets: &[PreparedLiveTarget],
    opponent_live_targets: &[PreparedLiveTarget],
    scale: f32,
    out: &mut [f32],
) {
    let mut total = 0.0f64;
    let mut card_totals = [0.0f64; 52];
    for opponent in opponent_live_targets {
        let reach = opponent_reach[opponent.range_index as usize] as f64;
        if reach == 0.0 {
            continue;
        }
        total += reach;
        card_totals[opponent.first_card as usize] += reach;
        card_totals[opponent.second_card as usize] += reach;
    }
    out.fill(0.0);
    if total == 0.0 {
        return;
    }
    let scale64 = scale as f64;
    for own in own_live_targets {
        let own_index = own.range_index as usize;
        let same_reach = same_combo_indices[own_index]
            .map(|index| opponent_reach[index] as f64)
            .unwrap_or(0.0);
        out[own_index] = ((total
            - (card_totals[own.first_card as usize] + card_totals[own.second_card as usize])
            + same_reach)
            * scale64) as f32;
    }
}

fn same_combo_indices(
    own_combos: &[ComboWeight],
    opponent_combos: &[ComboWeight],
) -> Vec<Option<usize>> {
    let opponent_by_key = opponent_combos
        .iter()
        .enumerate()
        .map(|(index, combo)| (combo_key(combo.first, combo.second), index))
        .collect::<BTreeMap<_, _>>();
    own_combos
        .iter()
        .map(|combo| {
            opponent_by_key
                .get(&combo_key(combo.first, combo.second))
                .copied()
        })
        .collect()
}

fn combo_key(first: Card, second: Card) -> u64 {
    (1u64 << first.index()) | (1u64 << second.index())
}

fn prepared_combo_targets(
    prepared: &PreparedTerminalBoard,
    combos: &[ComboWeight],
) -> Vec<PreparedComboTarget> {
    combos
        .iter()
        .enumerate()
        .filter_map(|(range_index, combo)| {
            prepared
                .combo_index(combo.first, combo.second)
                .map(|board_index| {
                    let terminal_combo = prepared.combo(board_index);
                    PreparedComboTarget {
                        range_index: range_index
                            .try_into()
                            .expect("range has more than u16::MAX private combos"),
                        board_index: board_index as u16,
                        strength: prepared.strength(board_index),
                        first_card: terminal_combo
                            .first
                            .index()
                            .try_into()
                            .expect("card index does not fit in u8"),
                        second_card: terminal_combo
                            .second
                            .index()
                            .try_into()
                            .expect("card index does not fit in u8"),
                    }
                })
        })
        .collect()
}

fn live_combo_targets(combos: &[ComboWeight], board: &Board) -> Vec<PreparedLiveTarget> {
    combos
        .iter()
        .enumerate()
        .filter_map(|(index, combo)| {
            if board.contains(combo.first) || board.contains(combo.second) {
                return None;
            }
            Some(PreparedLiveTarget {
                range_index: index
                    .try_into()
                    .expect("range has more than u16::MAX private combos"),
                first_card: combo
                    .first
                    .index()
                    .try_into()
                    .expect("card index does not fit in u8"),
                second_card: combo
                    .second
                    .index()
                    .try_into()
                    .expect("card index does not fit in u8"),
            })
        })
        .collect()
}

fn prepared_board_targets(targets: &[PreparedComboTarget]) -> Vec<u16> {
    targets.iter().map(|target| target.board_index).collect()
}

fn sort_combo_targets_by_strength(
    _prepared: &PreparedTerminalBoard,
    targets: &mut [PreparedComboTarget],
) {
    targets.sort_by_key(|target| target.strength);
}

fn prepared_river_targets(
    _prepared: &PreparedTerminalBoard,
    targets_sorted: &[PreparedComboTarget],
) -> Vec<PreparedRiverTarget> {
    targets_sorted
        .iter()
        .map(|target| PreparedRiverTarget {
            strength: target.strength,
            range_index: target
                .range_index
                .try_into()
                .expect("range has more than u16::MAX private combos"),
            first_card: target.first_card,
            second_card: target.second_card,
        })
        .collect()
}

fn reach_on_targets_into(targets: &[PreparedComboTarget], reach: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    for target in targets {
        out[target.board_index as usize] = reach[target.range_index as usize];
    }
}

#[allow(clippy::too_many_arguments)]
fn terminal_side_range_targets_sorted_accumulate_f64(
    opponent_targets_sorted: &[PreparedComboTarget],
    opponent_reach: &[f32],
    own_targets_sorted: &[PreparedComboTarget],
    same_combo_indices: &[Option<usize>],
    outcome_scale: f32,
    net_offset: f32,
    tie_bonus: f32,
    out: &mut [f64],
) {
    let mut total_sum = 0.0f64;
    let mut total_card_sums = [0.0f64; 52];
    for target in opponent_targets_sorted {
        add_target_reach_to_card_sums(
            *target,
            opponent_reach,
            &mut total_sum,
            &mut total_card_sums,
        );
    }
    if total_sum <= 0.0 {
        return;
    }

    let mut less_sum = 0.0f64;
    let mut less_card_sums = [0.0f64; 52];
    let mut equal_card_sums = [0.0f64; 52];
    let mut opponent_cursor = 0usize;
    let mut own_cursor = 0usize;
    let os64 = outcome_scale as f64;
    let no64 = net_offset as f64;
    let tb64 = tie_bonus as f64;
    while own_cursor < own_targets_sorted.len() {
        let strength = own_targets_sorted[own_cursor].strength;
        while opponent_cursor < opponent_targets_sorted.len() {
            let opponent_target = opponent_targets_sorted[opponent_cursor];
            if opponent_target.strength >= strength {
                break;
            }
            add_target_reach_to_card_sums(
                opponent_target,
                opponent_reach,
                &mut less_sum,
                &mut less_card_sums,
            );
            opponent_cursor += 1;
        }

        let mut equal_sum = 0.0f64;
        let mut equal_cursor = opponent_cursor;
        while equal_cursor < opponent_targets_sorted.len() {
            let opponent_target = opponent_targets_sorted[equal_cursor];
            if opponent_target.strength != strength {
                break;
            }
            add_target_reach_to_card_sums(
                opponent_target,
                opponent_reach,
                &mut equal_sum,
                &mut equal_card_sums,
            );
            equal_cursor += 1;
        }

        if equal_sum == 0.0 {
            while own_cursor < own_targets_sorted.len()
                && own_targets_sorted[own_cursor].strength == strength
            {
                let own_target = own_targets_sorted[own_cursor];
                let own_index = own_target.range_index as usize;
                let less = non_blocked_target_reach(own_target, less_sum, &less_card_sums);
                let total = non_blocked_target_reach(own_target, total_sum, &total_card_sums);
                out[own_index] += os64 * (2.0 * less - total) + no64 * total;
                own_cursor += 1;
            }
        } else {
            while own_cursor < own_targets_sorted.len()
                && own_targets_sorted[own_cursor].strength == strength
            {
                let own_target = own_targets_sorted[own_cursor];
                let own_index = own_target.range_index as usize;
                let same_reach = same_combo_indices[own_index]
                    .map(|index| opponent_reach[index] as f64)
                    .unwrap_or(0.0);
                let less = non_blocked_target_reach(own_target, less_sum, &less_card_sums);
                let equal =
                    non_blocked_target_reach(own_target, equal_sum, &equal_card_sums) + same_reach;
                let total =
                    non_blocked_target_reach(own_target, total_sum, &total_card_sums) + same_reach;
                out[own_index] += os64 * (2.0 * less + equal - total) + no64 * total + tb64 * equal;
                own_cursor += 1;
            }
            for t in &opponent_targets_sorted[opponent_cursor..equal_cursor] {
                equal_card_sums[t.first_card as usize] = 0.0;
                equal_card_sums[t.second_card as usize] = 0.0;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn terminal_side_range_targets_sorted_accumulate(
    opponent_targets_sorted: &[PreparedComboTarget],
    opponent_reach: &[f32],
    own_targets_sorted: &[PreparedComboTarget],
    same_combo_indices: &[Option<usize>],
    outcome_scale: f32,
    net_offset: f32,
    tie_bonus: f32,
    out: &mut [f32],
) {
    let mut total_sum = 0.0f64;
    let mut total_card_sums = [0.0f64; 52];
    for target in opponent_targets_sorted {
        add_target_reach_to_card_sums(
            *target,
            opponent_reach,
            &mut total_sum,
            &mut total_card_sums,
        );
    }

    let mut less_sum = 0.0f64;
    let mut less_card_sums = [0.0f64; 52];
    let mut opponent_cursor = 0usize;
    let mut own_cursor = 0usize;
    let os64 = outcome_scale as f64;
    let no64 = net_offset as f64;
    let tb64 = tie_bonus as f64;
    while own_cursor < own_targets_sorted.len() {
        let strength = own_targets_sorted[own_cursor].strength;
        while opponent_cursor < opponent_targets_sorted.len() {
            let opponent_target = opponent_targets_sorted[opponent_cursor];
            if opponent_target.strength >= strength {
                break;
            }
            add_target_reach_to_card_sums(
                opponent_target,
                opponent_reach,
                &mut less_sum,
                &mut less_card_sums,
            );
            opponent_cursor += 1;
        }

        let mut equal_sum = 0.0f64;
        let mut equal_card_sums = [0.0f64; 52];
        let mut equal_cursor = opponent_cursor;
        while equal_cursor < opponent_targets_sorted.len() {
            let opponent_target = opponent_targets_sorted[equal_cursor];
            if opponent_target.strength != strength {
                break;
            }
            add_target_reach_to_card_sums(
                opponent_target,
                opponent_reach,
                &mut equal_sum,
                &mut equal_card_sums,
            );
            equal_cursor += 1;
        }

        while own_cursor < own_targets_sorted.len()
            && own_targets_sorted[own_cursor].strength == strength
        {
            let own_target = own_targets_sorted[own_cursor];
            let own_index = own_target.range_index as usize;
            let same_reach = same_combo_indices[own_index]
                .map(|index| opponent_reach[index] as f64)
                .unwrap_or(0.0);
            let less = non_blocked_target_reach(own_target, less_sum, &less_card_sums);
            let equal =
                non_blocked_target_reach(own_target, equal_sum, &equal_card_sums) + same_reach;
            let total =
                non_blocked_target_reach(own_target, total_sum, &total_card_sums) + same_reach;
            let delta = os64 * (2.0 * less + equal - total) + no64 * total + tb64 * equal;
            out[own_index] = (out[own_index] as f64 + delta) as f32;
            own_cursor += 1;
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn terminal_side_river_targets_sorted_accumulate(
    opponent_targets_sorted: &[PreparedRiverTarget],
    opponent_reach: &[f32],
    own_targets_sorted: &[PreparedRiverTarget],
    same_combo_indices: &[Option<usize>],
    outcome_scale: f32,
    net_offset: f32,
    tie_bonus: f32,
    out: &mut [f32],
) {
    let mut active_opp = Vec::with_capacity(opponent_targets_sorted.len());
    terminal_side_river_targets_sorted_accumulate_with_scratch(
        opponent_targets_sorted,
        opponent_reach,
        own_targets_sorted,
        same_combo_indices,
        outcome_scale,
        net_offset,
        tie_bonus,
        out,
        &mut active_opp,
    );
}

#[allow(clippy::too_many_arguments)]
fn terminal_side_river_targets_sorted_accumulate_with_scratch(
    opponent_targets_sorted: &[PreparedRiverTarget],
    opponent_reach: &[f32],
    own_targets_sorted: &[PreparedRiverTarget],
    same_combo_indices: &[Option<usize>],
    outcome_scale: f32,
    net_offset: f32,
    tie_bonus: f32,
    out: &mut [f32],
    active_opp: &mut Vec<ActiveRiverOpp>,
) {
    active_opp.clear();
    let mut total_sum = 0.0f64;
    let mut total_card_sums = [0.0f64; 52];
    for target in opponent_targets_sorted {
        let value = opponent_reach[target.range_index as usize] as f64;
        if value == 0.0 {
            continue;
        }
        total_sum += value;
        total_card_sums[target.first_card as usize] += value;
        total_card_sums[target.second_card as usize] += value;
        active_opp.push(ActiveRiverOpp {
            strength: target.strength,
            reach: value,
            first_card: target.first_card,
            second_card: target.second_card,
        });
    }
    if active_opp.is_empty() {
        return;
    }

    let mut less_sum = 0.0f64;
    let mut less_card_sums = [0.0f64; 52];
    let mut equal_card_sums = [0.0f64; 52];
    let mut opponent_cursor = 0usize;
    let mut own_cursor = 0usize;
    let os = outcome_scale as f64;
    let no = net_offset as f64;
    let tb = tie_bonus as f64;
    let n_opp = active_opp.len();
    let n_own = own_targets_sorted.len();
    while own_cursor < n_own {
        let strength = own_targets_sorted[own_cursor].strength;
        while opponent_cursor < n_opp {
            let opp = active_opp[opponent_cursor];
            if opp.strength >= strength {
                break;
            }
            less_sum += opp.reach;
            less_card_sums[opp.first_card as usize] += opp.reach;
            less_card_sums[opp.second_card as usize] += opp.reach;
            opponent_cursor += 1;
        }

        let mut equal_sum = 0.0f64;
        let mut equal_cursor = opponent_cursor;
        while equal_cursor < n_opp {
            let opp = active_opp[equal_cursor];
            if opp.strength != strength {
                break;
            }
            equal_sum += opp.reach;
            equal_card_sums[opp.first_card as usize] += opp.reach;
            equal_card_sums[opp.second_card as usize] += opp.reach;
            equal_cursor += 1;
        }

        if equal_sum == 0.0 {
            while own_cursor < n_own && own_targets_sorted[own_cursor].strength == strength {
                let own_target = own_targets_sorted[own_cursor];
                let own_index = own_target.range_index as usize;
                let less = non_blocked_river_target_reach(own_target, less_sum, &less_card_sums);
                let total = non_blocked_river_target_reach(own_target, total_sum, &total_card_sums);
                out[own_index] += (os * (2.0 * less - total) + no * total) as f32;
                own_cursor += 1;
            }
        } else {
            while own_cursor < n_own && own_targets_sorted[own_cursor].strength == strength {
                let own_target = own_targets_sorted[own_cursor];
                let own_index = own_target.range_index as usize;
                let same_reach = same_combo_indices[own_index]
                    .map(|index| opponent_reach[index] as f64)
                    .unwrap_or(0.0);
                let less = non_blocked_river_target_reach(own_target, less_sum, &less_card_sums);
                let equal = non_blocked_river_target_reach(own_target, equal_sum, &equal_card_sums)
                    + same_reach;
                let total = non_blocked_river_target_reach(own_target, total_sum, &total_card_sums)
                    + same_reach;
                out[own_index] +=
                    (os * (2.0 * less + equal - total) + no * total + tb * equal) as f32;
                own_cursor += 1;
            }
            for opp in &active_opp[opponent_cursor..equal_cursor] {
                equal_card_sums[opp.first_card as usize] = 0.0;
                equal_card_sums[opp.second_card as usize] = 0.0;
            }
        }
    }
}

#[inline(always)]
fn add_target_reach_to_card_sums(
    target: PreparedComboTarget,
    reach: &[f32],
    reach_sum: &mut f64,
    card_sums: &mut [f64; 52],
) {
    let value = reach[target.range_index as usize] as f64;
    if value == 0.0 {
        return;
    }
    *reach_sum += value;
    card_sums[target.first_card as usize] += value;
    card_sums[target.second_card as usize] += value;
}

fn add_terminal_net_offset(
    opponent_reach: &[f32],
    opponent_targets: &[PreparedComboTarget],
    own_targets: &[PreparedComboTarget],
    same_combo_indices: &[Option<usize>],
    offset: f32,
    out: &mut [f32],
) {
    if offset == 0.0 {
        return;
    }
    let mut reach_sum = 0.0f64;
    let mut card_sums = [0.0f64; 52];
    for target in opponent_targets {
        add_target_reach_to_card_sums(*target, opponent_reach, &mut reach_sum, &mut card_sums);
    }
    if reach_sum == 0.0 {
        return;
    }
    let off64 = offset as f64;
    for target in own_targets {
        let range_index = target.range_index as usize;
        let same_reach = same_combo_indices[range_index]
            .map(|index| opponent_reach[index] as f64)
            .unwrap_or(0.0);
        let delta = (non_blocked_target_reach(*target, reach_sum, &card_sums) + same_reach) * off64;
        out[range_index] = (out[range_index] as f64 + delta) as f32;
    }
}

#[inline(always)]
fn non_blocked_target_reach(
    target: PreparedComboTarget,
    reach_sum: f64,
    card_sums: &[f64; 52],
) -> f64 {
    let first = target.first_card as usize;
    let second = target.second_card as usize;
    reach_sum - (card_sums[first] + card_sums[second])
}

#[inline(always)]
fn non_blocked_river_target_reach(
    target: PreparedRiverTarget,
    reach_sum: f64,
    card_sums: &[f64; 52],
) -> f64 {
    let first = target.first_card as usize;
    let second = target.second_card as usize;
    reach_sum - (card_sums[first] + card_sums[second])
}

fn chance_divisor_for_live_pair(chance_concrete_events: usize) -> f32 {
    // For a fixed non-colliding pair of private hands (4 cards), exactly 4 of the remaining
    // public deck cards are blocked; TemplateOnly uses 1 concrete event.
    if chance_concrete_events > 4 {
        (chance_concrete_events - 4) as f32
    } else {
        chance_concrete_events.max(1) as f32
    }
}

fn terminal_runout_count_for_live_combo(board_cards: usize) -> f32 {
    match board_cards {
        3 => 45.0 * 44.0 / 2.0,
        4 => 44.0,
        5 => 1.0,
        _ => 1.0,
    }
}

fn terminal_side_cached_values(
    cache: &mut NodeLocalTerminalSideCache,
    cache_index: usize,
    side: NodeLocalTerminalSide,
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    targets_sorted_by_strength: &[u16],
    scratch_values: &mut Vec<f32>,
    profile: Option<&NodeLocalProfile>,
) -> Result<(), String> {
    let signature = reach_signature(opponent_reach);
    let reach_hash = signature
        .iter()
        .fold(0xcbf29ce484222325u64, |hash, (index, value)| {
            mix_hash(mix_hash(hash, *index as u64), *value as u64)
        });
    let key = NodeLocalTerminalSideCacheKey {
        cache_index,
        side,
        reach_hash,
    };
    if let Some(entries) = cache.entries.get(&key) {
        for entry in entries {
            if entry.signature == signature {
                if let Some(profile) = profile {
                    profile.terminal_cache_hits.fetch_add(1, Ordering::Relaxed);
                }
                scratch_values.clone_from(&entry.values);
                return Ok(());
            }
        }
    }
    if let Some(profile) = profile {
        profile
            .terminal_cache_misses
            .fetch_add(1, Ordering::Relaxed);
    }
    scratch_values.resize(prepared.combos().len(), 0.0);
    terminal_side_values_prefix_blocker_sorted_board_targets_into(
        prepared,
        opponent_reach,
        targets_sorted_by_strength,
        scratch_values,
    )?;
    let entries = cache.entries.entry(key).or_default();
    entries.push(NodeLocalTerminalSideCacheEntry {
        signature,
        values: scratch_values.clone(),
    });
    Ok(())
}

fn reach_signature(reach: &[f32]) -> Vec<(u16, u32)> {
    reach
        .iter()
        .enumerate()
        .filter_map(|(index, value)| (*value != 0.0).then_some((index as u16, value.to_bits())))
        .collect()
}

fn mix_hash(hash: u64, value: u64) -> u64 {
    hash.wrapping_mul(0x100000001b3).wrapping_add(value)
}

fn terminal_boards(board: &Board) -> Result<Vec<Board>, String> {
    match board.cards().len() {
        5 => Ok(vec![board.clone()]),
        4 => {
            let deck = board.remaining_deck();
            let mut boards = Vec::with_capacity(deck.len());
            for river in deck {
                boards.push(board.push(river)?);
            }
            Ok(boards)
        }
        3 => {
            let deck = board.remaining_deck();
            let mut boards = Vec::with_capacity(deck.len() * (deck.len() - 1) / 2);
            for turn in 0..deck.len() {
                for river in turn + 1..deck.len() {
                    boards.push(board.push(deck[turn])?.push(deck[river])?);
                }
            }
            Ok(boards)
        }
        other => Err(format!("terminal board has invalid length {other}")),
    }
}

fn unordered_board_key(board: &Board) -> u64 {
    board
        .cards()
        .iter()
        .fold(0u64, |key, card| key | (1u64 << card.index()))
}

#[allow(dead_code)]
fn weighted_average_z(values: &[f32], combos: &[ComboWeight], legal_z: f32) -> f32 {
    if legal_z <= 1e-12 {
        return 0.0;
    }
    values
        .iter()
        .zip(combos)
        .map(|(value, combo)| *value * combo.weight)
        .sum::<f32>()
        / legal_z
}

fn reach_weighted_average_z(values: &[f32], own_reach: &[f32], legal_z: f32) -> f32 {
    if legal_z <= 1e-12 {
        return 0.0;
    }
    values
        .iter()
        .zip(own_reach)
        .map(|(value, reach)| *value * *reach)
        .sum::<f32>()
        / legal_z
}

fn weighted_average(
    values: &[f32],
    combos: &[ComboWeight],
    own_total_weight: f32,
    opponent_total_weight: f32,
) -> f32 {
    if own_total_weight <= 0.0 || opponent_total_weight <= 0.0 {
        return 0.0;
    }
    values
        .iter()
        .zip(combos)
        .map(|(value, combo)| *value * combo.weight)
        .sum::<f32>()
        / (own_total_weight * opponent_total_weight)
}

#[allow(dead_code)]
fn live_reach_for_board(combos: &[ComboWeight], board: &Board) -> Vec<f32> {
    combos
        .iter()
        .map(|combo| {
            if board.contains(combo.first) || board.contains(combo.second) {
                0.0
            } else {
                combo.weight
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RealCfrAverageStrategy;
    use crate::tree::{
        ActionAbstraction, BetSizeSpec, ChanceExpansion, RaisePolicy, Spot, StreetTemplate,
        TreeBuilder, TreeTemplate,
    };
    use std::str::FromStr;

    fn exact_range(tokens: &[&str]) -> RangeSpec {
        RangeSpec::new(
            tokens
                .iter()
                .map(|token| ComboWeight {
                    first: Card::from_str(&token[0..2]).unwrap(),
                    second: Card::from_str(&token[2..4]).unwrap(),
                    weight: 1.0,
                })
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn node_local_cfr_allocates_slots_for_isomorphic_tree() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd"]);
        let ip_range = exact_range(&["QcQd", "JcJd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: two_street_bet_fold_abstraction(),
            chance_expansion: ChanceExpansion::Isomorphic,
        })
        .unwrap()
        .build(Spot {
            board,
            pot: 200,
            effective_stack: 900,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        })
        .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).unwrap();
        let summary = solver.summary();
        assert!(summary.states > 0);
        assert!(summary.decision_states > 0);
        assert!(summary.action_slots > 0);
        solver
            .run_with_progress(
                RealCfrConfig {
                    iterations: 1,
                    variant: RealCfrVariant::CfrPlus,
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
    }

    #[test]
    fn node_local_cfr_filters_public_board_dead_combos() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AsAh", "AcAd", "KcKd"]);
        let ip_range = exact_range(&["AsKh", "QcQd", "JcJd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: tiny_checkdown_abstraction(),
            chance_expansion: ChanceExpansion::Enumerate,
        })
        .unwrap()
        .build(Spot {
            board,
            pot: 200,
            effective_stack: 900,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        })
        .unwrap();
        let solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).unwrap();
        let snapshot = solver.solution_snapshot();
        assert_eq!(
            snapshot
                .oop_combos
                .iter()
                .map(|combo| format!("{}{}", combo.first, combo.second))
                .collect::<Vec<_>>(),
            vec!["AcAd", "KcKd"]
        );
        assert_eq!(
            snapshot
                .ip_combos
                .iter()
                .map(|combo| format!("{}{}", combo.first, combo.second))
                .collect::<Vec<_>>(),
            vec!["QcQd", "JcJd"]
        );
    }

    #[test]
    fn fold_payoff_subtracts_total_commit_across_streets() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AcAd"]);
        let ip_range = exact_range(&["QcQd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: two_street_bet_fold_abstraction(),
            chance_expansion: ChanceExpansion::Enumerate,
        })
        .unwrap()
        .build(Spot {
            board,
            pot: 200,
            effective_stack: 900,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        })
        .unwrap();
        let solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).unwrap();
        let fold_node = solver
            .nodes
            .iter()
            .map(|cell| cell.get())
            .find(|node| {
                matches!(
                    node.kind,
                    NodeLocalKind::Terminal {
                        reason: TerminalReason::Fold,
                        folding_player: Player::Ip,
                    }
                ) && node.board.cards().len() == 4
                    && node.oop_total_commit > 100
                    && !node.board.contains(Card::from_str("Ac").unwrap())
                    && !node.board.contains(Card::from_str("Ad").unwrap())
                    && !node.board.contains(Card::from_str("Qc").unwrap())
                    && !node.board.contains(Card::from_str("Qd").unwrap())
            })
            .expect("expected a turn fold after flop bet-call");
        let mut out = vec![0.0; solver.oop_combos.len()];
        solver.fold_side_into(
            0,
            fold_node,
            fold_node.pot,
            Player::Oop,
            Player::Ip,
            &[1.0],
            &[1.0],
            &mut out,
        );
        assert_eq!(out[0], (fold_node.pot - fold_node.oop_total_commit) as f32);
    }

    #[test]
    fn river_fast_path_matches_sorted_terminal_path() {
        let board = Board::from_str("As7h2cTd9d").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd", "QcQd", "JcJd", "8c8d"]);
        let ip_range = exact_range(&["AhKh", "QhQs", "JhJs", "8h8s", "6c6d"]);
        let prepared = PreparedTerminalBoard::new(&board).unwrap();
        let oop_combos = oop_range.combos();
        let ip_combos = ip_range.combos();
        let oop_targets = prepared_combo_targets(&prepared, &oop_combos);
        let ip_targets = prepared_combo_targets(&prepared, &ip_combos);
        let mut oop_targets_sorted = oop_targets.clone();
        let mut ip_targets_sorted = ip_targets.clone();
        sort_combo_targets_by_strength(&prepared, &mut oop_targets_sorted);
        sort_combo_targets_by_strength(&prepared, &mut ip_targets_sorted);
        let oop_river_targets_sorted = prepared_river_targets(&prepared, &oop_targets_sorted);
        let ip_river_targets_sorted = prepared_river_targets(&prepared, &ip_targets_sorted);
        let oop_same_ip = same_combo_indices(&oop_combos, &ip_combos);
        let ip_same_oop = same_combo_indices(&ip_combos, &oop_combos);
        let oop_reach = oop_combos
            .iter()
            .enumerate()
            .map(|(index, combo)| combo.weight * (1.0 + index as f32 * 0.17))
            .collect::<Vec<_>>();
        let ip_reach = ip_combos
            .iter()
            .enumerate()
            .map(|(index, combo)| combo.weight * (0.9 + index as f32 * 0.11))
            .collect::<Vec<_>>();

        let mut generic_oop = vec![0.0; oop_combos.len()];
        terminal_side_range_targets_sorted_accumulate(
            &ip_targets_sorted,
            &ip_reach,
            &oop_targets_sorted,
            &oop_same_ip,
            123.0,
            -17.0,
            0.0,
            &mut generic_oop,
        );
        let mut fast_oop = vec![0.0; oop_combos.len()];
        terminal_side_river_targets_sorted_accumulate(
            &ip_river_targets_sorted,
            &ip_reach,
            &oop_river_targets_sorted,
            &oop_same_ip,
            123.0,
            -17.0,
            0.0,
            &mut fast_oop,
        );

        let mut generic_ip = vec![0.0; ip_combos.len()];
        terminal_side_range_targets_sorted_accumulate(
            &oop_targets_sorted,
            &oop_reach,
            &ip_targets_sorted,
            &ip_same_oop,
            77.0,
            23.0,
            0.0,
            &mut generic_ip,
        );
        let mut fast_ip = vec![0.0; ip_combos.len()];
        terminal_side_river_targets_sorted_accumulate(
            &oop_river_targets_sorted,
            &oop_reach,
            &ip_river_targets_sorted,
            &ip_same_oop,
            77.0,
            23.0,
            0.0,
            &mut fast_ip,
        );

        for (generic, fast) in generic_oop.iter().zip(&fast_oop) {
            assert!((generic - fast).abs() < 0.001, "{generic} != {fast}");
        }
        for (generic, fast) in generic_ip.iter().zip(&fast_ip) {
            assert!((generic - fast).abs() < 0.001, "{generic} != {fast}");
        }
    }

    #[test]
    fn river_fast_path_matches_bruteforce_with_overlapping_ranges() {
        let board = Board::from_str("As7h2cTd9d").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd", "QcQd", "JcJd"]);
        let ip_range = exact_range(&["AcAd", "KcKd", "QhQs", "JhJs"]);
        let prepared = PreparedTerminalBoard::new(&board).unwrap();
        let oop_combos = oop_range.combos();
        let ip_combos = ip_range.combos();
        let oop_targets = prepared_combo_targets(&prepared, &oop_combos);
        let ip_targets = prepared_combo_targets(&prepared, &ip_combos);
        let mut oop_targets_sorted = oop_targets.clone();
        let mut ip_targets_sorted = ip_targets.clone();
        sort_combo_targets_by_strength(&prepared, &mut oop_targets_sorted);
        sort_combo_targets_by_strength(&prepared, &mut ip_targets_sorted);
        let oop_river_targets_sorted = prepared_river_targets(&prepared, &oop_targets_sorted);
        let ip_river_targets_sorted = prepared_river_targets(&prepared, &ip_targets_sorted);
        let oop_same_ip = same_combo_indices(&oop_combos, &ip_combos);
        let ip_same_oop = same_combo_indices(&ip_combos, &oop_combos);
        let oop_reach = vec![1.0, 0.7, 0.4, 0.2];
        let ip_reach = vec![0.9, 0.6, 0.5, 0.3];

        let mut fast_oop = vec![0.0; oop_combos.len()];
        terminal_side_river_targets_sorted_accumulate(
            &ip_river_targets_sorted,
            &ip_reach,
            &oop_river_targets_sorted,
            &oop_same_ip,
            100.0,
            -12.0,
            0.0,
            &mut fast_oop,
        );
        let brute_oop = brute_force_terminal_side_values(
            &prepared,
            &oop_targets,
            &ip_targets,
            &ip_reach,
            100.0,
            -12.0,
            oop_combos.len(),
        );
        for (brute, fast) in brute_oop.iter().zip(&fast_oop) {
            assert!((brute - fast).abs() < 0.001, "{brute} != {fast}");
        }

        let mut fast_ip = vec![0.0; ip_combos.len()];
        terminal_side_river_targets_sorted_accumulate(
            &oop_river_targets_sorted,
            &oop_reach,
            &ip_river_targets_sorted,
            &ip_same_oop,
            80.0,
            9.0,
            0.0,
            &mut fast_ip,
        );
        let brute_ip = brute_force_terminal_side_values(
            &prepared,
            &ip_targets,
            &oop_targets,
            &oop_reach,
            80.0,
            9.0,
            ip_combos.len(),
        );
        for (brute, fast) in brute_ip.iter().zip(&fast_ip) {
            assert!((brute - fast).abs() < 0.001, "{brute} != {fast}");
        }
    }

    fn brute_force_terminal_side_values(
        prepared: &PreparedTerminalBoard,
        own_targets: &[PreparedComboTarget],
        opponent_targets: &[PreparedComboTarget],
        opponent_reach: &[f32],
        pot: f32,
        offset: f32,
        out_len: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0; out_len];
        for own in own_targets {
            let own_combo = prepared.combo(own.board_index as usize);
            let own_strength = prepared.strength(own.board_index as usize);
            for opponent in opponent_targets {
                let opponent_combo = prepared.combo(opponent.board_index as usize);
                if own_combo.first == opponent_combo.first
                    || own_combo.first == opponent_combo.second
                    || own_combo.second == opponent_combo.first
                    || own_combo.second == opponent_combo.second
                {
                    continue;
                }
                let opponent_strength = prepared.strength(opponent.board_index as usize);
                let showdown = if own_strength > opponent_strength {
                    pot
                } else if own_strength < opponent_strength {
                    -pot
                } else {
                    0.0
                };
                out[own.range_index as usize] +=
                    opponent_reach[opponent.range_index as usize] * (showdown + offset);
            }
        }
        out
    }

    #[test]
    fn node_local_cfr_runs_one_iteration_on_small_ranges() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd"]);
        let ip_range = exact_range(&["QcQd", "JcJd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: tiny_checkdown_abstraction(),
            chance_expansion: ChanceExpansion::Enumerate,
        })
        .unwrap()
        .build(Spot {
            board,
            pot: 200,
            effective_stack: 900,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        })
        .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).unwrap();
        let summary = solver
            .run_with_progress(
                RealCfrConfig {
                    iterations: 1,
                    variant: RealCfrVariant::CfrPlus,
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
        assert_eq!(summary.iterations, 1);
        assert!(summary.terminal_evals > 0);
        assert!(summary.oop_update_pass_value.is_finite());
        assert!(summary.ip_update_pass_value.is_finite());
    }

    #[test]
    fn node_local_exploitability_runs_on_small_ranges() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd"]);
        let ip_range = exact_range(&["QcQd", "JcJd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: tiny_checkdown_abstraction(),
            chance_expansion: ChanceExpansion::Enumerate,
        })
        .unwrap()
        .build(Spot {
            board,
            pot: 200,
            effective_stack: 900,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        })
        .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).unwrap();
        solver
            .run_with_progress(
                RealCfrConfig {
                    iterations: 1,
                    variant: RealCfrVariant::CfrPlus,
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
        let exploitability = solver.exploitability(1).unwrap();
        assert!(exploitability.profile_oop_value.is_finite());
        assert!(exploitability.profile_ip_value.is_finite());
        assert!(exploitability.exploitability_bb_per_100.is_finite());
        assert!(exploitability.oop_gain >= 0.0);
        assert!(exploitability.ip_gain >= 0.0);
    }

    #[test]
    fn node_local_strategy_ev_at_node_is_zero_sum() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd"]);
        let ip_range = exact_range(&["QcQd", "JcJd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: tiny_checkdown_abstraction(),
            chance_expansion: ChanceExpansion::Enumerate,
        })
        .unwrap()
        .build(Spot {
            board,
            pot: 200,
            effective_stack: 900,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        })
        .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).unwrap();
        solver
            .run_with_progress(
                RealCfrConfig {
                    iterations: 2,
                    variant: RealCfrVariant::CfrPlus,
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
        let root_ev = solver.strategy_ev_at_node(0).unwrap();
        assert!(
            (root_ev.oop_value + root_ev.ip_value).abs() < 0.001,
            "{root_ev:?}"
        );
        let chance_node = solver
            .nodes
            .iter()
            .position(|node| matches!(node.get().kind, NodeLocalKind::Chance))
            .expect("expected a chance node");
        let chance_ev = solver.strategy_ev_at_node(chance_node).unwrap();
        assert!(
            (chance_ev.oop_value + chance_ev.ip_value).abs() < 0.001,
            "{chance_ev:?}"
        );
    }

    #[test]
    fn node_local_action_ev_at_node_returns_action_major_combo_values() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd"]);
        let ip_range = exact_range(&["QcQd", "JcJd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: two_street_bet_fold_abstraction(),
            chance_expansion: ChanceExpansion::Enumerate,
        })
        .unwrap()
        .build(Spot {
            board,
            pot: 200,
            effective_stack: 900,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        })
        .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).unwrap();
        solver
            .run_with_progress(
                RealCfrConfig {
                    iterations: 2,
                    variant: RealCfrVariant::CfrPlus,
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
        let action_ev = solver.action_ev_at_node(0).unwrap();
        assert_eq!(action_ev.player, Player::Oop);
        assert_eq!(action_ev.combos, solver.oop_combos.len());
        assert_eq!(
            action_ev.action_major.len(),
            action_ev.actions * action_ev.combos
        );
        assert!(action_ev.terminal_evals > 0);
        assert!(action_ev.action_major.iter().all(|value| value.is_finite()));
    }

    #[derive(Debug)]
    struct RangeDependentActionCheckLeafEvaluator {
        observed_p_a_bits: std::sync::Mutex<Vec<f32>>,
    }

    impl LeafValueEvaluator for RangeDependentActionCheckLeafEvaluator {
        fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String> {
            let sum_oop: f32 = ctx.oop_reach.iter().copied().sum();
            let p_a = if sum_oop > 0.0 {
                ctx.oop_reach[0] / sum_oop
            } else {
                0.0
            };
            self.observed_p_a_bits.lock().unwrap().push(p_a);
            let payoff = match ctx.update_player {
                Player::Oop => 1000.0 * p_a,
                Player::Ip => -1000.0 * p_a,
            };
            let (own_combos, opp_combos, opp_reach) = match ctx.update_player {
                Player::Oop => (ctx.oop_combos, ctx.ip_combos, ctx.ip_reach),
                Player::Ip => (ctx.ip_combos, ctx.oop_combos, ctx.oop_reach),
            };
            out.fill(0.0);
            for (i, own) in own_combos.iter().enumerate() {
                let mut opp_w = 0.0f32;
                for (j, opp) in opp_combos.iter().enumerate() {
                    let r = opp_reach[j];
                    if r == 0.0
                        || own.first == opp.first
                        || own.first == opp.second
                        || own.second == opp.first
                        || own.second == opp.second
                    {
                        continue;
                    }
                    opp_w += r;
                }
                out[i] = opp_w * payoff;
            }
            Ok(())
        }
    }

    #[test]
    fn node_local_action_ev_conditions_own_reach_for_range_dependent_leaf_evaluator() {
        // Gate R3-7.1: When a depth-limited tree uses a range-dependent learned leaf evaluator,
        // `action_ev_at_node` MUST condition `own_reach` on each action `a` via the average
        // strategy `sigma(h, a)` (matching `evaluate_side_into`!).
        // Equal-weight hands A (AcAd) and B (KcKd) with sigma(Check|A)=0.9, sigma(Check|B)=0.1
        // MUST present P(A|Check) = 0.9 to the leaf evaluator (NOT unconditioned P(A) = 0.5)!
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd"]);
        let ip_range = exact_range(&["QcQd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: two_street_bet_fold_abstraction(),
            chance_expansion: ChanceExpansion::Enumerate,
        })
        .unwrap()
        .build_with_depth_limit(
            Spot {
                board,
                pot: 200,
                effective_stack: 900,
                oop_range: oop_range.clone(),
                ip_range: ip_range.clone(),
                first_player: Player::Oop,
            },
            crate::tree::DepthLimit::BeforeChance(Street::Flop),
        )
        .unwrap();
        let eval = Arc::new(RangeDependentActionCheckLeafEvaluator {
            observed_p_a_bits: std::sync::Mutex::new(Vec::new()),
        });
        let solver =
            NodeLocalCfrSolver::new_with_leaf_evaluator(tree, oop_range, ip_range, Some(eval.clone()))
                .unwrap();
        // Set exact root strategy_sum for OOP (2 combos x 2 actions: 0=Check, 1=Bet):
        // A (combo 0): 0.9 Check, 0.1 Bet -> P(A | Check) = 0.9, P(A | Bet) = 0.1
        // B (combo 1): 0.1 Check, 0.9 Bet
        {
            let root = solver.nodes[0].get_mut();
            assert_eq!(root.strategy_sum.len(), 4);
            // Layout in strategy_sum is action-major? Verify via strategy_at_node!
            root.strategy_sum = vec![0.9, 0.1, 0.1, 0.9];
        }
        let strat = solver.strategy_at_node(0).unwrap();
        assert_eq!(strat.actions, 2);
        assert_eq!(strat.combos, 2);
        assert!((strat.action_major[0] - 0.9).abs() < 1e-6, "sigma(Check|A) must be 0.9, got {:?}", strat.action_major);
        assert!((strat.action_major[1] - 0.1).abs() < 1e-6, "sigma(Check|B) must be 0.1, got {:?}", strat.action_major);

        // Also make IP check 100% after OOP Check (and call 100% after OOP Bet) so leaves are reached cleanly.
        let check_child = solver.nodes[0].get().children[0];
        let bet_child = solver.nodes[0].get().children[1];
        if let NodeLocalKind::Decision { actions, .. } = solver.nodes[check_child].get().kind {
            solver.nodes[check_child].get_mut().strategy_sum = vec![1.0; actions];
            solver.nodes[check_child].get_mut().strategy_sum[0] = 10.0;
            for a in 1..actions {
                solver.nodes[check_child].get_mut().strategy_sum[a] = 0.0;
            }
        }
        if let NodeLocalKind::Decision { actions, .. } = solver.nodes[bet_child].get().kind {
            // Action 0=Fold, 1=Call in two_street_bet_fold_abstraction -> force 100% Call!
            solver.nodes[bet_child].get_mut().strategy_sum = vec![0.0; actions];
            if actions > 1 {
                solver.nodes[bet_child].get_mut().strategy_sum[1] = 10.0;
            } else {
                solver.nodes[bet_child].get_mut().strategy_sum[0] = 10.0;
            }
        }

        eval.observed_p_a_bits.lock().unwrap().clear();
        let aev = solver.action_ev_at_node(0).unwrap();
        let obs = eval.observed_p_a_bits.lock().unwrap().clone();
        assert!(
            obs.iter().any(|&p| (p - 0.9).abs() < 1e-5),
            "action_ev_at_node(0) MUST pass conditioned P(A|Check)=0.9 to leaf evaluator (NOT 0.5!), observed={obs:?}"
        );
        assert!(
            obs.iter().all(|&p| (p - 0.5).abs() > 1e-3),
            "action_ev_at_node(0) must NEVER pass unconditioned P(A)=0.5, observed={obs:?}"
        );
        assert!(
            (aev.action_major[0] - 900.0).abs() < 1e-3 && (aev.action_major[1] - 900.0).abs() < 1e-3,
            "Check EV must reflect P(A|Check)=0.9 -> 900.0, got {:?}",
            aev.action_major
        );

        // Consistency identity: sum_a sigma(a|c) * action_ev[a][c] == private_values_at_node[c] / opp_w[c]
        let priv_vals = solver.private_values_at_node(0).unwrap();
        for c in 0..2 {
            let mixed_q = strat.action_major[0 * 2 + c] * aev.action_major[0 * 2 + c]
                + strat.action_major[1 * 2 + c] * aev.action_major[1 * 2 + c];
            assert!(
                (mixed_q - priv_vals.oop_values[c]).abs() < 1e-3,
                "combo {c}: sigma-weighted action_ev ({mixed_q}) != private_values ({})",
                priv_vals.oop_values[c]
            );
        }
    }

    #[test]
    fn node_local_private_values_average_to_strategy_ev() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd"]);
        let ip_range = exact_range(&["QcQd", "JcJd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: two_street_bet_fold_abstraction(),
            chance_expansion: ChanceExpansion::Enumerate,
        })
        .unwrap()
        .build(Spot {
            board,
            pot: 200,
            effective_stack: 900,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        })
        .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).unwrap();
        solver
            .run_with_progress(
                RealCfrConfig {
                    iterations: 2,
                    variant: RealCfrVariant::CfrPlus,
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
        let ev = solver.strategy_ev_at_node(0).unwrap();
        let private = solver.private_values_at_node(0).unwrap();
        let oop_weight = private.oop_reach.iter().sum::<f32>();
        let ip_weight = private.ip_reach.iter().sum::<f32>();
        let oop_average = private
            .oop_values
            .iter()
            .zip(&private.oop_reach)
            .map(|(value, reach)| value * reach)
            .sum::<f32>()
            / oop_weight;
        let ip_average = private
            .ip_values
            .iter()
            .zip(&private.ip_reach)
            .map(|(value, reach)| value * reach)
            .sum::<f32>()
            / ip_weight;
        assert!((oop_average - ev.oop_value).abs() < 0.001);
        assert!((ip_average - ev.ip_value).abs() < 0.001);
        assert_eq!(private.oop_values.len(), solver.oop_combos.len());
        assert_eq!(private.ip_values.len(), solver.ip_combos.len());
    }

    #[test]
    fn node_local_profile_reach_at_node_uses_action_reach() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop_range = exact_range(&["AcAd", "KcKd"]);
        let ip_range = exact_range(&["QcQd", "JcJd"]);
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: two_street_bet_fold_abstraction(),
            chance_expansion: ChanceExpansion::Enumerate,
        })
        .unwrap()
        .build(Spot {
            board,
            pot: 200,
            effective_stack: 900,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        })
        .unwrap();
        let solver = NodeLocalCfrSolver::new(tree, oop_range, ip_range).unwrap();
        let root = solver.nodes[0].get_mut();
        let NodeLocalKind::Decision { actions, .. } = root.kind else {
            panic!("root must be a decision");
        };
        assert!(actions >= 2);
        let combos = solver.oop_combos.len();
        root.strategy_sum.resize(combos * actions, 0.0);
        for combo in 0..combos {
            root.strategy_sum[combo] = 0.25;
            root.strategy_sum[combos + combo] = 0.75;
        }

        let first_child = root.children[0];
        let second_child = root.children[1];
        let (first_oop, first_ip) = solver.profile_reach_at_node(first_child).unwrap();
        let (second_oop, second_ip) = solver.profile_reach_at_node(second_child).unwrap();
        assert!((first_oop.iter().sum::<f32>() - 0.5).abs() < 0.001);
        assert!((second_oop.iter().sum::<f32>() - 1.5).abs() < 0.001);
        assert!((first_ip.iter().sum::<f32>() - 2.0).abs() < 0.001);
        assert!((second_ip.iter().sum::<f32>() - 2.0).abs() < 0.001);
    }

    fn tiny_checkdown_abstraction() -> ActionAbstraction {
        ActionAbstraction {
            min_bet: 2,
            flop: StreetTemplate {
                first_bet_sizes: Vec::new(),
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
                max_raises_per_street: 0,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 0.0,
                force_all_in_threshold: 0.0,
                merging_threshold: 0.0,
            },
        }
    }

    fn two_street_bet_fold_abstraction() -> ActionAbstraction {
        ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                donk_bet_sizes: Vec::new(),
            },
            turn: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.25)],
                donk_bet_sizes: Vec::new(),
            },
            river: StreetTemplate {
                first_bet_sizes: Vec::new(),
                donk_bet_sizes: Vec::new(),
            },
            raise: RaisePolicy {
                raise_multiplier: 2.0,
                raise_sizes: Vec::new(),
                max_raises_per_street: 0,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 0.0,
                force_all_in_threshold: 1.0,
                merging_threshold: 0.0,
            },
        }
    }

    #[allow(dead_code)]
    fn expected_non_colliding_pot(
        oop: &RangeSpec,
        ip: &RangeSpec,
        board: &Board,
        pot: u32,
    ) -> f32 {
        let oop_live = oop.without_board_conflicts(board);
        let ip_live = ip.without_board_conflicts(board);
        let oop_w: f32 = oop_live.combos().iter().map(|c| c.weight).sum();
        let ip_w: f32 = ip_live.combos().iter().map(|c| c.weight).sum();
        let mut valid_pair_w = 0.0f32;
        for h in oop_live.combos() {
            for v in ip_live.combos() {
                if h.first != v.first
                    && h.first != v.second
                    && h.second != v.first
                    && h.second != v.second
                {
                    valid_pair_w += h.weight * v.weight;
                }
            }
        }
        pot as f32 * valid_pair_w / (oop_w * ip_w)
    }

    #[test]
    fn river_start_subgame_converges_near_zero_exploitability() {
        let board = Board::from_str("AsKhQdJc2s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,88").unwrap();
        let template = TreeTemplate {
            action_abstraction: ActionAbstraction::conservative_default(),
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let tree = TreeBuilder::new(template)
            .unwrap()
            .build(Spot {
                board: board.clone(),
                pot: 1000,
                effective_stack: 2000,
                oop_range: oop.clone(),
                ip_range: ip.clone(),
                first_player: Player::Oop,
            })
            .unwrap();
        assert_eq!(tree.stats().chances, 0);
        let expected_sum = 1000.0f32;
        let mut solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        let config = RealCfrConfig {
            iterations: 256,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(config, |_| {}).unwrap();
        let exp = solver.exploitability(0).unwrap();
        assert!(
            (exp.profile_oop_value + exp.profile_ip_value - expected_sum).abs() < 0.5,
            "river game must be constant-sum expected={expected_sum}, got oop={} ip={}",
            exp.profile_oop_value,
            exp.profile_ip_value
        );
        assert!(
            exp.exploitability_bb_per_100 < 0.5,
            "river exploitability too high: {}",
            exp.exploitability_bb_per_100
        );
        let root_strat = solver.root_strategy().unwrap();
        assert_eq!(root_strat.actions, solver.root_actions().len());
        assert_eq!(root_strat.combos, solver.oop_combos().len());
    }

    #[test]
    fn turn_start_subgame_converges_and_is_zero_sum() {
        let board = Board::from_str("AsKhQdJc").unwrap();
        let oop = RangeSpec::from_str("AA,KK,TT").unwrap();
        let ip = RangeSpec::from_str("AA,QQ,99").unwrap();
        let template = TreeTemplate {
            action_abstraction: ActionAbstraction {
                min_bet: 100,
                flop: StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: Vec::new(),
                },
                turn: StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: Vec::new(),
                },
                river: StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
                    donk_bet_sizes: Vec::new(),
                },
                raise: RaisePolicy {
                    raise_multiplier: 2.5,
                    raise_sizes: vec![crate::tree::RaiseSizeSpec::AllIn],
                    max_raises_per_street: 1,
                    shove_spr_threshold: 0.0,
                    shove_commit_fraction: 1.0,
                    add_all_in_threshold: 0.0,
                    force_all_in_threshold: 0.15,
                    merging_threshold: 0.1,
                },
            },
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let tree = TreeBuilder::new(template)
            .unwrap()
            .build(Spot {
                board: board.clone(),
                pot: 1000,
                effective_stack: 2000,
                oop_range: oop.clone(),
                ip_range: ip.clone(),
                first_player: Player::Oop,
            })
            .unwrap();
        assert!(tree.stats().chances > 0);
        let expected_sum = 1000.0f32;
        let mut solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        let config = RealCfrConfig {
            iterations: 128,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(config, |_| {}).unwrap();
        let exp = solver.exploitability(0).unwrap();
        assert!(
            (exp.profile_oop_value + exp.profile_ip_value - expected_sum).abs() < 0.5,
            "turn game must be constant-sum expected={expected_sum}, got oop={} ip={}",
            exp.profile_oop_value,
            exp.profile_ip_value
        );
        assert!(
            exp.exploitability_bb_per_100 < 2.0,
            "turn exploitability too high: {}",
            exp.exploitability_bb_per_100
        );
    }

    #[test]
    fn mid_street_facing_bet_state_is_zero_sum_and_converges() {
        let board = Board::from_str("AsKhQdJc2s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,88").unwrap();
        let expected_sum = 1600.0f32;
        let root = crate::tree::PublicState {
            street: Street::River,
            board,
            pot: 1600,
            oop_stack: 1400,
            ip_stack: 2000,
            oop_street_commit: 600,
            ip_street_commit: 0,
            last_raise_size: 600,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: false,
            player: Player::Ip,
        };
        let template = TreeTemplate {
            action_abstraction: ActionAbstraction::conservative_default(),
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let tree = TreeBuilder::new(template)
            .unwrap()
            .build_from_state(root, oop.clone(), ip.clone(), crate::tree::DepthLimit::None)
            .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        assert_eq!(solver.root_player(), Some(Player::Ip));
        assert!(solver.root_actions().contains(&ActionKind::Fold));
        assert!(solver.root_actions().contains(&ActionKind::Call { amount: 600 }));
        let config = RealCfrConfig {
            iterations: 256,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(config, |_| {}).unwrap();
        let exp = solver.exploitability(0).unwrap();
        assert!(
            (exp.profile_oop_value + exp.profile_ip_value - expected_sum).abs() < 0.5,
            "mid-street subgame must be constant-sum expected={expected_sum}, got oop={} ip={}",
            exp.profile_oop_value,
            exp.profile_ip_value
        );
        assert!(
            exp.exploitability_bb_per_100 < 0.5,
            "mid-street exploitability too high: {}",
            exp.exploitability_bb_per_100
        );
    }

    #[derive(Debug)]
    struct CountingHalfPotLeafEvaluator {
        calls: AtomicUsize,
    }

    impl LeafValueEvaluator for CountingHalfPotLeafEvaluator {
        fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let own_commit = match ctx.update_player {
                Player::Oop => ctx.oop_total_commit,
                Player::Ip => ctx.ip_total_commit,
            } as f32;
            let payoff = ctx.pot as f32 * 0.5 - own_commit;
            let (own_combos, opp_combos, opp_reach) = match ctx.update_player {
                Player::Oop => (ctx.oop_combos, ctx.ip_combos, ctx.ip_reach),
                Player::Ip => (ctx.ip_combos, ctx.oop_combos, ctx.oop_reach),
            };
            out.fill(0.0);
            for (i, own) in own_combos.iter().enumerate() {
                if ctx.board.contains(own.first) || ctx.board.contains(own.second) {
                    continue;
                }
                let mut sum = 0.0;
                for (j, opp) in opp_combos.iter().enumerate() {
                    let r = opp_reach[j];
                    if r == 0.0
                        || ctx.board.contains(opp.first)
                        || ctx.board.contains(opp.second)
                        || own.first == opp.first
                        || own.first == opp.second
                        || own.second == opp.first
                        || own.second == opp.second
                    {
                        continue;
                    }
                    sum += r;
                }
                out[i] = sum * payoff;
            }
            Ok(())
        }
    }

    #[test]
    fn depth_limited_flop_uses_custom_leaf_evaluator_and_converges() {
        let board = Board::from_str("As7h2c").unwrap();
        let oop = RangeSpec::from_str("AA,KK,TT").unwrap();
        let ip = RangeSpec::from_str("AA,QQ,99").unwrap();
        let expected_sum = 650.0f32;
        let template = TreeTemplate {
            action_abstraction: ActionAbstraction::conservative_default(),
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let tree_before = TreeBuilder::new(template.clone())
            .unwrap()
            .build_with_depth_limit(
                Spot {
                    board: board.clone(),
                    pot: 650,
                    effective_stack: 3000,
                    oop_range: oop.clone(),
                    ip_range: ip.clone(),
                    first_player: Player::Oop,
                },
                crate::tree::DepthLimit::BeforeChance(Street::Flop),
            )
            .unwrap();
        assert_eq!(tree_before.stats().chances, 0);
        let eval = Arc::new(CountingHalfPotLeafEvaluator {
            calls: AtomicUsize::new(0),
        });
        let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
            tree_before,
            oop.clone(),
            ip.clone(),
            Some(eval.clone()),
        )
        .unwrap();
        let config = RealCfrConfig {
            iterations: 160,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(config, |_| {}).unwrap();
        assert!(eval.calls.load(Ordering::Relaxed) > 0);
        let exp = solver.exploitability(0).unwrap();
        assert!(
            (exp.profile_oop_value + exp.profile_ip_value - expected_sum).abs() < 0.5,
            "depth-limited leaf game must be constant-sum expected={expected_sum}, got oop={} ip={}",
            exp.profile_oop_value,
            exp.profile_ip_value
        );
        assert!(exp.exploitability_bb_per_100 < 0.5);

        // Also test AfterChance(Turn) with default fallback (exact runout equity)
        let tree_after = TreeBuilder::new(template)
            .unwrap()
            .build_with_depth_limit(
                Spot {
                    board,
                    pot: 650,
                    effective_stack: 3000,
                    oop_range: oop.clone(),
                    ip_range: ip.clone(),
                    first_player: Player::Oop,
                },
                crate::tree::DepthLimit::AfterChance(Street::Turn),
            )
            .unwrap();
        assert!(tree_after.stats().chances > 0);
        assert_eq!(tree_after.stats().decisions_by_street[1], 0);
        assert_eq!(tree_after.stats().decisions_by_street[2], 0);
        let config_after = RealCfrConfig {
            iterations: 128,
            ..config
        };
        let mut solver_after = NodeLocalCfrSolver::new(tree_after, oop, ip).unwrap();
        solver_after.run_with_progress(config_after, |_| {}).unwrap();
        let exp_after = solver_after.exploitability(0).unwrap();
        assert!(
            (exp_after.profile_oop_value + exp_after.profile_ip_value - expected_sum).abs() < 0.5,
            "after-chance expected={expected_sum}, got oop={} ip={}",
            exp_after.profile_oop_value,
            exp_after.profile_ip_value
        );
        assert!(
            exp_after.exploitability_bb_per_100 < 1.0,
            "after-chance exploitability too high: {}",
            exp_after.exploitability_bb_per_100
        );
    }

    #[test]
    fn safe_subgame_constraint_runs_and_enforces_gadget() {
        let board = Board::from_str("AsKhQdJc2s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,99").unwrap();
        let template = TreeTemplate {
            action_abstraction: ActionAbstraction::conservative_default(),
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let tree = TreeBuilder::new(template)
            .unwrap()
            .build(Spot {
                board,
                pot: 1000,
                effective_stack: 2000,
                oop_range: oop.clone(),
                ip_range: ip.clone(),
                first_player: Player::Oop,
            })
            .unwrap();
        let mut baseline = NodeLocalCfrSolver::new(tree.clone(), oop.clone(), ip.clone()).unwrap();
        let config = RealCfrConfig {
            iterations: 128,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        baseline.run_with_progress(config, |_| {}).unwrap();
        let pvs = baseline.private_values_at_node(0).unwrap();

        let mut safe_solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        safe_solver
            .set_safe_subgame_constraint(SafeSubgameConstraint {
                constrained_player: Player::Ip,
                alt_values: pvs.ip_values,
            })
            .unwrap();
        safe_solver
            .run_for_budget(config, Duration::from_secs(5), 64, Some(1.0), 32)
            .unwrap();
        let strat = safe_solver.root_strategy().unwrap();
        for c in 0..strat.combos {
            let sum: f32 = (0..strat.actions)
                .map(|a| strat.action_major[a * strat.combos + c])
                .sum();
            assert!((sum - 1.0).abs() < 1e-4, "probabilities must sum to 1, got {sum}");
        }
    }

    #[test]
    fn parent_cbv_safe_resolving_certificate_does_not_increase_villain_br_value() {
        // Astra Round-2 Test F4: Exact Parent-Solve CBV Safe Re-Solving Certificate verification
        // comparing Parent Fixed vs Parent CBV Gadget (floor=0.0) vs Bounded Gadget (floor=0.75)!
        let board = Board::from_str("Kh8h5s2s3h").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AKs,AQs,KQs").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,99,AKs,AJs,KJs").unwrap();
        let template = TreeTemplate {
            action_abstraction: ActionAbstraction::conservative_default(),
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let tree = TreeBuilder::new(template)
            .unwrap()
            .build(Spot {
                board,
                pot: 1000,
                effective_stack: 2500,
                oop_range: oop.clone(),
                ip_range: ip.clone(),
                first_player: Player::Oop,
            })
            .unwrap();
        let config = RealCfrConfig {
            iterations: 256,
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 2.0,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        let mut parent = NodeLocalCfrSolver::new(tree.clone(), oop.clone(), ip.clone()).unwrap();
        parent.run_with_progress(config, |_| {}).unwrap();
        let oop_w: Vec<f32> = parent.oop_combos().iter().map(|c| c.weight).collect();
        let ip_w: Vec<f32> = parent.ip_combos().iter().map(|c| c.weight).collect();
        // Extract exact Villain (IP) Counterfactual Best-Response Values B_j^0 against Parent OOP strategy!
        let parent_ip_cbv = parent
            .best_response_cfv_at_node(0, Player::Ip, &oop_w, &ip_w)
            .unwrap();
        let parent_ip_br_tot: f64 = parent_ip_cbv
            .iter()
            .zip(&ip_w)
            .map(|(&v, &w)| v as f64 * w as f64)
            .sum();

        // Re-solve with true unconstrained Parent CBV gadget (min_enter_prob = 0.0)
        let mut child_safe = NodeLocalCfrSolver::new(tree.clone(), oop.clone(), ip.clone()).unwrap();
        child_safe
            .set_bounded_safe_subgame_constraint(
                SafeSubgameConstraint {
                    constrained_player: Player::Ip,
                    alt_values: parent_ip_cbv.clone(),
                },
                0.0,
            )
            .unwrap();
        child_safe.run_with_progress(config, |_| {}).unwrap();
        let child_ip_cbv = child_safe
            .best_response_cfv_at_node(0, Player::Ip, &oop_w, &ip_w)
            .unwrap();
        let child_ip_br_tot: f64 = child_ip_cbv
            .iter()
            .zip(&ip_w)
            .map(|(&v, &w)| v as f64 * w as f64)
            .sum();

        // Also test bounded gadget (min_enter_prob = 0.75)
        let mut child_bounded = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        child_bounded
            .set_bounded_safe_subgame_constraint(
                SafeSubgameConstraint {
                    constrained_player: Player::Ip,
                    alt_values: parent_ip_cbv,
                },
                0.75,
            )
            .unwrap();
        child_bounded.run_with_progress(config, |_| {}).unwrap();
        let bounded_ip_cbv = child_bounded
            .best_response_cfv_at_node(0, Player::Ip, &oop_w, &ip_w)
            .unwrap();
        let bounded_ip_br_tot: f64 = bounded_ip_cbv
            .iter()
            .zip(&ip_w)
            .map(|(&v, &w)| v as f64 * w as f64)
            .sum();

        let ip_mass: f64 = ip_w.iter().map(|&w| w as f64).sum::<f64>().max(1.0);
        let oop_mass: f64 = oop_w.iter().map(|&w| w as f64).sum::<f64>().max(1.0);
        let denom = ip_mass * oop_mass;
        let diff_safe = (child_ip_br_tot - parent_ip_br_tot) / denom;
        let diff_bounded = (bounded_ip_br_tot - parent_ip_br_tot) / denom;
        assert!(
            diff_safe <= 2.0,
            "Parent CBV safe gadget (floor=0.0) increased Villain BR value by {diff_safe:.3} chips!"
        );
        assert!(
            diff_bounded <= 2.0,
            "Bounded safe gadget (floor=0.75) increased Villain BR value by {diff_bounded:.3} chips!"
        );
        // Verify exact Gadget Game exploitability converges near 0 (not inflated by missing TakeAlt!).
        let safe_exp = child_safe.exploitability(1).unwrap().exploitability_bb_per_100;
        let bounded_exp = child_bounded
            .exploitability(1)
            .unwrap()
            .exploitability_bb_per_100;
        assert!(
            safe_exp <= 5.0,
            "Unconstrained Safe Gadget exploitability should converge near 0, got {safe_exp:.2}"
        );
        assert!(
            bounded_exp <= 5.0,
            "Bounded Safe Gadget exploitability should converge near 0, got {bounded_exp:.2}"
        );
    }

    #[test]
    fn chance_child_conditional_br_cfv_matches_unpermuted_river_and_commit_shift() {
        let board = Board::from_str("KhJh7d8c").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,QTs").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JTs").unwrap();
        let template = TreeTemplate {
            action_abstraction: ActionAbstraction {
                min_bet: 100,
                flop: crate::StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: vec![],
                },
                turn: crate::StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: vec![],
                },
                river: crate::StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: vec![],
                },
                raise: RaisePolicy {
                    raise_multiplier: 2.0,
                    raise_sizes: vec![],
                    max_raises_per_street: 0,
                    shove_spr_threshold: 0.0,
                    shove_commit_fraction: 1.0,
                    add_all_in_threshold: 0.0,
                    force_all_in_threshold: 0.0,
                    merging_threshold: 0.0,
                },
            },
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let tree = TreeBuilder::new(template)
            .unwrap()
            .build(Spot {
                board,
                pot: 1000,
                effective_stack: 2000,
                oop_range: oop.clone(),
                ip_range: ip.clone(),
                first_player: Player::Oop,
            })
            .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        solver
            .run_with_progress(
                RealCfrConfig {
                    iterations: 200,
                    variant: RealCfrVariant::DcfrPlus {
                        alpha: 1.5,
                        gamma: 3.5,
                    },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
        // Find Turn bet500-call -> Chance node (pot=2000, commit=500).
        let bet_chance = (0..solver.nodes.len())
            .find(|&nid| {
                solver.is_chance_node(nid) && solver.nodes[nid].get().pot == 2000
            })
            .expect("expected Turn bet-call chance node with pot=2000");
        let river_card = Card::from_str("2s").unwrap();
        let u_oop = solver
            .chance_child_conditional_br_cfv(bet_chance, river_card, Player::Oop)
            .unwrap();
        let u_ip = solver
            .chance_child_conditional_br_cfv(bet_chance, river_card, Player::Ip)
            .unwrap();
        // Verify River-root-scale values are bounded in [0, 2000 + stack] and average sum >= river_pot (2000).
        let (oop_r, ip_r) = solver.reach_at_node(bet_chance).unwrap();
        let mut w_oop = 0.0f64;
        let mut sum_oop = 0.0f64;
        for (cw, (&u, &r)) in solver.oop_combos().iter().zip(u_oop.iter().zip(&oop_r)) {
            if cw.first != river_card && cw.second != river_card && r > 0.0 {
                assert!(u >= -1e-2 && u <= 4001.0, "out-of-range u_oop={u}");
                w_oop += r as f64;
                sum_oop += r as f64 * u as f64;
            }
        }
        let mut w_ip = 0.0f64;
        let mut sum_ip = 0.0f64;
        for (cw, (&u, &r)) in solver.ip_combos().iter().zip(u_ip.iter().zip(&ip_r)) {
            if cw.first != river_card && cw.second != river_card && r > 0.0 {
                assert!(u >= -1e-2 && u <= 4001.0, "out-of-range u_ip={u}");
                w_ip += r as f64;
                sum_ip += r as f64 * u as f64;
            }
        }
        let mean_sum = sum_oop / w_oop.max(1e-9) + sum_ip / w_ip.max(1e-9);
        assert!(
            mean_sum >= 1900.0 && mean_sum <= 2150.0,
            "expected River-root BR sum near 2000 chips, got {mean_sum:.1}"
        );
    }

    #[test]
    fn maxmargin_safe_subgame_converges_and_prevents_enter_collapse() {
        // Dominated off-tree 7x River raise: every OOP combo has `u_alt > u_enter` under Hero's
        // defense, which causes pure CFR-D (`min_enter=0`) to collapse `eff_oop -> 0`.
        // Exact Moravcik et al. (2016) Maxmargin MUST keep non-zero `eff_oop`, converge exploitability
        // near 0, and achieve non-positive worst-case Villain margin (`max_j (u_enter - u_alt) <= 0`).
        let board = Board::from_str("Td8d3cThAs").unwrap();
        let oop = RangeSpec::from_str("TT,88,ATs,KQo,76s,65s,54s").unwrap();
        let ip = RangeSpec::from_str("AA,ATs,KTs,A9s,76s").unwrap();
        let pub_state = crate::PublicState {
            board,
            street: Street::River,
            pot: 3850,
            oop_stack: 17000,
            ip_stack: 19150,
            oop_street_commit: 2500,
            ip_street_commit: 350,
            last_raise_size: 2150,
            raises_this_street: 1,
            checks_this_street: 0,
            can_donk: false,
            player: Player::Ip,
        };
        let template = TreeTemplate {
            action_abstraction: ActionAbstraction {
                min_bet: 100,
                flop: crate::StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: vec![],
                },
                turn: crate::StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: vec![],
                },
                river: crate::StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: vec![],
                },
                raise: RaisePolicy {
                    raise_multiplier: 2.0,
                    raise_sizes: vec![crate::RaiseSizeSpec::AllIn],
                    max_raises_per_street: 3,
                    shove_spr_threshold: 0.0,
                    shove_commit_fraction: 1.0,
                    add_all_in_threshold: 0.0,
                    force_all_in_threshold: 0.0,
                    merging_threshold: 0.0,
                },
            },
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let (tree, _) = TreeBuilder::new(template)
            .unwrap()
            .build_from_state_with_forced_path(
                pub_state,
                oop.clone(),
                ip.clone(),
                crate::DepthLimit::None,
                &[],
                None,
            )
            .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        // Set dominated alt values (`u_alt = 4800` for nuts, `2500` for air, scaled by M_j).
        let ip_reach: Vec<f32> = solver.ip_combos().iter().map(|c| c.weight).collect();
        let mut m_j = vec![0.0f32; solver.oop_combos().len()];
        opponent_weights_for_fast_into(
            &ip_reach,
            &solver.oop_same_ip_combo_indices,
            &live_combo_targets(solver.oop_combos(), &solver.nodes[0].get().board),
            &live_combo_targets(solver.ip_combos(), &solver.nodes[0].get().board),
            1.0,
            &mut m_j,
        );
        let alt_values: Vec<f32> = solver
            .oop_combos()
            .iter()
            .zip(&m_j)
            .map(|(cw, &mj)| {
                let is_strong = cw.first.rank == crate::Rank::Ace
                    || cw.first.rank == crate::Rank::Ten
                    || cw.first.rank == crate::Rank::Eight;
                mj * if is_strong { 4800.0 } else { 2500.0 }
            })
            .collect();
        solver
            .set_maxmargin_safe_subgame_constraint(SafeSubgameConstraint {
                constrained_player: Player::Oop,
                alt_values,
            })
            .unwrap();
        solver
            .run_with_progress(
                RealCfrConfig {
                    iterations: 2000,
                    variant: RealCfrVariant::DcfrPlus {
                        alpha: 1.5,
                        gamma: 2.0,
                    },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
        let (eff_oop, _) = solver.effective_root_reaches();
        let eff_oop_sum: f32 = eff_oop.iter().sum();
        assert!(
            eff_oop_sum > 0.5,
            "Maxmargin must never collapse OOP entering reach, got {eff_oop_sum:.6}"
        );
        let exp = solver.exploitability(1).unwrap();
        assert!(
            exp.exploitability_bb_per_100 < 10.0,
            "Maxmargin exploitability should converge near 0 (<0.26% of 3850 pot), got {:.3} bb/100 (oop_gain={:.3}, ip_gain={:.3}, prof_o={:.2}, prof_i={:.2})",
            exp.exploitability_bb_per_100,
            exp.oop_gain,
            exp.ip_gain,
            exp.profile_oop_value,
            exp.profile_ip_value
        );
        // Safety guarantee: worst-case OOP conditional margin `max_j (u_enter_j^BR - u_alt_j)` must be <= 0
        // (within solver tolerance), proving OOP cannot profit from deviating to the dominated 7x raise!
        assert!(
            exp.oop_best_response_value <= 10.0,
            "Maxmargin safety violated: OOP worst-case margin = {:.2} chips (> 0)!",
            exp.oop_best_response_value
        );
        // Pure air 7h6h must fold >95% facing 7x check-raise!
        let strat = solver.root_strategy().unwrap();
        let c7 = Card::from_str("7h").unwrap();
        let c6 = Card::from_str("6h").unwrap();
        let pos = solver
            .ip_combos()
            .iter()
            .position(|c| (c.first == c7 && c.second == c6) || (c.first == c6 && c.second == c7))
            .expect("7h6h present");
        let p_fold = strat.action_major[pos];
        assert!(
            p_fold > 0.95,
            "Pure air 7h6h must fold >95% under Maxmargin safe solving, got p_fold={p_fold:.4}"
        );
    }

    #[test]
    fn flop_allin_matrix_matches_exact_1176_runout_showdown() {
        let board = Board::from_str("Kd8c3s").unwrap();
        let oop_range =
            RangeSpec::from_str("KK:0.2,88:0.8,33:0.9,AA:0.1,AK:0.4,K9s:0.7,Q9o:0.5,72o:0.3")
                .unwrap();
        let ip_range =
            RangeSpec::from_str("KK:0.9,88:0.7,AA:0.9,AK:0.8,K8s:0.6,QJs:0.8,72o:0.4").unwrap();
        let state = crate::PublicState {
            street: Street::Flop,
            board: board.clone(),
            pot: 20_200,
            oop_stack: 19_800,
            ip_stack: 0,
            oop_street_commit: 0,
            ip_street_commit: 19_800,
            last_raise_size: 19_800,
            raises_this_street: 1,
            checks_this_street: 1,
            can_donk: false,
            player: Player::Oop,
        };
        let template = TreeTemplate::conservative_default();
        let (tree, _) = TreeBuilder::new(template)
            .unwrap()
            .build_from_state_with_forced_path(
                state,
                oop_range.clone(),
                ip_range.clone(),
                crate::DepthLimit::BeforeChance(Street::Flop),
                &[],
                None,
            )
            .unwrap();
        let solver_fast = NodeLocalCfrSolver::new_with_leaf_evaluator(
            tree.clone(),
            oop_range.clone(),
            ip_range.clone(),
            None,
        )
        .unwrap();
        assert!(solver_fast.flop_allin_matrix.is_some());
        let allin_node = solver_fast
            .nodes
            .iter()
            .position(|cell| {
                matches!(
                    cell.get().kind,
                    NodeLocalKind::Terminal {
                        reason: TerminalReason::AllIn,
                        ..
                    }
                )
            })
            .expect("flop jam tree must have an AllIn terminal");

        // Build exact 1,176-runout PreparedTerminalBoard reference directly.
        let mut solver_ref =
            NodeLocalCfrSolver::new_with_leaf_evaluator(tree, oop_range, ip_range, None).unwrap();
        solver_ref.flop_allin_matrix = None;
        let runouts = terminal_boards(&board).unwrap();
        assert_eq!(runouts.len(), 1176);
        let mut indices = Vec::with_capacity(runouts.len());
        for rb in &runouts {
            let key = unordered_board_key(rb);
            let idx = if let Some(&i) = solver_ref.terminal_cache_index_by_key.get(&key) {
                i
            } else {
                let prepared = PreparedTerminalBoard::cached(rb).unwrap();
                let mut oop_targets_sorted =
                    prepared_combo_targets(&prepared, &solver_ref.oop_combos);
                let mut ip_targets_sorted =
                    prepared_combo_targets(&prepared, &solver_ref.ip_combos);
                let oop_targets = oop_targets_sorted.clone();
                let ip_targets = ip_targets_sorted.clone();
                let mut oop_board_targets_sorted = prepared_board_targets(&oop_targets);
                let mut ip_board_targets_sorted = prepared_board_targets(&ip_targets);
                prepared.sort_indices_by_strength(&mut oop_board_targets_sorted);
                prepared.sort_indices_by_strength(&mut ip_board_targets_sorted);
                sort_combo_targets_by_strength(&prepared, &mut oop_targets_sorted);
                sort_combo_targets_by_strength(&prepared, &mut ip_targets_sorted);
                let i = solver_ref.terminal_cache.len();
                solver_ref.terminal_cache_index_by_key.insert(key, i);
                solver_ref.terminal_cache.push(NodeLocalTerminalCache {
                    prepared,
                    oop_targets,
                    ip_targets,
                    oop_targets_sorted,
                    ip_targets_sorted,
                    oop_river_targets_sorted: Vec::new(),
                    ip_river_targets_sorted: Vec::new(),
                    oop_board_targets_sorted,
                    ip_board_targets_sorted,
                });
                i
            };
            indices.push(idx);
        }
        solver_ref.nodes[allin_node].get_mut().terminal_cache_indices = indices;

        let oop_r: Vec<f32> = solver_fast
            .oop_combos
            .iter()
            .map(|c| if board.contains(c.first) || board.contains(c.second) { 0.0 } else { c.weight })
            .collect();
        let ip_r: Vec<f32> = solver_fast
            .ip_combos
            .iter()
            .map(|c| if board.contains(c.first) || board.contains(c.second) { 0.0 } else { c.weight })
            .collect();
        let pot = solver_fast.nodes[allin_node].get().pot;
        for player in [Player::Oop, Player::Ip] {
            let n = match player {
                Player::Oop => solver_fast.oop_combos.len(),
                Player::Ip => solver_fast.ip_combos.len(),
            };
            let mut out_fast = vec![0.0f32; n];
            let mut out_ref = vec![0.0f32; n];
            let mut sc_fast = NodeLocalScratch::new(&solver_fast);
            let mut sc_ref = NodeLocalScratch::new(&solver_ref);
            solver_fast
                .showdown_side_into(allin_node, pot, player, &oop_r, &ip_r, &mut out_fast, &mut sc_fast)
                .unwrap();
            solver_ref
                .showdown_side_into(allin_node, pot, player, &oop_r, &ip_r, &mut out_ref, &mut sc_ref)
                .unwrap();
            let mut max_rel_err = 0.0f32;
            for (k, (&a, &b)) in out_fast.iter().zip(&out_ref).enumerate() {
                let rel_err = (a - b).abs() / b.abs().max(pot as f32);
                if rel_err > max_rel_err {
                    max_rel_err = rel_err;
                }
                assert!(
                    rel_err < 5e-5,
                    "FlopAllInMatrix mismatch for {player:?} combo {k}: fast={a} ref={b} rel_err={rel_err}"
                );
            }
            assert!(max_rel_err < 5e-5);
        }
    }

    #[test]
    fn audit_low_reach_time_average_has_no_last_iterate_oscillation() {
        // Regression invariant: on River raise nodes where a combo's own reach falls below
        // 1% of root weight (`own_r < 0.01 * root_w`), `strategy_at_node` MUST still return the
        // smooth DCFR+ time-average rather than falling back to last-iterate `reg_strat`
        // (which oscillated 0% <-> 100% between consecutive iterations!).
        use crate::tree::{PublicState, TreeBuilder, TreeTemplate};
        let board = Board::from_str("KsQs8s3c5h").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,AKs,AQs,Q9s,J9s,T9s,76s,65s,54s").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AKs,AQs,KQs,QJs,JTs,87s,76s,65s").unwrap();
        let state = PublicState {
            street: Street::River,
            board,
            pot: 1_000,
            oop_stack: 9_500,
            ip_stack: 9_500,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 100,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let template = TreeTemplate::conservative_default();
        let (tree, _) = TreeBuilder::new(template)
            .unwrap()
            .build_from_state_with_forced_path(
                state,
                oop.clone(),
                ip.clone(),
                crate::DepthLimit::None,
                &[],
                None,
            )
            .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        let cfg1 = RealCfrConfig {
            iterations: 128,
            variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(cfg1, |_| {}).unwrap();
        // Find a raise-response decision node (depth >= 2)
        let target_nid = (0..solver.nodes.len())
            .find(|&nid| {
                matches!(solver.nodes[nid].get().kind, NodeLocalKind::Decision { .. })
                    && solver.nodes[nid].get().pot > 1_000
                    && solver.actions_at_node(nid).len() >= 2
            })
            .expect("expected raise-response node");
        let s128 = solver.strategy_at_node(target_nid).unwrap();
        let cfg2 = RealCfrConfig {
            iterations: 1,
            variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(cfg2, |_| {}).unwrap();
        let s129 = solver.strategy_at_node(target_nid).unwrap();
        assert_eq!(s128.action_major.len(), s129.action_major.len());
        let n_act = s128.actions;
        let n_c = s128.combos;
        let mut max_l1 = 0.0f32;
        for c in 0..n_c {
            let mut l1 = 0.0f32;
            for a in 0..n_act {
                l1 += (s128.action_major[a * n_c + c] - s129.action_major[a * n_c + c]).abs();
            }
            max_l1 = max_l1.max(l1);
        }
        assert!(
            max_l1 < 0.08,
            "low-reach node exhibited last-iterate oscillation between iter 128 and 129: max_l1={max_l1:.4}"
        );
    }

    #[test]
    fn rake_config_validation_and_pot_formula() {
        assert!(!RakeConfig::NONE.is_raked());
        assert_eq!(RakeConfig::NONE.rake_for_pot(10_000, false), 0.0);
        assert_eq!(RakeConfig::NONE.marginal_rate_for_pot(10_000, false), 0.0);

        assert!(RakeConfig::new(-0.01, 100.0).is_err());
        assert!(RakeConfig::new(1.0, 100.0).is_err());
        assert!(RakeConfig::new(f32::NAN, 100.0).is_err());
        assert!(RakeConfig::new(0.05, -1.0).is_err());
        assert!(RakeConfig::new(0.05, f32::NAN).is_err());

        let r = RakeConfig::new(0.05, 300.0).unwrap();
        assert!(r.is_raked());
        // No flop, no drop on preflop folds
        assert_eq!(r.rake_for_pot(1_000, true), 0.0);
        assert_eq!(r.marginal_rate_for_pot(1_000, true), 0.0);
        // Uncapped postflop pot (< 6000)
        assert!((r.rake_for_pot(2_000, false) - 100.0).abs() < 1e-5);
        assert!((r.marginal_rate_for_pot(2_000, false) - 0.05).abs() < 1e-7);
        // Capped postflop pot (>= 6000)
        assert!((r.rake_for_pot(6_000, false) - 300.0).abs() < 1e-5);
        assert_eq!(r.marginal_rate_for_pot(6_000, false), 0.0);
        assert!((r.rake_for_pot(20_000, false) - 300.0).abs() < 1e-5);
        assert_eq!(r.marginal_rate_for_pot(20_000, false), 0.0);

        let r_all = r.with_no_flop_no_drop(false);
        assert!((r_all.rake_for_pot(1_000, true) - 50.0).abs() < 1e-5);
    }

    #[test]
    fn raked_river_turn_and_flop_allin_exact_conservation_and_convergence() {
        use crate::PublicState;
        use std::str::FromStr;

        // 1. River exact raked Nash equilibrium (5% rake, 300 chip cap; pot=1000, stack=3000)
        let board = Board::from_str("Kd8c3s2h5d").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AKs,AQs,KQs,87s,76s,65s").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99,AKs,AQs,KJs,QJs,76s,54s").unwrap();
        let state = PublicState {
            street: Street::River,
            board: board.clone(),
            pot: 1_000,
            oop_stack: 3_000,
            ip_stack: 3_000,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 100,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let template = TreeTemplate::conservative_default();
        let (tree, _) = TreeBuilder::new(template.clone())
            .unwrap()
            .build_from_state_with_forced_path(
                state.clone(),
                oop.clone(),
                ip.clone(),
                crate::DepthLimit::None,
                &[],
                None,
            )
            .unwrap();

        let cfg = RealCfrConfig {
            iterations: 400,
            variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };

        // Zero-rake reference
        let mut s_zero = NodeLocalCfrSolver::new(tree.clone(), oop.clone(), ip.clone()).unwrap();
        s_zero.run_with_progress(cfg, |_| {}).unwrap();
        let exp_zero = s_zero.exploitability(1).unwrap();
        assert!(
            ((exp_zero.profile_oop_value + exp_zero.profile_ip_value) - 1_000.0).abs() < 1e-2,
            "zero-rake sum should equal pot=1000: got {}",
            exp_zero.profile_oop_value + exp_zero.profile_ip_value
        );

        // Raked 5% cap=300: total EV must be strictly in [pot - cap, pot - rate*pot] = [700, 950]
        // and exploitability must converge cleanly (< 0.5% pot).
        let rake = RakeConfig::new(0.05, 300.0).unwrap();
        let mut s_rake = NodeLocalCfrSolver::new(tree.clone(), oop.clone(), ip.clone())
            .unwrap()
            .with_rake(rake)
            .unwrap();
        s_rake.run_with_progress(cfg, |_| {}).unwrap();
        let exp_rake = s_rake.exploitability(1).unwrap();
        let sum_rake = exp_rake.profile_oop_value + exp_rake.profile_ip_value;
        assert!(
            sum_rake >= 700.0 - 1e-2 && sum_rake <= 950.0 + 1e-2,
            "raked River EV sum {sum_rake:.3} out of exact bounds [700, 950]"
        );
        assert!(
            exp_rake.exploitability_chips < 5.0,
            "raked River exploitability did not converge: {:.4} chips",
            exp_rake.exploitability_chips
        );
        // Setting rake after running must error.
        assert!(s_rake.set_rake(RakeConfig::NONE).is_err());

        // Constant capped rake (cap=120 <= 0.05 * 2500 -> every terminal pot >= 1000 with rate=0.20 has exact rake=120!)
        // When rake == cap at EVERY terminal, V_OOP + V_IP must equal EXACTLY pot - cap = 880.0!
        let rake_const = RakeConfig::new(0.20, 120.0).unwrap();
        let mut s_const = NodeLocalCfrSolver::new(tree, oop.clone(), ip.clone())
            .unwrap()
            .with_rake(rake_const)
            .unwrap();
        s_const.run_with_progress(cfg, |_| {}).unwrap();
        let exp_const = s_const.exploitability(1).unwrap();
        let sum_const = exp_const.profile_oop_value + exp_const.profile_ip_value;
        assert!(
            (sum_const - 880.0).abs() < 1e-2,
            "always-capped rake EV sum must equal exact pot-cap=880.0, got {sum_const:.4}"
        );
        assert!(exp_const.exploitability_chips < 5.0);

        // 2. Flop All-In matrix exact parity vs 1,176-runout reference under non-zero rake!
        let f_board = Board::from_str("As8d4c").unwrap();
        let f_oop = RangeSpec::from_str("AA,KK,QQ,AKs,QJs,87s").unwrap();
        let f_ip = RangeSpec::from_str("KK,QQ,JJ,AQs,KQs,76s").unwrap();
        let f_state = PublicState {
            street: Street::Flop,
            board: f_board.clone(),
            pot: 1_000,
            oop_stack: 2_000,
            ip_stack: 0,
            oop_street_commit: 0,
            ip_street_commit: 2_000,
            last_raise_size: 2_000,
            raises_this_street: 1,
            checks_this_street: 1,
            can_donk: false,
            player: Player::Oop,
        };
        let (f_tree, _) = TreeBuilder::new(template)
            .unwrap()
            .build_from_state_with_forced_path(
                f_state,
                f_oop.clone(),
                f_ip.clone(),
                crate::DepthLimit::BeforeChance(Street::Flop),
                &[],
                None,
            )
            .unwrap();
        let rake_f = RakeConfig::new(0.05, 180.0).unwrap();
        let s_fast = NodeLocalCfrSolver::new_with_leaf_evaluator(
            f_tree.clone(),
            f_oop.clone(),
            f_ip.clone(),
            None,
        )
        .unwrap()
        .with_rake(rake_f)
        .unwrap();
        assert!(s_fast.flop_allin_matrix.is_some());
        let allin_nid = s_fast
            .nodes
            .iter()
            .position(|c| {
                matches!(
                    c.get().kind,
                    NodeLocalKind::Terminal {
                        reason: TerminalReason::AllIn,
                        ..
                    }
                )
            })
            .unwrap();
        let mut s_ref =
            NodeLocalCfrSolver::new_with_leaf_evaluator(f_tree, f_oop, f_ip, None)
                .unwrap()
                .with_rake(rake_f)
                .unwrap();
        s_ref.flop_allin_matrix = None;
        let runouts = terminal_boards(&f_board).unwrap();
        let mut idxs = Vec::with_capacity(runouts.len());
        for rb in &runouts {
            let key = unordered_board_key(rb);
            let idx = if let Some(&i) = s_ref.terminal_cache_index_by_key.get(&key) {
                i
            } else {
                let prepared = PreparedTerminalBoard::cached(rb).unwrap();
                let mut oop_targets_sorted = prepared_combo_targets(&prepared, &s_ref.oop_combos);
                let mut ip_targets_sorted = prepared_combo_targets(&prepared, &s_ref.ip_combos);
                sort_combo_targets_by_strength(&prepared, &mut oop_targets_sorted);
                sort_combo_targets_by_strength(&prepared, &mut ip_targets_sorted);
                let i = s_ref.terminal_cache.len();
                s_ref.terminal_cache_index_by_key.insert(key, i);
                s_ref.terminal_cache.push(NodeLocalTerminalCache {
                    prepared,
                    oop_targets: Vec::new(),
                    ip_targets: Vec::new(),
                    oop_targets_sorted,
                    ip_targets_sorted,
                    oop_river_targets_sorted: Vec::new(),
                    ip_river_targets_sorted: Vec::new(),
                    oop_board_targets_sorted: Vec::new(),
                    ip_board_targets_sorted: Vec::new(),
                });
                i
            };
            idxs.push(idx);
        }
        s_ref.nodes[allin_nid].get_mut().terminal_cache_indices = idxs;
        let oop_r: Vec<f32> = s_fast.oop_combos.iter().map(|c| c.weight).collect();
        let ip_r: Vec<f32> = s_fast.ip_combos.iter().map(|c| c.weight).collect();
        let pot = s_fast.nodes[allin_nid].get().pot;
        let mut sc_f = NodeLocalScratch::new(&s_fast);
        let mut sc_r = NodeLocalScratch::new(&s_ref);
        for player in [Player::Oop, Player::Ip] {
            let len = match player {
                Player::Oop => s_fast.oop_combos.len(),
                Player::Ip => s_fast.ip_combos.len(),
            };
            let mut out_f = vec![0.0f32; len];
            let mut out_r = vec![0.0f32; len];
            s_fast
                .showdown_side_into(allin_nid, pot, player, &oop_r, &ip_r, &mut out_f, &mut sc_f)
                .unwrap();
            s_ref
                .showdown_side_into(allin_nid, pot, player, &oop_r, &ip_r, &mut out_r, &mut sc_r)
                .unwrap();
            for (&a, &b) in out_f.iter().zip(&out_r) {
                let rel_err = (a - b).abs() / b.abs().max(pot as f32);
                assert!(
                    rel_err < 1e-5,
                    "raked flop_allin_matrix mismatch ({player:?}): fast={a} ref={b} rel_err={rel_err:.2e}"
                );
            }
        }
        // Check exact conservation: E[V_OOP] + E[V_IP] == pot - rake(allin_pot) - commits
        let mut out_o = vec![0.0f32; s_fast.oop_combos.len()];
        let mut out_i = vec![0.0f32; s_fast.ip_combos.len()];
        s_fast
            .showdown_side_into(allin_nid, pot, Player::Oop, &oop_r, &ip_r, &mut out_o, &mut sc_f)
            .unwrap();
        s_fast
            .showdown_side_into(allin_nid, pot, Player::Ip, &oop_r, &ip_r, &mut out_i, &mut sc_f)
            .unwrap();
        let z = s_fast.legal_joint_weight(&oop_r, &ip_r) as f64;
        let ev_o: f64 = out_o.iter().zip(&oop_r).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>() / z;
        let ev_i: f64 = out_i.iter().zip(&ip_r).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>() / z;
        let expected_net = (pot as f64 - rake_f.rake_for_pot(pot, false) as f64)
            - s_fast.nodes[allin_nid].get().oop_total_commit as f64
            - s_fast.nodes[allin_nid].get().ip_total_commit as f64;
        assert!(
            (ev_o + ev_i - expected_net).abs() < 1e-2,
            "raked Flop AllIn conservation failed: ev_o={ev_o:.4} + ev_i={ev_i:.4} != {expected_net:.4}"
        );

        // 3. Exact 48-River Turn->River raked equilibrium (5% rake, cap=300; pot=1800, stack=3600)
        let t_board = Board::from_str("Kd8c3s2h").unwrap();
        let t_oop = RangeSpec::from_str("AA,KK,QQ,AKs,QJs,87s").unwrap();
        let t_ip = RangeSpec::from_str("KK,QQ,JJ,AQs,KQs,76s").unwrap();
        let t_state = PublicState {
            street: Street::Turn,
            board: t_board,
            pot: 1_800,
            oop_stack: 3_600,
            ip_stack: 3_600,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 100,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let (t_tree, _) = TreeBuilder::new(TreeTemplate::conservative_default())
            .unwrap()
            .build_from_state_with_forced_path(
                t_state,
                t_oop.clone(),
                t_ip.clone(),
                crate::DepthLimit::None,
                &[],
                None,
            )
            .unwrap();
        let mut s_turn = NodeLocalCfrSolver::new(t_tree, t_oop, t_ip)
            .unwrap()
            .with_rake(RakeConfig::new(0.05, 300.0).unwrap())
            .unwrap();
        s_turn
            .run_with_progress(
                RealCfrConfig {
                    iterations: 160,
                    variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
                    average_strategy: RealCfrAverageStrategy::ReachWeighted,
                },
                |_| {},
            )
            .unwrap();
        let exp_t = s_turn.exploitability(1).unwrap();
        let sum_t = exp_t.profile_oop_value + exp_t.profile_ip_value;
        assert!(
            sum_t >= 1_500.0 - 1.0 && sum_t <= 1_710.0 + 1.0,
            "raked Turn->River EV sum {sum_t:.3} out of exact bounds [1500, 1710]"
        );
        assert!(
            exp_t.exploitability_chips < 10.0,
            "raked Turn->River exploitability did not converge: {:.4} chips",
            exp_t.exploitability_chips
        );
    }

    #[test]
    fn raked_capped_stack_sobolev_derivative_matches_central_fd() {
        use crate::{ActionAbstraction, BetSizeSpec, ChanceExpansion, PublicState};
        use std::str::FromStr;

        // Capped rake (`rate=0.05, cap=100`, pot=1000, stack=1500 -> all-in pot=4000 -> rake=100 constant!).
        // Because rake is constant across all terminals >= 2000 and at all-in (4000), the exact
        // Envelope Theorem applies verbatim to stack-scaling perturbations.
        let board = Board::from_str("Kd8c3s2h5d").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,AKs,87s,76s").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,TT,99,AQs,65s").unwrap();
        let rake = RakeConfig::new(0.20, 100.0).unwrap(); // 20% capped at 100 -> always capped for pot >= 500
        let solve_ev = |stack: u32| -> (f64, StackScalingSobolevGradient) {
            let state = PublicState {
                street: Street::River,
                board: board.clone(),
                pot: 1_000,
                oop_stack: stack,
                ip_stack: stack,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 100,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            };
            let mut abs = ActionAbstraction::conservative_default();
            abs.river.first_bet_sizes = vec![BetSizeSpec::AllIn];
            abs.river.donk_bet_sizes = vec![BetSizeSpec::AllIn];
            let template = TreeTemplate {
                action_abstraction: abs,
                chance_expansion: ChanceExpansion::Isomorphic,
            };
            let (tree, _) = TreeBuilder::new(template)
                .unwrap()
                .build_from_state_with_forced_path(
                    state,
                    oop.clone(),
                    ip.clone(),
                    crate::DepthLimit::None,
                    &[],
                    None,
                )
                .unwrap();
            let mut solver = NodeLocalCfrSolver::new(tree, oop.clone(), ip.clone())
                .unwrap()
                .with_rake(rake)
                .unwrap();
            solver
                .run_with_progress(
                    RealCfrConfig {
                        iterations: 600,
                        variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
                        average_strategy: RealCfrAverageStrategy::ReachWeighted,
                    },
                    |_| {},
                )
                .unwrap();
            let exp = solver.exploitability(1).unwrap();
            let g = solver.stack_scaling_sobolev_gradient().unwrap();
            (exp.profile_oop_value as f64 / 1_000.0, g)
        };
        let (_, g0) = solve_ev(1_500);
        let (vp, _) = solve_ev(1_550);
        let (vm, _) = solve_ev(1_450);
        let fd = (vp - vm) / 0.10; // d(EV/pot)/d(SPR) with ΔSPR = 100/1000 = 0.10
        assert!(
            (g0.d_oop_ev_dspr - fd).abs() < 0.005,
            "raked capped Sobolev dV/dSPR mismatch: analytic={:.5} fd={:.5}",
            g0.d_oop_ev_dspr,
            fd
        );
    }

    #[test]
    fn raked_exact_oracle_parity_against_b_inary() {
        use crate::{ActionAbstraction, BetSizeSpec, ChanceExpansion, PublicState, RaisePolicy};
        use std::str::FromStr;

        // Exact third-party `b-inary/postflop-solver` reference values on identical trees
        // (`no raises`, `add_allin_threshold = 0`, `force_allin_threshold = 0`, `merging_threshold = 0`):
        //   1. River zero-rake (pot=1000, stack=2000, bets=50%/100%/a):
        //      OOP=535.772, IP=464.228, Check=34.98%
        //   2. River 5% cap=150 (pot=1000, stack=2000, bets=50%/100%/a):
        //      OOP=495.586, IP=426.491, Rake=77.923, Check=31.81%
        //   3. River 10% uncapped (pot=1000, stack=2000, bets=50%/100%/a):
        //      OOP=453.812, IP=389.302, Rake=156.886, Check=38.54%
        //   4. Turn 48-river 5% cap=300 (pot=1800, stack=3600, bets=75%/a):
        //      OOP=1242.702, IP=431.485, Rake=125.813, Check=84.19%
        let make_abs = |bets: Vec<BetSizeSpec>| -> ActionAbstraction {
            let st = crate::StreetTemplate {
                first_bet_sizes: bets.clone(),
                donk_bet_sizes: bets,
            };
            ActionAbstraction {
                min_bet: 1,
                flop: st.clone(),
                turn: st.clone(),
                river: st,
                raise: RaisePolicy {
                    raise_multiplier: 2.5,
                    raise_sizes: vec![],
                    max_raises_per_street: 0,
                    shove_spr_threshold: 0.0,
                    shove_commit_fraction: 1.0,
                    add_all_in_threshold: 0.0,
                    force_all_in_threshold: 0.0,
                    merging_threshold: 0.0,
                },
            }
        };

        let cases: &[(&str, Street, &str, u32, u32, RakeConfig, &str, &str, Vec<BetSizeSpec>, f32, f32, f32)] = &[
            (
                "riv_zero",
                Street::River,
                "Kd8c3s2h5d",
                1_000,
                2_000,
                RakeConfig::NONE,
                "AA,KK,QQ,JJ,TT,AKs,AQs,KQs,87s,76s,65s",
                "AA,KK,QQ,JJ,TT,99,AKs,AQs,KJs,QJs,76s,54s",
                vec![BetSizeSpec::PotFraction(0.5), BetSizeSpec::PotFraction(1.0), BetSizeSpec::AllIn],
                535.772,
                464.228,
                0.3498,
            ),
            (
                "riv_r5_cap150",
                Street::River,
                "Kd8c3s2h5d",
                1_000,
                2_000,
                RakeConfig::new(0.05, 150.0).unwrap(),
                "AA,KK,QQ,JJ,TT,AKs,AQs,KQs,87s,76s,65s",
                "AA,KK,QQ,JJ,TT,99,AKs,AQs,KJs,QJs,76s,54s",
                vec![BetSizeSpec::PotFraction(0.5), BetSizeSpec::PotFraction(1.0), BetSizeSpec::AllIn],
                495.586,
                426.491,
                0.3181,
            ),
            (
                "riv_r10_uncap",
                Street::River,
                "Kd8c3s2h5d",
                1_000,
                2_000,
                RakeConfig::new(0.10, f32::INFINITY).unwrap(),
                "AA,KK,QQ,JJ,TT,AKs,AQs,KQs,87s,76s,65s",
                "AA,KK,QQ,JJ,TT,99,AKs,AQs,KJs,QJs,76s,54s",
                vec![BetSizeSpec::PotFraction(0.5), BetSizeSpec::PotFraction(1.0), BetSizeSpec::AllIn],
                453.812,
                389.302,
                0.3854,
            ),
            (
                "turn_r5_cap300",
                Street::Turn,
                "Kd8c3s2h",
                1_800,
                3_600,
                RakeConfig::new(0.05, 300.0).unwrap(),
                "AA,KK,QQ,AKs,QJs,87s",
                "KK,QQ,JJ,AQs,KQs,76s",
                vec![BetSizeSpec::PotFraction(0.75), BetSizeSpec::AllIn],
                1242.702,
                431.485,
                0.8419,
            ),
        ];

        for (label, street, board_s, pot, stack, rake, oop_s, ip_s, bets, ref_o, ref_i, ref_chk) in cases {
            let board = Board::from_str(board_s).unwrap();
            let oop = RangeSpec::from_str(oop_s).unwrap();
            let ip = RangeSpec::from_str(ip_s).unwrap();
            let state = PublicState {
                street: *street,
                board,
                pot: *pot,
                oop_stack: *stack,
                ip_stack: *stack,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 100,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            };
            let template = TreeTemplate {
                action_abstraction: make_abs(bets.clone()),
                chance_expansion: ChanceExpansion::Isomorphic,
            };
            let (tree, _) = TreeBuilder::new(template)
                .unwrap()
                .build_from_state_with_forced_path(
                    state,
                    oop.clone(),
                    ip.clone(),
                    crate::DepthLimit::None,
                    &[],
                    None,
                )
                .unwrap();
            let mut solver = NodeLocalCfrSolver::new(tree, oop, ip)
                .unwrap()
                .with_rake(*rake)
                .unwrap();
            solver
                .run_with_progress(
                    RealCfrConfig {
                        iterations: 600,
                        variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
                        average_strategy: RealCfrAverageStrategy::ReachWeighted,
                    },
                    |_| {},
                )
                .unwrap();
            let exp = solver.exploitability(1).unwrap();
            let strat = solver.strategy_at_node(0).unwrap();
            let actions = solver.actions_at_node(0);
            let chk_idx = actions
                .iter()
                .position(|a| matches!(a, ActionKind::Check))
                .expect("root must have Check");
            let mut chk_mass = 0.0f64;
            let mut tot_mass = 0.0f64;
            for (c_i, cw) in solver.oop_combos().iter().enumerate() {
                let mut compat = 0.0f64;
                for icw in solver.ip_combos() {
                    if cw.first != icw.first
                        && cw.first != icw.second
                        && cw.second != icw.first
                        && cw.second != icw.second
                    {
                        compat += icw.weight as f64;
                    }
                }
                let w = cw.weight as f64 * compat;
                tot_mass += w;
                chk_mass += w * strat.action_major[chk_idx * strat.combos + c_i] as f64;
            }
            let chk_freq = (chk_mass / tot_mass) as f32;
            let err_o = (exp.profile_oop_value - *ref_o).abs();
            let err_i = (exp.profile_ip_value - *ref_i).abs();
            let err_c = (chk_freq - *ref_chk).abs();
            println!(
                "{label:15}: OOP={:8.3} (ref {:8.3}, err={err_o:.3}) | IP={:8.3} (ref {:8.3}, err={err_i:.3}) | Chk={:.4} (ref {:.4}) | exp={:.4}",
                exp.profile_oop_value,
                ref_o,
                exp.profile_ip_value,
                ref_i,
                chk_freq,
                ref_chk,
                exp.exploitability_chips
            );
            assert!(
                err_o < 0.8 && err_i < 0.8,
                "{label}: EV mismatch vs b-inary! got OOP={:.3} IP={:.3} (ref {:.3}, {:.3}), exp={:.3}",
                exp.profile_oop_value,
                exp.profile_ip_value,
                ref_o,
                ref_i,
                exp.exploitability_chips
            );
            assert!(
                err_c < 0.03,
                "{label}: Check freq mismatch vs b-inary! got {:.4} ref {:.4}",
                chk_freq,
                ref_chk
            );
        }
    }

    #[test]
    fn icm_exact_chipev_equivalence_bubble_factor_and_flop_allin_tie_parity() {
        use crate::{ActionAbstraction, BetSizeSpec, ChanceExpansion, PublicState, RaisePolicy};
        use std::str::FromStr;

        // 1. 2-player winner-take-all ICM must match exact ChipEV identically!
        let board = Board::from_str("Kd8c3s2h5d").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AKs,AQs,KQs,87s,76s,65s").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99,AKs,AQs,KJs,QJs,76s,54s").unwrap();
        let state = PublicState {
            street: Street::River,
            board: board.clone(),
            pot: 1_000,
            oop_stack: 2_500,
            ip_stack: 4_500,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 100,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let st = crate::StreetTemplate {
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75), BetSizeSpec::AllIn],
            donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.75), BetSizeSpec::AllIn],
        };
        let abs = ActionAbstraction {
            min_bet: 1,
            flop: st.clone(),
            turn: st.clone(),
            river: st,
            raise: RaisePolicy {
                raise_multiplier: 2.5,
                raise_sizes: vec![],
                max_raises_per_street: 0,
                shove_spr_threshold: 0.0,
                shove_commit_fraction: 1.0,
                add_all_in_threshold: 0.0,
                force_all_in_threshold: 0.0,
                merging_threshold: 0.0,
            },
        };
        let template = TreeTemplate {
            action_abstraction: abs,
            chance_expansion: ChanceExpansion::Isomorphic,
        };
        let (tree, _) = TreeBuilder::new(template.clone())
            .unwrap()
            .build_from_state_with_forced_path(
                state,
                oop.clone(),
                ip.clone(),
                crate::DepthLimit::None,
                &[],
                None,
            )
            .unwrap();
        let cfg = RealCfrConfig {
            iterations: 400,
            variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        };

        let mut s_cev = NodeLocalCfrSolver::new(tree.clone(), oop.clone(), ip.clone()).unwrap();
        s_cev.run_with_progress(cfg, |_| {}).unwrap();
        let exp_cev = s_cev.exploitability(1).unwrap();

        let icm_hu = IcmConfig::new(1_000, 2_500, 4_500, vec![], vec![1.0]).unwrap();
        let mut s_hu_icm = NodeLocalCfrSolver::new(tree.clone(), oop.clone(), ip.clone())
            .unwrap()
            .with_icm(icm_hu)
            .unwrap();
        s_hu_icm.run_with_progress(cfg, |_| {}).unwrap();
        let exp_hu_icm = s_hu_icm.exploitability(1).unwrap();
        assert!(
            (exp_cev.profile_oop_value - exp_hu_icm.profile_oop_value).abs() < 1e-2
                && (exp_cev.profile_ip_value - exp_hu_icm.profile_ip_value).abs() < 1e-2,
            "2-player WTA ICM must equal ChipEV: cev=({:.3},{:.3}) icm=({:.3},{:.3})",
            exp_cev.profile_oop_value,
            exp_cev.profile_ip_value,
            exp_hu_icm.profile_oop_value,
            exp_hu_icm.profile_ip_value
        );

        // 2. 3-player Bubble ICM: OOP is medium stack (2500 behind + 500 in pot = 3000),
        //    IP is chip leader (4500 behind + 500 in pot = 5000), short stack = 2000, payouts [65%, 35%].
        //    Under high Bubble Factor (BF_oop ~ 1.93), OOP must fold MORE facing IP's all-in shove
        //    and overall ICM exploitability must converge cleanly!
        let icm_bub = IcmConfig::new(1_000, 2_500, 4_500, vec![2_000.0], vec![0.65, 0.35]).unwrap();
        let mut s_bub = NodeLocalCfrSolver::new(tree, oop.clone(), ip.clone())
            .unwrap()
            .with_icm(icm_bub)
            .unwrap();
        s_bub.run_with_progress(cfg, |_| {}).unwrap();
        let exp_bub = s_bub.exploitability(1).unwrap();
        assert!(
            exp_bub.exploitability_chips < 5.0,
            "Bubble ICM River did not converge: exp={:.4}",
            exp_bub.exploitability_chips
        );
        // Find OOP facing IP's all-in after OOP checks: Check -> AllIn -> OOP response
        let oop_chk_child = s_cev.nodes[0].get().children[0];
        let ip_actions = s_cev.actions_at_node(oop_chk_child);
        let allin_act_i = ip_actions
            .iter()
            .position(|a| matches!(a, ActionKind::AllIn { .. }))
            .expect("IP must have AllIn action");
        let oop_vs_jam_nid = s_cev.nodes[oop_chk_child].get().children[allin_act_i];
        let fold_freq = |solver: &NodeLocalCfrSolver| -> f64 {
            let st = solver.strategy_at_node(oop_vs_jam_nid).unwrap();
            let acts = solver.actions_at_node(oop_vs_jam_nid);
            let fi = acts.iter().position(|a| matches!(a, ActionKind::Fold)).unwrap();
            let (oop_r, _) = solver.profile_reach_at_node(oop_vs_jam_nid).unwrap();
            let mut fm = 0.0f64;
            let mut tm = 0.0f64;
            for c in 0..st.combos {
                let w = oop_r[c] as f64;
                tm += w;
                fm += w * st.action_major[fi * st.combos + c] as f64;
            }
            fm / tm.max(1e-12)
        };
        let fold_cev = fold_freq(&s_cev);
        let fold_bub = fold_freq(&s_bub);
        let ip_jam_freq = |solver: &NodeLocalCfrSolver| -> f64 {
            let st = solver.strategy_at_node(oop_chk_child).unwrap();
            let (_, ip_r) = solver.profile_reach_at_node(oop_chk_child).unwrap();
            let mut jm = 0.0f64;
            let mut tm = 0.0f64;
            for c in 0..st.combos {
                let w = ip_r[c] as f64;
                tm += w;
                jm += w * st.action_major[allin_act_i * st.combos + c] as f64;
            }
            jm / tm.max(1e-12)
        };
        let jam_cev = ip_jam_freq(&s_cev);
        let jam_bub = ip_jam_freq(&s_bub);
        assert!(
            fold_bub > fold_cev,
            "Bubble ICM equilibrium must show tighter medium-stack call vs chip-leader shove: fold(cev={fold_cev:.3}, bub={fold_bub:.3}) ip_jam(cev={jam_cev:.3}, bub={jam_bub:.3})"
        );

        // Exact analytical Bubble-Factor calling threshold check:
        // OOP (2500 behind) faces an already-committed 2500 shove into pot=1000 (calling 2500 to win 3500):
        //   ChipEV required equity = 2500 / 6000 = 41.67%
        //   Bubble ICM [5000, 3000, 2000] payouts=[0.65, 0.35]:
        //     Required equity ~58% -> a 50% equity coinflip calls 100% in ChipEV and folds 100% in Bubble ICM!
        let cf_board = Board::from_str("2c3d7h9sJd").unwrap();
        // KK vs {AA (0% equity), QQ (100% equity)} -> exact 50.00% showdown equity, ZERO ties!
        let cf_oop = RangeSpec::from_str("KK").unwrap();
        let cf_ip = RangeSpec::from_str("AA,QQ").unwrap();
        let cf_state = PublicState {
            street: Street::River,
            board: cf_board,
            pot: 3_500, // 1000 initial pot + IP's 2500 shove
            oop_stack: 2_500,
            ip_stack: 2_000, // IP had 4500, shoved 2500 -> 2000 left behind
            oop_street_commit: 0,
            ip_street_commit: 2_500,
            last_raise_size: 2_500,
            raises_this_street: 1,
            checks_this_street: 1,
            can_donk: false,
            player: Player::Oop,
        };
        let (cf_tree, _) = TreeBuilder::new(template.clone())
            .unwrap()
            .build_from_state_with_forced_path(
                cf_state,
                cf_oop.clone(),
                cf_ip.clone(),
                crate::DepthLimit::None,
                &[],
                None,
            )
            .unwrap();
        let mut cf_cev = NodeLocalCfrSolver::new(cf_tree.clone(), cf_oop.clone(), cf_ip.clone()).unwrap();
        cf_cev.run_with_progress(cfg, |_| {}).unwrap();
        let icm_cf = IcmConfig::new(3_500, 2_500, 2_000, vec![2_000.0], vec![0.65, 0.35]).unwrap();
        let mut cf_bub = NodeLocalCfrSolver::new(cf_tree, cf_oop, cf_ip)
            .unwrap()
            .with_icm(icm_cf)
            .unwrap();
        cf_bub.run_with_progress(cfg, |_| {}).unwrap();
        let cf_acts = cf_cev.actions_at_node(0);
        let cf_fi = cf_acts.iter().position(|a| matches!(a, ActionKind::Fold)).unwrap();
        let cf_fold_cev = cf_cev.strategy_at_node(0).unwrap().action_major[cf_fi * cf_cev.oop_combos().len()];
        let cf_fold_bub = cf_bub.strategy_at_node(0).unwrap().action_major[cf_fi * cf_bub.oop_combos().len()];
        assert!(
            cf_fold_cev < 0.01 && cf_fold_bub > 0.99,
            "50%-equity call on 3-max Bubble must CALL 100% in ChipEV and FOLD 100% in ICM! cev_fold={cf_fold_cev:.4} bub_fold={cf_fold_bub:.4}"
        );

        // 3. Flop All-In `FlopAllInMatrix` exact tie_bonus parity vs 1,176-runout reference under Bubble ICM!
        let f_board = Board::from_str("As8d4c").unwrap();
        let f_oop = RangeSpec::from_str("AA,KK,QQ,AKs,QJs,87s").unwrap();
        let f_ip = RangeSpec::from_str("AA,KK,QQ,AKs,KQs,76s").unwrap();
        let f_state = PublicState {
            street: Street::Flop,
            board: f_board.clone(),
            pot: 1_000,
            oop_stack: 2_000,
            ip_stack: 0,
            oop_street_commit: 0,
            ip_street_commit: 2_000,
            last_raise_size: 2_000,
            raises_this_street: 1,
            checks_this_street: 1,
            can_donk: false,
            player: Player::Oop,
        };
        let (f_tree, _) = TreeBuilder::new(template)
            .unwrap()
            .build_from_state_with_forced_path(
                f_state,
                f_oop.clone(),
                f_ip.clone(),
                crate::DepthLimit::BeforeChance(Street::Flop),
                &[],
                None,
            )
            .unwrap();
        // Root stacks: OOP has 2000 behind, IP has 0 behind (already jammed 2000 into pot=1000 -> total 3000 in play)
        let icm_f = IcmConfig::new(1_000, 2_000, 0, vec![1_500.0], vec![0.65, 0.35]).unwrap();
        let s_fast = NodeLocalCfrSolver::new_with_leaf_evaluator(
            f_tree.clone(),
            f_oop.clone(),
            f_ip.clone(),
            None,
        )
        .unwrap()
        .with_icm(icm_f.clone())
        .unwrap();
        let allin_nid = s_fast
            .nodes
            .iter()
            .position(|c| {
                matches!(
                    c.get().kind,
                    NodeLocalKind::Terminal {
                        reason: TerminalReason::AllIn,
                        ..
                    }
                )
            })
            .unwrap();
        let mut s_ref = NodeLocalCfrSolver::new_with_leaf_evaluator(f_tree, f_oop, f_ip, None)
            .unwrap()
            .with_icm(icm_f)
            .unwrap();
        s_ref.flop_allin_matrix = None;
        let runouts = terminal_boards(&f_board).unwrap();
        let mut idxs = Vec::with_capacity(runouts.len());
        for rb in &runouts {
            let key = unordered_board_key(rb);
            let idx = if let Some(&i) = s_ref.terminal_cache_index_by_key.get(&key) {
                i
            } else {
                let prepared = PreparedTerminalBoard::cached(rb).unwrap();
                let mut oop_targets_sorted = prepared_combo_targets(&prepared, &s_ref.oop_combos);
                let mut ip_targets_sorted = prepared_combo_targets(&prepared, &s_ref.ip_combos);
                sort_combo_targets_by_strength(&prepared, &mut oop_targets_sorted);
                sort_combo_targets_by_strength(&prepared, &mut ip_targets_sorted);
                let i = s_ref.terminal_cache.len();
                s_ref.terminal_cache_index_by_key.insert(key, i);
                s_ref.terminal_cache.push(NodeLocalTerminalCache {
                    prepared,
                    oop_targets: Vec::new(),
                    ip_targets: Vec::new(),
                    oop_targets_sorted,
                    ip_targets_sorted,
                    oop_river_targets_sorted: Vec::new(),
                    ip_river_targets_sorted: Vec::new(),
                    oop_board_targets_sorted: Vec::new(),
                    ip_board_targets_sorted: Vec::new(),
                });
                i
            };
            idxs.push(idx);
        }
        s_ref.nodes[allin_nid].get_mut().terminal_cache_indices = idxs;
        let oop_r: Vec<f32> = s_fast.oop_combos.iter().map(|c| c.weight).collect();
        let ip_r: Vec<f32> = s_fast.ip_combos.iter().map(|c| c.weight).collect();
        let pot = s_fast.nodes[allin_nid].get().pot;
        let mut sc_f = NodeLocalScratch::new(&s_fast);
        let mut sc_r = NodeLocalScratch::new(&s_ref);
        for player in [Player::Oop, Player::Ip] {
            let len = match player {
                Player::Oop => s_fast.oop_combos.len(),
                Player::Ip => s_fast.ip_combos.len(),
            };
            let mut out_f = vec![0.0f32; len];
            let mut out_r = vec![0.0f32; len];
            s_fast
                .showdown_side_into(allin_nid, pot, player, &oop_r, &ip_r, &mut out_f, &mut sc_f)
                .unwrap();
            s_ref
                .showdown_side_into(allin_nid, pot, player, &oop_r, &ip_r, &mut out_r, &mut sc_r)
                .unwrap();
            for (&a, &b) in out_f.iter().zip(&out_r) {
                let rel_err = (a - b).abs() / b.abs().max(pot as f32);
                assert!(
                    rel_err < 1e-4,
                    "ICM flop_allin_matrix tie_bonus mismatch ({player:?}): fast={a} ref={b} rel={rel_err:.2e}"
                );
            }
        }
    }

    #[test]
    fn icm_rejects_zero_sum_safe_subgame_gadgets_both_orders() {
        use crate::PublicState;
        let board = Board::from_str("AsKd7c4h2s").unwrap();
        let oop = RangeSpec::from_str("AA,KK").unwrap();
        let ip = RangeSpec::from_str("QQ,JJ").unwrap();
        let state = PublicState {
            street: Street::River,
            board,
            pot: 400,
            oop_stack: 1600,
            ip_stack: 1600,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 100,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: crate::ActionAbstraction::postflop_solver_basic(),
            chance_expansion: crate::ChanceExpansion::Isomorphic,
        })
        .unwrap()
        .build_from_state(state, oop.clone(), ip.clone(), crate::DepthLimit::None)
        .unwrap();
        let icm = IcmConfig::new(400, 1600, 1600, vec![300.0], vec![0.65, 0.35]).unwrap();

        // Order 1: ICM first -> Maxmargin & Bounded must error
        let mut s1 = NodeLocalCfrSolver::new(tree.clone(), oop.clone(), ip.clone()).unwrap();
        s1.set_icm(icm.clone()).unwrap();
        let alt = vec![0.0f32; s1.oop_combos().len()];
        assert!(s1
            .set_maxmargin_safe_subgame_constraint(SafeSubgameConstraint {
                constrained_player: Player::Oop,
                alt_values: alt.clone(),
            })
            .is_err());
        assert!(s1
            .set_bounded_safe_subgame_constraint(
                SafeSubgameConstraint {
                    constrained_player: Player::Oop,
                    alt_values: alt.clone(),
                },
                0.5,
            )
            .is_err());

        // Order 2: Maxmargin first -> set_icm must error
        let mut s2 = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        s2.set_maxmargin_safe_subgame_constraint(SafeSubgameConstraint {
            constrained_player: Player::Oop,
            alt_values: alt,
        })
        .unwrap();
        assert!(s2.set_icm(icm).is_err());
    }

    #[test]
    fn node_lock_freezes_strategy_and_shifts_opponent_best_response() {
        use crate::PublicState;
        let board = Board::from_str("AsKd7c4h2s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99").unwrap();
        let state = PublicState {
            street: Street::River,
            board,
            pot: 400,
            oop_stack: 1600,
            ip_stack: 1600,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 100,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: crate::ActionAbstraction::postflop_solver_basic(),
            chance_expansion: crate::ChanceExpansion::Isomorphic,
        })
        .unwrap()
        .build_from_state(state, oop.clone(), ip.clone(), crate::DepthLimit::None)
        .unwrap();

        let mut solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        let cfg = RealCfrConfig {
            iterations: 60,
            variant: crate::RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 2.0 },
            average_strategy: crate::RealCfrAverageStrategy::ReachWeighted,
        };
        solver.run_with_progress(cfg, |_| {}).unwrap();
        let gto_root = solver.root_strategy().unwrap();
        let gto_oop_bet_freq: f32 = {
            let n_combos = gto_root.combos;
            let n_acts = gto_root.actions;
            let mut sum = 0.0f32;
            for a in 1..n_acts {
                for c in 0..n_combos {
                    sum += gto_root.action_major[a * n_combos + c];
                }
            }
            sum / n_combos as f32
        };

        // Lock IP to massively overfold (+0.60 fold_delta) and suppress raises, then re-solve OOP's BR.
        let locks = solver.extract_player_strategies_shifted(Player::Ip, 0.60, 0.0, true);
        assert!(!locks.is_empty());
        let first_lock_node = locks[0].0;
        let expected_lock = locks[0].1.clone();
        solver.reset_for_nodelock();
        solver.apply_node_locks(&locks).unwrap();
        solver.run_with_progress(cfg, |_| {}).unwrap();

        // 1. Locked IP node must remain frozen at its exact locked strategy!
        let snap = solver.strategy_at_node(first_lock_node).unwrap();
        for (a, b) in snap.action_major.iter().zip(expected_lock.iter()) {
            assert!((a - b).abs() < 1e-4, "locked strategy drifted: {a} vs {b}");
        }

        // 2. OOP exploits massive IP overfolding by betting strictly more often at root!
        let br_root = solver.root_strategy().unwrap();
        let br_oop_bet_freq: f32 = {
            let n_combos = br_root.combos;
            let n_acts = br_root.actions;
            let mut sum = 0.0f32;
            for a in 1..n_acts {
                for c in 0..n_combos {
                    sum += br_root.action_major[a * n_combos + c];
                }
            }
            sum / n_combos as f32
        };
        assert!(
            br_oop_bet_freq > gto_oop_bet_freq + 0.05,
            "OOP should bet more vs overfolding IP: br={br_oop_bet_freq:.3} vs gto={gto_oop_bet_freq:.3}"
        );
    }

    #[test]
    fn convergence_early_stop_checks_root_and_target_node() {
        use crate::PublicState;
        let board = Board::from_str("AsKd7c4h2s").unwrap();
        let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99").unwrap();
        let ip = RangeSpec::from_str("AA,KK,QQ,JJ,TT,99").unwrap();
        let state = PublicState {
            street: Street::River,
            board,
            pot: 400,
            oop_stack: 1600,
            ip_stack: 1600,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 100,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let tree = TreeBuilder::new(TreeTemplate {
            action_abstraction: crate::ActionAbstraction::postflop_solver_basic(),
            chance_expansion: crate::ChanceExpansion::Isomorphic,
        })
        .unwrap()
        .build_from_state(state, oop.clone(), ip.clone(), crate::DepthLimit::None)
        .unwrap();

        let mut solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
        let target_chips = 400.0 * 0.005; // 0.5% of pot
        let child_nid = solver.child_at_node(0, 1).expect("bet child");
        let cfg = RealCfrConfig {
            iterations: 400,
            variant: crate::RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
            average_strategy: crate::RealCfrAverageStrategy::ReachWeighted,
        };
        let summary = solver
            .run_for_budget_with_deadline_and_check_node(
                cfg,
                Duration::from_secs(10),
                16,
                Some(target_chips),
                16,
                None,
                Some((child_nid, target_chips)),
            )
            .unwrap();
        assert!(
            summary.iterations < 400,
            "expected early stop on convergence, ran full {} iterations",
            summary.iterations
        );
        let root_exp = solver.exploitability(0).unwrap().exploitability_chips;
        let child_exp = solver.conditional_node_exploitability(child_nid).unwrap();
        assert!(root_exp <= target_chips, "root_exp={root_exp} > {target_chips}");
        assert!(child_exp <= target_chips, "child_exp={child_exp} > {target_chips}");
    }
}
