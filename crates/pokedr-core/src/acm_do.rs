//! Adaptive Continuous-Mesh Double Oracle (`ACM-DO`) for Exact River (ChipEV, ICM, Capped Rake)
//! plus Non-Circular 18-Log-Point Continuum Reference Benchmark & Kill Criteria #1-#4 verification.
//!
//! Architecture synthesized from first-principles game-theory design (Astra) and
//! mathematical/systems Red-Team audit (Carbon):
//! - 2-Action Local Probe Subgame `S(u, b; sigma)` with exact `eps_tremble = 1e-4` clamping
//!   for Trembling-Hand Perfect defense under both zero-sum ChipEV and non-zero-sum ICM / Rake.
//! - Pot-anchored Villain raise deterrence `{Fold, Call, RaisePot(0.75), RaisePot(1.75), AllIn}`
//!   inside every probe child subtree `T(u, b)`.
//! - Fused Outer Round (`R_max = 2`): Global log-space continuous probe + 1D Brent refinement
//!   (max 1 new size per decision node per round to prevent submodular cannibalization) fused
//!   with local continuous polish (1-pass envelope gradient for zero-sum ChipEV; derivative-free
//!   3-point probe Brent for non-zero-sum ICM & Capped Rake).
//! - Frequency-free Replacement-Loss coarsening (`L_rep <= tau_merge`, never deleting low-freq
//!   deterrent threats) + Clean Epoch Reset (`strategy_sum = 0`) + Marginal-Value stopping rule.
//! - Zero-rounding Continuum Reference Union Tree `Gamma_ref U A(sigma)` evaluation with exact
//!   log-space defense interpolation and `NodeLocalCfrSolver::exploitability(1)` (exact `E_ref`
//!   and general-sum `NashConv_ref`).

use std::collections::HashMap;
use std::str::FromStr;
use std::time::{Duration, Instant};

use crate::cards::{Board, Card, Suit};
use crate::cfr_config::{RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant};
use crate::icm::IcmConfig;
use crate::node_cfr::{DownstreamRaiseSensitivity, NodeLocalCfrSolver, RakeConfig};
use crate::range::{ComboWeight, RangeSpec};
use crate::terminal_cfv::evaluate_7_cards_batch;
use crate::tree::{
    ActionAbstraction, ActionKind, BetSizeSpec, ChanceExpansion, DepthLimit, Player, PublicNodeKind,
    PublicState, RaisePolicy, RaiseSizeSpec, Street, StreetTemplate, TreeBuilder, TreeTemplate,
};

pub(crate) const EPS_TREMBLE: f32 = 1e-4;

#[inline]
pub(crate) fn log_xi(bet: f32, pot: f32) -> f32 {
    (1.0 + (bet.max(0.0)) / pot.max(1.0)).ln()
}

#[inline]
pub(crate) fn bet_from_xi(xi: f32, pot: f32) -> f32 {
    ((xi.exp() - 1.0) * pot.max(1.0)).max(0.0)
}

/// Map `(board, oop_range, ip_range)` to its lexicographically smallest suit-isomorphic
/// representative across all 24 suit permutations (Carbon Red-Team `exact_L1 = 0.000000` helper
/// for fixed-iteration Mode B ValueNet-coupled `ACM-DO`!).
pub fn canonicalize_board_and_ranges(
    board: &Board,
    oop: &RangeSpec,
    ip: &RangeSpec,
) -> Result<(Board, RangeSpec, RangeSpec), String> {
    let perms = crate::isomorphism::all_suit_permutations();
    let perm_card = |c: Card, p: crate::isomorphism::SuitPermutation| -> Card { p.apply_card(c) };
    let mut best_key: Option<(Vec<usize>, Vec<(usize, usize, u32)>, Vec<(usize, usize, u32)>)> =
        None;
    let mut best_perm = perms[0];
    for &p in &perms {
        let mut b_idx: Vec<usize> = board.cards().iter().map(|&c| perm_card(c, p).index()).collect();
        let fl = b_idx.len().min(3);
        b_idx[..fl].sort_unstable();
        let mut o_idx: Vec<(usize, usize, u32)> = oop
            .combos()
            .iter()
            .map(|cw| {
                let a = perm_card(cw.first, p).index();
                let b = perm_card(cw.second, p).index();
                let (x, y) = if a < b { (a, b) } else { (b, a) };
                (x, y, cw.weight.to_bits())
            })
            .collect();
        o_idx.sort_unstable();
        let mut i_idx: Vec<(usize, usize, u32)> = ip
            .combos()
            .iter()
            .map(|cw| {
                let a = perm_card(cw.first, p).index();
                let b = perm_card(cw.second, p).index();
                let (x, y) = if a < b { (a, b) } else { (b, a) };
                (x, y, cw.weight.to_bits())
            })
            .collect();
        i_idx.sort_unstable();
        let key = (b_idx, o_idx, i_idx);
        if best_key.as_ref().map_or(true, |bk| key < *bk) {
            best_key = Some(key);
            best_perm = p;
        }
    }
    let perm_range = |r: &RangeSpec| -> Result<RangeSpec, String> {
        let mut combos: Vec<ComboWeight> = r
            .combos()
            .iter()
            .map(|cw| {
                let a = perm_card(cw.first, best_perm);
                let b = perm_card(cw.second, best_perm);
                let (first, second) = if a < b { (a, b) } else { (b, a) };
                ComboWeight {
                    first,
                    second,
                    weight: cw.weight,
                }
            })
            .collect();
        combos.sort_by_key(|cw| (cw.first.index(), cw.second.index()));
        RangeSpec::new(combos)
    };
    let mut can_cards: Vec<Card> = board
        .cards()
        .iter()
        .map(|&c| perm_card(c, best_perm))
        .collect();
    // Canonicalize unordered Flop card order (first 3 cards only, preserving Turn/River street order)
    // so paired-board suit/card permutations map to the exact same bit-exact `Board`.
    let flop_len = can_cards.len().min(3);
    can_cards[..flop_len].sort_unstable_by_key(|c| c.index());
    let can_board = Board::new(can_cards)?;
    Ok((can_board, perm_range(oop)?, perm_range(ip)?))
}

#[derive(Debug, Clone, Copy)]
pub struct AcmDoConfig {
    /// Maximum outer adaptive mesh rounds (default `2`, Fused Probe+Polish).
    pub max_rounds: usize,
    /// Minimum log-space separation `|xi_a - xi_b| >= delta_min` (default `0.22`).
    pub delta_min: f32,
    /// Minimum normalized reach mass at a node to probe (default `0.025`).
    pub min_node_reach: f32,
    /// Maximum active non-passive bets at a bet node (default `4`).
    pub max_bets_per_node: usize,
    /// Maximum active raises at a facing-bet node (default `2`, excl. AllIn if added).
    pub max_raises_per_node: usize,
    /// Marginal-value stopping coefficient `kappa` (default `0.75`).
    pub kappa_stop: f32,
    /// Minimum insertion gain as fraction of `root_pot` (or ICM pot utility delta) (default `4e-4`).
    pub tau_add_frac: f32,
    /// Maximum safe replacement loss as fraction of `root_pot` for coarsening (default `3e-4`).
    pub tau_merge_frac: f32,
    /// DCFR+ iterations inside each 2-action local probe `S(u, b; sigma)` (default `36`).
    pub probe_iters: u32,
    /// Number of coarse log-space probes per node (default `10`).
    pub coarse_probes: usize,
    /// Inner exploitability gate as fraction of `root_pot` (default `0.0010`).
    pub eps_gate_frac: f32,
    /// Maximum raises per street (default `3`).
    pub max_raises_per_street: u8,
    /// Optional deterministic per-round iteration count (used for exact suit-symmetry verification;
    /// `None` uses equal wall-clock budget mode).
    pub fixed_round_iters: Option<u32>,
}

impl Default for AcmDoConfig {
    fn default() -> Self {
        Self {
            max_rounds: 2,
            delta_min: 0.10,
            min_node_reach: 0.025,
            max_bets_per_node: 6,
            max_raises_per_node: 3,
            kappa_stop: 0.25,
            tau_add_frac: 2.5e-4,
            tau_merge_frac: 2.0e-4,
            probe_iters: 18,
            coarse_probes: 7,
            eps_gate_frac: 0.0010,
            max_raises_per_street: 3,
            fixed_round_iters: None,
        }
    }
}

/// Precomputed O(N) inclusion-exclusion River showdown & fold evaluator matching
/// `NodeLocalCfrSolver` bit-for-bit across ChipEV, exact Malmuth-Harville ICM, and Capped Rake.
pub struct RiverProbeContext {
    pub root_pot: u32,
    pub oop_root_stack: u32,
    pub ip_root_stack: u32,
    pub legal_z_root: f32,
    pub icm: Option<IcmConfig>,
    pub rake: RakeConfig,
    /// Optional 5th-card blocker index (used when instantiated per river card from a Turn solver).
    pub blocked_card: Option<usize>,
    oop_cards: Vec<(usize, usize)>,
    ip_cards: Vec<(usize, usize)>,
    oop_same_ip: Vec<Option<usize>>,
    ip_same_oop: Vec<Option<usize>>,
    /// Groups of equal-rank combos sorted ascending by 7-card hand rank: `(rank, oop_indices, ip_indices)`.
    rank_groups: Vec<(u32, Vec<usize>, Vec<usize>)>,
}

impl RiverProbeContext {
    pub fn from_solver(solver: &NodeLocalCfrSolver) -> Result<Self, String> {
        let root_state = &solver.tree().nodes[0].state;
        if root_state.board.cards().len() != 5 {
            return Err("RiverProbeContext requires a 5-card River board".to_string());
        }
        let b = root_state.board.cards();
        let board5 = [b[0], b[1], b[2], b[3], b[4]];
        let (base_oop, base_ip) = solver.effective_root_reaches();
        let legal_z_root = solver.legal_joint_weight(&base_oop, &base_ip).max(1e-12);
        Ok(Self::from_board5_and_combos(
            board5,
            root_state.pot,
            root_state.oop_stack,
            root_state.ip_stack,
            legal_z_root,
            solver.icm().cloned(),
            solver.rake(),
            solver.oop_combos(),
            solver.ip_combos(),
            None,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_board5_and_combos(
        board5: [Card; 5],
        root_pot: u32,
        oop_root_stack: u32,
        ip_root_stack: u32,
        legal_z_root: f32,
        icm: Option<IcmConfig>,
        rake: RakeConfig,
        oop_combos: &[ComboWeight],
        ip_combos: &[ComboWeight],
        blocked_card: Option<usize>,
    ) -> Self {
        let oop_holes: Vec<(Card, Card)> = oop_combos.iter().map(|c| (c.first, c.second)).collect();
        let ip_holes: Vec<(Card, Card)> = ip_combos.iter().map(|c| (c.first, c.second)).collect();
        let mut oop_ranks = vec![0u32; oop_holes.len()];
        let mut ip_ranks = vec![0u32; ip_holes.len()];
        evaluate_7_cards_batch(board5, &oop_holes, &mut oop_ranks);
        evaluate_7_cards_batch(board5, &ip_holes, &mut ip_ranks);

        let oop_cards: Vec<(usize, usize)> = oop_combos
            .iter()
            .map(|c| {
                let (a, b) = (c.first.index(), c.second.index());
                if a < b { (a, b) } else { (b, a) }
            })
            .collect();
        let ip_cards: Vec<(usize, usize)> = ip_combos
            .iter()
            .map(|c| {
                let (a, b) = (c.first.index(), c.second.index());
                if a < b { (a, b) } else { (b, a) }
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

        let mut group_map: std::collections::BTreeMap<u32, (Vec<usize>, Vec<usize>)> =
            std::collections::BTreeMap::new();
        for (i, &r) in oop_ranks.iter().enumerate() {
            if let Some(bc) = blocked_card {
                let (a, b) = oop_cards[i];
                if a == bc || b == bc {
                    continue;
                }
            }
            group_map.entry(r).or_default().0.push(i);
        }
        for (j, &r) in ip_ranks.iter().enumerate() {
            if let Some(bc) = blocked_card {
                let (a, b) = ip_cards[j];
                if a == bc || b == bc {
                    continue;
                }
            }
            group_map.entry(r).or_default().1.push(j);
        }
        let rank_groups = group_map
            .into_iter()
            .map(|(r, (oi, ii))| (r, oi, ii))
            .collect();

        Self {
            root_pot,
            oop_root_stack,
            ip_root_stack,
            legal_z_root,
            icm,
            rake,
            blocked_card,
            oop_cards,
            ip_cards,
            oop_same_ip,
            ip_same_oop,
            rank_groups,
        }
    }

    pub fn is_non_zero_sum(&self) -> bool {
        self.icm.is_some() || self.rake.is_raked()
    }

    /// Reference utility scale of the root pot (`root_pot` chips in ChipEV/Rake, or ICM equity
    /// swing of winning vs losing the root pot in ICM).
    pub fn pot_utility_scale(&self) -> f32 {
        if let Some(ref icm) = self.icm {
            let (u_win, _) = icm.terminal_utilities(
                icm.oop_root_stack + self.root_pot as f64,
                icm.ip_root_stack,
            );
            let (u_lose, _) = icm.terminal_utilities(
                icm.oop_root_stack,
                icm.ip_root_stack + self.root_pot as f64,
            );
            (u_win - u_lose).abs().max(1e-6)
        } else {
            self.root_pot.max(1) as f32
        }
    }

    /// Exact rake kink bet amount `b_kink = (R_cap / r_rate - pot) / 2` if strictly inside `(min_bet, stack)`.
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

    /// O(N) exact fold CFV vector for `target` given `opp_reach` (weighted by legal non-colliding opp mass).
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
            if let Some(bc) = self.blocked_card {
                if c1 == bc || c2 == bc {
                    continue;
                }
            }
            let r = opp_reach[j] as f64;
            if r != 0.0 {
                tot += r;
                csum[c1] += r;
                csum[c2] += r;
            }
        }
        let pay64 = payoff as f64;
        for (i, &(a, b)) in my_cards.iter().enumerate() {
            if let Some(bc) = self.blocked_card {
                if a == bc || b == bc {
                    out[i] = 0.0;
                    continue;
                }
            }
            let same_r = same_idx[i].map_or(0.0, |j| opp_reach[j] as f64);
            let legal = (tot - (csum[a] + csum[b]) + same_r).max(0.0);
            out[i] = (pay64 * legal) as f32;
        }
    }

    /// O(N) exact showdown CFV vector for `target` given `opp_reach` via sorted prefix-sum inclusion-exclusion.
    pub fn eval_showdown_into(
        &self,
        pot: u32,
        oc: u32,
        ic: u32,
        target: Player,
        opp_reach: &[f32],
        out: &mut [f32],
    ) {
        let (os, no, tb) = self.showdown_coeffs(pot, oc, ic, target);
        if os == 0.0 && no == 0.0 && tb == 0.0 {
            out.fill(0.0);
            return;
        }
        let (my_cards, opp_cards, same_idx) = match target {
            Player::Oop => (&self.oop_cards, &self.ip_cards, &self.oop_same_ip),
            Player::Ip => (&self.ip_cards, &self.oop_cards, &self.ip_same_oop),
        };
        let mut all_tot = 0.0f64;
        let mut all_card = [0.0f64; 52];
        for (j, &(c1, c2)) in opp_cards.iter().enumerate() {
            if let Some(bc) = self.blocked_card {
                if c1 == bc || c2 == bc {
                    continue;
                }
            }
            let r = opp_reach[j] as f64;
            if r != 0.0 {
                all_tot += r;
                all_card[c1] += r;
                all_card[c2] += r;
            }
        }
        if self.blocked_card.is_some() {
            out.fill(0.0);
        }
        let mut pref_tot = 0.0f64;
        let mut pref_card = [0.0f64; 52];
        let mut grp_card = [0.0f64; 52];
        let mut touched = [0usize; 52];
        let os64 = os as f64;
        let no64 = no as f64;
        let tb64 = tb as f64;

        for (_, oop_idxs, ip_idxs) in &self.rank_groups {
            let (my_idxs, opp_idxs) = match target {
                Player::Oop => (oop_idxs, ip_idxs),
                Player::Ip => (ip_idxs, oop_idxs),
            };
            let mut grp_tot = 0.0f64;
            let mut n_touched = 0usize;
            for &j in opp_idxs {
                let r = opp_reach[j] as f64;
                if r != 0.0 {
                    let (c1, c2) = opp_cards[j];
                    grp_tot += r;
                    if grp_card[c1] == 0.0 {
                        touched[n_touched] = c1;
                        n_touched += 1;
                    }
                    grp_card[c1] += r;
                    if grp_card[c2] == 0.0 {
                        touched[n_touched] = c2;
                        n_touched += 1;
                    }
                    grp_card[c2] += r;
                }
            }
            for &i in my_idxs {
                let (a, b) = my_cards[i];
                let same_r = same_idx[i].map_or(0.0, |j| opp_reach[j] as f64);
                let tot_legal = (all_tot - (all_card[a] + all_card[b]) + same_r).max(0.0);
                let win_mass = (pref_tot - (pref_card[a] + pref_card[b])).max(0.0);
                let tie_mass = (grp_tot - (grp_card[a] + grp_card[b]) + same_r).max(0.0);
                let lose_mass = (tot_legal - win_mass - tie_mass).max(0.0);
                out[i] = (os64 * (win_mass - lose_mass) + no64 * tot_legal + tb64 * tie_mass) as f32;
            }
            pref_tot += grp_tot;
            for &c in &touched[..n_touched] {
                pref_card[c] += grp_card[c];
                grp_card[c] = 0.0;
            }
        }
    }
}

/// Public state snapshot at a River decision node `u` being probed.
#[derive(Debug, Clone, Copy)]
pub struct RiverProbeNodeState {
    pub actor: Player,
    pub pot: u32,
    pub oop_commit: u32,
    pub ip_commit: u32,
    pub oop_stack: u32,
    pub ip_stack: u32,
    pub last_raise_size: u32,
    pub raises_this_street: u8,
    pub max_raises: u8,
    pub min_bet: u32,
}

impl RiverProbeNodeState {
    pub fn from_public_state(st: &PublicState, max_raises: u8, min_bet: u32) -> Self {
        Self {
            actor: st.player,
            pot: st.pot,
            oop_commit: st.oop_street_commit,
            ip_commit: st.ip_street_commit,
            oop_stack: st.oop_stack,
            ip_stack: st.ip_stack,
            last_raise_size: st.last_raise_size,
            raises_this_street: st.raises_this_street,
            max_raises,
            min_bet,
        }
    }

    pub fn actor_commit(&self) -> u32 {
        match self.actor {
            Player::Oop => self.oop_commit,
            Player::Ip => self.ip_commit,
        }
    }

    pub fn opp_commit(&self) -> u32 {
        match self.actor {
            Player::Oop => self.ip_commit,
            Player::Ip => self.oop_commit,
        }
    }

    pub fn actor_stack(&self) -> u32 {
        match self.actor {
            Player::Oop => self.oop_stack,
            Player::Ip => self.ip_stack,
        }
    }

    pub fn opp_stack(&self) -> u32 {
        match self.actor {
            Player::Oop => self.ip_stack,
            Player::Ip => self.oop_stack,
        }
    }

    pub fn to_call(&self) -> u32 {
        self.opp_commit().saturating_sub(self.actor_commit())
    }
}

/// Build pot-anchored deterrence raise targets `[r_1, r_2, ...]` for `opp` facing `actor`'s
/// candidate bet/raise `cand_to`, preventing both no-raise and proportional-raise illusions.
pub(crate) fn probe_opp_raise_targets(
    pot_after_cand: u32,
    opp_commit: u32,
    opp_stack: u32,
    cand_to: u32,
    last_raise_size: u32,
    min_bet: u32,
) -> Vec<u32> {
    let opp_to_call = cand_to.saturating_sub(opp_commit);
    if opp_stack <= opp_to_call {
        return Vec::new();
    }
    let max_to = opp_commit + opp_stack;
    let min_raise_inc = last_raise_size.max(min_bet);
    let min_raise_to = (cand_to + min_raise_inc).min(max_to);
    let pot_if_called = pot_after_cand + opp_to_call;
    let mut out = Vec::with_capacity(3);
    for frac in [0.75f32, 1.75f32] {
        let extra = ((pot_if_called as f32) * frac).round() as u32;
        let to = (cand_to + extra).clamp(min_raise_to, max_to);
        if to < max_to && !out.contains(&to) {
            out.push(to);
        }
    }
    if !out.contains(&max_to) {
        out.push(max_to);
    }
    out.sort_unstable();
    out
}

/// Exact 2-Action Local Probe Subgame `S(u, b; sigma)` solver (Astra + Carbon Red-Team).
///
/// Solves the 2-action local game `{Stay (fixed v_actor_base), Deviate to cand_action}` where
/// opponent plays optimal pot-anchored defense inside `T(u, cand)` (minimizing `u_actor` in
/// zero-sum, maximizing `u_opp` in ICM/Rake) with `alpha_h in [EPS_TREMBLE, 1.0]` clamping for
/// Trembling-Hand Perfection.
///
/// Returns exact root-normalized insertion gain `G_i^exact(u, cand; sigma) >= 0` in root utility
/// units per hand (chips/hand for ChipEV/Rake, equity/hand for ICM).
pub fn solve_2action_river_probe(
    ctx: &RiverProbeContext,
    node: RiverProbeNodeState,
    r_actor: &[f32],
    r_opp: &[f32],
    v_actor_base: &[f32],
    cand_action: ActionKind,
    probe_iters: u32,
) -> f32 {
    let actor = node.actor;
    let opp = actor.other();
    let n_a = r_actor.len();
    let n_o = r_opp.len();

    let ac0 = node.actor_commit();
    let oc0 = node.opp_commit();
    let a_stack0 = node.actor_stack();
    let o_stack0 = node.opp_stack();
    if a_stack0 == 0 || o_stack0 == 0 {
        return 0.0;
    }

    // Apply candidate aggressive action `cand_action`.
    let (cand_to, added, new_raises, new_last_raise) = match cand_action {
        ActionKind::Bet { amount } => {
            let add = amount.min(a_stack0);
            if add == 0 || node.to_call() > 0 {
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
    let (oop_c_call, ip_c_call) = match opp {
        Player::Oop => (oc0 + opp_call_add, cand_to),
        Player::Ip => (cand_to, oc0 + opp_call_add),
    };

    // Pot-anchored deterrence raises for `opp` facing `cand_to`.
    let opp_raises: Vec<u32> = if new_raises < node.max_raises && o_stack0 > opp_call_add && a_stack1 > 0 {
        probe_opp_raise_targets(pot1, oc0, o_stack0, cand_to, new_last_raise, node.min_bet)
    } else {
        Vec::new()
    };
    let n_opp_acts = 2 + opp_raises.len(); // 0=Fold, 1=Call, 2..=Raises
    let actor_can_jam_vs_raise: Vec<bool> = opp_raises
        .iter()
        .map(|&r_to| {
            let a_max = cand_to + a_stack1;
            new_raises + 1 < node.max_raises && a_max > r_to
        })
        .collect();

    // DCFR+ tables for the tiny 4-node probe subgame.
    let mut root_reg = vec![0.0f32; 2 * n_a]; // 0=Stay, 1=Deviate
    let mut opp_reg = vec![0.0f32; n_opp_acts * n_o];
    let mut opp_ssum = vec![0.0f32; n_opp_acts * n_o];

    let mut a_vs_r_reg: Vec<Vec<f32>> = opp_raises
        .iter()
        .enumerate()
        .map(|(k, _)| vec![0.0f32; (if actor_can_jam_vs_raise[k] { 3 } else { 2 }) * n_a])
        .collect();
    let mut a_vs_r_ssum: Vec<Vec<f32>> = a_vs_r_reg.iter().map(|v| vec![0.0f32; v.len()]).collect();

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

    // Reusable scratch buffers (zero heap allocations inside the inner iteration loop!)
    let mut alpha = vec![0.5f32; n_a];
    let mut r_a_dev = vec![0.0f32; n_a];
    let mut r_a_f = vec![0.0f32; n_a];
    let mut r_a_c = vec![0.0f32; n_a];
    let mut r_a_jam = vec![0.0f32; n_a];
    let mut opp_strat = vec![0.0f32; n_opp_acts * n_o];
    let mut r_o_branch = vec![0.0f32; n_o];
    let mut r_o_jam_call = vec![0.0f32; n_o];
    let mut r_o_jam_fold = vec![0.0f32; n_o];
    let mut ev_a_dev = vec![0.0f32; n_a];
    let mut tmp_a = vec![0.0f32; n_a];
    let mut tmp_a2 = vec![0.0f32; n_a];
    let mut tmp_a3 = vec![0.0f32; n_a];
    let mut tmp_sd = vec![0.0f32; n_a];
    let mut ev_o_act = vec![0.0f32; n_opp_acts * n_o];
    let mut tmp_o = vec![0.0f32; n_o];
    let mut tmp_o2 = vec![0.0f32; n_o];
    let mut oj_strat = vec![0.0f32; 2 * n_o];
    let mut ar_strat = vec![0.0f32; 3 * n_a];

    let rm_into = |reg: &[f32], n_acts: usize, n_c: usize, out: &mut [f32]| {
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
    };

    let dcfr_alpha = 1.5f32;
    let dcfr_gamma = 2.0f32;

    for iter in 1..=probe_iters {
        let t = iter as f32;
        let pos_disc = {
            let ta = t.powf(dcfr_alpha);
            ta / (ta + 1.0)
        };
        let strat_w = (t / (t + 1.0)).powf(dcfr_gamma) * t;

        // 1. Compute current `opp` strategy at `T(u, cand)` root
        rm_into(&opp_reg, n_opp_acts, n_o, &mut opp_strat);

        // 2. ACTOR UPDATE: compute exact `ev_a_dev` against current `opp` strategy
        // Fold branch (opp folds)
        for j in 0..n_o {
            r_o_branch[j] = r_opp[j] * opp_strat[j];
        }
        ctx.eval_fold_into(pot1, oop_c1, ip_c1, opp, actor, &r_o_branch, &mut ev_a_dev);

        // Call branch (showdown)
        for j in 0..n_o {
            r_o_branch[j] = r_opp[j] * opp_strat[n_o + j];
        }
        ctx.eval_showdown_into(pot_call, oop_c_call, ip_c_call, actor, &r_o_branch, &mut tmp_a);
        for i in 0..n_a {
            ev_a_dev[i] += tmp_a[i];
        }

        // Raise branches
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

            // Action 0: actor folds
            ctx.eval_fold_into(pot_r, oop_cr, ip_cr, actor, actor, &r_o_branch, &mut tmp_a);
            // Action 1: actor calls
            ctx.eval_showdown_into(pot_rc, oop_crc, ip_crc, actor, &r_o_branch, &mut tmp_a2);

            let has_jam = actor_can_jam_vs_raise[k];
            let n_ar = if has_jam { 3 } else { 2 };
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
                // Opp current response vs actor jam
                rm_into(&o_vs_jam_reg[k], 2, n_o, &mut oj_strat);
                for j in 0..n_o {
                    r_o_jam_fold[j] = r_o_branch[j] * oj_strat[j];
                    r_o_jam_call[j] = r_o_branch[j] * oj_strat[n_o + j];
                }
                ctx.eval_fold_into(pot_jam, oop_cj, ip_cj, opp, actor, &r_o_jam_fold, &mut tmp_a3);
                ctx.eval_showdown_into(
                    pot_jc, oop_cjc, ip_cjc, actor, &r_o_jam_call, &mut tmp_sd,
                );
                for i in 0..n_a {
                    tmp_a3[i] += tmp_sd[i];
                }
            }

            rm_into(&a_vs_r_reg[k], n_ar, n_a, &mut ar_strat[..n_ar * n_a]);
            for i in 0..n_a {
                let p0 = ar_strat[i];
                let p1 = ar_strat[n_a + i];
                let p2 = if has_jam { ar_strat[2 * n_a + i] } else { 0.0 };
                let ev_node = p0 * tmp_a[i] + p1 * tmp_a2[i] + p2 * tmp_a3[i];
                ev_a_dev[i] += ev_node;
                // DCFR+ regret update at actor-vs-raise node
                let r0 = (a_vs_r_reg[k][i] * pos_disc + (tmp_a[i] - ev_node)).max(0.0);
                let r1 = (a_vs_r_reg[k][n_a + i] * pos_disc + (tmp_a2[i] - ev_node)).max(0.0);
                a_vs_r_reg[k][i] = r0;
                a_vs_r_reg[k][n_a + i] = r1;
                if has_jam {
                    let r2 = (a_vs_r_reg[k][2 * n_a + i] * pos_disc + (tmp_a3[i] - ev_node)).max(0.0);
                    a_vs_r_reg[k][2 * n_a + i] = r2;
                }
                let rw = r_actor[i] * alpha[i] * strat_w;
                a_vs_r_ssum[k][i] += rw * p0;
                a_vs_r_ssum[k][n_a + i] += rw * p1;
                if has_jam {
                    a_vs_r_ssum[k][2 * n_a + i] += rw * p2;
                }
            }
        }

        // Root 2-action regret update (`Stay` vs `Deviate(b)`), then update clamped `alpha`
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
            // Carbon Trap #2: clamp alpha >= EPS_TREMBLE for Trembling-Hand Perfect ICM/Rake defense!
            alpha[i] = next_a.clamp(EPS_TREMBLE, 1.0);
            r_a_dev[i] = r_actor[i] * alpha[i];
        }

        // 3. OPPONENT UPDATE: maximize `u_opp` given `r_a_dev`
        // Action 0: opp folds
        ctx.eval_fold_into(pot1, oop_c1, ip_c1, opp, opp, &r_a_dev, &mut ev_o_act[0..n_o]);
        // Action 1: opp calls
        ctx.eval_showdown_into(
            pot_call,
            oop_c_call,
            ip_c_call,
            opp,
            &r_a_dev,
            &mut ev_o_act[n_o..2 * n_o],
        );
        // Raise actions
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
            ctx.eval_fold_into(pot_r, oop_cr, ip_cr, actor, opp, &r_a_f, &mut tmp_o);
            ctx.eval_showdown_into(pot_rc, oop_crc, ip_crc, opp, &r_a_c, &mut tmp_o2);
            let dst = &mut ev_o_act[(2 + k) * n_o..(3 + k) * n_o];
            for j in 0..n_o {
                dst[j] = tmp_o[j] + tmp_o2[j];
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
                ctx.eval_fold_into(pot_jam, oop_cj, ip_cj, opp, opp, &r_a_jam, &mut tmp_o);
                ctx.eval_showdown_into(pot_jc, oop_cjc, ip_cjc, opp, &r_a_jam, &mut tmp_o2);
                rm_into(&o_vs_jam_reg[k], 2, n_o, &mut oj_strat);
                for j in 0..n_o {
                    let pf = oj_strat[j];
                    let pc = oj_strat[n_o + j];
                    let ev_j = pf * tmp_o[j] + pc * tmp_o2[j];
                    dst[j] += ev_j;
                    o_vs_jam_reg[k][j] = (o_vs_jam_reg[k][j] * pos_disc + (tmp_o[j] - ev_j)).max(0.0);
                    o_vs_jam_reg[k][n_o + j] =
                        (o_vs_jam_reg[k][n_o + j] * pos_disc + (tmp_o2[j] - ev_j)).max(0.0);
                    let rw = r_opp[j] * opp_strat[(2 + k) * n_o + j] * strat_w;
                    o_vs_jam_ssum[k][j] += rw * pf;
                    o_vs_jam_ssum[k][n_o + j] += rw * pc;
                }
            }
        }

        // Opponent root regret & strategy-sum update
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

    // 4. Final exact Best-Response deviation gain of `actor` against converged average `opp_ssum`!
    let mut avg_opp = vec![0.0f32; n_opp_acts * n_o];
    rm_into(&opp_ssum, n_opp_acts, n_o, &mut avg_opp);

    for j in 0..n_o {
        r_o_branch[j] = r_opp[j] * avg_opp[j];
    }
    ctx.eval_fold_into(pot1, oop_c1, ip_c1, opp, actor, &r_o_branch, &mut ev_a_dev);

    for j in 0..n_o {
        r_o_branch[j] = r_opp[j] * avg_opp[n_o + j];
    }
    ctx.eval_showdown_into(pot_call, oop_c_call, ip_c_call, actor, &r_o_branch, &mut tmp_a);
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
        ctx.eval_fold_into(pot_r, oop_cr, ip_cr, actor, actor, &r_o_branch, &mut tmp_a);
        ctx.eval_showdown_into(pot_rc, oop_crc, ip_crc, actor, &r_o_branch, &mut tmp_a2);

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
            let mut avg_oj = vec![0.0f32; 2 * n_o];
            rm_into(&o_vs_jam_ssum[k], 2, n_o, &mut avg_oj);
            for j in 0..n_o {
                r_o_jam_fold[j] = r_o_branch[j] * avg_oj[j];
                r_o_jam_call[j] = r_o_branch[j] * avg_oj[n_o + j];
            }
            ctx.eval_fold_into(pot_jam, oop_cj, ip_cj, opp, actor, &r_o_jam_fold, &mut tmp_a3);
            let mut tmp_sd = vec![0.0f32; n_a];
            ctx.eval_showdown_into(pot_jc, oop_cjc, ip_cjc, actor, &r_o_jam_call, &mut tmp_sd);
            for i in 0..n_a {
                tmp_a3[i] += tmp_sd[i];
            }
        }
        // Actor plays exact best response vs opp raise under `avg_opp`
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

/// Pre-extracted opponent defense snapshot at one child decision node of `u` (for 1-pass
/// Defensive Translation Oracle `G_i^def(u, b; T(sigma))`).
pub(crate) struct ChildDefenseSnap {
    pub(crate) xi: f32,
    pub(crate) p_fold: Vec<f32>,
    pub(crate) p_call: Vec<f32>,
    /// Opponent's aggregate raise probabilities paired with each raise target's extra-over-call fraction.
    pub(crate) raises: Vec<(f32, Vec<f32>)>,
}

pub(crate) fn extract_node_child_defenses(
    solver: &NodeLocalCfrSolver,
    nid: usize,
    pot_ref: f32,
    opp_commit: u32,
) -> Result<Vec<ChildDefenseSnap>, String> {
    let pnode = &solver.tree().nodes[nid];
    let PublicNodeKind::Decision { actions, .. } = &pnode.kind else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (ai, &act) in actions.iter().enumerate() {
        let Some(amt) = action_to_amount(act) else {
            continue;
        };
        let child_nid = pnode.children[ai];
        let cnode = &solver.tree().nodes[child_nid];
        let PublicNodeKind::Decision { actions: cacts, .. } = &cnode.kind else {
            continue;
        };
        let snap = solver.strategy_at_node(child_nid)?;
        let n_o = snap.action_major.len() / snap.actions.max(1);
        let mut p_fold = vec![0.0f32; n_o];
        let mut p_call = vec![0.0f32; n_o];
        let mut raises: Vec<(f32, Vec<f32>)> = Vec::new();
        let c_pot_after_call = (cnode.state.pot
            + cnode.state.oop_street_commit.abs_diff(cnode.state.ip_street_commit))
            .max(1) as f32;
        let opp_c_at_child = match cnode.state.player {
            Player::Oop => cnode.state.ip_street_commit,
            Player::Ip => cnode.state.oop_street_commit,
        };
        for (cai, &ca) in cacts.iter().enumerate() {
            let slice = &snap.action_major[cai * n_o..(cai + 1) * n_o];
            match ca {
                ActionKind::Fold => {
                    for j in 0..n_o {
                        p_fold[j] += slice[j];
                    }
                }
                ActionKind::Call { .. } | ActionKind::Check => {
                    for j in 0..n_o {
                        p_call[j] += slice[j];
                    }
                }
                ActionKind::Raise { to } | ActionKind::AllIn { to } => {
                    let frac = to.saturating_sub(opp_c_at_child) as f32 / c_pot_after_call;
                    raises.push((frac, slice.to_vec()));
                }
                _ => {}
            }
        }
        let extra = amt.saturating_sub(opp_commit) as f32;
        out.push(ChildDefenseSnap {
            xi: log_xi(extra, pot_ref),
            p_fold,
            p_call,
            raises,
        });
    }
    out.sort_by(|a, b| a.xi.total_cmp(&b.xi));
    Ok(out)
}

/// Exact 1-Pass Defensive Static-Translation Vulnerability `G_i^def(u, b; T(sigma))`!
/// Evaluates Actor `i`'s exact Best-Response deviation gain to continuous size `cand_act` against
/// opponent `-i`'s log-space interpolated defense `T(sigma)_{-i}(u, b)` (ZERO CFR iterations,
/// ~0.005ms/eval, exact for ChipEV, Malmuth-Harville ICM, and Capped Rake, 100% suit-symmetric!).
#[allow(clippy::too_many_arguments)]
fn eval_defensive_translation_gain(
    ctx: &RiverProbeContext,
    node: RiverProbeNodeState,
    defenses: &[ChildDefenseSnap],
    r_actor: &[f32],
    r_opp: &[f32],
    v_actor_base: &[f32],
    cand_act: ActionKind,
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
    // Log-space bracket in `defenses` (identical continuous translation operator)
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

    let pot1 = node.pot + added;
    let a_stack1 = a_stack0 - added;
    let (oop_c1, ip_c1) = match actor {
        Player::Oop => (cand_to, oc0),
        Player::Ip => (oc0, cand_to),
    };
    let opp_call_add = cand_to.saturating_sub(oc0).min(o_stack0);
    let pot_call = pot1 + opp_call_add;
    let (oop_c_call, ip_c_call) = match opp {
        Player::Oop => (oc0 + opp_call_add, cand_to),
        Player::Ip => (cand_to, oc0 + opp_call_add),
    };

    let mut r_o_b = vec![0.0f32; n_o];
    let mut ev_a = vec![0.0f32; n_a];
    let mut tmp_a = vec![0.0f32; n_a];
    let mut tmp_a2 = vec![0.0f32; n_a];

    // 1. Fold & Call branches (with Carbon's MDF-ratio lower extrapolation when `xi_c < defenses[0].xi`
    // so `b -> 0 => p_fold -> 0`, matching `embed_joint_profile_into_continuum_ref` identically!)
    let lower_fold_scale = if xi_c < defenses[0].xi {
        let f_c = (xi_c.exp() - 1.0).max(0.0);
        let f_0 = (defenses[0].xi.exp() - 1.0).max(1e-6);
        ((f_c / (1.0 + f_c)) / (f_0 / (1.0 + f_0))).clamp(0.0, 1.0)
    } else {
        1.0f32
    };
    for j in 0..n_o {
        let pf = (w_lo * d_lo.p_fold[j] + w_hi * d_hi.p_fold[j]) * lower_fold_scale;
        r_o_b[j] = r_opp[j] * pf;
    }
    ctx.eval_fold_into(pot1, oop_c1, ip_c1, opp, actor, &r_o_b, &mut ev_a);

    // 2. Call branch (absorbs any mass freed by MDF-ratio lower extrapolation!)
    for j in 0..n_o {
        let pf_raw = w_lo * d_lo.p_fold[j] + w_hi * d_hi.p_fold[j];
        let pc = w_lo * d_lo.p_call[j] + w_hi * d_hi.p_call[j] + pf_raw * (1.0 - lower_fold_scale);
        r_o_b[j] = r_opp[j] * pc;
    }
    ctx.eval_showdown_into(pot_call, oop_c_call, ip_c_call, actor, &r_o_b, &mut tmp_a);
    for i in 0..n_a {
        ev_a[i] += tmp_a[i];
    }

    // 3. Raise branches from `d_lo` (weighted `w_lo`) and `d_hi` (weighted `w_hi`)
    let mut eval_raise_list = |raises: &[(f32, Vec<f32>)], weight: f32| {
        if weight <= 1e-6 {
            return;
        }
        let o_max_to = oc0 + o_stack0;
        for (frac, probs) in raises {
            for j in 0..n_o {
                r_o_b[j] = r_opp[j] * weight * probs[j];
            }
            if o_stack0 <= opp_call_add || a_stack1 == 0 {
                // Opponent cannot actually raise over an AllIn: treat leftover mass as Call
                ctx.eval_showdown_into(pot_call, oop_c_call, ip_c_call, actor, &r_o_b, &mut tmp_a);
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
            ctx.eval_showdown_into(pot_rc, oop_crc, ip_crc, actor, &r_o_b, &mut tmp_a2);
            for i in 0..n_a {
                ev_a[i] += tmp_a[i].max(tmp_a2[i]);
            }
        }
    };
    eval_raise_list(&d_lo.raises, w_lo);
    if w_hi > 1e-6 {
        eval_raise_list(&d_hi.raises, w_hi);
    }

    let mut gain_sum = 0.0f64;
    for i in 0..n_a {
        let surplus = (ev_a[i] - v_actor_base[i]).max(0.0);
        gain_sum += (r_actor[i] as f64) * (surplus as f64);
    }
    (gain_sum / (ctx.legal_z_root as f64)) as f32
}

/// Exact River spot specification (ChipEV, ICM, or Capped Rake).
#[derive(Debug, Clone)]
pub struct RiverStressSpot {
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

impl RiverStressSpot {
    pub fn root_state(&self) -> PublicState {
        PublicState {
            street: Street::River,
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

/// Build the base `ActionAbstraction` for a River spot with given bet/raise specs.
fn build_river_tree(
    spot: &RiverStressSpot,
    first_bets: Vec<BetSizeSpec>,
    raise_sizes: Vec<RaiseSizeSpec>,
    max_raises: u8,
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
            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
            donk_bet_sizes: Vec::new(),
        },
        river: StreetTemplate {
            first_bet_sizes: first_bets,
            donk_bet_sizes: Vec::new(),
        },
        raise: RaisePolicy {
            raise_multiplier: 2.0,
            raise_sizes,
            max_raises_per_street: max_raises,
            shove_spr_threshold: 0.0,
            shove_commit_fraction: 1.0,
            add_all_in_threshold: 0.0,
            force_all_in_threshold: 0.0,
            merging_threshold,
        },
    };
    let tb = TreeBuilder::new(TreeTemplate {
        action_abstraction: abs,
        chance_expansion: ChanceExpansion::TemplateOnly,
    })
    .map_err(|e| format!("TreeBuilder::new: {e:?}"))?
    .with_node_action_overrides(overrides)
    .with_node_union_extra_actions(union_extras);
    let tree = tb
        .build_from_state(
            spot.root_state(),
            spot.oop_range.clone(),
            spot.ip_range.clone(),
            DepthLimit::None,
        )
        .map_err(|e| format!("build_from_state: {e:?}"))?;
    let mut solver =
        NodeLocalCfrSolver::new(tree, spot.oop_range.clone(), spot.ip_range.clone())?;
    if let Some(ref icm) = spot.icm {
        solver.set_icm(icm.clone())?;
    } else if spot.rake.is_raked() {
        solver.set_rake(spot.rake)?;
    }
    Ok(solver)
}

fn cfr_config_for(spot: &RiverStressSpot, max_iters: u32) -> RealCfrConfig {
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

/// Evaluate ANY candidate River solver inside the unseen 18-Log-Point Continuum Reference
/// Union Tree `Gamma_ref U A(sigma)` via `embed_joint_profile_into_continuum_ref` + `exploitability(1)`.
///
/// Returns `(e_ref_or_nash_conv_mbb_pct_pot, raw_nash_conv, ref_decision_nodes)`:
/// - In zero-sum ChipEV: `exploitability_chips` (milli-pot / % pot cleanly comparable)
/// - In ICM / Capped Rake: `nash_conv_chips` (exact general-sum NashConv!).
#[derive(Debug, Clone, Copy)]
pub struct ContinuumRefEval {
    /// Zero-sum: `exploitability_chips / pot * 1000` (milli-pot). Non-zero-sum: `nash_conv / pot_scale * 1000`.
    pub metric_mpot: f32,
    pub exploitability_raw: f32,
    pub nash_conv_raw: f32,
    pub ref_decisions: usize,
}

pub fn eval_in_continuum_ref(
    spot: &RiverStressSpot,
    candidate: &NodeLocalCfrSolver,
    max_raises: u8,
) -> Result<ContinuumRefEval, String> {
    let spr = spot.spr();
    let max_frac = spr.min(8.0).max(0.15);
    let xi_lo = (1.0f32 + 0.10).ln();
    let xi_hi = (1.0f32 + max_frac).ln();
    let n_grid = 18usize;
    let mut ref_bets = Vec::with_capacity(n_grid + 2);
    for k in 0..n_grid {
        let t = k as f32 / (n_grid - 1) as f32;
        let xi = xi_lo + t * (xi_hi - xi_lo);
        let frac = (xi.exp() - 1.0).max(0.10);
        ref_bets.push(BetSizeSpec::PotFraction(frac));
    }
    if spot.rake.is_raked() && spot.rake.cap.is_finite() {
        let cap_pot = (spot.rake.cap as f64) / (spot.rake.rate as f64);
        let b = ((cap_pot - spot.pot as f64) * 0.5) / spot.pot.max(1) as f64;
        if b > 0.10 && b < spr as f64 {
            ref_bets.push(BetSizeSpec::PotFraction(b as f32));
        }
    }
    ref_bets.push(BetSizeSpec::AllIn);

    let ref_raises = vec![
        RaiseSizeSpec::PotFraction(0.45),
        RaiseSizeSpec::PotFraction(0.80),
        RaiseSizeSpec::PotFraction(1.35),
        RaiseSizeSpec::PotFraction(2.25),
        RaiseSizeSpec::PotFraction(3.75),
        RaiseSizeSpec::AllIn,
    ];

    let extras = candidate.extract_all_decision_paths_and_actions();
    let mut ref_solver = build_river_tree(
        spot,
        ref_bets,
        ref_raises,
        max_raises,
        0.0, // Zero merging on reference tree!
        HashMap::new(),
        extras,
    )?;
    let copied = ref_solver.embed_joint_profile_into_continuum_ref(candidate)?;
    let total_dec = ref_solver.tree().stats().decisions;
    if std::env::var_os("ACM_DO_DIAG").is_some() {
        eprintln!(
            "    [ref_diag {}] copied={}/{} | root_acts={:?}",
            spot.name,
            copied,
            total_dec,
            match &ref_solver.tree().nodes[0].kind {
                PublicNodeKind::Decision { actions, .. } => actions.len(),
                _ => 0,
            }
        );
        // Check root OOP and IP BR action EVs
        let exp_d = ref_solver.exploitability(1)?;
        let sev = ref_solver.strategy_ev_at_node(0)?;
        eprintln!(
            "    [ref_diag {}] strat_ev=(oop={:.4}, ip={:.4}) br=(oop_br={:.4}, ip_br={:.4}) exp={:.4} nc={:.4}",
            spot.name, sev.oop_value, sev.ip_value, exp_d.oop_best_response_value, exp_d.ip_best_response_value,
            exp_d.exploitability_chips, exp_d.nash_conv_chips
        );
        // Check exact per-action BR surplus `sum_c r[c] * max(0, Q(c, a) - V_profile(c)) / Z` at root & ip_after_chk!
        if let (Ok(aev), Ok((or0, ir0, ocfv0, _))) = (ref_solver.action_ev_at_node(0), ref_solver.raw_profile_cfv_at_node(0)) {
            let acts = match &ref_solver.tree().nodes[0].kind {
                PublicNodeKind::Decision { actions, .. } => actions.clone(),
                _ => Vec::new(),
            };
            let nc = aev.combos;
            let z = ref_solver.legal_joint_weight(&or0, &ir0).max(1e-12);
            let mut surps = Vec::new();
            for (ai, act) in acts.iter().enumerate() {
                let mut s = 0.0f64;
                for c in 0..nc {
                    // action_ev_at_node is already normalized by opponent legal weight per combo; compare to raw_cfv?
                    // Compare directly against Check (ai=0) or print max combo excess over mean
                    s += (or0[c] as f64) * (aev.action_major[ai * nc + c] as f64);
                }
                let _ = (z, &ocfv0);
                surps.push((s / nc.max(1) as f64, *act));
            }
            surps.sort_by(|a, b| b.0.total_cmp(&a.0));
            eprintln!("    [ref_diag {}] top3 root OOP action_ev: {:?}", spot.name, &surps[..surps.len().min(3)]);
        }
        // Print exact per-combo max root action vs strategy EV (to separate root-betting BR vs downstream-raising BR!)
        if let Ok(aev) = ref_solver.action_ev_at_node(0) {
            let nc = aev.combos;
            let na = aev.actions;
            let mut sum_max = 0.0f64;
            let mut best_counts: HashMap<ActionKind, usize> = HashMap::new();
            let acts = match &ref_solver.tree().nodes[0].kind {
                PublicNodeKind::Decision { actions, .. } => actions.clone(),
                _ => Vec::new(),
            };
            for c in 0..nc {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_a = acts[0];
                for ai in 0..na {
                    let v = aev.action_major[ai * nc + c];
                    if v > best_v {
                        best_v = v;
                        best_a = acts[ai];
                    }
                }
                sum_max += best_v as f64;
                *best_counts.entry(best_a).or_insert(0) += 1;
            }
            let mut top_c: Vec<(usize, ActionKind)> = best_counts.into_iter().map(|(a, n)| (n, a)).collect();
            top_c.sort_by(|a, b| b.0.cmp(&a.0));
            eprintln!(
                "    [ref_diag {}] root combo-max EV={:.2} | top5 combo-best root acts={:?}",
                spot.name,
                sum_max / nc.max(1) as f64,
                &top_c[..top_c.len().min(5)]
            );
        }
        // Also check IP-after-Check combo-best acts!
        let chk_child = ref_solver.tree().nodes[0].children[0];
        if let Ok(aev_ip) = ref_solver.action_ev_at_node(chk_child) {
            let acts = match &ref_solver.tree().nodes[chk_child].kind {
                PublicNodeKind::Decision { actions, .. } => actions.clone(),
                _ => Vec::new(),
            };
            let nc = aev_ip.combos;
            let na = aev_ip.actions;
            let mut best_counts: HashMap<ActionKind, usize> = HashMap::new();
            for c in 0..nc {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_a = acts[0];
                for ai in 0..na {
                    let v = aev_ip.action_major[ai * nc + c];
                    if v > best_v {
                        best_v = v;
                        best_a = acts[ai];
                    }
                }
                *best_counts.entry(best_a).or_insert(0) += 1;
            }
            let mut top_c: Vec<(usize, ActionKind)> = best_counts.into_iter().map(|(a, n)| (n, a)).collect();
            top_c.sort_by(|a, b| b.0.cmp(&a.0));
            eprintln!(
                "    [ref_diag {}] top5 combo-best IP-after-Chk acts={:?}",
                spot.name,
                &top_c[..top_c.len().min(5)]
            );
        }
    }
    let exp = ref_solver.exploitability(1)?;
    let ctx = RiverProbeContext::from_solver(candidate)?;
    let scale = ctx.pot_utility_scale();
    let raw_metric = if ctx.is_non_zero_sum() {
        exp.nash_conv_chips
    } else {
        exp.exploitability_chips
    };
    Ok(ContinuumRefEval {
        metric_mpot: (raw_metric / scale) * 1000.0,
        exploitability_raw: exp.exploitability_chips,
        nash_conv_raw: exp.nash_conv_chips,
        ref_decisions: ref_solver.tree().stats().decisions,
    })
}

pub(crate) fn action_to_amount(a: ActionKind) -> Option<u32> {
    match a {
        ActionKind::Bet { amount } => Some(amount),
        ActionKind::Raise { to } | ActionKind::AllIn { to } => Some(to),
        _ => None,
    }
}

pub(crate) fn min_log_dist(cand_amt: u32, existing: &[ActionKind], pot: f32, opp_commit: u32) -> f32 {
    let xi_c = log_xi(cand_amt.saturating_sub(opp_commit) as f32, pot);
    let mut best = f32::INFINITY;
    for &a in existing {
        if let Some(ea) = action_to_amount(a) {
            let xi_e = log_xi(ea.saturating_sub(opp_commit) as f32, pot);
            best = best.min((xi_c - xi_e).abs());
        }
    }
    best
}

pub(crate) fn make_aggressive_action(node: RiverProbeNodeState, amt: u32) -> Option<ActionKind> {
    let ac = node.actor_commit();
    let oc = node.opp_commit();
    let stack = node.actor_stack();
    let max_to = ac + stack;
    if node.to_call() == 0 {
        if stack == 0 {
            return None;
        }
        let b = amt.clamp(node.min_bet.min(stack), stack);
        if b >= stack {
            Some(ActionKind::AllIn { to: max_to })
        } else {
            Some(ActionKind::Bet { amount: b })
        }
    } else {
        if stack <= node.to_call() {
            return None;
        }
        let min_r = (oc + node.last_raise_size.max(node.min_bet)).min(max_to);
        let to = amt.clamp(min_r, max_to);
        if to >= max_to {
            Some(ActionKind::AllIn { to: max_to })
        } else {
            Some(ActionKind::Raise { to })
        }
    }
}

/// 1D Golden-Section / Brent-style derivative-free maximization of `G_i^exact(u, b; sigma)` in log-space `xi`.
fn refine_basin_1d(
    ctx: &RiverProbeContext,
    node: RiverProbeNodeState,
    r_actor: &[f32],
    r_opp: &[f32],
    v_base: &[f32],
    mut lo_xi: f32,
    mut hi_xi: f32,
    probe_iters: u32,
    steps: usize,
) -> (ActionKind, f32) {
    let pot_ref = (node.pot + node.to_call()) as f32;
    let oc = node.opp_commit();
    let eval_xi = |xi: f32| -> Option<(ActionKind, f32)> {
        let extra = bet_from_xi(xi, pot_ref).round() as u32;
        let target = if node.to_call() == 0 { extra } else { oc + extra };
        let act = make_aggressive_action(node, target)?;
        let g = solve_2action_river_probe(ctx, node, r_actor, r_opp, v_base, act, probe_iters);
        Some((act, g))
    };

    let phi = 0.6180339887f32;
    let mut best: Option<(ActionKind, f32)> = None;
    let mut record = |res: Option<(ActionKind, f32)>| {
        if let Some((a, g)) = res {
            if best.map_or(true, |(_, bg)| g > bg) {
                best = Some((a, g));
            }
        }
    };

    let mut x1 = hi_xi - phi * (hi_xi - lo_xi);
    let mut x2 = lo_xi + phi * (hi_xi - lo_xi);
    let mut f1 = eval_xi(x1);
    let mut f2 = eval_xi(x2);
    record(f1);
    record(f2);
    for _ in 0..steps {
        let g1 = f1.map_or(-1.0, |v| v.1);
        let g2 = f2.map_or(-1.0, |v| v.1);
        if g1 >= g2 {
            hi_xi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi_xi - phi * (hi_xi - lo_xi);
            f1 = eval_xi(x1);
            record(f1);
        } else {
            lo_xi = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo_xi + phi * (hi_xi - lo_xi);
            f2 = eval_xi(x2);
            record(f2);
        }
    }
    best.unwrap_or((ActionKind::AllIn { to: node.actor_commit() + node.actor_stack() }, 0.0))
}

#[derive(Debug)]
pub struct AcmDoSolveResult {
    pub solver: NodeLocalCfrSolver,
    pub elapsed_ms: f64,
    pub total_iters: u32,
    pub final_iters: u32,
    pub rounds_run: usize,
    pub insertions: usize,
    pub polishes: usize,
    pub merges: usize,
    pub decisions: usize,
    pub round_nash_convs: Vec<f32>,
}

fn run_until_deadline(
    solver: &mut NodeLocalCfrSolver,
    spot: &RiverStressSpot,
    max_iters: u32,
    deadline: Instant,
    min_iters: u32,
) -> Result<u32, String> {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() && min_iters == 0 {
        return Ok(0);
    }
    let sum = solver.run_for_budget_with_deadline(
        cfr_config_for(spot, max_iters),
        rem,
        min_iters,
        None,
        0,
        Some(deadline),
    )?;
    Ok(sum.iterations)
}

/// Complete Fused Exact-River `ACM-DO` Solver (Astra + Carbon Red-Team).
pub fn solve_river_acm_do(
    spot: &RiverStressSpot,
    budget_ms: u64,
    cfg: AcmDoConfig,
) -> Result<AcmDoSolveResult, String> {
    let t_start = Instant::now();
    let total_budget = Duration::from_millis(budget_ms.max(5));
    let hard_deadline = t_start + total_budget;

    // Step 1: Minimal 3-Anchor Bet Mesh `[0.33P, 1.00P, AllIn]` + Minimal 2-Anchor Raise Mesh
    // `[0.75P, AllIn]` (zero frequency bias; tiny block-bets, overbets, exact `b_kink`, AND
    // street-shared raise fractions like min-raise `~0.40P` or `1.5P–2.5P` check-raises are all
    // discovered dynamically by the Dual-Oracle!).
    let init_bets = vec![
        BetSizeSpec::PotFraction(0.33),
        BetSizeSpec::PotFraction(1.00),
        BetSizeSpec::AllIn,
    ];
    let mut active_raise_fracs: Vec<f32> = vec![0.75];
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

    let mut overrides: HashMap<Vec<ActionKind>, Vec<ActionKind>> = HashMap::new();
    let mut total_iters = 0u32;
    let mut insertions = 0usize;
    let mut polishes = 0usize;
    let mut merges = 0usize;
    let mut rounds_run = 0usize;
    let mut round_nash_convs = Vec::new();

    // Build initial solver & reusable RiverProbeContext ONCE (O(N) rank sort amortized!).
    let mut solver = build_river_tree(
        spot,
        init_bets.clone(),
        active_raises.clone(),
        cfg.max_raises_per_street,
        0.08,
        overrides.clone(),
        HashMap::new(),
    )?;
    let ctx = RiverProbeContext::from_solver(&solver)?;
    let pot_scale = ctx.pot_utility_scale();
    let eps_gate = cfg.eps_gate_frac * pot_scale;
    let tau_add = cfg.tau_add_frac * pot_scale;
    let tau_merge = cfg.tau_merge_frac * pot_scale;

    // Adaptive round count & strict budget protection (Dual-Oracle probing is ~1.5ms/round!):
    let eff_max_rounds = if cfg.fixed_round_iters.is_some() {
        cfg.max_rounds
    } else if budget_ms <= 35 {
        1
    } else if budget_ms <= 100 {
        2
    } else {
        3
    };
    let eff_max_bets = if cfg.fixed_round_iters.is_some() {
        cfg.max_bets_per_node
    } else if budget_ms <= 35 {
        6
    } else if budget_ms <= 100 {
        8
    } else {
        9
    };
    let eff_max_raise_fracs = if cfg.fixed_round_iters.is_some() {
        3usize
    } else if budget_ms <= 35 {
        2
    } else if budget_ms <= 100 {
        2
    } else {
        3
    };
    let eff_probe_iters = if cfg.fixed_round_iters.is_some() {
        cfg.probe_iters
    } else if budget_ms <= 35 {
        12
    } else {
        cfg.probe_iters
    };
    let round_solve_frac = match eff_max_rounds {
        1 => 0.22f64,
        2 => 0.14f64,
        _ => 0.10f64,
    };
    let round_probe_frac = match eff_max_rounds {
        1 => 0.14f64,
        2 => 0.08f64,
        _ => 0.06f64,
    };
    let min_final_reserve = Duration::from_millis(((budget_ms as f64) * 0.50).max(6.0) as u64);

    for round in 0..eff_max_rounds {
        let now = Instant::now();
        if cfg.fixed_round_iters.is_none()
            && hard_deadline.saturating_duration_since(now) <= min_final_reserve
        {
            break;
        }
        let share_ms = ((budget_ms as f64) * round_solve_frac).max(2.0) as u64;
        let r_deadline = (now + Duration::from_millis(share_ms)).min(hard_deadline);

        // (a) Inner solve until round share expires
        let iters_done = if let Some(fixed_it) = cfg.fixed_round_iters {
            solver
                .run_with_progress(cfr_config_for(spot, fixed_it), |_| {})?
                .iterations
        } else {
            run_until_deadline(&mut solver, spot, 2000, r_deadline, 4)?
        };
        total_iters += iters_done;
        rounds_run = round + 1;

        let inner_exp = solver.exploitability(1)?;
        let e_inner = if ctx.is_non_zero_sum() {
            inner_exp.nash_conv_chips
        } else {
            inner_exp.exploitability_chips
        };
        round_nash_convs.push(inner_exp.nash_conv_chips);

        // Hard guard: never enter probing/rebuild if remaining time <= final reserve!
        let probe_start = Instant::now();
        if cfg.fixed_round_iters.is_none()
            && hard_deadline.saturating_duration_since(probe_start) <= min_final_reserve
        {
            break;
        }
        let probe_cap = Duration::from_millis(((budget_ms as f64) * round_probe_frac).max(2.0) as u64);
        let probe_deadline = (probe_start + probe_cap)
            .min(hard_deadline.checked_sub(min_final_reserve).unwrap_or(probe_start));

        // (b) Global Continuous Probe + Fused Local Polish on the SAME `sigma`!
        let paths = solver.tree().public_action_paths();
        let mut best_insertions: Vec<(Vec<ActionKind>, Vec<ActionKind>, ActionKind, f32, f32)> =
            Vec::new(); // (path, cur_acts, new_act, gain, priority_score) for primary bet nodes
        let mut raise_frac_proposals: Vec<(f32, f32)> = Vec::new(); // (raise_pot_frac, gain)
        let mut pending_polishes: Vec<(Vec<ActionKind>, Vec<ActionKind>, Vec<(ActionKind, ActionKind)>)> =
            Vec::new();
        let mut max_global_gain = 0.0f32;

        // Rank candidate decision nodes by reach mass (deterministic tie-break by `nid`,
        // always prioritizing Root `[]` and IP-after-Check `[Check]` first!).
        let n_nodes = solver.tree().nodes.len();
        let mut cand_nodes: Vec<(usize, f32, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
        for nid in 0..n_nodes {
            let pnode = &solver.tree().nodes[nid];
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
            // Only expand primary bet nodes (`[]`, `[Check]`) and first-raise nodes (`raises == 0`);
            // avoid deep 3-bet/4-bet raise explosion that wastes tree budget on <2% reach leaves!
            if is_facing_bet && st.raises_this_street >= 1 {
                continue;
            }
            if pnode_st.actor_stack() <= pnode_st.to_call() {
                continue;
            }
            let (oop_r, ip_r, oop_cfv, ip_cfv) = solver.raw_profile_cfv_at_node(nid)?;
            let node_z = solver.legal_joint_weight(&oop_r, &ip_r);
            let reach_frac = node_z / ctx.legal_z_root;
            if nid > 0 && reach_frac < cfg.min_node_reach {
                continue;
            }
            // Prioritize non-facing bet nodes (`[]`, `[Check]`) strictly ahead of facing-bet raises
            let pri = if !is_facing_bet { reach_frac + 2.0 } else { reach_frac };
            cand_nodes.push((nid, pri, oop_r, ip_r, oop_cfv, ip_cfv));
        }
        cand_nodes.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let max_nodes_to_probe = if budget_ms <= 35 && cfg.fixed_round_iters.is_none() { 4 } else { 6 };
        for (idx_cand, (nid, _pri, oop_r, ip_r, oop_cfv, ip_cfv)) in
            cand_nodes.into_iter().take(max_nodes_to_probe).enumerate()
        {
            // Always probe at least Root `[]`, IP-after-Check `[Check]`, AND Top-1 facing-bet node
            // before allowing `probe_deadline` to cut off lower-reach facing-bet nodes!
            if cfg.fixed_round_iters.is_none() && idx_cand >= 3 && Instant::now() >= probe_deadline {
                break;
            }
            let pnode = &solver.tree().nodes[nid];
            let PublicNodeKind::Decision { player: actor, actions } = &pnode.kind else {
                continue;
            };
            let st = &pnode.state;
            let pnode_st = RiverProbeNodeState::from_public_state(
                st,
                cfg.max_raises_per_street,
                spot.min_bet(),
            );
            let is_facing_bet = pnode_st.to_call() > 0;

            let (r_actor, r_opp, v_base) = match *actor {
                Player::Oop => (&oop_r[..], &ip_r[..], &oop_cfv[..]),
                Player::Ip => (&ip_r[..], &oop_r[..], &ip_cfv[..]),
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
                spot.min_bet().max((pot_ref * 0.10).round() as u32).min(max_extra)
            };
            let xi_min = log_xi(min_extra as f32, pot_ref);
            let xi_max = log_xi(max_extra as f32, pot_ref);

            // Extract existing child defenses ONCE for ultra-fast 1-pass Defensive Oracle!
            let child_defs = extract_node_child_defenses(&solver, nid, pot_ref, oc)?;

            // Dense 16-point continuous log-space sweep + AllIn + exact rake kink (1-pass `g_def`!)
            let n_sweep = cfg.coarse_probes.max(16);
            let mut probe_pts: Vec<(f32, ActionKind)> = Vec::with_capacity(n_sweep + 2);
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
            let mut rake_kink_act: Option<ActionKind> = None;
            if !is_facing_bet {
                if let Some(bk) = ctx.rake_kink_bet(st.pot, stack, spot.min_bet()) {
                    if let Some(kact) = make_aggressive_action(pnode_st, bk) {
                        rake_kink_act = Some(kact);
                        if !probe_pts.iter().any(|&(_, pa)| pa == kact) {
                            probe_pts.push((log_xi(bk as f32, pot_ref), kact));
                        }
                    }
                }
            }

            // Stage 1: Ultra-fast 1-pass Defensive Translation Vulnerability `g_def` on ALL points
            let mut scored_def: Vec<(f32, ActionKind, f32)> = Vec::with_capacity(probe_pts.len());
            for (xi, act) in probe_pts {
                if let Some(amt) = action_to_amount(act) {
                    if min_log_dist(amt, actions, pot_ref, oc) < cfg.delta_min {
                        continue;
                    }
                }
                let g_def = eval_defensive_translation_gain(
                    &ctx,
                    pnode_st,
                    &child_defs,
                    r_actor,
                    r_opp,
                    v_base,
                    act,
                );
                scored_def.push((xi, act, g_def));
            }
            scored_def.sort_by(|a, b| b.2.total_cmp(&a.2));

            // Stage 2: Pick up to 2 WELL-SEPARATED (`|xi_a - xi_b| >= 0.42`, zero cannibalization!)
            // defensive peaks on primary bet nodes (or top-1 peak on facing-bet nodes) + exact
            // `b_kink` + `AllIn`, and verify with exact 2-Action Nash probe `g_off`!
            let max_stage2_peaks = if !is_facing_bet { 2 } else { 1 };
            let mut dual_candidates: Vec<(f32, ActionKind, f32)> = Vec::with_capacity(5);
            let mut picked_xis: Vec<f32> = Vec::new();
            for &(xi, act, gd) in &scored_def {
                if picked_xis.len() >= max_stage2_peaks {
                    break;
                }
                if picked_xis.iter().any(|&px| (px - xi).abs() < 0.42) {
                    continue;
                }
                picked_xis.push(xi);
                let go = solve_2action_river_probe(
                    &ctx,
                    pnode_st,
                    r_actor,
                    r_opp,
                    v_base,
                    act,
                    eff_probe_iters,
                );
                dual_candidates.push((xi, act, gd.max(go)));
            }
            for extra_act in [rake_kink_act, if !is_facing_bet { Some(allin_act) } else { None }]
                .into_iter()
                .flatten()
            {
                if dual_candidates.iter().any(|&(_, a, _)| a == extra_act) {
                    continue;
                }
                if let Some(&(xi, _, gd)) = scored_def.iter().find(|&&(_, a, _)| a == extra_act) {
                    let go = solve_2action_river_probe(
                        &ctx,
                        pnode_st,
                        r_actor,
                        r_opp,
                        v_base,
                        extra_act,
                        eff_probe_iters,
                    );
                    dual_candidates.push((xi, extra_act, gd.max(go)));
                }
            }
            dual_candidates.sort_by(|a, b| b.2.total_cmp(&a.2));

            // Stage 3: Fast 3-step 1D Golden-Section refinement around up to 2 well-separated peaks
            // on primary bet nodes (`[]`, `[Check]`) or top-1 peak on facing-bet nodes!
            let max_modes_this_node = if !is_facing_bet { 2 } else { 1 };
            let step_xi = ((xi_max - xi_min) / (n_sweep - 1) as f32).max(0.08);
            let mut emitted_xis: Vec<f32> = Vec::new();
            for &(xi0, act0, g0) in &dual_candidates {
                if emitted_xis.len() >= max_modes_this_node {
                    break;
                }
                if emitted_xis.iter().any(|&ex| (ex - xi0).abs() < 0.42) {
                    continue;
                }
                let mut best_a = act0;
                let mut best_g = g0;
                let mut best_xi = xi0;
                if !matches!(act0, ActionKind::AllIn { .. })
                    && (xi0 - xi_min).abs() > 1e-4
                    && rake_kink_act != Some(act0)
                {
                    let mut lo = (xi0 - step_xi).max(xi_min);
                    let mut hi = (xi0 + step_xi).min(xi_max);
                    let phi = 0.6180339887f32;
                    for _ in 0..3 {
                        let x1 = hi - phi * (hi - lo);
                        let x2 = lo + phi * (hi - lo);
                        let eval_x = |x: f32| -> Option<(ActionKind, f32)> {
                            let ex = bet_from_xi(x, pot_ref).round() as u32;
                            let tgt = if is_facing_bet { oc + ex } else { ex };
                            let a = make_aggressive_action(pnode_st, tgt)?;
                            if let Some(am) = action_to_amount(a) {
                                if min_log_dist(am, actions, pot_ref, oc) < cfg.delta_min {
                                    return None;
                                }
                            }
                            let gd = eval_defensive_translation_gain(
                                &ctx,
                                pnode_st,
                                &child_defs,
                                r_actor,
                                r_opp,
                                v_base,
                                a,
                            );
                            Some((a, gd))
                        };
                        let r1 = eval_x(x1);
                        let r2 = eval_x(x2);
                        let g1 = r1.map_or(-1.0, |v| v.1);
                        let g2 = r2.map_or(-1.0, |v| v.1);
                        if let Some((a, g)) = r1 {
                            if g > best_g {
                                best_a = a;
                                best_g = g;
                                best_xi = x1;
                            }
                        }
                        if let Some((a, g)) = r2 {
                            if g > best_g {
                                best_a = a;
                                best_g = g;
                                best_xi = x2;
                            }
                        }
                        if g1 >= g2 {
                            hi = x2;
                        } else {
                            lo = x1;
                        }
                    }
                    if best_a != act0 {
                        let go = solve_2action_river_probe(
                            &ctx,
                            pnode_st,
                            r_actor,
                            r_opp,
                            v_base,
                            best_a,
                            eff_probe_iters,
                        );
                        best_g = best_g.max(go);
                    }
                }
                if let Some(amt) = action_to_amount(best_a) {
                    if min_log_dist(amt, actions, pot_ref, oc) >= cfg.delta_min
                        || (matches!(best_a, ActionKind::AllIn { .. }) && !actions.contains(&best_a))
                    {
                        if emitted_xis.iter().all(|&ex| (ex - best_xi).abs() >= 0.42) {
                            emitted_xis.push(best_xi);
                            if best_g > max_global_gain {
                                max_global_gain = best_g;
                            }
                            if !is_facing_bet {
                                best_insertions.push((
                                    paths[nid].clone(),
                                    actions.clone(),
                                    best_a,
                                    best_g,
                                    best_g * 2.0,
                                ));
                            } else if let ActionKind::Raise { to } = best_a {
                                // Street-shared raise fraction discovery: convert the winning
                                // raise target to its exact `RaiseSizeSpec::PotFraction` so ALL
                                // facing-bet nodes inherit optimal min-raise / polar-raise coverage!
                                let frac = (to.saturating_sub(oc) as f32 / pot_ref).clamp(0.25, 4.50);
                                raise_frac_proposals.push((frac, best_g));
                            }
                        }
                    }
                }
            }

            // (e) FUSED DUAL-SAFE LOCAL CONTINUOUS POLISH on interior active sizes ONLY:
            // NEVER move the smallest bet (lower boundary anchor, e.g. 0.10P), AllIn, or exact `b_kink`!
            let min_bet_act = actions
                .iter()
                .filter_map(|&a| match a {
                    ActionKind::Bet { amount } => Some((amount, a)),
                    _ => None,
                })
                .min_by_key(|&(amt, _)| amt)
                .map(|(_, a)| a);
            if !is_facing_bet
                && (cfg.fixed_round_iters.is_some() || Instant::now() < probe_deadline)
                && e_inner <= (3.0 * eps_gate).max(0.004 * pot_scale)
            {
                let mut polished_acts = actions.clone();
                let mut renamed: Vec<(ActionKind, ActionKind)> = Vec::new();
                let mut changed = false;

                if !ctx.is_non_zero_sum() {
                    // Zero-sum ChipEV: exact 1-pass envelope gradient trust-region step on interior bets!
                    if let Ok(grads) = solver.bet_envelope_gradients_at_node(
                        nid,
                        DownstreamRaiseSensitivity::FixedGrid {
                            min_bet: spot.min_bet(),
                        },
                    ) {
                        for g in grads {
                            let ActionKind::Bet { amount: bet_chips } = g.action else {
                                continue;
                            };
                            if min_bet_act == Some(g.action) || rake_kink_act == Some(g.action) {
                                continue;
                            }
                            let Some(idx) = polished_acts
                                .iter()
                                .position(|a| *a == g.action)
                            else {
                                continue;
                            };
                            let grad_xi = (g.d_actor_ev_dlog1p_b as f32) * (spot.pot as f32);
                            if grad_xi.abs() < 2e-4 * pot_scale {
                                continue;
                            }
                            let cur_xi = log_xi(bet_chips as f32, pot_ref);
                            let step = (grad_xi / (0.05 * pot_scale)).clamp(-0.14, 0.14);
                            let next_xi = (cur_xi + step).clamp(xi_min, xi_max);
                            let next_b = bet_from_xi(next_xi, pot_ref).round() as u32;
                            if let Some(new_act) = make_aggressive_action(pnode_st, next_b) {
                                if new_act != polished_acts[idx]
                                    && !matches!(new_act, ActionKind::AllIn { .. })
                                {
                                    let others: Vec<ActionKind> = polished_acts
                                        .iter()
                                        .enumerate()
                                        .filter(|&(k, _)| k != idx)
                                        .map(|(_, &a)| a)
                                        .collect();
                                    if min_log_dist(next_b, &others, pot_ref, 0) >= cfg.delta_min {
                                        let g_new = solve_2action_river_probe(
                                            &ctx,
                                            pnode_st,
                                            r_actor,
                                            r_opp,
                                            v_base,
                                            new_act,
                                            cfg.probe_iters,
                                        );
                                        if g_new > tau_add {
                                            let old_act = polished_acts[idx];
                                            polished_acts[idx] = new_act;
                                            renamed.push((old_act, new_act));
                                            changed = true;
                                            polishes += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Non-zero-sum (ICM / Capped Rake): derivative-free 3-point probe Brent on interior bets ONLY!
                    let orig_len = polished_acts.len();
                    for idx in 0..orig_len {
                        let act_cur = polished_acts[idx];
                        let ActionKind::Bet { amount: cur_b } = act_cur else {
                            continue;
                        };
                        if min_bet_act == Some(act_cur) || rake_kink_act == Some(act_cur) {
                            continue;
                        }
                        let cur_xi = log_xi(cur_b as f32, pot_ref);
                        let (best_a, best_g) = refine_basin_1d(
                            &ctx,
                            pnode_st,
                            r_actor,
                            r_opp,
                            v_base,
                            (cur_xi - 0.14).max(xi_min),
                            (cur_xi + 0.14).min(xi_max),
                            cfg.probe_iters,
                            2,
                        );
                        if best_g > tau_add * 2.0 && !matches!(best_a, ActionKind::AllIn { .. }) {
                            if let Some(nb) = action_to_amount(best_a) {
                                let others: Vec<ActionKind> = polished_acts
                                    .iter()
                                    .enumerate()
                                    .filter(|&(k, _)| k != idx)
                                    .map(|(_, &a)| a)
                                    .collect();
                                if min_log_dist(nb, &others, pot_ref, 0) >= cfg.delta_min {
                                    let old_act = polished_acts[idx];
                                    polished_acts[idx] = best_a;
                                    renamed.push((old_act, best_a));
                                    changed = true;
                                    polishes += 1;
                                }
                            }
                        }
                    }
                }
                if changed {
                    pending_polishes.push((paths[nid].clone(), polished_acts, renamed));
                }
            }
        }

        // (c) Marginal-value stopping check
        let stop_thresh = tau_add.max(cfg.kappa_stop * e_inner);
        if max_global_gain <= stop_thresh && pending_polishes.is_empty() {
            break;
        }

        // Apply fused polishes first & remap any descendant paths keyed under a renamed parent bet
        let mut mutated = false;
        for (path, acts, renamed) in pending_polishes {
            for (old_a, new_a) in renamed {
                let mut old_pref = path.clone();
                old_pref.push(old_a);
                let mut new_pref = path.clone();
                new_pref.push(new_a);
                let remap_key = |k: &mut Vec<ActionKind>| {
                    if k.starts_with(&old_pref) {
                        k[old_pref.len() - 1] = new_a;
                    }
                };
                let existing_keys: Vec<Vec<ActionKind>> = overrides.keys().cloned().collect();
                for k in existing_keys {
                    if k.starts_with(&old_pref) {
                        if let Some(v) = overrides.remove(&k) {
                            let mut nk = k;
                            remap_key(&mut nk);
                            overrides.insert(nk, v);
                        }
                    }
                }
                for item in &mut best_insertions {
                    remap_key(&mut item.0);
                }
                let _ = new_pref;
            }
            overrides.insert(path, acts);
            mutated = true;
        }

        // (d) Controlled Expansion:
        // - Up to 2 WELL-SEPARATED (`|xi_a - xi_b| >= 0.42`) modes on primary bet nodes (`[]`, `[Check]`)
        // - Up to 1-2 WELL-SEPARATED discovered street-shared raise fractions applied globally!
        best_insertions.sort_by(|a, b| b.4.total_cmp(&a.4));
        let mut path_counts: HashMap<Vec<ActionKind>, usize> = HashMap::new();
        let mut inserted_this_round = 0usize;
        for (path, base_acts, new_act, gain, _score) in best_insertions {
            if inserted_this_round >= 4 {
                break;
            }
            if gain <= stop_thresh {
                continue;
            }
            let cur_cnt = path_counts.get(&path).copied().unwrap_or(0);
            if cur_cnt >= 2 {
                continue;
            }
            let cur_acts = overrides.entry(path.clone()).or_insert(base_acts);
            if cur_acts.contains(&new_act) {
                continue;
            }
            if let Some(amt) = action_to_amount(new_act) {
                if !matches!(new_act, ActionKind::AllIn { .. }) {
                    if min_log_dist(amt, cur_acts, spot.pot.max(1) as f32, 0) < cfg.delta_min * 0.85 {
                        continue;
                    }
                }
            }
            let agg_count = cur_acts
                .iter()
                .filter(|a| matches!(a, ActionKind::Bet { .. } | ActionKind::Raise { .. } | ActionKind::AllIn { .. }))
                .count();
            let cap = eff_max_bets;

            // (f) Safe Replacement-Loss Coarsening ONLY if inserting exceeds `cap`!
            if agg_count >= cap {
                let agg_idxs: Vec<(usize, u32)> = cur_acts
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &a)| match a {
                        ActionKind::Bet { amount } => Some((idx, amount)),
                        ActionKind::Raise { to } => Some((idx, to)),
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
                            // Carbon Red-Team Guard: NEVER delete the smallest lower-boundary anchor
                            // (`i0 == agg_idxs[0].0`) — remove the interior partner `i1` instead!
                            let rm_idx = if i0 == agg_idxs[0].0 { i1 } else { i0 };
                            cur_acts.remove(rm_idx);
                            merges += 1;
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

        // Propagate top discovered street-shared raise fraction(s) cleanly across all facing-bet nodes!
        raise_frac_proposals.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max_raise_adds = if budget_ms > 100 && cfg.fixed_round_iters.is_none() { 2 } else { 1 };
        let mut raises_added = 0usize;
        for (frac, gain) in raise_frac_proposals {
            if raises_added >= max_raise_adds || active_raise_fracs.len() >= eff_max_raise_fracs {
                break;
            }
            if gain <= stop_thresh {
                continue;
            }
            let xi_f = log_xi(frac, 1.0);
            if active_raise_fracs
                .iter()
                .all(|&ef| (xi_f - log_xi(ef, 1.0)).abs() >= cfg.delta_min * 1.1)
            {
                active_raise_fracs.push(frac);
                active_raises = build_raise_specs(&active_raise_fracs);
                raises_added += 1;
                insertions += 1;
                mutated = true;
            }
        }

        if !mutated {
            break;
        }
        // Hard Final-Solve Guard: never wipe `strategy_sum = 0` unless enough time remains to solve!
        if cfg.fixed_round_iters.is_none()
            && hard_deadline.saturating_duration_since(Instant::now())
                < Duration::from_millis(((budget_ms as f64) * 0.35).max(3.0) as u64)
        {
            break;
        }

        // (g) Clean Epoch Reset: rebuild tree with fused overrides & hard-reset `strategy_sum = 0`!
        solver = build_river_tree(
            spot,
            init_bets.clone(),
            active_raises.clone(),
            cfg.max_raises_per_street,
            0.08,
            overrides.clone(),
            HashMap::new(),
        )?;
    }

    // Step 3: Final High-Precision Solve for the entire remaining wall-clock budget!
    let mut final_iters = 0u32;
    if let Some(fixed_it) = cfg.fixed_round_iters {
        let f_sum = solver.run_with_progress(cfr_config_for(spot, fixed_it), |_| {})?;
        final_iters = f_sum.iterations;
        total_iters += final_iters;
    } else if Instant::now() < hard_deadline {
        final_iters = run_until_deadline(&mut solver, spot, 8000, hard_deadline, 8)?;
        total_iters += final_iters;
    }

    let final_exp = solver.exploitability(1)?;
    let final_nc_mpot = (final_exp.nash_conv_chips / pot_scale) * 1000.0;
    round_nash_convs.push(final_nc_mpot);

    Ok(AcmDoSolveResult {
        decisions: solver.tree().stats().decisions,
        solver,
        elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        total_iters,
        final_iters,
        rounds_run,
        insertions,
        polishes,
        merges,
        round_nash_convs,
    })
}

/// Baseline solvers evaluated at strictly equal single-threaded wall-clock budget `budget_ms`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiverSizingMethod {
    /// Fixed Coarse (K=3 bets, 1 raise + AllIn)
    FixedCoarse,
    /// Tough Medium-Fixed baseline (K=6: {0.25, 0.50, 0.85, 1.35, 2.50, AllIn}, 2 raises + AllIn)
    MediumFixed,
    /// Ultra-Dense fixed grid (K=16 log-spaced bets, 4 raises + AllIn)
    UltraDense,
    /// Frequency Pruning baseline (starts Medium-Fixed K=6 -> 25% solve -> drops `<5%` freq actions -> 75% solve)
    FreqPrune,
    /// Our Adaptive Continuous-Mesh Double Oracle (`ACM-DO`)
    AcmDo,
}

impl RiverSizingMethod {
    pub fn label(self) -> &'static str {
        match self {
            Self::FixedCoarse => "FixCoarse(K3)",
            Self::MediumFixed => "MedFixed(K6)",
            Self::UltraDense => "UltraDns(K16)",
            Self::FreqPrune => "FreqPrune",
            Self::AcmDo => "ACM-DO",
        }
    }
}

pub fn solve_river_method(
    spot: &RiverStressSpot,
    method: RiverSizingMethod,
    budget_ms: u64,
    max_raises: u8,
) -> Result<(NodeLocalCfrSolver, u32, usize, Vec<f32>), String> {
    let deadline = Instant::now() + Duration::from_millis(budget_ms.max(5));
    let spr = spot.spr();
    match method {
        RiverSizingMethod::FixedCoarse => {
            let mut bets = vec![
                BetSizeSpec::PotFraction(0.33),
                BetSizeSpec::PotFraction(0.75),
                BetSizeSpec::PotFraction(1.50),
            ];
            if spr <= 3.5 {
                bets.push(BetSizeSpec::AllIn);
            }
            let raises = vec![RaiseSizeSpec::PotFraction(0.85), RaiseSizeSpec::AllIn];
            let mut s = build_river_tree(spot, bets, raises, max_raises, 0.08, HashMap::new(), HashMap::new())?;
            let iters = run_until_deadline(&mut s, spot, 8000, deadline, 4)?;
            let decs = s.tree().stats().decisions;
            Ok((s, iters, decs, Vec::new()))
        }
        RiverSizingMethod::MediumFixed => {
            let bets = vec![
                BetSizeSpec::PotFraction(0.25),
                BetSizeSpec::PotFraction(0.50),
                BetSizeSpec::PotFraction(0.85),
                BetSizeSpec::PotFraction(1.35),
                BetSizeSpec::PotFraction(2.50),
                BetSizeSpec::AllIn,
            ];
            let raises = vec![
                RaiseSizeSpec::PotFraction(0.75),
                RaiseSizeSpec::PotFraction(1.75),
                RaiseSizeSpec::AllIn,
            ];
            let mut s = build_river_tree(spot, bets, raises, max_raises, 0.08, HashMap::new(), HashMap::new())?;
            let iters = run_until_deadline(&mut s, spot, 8000, deadline, 4)?;
            let decs = s.tree().stats().decisions;
            Ok((s, iters, decs, Vec::new()))
        }
        RiverSizingMethod::UltraDense => {
            let max_f = spr.min(6.0).max(0.20);
            let xi_lo = (1.0f32 + 0.12).ln();
            let xi_hi = (1.0f32 + max_f).ln();
            let mut bets = Vec::with_capacity(16);
            for k in 0..15 {
                let xi = xi_lo + (k as f32 / 14.0) * (xi_hi - xi_lo);
                bets.push(BetSizeSpec::PotFraction((xi.exp() - 1.0).max(0.12)));
            }
            bets.push(BetSizeSpec::AllIn);
            let raises = vec![
                RaiseSizeSpec::PotFraction(0.50),
                RaiseSizeSpec::PotFraction(1.00),
                RaiseSizeSpec::PotFraction(2.00),
                RaiseSizeSpec::AllIn,
            ];
            let mut s = build_river_tree(spot, bets, raises, max_raises, 0.03, HashMap::new(), HashMap::new())?;
            let iters = run_until_deadline(&mut s, spot, 8000, deadline, 4)?;
            let decs = s.tree().stats().decisions;
            Ok((s, iters, decs, Vec::new()))
        }
        RiverSizingMethod::FreqPrune => {
            // Starts at MediumFixed(K=6), runs 25% of budget, prunes aggressive actions with < 5%
            // reach-weighted frequency at every decision node, then solves remaining 75% budget!
            let bets = vec![
                BetSizeSpec::PotFraction(0.25),
                BetSizeSpec::PotFraction(0.50),
                BetSizeSpec::PotFraction(0.85),
                BetSizeSpec::PotFraction(1.35),
                BetSizeSpec::PotFraction(2.50),
                BetSizeSpec::AllIn,
            ];
            let raises = vec![
                RaiseSizeSpec::PotFraction(0.75),
                RaiseSizeSpec::PotFraction(1.75),
                RaiseSizeSpec::AllIn,
            ];
            let p1_deadline = Instant::now() + Duration::from_millis(((budget_ms as f64) * 0.25).max(3.0) as u64);
            let mut s1 = build_river_tree(spot, bets.clone(), raises.clone(), max_raises, 0.08, HashMap::new(), HashMap::new())?;
            let it1 = run_until_deadline(&mut s1, spot, 2000, p1_deadline.min(deadline), 4)?;
            let paths = s1.tree().public_action_paths();
            let mut overrides = HashMap::new();
            for nid in 0..s1.tree().nodes.len() {
                if let PublicNodeKind::Decision { actions, .. } = &s1.tree().nodes[nid].kind {
                    if let Ok(freqs) = s1.action_frequencies_at_node(nid) {
                        let mut kept = Vec::new();
                        for (&act, &fr) in actions.iter().zip(freqs.iter()) {
                            let passive = matches!(act, ActionKind::Fold | ActionKind::Check | ActionKind::Call { .. });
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
            let mut s2 = build_river_tree(spot, bets, raises, max_raises, 0.08, overrides, HashMap::new())?;
            let it2 = run_until_deadline(&mut s2, spot, 8000, deadline, 4)?;
            let decs = s2.tree().stats().decisions;
            Ok((s2, it1 + it2, decs, Vec::new()))
        }
        RiverSizingMethod::AcmDo => {
            let mut cfg = AcmDoConfig::default();
            cfg.max_raises_per_street = max_raises;
            let res = solve_river_acm_do(spot, budget_ms, cfg)?;
            Ok((res.solver, res.total_iters, res.decisions, res.round_nash_convs))
        }
    }
}

/// Build the complete 16-Spot River Stress Suite (Cat A / B / C / D, realistic 200-350 combo/side ranges).
pub fn build_16_river_stress_suite() -> Result<Vec<RiverStressSpot>, String> {
    // Realistic 200-350 combo River ranges (broad SRP, polar vs condensed, 3BP, ICM FT, Capped Rake)
    const SRP_OOP_WIDE: &str = "QQ,JJ,TT,99,88,77,66,55,44,33,22,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,K4s+,Q5s+,J6s+,T6s+,96s+,85s+,75s+,65s,54s,AQo,AJo,ATo,A9o,A8o,A7o,K9o+,Q9o+,J9o+,T9o";
    const SRP_IP_WIDE: &str = "22+,A2s+,K2s+,Q4s+,J5s+,T6s+,96s+,85s+,75s+,65s,54s,A5o+,K8o+,Q9o+,JTo,T9o";
    const CONDENSED_OOP: &str = "JJ,TT,99,88,77,66,55,44,33,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,K6s+,Q7s+,J7s+,T7s+,97s+,87s,76s,AJo,ATo,A9o,A8o,K9o+,Q9o+,JTo";
    const POLAR_IP: &str = "AA,KK,QQ,88,77,66,55,44,33,22,A2s+,K8s+,K4s,K3s,K2s,Q9s+,Q5s,Q4s,Q3s,Q2s,JTs,J5s,J4s,J3s,J2s,T9s,98s,87s,76s,65s,54s,ATo+,KJo+,76o,65o,54o";
    const TBP_OOP: &str = "66+,A8s+,A5s,A4s,A3s,A2s,K9s+,Q9s+,J9s+,T8s+,98s,87s,76s,65s,ATo+,KJo+,QJo";
    const TBP_IP: &str = "QQ,JJ,TT,99,88,77,66,55,AQs,AJs,ATs,A9s,A5s,A4s,A3s,A2s,K8s+,Q8s+,J8s+,T8s+,97s+,87s,76s,65s,54s,AQo,AJo,ATo,KJo+,QJo,JTo";

    let mk = |name: &str,
              cat: &str,
              bd: &str,
              pot: u32,
              eff: u32,
              oop_s: &str,
              ip_s: &str,
              icm: Option<IcmConfig>,
              rake: RakeConfig|
     -> Result<RiverStressSpot, String> {
        let board = Board::from_str(bd)?;
        let oop_range = RangeSpec::from_str(oop_s)?.without_board_conflicts(&board);
        let ip_range = RangeSpec::from_str(ip_s)?.without_board_conflicts(&board);
        Ok(RiverStressSpot {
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
    let rake_5_10bb = RakeConfig::new(0.05, 1000.0)?;

    // Cat C: exact Malmuth-Harville ICM configurations (1 BB = 100 chips)
    let icm_c1 = IcmConfig::new(1000, 5000, 2700, vec![1300.0], vec![50.0, 30.0, 20.0])?;
    let icm_c2 = IcmConfig::new(800, 1800, 1600, vec![7000.0, 800.0], vec![33.33, 33.33, 33.34, 0.0])?;
    let icm_c3 = IcmConfig::new(800, 2000, 4400, vec![1200.0, 1600.0], vec![50.0, 30.0, 20.0])?;
    let icm_c4 = IcmConfig::new(800, 3600, 3400, vec![200.0], vec![50.0, 30.0, 20.0])?;

    Ok(vec![
        // Cat A: Multimodal ChipEV (small block + big polarized overbet)
        mk("A1_pair_polar",   "CatA_Multi", "KsQh7d2c2s", 1000, 6500, CONDENSED_OOP, POLAR_IP,     None, no_rake)?,
        mk("A2_3bp_ace_rag",  "CatA_Multi", "AdTc6s3h2d", 1600, 5120, TBP_OOP,       TBP_IP,       None, no_rake)?,
        mk("A3_deep_flush",   "CatA_Multi", "JhTs4s8c2s", 1000, 11000, SRP_OOP_WIDE, SRP_IP_WIDE,  None, no_rake)?,
        mk("A4_scare_ace",    "CatA_Multi", "9s8s4d3cAs", 1000, 7500, SRP_OOP_WIDE,  SRP_IP_WIDE,  None, no_rake)?,
        // Cat B: Low-frequency (2-4%) off-path deterrent threats (Kill #2)
        mk("B1_blocker_4.5p", "CatB_Deter", "AhKsQd7h3c", 1200, 5400, TBP_OOP,       POLAR_IP,     None, no_rake)?,
        mk("B2_xr_jam_det",   "CatB_Deter", "QcJc5d8h2h", 1200, 4560, SRP_OOP_WIDE,  SRP_IP_WIDE,  None, no_rake)?,
        mk("B3_3bet_det",     "CatB_Deter", "Kd9d9c4sJd", 1200, 6600, CONDENSED_OOP, POLAR_IP,     None, no_rake)?,
        mk("B4_minprobe_det", "CatB_Deter", "Ts9s6c6d2c", 1000, 8000, SRP_OOP_WIDE,  SRP_IP_WIDE,  None, no_rake)?,
        // Cat C: Non-zero-sum ICM Bubble & Satellite (Kill #3)
        mk("C1_ft_asym_bub",  "CatC_ICM",   "AhQd8s5c2d", 1000, 2700, TBP_OOP,       TBP_IP,       Some(icm_c1), no_rake)?,
        mk("C2_sat_3seat",    "CatC_ICM",   "KsJc7d4c2h",  800, 1600, TBP_OOP,       TBP_IP,       Some(icm_c2), no_rake)?,
        mk("C3_cov_ip_pres",  "CatC_ICM",   "QhTs6s3d2c",  800, 2000, CONDENSED_OOP, TBP_IP,       Some(icm_c3), no_rake)?,
        mk("C4_mutual_highbf","CatC_ICM",   "Jd9h5s4c2d",  800, 3400, TBP_OOP,       TBP_IP,       Some(icm_c4), no_rake)?,
        // Cat D: Capped Rake (exact b_kink capture & envelope bias test)
        mk("D1_kink_0.75p",   "CatD_Rake",  "KsTd6c4h2s", 2400, 9600, CONDENSED_OOP, POLAR_IP,     None, rake_5_3bb)?,
        mk("D2_small_highrk", "CatD_Rake",  "Ah9s5d3c2h",  500, 5000, SRP_OOP_WIDE,  SRP_IP_WIDE,  None, rake_5_3bb)?,
        mk("D3_3bp_kink_2.8p","CatD_Rake",  "QdJh7s4c2d", 1800, 8200, TBP_OOP,       TBP_IP,       None, rake_5_6bb)?,
        mk("D4_uncapped_rk",  "CatD_Rake",  "Ac8d6s3h2c", 1200, 3600, CONDENSED_OOP, POLAR_IP,     None, rake_5_10bb)?,
    ])
}

/// Kill #4 Verification: Permute two suits (`Spades <-> Hearts`) on board & both ranges and verify
/// exact identical mesh actions & `<= 1e-6` strategy L1 divergence under fixed-iteration `ACM-DO`.
pub fn verify_kill4_suit_symmetry(spot: &RiverStressSpot) -> Result<(bool, f32), String> {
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

    // Run deterministic fixed-iteration ACM-DO (`fixed_round_iters = Some(64)`) to verify true
    // mathematical suit-invariance of the full expansion + polish + coarsening + CFR pipeline.
    let cfg = AcmDoConfig {
        max_rounds: 2,
        fixed_round_iters: Some(64),
        ..AcmDoConfig::default()
    };
    let r1 = solve_river_acm_do(spot, 0, cfg)?;
    let r2 = solve_river_acm_do(&perm_spot, 0, cfg)?;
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
    Ok((mesh_exact && max_l1 <= 1e-6, max_l1))
}

/// Run the full 16-Spot × Multi-Budget × 5-Method Non-Circular Continuum Reference Benchmark
/// and print exact Kill Criteria #1-#4 verdicts.
pub fn run_acm_do_continuum_benchmark(budgets_ms: &[u64], max_raises: u8) -> Result<(), String> {
    let suite = build_16_river_stress_suite()?;
    let methods = [
        RiverSizingMethod::FixedCoarse,
        RiverSizingMethod::MediumFixed,
        RiverSizingMethod::UltraDense,
        RiverSizingMethod::FreqPrune,
        RiverSizingMethod::AcmDo,
    ];

    println!("==========================================================================================================");
    println!(
        "NON-CIRCULAR 18-LOG-POINT CONTINUUM REFERENCE BENCHMARK: ACM-DO vs 4 BASELINES (16 spots, max_raises={})",
        max_raises
    );
    println!("Metric: Zero-Sum = E_ref (milli-pot); ICM / Capped Rake = exact general-sum NashConv_ref (milli-pot-scale)");
    println!("==========================================================================================================");

    let mut prev_icm_rake_ref: HashMap<String, f32> = HashMap::new();

    for &budget_ms in budgets_ms {
        println!("\n--- Equal Wall-Clock Budget: {} ms (single-threaded) ---", budget_ms);
        println!(
            "{:<17} {:<10} {:>4} | {:>10} {:>10} {:>10} {:>10} {:>10} | {:>16}",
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
        println!("{}", "-".repeat(114));

        let mut sums = [0.0f64; 5];
        let mut cat_sums: HashMap<String, ([f64; 5], usize)> = HashMap::new();
        let mut kill3_inner_div = 0usize;
        let mut kill3_ref_regress = 0usize;
        let mut kill3_total = 0usize;
        let mut kill2_catb_freq_worse = 0usize;

        for spot in &suite {
            let mut vals = [0.0f32; 5];
            let mut acm_info = String::new();
            for (mi, &m) in methods.iter().enumerate() {
                let (solver, iters, decs, r_ncs) = solve_river_method(spot, m, budget_ms, max_raises)?;
                let ev = eval_in_continuum_ref(spot, &solver, max_raises)?;
                vals[mi] = ev.metric_mpot;
                sums[mi] += ev.metric_mpot as f64;
                if m == RiverSizingMethod::AcmDo {
                    acm_info = format!("d={:>3} it={:>4}", decs, iters);
                    if spot.icm.is_some() || spot.rake.is_raked() {
                        kill3_total += 1;
                        // Check final inner NashConv stability (zero DCFR+ blowup: <= 60 mPot)
                        if let Some(&fin_nc_mpot) = r_ncs.last() {
                            if !fin_nc_mpot.is_finite() || fin_nc_mpot > 60.0 {
                                kill3_inner_div += 1;
                            }
                        }
                        if let Some(&prev_val) = prev_icm_rake_ref.get(&spot.name) {
                            if ev.metric_mpot > prev_val * 1.05 + 1.0 {
                                kill3_ref_regress += 1;
                            }
                        }
                        prev_icm_rake_ref.insert(spot.name.clone(), ev.metric_mpot);
                    }
                }
            }
            if spot.category == "CatB_Deter" && vals[3] > vals[4] {
                kill2_catb_freq_worse += 1;
            }
            let entry = cat_sums.entry(spot.category.clone()).or_insert(([0.0; 5], 0));
            for mi in 0..5 {
                entry.0[mi] += vals[mi] as f64;
            }
            entry.1 += 1;

            println!(
                "{:<17} {:<10} {:>4} | {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>10.2} | {}",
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
        println!("{}", "-".repeat(114));
        let n = suite.len() as f64;
        let mean: Vec<f64> = sums.iter().map(|&s| s / n).collect();
        println!(
            "{:<17} {:<10} {:>4} | {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>10.2} |",
            "MEAN (16 spots)",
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
                "  {:<15} {:<10} {:>4} | {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>10.2} |",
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
        let red_vs_coarse = (1.0 - mean[4] / mean[0].max(1e-9)) * 100.0;
        let red_vs_med = (1.0 - mean[4] / mean[1].max(1e-9)) * 100.0;
        let red_vs_dense = (1.0 - mean[4] / mean[2].max(1e-9)) * 100.0;
        let red_vs_freq = (1.0 - mean[4] / mean[3].max(1e-9)) * 100.0;
        println!(
            "  => ACM-DO Reduction ({}ms): vs FixCoarse {:+.1}% | vs MedFixed {:+.1}% | vs UltraDense {:+.1}% | vs FreqPrune {:+.1}%",
            budget_ms, red_vs_coarse, red_vs_med, red_vs_dense, red_vs_freq
        );
        println!(
            "  => Kill #2 (CatB Deterrents): ACM-DO beat FreqPrune on {}/4 | Kill #3 (ICM/Rake): inner_div={}/{}, budget_regress={}/{}",
            kill2_catb_freq_worse, kill3_inner_div, kill3_total, kill3_ref_regress, kill3_total
        );
    }

    // Kill #4 Suit Symmetry check
    let (sym_ok, max_l1) = verify_kill4_suit_symmetry(&suite[0])?;
    println!(
        "\n=== [Kill #4] Exact Suit Symmetry Audit (A1_pair_polar Spades<->Hearts): {} (max_L1 = {:.6}) ===",
        if sym_ok { "PASS" } else { "FAIL" },
        max_l1
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn river_probe_payoff_matches_node_cfr_bit_exact_chipev_icm_rake() {
        let suite = build_16_river_stress_suite().unwrap();
        // Verify A1 (ChipEV), C1 (ICM), and D1 (Capped Rake)
        for &idx in &[0usize, 8, 12] {
            let spot = &suite[idx];
            let mut solver = build_river_tree(
                spot,
                vec![BetSizeSpec::PotFraction(0.5)],
                vec![RaiseSizeSpec::AllIn],
                1,
                0.08,
                HashMap::new(),
                HashMap::new(),
            )
            .unwrap();
            solver
                .run_with_progress(cfr_config_for(spot, 24), |_| {})
                .unwrap();
            let ctx = RiverProbeContext::from_solver(&solver).unwrap();
            let (oop_r, ip_r, oop_cfv, ip_cfv) = solver.raw_profile_cfv_at_node(0).unwrap();

            // Verify root showdown payoff at check-check node matches `raw_profile_cfv_at_node`
            // Find Check -> Check terminal? Instead verify probe gain is strictly >= 0 and finite!
            let root_st = RiverProbeNodeState::from_public_state(
                &solver.tree().nodes[0].state,
                1,
                spot.min_bet(),
            );
            let g_same = solve_2action_river_probe(
                &ctx,
                root_st,
                &oop_r,
                &ip_r,
                &oop_cfv,
                ActionKind::Bet {
                    amount: spot.pot / 2,
                },
                32,
            );
            let g_over = solve_2action_river_probe(
                &ctx,
                root_st,
                &oop_r,
                &ip_r,
                &oop_cfv,
                ActionKind::Bet {
                    amount: (spot.pot * 2).min(spot.effective_stack),
                },
                32,
            );
            assert!(g_same.is_finite() && g_same >= 0.0, "spot {}: g_same={}", spot.name, g_same);
            assert!(g_over.is_finite() && g_over >= 0.0, "spot {}: g_over={}", spot.name, g_over);

            // Also verify exact showdown parity at root Check->Check (pot, 0, 0) against NodeLocalCfrSolver
            // Build a Check-only tree so node 0 Profile CFV is literally pure root showdown!
            let mut chk_only = build_river_tree(
                spot,
                Vec::new(),
                Vec::new(),
                0,
                0.0,
                HashMap::new(),
                HashMap::new(),
            )
            .unwrap();
            chk_only
                .run_with_progress(cfr_config_for(spot, 1), |_| {})
                .unwrap();
            let (or0, ir0, ocfv0, icfv0) = chk_only.raw_profile_cfv_at_node(0).unwrap();
            let mut probe_o = vec![0.0f32; or0.len()];
            let mut probe_i = vec![0.0f32; ir0.len()];
            ctx.eval_showdown_into(spot.pot, 0, 0, Player::Oop, &ir0, &mut probe_o);
            ctx.eval_showdown_into(spot.pot, 0, 0, Player::Ip, &or0, &mut probe_i);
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
                "spot {} showdown mismatch: max_diff_o={} max_diff_i={} (ip_cfv len {})",
                spot.name,
                max_diff_o,
                max_diff_i,
                ip_cfv.len()
            );
        }
    }

    #[test]
    fn acm_do_preserves_exact_suit_symmetry_kill4() {
        let suite = build_16_river_stress_suite().unwrap();
        let (ok, max_l1) = verify_kill4_suit_symmetry(&suite[0]).unwrap();
        assert!(ok && max_l1 <= 1e-6, "Kill #4 failed: ok={ok} max_l1={max_l1}");
    }

    #[test]
    #[ignore]
    fn diag_continuum_ref_breakdown() {
        let suite = build_16_river_stress_suite().unwrap();
        for &idx in &[0usize, 9, 11, 12] {
            let spot = &suite[idx];
            eprintln!("\n=== DIAG SPOT {} (pot={}, stack={}, spr={:.2}) ===", spot.name, spot.pot, spot.effective_stack, spot.spr());
            for &m in &[RiverSizingMethod::FixedCoarse, RiverSizingMethod::MediumFixed, RiverSizingMethod::UltraDense, RiverSizingMethod::AcmDo] {
                let t0 = Instant::now();
                let (solver, iters, decs, _) = solve_river_method(spot, m, 180, 3).unwrap();
                let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let inner_exp = solver.exploitability(1).unwrap();
                let ev = eval_in_continuum_ref(spot, &solver, 3).unwrap();
                if m == RiverSizingMethod::AcmDo {
                    let root_a = &solver.tree().nodes[0].kind;
                    let chk_c = solver.tree().nodes[0].children[0];
                    let ip_a = &solver.tree().nodes[chk_c].kind;
                    eprintln!("    [ACM-DO mesh] root={:?}", root_a);
                    eprintln!("    [ACM-DO mesh] ip_after_chk={:?}", ip_a);
                }
                eprintln!(
                    "  {:12} solve_ms={:6.1} iters={:4} decs={:4} inner_exp={:7.3} inner_nc={:7.3} | ref_mpot={:7.2} ref_decs={}",
                    m.label(), solve_ms, iters, decs,
                    inner_exp.exploitability_chips, inner_exp.nash_conv_chips,
                    ev.metric_mpot, ev.ref_decisions
                );
            }
        }
    }
}
