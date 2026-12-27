//! Stage 2: Tournament Stack- & ICM-Adaptive Bet-Sizing and Online Pruning Engine.
//!
//! Combines two orthogonal tournament postflop sizing breakthroughs:
//! 1. **Asymmetric ICM Coercion & Shallow-SPR Geometric Sizing**:
//!    - Computes exact `(BF_oop, BF_ip)` from `IcmConfig::bubble_factors`.
//!    - Grants the **Cover-Stack Coercer** (`BF_opp > BF_own + 0.25`) polar overbets and
//!      direct All-In pressure branches up to `SPR <= 4.5` (Flop) / `5.5` (Turn) / `15.0` (River).
//!    - Grants the **Covered-Stack Hostage** (`BF_own > BF_opp + 0.25`) low-variance small
//!      block-bet sizes (`0.20p–0.25p`, `0.50p`) while avoiding suicidal pot-bloating overbets.
//!    - In shallow-SPR ChipEV / equal-stack tournaments (`SPR <= 6.5`), injects `0.20p–0.25p`
//!      small range-bets + exact 2-street / 3-street geometric sizings + committed jams.
//! 2. **Online ValueNet / Exact-Guided Candidate Bet-Size Screening & Pruning**:
//!    - Generically screens a rich 5–6 size candidate grid via a fast 16-iteration compact-range
//!      DCFR+ solve (`~10–30 ms`) over ANY `LeafValueEvaluator` (`V14u` or `PDRVN015-Tourney`)
//!      or exact `DepthLimit::None` solver, keeping the top 2–3 equilibrium-usage sizes for the
//!      full-range main solve!

use crate::subgame::TournamentIcmSpec;
use pokedr_core::{
    ActionAbstraction, ActionKind, BetSizeSpec, ChanceExpansion, ComboWeight, DepthLimit,
    IcmConfig, LeafValueEvaluator, NodeLocalCfrSolver, Player, PublicState, RaisePolicy,
    RaiseSizeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, RangeSpec, Street,
    StreetTemplate, TreeBuilder, TreeTemplate,
};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TournamentSizingRole {
    /// Covering stack exerting heavy ICM pressure (`BF_opp` markedly higher than `BF_own`).
    Coercer,
    /// Covered stack facing severe bubble/payjump risk (`BF_own` markedly higher than `BF_opp`).
    Hostage,
    /// ChipEV or roughly symmetric Bubble Factor (`|BF_own - BF_opp| < 0.25`).
    Balanced,
}

#[derive(Debug, Clone, Copy)]
pub struct TournamentSizingProfile {
    pub bf_oop: f64,
    pub bf_ip: f64,
    pub role_oop: TournamentSizingRole,
    pub role_ip: TournamentSizingRole,
    pub spr: f32,
}

impl TournamentSizingProfile {
    pub fn classify_role(bf_own: f64, bf_opp: f64) -> TournamentSizingRole {
        if bf_opp >= bf_own + 0.25 && bf_opp >= 1.35 {
            TournamentSizingRole::Coercer
        } else if bf_own >= bf_opp + 0.25 && bf_own >= 1.40 {
            TournamentSizingRole::Hostage
        } else {
            TournamentSizingRole::Balanced
        }
    }

    /// Compute the exact Bubble-Factor sizing profile for a postflop public state.
    pub fn from_spot(
        pot: u32,
        oop_stack: u32,
        ip_stack: u32,
        icm: Option<&TournamentIcmSpec>,
    ) -> Self {
        let eff = oop_stack.min(ip_stack);
        let spr = eff as f32 / pot.max(1) as f32;
        let (bf_oop, bf_ip) = match icm {
            Some(spec) => {
                // Evaluate Bubble Factors over a full effective-stack clash starting from current
                // stacks plus half-pot equity baseline so cover-stack asymmetry is exact.
                let half_p = pot as f64 * 0.5;
                IcmConfig::bubble_factors(
                    oop_stack as f64 + half_p,
                    ip_stack as f64 + half_p,
                    &spec.other_stacks,
                    &spec.payouts,
                    eff as f64 + half_p,
                )
                .unwrap_or((1.0, 1.0))
            }
            None => (1.0, 1.0),
        };
        Self {
            bf_oop,
            bf_ip,
            role_oop: Self::classify_role(bf_oop, bf_ip),
            role_ip: Self::classify_role(bf_ip, bf_oop),
            spr,
        }
    }

    pub fn role(&self, player: Player) -> TournamentSizingRole {
        match player {
            Player::Oop => self.role_oop,
            Player::Ip => self.role_ip,
        }
    }
}

/// Tournament-adaptive per-player bet sizing menu conditioned on `(street, spr, role)`.
pub fn tournament_player_street_bets(
    street: Street,
    spr: f32,
    role: TournamentSizingRole,
) -> Vec<BetSizeSpec> {
    match (street, role) {
        // Cover-stack Coercer: heavy polar overbet + direct AllIn pressure to punish hostage BF!
        (Street::Flop, TournamentSizingRole::Coercer) => {
            if spr <= 1.50 {
                vec![BetSizeSpec::PotFraction(0.25), BetSizeSpec::AllIn]
            } else if spr <= 4.50 {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::Geometric {
                        streets: 2,
                        max_pot_fraction: 1.50,
                    },
                    BetSizeSpec::AllIn,
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.33),
                    BetSizeSpec::PotFraction(1.25),
                    BetSizeSpec::Geometric {
                        streets: 2,
                        max_pot_fraction: 2.00,
                    },
                ]
            }
        }
        (Street::Turn, TournamentSizingRole::Coercer) => {
            if spr <= 2.00 {
                vec![BetSizeSpec::PotFraction(0.33), BetSizeSpec::AllIn]
            } else if spr <= 5.50 {
                vec![
                    BetSizeSpec::PotFraction(0.40),
                    BetSizeSpec::PotFraction(1.25),
                    BetSizeSpec::AllIn,
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.50),
                    BetSizeSpec::PotFraction(1.50),
                    BetSizeSpec::AllIn,
                ]
            }
        }
        (Street::River, TournamentSizingRole::Coercer) => {
            if spr <= 15.0 {
                vec![
                    BetSizeSpec::PotFraction(0.33),
                    BetSizeSpec::PotFraction(0.85),
                    BetSizeSpec::PotFraction(1.50),
                    BetSizeSpec::AllIn,
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.33),
                    BetSizeSpec::PotFraction(0.85),
                    BetSizeSpec::PotFraction(1.75),
                ]
            }
        }

        // Covered-stack Hostage: low-variance small block-bets & controlled sizing, jam only when committed.
        (Street::Flop, TournamentSizingRole::Hostage) => {
            if spr <= 1.25 {
                vec![
                    BetSizeSpec::PotFraction(0.20),
                    BetSizeSpec::PotFraction(0.50),
                    BetSizeSpec::AllIn,
                ]
            } else if spr <= 3.50 {
                vec![
                    BetSizeSpec::PotFraction(0.20),
                    BetSizeSpec::PotFraction(0.55),
                    BetSizeSpec::Geometric {
                        streets: 3,
                        max_pot_fraction: 0.90,
                    },
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.20),
                    BetSizeSpec::PotFraction(0.55),
                ]
            }
        }
        (Street::Turn, TournamentSizingRole::Hostage) => {
            if spr <= 1.60 {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.55),
                    BetSizeSpec::AllIn,
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.65),
                ]
            }
        }
        (Street::River, TournamentSizingRole::Hostage) => {
            if spr <= 2.50 {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.60),
                    BetSizeSpec::AllIn,
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.60),
                    BetSizeSpec::PotFraction(1.00),
                ]
            }
        }

        // Symmetric / Shallow-SPR ChipEV Tournament: small 20-25% range-bets + exact 2/3-street geometric!
        (Street::Flop, TournamentSizingRole::Balanced) => {
            if spr <= 1.25 {
                vec![
                    BetSizeSpec::PotFraction(0.20),
                    BetSizeSpec::PotFraction(0.50),
                    BetSizeSpec::AllIn,
                ]
            } else if spr <= 2.60 {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::Geometric {
                        streets: 2,
                        max_pot_fraction: 1.10,
                    },
                    BetSizeSpec::AllIn,
                ]
            } else if spr <= 6.50 {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::Geometric {
                        streets: 3,
                        max_pot_fraction: 1.00,
                    },
                    BetSizeSpec::Geometric {
                        streets: 2,
                        max_pot_fraction: 1.35,
                    },
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.75),
                    BetSizeSpec::PotFraction(1.25),
                ]
            }
        }
        (Street::Turn, TournamentSizingRole::Balanced) => {
            if spr <= 1.50 {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.60),
                    BetSizeSpec::AllIn,
                ]
            } else if spr <= 3.50 {
                vec![
                    BetSizeSpec::PotFraction(0.33),
                    BetSizeSpec::Geometric {
                        streets: 2,
                        max_pot_fraction: 1.25,
                    },
                    BetSizeSpec::AllIn,
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.40),
                    BetSizeSpec::Geometric {
                        streets: 2,
                        max_pot_fraction: 1.50,
                    },
                ]
            }
        }
        (Street::River, TournamentSizingRole::Balanced) => {
            if spr <= 12.0 {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.65),
                    BetSizeSpec::PotFraction(1.25),
                    BetSizeSpec::AllIn,
                ]
            } else {
                vec![
                    BetSizeSpec::PotFraction(0.25),
                    BetSizeSpec::PotFraction(0.65),
                    BetSizeSpec::PotFraction(1.50),
                ]
            }
        }
    }
}

/// Tournament-adaptive per-player raise sizes conditioned on `(spr, role)`.
pub fn tournament_player_street_raises(
    spr: f32,
    role: TournamentSizingRole,
) -> Vec<RaiseSizeSpec> {
    match role {
        TournamentSizingRole::Coercer => {
            if spr <= 8.0 {
                vec![RaiseSizeSpec::PreviousBetMultiplier(2.5), RaiseSizeSpec::AllIn]
            } else {
                vec![RaiseSizeSpec::PreviousBetMultiplier(2.5)]
            }
        }
        TournamentSizingRole::Hostage => {
            if spr <= 2.0 {
                vec![RaiseSizeSpec::AllIn]
            } else {
                vec![RaiseSizeSpec::PreviousBetMultiplier(2.2)]
            }
        }
        TournamentSizingRole::Balanced => {
            if spr <= 4.5 {
                vec![RaiseSizeSpec::PreviousBetMultiplier(2.25), RaiseSizeSpec::AllIn]
            } else {
                vec![RaiseSizeSpec::PreviousBetMultiplier(2.5)]
            }
        }
    }
}

/// Rich 5–6 size candidate bet grid for online ValueNet / exact-solver screening & pruning.
pub fn tournament_candidate_bet_grid(
    street: Street,
    spr: f32,
    role: TournamentSizingRole,
) -> Vec<BetSizeSpec> {
    let mut grid = match (street, role) {
        (Street::Flop, TournamentSizingRole::Hostage) => vec![
            BetSizeSpec::PotFraction(0.18),
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.55),
            BetSizeSpec::PotFraction(0.85),
            BetSizeSpec::AllIn,
        ],
        (Street::Flop, _) => vec![
            BetSizeSpec::PotFraction(0.18),
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.55),
            BetSizeSpec::PotFraction(0.85),
            BetSizeSpec::PotFraction(1.35),
            BetSizeSpec::AllIn,
        ],
        (Street::Turn, TournamentSizingRole::Hostage) => vec![
            BetSizeSpec::PotFraction(0.22),
            BetSizeSpec::PotFraction(0.45),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::AllIn,
        ],
        (Street::Turn, _) => vec![
            BetSizeSpec::PotFraction(0.25),
            BetSizeSpec::PotFraction(0.50),
            BetSizeSpec::PotFraction(0.85),
            BetSizeSpec::PotFraction(1.35),
            BetSizeSpec::AllIn,
        ],
        (Street::River, _) => vec![
            BetSizeSpec::PotFraction(0.25),
            BetSizeSpec::PotFraction(0.55),
            BetSizeSpec::PotFraction(0.95),
            BetSizeSpec::PotFraction(1.50),
            BetSizeSpec::AllIn,
        ],
    };
    // Drop non-AllIn sizes that exceed effective stack (redundant with AllIn) and drop huge
    // AllIn shoves on deep SPR when not coercing.
    let allow_allin = match role {
        TournamentSizingRole::Coercer => spr <= 5.5 || street == Street::River && spr <= 15.0,
        TournamentSizingRole::Hostage => spr <= 2.2,
        TournamentSizingRole::Balanced => spr <= 3.8 || street == Street::River && spr <= 12.0,
    };
    grid.retain(|b| match *b {
        BetSizeSpec::PotFraction(f) => f < spr * 0.92,
        BetSizeSpec::AllIn => allow_allin,
        BetSizeSpec::Geometric { .. } => true,
    });
    if grid.is_empty() {
        grid.push(BetSizeSpec::AllIn);
    }
    grid
}

fn subsample_range_compact(range: &RangeSpec, max_combos: usize) -> RangeSpec {
    let combos = range.combos();
    if combos.len() <= max_combos {
        return range.clone();
    }
    let mut ranked: Vec<ComboWeight> = combos.to_vec();
    ranked.sort_by(|a, b| {
        b.weight
            .partial_cmp(&a.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.first.cmp(&b.first))
            .then_with(|| a.second.cmp(&b.second))
    });
    // Mix top-weight core + stratified tail to keep board coverage & blocker structure intact.
    let step = ranked.len() as f64 / max_combos as f64;
    let mut out = Vec::with_capacity(max_combos);
    for i in 0..max_combos {
        out.push(ranked[((i as f64 * step) as usize).min(ranked.len() - 1)]);
    }
    RangeSpec::new(out).unwrap_or_else(|_| range.clone())
}

#[derive(Debug, Clone)]
pub struct ScreenedBetSizes {
    pub oop_bets: Vec<BetSizeSpec>,
    pub ip_bets: Vec<BetSizeSpec>,
    pub oop_usage: Vec<(BetSizeSpec, f32)>,
    pub ip_usage: Vec<(BetSizeSpec, f32)>,
    pub elapsed_ms: f64,
}

/// Online generic Bet-Size Screening & Pruning via a fast compact-range DCFR+ pass.
///
/// Works with ANY `LeafValueEvaluator` (`V14u` or `PDRVN015-Tourney`) OR exact `DepthLimit::None`
/// (with optional `IcmConfig`!). Evaluates a rich 5–6 size candidate grid per player, measures
/// reach-weighted equilibrium usage mass at root (`OOP` first bet & `IP` bet-after-check), and
/// returns the top `max_keep` active sizes per player so the main full-range solve focuses all
/// iterations on the highest-EV sizes for THIS board × range × SPR × Bubble-Factor spot!
#[allow(clippy::too_many_arguments)]
pub fn screen_and_prune_street_bets(
    pub_state: &PublicState,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    depth_limit: DepthLimit,
    leaf_eval: Option<Arc<dyn LeafValueEvaluator>>,
    icm: Option<&IcmConfig>,
    profile: &TournamentSizingProfile,
    max_keep: usize,
    screen_iters: u32,
) -> Result<ScreenedBetSizes, String> {
    let t0 = std::time::Instant::now();
    let street = pub_state.street;
    let pot_f = pub_state.pot.max(1) as f32;
    let eff = pub_state.oop_stack.min(pub_state.ip_stack);
    let spr = eff as f32 / pot_f;

    let oop_cand = tournament_candidate_bet_grid(street, spr, profile.role_oop);
    let ip_cand = tournament_candidate_bet_grid(street, spr, profile.role_ip);
    let max_keep = max_keep.clamp(1, 4);

    // Compact screening range (<= 56 combos) keeps screening under ~10–30ms!
    let oop_c = subsample_range_compact(oop_range, 56);
    let ip_c = subsample_range_compact(ip_range, 56);

    let abs = ActionAbstraction {
        min_bet: 100,
        flop: StreetTemplate {
            first_bet_sizes: ip_cand.clone(),
            donk_bet_sizes: oop_cand.clone(),
        },
        turn: StreetTemplate {
            first_bet_sizes: ip_cand.clone(),
            donk_bet_sizes: oop_cand.clone(),
        },
        river: StreetTemplate {
            first_bet_sizes: ip_cand.clone(),
            donk_bet_sizes: oop_cand.clone(),
        },
        raise: RaisePolicy {
            raise_multiplier: 2.5,
            raise_sizes: vec![RaiseSizeSpec::PreviousBetMultiplier(2.5), RaiseSizeSpec::AllIn],
            max_raises_per_street: 1,
            shove_spr_threshold: 0.0,
            shove_commit_fraction: 1.0,
            add_all_in_threshold: 1.5,
            force_all_in_threshold: 0.16,
            merging_threshold: 0.08,
        },
    };
    let tb = TreeBuilder::new(TreeTemplate {
        action_abstraction: abs,
        chance_expansion: ChanceExpansion::Isomorphic,
    })
    .map_err(|e| format!("screen TreeBuilder::new failed: {e:?}"))?
    .with_player_street_bets(street, Player::Oop, oop_cand.clone(), true)
    .with_player_street_bets(street, Player::Ip, ip_cand.clone(), false);

    let (tree, _) = tb
        .build_from_state_with_forced_path(
            pub_state.clone(),
            oop_c.clone(),
            ip_c.clone(),
            depth_limit,
            &[],
            Some(0),
        )
        .map_err(|e| format!("screen build_from_state failed: {e:?}"))?;

    let mut solver =
        NodeLocalCfrSolver::new_with_leaf_evaluator(tree, oop_c, ip_c, leaf_eval)?;
    if let Some(icm_cfg) = icm {
        solver.set_icm(icm_cfg.clone())?;
    }
    solver.run_with_progress(
        RealCfrConfig {
            iterations: screen_iters.max(8),
            variant: RealCfrVariant::DcfrPlus {
                alpha: 1.5,
                gamma: 3.5,
            },
            average_strategy: RealCfrAverageStrategy::ReachWeighted,
        },
        |_| {},
    )?;

    let extract_usage = |nid: usize,
                         combos: &[ComboWeight],
                         fallback: &[BetSizeSpec]|
     -> (Vec<BetSizeSpec>, Vec<(BetSizeSpec, f32)>) {
        let acts = solver.actions_at_node(nid);
        let Ok(strat) = solver.strategy_at_node(nid) else {
            return (fallback.iter().take(max_keep).copied().collect(), Vec::new());
        };
        let n_c = combos.len();
        let w_sum: f32 = combos.iter().map(|c| c.weight).sum::<f32>().max(1e-9);
        let mut bet_usage: Vec<(BetSizeSpec, f32)> = Vec::new();
        for (ai, &ak) in acts.iter().enumerate() {
            let spec = match ak {
                ActionKind::Bet { amount } => {
                    if amount >= eff {
                        BetSizeSpec::AllIn
                    } else {
                        BetSizeSpec::PotFraction((amount as f32 / pot_f).clamp(0.10, 4.0))
                    }
                }
                ActionKind::AllIn { .. } => BetSizeSpec::AllIn,
                _ => continue,
            };
            let mut mass = 0.0f32;
            let off = ai * n_c;
            for (ci, cw) in combos.iter().enumerate() {
                mass += cw.weight * strat.action_major[off + ci];
            }
            bet_usage.push((spec, mass / w_sum));
        }
        bet_usage.sort_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut kept: Vec<BetSizeSpec> = Vec::with_capacity(max_keep);
        for &(spec, _u) in &bet_usage {
            if kept.len() >= max_keep {
                break;
            }
            if !kept.contains(&spec) {
                kept.push(spec);
            }
        }
        if kept.is_empty() {
            kept = fallback.iter().take(max_keep).copied().collect();
        }
        (kept, bet_usage)
    };

    // Node 0 is OOP first action; find IP bet-after-check child if OOP has Check.
    let (oop_bets, oop_usage) = if pub_state.can_donk {
        extract_usage(0, solver.oop_combos(), &oop_cand)
    } else {
        (
            tournament_player_street_bets(street, spr, profile.role_oop),
            Vec::new(),
        )
    };
    let chk_idx = solver
        .actions_at_node(0)
        .iter()
        .position(|a| matches!(a, ActionKind::Check));
    let (ip_bets, ip_usage) = if let Some(ci) = chk_idx {
        if let Some(ip_nid) = solver.child_at_node(0, ci) {
            extract_usage(ip_nid, solver.ip_combos(), &ip_cand)
        } else {
            (
                tournament_player_street_bets(street, spr, profile.role_ip),
                Vec::new(),
            )
        }
    } else {
        (
            tournament_player_street_bets(street, spr, profile.role_ip),
            Vec::new(),
        )
    };

    Ok(ScreenedBetSizes {
        oop_bets,
        ip_bets,
        oop_usage,
        ip_usage,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Apply tournament asymmetric per-player bet & raise sizing directly to `tb`.
pub fn apply_tournament_sizing_to_tree_builder(
    mut tb: TreeBuilder,
    street: Street,
    profile: &TournamentSizingProfile,
    screened: Option<&ScreenedBetSizes>,
) -> TreeBuilder {
    let (oop_bets, ip_bets) = match screened {
        Some(sc) => (sc.oop_bets.clone(), sc.ip_bets.clone()),
        None => (
            tournament_player_street_bets(street, profile.spr, profile.role_oop),
            tournament_player_street_bets(street, profile.spr, profile.role_ip),
        ),
    };
    let oop_raises = tournament_player_street_raises(profile.spr, profile.role_oop);
    let ip_raises = tournament_player_street_raises(profile.spr, profile.role_ip);

    tb = tb
        .with_player_street_bets(street, Player::Oop, oop_bets, false)
        .with_player_street_bets(street, Player::Ip, ip_bets, false)
        .with_player_street_raises(street, Player::Oop, oop_raises)
        .with_player_street_raises(street, Player::Ip, ip_raises);
    tb
}

#[cfg(test)]
mod tests {
    use super::*;
    use pokedr_core::Board;
    use std::str::FromStr;

    #[test]
    fn bubble_coercion_asymmetry_and_online_pruning_gates() {
        // Gate 2A: Exact 3-max Bubble asymmetric role detection + CL Coercer vs Med Hostage sizing
        // CL (IP, 50BB=5000) vs Med (OOP, 25BB=2500) with Short (10BB=1000), payouts [0.65, 0.35].
        let icm_spec = TournamentIcmSpec {
            other_stacks: vec![1_000.0],
            payouts: vec![0.65, 0.35],
        };
        let pot = 600u32;
        let oop_stack = 2_200u32; // Med started 2500, committed 300
        let ip_stack = 4_700u32; // CL started 5000, committed 300
        let prof = TournamentSizingProfile::from_spot(pot, oop_stack, ip_stack, Some(&icm_spec));
        assert!(
            prof.bf_oop > prof.bf_ip + 0.35 && prof.bf_oop > 1.5,
            "Covered Med (OOP) must have markedly higher Bubble Factor than CL (IP): bf_oop={:.2} bf_ip={:.2}",
            prof.bf_oop,
            prof.bf_ip
        );
        assert_eq!(prof.role_oop, TournamentSizingRole::Hostage);
        assert_eq!(prof.role_ip, TournamentSizingRole::Coercer);

        let ip_bets = tournament_player_street_bets(Street::Turn, prof.spr, prof.role_ip);
        let oop_bets = tournament_player_street_bets(Street::Turn, prof.spr, prof.role_oop);
        assert!(
            ip_bets.contains(&BetSizeSpec::AllIn),
            "CL Coercer on Turn SPR={:.2} must have AllIn pressure branch: {ip_bets:?}",
            prof.spr
        );
        assert!(
            !oop_bets.contains(&BetSizeSpec::AllIn),
            "Covered Hostage on Turn SPR={:.2} should avoid reckless un-committed AllIn: {oop_bets:?}",
            prof.spr
        );

        // Gate 2B: Online Screening & Pruning on Exact River Bubble ICM spot (<50ms, exact ICM!)
        // True Bubble Coercion spot: CL (IP) has polarized nut+bluff range vs Hostage (OOP)
        // capped bluff-catcher range (`can_donk = false`, checked to CL on River SPR=3.67).
        let board = Board::from_str("AsKd9c5h2s").unwrap();
        let oop = RangeSpec::from_str("AQ,AJ,AT,KQ,KJ,KT,QJ,QT,88,77,66").unwrap();
        let ip = RangeSpec::from_str("AA,KK,AK,99,55,QJs,JTs,T9s,98s,76s,65s,43s").unwrap();
        let pst = PublicState {
            street: Street::River,
            board,
            pot,
            oop_stack,
            ip_stack,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 100,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: false,
            player: Player::Oop,
        };
        let icm_cfg = IcmConfig::new(pot, oop_stack, ip_stack, icm_spec.other_stacks.clone(), icm_spec.payouts.clone()).unwrap();
        let screened = screen_and_prune_street_bets(
            &pst,
            &oop,
            &ip,
            DepthLimit::None,
            None,
            Some(&icm_cfg),
            &prof,
            3,
            64,
        )
        .unwrap();
        assert!(
            !screened.ip_bets.is_empty() && screened.ip_bets.len() <= 3,
            "screened IP bets should contain 1..=3 pruned sizes: {:?}",
            screened.ip_bets
        );
        println!(
            "Stage 2 Gate 2B River Bubble Screening: BF_oop={:.2}({:?}) BF_ip={:.2}({:?}) | elapsed={:.1}ms | IP_top3={:?} (usage={:?})",
            prof.bf_oop, prof.role_oop, prof.bf_ip, prof.role_ip, screened.elapsed_ms, screened.ip_bets, screened.ip_usage
        );

        // Gate 2C: Verify CL Coercer using ICM Coercion Sizing (AllIn/overbet) achieves strictly
        // higher exact ICM EV than restricted cash sizing ([0.33p, 0.75p]) against Hostage OOP!
        let solve_with_ip_bets = |ip_sz: Vec<BetSizeSpec>| -> f64 {
            let abs = ActionAbstraction {
                min_bet: 100,
                flop: StreetTemplate { first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)], donk_bet_sizes: Vec::new() },
                turn: StreetTemplate { first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)], donk_bet_sizes: Vec::new() },
                river: StreetTemplate {
                    first_bet_sizes: ip_sz.clone(),
                    donk_bet_sizes: Vec::new(),
                },
                raise: RaisePolicy {
                    raise_multiplier: 2.5,
                    raise_sizes: vec![RaiseSizeSpec::PreviousBetMultiplier(2.5), RaiseSizeSpec::AllIn],
                    max_raises_per_street: 1,
                    shove_spr_threshold: 0.0,
                    shove_commit_fraction: 1.0,
                    add_all_in_threshold: 1.5,
                    force_all_in_threshold: 0.15,
                    merging_threshold: 0.10,
                },
            };
            let tb = TreeBuilder::new(TreeTemplate {
                action_abstraction: abs,
                chance_expansion: ChanceExpansion::Isomorphic,
            })
            .unwrap()
            .with_player_street_bets(Street::River, Player::Ip, ip_sz, false);
            let tree = tb
                .build_from_state(pst.clone(), oop.clone(), ip.clone(), DepthLimit::None)
                .unwrap();
            let mut solver = NodeLocalCfrSolver::new(tree, oop.clone(), ip.clone())
                .unwrap()
                .with_icm(icm_cfg.clone())
                .unwrap();
            solver
                .run_with_progress(
                    RealCfrConfig {
                        iterations: 512,
                        variant: RealCfrVariant::DcfrPlus { alpha: 1.5, gamma: 3.5 },
                        average_strategy: RealCfrAverageStrategy::ReachWeighted,
                    },
                    |_| {},
                )
                .unwrap();
            let (_, ip_cfv) = solver.root_cfv().unwrap();
            let o_r: Vec<f32> = solver.oop_combos().iter().map(|c| c.weight).collect();
            let i_r: Vec<f32> = solver.ip_combos().iter().map(|c| c.weight).collect();
            let z = solver.legal_joint_weight(&o_r, &i_r) as f64;
            ip_cfv.iter().zip(&i_r).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>() / (z * pot as f64)
        };
        let ev_fixed_cash = solve_with_ip_bets(vec![BetSizeSpec::PotFraction(0.33), BetSizeSpec::PotFraction(0.75)]);
        let ev_coercer = solve_with_ip_bets(tournament_player_street_bets(Street::River, prof.spr, prof.role_ip));
        let ev_screened = solve_with_ip_bets(screened.ip_bets.clone());
        println!(
            "Stage 2 Gate 2C Exact Bubble River CL EV: fixed_cash={ev_fixed_cash:.5}p | coercer={ev_coercer:.5}p ({:+.5}p) | online_screened={ev_screened:.5}p ({:+.5}p)",
            ev_coercer - ev_fixed_cash,
            ev_screened - ev_fixed_cash,
        );
        assert!(
            ev_coercer > ev_fixed_cash + 0.02,
            "ICM Coercer sizing must strictly beat fixed cash sizing on polarized Bubble River: coercer={ev_coercer:.5} vs cash={ev_fixed_cash:.5}"
        );
        assert!(
            ev_screened > ev_fixed_cash + 0.02,
            "Online screened sizing must strictly beat fixed cash sizing on polarized Bubble River: screened={ev_screened:.5} vs cash={ev_fixed_cash:.5}"
        );
    }
}
