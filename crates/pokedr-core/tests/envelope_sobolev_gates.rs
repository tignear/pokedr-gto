use pokedr_core::{
    ActionAbstraction, ActionKind, BetSizeSpec, Board, ChanceExpansion, DepthLimit,
    DownstreamRaiseSensitivity, NodeLocalCfrSolver, Player, PublicState, RaisePolicy,
    RaiseSizeSpec, RangeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant,
    SafeSubgameConstraint, Street, StreetTemplate, TreeBuilder, TreeTemplate,
};
use std::str::FromStr;
use std::time::Instant;

fn cfr_config(iterations: u32) -> RealCfrConfig {
    RealCfrConfig {
        iterations,
        variant: RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 3.5,
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    }
}

fn threshold_free_raise_policy(raise_sizes: Vec<RaiseSizeSpec>, max_raises: u8) -> RaisePolicy {
    RaisePolicy {
        raise_multiplier: 2.5,
        raise_sizes,
        max_raises_per_street: max_raises,
        shove_spr_threshold: 0.0,
        shove_commit_fraction: 1.0,
        add_all_in_threshold: 0.0,
        force_all_in_threshold: 0.0,
        merging_threshold: 0.0,
    }
}

#[derive(Clone, Copy)]
enum RiverSpotMode {
    OopRoot,
    IpAfterCheck,
    OopFacingBetRaise,
    IpFacingBetRaise,
    BoundedIpConstrained { min_enter: f32 },
    BoundedOopConstrained { min_enter: f32 },
    MaxmarginIpConstrained,
    MaxmarginOopConstrained,
}

struct RiverSpotSpec {
    name: &'static str,
    board: &'static str,
    spr: f32,
    oop_range: &'static str,
    ip_range: &'static str,
    target_bet_frac: f32,
    other_bet_frac: Option<f32>,
    mode: RiverSpotMode,
}

fn make_alt_values_from_baseline(
    board: &Board,
    pot: u32,
    stack: u32,
    oop: &RangeSpec,
    ip: &RangeSpec,
    constrained: Player,
    shift_pot_frac: f32,
) -> Vec<f32> {
    let state = PublicState {
        street: Street::River,
        board: board.clone(),
        pot,
        oop_stack: stack,
        ip_stack: stack,
        oop_street_commit: 0,
        ip_street_commit: 0,
        last_raise_size: 0,
        raises_this_street: 0,
        checks_this_street: 0,
        can_donk: true,
        player: Player::Oop,
    };
    let template = TreeTemplate {
        action_abstraction: ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                donk_bet_sizes: vec![],
            },
            turn: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                donk_bet_sizes: vec![],
            },
            river: StreetTemplate {
                first_bet_sizes: vec![BetSizeSpec::PotFraction(0.66), BetSizeSpec::AllIn],
                donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.66), BetSizeSpec::AllIn],
            },
            raise: threshold_free_raise_policy(vec![RaiseSizeSpec::AllIn], 2),
        },
        chance_expansion: ChanceExpansion::Enumerate,
    };
    let tree = TreeBuilder::new(template)
        .unwrap()
        .build_from_state(state, oop.clone(), ip.clone(), DepthLimit::None)
        .unwrap();
    let mut base_solver = NodeLocalCfrSolver::new(tree, oop.clone(), ip.clone()).unwrap();
    base_solver.run_with_progress(cfr_config(800), |_| {}).unwrap();
    let (oop_cfv, ip_cfv) = base_solver.root_cfv().unwrap();
    let raw = match constrained {
        Player::Oop => oop_cfv,
        Player::Ip => ip_cfv,
    };
    let base_oop: Vec<f32> = base_solver.oop_combos().iter().map(|c| c.weight).collect();
    let base_ip: Vec<f32> = base_solver.ip_combos().iter().map(|c| c.weight).collect();
    let (vil_combos, hero_combos, hero_reach) = match constrained {
        Player::Oop => (base_solver.oop_combos(), base_solver.ip_combos(), &base_ip),
        Player::Ip => (base_solver.ip_combos(), base_solver.oop_combos(), &base_oop),
    };
    let mut shifted = Vec::with_capacity(raw.len());
    for (j, &v) in raw.iter().enumerate() {
        let vc = vil_combos[j];
        let mut compat = 0.0f32;
        for (i, hc) in hero_combos.iter().enumerate() {
            if hc.first != vc.first
                && hc.first != vc.second
                && hc.second != vc.first
                && hc.second != vc.second
            {
                compat += hero_reach[i];
            }
        }
        shifted.push(v + shift_pot_frac * (pot as f32) * compat);
    }
    shifted
}

/// Build and solve one River spot for a given `target_frac` (in root pot units) and return
/// `(saddle_actor_ev_in_pot_units, exp_pct_pot, exact_env_d_actor_dlog1p_b)`.
fn solve_river_spot_at(
    spec: &RiverSpotSpec,
    target_frac: f32,
    alt_values: Option<&[f32]>,
    iters: u32,
) -> (f64, f64, f64) {
    let board = Board::from_str(spec.board).unwrap();
    let oop = RangeSpec::from_str(spec.oop_range).unwrap();
    let ip = RangeSpec::from_str(spec.ip_range).unwrap();
    let pot: u32 = 10_000;
    let stack: u32 = ((pot as f32) * spec.spr).round() as u32;
    let min_bet: u32 = 100;

    // Thick fixed street-pot-anchored raise grid so Villain's interior raises do not move with b.
    let fixed_raises = vec![
        RaiseSizeSpec::StreetPotFraction(1.25),
        RaiseSizeSpec::StreetPotFraction(2.50),
        RaiseSizeSpec::StreetPotFraction(5.00),
        RaiseSizeSpec::AllIn,
    ];

    let mut target_sizes = vec![BetSizeSpec::PotFraction(target_frac)];
    if let Some(other) = spec.other_bet_frac {
        target_sizes.push(BetSizeSpec::PotFraction(other));
    }
    target_sizes.push(BetSizeSpec::AllIn);

    let (root_state, template, forced_path, target_action_chips, actor_expected) = match spec.mode {
        RiverSpotMode::OopRoot
        | RiverSpotMode::BoundedIpConstrained { .. }
        | RiverSpotMode::MaxmarginIpConstrained => {
            let state = PublicState {
                street: Street::River,
                board: board.clone(),
                pot,
                oop_stack: stack,
                ip_stack: stack,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            };
            let tpl = TreeTemplate {
                action_abstraction: ActionAbstraction {
                    min_bet,
                    flop: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    turn: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    river: StreetTemplate {
                        // IP after OOP checks uses first_bet_sizes (fixed!)
                        first_bet_sizes: vec![
                            BetSizeSpec::PotFraction(0.50),
                            BetSizeSpec::PotFraction(1.10),
                            BetSizeSpec::AllIn,
                        ],
                        // OOP root uses donk_bet_sizes (only target_frac moves!)
                        donk_bet_sizes: target_sizes,
                    },
                    raise: threshold_free_raise_policy(fixed_raises, 2),
                },
                chance_expansion: ChanceExpansion::Enumerate,
            };
            let chips = ((pot as f32) * target_frac).round() as u32;
            (state, tpl, Vec::new(), chips, Player::Oop)
        }
        RiverSpotMode::IpAfterCheck => {
            let state = PublicState {
                street: Street::River,
                board: board.clone(),
                pot,
                oop_stack: stack,
                ip_stack: stack,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: true,
                player: Player::Oop,
            };
            let tpl = TreeTemplate {
                action_abstraction: ActionAbstraction {
                    min_bet,
                    flop: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    turn: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    river: StreetTemplate {
                        // IP after OOP checks uses first_bet_sizes (only target_frac moves!)
                        first_bet_sizes: target_sizes,
                        // OOP root uses donk_bet_sizes (fixed!)
                        donk_bet_sizes: vec![
                            BetSizeSpec::PotFraction(0.40),
                            BetSizeSpec::PotFraction(1.00),
                            BetSizeSpec::AllIn,
                        ],
                    },
                    raise: threshold_free_raise_policy(fixed_raises, 2),
                },
                chance_expansion: ChanceExpansion::Enumerate,
            };
            let chips = ((pot as f32) * target_frac).round() as u32;
            (state, tpl, vec![ActionKind::Check], chips, Player::Ip)
        }
        RiverSpotMode::BoundedOopConstrained { .. } | RiverSpotMode::MaxmarginOopConstrained => {
            // IP acting at root after OOP checked (standard IP safe-resolving subgame root).
            let state = PublicState {
                street: Street::River,
                board: board.clone(),
                pot,
                oop_stack: stack,
                ip_stack: stack,
                oop_street_commit: 0,
                ip_street_commit: 0,
                last_raise_size: 0,
                raises_this_street: 0,
                checks_this_street: 1,
                can_donk: false,
                player: Player::Ip,
            };
            let tpl = TreeTemplate {
                action_abstraction: ActionAbstraction {
                    min_bet,
                    flop: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    turn: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    river: StreetTemplate {
                        first_bet_sizes: target_sizes,
                        donk_bet_sizes: vec![],
                    },
                    raise: threshold_free_raise_policy(fixed_raises, 2),
                },
                chance_expansion: ChanceExpansion::Enumerate,
            };
            let chips = ((pot as f32) * target_frac).round() as u32;
            (state, tpl, Vec::new(), chips, Player::Ip)
        }
        RiverSpotMode::OopFacingBetRaise => {
            let ip_bet = 5_000u32;
            let state = PublicState {
                street: Street::River,
                board: board.clone(),
                pot: pot + ip_bet,
                oop_stack: stack,
                ip_stack: stack - ip_bet,
                oop_street_commit: 0,
                ip_street_commit: ip_bet,
                last_raise_size: ip_bet,
                raises_this_street: 0,
                checks_this_street: 1,
                can_donk: false,
                player: Player::Oop,
            };
            let raise_to = (((pot + ip_bet) as f32) * target_frac).round() as u32;
            let tpl = TreeTemplate {
                action_abstraction: ActionAbstraction {
                    min_bet,
                    flop: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    turn: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    river: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    raise: threshold_free_raise_policy(
                        vec![RaiseSizeSpec::StreetPotFraction(6.50), RaiseSizeSpec::AllIn],
                        2,
                    ),
                },
                chance_expansion: ChanceExpansion::Enumerate,
            };
            (
                state,
                tpl,
                vec![ActionKind::Raise { to: raise_to }],
                raise_to,
                Player::Oop,
            )
        }
        RiverSpotMode::IpFacingBetRaise => {
            let oop_bet = 5_000u32;
            let state = PublicState {
                street: Street::River,
                board: board.clone(),
                pot: pot + oop_bet,
                oop_stack: stack - oop_bet,
                ip_stack: stack,
                oop_street_commit: oop_bet,
                ip_street_commit: 0,
                last_raise_size: oop_bet,
                raises_this_street: 0,
                checks_this_street: 0,
                can_donk: false,
                player: Player::Ip,
            };
            let raise_to = (((pot + oop_bet) as f32) * target_frac).round() as u32;
            let tpl = TreeTemplate {
                action_abstraction: ActionAbstraction {
                    min_bet,
                    flop: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    turn: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    river: StreetTemplate {
                        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                        donk_bet_sizes: vec![],
                    },
                    raise: threshold_free_raise_policy(
                        vec![RaiseSizeSpec::StreetPotFraction(6.50), RaiseSizeSpec::AllIn],
                        2,
                    ),
                },
                chance_expansion: ChanceExpansion::Enumerate,
            };
            (
                state,
                tpl,
                vec![ActionKind::Raise { to: raise_to }],
                raise_to,
                Player::Ip,
            )
        }
    };

    let root_pot_u32 = root_state.pot;
    let (tree, path_nodes) = TreeBuilder::new(template)
        .unwrap()
        .build_from_state_with_forced_path(
            root_state,
            oop.clone(),
            ip.clone(),
            DepthLimit::None,
            &forced_path,
            None,
        )
        .unwrap();

    let target_public_node = match spec.mode {
        RiverSpotMode::IpAfterCheck => *path_nodes
            .get(1)
            .expect("check child decision node must exist"),
        _ => 0usize,
    };

    let mut solver = NodeLocalCfrSolver::new(tree, oop, ip).unwrap();
    match spec.mode {
        RiverSpotMode::BoundedIpConstrained { min_enter } => {
            solver
                .set_bounded_safe_subgame_constraint(
                    SafeSubgameConstraint {
                        constrained_player: Player::Ip,
                        alt_values: alt_values.unwrap().to_vec(),
                    },
                    min_enter,
                )
                .unwrap();
        }
        RiverSpotMode::BoundedOopConstrained { min_enter } => {
            solver
                .set_bounded_safe_subgame_constraint(
                    SafeSubgameConstraint {
                        constrained_player: Player::Oop,
                        alt_values: alt_values.unwrap().to_vec(),
                    },
                    min_enter,
                )
                .unwrap();
        }
        RiverSpotMode::MaxmarginIpConstrained => {
            solver
                .set_maxmargin_safe_subgame_constraint(SafeSubgameConstraint {
                    constrained_player: Player::Ip,
                    alt_values: alt_values.unwrap().to_vec(),
                })
                .unwrap();
        }
        RiverSpotMode::MaxmarginOopConstrained => {
            solver
                .set_maxmargin_safe_subgame_constraint(SafeSubgameConstraint {
                    constrained_player: Player::Oop,
                    alt_values: alt_values.unwrap().to_vec(),
                })
                .unwrap();
        }
        _ => {}
    }

    solver.run_with_progress(cfr_config(iters), |_| {}).unwrap();
    let exp = solver.exploitability(1).unwrap();
    let exp_pct_pot = 100.0 * (exp.exploitability_bb_per_100 as f64) / (root_pot_u32 as f64);

    // Saddle-point actor value in pot units (for Gadget games, Hero maximizes -profile_vil_value).
    let actor_saddle_ev_pot = match spec.mode {
        RiverSpotMode::BoundedIpConstrained { .. } | RiverSpotMode::MaxmarginIpConstrained => {
            -(exp.profile_ip_value as f64) / (root_pot_u32 as f64)
        }
        RiverSpotMode::BoundedOopConstrained { .. } | RiverSpotMode::MaxmarginOopConstrained => {
            -(exp.profile_oop_value as f64) / (root_pot_u32 as f64)
        }
        _ => match actor_expected {
            Player::Oop => (exp.profile_oop_value as f64) / (root_pot_u32 as f64),
            Player::Ip => (exp.profile_ip_value as f64) / (root_pot_u32 as f64),
        },
    };

    let grads = solver
        .bet_envelope_gradients_at_node(
            target_public_node,
            DownstreamRaiseSensitivity::FixedGrid { min_bet },
        )
        .unwrap();
    let grad = grads
        .iter()
        .find(|g| match g.action {
            ActionKind::Bet { amount } => amount == target_action_chips,
            ActionKind::Raise { to } => to == target_action_chips,
            _ => false,
        })
        .unwrap_or_else(|| {
            panic!(
                "spot {}: target action {} not found in {:?}",
                spec.name, target_action_chips, grads
            )
        });
    assert_eq!(grad.actor, actor_expected);
    (actor_saddle_ev_pot, exp_pct_pot, grad.d_actor_ev_dlog1p_b)
}

#[test]
fn gate_4a1_river_envelope_exactness_20_spots() {
    let srp_oop = "AA:0.3,KK:0.4,QQ:0.6,JJ,TT,99,88,77,66,55,AK,AQ,AJ,AT,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,76s,65s,A5s,A4s,A3s,A2s,K9s,Q9s";
    let srp_ip = "AA,KK,QQ,JJ,TT,99,88,77,66,AK,AQ,AJ,AT,A9s,A8s,A7s,A5s,A4s,KQ,KJ,KT,QJ,QT,JT,T9s,98s,87s,76s,65s,54s";
    let tbp_oop = "AA,KK,QQ,JJ,TT,99,AK,AQ,AJs,ATs,A5s,A4s,KQs,KJs,QJs,JTs,T9s,98s,87s";
    let tbp_ip = "KK:0.4,QQ,JJ,TT,99,88,77,AQ,AJ,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,76s,A5s";
    let polar_oop = "AA,KK,QQ,AK,88,77,66,A5s,A4s,A3s,A2s,76s,65s,54s,43s";
    let bluffcatch_ip = "JJ,TT,99,88,AQ,AJ,KQ,KJ,QJs,JTs,T9s,98s";

    // All 20 spots target genuinely active bet/raise branches (no 0%-frequency unused actions),
    // spanning SRP/3BP, SPR 0.5..15.0, OOP root, IP after check, Facing-Bet raises, and
    // Bounded / Maxmargin Safe Re-Solving Gadgets on both OOP and IP constrained sides.
    let spots = vec![
        // --- 6 OOP Root Opening Spots (SRP/3BP, SPR 0.6..15.0) ---
        RiverSpotSpec {
            name: "01_oop_srp_dry_spr2.0",
            board: "Kd8c3s4h2d",
            spr: 2.0,
            oop_range: srp_oop,
            ip_range: srp_ip,
            target_bet_frac: 0.42,
            other_bet_frac: Some(1.05),
            mode: RiverSpotMode::OopRoot,
        },
        RiverSpotSpec {
            name: "02_oop_3bp_flush_spr3.5",
            board: "KsQs8s3c5s",
            spr: 3.5,
            oop_range: tbp_oop,
            ip_range: tbp_ip,
            target_bet_frac: 0.85,
            other_bet_frac: Some(0.30),
            mode: RiverSpotMode::OopRoot,
        },
        RiverSpotSpec {
            name: "03_oop_polar_deep_spr12.0",
            board: "Ah9c4d2sJc",
            spr: 12.0,
            oop_range: polar_oop,
            ip_range: bluffcatch_ip,
            target_bet_frac: 0.72,
            other_bet_frac: Some(3.20),
            mode: RiverSpotMode::OopRoot,
        },
        RiverSpotSpec {
            name: "04_oop_paired_short_spr0.6",
            board: "QhQc7d4s2c",
            spr: 0.6,
            oop_range: tbp_oop,
            ip_range: tbp_ip,
            target_bet_frac: 0.28,
            other_bet_frac: None,
            mode: RiverSpotMode::OopRoot,
        },
        RiverSpotSpec {
            name: "05_oop_straight_spr6.0",
            board: "Tc9d8h5s2c",
            spr: 6.0,
            oop_range: srp_oop,
            ip_range: srp_ip,
            target_bet_frac: 0.42,
            other_bet_frac: Some(1.85),
            mode: RiverSpotMode::OopRoot,
        },
        RiverSpotSpec {
            name: "06_oop_3bp_deep_spr15.0",
            board: "AsKd7h4c3d",
            spr: 15.0,
            oop_range: polar_oop,
            ip_range: bluffcatch_ip,
            target_bet_frac: 0.90,
            other_bet_frac: None,
            mode: RiverSpotMode::OopRoot,
        },
        // --- 4 IP Bet-After-Check Spots ---
        RiverSpotSpec {
            name: "07_ip_srp_dry_spr2.5",
            board: "Jd7c2s9h4d",
            spr: 2.5,
            oop_range: srp_oop,
            ip_range: srp_ip,
            target_bet_frac: 0.68,
            other_bet_frac: Some(1.40),
            mode: RiverSpotMode::IpAfterCheck,
        },
        RiverSpotSpec {
            name: "08_ip_3bp_flush_spr4.5",
            board: "Th8h4h2cAh",
            spr: 4.5,
            oop_range: tbp_oop,
            ip_range: tbp_ip,
            target_bet_frac: 0.95,
            other_bet_frac: Some(0.35),
            mode: RiverSpotMode::IpAfterCheck,
        },
        RiverSpotSpec {
            name: "09_ip_short_spr0.8",
            board: "QhQc7d4s2c",
            spr: 0.8,
            oop_range: srp_oop,
            ip_range: srp_ip,
            target_bet_frac: 0.45,
            other_bet_frac: None,
            mode: RiverSpotMode::IpAfterCheck,
        },
        RiverSpotSpec {
            name: "10_ip_deep_spr10.0",
            board: "Qc8d5s2hKd",
            spr: 10.0,
            oop_range: srp_oop,
            ip_range: srp_ip,
            target_bet_frac: 1.45,
            other_bet_frac: Some(0.45),
            mode: RiverSpotMode::IpAfterCheck,
        },
        // --- 4 Facing-Bet Raise Spots (OOP & IP) ---
        RiverSpotSpec {
            name: "11_oop_facing_bet_spr4.0",
            board: "AsJh6d3c2s",
            spr: 4.0,
            oop_range: tbp_oop,
            ip_range: tbp_ip,
            target_bet_frac: 1.35,
            other_bet_frac: None,
            mode: RiverSpotMode::OopFacingBetRaise,
        },
        RiverSpotSpec {
            name: "12_oop_facing_bet_deep_spr9.0",
            board: "KhTd9c4d2h",
            spr: 9.0,
            oop_range: polar_oop,
            ip_range: bluffcatch_ip,
            target_bet_frac: 1.85,
            other_bet_frac: None,
            mode: RiverSpotMode::OopFacingBetRaise,
        },
        RiverSpotSpec {
            name: "13_ip_facing_bet_spr3.5",
            board: "QdJc7s3h2d",
            spr: 3.5,
            oop_range: srp_oop,
            ip_range: srp_ip,
            target_bet_frac: 1.25,
            other_bet_frac: None,
            mode: RiverSpotMode::IpFacingBetRaise,
        },
        RiverSpotSpec {
            name: "14_ip_facing_bet_deep_spr11.0",
            board: "Ah8s6s4d3c",
            spr: 11.0,
            oop_range: bluffcatch_ip,
            ip_range: polar_oop,
            target_bet_frac: 1.75,
            other_bet_frac: None,
            mode: RiverSpotMode::IpFacingBetRaise,
        },
        // --- 3 Bounded Safe Gadget Spots (IP & OOP constrained) ---
        RiverSpotSpec {
            name: "15_bounded_ip_min0_spr3.0",
            board: "Ks7d4c2s9h",
            spr: 3.0,
            oop_range: tbp_oop,
            ip_range: tbp_ip,
            target_bet_frac: 0.72,
            other_bet_frac: Some(1.55),
            mode: RiverSpotMode::BoundedIpConstrained { min_enter: 0.0 },
        },
        RiverSpotSpec {
            name: "16_bounded_ip_min005_spr6.0",
            board: "AdTc6s3h2c",
            spr: 6.0,
            oop_range: polar_oop,
            ip_range: bluffcatch_ip,
            target_bet_frac: 0.75,
            other_bet_frac: None,
            mode: RiverSpotMode::BoundedIpConstrained { min_enter: 0.05 },
        },
        RiverSpotSpec {
            name: "17_bounded_oop_min0_spr4.0",
            board: "Qh9c5d2sKs",
            spr: 4.0,
            oop_range: tbp_oop,
            ip_range: tbp_ip,
            target_bet_frac: 0.80,
            other_bet_frac: Some(0.35),
            mode: RiverSpotMode::BoundedOopConstrained { min_enter: 0.0 },
        },
        // --- 3 Maxmargin Safe Gadget Spots (IP & OOP constrained) ---
        RiverSpotSpec {
            name: "18_maxmargin_ip_spr3.0",
            board: "AsKd8c4h2d",
            spr: 3.0,
            oop_range: tbp_oop,
            ip_range: tbp_ip,
            target_bet_frac: 0.78,
            other_bet_frac: Some(1.60),
            mode: RiverSpotMode::MaxmarginIpConstrained,
        },
        RiverSpotSpec {
            name: "19_maxmargin_ip_deep_spr8.0",
            board: "Ah9c4d2sJc",
            spr: 8.0,
            oop_range: polar_oop,
            ip_range: bluffcatch_ip,
            target_bet_frac: 1.10,
            other_bet_frac: None,
            mode: RiverSpotMode::MaxmarginIpConstrained,
        },
        RiverSpotSpec {
            name: "20_maxmargin_oop_spr5.0",
            board: "Ah9c4d2sJc",
            spr: 5.0,
            oop_range: bluffcatch_ip,
            ip_range: polar_oop,
            target_bet_frac: 0.90,
            other_bet_frac: None,
            mode: RiverSpotMode::MaxmarginOopConstrained,
        },
    ];

    assert_eq!(spots.len(), 20);
    let started = Instant::now();
    let mut sign_ok = 0usize;
    let mut sum_abs_err = 0.0f64;
    let mut max_abs_err = 0.0f64;
    let mut max_exp_pct = 0.0f64;

    println!("\n=== Gate 4A-1: River Envelope Exactness (20 active spots, exp < 0.05%p) ===");
    for spec in &spots {
        let board = Board::from_str(spec.board).unwrap();
        let oop = RangeSpec::from_str(spec.oop_range).unwrap();
        let ip = RangeSpec::from_str(spec.ip_range).unwrap();
        let pot = 10_000u32;
        let stack = ((pot as f32) * spec.spr).round() as u32;
        let alt = match spec.mode {
            RiverSpotMode::BoundedIpConstrained { .. } | RiverSpotMode::MaxmarginIpConstrained => {
                Some(make_alt_values_from_baseline(
                    &board,
                    pot,
                    stack,
                    &oop,
                    &ip,
                    Player::Ip,
                    -0.015,
                ))
            }
            RiverSpotMode::BoundedOopConstrained { .. }
            | RiverSpotMode::MaxmarginOopConstrained => {
                // Baseline rooted at IP after OOP check (matches Bounded/Maxmargin OOP-constrained root)
                let state = PublicState {
                    street: Street::River,
                    board: board.clone(),
                    pot,
                    oop_stack: stack,
                    ip_stack: stack,
                    oop_street_commit: 0,
                    ip_street_commit: 0,
                    last_raise_size: 0,
                    raises_this_street: 0,
                    checks_this_street: 1,
                    can_donk: false,
                    player: Player::Ip,
                };
                let tpl = TreeTemplate {
                    action_abstraction: ActionAbstraction {
                        min_bet: 100,
                        flop: StreetTemplate {
                            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                            donk_bet_sizes: vec![],
                        },
                        turn: StreetTemplate {
                            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
                            donk_bet_sizes: vec![],
                        },
                        river: StreetTemplate {
                            first_bet_sizes: vec![BetSizeSpec::PotFraction(0.66), BetSizeSpec::AllIn],
                            donk_bet_sizes: vec![],
                        },
                        raise: threshold_free_raise_policy(vec![RaiseSizeSpec::AllIn], 2),
                    },
                    chance_expansion: ChanceExpansion::Enumerate,
                };
                let tree = TreeBuilder::new(tpl)
                    .unwrap()
                    .build_from_state(state, oop.clone(), ip.clone(), DepthLimit::None)
                    .unwrap();
                let mut base = NodeLocalCfrSolver::new(tree, oop.clone(), ip.clone()).unwrap();
                base.run_with_progress(cfr_config(800), |_| {}).unwrap();
                let (oop_cfv, _) = base.root_cfv().unwrap();
                let base_ip: Vec<f32> = base.ip_combos().iter().map(|c| c.weight).collect();
                let mut shifted = Vec::with_capacity(oop_cfv.len());
                for (j, &v) in oop_cfv.iter().enumerate() {
                    let vc = base.oop_combos()[j];
                    let mut compat = 0.0f32;
                    for (i, hc) in base.ip_combos().iter().enumerate() {
                        if hc.first != vc.first
                            && hc.first != vc.second
                            && hc.second != vc.first
                            && hc.second != vc.second
                        {
                            compat += base_ip[i];
                        }
                    }
                    shifted.push(v - 0.015 * (pot as f32) * compat);
                }
                Some(shifted)
            }
            _ => None,
        };

        // Use 2,000 iters for standard/bounded spots and 6,000 iters for Maxmargin simplex spots
        // so every single spot satisfies the Gate 4A-1 convergence precondition `exp < 0.05%p`.
        let iters = match spec.mode {
            RiverSpotMode::MaxmarginIpConstrained | RiverSpotMode::MaxmarginOopConstrained => 6_000,
            _ => 2_000,
        };
        let db = (0.008 * (1.0 + spec.target_bet_frac)).max(0.010);
        let b0 = spec.target_bet_frac;
        let bp = b0 + db;
        let bm = b0 - db;

        let (_, exp0, env_g) = solve_river_spot_at(spec, b0, alt.as_deref(), iters);
        let (vp, _, _) = solve_river_spot_at(spec, bp, alt.as_deref(), iters);
        let (vm, _, _) = solve_river_spot_at(spec, bm, alt.as_deref(), iters);
        let dlog = ((1.0 + bp as f64).ln()) - ((1.0 + bm as f64).ln());
        let fd_g = (vp - vm) / dlog;
        let err = (fd_g - env_g).abs();
        assert!(
            env_g.abs() > 1e-4,
            "spot {} tested an inactive/zero-gradient branch (Env={env_g:+.6})",
            spec.name
        );
        let same_sign = (fd_g >= 0.0 && env_g >= 0.0) || (fd_g <= 0.0 && env_g <= 0.0);
        if same_sign {
            sign_ok += 1;
        }
        sum_abs_err += err;
        max_abs_err = max_abs_err.max(err);
        max_exp_pct = max_exp_pct.max(exp0);
        println!(
            "  {:30} SPR={:4.1} it={:4} exp={:.4}%p  FD={:+.6}  Env={:+.6}  |err|={:.6}  sign={}",
            spec.name,
            spec.spr,
            iters,
            exp0,
            fd_g,
            env_g,
            err,
            if same_sign { "OK" } else { "MISS" }
        );
    }

    let mean_abs_err = sum_abs_err / spots.len() as f64;
    println!(
        "Gate 4A-1 Summary ({:.1}s): Sign={}/{} ({:.1}%), Mean|FD-Env|={:.6}p, Max|FD-Env|={:.6}p, MaxExp={:.4}%p",
        started.elapsed().as_secs_f64(),
        sign_ok,
        spots.len(),
        100.0 * sign_ok as f64 / spots.len() as f64,
        mean_abs_err,
        max_abs_err,
        max_exp_pct
    );

    assert_eq!(
        sign_ok,
        spots.len(),
        "Gate 4A-1 FAIL: Sign must be 100% (20/20), got {sign_ok}/20"
    );
    assert!(
        mean_abs_err < 0.001,
        "Gate 4A-1 FAIL: Mean|FD-Env| must be < 0.001p, got {mean_abs_err:.6}p"
    );
    assert!(
        max_exp_pct < 0.05,
        "Gate 4A-1 FAIL: MaxExp must be < 0.05%p, got {max_exp_pct:.4}%p"
    );
}

#[test]
fn gate_4a1_extra_proportional_raise_chain_rule_matches_fd() {
    let board = Board::from_str("KsQs8s3c5s").unwrap();
    let oop = RangeSpec::from_str("AA,KK,QQ,JJ,TT,AK,AQ,AJs,A5s,KQs,QJs,JTs,T9s,98s").unwrap();
    let ip = RangeSpec::from_str("QQ,JJ,TT,99,88,AQ,AJ,KQs,KJs,QJs,JTs,T9s,98s,87s").unwrap();
    let pot = 10_000u32;
    let stack = 40_000u32;
    let min_bet = 100u32;

    let solve = |b: f32| -> (f64, f64) {
        let state = PublicState {
            street: Street::River,
            board: board.clone(),
            pot,
            oop_stack: stack,
            ip_stack: stack,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let tpl = TreeTemplate {
            action_abstraction: ActionAbstraction {
                min_bet,
                flop: StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: vec![],
                },
                turn: StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)],
                    donk_bet_sizes: vec![],
                },
                river: StreetTemplate {
                    first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5), BetSizeSpec::AllIn],
                    donk_bet_sizes: vec![BetSizeSpec::PotFraction(b), BetSizeSpec::AllIn],
                },
                raise: threshold_free_raise_policy(
                    vec![RaiseSizeSpec::PreviousBetMultiplier(2.5), RaiseSizeSpec::AllIn],
                    2,
                ),
            },
            chance_expansion: ChanceExpansion::Enumerate,
        };
        let tree = TreeBuilder::new(tpl)
            .unwrap()
            .build_from_state(state, oop.clone(), ip.clone(), DepthLimit::None)
            .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop.clone(), ip.clone()).unwrap();
        solver.run_with_progress(cfr_config(2_500), |_| {}).unwrap();
        let exp = solver.exploitability(1).unwrap();
        let grads = solver
            .bet_envelope_gradients_at_node(
                0,
                DownstreamRaiseSensitivity::ProportionalMultiplier {
                    multiplier: 2.5,
                    min_bet,
                },
            )
            .unwrap();
        assert_eq!(grads.len(), 1);
        (
            exp.profile_oop_value as f64 / pot as f64,
            grads[0].d_actor_ev_dlog1p_b,
        )
    };
    let b0 = 0.65f32;
    let db = 0.015f32;
    let (_, env_g) = solve(b0);
    let (vp, _) = solve(b0 + db);
    let (vm, _) = solve(b0 - db);
    let fd_g = (vp - vm) / ((1.0 + (b0 + db) as f64).ln() - (1.0 + (b0 - db) as f64).ln());
    let err = (fd_g - env_g).abs();
    println!("Proportional 2.5x check: FD={fd_g:+.6}, Env={env_g:+.6}, |err|={err:.6}");
    assert!(
        err < 0.001,
        "ProportionalMultiplier envelope mismatch: FD={fd_g}, Env={env_g}, err={err}"
    );
}

struct TurnSpotSpec {
    name: &'static str,
    board: &'static str,
    spr: f32,
    oop_range: &'static str,
    ip_range: &'static str,
    can_donk: bool,
    enumerate_chance: bool,
}

fn build_turn_river_tree(
    board: &Board,
    pot: u32,
    stack: u32,
    can_donk: bool,
    oop: &RangeSpec,
    ip: &RangeSpec,
    enumerate_chance: bool,
) -> pokedr_core::PublicTree {
    let state = PublicState {
        street: Street::Turn,
        board: board.clone(),
        pot,
        oop_stack: stack,
        ip_stack: stack,
        oop_street_commit: 0,
        ip_street_commit: 0,
        last_raise_size: 0,
        raises_this_street: 0,
        checks_this_street: 0,
        can_donk,
        player: Player::Oop,
    };
    let sizes = vec![
        BetSizeSpec::PotFraction(0.50),
        BetSizeSpec::PotFraction(1.50),
        BetSizeSpec::AllIn,
    ];
    let template = TreeTemplate {
        action_abstraction: ActionAbstraction {
            min_bet: 100,
            flop: StreetTemplate {
                first_bet_sizes: sizes.clone(),
                donk_bet_sizes: sizes.clone(),
            },
            turn: StreetTemplate {
                first_bet_sizes: sizes.clone(),
                donk_bet_sizes: sizes.clone(),
            },
            river: StreetTemplate {
                first_bet_sizes: vec![
                    BetSizeSpec::PotFraction(0.75),
                    BetSizeSpec::PotFraction(2.00),
                    BetSizeSpec::AllIn,
                ],
                donk_bet_sizes: vec![
                    BetSizeSpec::PotFraction(0.75),
                    BetSizeSpec::PotFraction(2.00),
                    BetSizeSpec::AllIn,
                ],
            },
            raise: threshold_free_raise_policy(
                vec![RaiseSizeSpec::PotFraction(1.00), RaiseSizeSpec::AllIn],
                2,
            ),
        },
        chance_expansion: if enumerate_chance {
            ChanceExpansion::Enumerate
        } else {
            ChanceExpansion::Isomorphic
        },
    };
    TreeBuilder::new(template)
        .unwrap()
        .build_from_state(state, oop.clone(), ip.clone(), DepthLimit::None)
        .unwrap()
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut dx2 = 0.0f64;
    let mut dy2 = 0.0f64;
    for (&x, &y) in xs.iter().zip(ys) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    if dx2 <= 1e-18 || dy2 <= 1e-18 {
        return 0.0;
    }
    num / (dx2.sqrt() * dy2.sqrt())
}

#[test]
fn gate_4a2_turn_river_scaling_sobolev_20_leaves() {
    let oop_a = "AA,KK,QQ,JJ,TT,99,88,AKs,AQs,AJs,A5s,A4s,KQs,KJs,QJs,JTs,T9s,98s,87s,76s";
    let ip_a = "KK:0.5,QQ,JJ,TT,99,88,77,66,AQ,AJ,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,76s,65s";
    let oop_b = "AA,KK,QQ,77,66,55,AK,A5s,A4s,A3s,A2s,KQs,QJs,76s,65s,54s";
    let ip_b = "JJ,TT,99,88,AQ,AJ,KQ,KJ,QJs,JTs,T9s,98s,87s";
    let oop_c = "QQ,JJ,TT,99,88,77,AQs,AJs,ATs,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,76s";
    let ip_c = "AA,KK,QQ,JJ,TT,AK,AQ,AJ,KQs,KJs,QJs,JTs,98s,87s,76s,65s";

    let spots = vec![
        TurnSpotSpec { name: "01_low_spr0.55", board: "Kd8c3s4h", spr: 0.55, oop_range: oop_a, ip_range: ip_a, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "02_low_spr0.90", board: "AsJh6d2c", spr: 0.90, oop_range: oop_b, ip_range: ip_b, can_donk: true,  enumerate_chance: true  },
        TurnSpotSpec { name: "03_low_spr1.35", board: "QsTs7s3d", spr: 1.35, oop_range: oop_c, ip_range: ip_c, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "04_low_spr1.85", board: "QhQc7d4s", spr: 1.85, oop_range: oop_a, ip_range: ip_a, can_donk: true,  enumerate_chance: false },
        TurnSpotSpec { name: "05_mid_spr2.35", board: "Tc9d8h2s", spr: 2.35, oop_range: oop_b, ip_range: ip_b, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "06_mid_spr2.85", board: "KhTd4c2h", spr: 2.85, oop_range: oop_c, ip_range: ip_c, can_donk: true,  enumerate_chance: false },
        TurnSpotSpec { name: "07_mid_spr3.40", board: "Jd7c2s9h", spr: 3.40, oop_range: oop_a, ip_range: ip_a, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "08_mid_spr3.95", board: "Ac9c4d2s", spr: 3.95, oop_range: oop_b, ip_range: ip_b, can_donk: true,  enumerate_chance: false },
        TurnSpotSpec { name: "09_mid_spr4.45", board: "8s7s5d2c", spr: 4.45, oop_range: oop_c, ip_range: ip_c, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "10_mid_spr4.95", board: "KsQd6c3h", spr: 4.95, oop_range: oop_a, ip_range: ip_a, can_donk: true,  enumerate_chance: false },
        TurnSpotSpec { name: "11_deep_spr6.10",  board: "Ah9c4d2s", spr: 6.10,  oop_range: oop_b, ip_range: ip_b, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "12_deep_spr7.00",  board: "KsQs8s3c", spr: 7.00,  oop_range: oop_a, ip_range: ip_a, can_donk: true,  enumerate_chance: true  },
        TurnSpotSpec { name: "13_deep_spr7.80",  board: "JcTs7d3h", spr: 7.80,  oop_range: oop_c, ip_range: ip_c, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "14_deep_spr8.70",  board: "Kd9h6c3s", spr: 8.70,  oop_range: oop_b, ip_range: ip_b, can_donk: true,  enumerate_chance: false },
        TurnSpotSpec { name: "15_deep_spr9.60",  board: "QdJc7s3h", spr: 9.60,  oop_range: oop_a, ip_range: ip_a, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "16_deep_spr10.80", board: "AsKd7h4c", spr: 10.80, oop_range: oop_b, ip_range: ip_b, can_donk: true,  enumerate_chance: false },
        TurnSpotSpec { name: "17_deep_spr11.90", board: "Th8h4h2c", spr: 11.90, oop_range: oop_c, ip_range: ip_c, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "18_deep_spr13.00", board: "QhQc8d3s", spr: 13.00, oop_range: oop_a, ip_range: ip_a, can_donk: true,  enumerate_chance: false },
        TurnSpotSpec { name: "19_deep_spr14.10", board: "9d8d5c2h", spr: 14.10, oop_range: oop_b, ip_range: ip_b, can_donk: false, enumerate_chance: false },
        TurnSpotSpec { name: "20_deep_spr15.00", board: "Ah8s6s4d", spr: 15.00, oop_range: oop_c, ip_range: ip_c, can_donk: true,  enumerate_chance: false },
    ];

    assert_eq!(spots.len(), 20);
    let pot: u32 = 10_000;
    let iters: u32 = 400;
    let started = Instant::now();

    let mut fd_all = Vec::with_capacity(20);
    let mut env_all = Vec::with_capacity(20);
    let mut fd_deep = Vec::with_capacity(10);
    let mut env_deep = Vec::with_capacity(10);
    let mut sign_ok = 0usize;
    let mut total_solve_ms = 0.0f64;
    let mut total_grad_ms = 0.0f64;

    println!("\n=== Gate 4A-2: Turn->River Scaling Sobolev Exactness (20 leaves @ {iters} iters) ===");
    for (idx, spec) in spots.iter().enumerate() {
        let board = Board::from_str(spec.board).unwrap();
        let oop = RangeSpec::from_str(spec.oop_range).unwrap();
        let ip = RangeSpec::from_str(spec.ip_range).unwrap();

        let s0 = spec.spr as f64;
        let ds = 0.02 * (1.0 + s0);
        let sp = s0 + ds;
        let sm = (s0 - ds).max(0.10);

        let solve_at = |spr: f64| -> (f64, f64, f64, f64, f64) {
            let stack = ((pot as f64) * spr).round() as u32;
            let tree = build_turn_river_tree(
                &board,
                pot,
                stack,
                spec.can_donk,
                &oop,
                &ip,
                spec.enumerate_chance,
            );
            let mut solver = NodeLocalCfrSolver::new(tree, oop.clone(), ip.clone()).unwrap();
            let t0 = Instant::now();
            solver.run_with_progress(cfr_config(iters), |_| {}).unwrap();
            let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let sg = solver.stack_scaling_sobolev_gradient().unwrap();
            let grad_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let exp = solver.exploitability(1).unwrap();
            let vo_pot = (exp.profile_oop_value as f64) / (pot as f64);
            let exp_pct = 100.0 * (exp.exploitability_bb_per_100 as f64) / (pot as f64);
            (vo_pot, sg.d_oop_ev_dlog1p_spr, exp_pct, solve_ms, grad_ms)
        };

        let (_, env_g, exp0, solve_ms, grad_ms) = solve_at(s0);
        let (vp, _, _, _, _) = solve_at(sp);
        let (vm, _, _, _, _) = solve_at(sm);
        total_solve_ms += solve_ms;
        total_grad_ms += grad_ms;

        let fd_g = (vp - vm) / ((1.0 + sp).ln() - (1.0 + sm).ln());
        let same_sign = (fd_g >= 0.0 && env_g >= 0.0)
            || (fd_g <= 0.0 && env_g <= 0.0)
            || (fd_g.abs() < 2e-4 && env_g.abs() < 2e-4);
        if same_sign {
            sign_ok += 1;
        }
        fd_all.push(fd_g);
        env_all.push(env_g);
        if idx >= 10 {
            fd_deep.push(fd_g);
            env_deep.push(env_g);
        }
        println!(
            "  {:18} SPR={:5.2} exp={:.3}%p  FD={:+.6}  1Pass={:+.6}  |err|={:.6}  grad={:.2}ms ({:.2}%)  sign={}",
            spec.name,
            s0,
            exp0,
            fd_g,
            env_g,
            (fd_g - env_g).abs(),
            grad_ms,
            100.0 * grad_ms / solve_ms.max(1e-6),
            if same_sign { "OK" } else { "MISS" }
        );
    }

    let r_all = pearson_r(&fd_all, &env_all);
    let r_deep = pearson_r(&fd_deep, &env_deep);
    let mae_all = fd_all
        .iter()
        .zip(&env_all)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / fd_all.len() as f64;
    let overhead_pct = 100.0 * total_grad_ms / total_solve_ms.max(1e-6);

    println!(
        "Gate 4A-2 Summary ({:.1}s): Sign={}/{} ({:.1}%), r_all={:.5}, r_deep(6..15)={:.5}, MAE={:.6}p, overhead={:.3}%",
        started.elapsed().as_secs_f64(),
        sign_ok,
        spots.len(),
        100.0 * sign_ok as f64 / spots.len() as f64,
        r_all,
        r_deep,
        mae_all,
        overhead_pct
    );

    assert!(
        sign_ok >= 19,
        "Gate 4A-2 FAIL: Sign must be >= 95% (19/20), got {sign_ok}/20"
    );
    assert!(
        r_all >= 0.98,
        "Gate 4A-2 FAIL: overall Pearson r must be >= 0.98, got {r_all:.5}"
    );
    assert!(
        r_deep >= 0.95,
        "Gate 4A-2 FAIL: deep SPR (6..15) Pearson r must be >= 0.95, got {r_deep:.5}"
    );
}

#[test]
#[ignore]
fn gate_4a3_river_fixed4_vs_11size_ceiling() {
    let srp_oop = "AA:0.3,KK:0.4,QQ:0.6,JJ,TT,99,88,77,66,55,AK,AQ,AJ,AT,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,76s,65s,A5s,A4s,A3s,A2s,K9s,Q9s";
    let srp_ip = "AA,KK,QQ,JJ,TT,99,88,77,66,AK,AQ,AJ,AT,A9s,A8s,A7s,A5s,A4s,KQ,KJ,KT,QJ,QT,JT,T9s,98s,87s,76s,65s,54s";
    let tbp_oop = "AA,KK,QQ,JJ,TT,99,AK,AQ,AJs,ATs,A5s,A4s,KQs,KJs,QJs,JTs,T9s,98s,87s";
    let tbp_ip = "KK:0.4,QQ,JJ,TT,99,88,77,AQ,AJ,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,76s,A5s";
    let polar_oop = "AA,KK,QQ,AK,88,77,66,A5s,A4s,A3s,A2s,76s,65s,54s,43s";
    let bluffcatch_ip = "JJ,TT,99,88,AQ,AJ,KQ,KJ,QJs,JTs,T9s,98s";

    // (name, board, spr, pot_bb, oop, ip)
    let cases = vec![
        ("srp_dry_spr1.2",    "Kd8c3s4h2d", 1.2f32, 20.0f64, srp_oop, srp_ip),
        ("srp_dry_spr2.5",    "Jd7c2s9h4d", 2.5,    18.0,    srp_oop, srp_ip),
        ("3bp_flush_spr2.0",  "KsQs8s3c5s", 2.0,    35.0,    tbp_oop, tbp_ip),
        ("3bp_flush_spr4.0",  "Th8h4h2cAh", 4.0,    30.0,    tbp_oop, tbp_ip),
        ("3bp_paired_spr1.0", "QhQc7d4s2c", 1.0,    40.0,    tbp_oop, tbp_ip),
        ("srp_str_spr5.0",    "Tc9d8h5s2c", 5.0,    16.0,    srp_oop, srp_ip),
        ("polar_mid_spr3.5",  "Ah9c4d2sJc", 3.5,    25.0,    polar_oop, bluffcatch_ip),
        ("polar_deep_spr8.0", "AsKd7h4c3d", 8.0,    20.0,    polar_oop, bluffcatch_ip),
        ("srp_deep_spr10.0",  "Qc8d5s2hKd", 10.0,   14.0,    srp_oop, srp_ip),
        ("polar_deep_spr14.0","KhTd9c4d2h", 14.0,   12.0,    polar_oop, bluffcatch_ip),
    ];

    let pot = 10_000u32;
    let fixed_raises = vec![
        RaiseSizeSpec::StreetPotFraction(1.25),
        RaiseSizeSpec::StreetPotFraction(2.50),
        RaiseSizeSpec::StreetPotFraction(5.00),
        RaiseSizeSpec::AllIn,
    ];
    let oracle_11 = vec![
        BetSizeSpec::PotFraction(0.15),
        BetSizeSpec::PotFraction(0.25),
        BetSizeSpec::PotFraction(0.35),
        BetSizeSpec::PotFraction(0.50),
        BetSizeSpec::PotFraction(0.70),
        BetSizeSpec::PotFraction(0.95),
        BetSizeSpec::PotFraction(1.25),
        BetSizeSpec::PotFraction(1.75),
        BetSizeSpec::PotFraction(2.50),
        BetSizeSpec::PotFraction(4.00),
        BetSizeSpec::AllIn,
    ];

    let eval_oop_ev = |board: &Board, stack: u32, oop: &RangeSpec, ip: &RangeSpec, oop_bets: Vec<BetSizeSpec>, iters: u32| -> (f64, f64) {
        let state = PublicState {
            street: Street::River,
            board: board.clone(),
            pot,
            oop_stack: stack,
            ip_stack: stack,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let tpl = TreeTemplate {
            action_abstraction: ActionAbstraction {
                min_bet: 100,
                flop: StreetTemplate { first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)], donk_bet_sizes: vec![] },
                turn: StreetTemplate { first_bet_sizes: vec![BetSizeSpec::PotFraction(0.5)], donk_bet_sizes: vec![] },
                river: StreetTemplate {
                    // Hold IP fixed at 5-size response after check so we isolate OOP's sizing gain cleanly.
                    first_bet_sizes: vec![
                        BetSizeSpec::PotFraction(0.33),
                        BetSizeSpec::PotFraction(0.75),
                        BetSizeSpec::PotFraction(1.50),
                        BetSizeSpec::PotFraction(3.00),
                        BetSizeSpec::AllIn,
                    ],
                    donk_bet_sizes: oop_bets,
                },
                raise: threshold_free_raise_policy(fixed_raises.clone(), 2),
            },
            chance_expansion: ChanceExpansion::Enumerate,
        };
        let tree = TreeBuilder::new(tpl)
            .unwrap()
            .build_from_state(state, oop.clone(), ip.clone(), DepthLimit::None)
            .unwrap();
        let mut solver = NodeLocalCfrSolver::new(tree, oop.clone(), ip.clone()).unwrap();
        solver.run_with_progress(cfr_config(iters), |_| {}).unwrap();
        let exp = solver.exploitability(1).unwrap();
        // Exact worst-case OOP value vs Villain BR = pot - ip_best_response_value!
        let oop_vs_br = (pot as f64 - exp.ip_best_response_value as f64) / pot as f64;
        let exp_pct = 100.0 * exp.exploitability_bb_per_100 as f64 / pot as f64;
        (oop_vs_br, exp_pct)
    };

    println!("\n=== Gate 4A-3 Ceiling Audit: Current Fixed-4 vs Fixed-4+AI vs 11-Size Oracle (OOP Exact BR) ===");
    let mut sum_mbb_cur = 0.0f64;
    let mut sum_mbb_f4ai = 0.0f64;
    for (name, b_str, spr, pot_bb, o_str, i_str) in &cases {
        let board = Board::from_str(b_str).unwrap();
        let oop = RangeSpec::from_str(o_str).unwrap();
        let ip = RangeSpec::from_str(i_str).unwrap();
        let stack = ((pot as f32) * *spr).round() as u32;

        // Current subgame.rs production river_bets_match
        let cur_bets = if *spr <= 2.6 {
            vec![BetSizeSpec::PotFraction(0.33), BetSizeSpec::PotFraction(0.75), BetSizeSpec::PotFraction(1.25), BetSizeSpec::AllIn]
        } else {
            vec![BetSizeSpec::PotFraction(0.33), BetSizeSpec::PotFraction(0.75), BetSizeSpec::PotFraction(1.50)]
        };
        let f4_ai = vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(0.75),
            BetSizeSpec::PotFraction(1.50),
            BetSizeSpec::AllIn,
        ];

        let (ev_cur, exp_cur) = eval_oop_ev(&board, stack, &oop, &ip, cur_bets, 2_000);
        let (ev_f4ai, exp_f4) = eval_oop_ev(&board, stack, &oop, &ip, f4_ai, 2_000);
        let (ev_11, exp_11) = eval_oop_ev(&board, stack, &oop, &ip, oracle_11.clone(), 2_500);

        let gap_cur_pct = 100.0 * (ev_11 - ev_cur);
        let gap_f4_pct = 100.0 * (ev_11 - ev_f4ai);
        let gap_cur_mbb = (ev_11 - ev_cur) * pot_bb * 1000.0;
        let gap_f4_mbb = (ev_11 - ev_f4ai) * pot_bb * 1000.0;
        sum_mbb_cur += gap_cur_mbb;
        sum_mbb_f4ai += gap_f4_mbb;
        println!(
            "  {:18} SPR={:4.1} pot={:4.0}BB | 11Sz-Cur={:+.4}%p ({:+6.1} mBB) | 11Sz-F4AI={:+.4}%p ({:+6.1} mBB) | exp=({:.3},{:.3},{:.3})%p",
            name, spr, pot_bb, gap_cur_pct, gap_cur_mbb, gap_f4_pct, gap_f4_mbb, exp_cur, exp_f4, exp_11
        );
    }
    let n = cases.len() as f64;
    println!(
        "Gate 4A-3 Ceiling Mean: 11Sz - CurrentProd = {:+.2} mBB | 11Sz - Fixed4+AI = {:+.2} mBB",
        sum_mbb_cur / n,
        sum_mbb_f4ai / n
    );
}
