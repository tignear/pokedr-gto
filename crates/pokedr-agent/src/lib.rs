pub mod agent;
pub mod belief;
pub mod critic_v3;
pub mod dataset;
pub mod embedded_models;
pub mod equity_features;
pub mod fgs;
pub mod flop_sizing;
pub mod game_plan;
pub mod icm_preflop;
pub mod lbr;
pub mod mtt_preflop;
pub mod multiway_flop_vnet;
pub mod multiway_preflop_vnet;
pub mod preflop;
pub mod preflop_blueprint_pack;
pub mod preflop_policy_net;
pub mod preflop_solver;
pub mod preflop_vnet;
pub mod selfplay;
pub mod sizing_prior;
pub mod state;
pub mod subgame;
pub mod tourney_dataset;
pub mod tourney_eval;
pub mod tourney_sizing;
pub mod turn_game_plan;
pub mod value_net;
pub mod value_net_v17;

pub use agent::{AgentDecision, ExecutedPublicPolicy, HunlAgent};
pub use lbr::{
    LbrEstimator, LbrMode, LbrOptions, LbrReport, evaluate_lbr, evaluate_lbr_with_hard_pbs,
    evaluate_lbr_with_options,
};
pub use belief::{BeliefState, NUM_PRIVATE_COMBOS, all_1326_combos, combo_index_1326};
pub use dataset::{
    DatasetGenConfig, DatasetSample, ExactFlopGenConfig, ExactFlopGenStats, PDRDS_MAGIC,
    PDRPBS_MAGIC, PDRSOB_MAGIC, PbsRecord, generate_cfv_dataset, generate_exact_flop_ground_truth,
    load_leaf_evaluator, load_leaf_evaluator_with_tag, load_pdrpbs_records, pdrsob_path_for,
    save_pdrpbs_records, solve_exact_flop_end_sobolev,
};
pub use selfplay::{SelfPlayConfig, SelfPlayPbsBank, collect_selfplay_pbs};
pub use critic_v3::{
    CRITIC_V3_BET_ELEM_DIM, CRITIC_V3_CAND_FLAT_DIM, CRITIC_V3_MAX_BETS, CRITIC_V3_MAX_RAISES,
    CRITIC_V3_META_DIM, CRITIC_V3_PROFILE_BINS, CRITIC_V3_PROFILE_CH, CRITIC_V3_PROFILE_DIM,
    CRITIC_V3_RAISE_ELEM_DIM, CRITIC_V3_STATE_DIM, CriticV3Candidate, DeepSetsPlanCriticModel,
    PDRCR3_MAGIC, PDRCRD3_MAGIC, encode_critic_v3_candidate,
};
pub use sizing_prior::{
    AcmSizingPriorNet, CAND_FEAT_DIM, CRITIC_V2_CAND_DIM, CRITIC_V2_STATE_DIM, MlpSizingPriorModel,
    PDRCR_MAGIC, PDRCR2_MAGIC, PDRCRD_MAGIC, PDRCRD2_MAGIC, PDRSP_MAGIC, PDRSP2_MAGIC,
    PDRSPD_MAGIC, PlanCriticModel, SIZING_PRIOR_FEAT_DIM, SIZING_PRIOR_OUT_DIM,
    SIZING_PRIOR_V2_OUT_DIM, SizingPriorRecord, build_curve_for_state, build_flop_critic_menu_v2,
    encode_candidate_plan_features, encode_critic_v2_candidate_features, encode_plan_targets,
    extract_critic_v2_state_features, extract_critic_v3_state_features,
    extract_sizing_prior_features, generate_plan_critic_dataset,
    generate_plan_critic_v3_dataset, generate_sizing_prior_dataset,
};
pub use equity_features::{
    EQV2_COMBO_DIM, EQV2_COMBO_DIM_V14, EQV2_GLOBAL_DIM, EQV2_GLOBAL_DIM_V14, ExactEquityFeatures,
    FlopDrawTable, OpponentRemovalStats, PDREQ_MAGIC, cached_flop_draw_table,
    compute_exact_equity_features, compute_river_showdown_equity, encode_eqv2_combo,
    encode_eqv2_combo_v14, encode_eqv2_global, enrich_pdrds_with_equity,
};
pub use flop_sizing::{
    FLOP_SIZING_FEAT_DIM, FlopSizingNet, NUM_FLOP_BASINS, PDRFSZ_MAGIC, PDRFSZD_MAGIC,
    default_flop_basin, extract_flop_sizing_features, flop_hero_basin_bets,
    flop_villain_thick_bets, generate_flop_sizing_dataset,
};
pub use game_plan::{
    EvaluatedPlanCandidate, FlopGamePlan, GAMEPLAN_BENCH_SPOTS_24, GamePlanBenchSpot,
    GamePlanConfig, compress_ranges_orbit_preserving, plan_flop_game_tree,
    plan_flop_game_tree_freq_control, plan_flop_game_tree_v1, plan_flop_game_tree_v2,
    run_bench_flop_gameplan, villain_deterrence_grid,
};
pub use fgs::{fgs_equities, tournament_equities};
pub use icm_preflop::{
    IcmDecisionNode, IcmPreflopSolution, IcmPreflopSpot, prewarm_icm_tables, settle_side_pots,
    solve_icm_push_fold, solve_icm_push_fold_with_table,
};
pub use mtt_preflop::{
    MttDecisionNodeContext, MttDecisionSummary, MttNodeLock, MttPreflopAction, MttPreflopSolution,
    MttPreflopSpot, MttPreflopStopConfig, MttPreflopWarmStart, MttReachedFlop3Leaf,
    MttReachedFlopLeaf, audit_mtt_leaf_g6_backup, audit_mtt_leaf_g6_backup_with_3way_net,
    extract_mtt_decision_contexts, postflop_order_index, solve_mtt_preflop,
    solve_mtt_preflop_locked, solve_mtt_preflop_locked_with_3way_net,
    solve_mtt_preflop_with_3way_net, solve_mtt_preflop_with_stop,
    solve_mtt_preflop_with_stop_and_warm_start,
};
pub use preflop_blueprint_pack::{
    BlueprintPackIndexEntry, PACK_NORM_BB, PDRMPB_MAGIC, PDRMPB_VERSION, PreflopBlueprintPack,
    canonical_6max_blueprint_catalog, canonical_preflop_pack_key, slice_after_leading_folds,
};
pub use preflop_policy_net::{
    EncodedPreflopDecision, PDRPFM_MAGIC, PDRPFMD_MAGIC, PFM_ACT_DIM, PFM_GLOBAL_DIM,
    PFM_SEAT_DIM, PreflopPolicyGenConfig, PreflopPolicyNet, TableRootIcmCache,
    encode_preflop_decision_node, generate_preflop_policy_dataset,
    sample_diverse_preflop_policy_spot,
};
pub use multiway_flop_vnet::{
    EncodedMwFlopEnd, Flop3WAnchorBoard, Flop3WAnchorCache, MWF_COMBO_DIM, MWF_GLOBAL_DIM,
    MWF_MAX_ACTIVE_COMBOS, MWF_RISK_DIM, MultiwayDominanceBlock3, MultiwayFlopEndNet,
    MultiwayIcmAdapter3, MwFlopEndGenConfig, PDRMWF_MAGIC, PDRMWFD_MAGIC, PDRMWFQ_MAGIC,
    PDRTC3_MAGIC, V161HuFlopBridge, cached_flop_3w_anchor, encode_mw_flop_end_features,
    eval_3way_flop_anchor_48, eval_3way_flop_checkdown_exact_1176, generate_mw_flop_end_dataset,
    solve_flop_end_3way_turns_cv, stratified_turns_for_flop, verify_mw_flop_end_parity_and_gate_m35,
};
pub use multiway_preflop_vnet::{
    EncodedPf3W, MultiwayPreflopFlopAvgNet, PDRPF3W_MAGIC, PDRPF3WD_MAGIC, PDRPF3WQ_MAGIC,
    PF3W_CLASS_DIM, PF3W_GLOBAL_DIM, PF3W_RISK_DIM, Pf3WGenConfig,
    compute_3way_preflop_exact_anchor, encode_pf3w_features, generate_mw_preflop_dataset,
    generate_mw_preflop_exact_oracle_dataset, solve_preflop_3way_flops_cv,
    stratified_canonical_flops, verify_mw_preflop_parity_and_gate_m4,
};
pub use preflop::{
    HandClass169, PreflopDecision, preflop_strategy, preflop_strategy_with_blueprint,
};
pub use preflop_solver::{
    NUM_CLASSES_169, PDRPF_MAGIC, PDRPF2_MAGIC, PDRPF3_MAGIC, PreflopBlueprint,
    PreflopBlueprintSummary,
    PreflopEquityTable, PreflopRealtimeTrace, SolvedPreflopOfftreeNode, canonical_1755_flops,
    class169_combo_count, class169_from_cards, class169_from_index, class169_index, class169_label,
    compute_preflop_equity_table, default_preflop_blueprint, print_preflop_blueprint_diff,
    replay_preflop_with_realtime_solver,
    replay_preflop_with_realtime_solver_for_root,
    solve_preflop_blueprint, solve_preflop_blueprint_for_root_with_flop_avg_net,
    solve_preflop_blueprint_with_flop_avg_net, solve_preflop_blueprint_with_flop_vnet,
    solve_preflop_safe_offtree_subgame,
};
pub use preflop_vnet::{
    PDRPFDS_MAGIC, PDRPFDS2_MAGIC, PDRPFQ_MAGIC, PDRPFQ2_MAGIC, PDRPFVN_MAGIC, PDRPFVN2_MAGIC,
    PF_CLASS_DIM, PF_GLOBAL_DIM, PF2_GLOBAL_DIM, PreflopFlopAvgNet,
    compute_preflop_exact_eq_and_mass, generate_preflop_flop_avg_dataset,
    generate_preflop_icm_dataset, normalize_reach_169,
    preflop_pair_weights_169,
};
pub use state::{
    ActionEvent, HUNL_BIG_BLIND, HUNL_DEFAULT_STACK, HUNL_SMALL_BLIND, HandOutcome, HandStreet,
    HunlAction, HunlState, Seat, parse_slumbot_action_string,
};
pub use subgame::{
    AgentMode, PostflopNodeLockSpec, SolvedPathStep, SolvedStreetTree, SolvedSubgameRoot,
    SubgameConfig, TournamentIcmSpec, postflop_abstraction_for_spot, solve_postflop_subgame,
    solve_postflop_subgame_diagnostic, solve_postflop_subgame_with_constraint,
    solve_street_anchored_subgame,
};
pub use tourney_dataset::{
    PDRTC_MAGIC, PDRTC_RECORD_BYTES, TourneyCurveRecord, TourneyDatasetGenConfig,
    TourneyDatasetGenStats, generate_tourney_flop_end_dataset, write_pdrtc_file,
};
pub use tourney_eval::{
    NLockBrRow, run_layer2a_and_layer3_preflop_audit, run_layer2b_exact_icm_nlockbr,
    run_layer4a_duplicate_ev_arena, run_layer4b_3max_hyper_sng_arena, run_layer5_icm_lbr_audit,
    run_layer6_ood_icm_falsification_gates,
};
pub use value_net_v17::{PDRVN17_MAGIC, TokenWideValueNetModel};
pub use tourney_sizing::{
    ScreenedBetSizes, TournamentSizingProfile, TournamentSizingRole,
    apply_tournament_sizing_to_tree_builder, screen_and_prune_street_bets,
    tournament_candidate_bet_grid, tournament_player_street_bets,
    tournament_player_street_raises,
};
pub use turn_game_plan::{
    TurnGamePlan, TurnGamePlanConfig, compress_turn_ranges_orbit_preserving, plan_turn_game_tree,
    run_bench_turn_gameplan, turn_villain_deterrence_grid,
};
pub use value_net::{
    BlockerAttnValueNetModel, EquitySetValueNetModel, PDRVN_MAGIC, PDRVN2_MAGIC, PDRVN3_MAGIC,
    PDRVN4_MAGIC, PDRVN13_MAGIC, PDRVN14_MAGIC, PDRVN15_MAGIC, PDRVNQ_MAGIC, TourneyAdapterV15,
    TwoRoundDeepSetValueNetModel, VNET_IN_DIM, VNET_OUT_DIM, ValueNetLeafEvaluator, ValueNetModel,
    WeightCodec, encode_pbs_input,
};

use pokedr_core::{
    ActionAbstraction, Board, Player, PublicTree, RangeSpec, Spot, TreeBuildError, TreeBuilder,
    TreeTemplate,
};

#[derive(Debug, Clone)]
pub struct FlopTreeRequest {
    pub board: Board,
    pub pot: u32,
    pub effective_stack: u32,
    pub oop_range: RangeSpec,
    pub ip_range: RangeSpec,
    pub first_player: Player,
    pub action_abstraction: ActionAbstraction,
}

impl FlopTreeRequest {
    pub fn standard_srp(board: Board, oop_range: RangeSpec, ip_range: RangeSpec) -> Self {
        Self {
            board,
            pot: 650,
            effective_stack: 9700,
            oop_range,
            ip_range,
            first_player: Player::Oop,
            action_abstraction: ActionAbstraction::conservative_default(),
        }
    }
}

pub fn build_flop_tree(request: FlopTreeRequest) -> Result<PublicTree, TreeBuildError> {
    let template = TreeTemplate {
        action_abstraction: request.action_abstraction,
        ..TreeTemplate::conservative_default()
    };
    let spot = Spot {
        board: request.board,
        pot: request.pot,
        effective_stack: request.effective_stack,
        oop_range: request.oop_range,
        ip_range: request.ip_range,
        first_player: request.first_player,
    };
    TreeBuilder::new(template)?.build(spot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn builds_standard_srp_tree() {
        let request = FlopTreeRequest::standard_srp(
            Board::from_str("As7h2c").unwrap(),
            RangeSpec::full_deck_uniform(),
            RangeSpec::full_deck_uniform(),
        );
        let tree = build_flop_tree(request).unwrap();
        let stats = tree.stats();
        assert!(stats.decisions > 100);
        assert!(stats.terminals > 100);
    }
}
