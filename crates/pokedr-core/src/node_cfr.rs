use crate::cards::{Board, Card};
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
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct LeafEvalContext<'a> {
    pub board: &'a Board,
    pub pot: u32,
    pub oop_total_commit: u32,
    pub ip_total_commit: u32,
    pub oop_stack: u32,
    pub ip_stack: u32,
    pub update_player: Player,
    pub oop_combos: &'a [ComboWeight],
    pub ip_combos: &'a [ComboWeight],
    pub oop_reach: &'a [f32],
    pub ip_reach: &'a [f32],
}

pub trait LeafValueEvaluator: Send + Sync + std::fmt::Debug {
    fn evaluate_leaf(&self, ctx: &LeafEvalContext<'_>, out: &mut [f32]) -> Result<(), String>;
}

#[derive(Debug, Clone)]
pub struct SafeSubgameConstraint {
    pub constrained_player: Player,
    pub alt_values: Vec<f32>,
}

#[derive(Debug, Clone)]
struct SafeGadgetState {
    constraint: SafeSubgameConstraint,
    enter_regret: Vec<f32>,
    take_alt_regret: Vec<f32>,
    enter_strategy_sum: Vec<f32>,
    take_alt_strategy_sum: Vec<f32>,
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

#[derive(Debug)]
pub struct NodeLocalCfrSolver {
    tree: PublicTree,
    oop_combos: Vec<ComboWeight>,
    ip_combos: Vec<ComboWeight>,
    nodes: Vec<NodeLocalNodeCell>,
    node_by_key: BTreeMap<(usize, u64), usize>,
    terminal_cache_index_by_key: BTreeMap<u64, usize>,
    terminal_cache: Vec<NodeLocalTerminalCache>,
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
    safe_gadget: Option<SafeGadgetState>,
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
    kind: NodeLocalKind,
    children: Vec<usize>,
    chance_concrete_events: usize,
    chance_permutation_codes: Vec<Vec<u8>>,
    terminal_cache_indices: Vec<usize>,
    fold_cache_index: Option<usize>,
    regrets: Vec<f32>,
    strategy_sum: Vec<f32>,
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

#[derive(Debug)]
struct NodeLocalScratch {
    strategies: Vec<f32>,
    denominators: Vec<f32>,
    child_values: Vec<f32>,
    action_values: Vec<f32>,
    next_oop: Vec<f32>,
    next_ip: Vec<f32>,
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

struct NodeLocalChanceAccumulator<'a> {
    out: Vec<f32>,
    child_values: Vec<f32>,
    scratch: Option<PooledNodeLocalScratch<'a>>,
    terminal_evals: usize,
    error: Option<String>,
}

impl<'a> NodeLocalChanceAccumulator<'a> {
    fn new(solver: &'a NodeLocalCfrSolver, value_len: usize) -> Self {
        Self {
            out: vec![0.0; value_len],
            child_values: vec![0.0; value_len],
            scratch: Some(PooledNodeLocalScratch::new(solver)),
            terminal_evals: 0,
            error: None,
        }
    }

    fn new_empty(value_len: usize) -> Self {
        Self {
            out: vec![0.0; value_len],
            child_values: Vec::new(),
            scratch: None,
            terminal_evals: 0,
            error: None,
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
        let needs_terminal_boards = tree.nodes.iter().any(|n| match n.kind {
            PublicNodeKind::Terminal { reason } => match reason {
                TerminalReason::Showdown | TerminalReason::AllIn => true,
                TerminalReason::Leaf => leaf_evaluator.is_none(),
                TerminalReason::Fold => false,
            },
            _ => false,
        });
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
            safe_gadget: None,
        };
        let board = solver.tree.spot.board.clone();
        solver.collect_node(0, &board)?;
        Ok(solver)
    }

    pub fn set_safe_subgame_constraint(
        &mut self,
        constraint: SafeSubgameConstraint,
    ) -> Result<(), String> {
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
            enter_regret: vec![0.0; expected_len],
            take_alt_regret: vec![0.0; expected_len],
            enter_strategy_sum: vec![0.0; expected_len],
            take_alt_strategy_sum: vec![0.0; expected_len],
        });
        Ok(())
    }

    pub fn oop_combos(&self) -> &[ComboWeight] {
        &self.oop_combos
    }

    pub fn ip_combos(&self) -> &[ComboWeight] {
        &self.ip_combos
    }

    pub fn root_player(&self) -> Option<Player> {
        let public = self.tree.nodes.first()?;
        match &public.kind {
            PublicNodeKind::Decision { player, .. } => Some(*player),
            _ => None,
        }
    }

    pub fn root_actions(&self) -> &[ActionKind] {
        match self.tree.nodes.first().map(|node| &node.kind) {
            Some(PublicNodeKind::Decision { actions, .. }) => actions,
            _ => &[],
        }
    }

    pub fn root_strategy(&self) -> Result<NodeLocalStrategySnapshot, String> {
        let root_node = self
            .nodes
            .first()
            .ok_or_else(|| "solver has no root node".to_string())?
            .get();
        let NodeLocalKind::Decision { player, actions } = root_node.kind else {
            return Err("root node is not a decision node".to_string());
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
                &root_node.strategy_sum,
                combos,
                actions,
                &mut action_major,
                &mut denominators,
            );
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
        self.run_internal(config, None, config.iterations, None, 0, &mut progress)
    }

    pub fn run_for_budget(
        &mut self,
        config: RealCfrConfig,
        max_elapsed: Duration,
        min_iterations: u32,
        target_exploitability_bb100: Option<f32>,
        check_interval: u32,
    ) -> Result<NodeLocalCfrSummary, String> {
        self.run_internal(
            config,
            Some(max_elapsed),
            min_iterations.min(config.iterations),
            target_exploitability_bb100,
            check_interval,
            &mut |_| {},
        )
    }

    fn run_internal(
        &mut self,
        config: RealCfrConfig,
        max_elapsed: Option<Duration>,
        min_iterations: u32,
        target_exploitability_bb100: Option<f32>,
        check_interval: u32,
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
        for iteration in 1..=config.iterations {
            let started = Instant::now();
            self.completed_iterations += 1;
            self.clear_worker_terminal_side_caches();
            root_oop_scratch.side_cache.entries.clear();
            root_ip_scratch.side_cache.entries.clear();
            terminal_evals = 0;
            let average_weight = self.completed_iterations as f32;
            if let Some(gadget) = &self.safe_gadget {
                let len = gadget.enter_regret.len();
                gadget_enter_probs.resize(len, 0.5);
                for i in 0..len {
                    let e = gadget.enter_regret[i].max(0.0);
                    let a = gadget.take_alt_regret[i].max(0.0);
                    let denom = e + a;
                    gadget_enter_probs[i] = if denom > 0.0 { e / denom } else { 0.5 };
                }
                match gadget.constraint.constrained_player {
                    Player::Oop => {
                        for i in 0..len {
                            oop_effective_reach[i] = oop_root_reach[i] * gadget_enter_probs[i];
                        }
                        ip_effective_reach.copy_from_slice(&ip_root_reach);
                    }
                    Player::Ip => {
                        oop_effective_reach.copy_from_slice(&oop_root_reach);
                        for i in 0..len {
                            ip_effective_reach[i] = ip_root_reach[i] * gadget_enter_probs[i];
                        }
                    }
                }
            }
            let (oop_in, ip_in) = if self.safe_gadget.is_some() {
                (oop_effective_reach.as_slice(), ip_effective_reach.as_slice())
            } else {
                (oop_root_reach.as_slice(), ip_root_reach.as_slice())
            };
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
                for i in 0..enter_vals.len() {
                    let p_enter = gadget_enter_probs[i];
                    let p_alt = 1.0 - p_enter;
                    let v_enter = enter_vals[i];
                    let v_alt = gadget.constraint.alt_values[i];
                    let ev = p_enter * v_enter + p_alt * v_alt;
                    let r_enter = v_enter - ev;
                    let r_alt = v_alt - ev;
                    gadget.enter_regret[i] =
                        update_single_regret(gadget.enter_regret[i], r_enter, &factors);
                    gadget.take_alt_regret[i] =
                        update_single_regret(gadget.take_alt_regret[i], r_alt, &factors);
                    let w = match config.average_strategy {
                        RealCfrAverageStrategy::ReachWeighted => {
                            factors.iteration_weight * base_reach[i]
                        }
                        RealCfrAverageStrategy::Local => factors.iteration_weight,
                    };
                    let (strat_discount, strat_add_weight) = match factors.variant {
                        RealCfrVariant::CfrPlus => (1.0, w),
                        RealCfrVariant::Dcfr { .. } | RealCfrVariant::DcfrPlus { .. } => {
                            let base = match config.average_strategy {
                                RealCfrAverageStrategy::ReachWeighted => base_reach[i],
                                RealCfrAverageStrategy::Local => 1.0,
                            };
                            (factors.strategy_discount, base)
                        }
                    };
                    gadget.enter_strategy_sum[i] =
                        gadget.enter_strategy_sum[i] * strat_discount + strat_add_weight * p_enter;
                    gadget.take_alt_strategy_sum[i] =
                        gadget.take_alt_strategy_sum[i] * strat_discount + strat_add_weight * p_alt;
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
                    target_exploitability_bb100,
                    check_interval > 0 && iteration % check_interval == 0,
                ) {
                    if let Ok(exp) = self.exploitability(0) {
                        if exp.exploitability_bb_per_100 <= target {
                            break;
                        }
                    }
                }
                if let Some(limit) = max_elapsed {
                    if started_all.elapsed() >= limit {
                        break;
                    }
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

    pub fn exploitability(&self, _threads: usize) -> Result<RealCfrExploitability, String> {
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
        let mut scratch = NodeLocalScratch::new(self);
        let mut profile_oop = vec![0.0; self.oop_combos.len()];
        let mut profile_ip = vec![0.0; self.ip_combos.len()];
        let mut oop_br = vec![0.0; self.oop_combos.len()];
        let mut ip_br = vec![0.0; self.ip_combos.len()];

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

        let oop_weight = self
            .oop_combos
            .iter()
            .map(|combo| combo.weight)
            .sum::<f32>();
        let ip_weight = self.ip_combos.iter().map(|combo| combo.weight).sum::<f32>();
        let profile_oop_value =
            weighted_average(&profile_oop, &self.oop_combos, oop_weight, ip_weight);
        let profile_ip_value =
            weighted_average(&profile_ip, &self.ip_combos, ip_weight, oop_weight);
        let oop_best_response_value =
            weighted_average(&oop_br, &self.oop_combos, oop_weight, ip_weight);
        let ip_best_response_value =
            weighted_average(&ip_br, &self.ip_combos, ip_weight, oop_weight);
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
        for action in 0..actions {
            scratch.side_cache.entries.clear();
            terminal_evals += self.evaluate_side_into(
                node.children[action],
                player,
                own_reach,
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
        let oop_raw = reach_weighted_average(&profile_oop, &oop_reach, oop_weight, ip_weight);
        let ip_raw = reach_weighted_average(&profile_ip, &ip_reach, ip_weight, oop_weight);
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

    fn profile_reach_at_node(&self, target_node: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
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
        let mut oop_reach = live_reach_for_board(&self.oop_combos, &root.board);
        let mut ip_reach = live_reach_for_board(&self.ip_combos, &root.board);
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
                out.fill(0.0);
                let chance_weight = 1.0 / chance_divisor_for_live_pair(node.chance_concrete_events);
                let target_len = out.len();
                if should_parallel_node(node, target_len) {
                    let result = node
                        .children
                        .par_iter()
                        .copied()
                        .enumerate()
                        .fold(
                            || NodeLocalChanceAccumulator::new(self, target_len),
                            |mut accumulator, (action_index, child)| {
                                if accumulator.error.is_some() {
                                    return accumulator;
                                }
                                accumulator.child_values.resize(target_len, 0.0);
                                let Some(local_scratch) = accumulator.scratch.as_mut() else {
                                    accumulator.error =
                                        Some("chance accumulator scratch is missing".to_string());
                                    return accumulator;
                                };
                                match self.traverse_update_side_into(
                                    child,
                                    update_player,
                                    oop_reach,
                                    ip_reach,
                                    average_weight,
                                    config,
                                    &mut accumulator.child_values,
                                    local_scratch,
                                ) {
                                    Ok(terminal_evals) => {
                                        accumulator.terminal_evals += terminal_evals;
                                    }
                                    Err(error) => {
                                        accumulator.error = Some(error);
                                        return accumulator;
                                    }
                                }
                                for code in &node.chance_permutation_codes[action_index] {
                                    let Some(maps) = self.combo_permutations.get(code) else {
                                        accumulator.error = Some(
                                            "chance isomorphism permutation is missing combo maps"
                                                .to_string(),
                                        );
                                        return accumulator;
                                    };
                                    let source_to_target = match update_player {
                                        Player::Oop => &maps.oop_source_to_target,
                                        Player::Ip => &maps.ip_source_to_target,
                                    };
                                    add_permuted_scaled_slice(
                                        &mut accumulator.out,
                                        &accumulator.child_values,
                                        source_to_target,
                                        chance_weight,
                                    );
                                }
                                accumulator
                            },
                        )
                        .reduce(
                            || NodeLocalChanceAccumulator::new_empty(target_len),
                            |mut left, right| {
                                if left.error.is_none() {
                                    left.error = right.error;
                                }
                                left.terminal_evals += right.terminal_evals;
                                add_slice(&mut left.out, &right.out);
                                left
                            },
                        );
                    if let Some(error) = result.error {
                        return Err(error);
                    }
                    out.copy_from_slice(&result.out);
                    return Ok(result.terminal_evals);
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
                        add_permuted_scaled_slice(
                            out,
                            &child_values,
                            source_to_target,
                            chance_weight,
                        );
                    }
                    scratch.child_values = child_values;
                }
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
                current_strategies_action_major_into(
                    &node_ref.regrets,
                    acting_combos,
                    actions,
                    &mut strategies,
                    &mut denominators,
                );
                if player != update_player {
                    out.fill(0.0);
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
                apply_node_local_updates_action_major(
                    &mut node_mut.regrets,
                    &mut node_mut.strategy_sum,
                    &action_values,
                    out,
                    &strategies,
                    own_reach,
                    acting_combos,
                    actions,
                    &factors,
                );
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
                out.fill(0.0);
                let chance_weight = 1.0 / chance_divisor_for_live_pair(node.chance_concrete_events);
                let target_len = out.len();
                if should_parallel_node(node, target_len) {
                    let result = node
                        .children
                        .par_iter()
                        .copied()
                        .enumerate()
                        .fold(
                            || NodeLocalChanceAccumulator::new(self, target_len),
                            |mut accumulator, (action_index, child)| {
                                if accumulator.error.is_some() {
                                    return accumulator;
                                }
                                accumulator.child_values.resize(target_len, 0.0);
                                let Some(local_scratch) = accumulator.scratch.as_mut() else {
                                    accumulator.error =
                                        Some("chance accumulator scratch is missing".to_string());
                                    return accumulator;
                                };
                                match self.evaluate_side_into(
                                    child,
                                    value_player,
                                    own_reach,
                                    opponent_reach,
                                    mode,
                                    &mut accumulator.child_values,
                                    local_scratch,
                                ) {
                                    Ok(terminal_evals) => {
                                        accumulator.terminal_evals += terminal_evals;
                                    }
                                    Err(error) => {
                                        accumulator.error = Some(error);
                                        return accumulator;
                                    }
                                }
                                for code in &node.chance_permutation_codes[action_index] {
                                    let Some(maps) = self.combo_permutations.get(code) else {
                                        accumulator.error = Some(
                                            "chance isomorphism permutation is missing combo maps"
                                                .to_string(),
                                        );
                                        return accumulator;
                                    };
                                    let source_to_target = match value_player {
                                        Player::Oop => &maps.oop_source_to_target,
                                        Player::Ip => &maps.ip_source_to_target,
                                    };
                                    add_permuted_scaled_slice(
                                        &mut accumulator.out,
                                        &accumulator.child_values,
                                        source_to_target,
                                        chance_weight,
                                    );
                                }
                                accumulator
                            },
                        )
                        .reduce(
                            || NodeLocalChanceAccumulator::new_empty(target_len),
                            |mut left, right| {
                                if left.error.is_none() {
                                    left.error = right.error;
                                }
                                left.terminal_evals += right.terminal_evals;
                                add_slice(&mut left.out, &right.out);
                                left
                            },
                        );
                    if let Some(error) = result.error {
                        return Err(error);
                    }
                    out.copy_from_slice(&result.out);
                    return Ok(result.terminal_evals);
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
                        add_permuted_scaled_slice(
                            out,
                            &child_values,
                            source_to_target,
                            chance_weight,
                        );
                    }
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
            strategy_sum: Vec::new(),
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
                        for terminal_board in terminal_boards(board)? {
                            let index = self
                                .terminal_cache_index_by_key
                                .get(&unordered_board_key(&terminal_board))
                                .copied()
                                .ok_or_else(|| "terminal board is outside cache".to_string())?;
                            terminal_cache_indices.push(index);
                        }
                    }
                    TerminalReason::AllIn => {
                        for terminal_board in terminal_boards(board)? {
                            let index = self
                                .terminal_cache_index_by_key
                                .get(&unordered_board_key(&terminal_board))
                                .copied()
                                .ok_or_else(|| "terminal board is outside cache".to_string())?;
                            terminal_cache_indices.push(index);
                        }
                    }
                    TerminalReason::Leaf => {
                        if self.leaf_evaluator.is_none() {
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
                if actions.len() > 1 {
                    let combos = match player {
                        Player::Oop => self.oop_combos.len(),
                        Player::Ip => self.ip_combos.len(),
                    };
                    let slots = combos * actions.len();
                    regrets.resize(slots, 0.0);
                    strategy_sum.resize(slots, 0.0);
                    self.action_slots += slots;
                    self.decision_states += 1;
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
                        update_player,
                        oop_combos: &self.oop_combos,
                        ip_combos: &self.ip_combos,
                        oop_reach,
                        ip_reach,
                    };
                    evaluator.evaluate_leaf(&ctx, out)?;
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

    fn fold_side_into(
        &self,
        node: &NodeLocalNode,
        pot: u32,
        update_player: Player,
        folding_player: Player,
        oop_reach: &[f32],
        ip_reach: &[f32],
        out: &mut [f32],
    ) {
        let fold_cache = node
            .fold_cache_index
            .and_then(|index| self.fold_cache.get(index))
            .expect("fold terminal node is missing fold cache");
        let update_commit = match update_player {
            Player::Oop => node.oop_total_commit,
            Player::Ip => node.ip_total_commit,
        } as f32;
        let payoff = if folding_player == update_player {
            -update_commit
        } else {
            pot as f32 - update_commit
        };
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
        out.fill(0.0);
        let node = self.nodes[node_index].get();
        let cache_indices = &node.terminal_cache_indices;
        let pot = pot as f32;
        let own_commit = match update_player {
            Player::Oop => node.oop_total_commit,
            Player::Ip => node.ip_total_commit,
        } as f32;
        let outcome_scale = pot * 0.5;
        let net_offset = pot * 0.5 - own_commit;
        if self.terminal_side_cache_enabled {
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
                        terminal_side_river_targets_sorted_accumulate(
                            &cache.ip_river_targets_sorted,
                            ip_reach,
                            &cache.oop_river_targets_sorted,
                            &self.oop_same_ip_combo_indices,
                            outcome_scale,
                            net_offset,
                            out,
                        );
                    }
                    Player::Ip => {
                        terminal_side_river_targets_sorted_accumulate(
                            &cache.oop_river_targets_sorted,
                            oop_reach,
                            &cache.ip_river_targets_sorted,
                            &self.ip_same_oop_combo_indices,
                            outcome_scale,
                            net_offset,
                            out,
                        );
                    }
                }
            } else {
                for cache_index in cache_indices {
                    let cache = &self.terminal_cache[*cache_index];
                    match update_player {
                        Player::Oop => {
                            terminal_side_range_targets_sorted_accumulate(
                                &cache.ip_targets_sorted,
                                ip_reach,
                                &cache.oop_targets_sorted,
                                &self.oop_same_ip_combo_indices,
                                outcome_scale,
                                net_offset,
                                out,
                            );
                        }
                        Player::Ip => {
                            terminal_side_range_targets_sorted_accumulate(
                                &cache.oop_targets_sorted,
                                oop_reach,
                                &cache.ip_targets_sorted,
                                &self.ip_same_oop_combo_indices,
                                outcome_scale,
                                net_offset,
                                out,
                            );
                        }
                    }
                }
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
            terminal_oop_live: vec![0.0; prepared_len],
            terminal_ip_live: vec![0.0; prepared_len],
            terminal_values: vec![0.0; prepared_len],
            terminal_counts: Vec::new(),
            side_cache: NodeLocalTerminalSideCache::default(),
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
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_node_local_updates_action_major(
    regrets: &mut [f32],
    strategy_sum: &mut [f32],
    action_values: &[f32],
    node_values: &[f32],
    strategies: &[f32],
    own_reach: &[f32],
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
                        for (
                            (((regret, strategy_sum), &action_value), &node_value),
                            (&strategy, &reach),
                        ) in regret_row
                            .iter_mut()
                            .zip(strategy_sum_row)
                            .zip(action_value_row)
                            .zip(node_values)
                            .zip(strategy_row.iter().zip(own_reach))
                        {
                            *regret = (*regret + action_value - node_value).max(0.0);
                            *strategy_sum += factors.iteration_weight * reach * strategy;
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
                        for (
                            (((regret, strategy_sum), &action_value), &node_value),
                            (&strategy, &reach),
                        ) in regret_row
                            .iter_mut()
                            .zip(strategy_sum_row)
                            .zip(action_value_row)
                            .zip(node_values)
                            .zip(strategy_row.iter().zip(own_reach))
                        {
                            let regret_discount = if *regret >= 0.0 {
                                factors.positive_regret_discount
                            } else {
                                factors.negative_regret_discount
                            };
                            *regret = *regret * regret_discount + action_value - node_value;
                            *strategy_sum =
                                *strategy_sum * factors.strategy_discount + reach * strategy;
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
                        for (
                            (((regret, strategy_sum), &action_value), &node_value),
                            (&strategy, &reach),
                        ) in regret_row
                            .iter_mut()
                            .zip(strategy_sum_row)
                            .zip(action_value_row)
                            .zip(node_values)
                            .zip(strategy_row.iter().zip(own_reach))
                        {
                            *regret = (*regret * factors.positive_regret_discount + action_value
                                - node_value)
                                .max(0.0);
                            *strategy_sum =
                                *strategy_sum * factors.strategy_discount + reach * strategy;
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
    let mut total = 0.0f32;
    let mut card_totals = [0.0f32; 52];
    for opponent in opponent_live_targets {
        let reach = opponent_reach[opponent.range_index as usize];
        if reach == 0.0 {
            continue;
        }
        total += reach;
        card_totals[opponent.first_card as usize] += reach;
        card_totals[opponent.second_card as usize] += reach;
    }
    out.fill(0.0);
    for own in own_live_targets {
        let own_index = own.range_index as usize;
        let same_reach = same_combo_indices[own_index]
            .map(|index| opponent_reach[index])
            .unwrap_or(0.0);
        out[own_index] =
            (total - card_totals[own.first_card as usize] - card_totals[own.second_card as usize]
                + same_reach)
                * scale;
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
    targets.sort_unstable_by_key(|target| target.strength);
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

fn terminal_side_range_targets_sorted_accumulate(
    opponent_targets_sorted: &[PreparedComboTarget],
    opponent_reach: &[f32],
    own_targets_sorted: &[PreparedComboTarget],
    same_combo_indices: &[Option<usize>],
    outcome_scale: f32,
    net_offset: f32,
    out: &mut [f32],
) {
    let mut total_sum = 0.0f32;
    let mut total_card_sums = [0.0f32; 52];
    for target in opponent_targets_sorted {
        add_target_reach_to_card_sums(
            *target,
            opponent_reach,
            &mut total_sum,
            &mut total_card_sums,
        );
    }

    let mut less_sum = 0.0f32;
    let mut less_card_sums = [0.0f32; 52];
    let mut opponent_cursor = 0usize;
    let mut own_cursor = 0usize;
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

        let mut equal_sum = 0.0f32;
        let mut equal_card_sums = [0.0f32; 52];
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
                .map(|index| opponent_reach[index])
                .unwrap_or(0.0);
            let less = non_blocked_target_reach(own_target, less_sum, &less_card_sums);
            let equal =
                non_blocked_target_reach(own_target, equal_sum, &equal_card_sums) + same_reach;
            let total =
                non_blocked_target_reach(own_target, total_sum, &total_card_sums) + same_reach;
            out[own_index] += outcome_scale * (2.0 * less + equal - total) + net_offset * total;
            own_cursor += 1;
        }
    }
}

fn terminal_side_river_targets_sorted_accumulate(
    opponent_targets_sorted: &[PreparedRiverTarget],
    opponent_reach: &[f32],
    own_targets_sorted: &[PreparedRiverTarget],
    same_combo_indices: &[Option<usize>],
    outcome_scale: f32,
    net_offset: f32,
    out: &mut [f32],
) {
    let mut total_sum = 0.0f32;
    let mut total_card_sums = [0.0f32; 52];
    for target in opponent_targets_sorted {
        add_river_target_reach_to_card_sums(
            *target,
            opponent_reach,
            &mut total_sum,
            &mut total_card_sums,
        );
    }

    let mut less_sum = 0.0f32;
    let mut less_card_sums = [0.0f32; 52];
    let mut opponent_cursor = 0usize;
    let mut own_cursor = 0usize;
    while own_cursor < own_targets_sorted.len() {
        let strength = own_targets_sorted[own_cursor].strength;
        while opponent_cursor < opponent_targets_sorted.len() {
            let opponent_target = opponent_targets_sorted[opponent_cursor];
            if opponent_target.strength >= strength {
                break;
            }
            add_river_target_reach_to_card_sums(
                opponent_target,
                opponent_reach,
                &mut less_sum,
                &mut less_card_sums,
            );
            opponent_cursor += 1;
        }

        let mut equal_sum = 0.0f32;
        let mut equal_card_sums = [0.0f32; 52];
        let mut equal_cursor = opponent_cursor;
        while equal_cursor < opponent_targets_sorted.len() {
            let opponent_target = opponent_targets_sorted[equal_cursor];
            if opponent_target.strength != strength {
                break;
            }
            add_river_target_reach_to_card_sums(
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
                .map(|index| opponent_reach[index])
                .unwrap_or(0.0);
            let less = non_blocked_river_target_reach(own_target, less_sum, &less_card_sums);
            let equal = non_blocked_river_target_reach(own_target, equal_sum, &equal_card_sums)
                + same_reach;
            let total = non_blocked_river_target_reach(own_target, total_sum, &total_card_sums)
                + same_reach;
            out[own_index] += outcome_scale * (2.0 * less + equal - total) + net_offset * total;
            own_cursor += 1;
        }
    }
}

#[inline(always)]
fn add_target_reach_to_card_sums(
    target: PreparedComboTarget,
    reach: &[f32],
    reach_sum: &mut f32,
    card_sums: &mut [f32; 52],
) {
    let value = reach[target.range_index as usize];
    if value == 0.0 {
        return;
    }
    *reach_sum += value;
    card_sums[target.first_card as usize] += value;
    card_sums[target.second_card as usize] += value;
}

#[inline(always)]
fn add_river_target_reach_to_card_sums(
    target: PreparedRiverTarget,
    reach: &[f32],
    reach_sum: &mut f32,
    card_sums: &mut [f32; 52],
) {
    let value = reach[target.range_index as usize];
    if value == 0.0 {
        return;
    }
    *reach_sum += value;
    let first = target.first_card as usize;
    let second = target.second_card as usize;
    card_sums[first] += value;
    card_sums[second] += value;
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
    let mut reach_sum = 0.0;
    let mut card_sums = [0.0f32; 52];
    for target in opponent_targets {
        add_target_reach_to_card_sums(*target, opponent_reach, &mut reach_sum, &mut card_sums);
    }
    for target in own_targets {
        let range_index = target.range_index as usize;
        let same_reach = same_combo_indices[range_index]
            .map(|index| opponent_reach[index])
            .unwrap_or(0.0);
        out[range_index] +=
            non_blocked_target_reach(*target, reach_sum, &card_sums) * offset + same_reach * offset;
    }
}

#[inline(always)]
fn non_blocked_target_reach(
    target: PreparedComboTarget,
    reach_sum: f32,
    card_sums: &[f32; 52],
) -> f32 {
    let first = target.first_card as usize;
    let second = target.second_card as usize;
    reach_sum - card_sums[first] - card_sums[second]
}

#[inline(always)]
fn non_blocked_river_target_reach(
    target: PreparedRiverTarget,
    reach_sum: f32,
    card_sums: &[f32; 52],
) -> f32 {
    let first = target.first_card as usize;
    let second = target.second_card as usize;
    reach_sum - card_sums[first] - card_sums[second]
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

fn reach_weighted_average(
    values: &[f32],
    own_reach: &[f32],
    own_total_weight: f32,
    opponent_total_weight: f32,
) -> f32 {
    if own_total_weight <= 0.0 || opponent_total_weight <= 0.0 {
        return 0.0;
    }
    values
        .iter()
        .zip(own_reach)
        .map(|(value, reach)| *value * *reach)
        .sum::<f32>()
        / (own_total_weight * opponent_total_weight)
}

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
        let expected_sum = expected_non_colliding_pot(&oop, &ip, &board, 1000);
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
        let expected_sum = expected_non_colliding_pot(&oop, &ip, &board, 1000);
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
        let expected_sum = expected_non_colliding_pot(&oop, &ip, &board, 1600);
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
        let expected_sum = expected_non_colliding_pot(&oop, &ip, &board, 650);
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
            iterations: 64,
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
}
