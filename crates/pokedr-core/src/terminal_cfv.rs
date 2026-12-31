use crate::cards::{Board, Card};
use crate::range::RangeSpec;
use crate::tree::{PublicNodeKind, PublicTree, TerminalReason};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrivateCombo {
    pub first: Card,
    pub second: Card,
}

#[derive(Debug, Clone)]
pub struct TerminalCfvInput {
    pub board: Board,
    pub hero_reach: Vec<f32>,
    pub villain_reach: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct TerminalCfvOutput {
    pub hero_values: Vec<f32>,
    pub villain_values: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct PreparedTerminalBoard {
    combos: Vec<PrivateCombo>,
    combo_index_lut: Box<[u16; 52 * 52]>,
    strengths: Vec<u64>,
    order: Vec<usize>,
}

const BOARD_CACHE_SHARDS: usize = 64;
const MAX_CACHED_BOARDS_PER_SHARD: usize = 512;

fn board_cache_shards() -> &'static [RwLock<HashMap<u64, Arc<PreparedTerminalBoard>>>] {
    static CACHE: OnceLock<Vec<RwLock<HashMap<u64, Arc<PreparedTerminalBoard>>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| {
        (0..BOARD_CACHE_SHARDS)
            .map(|_| RwLock::new(HashMap::with_capacity(64)))
            .collect()
    })
}

#[inline]
fn board_cache_shard(key: u64) -> &'static RwLock<HashMap<u64, Arc<PreparedTerminalBoard>>> {
    let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58;
    &board_cache_shards()[(h as usize) & (BOARD_CACHE_SHARDS - 1)]
}

fn unordered_five_card_key(board: &Board) -> u64 {
    board
        .cards()
        .iter()
        .fold(0u64, |key, card| key | (1u64 << card.index()))
}

#[derive(Debug, Clone)]
pub struct TerminalCfvScratch {
    prefix: Vec<f32>,
    hero_values: Vec<f32>,
    villain_values: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalCfvParallelSmoke {
    pub board_count: usize,
    pub calls: usize,
    pub threads: usize,
    pub prepare_elapsed_ms: f64,
    pub eval_elapsed_ms: f64,
    pub calls_per_second: f64,
    pub checksum: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalCfvTreePass {
    pub terminals: usize,
    pub board_evals: usize,
    pub threads: usize,
    pub prepare_elapsed_ms: f64,
    pub eval_elapsed_ms: f64,
    pub checksum: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalCfvBatchSmoke {
    pub columns: usize,
    pub batch_width: usize,
    pub threads: usize,
    pub baseline_elapsed_ms: f64,
    pub batch_elapsed_ms: f64,
    pub speedup: f64,
    pub max_delta: f32,
    pub baseline_checksum: f64,
    pub batch_checksum: f64,
}

#[derive(Debug, Clone)]
pub struct PreparedTerminalCfvSmoke {
    prepared: Vec<PreparedTerminalBoard>,
}

#[derive(Debug, Clone)]
struct PreparedTerminalCfvItem {
    prepared: PreparedTerminalBoard,
    oop_reach: Vec<f32>,
    ip_reach: Vec<f32>,
}

impl PreparedTerminalBoard {
    pub fn new(board: &Board) -> Result<Self, String> {
        let combos = live_combos(board)?;
        let mut combo_index_lut = Box::new([u16::MAX; 52 * 52]);
        for (index, combo) in combos.iter().enumerate() {
            let a = combo.first.index();
            let b = combo.second.index();
            let idx_u16 = index as u16;
            combo_index_lut[a * 52 + b] = idx_u16;
            combo_index_lut[b * 52 + a] = idx_u16;
        }
        let strengths = combo_strengths(board, &combos);
        let mut order = (0..combos.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|index| strengths[*index]);
        Ok(Self {
            combos,
            combo_index_lut,
            strengths,
            order,
        })
    }

    /// Return a cached `Arc<PreparedTerminalBoard>` for a 5-card board, computing it once
    /// and reusing it across subsequent subgame solves in the same process.
    pub fn cached(board: &Board) -> Result<Arc<Self>, String> {
        let key = unordered_five_card_key(board);
        let shard = board_cache_shard(key);
        if let Ok(guard) = shard.read() {
            if let Some(hit) = guard.get(&key) {
                return Ok(Arc::clone(hit));
            }
        }
        let prepared = Arc::new(Self::new(board)?);
        if let Ok(mut guard) = shard.write() {
            if guard.len() >= MAX_CACHED_BOARDS_PER_SHARD {
                guard.clear();
            }
            let entry = guard.entry(key).or_insert_with(|| Arc::clone(&prepared));
            return Ok(Arc::clone(entry));
        }
        Ok(prepared)
    }

    pub fn combos(&self) -> &[PrivateCombo] {
        &self.combos
    }

    pub fn combo(&self, index: usize) -> PrivateCombo {
        self.combos[index]
    }

    pub fn strength(&self, index: usize) -> u64 {
        self.strengths[index]
    }

    pub fn order(&self) -> &[usize] {
        &self.order
    }

    pub fn sort_indices_by_strength(&self, indices: &mut [u16]) {
        indices.sort_unstable_by_key(|index| self.strengths[*index as usize]);
    }

    #[inline(always)]
    pub fn combo_index(&self, first: Card, second: Card) -> Option<usize> {
        let idx = self.combo_index_lut[first.index() * 52 + second.index()];
        (idx != u16::MAX).then_some(idx as usize)
    }

    pub fn reach_from_range(&self, range: &RangeSpec) -> Vec<f32> {
        let mut reach = vec![0.0f32; self.combos.len()];
        for combo in range.combos() {
            if let Some(index) = self.combo_index(combo.first, combo.second) {
                reach[index] += combo.weight;
            }
        }
        reach
    }
}

impl PreparedTerminalCfvSmoke {
    pub fn new(flop: &Board) -> Result<Self, String> {
        if flop.cards().len() != 3 {
            return Err("terminal CFV smoke requires a three-card flop".to_string());
        }
        let boards = river_boards_from_flop(flop)?;
        let prepared = boards
            .iter()
            .map(PreparedTerminalBoard::new)
            .collect::<Result<Vec<_>, _>>()?;
        if prepared.is_empty() {
            return Err("no terminal boards generated".to_string());
        }
        Ok(Self { prepared })
    }

    pub fn board_count(&self) -> usize {
        self.prepared.len()
    }

    pub fn run(
        &self,
        calls: usize,
        requested_threads: usize,
    ) -> Result<TerminalCfvParallelSmoke, String> {
        let eval =
            run_terminal_cfv_parallel_smoke_prepared(&self.prepared, calls, requested_threads)?;
        Ok(TerminalCfvParallelSmoke {
            prepare_elapsed_ms: 0.0,
            ..eval
        })
    }
}

pub fn terminal_cfv_parallel_smoke(
    flop: &Board,
    calls: usize,
    requested_threads: usize,
) -> Result<TerminalCfvParallelSmoke, String> {
    if flop.cards().len() != 3 {
        return Err("terminal CFV smoke requires a three-card flop".to_string());
    }
    let started_prepare = Instant::now();
    let boards = river_boards_from_flop(flop)?;
    let prepared = boards
        .iter()
        .map(PreparedTerminalBoard::new)
        .collect::<Result<Vec<_>, _>>()?;
    let prepare_elapsed_ms = started_prepare.elapsed().as_secs_f64() * 1000.0;
    if prepared.is_empty() {
        return Err("no terminal boards generated".to_string());
    }
    let mut eval = run_terminal_cfv_parallel_smoke_prepared(&prepared, calls, requested_threads)?;
    eval.prepare_elapsed_ms = prepare_elapsed_ms;
    Ok(eval)
}

pub fn terminal_cfv_tree_pass(
    tree: &PublicTree,
    oop_range: &RangeSpec,
    ip_range: &RangeSpec,
    requested_threads: usize,
) -> Result<TerminalCfvTreePass, String> {
    let started_prepare = Instant::now();
    let river_boards = river_boards_from_flop(&tree.spot.board)?;
    let mut board_index_by_key = BTreeMap::new();
    let mut prepared = Vec::with_capacity(river_boards.len());
    for (index, board) in river_boards.iter().enumerate() {
        let prepared_board = PreparedTerminalBoard::new(board)?;
        let oop_reach = prepared_board.reach_from_range(oop_range);
        let ip_reach = prepared_board.reach_from_range(ip_range);
        board_index_by_key.insert(board_key(board), index);
        prepared.push(PreparedTerminalCfvItem {
            prepared: prepared_board,
            oop_reach,
            ip_reach,
        });
    }
    let mut board_indices = Vec::new();
    for node in &tree.nodes {
        let PublicNodeKind::Terminal { reason } = node.kind else {
            continue;
        };
        if !matches!(reason, TerminalReason::Showdown | TerminalReason::AllIn) {
            continue;
        }
        for board in terminal_boards(&node.state.board)? {
            let key = board_key(&board);
            let Some(index) = board_index_by_key.get(&key) else {
                return Err("terminal board is outside the flop river board cache".to_string());
            };
            board_indices.push(*index);
        }
    }
    let prepare_elapsed_ms = started_prepare.elapsed().as_secs_f64() * 1000.0;
    let board_evals = board_indices.len();
    if board_indices.is_empty() {
        return Ok(TerminalCfvTreePass {
            terminals: 0,
            board_evals: 0,
            threads: 0,
            prepare_elapsed_ms,
            eval_elapsed_ms: 0.0,
            checksum: 0.0,
        });
    }

    let available_threads = rayon::current_num_threads();
    let threads = if requested_threads == 0 {
        available_threads
    } else {
        requested_threads.min(available_threads)
    }
    .max(1)
    .min(board_indices.len());

    let started_eval = Instant::now();
    let checksum = (0..threads)
        .into_par_iter()
        .map(|thread_index| -> Result<f64, String> {
            let mut checksum = 0.0f64;
            let mut scratch = TerminalCfvScratch::new(&prepared[0].prepared);
            let mut task_index = thread_index;
            while task_index < board_indices.len() {
                let item = &prepared[board_indices[task_index]];
                terminal_cfv_prefix_blocker_into(
                    &item.prepared,
                    &item.oop_reach,
                    &item.ip_reach,
                    &mut scratch,
                )?;
                checksum += terminal_cfv_output_checksum(&scratch);
                task_index += threads;
            }
            Ok(checksum)
        })
        .try_reduce(|| 0.0f64, |left, right| Ok(left + right))?;
    let eval_elapsed_ms = started_eval.elapsed().as_secs_f64() * 1000.0;
    let terminals = tree
        .nodes
        .iter()
        .filter(|node| {
            matches!(
                node.kind,
                PublicNodeKind::Terminal {
                    reason: TerminalReason::Showdown | TerminalReason::AllIn
                }
            )
        })
        .count();

    Ok(TerminalCfvTreePass {
        terminals,
        board_evals,
        threads,
        prepare_elapsed_ms,
        eval_elapsed_ms,
        checksum,
    })
}

pub fn terminal_cfv_batch_smoke(
    board: &Board,
    columns: usize,
    batch_width: usize,
    requested_threads: usize,
) -> Result<TerminalCfvBatchSmoke, String> {
    let terminal_board = first_terminal_board(board)?;
    let prepared = PreparedTerminalBoard::new(&terminal_board)?;
    let combos = prepared.combos().len();
    let columns = columns.max(1);
    let batch_width = batch_width.max(1).min(columns);
    let available_threads = rayon::current_num_threads();
    let threads = if requested_threads == 0 {
        available_threads
    } else {
        requested_threads.min(available_threads)
    }
    .max(1)
    .min(columns);

    let mut hero_reaches = vec![0.0f32; columns * combos];
    let mut villain_reaches = vec![0.0f32; columns * combos];
    for column in 0..columns {
        let hero = deterministic_reach(
            combos,
            column * 11,
            17 + column % 7,
            0.25,
            0.0175 + (column % 5) as f32 * 0.001,
        );
        let villain = deterministic_reach(
            combos,
            7 + column * 13,
            23 + column % 11,
            0.50,
            0.01125 + (column % 3) as f32 * 0.001,
        );
        hero_reaches[column * combos..(column + 1) * combos].copy_from_slice(&hero);
        villain_reaches[column * combos..(column + 1) * combos].copy_from_slice(&villain);
    }

    let baseline_started = Instant::now();
    let baseline_parts = (0..threads)
        .into_par_iter()
        .map(
            |thread_index| -> Result<Vec<(usize, Vec<f32>, Vec<f32>)>, String> {
                let mut scratch = TerminalCfvScratch::new(&prepared);
                let mut outputs = Vec::new();
                let mut column = thread_index;
                while column < columns {
                    terminal_cfv_prefix_blocker_into(
                        &prepared,
                        &hero_reaches[column * combos..(column + 1) * combos],
                        &villain_reaches[column * combos..(column + 1) * combos],
                        &mut scratch,
                    )?;
                    outputs.push((
                        column,
                        scratch.hero_values.clone(),
                        scratch.villain_values.clone(),
                    ));
                    column += threads;
                }
                Ok(outputs)
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    let baseline_elapsed_ms = baseline_started.elapsed().as_secs_f64() * 1000.0;
    let mut baseline_hero = vec![0.0f32; columns * combos];
    let mut baseline_villain = vec![0.0f32; columns * combos];
    for part in baseline_parts {
        for (column, hero, villain) in part {
            baseline_hero[column * combos..(column + 1) * combos].copy_from_slice(&hero);
            baseline_villain[column * combos..(column + 1) * combos].copy_from_slice(&villain);
        }
    }

    let batch_started = Instant::now();
    let batch_ranges = (0..columns)
        .step_by(batch_width)
        .map(|start| (start, (start + batch_width).min(columns)))
        .collect::<Vec<_>>();
    let batch_parts = batch_ranges
        .into_par_iter()
        .map(|(start, end)| {
            let width = end - start;
            let mut hero_values = vec![0.0f32; width * combos];
            let mut villain_values = vec![0.0f32; width * combos];
            terminal_cfv_prefix_blocker_columns_into(
                &prepared,
                &hero_reaches[start * combos..end * combos],
                &villain_reaches[start * combos..end * combos],
                width,
                &mut hero_values,
                &mut villain_values,
            );
            (start, hero_values, villain_values)
        })
        .collect::<Vec<_>>();
    let batch_elapsed_ms = batch_started.elapsed().as_secs_f64() * 1000.0;
    let mut batch_hero = vec![0.0f32; columns * combos];
    let mut batch_villain = vec![0.0f32; columns * combos];
    for (start, hero, villain) in batch_parts {
        let width = hero.len() / combos;
        batch_hero[start * combos..(start + width) * combos].copy_from_slice(&hero);
        batch_villain[start * combos..(start + width) * combos].copy_from_slice(&villain);
    }

    let max_delta = baseline_hero
        .iter()
        .chain(&baseline_villain)
        .zip(batch_hero.iter().chain(&batch_villain))
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    let baseline_checksum =
        terminal_cfv_columns_checksum(&baseline_hero, &baseline_villain, combos);
    let batch_checksum = terminal_cfv_columns_checksum(&batch_hero, &batch_villain, combos);
    let speedup = if batch_elapsed_ms > 0.0 {
        baseline_elapsed_ms / batch_elapsed_ms
    } else {
        0.0
    };

    Ok(TerminalCfvBatchSmoke {
        columns,
        batch_width,
        threads,
        baseline_elapsed_ms,
        batch_elapsed_ms,
        speedup,
        max_delta,
        baseline_checksum,
        batch_checksum,
    })
}

fn run_terminal_cfv_parallel_smoke_prepared(
    prepared: &[PreparedTerminalBoard],
    calls: usize,
    requested_threads: usize,
) -> Result<TerminalCfvParallelSmoke, String> {
    let available_threads = rayon::current_num_threads();
    let threads = if requested_threads == 0 {
        available_threads
    } else {
        requested_threads.min(available_threads)
    }
    .max(1)
    .min(calls.max(1));

    let started_eval = Instant::now();
    let checksum = (0..threads)
        .into_par_iter()
        .map(|thread_index| -> Result<f64, String> {
            let combos = prepared[0].combos().len();
            let hero_reach = deterministic_reach(combos, 0, 17, 0.25, 0.03125);
            let villain_reach = deterministic_reach(combos, 7, 23, 0.50, 0.02125);
            let mut scratch = TerminalCfvScratch::new(&prepared[0]);
            let mut checksum = 0.0f64;
            let mut task = thread_index;
            while task < calls {
                checksum += run_terminal_cfv_smoke_call(
                    prepared,
                    &hero_reach,
                    &villain_reach,
                    &mut scratch,
                    task,
                    combos,
                    task % prepared.len(),
                )?;
                task += threads;
            }
            Ok(checksum)
        })
        .try_reduce(|| 0.0f64, |left, right| Ok(left + right))?;
    let eval_elapsed_ms = started_eval.elapsed().as_secs_f64() * 1000.0;
    let calls_per_second = if eval_elapsed_ms > 0.0 {
        calls as f64 / (eval_elapsed_ms / 1000.0)
    } else {
        0.0
    };

    Ok(TerminalCfvParallelSmoke {
        board_count: prepared.len(),
        calls,
        threads,
        prepare_elapsed_ms: 0.0,
        eval_elapsed_ms,
        calls_per_second,
        checksum,
    })
}

fn first_terminal_board(board: &Board) -> Result<Board, String> {
    if board.cards().len() == 5 {
        return Ok(board.clone());
    }
    terminal_boards(board)?
        .into_iter()
        .next()
        .ok_or_else(|| "no terminal boards generated".to_string())
}

fn run_terminal_cfv_smoke_call(
    prepared: &[PreparedTerminalBoard],
    hero_reach: &[f32],
    villain_reach: &[f32],
    scratch: &mut TerminalCfvScratch,
    task: usize,
    combos: usize,
    board_index: usize,
) -> Result<f64, String> {
    let board = &prepared[board_index];
    terminal_cfv_prefix_blocker_into(board, hero_reach, villain_reach, scratch)?;
    let sample = task % combos;
    Ok(scratch.hero_values[sample] as f64 * 0.5
        + scratch.villain_values[(sample * 37) % combos] as f64 * 0.25)
}

fn terminal_cfv_prefix_blocker_columns_into(
    prepared: &PreparedTerminalBoard,
    hero_reaches: &[f32],
    villain_reaches: &[f32],
    columns: usize,
    hero_values: &mut [f32],
    villain_values: &mut [f32],
) {
    side_values_prefix_blocker_columns_into(prepared, villain_reaches, columns, hero_values);
    side_values_prefix_blocker_columns_into(prepared, hero_reaches, columns, villain_values);
}

fn side_values_prefix_blocker_columns_into(
    prepared: &PreparedTerminalBoard,
    opponent_reaches: &[f32],
    columns: usize,
    values: &mut [f32],
) {
    let combos = prepared.combos.len();
    for column in 0..columns {
        side_values_strength_scan_into(
            prepared,
            &opponent_reaches[column * combos..(column + 1) * combos],
            &mut values[column * combos..(column + 1) * combos],
        );
    }
}

impl TerminalCfvScratch {
    pub fn new(prepared: &PreparedTerminalBoard) -> Self {
        let combos = prepared.combos.len();
        Self {
            prefix: vec![0.0; combos + 1],
            hero_values: vec![0.0; combos],
            villain_values: vec![0.0; combos],
        }
    }

    pub fn hero_values(&self) -> &[f32] {
        &self.hero_values
    }

    pub fn villain_values(&self) -> &[f32] {
        &self.villain_values
    }

    pub fn prefix_mut(&mut self) -> &mut [f32] {
        &mut self.prefix
    }
}

pub fn live_combos(board: &Board) -> Result<Vec<PrivateCombo>, String> {
    if board.cards().len() != 5 {
        return Err("terminal CFV requires a five-card board".to_string());
    }
    let deck = board.remaining_deck();
    let mut combos = Vec::with_capacity(deck.len() * (deck.len() - 1) / 2);
    for i in 0..deck.len() {
        for j in i + 1..deck.len() {
            combos.push(PrivateCombo {
                first: deck[i],
                second: deck[j],
            });
        }
    }
    Ok(combos)
}

pub fn terminal_cfv_bruteforce(input: &TerminalCfvInput) -> Result<TerminalCfvOutput, String> {
    let prepared = PreparedTerminalBoard::new(&input.board)?;
    terminal_cfv_bruteforce_prepared(&prepared, input)
}

pub fn terminal_cfv_bruteforce_prepared(
    prepared: &PreparedTerminalBoard,
    input: &TerminalCfvInput,
) -> Result<TerminalCfvOutput, String> {
    let combos = &prepared.combos;
    let strengths = &prepared.strengths;
    validate_reach(input, combos.len())?;
    let mut hero_values = vec![0.0; combos.len()];
    let mut villain_values = vec![0.0; combos.len()];
    for hero in 0..combos.len() {
        for villain in 0..combos.len() {
            if combos[hero].collides(combos[villain]) {
                continue;
            }
            let payoff = compare_strength(strengths[hero], strengths[villain]) as f32;
            hero_values[hero] += input.villain_reach[villain] * payoff;
            villain_values[villain] -= input.hero_reach[hero] * payoff;
        }
    }
    Ok(TerminalCfvOutput {
        hero_values,
        villain_values,
    })
}

pub fn terminal_cfv_prefix_blocker(input: &TerminalCfvInput) -> Result<TerminalCfvOutput, String> {
    let prepared = PreparedTerminalBoard::new(&input.board)?;
    terminal_cfv_prefix_blocker_prepared(&prepared, input)
}

pub fn terminal_cfv_prefix_blocker_prepared(
    prepared: &PreparedTerminalBoard,
    input: &TerminalCfvInput,
) -> Result<TerminalCfvOutput, String> {
    let combos = &prepared.combos;
    validate_reach(input, combos.len())?;
    let mut scratch = TerminalCfvScratch::new(prepared);
    terminal_cfv_prefix_blocker_into(
        prepared,
        &input.hero_reach,
        &input.villain_reach,
        &mut scratch,
    )?;
    Ok(TerminalCfvOutput {
        hero_values: scratch.hero_values,
        villain_values: scratch.villain_values,
    })
}

pub fn terminal_cfv_prefix_blocker_into(
    prepared: &PreparedTerminalBoard,
    hero_reach: &[f32],
    villain_reach: &[f32],
    scratch: &mut TerminalCfvScratch,
) -> Result<(), String> {
    let combos = &prepared.combos;
    if hero_reach.len() != combos.len() || villain_reach.len() != combos.len() {
        return Err(format!("reach vectors must have {} entries", combos.len()));
    }
    side_values_prefix_blocker_into(
        prepared,
        villain_reach,
        scratch.prefix.as_mut_slice(),
        &mut scratch.hero_values,
    );
    side_values_prefix_blocker_into(
        prepared,
        hero_reach,
        scratch.prefix.as_mut_slice(),
        &mut scratch.villain_values,
    );
    Ok(())
}

pub fn terminal_cfv_prefix_blocker_targets_into(
    prepared: &PreparedTerminalBoard,
    hero_reach: &[f32],
    villain_reach: &[f32],
    hero_targets: &[Option<usize>],
    villain_targets: &[Option<usize>],
    scratch: &mut TerminalCfvScratch,
) -> Result<(), String> {
    let combos = &prepared.combos;
    if hero_reach.len() != combos.len() || villain_reach.len() != combos.len() {
        return Err(format!("reach vectors must have {} entries", combos.len()));
    }
    side_values_prefix_blocker_targets_into(
        prepared,
        villain_reach,
        hero_targets,
        scratch.prefix.as_mut_slice(),
        &mut scratch.hero_values,
    );
    side_values_prefix_blocker_targets_into(
        prepared,
        hero_reach,
        villain_targets,
        scratch.prefix.as_mut_slice(),
        &mut scratch.villain_values,
    );
    Ok(())
}

pub fn terminal_cfv_prefix_blocker_board_targets_into(
    prepared: &PreparedTerminalBoard,
    hero_reach: &[f32],
    villain_reach: &[f32],
    hero_targets: &[u16],
    villain_targets: &[u16],
    scratch: &mut TerminalCfvScratch,
) -> Result<(), String> {
    let combos = &prepared.combos;
    if hero_reach.len() != combos.len() || villain_reach.len() != combos.len() {
        return Err(format!("reach vectors must have {} entries", combos.len()));
    }
    terminal_side_values_prefix_blocker_board_targets_into(
        prepared,
        villain_reach,
        hero_targets,
        scratch.prefix.as_mut_slice(),
        &mut scratch.hero_values,
    )?;
    terminal_side_values_prefix_blocker_board_targets_into(
        prepared,
        hero_reach,
        villain_targets,
        scratch.prefix.as_mut_slice(),
        &mut scratch.villain_values,
    )?;
    Ok(())
}

pub fn terminal_cfv_prefix_blocker_sorted_board_targets_into(
    prepared: &PreparedTerminalBoard,
    hero_reach: &[f32],
    villain_reach: &[f32],
    hero_targets_sorted_by_strength: &[u16],
    villain_targets_sorted_by_strength: &[u16],
    scratch: &mut TerminalCfvScratch,
) -> Result<(), String> {
    let combos = &prepared.combos;
    if hero_reach.len() != combos.len() || villain_reach.len() != combos.len() {
        return Err(format!("reach vectors must have {} entries", combos.len()));
    }
    side_values_strength_scan_sorted_targets_into(
        prepared,
        villain_reach,
        hero_targets_sorted_by_strength,
        &mut scratch.hero_values,
    );
    side_values_strength_scan_sorted_targets_into(
        prepared,
        hero_reach,
        villain_targets_sorted_by_strength,
        &mut scratch.villain_values,
    );
    Ok(())
}

pub fn terminal_cfv_sparse_targets_into(
    prepared: &PreparedTerminalBoard,
    hero_reach: &[f32],
    villain_reach: &[f32],
    hero_nonzero: &[u16],
    villain_nonzero: &[u16],
    hero_targets: &[Option<usize>],
    villain_targets: &[Option<usize>],
    scratch: &mut TerminalCfvScratch,
) -> Result<(), String> {
    let combos = &prepared.combos;
    if hero_reach.len() != combos.len() || villain_reach.len() != combos.len() {
        return Err(format!("reach vectors must have {} entries", combos.len()));
    }
    side_values_sparse_targets_into(
        prepared,
        villain_reach,
        villain_nonzero,
        hero_targets,
        &mut scratch.hero_values,
    );
    side_values_sparse_targets_into(
        prepared,
        hero_reach,
        hero_nonzero,
        villain_targets,
        &mut scratch.villain_values,
    );
    Ok(())
}

pub fn terminal_cfv_sparse_board_targets_into(
    prepared: &PreparedTerminalBoard,
    hero_reach: &[f32],
    villain_reach: &[f32],
    hero_nonzero: &[u16],
    villain_nonzero: &[u16],
    hero_targets: &[u16],
    villain_targets: &[u16],
    scratch: &mut TerminalCfvScratch,
) -> Result<(), String> {
    let combos = &prepared.combos;
    if hero_reach.len() != combos.len() || villain_reach.len() != combos.len() {
        return Err(format!("reach vectors must have {} entries", combos.len()));
    }
    terminal_side_values_sparse_board_targets_into(
        prepared,
        villain_reach,
        villain_nonzero,
        hero_targets,
        &mut scratch.hero_values,
    )?;
    terminal_side_values_sparse_board_targets_into(
        prepared,
        hero_reach,
        hero_nonzero,
        villain_targets,
        &mut scratch.villain_values,
    )?;
    Ok(())
}

pub fn terminal_side_values_sparse_board_targets_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    opponent_nonzero: &[u16],
    targets: &[u16],
    values: &mut [f32],
) -> Result<(), String> {
    let combos = &prepared.combos;
    if opponent_reach.len() != combos.len() {
        return Err(format!("reach vector must have {} entries", combos.len()));
    }
    if values.len() != combos.len() {
        return Err(format!("values vector must have {} entries", combos.len()));
    }
    side_values_sparse_board_targets_into(
        prepared,
        opponent_reach,
        opponent_nonzero,
        targets,
        values,
    );
    Ok(())
}

pub fn terminal_side_values_prefix_blocker_board_targets_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    targets: &[u16],
    prefix: &mut [f32],
    values: &mut [f32],
) -> Result<(), String> {
    let combos = &prepared.combos;
    if opponent_reach.len() != combos.len() {
        return Err(format!("reach vector must have {} entries", combos.len()));
    }
    if prefix.len() != combos.len() + 1 {
        return Err(format!(
            "prefix vector must have {} entries",
            combos.len() + 1
        ));
    }
    if values.len() != combos.len() {
        return Err(format!("values vector must have {} entries", combos.len()));
    }
    side_values_prefix_blocker_board_targets_into(
        prepared,
        opponent_reach,
        targets,
        prefix,
        values,
    );
    Ok(())
}

pub fn terminal_side_values_prefix_blocker_sorted_board_targets_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    targets_sorted_by_strength: &[u16],
    values: &mut [f32],
) -> Result<(), String> {
    let combos = &prepared.combos;
    if opponent_reach.len() != combos.len() {
        return Err(format!("reach vector must have {} entries", combos.len()));
    }
    if values.len() != combos.len() {
        return Err(format!("values vector must have {} entries", combos.len()));
    }
    side_values_strength_scan_sorted_targets_into(
        prepared,
        opponent_reach,
        targets_sorted_by_strength,
        values,
    );
    Ok(())
}

fn side_values_prefix_blocker_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    _prefix: &mut [f32],
    values: &mut [f32],
) {
    side_values_strength_scan_into(prepared, opponent_reach, values);
}

fn side_values_sparse_targets_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    opponent_nonzero: &[u16],
    targets: &[Option<usize>],
    values: &mut [f32],
) {
    for target in targets.iter().flatten() {
        let hero = *target;
        let hero_combo = prepared.combos[hero];
        let hero_strength = prepared.strengths[hero];
        let mut value = 0.0f32;
        for opponent in opponent_nonzero {
            let villain = *opponent as usize;
            if hero_combo.collides(prepared.combos[villain]) {
                continue;
            }
            value += opponent_reach[villain]
                * compare_strength(hero_strength, prepared.strengths[villain]) as f32;
        }
        values[hero] = value;
    }
}

fn side_values_sparse_board_targets_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    opponent_nonzero: &[u16],
    targets: &[u16],
    values: &mut [f32],
) {
    for target in targets {
        let hero = *target as usize;
        let hero_combo = prepared.combos[hero];
        let hero_strength = prepared.strengths[hero];
        let mut value = 0.0f32;
        for opponent in opponent_nonzero {
            let villain = *opponent as usize;
            if hero_combo.collides(prepared.combos[villain]) {
                continue;
            }
            value += opponent_reach[villain]
                * compare_strength(hero_strength, prepared.strengths[villain]) as f32;
        }
        values[hero] = value;
    }
}

fn side_values_prefix_blocker_targets_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    _targets: &[Option<usize>],
    _prefix: &mut [f32],
    values: &mut [f32],
) {
    side_values_strength_scan_into(prepared, opponent_reach, values);
}

fn side_values_prefix_blocker_board_targets_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    _targets: &[u16],
    _prefix: &mut [f32],
    values: &mut [f32],
) {
    side_values_strength_scan_into(prepared, opponent_reach, values);
}

fn side_values_strength_scan_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    values: &mut [f32],
) {
    values.fill(0.0);

    let mut reach_sum = 0.0f32;
    let mut card_sums = [0.0f32; 52];
    let mut opponent_cursor = 0usize;
    for &hero in &prepared.order {
        let hero_strength = prepared.strengths[hero];
        while opponent_cursor < prepared.order.len() {
            let opponent = prepared.order[opponent_cursor];
            if prepared.strengths[opponent] >= hero_strength {
                break;
            }
            add_reach_to_card_sums(
                prepared.combos[opponent],
                opponent_reach[opponent],
                &mut reach_sum,
                &mut card_sums,
            );
            opponent_cursor += 1;
        }
        values[hero] += non_blocked_reach(prepared.combos[hero], reach_sum, &card_sums);
    }

    reach_sum = 0.0;
    card_sums = [0.0f32; 52];
    opponent_cursor = prepared.order.len();
    for &hero in prepared.order.iter().rev() {
        let hero_strength = prepared.strengths[hero];
        while opponent_cursor > 0 {
            let opponent = prepared.order[opponent_cursor - 1];
            if prepared.strengths[opponent] <= hero_strength {
                break;
            }
            add_reach_to_card_sums(
                prepared.combos[opponent],
                opponent_reach[opponent],
                &mut reach_sum,
                &mut card_sums,
            );
            opponent_cursor -= 1;
        }
        values[hero] -= non_blocked_reach(prepared.combos[hero], reach_sum, &card_sums);
    }
}

fn side_values_strength_scan_sorted_targets_into(
    prepared: &PreparedTerminalBoard,
    opponent_reach: &[f32],
    targets_sorted_by_strength: &[u16],
    values: &mut [f32],
) {
    let mut reach_sum = 0.0f64;
    let mut card_sums = [0.0f64; 52];
    let mut opponent_cursor = 0usize;
    for &hero_u16 in targets_sorted_by_strength {
        let hero = hero_u16 as usize;
        let hero_strength = prepared.strengths[hero];
        while opponent_cursor < prepared.order.len() {
            let opponent = prepared.order[opponent_cursor];
            if prepared.strengths[opponent] >= hero_strength {
                break;
            }
            let r = opponent_reach[opponent] as f64;
            let c = prepared.combos[opponent];
            reach_sum += r;
            card_sums[c.first.index()] += r;
            card_sums[c.second.index()] += r;
            opponent_cursor += 1;
        }
        let hc = prepared.combos[hero];
        let win = reach_sum - (card_sums[hc.first.index()] + card_sums[hc.second.index()]);
        values[hero] = win as f32;
    }

    reach_sum = 0.0;
    card_sums = [0.0f64; 52];
    opponent_cursor = prepared.order.len();
    for &hero_u16 in targets_sorted_by_strength.iter().rev() {
        let hero = hero_u16 as usize;
        let hero_strength = prepared.strengths[hero];
        while opponent_cursor > 0 {
            let opponent = prepared.order[opponent_cursor - 1];
            if prepared.strengths[opponent] <= hero_strength {
                break;
            }
            let r = opponent_reach[opponent] as f64;
            let c = prepared.combos[opponent];
            reach_sum += r;
            card_sums[c.first.index()] += r;
            card_sums[c.second.index()] += r;
            opponent_cursor -= 1;
        }
        let hc = prepared.combos[hero];
        let lose = reach_sum - (card_sums[hc.first.index()] + card_sums[hc.second.index()]);
        values[hero] = ((values[hero] as f64) - lose) as f32;
    }
}

fn add_reach_to_card_sums(
    combo: PrivateCombo,
    reach: f32,
    reach_sum: &mut f32,
    card_sums: &mut [f32; 52],
) {
    *reach_sum += reach;
    card_sums[combo.first.index()] += reach;
    card_sums[combo.second.index()] += reach;
}

fn non_blocked_reach(combo: PrivateCombo, reach_sum: f32, card_sums: &[f32; 52]) -> f32 {
    reach_sum - card_sums[combo.first.index()] - card_sums[combo.second.index()]
}

fn validate_reach(input: &TerminalCfvInput, combos: usize) -> Result<(), String> {
    if input.hero_reach.len() != combos || input.villain_reach.len() != combos {
        return Err(format!(
            "reach vectors must have {combos} entries for this board"
        ));
    }
    Ok(())
}

fn river_boards_from_flop(flop: &Board) -> Result<Vec<Board>, String> {
    let deck = flop.remaining_deck();
    let mut boards = Vec::with_capacity(deck.len() * (deck.len() - 1) / 2);
    for turn_index in 0..deck.len() {
        for river_index in turn_index + 1..deck.len() {
            let board = flop.push(deck[turn_index])?.push(deck[river_index])?;
            boards.push(board);
        }
    }
    Ok(boards)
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
        3 => river_boards_from_flop(board),
        other => Err(format!(
            "terminal CFV requires a flop, turn, or river board, got {other} cards"
        )),
    }
}

fn board_key(board: &Board) -> u64 {
    let mut key = 0u64;
    for card in board.cards() {
        key |= 1u64 << card.index();
    }
    key
}

fn terminal_cfv_output_checksum(scratch: &TerminalCfvScratch) -> f64 {
    scratch
        .hero_values
        .iter()
        .chain(scratch.villain_values.iter())
        .enumerate()
        .map(|(index, value)| *value as f64 * (index as f64 + 1.0))
        .sum()
}

fn terminal_cfv_columns_checksum(
    hero_values: &[f32],
    villain_values: &[f32],
    combos: usize,
) -> f64 {
    hero_values
        .chunks(combos)
        .chain(villain_values.chunks(combos))
        .enumerate()
        .map(|(column, values)| {
            values
                .iter()
                .enumerate()
                .map(|(index, value)| *value as f64 * (column as f64 + 1.0) * (index as f64 + 1.0))
                .sum::<f64>()
        })
        .sum()
}

fn deterministic_reach(
    combos: usize,
    offset: usize,
    period: usize,
    base: f32,
    step: f32,
) -> Vec<f32> {
    (0..combos)
        .map(|index| base + ((index + offset) % period) as f32 * step)
        .collect()
}

/// Evaluate the exact 7-card Texas Hold'em hand strength (higher is stronger).
pub fn evaluate_7_cards(cards: [Card; 7]) -> u64 {
    let mut acc = SevenCardAccum::new();
    for c in cards {
        acc.add(c);
    }
    acc.rank()
}

/// Evaluate the exact 6-card Texas Hold'em hand strength (higher is stronger).
pub fn evaluate_6_cards(cards: [Card; 6]) -> u64 {
    let mut acc = SevenCardAccum::new();
    for c in cards {
        acc.add(c);
    }
    acc.rank()
}

/// Evaluate the exact 5-card Texas Hold'em hand strength (higher is stronger).
pub fn evaluate_5_cards(cards: [Card; 5]) -> u64 {
    let mut acc = SevenCardAccum::new();
    for c in cards {
        acc.add(c);
    }
    acc.rank()
}

/// Batch-evaluate exact 7-card strengths for many hole-card pairs against a fixed 5-card board
/// (pre-accumulating the 5 board cards once; ~3x faster than calling `evaluate_7_cards` per combo).
/// Writes `0` for any hole-card pair that collides with `board5`.
pub fn evaluate_7_cards_batch(board5: [Card; 5], holes: &[(Card, Card)], out: &mut [u32]) {
    debug_assert_eq!(holes.len(), out.len());
    let mut board_acc = SevenCardAccum::new();
    let mut board_mask = 0u64;
    for c in board5 {
        board_acc.add(c);
        board_mask |= 1u64 << c.index();
    }
    for (dst, &(c1, c2)) in out.iter_mut().zip(holes) {
        if (board_mask & ((1u64 << c1.index()) | (1u64 << c2.index()))) != 0 {
            *dst = 0;
            continue;
        }
        let mut acc = board_acc;
        acc.add(c1);
        acc.add(c2);
        *dst = acc.rank() as u32;
    }
}

/// Batch-evaluate exact 6-card strengths for many hole-card pairs against a fixed 4-card board.
/// Writes `0` for any hole-card pair that collides with `board4`.
pub fn evaluate_6_cards_batch(board4: [Card; 4], holes: &[(Card, Card)], out: &mut [u32]) {
    debug_assert_eq!(holes.len(), out.len());
    let mut board_acc = SevenCardAccum::new();
    let mut board_mask = 0u64;
    for c in board4 {
        board_acc.add(c);
        board_mask |= 1u64 << c.index();
    }
    for (dst, &(c1, c2)) in out.iter_mut().zip(holes) {
        if (board_mask & ((1u64 << c1.index()) | (1u64 << c2.index()))) != 0 {
            *dst = 0;
            continue;
        }
        let mut acc = board_acc;
        acc.add(c1);
        acc.add(c2);
        *dst = acc.rank() as u32;
    }
}

/// Batch-evaluate exact 5-card strengths for many hole-card pairs against a fixed 3-card flop.
/// Writes `0` for any hole-card pair that collides with `board3`.
pub fn evaluate_5_cards_batch(board3: [Card; 3], holes: &[(Card, Card)], out: &mut [u32]) {
    debug_assert_eq!(holes.len(), out.len());
    let mut board_acc = SevenCardAccum::new();
    let mut board_mask = 0u64;
    for c in board3 {
        board_acc.add(c);
        board_mask |= 1u64 << c.index();
    }
    for (dst, &(c1, c2)) in out.iter_mut().zip(holes) {
        if (board_mask & ((1u64 << c1.index()) | (1u64 << c2.index()))) != 0 {
            *dst = 0;
            continue;
        }
        let mut acc = board_acc;
        acc.add(c1);
        acc.add(c2);
        *dst = acc.rank() as u32;
    }
}

fn combo_strengths(board: &Board, combos: &[PrivateCombo]) -> Vec<u64> {
    let mut board_acc = SevenCardAccum::new();
    for card in board.cards() {
        board_acc.add(*card);
    }
    combos
        .iter()
        .map(|combo| {
            let mut acc = board_acc;
            acc.add(combo.first);
            acc.add(combo.second);
            acc.rank()
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Default)]
struct SevenCardAccum {
    rank_counts: [u8; 13],
    count_to_rank_mask: [u16; 5],
    suit_rank_masks: [u16; 4],
    rank_mask: u16,
}

impl SevenCardAccum {
    fn new() -> Self {
        Self::default()
    }

    fn add(&mut self, card: Card) {
        let rank = card.rank.index();
        let bit = 1u16 << rank;
        self.rank_mask |= bit;
        self.suit_rank_masks[card.suit.index()] |= bit;

        let previous = self.rank_counts[rank] as usize;
        self.rank_counts[rank] += 1;
        if previous >= 2 {
            self.count_to_rank_mask[previous] &= !bit;
        }
        let current = previous + 1;
        if current >= 2 {
            self.count_to_rank_mask[current] |= bit;
        }
    }

    fn rank(self) -> u64 {
        let flush_mask = self.flush_mask();
        if let Some(flush_mask) = flush_mask {
            if let Some(high) = straight_high_from_mask(flush_mask) {
                return pack(8, &[high]);
            }
        }

        let quads = self.count_to_rank_mask[4];
        if quads != 0 {
            let quad = highest_rank(quads);
            let kicker = highest_rank(self.rank_mask & !quads);
            return pack(7, &[quad, kicker]);
        }

        let trips = self.count_to_rank_mask[3];
        let pairs = self.count_to_rank_mask[2];
        if trips.count_ones() >= 2 {
            let set = highest_rank(trips);
            let pair = highest_rank(trips & !(1u16 << rank_index(set)));
            return pack(6, &[set, pair]);
        }
        if trips != 0 && pairs != 0 {
            return pack(6, &[highest_rank(trips), highest_rank(pairs)]);
        }

        if let Some(flush_mask) = flush_mask {
            return pack_mask(5, flush_mask, 5);
        }

        if let Some(high) = straight_high_from_mask(self.rank_mask) {
            return pack(4, &[high]);
        }

        if trips != 0 {
            return pack_masks(3, trips, self.rank_mask & !trips, 2);
        }

        if pairs.count_ones() >= 2 {
            let top_pairs = keep_top_n(pairs, 2);
            return pack_masks(2, top_pairs, self.rank_mask & !top_pairs, 1);
        }

        if pairs != 0 {
            return pack_masks(1, pairs, self.rank_mask & !pairs, 3);
        }

        pack_mask(0, self.rank_mask, 5)
    }

    fn flush_mask(self) -> Option<u16> {
        self.suit_rank_masks
            .into_iter()
            .find(|mask| mask.count_ones() >= 5)
    }
}

fn straight_high_from_mask(mask: u16) -> Option<u8> {
    const WHEEL: u16 = (1 << 12) | 0b1111;
    for high_index in (4usize..=12).rev() {
        let straight = 0b1_1111u16 << (high_index - 4);
        if mask & straight == straight {
            return Some(rank_value(high_index));
        }
    }
    if mask & WHEEL == WHEEL {
        return Some(5);
    }
    None
}

fn pack(category: u8, ranks: &[u8]) -> u64 {
    let mut value = category as u64;
    for rank in ranks {
        value = (value << 4) | *rank as u64;
    }
    value << (4 * (5 - ranks.len()))
}

fn pack_mask(category: u8, mask: u16, count: usize) -> u64 {
    let mut ranks = [0u8; 5];
    let mut written = 0usize;
    for rank in ranks_desc(mask) {
        ranks[written] = rank;
        written += 1;
        if written == count {
            break;
        }
    }
    pack(category, &ranks[..written])
}

fn pack_masks(category: u8, primary_mask: u16, kicker_mask: u16, kicker_count: usize) -> u64 {
    let mut ranks = [0u8; 5];
    let mut written = 0usize;
    for rank in ranks_desc(primary_mask) {
        ranks[written] = rank;
        written += 1;
    }
    for rank in ranks_desc(kicker_mask) {
        ranks[written] = rank;
        written += 1;
        if written == primary_mask.count_ones() as usize + kicker_count {
            break;
        }
    }
    pack(category, &ranks[..written])
}

fn keep_top_n(mask: u16, count: usize) -> u16 {
    let mut kept = 0u16;
    let mut written = 0usize;
    for index in (0usize..13).rev() {
        let bit = 1u16 << index;
        if mask & bit == 0 {
            continue;
        }
        kept |= bit;
        written += 1;
        if written == count {
            break;
        }
    }
    kept
}

fn highest_rank(mask: u16) -> u8 {
    rank_value(15 - mask.leading_zeros() as usize)
}

fn rank_value(index: usize) -> u8 {
    index as u8 + 2
}

fn rank_index(value: u8) -> usize {
    (value - 2) as usize
}

fn ranks_desc(mask: u16) -> impl Iterator<Item = u8> {
    (0usize..13)
        .rev()
        .filter(move |index| mask & (1u16 << index) != 0)
        .map(rank_value)
}

fn compare_strength(hero: u64, villain: u64) -> i8 {
    match hero.cmp(&villain) {
        Ordering::Greater => 1,
        Ordering::Equal => 0,
        Ordering::Less => -1,
    }
}

impl PrivateCombo {
    fn collides(self, other: Self) -> bool {
        self.first == other.first
            || self.first == other.second
            || self.second == other.first
            || self.second == other.second
    }

    #[allow(dead_code)]
    fn key(self) -> u64 {
        private_combo_key(self.first, self.second)
    }
}

#[allow(dead_code)]
fn private_combo_key(first: Card, second: Card) -> u64 {
    (1u64 << first.index()) | (1u64 << second.index())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn accumulator_strength_matches_slow_best_of_seven_for_terminal_board() {
        let board = Board::from_str("As7h2c2d2h").unwrap();
        let combos = live_combos(&board).unwrap();
        let fast = combo_strengths(&board, &combos);
        for (index, combo) in combos.iter().enumerate() {
            let cards = [
                combo.first,
                combo.second,
                board.cards()[0],
                board.cards()[1],
                board.cards()[2],
                board.cards()[3],
                board.cards()[4],
            ];
            assert_eq!(
                fast[index],
                slow_best_7_card_strength(cards),
                "combo={combo:?}"
            );
        }
    }

    #[test]
    fn prefix_blocker_matches_bruteforce() {
        let board = Board::from_str("As7h2c2d2h").unwrap();
        let combos = live_combos(&board).unwrap();
        let hero_reach = (0..combos.len())
            .map(|index| 0.25 + (index % 17) as f32 * 0.03125)
            .collect();
        let villain_reach = (0..combos.len())
            .map(|index| 0.5 + (index % 23) as f32 * 0.02125)
            .collect();
        let input = TerminalCfvInput {
            board,
            hero_reach,
            villain_reach,
        };
        let brute = terminal_cfv_bruteforce(&input).unwrap();
        let fast = terminal_cfv_prefix_blocker(&input).unwrap();
        let max_delta = brute
            .hero_values
            .iter()
            .chain(&brute.villain_values)
            .zip(fast.hero_values.iter().chain(&fast.villain_values))
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(max_delta < 2e-3, "max_delta={max_delta}");
    }

    #[test]
    fn prefix_blocker_into_reuses_scratch_for_repeated_calls() {
        let board = Board::from_str("As7h2c2d2h").unwrap();
        let prepared = PreparedTerminalBoard::new(&board).unwrap();
        let combos = prepared.combos().len();
        let hero_reach = (0..combos)
            .map(|index| 0.25 + (index % 17) as f32 * 0.03125)
            .collect::<Vec<_>>();
        let villain_reach = (0..combos)
            .map(|index| 0.5 + (index % 23) as f32 * 0.02125)
            .collect::<Vec<_>>();
        let mut scratch = TerminalCfvScratch::new(&prepared);

        terminal_cfv_prefix_blocker_into(&prepared, &hero_reach, &villain_reach, &mut scratch)
            .unwrap();
        let expected_hero = scratch.hero_values.clone();
        let expected_villain = scratch.villain_values.clone();
        let prefix_capacity = scratch.prefix.capacity();
        let hero_capacity = scratch.hero_values.capacity();
        let villain_capacity = scratch.villain_values.capacity();

        for _ in 0..16 {
            terminal_cfv_prefix_blocker_into(&prepared, &hero_reach, &villain_reach, &mut scratch)
                .unwrap();
            assert_eq!(scratch.hero_values, expected_hero);
            assert_eq!(scratch.villain_values, expected_villain);
            assert_eq!(scratch.prefix.capacity(), prefix_capacity);
            assert_eq!(scratch.hero_values.capacity(), hero_capacity);
            assert_eq!(scratch.villain_values.capacity(), villain_capacity);
        }
    }

    #[test]
    fn prefix_blocker_targets_match_full_values_on_requested_combos() {
        let board = Board::from_str("As7h2c2d2h").unwrap();
        let prepared = PreparedTerminalBoard::new(&board).unwrap();
        let combos = prepared.combos().len();
        let hero_reach = (0..combos)
            .map(|index| 0.25 + (index % 17) as f32 * 0.03125)
            .collect::<Vec<_>>();
        let villain_reach = (0..combos)
            .map(|index| 0.5 + (index % 23) as f32 * 0.02125)
            .collect::<Vec<_>>();
        let hero_targets = (0..32)
            .map(|index| Some((index * 19) % combos))
            .collect::<Vec<_>>();
        let villain_targets = (0..32)
            .map(|index| Some((index * 31 + 7) % combos))
            .collect::<Vec<_>>();

        let mut full = TerminalCfvScratch::new(&prepared);
        terminal_cfv_prefix_blocker_into(&prepared, &hero_reach, &villain_reach, &mut full)
            .unwrap();
        let mut subset = TerminalCfvScratch::new(&prepared);
        terminal_cfv_prefix_blocker_targets_into(
            &prepared,
            &hero_reach,
            &villain_reach,
            &hero_targets,
            &villain_targets,
            &mut subset,
        )
        .unwrap();
        let mut board_subset = TerminalCfvScratch::new(&prepared);
        terminal_cfv_prefix_blocker_board_targets_into(
            &prepared,
            &hero_reach,
            &villain_reach,
            &flatten_targets(&hero_targets),
            &flatten_targets(&villain_targets),
            &mut board_subset,
        )
        .unwrap();

        for target in hero_targets.iter().flatten() {
            assert_eq!(subset.hero_values[*target], full.hero_values[*target]);
            assert_eq!(board_subset.hero_values[*target], full.hero_values[*target]);
        }
        for target in villain_targets.iter().flatten() {
            assert_eq!(subset.villain_values[*target], full.villain_values[*target]);
            assert_eq!(
                board_subset.villain_values[*target],
                full.villain_values[*target]
            );
        }
    }

    #[test]
    fn sparse_targets_match_full_values_on_requested_combos() {
        let board = Board::from_str("As7h2c2d2h").unwrap();
        let prepared = PreparedTerminalBoard::new(&board).unwrap();
        let combos = prepared.combos().len();
        let mut hero_reach = vec![0.0f32; combos];
        let mut villain_reach = vec![0.0f32; combos];
        let hero_nonzero = [3u16, 97, 251, 509];
        let villain_nonzero = [11u16, 173, 431];
        for index in hero_nonzero {
            hero_reach[index as usize] = 0.25 + index as f32 * 0.001;
        }
        for index in villain_nonzero {
            villain_reach[index as usize] = 0.5 + index as f32 * 0.001;
        }
        let hero_targets = (0..32)
            .map(|index| Some((index * 19) % combos))
            .collect::<Vec<_>>();
        let villain_targets = (0..32)
            .map(|index| Some((index * 31 + 7) % combos))
            .collect::<Vec<_>>();

        let mut full = TerminalCfvScratch::new(&prepared);
        terminal_cfv_prefix_blocker_into(&prepared, &hero_reach, &villain_reach, &mut full)
            .unwrap();
        let mut sparse = TerminalCfvScratch::new(&prepared);
        terminal_cfv_sparse_targets_into(
            &prepared,
            &hero_reach,
            &villain_reach,
            &hero_nonzero,
            &villain_nonzero,
            &hero_targets,
            &villain_targets,
            &mut sparse,
        )
        .unwrap();
        let mut board_sparse = TerminalCfvScratch::new(&prepared);
        terminal_cfv_sparse_board_targets_into(
            &prepared,
            &hero_reach,
            &villain_reach,
            &hero_nonzero,
            &villain_nonzero,
            &flatten_targets(&hero_targets),
            &flatten_targets(&villain_targets),
            &mut board_sparse,
        )
        .unwrap();

        for target in hero_targets.iter().flatten() {
            assert!(
                (sparse.hero_values[*target] - full.hero_values[*target]).abs() < 1e-5,
                "hero target={target} sparse={} full={}",
                sparse.hero_values[*target],
                full.hero_values[*target],
            );
            assert!(
                (board_sparse.hero_values[*target] - full.hero_values[*target]).abs() < 1e-5,
                "hero target={target} board_sparse={} full={}",
                board_sparse.hero_values[*target],
                full.hero_values[*target],
            );
        }
        for target in villain_targets.iter().flatten() {
            assert!(
                (sparse.villain_values[*target] - full.villain_values[*target]).abs() < 1e-5,
                "villain target={target} sparse={} full={}",
                sparse.villain_values[*target],
                full.villain_values[*target],
            );
            assert!(
                (board_sparse.villain_values[*target] - full.villain_values[*target]).abs() < 1e-5,
                "villain target={target} board_sparse={} full={}",
                board_sparse.villain_values[*target],
                full.villain_values[*target],
            );
        }
    }

    #[test]
    fn parallel_smoke_generates_river_boards_and_calls_cfv() {
        let flop = Board::from_str("As7h2c").unwrap();
        let smoke = terminal_cfv_parallel_smoke(&flop, 64, 2).unwrap();
        assert_eq!(smoke.board_count, 1176);
        assert_eq!(smoke.calls, 64);
        assert!(smoke.threads >= 1);
        assert!(smoke.calls_per_second > 0.0);
        assert!(smoke.checksum.is_finite());
    }

    #[test]
    fn batch_smoke_matches_scalar_prefix_for_flop_input() {
        let flop = Board::from_str("As7h2c").unwrap();
        let smoke = terminal_cfv_batch_smoke(&flop, 8, 4, 2).unwrap();
        assert_eq!(smoke.columns, 8);
        assert_eq!(smoke.batch_width, 4);
        assert!(smoke.baseline_elapsed_ms >= 0.0);
        assert!(smoke.batch_elapsed_ms >= 0.0);
        assert!(smoke.max_delta < 1e-4, "max_delta={}", smoke.max_delta);
        assert!(smoke.baseline_checksum.is_finite());
        assert!(smoke.batch_checksum.is_finite());
    }

    fn flatten_targets(targets: &[Option<usize>]) -> Vec<u16> {
        targets
            .iter()
            .flatten()
            .map(|target| *target as u16)
            .collect()
    }

    fn slow_best_7_card_strength(cards: [Card; 7]) -> u64 {
        let mut best = 0;
        for a in 0..3 {
            for b in a + 1..4 {
                for c in b + 1..5 {
                    for d in c + 1..6 {
                        for e in d + 1..7 {
                            best = best.max(slow_rank_5([
                                cards[a], cards[b], cards[c], cards[d], cards[e],
                            ]));
                        }
                    }
                }
            }
        }
        best
    }

    fn slow_rank_5(cards: [Card; 5]) -> u64 {
        let mut counts = [0u8; 13];
        let mut suit_counts = [0u8; 4];
        let mut rank_mask = 0u16;
        let mut suit_masks = [0u16; 4];
        for card in cards {
            let rank = card.rank.index();
            let suit = card.suit.index();
            counts[rank] += 1;
            suit_counts[suit] += 1;
            rank_mask |= 1u16 << rank;
            suit_masks[suit] |= 1u16 << rank;
        }

        let flush_mask = suit_counts
            .iter()
            .position(|count| *count == 5)
            .map(|suit| suit_masks[suit]);
        if let Some(flush_mask) = flush_mask {
            if let Some(high) = straight_high_from_mask(flush_mask) {
                return pack(8, &[high]);
            }
        }

        let mut quads = 0u16;
        let mut trips = 0u16;
        let mut pairs = 0u16;
        for (rank, count) in counts.iter().enumerate() {
            let bit = 1u16 << rank;
            match count {
                4 => quads |= bit,
                3 => trips |= bit,
                2 => pairs |= bit,
                _ => {}
            }
        }

        if quads != 0 {
            return pack(7, &[highest_rank(quads), highest_rank(rank_mask & !quads)]);
        }
        if trips != 0 && pairs != 0 {
            return pack(6, &[highest_rank(trips), highest_rank(pairs)]);
        }
        if let Some(flush_mask) = flush_mask {
            return pack_mask(5, flush_mask, 5);
        }
        if let Some(high) = straight_high_from_mask(rank_mask) {
            return pack(4, &[high]);
        }
        if trips != 0 {
            return pack_masks(3, trips, rank_mask & !trips, 2);
        }
        if pairs.count_ones() == 2 {
            return pack_masks(2, pairs, rank_mask & !pairs, 1);
        }
        if pairs != 0 {
            return pack_masks(1, pairs, rank_mask & !pairs, 3);
        }
        pack_mask(0, rank_mask, 5)
    }

    #[test]
    fn evaluate_5_cards_and_batch_match_slow_rank_5() {
        let deck = Card::deck();
        let b3 = [deck[0], deck[14], deck[28]];
        let mut holes = Vec::new();
        for i in 0..deck.len() {
            for j in (i + 1)..deck.len() {
                if (i + j) % 17 == 0 {
                    holes.push((deck[i], deck[j]));
                }
            }
        }
        let mut batch = vec![0u32; holes.len()];
        evaluate_5_cards_batch(b3, &holes, &mut batch);
        for (&(c1, c2), &got) in holes.iter().zip(&batch) {
            if b3.contains(&c1) || b3.contains(&c2) {
                assert_eq!(got, 0);
            } else {
                let single = evaluate_5_cards([c1, c2, b3[0], b3[1], b3[2]]);
                let slow = slow_rank_5([c1, c2, b3[0], b3[1], b3[2]]);
                assert_eq!(single, slow);
                assert_eq!(got as u64, slow);
            }
        }
    }
}
