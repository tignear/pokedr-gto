use crate::config::CoachConfig;
use crate::spar::SparHandState;
use crate::spot::CanonicalSpot;
use crate::store::{CoachStore, DbStats};
use pokedr_agent::{
    AcmSizingPriorNet, ExactEquityFeatures, FlopDrawTable, FlopGamePlan, HunlState,
    MttPreflopSolution, MttPreflopSpot, MttPreflopStopConfig, PreflopEquityTable,
    PreflopFlopAvgNet, SolvedSubgameRoot, TurnGamePlan, compute_preflop_equity_table,
    load_leaf_evaluator, prewarm_icm_tables, solve_mtt_preflop_with_stop,
};
use pokedr_core::{IcmConfig, LeafValueEvaluator};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotStatus {
    Loading,
    Ready,
    Missing,
    Error(String),
}

struct WarmSlot<T: ?Sized> {
    state: Mutex<WarmSlotInner<T>>,
    cv: Condvar,
}

enum WarmSlotInner<T: ?Sized> {
    Loading,
    Ready(Arc<T>),
    Missing,
    Error(String),
}

impl<T: ?Sized> WarmSlot<T> {
    fn new_loading() -> Self {
        Self {
            state: Mutex::new(WarmSlotInner::Loading),
            cv: Condvar::new(),
        }
    }

    fn set_ready(&self, val: Arc<T>) {
        if let Ok(mut g) = self.state.lock() {
            *g = WarmSlotInner::Ready(val);
            self.cv.notify_all();
        }
    }

    fn set_missing(&self) {
        if let Ok(mut g) = self.state.lock() {
            *g = WarmSlotInner::Missing;
            self.cv.notify_all();
        }
    }

    fn set_error(&self, msg: String) {
        if let Ok(mut g) = self.state.lock() {
            *g = WarmSlotInner::Error(msg);
            self.cv.notify_all();
        }
    }

    fn status(&self) -> SlotStatus {
        match self.state.lock() {
            Ok(g) => match &*g {
                WarmSlotInner::Loading => SlotStatus::Loading,
                WarmSlotInner::Ready(_) => SlotStatus::Ready,
                WarmSlotInner::Missing => SlotStatus::Missing,
                WarmSlotInner::Error(e) => SlotStatus::Error(e.clone()),
            },
            Err(_) => SlotStatus::Error("lock poisoned".to_string()),
        }
    }

    fn wait_get(&self) -> Result<Option<Arc<T>>, String> {
        let mut g = self
            .state
            .lock()
            .map_err(|_| "warmup lock poisoned".to_string())?;
        while matches!(*g, WarmSlotInner::Loading) {
            g = self
                .cv
                .wait(g)
                .map_err(|_| "warmup condvar poisoned".to_string())?;
        }
        match &*g {
            WarmSlotInner::Ready(v) => Ok(Some(Arc::clone(v))),
            WarmSlotInner::Missing => Ok(None),
            WarmSlotInner::Error(e) => Err(e.clone()),
            WarmSlotInner::Loading => unreachable!(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedSpotRecord {
    pub spot_id: String,
    pub theme: String,
    pub concept_bucket: String,
    pub canonical: CanonicalSpot,
}

#[derive(Clone)]
pub struct CachedPostflopSolve {
    pub solved_root: SolvedSubgameRoot,
    pub target_state: HunlState,
    pub oop_seat_idx: usize,
    pub ip_seat_idx: usize,
    pub hero_is_oop: bool,
    pub icm_cfg: Option<IcmConfig>,
    pub eq_features: ExactEquityFeatures,
    pub flop_draws: Option<Arc<FlopDrawTable>>,
    pub flop_plan: Option<FlopGamePlan>,
    pub turn_plan: Option<TurnGamePlan>,
}

#[derive(Clone)]
pub struct CachedSolve {
    pub canonical: CanonicalSpot,
    pub preflop_solution: Option<Arc<MttPreflopSolution>>,
    pub preflop_node_key: Option<String>,
    pub postflop: Option<Arc<CachedPostflopSolve>>,
}

struct LruMap<V> {
    cap: usize,
    order: VecDeque<String>,
    map: HashMap<String, V>,
}

impl<V: Clone> LruMap<V> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(4),
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    fn get(&mut self, key: &str) -> Option<V> {
        let val = self.map.get(key).cloned()?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.to_string());
        Some(val)
    }

    fn insert(&mut self, key: String, val: V) {
        if let Some(pos) = self.order.iter().position(|k| k == &key) {
            self.order.remove(pos);
        }
        self.map.insert(key.clone(), val);
        self.order.push_back(key);
        while self.order.len() > self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub warmup: WarmupStatusMap,
    pub models: ConfiguredModelsMap,
    pub model_fingerprint: String,
    pub cache: CacheStatus,
    pub db: DbStats,
    pub default_preset: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmupStatusMap {
    pub preflop_tables: SlotStatus,
    pub pfvn: SlotStatus,
    pub flop_vnet: SlotStatus,
    pub flop_critic: SlotStatus,
    pub turn_critic: SlotStatus,
    pub safe_turn_vnet: SlotStatus,
    pub safe_river_vnet: SlotStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfiguredModelsMap {
    pub pfvn: Option<String>,
    pub flop_vnet: Option<String>,
    pub flop_critic: Option<String>,
    pub turn_critic: Option<String>,
    pub safe_turn_vnet: Option<String>,
    pub safe_river_vnet: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheStatus {
    pub ram_entries: usize,
    pub ram_capacity: usize,
    pub pending_drills: usize,
}

pub struct CoachRuntime {
    pub config: CoachConfig,
    pub model_fingerprint: String,
    pub store: Arc<CoachStore>,
    eq_table: Arc<WarmSlot<PreflopEquityTable>>,
    pfvn: Arc<WarmSlot<PreflopFlopAvgNet>>,
    flop_vnet: Arc<WarmSlot<dyn LeafValueEvaluator>>,
    flop_critic: Arc<WarmSlot<AcmSizingPriorNet>>,
    turn_critic: Arc<WarmSlot<AcmSizingPriorNet>>,
    safe_turn_vnet: Arc<WarmSlot<dyn LeafValueEvaluator>>,
    safe_river_vnet: Arc<WarmSlot<dyn LeafValueEvaluator>>,
    ram_cache: Mutex<LruMap<CachedSolve>>,
    preflop_tree_cache: Mutex<LruMap<Arc<MttPreflopSolution>>>,
    generated_spots: Mutex<LruMap<GeneratedSpotRecord>>,
    spar_hands: Mutex<LruMap<SparHandState>>,
}

impl CoachRuntime {
    pub fn start(config: CoachConfig, store: CoachStore) -> Arc<Self> {
        let model_fingerprint = config.model_fingerprint();
        let cap = config.ram_cache_capacity.max(8);
        let rt = Arc::new(Self {
            config,
            model_fingerprint,
            store: Arc::new(store),
            eq_table: Arc::new(WarmSlot::new_loading()),
            pfvn: Arc::new(WarmSlot::new_loading()),
            flop_vnet: Arc::new(WarmSlot::new_loading()),
            flop_critic: Arc::new(WarmSlot::new_loading()),
            turn_critic: Arc::new(WarmSlot::new_loading()),
            safe_turn_vnet: Arc::new(WarmSlot::new_loading()),
            safe_river_vnet: Arc::new(WarmSlot::new_loading()),
            ram_cache: Mutex::new(LruMap::new(cap)),
            preflop_tree_cache: Mutex::new(LruMap::new(64)),
            generated_spots: Mutex::new(LruMap::new(128)),
            spar_hands: Mutex::new(LruMap::new(32)),
        });
        Self::spawn_warmup(Arc::clone(&rt));
        rt
    }

    fn spawn_warmup(rt: Arc<Self>) {
        // Thread 1: Precompute preflop equity table & 3-way ICM table.
        let rt_eq = Arc::clone(&rt);
        std::thread::spawn(move || {
            let tbl = compute_preflop_equity_table(4_000, 2026_1228);
            rt_eq.eq_table.set_ready(Arc::new(tbl));
            prewarm_icm_tables();
        });

        // Thread 2: Load neural models without blocking MCP `initialize` / `tools/list`.
        // Explicit file paths take precedence; otherwise falls back to compile-time embedded models.
        let rt_m = Arc::clone(&rt);
        std::thread::spawn(move || {
            load_opt_slot(
                &rt_m.config.pfvn_path,
                pokedr_agent::embedded_models::pfvn_bytes(),
                &rt_m.pfvn,
                |p| PreflopFlopAvgNet::load_file(p).map(Arc::new),
                |b| PreflopFlopAvgNet::load_bytes(b).map(Arc::new),
            );
            load_opt_dyn_slot(
                &rt_m.config.flop_vnet_path,
                pokedr_agent::embedded_models::flop_vnet_bytes(),
                &rt_m.flop_vnet,
                |p| load_leaf_evaluator(p),
                |b| {
                    pokedr_agent::ValueNetLeafEvaluator::load_bytes(b)
                        .map(|v| Arc::new(v) as Arc<dyn LeafValueEvaluator>)
                },
            );
            load_opt_slot(
                &rt_m.config.flop_critic_path,
                pokedr_agent::embedded_models::flop_critic_bytes(),
                &rt_m.flop_critic,
                |p| AcmSizingPriorNet::load_file(p).map(Arc::new),
                |b| AcmSizingPriorNet::load_bytes(b).map(Arc::new),
            );
            load_opt_slot(
                &rt_m.config.turn_critic_path,
                pokedr_agent::embedded_models::turn_critic_bytes(),
                &rt_m.turn_critic,
                |p| AcmSizingPriorNet::load_file(p).map(Arc::new),
                |b| AcmSizingPriorNet::load_bytes(b).map(Arc::new),
            );
            load_opt_dyn_slot(
                &rt_m.config.safe_turn_vnet_path,
                pokedr_agent::embedded_models::safe_turn_vnet_bytes(),
                &rt_m.safe_turn_vnet,
                |p| load_leaf_evaluator(p),
                |b| {
                    pokedr_agent::ValueNetLeafEvaluator::load_bytes(b)
                        .map(|v| Arc::new(v) as Arc<dyn LeafValueEvaluator>)
                },
            );
            load_opt_dyn_slot(
                &rt_m.config.safe_river_vnet_path,
                pokedr_agent::embedded_models::safe_river_vnet_bytes(),
                &rt_m.safe_river_vnet,
                |p| load_leaf_evaluator(p),
                |b| {
                    pokedr_agent::ValueNetLeafEvaluator::load_bytes(b)
                        .map(|v| Arc::new(v) as Arc<dyn LeafValueEvaluator>)
                },
            );
        });
    }

    pub fn status(&self) -> RuntimeStatus {
        let name_of = |p: &Option<PathBuf>, emb: Option<(&'static str, &'static [u8])>| {
            p.as_ref()
                .and_then(|x| x.file_name())
                .and_then(|s| s.to_str())
                .map(str::to_string)
                .or_else(|| emb.map(|(n, _)| format!("embedded:{n}")))
        };
        let ram_entries = self.ram_cache.lock().map(|g| g.len()).unwrap_or(0);
        let pending_drills = self.generated_spots.lock().map(|g| g.len()).unwrap_or(0);
        RuntimeStatus {
            warmup: WarmupStatusMap {
                preflop_tables: self.eq_table.status(),
                pfvn: self.pfvn.status(),
                flop_vnet: self.flop_vnet.status(),
                flop_critic: self.flop_critic.status(),
                turn_critic: self.turn_critic.status(),
                safe_turn_vnet: self.safe_turn_vnet.status(),
                safe_river_vnet: self.safe_river_vnet.status(),
            },
            models: ConfiguredModelsMap {
                pfvn: name_of(&self.config.pfvn_path, pokedr_agent::embedded_models::pfvn_bytes()),
                flop_vnet: name_of(
                    &self.config.flop_vnet_path,
                    pokedr_agent::embedded_models::flop_vnet_bytes(),
                ),
                flop_critic: name_of(
                    &self.config.flop_critic_path,
                    pokedr_agent::embedded_models::flop_critic_bytes(),
                ),
                turn_critic: name_of(
                    &self.config.turn_critic_path,
                    pokedr_agent::embedded_models::turn_critic_bytes(),
                ),
                safe_turn_vnet: name_of(
                    &self.config.safe_turn_vnet_path,
                    pokedr_agent::embedded_models::safe_turn_vnet_bytes(),
                ),
                safe_river_vnet: name_of(
                    &self.config.safe_river_vnet_path,
                    pokedr_agent::embedded_models::safe_river_vnet_bytes(),
                ),
            },
            model_fingerprint: self.model_fingerprint.clone(),
            cache: CacheStatus {
                ram_entries,
                ram_capacity: self.config.ram_cache_capacity,
                pending_drills,
            },
            db: self.store.stats(),
            default_preset: self.config.default_preset.clone(),
        }
    }

    pub fn eq_table(&self) -> Result<Arc<PreflopEquityTable>, String> {
        self.eq_table
            .wait_get()?
            .ok_or_else(|| "preflop equity table unavailable".to_string())
    }

    pub fn pfvn(&self) -> Result<Arc<PreflopFlopAvgNet>, String> {
        self.pfvn.wait_get()?.ok_or_else(|| {
            "PreflopFlopAvgNet (.pdrpfvn) not configured; pass --pfvn or set POKEDR_COACH_PFVN"
                .to_string()
        })
    }

    pub fn flop_vnet(&self) -> Result<Option<Arc<dyn LeafValueEvaluator>>, String> {
        self.flop_vnet.wait_get()
    }

    pub fn flop_critic(&self) -> Result<Option<Arc<AcmSizingPriorNet>>, String> {
        self.flop_critic.wait_get()
    }

    pub fn turn_critic(&self) -> Result<Option<Arc<AcmSizingPriorNet>>, String> {
        self.turn_critic.wait_get()
    }

    pub fn safe_turn_vnet(&self) -> Result<Option<Arc<dyn LeafValueEvaluator>>, String> {
        self.safe_turn_vnet.wait_get()
    }

    pub fn safe_river_vnet(&self) -> Result<Option<Arc<dyn LeafValueEvaluator>>, String> {
        self.safe_river_vnet.wait_get()
    }

    pub fn remember_generated_spot(&self, rec: GeneratedSpotRecord) {
        if let Ok(mut g) = self.generated_spots.lock() {
            g.insert(rec.spot_id.clone(), rec);
        }
    }

    pub fn get_generated_spot(&self, spot_id: &str) -> Option<GeneratedSpotRecord> {
        self.generated_spots.lock().ok()?.get(spot_id)
    }

    pub fn put_cached_solve(&self, spot_id: String, solved: CachedSolve) {
        if let Ok(mut g) = self.ram_cache.lock() {
            g.insert(spot_id, solved);
        }
    }

    pub fn get_cached_solve(&self, spot_id: &str) -> Option<CachedSolve> {
        self.ram_cache.lock().ok()?.get(spot_id)
    }

    /// Solve or retrieve a cached `MttPreflopSolution` keyed strictly by table/tree parameters
    /// (independent of hero cards or seat), drastically accelerating batch hand-history review.
    pub fn solve_or_get_preflop_tree(
        &self,
        spot: MttPreflopSpot,
        iterations: u32,
    ) -> Result<Arc<MttPreflopSolution>, String> {
        self.solve_or_get_preflop_tree_with_stop(spot, MttPreflopStopConfig::fixed(iterations))
    }

    /// Convergence-aware version of [`Self::solve_or_get_preflop_tree`]. Reuses a cached solution
    /// when it already satisfies `stop.target_exploitability_pct` (or ran `>= stop.max_iterations`).
    pub fn solve_or_get_preflop_tree_with_stop(
        &self,
        spot: MttPreflopSpot,
        stop: MttPreflopStopConfig,
    ) -> Result<Arc<MttPreflopSolution>, String> {
        let key = preflop_tree_cache_key(&spot);
        if let Ok(mut g) = self.preflop_tree_cache.lock() {
            if let Some(cached) = g.get(&key) {
                let converged = stop
                    .target_exploitability_pct
                    .is_some_and(|t| cached.total_exploitability_pct <= t);
                if converged || cached.iterations >= stop.max_iterations {
                    return Ok(cached);
                }
            }
        }
        let eq_table = self.eq_table()?;
        let pvn = self.pfvn()?;
        let sol = Arc::new(solve_mtt_preflop_with_stop(
            spot,
            &pvn,
            None,
            Some(&eq_table),
            stop,
            None,
        )?);
        if let Ok(mut g) = self.preflop_tree_cache.lock() {
            g.insert(key, Arc::clone(&sol));
        }
        Ok(sol)
    }

    pub fn put_spar_hand(&self, hand_id: String, hand: SparHandState) {
        if let Ok(mut g) = self.spar_hands.lock() {
            g.insert(hand_id, hand);
        }
    }

    pub fn get_spar_hand(&self, hand_id: &str) -> Option<SparHandState> {
        self.spar_hands.lock().ok()?.get(hand_id)
    }
}

fn preflop_tree_cache_key(s: &MttPreflopSpot) -> String {
    format!(
        "st={:?}|b={},{},{},{},{}|f={},d={}|p={:?}|fgs={}|o={:x}|os={:?}|mos={:?}|3b={:x},{:x},{:?}|4b={:x}|l={},{},{},ma={}|rk={:x},{:x},{}",
        s.stacks,
        s.small_blind,
        s.big_blind,
        s.ante,
        s.sb_ante,
        s.bb_ante,
        s.initial_folded_seats,
        s.dead_pot,
        s.payouts.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s.fgs_depth,
        s.open_size_bb.to_bits(),
        s.open_sizes_by_seat
            .as_ref()
            .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
        s.multi_open_sizes_by_seat.as_ref().map(|vv| {
            vv.iter()
                .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        }),
        s.three_bet_mult_ip.to_bits(),
        s.three_bet_mult_oop.to_bits(),
        s.small_three_bet_mult.map(|x| x.to_bits()),
        s.four_bet_mult.to_bits(),
        s.allow_sb_limp as u8,
        s.allow_any_seat_limp as u8,
        s.stack_adaptive_3bet as u8,
        s.max_allin_players,
        s.rake.rate.to_bits(),
        s.rake.cap.to_bits(),
        s.rake.no_flop_no_drop as u8,
    )
}

fn load_opt_slot<T, F, B>(
    path_opt: &Option<PathBuf>,
    embedded: Option<(&'static str, &'static [u8])>,
    slot: &WarmSlot<T>,
    file_loader: F,
    bytes_loader: B,
) where
    F: FnOnce(&PathBuf) -> Result<Arc<T>, String>,
    B: FnOnce(&[u8]) -> Result<Arc<T>, String>,
{
    match path_opt {
        Some(p) => match file_loader(p) {
            Ok(v) => slot.set_ready(v),
            Err(e) => slot.set_error(e),
        },
        None => match embedded {
            Some((_, bytes)) => match bytes_loader(bytes) {
                Ok(v) => slot.set_ready(v),
                Err(e) => slot.set_error(e),
            },
            None => slot.set_missing(),
        },
    }
}

fn load_opt_dyn_slot<F, B>(
    path_opt: &Option<PathBuf>,
    embedded: Option<(&'static str, &'static [u8])>,
    slot: &WarmSlot<dyn LeafValueEvaluator>,
    file_loader: F,
    bytes_loader: B,
) where
    F: FnOnce(&PathBuf) -> Result<Arc<dyn LeafValueEvaluator>, String>,
    B: FnOnce(&[u8]) -> Result<Arc<dyn LeafValueEvaluator>, String>,
{
    match path_opt {
        Some(p) => match file_loader(p) {
            Ok(v) => slot.set_ready(v),
            Err(e) => slot.set_error(e),
        },
        None => match embedded {
            Some((_, bytes)) => match bytes_loader(bytes) {
                Ok(v) => slot.set_ready(v),
                Err(e) => slot.set_error(e),
            },
            None => slot.set_missing(),
        },
    }
}
