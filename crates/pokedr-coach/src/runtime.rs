use crate::config::CoachConfig;
use crate::spar::SparHandState;
use crate::spot::CanonicalSpot;
use crate::store::{CoachStore, DbStats};
use pokedr_agent::{
    AcmSizingPriorNet, ExactEquityFeatures, FlopDrawTable, FlopGamePlan, HunlState,
    MttPreflopSolution, MttPreflopSpot, MttPreflopStopConfig, MultiwayFlopEndNet,
    MultiwayPreflopFlopAvgNet, PreflopBlueprintPack, PreflopEquityTable, PreflopFlopAvgNet,
    PreflopPolicyNet, SolvedSubgameRoot, TurnGamePlan, ValueNetLeafEvaluator,
    compute_preflop_equity_table, load_leaf_evaluator, prewarm_icm_tables,
    solve_mtt_preflop_with_stop_and_warm_start,
};
use pokedr_core::{
    Board, IcmConfig, LeafValueEvaluator, MultiwayUtilitySurface3, MwDecisionNodeSummary,
};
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
pub struct CachedMultiwayPostflopSolve {
    pub board: Board,
    /// Active 3 table seat indices in strict postflop order `[OOP, MID, IP]`.
    pub seats: [usize; 3],
    pub seat_names: [String; 3],
    /// Hero's postflop slot (`0 = OOP`, `1 = MID`, `2 = IP`).
    pub hero_slot: usize,
    /// Street-start pot in normalized postflop chip units (`norm_bb = 100`).
    pub street_pot: u32,
    /// Pot at the target decision node in normalized postflop chip units.
    pub target_pot: u32,
    /// Normalized postflop BB (`100`).
    pub norm_bb: u32,
    /// Scale factor `norm_bb / canonical.bb`.
    pub norm_scale: f64,
    /// Chips to call at the target decision node (in normalized units).
    pub to_call: u32,
    /// Maximum street commitment at the target decision node (in normalized units).
    pub max_to: u32,
    /// Effective remaining stack of Hero against remaining opponents at the target node (normalized).
    pub eff_post: u32,
    /// Total table chips in normalized units (for ChipEV/Rake BB conversion).
    pub total_table_chips_norm: f64,
    pub surface: MultiwayUtilitySurface3,
    pub root_combos: Vec<(u8, u8)>,
    pub target_node: MwDecisionNodeSummary,
    pub flop_draws: Option<Arc<FlopDrawTable>>,
    pub iterations: u32,
    pub elapsed_ms: f64,
    pub nash_conv_max: f64,
}

#[derive(Clone)]
pub struct CachedSolve {
    pub canonical: CanonicalSpot,
    pub preflop_solution: Option<Arc<MttPreflopSolution>>,
    pub preflop_node_key: Option<String>,
    pub postflop: Option<Arc<CachedPostflopSolve>>,
    pub multiway_postflop: Option<Arc<CachedMultiwayPostflopSolve>>,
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
    pub pfvn_3w: SlotStatus,
    pub preflop_pack: SlotStatus,
    pub preflop_policy: SlotStatus,
    pub flop_vnet: SlotStatus,
    pub mw_flop_vnet: SlotStatus,
    pub flop_critic: SlotStatus,
    pub turn_critic: SlotStatus,
    pub safe_turn_vnet: SlotStatus,
    pub safe_river_vnet: SlotStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfiguredModelsMap {
    pub pfvn: Option<String>,
    pub pfvn_3w: Option<String>,
    pub preflop_pack: Option<String>,
    pub preflop_policy: Option<String>,
    pub flop_vnet: Option<String>,
    pub mw_flop_vnet: Option<String>,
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
    pfvn_3w: Arc<WarmSlot<MultiwayPreflopFlopAvgNet>>,
    preflop_pack: Arc<WarmSlot<PreflopBlueprintPack>>,
    preflop_policy: Arc<WarmSlot<PreflopPolicyNet>>,
    flop_vnet: Arc<WarmSlot<ValueNetLeafEvaluator>>,
    mw_flop_vnet: Arc<WarmSlot<MultiwayFlopEndNet>>,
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
            pfvn_3w: Arc::new(WarmSlot::new_loading()),
            preflop_pack: Arc::new(WarmSlot::new_loading()),
            preflop_policy: Arc::new(WarmSlot::new_loading()),
            flop_vnet: Arc::new(WarmSlot::new_loading()),
            mw_flop_vnet: Arc::new(WarmSlot::new_loading()),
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
            load_opt_slot(
                &rt_m.config.pfvn_3w_path,
                pokedr_agent::embedded_models::pfvn_3w_bytes(),
                &rt_m.pfvn_3w,
                |p| MultiwayPreflopFlopAvgNet::load(p).map(Arc::new),
                |b| MultiwayPreflopFlopAvgNet::load_bytes(b).map(Arc::new),
            );
            load_opt_slot(
                &rt_m.config.preflop_pack_path,
                None,
                &rt_m.preflop_pack,
                |p| PreflopBlueprintPack::open_file(p).map(Arc::new),
                |_| Err("no embedded preflop_pack".to_string()),
            );
            load_opt_slot(
                &rt_m.config.preflop_policy_path,
                None,
                &rt_m.preflop_policy,
                |p| PreflopPolicyNet::load_file(p).map(Arc::new),
                |_| Err("no embedded preflop_policy".to_string()),
            );
            load_opt_slot(
                &rt_m.config.flop_vnet_path,
                pokedr_agent::embedded_models::flop_vnet_bytes(),
                &rt_m.flop_vnet,
                |p| ValueNetLeafEvaluator::load_file(p).map(Arc::new),
                |b| ValueNetLeafEvaluator::load_bytes(b).map(Arc::new),
            );
            load_opt_slot(
                &rt_m.config.mw_flop_vnet_path,
                pokedr_agent::embedded_models::mw_flop_vnet_bytes(),
                &rt_m.mw_flop_vnet,
                |p| MultiwayFlopEndNet::load(p).map(Arc::new),
                |b| MultiwayFlopEndNet::load_bytes(b).map(Arc::new),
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
                pfvn_3w: self.pfvn_3w.status(),
                preflop_pack: self.preflop_pack.status(),
                preflop_policy: self.preflop_policy.status(),
                flop_vnet: self.flop_vnet.status(),
                mw_flop_vnet: self.mw_flop_vnet.status(),
                flop_critic: self.flop_critic.status(),
                turn_critic: self.turn_critic.status(),
                safe_turn_vnet: self.safe_turn_vnet.status(),
                safe_river_vnet: self.safe_river_vnet.status(),
            },
            models: ConfiguredModelsMap {
                pfvn: name_of(&self.config.pfvn_path, pokedr_agent::embedded_models::pfvn_bytes()),
                pfvn_3w: name_of(
                    &self.config.pfvn_3w_path,
                    pokedr_agent::embedded_models::pfvn_3w_bytes(),
                ),
                preflop_pack: name_of(&self.config.preflop_pack_path, None),
                preflop_policy: name_of(&self.config.preflop_policy_path, None),
                flop_vnet: name_of(
                    &self.config.flop_vnet_path,
                    pokedr_agent::embedded_models::flop_vnet_bytes(),
                ),
                mw_flop_vnet: name_of(
                    &self.config.mw_flop_vnet_path,
                    pokedr_agent::embedded_models::mw_flop_vnet_bytes(),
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

    pub fn pfvn_3w(&self) -> Result<Option<Arc<MultiwayPreflopFlopAvgNet>>, String> {
        self.pfvn_3w.wait_get()
    }

    pub fn preflop_pack(&self) -> Result<Option<Arc<PreflopBlueprintPack>>, String> {
        self.preflop_pack.wait_get()
    }

    pub fn preflop_policy(&self) -> Result<Option<Arc<PreflopPolicyNet>>, String> {
        self.preflop_policy.wait_get()
    }

    pub fn has_3way_preflop_model(&self) -> bool {
        self.pfvn_3w.wait_get().ok().flatten().is_some()
    }

    pub fn flop_vnet_eval(&self) -> Result<Option<Arc<ValueNetLeafEvaluator>>, String> {
        self.flop_vnet.wait_get()
    }

    pub fn flop_vnet(&self) -> Result<Option<Arc<dyn LeafValueEvaluator>>, String> {
        Ok(self
            .flop_vnet
            .wait_get()?
            .map(|v| v as Arc<dyn LeafValueEvaluator>))
    }

    pub fn mw_flop_vnet(&self) -> Result<Option<Arc<MultiwayFlopEndNet>>, String> {
        self.mw_flop_vnet.wait_get()
    }

    pub fn has_3way_postflop_model(&self) -> bool {
        self.mw_flop_vnet.wait_get().ok().flatten().is_some()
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
        let pvn_3w = self.pfvn_3w()?;
        let pvn_3w_for_solve = if spot.max_flop_players >= 3 {
            pvn_3w.as_deref()
        } else {
            None
        };
        let key = preflop_tree_cache_key(&spot, pvn_3w_for_solve.is_some());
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
        // 1. `< 1 ms` exact lookup in precomputed cluster-converged `PDRMPB01` Blueprint Pack!
        //    Automatically handles chip-unit rescaling, affine payout rescaling, leading-fold
        //    subtree slicing, AND seamless upgrade to 600-iter `max_flop = 3` multiway equilibria.
        //    When a local 3-way preflop net is loaded and the caller explicitly requested a
        //    2-way tree (`max_flop_players < 3`, e.g., `coach_compare`), do not silently upgrade
        //    to a 3-way pack entry.
        let pack_opt = self.preflop_pack().ok().flatten();
        let allow_pack_upgrade = spot.max_flop_players >= 3 || pvn_3w.is_none();
        if let Some(ref pack) = pack_opt {
            if let Ok(Some(bp_sol)) = pack.lookup_exact(&spot, allow_pack_upgrade) {
                let converged = stop
                    .target_exploitability_pct
                    .is_some_and(|t| bp_sol.total_exploitability_pct <= t);
                if converged || bp_sol.iterations >= stop.max_iterations || bp_sol.iterations >= 200
                {
                    let arc = Arc::new(bp_sol);
                    if let Ok(mut g) = self.preflop_tree_cache.lock() {
                        g.insert(key, Arc::clone(&arc));
                    }
                    return Ok(arc);
                }
            }
        }
        let eq_table = self.eq_table()?;
        let pvn = self.pfvn()?;
        // 2. Fallback: warm-start OMWU from Amortized Preflop Policy (`PDRPFM01`, `< 5 ms`
        //    arbitrary stacks/ICM/sizing!) or nearest `PDRMPB01` blueprint for rapid convergence!
        let ws = self
            .preflop_policy()
            .ok()
            .flatten()
            .and_then(|net| net.predict_warm_start(&spot).ok())
            .or_else(|| {
                pack_opt
                    .as_ref()
                    .and_then(|pack| pack.nearest_warm_start(&spot).ok().flatten())
            });
        let sol = Arc::new(solve_mtt_preflop_with_stop_and_warm_start(
            spot,
            &pvn,
            pvn_3w_for_solve,
            Some(&eq_table),
            stop,
            None,
            ws.as_ref(),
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

pub(crate) fn preflop_tree_cache_key(s: &MttPreflopSpot, has_3way_net: bool) -> String {
    format!(
        "st={:?}|b={},{},{},{},{}|f={},d={}|p={:?}|fgs={}|o={:x}|os={:?}|mos={:?}|3b={:x},{:x},{:?}|4b={:x}|l={},{},{},ma={},mf={},3w={}|rk={:x},{:x},{}",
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
        s.max_flop_players,
        has_3way_net as u8,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spot::{HeroSpec, PreflopActionInput, SpotInput, SpotStreet, TableSpec};

    #[test]
    fn real_pack_6max_presets_exact_and_leading_fold_lookup() {
        let pack_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/models/preflop_pack_6max_v1.pdrmpb");
        if !pack_path.exists() {
            return;
        }
        let t_open = std::time::Instant::now();
        let pack = PreflopBlueprintPack::open_file(&pack_path).expect("open real pack");
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(pack.len(), 35);
        assert!(open_ms < 25.0, "lazy pack open took {open_ms:.2} ms");

        // Verify exact hits across Coach presets + leading-fold slicing (`UTG/HJ/CO Fold -> BTN`)
        let cases: &[(&str, Option<u8>, Option<Vec<f64>>, Option<Vec<u32>>, Vec<(&str, &str)>)] = &[
            ("t4_normal", None, Some(vec![100.0; 6]), None, vec![]),
            ("t4_expert", None, Some(vec![100.0; 6]), None, vec![]),
            ("cash_nl500", None, Some(vec![100.0; 6]), None, vec![]),
            ("cash_nl50", None, Some(vec![100.0; 6]), None, vec![]),
            ("chipev", None, Some(vec![100.0; 6]), None, vec![]),
            ("legend_base", Some(1), None, Some(vec![20_000; 6]), vec![]),
            ("legend_base", Some(4), None, Some(vec![20_000; 6]), vec![]),
            ("legend_season", Some(1), None, Some(vec![20_000; 6]), vec![]),
            ("legend_season", Some(4), None, Some(vec![20_000; 6]), vec![]),
            (
                "legend_season",
                Some(4),
                None,
                Some(vec![20_000; 6]),
                vec![("UTG", "fold"), ("HJ", "fold"), ("CO", "fold")],
            ),
            (
                "t4_normal",
                None,
                Some(vec![100.0; 6]),
                None,
                vec![("UTG", "fold"), ("HJ", "fold"), ("CO", "fold")],
            ),
        ];
        for (preset, lv, stacks_bb, stacks, hist) in cases {
            let mut tbl = TableSpec::default();
            tbl.level = *lv;
            tbl.stacks_bb = stacks_bb.clone();
            tbl.stacks = stacks.clone();
            let input = SpotInput {
                preset: (*preset).to_string(),
                custom_payouts: None,
                table: tbl,
                hero: HeroSpec {
                    seat: if hist.is_empty() { "UTG" } else { "BTN" }.to_string(),
                    hand: "AKs".to_string(),
                },
                street: SpotStreet::Preflop,
                preflop_history: hist
                    .iter()
                    .map(|(s, a)| PreflopActionInput {
                        seat: Some((*s).to_string()),
                        action: (*a).to_string(),
                        to_bb: None,
                        to_chips: None,
                    })
                    .collect(),
                postflop: None,
            };
            let canonical = CanonicalSpot::from_input(input).expect("parse spot");
            let mtt = canonical.build_mtt_spot(None, None, None);
            let t0 = std::time::Instant::now();
            let hit = pack
                .lookup_exact(&mtt, true)
                .expect("lookup io")
                .unwrap_or_else(|| {
                    panic!(
                        "MISS on preset={preset} lv={lv:?} hist_len={} key={}",
                        hist.len(),
                        pokedr_agent::canonical_preflop_pack_key(&mtt)
                    )
                });
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "  HIT preset={preset:13} lv={lv:?} folds={} ms={ms:.2} it={} exp={:.5}%",
                hist.len(),
                hit.iterations,
                hit.total_exploitability_pct
            );
            assert!(
                hit.total_exploitability_pct < 0.15,
                "preset={preset} lv={lv:?} exp={:.5}%",
                hit.total_exploitability_pct
            );
            assert!(hit.decision("").is_some(), "missing root decision");
            assert!(
                ms < 500.0,
                "lookup preset={preset} lv={lv:?} took {ms:.2} ms (cold page-cache ceiling 500ms)"
            );
        }
    }
}
