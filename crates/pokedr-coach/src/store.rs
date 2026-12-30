use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordAttemptInput {
    pub spot_id: String,
    #[serde(default = "default_preset")]
    pub preset: String,
    pub theme: String,
    pub concept_bucket: String,
    pub street: String,
    pub position: String,
    pub stack_role: String,
    pub eff_bb: f64,
    pub chosen_action: String,
    pub best_action: String,
    pub ev_loss_pt: f64,
    pub severity: String,
    #[serde(default)]
    pub bias_tags: Vec<String>,
    #[serde(default)]
    pub note: Option<String>,
}

fn default_preset() -> String {
    "legend_base".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordAttemptResult {
    pub attempt_id: i64,
    pub total_attempts: u64,
    pub concept_avg_loss_pt: f64,
    pub concept_attempts: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeakBucketStat {
    pub key: String,
    pub attempts: u64,
    pub total_ev_loss_pt: f64,
    pub avg_ev_loss_pt: f64,
    pub blunders: u64,
    pub mistakes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeakTrend {
    pub recent_20_avg_pt: Option<f64>,
    pub prev_20_avg_pt: Option<f64>,
    pub delta_pt: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeakReport {
    pub total_attempts: u64,
    pub overall_avg_loss_pt: f64,
    pub total_ev_loss_pt: f64,
    /// Rough estimated RP cost per 6-max Poker Chase game (~18 non-trivial Hero spots/game).
    pub est_rp_loss_per_game: f64,
    pub trend: LeakTrend,
    pub top_concepts: Vec<LeakBucketStat>,
    pub by_theme: Vec<LeakBucketStat>,
    pub by_stack_role: Vec<LeakBucketStat>,
    pub by_street: Vec<LeakBucketStat>,
    pub by_position: Vec<LeakBucketStat>,
    pub by_bias_tag: Vec<LeakBucketStat>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbStats {
    pub total_attempts: u64,
    pub cached_solves: u64,
    pub path: String,
}

pub struct CoachStore {
    conn: Mutex<Connection>,
    path_display: String,
}

impl CoachStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create db dir {}: {e}", parent.display()))?;
            }
        }
        let conn = Connection::open(path)
            .map_err(|e| format!("failed to open sqlite db {}: {e}", path.display()))?;
        let store = Self {
            conn: Mutex::new(conn),
            path_display: path.display().to_string(),
        };
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory()
            .map_err(|e| format!("failed to open in-memory sqlite db: {e}"))?;
        let store = Self {
            conn: Mutex::new(conn),
            path_display: ":memory:".to_string(),
        };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|_| "db mutex poisoned".to_string())?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at INTEGER NOT NULL,
                spot_id TEXT NOT NULL,
                preset TEXT NOT NULL,
                theme TEXT NOT NULL,
                concept_bucket TEXT NOT NULL,
                street TEXT NOT NULL,
                position TEXT NOT NULL,
                stack_role TEXT NOT NULL,
                eff_bb REAL NOT NULL,
                chosen_action TEXT NOT NULL,
                best_action TEXT NOT NULL,
                ev_loss_pt REAL NOT NULL,
                severity TEXT NOT NULL,
                bias_tags_json TEXT NOT NULL,
                note TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_attempts_concept ON attempts(concept_bucket);
            CREATE INDEX IF NOT EXISTS idx_attempts_theme ON attempts(theme);
            CREATE TABLE IF NOT EXISTS solve_cache (
                cache_key TEXT PRIMARY KEY,
                model_fingerprint TEXT NOT NULL,
                precision TEXT NOT NULL,
                factsheet_json TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            ",
        )
        .map_err(|e| format!("failed to initialize sqlite schema: {e}"))?;
        Ok(())
    }

    pub fn record_attempt(&self, inp: &RecordAttemptInput) -> Result<RecordAttemptResult, String> {
        let now = now_unix_secs();
        let tags_json = serde_json::to_string(&inp.bias_tags)
            .map_err(|e| format!("failed to serialize bias_tags: {e}"))?;
        let conn = self.conn.lock().map_err(|_| "db mutex poisoned".to_string())?;
        conn.execute(
            "INSERT INTO attempts (
                created_at, spot_id, preset, theme, concept_bucket, street, position,
                stack_role, eff_bb, chosen_action, best_action, ev_loss_pt, severity,
                bias_tags_json, note
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                now,
                inp.spot_id,
                inp.preset,
                inp.theme,
                inp.concept_bucket,
                inp.street,
                inp.position,
                inp.stack_role,
                inp.eff_bb,
                inp.chosen_action,
                inp.best_action,
                inp.ev_loss_pt.max(0.0),
                inp.severity,
                tags_json,
                inp.note,
            ],
        )
        .map_err(|e| format!("failed to insert attempt: {e}"))?;
        let attempt_id = conn.last_insert_rowid();

        let total_attempts: u64 = conn
            .query_row("SELECT COUNT(*) FROM attempts", [], |r| r.get::<_, i64>(0))
            .map_err(|e| format!("failed to count attempts: {e}"))?
            .max(0) as u64;
        let (concept_attempts_i, concept_avg): (i64, f64) = conn
            .query_row(
                "SELECT COUNT(*), COALESCE(AVG(ev_loss_pt), 0.0) FROM attempts WHERE concept_bucket = ?1",
                params![inp.concept_bucket],
                |r| Ok((r.get::<_, i64>(0)?, r.get(1)?)),
            )
            .map_err(|e| format!("failed to query concept stats: {e}"))?;
        let concept_attempts = concept_attempts_i.max(0) as u64;

        Ok(RecordAttemptResult {
            attempt_id,
            total_attempts,
            concept_avg_loss_pt: round3(concept_avg),
            concept_attempts,
        })
    }

    pub fn leak_report(
        &self,
        limit: Option<usize>,
        preset: Option<&str>,
        theme: Option<&str>,
    ) -> Result<LeakReport, String> {
        let conn = self.conn.lock().map_err(|_| "db mutex poisoned".to_string())?;
        let lim = limit.unwrap_or(500).clamp(1, 5000) as i64;
        let mut stmt = conn
            .prepare(
                "SELECT theme, concept_bucket, street, position, stack_role, ev_loss_pt, severity, bias_tags_json, preset
                 FROM attempts
                 ORDER BY id DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("failed to prepare leak_report query: {e}"))?;

        struct RowData {
            theme: String,
            concept: String,
            street: String,
            position: String,
            stack_role: String,
            ev_loss_pt: f64,
            severity: String,
            bias_tags: Vec<String>,
        }

        let rows_iter = stmt
            .query_map(params![lim], |r| {
                let tags_str: String = r.get(7)?;
                let preset_val: String = r.get(8)?;
                Ok((
                    preset_val,
                    RowData {
                        theme: r.get(0)?,
                        concept: r.get(1)?,
                        street: r.get(2)?,
                        position: r.get(3)?,
                        stack_role: r.get(4)?,
                        ev_loss_pt: r.get(5)?,
                        severity: r.get(6)?,
                        bias_tags: serde_json::from_str(&tags_str).unwrap_or_default(),
                    },
                ))
            })
            .map_err(|e| format!("failed to read attempts: {e}"))?;

        let mut rows: Vec<RowData> = Vec::new();
        for item in rows_iter {
            let (p_val, rd) = item.map_err(|e| format!("row decode error: {e}"))?;
            if let Some(pf) = preset {
                if !p_val.eq_ignore_ascii_case(pf) {
                    continue;
                }
            }
            if let Some(tf) = theme {
                if !rd.theme.eq_ignore_ascii_case(tf) {
                    continue;
                }
            }
            rows.push(rd);
        }

        let total_attempts = rows.len() as u64;
        let total_ev_loss_pt: f64 = rows.iter().map(|r| r.ev_loss_pt).sum();
        let overall_avg_loss_pt = if total_attempts > 0 {
            total_ev_loss_pt / total_attempts as f64
        } else {
            0.0
        };

        // Trend: rows are ordered newest-first
        let recent_20 = if !rows.is_empty() {
            let slice = &rows[..rows.len().min(20)];
            Some(round3(
                slice.iter().map(|r| r.ev_loss_pt).sum::<f64>() / slice.len() as f64,
            ))
        } else {
            None
        };
        let prev_20 = if rows.len() > 20 {
            let slice = &rows[20..rows.len().min(40)];
            Some(round3(
                slice.iter().map(|r| r.ev_loss_pt).sum::<f64>() / slice.len() as f64,
            ))
        } else {
            None
        };
        let delta_pt = match (recent_20, prev_20) {
            (Some(r), Some(p)) => Some(round3(r - p)),
            _ => None,
        };

        let mut concepts = AggMap::default();
        let mut themes = AggMap::default();
        let mut roles = AggMap::default();
        let mut streets = AggMap::default();
        let mut positions = AggMap::default();
        let mut tags = AggMap::default();

        for r in &rows {
            concepts.add(&r.concept, r.ev_loss_pt, &r.severity);
            themes.add(&r.theme, r.ev_loss_pt, &r.severity);
            roles.add(&r.stack_role, r.ev_loss_pt, &r.severity);
            streets.add(&r.street, r.ev_loss_pt, &r.severity);
            positions.add(&r.position, r.ev_loss_pt, &r.severity);
            for t in &r.bias_tags {
                tags.add(t, r.ev_loss_pt, &r.severity);
            }
        }

        Ok(LeakReport {
            total_attempts,
            overall_avg_loss_pt: round3(overall_avg_loss_pt),
            total_ev_loss_pt: round3(total_ev_loss_pt),
            est_rp_loss_per_game: round3(overall_avg_loss_pt * 18.0),
            trend: LeakTrend {
                recent_20_avg_pt: recent_20,
                prev_20_avg_pt: prev_20,
                delta_pt,
            },
            top_concepts: concepts.into_sorted(10),
            by_theme: themes.into_sorted(10),
            by_stack_role: roles.into_sorted(10),
            by_street: streets.into_sorted(10),
            by_position: positions.into_sorted(10),
            by_bias_tag: tags.into_sorted(10),
        })
    }

    /// Return the weakest `(theme, concept_bucket)` weighted by recent EV loss, for `theme="weakest"` drills.
    pub fn weakest_concept(&self, preset: Option<&str>) -> Option<(String, String)> {
        let conn = self.conn.lock().ok()?;
        let mut stmt = conn
            .prepare(
                "SELECT theme, concept_bucket, ev_loss_pt, preset
                 FROM attempts
                 ORDER BY id DESC
                 LIMIT 200",
            )
            .ok()?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, f64>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })
            .ok()?;

        let mut scores: HashMap<(String, String), f64> = HashMap::new();
        for (idx, item) in rows.enumerate() {
            let Ok((theme, concept, loss, p)) = item else {
                continue;
            };
            if let Some(pf) = preset {
                if !p.eq_ignore_ascii_case(pf) {
                    continue;
                }
            }
            // Recency-decayed cumulative EV loss
            let w = 0.985f64.powi(idx as i32);
            *scores.entry((theme, concept)).or_insert(0.0) += loss * w;
        }
        scores
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(k, _)| k)
    }

    pub fn get_cached_factsheet(
        &self,
        cache_key: &str,
        model_fingerprint: &str,
        precision: &str,
    ) -> Option<String> {
        let conn = self.conn.lock().ok()?;
        conn.query_row(
            "SELECT factsheet_json FROM solve_cache
             WHERE cache_key = ?1 AND model_fingerprint = ?2 AND precision = ?3",
            params![cache_key, model_fingerprint, precision],
            |r| r.get(0),
        )
        .ok()
    }

    pub fn put_cached_factsheet(
        &self,
        cache_key: &str,
        model_fingerprint: &str,
        precision: &str,
        factsheet_json: &str,
    ) {
        if let Ok(conn) = self.conn.lock() {
            let _ = conn.execute(
                "INSERT OR REPLACE INTO solve_cache
                 (cache_key, model_fingerprint, precision, factsheet_json, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    cache_key,
                    model_fingerprint,
                    precision,
                    factsheet_json,
                    now_unix_secs()
                ],
            );
        }
    }

    pub fn stats(&self) -> DbStats {
        let (total_attempts, cached_solves) = match self.conn.lock() {
            Ok(conn) => {
                let a: u64 = conn
                    .query_row("SELECT COUNT(*) FROM attempts", [], |r| r.get::<_, i64>(0))
                    .unwrap_or(0)
                    .max(0) as u64;
                let c: u64 = conn
                    .query_row("SELECT COUNT(*) FROM solve_cache", [], |r| r.get::<_, i64>(0))
                    .unwrap_or(0)
                    .max(0) as u64;
                (a, c)
            }
            Err(_) => (0, 0),
        };
        DbStats {
            total_attempts,
            cached_solves,
            path: self.path_display.clone(),
        }
    }
}

#[derive(Default)]
struct AggMap {
    map: HashMap<String, (u64, f64, u64, u64)>,
}

impl AggMap {
    fn add(&mut self, key: &str, loss: f64, severity: &str) {
        let e = self.map.entry(key.to_string()).or_insert((0, 0.0, 0, 0));
        e.0 += 1;
        e.1 += loss;
        if severity.eq_ignore_ascii_case("blunder") {
            e.2 += 1;
        } else if severity.eq_ignore_ascii_case("mistake") {
            e.3 += 1;
        }
    }

    fn into_sorted(self, max_items: usize) -> Vec<LeakBucketStat> {
        let mut out: Vec<LeakBucketStat> = self
            .map
            .into_iter()
            .map(|(key, (n, sum, blunders, mistakes))| LeakBucketStat {
                key,
                attempts: n,
                total_ev_loss_pt: round3(sum),
                avg_ev_loss_pt: round3(if n > 0 { sum / n as f64 } else { 0.0 }),
                blunders,
                mistakes,
            })
            .collect();
        out.sort_by(|a, b| b.total_ev_loss_pt.total_cmp(&a.total_ev_loss_pt));
        out.truncate(max_items);
        out
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_record_leak_report_and_cache_roundtrip() {
        let store = CoachStore::open_in_memory().unwrap();
        let res = store
            .record_attempt(&RecordAttemptInput {
                spot_id: "sp_1".into(),
                preset: "legend_base".into(),
                theme: "T2_mid_10_25bb".into(),
                concept_bucket: "T2:btn_vs_co:15bb".into(),
                street: "preflop".into(),
                position: "BTN".into(),
                stack_role: "even".into(),
                eff_bb: 16.0,
                chosen_action: "AllIn(16.0BB)".into(),
                best_action: "ThreeBet(4.4BB)".into(),
                ev_loss_pt: 1.85,
                severity: "blunder".into(),
                bias_tags: vec!["chipev_bias".into()],
                note: Some("over-shoved A5s".into()),
            })
            .unwrap();
        assert_eq!(res.total_attempts, 1);
        assert!((res.concept_avg_loss_pt - 1.85).abs() < 1e-6);

        let rep = store.leak_report(None, Some("legend_base"), None).unwrap();
        assert_eq!(rep.total_attempts, 1);
        assert_eq!(rep.top_concepts[0].key, "T2:btn_vs_co:15bb");
        assert_eq!(rep.by_bias_tag[0].key, "chipev_bias");
        assert_eq!(
            store.weakest_concept(Some("legend_base")),
            Some(("T2_mid_10_25bb".into(), "T2:btn_vs_co:15bb".into()))
        );

        store.put_cached_factsheet("k1", "mf1", "standard", "{\"ok\":true}");
        assert_eq!(
            store.get_cached_factsheet("k1", "mf1", "standard").as_deref(),
            Some("{\"ok\":true}")
        );
        assert!(store.get_cached_factsheet("k1", "mf2", "standard").is_none());
    }
}
