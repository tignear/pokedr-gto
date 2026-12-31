use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoachConfig {
    pub pfvn_path: Option<PathBuf>,
    pub pfvn_3w_path: Option<PathBuf>,
    pub preflop_pack_path: Option<PathBuf>,
    pub preflop_policy_path: Option<PathBuf>,
    pub flop_vnet_path: Option<PathBuf>,
    pub mw_flop_vnet_path: Option<PathBuf>,
    pub flop_critic_path: Option<PathBuf>,
    pub turn_critic_path: Option<PathBuf>,
    pub safe_turn_vnet_path: Option<PathBuf>,
    pub safe_river_vnet_path: Option<PathBuf>,
    pub db_path: PathBuf,
    pub default_preset: String,
    pub ram_cache_capacity: usize,
    pub threads: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct TomlConfigFile {
    pfvn_path: Option<PathBuf>,
    pfvn_3w_path: Option<PathBuf>,
    preflop_pack_path: Option<PathBuf>,
    preflop_policy_path: Option<PathBuf>,
    flop_vnet_path: Option<PathBuf>,
    mw_flop_vnet_path: Option<PathBuf>,
    flop_critic_path: Option<PathBuf>,
    turn_critic_path: Option<PathBuf>,
    safe_turn_vnet_path: Option<PathBuf>,
    safe_river_vnet_path: Option<PathBuf>,
    db_path: Option<PathBuf>,
    default_preset: Option<String>,
    ram_cache_capacity: Option<usize>,
    threads: Option<usize>,
}

impl Default for CoachConfig {
    fn default() -> Self {
        let embedded = pokedr_agent::embedded_models::IS_EMBEDDED;
        Self {
            pfvn_path: if embedded {
                None
            } else {
                discover_model("preflop_flop_avg_v3_icm_gen3.pdrpfvn")
                    .or_else(|| discover_model("preflop_flop_avg_v3_icm_gen2.pdrpfvn"))
                    .or_else(|| discover_model("preflop_flop_avg_v3_icm.pdrpfvn"))
                    .or_else(|| discover_model("preflop_flop_avg_v4.pdrpfvn"))
            },
            pfvn_3w_path: if pokedr_agent::embedded_models::pfvn_3w_bytes().is_some() {
                None
            } else {
                discover_model("preflop_3way_v1.pdrpf3w")
                    .or_else(|| discover_model("preflop_3way_v1_bf16.pdrpf3w"))
                    .or_else(|| discover_model("preflop_3way_v1_int8.pdrpf3w"))
            },
            preflop_pack_path: discover_model("preflop_pack_6max_v1.pdrmpb"),
            preflop_policy_path: discover_model("preflop_policy_v1.pdrpfm"),
            flop_vnet_path: if embedded {
                None
            } else {
                discover_model("flop_end_v161_gen1_opt.pdrvn")
                    .or_else(|| discover_model("flop_end_v161_gen1_final.pdrvn"))
                    .or_else(|| discover_model("flop_end_v16_icm_v2_ef.pdrvn"))
                    .or_else(|| discover_model("flop_end_v16_icm_c48_r2.pdrvn"))
                    .or_else(|| discover_model("flop_end_v14u_c48_r2.pdrvn"))
            },
            mw_flop_vnet_path: if pokedr_agent::embedded_models::mw_flop_vnet_bytes().is_some() {
                None
            } else {
                discover_model("mw_flop_end_v1.pdrmwf")
                    .or_else(|| discover_model("mw_flop_end_v1_bf16.pdrmwf"))
                    .or_else(|| discover_model("mw_flop_end_v1_int8.pdrmwf"))
            },
            flop_critic_path: if embedded {
                None
            } else {
                discover_model("flop_critic_v36_icm.pdrcr2")
                    .or_else(|| discover_model("flop_critic_v35_icm.pdrcr2"))
                    .or_else(|| discover_model("flop_critic_v34_icm.pdrcr2"))
                    .or_else(|| discover_model("flop_critic_v33_icm.pdrcr2"))
                    .or_else(|| discover_model("flop_critic_v31.pdrcr2"))
            },
            turn_critic_path: if embedded {
                None
            } else {
                discover_model("turn_critic_v36_icm.pdrcr2")
                    .or_else(|| discover_model("turn_critic_v35_icm.pdrcr2"))
                    .or_else(|| discover_model("turn_critic_v34_icm.pdrcr2"))
                    .or_else(|| discover_model("turn_critic_v33_icm.pdrcr2"))
                    .or_else(|| discover_model("turn_critic_v31.pdrcr2"))
            },
            safe_turn_vnet_path: if embedded {
                None
            } else {
                discover_model("turn_root_v9_cont_c48_r2.pdrvn")
            },
            safe_river_vnet_path: if embedded {
                None
            } else {
                discover_model("river_v6_r2_100k_c48.pdrvn")
            },
            db_path: default_db_path(),
            default_preset: "legend_base".to_string(),
            ram_cache_capacity: 64,
            threads: None,
        }
    }
}

impl CoachConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_overrides(
        toml_path: Option<&Path>,
        db_override: Option<PathBuf>,
        pfvn_override: Option<PathBuf>,
        pfvn_3w_override: Option<PathBuf>,
        flop_vnet_override: Option<PathBuf>,
        mw_flop_vnet_override: Option<PathBuf>,
        flop_critic_override: Option<PathBuf>,
        turn_critic_override: Option<PathBuf>,
        safe_turn_vnet_override: Option<PathBuf>,
        safe_river_vnet_override: Option<PathBuf>,
        threads_override: Option<usize>,
    ) -> Result<Self, String> {
        let mut cfg = Self::default();

        if let Some(p) = toml_path {
            let text = std::fs::read_to_string(p)
                .map_err(|e| format!("failed to read config {}: {e}", p.display()))?;
            let parsed: TomlConfigFile = toml::from_str(&text)
                .map_err(|e| format!("failed to parse TOML {}: {e}", p.display()))?;
            if parsed.pfvn_path.is_some() {
                cfg.pfvn_path = parsed.pfvn_path;
            }
            if parsed.pfvn_3w_path.is_some() {
                cfg.pfvn_3w_path = parsed.pfvn_3w_path;
            }
            if parsed.preflop_pack_path.is_some() {
                cfg.preflop_pack_path = parsed.preflop_pack_path;
            }
            if parsed.preflop_policy_path.is_some() {
                cfg.preflop_policy_path = parsed.preflop_policy_path;
            }
            if parsed.flop_vnet_path.is_some() {
                cfg.flop_vnet_path = parsed.flop_vnet_path;
            }
            if parsed.mw_flop_vnet_path.is_some() {
                cfg.mw_flop_vnet_path = parsed.mw_flop_vnet_path;
            }
            if parsed.flop_critic_path.is_some() {
                cfg.flop_critic_path = parsed.flop_critic_path;
            }
            if parsed.turn_critic_path.is_some() {
                cfg.turn_critic_path = parsed.turn_critic_path;
            }
            if parsed.safe_turn_vnet_path.is_some() {
                cfg.safe_turn_vnet_path = parsed.safe_turn_vnet_path;
            }
            if parsed.safe_river_vnet_path.is_some() {
                cfg.safe_river_vnet_path = parsed.safe_river_vnet_path;
            }
            if let Some(db) = parsed.db_path {
                cfg.db_path = db;
            }
            if let Some(preset) = parsed.default_preset {
                cfg.default_preset = preset;
            }
            if let Some(cap) = parsed.ram_cache_capacity {
                cfg.ram_cache_capacity = cap.max(4);
            }
            if parsed.threads.is_some() {
                cfg.threads = parsed.threads;
            }
        }

        // Environment variable overrides
        if let Ok(v) = std::env::var("POKEDR_COACH_DB") {
            if !v.trim().is_empty() {
                cfg.db_path = PathBuf::from(v);
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_PFVN") {
            if !v.trim().is_empty() {
                cfg.pfvn_path = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_PFVN_3W") {
            if !v.trim().is_empty() {
                cfg.pfvn_3w_path = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_PREFLOP_PACK") {
            if !v.trim().is_empty() {
                cfg.preflop_pack_path = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_PREFLOP_POLICY") {
            if !v.trim().is_empty() {
                cfg.preflop_policy_path = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_FLOP_VNET") {
            if !v.trim().is_empty() {
                cfg.flop_vnet_path = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_MW_FLOP_VNET") {
            if !v.trim().is_empty() {
                cfg.mw_flop_vnet_path = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_FLOP_CRITIC") {
            if !v.trim().is_empty() {
                cfg.flop_critic_path = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_TURN_CRITIC") {
            if !v.trim().is_empty() {
                cfg.turn_critic_path = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_SAFE_TURN_VNET") {
            if !v.trim().is_empty() {
                cfg.safe_turn_vnet_path = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("POKEDR_COACH_SAFE_RIVER_VNET") {
            if !v.trim().is_empty() {
                cfg.safe_river_vnet_path = Some(PathBuf::from(v));
            }
        }

        // CLI argument overrides
        if let Some(db) = db_override {
            cfg.db_path = db;
        }
        if pfvn_override.is_some() {
            cfg.pfvn_path = pfvn_override;
        }
        if pfvn_3w_override.is_some() {
            cfg.pfvn_3w_path = pfvn_3w_override;
        }
        if flop_vnet_override.is_some() {
            cfg.flop_vnet_path = flop_vnet_override;
        }
        if mw_flop_vnet_override.is_some() {
            cfg.mw_flop_vnet_path = mw_flop_vnet_override;
        }
        if flop_critic_override.is_some() {
            cfg.flop_critic_path = flop_critic_override;
        }
        if turn_critic_override.is_some() {
            cfg.turn_critic_path = turn_critic_override;
        }
        if safe_turn_vnet_override.is_some() {
            cfg.safe_turn_vnet_path = safe_turn_vnet_override;
        }
        if safe_river_vnet_override.is_some() {
            cfg.safe_river_vnet_path = safe_river_vnet_override;
        }
        if threads_override.is_some() {
            cfg.threads = threads_override;
        }

        Ok(cfg)
    }

    /// Stable fingerprint of configured model files (name + byte length + mtime) for L2 cache invalidation.
    pub fn model_fingerprint(&self) -> String {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        // Bump cache schema version when solver normalization / depth / 3-way semantics change.
        mix(&mut h, b"coach_scale_v8_pf_pack_policy_3way");
        let slots: [(&str, &Option<PathBuf>, Option<(&'static str, &'static [u8])>); 10] = [
            ("pfvn", &self.pfvn_path, pokedr_agent::embedded_models::pfvn_bytes()),
            ("pfvn3w", &self.pfvn_3w_path, pokedr_agent::embedded_models::pfvn_3w_bytes()),
            ("pfpack", &self.preflop_pack_path, None),
            ("pfpol", &self.preflop_policy_path, None),
            ("flop", &self.flop_vnet_path, pokedr_agent::embedded_models::flop_vnet_bytes()),
            ("mwflop", &self.mw_flop_vnet_path, pokedr_agent::embedded_models::mw_flop_vnet_bytes()),
            ("fcrit", &self.flop_critic_path, pokedr_agent::embedded_models::flop_critic_bytes()),
            ("tcrit", &self.turn_critic_path, pokedr_agent::embedded_models::turn_critic_bytes()),
            ("sturn", &self.safe_turn_vnet_path, pokedr_agent::embedded_models::safe_turn_vnet_bytes()),
            ("sriv", &self.safe_river_vnet_path, pokedr_agent::embedded_models::safe_river_vnet_bytes()),
        ];
        for (tag, opt, emb) in slots {
            mix(&mut h, tag.as_bytes());
            if let Some(p) = opt {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    mix(&mut h, name.as_bytes());
                }
                if let Ok(md) = std::fs::metadata(p) {
                    mix(&mut h, &md.len().to_le_bytes());
                    if let Ok(mt) = md.modified() {
                        if let Ok(dur) = mt.duration_since(UNIX_EPOCH) {
                            mix(&mut h, &dur.as_secs().to_le_bytes());
                        }
                    }
                }
            } else if let Some((name, bytes)) = emb {
                mix(&mut h, b"embedded:");
                mix(&mut h, name.as_bytes());
                mix(&mut h, &(bytes.len() as u64).to_le_bytes());
            } else {
                mix(&mut h, b"none");
            }
        }
        format!("mf_{h:016x}")
    }
}

fn default_db_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("pokedr-coach").join("coach.db");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("pokedr-coach")
                .join("coach.db");
        }
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        if !local_app_data.trim().is_empty() {
            return PathBuf::from(local_app_data)
                .join("pokedr-coach")
                .join("coach.db");
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        if !profile.trim().is_empty() {
            return PathBuf::from(profile)
                .join(".pokedr-coach")
                .join("coach.db");
        }
    }
    PathBuf::from("pokedr-coach.db")
}

/// Search common relative locations (`./work/models`, `../..` for git worktrees, and env `POKEDR_MODELS_DIR`).
pub fn discover_model(filename: &str) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("POKEDR_MODELS_DIR") {
        let cand = PathBuf::from(dir).join(filename);
        if cand.is_file() {
            return Some(cand);
        }
    }
    let rel_bases = [
        PathBuf::from("work/models"),
        PathBuf::from("../work/models"),
        PathBuf::from("../../work/models"),
        PathBuf::from("../../../work/models"),
    ];
    for base in &rel_bases {
        let cand = base.join(filename);
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..6 {
            if let Some(dir) = cur {
                let cand = dir.join("work/models").join(filename);
                if cand.is_file() {
                    return Some(cand);
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_fingerprint_changes_with_3way_models() {
        let mut base = CoachConfig::default();
        base.pfvn_3w_path = None;
        base.mw_flop_vnet_path = None;
        let fp_base = base.model_fingerprint();

        let mut with_pf3w = base.clone();
        with_pf3w.pfvn_3w_path = Some(PathBuf::from("nonexistent_pf3w.pdrpf3w"));
        let fp_pf3w = with_pf3w.model_fingerprint();
        assert_ne!(fp_base, fp_pf3w);

        let mut with_mwf = base.clone();
        with_mwf.mw_flop_vnet_path = Some(PathBuf::from("nonexistent_mwf.pdrmwf"));
        let fp_mwf = with_mwf.model_fingerprint();
        assert_ne!(fp_base, fp_mwf);
        assert_ne!(fp_pf3w, fp_mwf);
    }
}
