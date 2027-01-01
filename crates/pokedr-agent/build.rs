use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const EMBED_SPECS: &[(&str, &str)] = &[
    ("PFVN", "preflop_flop_avg_v3_icm_gen3.pdrpfvn"),
    ("FLOP_VNET", "flop_end_v161_gen1_opt.pdrvn"),
    ("FLOP_CRITIC", "flop_critic_v36_icm.pdrcr2"),
    ("TURN_CRITIC", "turn_critic_v36_icm.pdrcr2"),
    ("SAFE_TURN_VNET", "turn_root_v9_cont_c48_r2.pdrvn"),
    ("SAFE_RIVER_VNET", "river_v6_r2_100k_c48.pdrvn"),
    ("PREFLOP_BP_200BB", "preflop_200bb_pdrpf3_v5b.pdrpf"),
];

const OPTIONAL_EMBED_SPECS: &[(&str, &[&str])] = &[
    (
        "PFVN_3W",
        &[
            "preflop_3way_v1.pdrpf3w",
            "preflop_3way_v1_bf16.pdrpf3w",
            "preflop_3way_v1_int8.pdrpf3w",
        ],
    ),
    (
        "MW_FLOP_VNET",
        &[
            "mw_flop_end_v1.pdrmwf",
            "mw_flop_end_v1_bf16.pdrmwf",
            "mw_flop_end_v1_int8.pdrmwf",
        ],
    ),
];

fn find_models_dir(manifest_dir: &Path) -> Option<PathBuf> {
    if let Ok(dir) = env::var("POKEDR_EMBED_MODELS_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    if let Ok(dir) = env::var("POKEDR_MODELS_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    // Walk up ancestors from crates/pokedr-agent to find `<repo>/work/models`
    // (works in both main repo and `.worktrees/<name>`).
    for ancestor in manifest_dir.ancestors() {
        let cand = ancestor.join("work").join("models");
        if cand.join(EMBED_SPECS[0].1).is_file() {
            return Some(cand);
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-env-changed=POKEDR_EMBED_MODELS_DIR");
    println!("cargo:rerun-if-env-changed=POKEDR_MODELS_DIR");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let gen_path = out_dir.join("embedded_models_gen.rs");

    if env::var_os("CARGO_FEATURE_EMBED_MODELS").is_none() {
        fs::write(&gen_path, "// embed-models feature disabled\n")
            .expect("write empty embedded_models_gen.rs");
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let models_dir = find_models_dir(&manifest_dir).unwrap_or_else(|| {
        panic!(
            "embed-models feature enabled, but could not find models directory containing {}. \
             Set POKEDR_EMBED_MODELS_DIR=/path/to/models (or unpack pokedr-models-*.tar.gz into work/models).",
            EMBED_SPECS[0].1
        )
    });
    if let Ok(canon_dir) = fs::canonicalize(&models_dir) {
        let dir_str = canon_dir.to_string_lossy().to_string();
        let clean_dir = dir_str.strip_prefix(r"\\?\").unwrap_or(&dir_str);
        println!("cargo:rerun-if-changed={clean_dir}");
    }

    let mut code = String::new();
    for &(const_name, filename) in EMBED_SPECS {
        let full = models_dir.join(filename);
        let canon = fs::canonicalize(&full).unwrap_or_else(|e| {
            panic!(
                "embed-models missing required model file {} (in {}): {e}",
                filename,
                models_dir.display()
            )
        });
        // Strip Windows verbatim prefix `\\?\` so `include_bytes!` works cleanly everywhere.
        let path_str = canon.to_string_lossy().to_string();
        let clean_path = path_str.strip_prefix(r"\\?\").unwrap_or(&path_str);
        println!("cargo:rerun-if-changed={clean_path}");
        code.push_str(&format!(
            "pub const {const_name}_NAME: &str = \"{filename}\";\n"
        ));
        code.push_str(&format!(
            "pub static {const_name}_BYTES: &[u8] = include_bytes!(r#\"{clean_path}\"#);\n"
        ));
    }

    for &(const_name, candidates) in OPTIONAL_EMBED_SPECS {
        let mut found: Option<(&str, String)> = None;
        for &filename in candidates {
            let full = models_dir.join(filename);
            if full.is_file() {
                if let Ok(canon) = fs::canonicalize(&full) {
                    let path_str = canon.to_string_lossy().to_string();
                    let clean_path = path_str.strip_prefix(r"\\?\").unwrap_or(&path_str).to_string();
                    println!("cargo:rerun-if-changed={clean_path}");
                    found = Some((filename, clean_path));
                    break;
                }
            }
        }
        if let Some((filename, clean_path)) = found {
            code.push_str(&format!(
                "pub static {const_name}: Option<(&str, &[u8])> = Some((\"{filename}\", include_bytes!(r#\"{clean_path}\"#)));\n"
            ));
        } else {
            code.push_str(&format!(
                "pub static {const_name}: Option<(&str, &[u8])> = None;\n"
            ));
        }
    }

    fs::write(&gen_path, code).expect("write embedded_models_gen.rs");
}
