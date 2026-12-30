//! Exact Non-Zero-Sum Tournament / ICM / Satellite / Cash-Rake-Cap / 6-Max MTT Flop-End Dataset Generator.
//!
//! Solves exact 49-Turn x 48-River (`DepthLimit::None`, ZERO neural bootstrapping) postflop trees
//! under general utility curves (`IcmConfig` for 3..=8-max Bubble/FT/Satellites, `RakeConfig` for
//! 5% Rake Cap, and ChipEV for 6-max position-asymmetric leaves), filters strictly by exact
//! `nash_conv / pot`, and emits aligned `.pdrds` + `.pdrtc` (`PDRTC001`, 144 bytes/sample) files
//! ready for `PDRVN015-Tourney` training.

use crate::belief::{BeliefState, NUM_PRIVATE_COMBOS, all_1326_combos, combo_index_1326};
use crate::dataset::{DatasetSample, PbsRecord, build_suit_symmetric_range, write_pdrds_file};
use crate::equity_features::compute_exact_equity_features_for_combos;
use crate::mtt_preflop::{MttPreflopSpot, MttReachedFlopLeaf, solve_mtt_preflop};
use crate::preflop_solver::{canonical_1755_flops, class169_from_cards};
use crate::state::Seat;
use pokedr_core::{
    ActionAbstraction, BetSizeSpec, Board, Card, ChanceExpansion, ComboWeight, DepthLimit,
    HU_CURVE_KNOTS, HuUtilityCurve, IcmConfig, KAPPA_DIM, KAPPA_V16_DIM, LeafUtilityCurve,
    NodeLocalCfrSolver, Player, PublicState, RakeConfig, RaiseSizeSpec, RealCfrAverageStrategy,
    RealCfrConfig, RealCfrVariant, Street, StreetTemplate, TreeBuilder, TreeTemplate,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub const PDRTC_MAGIC: &[u8; 8] = b"PDRTC001";
pub const PDRTC_RECORD_BYTES: usize = 144;

pub const PDRTC2_MAGIC: &[u8; 8] = b"PDRTC002";
pub const HU_HULL_MAX: usize = 68;
pub const PDRTC2_RECORD_BYTES: usize = 1240;

pub const PDRTGRP_MAGIC: &[u8; 8] = b"PDRTGRP2";

/// Streaming FIPS 180-4 SHA-256 hasher (zero external dependencies, O(1) memory) for cryptographic
/// primary-to-sidecar shard binding (`.pdrtgrp`, `.pdrgrp`, `.pdrsob`, `.pdrmanifest.json`,
/// Astra R7-6 & R8 P2-2).
pub struct Sha256Hasher {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256Hasher {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    fn compress(h: &mut [u32; 8], block: &[u8]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.h, &blk);
                self.buf_len = 0;
            }
        }
        let mut chunks = data.chunks_exact(64);
        for blk in &mut chunks {
            Self::compress(&mut self.h, blk);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        let mut tail = [0u8; 128];
        tail[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
        tail[self.buf_len] = 0x80;
        let total_tail = if self.buf_len < 56 { 64 } else { 128 };
        tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_be_bytes());
        for blk in tail[..total_tail].chunks_exact(64) {
            Self::compress(&mut self.h, blk);
        }
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&self.h[i].to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize()
}

pub fn sha256_file(path: impl AsRef<Path>) -> Result<[u8; 32], String> {
    use std::io::Read;
    let file = File::open(path.as_ref())
        .map_err(|e| format!("sha256_file open {} failed: {e}", path.as_ref().display()))?;
    let mut r = std::io::BufReader::with_capacity(1 << 20, file);
    let mut hasher = Sha256Hasher::new();
    let mut chunk = vec![0u8; 1 << 20];
    loop {
        let n = r
            .read(&mut chunk)
            .map_err(|e| format!("sha256_file read {} failed: {e}", path.as_ref().display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&chunk[..n]);
    }
    Ok(hasher.finalize())
}

pub fn sha256_hex(digest: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// RAII cross-process lockfile (`<stem>.pdrmanifest.lock`) serializing concurrent
/// read-modify-rename updates to `<stem>.pdrmanifest.json` (Astra R9 P2-4).
struct ManifestFileLock {
    path: std::path::PathBuf,
}

impl ManifestFileLock {
    fn acquire(manifest_path: &Path) -> Result<Self, String> {
        let lock_path = manifest_path.with_extension("lock");
        for attempt in 0..200u32 {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut f) => {
                    let _ = writeln!(f, "pid={}", std::process::id());
                    return Ok(Self { path: lock_path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    // Recover stale lockfiles left by crashed processes (> 60s old).
                    if let Ok(meta) = std::fs::metadata(&lock_path) {
                        if let Ok(mod_t) = meta.modified() {
                            if mod_t.elapsed().unwrap_or_default().as_secs() > 60 {
                                let _ = std::fs::remove_file(&lock_path);
                                continue;
                            }
                        }
                    }
                    if attempt + 1 == 200 {
                        return Err(format!(
                            "timed out acquiring shard manifest lock {}",
                            lock_path.display()
                        ));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => {
                    return Err(format!(
                        "create shard manifest lock {} failed: {e}",
                        lock_path.display()
                    ));
                }
            }
        }
        Err(format!(
            "timed out acquiring shard manifest lock {}",
            lock_path.display()
        ))
    }
}

impl Drop for ManifestFileLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn parse_manifest_sidecars_for_primary(
    manifest_path: &Path,
    expected_primary_hex: &str,
) -> Result<Option<std::collections::BTreeMap<String, String>>, String> {
    if !manifest_path.exists() {
        return Ok(None);
    }
    if std::fs::symlink_metadata(manifest_path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
    {
        return Err(format!(
            "symlink shard manifest rejected: {}",
            manifest_path.display()
        ));
    }
    let existing = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("read shard manifest {} failed: {e}", manifest_path.display()))?;
    let key_needle = format!("\"primary_sha256\": \"{expected_primary_hex}\"");
    if !existing.contains(&key_needle) {
        return Ok(None);
    }
    let mut sidecars = std::collections::BTreeMap::new();
    if let Some(sc_start) = existing.find("\"sidecars\"") {
        let tail = &existing[sc_start..];
        if let (Some(lb), Some(rb)) = (tail.find('{'), tail.find('}')) {
            for entry in tail[lb + 1..rb].split(',') {
                let parts: Vec<&str> = entry.split(':').collect();
                if parts.len() == 2 {
                    let k = parts[0].trim().trim_matches('"');
                    let v = parts[1].trim().trim_matches('"');
                    if !k.is_empty() && v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()) {
                        sidecars.insert(k.to_string(), v.to_string());
                    }
                }
            }
        }
    }
    Ok(Some(sidecars))
}

/// Verify an existing canonical sidecar (such as `.pdrsob`) against `<stem>.pdrmanifest.json`
/// WITHOUT mutating or minting its cryptographic binding (Astra R9 P1-5).
///
/// Prevents re-enrichment (`enrich-dataset`) from legitimizing a swapped or forged `.pdrsob`!
pub fn verify_existing_manifest_sidecar(
    primary_path: impl AsRef<Path>,
    sidecar_ext: &str,
) -> Result<(), String> {
    let p_in = primary_path.as_ref();
    let p_hex = sha256_hex(&sha256_file(p_in)?);
    let manifest_path = p_in.with_extension("pdrmanifest.json");
    let Some(sidecars) = parse_manifest_sidecars_for_primary(&manifest_path, &p_hex)? else {
        return Ok(());
    };
    let ext_no_dot = sidecar_ext.trim_start_matches('.');
    let sc_path = p_in.with_extension(ext_no_dot);
    if let Some(declared_hex) = sidecars.get(sidecar_ext) {
        if !sc_path.exists() {
            return Err(format!(
                "manifest {} declares {} sidecar which is missing on disk ({})",
                manifest_path.display(),
                sidecar_ext,
                sc_path.display()
            ));
        }
        if std::fs::symlink_metadata(&sc_path)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(true)
        {
            return Err(format!(
                "symlink {} sidecar rejected: {}",
                sidecar_ext,
                sc_path.display()
            ));
        }
        let actual_hex = sha256_hex(&sha256_file(&sc_path)?);
        if &actual_hex != declared_hex {
            return Err(format!(
                "refusing to overwrite tampered {} sidecar {}: SHA-256 {} != manifest {}",
                sidecar_ext,
                sc_path.display(),
                &actual_hex[..16],
                &declared_hex[..16]
            ));
        }
    } else if sc_path.exists() {
        return Err(format!(
            "unregistered {} sidecar {} found alongside existing manifest {} (refusing to legitimize ungenerated sidecar)",
            sidecar_ext,
            sc_path.display(),
            manifest_path.display()
        ));
    }
    Ok(())
}

fn write_manifest_atomic(
    primary_path: &Path,
    new_sidecar: Option<(&str, &Path)>,
) -> Result<(), String> {
    static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
    let primary_ext = primary_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{e}"))
        .unwrap_or_default();
    let p_hex = sha256_hex(&sha256_file(primary_path)?);
    // Neon P2-5: Hash any multi-GB companion sidecar BEFORE acquiring the short cross-process
    // manifest lock so SHA-256 I/O never contends against the lock timeout!
    let new_sc_hashed = match new_sidecar {
        Some((sidecar_ext, s_path)) => Some((sidecar_ext, sha256_hex(&sha256_file(s_path)?))),
        None => None,
    };
    let manifest_path = primary_path.with_extension("pdrmanifest.json");
    let _lock = ManifestFileLock::acquire(&manifest_path)?;

    let mut sidecars =
        parse_manifest_sidecars_for_primary(&manifest_path, &p_hex)?.unwrap_or_default();
    if let Some((sidecar_ext, s_hex)) = new_sc_hashed {
        sidecars.insert(sidecar_ext.to_string(), s_hex);
    }

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"version\": 1,\n");
    json.push_str(&format!("  \"primary_ext\": \"{primary_ext}\",\n"));
    json.push_str(&format!("  \"primary_sha256\": \"{p_hex}\",\n"));
    json.push_str("  \"sidecars\": {\n");
    let entries: Vec<(&String, &String)> = sidecars.iter().collect();
    for (idx, (k, v)) in entries.iter().enumerate() {
        let comma = if idx + 1 < entries.len() { "," } else { "" };
        json.push_str(&format!("    \"{k}\": \"{v}\"{comma}\n"));
    }
    json.push_str("  }\n");
    json.push_str("}\n");

    // Atomic temp-file write + rename in the same directory (Astra R8 P2-2).
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_name = format!(
        "{}.tmp.{pid}.{seq}",
        manifest_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("shard.pdrmanifest.json")
    );
    let tmp_path = manifest_path.with_file_name(tmp_name);
    {
        let mut f = File::create(&tmp_path)
            .map_err(|e| format!("create temp shard manifest {} failed: {e}", tmp_path.display()))?;
        f.write_all(json.as_bytes())
            .map_err(|e| format!("write temp shard manifest {} failed: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync temp shard manifest {} failed: {e}", tmp_path.display()))?;
    }
    std::fs::rename(&tmp_path, &manifest_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "atomic rename shard manifest {} -> {} failed: {e}",
            tmp_path.display(),
            manifest_path.display()
        )
    })
}

/// Atomically create or preserve a primary-only `<stem>.pdrmanifest.json` cryptographic shard manifest.
pub fn write_primary_manifest(primary_path: impl AsRef<Path>) -> Result<(), String> {
    write_manifest_atomic(primary_path.as_ref(), None)
}

/// Atomically create or update the canonical `<stem>.pdrmanifest.json` cryptographic shard manifest
/// binding `primary_path` to its companion sidecar `sidecar_path` (Astra R7-6 & R8 P2-2).
pub fn update_shard_manifest(
    primary_path: impl AsRef<Path>,
    sidecar_ext: &str,
    sidecar_path: impl AsRef<Path>,
) -> Result<(), String> {
    write_manifest_atomic(primary_path.as_ref(), Some((sidecar_ext, sidecar_path.as_ref())))
}

/// Write aligned per-sample source-tree provenance group IDs (`PDRTGRP2`, 52-byte header with
/// embedded primary `.pdrds` SHA-256 + `8*N` bytes) so V16 training splits WHOLE solved trees
/// cleanly with cryptographic primary-file binding (Astra R6 P1-6 & R7-6).
pub fn write_pdrtgrp_file(
    path: impl AsRef<Path>,
    street_tag: u32,
    primary_sha256: &[u8; 32],
    tree_gids: &[u64],
) -> Result<(), String> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
    }
    let file = File::create(path.as_ref())
        .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDRTGRP_MAGIC)
        .map_err(|e| format!("write .pdrtgrp magic failed: {e}"))?;
    w.write_all(&street_tag.to_le_bytes())
        .map_err(|e| format!("write .pdrtgrp street_tag failed: {e}"))?;
    w.write_all(&(tree_gids.len() as u64).to_le_bytes())
        .map_err(|e| format!("write .pdrtgrp count failed: {e}"))?;
    w.write_all(primary_sha256)
        .map_err(|e| format!("write .pdrtgrp primary_sha256 failed: {e}"))?;
    for &gid in tree_gids {
        w.write_all(&gid.to_le_bytes())
            .map_err(|e| format!("write .pdrtgrp gid failed: {e}"))?;
    }
    w.flush().map_err(|e| format!("flush .pdrtgrp failed: {e}"))
}

/// Companion per-sample unified `HuUtilityCurve` record (`PDRTC002`, 1,240 bytes) for `PDRVN016-ICM`.
/// Exact byte layout mirrors `PDRTC2_DTYPE` in `train/train_v16_tourney.py`!
#[derive(Debug, Clone)]
pub struct HuTourneyCurveRecord {
    pub kappa_oop: [f32; KAPPA_V16_DIM],
    pub kappa_ip: [f32; KAPPA_V16_DIM],
    pub u_o_knots: [f32; HU_CURVE_KNOTS],
    pub u_i_knots: [f32; HU_CURVE_KNOTS],
    pub u_o_bust_plus: f32,
    pub u_o_ko_minus: f32,
    pub u_i_bust_plus: f32,
    pub u_i_ko_minus: f32,
    pub alpha_ceil_o: f32,
    pub alpha_ceil_i: f32,
    pub delta_ko_raw_o: f32,
    pub delta_ko_raw_i: f32,
    pub u_tie_o: f32,
    pub u_tie_i: f32,
    pub u_max_o: f32,
    pub u_max_i: f32,
    pub hull_pts: [[f32; 2]; HU_HULL_MAX],
    pub nash_conv_pot: f32,
    /// `0=6max-MTT-ChipEV`, `1=Bubble/FT-ICM`, `2=FGS`, `3=Satellite`, `4=RakeCap`, `5=PKO/Mystery`
    pub regime_tag: u32,
}

impl HuTourneyCurveRecord {
    pub fn from_hu_curve(hc: &HuUtilityCurve, nash_conv_pot: f32, regime_tag: u32) -> Self {
        let mut u_o_knots = [0.0f32; HU_CURVE_KNOTS];
        let mut u_i_knots = [0.0f32; HU_CURVE_KNOTS];
        for k in 0..HU_CURVE_KNOTS {
            u_o_knots[k] = hc.u_o_knots[k] as f32;
            u_i_knots[k] = hc.u_i_knots[k] as f32;
        }
        let mut hull_pts = [[0.0f32; 2]; HU_HULL_MAX];
        // Neon P1-1: Serialize the EXACT box-clipped feasible polygon `conv(Gamma) ∩ ([0, u_max_O] x [0, u_max_I])`
        // matching Rust `HuUtilityCurve::project_range_means_to_hull` (never unclipped negative-coordinate vertices!).
        let clipped_hull = hc.clipped_hull_2d();
        let src_hull: &[(f64, f64)] = if !clipped_hull.is_empty() {
            &clipped_hull
        } else {
            &hc.hull_2d
        };
        if !src_hull.is_empty() {
            let n = src_hull.len().min(HU_HULL_MAX);
            for i in 0..n {
                hull_pts[i] = [src_hull[i].0 as f32, src_hull[i].1 as f32];
            }
            let last = hull_pts[n - 1];
            for slot in &mut hull_pts[n..HU_HULL_MAX] {
                *slot = last;
            }
        }
        Self {
            kappa_oop: hc.kappa_v16(true),
            kappa_ip: hc.kappa_v16(false),
            u_o_knots,
            u_i_knots,
            u_o_bust_plus: hc.u_o_bust_plus as f32,
            u_o_ko_minus: hc.u_o_ko_minus as f32,
            u_i_bust_plus: hc.u_i_bust_plus as f32,
            u_i_ko_minus: hc.u_i_ko_minus as f32,
            alpha_ceil_o: hc.alpha_ceil(true) as f32,
            alpha_ceil_i: hc.alpha_ceil(false) as f32,
            delta_ko_raw_o: hc.delta_ko_raw(true) as f32,
            delta_ko_raw_i: hc.delta_ko_raw(false) as f32,
            u_tie_o: hc.u_tilde(true, 0.5) as f32,
            u_tie_i: hc.u_tilde(false, 0.5) as f32,
            u_max_o: hc.u_max(true) as f32,
            u_max_i: hc.u_max(false) as f32,
            hull_pts,
            nash_conv_pot,
            regime_tag,
        }
    }

    pub fn write_le<W: Write>(&self, w: &mut W) -> Result<(), String> {
        let mut buf = [0u8; PDRTC2_RECORD_BYTES];
        let mut off = 0usize;
        let mut put_f32 = |v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        };
        for &v in &self.kappa_oop { put_f32(v); }
        for &v in &self.kappa_ip { put_f32(v); }
        for &v in &self.u_o_knots { put_f32(v); }
        for &v in &self.u_i_knots { put_f32(v); }
        for v in [
            self.u_o_bust_plus, self.u_o_ko_minus, self.u_i_bust_plus, self.u_i_ko_minus,
            self.alpha_ceil_o, self.alpha_ceil_i, self.delta_ko_raw_o, self.delta_ko_raw_i,
            self.u_tie_o, self.u_tie_i, self.u_max_o, self.u_max_i,
        ] {
            put_f32(v);
        }
        for &[x, y] in &self.hull_pts {
            put_f32(x);
            put_f32(y);
        }
        put_f32(self.nash_conv_pot);
        buf[off..off + 4].copy_from_slice(&self.regime_tag.to_le_bytes());
        debug_assert_eq!(off + 4, 1232); // + 8 bytes zero padding -> 1240 bytes
        w.write_all(&buf).map_err(|e| format!("write .pdrtc2 failed: {e}"))
    }
}

pub fn write_pdrtc2_file(
    path: impl AsRef<Path>,
    street_tag: u32,
    records: &[HuTourneyCurveRecord],
) -> Result<(), String> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file = File::create(path.as_ref())
        .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDRTC2_MAGIC)
        .map_err(|e| format!("write .pdrtc2 magic failed: {e}"))?;
    w.write_all(&street_tag.to_le_bytes())
        .map_err(|e| format!("write .pdrtc2 header failed: {e}"))?;
    w.write_all(&(records.len() as u64).to_le_bytes())
        .map_err(|e| format!("write .pdrtc2 count failed: {e}"))?;
    for r in records {
        r.write_le(&mut w)?;
    }
    w.flush().map_err(|e| format!("flush .pdrtc2 failed: {e}"))
}

/// Companion per-sample general-utility curve + exact ground-truth bystander/rake tax record (144 B).
/// Byte layout matches `PDRTC_DTYPE` in `train/train_v15_tourney.py`.
#[derive(Debug, Clone, Copy)]
pub struct TourneyCurveRecord {
    pub kappa_oop: [f32; KAPPA_DIM],
    pub kappa_ip: [f32; KAPPA_DIM],
    pub w_oop: f32,
    pub w_ip: f32,
    pub u_min_oop: f32,
    pub u_max_oop: f32,
    pub u_min_ip: f32,
    pub u_max_ip: f32,
    pub s_min: f32,
    pub s_max: f32,
    pub c_sd_true: f32,
    pub tau_true: f32,
    pub nash_conv_pot: f32,
    /// `0=6max-MTT-ChipEV`, `1=Bubble/FT-ICM`, `2=FGS`, `3=Satellite`, `4=RakeCap`
    pub regime_tag: u32,
}

impl TourneyCurveRecord {
    pub fn write_le<W: Write>(&self, w: &mut W) -> Result<(), String> {
        let mut buf = [0u8; PDRTC_RECORD_BYTES];
        let mut off = 0usize;
        let mut put_f32 = |v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        };
        for &v in &self.kappa_oop {
            put_f32(v);
        }
        for &v in &self.kappa_ip {
            put_f32(v);
        }
        put_f32(self.w_oop);
        put_f32(self.w_ip);
        put_f32(self.u_min_oop);
        put_f32(self.u_max_oop);
        put_f32(self.u_min_ip);
        put_f32(self.u_max_ip);
        put_f32(self.s_min);
        put_f32(self.s_max);
        put_f32(self.c_sd_true);
        put_f32(self.tau_true);
        put_f32(self.nash_conv_pot);
        buf[off..off + 4].copy_from_slice(&self.regime_tag.to_le_bytes());
        debug_assert_eq!(off + 4, 136); // remaining 8 bytes are zero padding to 144-byte record
        w.write_all(&buf).map_err(|e| format!("write .pdrtc failed: {e}"))
    }
}

pub fn write_pdrtc_file(
    path: impl AsRef<Path>,
    street_tag: u32,
    records: &[TourneyCurveRecord],
) -> Result<(), String> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file = File::create(path.as_ref())
        .map_err(|e| format!("failed to create {}: {e}", path.as_ref().display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDRTC_MAGIC)
        .map_err(|e| format!("write .pdrtc magic failed: {e}"))?;
    w.write_all(&street_tag.to_le_bytes())
        .map_err(|e| format!("write .pdrtc header failed: {e}"))?;
    w.write_all(&(records.len() as u64).to_le_bytes())
        .map_err(|e| format!("write .pdrtc count failed: {e}"))?;
    for r in records {
        r.write_le(&mut w)?;
    }
    w.flush().map_err(|e| format!("flush .pdrtc failed: {e}"))
}

#[derive(Debug, Clone)]
pub struct TourneyDatasetGenConfig {
    pub num_trees: usize,
    pub iterations: u32,
    pub seed: u64,
    pub max_combos: usize,
    pub min_chance_reach_frac: f32,
    pub max_nash_conv_pot: f32,
    pub selfplay_pbs: Option<Arc<Vec<PbsRecord>>>,
    /// Optional LBR-harvested hard-PBS bank (`.pdrpbs`, tag=3) for Gen-1+ ReBeL active learning.
    pub hard_pbs: Option<Arc<Vec<PbsRecord>>>,
    /// Fraction of trees drawn from `hard_pbs` when provided (default `0.25`).
    pub hard_pbs_frac: f32,
    /// When true, solves a paired multi-utility contrast (primary non-ChipEV tourney regime +
    /// either ChipEV or a distinct second tourney regime on the exact same board, ranges, pot,
    /// and effective stack, sharing one `.pdrtgrp` source-tree ID).
    pub paired_contrast: bool,
    /// Optional `PDRPFVN2/3` path to pre-solve realistic Stage-3 6-max MTT preflop ranges at startup.
    pub preflop_vnet: Option<Arc<crate::preflop_vnet::PreflopFlopAvgNet>>,
    /// Optional `Flop-End PDRVN016-ICM` evaluator: when `Some`, solves fast 1-street `BeforeChance(Flop)`
    /// across all 6 regimes and emits `street_tag = 30` Flop-Root `.pdrds` + `.pdrtc` + `.pdrtc2`!
    pub flop_end_vnet: Option<Arc<dyn pokedr_core::LeafValueEvaluator>>,
    /// Optional `PDRCR002-ICM` Flop Critic to select realistic continuous Flop plans when `flop_end_vnet` is set!
    pub sizing_prior: Option<Arc<crate::sizing_prior::AcmSizingPriorNet>>,
}

#[derive(Debug, Clone)]
pub struct TourneyDatasetGenStats {
    pub trees_attempted: usize,
    pub trees_kept: usize,
    pub end_samples: usize,
    pub regime_counts: [usize; 6],
    pub mean_nash_conv_pot: f64,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Copy)]
struct FastRng(u64);

impl FastRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn next_range(&mut self, lo: usize, hi_excl: usize) -> usize {
        if hi_excl <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }
}

fn build_mtt_6max_leaf_bank(
    pfvn: Option<&crate::preflop_vnet::PreflopFlopAvgNet>,
) -> Result<Vec<MttReachedFlopLeaf>, String> {
    let spots = [
        // 6-max 30BB + 1BB Ante ChipEV
        MttPreflopSpot::new(vec![3000; 6], 50, 100, 0, 100, vec![1.0]),
        // 6-max Bubble 50/35/25/18/14/10 BB, pays 4
        MttPreflopSpot::new(
            vec![5000, 3500, 2500, 1800, 1400, 1000],
            50,
            100,
            0,
            100,
            vec![0.42, 0.26, 0.19, 0.13],
        ),
        // 6-max Deep FT 60/45/35/25/20/15 BB, pays 5
        MttPreflopSpot::new(
            vec![6000, 4500, 3500, 2500, 2000, 1500],
            50,
            100,
            0,
            100,
            vec![0.38, 0.24, 0.17, 0.12, 0.09],
        ),
        // 5-max Satellite 45/25/18/14/10 BB, 3 equal tickets
        MttPreflopSpot::new(
            vec![4500, 2500, 1800, 1400, 1000],
            50,
            100,
            0,
            100,
            vec![1.0, 1.0, 1.0],
        ),
    ];
    let Some(pvn) = pfvn else {
        return Ok(Vec::new());
    };
    let mut leaves = Vec::new();
    for (spot_idx, sp) in spots.iter().enumerate() {
        let sol = solve_mtt_preflop(sp.clone(), pvn, None, 90).map_err(|e| {
            format!(
                "tourney_dataset MTT leaf bank spot #{spot_idx} (stacks={:?}) failed: {e}",
                sp.stacks
            )
        })?;
        for lf in sol.flop_leaves {
            if lf.reach_prob >= 0.003 && lf.pot > 0 && lf.oop_stack.min(lf.ip_stack) >= 200 {
                leaves.push(lf);
            }
        }
    }
    if leaves.is_empty() {
        return Err("tourney_dataset MTT leaf bank harvested 0 leaves".to_string());
    }
    Ok(leaves)
}

enum UtilityRegime {
    ChipEv,
    Icm(IcmConfig),
    Rake(RakeConfig),
}

fn sample_utility_regime(
    rng: &mut FastRng,
    pot: u32,
    eff_stack: u32,
) -> (u32, u32, u32, UtilityRegime) {
    // Returns (regime_tag, oop_stack, ip_stack, regime) where min(oop_stack, ip_stack) == eff_stack!
    // 6 unified regimes:
    //   0: 6-max MTT ChipEV (8%)
    //   1: 3..=9-max MH-ICM Bubble & Final Table (35%)
    //   2: FGS-1 / FGS-2 short-stack blinds pressure (15%)
    //   3: Extreme 4..=10-player Satellites (20%)
    //   4: Cash-Game Capped Rake (7%)
    //   5: PKO / Mystery Bounty step-function (15%)
    let u = rng.next_f32();
    if u < 0.35 {
        let n_other = rng.next_range(1, 8); // 1..=7 other players -> 3..=9-max table
        let asym_u = rng.next_f32();
        let (oop_s, ip_s) = if asym_u < 0.32 {
            let mult = 1.0 + 0.18 * rng.next_f32();
            if rng.next_f32() < 0.5 {
                (((eff_stack as f32 * mult).round() as u32), eff_stack)
            } else {
                (eff_stack, ((eff_stack as f32 * mult).round() as u32))
            }
        } else if asym_u < 0.66 {
            let mult = 1.3 + 4.2 * rng.next_f32();
            (((eff_stack as f32 * mult).round() as u32), eff_stack)
        } else {
            let mult = 1.3 + 4.2 * rng.next_f32();
            (eff_stack, ((eff_stack as f32 * mult).round() as u32))
        };
        let mut others = Vec::with_capacity(n_other);
        for k in 0..n_other {
            let frac = if k == 0 && rng.next_f32() < 0.65 {
                0.20 + 0.65 * rng.next_f32()
            } else {
                0.35 + 2.15 * rng.next_f32()
            };
            others.push(((eff_stack as f64) * (frac as f64)).max(pot as f64 * 0.45));
        }
        let n_players = 2 + n_other;
        let payouts: Vec<f64> = match n_players {
            3 => if rng.next_f32() < 0.70 { vec![0.65, 0.35] } else { vec![0.50, 0.30, 0.20] },
            4 => if rng.next_f32() < 0.55 { vec![0.50, 0.30, 0.20] } else { vec![0.65, 0.35] },
            5 => vec![0.42, 0.26, 0.19, 0.13],
            6 => if rng.next_f32() < 0.5 { vec![0.38, 0.24, 0.17, 0.12, 0.09] } else { vec![0.42, 0.26, 0.19, 0.13] },
            7 => vec![0.35, 0.23, 0.16, 0.11, 0.08, 0.07],
            8 => vec![0.31, 0.21, 0.15, 0.11, 0.08, 0.06, 0.045, 0.035],
            _ => vec![0.28, 0.19, 0.14, 0.105, 0.08, 0.065, 0.055, 0.045, 0.04],
        };
        let icm = IcmConfig::new(pot, oop_s, ip_s, others, payouts).expect("valid ICM regime");
        (1, oop_s, ip_s, UtilityRegime::Icm(icm))
    } else if u < 0.50 {
        let fgs_depth: u8 = if rng.next_f32() < 0.72 { 1 } else { 2 };
        let n_other = if fgs_depth == 2 {
            rng.next_range(1, 3)
        } else {
            rng.next_range(1, 5)
        };
        let asym_u = rng.next_f32();
        let (oop_s, ip_s) = if asym_u < 0.35 {
            (eff_stack, eff_stack)
        } else if asym_u < 0.675 {
            let mult = 1.4 + 2.8 * rng.next_f32();
            (((eff_stack as f32 * mult).round() as u32), eff_stack)
        } else {
            let mult = 1.4 + 2.8 * rng.next_f32();
            (eff_stack, ((eff_stack as f32 * mult).round() as u32))
        };
        let mut others = Vec::with_capacity(n_other);
        for k in 0..n_other {
            let frac = if k == 0 {
                0.25 + 0.55 * rng.next_f32()
            } else {
                0.45 + 1.65 * rng.next_f32()
            };
            others.push(((eff_stack as f64) * (frac as f64)).max(pot as f64 * 0.4));
        }
        let n_players = 2 + n_other;
        let payouts: Vec<f64> = match n_players {
            3 => vec![0.65, 0.35],
            4 => vec![0.50, 0.30, 0.20],
            5 => vec![0.42, 0.26, 0.19, 0.13],
            _ => vec![0.38, 0.24, 0.17, 0.12, 0.09],
        };
        let bb = ((eff_stack as f64) / (5.0 + 20.0 * rng.next_f32() as f64)).max(20.0);
        let spec = crate::subgame::TournamentIcmSpec::new(others, payouts)
            .with_fgs_depth(fgs_depth)
            .with_blinds(0.5 * bb, bb, 0.0, bb);
        let icm = spec
            .build_icm_config(pot, oop_s, ip_s)
            .expect("valid FGS regime");
        (2, oop_s, ip_s, UtilityRegime::Icm(icm))
    } else if u < 0.70 {
        let k_seats = rng.next_range(2, 9);
        let n_extra_bust = if k_seats >= 7 || rng.next_f32() < 0.72 { 1 } else { 2 };
        let n_players = (k_seats + n_extra_bust).min(10);
        let n_other = n_players - 2;
        let payouts = vec![1.0; k_seats.min(n_players - 1)];
        let lock_mode = rng.next_f32();
        let (oop_s, ip_s) = if lock_mode < 0.36 {
            let mult = 2.5 + 7.5 * rng.next_f32();
            (((eff_stack as f32 * mult).round() as u32), eff_stack)
        } else if lock_mode < 0.72 {
            let mult = 2.5 + 7.5 * rng.next_f32();
            (eff_stack, ((eff_stack as f32 * mult).round() as u32))
        } else {
            let mult = 1.0 + 0.25 * rng.next_f32();
            if rng.next_f32() < 0.5 {
                (((eff_stack as f32 * mult).round() as u32), eff_stack)
            } else {
                (eff_stack, ((eff_stack as f32 * mult).round() as u32))
            }
        };
        let mut others = Vec::with_capacity(n_other);
        for j in 0..n_other {
            let frac = if j == 0 {
                0.35 + 0.65 * rng.next_f32()
            } else if rng.next_f32() < 0.45 {
                1.5 + 4.0 * rng.next_f32()
            } else {
                0.55 + 1.25 * rng.next_f32()
            };
            others.push(((eff_stack as f64) * (frac as f64)).max(pot as f64 * 0.4));
        }
        let icm = IcmConfig::new(pot, oop_s, ip_s, others, payouts).expect("valid Satellite regime");
        (3, oop_s, ip_s, UtilityRegime::Icm(icm))
    } else if u < 0.85 {
        let n_other = rng.next_range(1, 6);
        let asym_u = rng.next_f32();
        let (oop_s, ip_s) = if asym_u < 0.25 {
            (eff_stack, eff_stack)
        } else if asym_u < 0.625 {
            let mult = 1.25 + 2.75 * rng.next_f32();
            (((eff_stack as f32 * mult).round() as u32), eff_stack)
        } else {
            let mult = 1.25 + 2.75 * rng.next_f32();
            (eff_stack, ((eff_stack as f32 * mult).round() as u32))
        };
        let mut others = Vec::with_capacity(n_other);
        for _ in 0..n_other {
            let frac = 0.4 + 1.8 * rng.next_f32();
            others.push(((eff_stack as f64) * (frac as f64)).max(pot as f64 * 0.5));
        }
        let n_players = 2 + n_other;
        let payouts: Vec<f64> = match n_players {
            3 => vec![0.65, 0.35],
            4 => vec![0.50, 0.30, 0.20],
            5 => vec![0.42, 0.26, 0.19, 0.13],
            6 => vec![0.38, 0.24, 0.17, 0.12, 0.09],
            _ => vec![0.35, 0.23, 0.16, 0.11, 0.08, 0.07],
        };
        let avg_share = 1.0 / (n_players as f64);
        let b_o = avg_share * (0.15 + 1.45 * rng.next_f32() as f64);
        let b_i = avg_share * (0.15 + 1.45 * rng.next_f32() as f64);
        let icm = IcmConfig::new(pot, oop_s, ip_s, others, payouts)
            .expect("valid PKO base ICM")
            .with_pko_bounties(pot, b_o, b_i)
            .expect("valid PKO bounties");
        (5, oop_s, ip_s, UtilityRegime::Icm(icm))
    } else if u < 0.92 {
        let rate = 0.04 + 0.03 * rng.next_f32();
        let cap_frac = 0.04 + 0.45 * rng.next_f32();
        let cap = ((pot as f32) * cap_frac).round().max(20.0) as u32;
        let rake = RakeConfig::new(rate, cap as f32).expect("valid rake");
        (4, eff_stack, eff_stack, UtilityRegime::Rake(rake))
    } else {
        (0, eff_stack, eff_stack, UtilityRegime::ChipEv)
    }
}

/// Sample a unified 6-regime `HuUtilityCurve` (ChipEV / 3..9-max ICM / FGS-1..2 / Extreme Satellite /
/// Capped Rake / PKO Mystery Bounty) for preflop `PDRPFDS3` generation!
pub(crate) fn sample_hu_curve_regime(
    seed: u64,
    pot: u32,
    eff_stack: u32,
) -> (u32, u32, u32, HuUtilityCurve) {
    let mut rng = FastRng::new(seed);
    let (tag, oop_s, ip_s, regime) = sample_utility_regime(&mut rng, pot, eff_stack);
    let hc = match regime {
        UtilityRegime::ChipEv => HuUtilityCurve::chipev(pot, eff_stack, 0, 0),
        UtilityRegime::Icm(icm) => HuUtilityCurve::from_icm(&icm, pot, oop_s, ip_s),
        UtilityRegime::Rake(rake) => HuUtilityCurve::from_rake(rake, pot, oop_s, ip_s, 0, 0),
    };
    (tag, oop_s, ip_s, hc)
}

/// Sample a full 6-regime tournament utility config (`Option<IcmConfig>` + `RakeConfig`)
/// covering 3..9-max MH-ICM, FGS-1/2, Extreme 4..10-player Satellites, PKO/Mystery Bounty,
/// Capped Rake, and ChipEV — used by `gen-critic-data` (`PDRCRD02-ICM`)!
pub(crate) fn sample_tourney_icm_or_rake(
    seed: u64,
    pot: u32,
    eff_stack: u32,
) -> (u32, u32, Option<IcmConfig>, RakeConfig) {
    let mut rng = FastRng::new(seed);
    let (_tag, oop_s, ip_s, regime) = sample_utility_regime(&mut rng, pot, eff_stack);
    match regime {
        UtilityRegime::ChipEv => (oop_s, ip_s, None, RakeConfig::NONE),
        UtilityRegime::Icm(icm) => (oop_s, ip_s, Some(icm), RakeConfig::NONE),
        UtilityRegime::Rake(rake) => (oop_s, ip_s, None, rake),
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_tourney_node_sample(
    board: &Board,
    pot: u32,
    oop_stack: u32,
    ip_stack: u32,
    can_donk: bool,
    curve: &LeafUtilityCurve,
    hu_curve: &HuUtilityCurve,
    oop_combos: &[ComboWeight],
    ip_combos: &[ComboWeight],
    oop_reach: &[f32],
    ip_reach: &[f32],
    oop_cfv_raw: &[f32],
    ip_cfv_raw: &[f32],
    nash_conv_pot: f32,
    regime_tag: u32,
) -> Option<(DatasetSample, TourneyCurveRecord, HuTourneyCurveRecord)> {
    let oop_sum: f32 = oop_reach.iter().sum();
    let ip_sum: f32 = ip_reach.iter().sum();
    if oop_sum <= 1e-9 || ip_sum <= 1e-9 || pot == 0 {
        return None;
    }
    let mut oop_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_card_sum = [0.0f32; 52];
    let mut ip_card_sum = [0.0f32; 52];

    for (i, cw) in oop_combos.iter().enumerate() {
        let r = oop_reach[i];
        if r > 0.0 {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let v = r / oop_sum;
                oop_range_1326[idx] = v;
                oop_card_sum[cw.first.index()] += v;
                oop_card_sum[cw.second.index()] += v;
            }
        }
    }
    for (j, cw) in ip_combos.iter().enumerate() {
        let r = ip_reach[j];
        if r > 0.0 {
            if let Some(idx) = combo_index_1326(cw.first, cw.second) {
                let v = r / ip_sum;
                ip_range_1326[idx] = v;
                ip_card_sum[cw.first.index()] += v;
                ip_card_sum[cw.second.index()] += v;
            }
        }
    }

    let mut oop_norm_arr = [0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_norm_arr = [0.0f32; NUM_PRIVATE_COMBOS];
    oop_norm_arr.copy_from_slice(&oop_range_1326);
    ip_norm_arr.copy_from_slice(&ip_range_1326);
    let eq_feat = compute_exact_equity_features_for_combos(
        board,
        &oop_norm_arr,
        &ip_norm_arr,
        Some((oop_combos, ip_combos)),
    )
    .ok()?;

    let mut pair_mass = 0.0f64;
    let mut sum_u_o = 0.0f64;
    let mut sum_u_i = 0.0f64;
    let mut sum_eq_o = 0.0f64;
    let mut sum_eq_i = 0.0f64;

    for (i, cw) in oop_combos.iter().enumerate() {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_ip = (1.0 - ip_card_sum[cw.first.index()] - ip_card_sum[cw.second.index()]
                + ip_range_1326[idx])
                .max(0.0);
            let opp_mass = ip_sum * m_ip;
            if opp_mass > 1e-9 {
                let cond_u = (oop_cfv_raw[i] as f64) / (opp_mass as f64);
                let u_tilde = if !hu_curve.is_flat_oop() {
                    ((cond_u - hu_curve.u_fold_oop) / hu_curve.d_eff_oop)
                        .clamp(0.0, hu_curve.u_max(true))
                } else {
                    0.0
                };
                oop_cfv_1326[idx] = u_tilde as f32;
                let w = (oop_range_1326[idx] as f64) * (m_ip as f64);
                if w > 0.0 {
                    pair_mass += w;
                    sum_u_o += w * u_tilde;
                    sum_eq_o += w * (eq_feat.eq_oop[idx] as f64);
                }
            }
        }
    }
    for (j, cw) in ip_combos.iter().enumerate() {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_oop = (1.0 - oop_card_sum[cw.first.index()] - oop_card_sum[cw.second.index()]
                + oop_range_1326[idx])
                .max(0.0);
            let opp_mass = oop_sum * m_oop;
            if opp_mass > 1e-9 {
                let cond_u = (ip_cfv_raw[j] as f64) / (opp_mass as f64);
                let u_tilde = if !hu_curve.is_flat_ip() {
                    ((cond_u - hu_curve.u_fold_ip) / hu_curve.d_eff_ip)
                        .clamp(0.0, hu_curve.u_max(false))
                } else {
                    0.0
                };
                ip_cfv_1326[idx] = u_tilde as f32;
                let w = (ip_range_1326[idx] as f64) * (m_oop as f64);
                if w > 0.0 {
                    sum_u_i += w * u_tilde;
                    sum_eq_i += w * (eq_feat.eq_ip[idx] as f64);
                }
            }
        }
    }
    if pair_mass <= 1e-9 {
        return None;
    }

    let mean_eq_o = (sum_eq_o / pair_mass) as f32;
    let mean_eq_i = (sum_eq_i / pair_mass) as f32;
    let mean_u_o = sum_u_o / pair_mass;
    let mean_u_i = sum_u_i / pair_mass;
    let (proj_o, proj_i) = hu_curve.project_range_means_to_hull(mean_u_o, mean_u_i);
    let hull_dist = ((mean_u_o - proj_o).powi(2) + (mean_u_i - proj_i).powi(2)).sqrt();
    if !hull_dist.is_finite() || hull_dist > 0.12 {
        return None;
    }
    let c_sd_true = curve.c_sd(mean_eq_o, mean_eq_i);
    let raw_sum = curve.w_oop * (mean_u_o as f32) + curve.w_ip * (mean_u_i as f32);
    let actual_sum = raw_sum.clamp(curve.s_min, curve.s_max);
    let tau_true = if curve.is_chipev {
        0.0
    } else {
        c_sd_true - actual_sum
    };

    let mut board_cards = [255u8; 5];
    for (i, card) in board.cards().iter().enumerate() {
        board_cards[i] = card.index() as u8;
    }
    let eff_stack = oop_stack.min(ip_stack);
    let sample = DatasetSample {
        board_len: board.cards().len() as u8,
        board_cards,
        can_donk,
        pot: pot as f32,
        eff_stack: eff_stack as f32,
        oop_range: oop_range_1326,
        ip_range: ip_range_1326,
        oop_cfv: oop_cfv_1326,
        ip_cfv: ip_cfv_1326,
        // Strictly NaN on non-zero-sum tournament shards (Carbon Sobolev Mask Rule!)
        d_oop_ev_dlog1p_spr: f32::NAN,
    };
    let tc = TourneyCurveRecord {
        kappa_oop: curve.kappa_oop,
        kappa_ip: curve.kappa_ip,
        w_oop: curve.w_oop,
        w_ip: curve.w_ip,
        u_min_oop: curve.u_min_oop,
        u_max_oop: curve.u_max_oop,
        u_min_ip: curve.u_min_ip,
        u_max_ip: curve.u_max_ip,
        s_min: curve.s_min,
        s_max: curve.s_max,
        c_sd_true,
        tau_true,
        nash_conv_pot,
        regime_tag,
    };
    let tc2 = HuTourneyCurveRecord::from_hu_curve(hu_curve, nash_conv_pot, regime_tag);
    Some((sample, tc, tc2))
}

fn sample_root_from_pbs_bank(
    bank: &[PbsRecord],
    max_combos: usize,
    rng: &mut FastRng,
) -> Result<(Board, u32, u32, pokedr_core::RangeSpec, pokedr_core::RangeSpec, bool), String> {
    let rec = &bank[(rng.next_u64() as usize) % bank.len()];
    let deck = Card::deck();
    let b_cards: Vec<Card> = rec.board_cards[..3]
        .iter()
        .map(|&idx| deck[idx as usize])
        .collect();
    let b = Board::new(b_cards)?;
    let mut belief = BeliefState::uniform();
    belief.sb_weights.copy_from_slice(&rec.ip_range);
    belief.bb_weights.copy_from_slice(&rec.oop_range);
    belief.remove_board_conflicts(&b);
    let oop = build_suit_symmetric_range(&belief, Seat::Bb, &b, max_combos)?;
    let ip = build_suit_symmetric_range(&belief, Seat::Sb, &b, max_combos)?;
    // Normalize pot to 1000 so ICM stack ratios & rake caps are clean integer units
    let spr = (rec.eff_stack / rec.pot.max(1.0)).clamp(0.6, 25.0);
    let pot_u = 1000u32;
    let eff_u = ((pot_u as f32) * spr).round().clamp(500.0, 25_000.0) as u32;
    Ok((b, pot_u, eff_u, oop, ip, rec.can_donk))
}

#[allow(clippy::too_many_arguments)]
fn solve_tourney_tree_for_regime(
    cfg: &TourneyDatasetGenConfig,
    board: &Board,
    pot: u32,
    eff_stack: u32,
    oop_range: &pokedr_core::RangeSpec,
    ip_range: &pokedr_core::RangeSpec,
    can_donk: bool,
    regime_tag: u32,
    oop_stack: u32,
    ip_stack: u32,
    regime: &UtilityRegime,
) -> Result<Option<(Vec<(DatasetSample, TourneyCurveRecord, HuTourneyCurveRecord)>, f32)>, String> {
    // Crisp 2-size Flop + 2-size Turn + 1-size River + 1-raise exact 49x48 tree with automatic
    // All-In snapping (matching exact-flop speed ~10x faster than 3x3x2x2 while preserving full
    // Coercer All-In leverage across low/mid/high SPRs and emitting 6-8 Flop-End leaves per tree!).
    let spr = eff_stack as f32 / pot.max(1) as f32;
    let mut abs = ActionAbstraction::postflop_solver_basic();
    abs.flop = StreetTemplate {
        first_bet_sizes: vec![
            BetSizeSpec::PotFraction(0.33),
            BetSizeSpec::PotFraction(if spr <= 2.5 { 0.65 } else { 0.85 }),
        ],
        donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.33)],
    };
    abs.turn = StreetTemplate {
        first_bet_sizes: vec![
            BetSizeSpec::PotFraction(0.50),
            if spr <= 3.0 {
                BetSizeSpec::AllIn
            } else {
                BetSizeSpec::PotFraction(1.00)
            },
        ],
        donk_bet_sizes: vec![BetSizeSpec::PotFraction(0.50)],
    };
    abs.river = StreetTemplate {
        first_bet_sizes: vec![BetSizeSpec::PotFraction(0.75)],
        donk_bet_sizes: Vec::new(),
    };
    abs.raise.raise_sizes = vec![RaiseSizeSpec::PotFraction(1.00)];
    abs.raise.max_raises_per_street = 1;
    abs.raise.add_all_in_threshold = 0.30;

    let root_state = PublicState {
        street: Street::Flop,
        board: board.clone(),
        pot,
        oop_stack,
        ip_stack,
        oop_street_commit: 0,
        ip_street_commit: 0,
        last_raise_size: 0,
        raises_this_street: 0,
        checks_this_street: 0,
        can_donk,
        player: Player::Oop,
    };
    let is_flop_root_mode = cfg.flop_end_vnet.is_some();
    let depth_limit = if is_flop_root_mode {
        DepthLimit::BeforeChance(Street::Flop)
    } else {
        DepthLimit::None
    };
    let mut tb = TreeBuilder::new(TreeTemplate {
        action_abstraction: abs,
        chance_expansion: ChanceExpansion::Isomorphic,
    })
    .map_err(|e| format!("tourney TreeBuilder::new failed: {e:?}"))?;
    if is_flop_root_mode {
        if let Some(cr) = cfg.sizing_prior.as_deref() {
            let icm_opt = match regime {
                UtilityRegime::Icm(icm) => Some(icm),
                _ => None,
            };
            let rake_v = match regime {
                UtilityRegime::Rake(r) => *r,
                _ => RakeConfig::NONE,
            };
            if let (Ok(po), Ok(pi)) = (
                cr.propose_flop_plan(
                    &root_state,
                    oop_range,
                    ip_range,
                    Player::Oop,
                    icm_opt,
                    rake_v,
                    1,
                ),
                cr.propose_flop_plan(
                    &root_state,
                    oop_range,
                    ip_range,
                    Player::Ip,
                    icm_opt,
                    rake_v,
                    1,
                ),
            ) {
                let mut oop_raises = po.hero_flop_raises;
                let mut ip_raises = pi.hero_flop_raises;
                let ensure_micro =
                    |bets: &[BetSizeSpec], opp_raises: &mut Vec<RaiseSizeSpec>| {
                        let has_small = bets
                            .iter()
                            .any(|b| matches!(*b, BetSizeSpec::PotFraction(f) if f <= 0.35));
                        if has_small
                            && !opp_raises.iter().any(|r| {
                                matches!(*r, RaiseSizeSpec::PotFraction(f) if f >= 1.35)
                            })
                        {
                            opp_raises.push(RaiseSizeSpec::PotFraction(1.50));
                        }
                    };
                ensure_micro(&po.hero_flop_bets, &mut ip_raises);
                ensure_micro(&pi.hero_flop_bets, &mut oop_raises);
                tb = tb
                    .with_player_street_bets(
                        Street::Flop,
                        Player::Oop,
                        po.hero_flop_bets,
                        po.hero_apply_on_donk,
                    )
                    .with_player_street_raises(Street::Flop, Player::Oop, oop_raises)
                    .with_player_street_max_raises(
                        Street::Flop,
                        Player::Oop,
                        po.hero_max_raises.max(1),
                    )
                    .with_player_street_bets(
                        Street::Flop,
                        Player::Ip,
                        pi.hero_flop_bets,
                        pi.hero_apply_on_donk,
                    )
                    .with_player_street_raises(Street::Flop, Player::Ip, ip_raises)
                    .with_player_street_max_raises(
                        Street::Flop,
                        Player::Ip,
                        pi.hero_max_raises.max(1),
                    );
            }
        }
    }
    let tree = tb
        .build_from_state(root_state, oop_range.clone(), ip_range.clone(), depth_limit)
        .map_err(|e| format!("tourney tree build failed: {e:?}"))?;

    let mut solver = NodeLocalCfrSolver::new_with_leaf_evaluator(
        tree,
        oop_range.clone(),
        ip_range.clone(),
        cfg.flop_end_vnet.clone(),
    )?;
    match regime {
        UtilityRegime::ChipEv => {}
        UtilityRegime::Icm(icm) => solver.set_icm(icm.clone())?,
        UtilityRegime::Rake(rake) => solver.set_rake(*rake)?,
    }
    let cfr_cfg = RealCfrConfig {
        iterations: cfg.iterations,
        variant: RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 3.5,
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };
    solver.run_with_progress(cfr_cfg, |_| {})?;

    // Strict non-zero-sum equilibrium convergence filter!
    let exp = solver.exploitability(0)?;
    let (root_curve, root_hu) = match regime {
        UtilityRegime::ChipEv => (
            LeafUtilityCurve::chipev(pot, eff_stack, 0, 0),
            HuUtilityCurve::chipev(pot, eff_stack, 0, 0),
        ),
        UtilityRegime::Icm(icm) => (
            LeafUtilityCurve::from_icm(icm, pot, oop_stack, ip_stack),
            HuUtilityCurve::from_icm(icm, pot, oop_stack, ip_stack),
        ),
        UtilityRegime::Rake(rake) => (
            LeafUtilityCurve::from_rake(*rake, pot, oop_stack, ip_stack, 0, 0),
            HuUtilityCurve::from_rake(*rake, pot, oop_stack, ip_stack, 0, 0),
        ),
    };
    let avg_d_pot = 0.5 * (root_hu.d_eff_oop + root_hu.d_eff_ip);
    let nash_conv_pot = (exp.nash_conv_chips as f64 / avg_d_pot.max(1e-6)) as f32;
    if !nash_conv_pot.is_finite() || nash_conv_pot > cfg.max_nash_conv_pot {
        return Ok(None);
    }

    if is_flop_root_mode {
        let (oop_cfv_raw, ip_cfv_raw) = solver.root_cfv()?;
        let oop_r: Vec<f32> = solver.oop_combos().iter().map(|c| c.weight).collect();
        let ip_r: Vec<f32> = solver.ip_combos().iter().map(|c| c.weight).collect();
        let mut emitted = Vec::with_capacity(1);
        if let Some(triple) = pack_tourney_node_sample(
            board,
            pot,
            oop_stack,
            ip_stack,
            can_donk,
            &root_curve,
            &root_hu,
            solver.oop_combos(),
            solver.ip_combos(),
            &oop_r,
            &ip_r,
            &oop_cfv_raw,
            &ip_cfv_raw,
            nash_conv_pot,
            regime_tag,
        ) {
            emitted.push(triple);
        }
        return Ok(Some((emitted, nash_conv_pot)));
    }

    let chance_nodes = solver.flop_chance_nodes_cfv(cfg.min_chance_reach_frac)?;
    let mut emitted = Vec::with_capacity(chance_nodes.len());
    for cn in chance_nodes {
        let (curve, hu_curve) = match regime {
            UtilityRegime::ChipEv => (
                LeafUtilityCurve::chipev(
                    cn.pot,
                    cn.oop_stack.min(cn.ip_stack),
                    cn.oop_total_commit,
                    cn.ip_total_commit,
                ),
                HuUtilityCurve::chipev(
                    cn.pot,
                    cn.oop_stack.min(cn.ip_stack),
                    cn.oop_total_commit,
                    cn.ip_total_commit,
                ),
            ),
            UtilityRegime::Icm(icm) => (
                LeafUtilityCurve::from_icm_at_commit(
                    icm,
                    cn.pot,
                    cn.oop_total_commit,
                    cn.ip_total_commit,
                ),
                HuUtilityCurve::from_icm_at_commit(
                    icm,
                    cn.pot,
                    cn.oop_total_commit,
                    cn.ip_total_commit,
                ),
            ),
            UtilityRegime::Rake(rake) => (
                LeafUtilityCurve::from_rake(
                    *rake,
                    cn.pot,
                    cn.oop_stack,
                    cn.ip_stack,
                    cn.oop_total_commit,
                    cn.ip_total_commit,
                ),
                HuUtilityCurve::from_rake(
                    *rake,
                    cn.pot,
                    cn.oop_stack,
                    cn.ip_stack,
                    cn.oop_total_commit,
                    cn.ip_total_commit,
                ),
            ),
        };
        if let Some(triple) = pack_tourney_node_sample(
            &cn.board,
            cn.pot,
            cn.oop_stack,
            cn.ip_stack,
            cn.can_donk,
            &curve,
            &hu_curve,
            solver.oop_combos(),
            solver.ip_combos(),
            &cn.oop_reach,
            &cn.ip_reach,
            &cn.oop_cfv,
            &cn.ip_cfv,
            nash_conv_pot,
            regime_tag,
        ) {
            emitted.push(triple);
        }
    }
    Ok(Some((emitted, nash_conv_pot)))
}

fn solve_single_tourney_tree(
    cfg: &TourneyDatasetGenConfig,
    mtt_leaves: &[MttReachedFlopLeaf],
    tree_idx: usize,
) -> Result<Option<(Vec<(DatasetSample, TourneyCurveRecord, HuTourneyCurveRecord)>, f32)>, String> {
    let mut rng = FastRng::new(
        cfg.seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(tree_idx as u64 + 1),
    );
    let canon = canonical_1755_flops();
    let stride = 733usize;
    let f_idx = ((cfg.seed as usize) % canon.len() + tree_idx.wrapping_mul(stride)) % canon.len();

    let has_hard = cfg
        .hard_pbs
        .as_ref()
        .is_some_and(|b| !b.is_empty());
    let hard_p = if has_hard {
        cfg.hard_pbs_frac.clamp(0.0, 0.90)
    } else {
        0.0
    };
    let pick_u = rng.next_f32();
    let (board, pot, eff_stack, oop_range, ip_range, can_donk) = if has_hard && pick_u < hard_p {
        sample_root_from_pbs_bank(cfg.hard_pbs.as_ref().unwrap(), cfg.max_combos, &mut rng)?
    } else {
        // When `hard_pbs` is supplied (default 25%), allocate remaining 75% as 50% self-play /
        // 25% MTT-Gen0 leaves (mtt share = 1/3 of remainder); otherwise preserve 48% MTT / 52% SP.
        let mtt_share = if has_hard { 1.0 / 3.0 } else { 0.48 };
        let use_mtt_leaf = !mtt_leaves.is_empty()
            && (cfg.selfplay_pbs.is_none() || rng.next_f32() < mtt_share);
        if use_mtt_leaf {
            let leaf = &mtt_leaves[(rng.next_u64() as usize) % mtt_leaves.len()];
            let b = canon[f_idx].0.clone();
            let all = all_1326_combos();
            let mut belief = BeliefState::uniform();
            let mut mult_o = [1.0f32; 169];
            let mut mult_i = [1.0f32; 169];
            for c in 0..169 {
                mult_o[c] = 0.65 + 0.70 * rng.next_f32();
                mult_i[c] = 0.65 + 0.70 * rng.next_f32();
            }
            for (idx, &(c1, c2)) in all.iter().enumerate() {
                let cls = class169_from_cards(c1, c2);
                belief.bb_weights[idx] = leaf.oop_range_169[cls].max(0.0) * mult_o[cls];
                belief.sb_weights[idx] = leaf.ip_range_169[cls].max(0.0) * mult_i[cls];
            }
            belief.remove_board_conflicts(&b);
            let oop = build_suit_symmetric_range(&belief, Seat::Bb, &b, cfg.max_combos)?;
            let ip = build_suit_symmetric_range(&belief, Seat::Sb, &b, cfg.max_combos)?;
            let base_spr = (leaf.oop_stack.min(leaf.ip_stack) as f32 / leaf.pot.max(1) as f32)
                .clamp(0.7, 14.0);
            let spr = (base_spr * (0.65 + 0.85 * rng.next_f32())).clamp(0.6, 16.0);
            let pot_u = 1000u32;
            let eff_u = ((pot_u as f32) * spr).round().clamp(500.0, 20_000.0) as u32;
            (b, pot_u, eff_u, oop, ip, rng.next_f32() < 0.35)
        } else if let Some(bank) = &cfg.selfplay_pbs {
            sample_root_from_pbs_bank(bank, cfg.max_combos, &mut rng)?
        } else {
            let b = canon[f_idx].0.clone();
            let mut belief = BeliefState::uniform();
            belief.remove_board_conflicts(&b);
            let oop = build_suit_symmetric_range(&belief, Seat::Bb, &b, cfg.max_combos)?;
            let ip = build_suit_symmetric_range(&belief, Seat::Sb, &b, cfg.max_combos)?;
            let spr = (0.7f32.ln() + rng.next_f32() * (12.0f32.ln() - 0.7f32.ln())).exp();
            let pot_u = 1000u32;
            let eff_u = ((pot_u as f32) * spr).round().clamp(500.0, 14_000.0) as u32;
            (b, pot_u, eff_u, oop, ip, rng.next_f32() < 0.4)
        }
    };

    if !cfg.paired_contrast {
        let (regime_tag, oop_stack, ip_stack, regime) =
            sample_utility_regime(&mut rng, pot, eff_stack);
        return solve_tourney_tree_for_regime(
            cfg,
            &board,
            pot,
            eff_stack,
            &oop_range,
            &ip_range,
            can_donk,
            regime_tag,
            oop_stack,
            ip_stack,
            &regime,
        );
    }

    // Shared-tree paired multi-utility contrast batching: solve the EXACT same board, ranges,
    // pot, and effective stack under two distinct utility regimes sharing one `.pdrtgrp` tree ID!
    let mut primary = sample_utility_regime(&mut rng, pot, eff_stack);
    for _ in 0..8 {
        if primary.0 != 0 {
            break;
        }
        primary = sample_utility_regime(&mut rng, pot, eff_stack);
    }
    let contrast = if rng.next_f32() < 0.50 {
        (0u32, eff_stack, eff_stack, UtilityRegime::ChipEv)
    } else {
        let mut alt = sample_utility_regime(&mut rng, pot, eff_stack);
        for _ in 0..16 {
            if alt.0 != 0 && alt.0 != primary.0 {
                break;
            }
            alt = sample_utility_regime(&mut rng, pot, eff_stack);
        }
        if alt.0 == primary.0 {
            (0u32, eff_stack, eff_stack, UtilityRegime::ChipEv)
        } else {
            alt
        }
    };

    let mut all_emitted = Vec::new();
    let mut nc_sum = 0.0f64;
    let mut nc_cnt = 0usize;
    for (tag, os, is, reg) in [primary, contrast] {
        if let Some((mut rows, nc)) = solve_tourney_tree_for_regime(
            cfg,
            &board,
            pot,
            eff_stack,
            &oop_range,
            &ip_range,
            can_donk,
            tag,
            os,
            is,
            &reg,
        )? {
            all_emitted.append(&mut rows);
            nc_sum += nc as f64;
            nc_cnt += 1;
        }
    }
    if all_emitted.is_empty() || nc_cnt == 0 {
        Ok(None)
    } else {
        Ok(Some((all_emitted, (nc_sum / nc_cnt as f64) as f32)))
    }
}

pub fn generate_tourney_flop_end_dataset(
    cfg: &TourneyDatasetGenConfig,
    out_pdrds: impl AsRef<Path>,
    out_pdrtc: impl AsRef<Path>,
    log_interval: usize,
) -> Result<TourneyDatasetGenStats, String> {
    let started = Instant::now();
    let mtt_leaves = build_mtt_6max_leaf_bank(cfg.preflop_vnet.as_deref())?;
    println!(
        "tourney-dataset pre-solved {} 6-max MTT flop leaf range pairs in {:.1}s",
        mtt_leaves.len(),
        started.elapsed().as_secs_f64()
    );

    let done_trees = AtomicUsize::new(0);
    let kept_trees = AtomicUsize::new(0);
    let emitted_samples = AtomicUsize::new(0);

    let per_tree: Vec<Option<(Vec<(DatasetSample, TourneyCurveRecord, HuTourneyCurveRecord)>, f32)>> =
        (0..cfg.num_trees)
            .into_par_iter()
            .map(|idx| {
                let res = solve_single_tourney_tree(cfg, &mtt_leaves, idx)?;
                let d = done_trees.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some((ref triples, _)) = res {
                    kept_trees.fetch_add(1, Ordering::Relaxed);
                    emitted_samples.fetch_add(triples.len(), Ordering::Relaxed);
                }
                if log_interval > 0 && (d % log_interval == 0 || d == cfg.num_trees) {
                    let el = started.elapsed().as_secs_f64();
                    let kt = kept_trees.load(Ordering::Relaxed);
                    let es = emitted_samples.load(Ordering::Relaxed);
                    println!(
                        "tourney-dataset trees={d}/{} kept={kt} samples={es} rate={:.2} samp/s elapsed_s={:.1}",
                        cfg.num_trees,
                        es as f64 / el.max(1e-3),
                        el
                    );
                }
                Ok::<_, String>(res)
            })
            .collect::<Result<Vec<_>, _>>()?;

    let mut samples = Vec::new();
    let mut curves = Vec::new();
    let mut hu_curves = Vec::new();
    let mut tree_gids = Vec::new();
    let mut regime_counts = [0usize; 6];
    let mut nc_sum = 0.0f64;
    let mut nc_cnt = 0usize;
    for (tree_idx, item_opt) in per_tree.into_iter().enumerate() {
        let Some(item) = item_opt else {
            continue;
        };
        nc_sum += item.1 as f64;
        nc_cnt += 1;
        // Globally unique SplitMix64 source-tree provenance ID shared by all sibling leaves of `tree_idx`!
        let mut z = cfg
            .seed
            .wrapping_add((tree_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let t_gid = z ^ (z >> 31);
        for (s, c, c2) in item.0 {
            if (c.regime_tag as usize) < 6 {
                regime_counts[c.regime_tag as usize] += 1;
            }
            samples.push(s);
            curves.push(c);
            hu_curves.push(c2);
            tree_gids.push(t_gid);
        }
    }

    let street_tag = if cfg.flop_end_vnet.is_some() { 30u32 } else { 3u32 };
    write_pdrds_file(&out_pdrds, street_tag, &samples)?;
    let primary_sha = sha256_file(&out_pdrds)?;
    write_pdrtc_file(&out_pdrtc, street_tag, &curves)?;
    let out_pdrtc2 = out_pdrtc.as_ref().with_extension("pdrtc2");
    write_pdrtc2_file(&out_pdrtc2, street_tag, &hu_curves)?;
    let out_pdrtgrp = out_pdrds.as_ref().with_extension("pdrtgrp");
    write_pdrtgrp_file(&out_pdrtgrp, street_tag, &primary_sha, &tree_gids)?;
    update_shard_manifest(&out_pdrds, ".pdrtc2", &out_pdrtc2)?;
    update_shard_manifest(&out_pdrds, ".pdrtgrp", &out_pdrtgrp)?;

    Ok(TourneyDatasetGenStats {
        trees_attempted: cfg.num_trees,
        trees_kept: nc_cnt,
        end_samples: samples.len(),
        regime_counts,
        mean_nash_conv_pot: if nc_cnt > 0 { nc_sum / nc_cnt as f64 } else { 0.0 },
        elapsed_s: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tourney_dataset_generates_conserved_icm_satellite_and_rake_samples() {
        let cfg = TourneyDatasetGenConfig {
            num_trees: 4,
            iterations: 48,
            seed: 20261577,
            max_combos: 36,
            min_chance_reach_frac: 0.01,
            max_nash_conv_pot: 0.10,
            selfplay_pbs: None,
            hard_pbs: None,
            hard_pbs_frac: 0.25,
            paired_contrast: false,
            preflop_vnet: None,
            flop_end_vnet: None,
            sizing_prior: None,
        };
        let tmp_ds = std::env::temp_dir().join("test_tourney_ds.pdrds");
        let tmp_tc = std::env::temp_dir().join("test_tourney_ds.pdrtc");
        let stats = generate_tourney_flop_end_dataset(&cfg, &tmp_ds, &tmp_tc, 0).unwrap();
        assert!(stats.trees_kept >= 2, "expected kept trees, got {stats:?}");
        assert!(stats.end_samples >= 4, "expected emitted samples, got {stats:?}");

        let meta_tc = std::fs::metadata(&tmp_tc).unwrap();
        assert_eq!(
            meta_tc.len() as usize,
            20 + stats.end_samples * PDRTC_RECORD_BYTES,
            "exact .pdrtc binary file size mismatch"
        );
        let tmp_tc2 = tmp_tc.with_extension("pdrtc2");
        let meta_tc2 = std::fs::metadata(&tmp_tc2).unwrap();
        assert_eq!(
            meta_tc2.len() as usize,
            20 + stats.end_samples * PDRTC2_RECORD_BYTES,
            "exact .pdrtc2 binary file size mismatch"
        );
        // Verify NIST FIPS 180-4 SHA-256 test vectors
        assert_eq!(
            sha256_hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(&sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        let tmp_tgrp = tmp_ds.with_extension("pdrtgrp");
        let tgrp_bytes = std::fs::read(&tmp_tgrp).unwrap();
        let ds_sha = sha256_file(&tmp_ds).unwrap();
        assert_eq!(&tgrp_bytes[..8], PDRTGRP_MAGIC);
        assert_eq!(u32::from_le_bytes(tgrp_bytes[8..12].try_into().unwrap()), 3u32);
        assert_eq!(
            u64::from_le_bytes(tgrp_bytes[12..20].try_into().unwrap()) as usize,
            stats.end_samples
        );
        assert_eq!(&tgrp_bytes[20..52], &ds_sha, "PDRTGRP2 must embed exact primary .pdrds SHA-256");
        assert_eq!(tgrp_bytes.len(), 52 + stats.end_samples * 8);
        let gids: std::collections::HashSet<u64> = (0..stats.end_samples)
            .map(|i| u64::from_le_bytes(tgrp_bytes[52 + i * 8..60 + i * 8].try_into().unwrap()))
            .collect();
        assert_eq!(gids.len(), stats.trees_kept, "each kept tree must produce a distinct .pdrtgrp ID");
        let tmp_manifest = tmp_ds.with_extension("pdrmanifest.json");
        let mf_text = std::fs::read_to_string(&tmp_manifest).unwrap();
        assert!(mf_text.contains(&sha256_hex(&ds_sha)));
        assert!(mf_text.contains("\".pdrtc2\""));
        assert!(mf_text.contains("\".pdrtgrp\""));
        let _ = std::fs::remove_file(&tmp_ds);
        let _ = std::fs::remove_file(&tmp_tc);
        let _ = std::fs::remove_file(&tmp_tc2);
        let _ = std::fs::remove_file(&tmp_tgrp);
        let _ = std::fs::remove_file(&tmp_manifest);
    }

    #[test]
    fn tourney_dataset_paired_contrast_shares_tree_gid_and_emits_distinct_regimes() {
        let cfg = TourneyDatasetGenConfig {
            num_trees: 3,
            iterations: 36,
            seed: 20261591,
            max_combos: 28,
            min_chance_reach_frac: 0.01,
            max_nash_conv_pot: 0.12,
            selfplay_pbs: None,
            hard_pbs: None,
            hard_pbs_frac: 0.25,
            paired_contrast: true,
            preflop_vnet: None,
            flop_end_vnet: None,
            sizing_prior: None,
        };
        let tmp_ds = std::env::temp_dir().join("test_tourney_paired_ds.pdrds");
        let tmp_tc = std::env::temp_dir().join("test_tourney_paired_ds.pdrtc");
        let stats = generate_tourney_flop_end_dataset(&cfg, &tmp_ds, &tmp_tc, 0).unwrap();
        assert!(stats.trees_kept >= 2, "expected kept paired trees, got {stats:?}");
        assert!(stats.end_samples >= 8, "expected paired samples, got {stats:?}");
        let distinct_regimes = stats.regime_counts.iter().filter(|&&c| c > 0).count();
        assert!(
            distinct_regimes >= 2,
            "paired contrast must emit >= 2 distinct regimes, got {:?}",
            stats.regime_counts
        );
        let tmp_tgrp = tmp_ds.with_extension("pdrtgrp");
        let tgrp_bytes = std::fs::read(&tmp_tgrp).unwrap();
        let gids: std::collections::HashSet<u64> = (0..stats.end_samples)
            .map(|i| u64::from_le_bytes(tgrp_bytes[52 + i * 8..60 + i * 8].try_into().unwrap()))
            .collect();
        assert_eq!(
            gids.len(),
            stats.trees_kept,
            "all paired contrast siblings of a tree must share one .pdrtgrp ID"
        );
        let _ = std::fs::remove_file(&tmp_ds);
        let _ = std::fs::remove_file(&tmp_tc);
        let _ = std::fs::remove_file(tmp_tc.with_extension("pdrtc2"));
        let _ = std::fs::remove_file(&tmp_tgrp);
        let _ = std::fs::remove_file(tmp_ds.with_extension("pdrmanifest.json"));
    }

    #[test]
    fn manifest_lock_concurrency_and_immutable_pdrsob_verification() {
        let dir = std::env::temp_dir().join(format!(
            "pokedr_r9_manifest_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let ds = dir.join("shard.pdrds");
        std::fs::write(&ds, b"primary-dataset-bytes").unwrap();
        let exts = [".pdreq2", ".pdrtie", ".pdrtc2", ".pdrtgrp"];
        for (i, ext) in exts.iter().enumerate() {
            let p = ds.with_extension(ext.trim_start_matches('.'));
            std::fs::write(&p, format!("sidecar-{i}-{ext}").as_bytes()).unwrap();
        }
        // 1. Concurrent manifest updates across 4 threads must lose ZERO sidecars (Astra R9 P2-4)!
        std::thread::scope(|sc| {
            for ext in exts {
                let ds_ref = &ds;
                sc.spawn(move || {
                    let p = ds_ref.with_extension(ext.trim_start_matches('.'));
                    update_shard_manifest(ds_ref, ext, &p).unwrap();
                });
            }
        });
        let mf = ds.with_extension("pdrmanifest.json");
        let mf_txt = std::fs::read_to_string(&mf).unwrap();
        for ext in exts {
            assert!(
                mf_txt.contains(&format!("\"{ext}\"")),
                "concurrent manifest update lost {ext}: {mf_txt}"
            );
        }

        // 2. Unregistered `.pdrsob` dropped alongside an existing manifest MUST be rejected!
        let sob = ds.with_extension("pdrsob");
        std::fs::write(&sob, b"foreign-sobolev").unwrap();
        assert!(
            verify_existing_manifest_sidecar(&ds, ".pdrsob").is_err(),
            "unregistered .pdrsob must be rejected by verify_existing_manifest_sidecar"
        );

        // 3. Legitimately bound `.pdrsob` passes verification, while tampered/swapped `.pdrsob` fails!
        update_shard_manifest(&ds, ".pdrsob", &sob).unwrap();
        verify_existing_manifest_sidecar(&ds, ".pdrsob")
            .expect("legitimately bound .pdrsob must pass");
        std::fs::write(&sob, b"swapped-sobolev-from-other-shard").unwrap();
        assert!(
            verify_existing_manifest_sidecar(&ds, ".pdrsob").is_err(),
            "tampered/swapped .pdrsob must be rejected without modifying manifest!"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
