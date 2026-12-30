#!/usr/bin/env python3
"""Train Next-Gen `PDRVN004` (Blocker-Graph Cross-Range Set Transformer ValueNet) on Blackwell 96GB.

Supports weighted multi-dataset distillation (e.g., mixing 150k ReBeL samples with Exact Full-Tree
Flop-to-River Ground-Truth Nash samples) with zero-leakage per-shard tail validation splits and
separate ground-truth validation tracking.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import NUM_COMBOS
from model_v2 import compute_eqv2_features_gpu
from model_v4 import BlockerAttnValueNet
from suit_aug import build_combo_tables
from train_v2 import PDREQ_MAGIC
from train_value_net import PDRDS_MAGIC, RECORD_DTYPE

PDRSOB_MAGIC = b"PDRSOB01"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_v4_manifest_header(rp: Path, mp: Path) -> dict[str, str]:
    """Strictly validate `.pdrmanifest.json` version, primary_ext, primary_sha256, and sidecars map (Astra R9 P1-6)."""
    if mp.is_symlink():
        raise ValueError(f"Symlink shard manifest rejected: {mp}")
    try:
        mdata = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt shard manifest {mp}: {exc}") from exc
    if not isinstance(mdata, dict) or mdata.get("version") != 1:
        raise ValueError(f"Invalid shard manifest version in {mp}: {mdata.get('version') if isinstance(mdata, dict) else None!r}")
    if mdata.get("primary_ext") != rp.suffix:
        raise ValueError(
            f"Shard manifest primary_ext mismatch in {mp}: {mdata.get('primary_ext')!r} != {rp.suffix!r}"
        )
    actual_primary_dg = _sha256_file(rp)
    if mdata.get("primary_sha256") != actual_primary_dg:
        raise ValueError(
            f"Shard manifest primary SHA-256 mismatch in {mp}: "
            f"manifest={str(mdata.get('primary_sha256'))[:16]} != actual {actual_primary_dg[:16]}"
        )
    sc_map = mdata.get("sidecars")
    if not isinstance(sc_map, dict):
        raise ValueError(f"Corrupt sidecars map in shard manifest {mp}")
    for decl_ext, decl_dg in sc_map.items():
        if not isinstance(decl_ext, str) or not isinstance(decl_dg, str) or len(decl_dg) != 64:
            raise ValueError(f"Malformed sidecar entry in shard manifest {mp}: {decl_ext!r}: {decl_dg!r}")
    return sc_map


def _load_optional_pdrsob(
    pdrds_path: Path,
    expected_street: int,
    expected_total: int,
    seen_sob_paths: set[Path] | None = None,
    seen_sob_digests: dict[str, Path] | None = None,
) -> np.ndarray:
    """Load companion `.pdrsob` Sobolev `dV_O*/d[ln(1+s)]` sidecar if present, else all-NaN.

    Enforces canonical non-symlink sibling path, exact byte size `20 + expected_total * 4`,
    duplicate `.pdrsob` path/content rejection across shards, and full cryptographic
    `.pdrmanifest.json` verification (`version`, `primary_ext`, `primary_sha256`, and
    `sidecars[".pdrsob"]`) whenever a manifest is present (Astra R8 P1-5 & R9 P1-6 / Carbon R8 P1-2).
    """
    rp = pdrds_path.resolve()
    mp = rp.with_suffix(".pdrmanifest.json")
    sob_path = pdrds_path.with_suffix(".pdrsob")
    # Neon P2-6: Check symlink BEFORE `.exists()` so dangling symlink manifests are rejected!
    if mp.is_symlink():
        raise ValueError(f"Symlink shard manifest rejected: {mp}")
    sc_map = _verify_v4_manifest_header(rp, mp) if mp.exists() else None
    if sob_path.is_symlink():
        raise ValueError(f"Symlink .pdrsob sidecar rejected: {sob_path}")
    if not sob_path.exists():
        if sc_map is not None and ".pdrsob" in sc_map:
            raise ValueError(
                f"Shard manifest {mp} declares .pdrsob companion which is missing on disk for {pdrds_path}"
            )
        return np.full((expected_total,), np.nan, dtype=np.float32)
    exp_canon = rp.with_suffix(".pdrsob")
    rsob = sob_path.resolve()
    if rsob != exp_canon:
        raise ValueError(
            f"Non-canonical .pdrsob sibling rejected: {sob_path} resolves to {rsob} != {exp_canon}"
        )
    if seen_sob_paths is not None:
        if rsob in seen_sob_paths:
            raise ValueError(f"Duplicate .pdrsob sidecar path rejected: {sob_path}")
        seen_sob_paths.add(rsob)
    exp_bytes = 20 + int(expected_total) * 4
    actual_bytes = sob_path.stat().st_size
    if actual_bytes != exp_bytes:
        raise ValueError(
            f"Corrupt/size-mismatch .pdrsob {sob_path}: size={actual_bytes} != expected {exp_bytes}"
        )
    actual_dg = _sha256_file(sob_path)
    if seen_sob_digests is not None:
        if actual_dg in seen_sob_digests:
            raise ValueError(
                f"Duplicate .pdrsob sidecar content rejected: {sob_path} matches "
                f"{seen_sob_digests[actual_dg]} (sha256={actual_dg[:16]})"
            )
        seen_sob_digests[actual_dg] = sob_path
    if sc_map is not None:
        if ".pdrsob" not in sc_map:
            raise ValueError(f"Shard manifest {mp} is missing cryptographic binding for .pdrsob ({sob_path})")
        if sc_map[".pdrsob"] != actual_dg:
            raise ValueError(
                f"Sidecar {sob_path} SHA-256 mismatch vs shard manifest {mp}: "
                f"manifest={str(sc_map['.pdrsob'])[:16]} != actual {actual_dg[:16]}"
            )
    with sob_path.open("rb") as f:
        magic = f.read(8)
        if magic != PDRSOB_MAGIC:
            raise ValueError(f"bad .pdrsob magic in {sob_path}: {magic!r}")
        st, total = struct.unpack("<IQ", f.read(12))
        if st != expected_street or total != expected_total:
            raise ValueError(
                f"mismatch between {pdrds_path} ({expected_street}, {expected_total}) and {sob_path} ({st}, {total})"
            )
        arr = np.fromfile(f, dtype="<f4", count=total)
    if arr.shape[0] != expected_total:
        raise ValueError(f"truncated .pdrsob file {sob_path}: got {arr.shape[0]}, expected {expected_total}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_weighted_shards_to_gpu(
    pdrds_paths: list[Path],
    pdreq_paths: list[Path],
    shard_weights: list[float],
    device: torch.device,
    val_frac: float,
    exact_val_frac: float,
    pot_weight_power: float = 0.0,
    include_can_donk: bool = False,
    include_draw_geom: bool = False,
    shard_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
):
    """Load shards with leak-free validation splits + per-sample training weights.

    When `shard_splits` is supplied (`[(tr_idx, va_idx), ...]` per shard, e.g. whole-tree
    `.pdrtgrp` partitions), applies those exact indices across all columns so sibling leaves from
    the same solved tree NEVER straddle train and validation splits (Astra R6 P1-6).
    """
    if len(pdrds_paths) != len(pdreq_paths):
        raise ValueError("must provide equal number of --dataset and --equity paths")
    if len(shard_weights) not in (0, len(pdrds_paths)):
        raise ValueError("--sample-weights must be omitted or match --dataset count")
    if shard_splits is not None and len(shard_splits) != len(pdrds_paths):
        raise ValueError("shard_splits length must match pdrds_paths length")
    weights = shard_weights if shard_weights else [1.0] * len(pdrds_paths)

    t0 = time.monotonic()
    street_tag = None
    has_draw_stats = None

    num_cols = 16 if include_draw_geom else 13
    tr_parts: list[list[np.ndarray]] = [[] for _ in range(num_cols)]
    va_parts: list[list[np.ndarray]] = [[] for _ in range(num_cols)]
    shard_val_slices: list[tuple[str, int, int]] = []
    va_cursor = 0
    seen_ds_paths: set[Path] = set()
    seen_ds_digests: dict[str, Path] = {}
    seen_eq_paths: set[Path] = set()
    seen_eq_digests: dict[str, Path] = {}
    seen_sob_paths: set[Path] = set()
    seen_sob_digests: dict[str, Path] = {}

    for shard_idx, (pdrds_path, pdreq_path, sw) in enumerate(zip(pdrds_paths, pdreq_paths, weights)):
        # Neon P2-6: Standalone `train_v4.py` duplicate shard & manifest `.pdreq` binding verification!
        if pdrds_path.is_symlink():
            raise ValueError(f"Symlink .pdrds shard rejected: {pdrds_path}")
        if pdreq_path.is_symlink():
            raise ValueError(f"Symlink .pdreq sidecar rejected: {pdreq_path}")
        r_ds = pdrds_path.resolve()
        r_eq = pdreq_path.resolve()
        if r_ds in seen_ds_paths:
            raise ValueError(f"Duplicate .pdrds shard path rejected: {pdrds_path}")
        seen_ds_paths.add(r_ds)
        ds_dg = _sha256_file(r_ds)
        if ds_dg in seen_ds_digests:
            raise ValueError(
                f"Duplicate .pdrds shard content rejected: {pdrds_path} matches {seen_ds_digests[ds_dg]} (sha256={ds_dg[:16]})"
            )
        seen_ds_digests[ds_dg] = pdrds_path
        if r_eq in seen_eq_paths:
            raise ValueError(f"Duplicate .pdreq sidecar path rejected: {pdreq_path}")
        seen_eq_paths.add(r_eq)
        eq_dg = _sha256_file(r_eq)
        if eq_dg in seen_eq_digests:
            raise ValueError(
                f"Duplicate .pdreq sidecar content rejected: {pdreq_path} matches {seen_eq_digests[eq_dg]} (sha256={eq_dg[:16]})"
            )
        seen_eq_digests[eq_dg] = pdreq_path
        mp_ds = r_ds.with_suffix(".pdrmanifest.json")
        if mp_ds.is_symlink():
            raise ValueError(f"Symlink shard manifest rejected: {mp_ds}")
        if mp_ds.exists():
            sc_map_ds = _verify_v4_manifest_header(r_ds, mp_ds)
            eq_ext = r_eq.suffix
            if eq_ext not in sc_map_ds:
                raise ValueError(
                    f"Shard manifest {mp_ds} is missing cryptographic binding for {eq_ext!r} ({pdreq_path})"
                )
            if sc_map_ds[eq_ext] != eq_dg:
                raise ValueError(
                    f"Sidecar {pdreq_path} SHA-256 mismatch vs shard manifest {mp_ds}: "
                    f"manifest={str(sc_map_ds[eq_ext])[:16]} != actual {eq_dg[:16]}"
                )
        with pdrds_path.open("rb") as f:
            magic = f.read(8)
            if magic != PDRDS_MAGIC:
                raise ValueError(f"bad .pdrds magic in {pdrds_path}: {magic!r}")
            st, total = struct.unpack("<IQ", f.read(12))
        exp_ds_bytes = 20 + int(total) * RECORD_DTYPE.itemsize
        if pdrds_path.stat().st_size != exp_ds_bytes:
            raise ValueError(
                f"truncated/corrupt .pdrds {pdrds_path}: size={pdrds_path.stat().st_size} != expected {exp_ds_bytes}"
            )

        with pdreq_path.open("rb") as f:
            eq_magic = f.read(8)
            if eq_magic != PDREQ_MAGIC:
                raise ValueError(f"bad .pdreq magic in {pdreq_path}: {eq_magic!r}")
            eq_street, draw_st, eq_total = struct.unpack("<IIQ", f.read(16))
            if eq_total != total or eq_street != st:
                raise ValueError(
                    f"mismatch between {pdrds_path} ({st}, {total}) and {pdreq_path} ({eq_street}, {eq_total})"
                )
        n_eq_arrs = 8 if draw_st == 2 else (6 if draw_st else 2)
        exp_eq_bytes = 24 + int(total) * n_eq_arrs * NUM_COMBOS * 4
        if pdreq_path.stat().st_size != exp_eq_bytes:
            raise ValueError(
                f"truncated/corrupt .pdreq {pdreq_path}: size={pdreq_path.stat().st_size} != expected {exp_eq_bytes}"
            )

        if street_tag is None:
            street_tag = st
            has_draw_stats = draw_st
        elif street_tag != st or has_draw_stats != draw_st:
            raise ValueError(
                f"mixed street/draw_stats across shards: {(street_tag, has_draw_stats)} vs {(st, draw_st)}"
            )

        mm_ds = np.memmap(pdrds_path, dtype=RECORD_DTYPE, mode="r", offset=20, shape=(total,))
        n_eq_arrs = 8 if draw_st == 2 else (6 if draw_st else 2)
        mm_eq = np.memmap(pdreq_path, dtype="<f4", mode="r", offset=24, shape=(total, n_eq_arrs, NUM_COMBOS))
        if include_draw_geom and st in (3, 30) and draw_st < 2:
            raise ValueError(
                f"PDRVN014 draw-geom training requires .pdreq with draw_stats=2 (eq6_oop/eq6_ip), "
                f"but {pdreq_path} has draw_stats={draw_st}. Re-run `pokedr-cli enrich-equity`."
            )

        blens = mm_ds["board_len"].astype(np.int64)
        pot = np.maximum(mm_ds["pot"].astype(np.float32), 1.0)
        eff = mm_ds["eff_stack"].astype(np.float32)
        spr = eff / pot
        meta_cols = [
            np.log1p(spr) / 4.0,
            pot / np.maximum(pot + 2.0 * eff, 1.0),
            (blens == 3).astype(np.float32),
            (blens == 4).astype(np.float32),
            (blens == 5).astype(np.float32),
        ]
        if include_can_donk:
            raw_donk = mm_ds["pad"][:, 0]
            if np.any(raw_donk != 0):
                can_donk_col = (raw_donk != 0).astype(np.float32)
            else:
                # Legacy shard without can_donk metadata: mark with -1.0 sentinel so the
                # training loop applies on-the-fly Bernoulli({0.0, 1.0}) imputation instead of
                # an out-of-distribution 0.5 constant (which leaks shard identity!).
                can_donk_col = np.full((total,), -1.0, dtype=np.float32)
            meta_cols.append(can_donk_col)
        meta = np.stack(meta_cols, axis=1).astype(np.float32)

        if shard_splits is not None:
            tr_idx, va_idx = shard_splits[shard_idx]
            tn = int(len(tr_idx))
            vn = int(len(va_idx))
        else:
            vf = exact_val_frac if (shard_idx > 0 and exact_val_frac > 0.0) else val_frac
            vn = max(1, int(total * vf))
            tn = total - vn
            if tn < 1:
                raise ValueError(f"shard {pdrds_path} too small (total={total}, val={vn})")
            tr_idx = np.arange(0, tn, dtype=np.int64)
            va_idx = np.arange(tn, total, dtype=np.int64)

        w_arr = np.full((total,), float(sw), dtype=np.float32)
        if pot_weight_power > 0.0:
            # Neyman optimal BB/100 allocation: weight by (pot / median_pot)^alpha (clamped [0.3, 4.0])
            # so 3BP (39% of BB EV) and 4BP (29% of BB EV) get true game-EV gradient share!
            pot_ref = float(np.median(pot)) if len(pot) > 0 else 1000.0
            pw = np.clip((pot / max(pot_ref, 1.0)) ** float(pot_weight_power), 0.3, 4.0).astype(np.float32)
            pw /= max(float(pw.mean()), 1e-6)
            w_arr = w_arr * pw
        sob_arr = _load_optional_pdrsob(
            pdrds_path,
            st,
            total,
            seen_sob_paths=seen_sob_paths,
            seen_sob_digests=seen_sob_digests,
        )
        cols = [
            meta,
            np.ascontiguousarray(mm_ds["oop_range"]),
            np.ascontiguousarray(mm_ds["ip_range"]),
            np.ascontiguousarray(mm_ds["oop_cfv"]),
            np.ascontiguousarray(mm_ds["ip_cfv"]),
            np.ascontiguousarray(mm_eq[:, 0, :]),
            np.ascontiguousarray(mm_eq[:, 1, :]),
            np.ascontiguousarray(mm_eq[:, 2, :]) if draw_st else None,
            np.ascontiguousarray(mm_eq[:, 3, :]) if draw_st else None,
            np.ascontiguousarray(mm_eq[:, 4, :]) if draw_st else None,
            np.ascontiguousarray(mm_eq[:, 5, :]) if draw_st else None,
            w_arr,
            sob_arr,
        ]
        if include_draw_geom:
            eq6_o_arr = np.ascontiguousarray(mm_eq[:, 6, :]) if draw_st == 2 else np.ascontiguousarray(mm_eq[:, 0, :])
            eq6_i_arr = np.ascontiguousarray(mm_eq[:, 7, :]) if draw_st == 2 else np.ascontiguousarray(mm_eq[:, 1, :])
            boards_u8 = np.ascontiguousarray(
                np.concatenate([mm_ds["board_len"][:, None], mm_ds["board_cards"]], axis=1),
                dtype=np.uint8,
            )
            cols.extend([eq6_o_arr, eq6_i_arr, boards_u8])
        for ci, col in enumerate(cols):
            if col is not None:
                if len(tr_idx) > 0:
                    tr_parts[ci].append(col[tr_idx])
                if len(va_idx) > 0:
                    va_parts[ci].append(col[va_idx])
        shard_val_slices.append((pdrds_path.name, va_cursor, va_cursor + vn))
        va_cursor += vn
        n_sob = int(np.isfinite(sob_arr).sum())
        print(
            f"  shard[{shard_idx}] {pdrds_path.name}: total={total} train={tn} val={vn} weight={sw:.2f} sobolev={n_sob}",
            flush=True,
        )

    if street_tag is None or has_draw_stats is None:
        raise ValueError("No .pdrds/.pdreq shards loaded")

    def pack_gpu(parts: list[list[np.ndarray]]):
        out = []
        for col_list in parts:
            if not col_list:
                out.append(None)
            else:
                arr = np.concatenate(col_list, axis=0) if len(col_list) > 1 else col_list[0]
                t_dtype = torch.uint8 if arr.dtype == np.uint8 else torch.float32
                out.append(torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=t_dtype))
        return tuple(out)

    train_t = pack_gpu(tr_parts)
    val_t = pack_gpu(va_parts)
    print(
        f"Loaded street_tag={street_tag} draw_stats={has_draw_stats} "
        f"train={train_t[0].shape[0]} val={val_t[0].shape[0]} to {device} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return street_tag, has_draw_stats, train_t, val_t, shard_val_slices


def weighted_eqv2_loss(
    pred_oop: torch.Tensor,
    pred_ip: torch.Tensor,
    oop_r: torch.Tensor,
    ip_r: torch.Tensor,
    oop_y: torch.Tensor,
    ip_y: torch.Tensor,
    m_ip: torch.Tensor,
    m_oop: torch.Tensor,
    pair_mass: torch.Tensor,
    sample_w: torch.Tensor,
    zero_sum_weight: float = 0.0,
    huber_delta: float = 0.05,
    low_reach_mix: bool = False,
):
    w_oop = oop_r * m_ip
    w_ip = ip_r * m_oop
    if low_reach_mix:
        # 3-tier counterfactual supervision strictly on active (r > 0) combos:
        # 60% range-weighted + 25% sqrt-reach-weighted + 15% uniform over active combos.
        # NEVER supervises r == 0 sentinel combos (whose .pdrds targets are 0.0 garbage)!
        pos_o = (oop_r > 0).to(pred_oop.dtype)
        pos_i = (ip_r > 0).to(pred_ip.dtype)
        w_rng_o = w_oop / w_oop.sum(dim=1, keepdim=True).clamp_min(1e-8)
        w_rng_i = w_ip / w_ip.sum(dim=1, keepdim=True).clamp_min(1e-8)
        sq_o = torch.sqrt(oop_r.clamp_min(0.0)) * m_ip * pos_o
        sq_i = torch.sqrt(ip_r.clamp_min(0.0)) * m_oop * pos_i
        w_sq_o = sq_o / sq_o.sum(dim=1, keepdim=True).clamp_min(1e-8)
        w_sq_i = sq_i / sq_i.sum(dim=1, keepdim=True).clamp_min(1e-8)
        un_o = m_ip * pos_o
        un_i = m_oop * pos_i
        w_un_o = un_o / un_o.sum(dim=1, keepdim=True).clamp_min(1e-8)
        w_un_i = un_i / un_i.sum(dim=1, keepdim=True).clamp_min(1e-8)
        w_oop_eff = 0.60 * w_rng_o + 0.25 * w_sq_o + 0.15 * w_un_o
        w_ip_eff = 0.60 * w_rng_i + 0.25 * w_sq_i + 0.15 * w_un_i
    else:
        w_oop_eff = w_oop + 0.02 * (oop_r > 0).to(pred_oop.dtype) * (
            m_ip / (oop_r > 0).sum(dim=1, keepdim=True).clamp_min(1)
        )
        w_ip_eff = w_ip + 0.02 * (ip_r > 0).to(pred_ip.dtype) * (
            m_oop / (ip_r > 0).sum(dim=1, keepdim=True).clamp_min(1)
        )

    err_oop = F.huber_loss(pred_oop, oop_y, reduction="none", delta=huber_delta)
    err_ip = F.huber_loss(pred_ip, ip_y, reduction="none", delta=huber_delta)
    loss_oop = (err_oop * w_oop_eff).sum(dim=1) / w_oop_eff.sum(dim=1).clamp_min(1e-8)
    loss_ip = (err_ip * w_ip_eff).sum(dim=1) / w_ip_eff.sum(dim=1).clamp_min(1e-8)
    per_sample = 0.5 * (loss_oop + loss_ip)
    sw_norm = sample_w / sample_w.mean().clamp_min(1e-8)
    reg_loss = (per_sample * sw_norm).mean()

    ev_oop = (w_oop * pred_oop).sum(dim=1)
    ev_ip = (w_ip * pred_ip).sum(dim=1)
    zs_err = (ev_oop + ev_ip - pair_mass) / pair_mass
    zs_loss = ((zs_err ** 2) * sw_norm).mean()

    total = reg_loss + zero_sum_weight * zs_loss
    with torch.no_grad():
        mae_oop = ((pred_oop - oop_y).abs() * w_oop).sum(dim=1) / pair_mass
        mae_ip = ((pred_ip - ip_y).abs() * w_ip).sum(dim=1) / pair_mass
        per_mae = 0.5 * (mae_oop + mae_ip)
        metrics = {
            "loss": float(total.item()),
            "mae_pot": float(per_mae.mean().item()),
            "zs_abs": float(zs_err.abs().mean().item()),
        }
    return total, metrics, per_mae


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PDRVN004 BlockerAttnValueNet on Blackwell")
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--equity", type=Path, nargs="+", required=True)
    parser.add_argument("--sample-weights", type=float, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--global-h", type=int, default=384)
    parser.add_argument("--global-blocks", type=int, default=4)
    parser.add_argument("--context-dim", type=int, default=192)
    parser.add_argument("--combo-h", type=int, default=64)
    parser.add_argument("--num-tokens", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--warmup-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--exact-val-frac", type=float, default=0.10)
    parser.add_argument(
        "--select-by-exact",
        action="store_true",
        help="Select best checkpoint using combined 0.5*primary_val + 0.5*exact_val when >1 shards",
    )
    parser.add_argument("--proj-zs", action="store_true")
    parser.add_argument("--huber-delta", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=20264001)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    street_tag, has_draw_stats, train_t, val_t, shard_val_slices = load_weighted_shards_to_gpu(
        args.dataset, args.equity, args.sample_weights, device, args.val_frac, args.exact_val_frac
    )
    train_n = train_t[0].shape[0]
    val_n = val_t[0].shape[0]
    combo_cards = torch.from_numpy(build_combo_tables()[0]).to(device)

    model = BlockerAttnValueNet(
        global_h=args.global_h,
        global_blocks=args.global_blocks,
        context_dim=args.context_dim,
        combo_h=args.combo_h,
        num_tokens=args.num_tokens,
        num_heads=args.num_heads,
        street_tag=street_tag,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model: BlockerAttnValueNet(PDRVN004) g={args.global_h}x{args.global_blocks} "
        f"ctx={args.context_dim} c={args.combo_h} K={args.num_tokens}x2 H={args.num_heads} "
        f"params={n_params / 1e6:.3f}M",
        flush=True,
    )

    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model
    ema_model = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep: int) -> float:
        if ep < args.warmup_epochs:
            return float(ep + 1) / float(max(args.warmup_epochs, 1))
        prog = float(ep - args.warmup_epochs) / float(max(args.epochs - args.warmup_epochs, 1))
        return 0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    def unpack_batch(split_t, idx):
        meta_b = split_t[0].index_select(0, idx)
        oop_r = split_t[1].index_select(0, idx)
        ip_r = split_t[2].index_select(0, idx)
        oop_y = split_t[3].index_select(0, idx)
        ip_y = split_t[4].index_select(0, idx)
        eq_oop = split_t[5].index_select(0, idx)
        eq_ip = split_t[6].index_select(0, idx)
        if has_draw_stats:
            std_oop = split_t[7].index_select(0, idx)
            std_ip = split_t[8].index_select(0, idx)
            nut_oop = split_t[9].index_select(0, idx)
            nut_ip = split_t[10].index_select(0, idx)
        else:
            std_oop = torch.zeros_like(eq_oop)
            std_ip = torch.zeros_like(eq_ip)
            nut_oop = (eq_oop >= 0.85).to(eq_oop.dtype)
            nut_ip = (eq_ip >= 0.85).to(eq_ip.dtype)
        sw = split_t[11].index_select(0, idx)
        return meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, sw

    best_score = float("inf")
    t_start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        train_model.train()
        perm = torch.randperm(train_n, device=device)
        bsz = min(args.batch_size, train_n)
        end = (train_n // bsz) * bsz if train_n >= bsz else train_n
        tr_loss = tr_mae = 0.0
        tr_batches = 0

        for s in range(0, end, bsz):
            idx = perm[s : s + bsz]
            meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, sw = (
                unpack_batch(train_t, idx)
            )
            g_in, f_oop, f_ip, m_ip, m_oop, pm = compute_eqv2_features_gpu(
                meta_b, oop_r, ip_r, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, combo_cards
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred_oop, pred_ip = train_model(
                    g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, oop_r * m_ip, ip_r * m_oop, combo_cards
                )
                po_f, pi_f = pred_oop.float(), pred_ip.float()
                if args.proj_zs:
                    wo = oop_r * m_ip
                    wi = ip_r * m_oop
                    raw_zs = ((wo * po_f).sum(dim=1) + (wi * pi_f).sum(dim=1) - pm) / pm
                    shift = 0.5 * raw_zs.unsqueeze(1)
                    loss_p, m, _ = weighted_eqv2_loss(
                        po_f - shift, pi_f - shift, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                        zero_sum_weight=0.0, huber_delta=args.huber_delta,
                    )
                    loss = loss_p + 0.05 * (raw_zs ** 2).mean()
                else:
                    loss, m, _ = weighted_eqv2_loss(
                        po_f, pi_f, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                        zero_sum_weight=0.5, huber_delta=args.huber_delta,
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ema_model is not None:
                d = args.ema_decay
                with torch.no_grad():
                    for pe, p in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(d).add_(p, alpha=1.0 - d)
            tr_loss += m["loss"]
            tr_mae += m["mae_pot"]
            tr_batches += 1

        scheduler.step()

        eval_net = ema_model if (ema_model is not None and epoch >= 5) else model
        eval_net.eval()
        val_per_mae = torch.empty((val_n,), device=device, dtype=torch.float32)
        val_zs_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for s in range(0, val_n, args.batch_size):
                e = min(s + args.batch_size, val_n)
                idx = torch.arange(s, e, device=device)
                meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, sw = (
                    unpack_batch(val_t, idx)
                )
                g_in, f_oop, f_ip, m_ip, m_oop, pm = compute_eqv2_features_gpu(
                    meta_b, oop_r, ip_r, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, combo_cards
                )
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    pred_oop, pred_ip = eval_net(
                        g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, oop_r * m_ip, ip_r * m_oop, combo_cards
                    )
                po_f, pi_f = pred_oop.float(), pred_ip.float()
                if args.proj_zs:
                    wo = oop_r * m_ip
                    wi = ip_r * m_oop
                    raw_zs = ((wo * po_f).sum(dim=1) + (wi * pi_f).sum(dim=1) - pm) / pm
                    shift = 0.5 * raw_zs.unsqueeze(1)
                    _, _, pmae = weighted_eqv2_loss(
                        po_f - shift, pi_f - shift, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                        zero_sum_weight=0.0, huber_delta=args.huber_delta,
                    )
                    val_zs_sum += float(raw_zs.abs().mean().item())
                else:
                    _, m, pmae = weighted_eqv2_loss(
                        po_f, pi_f, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                        zero_sum_weight=0.5, huber_delta=args.huber_delta,
                    )
                    val_zs_sum += m["zs_abs"]
                val_per_mae[s:e] = pmae
                val_batches += 1

        val_mae = float(val_per_mae.mean().item())
        val_zs = val_zs_sum / max(val_batches, 1)
        tr_mae /= max(tr_batches, 1)
        tr_loss /= max(tr_batches, 1)
        lr_now = scheduler.get_last_lr()[0]
        elapsed = time.monotonic() - t_start

        shard_str = ""
        score = val_mae
        if len(shard_val_slices) > 1:
            p_s, p_e = shard_val_slices[0][1], shard_val_slices[0][2]
            e_s, e_e = shard_val_slices[1][1], shard_val_slices[-1][2]
            p_mae = float(val_per_mae[p_s:p_e].mean().item())
            e_mae = float(val_per_mae[e_s:e_e].mean().item())
            shard_str = f" [rebel={p_mae:.4f} exact={e_mae:.4f}]"
            if args.select_by_exact:
                score = 0.5 * p_mae + 0.5 * e_mae

        saved = ""
        if score < best_score:
            best_score = score
            eval_net.export_pdrvn4(args.out)
            saved = " [SAVED]"

        if epoch == 1 or epoch % 5 == 0 or epoch >= args.epochs - 5 or saved:
            print(
                f"epoch={epoch:03d}/{args.epochs} lr={lr_now:.2e} "
                f"train_loss={tr_loss:.5f} train_mae={tr_mae:.4f}pot "
                f"val_mae={val_mae:.4f}pot{shard_str} val_zs={val_zs:.4f} "
                f"elapsed={elapsed:.1f}s{saved}",
                flush=True,
            )

    print(f"Done! Best score={best_score:.4f} pot -> exported {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
