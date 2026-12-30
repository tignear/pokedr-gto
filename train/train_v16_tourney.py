#!/usr/bin/env python3
"""Train `PDRVN016-ICM`: Strictly Independently Affine-Invariant Unified General-Utility ValueNet.

Warm-starts from universal ChipEV `V14u` (`PDRVN014`) with zero-initialized bias-free
`TourneyAdapterV16` (unbounded `kappa_v16[14]`, zero `w_oop - w_ip`, Curve-Native GameHead,
non-zero-sum bin transfer residual, Smooth Ceiling Warp, Coupled PKO Step Head, and exact
2D `conv(Gamma)` convex-hull projection!) and runs balanced replay fine-tuning across ALL 6 regimes:
  0 = 6-max MTT ChipEV
  1 = 3..9-max MH-ICM Bubble & Final Table
  2 = FGS-1 / FGS-2 Blinds Pressure
  3 = Extreme 4..10-player Satellites
  4 = Cash-Game Capped Rake
  5 = PKO / Mystery Bounty Step-Function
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

from model_v11 import project_box_zs_with_deriv
from model_v16 import (
    HU_CURVE_KNOTS,
    KAPPA_V16_DIM,
    TourneyIcmV16Net,
    project_conv_gamma_torch,
)
from model_v2 import compute_eqv2_features_v14_gpu
from suit_aug import build_combo_tables
from train_v15_tourney import (
    apply_suit_aug_batch,
    build_suit_aug_gpu_tables,
    impute_can_donk,
    unpack_split_batch,
)
from train_v4 import load_weighted_shards_to_gpu, weighted_eqv2_loss
from train_value_net import PDRDS_MAGIC, RECORD_DTYPE

PDRTC2_MAGIC = b"PDRTC002"
PDRTIE_MAGIC = b"PDRTIE01"
PDRTGRP1_MAGIC = b"PDRTGRP1"
PDRTGRP2_MAGIC = b"PDRTGRP2"
PDRTGRP_MAGIC = PDRTGRP2_MAGIC
HU_HULL_MAX = 68
NUM_COMBOS = 1326

# Exact 1,240 bytes/sample matching Rust `HuTourneyCurveRecord` in `crates/pokedr-agent/src/tourney_dataset.rs`
PDRTC2_DTYPE = np.dtype(
    [
        ("kappa_oop", "<f4", (KAPPA_V16_DIM,)),
        ("kappa_ip", "<f4", (KAPPA_V16_DIM,)),
        ("u_o_knots", "<f4", (HU_CURVE_KNOTS,)),
        ("u_i_knots", "<f4", (HU_CURVE_KNOTS,)),
        ("u_o_bust_plus", "<f4"),
        ("u_o_ko_minus", "<f4"),
        ("u_i_bust_plus", "<f4"),
        ("u_i_ko_minus", "<f4"),
        ("alpha_ceil_o", "<f4"),
        ("alpha_ceil_i", "<f4"),
        ("delta_ko_raw_o", "<f4"),
        ("delta_ko_raw_i", "<f4"),
        ("u_tie_o", "<f4"),
        ("u_tie_i", "<f4"),
        ("u_max_o", "<f4"),
        ("u_max_i", "<f4"),
        ("hull_pts", "<f4", (HU_HULL_MAX, 2)),
        ("nash_conv_pot", "<f4"),
        ("regime_tag", "<u4"),
        ("pad", "<u8"),
    ]
)
if PDRTC2_DTYPE.itemsize != 1240:
    raise RuntimeError(f"Unexpected PDRTC2 record size {PDRTC2_DTYPE.itemsize}")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _assert_canonical_sibling(primary: Path, sidecar: Path, allowed_suffixes: tuple[str, ...], label: str) -> None:
    rp = primary.resolve()
    rs = sidecar.resolve()
    if rs.parent != rp.parent or rs.stem != rp.stem or rs.suffix not in allowed_suffixes:
        raise ValueError(
            f"Misbound {label} sidecar rejected: {sidecar} does not match canonical sibling of {primary} "
            f"(expected stem={rp.stem!r}, dir={rp.parent}, suffix in {allowed_suffixes})"
        )


_MANDATORY_DECLARED_SIDECARS = (".pdrtgrp", ".pdrgrp", ".pdrsob", ".pdrtc2", ".pdrtie")


def _canonical_board_key(blen: int, bcards_row: np.ndarray) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Order-invariant canonical physical board key (Astra R8 P1-4).

    Flop cards `[:min(blen, 3)]` are sorted ascending so identical physical flops stored in
    different card orders (e.g. `(10, 5, 39)` vs `(5, 10, 39)`) always share the same key,
    while Turn (`[3]`) and River (`[4]`) street order is preserved.
    """
    bl = int(blen)
    n_flop = min(bl, 3)
    flop_sorted = tuple(sorted(int(bcards_row[i]) for i in range(n_flop)))
    post_flop = tuple(int(bcards_row[i]) for i in range(3, bl))
    return (bl, flop_sorted, post_flop)


def verify_shard_manifest(
    primary: Path,
    primary_digest: str,
    sidecars: dict[str, tuple[Path, str]],
    allow_legacy_unbound: bool = False,
) -> bool:
    """Verify canonical `<stem>.pdrmanifest.json` cryptographic binding between primary shard and all sidecars.

    Detects renamed, swapped, stale, deleted-declared, or symlink-redirected companion files
    (Astra R7-6, R8 P1-5, R8 P1-6 / Carbon R8 P1-1, P1-2).
    - A standalone primary-only shard with ZERO sidecars (`len(sidecars) == 0`) and NO manifest file
      is accepted cleanly without needing `--allow-legacy-unbound-sidecars`.
    - Whenever a manifest exists, it is ALWAYS strictly validated (including every supplied sidecar
      AND every mandatory provenance/supervision sidecar declared in the manifest, refusing silent
      fallback if a declared `.pdrtgrp`/`.pdrgrp`/`.pdrsob`/`.pdrtc2`/`.pdrtie` was deleted), even
      under `allow_legacy_unbound=True`!
    """
    rp = primary.resolve()
    mp = rp.with_suffix(".pdrmanifest.json")
    if mp.is_symlink():
        raise ValueError(f"Symlink shard manifest rejected: {mp}")
    if not mp.exists():
        if len(sidecars) == 0:
            return False
        if not allow_legacy_unbound:
            raise FileNotFoundError(
                f"Missing required shard manifest {mp} binding {primary} to its sidecars {sorted(sidecars)} "
                "(re-generate with updated `pokedr-cli` or pass --allow-legacy-unbound-sidecars for legacy shards)."
            )
        return False
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt shard manifest {mp}: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError(f"Invalid shard manifest version in {mp}: {data.get('version')!r}")
    if data.get("primary_ext") != rp.suffix:
        raise ValueError(
            f"Shard manifest primary_ext mismatch in {mp}: {data.get('primary_ext')!r} != {rp.suffix!r}"
        )
    if data.get("primary_sha256") != primary_digest:
        raise ValueError(
            f"Shard manifest primary SHA-256 mismatch in {mp}: manifest={str(data.get('primary_sha256'))[:16]} "
            f"!= actual {primary_digest[:16]} (primary file modified or manifest swapped!)"
        )
    sc_map = data.get("sidecars")
    if not isinstance(sc_map, dict):
        raise ValueError(f"Corrupt sidecars map in shard manifest {mp}")
    for decl_ext, decl_dg in sc_map.items():
        if not isinstance(decl_ext, str) or not isinstance(decl_dg, str) or len(decl_dg) != 64:
            raise ValueError(f"Malformed sidecar entry in shard manifest {mp}: {decl_ext!r}: {decl_dg!r}")
    for ext, (sc_path, sc_digest) in sidecars.items():
        if ext not in sc_map:
            raise ValueError(
                f"Shard manifest {mp} is missing cryptographic binding for sidecar {ext!r} ({sc_path})"
            )
        if sc_map[ext] != sc_digest:
            raise ValueError(
                f"Sidecar {sc_path} SHA-256 mismatch vs shard manifest {mp}: "
                f"manifest={str(sc_map[ext])[:16]} != actual {sc_digest[:16]} (renamed/swapped/stale sidecar rejected!)"
            )
    # Complete manifest inventory check (Astra R8 P1-5): refuse silent fallback when a manifest
    # declares a mandatory provenance/supervision companion that was omitted or deleted on disk!
    for decl_ext, decl_dg in sc_map.items():
        if decl_ext in sidecars:
            continue
        if decl_ext in _MANDATORY_DECLARED_SIDECARS:
            raise ValueError(
                f"Shard manifest {mp} declares mandatory companion {decl_ext!r} which was omitted or "
                f"missing on disk for {primary} — refusing silent fallback!"
            )
        if decl_ext in (".pdreq", ".pdreq2"):
            alt_ext = ".pdreq2" if decl_ext == ".pdreq" else ".pdreq"
            if alt_ext not in sidecars:
                raise ValueError(
                    f"Shard manifest {mp} declares equity companion {decl_ext!r} which was not supplied for {primary}"
                )
        disk_p = rp.with_suffix(decl_ext)
        if disk_p.exists():
            if disk_p.is_symlink():
                raise ValueError(f"Symlink declared companion rejected: {disk_p}")
            disk_dg = _file_sha256(disk_p)
            if disk_dg != decl_dg:
                raise ValueError(
                    f"Declared companion {disk_p} SHA-256 mismatch vs manifest {mp}: "
                    f"manifest={decl_dg[:16]} != actual {disk_dg[:16]}"
                )
    return True


def assign_global_disjoint_partitions(
    role_rows: list[list[tuple[int, int, tuple[object, ...]]]],
    role_val_fracs: list[float],
    seed: int,
) -> tuple[list[dict[int, tuple[list[int], list[int]]]], list[int]]:
    """Build ONE global source-provenance train/val partition across ALL input roles (ChipEV + Tourney/ICM).

    Each row in `role_rows[role_id]` is `(shard_idx, row_idx, keys_tuple)` where `keys_tuple`
    contains every provenance/content key that links sibling or shared rows (e.g. raw `.pdrtgrp` /
    `.pdrgrp` IDs, canonical physical board keys, and common comparable content signatures across
    roles). Union-Find merges all rows sharing ANY key into a single global connected component,
    then assigns each component wholly to `train` or `val` across ALL roles simultaneously
    (Astra R7-5 & R8 P1-4).

    Semantics (Astra R8 P2-3):
    - Partitions rows into disjoint `train` and `val` splits only (no separate third test partition).
    - Every non-empty role receives at least 1 validation row (`max(1, int(tot * val_frac))`, even
      if `val_frac == 0`) and at least 1 training row; raises `ValueError` (never `assert`) if any
      non-empty role spans `< 2` global components or if combined train/val keys ever overlap.
    """
    n_roles = len(role_rows)
    flat_items: list[tuple[int, int, int, tuple[object, ...]]] = []
    for role_id, rows in enumerate(role_rows):
        for si, ri, keys in rows:
            flat_items.append((role_id, si, ri, keys))
    n_total = len(flat_items)
    if n_total < 2:
        raise ValueError(f"Need at least 2 total rows across roles for train/val split, got {n_total}")

    parent = list(range(n_total))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    key_owner: dict[object, int] = {}
    for idx, (_, _, _, keys) in enumerate(flat_items):
        for k in keys:
            prev = key_owner.get(k)
            if prev is None:
                key_owner[k] = idx
            else:
                union(prev, idx)

    comps: dict[int, list[int]] = {}
    for idx in range(n_total):
        comps.setdefault(find(idx), []).append(idx)

    comp_list = list(comps.values())
    role_totals = [len(rows) for rows in role_rows]
    target_vals = [max(1, int(tot * vf)) if tot > 0 else 0 for tot, vf in zip(role_totals, role_val_fracs)]

    # Verify each non-empty role spans >= 2 global components!
    for r_id in range(n_roles):
        if role_totals[r_id] == 0:
            continue
        r_comps = {find(idx) for idx, (rr, _, _, _) in enumerate(flat_items) if rr == r_id}
        if len(r_comps) < 2:
            raise ValueError(
                f"Role #{r_id} spans only {len(r_comps)} global provenance component(s); "
                "cannot form leak-free train/val split"
            )

    rng = np.random.default_rng(seed)
    order = np.arange(len(comp_list))
    rng.shuffle(order)

    comp_role_counts = []
    for members in comp_list:
        rc = [0] * n_roles
        for idx in members:
            rc[flat_items[idx][0]] += 1
        comp_role_counts.append(rc)

    is_val = [False] * len(comp_list)
    va_counts = [0] * n_roles
    tr_remaining = list(role_totals)

    # Pass 1: Fill validation quotas while strictly preserving >= 1 train row in EVERY non-empty role!
    for ci in order:
        rc = comp_role_counts[ci]
        if not any(rc[r] > 0 and va_counts[r] < target_vals[r] for r in range(n_roles)):
            continue
        if any(role_totals[r] > 0 and (tr_remaining[r] - rc[r]) < 1 for r in range(n_roles)):
            continue
        is_val[ci] = True
        for r in range(n_roles):
            va_counts[r] += rc[r]
            tr_remaining[r] -= rc[r]

    # Pass 2: If any non-empty role still has 0 val rows, promote any safe component touching it!
    for ci in order:
        if is_val[ci]:
            continue
        rc = comp_role_counts[ci]
        if not any(role_totals[r] > 0 and va_counts[r] == 0 and rc[r] > 0 for r in range(n_roles)):
            continue
        if any(role_totals[r] > 0 and (tr_remaining[r] - rc[r]) < 1 for r in range(n_roles)):
            continue
        is_val[ci] = True
        for r in range(n_roles):
            va_counts[r] += rc[r]
            tr_remaining[r] -= rc[r]

    for r in range(n_roles):
        if role_totals[r] > 0 and (va_counts[r] < 1 or tr_remaining[r] < 1):
            raise ValueError(
                f"Cannot construct non-empty disjoint train/val split for role #{r} "
                f"(train={tr_remaining[r]}, val={va_counts[r]}) without cross-role provenance leakage"
            )

    per_role_shards: list[dict[int, tuple[list[int], list[int]]]] = [{} for _ in range(n_roles)]
    combined_tr_keys: set[object] = set()
    combined_va_keys: set[object] = set()
    for ci, members in enumerate(comp_list):
        val_flag = is_val[ci]
        for idx in members:
            role_id, si, ri, keys = flat_items[idx]
            tr_l, va_l = per_role_shards[role_id].setdefault(si, ([], []))
            if val_flag:
                va_l.append(ri)
                combined_va_keys.update(keys)
            else:
                tr_l.append(ri)
                combined_tr_keys.update(keys)

    overlap = combined_tr_keys & combined_va_keys
    if overlap:
        raise ValueError(
            f"Global cross-role provenance leakage detected after partitioning: {len(overlap)} shared key(s)!"
        )
    return per_role_shards, [len(comp_list), sum(va_counts), sum(tr_remaining)]


def validate_v16_shard_bindings(
    chipev_ds: list[Path],
    chipev_eq: list[Path],
    tourney_ds: list[Path],
    tourney_eq: list[Path],
    tourney_tc2: list[Path],
    tourney_tie: list[Path],
    allow_legacy_unbound_sidecars: bool = False,
) -> dict[Path, str]:
    """Validate list lengths, canonical siblings, unique paths & SHA-256 across ALL V16 primary + companion shards,
    plus cryptographic `.pdrmanifest.json` binding (Astra R6 P1-8 & Astra R7-6)."""
    if len(chipev_ds) != len(chipev_eq):
        raise ValueError(f"ChipEV list length mismatch: {len(chipev_ds)} .pdrds vs {len(chipev_eq)} .pdreq")
    if len(tourney_ds) != len(tourney_eq):
        raise ValueError(f"Tourney list length mismatch: {len(tourney_ds)} .pdrds vs {len(tourney_eq)} .pdreq")
    if len(tourney_ds) != len(tourney_tc2):
        raise ValueError(f"Tourney list length mismatch: {len(tourney_ds)} .pdrds vs {len(tourney_tc2)} .pdrtc2")
    if len(tourney_ds) != len(tourney_tie):
        raise ValueError(f"Tourney list length mismatch: {len(tourney_ds)} .pdrds vs {len(tourney_tie)} .pdrtie")

    # Reject duplicate paths or duplicate file contents across ALL primary .pdrds shards (ChipEV + Tourney)!
    seen_paths: set[Path] = set()
    seen_digests: dict[str, Path] = {}
    primary_digests: dict[Path, str] = {}
    for pp in list(chipev_ds) + list(tourney_ds):
        rp = pp.resolve()
        if rp in seen_paths:
            raise ValueError(f"Duplicate .pdrds shard path rejected: {pp}")
        seen_paths.add(rp)
        dg = _file_sha256(pp)
        if dg in seen_digests:
            raise ValueError(
                f"Duplicate .pdrds shard content rejected: {pp} matches {seen_digests[dg]} (sha256={dg[:16]})"
            )
        seen_digests[dg] = pp
        primary_digests[rp] = dg

    # Enforce strict canonical sibling binding + unique paths + unique digests for EVERY companion:
    # `.pdreq`/`.pdreq2`, `.pdrsob` (Sobolev supervision), `.pdrtc2`, `.pdrtie`, `.pdrtgrp`, AND `.pdrmanifest.json`!
    seen_eq_paths: set[Path] = set()
    seen_eq_dg: dict[str, Path] = {}
    seen_sob_paths: set[Path] = set()
    seen_sob_dg: dict[str, Path] = {}
    seen_tc2_paths: set[Path] = set()
    seen_tc2_dg: dict[str, Path] = {}
    seen_tie_paths: set[Path] = set()
    seen_tie_dg: dict[str, Path] = {}
    seen_tgrp_paths: set[Path] = set()
    seen_tgrp_dg: dict[str, Path] = {}

    def _check_optional_sob(ds_p: Path, label: str, sidecars: dict[str, tuple[Path, str]]) -> None:
        sob_p = ds_p.with_suffix(".pdrsob")
        if not sob_p.exists():
            return
        _assert_canonical_sibling(ds_p, sob_p, (".pdrsob",), label)
        rsob = sob_p.resolve()
        if rsob in seen_sob_paths:
            raise ValueError(f"Duplicate .pdrsob sidecar path rejected: {sob_p}")
        seen_sob_paths.add(rsob)
        with ds_p.open("rb") as fd:
            if fd.read(8) != PDRDS_MAGIC:
                raise ValueError(f"Bad .pdrds magic in {ds_p}")
            ds_street, ds_total = struct.unpack("<IQ", fd.read(12))
        exp_bytes = 20 + int(ds_total) * 4
        if sob_p.stat().st_size != exp_bytes:
            raise ValueError(
                f"Corrupt/size-mismatch .pdrsob {sob_p}: size={sob_p.stat().st_size} != expected {exp_bytes}"
            )
        with sob_p.open("rb") as fs:
            if fs.read(8) != b"PDRSOB01":
                raise ValueError(f"Bad .pdrsob magic in {sob_p}")
            s_street, s_total = struct.unpack("<IQ", fs.read(12))
            if s_street != ds_street or s_total != ds_total:
                raise ValueError(
                    f".pdrsob header mismatch vs {ds_p}: ({s_street}, {s_total}) != ({ds_street}, {ds_total})"
                )
        sob_dg = _file_sha256(sob_p)
        if sob_dg in seen_sob_dg:
            raise ValueError(
                f"Duplicate .pdrsob sidecar content rejected: {sob_p} matches {seen_sob_dg[sob_dg]} (sha256={sob_dg[:16]})"
            )
        seen_sob_dg[sob_dg] = sob_p
        sidecars[".pdrsob"] = (sob_p, sob_dg)

    for ds_p, eq_p in zip(chipev_ds, chipev_eq):
        _assert_canonical_sibling(ds_p, eq_p, (".pdreq", ".pdreq2"), "chipev-equity")
        req_p = eq_p.resolve()
        if req_p in seen_eq_paths:
            raise ValueError(f"Duplicate .pdreq sidecar path rejected: {eq_p}")
        seen_eq_paths.add(req_p)
        eq_dg = _file_sha256(eq_p)
        if eq_dg in seen_eq_dg:
            raise ValueError(
                f"Duplicate .pdreq sidecar content rejected: {eq_p} matches {seen_eq_dg[eq_dg]} (sha256={eq_dg[:16]})"
            )
        seen_eq_dg[eq_dg] = eq_p
        sidecars: dict[str, tuple[Path, str]] = {req_p.suffix: (eq_p, eq_dg)}
        _check_optional_sob(ds_p, "chipev-sobolev", sidecars)
        # Astra R9 P1-4: Freshly enriched ChipEV shards also emit a canonical `.pdrtie` sidecar
        # bound in `.pdrmanifest.json` — validate and include it in `sidecars` so manifest
        # inventory verification accepts valid freshly enriched ChipEV shards (and rejects corrupt/swapped ones)!
        ti_p = ds_p.with_suffix(".pdrtie")
        if ti_p.exists():
            _assert_canonical_sibling(ds_p, ti_p, (".pdrtie",), "chipev-tie")
            rti_p = ti_p.resolve()
            if rti_p in seen_tie_paths:
                raise ValueError(f"Duplicate .pdrtie sidecar path rejected: {ti_p}")
            seen_tie_paths.add(rti_p)
            with ds_p.open("rb") as fd:
                if fd.read(8) != PDRDS_MAGIC:
                    raise ValueError(f"Bad .pdrds magic in {ds_p}")
                ds_street, ds_total = struct.unpack("<IQ", fd.read(12))
            exp_tie_bytes = 20 + int(ds_total) * 2 * NUM_COMBOS * 4
            if ti_p.stat().st_size != exp_tie_bytes:
                raise ValueError(
                    f"Corrupt/size-mismatch .pdrtie {ti_p}: size={ti_p.stat().st_size} != expected {exp_tie_bytes}"
                )
            with ti_p.open("rb") as ft:
                if ft.read(8) != PDRTIE_MAGIC:
                    raise ValueError(f"Bad .pdrtie magic in {ti_p}")
                t_street, t_total = struct.unpack("<IQ", ft.read(12))
                if t_street != ds_street or t_total != ds_total:
                    raise ValueError(
                        f".pdrtie header mismatch vs {ds_p}: ({t_street}, {t_total}) != ({ds_street}, {ds_total})"
                    )
            ti_dg = _file_sha256(ti_p)
            if ti_dg in seen_tie_dg:
                raise ValueError(
                    f"Duplicate .pdrtie sidecar content rejected: {ti_p} matches {seen_tie_dg[ti_dg]} (sha256={ti_dg[:16]})"
                )
            seen_tie_dg[ti_dg] = ti_p
            sidecars[".pdrtie"] = (ti_p, ti_dg)
        tgrp_p = ds_p.with_suffix(".pdrtgrp")
        if tgrp_p.exists():
            _assert_canonical_sibling(ds_p, tgrp_p, (".pdrtgrp",), "chipev-tgrp")
            rtg = tgrp_p.resolve()
            if rtg in seen_tgrp_paths:
                raise ValueError(f"Duplicate .pdrtgrp sidecar path rejected: {tgrp_p}")
            seen_tgrp_paths.add(rtg)
            tg_dg = _file_sha256(tgrp_p)
            if tg_dg in seen_tgrp_dg:
                raise ValueError(
                    f"Duplicate .pdrtgrp sidecar content rejected: {tgrp_p} matches {seen_tgrp_dg[tg_dg]} (sha256={tg_dg[:16]})"
                )
            seen_tgrp_dg[tg_dg] = tgrp_p
            sidecars[".pdrtgrp"] = (tgrp_p, tg_dg)
        verify_shard_manifest(
            ds_p,
            primary_digests[ds_p.resolve()],
            sidecars,
            allow_legacy_unbound=allow_legacy_unbound_sidecars,
        )

    for ds_p, eq_p, tc_p, ti_p in zip(tourney_ds, tourney_eq, tourney_tc2, tourney_tie):
        _assert_canonical_sibling(ds_p, eq_p, (".pdreq", ".pdreq2"), "tourney-equity")
        _assert_canonical_sibling(ds_p, tc_p, (".pdrtc2",), "tourney-curve2")
        _assert_canonical_sibling(ds_p, ti_p, (".pdrtie",), "tourney-tie")
        req_p = eq_p.resolve()
        if req_p in seen_eq_paths:
            raise ValueError(f"Duplicate .pdreq sidecar path rejected: {eq_p}")
        seen_eq_paths.add(req_p)
        eq_dg = _file_sha256(eq_p)
        if eq_dg in seen_eq_dg:
            raise ValueError(
                f"Duplicate .pdreq sidecar content rejected: {eq_p} matches {seen_eq_dg[eq_dg]} (sha256={eq_dg[:16]})"
            )
        seen_eq_dg[eq_dg] = eq_p

        rtc_p = tc_p.resolve()
        if rtc_p in seen_tc2_paths:
            raise ValueError(f"Duplicate .pdrtc2 sidecar path rejected: {tc_p}")
        seen_tc2_paths.add(rtc_p)
        tc_dg = _file_sha256(tc_p)
        if tc_dg in seen_tc2_dg:
            raise ValueError(
                f"Duplicate .pdrtc2 sidecar content rejected: {tc_p} matches {seen_tc2_dg[tc_dg]} (sha256={tc_dg[:16]})"
            )
        seen_tc2_dg[tc_dg] = tc_p

        sidecars = {
            req_p.suffix: (eq_p, eq_dg),
            ".pdrtc2": (tc_p, tc_dg),
        }
        _check_optional_sob(ds_p, "tourney-sobolev", sidecars)
        if ti_p.exists():
            rti_p = ti_p.resolve()
            if rti_p in seen_tie_paths:
                raise ValueError(f"Duplicate .pdrtie sidecar path rejected: {ti_p}")
            seen_tie_paths.add(rti_p)
            ti_dg = _file_sha256(ti_p)
            if ti_dg in seen_tie_dg:
                raise ValueError(
                    f"Duplicate .pdrtie sidecar content rejected: {ti_p} matches {seen_tie_dg[ti_dg]} (sha256={ti_dg[:16]})"
                )
            seen_tie_dg[ti_dg] = ti_p
            sidecars[".pdrtie"] = (ti_p, ti_dg)

        tgrp_p = ds_p.with_suffix(".pdrtgrp")
        if tgrp_p.exists():
            _assert_canonical_sibling(ds_p, tgrp_p, (".pdrtgrp",), "tourney-tgrp")
            rtg = tgrp_p.resolve()
            if rtg in seen_tgrp_paths:
                raise ValueError(f"Duplicate .pdrtgrp sidecar path rejected: {tgrp_p}")
            seen_tgrp_paths.add(rtg)
            tg_dg = _file_sha256(tgrp_p)
            if tg_dg in seen_tgrp_dg:
                raise ValueError(
                    f"Duplicate .pdrtgrp sidecar content rejected: {tgrp_p} matches {seen_tgrp_dg[tg_dg]} (sha256={tg_dg[:16]})"
                )
            seen_tgrp_dg[tg_dg] = tgrp_p
            sidecars[".pdrtgrp"] = (tgrp_p, tg_dg)

        verify_shard_manifest(
            ds_p,
            primary_digests[ds_p.resolve()],
            sidecars,
            allow_legacy_unbound=allow_legacy_unbound_sidecars,
        )

    return primary_digests


def _read_pdrtgrp_gids(
    ds_p: Path,
    gp: Path,
    ds_street: int,
    ds_total: int,
    primary_digest: str,
    allow_legacy_unbound_sidecars: bool = False,
) -> np.ndarray:
    _assert_canonical_sibling(ds_p, gp, (".pdrtgrp",), "tgrp")
    raw = gp.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"truncated/corrupt .pdrtgrp {gp}: len={len(raw)}")
    magic = raw[:8]
    if magic == PDRTGRP2_MAGIC:
        if len(raw) < 52:
            raise ValueError(f"truncated/corrupt PDRTGRP2 header in {gp}: len={len(raw)}")
        g_street, g_total = struct.unpack_from("<IQ", raw, 8)
        emb_sha = raw[20:52].hex()
        hdr_len = 52
        if emb_sha != primary_digest:
            raise ValueError(
                f".pdrtgrp primary SHA-256 mismatch in {gp}: embedded={emb_sha[:16]} != "
                f"{ds_p} ({primary_digest[:16]}) (renamed/swapped/stale .pdrtgrp rejected!)"
            )
    elif magic == PDRTGRP1_MAGIC:
        if not allow_legacy_unbound_sidecars:
            raise ValueError(
                f"Legacy unbound PDRTGRP1 sidecar {gp} rejected (lacks embedded primary SHA-256; "
                "re-generate with updated `pokedr-cli` or pass --allow-legacy-unbound-sidecars)."
            )
        g_street, g_total = struct.unpack_from("<IQ", raw, 8)
        hdr_len = 20
    else:
        raise ValueError(f"bad .pdrtgrp magic in {gp}: {magic!r}")
    if g_street != ds_street:
        raise ValueError(f".pdrtgrp street_tag mismatch in {gp}: {g_street} != {ds_street}")
    if g_total != ds_total:
        raise ValueError(f".pdrtgrp count mismatch in {gp}: {g_total} != {ds_total}")
    if len(raw) != hdr_len + int(g_total) * 8:
        raise ValueError(f"truncated/corrupt .pdrtgrp {gp}: len={len(raw)} != {hdr_len + int(g_total) * 8}")
    return np.frombuffer(raw, dtype="<u8", count=g_total, offset=hdr_len).copy()


def _extract_v16_role_rows(
    pdrds_paths: list[Path],
    pdrtc2_paths: list[Path] | None,
    primary_digests: dict[Path, str],
    allow_legacy_no_tgrp: bool,
    require_tgrp: bool,
    allow_legacy_unbound_sidecars: bool,
    include_board_key: bool,
    seen_tgrp_dg: dict[str, Path],
) -> tuple[list[tuple[int, int, tuple[object, ...]]], list[int], bool]:
    tgrp_paths = [p.with_suffix(".pdrtgrp") for p in pdrds_paths]
    present = [gp.exists() for gp in tgrp_paths]
    if any(present) and not all(present):
        missing = [str(gp) for gp, ok in zip(tgrp_paths, present) if not ok]
        raise ValueError(f"Mixed .pdrtgrp provenance shards rejected (missing={missing})")
    use_tgrp = all(present)
    if require_tgrp and not use_tgrp and not allow_legacy_no_tgrp:
        raise FileNotFoundError(
            f"Missing required .pdrtgrp tree-provenance sidecars: {[str(p) for p in tgrp_paths]}. "
            "Re-generate with `pokedr-cli gen-tourney-dataset` (or pass --allow-legacy-no-tgrp for legacy shards)."
        )

    rows_out: list[tuple[int, int, tuple[object, ...]]] = []
    shard_totals: list[int] = []
    for si, ds_p in enumerate(pdrds_paths):
        with ds_p.open("rb") as f:
            magic = f.read(8)
            if magic != PDRDS_MAGIC:
                raise ValueError(f"bad .pdrds magic in {ds_p}: {magic!r}")
            ds_street, ds_total = struct.unpack("<IQ", f.read(12))
        exp_ds_bytes = 20 + int(ds_total) * RECORD_DTYPE.itemsize
        if ds_p.stat().st_size != exp_ds_bytes:
            raise ValueError(
                f"truncated/corrupt .pdrds {ds_p}: size={ds_p.stat().st_size} != expected {exp_ds_bytes}"
            )
        shard_totals.append(int(ds_total))
        rp = ds_p.resolve()
        p_dg = primary_digests.get(rp) or _file_sha256(ds_p)
        mm_ds = np.memmap(ds_p, dtype=RECORD_DTYPE, mode="r", offset=20, shape=(ds_total,))
        blens = mm_ds["board_len"]
        bcards = mm_ds["board_cards"]
        pots = mm_ds["pot"]
        effs = mm_ds["eff_stack"]
        pads = mm_ds["pad"]
        oop_rs = mm_ds["oop_range"]
        ip_rs = mm_ds["ip_range"]

        gids = None
        if use_tgrp:
            gp = tgrp_paths[si]
            dg = _file_sha256(gp)
            if dg in seen_tgrp_dg:
                raise ValueError(
                    f"Duplicate .pdrtgrp content rejected: {gp} matches {seen_tgrp_dg[dg]} (sha256={dg[:16]})"
                )
            seen_tgrp_dg[dg] = gp
            gids = _read_pdrtgrp_gids(
                ds_p,
                gp,
                ds_street,
                ds_total,
                p_dg,
                allow_legacy_unbound_sidecars=allow_legacy_unbound_sidecars,
            )

        mm_tc = None
        if not use_tgrp and pdrtc2_paths is not None:
            tc_p = pdrtc2_paths[si]
            mm_tc = np.memmap(tc_p, dtype=PDRTC2_DTYPE, mode="r", offset=20, shape=(ds_total,))

        for row_i in range(ds_total):
            # Canonical order-invariant physical board key (flop sorted; turn/river order preserved; Astra R8 P1-4)!
            canon_board = _canonical_board_key(int(blens[row_i]), bcards[row_i])
            # Common comparable content signature across BOTH ChipEV & Tourney roles!
            h = hashlib.blake2b(digest_size=16)
            h.update(struct.pack("<BII B", int(blens[row_i]), int(pots[row_i]), int(effs[row_i]), int(pads[row_i, 0])))
            h.update(bytes(canon_board[1]) + bytes(canon_board[2]))
            h.update(oop_rs[row_i].tobytes())
            h.update(ip_rs[row_i].tobytes())
            keys: list[object] = [
                ("content_sig", h.digest()),
                ("board", canon_board),
            ]
            if gids is not None:
                keys.append(("tgrp", int(gids[row_i])))
            elif mm_tc is not None:
                keys.append(
                    (
                        "legacy_tree",
                        canon_board,
                        int(mm_tc["regime_tag"][row_i]),
                        int(mm_tc["nash_conv_pot"][row_i].view(np.uint32)),
                    )
                )
            rows_out.append((si, row_i, tuple(keys)))
    return rows_out, shard_totals, use_tgrp


def compute_global_v16_splits(
    chipev_ds: list[Path],
    tourney_ds: list[Path],
    tourney_tc2: list[Path],
    chipev_val_frac: float,
    tourney_val_frac: float,
    seed: int,
    allow_legacy_no_tgrp: bool = False,
    allow_legacy_unbound_sidecars: bool = False,
    primary_digests: dict[Path, str] | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]], str]:
    """Build ONE global cross-role whole-tree & board-disjoint partition across ChipEV + Tourney shards (Astra R7-5/R8 P1-4)."""
    p_digests = primary_digests if primary_digests is not None else {}
    # ALWAYS link canonical physical board keys across BOTH roles (even when both have `.pdrtgrp`)
    # so identical physical boards with distinct group IDs or pots can NEVER leak across train/val!
    include_board_key = True
    seen_tgrp_dg: dict[str, Path] = {}

    ce_rows, ce_totals, ce_use_tgrp = _extract_v16_role_rows(
        chipev_ds,
        None,
        p_digests,
        allow_legacy_no_tgrp=True,
        require_tgrp=False,
        allow_legacy_unbound_sidecars=allow_legacy_unbound_sidecars,
        include_board_key=include_board_key,
        seen_tgrp_dg=seen_tgrp_dg,
    )
    tn_rows, tn_totals, tn_use_tgrp = _extract_v16_role_rows(
        tourney_ds,
        tourney_tc2,
        p_digests,
        allow_legacy_no_tgrp=allow_legacy_no_tgrp,
        require_tgrp=True,
        allow_legacy_unbound_sidecars=allow_legacy_unbound_sidecars,
        include_board_key=include_board_key,
        seen_tgrp_dg=seen_tgrp_dg,
    )

    per_role, stats = assign_global_disjoint_partitions(
        [ce_rows, tn_rows],
        [chipev_val_frac, tourney_val_frac],
        seed=seed,
    )

    # Explicit post-partition canonical-board disjointness verification across BOTH roles (Astra R8 P1-4)!
    tr_boards: set[object] = set()
    va_boards: set[object] = set()
    for role_id, rows in enumerate((ce_rows, tn_rows)):
        row_lookup = {(si, ri): keys for si, ri, keys in rows}
        for si, (tr_l, va_l) in per_role[role_id].items():
            for ri in tr_l:
                for k in row_lookup[(si, ri)]:
                    if isinstance(k, tuple) and k[0] == "board":
                        tr_boards.add(k)
            for ri in va_l:
                for k in row_lookup[(si, ri)]:
                    if isinstance(k, tuple) and k[0] == "board":
                        va_boards.add(k)
    board_overlap = tr_boards & va_boards
    if board_overlap:
        raise ValueError(
            f"Canonical board leakage detected across train/val after global partitioning: {len(board_overlap)} board(s)!"
        )

    def to_shard_splits(role_map: dict[int, tuple[list[int], list[int]]], totals: list[int]):
        out = []
        for si, tot in enumerate(totals):
            tr_l, va_l = role_map.get(si, ([], []))
            tr_a = np.array(sorted(tr_l), dtype=np.int64)
            va_a = np.array(sorted(va_l), dtype=np.int64)
            if len(tr_a) + len(va_a) != tot:
                raise ValueError(f"Shard #{si} split coverage mismatch: {len(tr_a)}+{len(va_a)} != {tot}")
            out.append((tr_a, va_a))
        return out

    ce_splits = to_shard_splits(per_role[0], ce_totals)
    tn_splits = to_shard_splits(per_role[1], tn_totals)
    ce_mode = ".pdrtgrp+board" if ce_use_tgrp else "board+content_sig"
    tn_mode = ".pdrtgrp+board" if tn_use_tgrp else "legacy_tree+board+content_sig"
    mode = f"global-union({stats[0]} comps | ce={ce_mode}, tn={tn_mode})"
    return ce_splits, tn_splits, mode


def compute_whole_tree_splits(
    pdrds_paths: list[Path],
    pdrtc2_paths: list[Path] | None,
    val_frac: float,
    seed: int,
    allow_legacy_no_tgrp: bool,
    require_tgrp: bool,
    allow_legacy_unbound_sidecars: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Single-list whole-tree splitter delegating to the hardened global provenance engine."""
    seen_tgrp_dg: dict[str, Path] = {}
    rows, totals, use_tgrp = _extract_v16_role_rows(
        pdrds_paths,
        pdrtc2_paths,
        {},
        allow_legacy_no_tgrp=allow_legacy_no_tgrp,
        require_tgrp=require_tgrp,
        allow_legacy_unbound_sidecars=allow_legacy_unbound_sidecars,
        include_board_key=not use_tgrp_all(pdrds_paths),
        seen_tgrp_dg=seen_tgrp_dg,
    )
    per_role, stats = assign_global_disjoint_partitions([rows], [val_frac], seed=seed)
    splits = []
    for si, tot in enumerate(totals):
        tr_l, va_l = per_role[0].get(si, ([], []))
        tr_a = np.array(sorted(tr_l), dtype=np.int64)
        va_a = np.array(sorted(va_l), dtype=np.int64)
        if len(tr_a) + len(va_a) != tot:
            raise ValueError(f"Shard #{si} split coverage mismatch: {len(tr_a)}+{len(va_a)} != {tot}")
        splits.append((tr_a, va_a))
    mode = f".pdrtgrp ({stats[0]} comps)" if use_tgrp else f"legacy signature ({stats[0]} comps)"
    return splits, mode


def use_tgrp_all(paths: list[Path]) -> bool:
    return all(p.with_suffix(".pdrtgrp").exists() for p in paths)


def load_pdrtc2_shards(
    pdrtc2_paths: list[Path],
    pdrds_paths: list[Path],
    expected_street_tag: int,
    shard_splits: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
):
    """Load `.pdrtc2` unified `HuUtilityCurve` companion shards aligned with `.pdrds` whole-tree splits."""
    if len(pdrtc2_paths) != len(pdrds_paths) or len(shard_splits) != len(pdrds_paths):
        raise ValueError(
            f"pdrtc2/pdrds/splits length mismatch: {len(pdrtc2_paths)} / {len(pdrds_paths)} / {len(shard_splits)}"
        )
    fields_tr: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ko", "ki", "uo_k", "ui_k", "scalars", "hull", "reg")
    }
    fields_va: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ko", "ki", "uo_k", "ui_k", "scalars", "hull", "reg")
    }
    for shard_idx, (tc_path, ds_path) in enumerate(zip(pdrtc2_paths, pdrds_paths)):
        with ds_path.open("rb") as f:
            f.seek(8)
            ds_street, ds_total = struct.unpack("<IQ", f.read(12))
        with tc_path.open("rb") as f:
            magic = f.read(8)
            if magic != PDRTC2_MAGIC:
                raise ValueError(f"bad .pdrtc2 magic in {tc_path}: {magic!r}")
            tc_street, total = struct.unpack("<IQ", f.read(12))
            if tc_street != expected_street_tag or tc_street != ds_street:
                raise ValueError(
                    f"street_tag mismatch in {tc_path}: got {tc_street}, expected {expected_street_tag} (ds={ds_street})"
                )
            if total != ds_total:
                raise ValueError(f"count mismatch {tc_path} ({total}) vs {ds_path} ({ds_total})")
        exp_bytes = 20 + int(total) * PDRTC2_DTYPE.itemsize
        if tc_path.stat().st_size != exp_bytes:
            raise ValueError(
                f"truncated/corrupt .pdrtc2 {tc_path}: size={tc_path.stat().st_size} != expected {exp_bytes}"
            )
        mm = np.memmap(tc_path, dtype=PDRTC2_DTYPE, mode="r", offset=20, shape=(total,))
        ko = np.asarray(mm["kappa_oop"], dtype=np.float32)
        ki = np.asarray(mm["kappa_ip"], dtype=np.float32)
        uo_k = np.asarray(mm["u_o_knots"], dtype=np.float32)
        ui_k = np.asarray(mm["u_i_knots"], dtype=np.float32)
        scalars = np.stack(
            [
                np.asarray(mm["u_o_bust_plus"], dtype=np.float32),
                np.asarray(mm["u_o_ko_minus"], dtype=np.float32),
                np.asarray(mm["u_i_bust_plus"], dtype=np.float32),
                np.asarray(mm["u_i_ko_minus"], dtype=np.float32),
                np.asarray(mm["alpha_ceil_o"], dtype=np.float32),
                np.asarray(mm["alpha_ceil_i"], dtype=np.float32),
                np.asarray(mm["delta_ko_raw_o"], dtype=np.float32),
                np.asarray(mm["delta_ko_raw_i"], dtype=np.float32),
                np.asarray(mm["u_tie_o"], dtype=np.float32),
                np.asarray(mm["u_tie_i"], dtype=np.float32),
                np.asarray(mm["u_max_o"], dtype=np.float32),
                np.asarray(mm["u_max_i"], dtype=np.float32),
            ],
            axis=1,
        )
        hull = np.asarray(mm["hull_pts"], dtype=np.float32)
        reg = np.asarray(mm["regime_tag"], dtype=np.int64)

        tr_idx, va_idx = shard_splits[shard_idx]
        for name, arr in (
            ("ko", ko),
            ("ki", ki),
            ("uo_k", uo_k),
            ("ui_k", ui_k),
            ("scalars", scalars),
            ("hull", hull),
            ("reg", reg),
        ):
            if len(tr_idx) > 0:
                fields_tr[name].append(arr[tr_idx])
            if len(va_idx) > 0:
                fields_va[name].append(arr[va_idx])

    def pack(d: dict[str, list[np.ndarray]]):
        def cat_t(parts, dtype):
            arr = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
            return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)

        return (
            cat_t(d["ko"], torch.float32),
            cat_t(d["ki"], torch.float32),
            cat_t(d["uo_k"], torch.float32),
            cat_t(d["ui_k"], torch.float32),
            cat_t(d["scalars"], torch.float32),
            cat_t(d["hull"], torch.float32),
            cat_t(d["reg"], torch.long),
        )

    return pack(fields_tr), pack(fields_va)


def load_pdrtie_shards(
    pdrtie_paths: list[Path],
    pdrds_paths: list[Path],
    expected_street_tag: int,
    shard_splits: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    allow_legacy_no_tie: bool = False,
):
    """Load companion `.pdrtie` (`PDRTIE01`) exact `p_tie_oop / p_tie_ip` sidecars aligned with `.pdrds` splits."""
    if len(pdrtie_paths) != len(pdrds_paths) or len(shard_splits) != len(pdrds_paths):
        raise ValueError(
            f"pdrtie/pdrds/splits length mismatch: {len(pdrtie_paths)} / {len(pdrds_paths)} / {len(shard_splits)}"
        )
    present = [tp.exists() for tp in pdrtie_paths]
    if any(present) and not all(present):
        missing = [str(tp) for tp, ok in zip(pdrtie_paths, present) if not ok]
        raise ValueError(
            f"mixed .pdrtie shards rejected (some present, some missing: {missing}); "
            "re-run `pokedr-cli enrich-dataset` for all shards"
        )
    pt_o_tr, pt_i_tr, pt_o_va, pt_i_va = [], [], [], []
    any_missing = False
    for shard_idx, (tie_path, ds_path) in enumerate(zip(pdrtie_paths, pdrds_paths)):
        with ds_path.open("rb") as f:
            f.seek(12)
            ds_total = struct.unpack("<Q", f.read(8))[0]
        if not tie_path.exists():
            if not allow_legacy_no_tie:
                raise FileNotFoundError(
                    f"missing .pdrtie sidecar {tie_path} (re-run `pokedr-cli enrich-dataset` or pass --allow-legacy-no-tie)"
                )
            any_missing = True
            pto = np.zeros((ds_total, NUM_COMBOS), dtype=np.float32)
            pti = np.zeros((ds_total, NUM_COMBOS), dtype=np.float32)
        else:
            with tie_path.open("rb") as f:
                magic = f.read(8)
                if magic != PDRTIE_MAGIC:
                    raise ValueError(f"bad .pdrtie magic in {tie_path}: {magic!r}")
                tie_street_tag, total = struct.unpack("<IQ", f.read(12))
                if tie_street_tag != expected_street_tag:
                    raise ValueError(
                        f"street_tag mismatch in {tie_path}: got {tie_street_tag}, "
                        f"expected {expected_street_tag} (matching {ds_path})"
                    )
                if total != ds_total:
                    raise ValueError(f"count mismatch {tie_path} ({total}) vs {ds_path} ({ds_total})")
            expected_bytes = 20 + int(total) * 2 * NUM_COMBOS * 4
            actual_bytes = tie_path.stat().st_size
            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"truncated/corrupt .pdrtie {tie_path}: size={actual_bytes} != expected {expected_bytes}"
                )
            mm = np.memmap(tie_path, dtype="<f4", mode="r", offset=20, shape=(total, 2, NUM_COMBOS))
            pto = np.asarray(mm[:, 0, :], dtype=np.float32)
            pti = np.asarray(mm[:, 1, :], dtype=np.float32)
        tr_idx, va_idx = shard_splits[shard_idx]
        if len(tr_idx) > 0:
            pt_o_tr.append(pto[tr_idx])
            pt_i_tr.append(pti[tr_idx])
        if len(va_idx) > 0:
            pt_o_va.append(pto[va_idx])
            pt_i_va.append(pti[va_idx])

    def cat_t(parts):
        arr = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.float32)

    return (cat_t(pt_o_tr), cat_t(pt_i_tr)), (cat_t(pt_o_va), cat_t(pt_i_va)), (not any_missing)


def apply_suit_aug_batch_with_tie(
    card_fwd: torch.Tensor,
    combo_gather: torch.Tensor,
    oop_r: torch.Tensor,
    ip_r: torch.Tensor,
    oop_y: torch.Tensor,
    ip_y: torch.Tensor,
    eq_oop: torch.Tensor,
    eq_ip: torch.Tensor,
    std_oop: torch.Tensor,
    std_ip: torch.Tensor,
    nut_oop: torch.Tensor,
    nut_ip: torch.Tensor,
    eq6_oop: torch.Tensor,
    eq6_ip: torch.Tensor,
    p_tie_oop: torch.Tensor,
    p_tie_ip: torch.Tensor,
    boards_b: torch.Tensor,
):
    """Exact synchronized 24-way GPU suit permutation including `p_tie_oop / p_tie_ip`."""
    bsz = oop_r.shape[0]
    p_idx = torch.randint(0, 24, (bsz,), device=oop_r.device)
    kg = combo_gather.index_select(0, p_idx)
    cf = card_fwd.index_select(0, p_idx)
    cards = boards_b[:, 1:6].long()
    valid = cards < 52
    mapped = cf.gather(1, cards.clamp(0, 51))
    new_cards = torch.where(valid, mapped, cards).to(boards_b.dtype)
    boards_aug = torch.cat([boards_b[:, :1], new_cards], dim=1)
    return (
        oop_r.gather(1, kg),
        ip_r.gather(1, kg),
        oop_y.gather(1, kg),
        ip_y.gather(1, kg),
        eq_oop.gather(1, kg),
        eq_ip.gather(1, kg),
        std_oop.gather(1, kg),
        std_ip.gather(1, kg),
        nut_oop.gather(1, kg),
        nut_ip.gather(1, kg),
        eq6_oop.gather(1, kg),
        eq6_ip.gather(1, kg),
        p_tie_oop.gather(1, kg),
        p_tie_ip.gather(1, kg),
        boards_aug,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PDRVN016-ICM unified general-utility ValueNet")
    parser.add_argument("--init-pdrvn", type=Path, required=True, help="Warm-start V14u or V16 .pdrvn")
    parser.add_argument("--chipev-dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--chipev-equity", type=Path, nargs="+", required=True)
    parser.add_argument("--chipev-weights", type=float, nargs="*", default=[])
    parser.add_argument("--tourney-dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--tourney-equity", type=Path, nargs="+", required=True)
    parser.add_argument("--tourney-tie", type=Path, nargs="*", default=[])
    parser.add_argument("--allow-legacy-no-tie", action="store_true")
    parser.add_argument("--allow-legacy-no-tgrp", action="store_true")
    parser.add_argument("--allow-legacy-unbound-sidecars", action="store_true")
    parser.add_argument("--tourney-curve2", type=Path, nargs="+", required=True)
    parser.add_argument("--tourney-weights", type=float, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--global-h", type=int, default=256)
    parser.add_argument("--global-blocks", type=int, default=3)
    parser.add_argument("--context-dim", type=int, default=160)
    parser.add_argument("--combo-h", type=int, default=48)
    parser.add_argument("--num-bins", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--steps-per-epoch", type=int, default=220)
    parser.add_argument("--adapter-warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tourney-batch-frac", type=float, default=0.70)
    parser.add_argument("--adapter-lr", type=float, default=1.2e-3)
    parser.add_argument("--backbone-lr", type=float, default=1.2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--huber-delta", type=float, default=0.05)
    parser.add_argument("--ce-drift-penalty", type=float, default=4.0)
    parser.add_argument("--range-mean-weight", type=float, default=0.50)
    parser.add_argument("--sobolev-weight", type=float, default=0.25)
    parser.add_argument("--r-own-mask-prob", type=float, default=0.08)
    parser.add_argument("--no-suit-aug", action="store_true")
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--chipev-val-frac", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--seed", type=int, default=20261601)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    tie_paths = (
        list(args.tourney_tie)
        if args.tourney_tie
        else [p.with_suffix(".pdrtie") for p in args.tourney_dataset]
    )
    primary_digests = validate_v16_shard_bindings(
        args.chipev_dataset,
        args.chipev_equity,
        args.tourney_dataset,
        args.tourney_equity,
        args.tourney_curve2,
        tie_paths,
        allow_legacy_unbound_sidecars=args.allow_legacy_unbound_sidecars,
    )
    ce_splits, tn_splits, global_split_mode = compute_global_v16_splits(
        args.chipev_dataset,
        args.tourney_dataset,
        args.tourney_curve2,
        args.chipev_val_frac,
        args.val_frac,
        args.seed + 101,
        allow_legacy_no_tgrp=args.allow_legacy_no_tgrp,
        allow_legacy_unbound_sidecars=args.allow_legacy_unbound_sidecars,
        primary_digests=primary_digests,
    )
    print(f"Global cross-role whole-tree split mode: [{global_split_mode}]", flush=True)

    print("=== Loading ChipEV Replay Shards ===", flush=True)
    street_tag, _, ce_tr, ce_va, _ = load_weighted_shards_to_gpu(
        args.chipev_dataset,
        args.chipev_equity,
        args.chipev_weights,
        device,
        args.chipev_val_frac,
        args.chipev_val_frac,
        include_can_donk=True,
        include_draw_geom=True,
        shard_splits=ce_splits,
    )
    print("=== Loading 6-Regime Tournament HuUtilityCurve Shards (.pdrtc2) ===", flush=True)
    t_street, _, tn_tr, tn_va, _ = load_weighted_shards_to_gpu(
        args.tourney_dataset,
        args.tourney_equity,
        args.tourney_weights,
        device,
        args.val_frac,
        args.val_frac,
        include_can_donk=True,
        include_draw_geom=True,
        shard_splits=tn_splits,
    )
    if t_street != street_tag:
        raise ValueError(f"street mismatch between tourney ({t_street}) and chipev ({street_tag})")
    tc_tr, tc_va = load_pdrtc2_shards(
        args.tourney_curve2, args.tourney_dataset, t_street, tn_splits, device
    )
    tie_tr, tie_va, tie_active = load_pdrtie_shards(
        tie_paths,
        args.tourney_dataset,
        t_street,
        tn_splits,
        device,
        allow_legacy_no_tie=args.allow_legacy_no_tie,
    )
    print(f"p_tie + u_tie supervision: {'ACTIVE (.pdrtie)' if tie_active else 'DISABLED (legacy zero fallback)'}", flush=True)

    ce_tr_n = ce_tr[0].shape[0]
    ce_va_n = ce_va[0].shape[0]
    tn_tr_n = tn_tr[0].shape[0]
    tn_va_n = tn_va[0].shape[0]
    combo_cards = torch.from_numpy(build_combo_tables()[0]).to(device)
    card_fwd, combo_gather = build_suit_aug_gpu_tables(device)
    ce_probs = ce_tr[11].float().clamp_min(1e-6)
    ce_probs = ce_probs / ce_probs.sum()
    tn_probs = tn_tr[11].float().clamp_min(1e-6)
    tn_probs = tn_probs / tn_probs.sum()

    model = TourneyIcmV16Net(
        global_h=args.global_h,
        global_blocks=args.global_blocks,
        context_dim=args.context_dim,
        combo_h=args.combo_h,
        num_eq_bins=max(args.num_bins // 2, 8),
        num_heads=args.num_heads,
        num_rounds=2,
        street_tag=street_tag,
        global_in=53,
    ).to(device)
    model.load_pdrvn14_or_16(args.init_pdrvn)
    ema_model = copy.deepcopy(model).eval()

    adapter_prefixes = (
        "g_risk_proj.",
        "c1_ada_risk.",
        "dec_ada_risk.",
        "dom_risk.",
        "nzs_transfer_o.",
        "nzs_transfer_i.",
        "ko_head.",
        "c_ko_raw",
    )
    adapter_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(adapter_prefixes):
            adapter_params.append(p)
        else:
            backbone_params.append(p)
    n_adapt = sum(p.numel() for p in adapter_params)
    n_back = sum(p.numel() for p in backbone_params)
    print(
        f"PDRVN016-ICM params: backbone={n_back:,} adapter={n_adapt:,} (+{100.0*n_adapt/n_back:.1f}%) "
        f"| ce_tr={ce_tr_n} tn_tr={tn_tr_n} ce_va={ce_va_n} tn_va={tn_va_n} | device={device} bf16={use_bf16}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": args.adapter_lr, "weight_decay": args.weight_decay},
            {"params": backbone_params, "lr": args.backbone_lr * 0.2, "weight_decay": args.weight_decay},
        ]
    )

    def lr_multipliers(ep: int) -> tuple[float, float]:
        if ep <= args.adapter_warmup_epochs:
            a_m = float(ep) / float(max(args.adapter_warmup_epochs, 1))
            b_m = 0.15 * a_m
            return a_m, b_m
        prog = float(ep - args.adapter_warmup_epochs) / float(max(args.epochs - args.adapter_warmup_epochs, 1))
        cos = 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))
        return float(cos), float(cos)

    def forward_tourney_batch(
        net: TourneyIcmV16Net, g_in, f_o, f_i, eq_o, eq_i, oop_r, ip_r, wo, wi, pm, tc_slice, pt_o, pt_i
    ):
        ko, ki, uo_k, ui_k, sc, hull = tc_slice
        po_raw, pi_raw, _ = net.forward_v16(
            g_in,
            f_o,
            f_i,
            eq_o,
            eq_i,
            oop_r,
            ip_r,
            wo,
            wi,
            combo_cards,
            kappa_oop_14=ko,
            kappa_ip_14=ki,
            u_o_knots=uo_k,
            u_i_knots=ui_k,
            u_o_bust_plus=sc[:, 0],
            u_o_ko_minus=sc[:, 1],
            u_i_bust_plus=sc[:, 2],
            u_i_ko_minus=sc[:, 3],
            alpha_ceil_o=sc[:, 4],
            alpha_ceil_i=sc[:, 5],
            delta_ko_raw_o=sc[:, 6],
            delta_ko_raw_i=sc[:, 7],
            u_tie_o=sc[:, 8],
            u_tie_i=sc[:, 9],
            p_tie_o=pt_o,
            p_tie_i=pt_i,
        )
        po_p, pi_p = project_conv_gamma_torch(
            po_raw, pi_raw, wo, wi, pm, sc[:, 10], sc[:, 11], hull_pts=hull
        )
        return po_p, pi_p

    def eval_chipev(net: TourneyIcmV16Net) -> float:
        net.eval()
        tot_mae = 0.0
        tot_n = 0
        with torch.no_grad():
            for s in range(0, ce_va_n, 256):
                idx = torch.arange(s, min(s + 256, ce_va_n), device=device)
                meta_b, oop_r, ip_r, oop_y, ip_y, eq_o, eq_i, std_o, std_i, nut_o, nut_i, sw, _, eq6_o, eq6_i, boards_b = unpack_split_batch(ce_va, idx)
                meta_b = impute_can_donk(meta_b, training=False)
                g_in, f_o, f_i, m_ip, m_oop, pm = compute_eqv2_features_v14_gpu(
                    meta_b, boards_b, oop_r, ip_r, eq_o, eq_i, eq6_o, eq6_i, std_o, std_i, nut_o, nut_i, combo_cards
                )
                wo = oop_r * m_ip
                wi = ip_r * m_oop
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    po_raw, pi_raw, spr_v = net.forward_v16(
                        g_in, f_o, f_i, eq_o, eq_i, oop_r, ip_r, wo, wi, combo_cards
                    )
                umax = 1.0 + spr_v.squeeze(1)
                po_p, pi_p = project_conv_gamma_torch(po_raw, pi_raw, wo, wi, pm, umax, umax, hull_pts=None)
                _, metrics, _ = weighted_eqv2_loss(
                    po_p, pi_p, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, torch.ones_like(sw),
                    zero_sum_weight=0.0, huber_delta=args.huber_delta,
                )
                b = idx.numel()
                tot_mae += metrics["mae_pot"] * b
                tot_n += b
        return tot_mae / max(tot_n, 1)

    def eval_tourney(net: TourneyIcmV16Net) -> dict[str, float]:
        net.eval()
        tot_mae = 0.0
        tot_n = 0
        reg_sum = {r: 0.0 for r in range(6)}
        reg_cnt = {r: 0 for r in range(6)}
        with torch.no_grad():
            for s in range(0, tn_va_n, 256):
                idx = torch.arange(s, min(s + 256, tn_va_n), device=device)
                meta_b, oop_r, ip_r, oop_y, ip_y, eq_o, eq_i, std_o, std_i, nut_o, nut_i, sw, _, eq6_o, eq6_i, boards_b = unpack_split_batch(tn_va, idx)
                tc_b = tuple(t.index_select(0, idx) for t in tc_va[:6])
                pto_b = tie_va[0].index_select(0, idx)
                pti_b = tie_va[1].index_select(0, idx)
                reg = tc_va[6].index_select(0, idx)
                meta_b = impute_can_donk(meta_b, training=False)
                g_in, f_o, f_i, m_ip, m_oop, pm = compute_eqv2_features_v14_gpu(
                    meta_b, boards_b, oop_r, ip_r, eq_o, eq_i, eq6_o, eq6_i, std_o, std_i, nut_o, nut_i, combo_cards
                )
                wo = oop_r * m_ip
                wi = ip_r * m_oop
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    po_p, pi_p = forward_tourney_batch(
                        net, g_in, f_o, f_i, eq_o, eq_i, oop_r, ip_r, wo, wi, pm, tc_b, pto_b, pti_b
                    )
                _, metrics, per_mae = weighted_eqv2_loss(
                    po_p, pi_p, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, torch.ones_like(sw),
                    zero_sum_weight=0.0, huber_delta=args.huber_delta,
                )
                b = idx.numel()
                tot_mae += metrics["mae_pot"] * b
                tot_n += b
                pm_cpu = per_mae.detach().cpu().numpy()
                rg_cpu = reg.detach().cpu().numpy()
                for m_v, r_v in zip(pm_cpu, rg_cpu):
                    ri = int(r_v)
                    if ri in reg_sum:
                        reg_sum[ri] += float(m_v)
                        reg_cnt[ri] += 1
        out = {"mae": tot_mae / max(tot_n, 1)}
        names = {0: "mtt_ce", 1: "icm", 2: "fgs", 3: "sat", 4: "rake", 5: "pko"}
        for k, nm in names.items():
            if reg_cnt[k] > 0:
                out[nm] = reg_sum[k] / reg_cnt[k]
        return out

    b_ce = eval_chipev(ema_model)
    b_tn = eval_tourney(ema_model)
    print(
        f"ep=  0 (V14u zero-init) | ce_val={b_ce:.4f} | tn_val={b_tn['mae']:.4f} "
        + " ".join(f"{k}={v:.4f}" for k, v in b_tn.items() if k != "mae"),
        flush=True,
    )
    best_score = float("inf")
    t0 = time.monotonic()

    bsz_tn = max(16, int(round(args.batch_size * args.tourney_batch_frac)))
    bsz_ce = max(16, args.batch_size - bsz_tn)

    for epoch in range(1, args.epochs + 1):
        a_m, b_m = lr_multipliers(epoch)
        opt.param_groups[0]["lr"] = args.adapter_lr * a_m
        opt.param_groups[1]["lr"] = args.backbone_lr * b_m
        model.train()

        tr_loss_acc = 0.0
        for _ in range(args.steps_per_epoch):
            idx_tn = torch.multinomial(tn_probs, bsz_tn, replacement=True)
            idx_ce = torch.multinomial(ce_probs, bsz_ce, replacement=True)

            # 1. 6-Regime Tournament forward + conv(Gamma) projection (Sobolev strictly OFF!)
            m_t, or_t, ir_t, oy_t, iy_t, eqo_t, eqi_t, so_t, si_t, no_t, ni_t, sw_t, _, eq6o_t, eq6i_t, bd_t = unpack_split_batch(tn_tr, idx_tn)
            tc_t = tuple(t.index_select(0, idx_tn) for t in tc_tr[:6])
            pto_t = tie_tr[0].index_select(0, idx_tn)
            pti_t = tie_tr[1].index_select(0, idx_tn)
            if not args.no_suit_aug:
                or_t, ir_t, oy_t, iy_t, eqo_t, eqi_t, so_t, si_t, no_t, ni_t, eq6o_t, eq6i_t, pto_t, pti_t, bd_t = apply_suit_aug_batch_with_tie(
                    card_fwd, combo_gather, or_t, ir_t, oy_t, iy_t, eqo_t, eqi_t, so_t, si_t, no_t, ni_t, eq6o_t, eq6i_t, pto_t, pti_t, bd_t
                )
            m_t = impute_can_donk(m_t, training=True)
            g_t, fo_t, fi_t, mip_t, moop_t, pm_t = compute_eqv2_features_v14_gpu(
                m_t, bd_t, or_t, ir_t, eqo_t, eqi_t, eq6o_t, eq6i_t, so_t, si_t, no_t, ni_t, combo_cards
            )
            fo_t_in, fi_t_in = fo_t, fi_t
            if args.r_own_mask_prob > 0.0:
                fo_t_in, fi_t_in = fo_t.clone(), fi_t.clone()
                mo_t = (or_t > 0) & (torch.rand_like(or_t) < args.r_own_mask_prob)
                mi_t = (ir_t > 0) & (torch.rand_like(ir_t) < args.r_own_mask_prob)
                fo_t_in[..., 12] = torch.where(mo_t, torch.zeros_like(fo_t_in[..., 12]), fo_t_in[..., 12])
                fi_t_in[..., 12] = torch.where(mi_t, torch.zeros_like(fi_t_in[..., 12]), fi_t_in[..., 12])
            wo_t = or_t * mip_t
            wi_t = ir_t * moop_t

            # 2. ChipEV Replay forward (+ exact 1-pass Sobolev on finite-sob samples)
            m_c, or_c, ir_c, oy_c, iy_c, eqo_c, eqi_c, so_c, si_c, no_c, ni_c, sw_c, sob_c, eq6o_c, eq6i_c, bd_c = unpack_split_batch(ce_tr, idx_ce)
            if not args.no_suit_aug:
                or_c, ir_c, oy_c, iy_c, eqo_c, eqi_c, so_c, si_c, no_c, ni_c, eq6o_c, eq6i_c, bd_c = apply_suit_aug_batch(
                    card_fwd, combo_gather, or_c, ir_c, oy_c, iy_c, eqo_c, eqi_c, so_c, si_c, no_c, ni_c, eq6o_c, eq6i_c, bd_c
                )
            m_c = impute_can_donk(m_c, training=True)
            g_c, fo_c, fi_c, mip_c, moop_c, pm_c = compute_eqv2_features_v14_gpu(
                m_c, bd_c, or_c, ir_c, eqo_c, eqi_c, eq6o_c, eq6i_c, so_c, si_c, no_c, ni_c, combo_cards
            )
            wo_c = or_c * mip_c
            wi_c = ir_c * moop_c

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                po_t, pi_t = forward_tourney_batch(
                    model, g_t, fo_t_in, fi_t_in, eqo_t, eqi_t, or_t, ir_t, wo_t, wi_t, pm_t, tc_t, pto_t, pti_t
                )
                loss_t, _, _ = weighted_eqv2_loss(
                    po_t, pi_t, or_t, ir_t, oy_t, iy_t, mip_t, moop_t, pm_t, torch.ones_like(sw_t),
                    zero_sum_weight=0.0, huber_delta=args.huber_delta,
                )
                # Hardening H2: explicit interior range-mean Huber supervision on (E[V_O], E[V_I])
                # so the adapter receives direct global tournament-equity / bystander-tax / PKO-step
                # gradients even strictly inside the 2D `conv(Gamma)` hull where projection is a no-op!
                if args.range_mean_weight > 0.0:
                    inv_pm_t = 1.0 / pm_t.clamp_min(1e-8)
                    pred_mo = (po_t.float() * wo_t.float()).sum(dim=1) * inv_pm_t
                    targ_mo = (oy_t.float() * wo_t.float()).sum(dim=1) * inv_pm_t
                    pred_mi = (pi_t.float() * wi_t.float()).sum(dim=1) * inv_pm_t
                    targ_mi = (iy_t.float() * wi_t.float()).sum(dim=1) * inv_pm_t
                    rm_loss = 0.5 * (
                        F.huber_loss(pred_mo, targ_mo, delta=args.huber_delta)
                        + F.huber_loss(pred_mi, targ_mi, delta=args.huber_delta)
                    )
                else:
                    rm_loss = torch.zeros((), device=device)

                # ChipEV replay with exact Sobolev derivative through shared backbone
                po_c_raw, pi_c_raw, dpo_c, dpi_c, spr_c = model._forward_core(
                    g_c, fo_c, fi_c, eqo_c, eqi_c, or_c, ir_c, wo_c, wi_c, combo_cards
                )
                po_c, pi_c, dpo_proj, _ = project_box_zs_with_deriv(
                    po_c_raw, pi_c_raw, dpo_c, dpi_c, wo_c, wi_c, pm_c, spr_c
                )
                loss_c, _, _ = weighted_eqv2_loss(
                    po_c, pi_c, or_c, ir_c, oy_c, iy_c, mip_c, moop_c, pm_c, torch.ones_like(sw_c),
                    zero_sum_weight=0.0, huber_delta=args.huber_delta,
                )
                sob_mask = torch.isfinite(sob_c)
                if args.sobolev_weight > 0.0 and sob_mask.any():
                    sob_loss = F.huber_loss(dpo_proj[sob_mask], sob_c[sob_mask].float(), delta=0.05)
                else:
                    sob_loss = torch.zeros((), device=device)

                loss = (
                    0.72 * loss_t
                    + args.range_mean_weight * rm_loss
                    + 0.28 * loss_c
                    + args.sobolev_weight * sob_loss
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            with torch.no_grad():
                d = args.ema_decay
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)
            tr_loss_acc += float(loss.item())

        ce_val = eval_chipev(ema_model)
        tn_val = eval_tourney(ema_model)
        # Composite score penalizing any ChipEV drift above baseline + prioritizing all 6 tournament regimes
        ce_drift = max(0.0, ce_val - b_ce - 0.0005)
        score = tn_val["mae"] + 0.35 * ce_val + args.ce_drift_penalty * ce_drift
        marker = ""
        if score < best_score:
            best_score = score
            ema_model.export_pdrvn16(args.out)
            marker = " *BEST*"
        el = time.monotonic() - t0
        reg_str = " ".join(f"{k}={v:.4f}" for k, v in tn_val.items() if k != "mae")
        print(
            f"ep={epoch:3d} ({el:5.1f}s) | tr={tr_loss_acc/args.steps_per_epoch:.4f} "
            f"| ce_val={ce_val:.4f} | tn_val={tn_val['mae']:.4f} {reg_str}{marker}",
            flush=True,
        )

    print(f"Done! Best PDRVN016-ICM exported to {args.out} (score={best_score:.5f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
