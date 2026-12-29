#!/usr/bin/env python3
"""Train `PDRPFVN3-ICM`: 1,755-Flop-Integrated General-Utility Preflop ValueNet (ChipEV + 6-Regime ICM/FGS/Sat/PKO/Rake).

Warm-starts from `PDRPFVN2` (`preflop_flop_avg_v4u.pdrpfvn` or `v5b`) with zero-initialized, bias-free
`PreflopIcmAdapterV3` (~20K params) and trains jointly on:
  - ChipEV `PDRPFDS2` replay shards (`--chipev-pfds`) -> preserves exact 200BB ChipEV accuracy
  - 6-Regime `PDRPFDS2` + `.pdrtc2` shards (`--icm-pfds`, `--icm-curve2`) -> exact 2D `conv(Gamma)` projection!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model_pfv3 import PreflopIcmV3Net
from model_v16 import project_conv_gamma_torch
from train_preflop_vnet import NUM_CLASSES, PDRPFDS2_MAGIC
from train_v16_tourney import (
    PDRTC2_DTYPE,
    PDRTC2_MAGIC,
    _assert_canonical_sibling,
    _file_sha256,
    assign_global_disjoint_partitions,
    verify_shard_manifest,
)


PDRGRP01_MAGIC = b"PDRGRP01"


def load_pdrpfds2_with_counts(paths: list[Path], device: torch.device):
    pots, effs, donks, sbs, bbs, y_sbs, y_bbs = [], [], [], [], [], [], []
    counts: list[int] = []
    eq_table = None
    rec_floats = 6 * NUM_CLASSES
    rec_bytes = 12 + rec_floats * 4
    for p in paths:
        raw = p.read_bytes()
        magic = raw[:8]
        if magic != PDRPFDS2_MAGIC:
            raise ValueError(f"Expected PDRPFDS2 in {p}, got {magic!r}")
        _, count = struct.unpack_from("<IQ", raw, 8)
        eq_n = NUM_CLASSES * NUM_CLASSES
        exp_bytes = 20 + eq_n * 4 + int(count) * rec_bytes
        if len(raw) != exp_bytes:
            raise ValueError(f"Truncated/corrupt .pdrpfds {p}: len={len(raw)} != expected {exp_bytes}")
        counts.append(int(count))
        off = 20
        eq_arr = np.frombuffer(raw, dtype="<f4", count=eq_n, offset=off).copy()
        if eq_table is None:
            eq_table = eq_arr
        off += eq_n * 4
        dt = np.dtype(
            [
                ("pot", "<u4"),
                ("eff", "<u4"),
                ("cd", "u1", (4,)),
                ("sb", "<f4", (NUM_CLASSES,)),
                ("bb", "<f4", (NUM_CLASSES,)),
                ("y_sb", "<f4", (NUM_CLASSES,)),
                ("y_bb", "<f4", (NUM_CLASSES,)),
                ("eq_sb", "<f4", (NUM_CLASSES,)),
                ("eq_bb", "<f4", (NUM_CLASSES,)),
            ]
        )
        if dt.itemsize != rec_bytes:
            raise RuntimeError(f"Unexpected PDRPFDS2 record size {dt.itemsize} != {rec_bytes}")
        arr = np.frombuffer(raw, dtype=dt, count=count, offset=off)
        pots.append(arr["pot"].astype(np.float32))
        effs.append(arr["eff"].astype(np.float32))
        donks.append((arr["cd"][:, 0] > 0).astype(np.float32))
        sbs.append(arr["sb"].astype(np.float32))
        bbs.append(arr["bb"].astype(np.float32))
        y_sbs.append(arr["y_sb"].astype(np.float32))
        y_bbs.append(arr["y_bb"].astype(np.float32))

    def cat(xs):
        return torch.from_numpy(np.ascontiguousarray(np.concatenate(xs, axis=0))).to(device)

    return eq_table, (cat(pots), cat(effs), cat(donks), cat(sbs), cat(bbs), cat(y_sbs), cat(y_bbs)), counts


def load_pdrtc2_flat_with_counts(paths: list[Path], device: torch.device, expected_street_tag: int = 30):
    ko, ki, sc, hull, reg = [], [], [], [], []
    counts: list[int] = []
    for p in paths:
        with p.open("rb") as f:
            magic = f.read(8)
            if magic != PDRTC2_MAGIC:
                raise ValueError(f"Bad .pdrtc2 magic in {p}: {magic!r}")
            tc_street, total = struct.unpack("<IQ", f.read(12))
            if tc_street != expected_street_tag:
                raise ValueError(
                    f"Bad .pdrtc2 street_tag in {p}: got {tc_street}, expected {expected_street_tag}"
                )
        exp_bytes = 20 + int(total) * PDRTC2_DTYPE.itemsize
        actual_bytes = p.stat().st_size
        if actual_bytes != exp_bytes:
            raise ValueError(f"Truncated/corrupt .pdrtc2 {p}: size={actual_bytes} != expected {exp_bytes}")
        counts.append(int(total))
        mm = np.memmap(p, dtype=PDRTC2_DTYPE, mode="r", offset=20, shape=(total,))
        ko.append(np.asarray(mm["kappa_oop"], dtype=np.float32))
        ki.append(np.asarray(mm["kappa_ip"], dtype=np.float32))
        sc.append(
            np.stack(
                [
                    np.asarray(mm["alpha_ceil_o"], dtype=np.float32),
                    np.asarray(mm["alpha_ceil_i"], dtype=np.float32),
                    np.asarray(mm["delta_ko_raw_o"], dtype=np.float32),
                    np.asarray(mm["delta_ko_raw_i"], dtype=np.float32),
                    np.asarray(mm["u_max_o"], dtype=np.float32),
                    np.asarray(mm["u_max_i"], dtype=np.float32),
                ],
                axis=1,
            )
        )
        hull.append(np.asarray(mm["hull_pts"], dtype=np.float32))
        reg.append(np.asarray(mm["regime_tag"], dtype=np.int64))

    def cat(xs, dt):
        return torch.from_numpy(np.ascontiguousarray(np.concatenate(xs, axis=0))).to(device=device, dtype=dt)

    return (
        cat(ko, torch.float32),
        cat(ki, torch.float32),
        cat(sc, torch.float32),
        cat(hull, torch.float32),
        cat(reg, torch.long),
    ), counts


def validate_unique_shards(
    chipev_paths: list[Path],
    icm_paths: list[Path],
    icm_curve2_paths: list[Path],
    icm_grp_paths: list[Path] | None = None,
    chipev_grp_paths: list[Path] | None = None,
    allow_legacy_unbound_sidecars: bool = False,
) -> dict[Path, str]:
    """Reject duplicate paths, duplicate content across COMBINED ChipEV+ICM shards, misbound/duplicate
    sidecars (`.pdrtc2` and BOTH ChipEV & ICM `.pdrgrp`), or missing/tampered `.pdrmanifest.json` (Astra R6/R7-6)."""
    if len(icm_paths) != len(icm_curve2_paths):
        raise ValueError(
            f"Shard list length mismatch: {len(icm_paths)} --icm-pfds vs {len(icm_curve2_paths)} --icm-curve2"
        )
    if icm_grp_paths is not None and len(icm_grp_paths) != len(icm_paths):
        raise ValueError(f"ICM .pdrgrp list length mismatch: {len(icm_grp_paths)} vs {len(icm_paths)}")
    if chipev_grp_paths is not None and len(chipev_grp_paths) != len(chipev_paths):
        raise ValueError(f"ChipEV .pdrgrp list length mismatch: {len(chipev_grp_paths)} vs {len(chipev_paths)}")

    seen_paths: set[Path] = set()
    seen_digests: dict[str, Path] = {}
    primary_digests: dict[Path, str] = {}
    for label, plist in (("--chipev-pfds", chipev_paths), ("--icm-pfds", icm_paths)):
        for pp in plist:
            rp = pp.resolve()
            if rp in seen_paths:
                raise ValueError(f"Duplicate {label} shard path rejected across combined shard list: {pp}")
            seen_paths.add(rp)
            digest = _file_sha256(pp)
            if digest in seen_digests:
                raise ValueError(
                    f"Duplicate {label} shard content rejected: {pp} matches {seen_digests[digest]} (sha256={digest[:16]})"
                )
            seen_digests[digest] = pp
            primary_digests[rp] = digest

    seen_tc_paths: set[Path] = set()
    seen_tc_digests: dict[str, Path] = {}
    seen_grp_paths: set[Path] = set()
    seen_grp_digests: dict[str, Path] = {}

    for si, pp in enumerate(chipev_paths):
        sidecars: dict[str, tuple[Path, str]] = {}
        if chipev_grp_paths is not None:
            gp = chipev_grp_paths[si]
            _assert_canonical_sibling(pp, gp, (".pdrgrp",), "chipev-pdrgrp")
            rg = gp.resolve()
            if rg in seen_grp_paths:
                raise ValueError(f"Duplicate .pdrgrp sidecar path rejected: {gp}")
            seen_grp_paths.add(rg)
            gdg = _file_sha256(gp)
            if gdg in seen_grp_digests:
                raise ValueError(
                    f"Duplicate .pdrgrp sidecar content rejected: {gp} matches {seen_grp_digests[gdg]} (sha256={gdg[:16]})"
                )
            seen_grp_digests[gdg] = gp
            sidecars[".pdrgrp"] = (gp, gdg)
        verify_shard_manifest(
            pp,
            primary_digests[pp.resolve()],
            sidecars,
            allow_legacy_unbound=allow_legacy_unbound_sidecars,
        )

    for si, (pp, tp) in enumerate(zip(icm_paths, icm_curve2_paths)):
        _assert_canonical_sibling(pp, tp, (".pdrtc2",), "icm-curve2")
        rt = tp.resolve()
        if rt in seen_tc_paths:
            raise ValueError(f"Duplicate --icm-curve2 sidecar path rejected: {tp}")
        seen_tc_paths.add(rt)
        dg = _file_sha256(tp)
        if dg in seen_tc_digests:
            raise ValueError(
                f"Duplicate --icm-curve2 sidecar content rejected: {tp} matches {seen_tc_digests[dg]} (sha256={dg[:16]})"
            )
        seen_tc_digests[dg] = tp
        sidecars = {".pdrtc2": (tp, dg)}
        if icm_grp_paths is not None:
            gp = icm_grp_paths[si]
            _assert_canonical_sibling(pp, gp, (".pdrgrp",), "icm-pdrgrp")
            rg = gp.resolve()
            if rg in seen_grp_paths:
                raise ValueError(f"Duplicate .pdrgrp sidecar path rejected: {gp}")
            seen_grp_paths.add(rg)
            gdg = _file_sha256(gp)
            if gdg in seen_grp_digests:
                raise ValueError(
                    f"Duplicate .pdrgrp sidecar content rejected: {gp} matches {seen_grp_digests[gdg]} (sha256={gdg[:16]})"
                )
            seen_grp_digests[gdg] = gp
            sidecars[".pdrgrp"] = (gp, gdg)
        verify_shard_manifest(
            pp,
            primary_digests[pp.resolve()],
            sidecars,
            allow_legacy_unbound=allow_legacy_unbound_sidecars,
        )
    return primary_digests


def load_pdrgrp_shard(
    path: Path,
    primary_path: Path | None = None,
    primary_digest: str | None = None,
    allow_legacy_unbound_sidecars: bool = False,
) -> np.ndarray:
    if primary_path is not None:
        _assert_canonical_sibling(primary_path, path, (".pdrgrp",), "pdrgrp")
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:8] != PDRGRP01_MAGIC:
        raise ValueError(f"Bad .pdrgrp magic/header in {path}: {raw[:8]!r}")
    ver, count = struct.unpack_from("<IQ", raw, 8)
    if ver == 3:
        if len(raw) < 52:
            raise ValueError(f"Truncated/corrupt .pdrgrp v3 header in {path}: len={len(raw)}")
        emb_sha = raw[20:52].hex()
        hdr_len = 52
        expected_dg = primary_digest
        if expected_dg is None and primary_path is not None:
            expected_dg = _file_sha256(primary_path)
        if expected_dg is not None and emb_sha != expected_dg:
            raise ValueError(
                f".pdrgrp v3 primary SHA-256 mismatch in {path}: embedded={emb_sha[:16]} != "
                f"actual {expected_dg[:16]} (renamed/swapped/stale .pdrgrp rejected!)"
            )
    elif ver == 2:
        if not allow_legacy_unbound_sidecars:
            raise ValueError(
                f"Legacy unbound .pdrgrp v2 in {path} rejected (lacks embedded primary SHA-256; "
                "re-generate with updated `pokedr-cli` or pass --allow-legacy-unbound-sidecars)."
            )
        hdr_len = 20
    else:
        raise ValueError(
            f"Unsupported .pdrgrp version in {path}: {ver} (expected 3; legacy v1 files lacked MSB bit-63 masking "
            "for harvested leaves and must be regenerated)"
        )
    expected_bytes = hdr_len + int(count) * 8
    if len(raw) != expected_bytes:
        raise ValueError(f"Truncated/corrupt .pdrgrp {path}: len={len(raw)} != expected {expected_bytes}")
    return np.frombuffer(raw, dtype="<u8", count=count, offset=hdr_len).copy()


def validate_pf_shard_counts(
    icm_paths: list[Path],
    icm_curve2_paths: list[Path],
    pf_counts: list[int],
    tc_counts: list[int],
) -> None:
    """Explicit exception-based count validation (never stripped under `python -O`, Astra R7-6)."""
    if len(icm_paths) != len(icm_curve2_paths) or len(pf_counts) != len(tc_counts) or len(pf_counts) != len(icm_paths):
        raise ValueError(
            f"Shard list length mismatch: pfds={len(icm_paths)} tc2={len(icm_curve2_paths)} "
            f"pf_counts={len(pf_counts)} tc_counts={len(tc_counts)}"
        )
    for si, (pp, tp, pc, tc) in enumerate(zip(icm_paths, icm_curve2_paths, pf_counts, tc_counts)):
        if int(pc) != int(tc):
            raise ValueError(f"Shard #{si} count mismatch: {pp} ({pc}) vs {tp} ({tc})")


def compute_global_pf_splits(
    ce_pot: np.ndarray,
    ce_eff: np.ndarray,
    ce_donk: np.ndarray,
    ce_sb: np.ndarray,
    ce_bb: np.ndarray,
    ce_gids: np.ndarray | None,
    icm_pot: np.ndarray,
    icm_eff: np.ndarray,
    icm_donk: np.ndarray,
    icm_sb: np.ndarray,
    icm_bb: np.ndarray,
    icm_gids: np.ndarray | None,
    icm_reg: np.ndarray,
    icm_sc: np.ndarray,
    icm_ko: np.ndarray,
    icm_ki: np.ndarray,
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Build ONE global cross-role source-provenance partition across BOTH ChipEV and ICM preflop datasets (Astra R7-5).

    Links rows sharing raw `.pdrgrp` provenance IDs OR identical preflop public states `(pot, eff, donk, sb, bb)`
    into unified global connected components, then verifies combined post-filter raw-ID & state disjointness
    using explicit `ValueError` checks (never `assert`).
    """
    n_ce = int(ce_pot.shape[0])
    n_icm = int(icm_pot.shape[0])
    if ce_gids is not None and ce_gids.shape[0] != n_ce:
        raise ValueError(f"ChipEV gids length mismatch: {ce_gids.shape[0]} != {n_ce}")
    if icm_gids is not None and icm_gids.shape[0] != n_icm:
        raise ValueError(f"ICM gids length mismatch: {icm_gids.shape[0]} != {n_icm}")

    def pf_state_sig(pot: float, eff: float, donk: float, sb: np.ndarray, bb: np.ndarray) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(struct.pack("<fff", float(pot), float(eff), float(donk)))
        h.update(np.ascontiguousarray(sb, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(bb, dtype=np.float32).tobytes())
        return h.digest()

    ce_rows: list[tuple[int, int, tuple[object, ...]]] = []
    for i in range(n_ce):
        keys: list[object] = [("pf_state", pf_state_sig(ce_pot[i], ce_eff[i], ce_donk[i], ce_sb[i], ce_bb[i]))]
        if ce_gids is not None:
            gid = int(ce_gids[i])
            keys.append(("pdrgrp", gid >> 63, gid))
        ce_rows.append((0, i, tuple(keys)))

    icm_rows: list[tuple[int, int, tuple[object, ...]]] = []
    n_harv = 0
    n_synth = 0
    for i in range(n_icm):
        keys = [("pf_state", pf_state_sig(icm_pot[i], icm_eff[i], icm_donk[i], icm_sb[i], icm_bb[i]))]
        if icm_gids is not None:
            gid = int(icm_gids[i])
            if (gid >> 63) == 0:
                n_harv += 1
            else:
                n_synth += 1
            keys.append(("pdrgrp", gid >> 63, gid))
        else:
            keys.append(
                (
                    "legacy_icm_curve",
                    int(icm_reg[i]),
                    int(icm_donk[i] > 0.5),
                    int(round(float(icm_eff[i]))),
                    round(float(icm_sc[i, 4]), 3),
                    round(float(icm_sc[i, 5]), 3),
                    round(float(icm_ko[i, 0]), 3),
                    round(float(icm_ki[i, 0]), 3),
                )
            )
        icm_rows.append((0, i, tuple(keys)))

    per_role, stats = assign_global_disjoint_partitions([ce_rows, icm_rows], [val_frac, val_frac], seed=seed)
    ce_tr_l, ce_va_l = per_role[0].get(0, ([], []))
    icm_tr_l, icm_va_l = per_role[1].get(0, ([], []))

    # Explicit combined post-filter raw-ID & pf_state disjointness check across BOTH ChipEV and ICM!
    comb_tr_gids: set[tuple[int, int]] = set()
    comb_va_gids: set[tuple[int, int]] = set()
    comb_tr_states: set[object] = set()
    comb_va_states: set[object] = set()
    for i in ce_tr_l:
        comb_tr_states.add(ce_rows[i][2][0])
        if ce_gids is not None:
            g = int(ce_gids[i])
            comb_tr_gids.add((g >> 63, g))
    for i in ce_va_l:
        comb_va_states.add(ce_rows[i][2][0])
        if ce_gids is not None:
            g = int(ce_gids[i])
            comb_va_gids.add((g >> 63, g))
    for i in icm_tr_l:
        comb_tr_states.add(icm_rows[i][2][0])
        if icm_gids is not None:
            g = int(icm_gids[i])
            comb_tr_gids.add((g >> 63, g))
    for i in icm_va_l:
        comb_va_states.add(icm_rows[i][2][0])
        if icm_gids is not None:
            g = int(icm_gids[i])
            comb_va_gids.add((g >> 63, g))
    if not comb_tr_gids.isdisjoint(comb_va_gids):
        raise ValueError(
            f"Combined ChipEV+ICM raw .pdrgrp provenance leakage: {len(comb_tr_gids & comb_va_gids)} shared IDs!"
        )
    if not comb_tr_states.isdisjoint(comb_va_states):
        raise ValueError(
            f"Combined ChipEV+ICM preflop state leakage: {len(comb_tr_states & comb_va_states)} shared states!"
        )

    rng_shuf = np.random.default_rng(seed + 17)
    ce_tr_arr = np.array(ce_tr_l, dtype=np.int64)
    ce_va_arr = np.array(ce_va_l, dtype=np.int64)
    icm_tr_arr = np.array(icm_tr_l, dtype=np.int64)
    icm_va_arr = np.array(icm_va_l, dtype=np.int64)
    rng_shuf.shuffle(ce_tr_arr)
    rng_shuf.shuffle(ce_va_arr)
    rng_shuf.shuffle(icm_tr_arr)
    rng_shuf.shuffle(icm_va_arr)
    mode = (
        f"global-union({stats[0]} comps | ce_pdrgrp={ce_gids is not None}, "
        f"icm_pdrgrp={icm_gids is not None}, harvested={n_harv}, synthetic={n_synth})"
    )
    return ce_tr_arr, ce_va_arr, icm_tr_arr, icm_va_arr, mode


def weighted_pf_loss(pred_sb, pred_bb, y_sb, y_bb, sb_norm, bb_norm, m_bb, m_sb, total_mass, huber_delta=0.025):
    inv_tm = 1.0 / total_mass.clamp_min(1e-8).unsqueeze(-1)
    w_sb = sb_norm * m_bb * inv_tm
    w_bb = bb_norm * m_sb * inv_tm
    # Mix range-weighted (70%) + uniform active (30%) so low-reach/0-reach hands stay sharp!
    u_sb = torch.full_like(w_sb, 1.0 / NUM_CLASSES)
    u_bb = torch.full_like(w_bb, 1.0 / NUM_CLASSES)
    wt_sb = 0.70 * w_sb + 0.30 * u_sb
    wt_bb = 0.70 * w_bb + 0.30 * u_bb
    l_sb = (wt_sb * F.huber_loss(pred_sb, y_sb, reduction="none", delta=huber_delta)).sum(dim=-1)
    l_bb = (wt_bb * F.huber_loss(pred_bb, y_bb, reduction="none", delta=huber_delta)).sum(dim=-1)
    loss = 0.5 * (l_sb + l_bb).mean()
    mae_per = 0.5 * ((w_sb * (pred_sb - y_sb).abs()).sum(dim=-1) + (w_bb * (pred_bb - y_bb).abs()).sum(dim=-1))
    return loss, mae_per


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PDRPFVN3-ICM general-utility preflop ValueNet")
    parser.add_argument("--init-pdrpfvn", type=Path, required=True)
    parser.add_argument("--chipev-pfds", type=Path, nargs="+", required=True)
    parser.add_argument("--icm-pfds", type=Path, nargs="+", required=True)
    parser.add_argument("--icm-curve2", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps-per-epoch", type=int, default=120)
    parser.add_argument("--adapter-warmup-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--icm-batch-frac", type=float, default=0.70)
    parser.add_argument("--adapter-lr", type=float, default=1.5e-3)
    parser.add_argument("--backbone-lr", type=float, default=1.2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--max-umax", type=float, default=300.0)
    parser.add_argument("--ema-decay", type=float, default=0.990)
    parser.add_argument(
        "--allow-legacy-no-pdrgrp",
        action="store_true",
        help="Explicitly allow legacy shards that ALL lack .pdrgrp sidecars (never mixes legacy and .pdrgrp shards)",
    )
    parser.add_argument("--allow-legacy-unbound-sidecars", action="store_true")
    parser.add_argument("--seed", type=int, default=20261603)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Reject duplicate shard paths/contents across BOTH ChipEV & ICM AND misbound/unbound sidecars (Astra R6/R7-6)!
    grp_paths = [pp.with_suffix(".pdrgrp") for pp in args.icm_pfds]
    present_flags = [gp.exists() for gp in grp_paths]
    missing_paths = [str(gp) for gp, ok in zip(grp_paths, present_flags) if not ok]
    if any(present_flags) and missing_paths:
        raise ValueError(
            "Mixed provenance shards rejected (some .pdrgrp present, some missing): "
            f"missing={missing_paths}. Refusing to degrade provenance!"
        )
    ce_grp_paths = [pp.with_suffix(".pdrgrp") for pp in args.chipev_pfds]
    ce_grp_present = [gp.exists() for gp in ce_grp_paths]
    if any(ce_grp_present) and not all(ce_grp_present):
        raise ValueError("Mixed ChipEV .pdrgrp provenance shards rejected")

    primary_digests = validate_unique_shards(
        args.chipev_pfds,
        args.icm_pfds,
        args.icm_curve2,
        None if missing_paths else grp_paths,
        ce_grp_paths if all(ce_grp_present) else None,
        allow_legacy_unbound_sidecars=args.allow_legacy_unbound_sidecars,
    )

    _, ce_all, ce_counts = load_pdrpfds2_with_counts(args.chipev_pfds, device)
    _, icm_all, pf_counts = load_pdrpfds2_with_counts(args.icm_pfds, device)
    tc_all, tc_counts = load_pdrtc2_flat_with_counts(args.icm_curve2, device, expected_street_tag=30)
    validate_pf_shard_counts(args.icm_pfds, args.icm_curve2, pf_counts, tc_counts)

    if missing_paths:
        if not args.allow_legacy_no_pdrgrp:
            raise FileNotFoundError(
                f"Missing required .pdrgrp provenance sidecar(s): {missing_paths}. "
                "Re-generate with `pokedr-cli gen-preflop-icm-dataset` (or pass --allow-legacy-no-pdrgrp for legacy runs)."
            )
        source_gids_all = None
    else:
        grp_parts: list[np.ndarray] = []
        for si, (pp, gp, pc) in enumerate(zip(args.icm_pfds, grp_paths, pf_counts)):
            arr = load_pdrgrp_shard(
                gp,
                primary_path=pp,
                primary_digest=primary_digests[pp.resolve()],
                allow_legacy_unbound_sidecars=args.allow_legacy_unbound_sidecars,
            )
            if arr.shape[0] != pc:
                raise ValueError(f"Shard #{si} .pdrgrp count mismatch: {gp} ({arr.shape[0]}) vs {pc}")
            grp_parts.append(arr)
        source_gids_all = np.concatenate(grp_parts, axis=0)

    ce_gids_all: np.ndarray | None = None
    if all(ce_grp_present):
        ce_gid_parts: list[np.ndarray] = []
        for si, (pp, gp, pc) in enumerate(zip(args.chipev_pfds, ce_grp_paths, ce_counts)):
            arr = load_pdrgrp_shard(
                gp,
                primary_path=pp,
                primary_digest=primary_digests[pp.resolve()],
                allow_legacy_unbound_sidecars=args.allow_legacy_unbound_sidecars,
            )
            if arr.shape[0] != pc:
                raise ValueError(f"ChipEV shard #{si} .pdrgrp count mismatch: {gp} ({arr.shape[0]}) vs {pc}")
            ce_gid_parts.append(arr)
        ce_gids_all = np.concatenate(ce_gid_parts, axis=0)

    # Filter degenerate d_eff ~ 1e-6 outlier leaves (u_max > max_umax) with per-regime logging.
    um_max = torch.maximum(tc_all[2][:, 4], tc_all[2][:, 5])
    dko_max = torch.maximum(tc_all[2][:, 2], tc_all[2][:, 3])
    y_ok = (
        torch.isfinite(icm_all[5]).all(dim=1)
        & torch.isfinite(icm_all[6]).all(dim=1)
        & (icm_all[5].abs().amax(dim=1) <= args.max_umax)
        & (icm_all[6].abs().amax(dim=1) <= args.max_umax)
    )
    keep = (um_max <= args.max_umax) & (dko_max <= args.max_umax) & y_ok
    keep_np = keep.cpu().numpy()
    n_drop = int((~keep).sum().item())
    if n_drop > 0:
        reg_names = ["ce", "icm", "fgs", "sat", "rake", "pko"]
        dropped_reg = tc_all[4][~keep].cpu().numpy()
        breakdown = ", ".join(
            f"{reg_names[r] if r < len(reg_names) else r}={int((dropped_reg == r).sum())}"
            for r in sorted(set(int(x) for x in dropped_reg))
        )
        print(
            f"Filtered {n_drop}/{icm_all[0].shape[0]} extreme d_eff~0 outlier samples "
            f"(u_max > {args.max_umax}; breakdown: {breakdown})",
            flush=True,
        )
        icm_all = tuple(t[keep] for t in icm_all)
        tc_all = tuple(t[keep] for t in tc_all)
        if source_gids_all is not None:
            source_gids_all = source_gids_all[keep_np]

    ce_tr_idx, ce_va_idx, tr_idx, val_idx, split_mode = compute_global_pf_splits(
        ce_all[0].cpu().numpy(),
        ce_all[1].cpu().numpy(),
        ce_all[2].cpu().numpy(),
        ce_all[3].cpu().numpy(),
        ce_all[4].cpu().numpy(),
        ce_gids_all,
        icm_all[0].cpu().numpy(),
        icm_all[1].cpu().numpy(),
        icm_all[2].cpu().numpy(),
        icm_all[3].cpu().numpy(),
        icm_all[4].cpu().numpy(),
        source_gids_all,
        tc_all[4].cpu().numpy(),
        tc_all[2].cpu().numpy(),
        tc_all[0].cpu().numpy(),
        tc_all[1].cpu().numpy(),
        args.val_frac,
        args.seed + 77,
    )
    print(
        f"Global cross-role split [{split_mode}]: "
        f"ce_tr={len(ce_tr_idx)} ce_va={len(ce_va_idx)} | icm_tr={len(tr_idx)} icm_va={len(val_idx)} (disjoint verified)",
        flush=True,
    )
    ce_tr_idx_t = torch.tensor(ce_tr_idx, dtype=torch.long, device=device)
    ce_va_idx_t = torch.tensor(ce_va_idx, dtype=torch.long, device=device)
    tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    ce_tr = tuple(t.index_select(0, ce_tr_idx_t) for t in ce_all)
    ce_va = tuple(t.index_select(0, ce_va_idx_t) for t in ce_all)
    icm_tr = tuple(t.index_select(0, tr_idx_t) for t in icm_all)
    icm_va = tuple(t.index_select(0, val_idx_t) for t in icm_all)
    tc_tr = tuple(t.index_select(0, tr_idx_t) for t in tc_all)
    tc_va = tuple(t.index_select(0, val_idx_t) for t in tc_all)

    model = PreflopIcmV3Net.load_pdrpfvn2_or_3(args.init_pdrpfvn).to(device)
    ema_model = copy.deepcopy(model).eval()

    adapter_prefixes = (
        "g_risk_proj.", "c1_ada_risk.", "dom_risk.", "dec_ada_risk.",
        "nzs_transfer_sb.", "nzs_transfer_bb.", "ko_head.", "c_ko_raw",
    )
    adapter_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(adapter_prefixes):
            adapter_params.append(p)
        else:
            backbone_params.append(p)
    print(
        f"PDRPFVN3-ICM params: backbone={sum(p.numel() for p in backbone_params):,} "
        f"adapter={sum(p.numel() for p in adapter_params):,} | "
        f"ce_tr={ce_tr[0].shape[0]} icm_tr={icm_tr[0].shape[0]} device={device}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": args.adapter_lr, "weight_decay": args.weight_decay},
            {"params": backbone_params, "lr": args.backbone_lr * 0.2, "weight_decay": args.weight_decay},
        ]
    )

    def forward_projected(net: PreflopIcmV3Net, batch_pf, batch_tc=None, mask_p: float = 0.0):
        pot, eff, donk, sb, bb, y_sb, y_bb = batch_pf
        if batch_tc is None:
            psb, pbb, m_bb, m_sb, tm, spr = net.forward_v3(pot, eff, donk, sb, bb, own_reach_mask_prob=mask_p)
            umax = 1.0 + spr
            # OOP = BB, IP = SB!
            pbb_p, psb_p = project_conv_gamma_torch(pbb, psb, bb * m_sb, sb * m_bb, tm, umax, umax, hull_pts=None)
        else:
            ko, ki, sc, hull, _ = batch_tc
            psb, pbb, m_bb, m_sb, tm, spr = net.forward_v3(
                pot, eff, donk, sb, bb,
                kappa_oop_14=ko, kappa_ip_14=ki,
                alpha_ceil_o=sc[:, 0], alpha_ceil_i=sc[:, 1],
                delta_ko_raw_o=sc[:, 2], delta_ko_raw_i=sc[:, 3],
                own_reach_mask_prob=mask_p,
            )
            pbb_p, psb_p = project_conv_gamma_torch(
                pbb, psb, bb * m_sb, sb * m_bb, tm, sc[:, 4], sc[:, 5], hull_pts=hull
            )
        return psb_p, pbb_p, y_sb, y_bb, sb, bb, m_bb, m_sb, tm

    @torch.no_grad()
    def evaluate(net: PreflopIcmV3Net):
        net.eval()
        # ChipEV val
        ce_mae = []
        for s in range(0, ce_va[0].shape[0], 256):
            sl = tuple(t[s : s + 256] for t in ce_va)
            out = forward_projected(net, sl, None, 0.0)
            _, mp = weighted_pf_loss(*out)
            ce_mae.append(mp)
        ce_v = float(torch.cat(ce_mae).mean().item())
        # ICM 6-regime val
        icm_mae, regs = [], []
        for s in range(0, icm_va[0].shape[0], 256):
            sl = tuple(t[s : s + 256] for t in icm_va)
            tl = tuple(t[s : s + 256] for t in tc_va)
            out = forward_projected(net, sl, tl, 0.0)
            _, mp = weighted_pf_loss(*out)
            icm_mae.append(mp)
            regs.append(tl[4])
        mp_all = torch.cat(icm_mae).cpu().numpy()
        rg_all = torch.cat(regs).cpu().numpy()
        names = {0: "ce", 1: "icm", 2: "fgs", 3: "sat", 4: "rake", 5: "pko"}
        per_reg = {nm: float(mp_all[rg_all == k].mean()) for k, nm in names.items() if (rg_all == k).any()}
        return ce_v, float(mp_all.mean()), per_reg

    b_ce, b_icm, b_reg = evaluate(ema_model)
    print(f"ep=  0 (V2 zero-init) | ce_val={b_ce:.5f} | icm_val={b_icm:.5f} " + " ".join(f"{k}={v:.4f}" for k, v in b_reg.items()), flush=True)

    best_score = float("inf")
    t0 = time.monotonic()
    bsz_i = max(16, int(round(args.batch_size * args.icm_batch_frac)))
    bsz_c = max(16, args.batch_size - bsz_i)
    n_ce = ce_tr[0].shape[0]
    n_icm = icm_tr[0].shape[0]

    for ep in range(1, args.epochs + 1):
        if ep <= args.adapter_warmup_epochs:
            am = float(ep) / float(max(args.adapter_warmup_epochs, 1))
            bm = 0.15 * am
        else:
            prog = float(ep - args.adapter_warmup_epochs) / float(max(args.epochs - args.adapter_warmup_epochs, 1))
            am = bm = float(0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        opt.param_groups[0]["lr"] = args.adapter_lr * am
        opt.param_groups[1]["lr"] = args.backbone_lr * bm
        model.train()
        tr_l = 0.0
        for _ in range(args.steps_per_epoch):
            ic = torch.randint(0, n_ce, (bsz_c,), device=device)
            ii = torch.randint(0, n_icm, (bsz_i,), device=device)
            opt.zero_grad(set_to_none=True)
            out_c = forward_projected(model, tuple(t.index_select(0, ic) for t in ce_tr), None, 0.08)
            out_i = forward_projected(
                model,
                tuple(t.index_select(0, ii) for t in icm_tr),
                tuple(t.index_select(0, ii) for t in tc_tr),
                0.08,
            )
            lc, _ = weighted_pf_loss(*out_c)
            li, _ = weighted_pf_loss(*out_i)
            loss = 0.72 * li + 0.28 * lc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, pc in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(args.ema_decay).add_(pc, alpha=1.0 - args.ema_decay)
            tr_l += float(loss.item())

        ce_v, icm_v, reg_d = evaluate(ema_model)
        ce_drift = max(0.0, ce_v - b_ce - 0.0003)
        score = icm_v + 0.35 * ce_v + 4.0 * ce_drift
        mark = ""
        if score < best_score:
            best_score = score
            ema_model.export_pdrpfvn3(args.out)
            mark = " *BEST*"
        if ep == 1 or ep % 5 == 0 or ep == args.epochs or mark:
            rs = " ".join(f"{k}={v:.4f}" for k, v in reg_d.items())
            print(
                f"ep={ep:3d} ({time.monotonic()-t0:5.1f}s) | tr={tr_l/args.steps_per_epoch:.5f} "
                f"| ce_val={ce_v:.5f} | icm_val={icm_v:.5f} {rs}{mark}",
                flush=True,
            )

    print(f"Done! Best PDRPFVN3-ICM exported to {args.out} (score={best_score:.5f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
