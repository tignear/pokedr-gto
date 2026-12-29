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

PDRTC2_MAGIC = b"PDRTC002"
PDRTIE_MAGIC = b"PDRTIE01"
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
assert PDRTC2_DTYPE.itemsize == 1240, f"Unexpected PDRTC2 record size {PDRTC2_DTYPE.itemsize}"


def load_pdrtc2_shards(
    pdrtc2_paths: list[Path],
    pdrds_paths: list[Path],
    val_frac: float,
    exact_val_frac: float,
    device: torch.device,
):
    """Load `.pdrtc2` unified `HuUtilityCurve` companion shards aligned with `.pdrds` splits."""
    fields_tr: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ko", "ki", "uo_k", "ui_k", "scalars", "hull", "reg")
    }
    fields_va: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ko", "ki", "uo_k", "ui_k", "scalars", "hull", "reg")
    }
    for shard_idx, (tc_path, ds_path) in enumerate(zip(pdrtc2_paths, pdrds_paths)):
        with ds_path.open("rb") as f:
            f.seek(12)
            ds_total = struct.unpack("<Q", f.read(8))[0]
        with tc_path.open("rb") as f:
            magic = f.read(8)
            if magic != PDRTC2_MAGIC:
                raise ValueError(f"bad .pdrtc2 magic in {tc_path}: {magic!r}")
            _, total = struct.unpack("<IQ", f.read(12))
            if total != ds_total:
                raise ValueError(f"count mismatch {tc_path} ({total}) vs {ds_path} ({ds_total})")
        mm = np.memmap(tc_path, dtype=PDRTC2_DTYPE, mode="r", offset=20, shape=(total,))
        ko = np.asarray(mm["kappa_oop"], dtype=np.float32)
        ki = np.asarray(mm["kappa_ip"], dtype=np.float32)
        uo_k = np.asarray(mm["u_o_knots"], dtype=np.float32)
        ui_k = np.asarray(mm["u_i_knots"], dtype=np.float32)
        # scalars[12]:
        # [0:4] bust_plus_o, ko_minus_o, bust_plus_i, ko_minus_i
        # [4:8] alpha_ceil_o, alpha_ceil_i, delta_ko_raw_o, delta_ko_raw_i
        # [8:12] u_tie_o, u_tie_i, u_max_o, u_max_i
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

        vf = exact_val_frac if (shard_idx > 0 and exact_val_frac > 0.0) else val_frac
        vn = max(1, int(total * vf))
        tn = total - vn
        for name, arr in (
            ("ko", ko),
            ("ki", ki),
            ("uo_k", uo_k),
            ("ui_k", ui_k),
            ("scalars", scalars),
            ("hull", hull),
            ("reg", reg),
        ):
            fields_tr[name].append(arr[:tn])
            fields_va[name].append(arr[tn:])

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
    val_frac: float,
    exact_val_frac: float,
    device: torch.device,
    allow_legacy_no_tie: bool = False,
):
    """Load companion `.pdrtie` (`PDRTIE01`) exact `p_tie_oop / p_tie_ip` sidecars aligned with `.pdrds`.

    Validates magic, exact `street_tag == expected_street_tag`, exact record count, exact file size,
    and rejects mixed legacy/present `.pdrtie` shard lists.
    """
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
        vf = exact_val_frac if (shard_idx > 0 and exact_val_frac > 0.0) else val_frac
        vn = max(1, int(ds_total * vf))
        tn = ds_total - vn
        pt_o_tr.append(pto[:tn])
        pt_i_tr.append(pti[:tn])
        pt_o_va.append(pto[tn:])
        pt_i_va.append(pti[tn:])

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
    )
    assert t_street == street_tag, f"street mismatch {t_street} vs {street_tag}"
    tc_tr, tc_va = load_pdrtc2_shards(
        args.tourney_curve2, args.tourney_dataset, args.val_frac, args.val_frac, device
    )
    tie_paths = (
        list(args.tourney_tie)
        if args.tourney_tie
        else [p.with_suffix(".pdrtie") for p in args.tourney_equity]
    )
    if len(tie_paths) != len(args.tourney_dataset):
        raise ValueError(
            f"--tourney-tie len ({len(tie_paths)}) != --tourney-dataset len ({len(args.tourney_dataset)})"
        )
    tie_tr, tie_va, tie_active = load_pdrtie_shards(
        tie_paths,
        args.tourney_dataset,
        t_street,
        args.val_frac,
        args.val_frac,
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
        score = tn_val["mae"] + 0.35 * ce_val + 4.0 * ce_drift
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
