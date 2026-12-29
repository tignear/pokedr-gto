#!/usr/bin/env python3
"""Non-Circular EQR Calibration Gate on strictly held-out exact 49x48 continuous Flop-Root/End `.pdrds`.

Computes per-archetype signed bias (`pred - gt` in mPot = 1000 * pot) for `22-77`, `88-99`, `TT-AA`,
suited connectors/gappers, and offsuit broadways across OOP & IP.
Gate PASS criterion:
  - |bias(22-77)| < 3.0 mPot AND |bias(TT-AA)| < 3.0 mPot (prevents Gen-1 EQR shrinkage artifacts!).
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from model_v16 import TourneyIcmV16Net, project_conv_gamma_torch
from model_v2 import compute_eqv2_features_v14_gpu
from suit_aug import build_combo_tables
from train_v15_tourney import impute_can_donk, unpack_split_batch
from train_v4 import load_weighted_shards_to_gpu


def build_combo_archetypes():
    """Map each of 1,326 combos -> (r1, r2, suited) where rank 0=2..12=A."""
    c1, c2 = [], []
    for a in range(52):
        for b in range(a + 1, 52):
            c1.append(a)
            c2.append(b)
    c1 = np.array(c1, dtype=np.int32)
    c2 = np.array(c2, dtype=np.int32)
    r1 = np.maximum(c1 // 4, c2 // 4)
    r2 = np.minimum(c1 // 4, c2 // 4)
    suited = (c1 % 4) == (c2 % 4)
    return {
        "22-77": (r1 == r2) & (r1 <= 5),
        "88-99": (r1 == r2) & ((r1 == 6) | (r1 == 7)),
        "TT-AA": (r1 == r2) & (r1 >= 8),
        "AK/AQ/KQ": (r1 >= 10) & (r2 >= 10) & (r1 != r2),
        "SuitedConn": suited & (r1 <= 9) & ((r1 - r2) <= 2) & (r1 != r2),
        "Axs(A2-A9s)": suited & (r1 == 12) & (r2 <= 7),
        "ALL": np.ones(1326, dtype=bool),
    }


def read_pdrvn_dims(path: Path):
    raw = path.read_bytes()
    magic = raw[:8]
    if magic not in (b"PDRVN014", b"PDRVN016"):
        raise ValueError(f"Expected PDRVN014 or PDRVN016, got {magic!r} in {path}")
    gin, _cin, gh, gb, cd, ch, nb, nh, nr, st = struct.unpack_from("<10I", raw, 8)
    return magic, gin, gh, gb, cd, ch, nb, nh, nr, st


@torch.no_grad()
def eval_model(model_path: Path, ds_path: Path, eq_path: Path, device: torch.device):
    magic, gin, gh, gb, cd, ch, nb, nh, nr, st = read_pdrvn_dims(model_path)
    net = TourneyIcmV16Net(
        global_h=gh,
        global_blocks=gb,
        context_dim=cd,
        combo_h=ch,
        num_eq_bins=nb,
        num_heads=nh,
        num_rounds=max(nr, 1),
        street_tag=st,
        global_in=gin,
    ).to(device)
    net.load_pdrvn14_or_16(model_path)
    net.eval()

    _, _, tr_part, va_part, _ = load_weighted_shards_to_gpu(
        [ds_path],
        [eq_path],
        [1.0],
        device=device,
        val_frac=0.0,
        exact_val_frac=0.0,
        include_can_donk=True,
        include_draw_geom=True,
    )
    tr = tuple(torch.cat([a, b], dim=0) for a, b in zip(tr_part, va_part))
    n = tr[0].shape[0]
    combo_cards = torch.from_numpy(build_combo_tables()[0]).to(device)

    pred_o_all, pred_i_all, gt_o_all, gt_i_all, wo_all, wi_all = [], [], [], [], [], []
    for s in range(0, n, 64):
        idx = torch.arange(s, min(n, s + 64), device=device)
        meta_b, oop_r, ip_r, oop_y, ip_y, eq_o, eq_i, std_o, std_i, nut_o, nut_i, _sw, _, eq6_o, eq6_i, boards_b = unpack_split_batch(tr, idx)
        meta_b = impute_can_donk(meta_b, training=False)
        g_in, f_o, f_i, m_ip, m_oop, pm = compute_eqv2_features_v14_gpu(
            meta_b, boards_b, oop_r, ip_r, eq_o, eq_i, eq6_o, eq6_i, std_o, std_i, nut_o, nut_i, combo_cards
        )
        wo = oop_r * m_ip
        wi = ip_r * m_oop
        po_raw, pi_raw, spr_v = net.forward_v16(
            g_in, f_o, f_i, eq_o, eq_i, oop_r, ip_r, wo, wi, combo_cards
        )
        umax = 1.0 + spr_v.squeeze(1)
        po_p, pi_p = project_conv_gamma_torch(po_raw, pi_raw, wo, wi, pm, umax, umax, hull_pts=None)
        pred_o_all.append(po_p)
        pred_i_all.append(pi_p)
        gt_o_all.append(oop_y)
        gt_i_all.append(ip_y)
        wo_all.append(wo / pm.clamp_min(1e-8).unsqueeze(-1))
        wi_all.append(wi / pm.clamp_min(1e-8).unsqueeze(-1))

    pred_o = torch.cat(pred_o_all, dim=0).cpu().numpy()
    pred_i = torch.cat(pred_i_all, dim=0).cpu().numpy()
    gt_o = torch.cat(gt_o_all, dim=0).cpu().numpy()
    gt_i = torch.cat(gt_i_all, dim=0).cpu().numpy()
    wo = torch.cat(wo_all, dim=0).cpu().numpy()
    wi = torch.cat(wi_all, dim=0).cpu().numpy()

    err_o = pred_o - gt_o
    err_i = pred_i - gt_i
    mae = 0.5 * (
        np.mean(np.sum(wo * np.abs(err_o), axis=1)) + np.mean(np.sum(wi * np.abs(err_i), axis=1))
    )
    print(f"\n=== EQR CALIBRATION AUDIT: {model_path.name} on {ds_path.name} (N={n}, MAE={mae:.5f} pot) ===")
    print(f"{'Archetype':<14} | {'OOP_Bias(mPot)':>14} {'IP_Bias(mPot)':>14} | {'OOP_MAE(mPot)':>13} {'IP_MAE(mPot)':>13}")
    print("-" * 78)
    masks = build_combo_archetypes()
    gate_ok = True
    for name, m in masks.items():
        wo_m = wo[:, m]
        wi_m = wi[:, m]
        bo_mp = 1000.0 * float(np.sum(wo_m * err_o[:, m]) / max(np.sum(wo_m), 1e-12))
        bi_mp = 1000.0 * float(np.sum(wi_m * err_i[:, m]) / max(np.sum(wi_m), 1e-12))
        mo_mp = 1000.0 * float(np.sum(wo_m * np.abs(err_o[:, m])) / max(np.sum(wo_m), 1e-12))
        mi_mp = 1000.0 * float(np.sum(wi_m * np.abs(err_i[:, m])) / max(np.sum(wi_m), 1e-12))
        print(f"{name:<14} | {bo_mp:+14.2f} {bi_mp:+14.2f} | {mo_mp:13.2f} {mi_mp:13.2f}")
        if name in ("22-77", "TT-AA"):
            if abs(bo_mp) >= 3.0 or abs(bi_mp) >= 3.0:
                gate_ok = False
    print(f"EQR CALIBRATION GATE (|bias(22-77)| < 3.0 & |bias(TT-AA)| < 3.0 mPot): {'PASS' if gate_ok else 'FAIL'}")
    return gate_ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--equity", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for mp in args.models:
        eval_model(mp, args.dataset, args.equity, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
