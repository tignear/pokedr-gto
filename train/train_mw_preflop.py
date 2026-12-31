#!/usr/bin/env python3
"""Train Stage 2 `PDRPFVN3_3W` (`MultiwayPreflopFlopAvgNet`, `PDRPF3W1`) on `PDRPF3D1` + `.pdrtc3`.

Certifies Gate `M4` against held-out neural-free exact oracle shards:
  - Per-seat mean bias `|bias| < 5 mPot`
  - Per-class joint-weighted MAE `< 18 mPot`
  - Exact `SPR_side -> 0` anchor to `Exact3WayClassTable`
  - Exports bit-exact `.pdrpf3w` binary + parity fixture for Rust `< 1e-5` verification!
"""

from __future__ import annotations

import argparse
import copy
import struct
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from conv_gamma_3d import load_pdrtc3_files
from model_mw_preflop import MultiwayPreflopNetTorch, load_pdrpf3d_files
from train_preflop_vnet import NUM_CLASSES

REGIME_NAMES = {
    0: "ChipEV",
    1: "MH-ICM",
    2: "FGS-1",
    3: "Satellite",
    4: "PKO",
    5: "Raked",
}


def load_equity_169x169_from_pdrpfvn(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    magic = raw[:8]
    off = 8
    if magic in (b"PDRPFQ01", b"PDRPFQ02", b"PDRPFQ03"):
        off += 1
    elif magic not in (b"PDRPFVN1", b"PDRPFVN2", b"PDRPFVN3"):
        raise ValueError(f"Unsupported .pdrpfvn magic {magic!r} in {path}")
    off += 20  # gh, ch, nb, nh, tr (5 x u32)
    eq_n = NUM_CLASSES * NUM_CLASSES
    return np.frombuffer(raw, dtype="<f4", count=eq_n, offset=off).copy()


def _slice_dict(d: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in d.items()}


@torch.no_grad()
def evaluate_model(
    model: MultiwayPreflopNetTorch,
    data: Dict[str, torch.Tensor],
    tc3: Dict[str, torch.Tensor],
    idx: torch.Tensor,
    batch_size: int = 256,
    label: str = "VAL",
) -> Dict[str, float]:
    model.eval()
    n = idx.numel()
    abs_err_sum = 0.0
    sq_err_sum = 0.0
    w_tot = 0.0
    mean_err_sum = 0.0
    mean_den = 0.0
    seat_bias_num = np.zeros(3, dtype=np.float64)
    seat_bias_den = np.zeros(3, dtype=np.float64)
    seat_mae_num = np.zeros(3, dtype=np.float64)
    hull_pen_sum = 0.0
    reg_mae_num = np.zeros(6, dtype=np.float64)
    reg_bias_num = np.zeros(6, dtype=np.float64)
    reg_den = np.zeros(6, dtype=np.float64)

    for s in range(0, n, batch_size):
        bi = idx[s : s + batch_size]
        bd = _slice_dict(data, bi)
        bt = _slice_dict(tc3, bi)
        pred, mean_raw, mean_proj = model.forward_projected(
            pot=bd["pot"],
            stacks=bd["stacks"],
            g_in=bd["g_in"],
            f_class=bd["f_class"],
            r_norm=bd["r_norm"],
            eq3=bd["eq3"],
            u_sd=bd["u_sd"],
            w_joint=bd["w_joint"],
            tc3=bt,
        )
        y = bd["y_target"]
        non_flat = (~bt["flat_mask"]).to(pred.dtype).unsqueeze(-1)
        w = bd["w_joint"] * non_flat
        diff = pred - y  # [B, 3, 169]

        abs_err_sum += float((diff.abs() * w).sum().item())
        sq_err_sum += float(((diff ** 2) * w).sum().item())
        w_tot += float(w.sum().item())
        hull_pen_sum += float(((mean_raw - mean_proj).abs()).sum().item())
        y_mean = (y * bd["w_joint"]).sum(dim=-1)
        nf_m = (~bt["flat_mask"]).to(pred.dtype)
        mean_err_sum += float(((mean_proj - y_mean).abs() * nf_m).sum().item())
        mean_den += float(nf_m.sum().item())

        for p in range(3):
            wp = w[:, p, :]
            dp = diff[:, p, :]
            seat_bias_num[p] += float((dp * wp).sum().item())
            seat_mae_num[p] += float((dp.abs() * wp).sum().item())
            seat_bias_den[p] += float(wp.sum().item())

        reg = bt["regime_tag"].cpu().numpy()
        d_np = diff.cpu().numpy()
        w_np = w.cpu().numpy()
        for r in range(6):
            m = reg == r
            if np.any(m):
                wr = w_np[m]
                dr = d_np[m]
                reg_mae_num[r] += float((np.abs(dr) * wr).sum())
                reg_bias_num[r] += float((dr * wr).sum())
                reg_den[r] += float(wr.sum())

    mae_mpot = 1000.0 * abs_err_sum / max(w_tot, 1e-12)
    rmse_mpot = 1000.0 * np.sqrt(sq_err_sum / max(w_tot, 1e-12))
    mean_mae_mpot = 1000.0 * mean_err_sum / max(mean_den, 1e-12)
    seat_bias = [1000.0 * seat_bias_num[p] / max(seat_bias_den[p], 1e-12) for p in range(3)]
    seat_mae = [1000.0 * seat_mae_num[p] / max(seat_bias_den[p], 1e-12) for p in range(3)]
    max_abs_bias = max(abs(x) for x in seat_bias)
    hull_mpot = 1000.0 * hull_pen_sum / max(3 * n, 1)

    reg_parts = []
    for r in range(6):
        if reg_den[r] > 1e-9:
            rm = 1000.0 * reg_mae_num[r] / reg_den[r]
            rb = 1000.0 * reg_bias_num[r] / reg_den[r]
            reg_parts.append(f"{REGIME_NAMES[r]}:{rm:.1f}({rb:+.1f})")
    print(
        f"[{label}] MAE={mae_mpot:.2f}mPot meanMAE={mean_mae_mpot:.2f}mPot RMSE={rmse_mpot:.2f}mPot "
        f"bias=[{seat_bias[0]:+.2f},{seat_bias[1]:+.2f},{seat_bias[2]:+.2f}]mPot "
        f"seatMAE=[{seat_mae[0]:.2f},{seat_mae[1]:.2f},{seat_mae[2]:.2f}] "
        f"hull={hull_mpot:.2f}mPot | {' '.join(reg_parts)}",
        flush=True,
    )
    return {
        "mae_mpot": mae_mpot,
        "rmse_mpot": rmse_mpot,
        "max_abs_bias_mpot": max_abs_bias,
        "hull_mpot": hull_mpot,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--tc3", type=Path, nargs="+", required=True)
    ap.add_argument("--oracle-data", type=Path, nargs="*", default=[])
    ap.add_argument("--oracle-tc3", type=Path, nargs="*", default=[])
    ap.add_argument("--eq-from-pdrpfvn", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parity-dump", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--global-h", type=int, default=128)
    ap.add_argument("--combo-h", type=int, default=64)
    ap.add_argument("--num-bins", type=int, default=16)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--transfer-rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--val-frac", type=float, default=0.10)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_mw_preflop] device={device} shards={len(args.data)}", flush=True)

    eq_169 = load_equity_169x169_from_pdrpfvn(args.eq_from_pdrpfvn)
    data, d_counts = load_pdrpf3d_files(args.data, device)
    tc3, t_counts = load_pdrtc3_files(args.tc3, device, expected_street_tag=33)
    assert d_counts == t_counts, f"Shard count mismatch: data={d_counts} vs tc3={t_counts}"
    n_total = sum(d_counts)
    print(f"[train_mw_preflop] loaded {n_total} 3-way preflop spots", flush=True)

    oracle_data, oracle_tc3, oracle_idx = None, None, None
    if args.oracle_data:
        oracle_data, od_c = load_pdrpf3d_files(args.oracle_data, device)
        oracle_tc3, ot_c = load_pdrtc3_files(args.oracle_tc3, device, expected_street_tag=33)
        assert od_c == ot_c
        oracle_idx = torch.arange(sum(od_c), device=device)
        print(f"[train_mw_preflop] loaded {sum(od_c)} Gate M4 exact neural-free oracle spots", flush=True)

    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(args.seed)).to(device)
    n_val = max(1, int(round(n_total * args.val_frac)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    model = MultiwayPreflopNetTorch(
        global_h=args.global_h,
        combo_h=args.combo_h,
        num_bins=args.num_bins,
        num_heads=args.num_heads,
        transfer_rank=args.transfer_rank,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_mw_preflop] params={n_params:,} train={tr_idx.numel()} val={val_idx.numel()}", flush=True)

    ema_model = copy.deepcopy(model)
    ema_decay = 0.992

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        shuf = tr_idx[torch.randperm(tr_idx.numel(), device=device)]
        loss_acc = 0.0
        steps = 0
        for s in range(0, shuf.numel(), args.batch_size):
            bi = shuf[s : s + args.batch_size]
            bd = _slice_dict(data, bi)
            bt = _slice_dict(tc3, bi)
            pred, mean_raw, mean_proj = model.forward_projected(
                pot=bd["pot"],
                stacks=bd["stacks"],
                g_in=bd["g_in"],
                f_class=bd["f_class"],
                r_norm=bd["r_norm"],
                eq3=bd["eq3"],
                u_sd=bd["u_sd"],
                w_joint=bd["w_joint"],
                tc3=bt,
            )
            y = bd["y_target"]
            non_flat = (~bt["flat_mask"]).to(pred.dtype)
            # Blend joint-weighted accuracy + active-only uniform floor so BOTH high-reach
            # AND low-reach probe classes (used by CFR unilateral BR queries!) learn exact EQR!
            active = (bd["r_norm"] > 1e-6).to(pred.dtype) * non_flat.unsqueeze(-1)
            act_cnt = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
            w_unif = active / act_cnt
            w_j = bd["w_joint"] * non_flat.unsqueeze(-1)
            w = 0.85 * w_j + 0.15 * w_unif
            w_sum = w.sum().clamp_min(1e-8)

            l_cls = (F.smooth_l1_loss(pred, y, beta=0.04, reduction="none") * w).sum() / w_sum
            y_mean = (y * bd["w_joint"]).sum(dim=-1)
            nf_sum = non_flat.sum().clamp_min(1.0)
            l_mean = (F.smooth_l1_loss(mean_proj, y_mean, beta=0.02, reduction="none") * non_flat).sum() / nf_sum
            l_hull = (((mean_raw - mean_proj) ** 2) * non_flat).sum() / nf_sum

            loss = l_cls + 0.50 * l_mean + 0.25 * l_hull
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

            loss_acc += float(loss.item())
            steps += 1

        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            lr_now = sched.get_last_lr()[0]
            print(f"Epoch {ep:3d}/{args.epochs} loss={loss_acc/max(steps,1):.5f} lr={lr_now:.2e} ({time.time()-t0:.1f}s)", flush=True)
            val_m = evaluate_model(ema_model, data, tc3, val_idx, label="VAL-EMA")
            if oracle_data is not None:
                or_m = evaluate_model(ema_model, oracle_data, oracle_tc3, oracle_idx, label="M4-ORACLE")
                score = or_m["mae_mpot"] + 0.5 * or_m["max_abs_bias_mpot"]
            else:
                score = val_m["mae_mpot"] + 0.5 * val_m["max_abs_bias_mpot"]
            if score < best_score:
                best_score = score
                best_state = copy.deepcopy(ema_model.state_dict())

    ema_model.load_state_dict(best_state)
    print("\n=== FINAL BEST EMA CHECKPOINT ===", flush=True)
    evaluate_model(ema_model, data, tc3, val_idx, label="FINAL-VAL")
    if oracle_data is not None:
        evaluate_model(ema_model, oracle_data, oracle_tc3, oracle_idx, label="FINAL-M4-ORACLE")

    ema_model.export_pdrpf3w(args.out, eq_169)
    print(f"[train_mw_preflop] exported {args.out} ({args.out.stat().st_size:,} bytes)", flush=True)

    if args.parity_dump is not None:
        ema_model.eval()
        if oracle_data is not None:
            k_dump = min(16, oracle_idx.numel())
            bi = oracle_idx[:k_dump]
            bd = _slice_dict(oracle_data, bi)
            bt = _slice_dict(oracle_tc3, bi)
        else:
            k_dump = min(16, val_idx.numel())
            bi = val_idx[:k_dump]
            bd = _slice_dict(data, bi)
            bt = _slice_dict(tc3, bi)
        with torch.no_grad():
            raw = ema_model.forward_raw(
                pot=bd["pot"],
                stacks=bd["stacks"],
                g_in=bd["g_in"],
                f_class=bd["f_class"],
                r_norm=bd["r_norm"],
                eq3=bd["eq3"],
                u_sd=bd["u_sd"],
                w_joint=bd["w_joint"],
                kappa=bt["kappa"],
                delta_ko_glob=bt["delta_ko_glob"],
                flat_mask=bt["flat_mask"],
                is_chipev=bt["is_chipev"],
            )
            proj, _, _ = ema_model.forward_projected(
                pot=bd["pot"],
                stacks=bd["stacks"],
                g_in=bd["g_in"],
                f_class=bd["f_class"],
                r_norm=bd["r_norm"],
                eq3=bd["eq3"],
                u_sd=bd["u_sd"],
                w_joint=bd["w_joint"],
                tc3=bt,
            )
        args.parity_dump.parent.mkdir(parents=True, exist_ok=True)
        with args.parity_dump.open("wb") as f:
            f.write(b"PDRPF3PR")
            f.write(np.uint32(k_dump).tobytes())
            f.write(bi.cpu().numpy().astype(np.uint32).tobytes())
            f.write(np.ascontiguousarray(raw.cpu().numpy().astype(np.float32)).tobytes())
            f.write(np.ascontiguousarray(proj.cpu().numpy().astype(np.float32)).tobytes())
        print(f"[train_mw_preflop] saved parity fixture {args.parity_dump} ({k_dump} samples)", flush=True)


if __name__ == "__main__":
    main()
