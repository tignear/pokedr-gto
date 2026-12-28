#!/usr/bin/env python3
"""Phase 3B: Train Mode C Distilled ACM-DO Continuous Sizing-Prior MLP (PDRSPD01 -> PDRSP001).

Trains a compact Residual SiLU MLP (`84 -> 128 -> 128 -> 64 -> 10`, ~34K params) distilling
verified Mode B `ACM-DO` Flop (`plan_flop_game_tree_v2`) and Turn (`plan_turn_game_tree`)
game plans into `< 0.05 ms` pure-Rust Pass-1 inference.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PDRSPD_MAGIC = b"PDRSPD01"
PDRSP_MAGIC = b"PDRSP001"


def load_pdrspd(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    if raw[:8] != PDRSPD_MAGIC:
        raise ValueError(f"bad magic {raw[:8]!r}, expected {PDRSPD_MAGIC!r}")
    n_rec, feat_dim, out_dim = struct.unpack_from("<III", raw, 8)
    stride = feat_dim + 2 * out_dim
    arr = np.frombuffer(raw, dtype="<f4", offset=20).reshape(n_rec, stride)
    feat = arr[:, :feat_dim].copy()
    target = arr[:, feat_dim : feat_dim + out_dim].copy()
    mask = arr[:, feat_dim + out_dim :].copy()
    return feat, target, mask


class AcmSizingPriorMLP(nn.Module):
    def __init__(self, in_dim: int, h1: int, h2: int, h3: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, h3)
        self.head = nn.Linear(h3, out_dim)
        self.h1 = h1
        self.h2 = h2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z1 = F.silu(self.fc1(x))
        z2 = F.silu(self.fc2(z1))
        if self.h2 == self.h1:
            z2 = z2 + z1
        z3 = F.silu(self.fc3(z2))
        return self.head(z3)


def compute_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:
    # 1. Bet count CE loss (`target[:, 0]` in {0, 1, 2, 3})
    k_cls = target[:, 0].long().clamp(0, 3)
    loss_k = F.cross_entropy(pred[:, 0:4], k_cls)

    # 2. All-In inclusion BCE loss (`target[:, 1]`)
    loss_ai = F.binary_cross_entropy_with_logits(pred[:, 4], target[:, 1])

    # 3. Continuous log-sizing Huber loss (`xi_b1, xi_b2, xi_b3` = pred[:, 5:8] vs target[:, 2:5])
    bet_m = mask[:, 2:5]
    bet_err = F.huber_loss(pred[:, 5:8], target[:, 2:5], reduction="none", delta=0.15)
    loss_bet = (bet_err * bet_m).sum() / bet_m.sum().clamp_min(1.0)

    # 4. Continuous Hero raise log-sizing Huber loss (`xi_r1` = pred[:, 8] vs target[:, 5])
    r_m = mask[:, 5]
    r_err = F.huber_loss(pred[:, 8], target[:, 5], reduction="none", delta=0.15)
    loss_r = (r_err * r_m).sum() / r_m.sum().clamp_min(1.0)

    # 5. Villain small-bet counter-raise BCE loss (`target[:, 6]`)
    loss_vc = F.binary_cross_entropy_with_logits(pred[:, 9], target[:, 6])

    total = loss_k + 0.6 * loss_ai + 4.0 * loss_bet + 2.0 * loss_r + 0.5 * loss_vc
    metrics = {
        "loss": float(total.item()),
        "k_acc": float((pred[:, 0:4].argmax(dim=-1) == k_cls).float().mean().item()),
        "ai_acc": float(((torch.sigmoid(pred[:, 4]) > 0.5).float() == target[:, 1]).float().mean().item()),
        "xi_mae": float(((pred[:, 5:8] - target[:, 2:5]).abs() * bet_m).sum().item() / bet_m.sum().clamp_min(1.0).item()),
        "r_mae": float(((pred[:, 8] - target[:, 5]).abs() * r_m).sum().item() / r_m.sum().clamp_min(1.0).item()),
    }
    return total, metrics


def export_pdrsp(
    model: AcmSizingPriorMLP,
    mean: np.ndarray,
    inv_std: np.ndarray,
    out_path: Path,
) -> None:
    in_dim = model.fc1.in_features
    h1 = model.fc1.out_features
    h2 = model.fc2.out_features
    h3 = model.fc3.out_features
    out_dim = model.head.out_features
    with out_path.open("wb") as f:
        f.write(PDRSP_MAGIC)
        f.write(struct.pack("<IIIII", in_dim, h1, h2, h3, out_dim))
        for arr in [
            mean,
            inv_std,
            model.fc1.weight.detach().cpu().numpy().ravel(),
            model.fc1.bias.detach().cpu().numpy().ravel(),
            model.fc2.weight.detach().cpu().numpy().ravel(),
            model.fc2.bias.detach().cpu().numpy().ravel(),
            model.fc3.weight.detach().cpu().numpy().ravel(),
            model.fc3.bias.detach().cpu().numpy().ravel(),
            model.head.weight.detach().cpu().numpy().ravel(),
            model.head.bias.detach().cpu().numpy().ravel(),
        ]:
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Phase 3B Mode C ACM-DO Sizing-Prior MLP")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--h1", type=int, default=128)
    ap.add_argument("--h2", type=int, default=128)
    ap.add_argument("--h3", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    print(f"Using device: {dev}")

    feat, target, mask = load_pdrspd(args.data)
    n, feat_dim = feat.shape
    out_dim = target.shape[1]
    print(f"Loaded {n} records (feat_dim={feat_dim}, out_dim={out_dim}) from {args.data}")

    # Split 85/15 by spot pairs (consecutive OOP/IP pairs stay in same split -> zero leakage!)
    n_pairs = n // 2
    perm_pairs = np.random.permutation(n_pairs)
    n_val_pairs = max(1, int(round(0.15 * n_pairs)))
    val_idx = np.concatenate([2 * perm_pairs[:n_val_pairs], 2 * perm_pairs[:n_val_pairs] + 1])
    tr_idx = np.concatenate([2 * perm_pairs[n_val_pairs:], 2 * perm_pairs[n_val_pairs:] + 1])

    mean = feat[tr_idx].mean(axis=0).astype(np.float32)
    std = feat[tr_idx].std(axis=0).astype(np.float32)
    inv_std = np.where(std > 1e-5, 1.0 / std, 1.0).astype(np.float32)

    x_tr = torch.from_numpy(np.clip((feat[tr_idx] - mean) * inv_std, -8.0, 8.0)).to(dev)
    y_tr = torch.from_numpy(target[tr_idx]).to(dev)
    m_tr = torch.from_numpy(mask[tr_idx]).to(dev)

    x_va = torch.from_numpy(np.clip((feat[val_idx] - mean) * inv_std, -8.0, 8.0)).to(dev)
    y_va = torch.from_numpy(target[val_idx]).to(dev)
    m_va = torch.from_numpy(mask[val_idx]).to(dev)

    model = AcmSizingPriorMLP(feat_dim, args.h1, args.h2, args.h3, out_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
    n_tr = len(tr_idx)
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_tr, device=dev)
        for i in range(0, n_tr, args.batch_size):
            idx = order[i : i + args.batch_size]
            opt.zero_grad()
            pred = model(x_tr[idx])
            loss, _ = compute_loss(pred, y_tr[idx], m_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(x_va)
            va_loss, va_m = compute_loss(va_pred, y_va, m_va)
        if va_loss.item() < best_val:
            best_val = va_loss.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            print(
                f"  ep={ep:3d} val_loss={va_m['loss']:.4f} "
                f"k_acc={100*va_m['k_acc']:5.1f}% ai_acc={100*va_m['ai_acc']:5.1f}% "
                f"xi_mae={va_m['xi_mae']:.4f} r_mae={va_m['r_mae']:.4f}"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_pred = model(x_va)
        for st_name, st_val in [("Flop", 0.0), ("Turn", 1.0)]:
            sel = (y_va[:, 7] - st_val).abs() < 0.5
            if sel.any():
                _, sm = compute_loss(va_pred[sel], y_va[sel], m_va[sel])
                print(
                    f"  [VAL {st_name}] n={int(sel.sum())} k_acc={100*sm['k_acc']:5.1f}% "
                    f"ai_acc={100*sm['ai_acc']:5.1f}% xi_mae={sm['xi_mae']:.4f} "
                    f"r_mae={sm['r_mae']:.4f}"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_pdrsp(model, mean, inv_std, args.out)
    print(f"Exported PDRSP001 ({args.out.stat().st_size} bytes) -> {args.out}")


if __name__ == "__main__":
    main()
