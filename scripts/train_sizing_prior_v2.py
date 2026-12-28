#!/usr/bin/env python3
"""Phase 3B v2: Train Topology-Conditioned Monotone-Gap Sizing-Prior MLP (PDRSPD01 -> PDRSP002).

Eliminates v1's shared-`xi_b1` mean-collapse interference across `k=1`, `k=2`, and `k=3`:
  - `out[0..4]`: k logits (`0, 1, 2, 3`) with label smoothing `0.08` + dropout `0.15`
  - `out[4]`: All-In inclusion logit
  - `out[5]`: dedicated `k=1` sizing `xi_1^{(1)}` (ONLY trained on `k==1`)
  - `out[6..8]`: dedicated `k=2` monotone-gap `(xi_1^{(2)}, raw_gap_2)` -> `xi_2 = xi_1 + 0.15 + softplus(raw_gap_2)`
  - `out[8..11]`: dedicated `k=3` monotone-gap `(xi_1^{(3)}, raw_gap_3a, raw_gap_3b)`
  - `out[11]`: Hero primary raise `xi_r1`
  - `out[12]`: Villain small-bet counter-raise logit
  - `out[13]`: reserved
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
PDRSP2_MAGIC = b"PDRSP002"
OUT_DIM = 14


def load_pdrspd(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    if raw[:8] != PDRSPD_MAGIC:
        raise ValueError(f"bad magic {raw[:8]!r}")
    n_rec, feat_dim, out_dim = struct.unpack_from("<III", raw, 8)
    stride = feat_dim + 2 * out_dim
    arr = np.frombuffer(raw, dtype="<f4", offset=20).reshape(n_rec, stride)
    return arr[:, :feat_dim].copy(), arr[:, feat_dim : feat_dim + out_dim].copy(), arr[:, feat_dim + out_dim :].copy()


class SizingPriorV2MLP(nn.Module):
    def __init__(self, in_dim: int, h1: int, h2: int, h3: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, h3)
        self.head = nn.Linear(h3, OUT_DIM)
        self.drop = nn.Dropout(dropout)
        self.h1 = h1
        self.h2 = h2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z1 = self.drop(F.silu(self.fc1(x)))
        z2 = self.drop(F.silu(self.fc2(z1)))
        if self.h2 == self.h1:
            z2 = z2 + z1
        z3 = F.silu(self.fc3(z2))
        return self.head(z3)


def compute_loss_v2(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:
    k_cls = target[:, 0].long().clamp(0, 3)
    loss_k = F.cross_entropy(pred[:, 0:4], k_cls, label_smoothing=0.08)
    loss_ai = F.binary_cross_entropy_with_logits(pred[:, 4], target[:, 1])

    # Dedicated topology-specific sizing losses (ZERO k=1/k=2/k=3 interference!)
    m1 = (k_cls == 1).float() * mask[:, 2]
    e1 = F.huber_loss(pred[:, 5], target[:, 2], reduction="none", delta=0.15)
    loss_b1 = (e1 * m1).sum() / m1.sum().clamp_min(1.0)

    m2 = (k_cls == 2).float() * mask[:, 2] * mask[:, 3]
    p2_x1 = pred[:, 6]
    p2_x2 = p2_x1 + 0.15 + F.softplus(pred[:, 7])
    e2 = F.huber_loss(p2_x1, target[:, 2], reduction="none", delta=0.15) + F.huber_loss(
        p2_x2, target[:, 3], reduction="none", delta=0.15
    )
    loss_b2 = (e2 * m2).sum() / (2.0 * m2.sum()).clamp_min(1.0)

    m3 = (k_cls == 3).float() * mask[:, 2] * mask[:, 3] * mask[:, 4]
    p3_x1 = pred[:, 8]
    p3_x2 = p3_x1 + 0.15 + F.softplus(pred[:, 9])
    p3_x3 = p3_x2 + 0.15 + F.softplus(pred[:, 10])
    e3 = (
        F.huber_loss(p3_x1, target[:, 2], reduction="none", delta=0.15)
        + F.huber_loss(p3_x2, target[:, 3], reduction="none", delta=0.15)
        + F.huber_loss(p3_x3, target[:, 4], reduction="none", delta=0.15)
    )
    loss_b3 = (e3 * m3).sum() / (3.0 * m3.sum()).clamp_min(1.0)

    r_m = mask[:, 5]
    loss_r = (F.huber_loss(pred[:, 11], target[:, 5], reduction="none", delta=0.15) * r_m).sum() / r_m.sum().clamp_min(1.0)
    loss_vc = F.binary_cross_entropy_with_logits(pred[:, 12], target[:, 6])

    total = loss_k + 0.6 * loss_ai + 3.5 * (loss_b1 + loss_b2 + loss_b3) + 2.0 * loss_r + 0.5 * loss_vc

    # Compute true per-topology MAE
    mae_num = (
        ((pred[:, 5] - target[:, 2]).abs() * m1).sum()
        + (((p2_x1 - target[:, 2]).abs() + (p2_x2 - target[:, 3]).abs()) * m2).sum()
        + (((p3_x1 - target[:, 2]).abs() + (p3_x2 - target[:, 3]).abs() + (p3_x3 - target[:, 4]).abs()) * m3).sum()
    )
    mae_den = (m1.sum() + 2.0 * m2.sum() + 3.0 * m3.sum()).clamp_min(1.0)
    return total, {
        "loss": float(total.item()),
        "k_acc": float((pred[:, 0:4].argmax(dim=-1) == k_cls).float().mean().item()),
        "ai_acc": float(((torch.sigmoid(pred[:, 4]) > 0.5).float() == target[:, 1]).float().mean().item()),
        "xi_mae": float((mae_num / mae_den).item()),
        "r_mae": float((((pred[:, 11] - target[:, 5]).abs() * r_m).sum() / r_m.sum().clamp_min(1.0)).item()),
    }


def export_pdrsp2(model: SizingPriorV2MLP, mean: np.ndarray, inv_std: np.ndarray, out_path: Path) -> None:
    in_dim = model.fc1.in_features
    h1, h2, h3 = model.fc1.out_features, model.fc2.out_features, model.fc3.out_features
    with out_path.open("wb") as f:
        f.write(PDRSP2_MAGIC)
        f.write(struct.pack("<IIIII", in_dim, h1, h2, h3, OUT_DIM))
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
    ap = argparse.ArgumentParser(description="Train Phase 3B v2 Topology-Conditioned Monotone-Gap Sizing-Prior")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--h1", type=int, default=128)
    ap.add_argument("--h2", type=int, default=128)
    ap.add_argument("--h3", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    feat, target, mask = load_pdrspd(args.data)
    n, feat_dim = feat.shape
    n_pairs = n // 2
    perm = np.random.permutation(n_pairs)
    n_val = max(1, int(round(0.15 * n_pairs)))
    val_idx = np.concatenate([2 * perm[:n_val], 2 * perm[:n_val] + 1])
    tr_idx = np.concatenate([2 * perm[n_val:], 2 * perm[n_val:] + 1])

    mean = feat[tr_idx].mean(axis=0).astype(np.float32)
    std = feat[tr_idx].std(axis=0).astype(np.float32)
    inv_std = np.where(std > 1e-5, 1.0 / np.maximum(std, 1e-5), 1.0).astype(np.float32)

    x_tr = torch.from_numpy(np.clip((feat[tr_idx] - mean) * inv_std, -8.0, 8.0)).to(dev)
    y_tr = torch.from_numpy(target[tr_idx]).to(dev)
    m_tr = torch.from_numpy(mask[tr_idx]).to(dev)
    x_va = torch.from_numpy(np.clip((feat[val_idx] - mean) * inv_std, -8.0, 8.0)).to(dev)
    y_va = torch.from_numpy(target[val_idx]).to(dev)
    m_va = torch.from_numpy(mask[val_idx]).to(dev)

    model = SizingPriorV2MLP(feat_dim, args.h1, args.h2, args.h3, args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(tr_idx), device=dev)
        for i in range(0, len(tr_idx), args.batch_size):
            idx = order[i : i + args.batch_size]
            opt.zero_grad()
            loss, _ = compute_loss_v2(model(x_tr[idx]), y_tr[idx], m_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl, vm = compute_loss_v2(model(x_va), y_va, m_va)
        if vl.item() < best_val:
            best_val = vl.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            print(
                f"  [v2] ep={ep:3d} val_loss={vm['loss']:.4f} "
                f"k_acc={100*vm['k_acc']:5.1f}% ai_acc={100*vm['ai_acc']:5.1f}% "
                f"xi_mae={vm['xi_mae']:.4f} r_mae={vm['r_mae']:.4f}"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp = model(x_va)
        for st_name, st_val in [("Flop", 0.0), ("Turn", 1.0)]:
            sel = (y_va[:, 7] - st_val).abs() < 0.5
            if sel.any():
                _, sm = compute_loss_v2(vp[sel], y_va[sel], m_va[sel])
                print(
                    f"  [VAL v2 {st_name}] n={int(sel.sum())} k_acc={100*sm['k_acc']:5.1f}% "
                    f"ai_acc={100*sm['ai_acc']:5.1f}% xi_mae={sm['xi_mae']:.4f} r_mae={sm['r_mae']:.4f}"
                )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_pdrsp2(model, mean, inv_std, args.out)
    print(f"Exported PDRSP002 ({args.out.stat().st_size} bytes) -> {args.out}")


if __name__ == "__main__":
    main()
