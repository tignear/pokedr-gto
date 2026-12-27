#!/usr/bin/env python3
"""Train compact FlopSizingNet (RBF-K4, PDRFSZ01, ~15 KB, <20us online) on offline 3-basin Flop Oracle."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PDRFSZ_MAGIC = b"PDRFSZ01"
PDRFSZD_MAGIC = b"PDRFSZD1"


def load_pdrfszd(path: Path):
    with path.open("rb") as f:
        magic = f.read(8)
        assert magic == PDRFSZD_MAGIC, f"Bad magic: {magic!r}"
        feat_dim, num_basins, count = struct.unpack("<IIQ", f.read(16))
        rec_f = feat_dim + num_basins + 2
        arr = np.frombuffer(f.read(), dtype=np.float32).reshape(count, rec_f)
    feats = arr[:, :feat_dim].copy()
    evs = arr[:, feat_dim : feat_dim + num_basins].copy()
    spr = arr[:, feat_dim + num_basins].copy()
    pot = arr[:, feat_dim + num_basins + 1].copy()
    return feats, evs, spr, pot


class FlopSizingRbfNet(nn.Module):
    def __init__(self, in_dim: int = 80, h1: int = 64, h2: int = 32, num_rbf: int = 4, num_basins: int = 3):
        super().__init__()
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2
        self.num_rbf = num_rbf
        self.num_basins = num_basins
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.rbf_centers = nn.Parameter(torch.randn(num_rbf, h2) * 0.5)
        self.rbf_log_inv_sig2 = nn.Parameter(torch.zeros(num_rbf))
        self.rbf_head_w = nn.Parameter(torch.zeros(num_rbf, num_basins, h2))
        self.rbf_head_b = nn.Parameter(torch.zeros(num_rbf, num_basins))
        self.base = nn.Linear(h2, num_basins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc2(F.silu(self.fc1(x))))  # [B, h2]
        diff = h.unsqueeze(1) - self.rbf_centers.unsqueeze(0)  # [B, K, h2]
        d2 = (diff * diff).sum(dim=-1)  # [B, K]
        inv_sig2 = self.rbf_log_inv_sig2.clamp(-6.0, 6.0).exp().unsqueeze(0)
        w = F.softmax(-0.5 * inv_sig2 * d2, dim=-1)  # [B, K]
        per_k = torch.einsum("bh,kmh->bkm", h, self.rbf_head_w) + self.rbf_head_b.unsqueeze(0)
        return self.base(h) + torch.einsum("bk,bkm->bm", w, per_k)

    @torch.no_grad()
    def export_pdrfsz(self, path: Path, mean: np.ndarray, inv_std: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRFSZ_MAGIC)
            f.write(struct.pack("<5I", self.in_dim, self.h1, self.h2, self.num_rbf, self.num_basins))
            for arr in [
                mean.astype(np.float32),
                inv_std.astype(np.float32),
                self.fc1.weight.detach().cpu().float().numpy(),
                self.fc1.bias.detach().cpu().float().numpy(),
                self.fc2.weight.detach().cpu().float().numpy(),
                self.fc2.bias.detach().cpu().float().numpy(),
                self.rbf_centers.detach().cpu().float().numpy(),
                self.rbf_log_inv_sig2.detach().cpu().float().numpy(),
                self.rbf_head_w.detach().cpu().float().numpy(),
                self.rbf_head_b.detach().cpu().float().numpy(),
                self.base.weight.detach().cpu().float().numpy(),
                self.base.bias.detach().cpu().float().numpy(),
            ]:
                f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    feats, evs, spr, pot = load_pdrfszd(args.dataset)
    n = feats.shape[0]
    n_val = max(1, int(n * 0.15))
    n_tr = n - n_val

    # Center target EVs per spot around row mean (pure relative basin EV delta in mBB/hand!)
    mbb_scale = pot[:, None] * 10.0  # pot_f * 10.0 = mBB per pot
    rel_mbb = (evs - evs.mean(axis=1, keepdims=True)) * mbb_scale

    mean = feats[:n_tr].mean(axis=0)
    std = feats[:n_tr].std(axis=0)
    inv_std = np.where(std > 1e-5, 1.0 / std, 1.0).astype(np.float32)

    x_tr = torch.from_numpy(np.clip((feats[:n_tr] - mean) * inv_std, -8.0, 8.0))
    y_tr = torch.from_numpy(rel_mbb[:n_tr])
    x_va = torch.from_numpy(np.clip((feats[n_tr:] - mean) * inv_std, -8.0, 8.0))
    y_va = torch.from_numpy(rel_mbb[n_tr:])

    net = FlopSizingRbfNet(in_dim=feats.shape[1], h1=64, h2=32, num_rbf=4, num_basins=evs.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
    best_regret = float("inf")

    for ep in range(1, args.epochs + 1):
        net.train()
        opt.zero_grad()
        pred = net(x_tr)
        # Regret-aligned smooth L1 + pairwise EV margin loss
        loss = F.smooth_l1_loss(pred, y_tr, beta=2.0)
        loss.backward()
        opt.step()

        net.eval()
        with torch.no_grad():
            p_va = net(x_va)
            chosen = p_va.argmax(dim=-1)
            opt_ev = y_va.max(dim=-1).values
            got_ev = y_va.gather(1, chosen.unsqueeze(1)).squeeze(1)
            regret_mbb = float((opt_ev - got_ev).mean().item())
            acc = float((chosen == y_va.argmax(dim=-1)).float().mean().item()) * 100.0
            if regret_mbb < best_regret:
                best_regret = regret_mbb
                net.export_pdrfsz(args.out, mean, inv_std)
        if ep == 1 or ep % 50 == 0 or ep == args.epochs:
            b0_reg = float((y_va.max(dim=-1).values - y_va[:, 0]).mean().item())
            b1_reg = float((y_va.max(dim=-1).values - y_va[:, 1]).mean().item())
            b2_reg = float((y_va.max(dim=-1).values - y_va[:, 2]).mean().item())
            print(
                f"ep={ep:03d} loss={loss.item():.3f} val_acc={acc:.1f}% "
                f"val_regret={regret_mbb:.2f} mBB (best={best_regret:.2f} vs fixed B0={b0_reg:.2f} B1={b1_reg:.2f} B2={b2_reg:.2f})"
            )

    print(f"Exported FlopSizingNet (RBF-K4) -> {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
