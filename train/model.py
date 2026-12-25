"""Pre-LayerNorm Residual MLP Value Network with `.pdrvn` binary export.

Architecture and `.pdrvn` serialization match `crates/pokedr-agent/src/value_net.rs`
byte-for-byte so models trained on Blackwell PRO 6000 load directly into Rust.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PDRVN_MAGIC = b"PDRVN001"
VNET_BOARD_DIM = 52
NUM_COMBOS = 1326
VNET_META_DIM = 5
VNET_IN_DIM = VNET_BOARD_DIM + NUM_COMBOS * 2 + VNET_META_DIM  # 2709
VNET_OUT_DIM = NUM_COMBOS * 2  # 2652


class ResBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm1(x)))
        h = self.fc2(self.norm2(h))
        return x + h


class PokedrValueNet(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 1024,
        num_blocks: int = 6,
        street_tag: int = 5,
    ) -> None:
        super().__init__()
        self.in_dim = VNET_IN_DIM
        self.hidden_dim = hidden_dim
        self.out_dim = VNET_OUT_DIM
        self.street_tag = street_tag

        self.in_proj = nn.Linear(VNET_IN_DIM, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.out_proj = nn.Linear(hidden_dim, VNET_OUT_DIM)

        # Initialize output bias near 0.5 pot for fast early convergence.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.constant_(self.out_proj.bias, 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_norm(self.in_proj(x)))
        for block in self.blocks:
            h = block(h)
        return self.out_proj(self.out_norm(h))

    @torch.no_grad()
    def export_pdrvn(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRVN_MAGIC)
            f.write(
                struct.pack(
                    "<5I",
                    self.in_dim,
                    self.hidden_dim,
                    self.out_dim,
                    len(self.blocks),
                    self.street_tag,
                )
            )
            _write_linear(f, self.in_proj)
            _write_ln(f, self.in_norm)
            for block in self.blocks:
                _write_ln(f, block.norm1)
                _write_linear(f, block.fc1)
                _write_ln(f, block.norm2)
                _write_linear(f, block.fc2)
            _write_ln(f, self.out_norm)
            _write_linear(f, self.out_proj)


def _write_f32_tensor(f, t: torch.Tensor) -> None:
    arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    f.write(arr.tobytes(order="C"))


def _write_linear(f, lin: nn.Linear) -> None:
    _write_f32_tensor(f, lin.weight)
    _write_f32_tensor(f, lin.bias)


def _write_ln(f, ln: nn.LayerNorm) -> None:
    _write_f32_tensor(f, ln.weight)
    _write_f32_tensor(f, ln.bias)


def compute_non_blocked_mass(
    oop_range: torch.Tensor,
    ip_range: torch.Tensor,
    combo_cards: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized exact O(1326) blocker mass computation on GPU.

    Returns `(m_ip_for_oop [B, 1326], m_oop_for_ip [B, 1326], pair_mass [B])`.
    """
    bsz = oop_range.shape[0]
    c0 = combo_cards[:, 0]  # [1326]
    c1 = combo_cards[:, 1]  # [1326]

    oop_card_sum = torch.zeros((bsz, 52), device=oop_range.device, dtype=oop_range.dtype)
    ip_card_sum = torch.zeros((bsz, 52), device=ip_range.device, dtype=ip_range.dtype)
    oop_card_sum.index_add_(1, c0, oop_range)
    oop_card_sum.index_add_(1, c1, oop_range)
    ip_card_sum.index_add_(1, c0, ip_range)
    ip_card_sum.index_add_(1, c1, ip_range)

    m_ip = (1.0 - ip_card_sum[:, c0] - ip_card_sum[:, c1] + ip_range).clamp_min(0.0)
    m_oop = (1.0 - oop_card_sum[:, c0] - oop_card_sum[:, c1] + oop_range).clamp_min(0.0)
    pair_mass = (oop_range * m_ip).sum(dim=1).clamp_min(1e-8)
    return m_ip, m_oop, pair_mass


def value_net_loss(
    pred: torch.Tensor,
    oop_range: torch.Tensor,
    ip_range: torch.Tensor,
    oop_target: torch.Tensor,
    ip_target: torch.Tensor,
    combo_cards: torch.Tensor,
    zero_sum_weight: float = 0.5,
    huber_delta: float = 0.25,
) -> Tuple[torch.Tensor, dict[str, float]]:
    """Reach-and-blocker-weighted Huber loss + structural zero-sum consistency penalty."""
    pred_oop = pred[:, :NUM_COMBOS]
    pred_ip = pred[:, NUM_COMBOS:]
    m_ip, m_oop, pair_mass = compute_non_blocked_mass(oop_range, ip_range, combo_cards)

    # Weight each combo proportionally to its actual EV contribution r_h * m_opp(h)
    w_oop = oop_range * m_ip
    w_ip = ip_range * m_oop
    # Add tiny uniform active-combo support so low-weight hands still learn accurate EVs.
    w_oop_eff = w_oop + 0.02 * (oop_range > 0).to(pred.dtype) * (m_ip / (oop_range > 0).sum(dim=1, keepdim=True).clamp_min(1))
    w_ip_eff = w_ip + 0.02 * (ip_range > 0).to(pred.dtype) * (m_oop / (ip_range > 0).sum(dim=1, keepdim=True).clamp_min(1))

    err_oop = F.huber_loss(pred_oop, oop_target, reduction="none", delta=huber_delta)
    err_ip = F.huber_loss(pred_ip, ip_target, reduction="none", delta=huber_delta)
    loss_oop = (err_oop * w_oop_eff).sum(dim=1) / w_oop_eff.sum(dim=1).clamp_min(1e-8)
    loss_ip = (err_ip * w_ip_eff).sum(dim=1) / w_ip_eff.sum(dim=1).clamp_min(1e-8)
    reg_loss = 0.5 * (loss_oop + loss_ip).mean()

    # Zero-sum consistency: sum(r_h * m_ip * pred_oop) + sum(r_v * m_oop * pred_ip) == pair_mass
    ev_oop = (w_oop * pred_oop).sum(dim=1)
    ev_ip = (w_ip * pred_ip).sum(dim=1)
    zs_err = ((ev_oop + ev_ip - pair_mass) / pair_mass)
    zs_loss = (zs_err ** 2).mean()

    total = reg_loss + zero_sum_weight * zs_loss

    with torch.no_grad():
        mae_oop = ((pred_oop - oop_target).abs() * w_oop).sum(dim=1) / pair_mass
        mae_ip = ((pred_ip - ip_target).abs() * w_ip).sum(dim=1) / pair_mass
        metrics = {
            "loss": float(total.item()),
            "mae_pot": float(0.5 * (mae_oop + mae_ip).mean().item()),
            "zs_abs": float(zs_err.abs().mean().item()),
        }
    return total, metrics
