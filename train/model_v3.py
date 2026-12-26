"""Next-Gen Two-Round Cross-Range DeepSet Equity+Blocker-Residual DEVN (`PDRVN003`).

Matches `TwoRoundDeepSetValueNetModel` in `crates/pokedr-agent/src/value_net.rs` byte-for-byte.

Architecture innovation over `PDRVN002`:
- Round 1 per-combo residual encoder fuses `(global_ctx, eq, std, nut_prob, 5-bucket blockers, spr, is_ip)`
  into a compact `combo_h`-dim embedding per active combo.
- Exact reach-weighted Cross-Range DeepSet pooling computes both the mean `(mo, mi)` AND
  weighted RMS spread `(so, si)` across OOP and IP active combos, capturing joint
  `(equity, draw-volatility, nut-potential, blocker)` range interactions that 1D marginal
  histograms miss.
- Round 2 per-combo residual decoder conditions every combo on the cross-range pooled context
  before outputting the zero-initialized strategic residual `delta` over exact showdown equity.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NUM_COMBOS, ResBlock, _write_linear, _write_ln
from model_v2 import EQV2_COMBO_DIM, EQV2_GLOBAL_DIM

PDRVN3_MAGIC = b"PDRVN003"


class TwoRoundDeepSetValueNet(nn.Module):
    def __init__(
        self,
        global_h: int = 384,
        global_blocks: int = 4,
        context_dim: int = 192,
        combo_h: int = 48,
        street_tag: int = 4,
    ) -> None:
        super().__init__()
        self.global_in = EQV2_GLOBAL_DIM
        self.combo_in = EQV2_COMBO_DIM
        self.global_h = global_h
        self.context_dim = context_dim
        self.combo_h = combo_h
        self.street_tag = street_tag

        # Global encoder
        self.g_in_proj = nn.Linear(EQV2_GLOBAL_DIM, global_h)
        self.g_in_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_blocks = nn.ModuleList([ResBlock(global_h) for _ in range(global_blocks)])
        self.g_out_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_out_proj = nn.Linear(global_h, context_dim)

        # Round-1 combo encoder
        self.c1_g_proj = nn.Linear(context_dim, combo_h)
        self.c1_f_proj = nn.Linear(EQV2_COMBO_DIM, combo_h)
        self.c1_in_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.c1_block = ResBlock(combo_h)

        # Cross-range pooled context MLP (4*combo_h -> combo_h -> combo_h)
        self.pool_norm = nn.LayerNorm(combo_h * 4, eps=1e-5)
        self.pool_fc1 = nn.Linear(combo_h * 4, combo_h)
        self.pool_fc2 = nn.Linear(combo_h, combo_h)

        # Round-2 combo decoder
        self.c2_block = ResBlock(combo_h)
        self.c2_out_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.c2_out_proj = nn.Linear(combo_h, 1)

        # Zero-init residual head -> exact showdown equity at epoch 0!
        nn.init.zeros_(self.c2_out_proj.weight)
        nn.init.zeros_(self.c2_out_proj.bias)

    def forward(
        self,
        g_in: torch.Tensor,    # [B, 52]
        f_oop: torch.Tensor,   # [B, 1326, 16]
        f_ip: torch.Tensor,    # [B, 1326, 16]
        eq_oop: torch.Tensor,  # [B, 1326]
        eq_ip: torch.Tensor,   # [B, 1326]
        w_oop: torch.Tensor,   # [B, 1326] = oop_r * m_ip
        w_ip: torch.Tensor,    # [B, 1326] = ip_r * m_oop
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.g_in_norm(self.g_in_proj(g_in)))
        for blk in self.g_blocks:
            h = blk(h)
        ctx = self.g_out_proj(self.g_out_norm(h))
        g1 = self.c1_g_proj(ctx).unsqueeze(1)  # [B, 1, combo_h]

        f_all = torch.cat([f_oop, f_ip], dim=1)  # [B, 2652, 16]
        c1 = self.c1_block(F.silu(self.c1_in_norm(self.c1_f_proj(f_all) + g1)))

        co = c1[:, :NUM_COMBOS]
        ci = c1[:, NUM_COMBOS:]
        wo = (w_oop / w_oop.sum(dim=1, keepdim=True).clamp_min(1e-8)).unsqueeze(-1)
        wi = (w_ip / w_ip.sum(dim=1, keepdim=True).clamp_min(1e-8)).unsqueeze(-1)

        mo = (co * wo).sum(dim=1)
        mi = (ci * wi).sum(dim=1)
        so = ((co - mo.unsqueeze(1)).pow(2) * wo).sum(dim=1).add(1e-6).sqrt()
        si = ((ci - mi.unsqueeze(1)).pow(2) * wi).sum(dim=1).add(1e-6).sqrt()

        pooled = torch.cat([mo, mi, so, si], dim=-1)  # [B, 4*combo_h]
        p_ctx = self.pool_fc2(F.silu(self.pool_fc1(self.pool_norm(pooled)))).unsqueeze(1)

        c2 = self.c2_block(c1 + p_ctx)
        delta = self.c2_out_proj(self.c2_out_norm(c2)).squeeze(-1)
        return eq_oop + delta[:, :NUM_COMBOS], eq_ip + delta[:, NUM_COMBOS:]

    @torch.no_grad()
    def export_pdrvn3(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRVN3_MAGIC)
            f.write(
                struct.pack(
                    "<7I",
                    self.global_in,
                    self.combo_in,
                    self.global_h,
                    len(self.g_blocks),
                    self.context_dim,
                    self.combo_h,
                    self.street_tag,
                )
            )
            _write_linear(f, self.g_in_proj)
            _write_ln(f, self.g_in_norm)
            for b in self.g_blocks:
                _write_ln(f, b.norm1)
                _write_linear(f, b.fc1)
                _write_ln(f, b.norm2)
                _write_linear(f, b.fc2)
            _write_ln(f, self.g_out_norm)
            _write_linear(f, self.g_out_proj)

            _write_linear(f, self.c1_g_proj)
            _write_linear(f, self.c1_f_proj)
            _write_ln(f, self.c1_in_norm)
            _write_ln(f, self.c1_block.norm1)
            _write_linear(f, self.c1_block.fc1)
            _write_ln(f, self.c1_block.norm2)
            _write_linear(f, self.c1_block.fc2)

            _write_ln(f, self.pool_norm)
            _write_linear(f, self.pool_fc1)
            _write_linear(f, self.pool_fc2)

            _write_ln(f, self.c2_block.norm1)
            _write_linear(f, self.c2_block.fc1)
            _write_ln(f, self.c2_block.norm2)
            _write_linear(f, self.c2_block.fc2)
            _write_ln(f, self.c2_out_norm)
            _write_linear(f, self.c2_out_proj)
