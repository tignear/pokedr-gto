"""Phase B Pillar 2: PyTorch Action-Conditioned Set-Attention Preflop Equilibrium Model (`PDRPFM01`).

100% bit-identical architecture & FP32 binary export matching
`crates/pokedr-agent/src/preflop_policy_net.rs` (`< 1e-5` max parity error).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PDRPFM_MAGIC = b"PDRPFM01"
PDRPFMD_MAGIC = b"PDRPFMD1"

PFM_SEAT_DIM = 24
PFM_GLOBAL_DIM = 24
PFM_ACT_DIM = 16
PFM_D_SEAT = 128
PFM_HEADS = 4
PFM_HEAD_DIM = PFM_D_SEAT // PFM_HEADS  # 32
PFM_SEAT_FFN = 256
PFM_N_LAYERS = 2
PFM_D_STATE = 192
PFM_D_ACT = 128
PFM_D_INTER = 256
NUM_CLASSES_169 = 169


class SeatTransformerLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(PFM_D_SEAT, eps=1e-5)
        self.qkv = nn.Linear(PFM_D_SEAT, 3 * PFM_D_SEAT)
        self.out_proj = nn.Linear(PFM_D_SEAT, PFM_D_SEAT)
        self.ln2 = nn.LayerNorm(PFM_D_SEAT, eps=1e-5)
        self.ffn1 = nn.Linear(PFM_D_SEAT, PFM_SEAT_FFN)
        self.ffn2 = nn.Linear(PFM_SEAT_FFN, PFM_D_SEAT)

    def forward(self, x: torch.Tensor, seat_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N_max, D], seat_mask: [B, N_max] bool (True = valid seat)
        B, N, D = x.shape
        xn = self.ln1(x)
        qkv = self.qkv(xn)  # [B, N, 3D]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, N, PFM_HEADS, PFM_HEAD_DIM).transpose(1, 2)  # [B, H, N, dk]
        k = k.view(B, N, PFM_HEADS, PFM_HEAD_DIM).transpose(1, 2)
        v = v.view(B, N, PFM_HEADS, PFM_HEAD_DIM).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (PFM_HEAD_DIM ** 0.5)  # [B, H, N, N]
        key_mask = seat_mask[:, None, None, :]  # [B, 1, 1, N]
        scores = scores.masked_fill(~key_mask, -1e9)
        att = F.softmax(scores, dim=-1)
        att = att * key_mask.float()
        ctx = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.out_proj(ctx)
        x = x + self.ffn2(F.silu(self.ffn1(self.ln2(x))))
        return x * seat_mask.unsqueeze(-1).float()


class PreflopPolicyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seat_proj = nn.Linear(PFM_SEAT_DIM, PFM_D_SEAT)
        self.seat_layers = nn.ModuleList([SeatTransformerLayer() for _ in range(PFM_N_LAYERS)])
        self.seat_final_ln = nn.LayerNorm(PFM_D_SEAT, eps=1e-5)
        self.glob_proj = nn.Linear(PFM_GLOBAL_DIM, PFM_D_SEAT)
        self.state_fc1 = nn.Linear(4 * PFM_D_SEAT, PFM_D_STATE)
        self.state_res1 = nn.Linear(PFM_D_STATE, PFM_D_STATE)
        self.state_res2 = nn.Linear(PFM_D_STATE, PFM_D_STATE)
        self.state_ln = nn.LayerNorm(PFM_D_STATE, eps=1e-5)

        self.act_fc1 = nn.Linear(PFM_ACT_DIM, PFM_D_ACT)
        self.act_fc2 = nn.Linear(PFM_D_ACT, PFM_D_ACT)
        self.act_ctx = nn.Linear(2 * PFM_D_ACT, PFM_D_STATE)
        self.act_ln = nn.LayerNorm(PFM_D_STATE, eps=1e-5)

        self.inter_fc1 = nn.Linear(3 * PFM_D_STATE, PFM_D_INTER)
        self.inter_res1 = nn.Linear(PFM_D_INTER, PFM_D_INTER)
        self.inter_res2 = nn.Linear(PFM_D_INTER, PFM_D_INTER)
        self.inter_ln = nn.LayerNorm(PFM_D_INTER, eps=1e-5)
        self.policy_head = nn.Linear(PFM_D_INTER, NUM_CLASSES_169)
        self.ev_head = nn.Linear(PFM_D_INTER, NUM_CLASSES_169)

    def forward(
        self,
        seat_feat: torch.Tensor,   # [B, N_max, 24]
        seat_mask: torch.Tensor,   # [B, N_max] bool
        glob_feat: torch.Tensor,   # [B, 24]
        act_feat: torch.Tensor,    # [B, M_max, 16]
        act_mask: torch.Tensor,    # [B, M_max] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Seat self-attention encoder
        x = self.seat_proj(seat_feat) * seat_mask.unsqueeze(-1).float()
        for layer in self.seat_layers:
            x = layer(x, seat_mask)
        x = self.seat_final_ln(x) * seat_mask.unsqueeze(-1).float()

        h_hero = x[:, 0, :]  # [B, D]
        is_folded = seat_feat[:, :, 7] > 0.5
        idx = torch.arange(seat_feat.shape[1], device=seat_feat.device).unsqueeze(0)
        live_other = seat_mask & (idx > 0) & (~is_folded)  # [B, N]
        live_cnt = live_other.float().sum(dim=1, keepdim=True)  # [B, 1]
        h_live_sum = (x * live_other.unsqueeze(-1).float()).sum(dim=1)
        h_live_mean = torch.where(live_cnt > 0.5, h_live_sum / live_cnt.clamp_min(1.0), h_hero)

        all_cnt = seat_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        h_all_mean = (x * seat_mask.unsqueeze(-1).float()).sum(dim=1) / all_cnt
        h_glob = F.silu(self.glob_proj(glob_feat))

        state_in = torch.cat([h_hero, h_live_mean, h_all_mean, h_glob], dim=-1)  # [B, 512]
        hs0 = F.silu(self.state_fc1(state_in))
        hr = self.state_res2(F.silu(self.state_res1(hs0)))
        h_state = self.state_ln(hs0 + hr)  # [B, 192]

        # 2. Action-set context encoder
        a0 = F.silu(self.act_fc1(act_feat))
        a1 = F.silu(self.act_fc2(a0))  # [B, M, 128]
        af_m = act_mask.unsqueeze(-1).float()
        a_pool = (a1 * af_m).sum(dim=1, keepdim=True) / af_m.sum(dim=1, keepdim=True).clamp_min(1.0)
        act_cat = torch.cat([a1, a_pool.expand_as(a1)], dim=-1)  # [B, M, 256]
        h_act = self.act_ln(self.act_ctx(act_cat))  # [B, M, 192]

        # 3. Cross-interaction & 169-class heads
        hs_exp = h_state.unsqueeze(1).expand_as(h_act)
        inter_in = torch.cat([hs_exp * h_act, hs_exp - h_act, h_act], dim=-1)  # [B, M, 576]
        u0 = F.silu(self.inter_fc1(inter_in))
        ur = self.inter_res2(F.silu(self.inter_res1(u0)))
        u1 = self.inter_ln(u0 + ur)  # [B, M, 256]

        logits = self.policy_head(u1)  # [B, M, 169]
        ev_adv = self.ev_head(u1)      # [B, M, 169]
        return logits, ev_adv


def _write_arr(f, t: torch.Tensor) -> None:
    arr = np.ascontiguousarray(t.detach().cpu().numpy().ravel(), dtype="<f4")
    f.write(arr.tobytes())


def _write_linear(f, lin: nn.Linear) -> None:
    _write_arr(f, lin.weight)
    _write_arr(f, lin.bias)


def _write_ln(f, ln: nn.LayerNorm) -> None:
    _write_arr(f, ln.weight)
    _write_arr(f, ln.bias)


def export_pdrpfm01(model: PreflopPolicyNet, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(PDRPFM_MAGIC)
        f.write(
            struct.pack(
                "<IIIIIIII",
                PFM_SEAT_DIM,
                PFM_GLOBAL_DIM,
                PFM_ACT_DIM,
                PFM_D_SEAT,
                PFM_D_STATE,
                PFM_D_ACT,
                PFM_D_INTER,
                PFM_N_LAYERS,
            )
        )
        _write_linear(f, model.seat_proj)
        for layer in model.seat_layers:
            _write_ln(f, layer.ln1)
            _write_linear(f, layer.qkv)
            _write_linear(f, layer.out_proj)
            _write_ln(f, layer.ln2)
            _write_linear(f, layer.ffn1)
            _write_linear(f, layer.ffn2)
        _write_ln(f, model.seat_final_ln)
        _write_linear(f, model.glob_proj)
        _write_linear(f, model.state_fc1)
        _write_linear(f, model.state_res1)
        _write_linear(f, model.state_res2)
        _write_ln(f, model.state_ln)
        _write_linear(f, model.act_fc1)
        _write_linear(f, model.act_fc2)
        _write_linear(f, model.act_ctx)
        _write_ln(f, model.act_ln)
        _write_linear(f, model.inter_fc1)
        _write_linear(f, model.inter_res1)
        _write_linear(f, model.inter_res2)
        _write_ln(f, model.inter_ln)
        _write_linear(f, model.policy_head)
        _write_linear(f, model.ev_head)
    return out_path.stat().st_size
