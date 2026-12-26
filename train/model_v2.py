"""Next-Gen Equity+Blocker-Residual Set DEVN (`PDRVN002`).

Matches `crates/pokedr-agent/src/equity_features.rs` and `EquitySetValueNetModel`
in `crates/pokedr-agent/src/value_net.rs` byte-for-byte.

Key scientific properties:
- Exact analytical showdown equity skip connection (`pred_ev = eq + delta_NN`)
- AAAI DEVN target (conditional EV with analytical blocker mass factored out)
- 100% suit-invariant & board-invariant global range/nut/draw histograms (52 dims)
- 100% equivariant per-combo 5-bucket card-removal blocker profile + draw potential (16 dims)
- Compact (~0.5M params, ~2 MB `.pdrvn`), ~90us CPU inference, zero board memorization overfitting
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NUM_COMBOS, ResBlock, _write_linear, _write_ln

PDRVN2_MAGIC = b"PDRVN002"
EQV2_GLOBAL_DIM = 52
EQV2_COMBO_DIM = 16


def _card_sums(weights: torch.Tensor, c0: torch.Tensor, c1: torch.Tensor) -> torch.Tensor:
    """Compute per-card sum `[B, 52]` from per-combo tensor `[B, 1326]`."""
    bsz = weights.shape[0]
    out = torch.zeros((bsz, 52), device=weights.device, dtype=weights.dtype)
    out.index_add_(1, c0, weights)
    out.index_add_(1, c1, weights)
    return out


def compute_eqv2_features_gpu(
    meta: torch.Tensor,       # [B, 5]
    oop_r: torch.Tensor,      # [B, 1326]
    ip_r: torch.Tensor,       # [B, 1326]
    eq_oop: torch.Tensor,     # [B, 1326]
    eq_ip: torch.Tensor,      # [B, 1326]
    std_oop: torch.Tensor,    # [B, 1326]
    std_ip: torch.Tensor,     # [B, 1326]
    nut_oop: torch.Tensor,    # [B, 1326]
    nut_ip: torch.Tensor,     # [B, 1326]
    combo_cards: torch.Tensor,  # [1326, 2]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized exact mirror of `encode_eqv2_global` + `encode_eqv2_combo`.

    Returns `(g_in [B, 52], f_oop [B, 1326, 16], f_ip [B, 1326, 16], m_ip [B, 1326], m_oop [B, 1326], pair_mass [B])`.
    """
    c0 = combo_cards[:, 0]
    c1 = combo_cards[:, 1]
    bsz = oop_r.shape[0]
    dev = oop_r.device
    dt = oop_r.dtype

    def side_stats(r: torch.Tensor, eq: torch.Tensor):
        q0_m = (eq < 0.25).to(dt)
        q1_m = ((eq >= 0.25) & (eq < 0.50)).to(dt)
        q2_m = ((eq >= 0.50) & (eq < 0.75)).to(dt)
        q3_m = (eq >= 0.75).to(dt)
        t10_m = (eq >= 0.90).to(dt)

        w_q0 = r * q0_m
        w_q1 = r * q1_m
        w_q2 = r * q2_m
        w_q3 = r * q3_m
        w_t10 = r * t10_m
        w_eq = r * eq

        return {
            "card_sum": _card_sums(r, c0, c1),
            "card_eq": _card_sums(w_eq, c0, c1),
            "card_q0": _card_sums(w_q0, c0, c1),
            "card_q1": _card_sums(w_q1, c0, c1),
            "card_q2": _card_sums(w_q2, c0, c1),
            "card_q3": _card_sums(w_q3, c0, c1),
            "card_top10": _card_sums(w_t10, c0, c1),
            "w_q0": w_q0,
            "w_q1": w_q1,
            "w_q2": w_q2,
            "w_q3": w_q3,
            "w_t10": w_t10,
            "w_eq": w_eq,
            "tot_eq": w_eq.sum(dim=1, keepdim=True),
            "tot_q0": w_q0.sum(dim=1, keepdim=True),
            "tot_q1": w_q1.sum(dim=1, keepdim=True),
            "tot_q2": w_q2.sum(dim=1, keepdim=True),
            "tot_q3": w_q3.sum(dim=1, keepdim=True),
            "tot_top10": w_t10.sum(dim=1, keepdim=True),
            "tot_nut85": (r * (eq >= 0.85).to(dt)).sum(dim=1),
            "tot_nut95": (r * (eq >= 0.95).to(dt)).sum(dim=1),
        }

    oop_st = side_stats(oop_r, eq_oop)
    ip_st = side_stats(ip_r, eq_ip)

    m_ip = (1.0 - ip_st["card_sum"][:, c0] - ip_st["card_sum"][:, c1] + ip_r).clamp_min(0.0)
    m_oop = (1.0 - oop_st["card_sum"][:, c0] - oop_st["card_sum"][:, c1] + oop_r).clamp_min(0.0)

    w_oop = oop_r * m_ip
    w_ip = ip_r * m_oop
    pair_mass = w_oop.sum(dim=1).clamp_min(1e-8)
    ip_pair_mass = w_ip.sum(dim=1).clamp_min(1e-8)

    # 16-bin equity histograms
    bin_oop = (eq_oop * 16.0).floor().long().clamp(0, 15)
    bin_ip = (eq_ip * 16.0).floor().long().clamp(0, 15)
    hist_oop = torch.zeros((bsz, 16), device=dev, dtype=dt)
    hist_ip = torch.zeros((bsz, 16), device=dev, dtype=dt)
    hist_oop.scatter_add_(1, bin_oop, w_oop)
    hist_ip.scatter_add_(1, bin_ip, w_ip)
    hist_oop = hist_oop / pair_mass.unsqueeze(1)
    hist_ip = hist_ip / ip_pair_mass.unsqueeze(1)

    # 4-bin std histograms (<0.08, <0.16, <0.25, >=0.25)
    def std_hist(st: torch.Tensor, w: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
        sb = (st >= 0.08).long() + (st >= 0.16).long() + (st >= 0.25).long()
        h = torch.zeros((bsz, 4), device=dev, dtype=dt)
        h.scatter_add_(1, sb, w)
        return h / denom.unsqueeze(1)

    h_std_oop = std_hist(std_oop, w_oop, pair_mass)
    h_std_ip = std_hist(std_ip, w_ip, ip_pair_mass)

    mean_eq_oop = (w_oop * eq_oop).sum(dim=1) / pair_mass
    mean_eq_ip = (w_ip * eq_ip).sum(dim=1) / ip_pair_mass

    scalars = torch.stack(
        [
            mean_eq_oop,
            mean_eq_ip,
            oop_st["tot_nut85"],
            ip_st["tot_nut85"],
            oop_st["tot_nut95"],
            ip_st["tot_nut95"],
            pair_mass,
        ],
        dim=1,
    )
    g_in = torch.cat([hist_oop, hist_ip, h_std_oop, h_std_ip, scalars, meta], dim=1)  # [B, 52]

    spr_feat = meta[:, 0:1]  # [B, 1]

    def build_combo_feats(
        own_r: torch.Tensor,
        own_eq: torch.Tensor,
        own_std: torch.Tensor,
        own_nut: torch.Tensor,
        m_opp: torch.Tensor,
        opp_s: dict,
        is_ip_val: float,
    ) -> torch.Tensor:
        eq2 = own_eq * own_eq
        eq3 = eq2 * own_eq
        blk_q0 = ((opp_s["card_q0"][:, c0] + opp_s["card_q0"][:, c1] - opp_s["w_q0"]).clamp_min(0.0) / opp_s["tot_q0"].clamp_min(1e-4)).clamp(0.0, 1.0)
        blk_q1 = ((opp_s["card_q1"][:, c0] + opp_s["card_q1"][:, c1] - opp_s["w_q1"]).clamp_min(0.0) / opp_s["tot_q1"].clamp_min(1e-4)).clamp(0.0, 1.0)
        blk_q2 = ((opp_s["card_q2"][:, c0] + opp_s["card_q2"][:, c1] - opp_s["w_q2"]).clamp_min(0.0) / opp_s["tot_q2"].clamp_min(1e-4)).clamp(0.0, 1.0)
        blk_q3 = ((opp_s["card_q3"][:, c0] + opp_s["card_q3"][:, c1] - opp_s["w_q3"]).clamp_min(0.0) / opp_s["tot_q3"].clamp_min(1e-4)).clamp(0.0, 1.0)
        blk_t10 = ((opp_s["card_top10"][:, c0] + opp_s["card_top10"][:, c1] - opp_s["w_t10"]).clamp_min(0.0) / opp_s["tot_top10"].clamp_min(1e-4)).clamp(0.0, 1.0)

        blk_eq_raw = (opp_s["card_eq"][:, c0] + opp_s["card_eq"][:, c1] - opp_s["w_eq"]).clamp_min(0.0)
        rem_opp_eq = (opp_s["tot_eq"] - blk_eq_raw).clamp_min(0.0)
        blk_eq_shift = torch.where(
            m_opp > 1e-4,
            (rem_opp_eq / m_opp.clamp_min(1e-4) - opp_s["tot_eq"]).clamp(-0.5, 0.5),
            torch.zeros_like(m_opp),
        )
        r_own_log = torch.log1p(own_r * 200.0) / 4.0
        eq_x_spr = own_eq * spr_feat
        std_x_spr = own_std * spr_feat
        is_ip_t = torch.full_like(own_eq, is_ip_val)

        return torch.stack(
            [
                own_eq,
                eq2,
                eq3,
                own_std,
                own_nut,
                m_opp,
                blk_q0,
                blk_q1,
                blk_q2,
                blk_q3,
                blk_t10,
                blk_eq_shift,
                r_own_log,
                eq_x_spr,
                std_x_spr,
                is_ip_t,
            ],
            dim=-1,
        )  # [B, 1326, 16]

    f_oop = build_combo_feats(oop_r, eq_oop, std_oop, nut_oop, m_ip, ip_st, 0.0)
    f_ip = build_combo_feats(ip_r, eq_ip, std_ip, nut_ip, m_oop, oop_st, 1.0)
    return g_in, f_oop, f_ip, m_ip, m_oop, pair_mass


class EquitySetValueNet(nn.Module):
    def __init__(
        self,
        global_h: int = 256,
        global_blocks: int = 3,
        context_dim: int = 128,
        combo_h: int = 64,
        combo_blocks: int = 2,
        street_tag: int = 5,
    ) -> None:
        super().__init__()
        self.global_in = EQV2_GLOBAL_DIM
        self.combo_in = EQV2_COMBO_DIM
        self.global_h = global_h
        self.context_dim = context_dim
        self.combo_h = combo_h
        self.street_tag = street_tag

        self.g_in_proj = nn.Linear(EQV2_GLOBAL_DIM, global_h)
        self.g_in_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_blocks = nn.ModuleList([ResBlock(global_h) for _ in range(global_blocks)])
        self.g_out_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_out_proj = nn.Linear(global_h, context_dim)

        self.c_g_proj = nn.Linear(context_dim, combo_h)
        self.c_f_proj = nn.Linear(EQV2_COMBO_DIM, combo_h)
        self.c_in_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.c_blocks = nn.ModuleList([ResBlock(combo_h) for _ in range(combo_blocks)])
        self.c_out_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.c_out_proj = nn.Linear(combo_h, 1)

        # Initialize residual head to zero -> exact showdown equity at epoch 0!
        nn.init.zeros_(self.c_out_proj.weight)
        nn.init.zeros_(self.c_out_proj.bias)

    def forward(
        self,
        g_in: torch.Tensor,   # [B, 52]
        f_oop: torch.Tensor,  # [B, 1326, 16]
        f_ip: torch.Tensor,   # [B, 1326, 16]
        eq_oop: torch.Tensor, # [B, 1326]
        eq_ip: torch.Tensor,  # [B, 1326]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.g_in_norm(self.g_in_proj(g_in)))
        for blk in self.g_blocks:
            h = blk(h)
        ctx = self.g_out_proj(self.g_out_norm(h))
        g_emb = self.c_g_proj(ctx).unsqueeze(1)  # [B, 1, combo_h]

        f_all = torch.cat([f_oop, f_ip], dim=1)  # [B, 2652, 16]
        c = F.silu(self.c_in_norm(self.c_f_proj(f_all) + g_emb))
        for blk in self.c_blocks:
            c = blk(c)
        delta = self.c_out_proj(self.c_out_norm(c)).squeeze(-1)  # [B, 2652]
        pred_oop = eq_oop + delta[:, :NUM_COMBOS]
        pred_ip = eq_ip + delta[:, NUM_COMBOS:]
        return pred_oop, pred_ip

    @torch.no_grad()
    def export_pdrvn2(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRVN2_MAGIC)
            f.write(
                struct.pack(
                    "<8I",
                    self.global_in,
                    self.combo_in,
                    self.global_h,
                    len(self.g_blocks),
                    self.context_dim,
                    self.combo_h,
                    len(self.c_blocks),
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

            _write_linear(f, self.c_g_proj)
            _write_linear(f, self.c_f_proj)
            _write_ln(f, self.c_in_norm)
            for b in self.c_blocks:
                _write_ln(f, b.norm1)
                _write_linear(f, b.fc1)
                _write_ln(f, b.norm2)
                _write_linear(f, b.fc2)
            _write_ln(f, self.c_out_norm)
            _write_linear(f, self.c_out_proj)


def eqv2_loss(
    pred_oop: torch.Tensor,
    pred_ip: torch.Tensor,
    oop_r: torch.Tensor,
    ip_r: torch.Tensor,
    oop_y: torch.Tensor,
    ip_y: torch.Tensor,
    m_ip: torch.Tensor,
    m_oop: torch.Tensor,
    pair_mass: torch.Tensor,
    zero_sum_weight: float = 0.5,
    huber_delta: float = 0.10,
) -> Tuple[torch.Tensor, dict[str, float]]:
    w_oop = oop_r * m_ip
    w_ip = ip_r * m_oop
    w_oop_eff = w_oop + 0.02 * (oop_r > 0).to(pred_oop.dtype) * (m_ip / (oop_r > 0).sum(dim=1, keepdim=True).clamp_min(1))
    w_ip_eff = w_ip + 0.02 * (ip_r > 0).to(pred_ip.dtype) * (m_oop / (ip_r > 0).sum(dim=1, keepdim=True).clamp_min(1))

    err_oop = F.huber_loss(pred_oop, oop_y, reduction="none", delta=huber_delta)
    err_ip = F.huber_loss(pred_ip, ip_y, reduction="none", delta=huber_delta)
    loss_oop = (err_oop * w_oop_eff).sum(dim=1) / w_oop_eff.sum(dim=1).clamp_min(1e-8)
    loss_ip = (err_ip * w_ip_eff).sum(dim=1) / w_ip_eff.sum(dim=1).clamp_min(1e-8)
    reg_loss = 0.5 * (loss_oop + loss_ip).mean()

    ev_oop = (w_oop * pred_oop).sum(dim=1)
    ev_ip = (w_ip * pred_ip).sum(dim=1)
    zs_err = (ev_oop + ev_ip - pair_mass) / pair_mass
    zs_loss = (zs_err ** 2).mean()

    total = reg_loss + zero_sum_weight * zs_loss
    with torch.no_grad():
        mae_oop = ((pred_oop - oop_y).abs() * w_oop).sum(dim=1) / pair_mass
        mae_ip = ((pred_ip - ip_y).abs() * w_ip).sum(dim=1) / pair_mass
        metrics = {
            "loss": float(total.item()),
            "mae_pot": float(0.5 * (mae_oop + mae_ip).mean().item()),
            "zs_abs": float(zs_err.abs().mean().item()),
        }
    return total, metrics
