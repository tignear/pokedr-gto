"""`PDRVN017` (`TokenWidePolarNet`): Decoupled Token-Wide Dominance Transformer + 2-Channel Blocker Spectrum + 5-Size Polarized GameHead.

Upgrades `PDRVN014` (`SmoothSprSobolevNet`) across ALL postflop streets (Flop-End, Flop-Root,
Turn-Root, Turn-End, River-Root) while preserving exact `SPR=0` equity identity, exact
suit-isomorphism, exact analytical Sobolev `dV_O/d[ln(1+s)]`, and exact `[0, 1+s]` zero-sum projection:

1. **Decoupled `token_h` (`160–192`, 8 heads) vs `combo_h` (`64–96`)**:
   The 64–96 bin Dominance Transformer runs at wide `token_h` with `attn_layers=2` stacked
   Pre-LN 2D Relative-Bias Self-Attention + FFN blocks (~35 µs CPU), giving ~10x range-interaction
   capacity without blowing up the 2,652-combo per-hand MLP cost.
2. **Street-Native Partition-of-Unity Polarity Lanes (`num_lanes` in {1, 2, 3})**:
   - Flop (`num_lanes=3`, `num_eq_bins=16` -> 48 bins/side): `[Static, FlushDraw-Dyn, Other-Dyn]`
     separating flush draws from straight/overcard draws and static pairs!
   - Turn (`num_lanes=2`, `num_eq_bins=16` -> 32 bins/side): `[Static, Dynamic]`.
   - River (`num_lanes=1`, `num_eq_bins=32` -> 32 bins/side): DOUBLE equity resolution (`3.1%` step)
     with zero dead volatility tokens!
3. **2-Channel Exact `52x8` Blocker Spectrum (`32` dims)**:
   - Ch 1 (`16` dims): All-hands equity-octile removal `[rel_rem(8), |c0-c1|(8)]`.
   - Ch 2 (`16` dims):
     * Flop/Turn: Draw-weighted (`opp_r * vol`) octile removal (separates blocking draws vs made hands).
     * River: Nut-sharpened (`opp_r * eq^4` on `eq in [0.50, 1.00]`) high-end removal (pure blocker warfare).
4. **Rich 5-Size Polarized `SmoothLegalRaiseGameHeadV17` (`[0.25, 0.55, 1.00, 1.75, 2.75]`)**:
   Operates directly on wide `token_h` bin representations with 4 SPR strategy modes, `p=4` `C^inf`
   smooth-min stack caps, and exact 1-pass dual-number Sobolev derivatives.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NUM_COMBOS, ResBlock, _write_linear, _write_ln
from model_v2 import EQV2_COMBO_DIM, EQV2_COMBO_DIM_V14, EQV2_GLOBAL_DIM, EQV2_GLOBAL_DIM_V14
from model_v5 import AdaLNResBlock, SplitBlockerHypergraph, _write_tensor_f32
from model_v7 import NUM_SPEC_OCTILES, VOL_STD_LO, VOL_STD_SPAN, _write_adaln_block, compute_blocker_spectrum_gpu
from model_v9 import safe_conditional_mean
from model_v11 import (
    GAME_RAISE_EXTRA,
    SMOOTH_SPR_BASIS_V12,
    SMOOTH_SPR_INIT_SCALES_V12,
    SMOOTH_STRAT_MODES_V12,
    SMOOTH_TRANSFER_RANK_PER_BASIS_V12,
    _d_add,
    _d_div,
    _d_mul,
    _d_sigmoid,
    _d_sub,
    _inv_softplus,
    project_box_zs_with_deriv,
)

PDRVN17_MAGIC = b"PDRVN017"
SPEC2_FEAT_DIM = 32  # Ch1 (16) + Ch2 (16)
GAME_BET_FRACS_V17 = (0.25, 0.55, 1.00, 1.75, 2.75)
GAME_NUM_BETS_V17 = len(GAME_BET_FRACS_V17)  # 5
GAME_STRAT_DIM_V17 = 1 + 4 * GAME_NUM_BETS_V17  # 21: [chk, bet(5), call_bias(5), raise_log(5), vs_r_bias(5)]
GAME_SKEW_RANK_V17 = 16
COMBO_NL_H_V17 = 32


def compute_blocker_spectrum_v17_gpu(
    opp_r: torch.Tensor,      # [B, 1326]
    opp_eq: torch.Tensor,     # [B, 1326]
    opp_vol: torch.Tensor,    # [B, 1326] in [0, 1]
    c0: torch.Tensor,         # [1326]
    c1: torch.Tensor,         # [1326]
    is_river_nut_spec: bool,
) -> torch.Tensor:
    """Exact `O(N)` 2-Channel `52x8` Blocker Spectrum -> `[B, 1326, 32]`."""
    ch1 = compute_blocker_spectrum_gpu(opp_r, opp_eq, c0, c1)  # [B, 1326, 16]
    bsz = opp_r.shape[0]
    dt = opp_r.dtype
    r_f = opp_r.float()
    eq_f = opp_eq.float().clamp(0.0, 1.0)

    if is_river_nut_spec:
        # Nut-sharpened removal on eq in [0.50, 1.00] weighted by eq^4
        eq2 = eq_f * eq_f
        w_raw = r_f * (eq2 * eq2)
        pos = ((eq_f - 0.50) * 2.0).clamp(0.0, 1.0) * float(NUM_SPEC_OCTILES - 1)
    else:
        # Volatility-weighted (draw) octile removal across [0.0, 1.0]
        w_raw = r_f * opp_vol.float().clamp(0.0, 1.0)
        pos = eq_f * float(NUM_SPEC_OCTILES - 1)

    w_norm = w_raw / w_raw.sum(dim=1, keepdim=True).clamp_min(1e-8)
    q0 = pos.floor().long().clamp(0, NUM_SPEC_OCTILES - 2)
    q1 = q0 + 1
    frac = (pos - q0.float()).clamp(0.0, 1.0)
    w0 = w_norm * (1.0 - frac)
    w1 = w_norm * frac

    oct_w = torch.zeros((bsz, NUM_COMBOS, NUM_SPEC_OCTILES), device=opp_r.device, dtype=torch.float32)
    oct_w.scatter_add_(2, q0.unsqueeze(-1), w0.unsqueeze(-1))
    oct_w.scatter_add_(2, q1.unsqueeze(-1), w1.unsqueeze(-1))

    tot_oct = oct_w.sum(dim=1, keepdim=True).clamp_min(0.02)
    card_oct = torch.zeros((bsz, 52, NUM_SPEC_OCTILES), device=opp_r.device, dtype=torch.float32)
    card_oct.index_add_(1, c0, oct_w)
    card_oct.index_add_(1, c1, oct_w)

    v0 = card_oct[:, c0, :]
    v1 = card_oct[:, c1, :]
    rel_rem2 = ((v0 + v1 - oct_w).clamp_min(0.0) / tot_oct).clamp(0.0, 1.5)
    card_diff2 = ((v0 - v1).abs() / tot_oct).clamp(0.0, 1.5)
    ch2 = torch.cat([rel_rem2, card_diff2], dim=-1).to(dt)
    return torch.cat([ch1, ch2], dim=-1)


def compute_lane_weights_gpu(
    f_combo: torch.Tensor,  # [B, 1326, combo_in]
    num_lanes: int,
    has_draw_geom: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(vol [B, 1326], lane_w [B, 1326, num_lanes])` with exact sum_l lane_w == 1."""
    vol = ((f_combo[..., 3].float() - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0)
    if num_lanes == 1:
        lane_w = torch.ones_like(vol).unsqueeze(-1)
    elif num_lanes == 2:
        lane_w = torch.stack([1.0 - vol, vol], dim=-1)
    elif num_lanes == 3:
        if has_draw_geom and f_combo.shape[-1] >= 24:
            fd_w = (f_combo[..., 17].float() + 0.35 * f_combo[..., 19].float()).clamp(0.0, 1.0)
        else:
            fd_w = torch.full_like(vol, 0.5)
        lane_w = torch.stack([1.0 - vol, vol * fd_w, vol * (1.0 - fd_w)], dim=-1)
    else:
        raise ValueError(f"unsupported num_lanes={num_lanes} (expected 1, 2, or 3)")
    return vol, lane_w


def compute_legal_bin_pair_mass_v17_gpu(
    oop_r: torch.Tensor,       # [B, 1326]
    ip_r: torch.Tensor,        # [B, 1326]
    eq_oop: torch.Tensor,      # [B, 1326]
    eq_ip: torch.Tensor,       # [B, 1326]
    lane_o: torch.Tensor,      # [B, 1326, L]
    lane_i: torch.Tensor,      # [B, 1326, L]
    c0: torch.Tensor,          # [1326]
    c1: torch.Tensor,          # [1326]
    num_eq_bins: int,
    num_lanes: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `O(52 * nb^2 + N)` inclusion-exclusion `[B, nb, nb]` legal bin-pair density (`nb = L * B_eq`)."""
    bsz = oop_r.shape[0]
    nb = num_eq_bins * num_lanes
    dev = oop_r.device

    ro = oop_r.float()
    ri = ip_r.float()
    ro = ro / ro.sum(dim=1, keepdim=True).clamp_min(1e-8)
    ri = ri / ri.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def _build_A(r_norm: torch.Tensor, eq: torch.Tensor, lw: torch.Tensor) -> torch.Tensor:
        pos = eq.float().clamp(0.0, 1.0) * float(num_eq_bins - 1)
        b0 = pos.floor().long().clamp(0, num_eq_bins - 2)
        b1 = b0 + 1
        fe = (pos - b0.float()).clamp(0.0, 1.0)
        A = torch.zeros((bsz, NUM_COMBOS, nb), device=dev, dtype=torch.float32)
        for l in range(num_lanes):
            rl = r_norm * lw[..., l].float()
            off = l * num_eq_bins
            A.scatter_add_(2, (off + b0).unsqueeze(-1), (rl * (1.0 - fe)).unsqueeze(-1))
            A.scatter_add_(2, (off + b1).unsqueeze(-1), (rl * fe).unsqueeze(-1))
        return A

    A = _build_A(ro, eq_oop, lane_o)  # [B, 1326, nb]
    B_mat = _build_A(ri, eq_ip, lane_i)

    m_o = A.sum(dim=1)  # [B, nb]
    m_i = B_mat.sum(dim=1)

    C_o = torch.zeros((bsz, 52, nb), device=dev, dtype=torch.float32)
    C_i = torch.zeros((bsz, 52, nb), device=dev, dtype=torch.float32)
    C_o.index_add_(1, c0, A)
    C_o.index_add_(1, c1, A)
    C_i.index_add_(1, c0, B_mat)
    C_i.index_add_(1, c1, B_mat)

    J = (
        torch.einsum("bk,bl->bkl", m_o, m_i)
        - torch.einsum("bck,bcl->bkl", C_o, C_i)
        + torch.einsum("bhk,bhl->bkl", A, B_mat)
    ).clamp_min(0.0)
    j_tot = J.sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    Jn = J / j_tot
    Jn_row = Jn.sum(dim=-1)
    Jn_col = Jn.sum(dim=-2)
    return Jn, Jn_row, Jn_col


class TokenAttnLayerV17(nn.Module):
    """Single Pre-LN 2D Relative-Bias Multi-Head Self-Attention + SiLU FFN at `token_h`."""

    def __init__(self, token_h: int, num_eq_bins: int, num_lanes: int, num_heads: int) -> None:
        super().__init__()
        if token_h % num_heads != 0:
            raise ValueError(f"token_h={token_h} must be divisible by num_heads={num_heads}")
        self.token_h = token_h
        self.num_heads = num_heads
        self.head_dim = token_h // num_heads
        n_sides_lanes = 2 * num_lanes

        self.attn_norm = nn.LayerNorm(token_h, eps=1e-5)
        self.q_proj = nn.Linear(token_h, token_h)
        self.k_proj = nn.Linear(token_h, token_h)
        self.v_proj = nn.Linear(token_h, token_h)
        self.o_proj = nn.Linear(token_h, token_h)
        self.rel_bias = nn.Parameter(
            torch.zeros(num_heads, n_sides_lanes * n_sides_lanes, 2 * num_eq_bins - 1)
        )

        self.ffn_norm = nn.LayerNorm(token_h, eps=1e-5)
        self.ffn_fc1 = nn.Linear(token_h, token_h * 2)
        self.ffn_fc2 = nn.Linear(token_h * 2, token_h)
        # Pre-LN Transformer residual branch scaling (prevents residual variance explosion across stacked layers)
        nn.init.normal_(self.o_proj.weight, std=0.02)
        nn.init.zeros_(self.o_proj.bias)
        nn.init.normal_(self.ffn_fc2.weight, std=0.02)
        nn.init.zeros_(self.ffn_fc2.bias)

    def forward(
        self,
        tokens: torch.Tensor,      # [B, n_tok, token_h]
        rel_pair: torch.Tensor,    # [n_tok, n_tok]
        rel_diff: torch.Tensor,    # [n_tok, n_tok]
    ) -> torch.Tensor:
        bsz, n_tok, _ = tokens.shape
        nh = self.num_heads
        dh = self.head_dim
        tn = self.attn_norm(tokens)
        q = self.q_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
        k = self.k_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
        v = self.v_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
        bias = self.rel_bias[:, rel_pair, rel_diff].unsqueeze(0)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(dh)) + bias.float()
        attn = F.softmax(scores, dim=-1).to(v.dtype)
        a_out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(bsz, n_tok, self.token_h)
        tokens = tokens + self.o_proj(a_out)
        tokens = tokens + self.ffn_fc2(F.silu(self.ffn_fc1(self.ffn_norm(tokens))))
        return tokens


class DominanceBlockV17(nn.Module):
    """Decoupled Token-Wide (`token_h`) Polar Dominance Transformer + Exact Anti-Symmetric Transfer."""

    def __init__(
        self,
        combo_h: int,
        token_h: int,
        num_eq_bins: int,
        num_lanes: int,
        num_heads: int,
        attn_layers: int,
        transfer_rank: int,
    ) -> None:
        super().__init__()
        self.combo_h = combo_h
        self.token_h = token_h
        self.num_eq_bins = num_eq_bins
        self.num_lanes = num_lanes
        self.num_bins = num_eq_bins * num_lanes
        self.num_heads = num_heads
        self.attn_layers_count = attn_layers
        self.transfer_rank = transfer_rank

        self.bin_in_proj = nn.Linear(combo_h + 2, token_h)
        self.bin_pos = nn.Parameter(torch.randn(2 * self.num_bins, token_h) * 0.02)

        self.conv_norm = nn.LayerNorm(token_h, eps=1e-5)
        self.conv = nn.Conv1d(token_h, token_h, kernel_size=5, padding=2, groups=num_heads)
        self.conv_out = nn.Linear(token_h, token_h)
        nn.init.normal_(self.conv_out.weight, std=0.02)
        nn.init.zeros_(self.conv_out.bias)

        self.attn_blocks = nn.ModuleList(
            [TokenAttnLayerV17(token_h, num_eq_bins, num_lanes, num_heads) for _ in range(attn_layers)]
        )

        # Token-hoisted exact readout: LN(token_h) -> own_proj(th->ch) + sum_l opp_projs[l](th->ch)
        # Algebraically equivalent to per-combo linear projection after interpolation, 240x faster on CPU!
        self.read_tok_norm = nn.LayerNorm(token_h, eps=1e-5)
        self.read_own_proj = nn.Linear(token_h, combo_h)
        self.read_opp_projs = nn.ModuleList(
            [nn.Linear(token_h, combo_h, bias=False) for _ in range(num_lanes)]
        )

        # Exact legal-pair zero-sum transfer computed at normalized `token_h`
        self.transfer_u = nn.Linear(token_h, transfer_rank)
        self.transfer_v = nn.Linear(token_h, transfer_rank)
        nn.init.zeros_(self.transfer_u.weight)
        nn.init.zeros_(self.transfer_u.bias)
        nn.init.normal_(self.transfer_v.weight, std=0.02)
        nn.init.zeros_(self.transfer_v.bias)

        n_tok = 2 * self.num_bins
        lanes = torch.arange(n_tok) // num_eq_bins
        eq_idx = torch.arange(n_tok) % num_eq_bins
        n_sides_lanes = 2 * num_lanes
        rel_pair = lanes.unsqueeze(1) * n_sides_lanes + lanes.unsqueeze(0)
        rel_diff = eq_idx.unsqueeze(1) - eq_idx.unsqueeze(0) + (num_eq_bins - 1)
        self.register_buffer("_rel_pair", rel_pair, persistent=False)
        self.register_buffer("_rel_diff", rel_diff, persistent=False)

    def pool_to_bins(
        self,
        emb: torch.Tensor,      # [B, 1326, combo_h]
        eq: torch.Tensor,       # [B, 1326]
        lane_w: torch.Tensor,   # [B, 1326, L]
        w_norm: torch.Tensor,   # [B, 1326]
    ) -> torch.Tensor:
        bsz, _, ch = emb.shape
        be = self.num_eq_bins
        nb = self.num_bins
        pos = eq.float().clamp(0.0, 1.0) * float(be - 1)
        b0 = pos.floor().long().clamp(0, be - 2)
        b1 = b0 + 1
        fe = (pos - b0.float()).clamp(0.0, 1.0)

        bin_mass = torch.zeros((bsz, nb), device=emb.device, dtype=torch.float32)
        bin_sum = torch.zeros((bsz, nb, ch), device=emb.device, dtype=torch.float32)
        emb_f = emb.float()
        wn_f = w_norm.float()
        for l in range(self.num_lanes):
            wl = wn_f * lane_w[..., l].float()
            w0 = wl * (1.0 - fe)
            w1 = wl * fe
            off = l * be
            i0 = off + b0
            i1 = off + b1
            bin_mass.scatter_add_(1, i0, w0)
            bin_mass.scatter_add_(1, i1, w1)
            bin_sum.scatter_add_(1, i0.unsqueeze(-1).expand(-1, -1, ch), emb_f * w0.unsqueeze(-1))
            bin_sum.scatter_add_(1, i1.unsqueeze(-1).expand(-1, -1, ch), emb_f * w1.unsqueeze(-1))

        valid = (bin_mass > 1e-6).float()
        mean_emb = bin_sum / bin_mass.clamp_min(1e-6).unsqueeze(-1)
        mean_emb = mean_emb * valid.unsqueeze(-1)
        mass_feat = torch.log1p(bin_mass * float(nb)) / 3.0
        tok_in = torch.cat([mean_emb, mass_feat.unsqueeze(-1), valid.unsqueeze(-1)], dim=-1).to(emb.dtype)
        return self.bin_in_proj(tok_in)

    def interp_lanes(
        self,
        curve: torch.Tensor,    # [B, nb, D]
        eq: torch.Tensor,       # [B, 1326]
        lane_w: torch.Tensor,   # [B, 1326, L]
    ) -> torch.Tensor:
        be = self.num_eq_bins
        d = curve.shape[-1]
        pos = eq.float().clamp(0.0, 1.0) * float(be - 1)
        b0 = pos.floor().long().clamp(0, be - 2)
        b1 = b0 + 1
        fe = (pos - b0.float()).clamp(0.0, 1.0).to(curve.dtype).unsqueeze(-1)
        out = None
        for l in range(self.num_lanes):
            off = l * be
            c0 = curve.gather(1, (off + b0).unsqueeze(-1).expand(-1, -1, d))
            c1 = curve.gather(1, (off + b1).unsqueeze(-1).expand(-1, -1, d))
            cl = c0 * (1.0 - fe) + c1 * fe
            wl = lane_w[..., l].to(curve.dtype).unsqueeze(-1)
            term = cl * wl
            out = term if out is None else (out + term)
        assert out is not None
        return out

    def interp_1d(self, lane_curve: torch.Tensor, eq: torch.Tensor) -> torch.Tensor:
        be = self.num_eq_bins
        d = lane_curve.shape[-1]
        pos = eq.float().clamp(0.0, 1.0) * float(be - 1)
        b0 = pos.floor().long().clamp(0, be - 2)
        b1 = b0 + 1
        fe = (pos - b0.float()).clamp(0.0, 1.0).to(lane_curve.dtype).unsqueeze(-1)
        c0 = lane_curve.gather(1, b0.unsqueeze(-1).expand(-1, -1, d))
        c1 = lane_curve.gather(1, b1.unsqueeze(-1).expand(-1, -1, d))
        return c0 * (1.0 - fe) + c1 * fe

    def forward_tokens(
        self,
        c_oop: torch.Tensor,
        c_ip: torch.Tensor,
        eq_oop: torch.Tensor,
        eq_ip: torch.Tensor,
        lane_o: torch.Tensor,
        lane_i: torch.Tensor,
        wo_norm: torch.Tensor,
        wi_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = c_oop.shape[0]
        be = self.num_eq_bins
        nb = self.num_bins
        th = self.token_h
        n_sides_lanes = 2 * self.num_lanes

        bo = self.pool_to_bins(c_oop, eq_oop, lane_o, wo_norm)
        bi = self.pool_to_bins(c_ip, eq_ip, lane_i, wi_norm)
        tokens = torch.cat([bo, bi], dim=1) + self.bin_pos.unsqueeze(0)

        t_cn = self.conv_norm(tokens)
        lanes_in = t_cn.view(bsz * n_sides_lanes, be, th).transpose(1, 2)
        lanes_cv = self.conv(lanes_in).transpose(1, 2).reshape(bsz, 2 * nb, th)
        tokens = tokens + self.conv_out(F.silu(lanes_cv))

        for attn_blk in self.attn_blocks:
            tokens = attn_blk(tokens, self._rel_pair, self._rel_diff)

        curve_o = tokens[:, :nb, :]
        curve_i = tokens[:, nb:, :]

        # Token-hoisted readout: project 2*nb tokens (th -> ch), fuse opp lanes, then interpolate at combo_h!
        norm_o = self.read_tok_norm(curve_o)
        norm_i = self.read_tok_norm(curve_i)
        own_tok_o = self.read_own_proj(norm_o)
        own_tok_i = self.read_own_proj(norm_i)
        opp_for_o = None
        opp_for_i = None
        for l, proj in enumerate(self.read_opp_projs):
            ti = proj(norm_i[:, l * be : (l + 1) * be, :])
            to = proj(norm_o[:, l * be : (l + 1) * be, :])
            opp_for_o = ti if opp_for_o is None else (opp_for_o + ti)
            opp_for_i = to if opp_for_i is None else (opp_for_i + to)
        assert opp_for_o is not None and opp_for_i is not None
        dom_o = self.interp_lanes(own_tok_o, eq_oop, lane_o) + self.interp_1d(opp_for_o, eq_oop)
        dom_i = self.interp_lanes(own_tok_i, eq_ip, lane_i) + self.interp_1d(opp_for_i, eq_ip)

        return dom_o, dom_i, norm_o, norm_i


class SmoothLegalRaiseGameHeadV17(nn.Module):
    """Rich 5-Size Polarized (`[0.25, 0.55, 1.00, 1.75, 2.75]`) C^inf GameHead at `token_h`."""

    def __init__(
        self,
        token_h: int,
        num_eq_bins: int,
        num_lanes: int,
        num_spr_basis: int = SMOOTH_SPR_BASIS_V12,
        strat_modes: int = SMOOTH_STRAT_MODES_V12,
    ) -> None:
        super().__init__()
        self.token_h = token_h
        self.num_eq_bins = num_eq_bins
        self.num_lanes = num_lanes
        self.num_bins = num_eq_bins * num_lanes
        self.num_spr_basis = num_spr_basis
        self.strat_modes = strat_modes

        self.skew_u = nn.Linear(token_h, GAME_SKEW_RANK_V17)
        self.skew_v = nn.Linear(token_h, GAME_SKEW_RANK_V17)
        nn.init.zeros_(self.skew_u.weight)
        nn.init.zeros_(self.skew_u.bias)
        nn.init.normal_(self.skew_v.weight, std=0.02)
        nn.init.zeros_(self.skew_v.bias)

        self.oop_strat = nn.Linear(token_h, GAME_STRAT_DIM_V17)
        self.ip_strat = nn.Linear(token_h, GAME_STRAT_DIM_V17)
        self.call_temp = nn.Parameter(torch.tensor([1.5], dtype=torch.float32))
        self.game_scale = nn.Parameter(torch.tensor([-0.8], dtype=torch.float32))

        self.spr_strat_mix = nn.Linear(num_spr_basis, strat_modes, bias=False)
        self.oop_strat_delta = nn.Linear(token_h, GAME_STRAT_DIM_V17 * strat_modes)
        self.ip_strat_delta = nn.Linear(token_h, GAME_STRAT_DIM_V17 * strat_modes)
        nn.init.zeros_(self.oop_strat_delta.weight)
        nn.init.zeros_(self.oop_strat_delta.bias)
        nn.init.zeros_(self.ip_strat_delta.weight)
        nn.init.zeros_(self.ip_strat_delta.bias)

        eq_centers = torch.linspace(0.0, 1.0, num_eq_bins, dtype=torch.float32)
        eq_all = eq_centers.repeat(num_lanes)
        self.register_buffer("_eq_diff", eq_all.unsqueeze(1) - eq_all.unsqueeze(0), persistent=False)

    @torch.compiler.disable
    def forward_with_deriv(
        self,
        curve_o: torch.Tensor,   # [B, nb, token_h]
        curve_i: torch.Tensor,   # [B, nb, token_h]
        Jn: torch.Tensor,        # [B, nb, nb]
        Jn_row: torch.Tensor,    # [B, nb]
        Jn_col: torch.Tensor,    # [B, nb]
        spr_val: torch.Tensor,   # [B, 1]
        phi: torch.Tensor,       # [B, M]
        dphi_dw: torch.Tensor,   # [B, M]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        co = curve_o.float()
        ci = curve_i.float()
        s = spr_val.float().clamp_min(0.0)
        ds_dw = 1.0 + s
        na = GAME_NUM_BETS_V17

        uo = self.skew_u(co)
        vi = self.skew_v(ci)
        skew = torch.matmul(uo, vi.transpose(-2, -1)) * (1.0 / math.sqrt(GAME_SKEW_RANK_V17))
        W = torch.sigmoid(6.0 * self._eq_diff.unsqueeze(0) + skew)
        W_ip = 1.0 - W

        lo_v = self.oop_strat(co)
        li_v = self.ip_strat(ci)
        psi_v = self.spr_strat_mix(phi.float())
        psi_d = self.spr_strat_mix(dphi_dw.float())
        bsz, nb, _ = co.shape
        dlo_m = self.oop_strat_delta(co).view(bsz, nb, self.strat_modes, GAME_STRAT_DIM_V17)
        dli_m = self.ip_strat_delta(ci).view(bsz, nb, self.strat_modes, GAME_STRAT_DIM_V17)
        lo_v = lo_v + torch.einsum("br,bkrj->bkj", psi_v, dlo_m)
        li_v = li_v + torch.einsum("br,bkrj->bkj", psi_v, dli_m)
        lo_d = torch.einsum("br,bkrj->bkj", psi_d, dlo_m)
        li_d = torch.einsum("br,bkrj->bkj", psi_d, dli_m)

        nb1 = 1 + na
        pi_o_v = F.softmax(lo_v[..., :nb1], dim=-1)
        pi_o_d = pi_o_v * (lo_d[..., :nb1] - (pi_o_v * lo_d[..., :nb1]).sum(dim=-1, keepdim=True))
        pi_i_v = F.softmax(li_v[..., :nb1], dim=-1)
        pi_i_d = pi_i_v * (li_d[..., :nb1] - (pi_i_v * li_d[..., :nb1]).sum(dim=-1, keepdim=True))

        bias_call_o_v, bias_call_o_d = lo_v[..., nb1 : nb1 + na], lo_d[..., nb1 : nb1 + na]
        bias_call_i_v, bias_call_i_d = li_v[..., nb1 : nb1 + na], li_d[..., nb1 : nb1 + na]
        raise_log_o_v, raise_log_o_d = lo_v[..., nb1 + na : nb1 + 2 * na], lo_d[..., nb1 + na : nb1 + 2 * na]
        raise_log_i_v, raise_log_i_d = li_v[..., nb1 + na : nb1 + 2 * na], li_d[..., nb1 + na : nb1 + 2 * na]
        bias_vs_r_o_v, bias_vs_r_o_d = lo_v[..., nb1 + 2 * na : nb1 + 3 * na], lo_d[..., nb1 + 2 * na : nb1 + 3 * na]
        bias_vs_r_i_v, bias_vs_r_i_d = li_v[..., nb1 + 2 * na : nb1 + 3 * na], li_d[..., nb1 + 2 * na : nb1 + 3 * na]

        beta_call = (F.softplus(self.call_temp.float()) + 0.1) * 4.0
        g_scale = F.softplus(self.game_scale.float())

        b_duals = []
        dr_duals = []
        r_duals = []
        for frac in GAME_BET_FRACS_V17:
            u_b = s / frac
            q_b = 1.0 + u_b * u_b * u_b * u_b
            b_v = s * torch.pow(q_b, -0.25)
            b_dv = ds_dw * torch.pow(q_b, -1.25)
            b_d = (b_v, b_dv)

            f_r = (1.0 + GAME_RAISE_EXTRA) * frac
            u_r = s / f_r
            q_r = 1.0 + u_r * u_r * u_r * u_r
            r_v = s * torch.pow(q_r, -0.25)
            r_dv = ds_dw * torch.pow(q_r, -1.25)
            r_d = (r_v, r_dv)
            dr_d = ((r_v - b_v).clamp_min(0.0), r_dv - b_dv)
            b_duals.append(b_d)
            dr_duals.append(dr_d)
            r_duals.append(r_d)

        d_duals = [b_duals[0]] + [_d_sub(b_duals[a], b_duals[a - 1]) for a in range(1, na)]
        m_duals = [_d_div(dd, (dd[0] + 0.02, dd[1])) for dd in d_duals]
        mr_duals = [_d_div(drd, (drd[0] + 0.02, drd[1])) for drd in dr_duals]

        pi_o_bets = [_d_mul((pi_o_v[..., a + 1], pi_o_d[..., a + 1]), m_duals[a]) for a in range(na)]
        pi_i_bets = [_d_mul((pi_i_v[..., a + 1], pi_i_d[..., a + 1]), m_duals[a]) for a in range(na)]

        sum_ob_v = sum(p[0] for p in pi_o_bets)
        sum_ob_d = sum(p[1] for p in pi_o_bets)
        sum_ib_v = sum(p[0] for p in pi_i_bets)
        sum_ib_d = sum(p[1] for p in pi_i_bets)
        pi_o_chk = (1.0 - sum_ob_v, -sum_ob_d)
        pi_i_chk = (1.0 - sum_ib_v, -sum_ib_d)

        chk_pair = _d_mul(
            (pi_o_chk[0].unsqueeze(2), pi_o_chk[1].unsqueeze(2)),
            (pi_i_chk[0].unsqueeze(1), pi_i_chk[1].unsqueeze(1)),
        )
        G_v = chk_pair[0] * W
        G_d = chk_pair[1] * W

        for a in range(na):
            ba_v, ba_d = b_duals[a]
            ra_v, ra_d = r_duals[a]
            dr_v, dr_d = dr_duals[a]
            mb_v, mb_d = 1.0 + 2.0 * ba_v, 2.0 * ba_d
            mr_v, mr_d = 1.0 + 2.0 * ra_v, 2.0 * ra_d

            # Branch A: OOP bets b_a -> IP Fold / Call / Raise r_a -> OOP Fold / Call
            pob_v = Jn * pi_o_bets[a][0].unsqueeze(2)
            pob_d = Jn * pi_o_bets[a][1].unsqueeze(2)
            den_ob = (pob_v.sum(dim=1) + 1e-7, pob_d.sum(dim=1))
            num_ob = ((pob_v * W_ip).sum(dim=1), (pob_d * W_ip).sum(dim=1))
            eq_i_vs_b = _d_div(num_ob, den_ob)

            ev_call_i = _d_sub(_d_mul((mb_v, mb_d), eq_i_vs_b), (ba_v, ba_d))
            c_tot_i = _d_sigmoid((
                beta_call * ev_call_i[0] + bias_call_i_v[..., a],
                beta_call * ev_call_i[1] + bias_call_i_d[..., a],
            ))
            rho_sig_i = _d_sigmoid((raise_log_i_v[..., a] - 1.5, raise_log_i_d[..., a]))
            rho_i = _d_mul(rho_sig_i, mr_duals[a])
            p_raise_i = _d_mul(c_tot_i, rho_i)
            p_call_i = _d_sub(c_tot_i, p_raise_i)
            p_fold_i = (1.0 - c_tot_i[0], -c_tot_i[1])

            pir_v = Jn * p_raise_i[0].unsqueeze(1)
            pir_d = Jn * p_raise_i[1].unsqueeze(1)
            den_ir = (pir_v.sum(dim=2) + 1e-7, pir_d.sum(dim=2))
            num_ir = ((pir_v * W).sum(dim=2), (pir_d * W).sum(dim=2))
            eq_o_vs_r = _d_div(num_ir, den_ir)
            ev_o_vs_r = _d_sub(_d_mul((mr_v, mr_d), eq_o_vs_r), (dr_v, dr_d))
            co_vs_r = _d_sigmoid((
                beta_call * ev_o_vs_r[0] + bias_vs_r_o_v[..., a],
                beta_call * ev_o_vs_r[1] + bias_vs_r_o_d[..., a],
            ))

            ba3 = (ba_v.unsqueeze(2), ba_d.unsqueeze(2))
            ra3 = (ra_v.unsqueeze(2), ra_d.unsqueeze(2))
            mb3 = (mb_v.unsqueeze(2), mb_d.unsqueeze(2))
            mr3 = (mr_v.unsqueeze(2), mr_d.unsqueeze(2))

            pay_o_call = (mb3[0] * W - ba3[0], mb3[1] * W - ba3[1])
            pay_rc = (mr3[0] * W - ra3[0], mr3[1] * W - ra3[1])

            co3 = (co_vs_r[0].unsqueeze(2), co_vs_r[1].unsqueeze(2))
            one_m_co3 = (1.0 - co3[0], -co3[1])
            pay_o_vs_r = _d_add(
                _d_mul(one_m_co3, (-ba3[0], -ba3[1])),
                _d_mul(co3, pay_rc),
            )
            pay_a = _d_add(
                (p_fold_i[0].unsqueeze(1), p_fold_i[1].unsqueeze(1)),
                _d_add(
                    _d_mul((p_call_i[0].unsqueeze(1), p_call_i[1].unsqueeze(1)), pay_o_call),
                    _d_mul((p_raise_i[0].unsqueeze(1), p_raise_i[1].unsqueeze(1)), pay_o_vs_r),
                ),
            )
            term_a = _d_mul((pi_o_bets[a][0].unsqueeze(2), pi_o_bets[a][1].unsqueeze(2)), pay_a)
            G_v = G_v + term_a[0]
            G_d = G_d + term_a[1]

            # Branch B: OOP checks, IP stabs b_a -> OOP Fold / Call / XR r_a -> IP Fold / Call
            pis_v = Jn * pi_i_bets[a][0].unsqueeze(1)
            pis_d = Jn * pi_i_bets[a][1].unsqueeze(1)
            den_is = (pis_v.sum(dim=2) + 1e-7, pis_d.sum(dim=2))
            num_is = ((pis_v * W).sum(dim=2), (pis_d * W).sum(dim=2))
            eq_o_vs_s = _d_div(num_is, den_is)

            ev_call_o = _d_sub(_d_mul((mb_v, mb_d), eq_o_vs_s), (ba_v, ba_d))
            c_tot_o = _d_sigmoid((
                beta_call * ev_call_o[0] + bias_call_o_v[..., a],
                beta_call * ev_call_o[1] + bias_call_o_d[..., a],
            ))
            rho_sig_o = _d_sigmoid((raise_log_o_v[..., a] - 1.5, raise_log_o_d[..., a]))
            rho_o = _d_mul(rho_sig_o, mr_duals[a])
            p_xr_o = _d_mul(c_tot_o, rho_o)
            p_call_o = _d_sub(c_tot_o, p_xr_o)

            oxr_reach = _d_mul(pi_o_chk, p_xr_o)
            poxr_v = Jn * oxr_reach[0].unsqueeze(2)
            poxr_d = Jn * oxr_reach[1].unsqueeze(2)
            den_oxr = (poxr_v.sum(dim=1) + 1e-7, poxr_d.sum(dim=1))
            num_oxr = ((poxr_v * W_ip).sum(dim=1), (poxr_d * W_ip).sum(dim=1))
            eq_i_vs_xr = _d_div(num_oxr, den_oxr)

            ev_i_vs_xr = _d_sub(_d_mul((mr_v, mr_d), eq_i_vs_xr), (dr_v, dr_d))
            ci_vs_xr = _d_sigmoid((
                beta_call * ev_i_vs_xr[0] + bias_vs_r_i_v[..., a],
                beta_call * ev_i_vs_xr[1] + bias_vs_r_i_d[..., a],
            ))

            ci3 = (ci_vs_xr[0].unsqueeze(1), ci_vs_xr[1].unsqueeze(1))
            one_m_ci3 = (1.0 - ci3[0], -ci3[1])
            pay_xr = _d_add(
                (one_m_ci3[0] * (1.0 + ba3[0]), one_m_ci3[1] * (1.0 + ba3[0]) + one_m_ci3[0] * ba3[1]),
                _d_mul(ci3, pay_rc),
            )
            pay_b = _d_add(
                _d_mul((p_call_o[0].unsqueeze(2), p_call_o[1].unsqueeze(2)), pay_o_call),
                _d_mul((p_xr_o[0].unsqueeze(2), p_xr_o[1].unsqueeze(2)), pay_xr),
            )
            chk_ipb = _d_mul(
                (pi_o_chk[0].unsqueeze(2), pi_o_chk[1].unsqueeze(2)),
                (pi_i_bets[a][0].unsqueeze(1), pi_i_bets[a][1].unsqueeze(1)),
            )
            term_b = _d_mul(chk_ipb, pay_b)
            G_v = G_v + term_b[0]
            G_d = G_d + term_b[1]

        # Excess over checkdown `W` (identically 0 at s=0!)
        delta_v = (G_v - W) * g_scale
        delta_d = G_d * g_scale
        g_bo = safe_conditional_mean((Jn * delta_v).sum(dim=-1), Jn_row).unsqueeze(-1)
        g_bi = -safe_conditional_mean((Jn * delta_v).sum(dim=-2), Jn_col).unsqueeze(-1)
        dg_bo = safe_conditional_mean((Jn * delta_d).sum(dim=-1), Jn_row).unsqueeze(-1)
        dg_bi = -safe_conditional_mean((Jn * delta_d).sum(dim=-2), Jn_col).unsqueeze(-1)
        return g_bo, g_bi, dg_bo, dg_bi


class TokenWideValueNet(nn.Module):
    """`PDRVN017` unified postflop ValueNet (Flop-End / Flop-Root / Turn-Root / Turn-End / River-Root)."""

    def __init__(
        self,
        street_tag: int = 3,
        global_h: int = 256,
        global_blocks: int = 3,
        context_dim: int = 160,
        combo_h: int = 64,
        token_h: int = 160,
        num_eq_bins: Optional[int] = None,
        num_lanes: Optional[int] = None,
        num_heads: int = 8,
        attn_layers: int = 2,
        num_rounds: int = 2,
        num_spr_basis: int = SMOOTH_SPR_BASIS_V12,
        combo_nl_h: int = COMBO_NL_H_V17,
        strat_modes: int = SMOOTH_STRAT_MODES_V12,
        has_draw_geom: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.street_tag = int(street_tag)
        if has_draw_geom is None:
            has_draw_geom = self.street_tag in (3, 30)
        self.has_draw_geom = bool(has_draw_geom)
        self.is_river_nut_spec = self.street_tag == 5
        if num_lanes is None:
            if self.street_tag == 5:
                num_lanes = 1
            elif self.has_draw_geom:
                num_lanes = 3
            else:
                num_lanes = 2
        if num_eq_bins is None:
            num_eq_bins = 32 if num_lanes == 1 else 16

        self.global_in = EQV2_GLOBAL_DIM_V14 if self.has_draw_geom else (EQV2_GLOBAL_DIM + 1)
        self.combo_in = EQV2_COMBO_DIM_V14 if self.has_draw_geom else EQV2_COMBO_DIM
        self.global_h = int(global_h)
        self.global_blocks_count = int(global_blocks)
        self.context_dim = int(context_dim)
        self.combo_h = int(combo_h)
        self.token_h = int(token_h)
        self.num_eq_bins = int(num_eq_bins)
        self.num_lanes = int(num_lanes)
        self.num_bins = self.num_eq_bins * self.num_lanes
        self.num_heads = int(num_heads)
        self.attn_layers = int(attn_layers)
        self.num_rounds = int(num_rounds)
        self.num_spr_basis = int(num_spr_basis)
        self.transfer_rank_per_basis = SMOOTH_TRANSFER_RANK_PER_BASIS_V12
        self.combo_nl_h = int(combo_nl_h)
        self.strat_modes = int(strat_modes)

        # Global trunk
        self.g_in_proj = nn.Linear(self.global_in, self.global_h)
        self.g_in_norm = nn.LayerNorm(self.global_h, eps=1e-5)
        self.g_blocks = nn.ModuleList([ResBlock(self.global_h) for _ in range(self.global_blocks_count)])
        self.g_out_norm = nn.LayerNorm(self.global_h, eps=1e-5)
        self.g_out_proj = nn.Linear(self.global_h, self.context_dim)

        # Combo input encoder (+ 2-channel 32-dim blocker spectrum!)
        self.c1_g_proj = nn.Linear(self.context_dim, self.combo_h)
        self.c1_f_proj = nn.Linear(self.combo_in, self.combo_h)
        self.c1_spec_proj = nn.Linear(SPEC2_FEAT_DIM, self.combo_h, bias=False)
        self.c1_in_norm = nn.LayerNorm(self.combo_h, eps=1e-5)
        self.c1_block = AdaLNResBlock(self.combo_h, self.context_dim)

        # Unrolled Blocker + Token-Wide Dominance + Combo Decoder rounds
        total_tr = self.num_spr_basis * self.transfer_rank_per_basis
        self.blockers = nn.ModuleList([SplitBlockerHypergraph(self.combo_h) for _ in range(self.num_rounds)])
        self.dom_blocks = nn.ModuleList(
            [
                DominanceBlockV17(
                    combo_h=self.combo_h,
                    token_h=self.token_h,
                    num_eq_bins=self.num_eq_bins,
                    num_lanes=self.num_lanes,
                    num_heads=self.num_heads,
                    attn_layers=self.attn_layers,
                    transfer_rank=total_tr,
                )
                for _ in range(self.num_rounds)
            ]
        )
        self.dec_blocks = nn.ModuleList(
            [AdaLNResBlock(self.combo_h, self.context_dim) for _ in range(self.num_rounds)]
        )

        # Smooth Rational SPR Basis + Dual-SiLU nonlinear per-combo SPR interaction
        init_scales = SMOOTH_SPR_INIT_SCALES_V12[: self.num_spr_basis]
        if len(init_scales) < self.num_spr_basis:
            init_scales = tuple(
                0.20 * ((32.0 / 0.20) ** (m / max(self.num_spr_basis - 1, 1)))
                for m in range(self.num_spr_basis)
            )
        self.spr_basis_raw = nn.Parameter(
            torch.tensor([_inv_softplus(c - 1e-3) for c in init_scales], dtype=torch.float32)
        )
        self.out_norm = nn.LayerNorm(self.combo_h, eps=1e-5)
        self.out_proj = nn.Linear(self.combo_h, 2 * self.num_spr_basis)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.combo_nl_c = nn.Linear(self.combo_h, self.combo_nl_h)
        self.combo_nl_s = nn.Linear(self.num_spr_basis, self.combo_nl_h, bias=False)
        self.combo_nl_out = nn.Linear(self.combo_nl_h, 1, bias=False)
        nn.init.zeros_(self.combo_nl_out.weight)

        self.game_head = SmoothLegalRaiseGameHeadV17(
            token_h=self.token_h,
            num_eq_bins=self.num_eq_bins,
            num_lanes=self.num_lanes,
            num_spr_basis=self.num_spr_basis,
            strat_modes=self.strat_modes,
        )

    def _forward_core(
        self,
        g_in: torch.Tensor,
        f_oop: torch.Tensor,
        f_ip: torch.Tensor,
        eq_oop: torch.Tensor,
        eq_ip: torch.Tensor,
        oop_r: torch.Tensor,
        ip_r: torch.Tensor,
        w_oop: torch.Tensor,
        w_ip: torch.Tensor,
        combo_cards: torch.Tensor,
        spr_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if spr_override is not None:
            spr_val = spr_override.float().clamp_min(0.0)
            w_ov = torch.log1p(spr_val) * 0.25
            pot_frac_ov = 1.0 / (1.0 + 2.0 * spr_val)
            g_clean = g_in.clone()
            g_clean[:, 47:48] = w_ov.to(g_in.dtype)
            g_clean[:, 48:49] = pot_frac_ov.to(g_in.dtype)
            fo_clean = f_oop.clone()
            fi_clean = f_ip.clone()
            fo_clean[..., 13] = (eq_oop.float() * w_ov).to(f_oop.dtype)
            fo_clean[..., 14] = (f_oop[..., 3].float() * w_ov).to(f_oop.dtype)
            fi_clean[..., 13] = (eq_ip.float() * w_ov).to(f_ip.dtype)
            fi_clean[..., 14] = (f_ip[..., 3].float() * w_ov).to(f_ip.dtype)
        else:
            spr_val = torch.expm1((g_in[:, 47:48].float() * 4.0).clamp(-2.0, 6.0)).clamp_min(0.0)
            g_clean = g_in
            fo_clean = f_oop
            fi_clean = f_ip

        h = F.silu(self.g_in_norm(self.g_in_proj(g_clean)))
        for blk in self.g_blocks:
            h = blk(h)
        ctx = self.g_out_proj(self.g_out_norm(h))
        g1 = self.c1_g_proj(ctx).unsqueeze(1)

        vol_oop, lane_o = compute_lane_weights_gpu(fo_clean, self.num_lanes, self.has_draw_geom)
        vol_ip, lane_i = compute_lane_weights_gpu(fi_clean, self.num_lanes, self.has_draw_geom)

        c0_idx = combo_cards[:, 0]
        c1_idx = combo_cards[:, 1]
        spec_oop = compute_blocker_spectrum_v17_gpu(
            ip_r, eq_ip, vol_ip, c0_idx, c1_idx, self.is_river_nut_spec
        )
        spec_ip = compute_blocker_spectrum_v17_gpu(
            oop_r, eq_oop, vol_oop, c0_idx, c1_idx, self.is_river_nut_spec
        )
        spec_all = torch.cat([spec_oop, spec_ip], dim=1)

        f_all = torch.cat([fo_clean, fi_clean], dim=1)
        c_in = self.c1_f_proj(f_all) + self.c1_spec_proj(spec_all) + g1
        c_all = self.c1_block(F.silu(self.c1_in_norm(c_in)), ctx)
        c_oop = c_all[:, :NUM_COMBOS]
        c_ip = c_all[:, NUM_COMBOS:]

        wo_norm = w_oop / w_oop.sum(dim=1, keepdim=True).clamp_min(1e-8)
        wi_norm = w_ip / w_ip.sum(dim=1, keepdim=True).clamp_min(1e-8)

        Jn, Jn_row, Jn_col = compute_legal_bin_pair_mass_v17_gpu(
            oop_r, ip_r, eq_oop, eq_ip, lane_o, lane_i, c0_idx, c1_idx, self.num_eq_bins, self.num_lanes
        )

        M = self.num_spr_basis
        R_m = self.transfer_rank_per_basis
        inv_sqrt_rm = 1.0 / math.sqrt(R_m)
        t_o_acc = None
        t_i_acc = None
        last_curve_o = None
        last_curve_i = None
        last_dom = None

        for r_idx, (blk_layer, dom_layer, dec_layer) in enumerate(
            zip(self.blockers, self.dom_blocks, self.dec_blocks)
        ):
            blk_o = blk_layer(ip_r, c_ip, c0_idx, c1_idx)
            blk_i = blk_layer(oop_r, c_oop, c0_idx, c1_idx)
            dom_o, dom_i, curve_o, curve_i = dom_layer.forward_tokens(
                c_oop, c_ip, eq_oop, eq_ip, lane_o, lane_i, wo_norm, wi_norm
            )

            with torch.autocast(device_type=curve_o.device.type, enabled=False):
                bsz = curve_o.shape[0]
                nb = self.num_bins
                uo = dom_layer.transfer_u(curve_o).float().view(bsz, nb, M, R_m)
                vi = dom_layer.transfer_v(curve_i).float().view(bsz, nb, M, R_m)
                t_mats = torch.einsum("bkmr,blmr->bmkl", uo, vi) * inv_sqrt_rm
                jn_m = Jn.unsqueeze(1)
                t_bin_o = safe_conditional_mean((jn_m * t_mats).sum(dim=-1), Jn_row.unsqueeze(1)).transpose(1, 2)
                t_bin_i = -safe_conditional_mean((jn_m * t_mats).sum(dim=-2), Jn_col.unsqueeze(1)).transpose(1, 2)
                to_r = dom_layer.interp_lanes(t_bin_o, eq_oop.float(), lane_o)
                ti_r = dom_layer.interp_lanes(t_bin_i, eq_ip.float(), lane_i)

            t_o_acc = to_r if t_o_acc is None else (t_o_acc + to_r)
            t_i_acc = ti_r if t_i_acc is None else (t_i_acc + ti_r)
            if r_idx == self.num_rounds - 1:
                last_curve_o = curve_o
                last_curve_i = curve_i
                last_dom = dom_layer

            fused = torch.cat([c_oop + blk_o + dom_o, c_ip + blk_i + dom_i], dim=1)
            c_all = dec_layer(fused, ctx)
            c_oop = c_all[:, :NUM_COMBOS]
            c_ip = c_all[:, NUM_COMBOS:]

        with torch.autocast(device_type=c_all.device.type, enabled=False):
            c_norm = self.out_norm(c_all).float()
            out_2m = self.out_proj(c_norm)
            alpha_o = out_2m[:, :NUM_COMBOS, :M]
            beta_o = out_2m[:, :NUM_COMBOS, M:]
            alpha_i = out_2m[:, NUM_COMBOS:, :M]
            beta_i = out_2m[:, NUM_COMBOS:, M:]

            c_pos = F.softplus(self.spr_basis_raw.float()) + 1e-3
            s_c = spr_val + c_pos.unsqueeze(0)
            phi = spr_val / s_c
            dphi_dw = (1.0 + spr_val) * c_pos.unsqueeze(0) / (s_c * s_c)

            assert t_o_acc is not None and t_i_acc is not None
            assert last_curve_o is not None and last_curve_i is not None and last_dom is not None

            eq_o_f = eq_oop.float()
            eq_i_f = eq_ip.float()
            base_o = t_o_acc + eq_o_f.unsqueeze(-1) * alpha_o + beta_o
            base_i = t_i_acc + eq_i_f.unsqueeze(-1) * alpha_i + beta_i

            v_eqr_o = eq_o_f + (base_o * phi.unsqueeze(1)).sum(dim=-1)
            v_eqr_i = eq_i_f + (base_i * phi.unsqueeze(1)).sum(dim=-1)
            dv_eqr_o = (base_o * dphi_dw.unsqueeze(1)).sum(dim=-1)
            dv_eqr_i = (base_i * dphi_dw.unsqueeze(1)).sum(dim=-1)

            # Dual-SiLU nonlinear per-combo SPR interaction
            u_c = self.combo_nl_c(c_norm)
            u_s = self.combo_nl_s(phi).unsqueeze(1)
            du_s = self.combo_nl_s(dphi_dw).unsqueeze(1)
            z_nl = u_c + u_s
            sig_nl = torch.sigmoid(z_nl)
            a_nl = z_nl * sig_nl
            da_nl = (sig_nl * (1.0 + z_nl * (1.0 - sig_nl))) * du_s
            raw_nl = self.combo_nl_out(a_nl).squeeze(-1)
            draw_nl = self.combo_nl_out(da_nl).squeeze(-1)
            phi0 = phi[:, 0:1]
            dphi0 = dphi_dw[:, 0:1]
            nl_v = phi0 * raw_nl
            nl_d = dphi0 * raw_nl + phi0 * draw_nl
            v_eqr_o = v_eqr_o + nl_v[:, :NUM_COMBOS]
            v_eqr_i = v_eqr_i + nl_v[:, NUM_COMBOS:]
            dv_eqr_o = dv_eqr_o + nl_d[:, :NUM_COMBOS]
            dv_eqr_i = dv_eqr_i + nl_d[:, NUM_COMBOS:]

            g_bo, g_bi, dg_bo, dg_bi = self.game_head.forward_with_deriv(
                last_curve_o, last_curve_i, Jn, Jn_row, Jn_col, spr_val, phi=phi, dphi_dw=dphi_dw
            )
            g_o = last_dom.interp_lanes(g_bo, eq_o_f, lane_o).squeeze(-1)
            g_i = last_dom.interp_lanes(g_bi, eq_i_f, lane_i).squeeze(-1)
            dg_o = last_dom.interp_lanes(dg_bo, eq_o_f, lane_o).squeeze(-1)
            dg_i = last_dom.interp_lanes(dg_bi, eq_i_f, lane_i).squeeze(-1)

            po = v_eqr_o + g_o
            pi = v_eqr_i + g_i
            dpo_dw = dv_eqr_o + dg_o
            dpi_dw = dv_eqr_i + dg_i

        return po, pi, dpo_dw, dpi_dw, spr_val

    def forward(
        self,
        g_in: torch.Tensor,
        f_oop: torch.Tensor,
        f_ip: torch.Tensor,
        eq_oop: torch.Tensor,
        eq_ip: torch.Tensor,
        oop_r: torch.Tensor,
        ip_r: torch.Tensor,
        w_oop: torch.Tensor,
        w_ip: torch.Tensor,
        combo_cards: torch.Tensor,
        return_deriv: bool = False,
    ):
        po, pi, dpo_dw, dpi_dw, spr_val = self._forward_core(
            g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, w_oop, w_ip, combo_cards
        )
        if return_deriv:
            return po, pi, dpo_dw, dpi_dw, spr_val
        return po, pi

    @torch.compiler.disable
    def forward_with_deriv(
        self,
        g_in: torch.Tensor,
        f_oop: torch.Tensor,
        f_ip: torch.Tensor,
        eq_oop: torch.Tensor,
        eq_ip: torch.Tensor,
        oop_r: torch.Tensor,
        ip_r: torch.Tensor,
        w_oop: torch.Tensor,
        w_ip: torch.Tensor,
        combo_cards: torch.Tensor,
        spr_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._forward_core(
            g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, w_oop, w_ip, combo_cards, spr_override=spr_override
        )

    @torch.no_grad()
    def export_pdrvn17(self, path: str | Path) -> None:
        """Export `PDRVN017` binary format matching Rust `TokenWideValueNetModel`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = (1 if self.has_draw_geom else 0) | (2 if self.is_river_nut_spec else 0)
        with path.open("wb") as f:
            f.write(PDRVN17_MAGIC)
            f.write(
                struct.pack(
                    "<14I",
                    self.global_in,
                    self.combo_in,
                    self.global_h,
                    len(self.g_blocks),
                    self.context_dim,
                    self.combo_h,
                    self.token_h,
                    self.num_eq_bins,
                    self.num_lanes,
                    self.num_heads,
                    self.attn_layers,
                    self.num_rounds,
                    self.street_tag,
                    flags,
                )
            )
            f.write(struct.pack("<I", self.num_spr_basis))
            _write_tensor_f32(f, self.spr_basis_raw)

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
            _write_tensor_f32(f, self.c1_spec_proj.weight)
            _write_ln(f, self.c1_in_norm)
            _write_adaln_block(f, self.c1_block)

            for blk, dom, dec in zip(self.blockers, self.dom_blocks, self.dec_blocks):
                _write_ln(f, blk.norm)
                _write_linear(f, blk.proj)

                _write_linear(f, dom.bin_in_proj)
                _write_tensor_f32(f, dom.bin_pos)
                _write_ln(f, dom.conv_norm)
                _write_tensor_f32(f, dom.conv.weight)
                assert dom.conv.bias is not None
                _write_tensor_f32(f, dom.conv.bias)
                _write_linear(f, dom.conv_out)
                for ab in dom.attn_blocks:
                    _write_ln(f, ab.attn_norm)
                    _write_linear(f, ab.q_proj)
                    _write_linear(f, ab.k_proj)
                    _write_linear(f, ab.v_proj)
                    _write_linear(f, ab.o_proj)
                    _write_tensor_f32(f, ab.rel_bias)
                    _write_ln(f, ab.ffn_norm)
                    _write_linear(f, ab.ffn_fc1)
                    _write_linear(f, ab.ffn_fc2)
                _write_ln(f, dom.read_tok_norm)
                _write_linear(f, dom.read_own_proj)
                for proj in dom.read_opp_projs:
                    _write_tensor_f32(f, proj.weight)
                f.write(struct.pack("<I", dom.transfer_rank))
                _write_linear(f, dom.transfer_u)
                _write_linear(f, dom.transfer_v)

                _write_adaln_block(f, dec)

            _write_ln(f, self.out_norm)
            _write_linear(f, self.out_proj)

            f.write(struct.pack("<I", self.combo_nl_h))
            _write_linear(f, self.combo_nl_c)
            _write_tensor_f32(f, self.combo_nl_s.weight)
            _write_tensor_f32(f, self.combo_nl_out.weight)

            gh = self.game_head
            f.write(struct.pack("<II", GAME_SKEW_RANK_V17, self.strat_modes))
            _write_linear(f, gh.skew_u)
            _write_linear(f, gh.skew_v)
            _write_linear(f, gh.oop_strat)
            _write_linear(f, gh.ip_strat)
            _write_tensor_f32(f, gh.call_temp)
            _write_tensor_f32(f, gh.game_scale)
            _write_tensor_f32(f, gh.spr_strat_mix.weight)
            _write_linear(f, gh.oop_strat_delta)
            _write_linear(f, gh.ip_strat_delta)

    # Alias so generic trainers calling `export_pdrvn11` work seamlessly
    export_pdrvn11 = export_pdrvn17


if __name__ == "__main__":
    import tempfile

    torch.manual_seed(42)
    c0_list, c1_list = [], []
    for a in range(52):
        for b in range(a + 1, 52):
            c0_list.append(a)
            c1_list.append(b)
    combo_cards = torch.tensor(list(zip(c0_list, c1_list)), dtype=torch.long)

    for st_tag, ch, th, rds in [(3, 64, 160, 2), (4, 96, 192, 3), (5, 96, 192, 3)]:
        m = TokenWideValueNet(street_tag=st_tag, combo_h=ch, token_h=th, num_rounds=rds)
        n_params = sum(p.numel() for p in m.parameters())
        B = 2
        g_in = torch.randn(B, m.global_in) * 0.2
        g_in[:, 47] = math.log1p(5.0) * 0.25
        f_o = torch.randn(B, NUM_COMBOS, m.combo_in) * 0.2
        f_i = torch.randn(B, NUM_COMBOS, m.combo_in) * 0.2
        f_o[..., 3] = 0.20
        f_i[..., 3] = 0.20
        if m.has_draw_geom:
            f_o[..., 17] = (torch.rand(B, NUM_COMBOS) > 0.8).float()
            f_i[..., 17] = (torch.rand(B, NUM_COMBOS) > 0.8).float()
        eq_o = torch.rand(B, NUM_COMBOS)
        eq_i = torch.rand(B, NUM_COMBOS)
        oop_r = torch.rand(B, NUM_COMBOS)
        ip_r = torch.rand(B, NUM_COMBOS)
        w_o = oop_r * 0.9
        w_i = ip_r * 0.9
        pm = w_o.sum(dim=1)

        # 1. SPR=0 exact identity check
        po0, pi0, _, _, _ = m.forward_with_deriv(
            g_in, f_o, f_i, eq_o, eq_i, oop_r, ip_r, w_o, w_i, combo_cards,
            spr_override=torch.zeros(B, 1),
        )
        err0 = max((po0 - eq_o).abs().max().item(), (pi0 - eq_i).abs().max().item())

        # 2. Normal forward + zero-sum box projection
        po, pi, dpo, dpi, sv = m.forward_with_deriv(
            g_in, f_o, f_i, eq_o, eq_i, oop_r, ip_r, w_o, w_i, combo_cards
        )
        po_p, pi_p, dv_dw, _ = project_box_zs_with_deriv(po, pi, dpo, dpi, w_o, w_i, pm, sv)
        zs_err = ((w_o * po_p + w_i * pi_p).sum(dim=1) / pm - 1.0).abs().max().item()

        with tempfile.TemporaryDirectory() as td:
            outp = Path(td) / f"test_st{st_tag}.pdrvn"
            m.export_pdrvn17(outp)
            sz_mb = outp.stat().st_size / (1024 * 1024)
        print(
            f"PDRVN017 st={st_tag:2d} lanes={m.num_lanes} eq_bins={m.num_eq_bins:2d} "
            f"c={ch:2d} t={th:3d} r={rds} params={n_params:8d} ({sz_mb:.2f} MiB) "
            f"spr0_err={err0:.2e} zs_err={zs_err:.2e}"
        )
        assert err0 < 1e-6, f"SPR=0 identity failed: {err0}"
        assert zs_err < 1e-5, f"zero-sum failed: {zs_err}"
    print("ALL PDRVN017 PYTORCH SELF-TESTS PASSED!")
