"""Stage 1: `V3W_FlopEnd` (`MultiwayFlopEndNet`, `PDRMWF01`) — Bit-Exact PyTorch Mirror.

Matches Rust `MultiwayFlopEndNet` in `crates/pokedr-agent/src/multiway_flop_vnet.rs` byte-for-byte
for both forward inference (`< 1e-5` parity) and `.pdrmwf` binary export!
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from conv_gamma_3d import (
    KAPPA_3W_DIM,
    RISK_3W_DIM,
    build_risk_role_81,
    project_conv_gamma_3d_torch,
)

PDRMWF_MAGIC = b"PDRMWF01"
PDRMWFD_MAGIC = b"PDRMWFD1"

MWF_GLOBAL_DIM = 45
MWF_COMBO_DIM = 22
MWF_MAX_ACTIVE_COMBOS = 256
MWF_SPR_ANCHORS = (0.5, 1.5, 4.0, 10.0, 25.0)
MWF_EQ_BIN_LO = 0.06
MWF_EQ_BIN_SPAN = 0.80

OTHER_TWO = ((1, 2), (0, 2), (0, 1))
PAIRS3 = ((0, 1), (0, 2), (1, 2))


def _write_u32(f, v: int) -> None:
    f.write(struct.pack("<I", int(v)))


def _write_f32_arr(f, t: torch.Tensor) -> None:
    arr = np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float32))
    f.write(arr.tobytes())


def _write_linear(f, mod: nn.Linear) -> None:
    _write_f32_arr(f, mod.weight)
    if mod.bias is not None:
        _write_f32_arr(f, mod.bias)
    else:
        f.write(np.zeros(mod.out_features, dtype=np.float32).tobytes())


def _write_ln(f, mod: nn.LayerNorm) -> None:
    _write_f32_arr(f, mod.weight)
    _write_f32_arr(f, mod.bias)


class ResBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm1(x)))
        return x + self.fc2(self.norm2(h))


class AdaLNResBlock(nn.Module):
    def __init__(self, d: int, ctx_d: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.fc2 = nn.Linear(d, d)
        self.ada = nn.Linear(ctx_d, d * 3)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(
        self,
        x: torch.Tensor,
        ctx_silu: torch.Tensor,
        delta_ada: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mod = self.ada(ctx_silu)
        if delta_ada is not None:
            mod = mod + delta_ada
        shift, scale, gate = mod.unsqueeze(1).chunk(3, dim=-1)
        h = self.norm1(x) * (1.0 + scale) + shift
        h = F.silu(self.fc1(h))
        h = self.fc2(self.norm2(h))
        return x + (1.0 + gate) * h


class MultiwayDominanceBlock3Torch(nn.Module):
    """3-Seat `16`-Bin Equity-Dominance Transformer (`48` tokens, `9` seat-pair relative biases)
    + Exact Joint-Weighted 3-Way Pairwise Anti-Symmetric Strategic Transfer."""

    def __init__(
        self,
        combo_h: int = 64,
        num_bins: int = 16,
        num_heads: int = 4,
        transfer_rank: int = 8,
        eq_lo: float = MWF_EQ_BIN_LO,
        eq_span: float = MWF_EQ_BIN_SPAN,
    ):
        super().__init__()
        assert combo_h % num_heads == 0
        self.combo_h = combo_h
        self.num_bins = num_bins
        self.num_heads = num_heads
        self.head_dim = combo_h // num_heads
        self.transfer_rank = transfer_rank
        self.eq_lo = eq_lo
        self.eq_span = eq_span

        self.bin_in_proj = nn.Linear(combo_h + 2, combo_h)
        self.bin_pos = nn.Parameter(torch.zeros(3 * num_bins, combo_h))
        self.attn_norm = nn.LayerNorm(combo_h)
        self.q_proj = nn.Linear(combo_h, combo_h)
        self.k_proj = nn.Linear(combo_h, combo_h)
        self.v_proj = nn.Linear(combo_h, combo_h)
        self.o_proj = nn.Linear(combo_h, combo_h)
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, 9, 2 * num_bins - 1))
        self.ffn_norm = nn.LayerNorm(combo_h)
        self.ffn_fc1 = nn.Linear(combo_h, combo_h * 2)
        self.ffn_fc2 = nn.Linear(combo_h * 2, combo_h)
        self.read_norm = nn.LayerNorm(combo_h * 3)
        self.read_proj = nn.Linear(combo_h * 3, combo_h)
        self.transfer_u = nn.ModuleList([nn.Linear(combo_h, transfer_rank) for _ in range(3)])
        self.transfer_v = nn.ModuleList([nn.Linear(combo_h, transfer_rank) for _ in range(3)])
        for k in range(3):
            nn.init.zeros_(self.transfer_u[k].weight)
            nn.init.zeros_(self.transfer_u[k].bias)
            nn.init.zeros_(self.transfer_v[k].weight)
            nn.init.zeros_(self.transfer_v[k].bias)

        # Precompute static `[48, 48]` pair index and diff index tables for `rel_bias`!
        n_tok = 3 * num_bins
        pair_idx = torch.zeros(n_tok, n_tok, dtype=torch.long)
        diff_idx = torch.zeros(n_tok, n_tok, dtype=torch.long)
        for i in range(n_tok):
            li, bi = i // num_bins, i % num_bins
            for j in range(n_tok):
                lj, bj = j // num_bins, j % num_bins
                pair_idx[i, j] = li * 3 + lj
                diff_idx[i, j] = bi + num_bins - 1 - bj
        self.register_buffer("pair_idx", pair_idx, persistent=False)
        self.register_buffer("diff_idx", diff_idx, persistent=False)

    def _soft_bin_weights(self, eq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Linear interpolation bin indices `(b0, b1, frac)` matching Rust `eq_to_bin`."""
        nb = self.num_bins
        pos = ((eq - self.eq_lo) / self.eq_span).clamp(0.0, 1.0) * float(nb - 1)
        b0 = pos.floor().clamp(0.0, float(nb - 2)).long()
        b1 = b0 + 1
        frac = (pos - b0.to(eq.dtype)).clamp(0.0, 1.0)
        return b0, b1, frac

    def forward(
        self,
        c_embs: List[torch.Tensor],        # 3 x [B, K, C]
        eq3: torch.Tensor,                 # [B, 3, K]
        w_joint: torch.Tensor,             # [B, 3, K]
        risk_dom: Optional[torch.Tensor],  # [B, 3, C] or None
        side_means: Optional[List[torch.Tensor]] = None,  # optional precomputed 3 x [B, C]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Returns `(dom_readouts: 3 x [B, K, C], t_combos: 3 x [B, K])`."""
        B, K, C = c_embs[0].shape
        nb = self.num_bins
        nh = self.num_heads
        dh = self.head_dim
        n_tok = 3 * nb
        device = c_embs[0].device

        tok_list = []
        bin_masses = []
        b0s, b1s, fracs = [], [], []
        for p in range(3):
            wp = w_joint[:, p, :]  # [B, K]
            ep = eq3[:, p, :]      # [B, K]
            cp = c_embs[p]         # [B, K, C]
            if side_means is not None:
                mean_e = side_means[p]
            else:
                mean_e = (cp * wp.unsqueeze(-1)).sum(dim=1)  # [B, C]

            b0, b1, frac = self._soft_bin_weights(ep)
            b0s.append(b0)
            b1s.append(b1)
            fracs.append(frac)

            w0 = wp * (1.0 - frac)  # [B, K]
            w1 = wp * frac          # [B, K]
            bm = torch.zeros(B, nb, device=device, dtype=cp.dtype)
            bm.scatter_add_(1, b0, w0)
            bm.scatter_add_(1, b1, w1)
            bin_masses.append(bm)

            be = torch.zeros(B, nb, C, device=device, dtype=cp.dtype)
            be.scatter_add_(1, b0.unsqueeze(-1).expand(-1, -1, C), cp * w0.unsqueeze(-1))
            be.scatter_add_(1, b1.unsqueeze(-1).expand(-1, -1, C), cp * w1.unsqueeze(-1))

            inv = 1.0 / (bm.unsqueeze(-1) + 1e-5)
            b_feat = (be + 1e-5 * mean_e.unsqueeze(1)) * inv
            m_log = torch.log1p(bm * float(nb)) / 3.0
            m_flag = (bm > 1e-6).to(cp.dtype)
            bin_in = torch.cat([b_feat, m_log.unsqueeze(-1), m_flag.unsqueeze(-1)], dim=-1)
            tok_p = self.bin_in_proj(bin_in) + self.bin_pos[p * nb : (p + 1) * nb].unsqueeze(0)
            if risk_dom is not None:
                tok_p = tok_p + risk_dom[:, p, :].unsqueeze(1)
            tok_list.append(tok_p)

        tokens = torch.cat(tok_list, dim=1)  # [B, 48, C]

        # 48-token Multi-Head Self-Attention with 9 directional seat-pair relative biases!
        ln_t = self.attn_norm(tokens)
        q = self.q_proj(ln_t).view(B, n_tok, nh, dh).transpose(1, 2)  # [B, nh, 48, dh]
        k = self.k_proj(ln_t).view(B, n_tok, nh, dh).transpose(1, 2)
        v = self.v_proj(ln_t).view(B, n_tok, nh, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(dh))
        rb = self.rel_bias[:, self.pair_idx, self.diff_idx]  # [nh, 48, 48]
        scores = scores + rb.unsqueeze(0)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, n_tok, C)
        tokens = tokens + self.o_proj(out)
        tokens = tokens + self.ffn_fc2(F.silu(self.ffn_fc1(self.ffn_norm(tokens))))

        # Split back into 3 x [B, nb, C]
        tok_seats = [tokens[:, p * nb : (p + 1) * nb, :] for p in range(3)]

        # Exact Joint-Weighted 3-Way Pairwise Anti-Symmetric Strategic Transfer!
        scale_t = 1.0 / math.sqrt(self.transfer_rank)
        t_bins = [torch.zeros(B, nb, device=device, dtype=tokens.dtype) for _ in range(3)]
        for pk, (sa, sb) in enumerate(PAIRS3):
            ua = self.transfer_u[pk](tok_seats[sa])  # [B, nb, R]
            vb = self.transfer_v[pk](tok_seats[sb])  # [B, nb, R]
            t_mat = torch.matmul(ua, vb.transpose(-2, -1)) * scale_t  # [B, nb, nb]
            # sa gains `sum_j t_ij * m_b[j]`; sb loses `sum_i t_ij * m_a[i]` -> exact zero-sum!
            t_bins[sa] = t_bins[sa] + torch.matmul(t_mat, bin_masses[sb].unsqueeze(-1)).squeeze(-1)
            t_bins[sb] = t_bins[sb] - torch.matmul(t_mat.transpose(-2, -1), bin_masses[sa].unsqueeze(-1)).squeeze(-1)

        # Continuous Dominance Readout & interpolated transfer for each seat!
        dom_readouts: List[torch.Tensor] = []
        t_combos: List[torch.Tensor] = []
        for p in range(3):
            q1, q2 = OTHER_TWO[p]
            b0, b1, frac = b0s[p], b1s[p], fracs[p]
            w0 = (1.0 - frac).unsqueeze(-1)
            w1 = frac.unsqueeze(-1)

            def interp(curve: torch.Tensor) -> torch.Tensor:
                c0 = torch.gather(curve, 1, b0.unsqueeze(-1).expand(-1, -1, C))
                c1 = torch.gather(curve, 1, b1.unsqueeze(-1).expand(-1, -1, C))
                return c0 * w0 + c1 * w1

            read_in = torch.cat(
                [interp(tok_seats[p]), interp(tok_seats[q1]), interp(tok_seats[q2])], dim=-1
            )
            dom_p = self.read_proj(self.read_norm(read_in))
            dom_readouts.append(dom_p)

            tb = t_bins[p]
            t0 = torch.gather(tb, 1, b0)
            t1 = torch.gather(tb, 1, b1)
            t_combos.append(t0 * (1.0 - frac) + t1 * frac)

        return dom_readouts, t_combos


class MultiwayIcmAdapter3Torch(nn.Module):
    """81-dim zero-initialized, bias-free 3-way ICM Risk Adapter + Cover-Only PKO head."""

    def __init__(self, global_h: int = 128, combo_h: int = 64):
        super().__init__()
        self.g_risk_proj = nn.Linear(RISK_3W_DIM, global_h, bias=False)
        self.c1_ada_risk = nn.Linear(RISK_3W_DIM, combo_h * 3, bias=False)
        self.dom_risk = nn.Linear(RISK_3W_DIM, combo_h, bias=False)
        self.dec_ada_risk = nn.Linear(RISK_3W_DIM, combo_h * 3, bias=False)
        self.nzs_transfer = nn.Linear(RISK_3W_DIM, 1, bias=False)
        self.ko_head = nn.Linear(combo_h, 2)
        self.c_ko_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.zero_init()

    @torch.no_grad()
    def zero_init(self) -> None:
        for m in (
            self.g_risk_proj,
            self.c1_ada_risk,
            self.dom_risk,
            self.dec_ada_risk,
            self.nzs_transfer,
        ):
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.ko_head.weight)
        self.ko_head.bias.fill_(-3.5)
        self.c_ko_raw.fill_(0.0)


class MultiwayFlopEndNetTorch(nn.Module):
    """Stage 1: `V3W_FlopEnd` (`PDRMWF01`) 3-Way Flop-End ValueNet."""

    def __init__(
        self,
        global_h: int = 128,
        combo_h: int = 64,
        num_bins: int = 16,
        num_heads: int = 4,
        transfer_rank: int = 8,
    ):
        super().__init__()
        self.global_h = global_h
        self.combo_h = combo_h
        self.num_bins = num_bins
        self.num_heads = num_heads
        self.transfer_rank = transfer_rank

        self.g_in_proj = nn.Linear(MWF_GLOBAL_DIM, global_h)
        self.g_in_norm = nn.LayerNorm(global_h)
        self.g_block = ResBlock(global_h)
        self.g_to_c = nn.Linear(global_h, combo_h)

        self.c1_f_proj = nn.Linear(MWF_COMBO_DIM, combo_h)
        self.seat_emb = nn.Parameter(torch.zeros(3, combo_h))
        nn.init.normal_(self.seat_emb, std=0.02)
        self.c1_in_norm = nn.LayerNorm(combo_h)
        self.c1_block = AdaLNResBlock(combo_h, global_h)

        self.dom = MultiwayDominanceBlock3Torch(
            combo_h=combo_h,
            num_bins=num_bins,
            num_heads=num_heads,
            transfer_rank=transfer_rank,
            eq_lo=MWF_EQ_BIN_LO,
            eq_span=MWF_EQ_BIN_SPAN,
        )

        self.dec_block = AdaLNResBlock(combo_h, global_h)
        self.out_norm = nn.LayerNorm(combo_h)
        self.out_proj = nn.Linear(combo_h, 6)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.spr_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.icm = MultiwayIcmAdapter3Torch(global_h=global_h, combo_h=combo_h)

    def forward_raw(
        self,
        pot: torch.Tensor,          # [B] f32
        stacks: torch.Tensor,       # [B, 3] f32
        g_in: torch.Tensor,         # [B, 45]
        f_combo: torch.Tensor,      # [B, 3, K, 16]
        eq3: torch.Tensor,          # [B, 3, K]
        u_sd: torch.Tensor,         # [B, 3, K]
        w_joint: torch.Tensor,      # [B, 3, K]
        kappa: torch.Tensor,        # [B, 3, 27]
        delta_ko_glob: torch.Tensor,  # [B, 3, 3]
        flat_mask: torch.Tensor,    # [B, 3] bool
        is_chipev: torch.Tensor,    # [B] bool
    ) -> torch.Tensor:
        """Return raw (pre-hull-projection) `[B, 3, K]` normalized utility predictions."""
        B, _, K, _ = f_combo.shape
        pot_f = pot.clamp_min(1.0)
        sorted_st, _ = torch.sort(stacks, dim=-1)
        spr_side = sorted_st[:, 1] / pot_f  # [B] = S_{(2)} / P

        c_pos = F.softplus(self.spr_scale) + 1e-4
        spr_gate = spr_side / (spr_side + c_pos)  # [B]
        spr_basis = torch.stack(
            [
                spr_side / (spr_side + MWF_SPR_ANCHORS[0]),
                spr_side / (spr_side + MWF_SPR_ANCHORS[1]),
                spr_side / (spr_side + MWF_SPR_ANCHORS[2]),
                spr_side / (spr_side + MWF_SPR_ANCHORS[3]),
                spr_side / (spr_side + MWF_SPR_ANCHORS[4]),
                torch.log1p(spr_side) / 4.0,
            ],
            dim=-1,
        )  # [B, 6]
        c_ko = F.softplus(self.icm.c_ko_raw) + 0.1

        risk_role = build_risk_role_81(kappa, is_chipev)  # [B, 3, 81]
        is_icm_f = (~is_chipev).to(g_in.dtype)            # [B]

        # 1. Global trunk
        g_h = self.g_in_proj(g_in) + self.icm.g_risk_proj(risk_role[:, 0, :])
        g_state = F.silu(self.g_in_norm(g_h))
        g_state = self.g_block(g_state)
        ctx_silu = F.silu(g_state)
        g_emb = self.g_to_c(ctx_silu)  # [B, C]

        risk_c1 = self.icm.c1_ada_risk(risk_role)         # [B, 3, 3C]
        risk_dom = self.icm.dom_risk(risk_role)           # [B, 3, C]
        risk_dec = self.icm.dec_ada_risk(risk_role)       # [B, 3, 3C]
        nzs_off = self.icm.nzs_transfer(risk_role).squeeze(-1)  # [B, 3]

        # 2. Round 1 AdaLN per-combo encoder
        c_embs: List[torch.Tensor] = []
        for p in range(3):
            x = self.c1_f_proj(f_combo[:, p]) + g_emb.unsqueeze(1) + self.seat_emb[p].view(1, 1, -1)
            x = F.silu(self.c1_in_norm(x))
            x = self.c1_block(x, ctx_silu, delta_ada=risk_c1[:, p, :])
            c_embs.append(x)

        # 3 & 4. 3-Seat 16-Bin Dominance Transformer + Anti-Symmetric Transfer
        dom_readouts, t_combos = self.dom(c_embs, eq3, w_joint, risk_dom)

        # 5. Round 2 AdaLN Decoder + SmoothSPR + Cover-Only PKO Head!
        preds = []
        for p in range(3):
            q1, q2 = OTHER_TWO[p]
            h = c_embs[p] + dom_readouts[p]
            h = self.dec_block(h, ctx_silu, delta_ada=risk_dec[:, p, :])
            h = self.out_norm(h)
            out6 = self.out_proj(h)  # [B, K, 6]
            delta_eqr = (out6 * spr_basis.unsqueeze(1)).sum(dim=-1)  # [B, K]
            t_p = t_combos[p] + nzs_off[:, p].unsqueeze(1)
            v = u_sd[:, p, :] + spr_gate.unsqueeze(1) * (delta_eqr + t_p)

            # Global-scaled cover-only PKO head (identically 0 on flat / ChipEV / non-covering!)
            ko_logits = torch.sigmoid(self.icm.ko_head(h))  # [B, K, 2]
            for idx_q, q in enumerate((q1, q2)):
                cov = (
                    (is_icm_f > 0.5)
                    & (stacks[:, q] > 0.0)
                    & (stacks[:, p] >= stacks[:, q])
                    & (delta_ko_glob[:, p, q] > 0.0)
                ).to(v.dtype)
                sq_spr = stacks[:, q] / pot_f
                ko_m = cov * delta_ko_glob[:, p, q] * (sq_spr / (sq_spr + c_ko))
                v = v + ko_m.unsqueeze(1) * ko_logits[:, :, idx_q]

            v = torch.where(flat_mask[:, p].unsqueeze(1), torch.zeros_like(v), v)
            preds.append(v)

        return torch.stack(preds, dim=1)  # [B, 3, K]

    def forward_projected(
        self,
        pot: torch.Tensor,
        stacks: torch.Tensor,
        g_in: torch.Tensor,
        f_combo: torch.Tensor,
        eq3: torch.Tensor,
        u_sd: torch.Tensor,
        w_joint: torch.Tensor,
        tc3: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass + exact `conv(Gamma_3)` 3D projection.
        Returns `(pred_proj [B, 3, K], mean_raw [B, 3], mean_proj [B, 3])`."""
        raw = self.forward_raw(
            pot=pot,
            stacks=stacks,
            g_in=g_in,
            f_combo=f_combo,
            eq3=eq3,
            u_sd=u_sd,
            w_joint=w_joint,
            kappa=tc3["kappa"],
            delta_ko_glob=tc3["delta_ko_glob"],
            flat_mask=tc3["flat_mask"],
            is_chipev=tc3["is_chipev"],
        )
        mean_raw = (raw * w_joint).sum(dim=-1)  # [B, 3]
        mean_proj = project_conv_gamma_3d_torch(
            q=mean_raw,
            hull_faces=tc3["hull_faces"],
            n_faces=tc3["n_faces"],
            axis_scale=tc3["axis_scale"],
            u_min=tc3["u_min"],
            u_max=tc3["u_max"],
            flat_mask=tc3["flat_mask"],
        )
        delta = torch.where(tc3["flat_mask"], torch.zeros_like(mean_raw), mean_proj - mean_raw)
        pred_proj = raw + delta.unsqueeze(-1)
        pred_proj = torch.where(tc3["flat_mask"].unsqueeze(-1), torch.zeros_like(pred_proj), pred_proj)
        return pred_proj, mean_raw, mean_proj

    def export_pdrmwf(self, path: Path) -> None:
        """Export F32 `.pdrmwf` binary matching Rust `MultiwayFlopEndNet::read_from` byte-for-byte."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRMWF_MAGIC)
            _write_u32(f, self.global_h)
            _write_u32(f, self.combo_h)
            _write_u32(f, self.num_bins)
            _write_u32(f, self.num_heads)
            _write_u32(f, self.transfer_rank)
            _write_linear(f, self.g_in_proj)
            _write_ln(f, self.g_in_norm)
            _write_ln(f, self.g_block.norm1)
            _write_linear(f, self.g_block.fc1)
            _write_ln(f, self.g_block.norm2)
            _write_linear(f, self.g_block.fc2)
            _write_linear(f, self.g_to_c)
            _write_linear(f, self.c1_f_proj)
            _write_f32_arr(f, self.seat_emb)
            _write_ln(f, self.c1_in_norm)
            _write_ln(f, self.c1_block.norm1)
            _write_linear(f, self.c1_block.fc1)
            _write_ln(f, self.c1_block.norm2)
            _write_linear(f, self.c1_block.fc2)
            _write_linear(f, self.c1_block.ada)
            _write_linear(f, self.dom.bin_in_proj)
            _write_f32_arr(f, self.dom.bin_pos)
            _write_ln(f, self.dom.attn_norm)
            _write_linear(f, self.dom.q_proj)
            _write_linear(f, self.dom.k_proj)
            _write_linear(f, self.dom.v_proj)
            _write_linear(f, self.dom.o_proj)
            _write_f32_arr(f, self.dom.rel_bias)
            _write_ln(f, self.dom.ffn_norm)
            _write_linear(f, self.dom.ffn_fc1)
            _write_linear(f, self.dom.ffn_fc2)
            _write_ln(f, self.dom.read_norm)
            _write_linear(f, self.dom.read_proj)
            for k in range(3):
                _write_linear(f, self.dom.transfer_u[k])
                _write_linear(f, self.dom.transfer_v[k])
            _write_ln(f, self.dec_block.norm1)
            _write_linear(f, self.dec_block.fc1)
            _write_ln(f, self.dec_block.norm2)
            _write_linear(f, self.dec_block.fc2)
            _write_linear(f, self.dec_block.ada)
            _write_ln(f, self.out_norm)
            _write_linear(f, self.out_proj)
            _write_f32_arr(f, self.spr_scale.view(1))
            _write_f32_arr(f, self.icm.g_risk_proj.weight)
            _write_f32_arr(f, self.icm.c1_ada_risk.weight)
            _write_f32_arr(f, self.icm.dom_risk.weight)
            _write_f32_arr(f, self.icm.dec_ada_risk.weight)
            _write_f32_arr(f, self.icm.nzs_transfer.weight)
            _write_linear(f, self.icm.ko_head)
            _write_f32_arr(f, self.icm.c_ko_raw.view(1))


PDRMWFD_SEAT_DTYPE = np.dtype(
    [
        ("f_combo", "<f4", (MWF_MAX_ACTIVE_COMBOS, MWF_COMBO_DIM)),
        ("eq3", "<f4", (MWF_MAX_ACTIVE_COMBOS,)),
        ("u_sd", "<f4", (MWF_MAX_ACTIVE_COMBOS,)),
        ("w_joint", "<f4", (MWF_MAX_ACTIVE_COMBOS,)),
        ("y_target", "<f4", (MWF_MAX_ACTIVE_COMBOS,)),
        ("valid", "<f4", (MWF_MAX_ACTIVE_COMBOS,)),
    ]
)

PDRMWFD_RECORD_DTYPE = np.dtype(
    [
        ("pot", "<u4"),
        ("stacks", "<u4", (3,)),
        ("flags", "u1", (4,)),  # allin_mask, regime_tag, 0, 0
        ("g_in", "<f4", (MWF_GLOBAL_DIM,)),
        ("seats", PDRMWFD_SEAT_DTYPE, (3,)),
    ]
)


def load_pdrmwfd_files(
    paths: List[Path],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], List[int]]:
    pots, stacks, g_ins, f_combos, eq3s, u_sds, w_joints, ys, valids = (
        [], [], [], [], [], [], [], [], []
    )
    counts: List[int] = []
    for p in paths:
        with p.open("rb") as f:
            magic = f.read(8)
            if magic != PDRMWFD_MAGIC:
                raise ValueError(f"Bad .pdrmwfd magic in {p}: {magic!r}")
            max_k, count = struct.unpack("<IQ", f.read(12))
            if int(max_k) != MWF_MAX_ACTIVE_COMBOS:
                raise ValueError(f"Unexpected max_k={max_k} in {p}")
        exp_bytes = 20 + int(count) * PDRMWFD_RECORD_DTYPE.itemsize
        if p.stat().st_size != exp_bytes:
            raise ValueError(
                f"Truncated/corrupt .pdrmwfd {p}: size={p.stat().st_size} != expected {exp_bytes}"
            )
        counts.append(int(count))
        mm = np.memmap(p, dtype=PDRMWFD_RECORD_DTYPE, mode="r", offset=20, shape=(count,))
        pots.append(np.asarray(mm["pot"], dtype=np.float32))
        stacks.append(np.asarray(mm["stacks"], dtype=np.float32))
        g_ins.append(np.asarray(mm["g_in"], dtype=np.float32))
        seats = mm["seats"]
        f_combos.append(np.asarray(seats["f_combo"], dtype=np.float32))
        eq3s.append(np.asarray(seats["eq3"], dtype=np.float32))
        u_sds.append(np.asarray(seats["u_sd"], dtype=np.float32))
        w_joints.append(np.asarray(seats["w_joint"], dtype=np.float32))
        ys.append(np.asarray(seats["y_target"], dtype=np.float32))
        valids.append(np.asarray(seats["valid"], dtype=np.float32))

    def cat(xs):
        return torch.from_numpy(np.ascontiguousarray(np.concatenate(xs, axis=0))).to(device)

    return (
        {
            "pot": cat(pots),
            "stacks": cat(stacks),
            "g_in": cat(g_ins),
            "f_combo": cat(f_combos),
            "eq3": cat(eq3s),
            "u_sd": cat(u_sds),
            "w_joint": cat(w_joints),
            "y_target": cat(ys),
            "valid": cat(valids),
        },
        counts,
    )
