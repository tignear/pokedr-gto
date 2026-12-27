"""`PDRVN007` (`PolarSpecNet`): Next-Gen 2D Polarity-Grid + Exact 52x8 Blocker-Spectrum ValueNet.

Directly targets the two proven structural blind spots of 1D `EquityGridDominanceNet` (`PDRVN005/006`):
1. **2D `(16 Equity x 2 Volatility)` Static/Dynamic Polarity Grid (`32` bins/side = same 64 tokens!)**:
   - Weight dissection on Flop proved `std` (draw volatility) carries 1.56x the weight of `eq`.
   - 1D equity binning merges static 50% bluff-catchers (`99`, low EQR) with dynamic 50% combo draws
     (`As5s`, high EQR) into the same bin.
   - Bilinear soft-binning onto `16 eq x 2 vol (Static/Dynamic)` keeps the EXACT same 64-token
     Transformer cost while separating made-hand vs draw strategic lanes:
       * 4-lane separate `Conv1d(k=5)` (zero bleed between Static pairs & Dynamic draws),
       * `64 x 64` 2D Relative Dominance Attention (`16` lane-pair types x `31` relative equity diffs),
       * 3-way `O(1)` bilinear readout `[own(eq, v), opp_static(eq), opp_dynamic(eq)]`,
       * Exact Anti-Symmetric `32 x 32` 2D Transfer Matrix `T[(e1,v1), (e2,v2)]` satisfying
         `sum_c w_o[c] t_o[c] + sum_c' w_i[c'] t_i[c'] == 0` IDENTICALLY at combo level!
2. **Exact `52 x 8` Card-to-Octile Blocker Spectrum (`O(N)`, ~5 us CPU)**:
   - Computes for every deck card `c in 0..51` how much of villain's 8 smooth equity octiles
     (`Air -> Mid -> Nuts`) it removes, feeding scale-invariant `[rel_rem(8), |c0 - c1|(8)]`
     directly into the combo encoder (100% `(c0,c1)`-symmetric, suit-isomorphic, works on all streets!).
3. **Exact `SPR -> 0` Zero-Stack Boundary Gate + Arbitrary `num_rounds` Unrolled Refinement**.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NUM_COMBOS, ResBlock, _write_linear, _write_ln
from model_v2 import EQV2_COMBO_DIM, EQV2_GLOBAL_DIM
from model_v5 import AdaLNResBlock, SplitBlockerHypergraph, _write_tensor_f32

PDRVN7_MAGIC = b"PDRVN007"
NUM_SPEC_OCTILES = 8
SPEC_FEAT_DIM = NUM_SPEC_OCTILES * 2  # 16: [rel_rem(8), card_diff(8)]
VOL_STD_LO = 0.10
VOL_STD_SPAN = 0.22


def compute_blocker_spectrum_gpu(
    opp_r: torch.Tensor,   # [B, 1326]
    opp_eq: torch.Tensor,  # [B, 1326]
    c0: torch.Tensor,      # [1326]
    c1: torch.Tensor,      # [1326]
) -> torch.Tensor:
    """Exact `O(N)` 52x8 smooth card-to-octile removal spectrum -> `[B, 1326, 16]`."""
    bsz = opp_r.shape[0]
    dt = opp_r.dtype
    r_norm = opp_r.float() / opp_r.float().sum(dim=1, keepdim=True).clamp_min(1e-8)

    pos = opp_eq.float().clamp(0.0, 1.0) * float(NUM_SPEC_OCTILES - 1)
    q0 = pos.floor().long().clamp(0, NUM_SPEC_OCTILES - 2)
    q1 = q0 + 1
    frac = (pos - q0.float()).clamp(0.0, 1.0)
    w0 = r_norm * (1.0 - frac)
    w1 = r_norm * frac

    # Build [B, 1326, 8] sparse octile weights via scatter on last dim (fast in fp32)
    oct_w = torch.zeros((bsz, NUM_COMBOS, NUM_SPEC_OCTILES), device=opp_r.device, dtype=torch.float32)
    oct_w.scatter_add_(2, q0.unsqueeze(-1), w0.unsqueeze(-1))
    oct_w.scatter_add_(2, q1.unsqueeze(-1), w1.unsqueeze(-1))

    tot_oct = oct_w.sum(dim=1, keepdim=True).clamp_min(0.02)  # [B, 1, 8]
    card_oct = torch.zeros((bsz, 52, NUM_SPEC_OCTILES), device=opp_r.device, dtype=torch.float32)
    card_oct.index_add_(1, c0, oct_w)
    card_oct.index_add_(1, c1, oct_w)

    v0 = card_oct[:, c0, :]  # [B, 1326, 8]
    v1 = card_oct[:, c1, :]  # [B, 1326, 8]
    rel_rem = ((v0 + v1 - oct_w).clamp_min(0.0) / tot_oct).clamp(0.0, 1.5)
    card_diff = ((v0 - v1).abs() / tot_oct).clamp(0.0, 1.5)
    return torch.cat([rel_rem, card_diff], dim=-1).to(dt)


class PolarDominanceBlock(nn.Module):
    """2D `(B_eq x 2)` Static/Dynamic Polarity-Grid Dominance Transformer + Anti-Symmetric Transfer."""

    def __init__(self, dim: int, num_eq_bins: int = 16, num_heads: int = 4) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_eq_bins = num_eq_bins
        self.num_vol_bins = 2
        self.num_bins = num_eq_bins * 2  # 32 bins per side -> 64 tokens total
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Input fusion: [mean_emb (D), log1p(mass * 2*B_eq)/3, valid] -> D + learned 64-token pos emb
        self.bin_in_proj = nn.Linear(dim + 2, dim)
        self.bin_pos = nn.Parameter(torch.randn(2 * self.num_bins, dim) * 0.02)

        # 4-lane separate 1D conv along equity axis (length B_eq=16, ZERO Static/Dynamic bleed!)
        self.conv_norm = nn.LayerNorm(dim, eps=1e-5)
        self.conv = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=num_heads)
        self.conv_out = nn.Linear(dim, dim)

        # Full 64x64 2D Relative-Dominance Transformer:
        # 4 lanes (OOP-Stat, OOP-Dyn, IP-Stat, IP-Dyn) -> 16 lane-pair types x (2*B_eq - 1) eq diffs
        self.attn_norm = nn.LayerNorm(dim, eps=1e-5)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, 16, 2 * num_eq_bins - 1))

        # Pre-LN SiLU FFN
        self.ffn_norm = nn.LayerNorm(dim, eps=1e-5)
        self.ffn_fc1 = nn.Linear(dim, dim * 2)
        self.ffn_fc2 = nn.Linear(dim * 2, dim)

        # 3-way O(1) bilinear readout: [own(eq, v), opp_static(eq), opp_dynamic(eq)] -> 3*D -> D
        self.read_norm = nn.LayerNorm(dim * 3, eps=1e-5)
        self.read_proj = nn.Linear(dim * 3, dim)

        # Exact Anti-Symmetric 32x32 2D Strategic Transfer Matrix T[(e1,v1), (e2,v2)]
        self.transfer_rank = 16
        self.transfer_u = nn.Linear(dim, self.transfer_rank)
        self.transfer_v = nn.Linear(dim, self.transfer_rank)
        nn.init.zeros_(self.transfer_u.weight)
        nn.init.zeros_(self.transfer_u.bias)

        # Precompute [4*B_eq, 4*B_eq] relative bias lookup indices
        n_tok = 4 * num_eq_bins
        lanes = torch.arange(n_tok) // num_eq_bins        # [4*B_eq] in 0..3
        eq_idx = torch.arange(n_tok) % num_eq_bins        # [4*B_eq] in 0..B_eq-1
        rel_pair = lanes.unsqueeze(1) * 4 + lanes.unsqueeze(0)          # [64, 64] in 0..15
        rel_diff = eq_idx.unsqueeze(1) - eq_idx.unsqueeze(0) + (num_eq_bins - 1)  # [64, 64] in 0..2*B_eq-2
        self.register_buffer("_rel_pair", rel_pair, persistent=False)
        self.register_buffer("_rel_diff", rel_diff, persistent=False)

    def _pool_to_2d_bins(
        self,
        emb: torch.Tensor,   # [B, 1326, D]
        eq: torch.Tensor,    # [B, 1326]
        vol: torch.Tensor,   # [B, 1326] in [0, 1]
        w: torch.Tensor,     # [B, 1326] normalized sum=1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, _, dim = emb.shape
        be = self.num_eq_bins
        nb = self.num_bins

        pos = eq.clamp(0.0, 1.0) * float(be - 1)
        b0 = pos.floor().long().clamp(0, be - 2)
        b1 = b0 + 1
        fe = (pos - b0.to(pos.dtype)).clamp(0.0, 1.0)
        fv = vol.clamp(0.0, 1.0)

        w00 = (w * (1.0 - fe) * (1.0 - fv)).to(emb.dtype)
        w10 = (w * fe * (1.0 - fv)).to(emb.dtype)
        w01 = (w * (1.0 - fe) * fv).to(emb.dtype)
        w11 = (w * fe * fv).to(emb.dtype)

        i00 = b0
        i10 = b1
        i01 = b0 + be
        i11 = b1 + be

        mass = torch.zeros((bsz, nb), device=emb.device, dtype=emb.dtype)
        mass.scatter_add_(1, i00, w00)
        mass.scatter_add_(1, i10, w10)
        mass.scatter_add_(1, i01, w01)
        mass.scatter_add_(1, i11, w11)

        emb_sum = torch.zeros((bsz, nb, dim), device=emb.device, dtype=emb.dtype)
        emb_sum.scatter_add_(1, i00.unsqueeze(-1).expand(-1, -1, dim), emb * w00.unsqueeze(-1))
        emb_sum.scatter_add_(1, i10.unsqueeze(-1).expand(-1, -1, dim), emb * w10.unsqueeze(-1))
        emb_sum.scatter_add_(1, i01.unsqueeze(-1).expand(-1, -1, dim), emb * w01.unsqueeze(-1))
        emb_sum.scatter_add_(1, i11.unsqueeze(-1).expand(-1, -1, dim), emb * w11.unsqueeze(-1))

        valid = (mass > 1e-6).to(emb.dtype)
        mean_emb = (emb_sum / mass.clamp_min(1e-6).unsqueeze(-1)) * valid.unsqueeze(-1)
        mass_feat = torch.log1p(mass * float(nb)) / 3.0
        tok = self.bin_in_proj(torch.cat([mean_emb, mass_feat.unsqueeze(-1), valid.unsqueeze(-1)], dim=-1))
        return tok, mass

    def _interp_1d(self, curve_16: torch.Tensor, eq: torch.Tensor) -> torch.Tensor:
        be = self.num_eq_bins
        pos = eq.clamp(0.0, 1.0) * float(be - 1)
        b0 = pos.floor().long().clamp(0, be - 2)
        b1 = b0 + 1
        fe = (pos - b0.to(pos.dtype)).clamp(0.0, 1.0).to(curve_16.dtype).unsqueeze(-1)
        d = curve_16.shape[-1]
        v0 = torch.gather(curve_16, 1, b0.unsqueeze(-1).expand(-1, -1, d))
        v1 = torch.gather(curve_16, 1, b1.unsqueeze(-1).expand(-1, -1, d))
        return v0 * (1.0 - fe) + v1 * fe

    def _interp_2d(self, curve_32: torch.Tensor, eq: torch.Tensor, vol: torch.Tensor) -> torch.Tensor:
        be = self.num_eq_bins
        rs = self._interp_1d(curve_32[:, :be, :], eq)
        rd = self._interp_1d(curve_32[:, be:, :], eq)
        fv = vol.clamp(0.0, 1.0).to(curve_32.dtype).unsqueeze(-1)
        return rs * (1.0 - fv) + rd * fv

    def forward(
        self,
        c_oop: torch.Tensor,
        c_ip: torch.Tensor,
        eq_oop: torch.Tensor,
        eq_ip: torch.Tensor,
        vol_oop: torch.Tensor,
        vol_ip: torch.Tensor,
        wo_norm: torch.Tensor,
        wi_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _, dim = c_oop.shape
        be = self.num_eq_bins
        nb = self.num_bins
        nh = self.num_heads
        dh = self.head_dim
        scale = 1.0 / math.sqrt(dh)

        bo, mass_o = self._pool_to_2d_bins(c_oop, eq_oop, vol_oop, wo_norm)  # [B, 32, D]
        bi, mass_i = self._pool_to_2d_bins(c_ip, eq_ip, vol_ip, wi_norm)     # [B, 32, D]
        tokens = torch.cat([bo, bi], dim=1) + self.bin_pos.unsqueeze(0)      # [B, 64, D]

        # 1. 4-lane separate 1D convolution along equity axis (length B_eq each)
        t_cn = self.conv_norm(tokens)  # [B, 64, D]
        lanes_in = t_cn.view(bsz * 4, be, dim).transpose(1, 2)  # [4B, D, B_eq]
        lanes_cv = self.conv(lanes_in).transpose(1, 2).reshape(bsz, 4 * be, dim)
        tokens = tokens + self.conv_out(F.silu(lanes_cv))

        # 2. Full 64x64 2D Relative-Dominance Transformer
        tn = self.attn_norm(tokens)
        n_tok = 4 * be
        q = self.q_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
        k = self.k_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
        v = self.v_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
        bias = self.rel_bias[:, self._rel_pair, self._rel_diff].unsqueeze(0)  # [1, H, 64, 64]
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale + bias.float()
        attn = F.softmax(scores, dim=-1).to(v.dtype)
        a_out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(bsz, n_tok, dim)
        tokens = tokens + self.o_proj(a_out)

        # 3. Pre-LN SiLU FFN
        tokens = tokens + self.ffn_fc2(F.silu(self.ffn_fc1(self.ffn_norm(tokens))))

        # 4. 3-way O(1) bilinear readout: [own(eq, v), opp_static(eq), opp_dynamic(eq)]
        curve_o = tokens[:, :nb, :]   # [B, 32, D]
        curve_i = tokens[:, nb:, :]   # [B, 32, D]
        own_o = self._interp_2d(curve_o, eq_oop, vol_oop)
        opps_o = self._interp_1d(curve_i[:, :be, :], eq_oop)
        oppd_o = self._interp_1d(curve_i[:, be:, :], eq_oop)
        read_o = self.read_proj(self.read_norm(torch.cat([own_o, opps_o, oppd_o], dim=-1)))

        own_i = self._interp_2d(curve_i, eq_ip, vol_ip)
        opps_i = self._interp_1d(curve_o[:, :be, :], eq_ip)
        oppd_i = self._interp_1d(curve_o[:, be:, :], eq_ip)
        read_i = self.read_proj(self.read_norm(torch.cat([own_i, opps_i, oppd_i], dim=-1)))

        # 5. Exact Anti-Symmetric 32x32 2D Strategic Transfer Matrix T[(e1,v1), (e2,v2)]
        uo = self.transfer_u(curve_o).float()  # [B, 32, R]
        vi = self.transfer_v(curve_i).float()  # [B, 32, R]
        t_mat = torch.matmul(uo, vi.transpose(-2, -1)) * (1.0 / math.sqrt(self.transfer_rank))  # [B, 32, 32]
        t_bin_o = (t_mat * mass_i.float().unsqueeze(1)).sum(dim=-1, keepdim=True)   # [B, 32, 1]
        t_bin_i = -(t_mat * mass_o.float().unsqueeze(2)).sum(dim=-2).unsqueeze(-1)  # [B, 32, 1]
        t_o = self._interp_2d(t_bin_o, eq_oop, vol_oop).squeeze(-1).to(read_o.dtype)
        t_i = self._interp_2d(t_bin_i, eq_ip, vol_ip).squeeze(-1).to(read_i.dtype)
        return read_o, read_i, t_o, t_i


class PolarSpecNet(nn.Module):
    """`PDRVN007`: 2D Polarity-Grid Dominance Transformer + Exact 52x8 Blocker Spectrum + Invariants."""

    def __init__(
        self,
        global_h: int = 256,
        global_blocks: int = 3,
        context_dim: int = 160,
        combo_h: int = 64,
        num_eq_bins: int = 16,
        num_heads: int = 4,
        num_rounds: int = 1,
        street_tag: int = 3,
        global_in: int = EQV2_GLOBAL_DIM,
        combo_in: int = EQV2_COMBO_DIM,
    ) -> None:
        super().__init__()
        self.global_in = global_in
        self.combo_in = combo_in
        self.global_h = global_h
        self.context_dim = context_dim
        self.combo_h = combo_h
        self.num_eq_bins = num_eq_bins
        self.num_heads = num_heads
        self.num_rounds = num_rounds
        self.street_tag = street_tag
        self.spr_scale = nn.Parameter(torch.tensor([-1.25], dtype=torch.float32))

        # 1. Global encoder (slim 256x3 by default based on SVD rank analysis!)
        self.g_in_proj = nn.Linear(global_in, global_h)
        self.g_in_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_blocks = nn.ModuleList([ResBlock(global_h) for _ in range(global_blocks)])
        self.g_out_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_out_proj = nn.Linear(global_h, context_dim)

        # 2. Combo input + Exact 52x8 Blocker-Spectrum fusion + Round-1 AdaLN ResBlock
        self.c1_g_proj = nn.Linear(context_dim, combo_h)
        self.c1_f_proj = nn.Linear(combo_in, combo_h)
        self.c1_spec_proj = nn.Linear(SPEC_FEAT_DIM, combo_h, bias=False)
        self.c1_in_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.c1_block = AdaLNResBlock(combo_h, context_dim)

        # 3. Stacked (Split-Card Blocker + 2D Polarity Dominance + AdaLN Decoder) rounds
        self.blockers = nn.ModuleList([SplitBlockerHypergraph(combo_h) for _ in range(num_rounds)])
        self.dom_blocks = nn.ModuleList(
            [PolarDominanceBlock(combo_h, num_eq_bins=num_eq_bins, num_heads=num_heads) for _ in range(num_rounds)]
        )
        self.dec_blocks = nn.ModuleList([AdaLNResBlock(combo_h, context_dim) for _ in range(num_rounds)])

        # 4. Dual EQR + Bluff output head (zero-initialized -> exact showdown equity at epoch 0!)
        self.out_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.out_proj = nn.Linear(combo_h, 2)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.g_in_norm(self.g_in_proj(g_in)))
        for blk in self.g_blocks:
            h = blk(h)
        ctx = self.g_out_proj(self.g_out_norm(h))
        g1 = self.c1_g_proj(ctx).unsqueeze(1)

        c0_idx = combo_cards[:, 0]
        c1_idx = combo_cards[:, 1]
        # Exact 52x8 smooth octile blocker spectra (each side blocks the OPPONENT's octiles!)
        spec_oop = compute_blocker_spectrum_gpu(ip_r, eq_ip, c0_idx, c1_idx)
        spec_ip = compute_blocker_spectrum_gpu(oop_r, eq_oop, c0_idx, c1_idx)
        spec_all = torch.cat([spec_oop, spec_ip], dim=1)

        f_all = torch.cat([f_oop, f_ip], dim=1)
        c_in = self.c1_f_proj(f_all) + self.c1_spec_proj(spec_all) + g1
        c_all = self.c1_block(F.silu(self.c1_in_norm(c_in)), ctx)
        c_oop = c_all[:, :NUM_COMBOS]
        c_ip = c_all[:, NUM_COMBOS:]

        # Volatility coordinates in [0, 1] directly from combo feature index 3 (`own_std`)
        vol_oop = ((f_oop[..., 3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0)
        vol_ip = ((f_ip[..., 3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0)

        wo_norm = w_oop / w_oop.sum(dim=1, keepdim=True).clamp_min(1e-8)
        wi_norm = w_ip / w_ip.sum(dim=1, keepdim=True).clamp_min(1e-8)

        t_o_acc = None
        t_i_acc = None
        for blk_layer, dom_layer, dec_layer in zip(self.blockers, self.dom_blocks, self.dec_blocks):
            blk_o = blk_layer(ip_r, c_ip, c0_idx, c1_idx)
            blk_i = blk_layer(oop_r, c_oop, c0_idx, c1_idx)
            dom_o, dom_i, to_r, ti_r = dom_layer(
                c_oop, c_ip, eq_oop, eq_ip, vol_oop, vol_ip, wo_norm, wi_norm
            )
            t_o_acc = to_r if t_o_acc is None else (t_o_acc + to_r)
            t_i_acc = ti_r if t_i_acc is None else (t_i_acc + ti_r)
            fused = torch.cat([c_oop + blk_o + dom_o, c_ip + blk_i + dom_i], dim=1)
            c_all = dec_layer(fused, ctx)
            c_oop = c_all[:, :NUM_COMBOS]
            c_ip = c_all[:, NUM_COMBOS:]

        out2 = self.out_proj(self.out_norm(c_all))  # [B, 2652, 2]
        alpha = out2[..., 0]
        beta = out2[..., 1]

        # Exact SPR->0 zero-stack boundary invariant: SPR=0 => gate=0 => pred == eq identically!
        spr_val = torch.expm1((g_in[:, 47:48].float() * 4.0).clamp(-2.0, 6.0)).clamp_min(0.0)
        c_pos = F.softplus(self.spr_scale.float()) + 1e-4
        spr_gate = (spr_val / (spr_val + c_pos)).to(out2.dtype)
        assert t_o_acc is not None and t_i_acc is not None
        pred_oop = eq_oop + spr_gate * (t_o_acc + eq_oop * alpha[:, :NUM_COMBOS] + beta[:, :NUM_COMBOS])
        pred_ip = eq_ip + spr_gate * (t_i_acc + eq_ip * alpha[:, NUM_COMBOS:] + beta[:, NUM_COMBOS:])
        return pred_oop, pred_ip

    @torch.no_grad()
    def export_pdrvn7(self, path: str | Path) -> None:
        """Export `PDRVN007` binary format for Pure-Rust AVX-512 BF16 inference."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRVN7_MAGIC)
            f.write(
                struct.pack(
                    "<10I",
                    self.global_in,
                    self.combo_in,
                    self.global_h,
                    len(self.g_blocks),
                    self.context_dim,
                    self.combo_h,
                    self.num_eq_bins,
                    self.num_heads,
                    self.num_rounds,
                    self.street_tag,
                )
            )
            _write_tensor_f32(f, self.spr_scale)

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
            _write_tensor_f32(f, self.c1_spec_proj.weight)  # [combo_h, 16], no bias
            _write_ln(f, self.c1_in_norm)
            _write_adaln_block(f, self.c1_block)

            for blk, dom, dec in zip(self.blockers, self.dom_blocks, self.dec_blocks):
                _write_ln(f, blk.norm)
                _write_linear(f, blk.proj)

                _write_linear(f, dom.bin_in_proj)
                _write_tensor_f32(f, dom.bin_pos)
                _write_ln(f, dom.conv_norm)
                _write_tensor_f32(f, dom.conv.weight)  # [D, D/H, 5]
                assert dom.conv.bias is not None
                _write_tensor_f32(f, dom.conv.bias)    # [D]
                _write_linear(f, dom.conv_out)
                _write_ln(f, dom.attn_norm)
                _write_linear(f, dom.q_proj)
                _write_linear(f, dom.k_proj)
                _write_linear(f, dom.v_proj)
                _write_linear(f, dom.o_proj)
                _write_tensor_f32(f, dom.rel_bias)     # [H, 16, 2*B_eq - 1]
                _write_ln(f, dom.ffn_norm)
                _write_linear(f, dom.ffn_fc1)
                _write_linear(f, dom.ffn_fc2)
                _write_ln(f, dom.read_norm)
                _write_linear(f, dom.read_proj)
                f.write(struct.pack("<I", dom.transfer_rank))
                _write_linear(f, dom.transfer_u)
                _write_linear(f, dom.transfer_v)

                _write_adaln_block(f, dec)

            _write_ln(f, self.out_norm)
            _write_linear(f, self.out_proj)


def _write_adaln_block(f, b: AdaLNResBlock) -> None:
    _write_ln(f, b.norm1)
    _write_linear(f, b.fc1)
    _write_ln(f, b.norm2)
    _write_linear(f, b.fc2)
    _write_linear(f, b.ada)
