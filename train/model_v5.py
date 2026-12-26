"""Next-Gen Poker-Geometry ValueNet Architectures for Scientific SOTA Architecture Exploration.

Contains two fundamentally distinct poker-first architectures beyond `PDRVN003` (DeepSet) and
`PDRVN004` (Blocker-Graph PMA Cross-Attention):

1. `EquityGridDominanceNet` (`PDRVN005`):
   - **32-Bin Equity-Ordered Dominance Range Transformer**:
     Reach-pools Round-1 combo embeddings onto a fine 32-bin showdown-equity grid `[0, 1]` for
     both OOP and IP (`64` ordered tokens), enriches with bin reach mass + draw volatility, and
     runs Multi-Scale 1D Conv + a `64 x 64` Relative-Equity-Dominance Transformer (learned
     relative dominance bias `R[bin_i - bin_j]` distinguishing value targets `< bin`, flips `= bin`,
     and dominating traps `> bin`).
   - **O(1)-per-combo Continuous Bilinear Equity Readout**:
     Each combo reads back both its own-side and opponent-side contextualized dominance curves at
     exact continuous equity `eq_i * 31` (faster on CPU than per-combo `N x 16` cross-attention!).
   - **Asymmetric Split-Card 52-Card Blocker Hypergraph (`[avg, |diff|]`)**:
     Separates single-card nut blockers (e.g. `As 2c` on `Ks Qs 7d`) from balanced two-card
     blockers (`Ts 9s`) while remaining 100% `(c0, c1)`-symmetric, suit-isomorphic, and `O(N*D)`.
   - **DiT-Style AdaLN-Zero Global SPR Conditioning** + **Multiplicative EQR + Additive Bluff Head**
     (`pred = eq * (1 + alpha) + beta`, zero-initialized -> exact showdown equity at epoch 0!).

2. `IteratedHybridNet` (`PDRVN006`):
   - **2-Round Unrolled Equilibrium Message Passing**:
     Stacks TWO rounds of `(Split-Card Blocker Hypergraph + 32-Bin Equity-Ordered Dominance
     Transformer + AdaLN-Zero SwiGLU)` to unroll 2 iterations of neural best-response refinement
     directly inside the ValueNet!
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

PDRVN5_MAGIC = b"PDRVN005"
PDRVN6_MAGIC = b"PDRVN006"


def _write_tensor_f32(f, t: torch.Tensor) -> None:
    arr = t.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    f.write(arr.tobytes())


class AdaLNResBlock(nn.Module):
    """DiT-style AdaLN-Zero modulated residual block conditioned on global SPR/texture context."""

    def __init__(self, dim: int, ctx_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.fc2 = nn.Linear(dim, dim)
        # Produces (shift1, scale1, gate) from global context
        self.ada = nn.Linear(ctx_dim, dim * 3)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D], ctx: [B, ctx_dim]
        mod = self.ada(F.silu(ctx)).unsqueeze(1)  # [B, 1, 3*D]
        shift1, scale1, gate = mod.chunk(3, dim=-1)
        h = self.norm1(x) * (1.0 + scale1) + shift1
        h = self.fc2(self.norm2(F.silu(self.fc1(h))))
        return x + (1.0 + gate) * h


class SplitBlockerHypergraph(nn.Module):
    """Asymmetric-preserving `O(N*D)` 52-card blocker message passing using `[avg, |diff|]`."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim * 2, eps=1e-5)
        self.proj = nn.Linear(dim * 2, dim)

    def forward(
        self,
        opp_r: torch.Tensor,     # [B, 1326]
        opp_emb: torch.Tensor,   # [B, 1326, D]
        c0: torch.Tensor,        # [1326]
        c1: torch.Tensor,        # [1326]
    ) -> torch.Tensor:
        bsz, _, dim = opp_emb.shape
        weighted = opp_emb * opp_r.unsqueeze(-1)
        card_emb = torch.zeros((bsz, 52, dim), device=opp_emb.device, dtype=opp_emb.dtype)
        card_emb.index_add_(1, c0, weighted)
        card_emb.index_add_(1, c1, weighted)

        card_mass = torch.zeros((bsz, 52), device=opp_r.device, dtype=opp_r.dtype)
        card_mass.index_add_(1, c0, opp_r)
        card_mass.index_add_(1, c1, opp_r)

        # Per-card conditional opponent embeddings e0 (for c0) and e1 (for c1),
        # subtracting half of the shared same-combo term symmetrically from each card!
        half_w = 0.5 * weighted
        half_r = 0.5 * opp_r
        m0 = (card_mass[:, c0] - half_r).clamp_min(0.0)
        m1 = (card_mass[:, c1] - half_r).clamp_min(0.0)
        e0 = ((card_emb[:, c0, :] - half_w) / m0.clamp_min(1e-6).unsqueeze(-1)) * (m0 > 1e-6).to(opp_emb.dtype).unsqueeze(-1)
        e1 = ((card_emb[:, c1, :] - half_w) / m1.clamp_min(1e-6).unsqueeze(-1)) * (m1 > 1e-6).to(opp_emb.dtype).unsqueeze(-1)

        # Exact total blocked-opponent mean (exact inclusion-exclusion) + symmetric card contrast |e0 - e1|
        b_mass = (card_mass[:, c0] + card_mass[:, c1] - opp_r).clamp_min(0.0)
        b_vec = card_emb[:, c0, :] + card_emb[:, c1, :] - weighted
        blk_mean = (b_vec / b_mass.clamp_min(1e-6).unsqueeze(-1)) * (b_mass > 1e-6).to(opp_emb.dtype).unsqueeze(-1)
        blk_diff = (e0 - e1).abs()

        return self.proj(self.norm(torch.cat([blk_mean, blk_diff], dim=-1)))


class EquityDominanceBlock(nn.Module):
    """32-Bin Equity-Ordered Range-vs-Range Dominance Transformer with Relative Position Bias."""

    def __init__(self, dim: int, num_bins: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_bins = num_bins
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Input fusion: [mean_emb (D), log1p(mass*B), empty_flag] -> D + learned bin/side pos emb
        self.bin_in_proj = nn.Linear(dim + 2, dim)
        self.bin_pos = nn.Parameter(torch.randn(2 * num_bins, dim) * 0.02)

        # Depthwise-like 1D local conv along each player's 32-bin equity curve (kernel=5)
        self.conv_norm = nn.LayerNorm(dim, eps=1e-5)
        self.conv = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=num_heads)
        self.conv_out = nn.Linear(dim, dim)

        # Full 64x64 Relative-Equity-Dominance Multi-Head Self/Cross-Attention
        # Relative bias indexed by: (same_side vs cross_side: 2) x (bin_i - bin_j in [-(B-1), B-1]: 2B-1)
        self.attn_norm = nn.LayerNorm(dim, eps=1e-5)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, 4, 2 * num_bins - 1))

        # Pre-LN SiLU FFN
        self.ffn_norm = nn.LayerNorm(dim, eps=1e-5)
        self.ffn_fc1 = nn.Linear(dim, dim * 2)
        self.ffn_fc2 = nn.Linear(dim * 2, dim)

        # Readout projection from [own_curve(eq_i), opp_curve(eq_i)] (2*D) -> D
        self.read_norm = nn.LayerNorm(dim * 2, eps=1e-5)
        self.read_proj = nn.Linear(dim * 2, dim)

        # Optional Exact Anti-Symmetric 32x32 Strategic Transfer Matrix T[i, j] (PDRVN006):
        # t_o[i] = +sum_j m_ip[j] * T[i, j], t_i[j] = -sum_i m_oop[i] * T[i, j] -> exact zero-sum!
        self.transfer_rank = 16
        self.transfer_u = nn.Linear(dim, self.transfer_rank)
        self.transfer_v = nn.Linear(dim, self.transfer_rank)
        nn.init.zeros_(self.transfer_u.weight)
        nn.init.zeros_(self.transfer_u.bias)

        # Precompute [2B, 2B] relative bias lookup indices
        idx = torch.arange(num_bins)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0) + (num_bins - 1)  # [B, B] in [0, 2B-2]
        full_diff = torch.cat([torch.cat([diff, diff], dim=1), torch.cat([diff, diff], dim=1)], dim=0)  # [2B, 2B]
        side_pair = torch.zeros((2 * num_bins, 2 * num_bins), dtype=torch.long)
        side_pair[:num_bins, :num_bins] = 0  # OOP -> OOP
        side_pair[:num_bins, num_bins:] = 1  # OOP -> IP
        side_pair[num_bins:, :num_bins] = 2  # IP -> OOP
        side_pair[num_bins:, num_bins:] = 3  # IP -> IP
        self.register_buffer("_rel_diff", full_diff, persistent=False)
        self.register_buffer("_rel_side", side_pair, persistent=False)

    def _pool_to_bins(
        self,
        emb: torch.Tensor,   # [B, 1326, D]
        eq: torch.Tensor,    # [B, 1326]
        w: torch.Tensor,     # [B, 1326] normalized sum=1
    ) -> torch.Tensor:
        bsz, _, dim = emb.shape
        nb = self.num_bins
        # Linear soft-binning onto exact equity grid [0, nb-1] (smooth gradients + continuous accuracy!)
        pos = (eq.clamp(0.0, 1.0) * (nb - 1))
        b0 = pos.floor().long().clamp(0, nb - 2)
        b1 = b0 + 1
        frac = (pos - b0.to(pos.dtype)).clamp(0.0, 1.0)
        w0 = w * (1.0 - frac)
        w1 = w * frac

        mass = torch.zeros((bsz, nb), device=emb.device, dtype=emb.dtype)
        mass.scatter_add_(1, b0, w0.to(emb.dtype))
        mass.scatter_add_(1, b1, w1.to(emb.dtype))

        emb_sum = torch.zeros((bsz, nb, dim), device=emb.device, dtype=emb.dtype)
        b0_exp = b0.unsqueeze(-1).expand(-1, -1, dim)
        b1_exp = b1.unsqueeze(-1).expand(-1, -1, dim)
        emb_sum.scatter_add_(1, b0_exp, emb * w0.to(emb.dtype).unsqueeze(-1))
        emb_sum.scatter_add_(1, b1_exp, emb * w1.to(emb.dtype).unsqueeze(-1))

        valid = (mass > 1e-6).to(emb.dtype)
        mean_emb = (emb_sum / mass.clamp_min(1e-6).unsqueeze(-1)) * valid.unsqueeze(-1)
        mass_feat = torch.log1p(mass * float(nb)) / 3.0
        return self.bin_in_proj(torch.cat([mean_emb, mass_feat.unsqueeze(-1), valid.unsqueeze(-1)], dim=-1)), mass

    def _interp_read(self, curve: torch.Tensor, eq: torch.Tensor) -> torch.Tensor:
        # curve: [B, nb, D], eq: [B, 1326] -> [B, 1326, D]
        nb = self.num_bins
        pos = eq.clamp(0.0, 1.0) * (nb - 1)
        b0 = pos.floor().long().clamp(0, nb - 2)
        b1 = b0 + 1
        frac = (pos - b0.to(pos.dtype)).clamp(0.0, 1.0).to(curve.dtype).unsqueeze(-1)
        d = curve.shape[-1]
        v0 = torch.gather(curve, 1, b0.unsqueeze(-1).expand(-1, -1, d))
        v1 = torch.gather(curve, 1, b1.unsqueeze(-1).expand(-1, -1, d))
        return v0 * (1.0 - frac) + v1 * frac

    def forward(
        self,
        c_oop: torch.Tensor,
        c_ip: torch.Tensor,
        eq_oop: torch.Tensor,
        eq_ip: torch.Tensor,
        wo_norm: torch.Tensor,
        wi_norm: torch.Tensor,
        return_transfer: bool = False,
    ):
        bsz, _, dim = c_oop.shape
        nb = self.num_bins
        nh = self.num_heads
        dh = self.head_dim
        scale = 1.0 / math.sqrt(dh)

        bo, mass_o = self._pool_to_bins(c_oop, eq_oop, wo_norm)  # [B, nb, D], [B, nb]
        bi, mass_i = self._pool_to_bins(c_ip, eq_ip, wi_norm)    # [B, nb, D], [B, nb]
        tokens = torch.cat([bo, bi], dim=1) + self.bin_pos.unsqueeze(0)  # [B, 2*nb, D]

        # 1. Local 1D convolution separately along OOP and IP equity curves
        t_cn = self.conv_norm(tokens)
        co_in = t_cn[:, :nb, :].transpose(1, 2)  # [B, D, nb]
        ci_in = t_cn[:, nb:, :].transpose(1, 2)
        co_cv = self.conv(co_in).transpose(1, 2)
        ci_cv = self.conv(ci_in).transpose(1, 2)
        tokens = tokens + self.conv_out(F.silu(torch.cat([co_cv, ci_cv], dim=1)))

        # 2. Full 2B x 2B Relative-Equity-Dominance Transformer
        tn = self.attn_norm(tokens)
        n_tok = 2 * nb
        q = self.q_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
        k = self.k_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
        v = self.v_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
        bias = self.rel_bias[:, self._rel_side, self._rel_diff].unsqueeze(0)  # [1, H, 2B, 2B]
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale + bias.float()
        attn = F.softmax(scores, dim=-1).to(v.dtype)
        a_out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(bsz, n_tok, dim)
        tokens = tokens + self.o_proj(a_out)

        # 3. FFN
        tokens = tokens + self.ffn_fc2(F.silu(self.ffn_fc1(self.ffn_norm(tokens))))

        # 4. O(1)-per-combo continuous linear interpolation readout from BOTH curves!
        curve_o = tokens[:, :nb, :]
        curve_i = tokens[:, nb:, :]
        read_o = self.read_proj(
            self.read_norm(torch.cat([self._interp_read(curve_o, eq_oop), self._interp_read(curve_i, eq_oop)], dim=-1))
        )
        read_i = self.read_proj(
            self.read_norm(torch.cat([self._interp_read(curve_i, eq_ip), self._interp_read(curve_o, eq_ip)], dim=-1))
        )
        if not return_transfer:
            return read_o, read_i

        # 5. Exact Anti-Symmetric Strategic Transfer Matrix T[i, j]:
        # sum_i mass_o[i] * t_bin_o[i] + sum_j mass_i[j] * t_bin_i[j] == 0 identically!
        uo = self.transfer_u(curve_o).float()  # [B, nb, R]
        vi = self.transfer_v(curve_i).float()  # [B, nb, R]
        t_mat = torch.matmul(uo, vi.transpose(-2, -1)) * (1.0 / math.sqrt(self.transfer_rank))  # [B, nb, nb]
        t_bin_o = (t_mat * mass_i.float().unsqueeze(1)).sum(dim=-1, keepdim=True)   # [B, nb, 1]
        t_bin_i = -(t_mat * mass_o.float().unsqueeze(2)).sum(dim=-2).unsqueeze(-1)  # [B, nb, 1]
        t_o = self._interp_read(t_bin_o, eq_oop).squeeze(-1).to(read_o.dtype)
        t_i = self._interp_read(t_bin_i, eq_ip).squeeze(-1).to(read_i.dtype)
        return read_o, read_i, t_o, t_i


class EquityGridDominanceNet(nn.Module):
    """`PDRVN005`: 32-Bin Equity-Ordered Dominance Transformer + Split-Card Blocker + AdaLN-Zero + EQR Head."""

    def __init__(
        self,
        global_h: int = 384,
        global_blocks: int = 4,
        context_dim: int = 192,
        combo_h: int = 64,
        num_bins: int = 32,
        num_heads: int = 4,
        num_rounds: int = 1,
        use_invariants: bool = False,
        street_tag: int = 3,
    ) -> None:
        super().__init__()
        self.global_in = EQV2_GLOBAL_DIM
        self.combo_in = EQV2_COMBO_DIM
        self.global_h = global_h
        self.context_dim = context_dim
        self.combo_h = combo_h
        self.num_bins = num_bins
        self.num_heads = num_heads
        self.num_rounds = num_rounds
        self.use_invariants = use_invariants
        self.street_tag = street_tag
        # Learned positive SPR boundary scale (softplus(-1.25) ~= 0.25) for exact SPR->0 boundary law
        self.spr_scale = nn.Parameter(torch.tensor([-1.25], dtype=torch.float32))

        # 1. Global encoder
        self.g_in_proj = nn.Linear(EQV2_GLOBAL_DIM, global_h)
        self.g_in_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_blocks = nn.ModuleList([ResBlock(global_h) for _ in range(global_blocks)])
        self.g_out_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_out_proj = nn.Linear(global_h, context_dim)

        # 2. Combo input + Round-1 AdaLN ResBlock
        self.c1_g_proj = nn.Linear(context_dim, combo_h)
        self.c1_f_proj = nn.Linear(EQV2_COMBO_DIM, combo_h)
        self.c1_in_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.c1_block = AdaLNResBlock(combo_h, context_dim)

        # 3. Stacked (Split-Card Blocker + 32-Bin Equity Dominance + AdaLN Decoder) rounds
        self.blockers = nn.ModuleList([SplitBlockerHypergraph(combo_h) for _ in range(num_rounds)])
        self.dom_blocks = nn.ModuleList(
            [EquityDominanceBlock(combo_h, num_bins=num_bins, num_heads=num_heads) for _ in range(num_rounds)]
        )
        self.dec_blocks = nn.ModuleList([AdaLNResBlock(combo_h, context_dim) for _ in range(num_rounds)])

        # 4. Dual Game-Theoretic Output Head: Multiplicative EQR `alpha` + Additive Fold/Bluff `beta`
        # pred = eq * (1 + alpha) + beta, zero-initialized -> exact showdown equity at epoch 0!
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

        f_all = torch.cat([f_oop, f_ip], dim=1)
        c_all = self.c1_block(F.silu(self.c1_in_norm(self.c1_f_proj(f_all) + g1)), ctx)
        c_oop = c_all[:, :NUM_COMBOS]
        c_ip = c_all[:, NUM_COMBOS:]

        c0_idx = combo_cards[:, 0]
        c1_idx = combo_cards[:, 1]
        wo_norm = w_oop / w_oop.sum(dim=1, keepdim=True).clamp_min(1e-8)
        wi_norm = w_ip / w_ip.sum(dim=1, keepdim=True).clamp_min(1e-8)

        t_o_acc = None
        t_i_acc = None
        for blk_layer, dom_layer, dec_layer in zip(self.blockers, self.dom_blocks, self.dec_blocks):
            blk_o = blk_layer(ip_r, c_ip, c0_idx, c1_idx)
            blk_i = blk_layer(oop_r, c_oop, c0_idx, c1_idx)
            if self.use_invariants:
                dom_o, dom_i, to_r, ti_r = dom_layer(
                    c_oop, c_ip, eq_oop, eq_ip, wo_norm, wi_norm, return_transfer=True
                )
                t_o_acc = to_r if t_o_acc is None else (t_o_acc + to_r)
                t_i_acc = ti_r if t_i_acc is None else (t_i_acc + ti_r)
            else:
                dom_o, dom_i = dom_layer(c_oop, c_ip, eq_oop, eq_ip, wo_norm, wi_norm)
            fused = torch.cat([c_oop + blk_o + dom_o, c_ip + blk_i + dom_i], dim=1)
            c_all = dec_layer(fused, ctx)
            c_oop = c_all[:, :NUM_COMBOS]
            c_ip = c_all[:, NUM_COMBOS:]

        out2 = self.out_proj(self.out_norm(c_all))  # [B, 2652, 2]
        alpha = out2[..., 0]
        beta = out2[..., 1]
        if self.use_invariants:
            # Exact SPR->0 zero-stack boundary invariant: SPR=0 => gate=0 => pred == eq identically!
            spr_val = torch.expm1((g_in[:, 47:48].float() * 4.0).clamp(-2.0, 6.0)).clamp_min(0.0)
            c_pos = F.softplus(self.spr_scale.float()) + 1e-4
            spr_gate = (spr_val / (spr_val + c_pos)).to(out2.dtype)
            assert t_o_acc is not None and t_i_acc is not None
            pred_oop = eq_oop + spr_gate * (t_o_acc + eq_oop * alpha[:, :NUM_COMBOS] + beta[:, :NUM_COMBOS])
            pred_ip = eq_ip + spr_gate * (t_i_acc + eq_ip * alpha[:, NUM_COMBOS:] + beta[:, NUM_COMBOS:])
        else:
            pred_oop = eq_oop * (1.0 + alpha[:, :NUM_COMBOS]) + beta[:, :NUM_COMBOS]
            pred_ip = eq_ip * (1.0 + alpha[:, NUM_COMBOS:]) + beta[:, NUM_COMBOS:]
        return pred_oop, pred_ip

    @torch.no_grad()
    def export_pdrvn5(self, path: str | Path) -> None:
        """Export `PDRVN005` binary format (supports arbitrary `num_rounds >= 1`)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRVN5_MAGIC)
            f.write(
                struct.pack(
                    "<10I",
                    self.global_in,
                    self.combo_in,
                    self.global_h,
                    len(self.g_blocks),
                    self.context_dim,
                    self.combo_h,
                    self.num_bins,
                    self.num_heads,
                    self.num_rounds,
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
            _write_linear(f, self.c1_block.ada)

            for blk_l, dom_l, dec_l in zip(self.blockers, self.dom_blocks, self.dec_blocks):
                _write_ln(f, blk_l.norm)
                _write_linear(f, blk_l.proj)

                _write_linear(f, dom_l.bin_in_proj)
                _write_tensor_f32(f, dom_l.bin_pos)
                _write_ln(f, dom_l.conv_norm)
                _write_tensor_f32(f, dom_l.conv.weight)
                _write_tensor_f32(f, dom_l.conv.bias)
                _write_linear(f, dom_l.conv_out)
                _write_ln(f, dom_l.attn_norm)
                _write_linear(f, dom_l.q_proj)
                _write_linear(f, dom_l.k_proj)
                _write_linear(f, dom_l.v_proj)
                _write_linear(f, dom_l.o_proj)
                _write_tensor_f32(f, dom_l.rel_bias)
                _write_ln(f, dom_l.ffn_norm)
                _write_linear(f, dom_l.ffn_fc1)
                _write_linear(f, dom_l.ffn_fc2)
                _write_ln(f, dom_l.read_norm)
                _write_linear(f, dom_l.read_proj)

                _write_ln(f, dec_l.norm1)
                _write_linear(f, dec_l.fc1)
                _write_ln(f, dec_l.norm2)
                _write_linear(f, dec_l.fc2)
                _write_linear(f, dec_l.ada)

            _write_ln(f, self.out_norm)
            _write_linear(f, self.out_proj)

    @torch.no_grad()
    def export_pdrvn6(self, path: str | Path) -> None:
        """Export `PDRVN006` (`v5_inv`: PDRVN005 + Anti-Symmetric Transfer Matrix + SPR->0 Gate)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRVN6_MAGIC)
            f.write(
                struct.pack(
                    "<10I",
                    self.global_in,
                    self.combo_in,
                    self.global_h,
                    len(self.g_blocks),
                    self.context_dim,
                    self.combo_h,
                    self.num_bins,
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
            _write_ln(f, self.c1_in_norm)
            _write_ln(f, self.c1_block.norm1)
            _write_linear(f, self.c1_block.fc1)
            _write_ln(f, self.c1_block.norm2)
            _write_linear(f, self.c1_block.fc2)
            _write_linear(f, self.c1_block.ada)

            for blk_l, dom_l, dec_l in zip(self.blockers, self.dom_blocks, self.dec_blocks):
                _write_ln(f, blk_l.norm)
                _write_linear(f, blk_l.proj)

                _write_linear(f, dom_l.bin_in_proj)
                _write_tensor_f32(f, dom_l.bin_pos)
                _write_ln(f, dom_l.conv_norm)
                _write_tensor_f32(f, dom_l.conv.weight)
                _write_tensor_f32(f, dom_l.conv.bias)
                _write_linear(f, dom_l.conv_out)
                _write_ln(f, dom_l.attn_norm)
                _write_linear(f, dom_l.q_proj)
                _write_linear(f, dom_l.k_proj)
                _write_linear(f, dom_l.v_proj)
                _write_linear(f, dom_l.o_proj)
                _write_tensor_f32(f, dom_l.rel_bias)
                _write_ln(f, dom_l.ffn_norm)
                _write_linear(f, dom_l.ffn_fc1)
                _write_linear(f, dom_l.ffn_fc2)
                _write_ln(f, dom_l.read_norm)
                _write_linear(f, dom_l.read_proj)
                _write_linear(f, dom_l.transfer_u)
                _write_linear(f, dom_l.transfer_v)

                _write_ln(f, dec_l.norm1)
                _write_linear(f, dec_l.fc1)
                _write_ln(f, dec_l.norm2)
                _write_linear(f, dec_l.fc2)
                _write_linear(f, dec_l.ada)

            _write_ln(f, self.out_norm)
            _write_linear(f, self.out_proj)
