"""Next-Gen Blocker-Graph Cross-Range Set Transformer ValueNet (`PDRVN004`).

Matches `BlockerAttnValueNetModel` in `crates/pokedr-agent/src/value_net.rs` byte-for-byte.

Architecture innovations over `PDRVN003` (Two-Round DeepSet):
1. **Exact 52-Card Blocker Hypergraph Message Passing (`O(N * D)`)**:
   Every combo `(c0, c1)` directly aggregates the exact reach-weighted Round-1 semantic
   embeddings of all opponent combos blocked by `c0` or `c1` via exact inclusion-exclusion
   (`S_opp[c0] + S_opp[c1] - r_opp[i] * h_opp[i]`), capturing card-removal interactions in
   learned latent space while remaining 100% suit-isomorphic and board-invariant.
2. **Measure-Consistent Reach-Weighted Set Transformer Pooling (`PMA`, `K` tokens/side)**:
   Compresses OOP and IP ranges into `K` learned semantic range tokens each (`2K` total, e.g.
   `K=8 -> 16` tokens) using probability-weighted attention `alpha_{k,j} ~ w_j * exp(q_k . k_j / sqrt(d))`,
   so zero-reach combos have strictly zero effect and range scaling / combo splitting is invariant.
3. **Full `2K x 2K` Cross-Range Multi-Head Self-Attention + FFN Transformer Block**:
   All `2K` OOP+IP tokens interact directly (e.g. nuts vs bluff-catchers vs high-volatility draws).
4. **Per-Combo Cross-Attention Readout (`O(N * 2K * D)`)**:
   Each active combo dynamically queries the `2K` contextualized range tokens instead of adding
   one static pooled vector, fused with its exact blocker message before Round-2 residual decoding
   over analytical showdown equity.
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

PDRVN4_MAGIC = b"PDRVN004"


def _write_tensor_f32(f, t: torch.Tensor) -> None:
    arr = t.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    f.write(arr.tobytes())


class BlockerAttnValueNet(nn.Module):
    def __init__(
        self,
        global_h: int = 384,
        global_blocks: int = 4,
        context_dim: int = 192,
        combo_h: int = 64,
        num_tokens: int = 8,
        num_heads: int = 4,
        street_tag: int = 3,
    ) -> None:
        super().__init__()
        if combo_h % num_heads != 0:
            raise ValueError(f"combo_h={combo_h} must be divisible by num_heads={num_heads}")
        self.global_in = EQV2_GLOBAL_DIM
        self.combo_in = EQV2_COMBO_DIM
        self.global_h = global_h
        self.context_dim = context_dim
        self.combo_h = combo_h
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        self.head_dim = combo_h // num_heads
        self.street_tag = street_tag

        # 1. Global encoder (exact parity with PDRVN003)
        self.g_in_proj = nn.Linear(EQV2_GLOBAL_DIM, global_h)
        self.g_in_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_blocks = nn.ModuleList([ResBlock(global_h) for _ in range(global_blocks)])
        self.g_out_norm = nn.LayerNorm(global_h, eps=1e-5)
        self.g_out_proj = nn.Linear(global_h, context_dim)

        # 2. Round-1 combo encoder
        self.c1_g_proj = nn.Linear(context_dim, combo_h)
        self.c1_f_proj = nn.Linear(EQV2_COMBO_DIM, combo_h)
        self.c1_in_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.c1_block = ResBlock(combo_h)

        # 3. Exact 52-card Blocker Hypergraph message projection
        self.blk_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.blk_proj = nn.Linear(combo_h, combo_h)

        # 4. Measure-Consistent Reach-Weighted Set Transformer Pooling (PMA)
        self.pma_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.pma_k_proj = nn.Linear(combo_h, combo_h)
        self.pma_v_proj = nn.Linear(combo_h, combo_h)
        self.pma_q_oop = nn.Parameter(torch.randn(num_tokens, combo_h) * (1.0 / math.sqrt(combo_h)))
        self.pma_q_ip = nn.Parameter(torch.randn(num_tokens, combo_h) * (1.0 / math.sqrt(combo_h)))
        self.pma_o_proj = nn.Linear(combo_h, combo_h)

        # 5. Cross-Range 2K x 2K Transformer Block (Pre-LN MHA + SiLU FFN)
        self.tok_attn_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.tok_q_proj = nn.Linear(combo_h, combo_h)
        self.tok_k_proj = nn.Linear(combo_h, combo_h)
        self.tok_v_proj = nn.Linear(combo_h, combo_h)
        self.tok_o_proj = nn.Linear(combo_h, combo_h)
        self.tok_ffn_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.tok_ffn_fc1 = nn.Linear(combo_h, combo_h * 2)
        self.tok_ffn_fc2 = nn.Linear(combo_h * 2, combo_h)

        # 6. Per-Combo Cross-Attention Readout over the 2K contextualized range tokens
        self.xattn_kv_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.xattn_k_proj = nn.Linear(combo_h, combo_h)
        self.xattn_v_proj = nn.Linear(combo_h, combo_h)
        self.xattn_q_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.xattn_q_proj = nn.Linear(combo_h, combo_h)
        self.xattn_o_proj = nn.Linear(combo_h, combo_h)

        # 7. Round-2 combo decoder + zero-init residual head -> exact showdown equity at epoch 0
        self.c2_block = ResBlock(combo_h)
        self.c2_out_norm = nn.LayerNorm(combo_h, eps=1e-5)
        self.c2_out_proj = nn.Linear(combo_h, 1)

        nn.init.zeros_(self.c2_out_proj.weight)
        nn.init.zeros_(self.c2_out_proj.bias)

    def _blocker_hypergraph(
        self,
        opp_r: torch.Tensor,     # [B, 1326]
        opp_emb: torch.Tensor,   # [B, 1326, D]
        c0: torch.Tensor,        # [1326]
        c1: torch.Tensor,        # [1326]
    ) -> torch.Tensor:
        """Exact inclusion-exclusion 52-card blocker message for every combo `[B, 1326, D]`."""
        bsz, _, dim = opp_emb.shape
        weighted = opp_emb * opp_r.unsqueeze(-1)  # [B, 1326, D]
        card_emb = torch.zeros((bsz, 52, dim), device=opp_emb.device, dtype=opp_emb.dtype)
        card_emb.index_add_(1, c0, weighted)
        card_emb.index_add_(1, c1, weighted)

        card_mass = torch.zeros((bsz, 52), device=opp_r.device, dtype=opp_r.dtype)
        card_mass.index_add_(1, c0, opp_r)
        card_mass.index_add_(1, c1, opp_r)

        b_vec = card_emb[:, c0, :] + card_emb[:, c1, :] - weighted
        b_mass = (card_mass[:, c0] + card_mass[:, c1] - opp_r).clamp_min(0.0)
        valid = (b_mass > 1e-6).to(opp_emb.dtype).unsqueeze(-1)
        blk_emb = (b_vec / b_mass.clamp_min(1e-6).unsqueeze(-1)) * valid
        return self.blk_proj(self.blk_norm(blk_emb))

    def _pma_pool(
        self,
        q_seed: torch.Tensor,    # [K, D]
        c_emb: torch.Tensor,     # [B, N, D]
        w_norm: torch.Tensor,    # [B, N] (sum=1, >=0)
    ) -> torch.Tensor:
        """Measure-consistent reach-weighted multi-head Set Transformer pooling `[B, K, D]`."""
        bsz, n_combos, dim = c_emb.shape
        k_tok = self.num_tokens
        n_h = self.num_heads
        d_h = self.head_dim
        scale = 1.0 / math.sqrt(d_h)

        cn = self.pma_norm(c_emb)
        k_mat = self.pma_k_proj(cn).view(bsz, n_combos, n_h, d_h).permute(0, 2, 1, 3)  # [B, H, N, d]
        v_mat = self.pma_v_proj(cn).view(bsz, n_combos, n_h, d_h).permute(0, 2, 1, 3)  # [B, H, N, d]
        q_mat = q_seed.view(1, k_tok, n_h, d_h).permute(0, 2, 1, 3)                    # [1, H, K, d]

        # Compute scores in FP32 for exact numerical stability & Rust parity
        scores = torch.matmul(q_mat.float(), k_mat.float().transpose(-2, -1)) * scale  # [B, H, K, N]
        w_f = w_norm.float().unsqueeze(1).unsqueeze(2)                                 # [B, 1, 1, N]
        active = w_f > 1e-12
        scores = scores.masked_fill(~active, -1e9)
        m = scores.max(dim=-1, keepdim=True).values
        # Zero-reach combos get strictly 0 weight!
        a = torch.where(active, w_f * torch.exp((scores - m).clamp(-60.0, 0.0)), torch.zeros_like(scores))
        denom = a.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attn = (a / denom).to(v_mat.dtype)                                             # [B, H, K, N]

        pooled = torch.matmul(attn, v_mat).permute(0, 2, 1, 3).reshape(bsz, k_tok, dim)
        return self.pma_o_proj(pooled) + q_seed.unsqueeze(0)

    def forward(
        self,
        g_in: torch.Tensor,       # [B, 52]
        f_oop: torch.Tensor,      # [B, 1326, 16]
        f_ip: torch.Tensor,       # [B, 1326, 16]
        eq_oop: torch.Tensor,     # [B, 1326]
        eq_ip: torch.Tensor,      # [B, 1326]
        oop_r: torch.Tensor,      # [B, 1326] (normalized marginal, sum=1)
        ip_r: torch.Tensor,       # [B, 1326] (normalized marginal, sum=1)
        w_oop: torch.Tensor,      # [B, 1326] = oop_r * m_ip
        w_ip: torch.Tensor,       # [B, 1326] = ip_r * m_oop
        combo_cards: torch.Tensor,  # [1326, 2]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = g_in.shape[0]
        dim = self.combo_h
        n_h = self.num_heads
        d_h = self.head_dim
        scale = 1.0 / math.sqrt(d_h)

        # 1. Global context
        h = F.silu(self.g_in_norm(self.g_in_proj(g_in)))
        for blk in self.g_blocks:
            h = blk(h)
        ctx = self.g_out_proj(self.g_out_norm(h))
        g1 = self.c1_g_proj(ctx).unsqueeze(1)  # [B, 1, D]

        # 2. Round-1 per-combo embeddings
        f_all = torch.cat([f_oop, f_ip], dim=1)  # [B, 2652, 16]
        c1_all = self.c1_block(F.silu(self.c1_in_norm(self.c1_f_proj(f_all) + g1)))
        c1_oop = c1_all[:, :NUM_COMBOS]
        c1_ip = c1_all[:, NUM_COMBOS:]

        # 3. Exact 52-Card Blocker Hypergraph Message Passing
        c0_idx = combo_cards[:, 0]
        c1_idx = combo_cards[:, 1]
        blk_oop = self._blocker_hypergraph(ip_r, c1_ip, c0_idx, c1_idx)
        blk_ip = self._blocker_hypergraph(oop_r, c1_oop, c0_idx, c1_idx)
        blk_all = torch.cat([blk_oop, blk_ip], dim=1)  # [B, 2652, D]

        # 4. Measure-Consistent Set Transformer Pooling (K OOP + K IP = 2K range tokens)
        wo_norm = w_oop / w_oop.sum(dim=1, keepdim=True).clamp_min(1e-8)
        wi_norm = w_ip / w_ip.sum(dim=1, keepdim=True).clamp_min(1e-8)
        t_oop = self._pma_pool(self.pma_q_oop, c1_oop, wo_norm)
        t_ip = self._pma_pool(self.pma_q_ip, c1_ip, wi_norm)
        tokens = torch.cat([t_oop, t_ip], dim=1)  # [B, 2K, D]
        n_tok = tokens.shape[1]

        # 5. Cross-Range 2K x 2K Transformer Block (MHA + FFN)
        tn = self.tok_attn_norm(tokens)
        tq = self.tok_q_proj(tn).view(bsz, n_tok, n_h, d_h).permute(0, 2, 1, 3)
        tk = self.tok_k_proj(tn).view(bsz, n_tok, n_h, d_h).permute(0, 2, 1, 3)
        tv = self.tok_v_proj(tn).view(bsz, n_tok, n_h, d_h).permute(0, 2, 1, 3)
        t_scores = torch.matmul(tq.float(), tk.float().transpose(-2, -1)) * scale
        t_attn = F.softmax(t_scores, dim=-1).to(tv.dtype)
        t_out = torch.matmul(t_attn, tv).permute(0, 2, 1, 3).reshape(bsz, n_tok, dim)
        tokens = tokens + self.tok_o_proj(t_out)

        tn2 = self.tok_ffn_norm(tokens)
        tokens = tokens + self.tok_ffn_fc2(F.silu(self.tok_ffn_fc1(tn2)))

        # 6. Per-Combo Cross-Attention Readout over the 2K contextualized range tokens
        tkv = self.xattn_kv_norm(tokens)
        xk = self.xattn_k_proj(tkv).view(bsz, n_tok, n_h, d_h).permute(0, 2, 1, 3)  # [B, H, 2K, d]
        xv = self.xattn_v_proj(tkv).view(bsz, n_tok, n_h, d_h).permute(0, 2, 1, 3)  # [B, H, 2K, d]

        xq = self.xattn_q_proj(self.xattn_q_norm(c1_all)).view(bsz, 2 * NUM_COMBOS, n_h, d_h).permute(0, 2, 1, 3)
        x_scores = torch.matmul(xq.float(), xk.float().transpose(-2, -1)) * scale  # [B, H, 2652, 2K]
        x_attn = F.softmax(x_scores, dim=-1).to(xv.dtype)
        x_out = torch.matmul(x_attn, xv).permute(0, 2, 1, 3).reshape(bsz, 2 * NUM_COMBOS, dim)
        x_msg = self.xattn_o_proj(x_out)

        # 7. Round-2 residual decoder + analytical showdown equity skip
        c2 = self.c2_block(c1_all + x_msg + blk_all)
        delta = self.c2_out_proj(self.c2_out_norm(c2)).squeeze(-1)
        return eq_oop + delta[:, :NUM_COMBOS], eq_ip + delta[:, NUM_COMBOS:]

    @torch.no_grad()
    def export_pdrvn4(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRVN4_MAGIC)
            f.write(
                struct.pack(
                    "<9I",
                    self.global_in,
                    self.combo_in,
                    self.global_h,
                    len(self.g_blocks),
                    self.context_dim,
                    self.combo_h,
                    self.num_tokens,
                    self.num_heads,
                    self.street_tag,
                )
            )
            # 1. Global encoder
            _write_linear(f, self.g_in_proj)
            _write_ln(f, self.g_in_norm)
            for b in self.g_blocks:
                _write_ln(f, b.norm1)
                _write_linear(f, b.fc1)
                _write_ln(f, b.norm2)
                _write_linear(f, b.fc2)
            _write_ln(f, self.g_out_norm)
            _write_linear(f, self.g_out_proj)

            # 2. Round-1 combo encoder
            _write_linear(f, self.c1_g_proj)
            _write_linear(f, self.c1_f_proj)
            _write_ln(f, self.c1_in_norm)
            _write_ln(f, self.c1_block.norm1)
            _write_linear(f, self.c1_block.fc1)
            _write_ln(f, self.c1_block.norm2)
            _write_linear(f, self.c1_block.fc2)

            # 3. Blocker hypergraph
            _write_ln(f, self.blk_norm)
            _write_linear(f, self.blk_proj)

            # 4. PMA
            _write_ln(f, self.pma_norm)
            _write_linear(f, self.pma_k_proj)
            _write_linear(f, self.pma_v_proj)
            _write_tensor_f32(f, self.pma_q_oop)
            _write_tensor_f32(f, self.pma_q_ip)
            _write_linear(f, self.pma_o_proj)

            # 5. Token Transformer block
            _write_ln(f, self.tok_attn_norm)
            _write_linear(f, self.tok_q_proj)
            _write_linear(f, self.tok_k_proj)
            _write_linear(f, self.tok_v_proj)
            _write_linear(f, self.tok_o_proj)
            _write_ln(f, self.tok_ffn_norm)
            _write_linear(f, self.tok_ffn_fc1)
            _write_linear(f, self.tok_ffn_fc2)

            # 6. Per-Combo Cross-Attention Readout
            _write_ln(f, self.xattn_kv_norm)
            _write_linear(f, self.xattn_k_proj)
            _write_linear(f, self.xattn_v_proj)
            _write_ln(f, self.xattn_q_norm)
            _write_linear(f, self.xattn_q_proj)
            _write_linear(f, self.xattn_o_proj)

            # 7. Round-2 decoder
            _write_ln(f, self.c2_block.norm1)
            _write_linear(f, self.c2_block.fc1)
            _write_ln(f, self.c2_block.norm2)
            _write_linear(f, self.c2_block.fc2)
            _write_ln(f, self.c2_out_norm)
            _write_linear(f, self.c2_out_proj)
