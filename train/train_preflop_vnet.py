#!/usr/bin/env python3
"""Train the 1,755-Flop-Integrated Preflop ValueNet (`PreflopFlopAvgNet`, `PDRPFVN1`).

Matches `crates/pokedr-agent/src/preflop_vnet.rs` bit-for-bit:
  - Input: exact 169x169 equity table, (pot, eff_stack, sb_norm[169], bb_norm[169])
  - Architecture:
      * Global trunk (39 -> gh -> ResBlock -> ctx_silu, g_emb)
      * Round 1: f_proj(16->ch) + g_emb + class_emb[169] + seat_emb[2] -> LN -> SiLU -> AdaLNResBlock
      * 13-Rank Split Blocker Hypergraph (rank-weighted mean/abs-diff -> LN -> Linear)
      * Cross-Range Global Pool [mean_sb, mean_bb, std_sb, std_bb] -> MLP(4*ch->ch->ch)
      * 16-Bin Equity-Dominance Transformer (4-head rel-bias attn + FFN + linear readout)
        + Exact Anti-Symmetric Strategic Transfer T[i,j] = u_sb[i].v_bb[j] / sqrt(R)
      * Round 2: AdaLNResBlock(c_emb + blk + dom + pool_ctx) -> LN -> EQR Head
      * Exact SPR->0 Gate: eq + (spr / (spr + softplus(spr_scale) + 1e-4)) * (t + eq*alpha + beta)
  - Supports `--export-parity` to emit `work/pdrpfvn1_parity_test.pdrpfvn` + `work/pdrpfvn1_parity_ref.bin`
    for exact Rust unit test verification (`pdrpfvn_matches_pytorch_reference_if_present`).
"""

from __future__ import annotations

import argparse
import copy
import glob
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PDRPFDS_MAGIC = b"PDRPFDS1"
PDRPFDS2_MAGIC = b"PDRPFDS2"
PDRPFVN_MAGIC = b"PDRPFVN1"
PDRPFVN2_MAGIC = b"PDRPFVN2"
NUM_CLASSES = 169
PF_GLOBAL_DIM = 39
PF2_GLOBAL_DIM = 42
PF_CLASS_DIM = 16
PF2_SPR_ANCHORS = (0.3, 1.0, 3.0, 10.0, 30.0)
PF2_EQ_BIN_LO = 0.20
PF2_EQ_BIN_SPAN = 0.68
# Premium classes: AA(12), KK(11), QQ(10), JJ(9), AKs(90), AKo(168)
PREMIUM_CLASS_INDICES = (12, 11, 10, 9, 90, 168)


def class169_from_index(idx: int) -> tuple[int, int, bool]:
    if idx < 13:
        return idx, idx, False
    if idx < 91:
        suited = True
        rem = idx - 13
    else:
        suited = False
        rem = idx - 91
    h = 1
    while h * (h - 1) // 2 + h <= rem:
        h += 1
    l = rem - h * (h - 1) // 2
    return h, l, suited


def preflop_hu_percentile(h: int, l: int, suited: bool) -> float:
    if h == l:
        return float(np.clip(0.66 + 0.34 * ((h / 12.0) ** 0.85), 0.0, 1.0))
    gap = float(h - l)
    high_term = ((h / 12.0) ** 1.35) * 0.56
    low_term = ((l / 12.0) ** 1.15) * 0.24
    suited_bonus = 0.135 if suited else 0.0
    g_int = h - l
    if g_int == 1:
        conn_bonus = 0.085 if suited else 0.045
    elif g_int == 2:
        conn_bonus = 0.055 if suited else 0.020
    elif g_int == 3:
        conn_bonus = 0.030 if suited else 0.005
    else:
        conn_bonus = -(gap - 3.0) * 0.006
    wheel_bonus = 0.035 if (h == 12 and l <= 3) else 0.0
    prem_map = {
        (12, 11, True): 0.075,
        (12, 11, False): 0.115,
        (12, 10, True): 0.055,
        (12, 10, False): 0.080,
        (12, 9, True): 0.040,
        (11, 10, True): 0.045,
    }
    premium_bonus = prem_map.get((h, l, suited), 0.0)
    val = high_term + low_term + suited_bonus + conn_bonus + wheel_bonus + premium_bonus - 0.04
    return float(np.clip(val, 0.0, 0.992))


def build_static_tables():
    highs = np.zeros(NUM_CLASSES, dtype=np.int64)
    lows = np.zeros(NUM_CLASSES, dtype=np.int64)
    combo_counts = np.zeros(NUM_CLASSES, dtype=np.float32)
    is_pair = np.zeros(NUM_CLASSES, dtype=np.float32)
    is_suited = np.zeros(NUM_CLASSES, dtype=np.float32)
    is_bway = np.zeros(NUM_CLASSES, dtype=np.float32)
    is_ace = np.zeros(NUM_CLASSES, dtype=np.float32)
    static_feats = np.zeros((NUM_CLASSES, 8), dtype=np.float32)
    for c in range(NUM_CLASSES):
        h, l, suited = class169_from_index(c)
        highs[c] = h
        lows[c] = l
        pair = h == l
        cc = 6.0 if pair else (4.0 if suited else 12.0)
        combo_counts[c] = cc
        is_pair[c] = 1.0 if pair else 0.0
        is_suited[c] = 1.0 if suited else 0.0
        bway = (h >= 8 and l >= 8)
        is_bway[c] = 1.0 if bway else 0.0
        is_ace[c] = 1.0 if h == 12 else 0.0
        gap = h - l
        static_feats[c] = [
            1.0 if pair else 0.0,
            1.0 if suited else 0.0,
            h / 12.0,
            l / 12.0,
            gap / 12.0,
            1.0 / (1.0 + gap),
            1.0 if bway else 0.0,
            preflop_hu_percentile(h, l, suited),
        ]

    # Exact 169x169 non-colliding pair weights
    combos = []
    classes = []
    for i in range(52):
        r1, s1 = i // 4, i % 4
        for j in range(i + 1, 52):
            r2, s2 = j // 4, j % 4
            hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
            su = (hi != lo) and (s1 == s2)
            if hi == lo:
                ci = hi
            else:
                pidx = hi * (hi - 1) // 2 + lo
                ci = (13 + pidx) if su else (91 + pidx)
            combos.append((i, j))
            classes.append(ci)
    pw = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float32)
    c_arr = np.array(classes, dtype=np.int64)
    c0 = np.array([x[0] for x in combos], dtype=np.int64)
    c1 = np.array([x[1] for x in combos], dtype=np.int64)
    for idx in range(len(combos)):
        a, b = c0[idx], c1[idx]
        ok = (c0 != a) & (c0 != b) & (c1 != a) & (c1 != b)
        ca = c_arr[idx]
        np.add.at(pw[ca], c_arr[ok], 1.0)

    # Rank incidence matrix R[13, 169]: weight 1 for high, 1 for low (pairs get 2!)
    rank_inc = np.zeros((13, NUM_CLASSES), dtype=np.float32)
    for c in range(NUM_CLASSES):
        rank_inc[highs[c], c] += 1.0
        rank_inc[lows[c], c] += 1.0

    return highs, lows, combo_counts, is_pair, is_suited, is_bway, is_ace, static_feats, pw, rank_inc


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
    def __init__(self, ch: int, gh: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(ch)
        self.fc1 = nn.Linear(ch, ch)
        self.norm2 = nn.LayerNorm(ch)
        self.fc2 = nn.Linear(ch, ch)
        self.ada = nn.Linear(gh, ch * 3)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, ctx_silu: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C], ctx_silu: [B, gh]
        mod = self.ada(ctx_silu).unsqueeze(1)  # [B, 1, 3*C]
        shift, scale, gate = mod.chunk(3, dim=-1)
        h = self.norm1(x) * (1.0 + scale) + shift
        h = F.silu(self.fc1(h))
        h = self.fc2(self.norm2(h))
        return x + (1.0 + gate) * h


class PreflopFlopAvgNetTorch(nn.Module):
    def __init__(
        self,
        equity_169x169: np.ndarray,
        global_h: int = 192,
        combo_h: int = 96,
        num_bins: int = 16,
        num_heads: int = 4,
        transfer_rank: int = 16,
        version: int = 2,
    ):
        super().__init__()
        self.version = version
        self.global_h = global_h
        self.combo_h = combo_h
        self.num_bins = num_bins
        self.num_heads = num_heads
        self.transfer_rank = transfer_rank

        highs, lows, cc, is_p, is_s, is_bw, is_a, sf, pw, rank_inc = build_static_tables()
        self.register_buffer("equity_mat", torch.from_numpy(equity_169x169.astype(np.float32).reshape(169, 169)))
        self.register_buffer("pw_mat", torch.from_numpy(pw))
        self.register_buffer("highs", torch.from_numpy(highs))
        self.register_buffer("lows", torch.from_numpy(lows))
        self.register_buffer("combo_counts", torch.from_numpy(cc))
        self.register_buffer("is_pair", torch.from_numpy(is_p))
        self.register_buffer("is_suited", torch.from_numpy(is_s))
        self.register_buffer("is_bway", torch.from_numpy(is_bw))
        self.register_buffer("is_ace", torch.from_numpy(is_a))
        self.register_buffer("static_feats", torch.from_numpy(sf))
        self.register_buffer("rank_inc", torch.from_numpy(rank_inc))  # [13, 169]

        # Global trunk
        g_dim = PF2_GLOBAL_DIM if version >= 2 else PF_GLOBAL_DIM
        out_dim = 6 if version >= 2 else 2
        self.g_in_proj = nn.Linear(g_dim, global_h)
        self.g_in_norm = nn.LayerNorm(global_h)
        self.g_block = ResBlock(global_h)
        self.g_to_c = nn.Linear(global_h, combo_h)

        # Round 1
        self.c1_f_proj = nn.Linear(PF_CLASS_DIM, combo_h)
        self.class_emb = nn.Parameter(torch.randn(NUM_CLASSES, combo_h) * 0.02)
        self.seat_emb = nn.Parameter(torch.randn(2, combo_h) * 0.02)
        self.c1_in_norm = nn.LayerNorm(combo_h)
        self.c1_block = AdaLNResBlock(combo_h, global_h)

        # 13-Rank Split Blocker
        self.blk_norm = nn.LayerNorm(combo_h * 2)
        self.blk_proj = nn.Linear(combo_h * 2, combo_h)

        # Cross-Range Global Pool
        self.pool_norm = nn.LayerNorm(combo_h * 4)
        self.pool_fc1 = nn.Linear(combo_h * 4, combo_h)
        self.pool_fc2 = nn.Linear(combo_h, combo_h)

        # 16-Bin Equity Dominance Transformer + Anti-Symmetric Transfer
        self.bin_in_proj = nn.Linear(combo_h + 2, combo_h)
        self.bin_pos = nn.Parameter(torch.randn(2 * num_bins, combo_h) * 0.02)
        self.attn_norm = nn.LayerNorm(combo_h)
        self.q_proj = nn.Linear(combo_h, combo_h)
        self.k_proj = nn.Linear(combo_h, combo_h)
        self.v_proj = nn.Linear(combo_h, combo_h)
        self.o_proj = nn.Linear(combo_h, combo_h)
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, 4, 2 * num_bins - 1))
        self.ffn_norm = nn.LayerNorm(combo_h)
        self.ffn_fc1 = nn.Linear(combo_h, combo_h * 2)
        self.ffn_fc2 = nn.Linear(combo_h * 2, combo_h)
        self.read_norm = nn.LayerNorm(combo_h * 2)
        self.read_proj = nn.Linear(combo_h * 2, combo_h)
        self.transfer_u = nn.Linear(combo_h, transfer_rank)
        self.transfer_v = nn.Linear(combo_h, transfer_rank)

        # Round 2 AdaLN Decoder + EQR (v1) / 6-Basis SmoothSPR (v2) Head
        self.dec_block = AdaLNResBlock(combo_h, global_h)
        self.out_norm = nn.LayerNorm(combo_h)
        self.out_proj = nn.Linear(combo_h, out_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.spr_scale = nn.Parameter(torch.tensor(0.0))

        # Precompute relative dominance indices for [2*nb, 2*nb]
        n_tok = 2 * num_bins
        pair_idx = torch.zeros((n_tok, n_tok), dtype=torch.long)
        diff_idx = torch.zeros((n_tok, n_tok), dtype=torch.long)
        for i in range(n_tok):
            li, bi = i // num_bins, i % num_bins
            for j in range(n_tok):
                lj, bj = j // num_bins, j % num_bins
                pair_idx[i, j] = li * 2 + lj
                diff_idx[i, j] = bi + num_bins - 1 - bj
        self.register_buffer("rel_pair_idx", pair_idx)
        self.register_buffer("rel_diff_idx", diff_idx)

    @torch.no_grad()
    def encode_features(
        self,
        pot: torch.Tensor,       # [B]
        eff: torch.Tensor,       # [B]
        can_donk: torch.Tensor,  # [B] float 0.0/1.0
        sb_norm: torch.Tensor,   # [B, 169]
        bb_norm: torch.Tensor,   # [B, 169]
    ):
        B = sb_norm.shape[0]
        # Exact pair mass & equity
        m_bb = torch.matmul(bb_norm, self.pw_mat.t())  # [B, 169]
        m_sb = torch.matmul(sb_norm, self.pw_mat.t())  # [B, 169]
        pw_eq = self.pw_mat * self.equity_mat  # [169, 169]
        num_sb = torch.matmul(bb_norm, pw_eq.t())
        num_bb = torch.matmul(sb_norm, pw_eq.t())
        eq_sb = torch.where(m_bb > 1e-12, (num_sb / m_bb.clamp_min(1e-12)).clamp(0.0, 1.0), torch.full_like(m_bb, 0.5))
        eq_bb = torch.where(m_sb > 1e-12, (num_bb / m_sb.clamp_min(1e-12)).clamp(0.0, 1.0), torch.full_like(m_sb, 0.5))
        total_mass = (sb_norm * m_bb).sum(dim=-1)  # [B]

        def side_stats(norm, eq, m_opp):
            mc = norm * self.combo_counts.unsqueeze(0)  # [B, 169]
            active_frac = ((mc > 1e-7).float() * (self.combo_counts / 1326.0).unsqueeze(0)).sum(dim=-1)
            w = norm * m_opp
            w_tot = w.sum(dim=-1).clamp_min(1e-12)
            wn = w / w_tot.unsqueeze(-1)
            mean_eq = (wn * eq).sum(dim=-1)
            e2 = (wn * eq * eq).sum(dim=-1)
            std_eq = (e2 - mean_eq * mean_eq).clamp_min(0.0).sqrt()
            nut60 = (wn * (eq >= 0.60).float()).sum(dim=-1)
            nut70 = (wn * (eq >= 0.70).float()).sum(dim=-1)
            nut78 = (wn * (eq >= 0.78).float()).sum(dim=-1)
            pair_f = (mc * self.is_pair.unsqueeze(0)).sum(dim=-1)
            suit_f = (mc * self.is_suited.unsqueeze(0)).sum(dim=-1)
            bway_f = (mc * self.is_bway.unsqueeze(0)).sum(dim=-1)
            ace_f = (mc * self.is_ace.unsqueeze(0)).sum(dim=-1)
            conc = ((mc * mc).sum(dim=-1) * 169.0).clamp(0.0, 10.0) / 10.0

            # Quantiles via sorted equity
            sort_eq, sort_idx = torch.sort(eq, dim=-1)
            sort_w = torch.gather(wn, -1, sort_idx)
            cdf = torch.cumsum(sort_w, dim=-1)
            qs = []
            for q in (0.10, 0.25, 0.50, 0.75, 0.90):
                mask = cdf >= q
                has_any = mask.any(dim=-1)
                first_idx = mask.float().argmax(dim=-1)
                first_idx = torch.where(has_any, first_idx, torch.full_like(first_idx, NUM_CLASSES - 1))
                qv = torch.gather(sort_eq, -1, first_idx.unsqueeze(-1)).squeeze(-1)
                qs.append(qv)
            st = torch.stack(
                [active_frac, mean_eq, std_eq, qs[0], qs[1], qs[2], qs[3], qs[4],
                 nut60, nut70, pair_f, suit_f, bway_f, ace_f, conc],
                dim=-1,
            )
            return st, mean_eq, nut78

        sb_st, mean_sb, sb_nut78 = side_stats(sb_norm, eq_sb, m_bb)
        bb_st, mean_bb, bb_nut78 = side_stats(bb_norm, eq_bb, m_sb)

        pot_f = pot.clamp_min(1.0)
        eff_f = eff
        spr = eff_f / pot_f
        g_spr = torch.stack(
            [
                torch.log1p(spr) / 4.0,
                spr / (spr + 1.0),
                spr / (spr + 5.0),
                spr / (spr + 20.0),
                pot_f / (pot_f + 2.0 * eff_f).clamp_min(1.0),
            ],
            dim=-1,
        )
        g_contrast = torch.stack(
            [
                mean_sb - mean_bb,
                sb_st[:, 9] - bb_st[:, 9],
                torch.log((sb_st[:, 0] + 0.01) / (bb_st[:, 0] + 0.01)) / 4.0,
                total_mass.clamp(0.0, 1.5),
            ],
            dim=-1,
        )
        if self.version >= 2:
            g_v2 = torch.stack([can_donk.float(), sb_nut78, bb_nut78], dim=-1)
            g_in = torch.cat([g_spr, sb_st, bb_st, g_contrast, g_v2], dim=-1)  # [B, 42]
        else:
            g_in = torch.cat([g_spr, sb_st, bb_st, g_contrast], dim=-1)  # [B, 39]

        cc = self.combo_counts.unsqueeze(0)
        msb = sb_norm * cc
        mbb = bb_norm * cc
        sf = self.static_feats.unsqueeze(0).expand(B, -1, -1)  # [B, 169, 8]
        dyn_sb = torch.stack(
            [
                eq_sb,
                eq_sb * eq_sb,
                eq_bb,
                msb,
                torch.log1p(msb * 169.0) / 4.0,
                mbb,
                (m_bb / cc).clamp(0.0, 1.0),
                eq_sb - mean_sb.unsqueeze(-1),
            ],
            dim=-1,
        )
        dyn_bb = torch.stack(
            [
                eq_bb,
                eq_bb * eq_bb,
                eq_sb,
                mbb,
                torch.log1p(mbb * 169.0) / 4.0,
                msb,
                (m_sb / cc).clamp(0.0, 1.0),
                eq_bb - mean_bb.unsqueeze(-1),
            ],
            dim=-1,
        )
        f_sb = torch.cat([sf, dyn_sb], dim=-1)
        f_bb = torch.cat([sf, dyn_bb], dim=-1)
        return g_in, f_sb, f_bb, eq_sb, eq_bb, m_bb, m_sb, total_mass, spr

    def forward(
        self,
        pot: torch.Tensor,
        eff: torch.Tensor,
        can_donk: torch.Tensor,
        sb_norm: torch.Tensor,
        bb_norm: torch.Tensor,
        own_reach_mask_prob: float = 0.0,
    ):
        g_in, f_sb, f_bb, eq_sb, eq_bb, m_bb, m_sb, total_mass, spr = self.encode_features(
            pot, eff, can_donk, sb_norm, bb_norm
        )
        if self.training and own_reach_mask_prob > 0.0:
            # Random zero-reach masking on own-reach features f[..., 11:13] (`msb, log_msb`)
            # with explicit boost on premium classes (AA..JJ, AK) so 0%-reach evaluation has zero cliff!
            p_sb = torch.full((sb_norm.shape[0], NUM_CLASSES), own_reach_mask_prob, device=f_sb.device)
            p_bb = torch.full((bb_norm.shape[0], NUM_CLASSES), own_reach_mask_prob, device=f_bb.device)
            p_sb[:, PREMIUM_CLASS_INDICES] = min(0.40, own_reach_mask_prob * 2.5)
            p_bb[:, PREMIUM_CLASS_INDICES] = min(0.40, own_reach_mask_prob * 2.5)
            mk_sb = (torch.rand_like(p_sb) < p_sb).unsqueeze(-1)
            mk_bb = (torch.rand_like(p_bb) < p_bb).unsqueeze(-1)
            f_sb = f_sb.clone()
            f_bb = f_bb.clone()
            f_sb[..., 11:13] = torch.where(mk_sb, torch.zeros_like(f_sb[..., 11:13]), f_sb[..., 11:13])
            f_bb[..., 11:13] = torch.where(mk_bb, torch.zeros_like(f_bb[..., 11:13]), f_bb[..., 11:13])
        B = sb_norm.shape[0]
        ch = self.combo_h
        nb = self.num_bins
        nh = self.num_heads
        dh = ch // nh
        is_v2 = self.version >= 2

        def eq_to_bin_pos(eq_side: torch.Tensor) -> torch.Tensor:
            if is_v2:
                return ((eq_side - PF2_EQ_BIN_LO) / PF2_EQ_BIN_SPAN).clamp(0.0, 1.0) * float(nb - 1)
            return eq_side.clamp(0.0, 1.0) * float(nb - 1)

        # 1. Global trunk
        g_state = F.silu(self.g_in_norm(self.g_in_proj(g_in)))
        g_state = self.g_block(g_state)
        ctx_silu = F.silu(g_state)
        g_emb = self.g_to_c(ctx_silu)  # [B, C]

        # 2. Round 1 AdaLN per-class encoder
        h_sb = self.c1_f_proj(f_sb) + g_emb.unsqueeze(1) + self.class_emb.unsqueeze(0) + self.seat_emb[0].view(1, 1, ch)
        h_bb = self.c1_f_proj(f_bb) + g_emb.unsqueeze(1) + self.class_emb.unsqueeze(0) + self.seat_emb[1].view(1, 1, ch)
        c_sb = self.c1_block(F.silu(self.c1_in_norm(h_sb)), ctx_silu)
        c_bb = self.c1_block(F.silu(self.c1_in_norm(h_bb)), ctx_silu)

        # 3. 13-Rank Split Blocker Hypergraph
        def split_blocker(opp_norm, opp_emb):
            m = opp_norm * self.combo_counts.unsqueeze(0)  # [B, 169]
            r_mass = torch.matmul(m, self.rank_inc.t())  # [B, 13]
            r_emb = torch.matmul(self.rank_inc.unsqueeze(0), m.unsqueeze(-1) * opp_emb)  # [B, 13, C]
            r_mean = torch.where(
                r_mass.unsqueeze(-1) > 1e-6,
                r_emb / r_mass.clamp_min(1e-6).unsqueeze(-1),
                torch.zeros_like(r_emb),
            )
            eh = r_mean[:, self.highs, :]  # [B, 169, C]
            el = r_mean[:, self.lows, :]   # [B, 169, C]
            cat = torch.cat([0.5 * (eh + el), (eh - el).abs()], dim=-1)
            return self.blk_proj(self.blk_norm(cat))

        blk_sb = split_blocker(bb_norm, c_bb)
        blk_bb = split_blocker(sb_norm, c_sb)

        # 4. Cross-Range Global Pool
        inv_tm = 1.0 / total_mass.clamp_min(1e-12).unsqueeze(-1)
        w_sb = sb_norm * m_bb * inv_tm  # [B, 169]
        w_bb = bb_norm * m_sb * inv_tm  # [B, 169]
        mean_sb = (w_sb.unsqueeze(-1) * c_sb).sum(dim=1)
        mean_bb = (w_bb.unsqueeze(-1) * c_bb).sum(dim=1)
        std_sb = ((w_sb.unsqueeze(-1) * (c_sb - mean_sb.unsqueeze(1)).pow(2)).sum(dim=1) + 1e-6).sqrt()
        std_bb = ((w_bb.unsqueeze(-1) * (c_bb - mean_bb.unsqueeze(1)).pow(2)).sum(dim=1) + 1e-6).sqrt()
        pool_in = torch.cat([mean_sb, mean_bb, std_sb, std_bb], dim=-1)
        pool_ctx = self.pool_fc2(F.silu(self.pool_fc1(self.pool_norm(pool_in))))  # [B, C]

        # 5. 16-Bin Equity-Dominance Transformer + Exact Anti-Symmetric Strategic Transfer
        def soft_pool_bins(c_side, eq_side, w_side, mean_side):
            pos = eq_to_bin_pos(eq_side)
            b0 = pos.floor().clamp(0.0, float(nb - 2)).long()
            b1 = b0 + 1
            frac = (pos - b0.float()).clamp(0.0, 1.0)
            w0 = w_side * (1.0 - frac)
            w1 = w_side * frac
            bm = torch.zeros((B, nb), device=c_side.device, dtype=c_side.dtype)
            bm.scatter_add_(1, b0, w0)
            bm.scatter_add_(1, b1, w1)
            be = torch.zeros((B, nb, ch), device=c_side.device, dtype=c_side.dtype)
            be.scatter_add_(1, b0.unsqueeze(-1).expand(-1, -1, ch), w0.unsqueeze(-1) * c_side)
            be.scatter_add_(1, b1.unsqueeze(-1).expand(-1, -1, ch), w1.unsqueeze(-1) * c_side)
            valid = (bm > 1e-6).float()
            if is_v2:
                mean_e = (be + 1e-5 * mean_side.unsqueeze(1)) / (bm.unsqueeze(-1) + 1e-5)
            else:
                mean_e = torch.where(bm.unsqueeze(-1) > 1e-6, be / bm.clamp_min(1e-6).unsqueeze(-1), torch.zeros_like(be))
            log_m = torch.log1p(bm * float(nb)) / 3.0
            bin_in = torch.cat([mean_e, log_m.unsqueeze(-1), valid.unsqueeze(-1)], dim=-1)
            return self.bin_in_proj(bin_in), bm

        tok_sb, bin_mass_sb = soft_pool_bins(c_sb, eq_sb, w_sb, mean_sb)
        tok_bb, bin_mass_bb = soft_pool_bins(c_bb, eq_bb, w_bb, mean_bb)
        tokens = torch.cat([tok_sb, tok_bb], dim=1) + self.bin_pos.unsqueeze(0)  # [B, 2*nb, C]

        an = self.attn_norm(tokens)
        q = self.q_proj(an).view(B, 2 * nb, nh, dh).transpose(1, 2)
        k = self.k_proj(an).view(B, 2 * nb, nh, dh).transpose(1, 2)
        v = self.v_proj(an).view(B, 2 * nb, nh, dh).transpose(1, 2)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)
        rb = self.rel_bias[:, self.rel_pair_idx, self.rel_diff_idx]  # [nh, 2*nb, 2*nb]
        attn_w = F.softmax(attn_scores + rb.unsqueeze(0), dim=-1)
        tok_o = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(B, 2 * nb, ch)
        tokens = tokens + self.o_proj(tok_o)
        tokens = tokens + self.ffn_fc2(F.silu(self.ffn_fc1(self.ffn_norm(tokens))))

        curve_sb = tokens[:, :nb, :]
        curve_bb = tokens[:, nb:, :]

        def read_dom(eq_side, own_c, opp_c):
            pos = eq_to_bin_pos(eq_side)
            b0 = pos.floor().clamp(0.0, float(nb - 2)).long()
            b1 = b0 + 1
            f = (pos - b0.float()).clamp(0.0, 1.0).unsqueeze(-1)
            idx0 = b0.unsqueeze(-1).expand(-1, -1, ch)
            idx1 = b1.unsqueeze(-1).expand(-1, -1, ch)
            oc = torch.gather(own_c, 1, idx0) * (1.0 - f) + torch.gather(own_c, 1, idx1) * f
            pc = torch.gather(opp_c, 1, idx0) * (1.0 - f) + torch.gather(opp_c, 1, idx1) * f
            return self.read_proj(self.read_norm(torch.cat([oc, pc], dim=-1)))

        dom_sb = read_dom(eq_sb, curve_sb, curve_bb)
        dom_bb = read_dom(eq_bb, curve_bb, curve_sb)

        # Anti-Symmetric Strategic Transfer
        uo = self.transfer_u(curve_sb)  # [B, nb, R]
        vi = self.transfer_v(curve_bb)  # [B, nb, R]
        t_mat = torch.matmul(uo, vi.transpose(-2, -1)) / math.sqrt(self.transfer_rank)  # [B, nb, nb]
        t_bin_sb = torch.matmul(t_mat, bin_mass_bb.unsqueeze(-1)).squeeze(-1)
        t_bin_bb = -torch.matmul(t_mat.transpose(-2, -1), bin_mass_sb.unsqueeze(-1)).squeeze(-1)

        def interp_scalar(eq_side, vals):
            pos = eq_to_bin_pos(eq_side)
            b0 = pos.floor().clamp(0.0, float(nb - 2)).long()
            b1 = b0 + 1
            f = (pos - b0.float()).clamp(0.0, 1.0)
            return torch.gather(vals, 1, b0) * (1.0 - f) + torch.gather(vals, 1, b1) * f

        t_sb = interp_scalar(eq_sb, t_bin_sb)
        t_bb = interp_scalar(eq_bb, t_bin_bb)

        # 6. Round 2 AdaLN Decoder + EQR (v1) / 6-Basis SmoothSPR (v2) Output Head
        d_sb = self.dec_block(c_sb + blk_sb + dom_sb + pool_ctx.unsqueeze(1), ctx_silu)
        d_bb = self.dec_block(c_bb + blk_bb + dom_bb + pool_ctx.unsqueeze(1), ctx_silu)
        out_sb = self.out_proj(self.out_norm(d_sb))
        out_bb = self.out_proj(self.out_norm(d_bb))
        c_pos = F.softplus(self.spr_scale) + 1e-4
        spr_gate = (spr / (spr + c_pos)).unsqueeze(-1)
        if is_v2:
            basis = torch.stack(
                [
                    spr / (spr + PF2_SPR_ANCHORS[0]),
                    spr / (spr + PF2_SPR_ANCHORS[1]),
                    spr / (spr + PF2_SPR_ANCHORS[2]),
                    spr / (spr + PF2_SPR_ANCHORS[3]),
                    spr / (spr + PF2_SPR_ANCHORS[4]),
                    torch.log1p(spr) / 4.0,
                ],
                dim=-1,
            ).unsqueeze(1)  # [B, 1, 6]
            pred_sb = eq_sb + (out_sb * basis).sum(dim=-1) + spr_gate * t_sb
            pred_bb = eq_bb + (out_bb * basis).sum(dim=-1) + spr_gate * t_bb
        else:
            pred_sb = eq_sb + spr_gate * (t_sb + eq_sb * out_sb[..., 0] + out_sb[..., 1])
            pred_bb = eq_bb + spr_gate * (t_bb + eq_bb * out_bb[..., 0] + out_bb[..., 1])
        return pred_sb, pred_bb, m_bb, m_sb, total_mass, spr

    def export_pdrpfvn(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        def wr_u32(f, v: int):
            f.write(struct.pack("<I", v))
        def wr_t(f, t: torch.Tensor):
            f.write(t.detach().cpu().float().contiguous().numpy().tobytes())
        def wr_lin(f, lin: nn.Linear):
            wr_t(f, lin.weight)
            wr_t(f, lin.bias)
        def wr_ln(f, ln: nn.LayerNorm):
            wr_t(f, ln.weight)
            wr_t(f, ln.bias)

        with out_path.open("wb") as f:
            f.write(PDRPFVN2_MAGIC if self.version >= 2 else PDRPFVN_MAGIC)
            wr_u32(f, self.global_h)
            wr_u32(f, self.combo_h)
            wr_u32(f, self.num_bins)
            wr_u32(f, self.num_heads)
            wr_u32(f, self.transfer_rank)
            wr_t(f, self.equity_mat)
            wr_lin(f, self.g_in_proj)
            wr_ln(f, self.g_in_norm)
            wr_ln(f, self.g_block.norm1)
            wr_lin(f, self.g_block.fc1)
            wr_ln(f, self.g_block.norm2)
            wr_lin(f, self.g_block.fc2)
            wr_lin(f, self.g_to_c)
            wr_lin(f, self.c1_f_proj)
            wr_t(f, self.class_emb)
            wr_t(f, self.seat_emb)
            wr_ln(f, self.c1_in_norm)
            wr_ln(f, self.c1_block.norm1)
            wr_lin(f, self.c1_block.fc1)
            wr_ln(f, self.c1_block.norm2)
            wr_lin(f, self.c1_block.fc2)
            wr_lin(f, self.c1_block.ada)
            wr_ln(f, self.blk_norm)
            wr_lin(f, self.blk_proj)
            wr_ln(f, self.pool_norm)
            wr_lin(f, self.pool_fc1)
            wr_lin(f, self.pool_fc2)
            wr_lin(f, self.bin_in_proj)
            wr_t(f, self.bin_pos)
            wr_ln(f, self.attn_norm)
            wr_lin(f, self.q_proj)
            wr_lin(f, self.k_proj)
            wr_lin(f, self.v_proj)
            wr_lin(f, self.o_proj)
            wr_t(f, self.rel_bias)
            wr_ln(f, self.ffn_norm)
            wr_lin(f, self.ffn_fc1)
            wr_lin(f, self.ffn_fc2)
            wr_ln(f, self.read_norm)
            wr_lin(f, self.read_proj)
            wr_lin(f, self.transfer_u)
            wr_lin(f, self.transfer_v)
            wr_ln(f, self.dec_block.norm1)
            wr_lin(f, self.dec_block.fc1)
            wr_ln(f, self.dec_block.norm2)
            wr_lin(f, self.dec_block.fc2)
            wr_lin(f, self.dec_block.ada)
            wr_ln(f, self.out_norm)
            wr_lin(f, self.out_proj)
            wr_t(f, self.spr_scale.view(1))

    @torch.no_grad()
    def load_pdrpfvn(self, path: Path) -> None:
        """Exact inverse of `export_pdrpfvn` for warm-start replay-mixed fine-tuning."""
        def rd_u32(f) -> int:
            return struct.unpack("<I", f.read(4))[0]
        def rd_t(f, t: torch.Tensor) -> None:
            n = t.numel()
            raw = f.read(n * 4)
            if len(raw) != n * 4:
                raise EOFError(f"Expected {n * 4} bytes, got {len(raw)}")
            arr = np.frombuffer(raw, dtype="<f4").reshape(t.shape).copy()
            t.copy_(torch.from_numpy(arr).to(device=t.device, dtype=t.dtype))
        def rd_lin(f, lin: nn.Linear) -> None:
            rd_t(f, lin.weight)
            assert lin.bias is not None
            rd_t(f, lin.bias)
        def rd_ln(f, ln: nn.LayerNorm) -> None:
            rd_t(f, ln.weight)
            rd_t(f, ln.bias)

        with Path(path).open("rb") as f:
            magic = f.read(8)
            expected = PDRPFVN2_MAGIC if self.version >= 2 else PDRPFVN_MAGIC
            if magic != expected:
                raise ValueError(f"Bad magic {magic!r} in {path}, expected {expected!r}")
            hdr = (rd_u32(f), rd_u32(f), rd_u32(f), rd_u32(f), rd_u32(f))
            exp_hdr = (self.global_h, self.combo_h, self.num_bins, self.num_heads, self.transfer_rank)
            if hdr != exp_hdr:
                raise ValueError(f"Header mismatch in {path}: got {hdr}, expected {exp_hdr}")
            rd_t(f, self.equity_mat)
            rd_lin(f, self.g_in_proj)
            rd_ln(f, self.g_in_norm)
            rd_ln(f, self.g_block.norm1)
            rd_lin(f, self.g_block.fc1)
            rd_ln(f, self.g_block.norm2)
            rd_lin(f, self.g_block.fc2)
            rd_lin(f, self.g_to_c)
            rd_lin(f, self.c1_f_proj)
            rd_t(f, self.class_emb)
            rd_t(f, self.seat_emb)
            rd_ln(f, self.c1_in_norm)
            rd_ln(f, self.c1_block.norm1)
            rd_lin(f, self.c1_block.fc1)
            rd_ln(f, self.c1_block.norm2)
            rd_lin(f, self.c1_block.fc2)
            rd_lin(f, self.c1_block.ada)
            rd_ln(f, self.blk_norm)
            rd_lin(f, self.blk_proj)
            rd_ln(f, self.pool_norm)
            rd_lin(f, self.pool_fc1)
            rd_lin(f, self.pool_fc2)
            rd_lin(f, self.bin_in_proj)
            rd_t(f, self.bin_pos)
            rd_ln(f, self.attn_norm)
            rd_lin(f, self.q_proj)
            rd_lin(f, self.k_proj)
            rd_lin(f, self.v_proj)
            rd_lin(f, self.o_proj)
            rd_t(f, self.rel_bias)
            rd_ln(f, self.ffn_norm)
            rd_lin(f, self.ffn_fc1)
            rd_lin(f, self.ffn_fc2)
            rd_ln(f, self.read_norm)
            rd_lin(f, self.read_proj)
            rd_lin(f, self.transfer_u)
            rd_lin(f, self.transfer_v)
            rd_ln(f, self.dec_block.norm1)
            rd_lin(f, self.dec_block.fc1)
            rd_ln(f, self.dec_block.norm2)
            rd_lin(f, self.dec_block.fc2)
            rd_lin(f, self.dec_block.ada)
            rd_ln(f, self.out_norm)
            rd_lin(f, self.out_proj)
            rd_t(f, self.spr_scale.view(1))


RECORD_DTYPE_V1 = np.dtype(
    [
        ("pot", "<u4"),
        ("eff", "<u4"),
        ("sb_norm", "<f4", (NUM_CLASSES,)),
        ("bb_norm", "<f4", (NUM_CLASSES,)),
        ("sb_ev", "<f4", (NUM_CLASSES,)),
        ("bb_ev", "<f4", (NUM_CLASSES,)),
        ("sb_eq", "<f4", (NUM_CLASSES,)),
        ("bb_eq", "<f4", (NUM_CLASSES,)),
    ]
)

RECORD_DTYPE_V2 = np.dtype(
    [
        ("pot", "<u4"),
        ("eff", "<u4"),
        ("can_donk", "<u1"),
        ("pad", "<u1", (3,)),
        ("sb_norm", "<f4", (NUM_CLASSES,)),
        ("bb_norm", "<f4", (NUM_CLASSES,)),
        ("sb_ev", "<f4", (NUM_CLASSES,)),
        ("bb_ev", "<f4", (NUM_CLASSES,)),
        ("sb_eq", "<f4", (NUM_CLASSES,)),
        ("bb_eq", "<f4", (NUM_CLASSES,)),
    ]
)


def load_pdrpfds_shards(paths: list[str]):
    eq_mat = None
    pots, effs, cdonks, sbn, bbn, sbe, bbe = [], [], [], [], [], [], []
    for p in paths:
        with open(p, "rb") as f:
            magic = f.read(8)
            ver, count = struct.unpack("<IQ", f.read(12))
            eq = np.frombuffer(f.read(NUM_CLASSES * NUM_CLASSES * 4), dtype="<f4").copy()
            if eq_mat is None:
                eq_mat = eq
        if magic == PDRPFDS2_MAGIC and ver == 2:
            mm = np.memmap(p, dtype=RECORD_DTYPE_V2, mode="r", offset=20 + NUM_CLASSES * NUM_CLASSES * 4, shape=(count,))
            cd = (mm["can_donk"] != 0).astype(np.float32).copy()
        elif magic == PDRPFDS_MAGIC and ver == 1:
            mm = np.memmap(p, dtype=RECORD_DTYPE_V1, mode="r", offset=20 + NUM_CLASSES * NUM_CLASSES * 4, shape=(count,))
            cd = np.zeros((count,), dtype=np.float32)
        else:
            raise ValueError(f"bad magic/ver in {p}: {magic!r}, ver={ver}")
        pots.append(mm["pot"].astype(np.float32).copy())
        effs.append(mm["eff"].astype(np.float32).copy())
        cdonks.append(cd)
        sbn.append(mm["sb_norm"].astype(np.float32).copy())
        bbn.append(mm["bb_norm"].astype(np.float32).copy())
        sbe.append(mm["sb_ev"].astype(np.float32).copy())
        bbe.append(mm["bb_ev"].astype(np.float32).copy())
    return (
        eq_mat,
        np.concatenate(pots),
        np.concatenate(effs),
        np.concatenate(cdonks),
        np.concatenate(sbn),
        np.concatenate(bbn),
        np.concatenate(sbe),
        np.concatenate(bbe),
    )


def export_parity_fixture(out_model: Path, out_ref: Path, version: int = 2) -> None:
    torch.manual_seed(12345 + version)
    np.random.seed(12345 + version)
    eq = np.random.uniform(0.25, 0.75, size=(169, 169)).astype(np.float32)
    eq = 0.5 * (eq + (1.0 - eq.T))
    np.fill_diagonal(eq, 0.5)
    model = PreflopFlopAvgNetTorch(
        eq, global_h=64, combo_h=32, num_bins=16, num_heads=4, transfer_rank=8, version=version
    )
    # Non-zero init on zero-init layers so EVERY weight path is exercised!
    with torch.no_grad():
        nn.init.normal_(model.c1_block.ada.weight, 0.0, 0.05)
        nn.init.normal_(model.c1_block.ada.bias, 0.0, 0.05)
        nn.init.normal_(model.dec_block.ada.weight, 0.0, 0.05)
        nn.init.normal_(model.dec_block.ada.bias, 0.0, 0.05)
        nn.init.normal_(model.out_proj.weight, 0.0, 0.1)
        nn.init.normal_(model.out_proj.bias, 0.0, 0.05)
        nn.init.normal_(model.rel_bias, 0.0, 0.1)
        model.spr_scale.fill_(0.7)
    model.eval()
    model.export_pdrpfvn(out_model)

    _, _, cc, *_ = build_static_tables()
    sb = np.random.uniform(0.0, 1.0, size=(169,)).astype(np.float32)
    bb = np.random.uniform(0.0, 1.0, size=(169,)).astype(np.float32)
    sb[12] = 0.0  # Test 0%-reach AA bin smoothing parity too!
    sb /= float((sb * cc).sum())
    bb /= float((bb * cc).sum())
    pot, eff, can_donk = 1000, 8750, 1
    with torch.no_grad():
        psb, pbb, *_ = model(
            torch.tensor([float(pot)]),
            torch.tensor([float(eff)]),
            torch.tensor([float(can_donk)]),
            torch.from_numpy(sb).unsqueeze(0),
            torch.from_numpy(bb).unsqueeze(0),
        )
    out_ref.parent.mkdir(parents=True, exist_ok=True)
    with out_ref.open("wb") as f:
        if version >= 2:
            f.write(struct.pack("<III", pot, eff, can_donk))
        else:
            f.write(struct.pack("<II", pot, eff))
        f.write(sb.tobytes())
        f.write(bb.tobytes())
        f.write(psb[0].cpu().numpy().astype("<f4").tobytes())
        f.write(pbb[0].cpu().numpy().astype("<f4").tobytes())
    print(f"Exported v{version} parity fixture -> {out_model} & {out_ref}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-parity", action="store_true")
    ap.add_argument("--version", type=int, default=2, choices=[1, 2])
    ap.add_argument("--datasets", nargs="+", default=[])
    ap.add_argument("--out", type=Path, default=Path("work/models/preflop_flop_avg_v4.pdrpfvn"))
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--global-h", type=int, default=192)
    ap.add_argument("--combo-h", type=int, default=96)
    ap.add_argument("--own-reach-mask-prob", type=float, default=0.12)
    ap.add_argument("--init-pdrpfvn", type=Path, default=None, help="Warm-start weights from existing .pdrpfvn")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.export_parity:
        export_parity_fixture(
            Path(f"work/pdrpfvn{args.version}_parity_test.pdrpfvn"),
            Path(f"work/pdrpfvn{args.version}_parity_ref.bin"),
            version=args.version,
        )
        return 0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = []
    for pat in args.datasets:
        matched = sorted(glob.glob(pat))
        files.extend(matched if matched else [pat])
    eq_mat, pots, effs, cdonks, sbn, bbn, sbe, bbe = load_pdrpfds_shards(files)
    n = len(pots)
    print(f"Loaded {n} exact 1,755-Flop preflop samples (can_donk_frac={cdonks.mean():.3f}) from {len(files)} shards on {device}")

    perm = np.random.permutation(n)
    n_val = max(1, int(n * args.val_frac))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    def to_t(arr, idx):
        return torch.from_numpy(arr[idx]).to(device)

    tr_pot, tr_eff, tr_cd, tr_sbn, tr_bbn, tr_sbe, tr_bbe = (
        to_t(pots, tr_idx), to_t(effs, tr_idx), to_t(cdonks, tr_idx),
        to_t(sbn, tr_idx), to_t(bbn, tr_idx), to_t(sbe, tr_idx), to_t(bbe, tr_idx),
    )
    va_pot, va_eff, va_cd, va_sbn, va_bbn, va_sbe, va_bbe = (
        to_t(pots, va_idx), to_t(effs, va_idx), to_t(cdonks, va_idx),
        to_t(sbn, va_idx), to_t(bbn, va_idx), to_t(sbe, va_idx), to_t(bbe, va_idx),
    )

    model = PreflopFlopAvgNetTorch(
        eq_mat,
        global_h=args.global_h,
        combo_h=args.combo_h,
        num_bins=16,
        num_heads=4,
        transfer_rank=16,
        version=args.version,
    ).to(device)
    if args.init_pdrpfvn is not None:
        model.load_pdrpfvn(args.init_pdrpfvn)
        print(f"Warm-started PreflopFlopAvgNet(v{args.version}) from {args.init_pdrpfvn}", flush=True)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"PreflopFlopAvgNetTorch(v{args.version}) params={n_params:,} tr={len(tr_idx)} val={len(va_idx)}")

    unif_vec = torch.ones((1, NUM_CLASSES), device=device, dtype=torch.float32)
    unif_vec[:, PREMIUM_CLASS_INDICES] = 6.0  # Strong counterfactual emphasis on zero-reach AA..JJ, AK!
    unif_vec = unif_vec / unif_vec.sum()

    def compute_loss(m, pot, eff, cd, sbn_b, bbn_b, sbe_b, bbe_b, mask_p: float = 0.0):
        psb, pbb, m_bb, m_sb, total_mass, spr = m(pot, eff, cd, sbn_b, bbn_b, own_reach_mask_prob=mask_p)
        inv_tm = 1.0 / total_mass.clamp_min(1e-12).unsqueeze(-1)
        # Astra Stage-B 3-tier full-169 counterfactual loss:
        # 0.60 * w_range + 0.25 * w_sqrt + 0.15 * w_unif_all_169 (ALL 169 classes have exact targets!)
        rw_sb = sbn_b * m_bb * inv_tm
        rw_bb = bbn_b * m_sb * inv_tm
        sq_sb = torch.sqrt(sbn_b.clamp_min(0.0)) * m_bb
        sq_bb = torch.sqrt(bbn_b.clamp_min(0.0)) * m_sb
        sq_sb = sq_sb / sq_sb.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sq_bb = sq_bb / sq_bb.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        w_sb = 0.60 * rw_sb + 0.25 * sq_sb + 0.15 * unif_vec
        w_bb = 0.60 * rw_bb + 0.25 * sq_bb + 0.15 * unif_vec

        # Mild Neyman 200BB pot-BB weighting so 4BP (45BB) & 5BP (105BB) get BB-proportional precision
        # without sacrificing SRP/Limp (<0.02 BB): pot_bb = 400 / (1 + 2 * SPR).
        pot_bb = 400.0 / (1.0 + 2.0 * spr.clamp_min(0.0))
        sw = (pot_bb / 18.0).pow(0.35).clamp(0.65, 2.2)
        sw = sw / sw.mean().clamp_min(1e-6)

        err_sb = F.smooth_l1_loss(psb, sbe_b, beta=0.015, reduction="none")
        err_bb = F.smooth_l1_loss(pbb, bbe_b, beta=0.015, reduction="none")
        per_sample_ev = 0.5 * ((w_sb * err_sb).sum(dim=-1) + (w_bb * err_bb).sum(dim=-1))
        loss_ev = (sw * per_sample_ev).mean()

        # Zero-sum consistency penalty
        zs_pred = ((sbn_b * m_bb * psb).sum(dim=-1) + (bbn_b * m_sb * pbb).sum(dim=-1)) / total_mass.clamp_min(1e-12)
        loss_zs = F.mse_loss(zs_pred, torch.ones_like(zs_pred))

        # Exact weighted MAE metric (pure reach-weighted, pot units)
        mae = 0.5 * ((rw_sb * (psb - sbe_b).abs()).sum(dim=-1) + (rw_bb * (pbb - bbe_b).abs()).sum(dim=-1))
        return loss_ev + 0.25 * loss_zs, mae, psb, pbb

    best_val = float("inf")
    t0 = time.monotonic()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(tr_idx), device=device)
        tr_loss_acc = 0.0
        n_batches = 0
        for s in range(0, len(tr_idx), args.batch_size):
            idx = order[s : s + args.batch_size]
            opt.zero_grad(set_to_none=True)
            loss, _, _, _ = compute_loss(
                model, tr_pot[idx], tr_eff[idx], tr_cd[idx],
                tr_sbn[idx], tr_bbn[idx], tr_sbe[idx], tr_bbe[idx],
                mask_p=args.own_reach_mask_prob,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                decay = min(0.995, (1 + ep * 10) / (10 + ep * 10))
                for p_e, p_m in zip(ema.parameters(), model.parameters()):
                    p_e.mul_(decay).add_(p_m, alpha=1.0 - decay)
            tr_loss_acc += float(loss.item())
            n_batches += 1
        sched.step()

        if ep % 10 == 0 or ep == args.epochs:
            ema.eval()
            with torch.no_grad():
                _, va_maes, psb_va, pbb_va = compute_loss(
                    ema, va_pot, va_eff, va_cd, va_sbn, va_bbn, va_sbe, va_bbe, mask_p=0.0
                )
                va_mae = float(va_maes.mean().item())
                va_p90 = float(torch.quantile(va_maes, 0.90).item())
                va_spr = va_eff / va_pot.clamp_min(1.0)
                b_str = []
                for name, lo, hi in [("5BP", 0, 1.5), ("4BP", 1.5, 5.5), ("3BP", 5.5, 16), ("SRP", 16, 52), ("Limp", 52, 999)]:
                    mk = (va_spr >= lo) & (va_spr < hi)
                    if mk.any():
                        b_str.append(f"{name}={float(va_maes[mk].mean().item()):.4f}")
                # Track exact AA(12), KK(11), 22(0) signed bias & zero-reach AA MAE!
                aa_err = float(((psb_va[:, 12] - va_sbe[:, 12]).abs().mean() + (pbb_va[:, 12] - va_bbe[:, 12]).abs().mean()).item() * 0.5)
                aa_bias = float(((psb_va[:, 12] - va_sbe[:, 12]).mean() + (pbb_va[:, 12] - va_bbe[:, 12]).mean()).item() * 0.5)
                z_mk = va_sbn[:, 12] < 1e-4
                z_aa = float((psb_va[z_mk, 12] - va_sbe[z_mk, 12]).abs().mean().item()) if z_mk.any() else 0.0
            el = time.monotonic() - t0
            print(
                f"ep={ep:3d}/{args.epochs} elapsed={el:5.1f}s tr_loss={tr_loss_acc/max(n_batches,1):.5f} "
                f"val_MAE={va_mae:.5f} P90={va_p90:.5f} AA_mae={aa_err:.4f}({aa_bias:+.4f}) zAA={z_aa:.4f} | {' '.join(b_str)}",
                flush=True,
            )
            if va_mae < best_val:
                best_val = va_mae
                ema.export_pdrpfvn(args.out)

    # === Full Astra Stage-B Hard Pass/Fail Gate Report ===
    ema.eval()
    with torch.no_grad():
        _, va_maes, psb_va, pbb_va = compute_loss(
            ema, va_pot, va_eff, va_cd, va_sbn, va_bbn, va_sbe, va_bbe, mask_p=0.0
        )
        va_spr = va_eff / va_pot.clamp_min(1.0)
        anchors = [("AA", 12), ("KK", 11), ("QQ", 10), ("88", 6), ("66", 4), ("22", 0)]
        print("\n=== Stage B Gate Report (Held-Out Exact 1,755-Flop Validation) ===")
        max_strata_bias = 0.0
        for sname, lo, hi in [("5BP", 0, 1.5), ("4BP", 1.5, 5.5), ("3BP", 5.5, 16), ("SRP", 16, 52), ("Limp", 52, 999)]:
            mk = (va_spr >= lo) & (va_spr < hi)
            if not mk.any():
                continue
            parts = []
            for hname, hi_idx in anchors:
                b_sb = float((psb_va[mk, hi_idx] - va_sbe[mk, hi_idx]).mean().item())
                b_bb = float((pbb_va[mk, hi_idx] - va_bbe[mk, hi_idx]).mean().item())
                max_strata_bias = max(max_strata_bias, abs(b_sb), abs(b_bb))
                parts.append(f"{hname}={b_sb:+.4f}/{b_bb:+.4f}")
            print(f"  {sname:4s} (n={int(mk.sum()):4d}) MAE={float(va_maes[mk].mean()):.5f}p | bias(SB/BB): " + " ".join(parts))

        # 0%-reach AA & KK counterfactual MAE (both SB & BB)
        z_aa_sb = (psb_va[va_sbn[:, 12] < 1e-4, 12] - va_sbe[va_sbn[:, 12] < 1e-4, 12]).abs()
        z_aa_bb = (pbb_va[va_bbn[:, 12] < 1e-4, 12] - va_bbe[va_bbn[:, 12] < 1e-4, 12]).abs()
        z_kk_sb = (psb_va[va_sbn[:, 11] < 1e-4, 11] - va_sbe[va_sbn[:, 11] < 1e-4, 11]).abs()
        z_kk_bb = (pbb_va[va_bbn[:, 11] < 1e-4, 11] - va_bbe[va_bbn[:, 11] < 1e-4, 11]).abs()
        z_aa_all = torch.cat([z_aa_sb, z_aa_bb]) if (len(z_aa_sb) + len(z_aa_bb)) > 0 else torch.zeros(1, device=device)
        z_kk_all = torch.cat([z_kk_sb, z_kk_bb]) if (len(z_kk_sb) + len(z_kk_bb)) > 0 else torch.zeros(1, device=device)

        # Exact s=0 identity error
        p_s0 = torch.full((16,), 1000.0, device=device)
        e_s0 = torch.zeros((16,), device=device)
        cd_s0 = torch.zeros((16,), device=device)
        psb0, pbb0, m_bb0, m_sb0, _, _ = ema(p_s0, e_s0, cd_s0, va_sbn[:16], va_bbn[:16], own_reach_mask_prob=0.0)
        eq_pw = ema.pw_mat * ema.equity_mat
        eq_sb0 = (va_bbn[:16] @ eq_pw.t()) / m_bb0.clamp_min(1e-12)
        eq_bb0 = (va_sbn[:16] @ eq_pw.t()) / m_sb0.clamp_min(1e-12)
        s0_err = float(max((psb0 - eq_sb0).abs().max().item(), (pbb0 - eq_bb0).abs().max().item()))

        # Smoothness sweep across SPR in [0.1, 2.0] (20 grid points, step=0.1) on typical 5BP range
        spr_grid = torch.linspace(0.1, 2.0, 20, device=device)
        n_g = len(spr_grid)
        sbn_g = va_sbn[:1].expand(n_g, -1).contiguous()
        bbn_g = va_bbn[:1].expand(n_g, -1).contiguous()
        psb_g, pbb_g, _, _, _, _ = ema(
            torch.full((n_g,), 1000.0, device=device),
            spr_grid * 1000.0,
            torch.zeros((n_g,), device=device),
            sbn_g, bbn_g, own_reach_mask_prob=0.0,
        )
        max_step_aa = float(max((psb_g[1:, 12] - psb_g[:-1, 12]).abs().max().item(),
                                (pbb_g[1:, 12] - pbb_g[:-1, 12]).abs().max().item()))
        max_step_88 = float(max((psb_g[1:, 6] - psb_g[:-1, 6]).abs().max().item(),
                                (pbb_g[1:, 6] - pbb_g[:-1, 6]).abs().max().item()))
        print(
            f"  SUMMARY: best_val_MAE={best_val:.5f}p (<0.008p) | max_strata_bias={max_strata_bias:.4f}p (<0.015p) | "
            f"zAA_MAE={float(z_aa_all.mean()):.4f}p (n={len(z_aa_all)}) zKK_MAE={float(z_kk_all.mean()):.4f}p (n={len(z_kk_all)}) (<0.015p) | "
            f"s=0_err={s0_err:.2e} (<1e-6) | SPR[0.1..2.0] max_step AA={max_step_aa:.4f}p 88={max_step_88:.4f}p"
        )

    print(f"DONE best_val_MAE={best_val:.5f} pot -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
