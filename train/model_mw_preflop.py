"""Stage 2: `PDRPFVN3_3W` (`MultiwayPreflopFlopAvgNet`, `PDRPF3W1`) — Bit-Exact PyTorch Mirror.

Matches Rust `MultiwayPreflopFlopAvgNet` in `crates/pokedr-agent/src/multiway_preflop_vnet.rs`
byte-for-byte for both forward inference (`< 1e-5` parity) and `.pdrpf3w` binary export!
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from conv_gamma_3d import (
    build_risk_role_81,
    project_conv_gamma_3d_torch,
)
from model_mw_flop_end import (
    OTHER_TWO,
    AdaLNResBlock,
    MultiwayDominanceBlock3Torch,
    MultiwayIcmAdapter3Torch,
    ResBlock,
    _write_f32_arr,
    _write_linear,
    _write_ln,
    _write_u32,
)
from train_preflop_vnet import NUM_CLASSES, build_static_tables

PDRPF3W_MAGIC = b"PDRPF3W1"
PDRPF3WD_MAGIC = b"PDRPF3D1"

PF3W_GLOBAL_DIM = 56
PF3W_CLASS_DIM = 20
PF3W_EQ_BIN_LO = 0.08
PF3W_EQ_BIN_SPAN = 0.70
PF3W_SPR_ANCHORS = (0.5, 1.5, 4.0, 10.0, 25.0)


class MultiwayPreflopNetTorch(nn.Module):
    """Stage 2: `PDRPFVN3_3W` (`PDRPF3W1`) 3-Way Preflop Flop-Average ValueNet."""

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

        # Static 169-class rank incidence metadata matching Rust `class169_meta_table()`!
        highs, lows, combo_counts, *_ = build_static_tables()
        self.register_buffer("cls_high", torch.from_numpy(highs.astype(np.int64)), persistent=False)
        self.register_buffer("cls_low", torch.from_numpy(lows.astype(np.int64)), persistent=False)
        self.register_buffer(
            "cls_cc", torch.from_numpy(combo_counts.astype(np.float32)), persistent=False
        )
        # Incidence matrix `rank_inc[13, 169]`: entry (r, c) = combo_count[c] * (1[high==r] + 1[low==r])
        # matching Rust: `r_mass[hi] += m; r_mass[lo] += m;` (pairs add `2*m` to their rank, identical!).
        rank_inc = np.zeros((13, NUM_CLASSES), dtype=np.float32)
        for c in range(NUM_CLASSES):
            rank_inc[int(highs[c]), c] += float(combo_counts[c])
            rank_inc[int(lows[c]), c] += float(combo_counts[c])
        self.register_buffer("rank_inc", torch.from_numpy(rank_inc), persistent=False)

        # Global trunk
        self.g_in_proj = nn.Linear(PF3W_GLOBAL_DIM, global_h)
        self.g_in_norm = nn.LayerNorm(global_h)
        self.g_block = ResBlock(global_h)
        self.g_to_c = nn.Linear(global_h, combo_h)

        # Round 1
        self.c1_f_proj = nn.Linear(PF3W_CLASS_DIM, combo_h)
        self.class_emb = nn.Parameter(torch.zeros(NUM_CLASSES, combo_h))
        nn.init.normal_(self.class_emb, std=0.02)
        self.seat_emb = nn.Parameter(torch.zeros(3, combo_h))
        nn.init.normal_(self.seat_emb, std=0.02)
        self.c1_in_norm = nn.LayerNorm(combo_h)
        self.c1_block = AdaLNResBlock(combo_h, global_h)

        # Dual-Opponent 13-Rank Split Blocker Hypergraph (`4*C -> C`)
        self.blk_norm = nn.LayerNorm(combo_h * 4)
        self.blk_proj = nn.Linear(combo_h * 4, combo_h)

        # 3-Seat Cross-Range Global Pool (`6*C -> C`)
        self.pool_norm = nn.LayerNorm(combo_h * 6)
        self.pool_fc1 = nn.Linear(combo_h * 6, combo_h)
        self.pool_fc2 = nn.Linear(combo_h, combo_h)

        # 3-Seat 16-Bin Equity-Dominance Transformer (`48` tokens over `[0.08, 0.78]`)
        self.dom = MultiwayDominanceBlock3Torch(
            combo_h=combo_h,
            num_bins=num_bins,
            num_heads=num_heads,
            transfer_rank=transfer_rank,
            eq_lo=PF3W_EQ_BIN_LO,
            eq_span=PF3W_EQ_BIN_SPAN,
        )

        # Round 2 AdaLN Decoder + SmoothSPR Head
        self.dec_block = AdaLNResBlock(combo_h, global_h)
        self.out_norm = nn.LayerNorm(combo_h)
        self.out_proj = nn.Linear(combo_h, 6)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.spr_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # 81-dim Zero-Init Bias-Free 3-Way ICM Adapter + Cover-Only PKO Head
        self.icm = MultiwayIcmAdapter3Torch(global_h=global_h, combo_h=combo_h)

    def forward_raw(
        self,
        pot: torch.Tensor,            # [B] f32
        stacks: torch.Tensor,         # [B, 3] f32
        g_in: torch.Tensor,           # [B, 56]
        f_class: torch.Tensor,        # [B, 3, 169, 20]
        r_norm: torch.Tensor,         # [B, 3, 169]
        eq3: torch.Tensor,            # [B, 3, 169]
        u_sd: torch.Tensor,           # [B, 3, 169]
        w_joint: torch.Tensor,        # [B, 3, 169]
        kappa: torch.Tensor,          # [B, 3, 27]
        delta_ko_glob: torch.Tensor,  # [B, 3, 3]
        flat_mask: torch.Tensor,      # [B, 3] bool
        is_chipev: torch.Tensor,      # [B] bool
    ) -> torch.Tensor:
        """Return raw (pre-hull-projection) `[B, 3, 169]` normalized utility predictions."""
        pot_f = pot.clamp_min(1.0)
        sorted_st, _ = torch.sort(stacks, dim=-1)
        spr_side = sorted_st[:, 1] / pot_f

        c_pos = F.softplus(self.spr_scale) + 1e-4
        spr_gate = spr_side / (spr_side + c_pos)
        spr_basis = torch.stack(
            [
                spr_side / (spr_side + PF3W_SPR_ANCHORS[0]),
                spr_side / (spr_side + PF3W_SPR_ANCHORS[1]),
                spr_side / (spr_side + PF3W_SPR_ANCHORS[2]),
                spr_side / (spr_side + PF3W_SPR_ANCHORS[3]),
                spr_side / (spr_side + PF3W_SPR_ANCHORS[4]),
                torch.log1p(spr_side) / 4.0,
            ],
            dim=-1,
        )
        c_ko = F.softplus(self.icm.c_ko_raw) + 0.1

        risk_role = build_risk_role_81(kappa, is_chipev)  # [B, 3, 81]
        is_icm_f = (~is_chipev).to(g_in.dtype)

        # 1. Global trunk
        g_h = self.g_in_proj(g_in) + self.icm.g_risk_proj(risk_role[:, 0, :])
        g_state = F.silu(self.g_in_norm(g_h))
        g_state = self.g_block(g_state)
        ctx_silu = F.silu(g_state)
        g_emb = self.g_to_c(ctx_silu)

        risk_c1 = self.icm.c1_ada_risk(risk_role)
        risk_dom = self.icm.dom_risk(risk_role)
        risk_dec = self.icm.dec_ada_risk(risk_role)
        nzs_off = self.icm.nzs_transfer(risk_role).squeeze(-1)

        # 2. Round 1 AdaLN per-class encoder
        c_embs: List[torch.Tensor] = []
        for p in range(3):
            x = (
                self.c1_f_proj(f_class[:, p])
                + g_emb.unsqueeze(1)
                + self.seat_emb[p].view(1, 1, -1)
                + self.class_emb.unsqueeze(0)
            )
            x = F.silu(self.c1_in_norm(x))
            x = self.c1_block(x, ctx_silu, delta_ada=risk_c1[:, p, :])
            c_embs.append(x)

        # 3. Dual-Opponent 13-Rank Split Blocker Hypergraphs!
        rank_means: List[torch.Tensor] = []
        for p in range(3):
            # r_mass[B, 13] = sum_c rank_inc[13, c] * r_norm[B, p, c]
            rp = r_norm[:, p, :]  # [B, 169]
            rm = torch.matmul(rp, self.rank_inc.t())  # [B, 13]
            # Weighted embeddings per rank: [B, 13, 169] @ [B, 169, C] -> [B, 13, C]
            w_rc = self.rank_inc.unsqueeze(0) * rp.unsqueeze(1)  # [B, 13, 169]
            r_emb = torch.matmul(w_rc, c_embs[p])                # [B, 13, C]
            inv_rm = torch.where(rm > 1e-6, 1.0 / rm.clamp_min(1e-6), torch.zeros_like(rm))
            rank_means.append(r_emb * inv_rm.unsqueeze(-1))

        blk_embs: List[torch.Tensor] = []
        for p in range(3):
            q1, q2 = OTHER_TWO[p]
            h1 = rank_means[q1][:, self.cls_high, :]  # [B, 169, C]
            l1 = rank_means[q1][:, self.cls_low, :]
            h2 = rank_means[q2][:, self.cls_high, :]
            l2 = rank_means[q2][:, self.cls_low, :]
            blk_in = torch.cat(
                [0.5 * (h1 + l1), (h1 - l1).abs(), 0.5 * (h2 + l2), (h2 - l2).abs()], dim=-1
            )
            blk_embs.append(self.blk_proj(self.blk_norm(blk_in)))

        # 4. 3-Seat Cross-Range Global Pool (`[mean_0, mean_1, mean_2, std_0, std_1, std_2]`)
        side_means: List[torch.Tensor] = []
        side_stds: List[torch.Tensor] = []
        for p in range(3):
            wp = w_joint[:, p, :].unsqueeze(-1)  # [B, 169, 1]
            mp = (c_embs[p] * wp).sum(dim=1)     # [B, C]
            vp = (((c_embs[p] - mp.unsqueeze(1)) ** 2) * wp).sum(dim=1)
            side_means.append(mp)
            side_stds.append(torch.sqrt(vp + 1e-6))
        pool_in = torch.cat(side_means + side_stds, dim=-1)  # [B, 6C]
        pool_ctx = self.pool_fc2(F.silu(self.pool_fc1(self.pool_norm(pool_in))))  # [B, C]

        # 5. 3-Seat 16-Bin Equity-Dominance Transformer + Anti-Symmetric Transfer
        dom_readouts, t_combos = self.dom(
            c_embs, eq3, w_joint, risk_dom, side_means=side_means
        )

        # 6. Round 2 AdaLN Decoder + SmoothSPR + Cover-Only PKO Head!
        preds = []
        for p in range(3):
            q1, q2 = OTHER_TWO[p]
            h = c_embs[p] + blk_embs[p] + dom_readouts[p] + pool_ctx.unsqueeze(1)
            h = self.dec_block(h, ctx_silu, delta_ada=risk_dec[:, p, :])
            h = self.out_norm(h)
            out6 = self.out_proj(h)
            delta_eqr = (out6 * spr_basis.unsqueeze(1)).sum(dim=-1)
            t_p = t_combos[p] + nzs_off[:, p].unsqueeze(1)
            v = u_sd[:, p, :] + spr_gate.unsqueeze(1) * (delta_eqr + t_p)

            ko_logits = torch.sigmoid(self.icm.ko_head(h))  # [B, 169, 2]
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

        return torch.stack(preds, dim=1)  # [B, 3, 169]

    def forward_projected(
        self,
        pot: torch.Tensor,
        stacks: torch.Tensor,
        g_in: torch.Tensor,
        f_class: torch.Tensor,
        r_norm: torch.Tensor,
        eq3: torch.Tensor,
        u_sd: torch.Tensor,
        w_joint: torch.Tensor,
        tc3: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass + exact `conv(Gamma_3)` 3D projection."""
        raw = self.forward_raw(
            pot=pot,
            stacks=stacks,
            g_in=g_in,
            f_class=f_class,
            r_norm=r_norm,
            eq3=eq3,
            u_sd=u_sd,
            w_joint=w_joint,
            kappa=tc3["kappa"],
            delta_ko_glob=tc3["delta_ko_glob"],
            flat_mask=tc3["flat_mask"],
            is_chipev=tc3["is_chipev"],
        )
        mean_raw = (raw * w_joint).sum(dim=-1)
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

    def export_pdrpf3w(self, path: Path, equity_169x169: np.ndarray) -> None:
        """Export F32 `.pdrpf3w` binary matching Rust `MultiwayPreflopFlopAvgNet::read_from` byte-for-byte."""
        eq = np.ascontiguousarray(equity_169x169.astype(np.float32)).reshape(-1)
        assert eq.size == NUM_CLASSES * NUM_CLASSES
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRPF3W_MAGIC)
            _write_u32(f, self.global_h)
            _write_u32(f, self.combo_h)
            _write_u32(f, self.num_bins)
            _write_u32(f, self.num_heads)
            _write_u32(f, self.transfer_rank)
            f.write(eq.tobytes())
            _write_linear(f, self.g_in_proj)
            _write_ln(f, self.g_in_norm)
            _write_ln(f, self.g_block.norm1)
            _write_linear(f, self.g_block.fc1)
            _write_ln(f, self.g_block.norm2)
            _write_linear(f, self.g_block.fc2)
            _write_linear(f, self.g_to_c)
            _write_linear(f, self.c1_f_proj)
            _write_f32_arr(f, self.class_emb)
            _write_f32_arr(f, self.seat_emb)
            _write_ln(f, self.c1_in_norm)
            _write_ln(f, self.c1_block.norm1)
            _write_linear(f, self.c1_block.fc1)
            _write_ln(f, self.c1_block.norm2)
            _write_linear(f, self.c1_block.fc2)
            _write_linear(f, self.c1_block.ada)
            _write_ln(f, self.blk_norm)
            _write_linear(f, self.blk_proj)
            _write_ln(f, self.pool_norm)
            _write_linear(f, self.pool_fc1)
            _write_linear(f, self.pool_fc2)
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


PDRPF3D_SEAT_DTYPE = np.dtype(
    [
        ("f_class", "<f4", (NUM_CLASSES, PF3W_CLASS_DIM)),
        ("r_norm", "<f4", (NUM_CLASSES,)),
        ("eq3", "<f4", (NUM_CLASSES,)),
        ("u_sd", "<f4", (NUM_CLASSES,)),
        ("w_joint", "<f4", (NUM_CLASSES,)),
        ("y_target", "<f4", (NUM_CLASSES,)),
    ]
)

PDRPF3D_RECORD_DTYPE = np.dtype(
    [
        ("pot", "<u4"),
        ("stacks", "<u4", (3,)),
        ("flags", "u1", (4,)),  # regime_tag, 0, 0, 0
        ("g_in", "<f4", (PF3W_GLOBAL_DIM,)),
        ("seats", PDRPF3D_SEAT_DTYPE, (3,)),
    ]
)


def load_pdrpf3d_files(
    paths: List[Path],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], List[int]]:
    pots, stacks, g_ins, f_classes, r_norms, eq3s, u_sds, w_joints, ys = (
        [], [], [], [], [], [], [], [], []
    )
    counts: List[int] = []
    for p in paths:
        with p.open("rb") as f:
            magic = f.read(8)
            if magic != PDRPF3WD_MAGIC:
                raise ValueError(f"Bad .pdrpf3d magic in {p}: {magic!r}")
            n_cls, count = struct.unpack("<IQ", f.read(12))
            if int(n_cls) != NUM_CLASSES:
                raise ValueError(f"Unexpected n_cls={n_cls} in {p}")
        exp_bytes = 20 + int(count) * PDRPF3D_RECORD_DTYPE.itemsize
        if p.stat().st_size != exp_bytes:
            raise ValueError(
                f"Truncated/corrupt .pdrpf3d {p}: size={p.stat().st_size} != expected {exp_bytes}"
            )
        counts.append(int(count))
        mm = np.memmap(p, dtype=PDRPF3D_RECORD_DTYPE, mode="r", offset=20, shape=(count,))
        pots.append(np.asarray(mm["pot"], dtype=np.float32))
        stacks.append(np.asarray(mm["stacks"], dtype=np.float32))
        g_ins.append(np.asarray(mm["g_in"], dtype=np.float32))
        seats = mm["seats"]
        f_classes.append(np.asarray(seats["f_class"], dtype=np.float32))
        r_norms.append(np.asarray(seats["r_norm"], dtype=np.float32))
        eq3s.append(np.asarray(seats["eq3"], dtype=np.float32))
        u_sds.append(np.asarray(seats["u_sd"], dtype=np.float32))
        w_joints.append(np.asarray(seats["w_joint"], dtype=np.float32))
        ys.append(np.asarray(seats["y_target"], dtype=np.float32))

    def cat(xs):
        return torch.from_numpy(np.ascontiguousarray(np.concatenate(xs, axis=0))).to(device)

    return (
        {
            "pot": cat(pots),
            "stacks": cat(stacks),
            "g_in": cat(g_ins),
            "f_class": cat(f_classes),
            "r_norm": cat(r_norms),
            "eq3": cat(eq3s),
            "u_sd": cat(u_sds),
            "w_joint": cat(w_joints),
            "y_target": cat(ys),
        },
        counts,
    )
