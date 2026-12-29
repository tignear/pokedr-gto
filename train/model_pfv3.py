"""PDRPFVN3-ICM: Strictly Independently Affine-Invariant 1,755-Flop-Integrated ICM Preflop ValueNet.

Bit-exact PyTorch mirror of Rust `PreflopFlopAvgNet` (`PDRPFVN3`) in `crates/pokedr-agent/src/preflop_vnet.rs`:
- Warm-starts from `PDRPFVN2` (`preflop_flop_avg_v4u.pdrpfvn` or `v5b`) with zero-initialized, bias-free
  `PreflopIcmAdapterV3` (`~20K` params):
  * `g_risk_proj (28 -> global_h)`
  * `c1_ada_risk (28 -> 3 * combo_h)` (role-ordered `[kappa_own(14), kappa_opp(14)]`)
  * `dom_risk (28 -> combo_h)` (role-ordered)
  * `dec_ada_risk (28 -> 3 * combo_h)` (role-ordered)
  * `nzs_transfer_sb / nzs_transfer_bb (28 -> 1)` (zero-init non-zero-sum transfer residual)
  * `ko_head (combo_h -> 1)` + `c_ko_raw` (Coupled PKO step head, identically 0 on non-PKO)
- Exact-ChipEV-Identity Smooth Ceiling Warp (`alpha_ceil_p`)
- Differentiable 2D Convex-Hull Projection onto `conv(Gamma)` (`project_conv_gamma_torch`)
- Seat convention: `SB = IP (is_oop=False)`, `BB = OOP (is_oop=True)`.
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

from model_v16 import KAPPA_V16_DIM, project_conv_gamma_torch
from train_preflop_vnet import (
    NUM_CLASSES,
    PDRPFVN2_MAGIC,
    PF2_EQ_BIN_LO,
    PF2_EQ_BIN_SPAN,
    PF2_SPR_ANCHORS,
    PREMIUM_CLASS_INDICES,
    PreflopFlopAvgNetTorch,
)

PDRPFVN3_MAGIC = b"PDRPFVN3"
PF3_RISK_DIM = 2 * KAPPA_V16_DIM  # 28


def _adaln_with_delta(blk, x: torch.Tensor, ctx_silu: torch.Tensor, delta_ada: Optional[torch.Tensor]) -> torch.Tensor:
    mod = blk.ada(ctx_silu)
    if delta_ada is not None:
        mod = mod + delta_ada
    shift, scale, gate = mod.unsqueeze(1).chunk(3, dim=-1)
    h = blk.norm1(x) * (1.0 + scale) + shift
    h = F.silu(blk.fc1(h))
    h = blk.fc2(blk.norm2(h))
    return x + (1.0 + gate) * h


class PreflopIcmV3Net(PreflopFlopAvgNetTorch):
    """`PDRPFVN3-ICM`: General-utility 1,755-Flop-Integrated Preflop ValueNet."""

    def __init__(
        self,
        equity_169x169: np.ndarray,
        global_h: int = 192,
        combo_h: int = 96,
        num_bins: int = 16,
        num_heads: int = 4,
        transfer_rank: int = 16,
    ):
        super().__init__(
            equity_169x169=equity_169x169,
            global_h=global_h,
            combo_h=combo_h,
            num_bins=num_bins,
            num_heads=num_heads,
            transfer_rank=transfer_rank,
            version=2,
        )
        self.g_risk_proj = nn.Linear(PF3_RISK_DIM, global_h, bias=False)
        self.c1_ada_risk = nn.Linear(PF3_RISK_DIM, combo_h * 3, bias=False)
        self.dom_risk = nn.Linear(PF3_RISK_DIM, combo_h, bias=False)
        self.dec_ada_risk = nn.Linear(PF3_RISK_DIM, combo_h * 3, bias=False)
        self.nzs_transfer_sb = nn.Linear(PF3_RISK_DIM, 1, bias=False)
        self.nzs_transfer_bb = nn.Linear(PF3_RISK_DIM, 1, bias=False)
        self.ko_head = nn.Linear(combo_h, 1)
        self.c_ko_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.zero_init_v3_adapter()

    @torch.no_grad()
    def zero_init_v3_adapter(self) -> None:
        for mod in (
            self.g_risk_proj,
            self.c1_ada_risk,
            self.dom_risk,
            self.dec_ada_risk,
            self.nzs_transfer_sb,
            self.nzs_transfer_bb,
        ):
            nn.init.zeros_(mod.weight)
        nn.init.zeros_(self.ko_head.weight)
        nn.init.zeros_(self.ko_head.bias)
        self.c_ko_raw.fill_(0.0)

    def forward_v3(
        self,
        pot: torch.Tensor,
        eff: torch.Tensor,
        can_donk: torch.Tensor,
        sb_norm: torch.Tensor,
        bb_norm: torch.Tensor,
        kappa_oop_14: Optional[torch.Tensor] = None,
        kappa_ip_14: Optional[torch.Tensor] = None,
        alpha_ceil_o: Optional[torch.Tensor] = None,
        alpha_ceil_i: Optional[torch.Tensor] = None,
        delta_ko_raw_o: Optional[torch.Tensor] = None,
        delta_ko_raw_i: Optional[torch.Tensor] = None,
        own_reach_mask_prob: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(pred_sb [IP], pred_bb [OOP], m_bb, m_sb, total_mass, spr)`."""
        g_in, f_sb, f_bb, eq_sb, eq_bb, m_bb, m_sb, total_mass, spr = self.encode_features(
            pot, eff, can_donk, sb_norm, bb_norm
        )
        if self.training and own_reach_mask_prob > 0.0:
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
        device = sb_norm.device
        dtype = sb_norm.dtype

        has_risk = kappa_oop_14 is not None and kappa_ip_14 is not None
        if has_risk:
            assert kappa_oop_14 is not None and kappa_ip_14 is not None
            ko = kappa_oop_14.to(device=device, dtype=dtype)
            ki = kappa_ip_14.to(device=device, dtype=dtype)
            # Seat convention: SB = IP, BB = OOP!
            r_sb = torch.cat([ki, ko], dim=-1)  # [B, 28]
            r_bb = torch.cat([ko, ki], dim=-1)  # [B, 28]
        else:
            r_sb = None
            r_bb = None

        def eq_to_bin_pos(eq_side: torch.Tensor) -> torch.Tensor:
            return ((eq_side - PF2_EQ_BIN_LO) / PF2_EQ_BIN_SPAN).clamp(0.0, 1.0) * float(nb - 1)

        # 1. Global trunk
        g_lin = self.g_in_proj(g_in)
        if r_sb is not None:
            g_lin = g_lin + self.g_risk_proj(r_sb)
        g_state = F.silu(self.g_in_norm(g_lin))
        g_state = self.g_block(g_state)
        ctx_silu = F.silu(g_state)
        g_emb = self.g_to_c(ctx_silu)

        # 2. Round 1 AdaLN per-class encoder
        h_sb = self.c1_f_proj(f_sb) + g_emb.unsqueeze(1) + self.class_emb.unsqueeze(0) + self.seat_emb[0].view(1, 1, ch)
        h_bb = self.c1_f_proj(f_bb) + g_emb.unsqueeze(1) + self.class_emb.unsqueeze(0) + self.seat_emb[1].view(1, 1, ch)
        d_c1_sb = self.c1_ada_risk(r_sb) if r_sb is not None else None
        d_c1_bb = self.c1_ada_risk(r_bb) if r_bb is not None else None
        c_sb = _adaln_with_delta(self.c1_block, F.silu(self.c1_in_norm(h_sb)), ctx_silu, d_c1_sb)
        c_bb = _adaln_with_delta(self.c1_block, F.silu(self.c1_in_norm(h_bb)), ctx_silu, d_c1_bb)

        # 3. 13-Rank Split Blocker Hypergraph
        def split_blocker(opp_norm, opp_emb):
            m = opp_norm * self.combo_counts.unsqueeze(0)
            r_mass = torch.matmul(m, self.rank_inc.t())
            r_emb = torch.matmul(self.rank_inc.unsqueeze(0), m.unsqueeze(-1) * opp_emb)
            r_mean = torch.where(
                r_mass.unsqueeze(-1) > 1e-6,
                r_emb / r_mass.clamp_min(1e-6).unsqueeze(-1),
                torch.zeros_like(r_emb),
            )
            eh = r_mean[:, self.highs, :]
            el = r_mean[:, self.lows, :]
            cat = torch.cat([0.5 * (eh + el), (eh - el).abs()], dim=-1)
            return self.blk_proj(self.blk_norm(cat))

        blk_sb = split_blocker(bb_norm, c_bb)
        blk_bb = split_blocker(sb_norm, c_sb)

        # 4. Cross-Range Global Pool
        inv_tm = 1.0 / total_mass.clamp_min(1e-12).unsqueeze(-1)
        w_sb = sb_norm * m_bb * inv_tm
        w_bb = bb_norm * m_sb * inv_tm
        mean_sb = (w_sb.unsqueeze(-1) * c_sb).sum(dim=1)
        mean_bb = (w_bb.unsqueeze(-1) * c_bb).sum(dim=1)
        std_sb = ((w_sb.unsqueeze(-1) * (c_sb - mean_sb.unsqueeze(1)).pow(2)).sum(dim=1) + 1e-6).sqrt()
        std_bb = ((w_bb.unsqueeze(-1) * (c_bb - mean_bb.unsqueeze(1)).pow(2)).sum(dim=1) + 1e-6).sqrt()
        pool_in = torch.cat([mean_sb, mean_bb, std_sb, std_bb], dim=-1)
        pool_ctx = self.pool_fc2(F.silu(self.pool_fc1(self.pool_norm(pool_in))))

        # 5. 16-Bin Equity-Dominance Transformer + Non-Zero-Sum Transfer
        def soft_pool_bins(c_side, eq_side, w_side, mean_side, dom_r_delta):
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
            mean_e = (be + 1e-5 * mean_side.unsqueeze(1)) / (bm.unsqueeze(-1) + 1e-5)
            log_m = torch.log1p(bm * float(nb)) / 3.0
            bin_in = torch.cat([mean_e, log_m.unsqueeze(-1), valid.unsqueeze(-1)], dim=-1)
            tok = self.bin_in_proj(bin_in)
            if dom_r_delta is not None:
                tok = tok + dom_r_delta.unsqueeze(1)
            return tok, bm

        d_dom_sb = self.dom_risk(r_sb) if r_sb is not None else None
        d_dom_bb = self.dom_risk(r_bb) if r_bb is not None else None
        tok_sb, bin_mass_sb = soft_pool_bins(c_sb, eq_sb, w_sb, mean_sb, d_dom_sb)
        tok_bb, bin_mass_bb = soft_pool_bins(c_bb, eq_bb, w_bb, mean_bb, d_dom_bb)
        tokens = torch.cat([tok_sb, tok_bb], dim=1) + self.bin_pos.unsqueeze(0)

        an = self.attn_norm(tokens)
        q = self.q_proj(an).view(B, 2 * nb, nh, dh).transpose(1, 2)
        k = self.k_proj(an).view(B, 2 * nb, nh, dh).transpose(1, 2)
        v = self.v_proj(an).view(B, 2 * nb, nh, dh).transpose(1, 2)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)
        rb = self.rel_bias[:, self.rel_pair_idx, self.rel_diff_idx]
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

        uo = self.transfer_u(curve_sb)
        vi = self.transfer_v(curve_bb)
        t_mat = torch.matmul(uo, vi.transpose(-2, -1)) / math.sqrt(self.transfer_rank)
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
        if r_sb is not None and r_bb is not None:
            t_sb = t_sb + self.nzs_transfer_sb(r_sb)
            t_bb = t_bb + self.nzs_transfer_bb(r_bb)

        # 6. Round 2 AdaLN Decoder + SmoothSPR + Smooth Ceiling Warp + Coupled PKO Step Head
        d_dec_sb = self.dec_ada_risk(r_sb) if r_sb is not None else None
        d_dec_bb = self.dec_ada_risk(r_bb) if r_bb is not None else None
        d_sb = _adaln_with_delta(self.dec_block, c_sb + blk_sb + dom_sb + pool_ctx.unsqueeze(1), ctx_silu, d_dec_sb)
        d_bb = _adaln_with_delta(self.dec_block, c_bb + blk_bb + dom_bb + pool_ctx.unsqueeze(1), ctx_silu, d_dec_bb)
        norm_sb = self.out_norm(d_sb).float()
        norm_bb = self.out_norm(d_bb).float()
        out_sb = self.out_proj(norm_sb)
        out_bb = self.out_proj(norm_bb)

        spr_f = spr.float()
        c_pos = F.softplus(self.spr_scale.float()) + 1e-4
        spr_gate = (spr_f / (spr_f + c_pos)).unsqueeze(-1)
        basis = torch.stack(
            [
                spr_f / (spr_f + PF2_SPR_ANCHORS[0]),
                spr_f / (spr_f + PF2_SPR_ANCHORS[1]),
                spr_f / (spr_f + PF2_SPR_ANCHORS[2]),
                spr_f / (spr_f + PF2_SPR_ANCHORS[3]),
                spr_f / (spr_f + PF2_SPR_ANCHORS[4]),
                torch.log1p(spr_f) / 4.0,
            ],
            dim=-1,
        ).unsqueeze(1)
        x_sb = eq_sb.float() + (out_sb * basis).sum(dim=-1) + spr_gate * t_sb.float()
        x_bb = eq_bb.float() + (out_bb * basis).sum(dim=-1) + spr_gate * t_bb.float()

        if alpha_ceil_i is not None:
            ac_sb = alpha_ceil_i.float().view(-1, 1)
            pred_sb = x_sb + (ac_sb - 1.0) * (F.softplus(20.0 * (x_sb - 1.0)) / 20.0)
        else:
            pred_sb = x_sb
        if alpha_ceil_o is not None:
            ac_bb = alpha_ceil_o.float().view(-1, 1)
            pred_bb = x_bb + (ac_bb - 1.0) * (F.softplus(20.0 * (x_bb - 1.0)) / 20.0)
        else:
            pred_bb = x_bb

        c_ko = F.softplus(self.c_ko_raw.float()) + 0.1
        s_ko = (spr_f / (spr_f + c_ko)).unsqueeze(-1)
        if delta_ko_raw_i is not None:
            ko_sb = torch.sigmoid(self.ko_head(norm_sb).squeeze(-1))
            pred_sb = pred_sb + delta_ko_raw_i.float().view(-1, 1) * eq_sb.float() * ko_sb * s_ko
        if delta_ko_raw_o is not None:
            ko_bb = torch.sigmoid(self.ko_head(norm_bb).squeeze(-1))
            pred_bb = pred_bb + delta_ko_raw_o.float().view(-1, 1) * eq_bb.float() * ko_bb * s_ko

        return pred_sb, pred_bb, m_bb, m_sb, total_mass, spr

    @torch.no_grad()
    def export_pdrpfvn3(self, out_path: str | Path) -> None:
        out_path = Path(out_path)
        tmp_v2 = out_path.with_suffix(".tmp_v2")
        self.export_pdrpfvn(tmp_v2)
        raw_v2 = tmp_v2.read_bytes()
        tmp_v2.unlink(missing_ok=True)
        assert raw_v2[:8] == PDRPFVN2_MAGIC

        def _f32(t: torch.Tensor) -> bytes:
            return np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f4").tobytes()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(PDRPFVN3_MAGIC)
            f.write(raw_v2[8:])
            f.write(_f32(self.g_risk_proj.weight))
            f.write(_f32(self.c1_ada_risk.weight))
            f.write(_f32(self.dom_risk.weight))
            f.write(_f32(self.dec_ada_risk.weight))
            f.write(_f32(self.nzs_transfer_sb.weight))
            f.write(_f32(self.nzs_transfer_bb.weight))
            f.write(_f32(self.ko_head.weight))
            f.write(_f32(self.ko_head.bias))
            f.write(struct.pack("<f", float(self.c_ko_raw.item())))

    @classmethod
    @torch.no_grad()
    def load_pdrpfvn2_or_3(cls, path: str | Path) -> "PreflopIcmV3Net":
        raw = Path(path).read_bytes()
        magic = raw[:8]
        if magic not in (PDRPFVN2_MAGIC, PDRPFVN3_MAGIC):
            raise ValueError(f"Expected PDRPFVN2 or PDRPFVN3, got {magic!r}")
        off = 8
        gh, ch, nb, nh, tr = struct.unpack_from("<5I", raw, off)
        off += 20
        eq_n = NUM_CLASSES * NUM_CLASSES
        eq_arr = np.frombuffer(raw, dtype="<f4", count=eq_n, offset=off).copy()
        off += eq_n * 4
        net = cls(eq_arr, global_h=gh, combo_h=ch, num_bins=nb, num_heads=nh, transfer_rank=tr)

        def rd(t: torch.Tensor) -> None:
            nonlocal off
            n = t.numel()
            vals = np.frombuffer(raw, dtype="<f4", count=n, offset=off).copy()
            off += n * 4
            t.copy_(torch.from_numpy(vals).view_as(t))

        def rd_lin(lin: nn.Linear) -> None:
            rd(lin.weight)
            rd(lin.bias)

        def rd_ln(ln: nn.LayerNorm) -> None:
            rd(ln.weight)
            rd(ln.bias)

        rd_lin(net.g_in_proj)
        rd_ln(net.g_in_norm)
        rd_ln(net.g_block.norm1)
        rd_lin(net.g_block.fc1)
        rd_ln(net.g_block.norm2)
        rd_lin(net.g_block.fc2)
        rd_lin(net.g_to_c)
        rd_lin(net.c1_f_proj)
        rd(net.class_emb)
        rd(net.seat_emb)
        rd_ln(net.c1_in_norm)
        rd_ln(net.c1_block.norm1)
        rd_lin(net.c1_block.fc1)
        rd_ln(net.c1_block.norm2)
        rd_lin(net.c1_block.fc2)
        rd_lin(net.c1_block.ada)
        rd_ln(net.blk_norm)
        rd_lin(net.blk_proj)
        rd_ln(net.pool_norm)
        rd_lin(net.pool_fc1)
        rd_lin(net.pool_fc2)
        rd_lin(net.bin_in_proj)
        rd(net.bin_pos)
        rd_ln(net.attn_norm)
        rd_lin(net.q_proj)
        rd_lin(net.k_proj)
        rd_lin(net.v_proj)
        rd_lin(net.o_proj)
        rd(net.rel_bias)
        rd_ln(net.ffn_norm)
        rd_lin(net.ffn_fc1)
        rd_lin(net.ffn_fc2)
        rd_ln(net.read_norm)
        rd_lin(net.read_proj)
        rd_lin(net.transfer_u)
        rd_lin(net.transfer_v)
        rd_ln(net.dec_block.norm1)
        rd_lin(net.dec_block.fc1)
        rd_ln(net.dec_block.norm2)
        rd_lin(net.dec_block.fc2)
        rd_lin(net.dec_block.ada)
        rd_ln(net.out_norm)
        rd_lin(net.out_proj)
        rd(net.spr_scale)
        if magic == PDRPFVN3_MAGIC:
            rd(net.g_risk_proj.weight)
            rd(net.c1_ada_risk.weight)
            rd(net.dom_risk.weight)
            rd(net.dec_ada_risk.weight)
            rd(net.nzs_transfer_sb.weight)
            rd(net.nzs_transfer_bb.weight)
            rd_lin(net.ko_head)
            rd(net.c_ko_raw)
        assert off == len(raw), f"Byte offset mismatch {off} vs {len(raw)}"
        return net


if __name__ == "__main__":
    torch.manual_seed(77)
    eq = np.full((169, 169), 0.5, dtype=np.float32)
    net = PreflopIcmV3Net(eq, global_h=64, combo_h=32, num_bins=16, num_heads=4, transfer_rank=8)
    B = 2
    pot = torch.tensor([1000.0, 2000.0])
    eff = torch.tensor([4000.0, 6000.0])
    donk = torch.tensor([1.0, 0.0])
    sb = torch.rand(B, 169)
    bb = torch.rand(B, 169)
    sb = sb / (sb * net.combo_counts).sum(dim=-1, keepdim=True)
    bb = bb / (bb * net.combo_counts).sum(dim=-1, keepdim=True)
    net.eval()
    with torch.no_grad():
        s2, b2, _, _, _, _ = net.forward(pot, eff, donk, sb, bb)
        s3, b3, _, _, _, _ = net.forward_v3(pot, eff, donk, sb, bb)
        err = max((s2 - s3).abs().max().item(), (b2 - b3).abs().max().item())
        print(f"PDRPFVN3 G2 ChipEV parity vs PDRPFVN2: max_err={err:.2e}")
        assert err < 1e-6
        tmp = Path("/tmp/test_pfv3.pdrpfvn")
        net.export_pdrpfvn3(tmp)
        net2 = PreflopIcmV3Net.load_pdrpfvn2_or_3(tmp)
        tmp.unlink(missing_ok=True)
        ko = torch.randn(B, 14) * 0.2
        ki = torch.randn(B, 14) * 0.2
        sa, ba, _, _, _, _ = net.forward_v3(pot, eff, donk, sb, bb, ko, ki, torch.tensor([0.2, 0.9]), torch.tensor([0.8, 0.1]), torch.tensor([0.4, 0.0]), torch.tensor([0.0, 0.2]))
        sb_, bb_, _, _, _, _ = net2.forward_v3(pot, eff, donk, sb, bb, ko, ki, torch.tensor([0.2, 0.9]), torch.tensor([0.8, 0.1]), torch.tensor([0.4, 0.0]), torch.tensor([0.0, 0.2]))
        rt = max((sa - sb_).abs().max().item(), (ba - bb_).abs().max().item())
        print(f"PDRPFVN3 Export/Load roundtrip parity: max_err={rt:.2e}")
        assert rt == 0.0
    print("ALL PDRPFVN3 PYTORCH SELF-TESTS PASSED!")
