"""PDRVN015-Tourney: Unified General-Utility Postflop ValueNet (ChipEV + ICM + FGS + Satellite + Rake Cap).

Implements Carbon's peer-reviewed architecture (`docs/tourney-icm-valuenet-design.md`):
- Exact `PDRVN014` (`SmoothSprSobolevNet`) backbone initialized from universal ChipEV `V14u`
- Zero-initialized, bias-free Tournament Adapter (~35K params, <+1.5% Rust inference latency):
  1. `g_risk_proj`: `[global_h, 23]` reading `[kappa_oop[11], kappa_ip[11], w_oop - w_ip]`
  2. `c1_ada_risk`: `[3*combo_h, 22]` Role-Ordered AdaLN delta reading `[kappa_own, kappa_opp]`
  3. `dec_ada_risk[r]`: `[3*combo_h, 22]` Role-Ordered AdaLN delta per round
  4. `dom_risk[r]`: `[combo_h, 22]` Role-Ordered Dominance bin-token risk embedding per round
  5. `tau_head`: Post-attention range-pooled bystander/rake tax scalar `tau_pred in [tau_min, tau_max]`
- Exact KKT scale-weighted box-clamped conservation projection `project_tourney_cons_torch`:
    `w_oop * E[u_oop] + w_ip * E[u_ip] = c_leaf0 - tau_pred`
  reducing bit-identically to `PDRVN014`'s `proj_zs` in zero-rake ChipEV (`kappa == 0, w == 0.5, tau == 0`).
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

from model_v11 import (
    NUM_COMBOS,
    PDRVN14_MAGIC,
    SmoothSprSobolevNet,
    VOL_STD_LO,
    VOL_STD_SPAN,
    compute_blocker_spectrum_gpu,
    compute_legal_bin_pair_mass_gpu,
    safe_conditional_mean,
)

PDRVN15_MAGIC = b"PDRVN015"
KAPPA_DIM = 11
RISK_GLOBAL_DIM = 2 * KAPPA_DIM + 1  # 23: [kappa_oop(11), kappa_ip(11), w_oop - w_ip]
RISK_ROLE_DIM = 2 * KAPPA_DIM        # 22: [kappa_own(11), kappa_opp(11)]
TAU_HIDDEN_DIM = 64


def project_tourney_cons_torch(
    po: torch.Tensor,
    pi: torch.Tensor,
    w_oop: torch.Tensor,
    w_ip: torch.Tensor,
    pair_mass: torch.Tensor,
    kkt_wo: torch.Tensor,
    kkt_wi: torch.Tensor,
    u_min_o: torch.Tensor,
    u_max_o: torch.Tensor,
    u_min_i: torch.Tensor,
    u_max_i: torch.Tensor,
    target_sum: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable KKT scale-weighted box-clamped conservation projection (batch FP32).

    Minimizes unweighted L2 distortion in pot-normalized space subject to:
      `kkt_wo * E[u_o] + kkt_wi * E[u_i] = target_sum` (`= c_sd - tau_pred`)
      and `u_p in [u_min_p, u_max_p]`.
    """
    po_f = po.float()
    pi_f = pi.float()
    wo_c = w_oop.float()
    wi_c = w_ip.float()
    pm = pair_mass.float().clamp_min(1e-8)

    kwo = kkt_wo.float().view(-1, 1)
    kwi = kkt_wi.float().view(-1, 1)
    lo_o = u_min_o.float().view(-1, 1)
    hi_o = u_max_o.float().view(-1, 1)
    lo_i = u_min_i.float().view(-1, 1)
    hi_i = u_max_i.float().view(-1, 1)
    target = target_sum.float().view(-1) * pm

    # Exact closed-form KKT multiplier for the unclamped hyperplane:
    #   lam0 = (sum_i wo_c*kwo*po + sum_j wi_c*kwi*pi - target) / (sum_i wo_c*kwo^2 + sum_j wi_c*kwi^2)
    raw_sum = (wo_c * po_f).sum(dim=1) * kwo.squeeze(1) + (wi_c * pi_f).sum(dim=1) * kwi.squeeze(1)
    denom = (
        wo_c.sum(dim=1) * (kwo.squeeze(1) ** 2)
        + wi_c.sum(dim=1) * (kwi.squeeze(1) ** 2)
    ).clamp_min(1e-12)
    lam = ((raw_sum - target) / denom).view(-1, 1)

    # Check if any active combo clips; if so, refine lam via 20-step vectorized bisection (detached lam,
    # straight-through exact KKT gradient on unclamped active combos via 1 Newton correction step).
    po_try = po_f - lam * kwo
    pi_try = pi_f - lam * kwi
    act_o = wo_c > 0.0
    act_i = wi_c > 0.0
    clipped = ((act_o & ((po_try < lo_o) | (po_try > hi_o))).any(dim=1)) | (
        (act_i & ((pi_try < lo_i) | (pi_try > hi_i))).any(dim=1)
    )
    if clipped.any():
        with torch.no_grad():
            lo = lam - 2.0
            hi = lam + 2.0
            for _ in range(10):
                so = (wo_c * torch.clamp(po_f - lo * kwo, lo_o, hi_o)).sum(dim=1) * kwo.squeeze(1)
                si = (wi_c * torch.clamp(pi_f - lo * kwi, lo_i, hi_i)).sum(dim=1) * kwi.squeeze(1)
                need = (so + si) < target
                lo = torch.where(need.view(-1, 1), lo - (hi - lo).clamp_min(1.0), lo)
            for _ in range(10):
                so = (wo_c * torch.clamp(po_f - hi * kwo, lo_o, hi_o)).sum(dim=1) * kwo.squeeze(1)
                si = (wi_c * torch.clamp(pi_f - hi * kwi, lo_i, hi_i)).sum(dim=1) * kwi.squeeze(1)
                need = (so + si) > target
                hi = torch.where(need.view(-1, 1), hi + (hi - lo).clamp_min(1.0), hi)
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                so = (wo_c * torch.clamp(po_f - mid * kwo, lo_o, hi_o)).sum(dim=1) * kwo.squeeze(1)
                si = (wi_c * torch.clamp(pi_f - mid * kwi, lo_i, hi_i)).sum(dim=1) * kwi.squeeze(1)
                above = (so + si) > target
                lo = torch.where(above.view(-1, 1), mid, lo)
                hi = torch.where(above.view(-1, 1), hi, mid)
            lam_star = 0.5 * (lo + hi)
        # 1 exact differentiable Newton/KKT step around lam_star on the active interior set!
        po_s = torch.clamp(po_f - lam_star * kwo, lo_o, hi_o)
        pi_s = torch.clamp(pi_f - lam_star * kwi, lo_i, hi_i)
        free_o = act_o & (po_f - lam_star * kwo > lo_o) & (po_f - lam_star * kwo < hi_o)
        free_i = act_i & (pi_f - lam_star * kwi > lo_i) & (pi_f - lam_star * kwi < hi_i)
        res = (wo_c * po_s).sum(dim=1) * kwo.squeeze(1) + (wi_c * pi_s).sum(dim=1) * kwi.squeeze(1) - target
        free_den = (
            (wo_c * free_o.float()).sum(dim=1) * (kwo.squeeze(1) ** 2)
            + (wi_c * free_i.float()).sum(dim=1) * (kwi.squeeze(1) ** 2)
        ).clamp_min(1e-8)
        lam_diff = lam_star + (res / free_den).view(-1, 1)
        lam = torch.where(clipped.view(-1, 1), lam_diff, lam)

    po_out = torch.clamp(po_f - lam * kwo, lo_o, hi_o)
    pi_out = torch.clamp(pi_f - lam * kwi, lo_i, hi_i)
    return po_out, pi_out


def _forward_adaln_with_delta(block, x: torch.Tensor, ctx: torch.Tensor, ada_delta: torch.Tensor) -> torch.Tensor:
    """Apply `AdaLNResBlock` with an additive modulation delta `[B, 1, 3*dim]`."""
    mod = block.ada(F.silu(ctx)).unsqueeze(1) + ada_delta
    shift1, scale1, gate = mod.chunk(3, dim=-1)
    h = block.norm1(x) * (1.0 + scale1) + shift1
    h = F.silu(block.fc1(h))
    h = block.fc2(block.norm2(h))
    return x + (1.0 + gate) * h


class TourneySobolevNet(SmoothSprSobolevNet):
    """`PDRVN015-Tourney`: `SmoothSprSobolevNet` (`PDRVN014`) + Zero-Init Tournament Adapter."""

    def __init__(
        self,
        global_h: int = 256,
        global_blocks: int = 3,
        context_dim: int = 160,
        combo_h: int = 48,
        num_eq_bins: int = 16,
        num_heads: int = 4,
        num_rounds: int = 2,
        street_tag: int = 3,
        global_in: int = 53,
    ):
        super().__init__(
            global_h=global_h,
            global_blocks=global_blocks,
            context_dim=context_dim,
            combo_h=combo_h,
            num_eq_bins=num_eq_bins,
            num_heads=num_heads,
            num_rounds=num_rounds,
            street_tag=street_tag,
            global_in=global_in,
            enhanced_head=True,
            full_spr_backbone=True,
            has_draw_geom=True,
        )
        # Zero-initialized, bias-free risk projections -> exact 0.000000 shift when kappa == 0!
        self.g_risk_proj = nn.Linear(RISK_GLOBAL_DIM, global_h, bias=False)
        self.c1_ada_risk = nn.Linear(RISK_ROLE_DIM, combo_h * 3, bias=False)
        self.dec_ada_risk = nn.ModuleList(
            [nn.Linear(RISK_ROLE_DIM, combo_h * 3, bias=False) for _ in range(num_rounds)]
        )
        self.dom_risk = nn.ModuleList(
            [nn.Linear(RISK_ROLE_DIM, combo_h, bias=False) for _ in range(num_rounds)]
        )
        tau_in_dim = context_dim + 2 * combo_h + RISK_GLOBAL_DIM
        self.tau_fc1 = nn.Linear(tau_in_dim, TAU_HIDDEN_DIM)
        self.tau_fc2 = nn.Linear(TAU_HIDDEN_DIM, 1)
        self.c_tau_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.zero_init_tourney_adapter()

    @torch.no_grad()
    def zero_init_tourney_adapter(self) -> None:
        nn.init.zeros_(self.g_risk_proj.weight)
        nn.init.zeros_(self.c1_ada_risk.weight)
        for m in self.dec_ada_risk:
            nn.init.zeros_(m.weight)
        for m in self.dom_risk:
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.tau_fc2.weight)
        nn.init.zeros_(self.tau_fc2.bias)
        self.c_tau_raw.fill_(0.0)

    def forward_tourney(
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
        risk_global_23: Optional[torch.Tensor] = None,
        kkt_wo: Optional[torch.Tensor] = None,
        kkt_wi: Optional[torch.Tensor] = None,
        s_min: Optional[torch.Tensor] = None,
        s_max: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning `(po_raw, pi_raw, tau_pred, c_sd, spr_val)` in FP32.

        When `risk_global_23 is None` (or identically zero with zero-init adapter), matches
        `PDRVN014`'s `_forward_core` to `< 1e-6`!
        """
        bsz = g_in.shape[0]
        device = g_in.device
        dtype = g_in.dtype

        w_raw = g_in[:, 47:48].float() * 4.0
        spr_val = torch.expm1(w_raw.clamp(-2.0, 6.0)).clamp_min(0.0)  # [B, 1]

        g_clean = g_in
        fo_clean = f_oop
        fi_clean = f_ip

        if risk_global_23 is None:
            r23 = torch.zeros((bsz, RISK_GLOBAL_DIM), device=device, dtype=dtype)
        else:
            r23 = risk_global_23.to(device=device, dtype=dtype)
        ko = r23[:, :KAPPA_DIM]
        ki = r23[:, KAPPA_DIM : 2 * KAPPA_DIM]
        r_role_o = torch.cat([ko, ki], dim=-1)  # [B, 22]
        r_role_i = torch.cat([ki, ko], dim=-1)  # [B, 22]

        h_in = self.g_in_proj(g_clean) + self.g_risk_proj(r23)
        h = F.silu(self.g_in_norm(h_in))
        for blk in self.g_blocks:
            h = blk(h)
        ctx = self.g_out_proj(self.g_out_norm(h))
        g1 = self.c1_g_proj(ctx).unsqueeze(1)

        c0_idx = combo_cards[:, 0]
        c1_idx = combo_cards[:, 1]
        spec_oop = compute_blocker_spectrum_gpu(ip_r, eq_ip, c0_idx, c1_idx)
        spec_ip = compute_blocker_spectrum_gpu(oop_r, eq_oop, c0_idx, c1_idx)

        c_in_o = F.silu(self.c1_in_norm(self.c1_f_proj(fo_clean) + self.c1_spec_proj(spec_oop) + g1))
        c_in_i = F.silu(self.c1_in_norm(self.c1_f_proj(fi_clean) + self.c1_spec_proj(spec_ip) + g1))
        c_oop = _forward_adaln_with_delta(self.c1_block, c_in_o, ctx, self.c1_ada_risk(r_role_o).unsqueeze(1))
        c_ip = _forward_adaln_with_delta(self.c1_block, c_in_i, ctx, self.c1_ada_risk(r_role_i).unsqueeze(1))

        vol_oop = ((fo_clean[..., 3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0)
        vol_ip = ((fi_clean[..., 3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0)
        wo_norm = w_oop / w_oop.sum(dim=1, keepdim=True).clamp_min(1e-8)
        wi_norm = w_ip / w_ip.sum(dim=1, keepdim=True).clamp_min(1e-8)

        Jn, Jn_row, Jn_col = compute_legal_bin_pair_mass_gpu(
            oop_r, ip_r, eq_oop, eq_ip, vol_oop, vol_ip, c0_idx, c1_idx, num_eq_bins=self.num_eq_bins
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

            dim = c_oop.shape[-1]
            be = dom_layer.num_eq_bins
            nb = dom_layer.num_bins
            nh = dom_layer.num_heads
            dh = dom_layer.head_dim
            bo, _ = dom_layer._pool_to_2d_bins(c_oop, eq_oop, vol_oop, wo_norm)
            bi, _ = dom_layer._pool_to_2d_bins(c_ip, eq_ip, vol_ip, wi_norm)
            dr_o = self.dom_risk[r_idx](r_role_o).unsqueeze(1)  # [B, 1, C]
            dr_i = self.dom_risk[r_idx](r_role_i).unsqueeze(1)  # [B, 1, C]
            tokens = torch.cat([bo + dr_o, bi + dr_i], dim=1) + dom_layer.bin_pos.unsqueeze(0)
            t_cn = dom_layer.conv_norm(tokens)
            lanes_in = t_cn.view(bsz * 4, be, dim).transpose(1, 2)
            lanes_cv = dom_layer.conv(lanes_in).transpose(1, 2).reshape(bsz, 4 * be, dim)
            tokens = tokens + dom_layer.conv_out(F.silu(lanes_cv))
            tn = dom_layer.attn_norm(tokens)
            n_tok = 4 * be
            q = dom_layer.q_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
            k = dom_layer.k_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
            v = dom_layer.v_proj(tn).view(bsz, n_tok, nh, dh).permute(0, 2, 1, 3)
            bias = dom_layer.rel_bias[:, dom_layer._rel_pair, dom_layer._rel_diff].unsqueeze(0)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(dh)) + bias.float()
            attn = F.softmax(scores, dim=-1).to(v.dtype)
            a_out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(bsz, n_tok, dim)
            tokens = tokens + dom_layer.o_proj(a_out)
            tokens = tokens + dom_layer.ffn_fc2(F.silu(dom_layer.ffn_fc1(dom_layer.ffn_norm(tokens))))
            curve_o = tokens[:, :nb, :]
            curve_i = tokens[:, nb:, :]
            own_o = dom_layer._interp_2d(curve_o, eq_oop, vol_oop)
            opps_o = dom_layer._interp_1d(curve_i[:, :be, :], eq_oop)
            oppd_o = dom_layer._interp_1d(curve_i[:, be:, :], eq_oop)
            dom_o = dom_layer.read_proj(dom_layer.read_norm(torch.cat([own_o, opps_o, oppd_o], dim=-1)))
            own_i = dom_layer._interp_2d(curve_i, eq_ip, vol_ip)
            opps_i = dom_layer._interp_1d(curve_o[:, :be, :], eq_ip)
            oppd_i = dom_layer._interp_1d(curve_o[:, be:, :], eq_ip)
            dom_i = dom_layer.read_proj(dom_layer.read_norm(torch.cat([own_i, opps_i, oppd_i], dim=-1)))

            with torch.autocast(device_type=curve_o.device.type, enabled=False):
                uo = dom_layer.transfer_u(curve_o).float().view(bsz, nb, M, R_m)
                vi = dom_layer.transfer_v(curve_i).float().view(bsz, nb, M, R_m)
                t_mats = torch.einsum("bkmr,blmr->bmkl", uo, vi) * inv_sqrt_rm
                jn_m = Jn.unsqueeze(1)
                t_bin_o = safe_conditional_mean((jn_m * t_mats).sum(dim=-1), Jn_row.unsqueeze(1)).transpose(1, 2)
                t_bin_i = -safe_conditional_mean((jn_m * t_mats).sum(dim=-2), Jn_col.unsqueeze(1)).transpose(1, 2)
                to_r = dom_layer._interp_2d(t_bin_o, eq_oop.float(), vol_oop.float())
                ti_r = dom_layer._interp_2d(t_bin_i, eq_ip.float(), vol_ip.float())

            t_o_acc = to_r if t_o_acc is None else (t_o_acc + to_r)
            t_i_acc = ti_r if t_i_acc is None else (t_i_acc + ti_r)

            if r_idx == self.num_rounds - 1:
                last_curve_o = curve_o
                last_curve_i = curve_i
                last_dom = dom_layer

            dec_o_in = c_oop + blk_o + dom_o
            dec_i_in = c_ip + blk_i + dom_i
            c_oop = _forward_adaln_with_delta(dec_layer, dec_o_in, ctx, self.dec_ada_risk[r_idx](r_role_o).unsqueeze(1))
            c_ip = _forward_adaln_with_delta(dec_layer, dec_i_in, ctx, self.dec_ada_risk[r_idx](r_role_i).unsqueeze(1))

        c_all = torch.cat([c_oop, c_ip], dim=1)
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

            if self.combo_nl_h > 0 and self.combo_nl_c is not None:
                assert self.combo_nl_s is not None and self.combo_nl_out is not None
                u_c = self.combo_nl_c(c_norm)
                u_s = self.combo_nl_s(phi).unsqueeze(1)
                z_nl = u_c + u_s
                a_nl = z_nl * torch.sigmoid(z_nl)
                raw_nl = self.combo_nl_out(a_nl).squeeze(-1)
                nl_v = phi[:, 0:1] * raw_nl
                v_eqr_o = v_eqr_o + nl_v[:, :NUM_COMBOS]
                v_eqr_i = v_eqr_i + nl_v[:, NUM_COMBOS:]

            g_bo, g_bi, _, _ = self.game_head.forward_with_deriv(
                last_curve_o, last_curve_i, Jn, Jn_row, Jn_col, spr_val, phi=phi, dphi_dw=dphi_dw
            )
            g_o = last_dom._interp_2d(g_bo, eq_o_f, vol_oop.float()).squeeze(-1)
            g_i = last_dom._interp_2d(g_bi, eq_i_f, vol_ip.float()).squeeze(-1)

            po = v_eqr_o + g_o
            pi = v_eqr_i + g_i

            # Post-attention range-pooled bystander/rake tax scalar head (exact showdown-centered!)
            mean_co = last_curve_o.float().mean(dim=1)  # [B, C]
            mean_ci = last_curve_i.float().mean(dim=1)  # [B, C]
            tau_in = torch.cat([ctx.float(), mean_co, mean_ci, r23.float()], dim=-1)
            raw_tau = self.tau_fc2(F.silu(self.tau_fc1(tau_in))).squeeze(-1)  # [B]
            c_tau = F.softplus(self.c_tau_raw.float()) + 0.1
            s_gate = spr_val.squeeze(1) / (spr_val.squeeze(1) + c_tau)
            mean_eq_o = (wo_norm.float() * eq_o_f).sum(dim=1)
            mean_eq_i = (wi_norm.float() * eq_i_f).sum(dim=1)
            if kkt_wo is None or kkt_wi is None or s_min is None or s_max is None:
                c_sd = torch.full_like(raw_tau, 0.5)
                tau_pred = torch.zeros_like(raw_tau)
            else:
                smin = s_min.float().view(-1)
                smax = s_max.float().view(-1)
                c_sd = torch.clamp(kkt_wo.float().view(-1) * mean_eq_o + kkt_wi.float().view(-1) * mean_eq_i, smin, smax)
                z = torch.tanh(raw_tau)
                delta_pos = (c_sd - smin).clamp_min(0.0)
                delta_neg = (smax - c_sd).clamp_min(0.0)
                tau_pred = s_gate * torch.where(z >= 0.0, z * delta_pos, z * delta_neg)

        return po, pi, tau_pred, c_sd, spr_val

    @torch.no_grad()
    def export_pdrvn15(self, path: str | Path) -> None:
        """Export `PDRVN015` = exact `PDRVN014` payload (with `PDRVN015` magic) + TourneyAdapterV15 tail."""
        path = Path(path)
        tmp_v14 = path.with_suffix(".tmp_v14")
        self.export_pdrvn11(tmp_v14)
        raw_v14 = tmp_v14.read_bytes()
        tmp_v14.unlink(missing_ok=True)
        assert raw_v14[:8] == PDRVN14_MAGIC, f"Unexpected inner magic {raw_v14[:8]!r}"

        def _f32_bytes(t: torch.Tensor) -> bytes:
            return np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f4").tobytes()

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRVN15_MAGIC)
            f.write(raw_v14[8:])
            # TourneyAdapterV15 tail (exact Rust read order!)
            f.write(_f32_bytes(self.g_risk_proj.weight))
            f.write(_f32_bytes(self.c1_ada_risk.weight))
            for r in range(self.num_rounds):
                f.write(_f32_bytes(self.dec_ada_risk[r].weight))
                f.write(_f32_bytes(self.dom_risk[r].weight))
            f.write(_f32_bytes(self.tau_fc1.weight))
            f.write(_f32_bytes(self.tau_fc1.bias))
            f.write(_f32_bytes(self.tau_fc2.weight))
            f.write(_f32_bytes(self.tau_fc2.bias))
            f.write(struct.pack("<f", float(self.c_tau_raw.item())))

    @torch.no_grad()
    def load_pdrvn14_or_15(self, path: str | Path) -> None:
        """Load either `PDRVN014` (warm-starting backbone + zero-init adapter) or `PDRVN015` (full)."""
        path = Path(path)
        raw = path.read_bytes()
        magic = raw[:8]
        if magic == PDRVN14_MAGIC:
            self.load_pdrvn11(path)
            self.zero_init_tourney_adapter()
            return
        if magic != PDRVN15_MAGIC:
            raise ValueError(f"Expected PDRVN014 or PDRVN015, got {magic!r}")

        # Compute exact tail byte offset from the end of file, then parse V14 backbone + V15 tail!
        def _read_from_buf(buf: bytes, off: int, t: torch.Tensor) -> int:
            n = t.numel() * 4
            arr = np.frombuffer(buf[off : off + n], dtype="<f4").reshape(t.shape).copy()
            t.copy_(torch.from_numpy(arr).to(device=t.device, dtype=t.dtype))
            return off + n

        tail_floats = (
            self.g_risk_proj.weight.numel()
            + self.c1_ada_risk.weight.numel()
            + sum(m.weight.numel() for m in self.dec_ada_risk)
            + sum(m.weight.numel() for m in self.dom_risk)
            + self.tau_fc1.weight.numel()
            + self.tau_fc1.bias.numel()
            + self.tau_fc2.weight.numel()
            + self.tau_fc2.bias.numel()
            + 1
        )
        off = len(raw) - tail_floats * 4
        assert off > 48, f"Truncated PDRVN015 file: len={len(raw)}, tail={tail_floats * 4}"

        tmp = path.with_suffix(".tmp_load14")
        tmp.write_bytes(PDRVN14_MAGIC + raw[8:off])
        try:
            self.load_pdrvn11(tmp)
        finally:
            tmp.unlink(missing_ok=True)

        off = _read_from_buf(raw, off, self.g_risk_proj.weight)
        off = _read_from_buf(raw, off, self.c1_ada_risk.weight)
        for r in range(self.num_rounds):
            off = _read_from_buf(raw, off, self.dec_ada_risk[r].weight)
            off = _read_from_buf(raw, off, self.dom_risk[r].weight)
        off = _read_from_buf(raw, off, self.tau_fc1.weight)
        off = _read_from_buf(raw, off, self.tau_fc1.bias)
        off = _read_from_buf(raw, off, self.tau_fc2.weight)
        off = _read_from_buf(raw, off, self.tau_fc2.bias)
        (c_tau_val,) = struct.unpack("<f", raw[off : off + 4])
        self.c_tau_raw.fill_(c_tau_val)
        assert off + 4 == len(raw)


if __name__ == "__main__":
    # Quick local self-test: Zero-Curvature Identity Gate (PDRVN015 warm-started from V14u == V14u!)
    v14u = Path("work/models/flop_end_v14u_c48_r2.pdrvn")
    if v14u.exists():
        from suit_aug import build_combo_tables

        m14 = SmoothSprSobolevNet(
            global_h=256, global_blocks=3, context_dim=160, combo_h=48,
            num_eq_bins=16, num_heads=4, num_rounds=2, street_tag=3,
            global_in=53, enhanced_head=True, full_spr_backbone=True, has_draw_geom=True,
        ).eval()
        m14.load_pdrvn11(v14u)
        m15 = TourneySobolevNet(
            global_h=256, global_blocks=3, context_dim=160, combo_h=48,
            num_eq_bins=16, num_heads=4, num_rounds=2, street_tag=3, global_in=53,
        ).eval()
        m15.load_pdrvn14_or_15(v14u)
        torch.manual_seed(42)
        B = 4
        g = torch.randn(B, 57) * 0.2
        g[:, 47] = torch.tensor([0.1, 0.35, 0.65, 0.95])
        fo = torch.randn(B, NUM_COMBOS, 24) * 0.2
        fi = torch.randn(B, NUM_COMBOS, 24) * 0.2
        eqo = torch.rand(B, NUM_COMBOS)
        eqi = torch.rand(B, NUM_COMBOS)
        ro = torch.rand(B, NUM_COMBOS)
        ri = torch.rand(B, NUM_COMBOS)
        wo = ro * 0.5
        wi = ri * 0.5
        cc = torch.from_numpy(build_combo_tables()[0])
        with torch.no_grad():
            po14, pi14 = m14(g, fo, fi, eqo, eqi, ro, ri, wo, wi, cc)
            po15, pi15, tau15, _, _ = m15.forward_tourney(g, fo, fi, eqo, eqi, ro, ri, wo, wi, cc)
        err_o = float((po14 - po15).abs().max().item())
        err_i = float((pi14 - pi15).abs().max().item())
        print(f"PyTorch Zero-Curvature Identity Gate (V15 vs V14u): max_err_o={err_o:.2e} max_err_i={err_i:.2e} tau={tau15.abs().max().item():.2e}")
        assert err_o < 1e-5 and err_i < 1e-5
        tmp_out = Path("/tmp/test_v15_roundtrip.pdrvn")
        m15.export_pdrvn15(tmp_out)
        m15b = TourneySobolevNet(
            global_h=256, global_blocks=3, context_dim=160, combo_h=48,
            num_eq_bins=16, num_heads=4, num_rounds=2, street_tag=3, global_in=53,
        ).eval()
        m15b.load_pdrvn14_or_15(tmp_out)
        with torch.no_grad():
            po15b, pi15b, _, _, _ = m15b.forward_tourney(g, fo, fi, eqo, eqi, ro, ri, wo, wi, cc)
        rt_err = float((po15 - po15b).abs().max().item())
        tmp_out.unlink(missing_ok=True)
        print(f"PyTorch PDRVN015 export/load roundtrip max_err={rt_err:.2e}")
        assert rt_err < 1e-6
