"""PDRVN016-ICM: Strictly Independently Affine-Invariant General-Utility Postflop ValueNet.

Upgrades `PDRVN015` with all 6 architectural fixes from the Principal ICM Red-Team Blueprint:
1. Unbounded `kappa_v16[14]` (`asinh` dual-scale + `ell_BF_call` + tie curvature + `delta_KO`/`delta_bust`)
   and **DROP `w_oop - w_ip`** from backbone (`RISK_GLOBAL_DIM = 28`) -> **100% strictly independently
   affine-invariant** under `(u_O, u_I) -> (a_O u_O + b_O, a_I u_I + b_I)` with `a_O != a_I`!
2. Exact `SPR = 0` tie baseline: `u_{0,p} = eq_p + p_tie * (u_tie_p - 0.5)`.
3. **Curve-Native `SmoothLegalRaiseGameHead` (0 new params)**: evaluates exact `(u_tilde_O, u_tilde_I)`
   at all 3 anchor bet sizes `b_a` and raise sizes `r_a` -> automatic bubble MDF collapse, PKO shove-equity
   jump, true non-zero-sum payoffs `(G_o, G_i)`, and bit-exact `PDRVN014` identity in ChipEV!
4. Zero-init non-zero-sum bin transfer residual `(transfer_delta_o, transfer_delta_i)` relaxing
   anti-symmetric `t_bin_i = -t_bin_o` ONLY when `kappa != 0`.
5. **Exact-ChipEV-Identity Smooth Ceiling Warp** + **Coupled PKO Step Head**:
   - `v_{p,cont} = x_p + (alpha_ceil_p - 1.0) * softplus(20 * (x_p - 1.0)) / 20.0` (0 ULPs diff from
     `PDRVN014` in ChipEV; strictly monotone `dv/dx > 0` eliminating flat-satellite ceiling death!).
   - `v_p = v_{p,cont} + delta_ko_raw_p * eq_p * sigmoid(ko_head(c_norm_p)) * s / (s + c_ko)` (`0.0`
     identically on non-PKO games!).
6. **Exact 2D Convex-Hull Projection `conv(Gamma)`**: replaces fragile `tau_fc1/tau_fc2` and `w_O/w_I`
   KKT Lagrange blowup with unweighted 2D convex-hull projection + decoupled 1D box-clamped translations,
   reducing identically to ChipEV zero-sum `E[V_O] + E[V_I] = 1.0` when `Gamma` is linear!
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

from model_v8 import GAME_BET_FRACS
from model_v11 import (
    GAME_RAISE_EXTRA,
    NUM_COMBOS,
    PDRVN14_MAGIC,
    SmoothSprSobolevNet,
    VOL_STD_LO,
    VOL_STD_SPAN,
    compute_blocker_spectrum_gpu,
    compute_legal_bin_pair_mass_gpu,
    safe_conditional_mean,
)
from model_v15 import _forward_adaln_with_delta

PDRVN16_MAGIC = b"PDRVN016"
KAPPA_V16_DIM = 14
RISK_GLOBAL_DIM_V16 = 2 * KAPPA_V16_DIM  # 28: [kappa_oop(14), kappa_ip(14)] — NO w_oop - w_ip!
RISK_ROLE_DIM_V16 = 2 * KAPPA_V16_DIM    # 28: [kappa_own(14), kappa_opp(14)]
HU_CURVE_KNOTS = 65


def eval_curve_knots_torch(
    knots: torch.Tensor,
    bust_plus: torch.Tensor,
    ko_minus: torch.Tensor,
    spr: torch.Tensor,
    xi: torch.Tensor,
) -> torch.Tensor:
    """Vectorized exact piecewise-linear lookup on `HuUtilityCurve` 65 knots + boundary limits.

    Args:
        knots: `[B, 65]` normalized `u_tilde_p` knots over `[-s, 1 + s]`.
        bust_plus: `[B]` continuous one-sided limit at `(-s)^+`.
        ko_minus: `[B]` continuous one-sided limit at `(1+s)^-`.
        spr: `[B, 1]` effective SPR `s`.
        xi: `[B, ...]` query points in `[-s, 1 + s]`.
    """
    orig_shape = xi.shape
    bsz = knots.shape[0]
    xi_flat = xi.reshape(bsz, -1).float()
    s = spr.reshape(bsz, 1).float().clamp_min(0.0)
    x = torch.clamp(xi_flat, min=-s, max=1.0 + s)
    span = (1.0 + 2.0 * s).clamp_min(1e-12)
    n_seg = HU_CURVE_KNOTS - 1

    pos = ((x + s) / span) * float(n_seg)
    idx = torch.clamp(pos.floor().long(), 0, n_seg - 1)
    t = torch.clamp(pos - idx.float(), 0.0, 1.0)

    y0_raw = knots.gather(1, idx)
    y1_raw = knots.gather(1, idx + 1)
    y0 = torch.where(idx == 0, bust_plus.reshape(bsz, 1), y0_raw)
    y1 = torch.where(idx == (n_seg - 1), ko_minus.reshape(bsz, 1), y1_raw)
    val = y0 + t * (y1 - y0)

    # Exact endpoint hits take the true boundary knot (including KO / bust step jumps!)
    val = torch.where(x <= (-s + 1e-9), knots[:, 0:1], val)
    val = torch.where(x >= (1.0 + s - 1e-9), knots[:, -1:], val)
    return val.reshape(orig_shape)


def _shift_1d_box_clamped_torch(
    preds: torch.Tensor,
    weights: torch.Tensor,
    pair_mass: torch.Tensor,
    target_mean: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
) -> torch.Tensor:
    """Differentiable decoupled 1D box-clamped translation to hit `target_mean`."""
    p_f = preds.float()
    w_f = weights.float()
    pm = pair_mass.float().clamp_min(1e-8)
    lo_b = lo.float().view(-1, 1)
    hi_b = hi.float().view(-1, 1)
    tgt = target_mean.float().view(-1) * pm

    cur = (w_f * p_f).sum(dim=1)
    delta0 = ((tgt - cur) / pm).view(-1, 1)
    p_try = p_f + delta0
    act = w_f > 0.0
    clipped = (act & ((p_try < lo_b) | (p_try > hi_b))).any(dim=1)
    if clipped.any():
        with torch.no_grad():
            span = (hi_b - lo_b).clamp_min(1.0)
            d_lo = delta0 - span
            d_hi = delta0 + span
            for _ in range(10):
                s = (w_f * torch.clamp(p_f + d_lo, lo_b, hi_b)).sum(dim=1)
                need = s > tgt
                d_lo = torch.where(need.view(-1, 1), d_lo - span, d_lo)
            for _ in range(10):
                s = (w_f * torch.clamp(p_f + d_hi, lo_b, hi_b)).sum(dim=1)
                need = s < tgt
                d_hi = torch.where(need.view(-1, 1), d_hi + span, d_hi)
            for _ in range(24):
                mid = 0.5 * (d_lo + d_hi)
                s = (w_f * torch.clamp(p_f + mid, lo_b, hi_b)).sum(dim=1)
                below = s < tgt
                d_lo = torch.where(below.view(-1, 1), mid, d_lo)
                d_hi = torch.where(below.view(-1, 1), d_hi, mid)
            d_star = 0.5 * (d_lo + d_hi)
        p_s = torch.clamp(p_f + d_star, lo_b, hi_b)
        free = act & (p_f + d_star > lo_b) & (p_f + d_star < hi_b)
        res = tgt - (w_f * p_s).sum(dim=1)
        free_den = (w_f * free.float()).sum(dim=1).clamp_min(1e-8)
        d_diff = d_star + (res / free_den).view(-1, 1)
        delta = torch.where(clipped.view(-1, 1), d_diff, delta0)
    else:
        delta = delta0
    return torch.clamp(p_f + delta, lo_b, hi_b)


def project_conv_gamma_torch(
    po: torch.Tensor,
    pi: torch.Tensor,
    w_oop: torch.Tensor,
    w_ip: torch.Tensor,
    pair_mass: torch.Tensor,
    u_max_o: torch.Tensor,
    u_max_i: torch.Tensor,
    hull_pts: Optional[torch.Tensor] = None,
    hull_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 2D Convex-Hull Projection onto `conv(Gamma) cap ([0, u_max_O] x [0, u_max_I])`.

    - Strictly independently affine-invariant (zero dependence on `w_O, w_I`).
    - When `hull_pts is None` (ChipEV): reduces IDENTICALLY to `E[V_O] + E[V_I] = 1.0`!
    - When `hull_pts` `[B, H, 2]` (CCW polygon vertices, padded by repeating last vertex with
      `hull_valid` `[B, H]` bool): projects `(mean_o, mean_i)` onto the exact convex polygon
      in unweighted `(u_tilde_O, u_tilde_I)` coordinates and applies decoupled 1D box-clamped shifts!
    """
    po_f = po.float()
    pi_f = pi.float()
    wo_f = w_oop.float()
    wi_f = w_ip.float()
    pm = pair_mass.float().clamp_min(1e-8)
    zero = torch.zeros_like(u_max_o)
    hi_o = u_max_o.float()
    hi_i = u_max_i.float()

    mean_o = (wo_f * torch.clamp(po_f, min=zero.view(-1, 1), max=hi_o.view(-1, 1))).sum(dim=1) / pm
    mean_i = (wi_f * torch.clamp(pi_f, min=zero.view(-1, 1), max=hi_i.view(-1, 1))).sum(dim=1) / pm

    if hull_pts is None:
        # Exact ChipEV segment `x + y = 1`
        diff = 0.5 * (mean_o + mean_i - 1.0)
        tgt_o = torch.clamp(mean_o - diff, zero, torch.minimum(hi_o, torch.ones_like(hi_o)))
        tgt_i = 1.0 - tgt_o
    else:
        # Neon P1-1: Exact differentiable nearest-point projection onto the INTERSECTION
        # `conv(Gamma) ∩ ([0, hi_o] x [0, hi_i])`, matching Rust Sutherland-Hodgman
        # `clip_polygon_to_box` + `project_range_means_to_hull` identically even when legacy
        # `.pdrtc2` shards store unclipped negative-coordinate hull vertices!
        #
        # Theorem: Every boundary edge of `H ∩ B` is either (a) a Liang-Barsky box-clipped
        # edge of `H`, OR (b) one of the 4 box sides (`y=0, y=hi_i, x=0, x=hi_o`) intersected
        # with `H`. Projecting `P` onto all `H + 4` clipped segments yields the exact Euclidean
        # projection onto `H ∩ B` with zero Python batch loops and zero vertex explosion!
        A = hull_pts.float()  # [B, H, 2]
        B_next = torch.roll(A, shifts=-1, dims=1)  # [B, H, 2]
        P = torch.stack([mean_o, mean_i], dim=-1)  # [B, 2]
        P_exp = P.unsqueeze(1)  # [B, 1, 2]
        AB = B_next - A
        AP = P_exp - A
        ab_len2_raw = (AB * AB).sum(dim=-1)  # [B, H]
        edge_active = ab_len2_raw > 1e-14

        # 1. Exact interior check: `P in H` (non-degenerate 2D area + edge-length-scaled cross + bbox) AND `P in B`.
        v0 = A[:, 0:1, :]
        e1 = A - v0
        e2 = B_next - v0
        area2 = (e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]).sum(dim=1).abs()  # [B]
        cross = AB[..., 0] * AP[..., 1] - AB[..., 1] * AP[..., 0]  # [B, H]
        edge_len = torch.sqrt(ab_len2_raw.clamp_min(1e-14))
        in_hull_bbox = (
            (P[:, 0] >= A[:, :, 0].min(dim=1).values - 1e-7)
            & (P[:, 0] <= A[:, :, 0].max(dim=1).values + 1e-7)
            & (P[:, 1] >= A[:, :, 1].min(dim=1).values - 1e-7)
            & (P[:, 1] <= A[:, :, 1].max(dim=1).values + 1e-7)
        )
        in_box = (
            (P[:, 0] >= -1e-7)
            & (P[:, 0] <= hi_o + 1e-7)
            & (P[:, 1] >= -1e-7)
            & (P[:, 1] <= hi_i + 1e-7)
        )
        inside = (
            (area2 > 1e-10)
            & ((cross >= -1e-7 * edge_len) | (~edge_active)).all(dim=1)
            & in_hull_bbox
            & in_box
            & edge_active.any(dim=1)
        )

        # 2. Liang-Barsky clip every polygon edge `A + t * AB` (`t in [0, 1]`) against box `[0, hi_o] x [0, hi_i]`.
        t_lo = torch.zeros_like(ab_len2_raw)
        t_hi = torch.ones_like(ab_len2_raw)
        valid_e = edge_active.clone()
        dx = AB[..., 0]
        dy = AB[..., 1]
        hi_o_b = hi_o.unsqueeze(1)
        hi_i_b = hi_i.unsqueeze(1)
        for p_c, q_c in (
            (-dx, A[..., 0]),
            (dx, hi_o_b - A[..., 0]),
            (-dy, A[..., 1]),
            (dy, hi_i_b - A[..., 1]),
        ):
            par = p_c.abs() <= 1e-12
            valid_e = valid_e & (~par | (q_c >= -1e-7))
            safe_p = torch.where(par, torch.ones_like(p_c), p_c)
            r = q_c / safe_p
            t_lo = torch.where((~par) & (p_c < 0.0), torch.maximum(t_lo, r), t_lo)
            t_hi = torch.where((~par) & (p_c > 0.0), torch.minimum(t_hi, r), t_hi)
        valid_e = valid_e & (t_lo <= t_hi + 1e-7)
        t_lo = torch.clamp(t_lo, 0.0, 1.0)
        t_hi = torch.clamp(torch.maximum(t_hi, t_lo), 0.0, 1.0)
        ab_len2 = ab_len2_raw.clamp_min(1e-12)
        t_proj = torch.clamp((AP * AB).sum(dim=-1) / ab_len2, t_lo, t_hi)
        Q_poly = A + t_proj.unsqueeze(-1) * AB  # [B, H, 2]
        d2_poly = ((P_exp - Q_poly) ** 2).sum(dim=-1)  # [B, H]
        d2_poly = torch.where(valid_e, d2_poly, torch.full_like(d2_poly, 1e18))

        # 3. Intersect each of the 4 box boundary lines (`y=0`, `y=hi_i`, `x=0`, `x=hi_o`) with convex `H`.
        box_qs = []
        box_d2s = []
        big_pos = torch.full_like(A[..., 0], 1e18)
        big_neg = torch.full_like(A[..., 0], -1e18)
        for c_val in (torch.zeros_like(hi_i_b), hi_i_b):
            ya = A[..., 1] - c_val
            yb = B_next[..., 1] - c_val
            crosses = edge_active & (
                ((ya <= 1e-7) & (yb >= -1e-7)) | ((ya >= -1e-7) & (yb <= 1e-7))
            )
            d_y = yb - ya
            horiz = d_y.abs() <= 1e-12
            safe_dy = torch.where(horiz, torch.ones_like(d_y), d_y)
            x_hit = A[..., 0] + (-ya / safe_dy) * dx
            x1 = torch.where(horiz, A[..., 0], x_hit)
            x2 = torch.where(horiz, B_next[..., 0], x_hit)
            x_min = torch.where(crosses, torch.minimum(x1, x2), big_pos).min(dim=1).values
            x_max = torch.where(crosses, torch.maximum(x1, x2), big_neg).max(dim=1).values
            has_hit = crosses.any(dim=1) & (x_min <= hi_o + 1e-7) & (x_max >= -1e-7)
            x_lo = torch.clamp(x_min, zero, hi_o)
            x_hi = torch.clamp(torch.maximum(x_max, x_lo), zero, hi_o)
            qx = torch.clamp(P[:, 0], x_lo, x_hi)
            qy = c_val.squeeze(1)
            q_seg = torch.stack([qx, qy], dim=-1)  # [B, 2]
            d2_seg = (P[:, 0] - qx) ** 2 + (P[:, 1] - qy) ** 2
            d2_seg = torch.where(has_hit, d2_seg, torch.full_like(d2_seg, 1e18))
            box_qs.append(q_seg)
            box_d2s.append(d2_seg)

        for c_val in (torch.zeros_like(hi_o_b), hi_o_b):
            xa = A[..., 0] - c_val
            xb = B_next[..., 0] - c_val
            crosses = edge_active & (
                ((xa <= 1e-7) & (xb >= -1e-7)) | ((xa >= -1e-7) & (xb <= 1e-7))
            )
            d_x = xb - xa
            vert = d_x.abs() <= 1e-12
            safe_dx = torch.where(vert, torch.ones_like(d_x), d_x)
            y_hit = A[..., 1] + (-xa / safe_dx) * dy
            y1 = torch.where(vert, A[..., 1], y_hit)
            y2 = torch.where(vert, B_next[..., 1], y_hit)
            y_min = torch.where(crosses, torch.minimum(y1, y2), big_pos).min(dim=1).values
            y_max = torch.where(crosses, torch.maximum(y1, y2), big_neg).max(dim=1).values
            has_hit = crosses.any(dim=1) & (y_min <= hi_i + 1e-7) & (y_max >= -1e-7)
            y_lo = torch.clamp(y_min, zero, hi_i)
            y_hi = torch.clamp(torch.maximum(y_max, y_lo), zero, hi_i)
            qx = c_val.squeeze(1)
            qy = torch.clamp(P[:, 1], y_lo, y_hi)
            q_seg = torch.stack([qx, qy], dim=-1)  # [B, 2]
            d2_seg = (P[:, 0] - qx) ** 2 + (P[:, 1] - qy) ** 2
            d2_seg = torch.where(has_hit, d2_seg, torch.full_like(d2_seg, 1e18))
            box_qs.append(q_seg)
            box_d2s.append(d2_seg)

        # 4. Combine all `H + 4` boundary candidates + degenerate 1-point fallback (flat hull `[(0, 0)]`).
        Q_box = torch.stack(box_qs, dim=1)  # [B, 4, 2]
        d2_box = torch.stack(box_d2s, dim=1)  # [B, 4]
        Q_all = torch.cat([Q_poly, Q_box], dim=1)  # [B, H+4, 2]
        d2_all = torch.cat([d2_poly, d2_box], dim=1)  # [B, H+4]
        best_e = d2_all.argmin(dim=1)  # [B]
        best_d2 = d2_all.gather(1, best_e.view(-1, 1)).squeeze(1)  # [B]
        Q_best = Q_all.gather(1, best_e.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)  # [B, 2]
        Q_fb = torch.stack(
            [torch.clamp(A[:, 0, 0], zero, hi_o), torch.clamp(A[:, 0, 1], zero, hi_i)], dim=-1
        )
        Q_best = torch.where((best_d2 < 1e17).unsqueeze(-1), Q_best, Q_fb)
        P_proj = torch.where(inside.unsqueeze(-1), P, Q_best)
        tgt_o = torch.clamp(P_proj[:, 0], zero, hi_o)
        tgt_i = torch.clamp(P_proj[:, 1], zero, hi_i)

    po_out = _shift_1d_box_clamped_torch(po_f, wo_f, pm, tgt_o, zero, hi_o)
    pi_out = _shift_1d_box_clamped_torch(pi_f, wi_f, pm, tgt_i, zero, hi_i)
    return po_out, pi_out


def forward_game_head_curve_native(
    game_head,
    curve_o: torch.Tensor,
    curve_i: torch.Tensor,
    Jn: torch.Tensor,
    Jn_row: torch.Tensor,
    Jn_col: torch.Tensor,
    spr_val: torch.Tensor,
    u_o_knots: Optional[torch.Tensor] = None,
    u_i_knots: Optional[torch.Tensor] = None,
    u_o_bust_plus: Optional[torch.Tensor] = None,
    u_i_bust_plus: Optional[torch.Tensor] = None,
    u_o_ko_minus: Optional[torch.Tensor] = None,
    u_i_ko_minus: Optional[torch.Tensor] = None,
    phi: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Curve-Native `SmoothLegalRaiseGameHead` (0 new parameters!).

    When `u_o_knots is None`: bit-identical to `SmoothLegalRaiseGameHead.forward_with_deriv`!
    Under ICM/Satellite/PKO/Rake: replaces hardcoded ChipEV linear calling odds & zero-sum
    payoffs with exact `(u_tilde_O, u_tilde_I)` at every anchor bet `b_a` and raise `r_a`!
    """
    bsz, nb, _ = curve_o.shape
    s = spr_val.float().clamp_min(0.0)  # [B, 1]
    co = curve_o.float()
    ci = curve_i.float()
    uo = game_head.skew_u(co)
    vi = game_head.skew_v(ci)
    skew = torch.matmul(uo, vi.transpose(-2, -1)) * (1.0 / math.sqrt(float(game_head.skew_u.out_features)))
    W = torch.sigmoid(6.0 * game_head._eq_diff.float().unsqueeze(0) + skew)  # [B, nb, nb]
    W_ip = 1.0 - W

    lo = game_head.oop_strat(co)  # [B, nb, 13]
    li = game_head.ip_strat(ci)   # [B, nb, 13]
    if (
        game_head.strat_modes > 0
        and game_head.spr_strat_mix is not None
        and phi is not None
    ):
        psi = game_head.spr_strat_mix(phi.float())  # [B, R_s]
        assert game_head.oop_strat_delta is not None and game_head.ip_strat_delta is not None
        dlo = game_head.oop_strat_delta(co).view(bsz, nb, game_head.strat_modes, 13)
        dli = game_head.ip_strat_delta(ci).view(bsz, nb, game_head.strat_modes, 13)
        lo = lo + torch.einsum("br,bkrj->bkj", psi, dlo)
        li = li + torch.einsum("br,bkrj->bkj", psi, dli)

    pi_o = F.softmax(lo[..., :4], dim=-1)
    pi_i = F.softmax(li[..., :4], dim=-1)
    bias_call_o = lo[..., 4:7]
    bias_call_i = li[..., 4:7]
    raise_log_o = lo[..., 7:10]
    raise_log_i = li[..., 7:10]
    bias_vs_r_o = lo[..., 10:13]
    bias_vs_r_i = li[..., 10:13]

    beta_call = (F.softplus(game_head.call_temp.float()) + 0.1) * 4.0
    g_scale = F.softplus(game_head.game_scale.float())

    b_vals, r_vals, dr_vals = [], [], []
    for frac in GAME_BET_FRACS:
        if game_head.smooth_min_p4:
            u_b = s / frac
            b_v = s * torch.pow(1.0 + u_b * u_b * u_b * u_b, -0.25)
            f_r = (1.0 + GAME_RAISE_EXTRA) * frac
            u_r = s / f_r
            r_v = s * torch.pow(1.0 + u_r * u_r * u_r * u_r, -0.25)
            dr_v = (r_v - b_v).clamp_min(0.0)
        else:
            b_v = (frac * s) / (s + frac)
            f_ext = GAME_RAISE_EXTRA * frac
            dr_v = (f_ext * s * s) / ((s + frac) * (s + f_ext))
            r_v = b_v + dr_v
        b_vals.append(b_v)
        r_vals.append(r_v)
        dr_vals.append(dr_v)

    d_vals = [b_vals[0], b_vals[1] - b_vals[0], b_vals[2] - b_vals[1]]
    m_vals = [dd / (dd + 0.02) for dd in d_vals]
    mr_vals = [dr / (dr + 0.02) for dr in dr_vals]

    pi_o_bets = [pi_o[..., a + 1] * m_vals[a] for a in range(3)]
    pi_i_bets = [pi_i[..., a + 1] * m_vals[a] for a in range(3)]
    pi_o_chk = 1.0 - (pi_o_bets[0] + pi_o_bets[1] + pi_o_bets[2])
    pi_i_chk = 1.0 - (pi_i_bets[0] + pi_i_bets[1] + pi_i_bets[2])

    chk_pair = pi_o_chk.unsqueeze(2) * pi_i_chk.unsqueeze(1)
    G_o = chk_pair * W
    G_i = chk_pair * W_ip

    has_curve = u_o_knots is not None and u_i_knots is not None

    def uo_at(xi: torch.Tensor) -> torch.Tensor:
        if not has_curve:
            return xi
        assert u_o_knots is not None and u_o_bust_plus is not None and u_o_ko_minus is not None
        return eval_curve_knots_torch(u_o_knots, u_o_bust_plus, u_o_ko_minus, s, xi)

    def ui_at(xi: torch.Tensor) -> torch.Tensor:
        if not has_curve:
            return xi
        assert u_i_knots is not None and u_i_bust_plus is not None and u_i_ko_minus is not None
        return eval_curve_knots_torch(u_i_knots, u_i_bust_plus, u_i_ko_minus, s, xi)

    for a in range(3):
        ba = b_vals[a]  # [B, 1]
        ra = r_vals[a]  # [B, 1]

        uo_bw = uo_at(1.0 + ba)  # [B, 1]
        uo_bl = uo_at(-ba)
        ui_bw = ui_at(1.0 + ba)
        ui_bl = ui_at(-ba)

        uo_rw = uo_at(1.0 + ra)
        uo_rl = uo_at(-ra)
        ui_rw = ui_at(1.0 + ra)
        ui_rl = ui_at(-ra)

        # --- Branch A: OOP bets b_a -> IP Fold / Call / Raise r_a -> OOP Fold / Call ---
        pob = Jn * pi_o_bets[a].unsqueeze(2)
        eq_i_vs_b = (pob * W_ip).sum(dim=1) / (pob.sum(dim=1) + 1e-7)
        ev_call_i = ui_bl + (ui_bw - ui_bl) * eq_i_vs_b
        c_tot_i = torch.sigmoid(beta_call * ev_call_i + bias_call_i[..., a])
        rho_i = torch.sigmoid(raise_log_i[..., a] - 1.5) * mr_vals[a]
        p_raise_i = c_tot_i * rho_i
        p_call_i = c_tot_i - p_raise_i
        p_fold_i = 1.0 - c_tot_i

        pir = Jn * p_raise_i.unsqueeze(1)
        eq_o_vs_r = (pir * W).sum(dim=2) / (pir.sum(dim=2) + 1e-7)
        ev_o_vs_r = (uo_rl + (uo_rw - uo_rl) * eq_o_vs_r) - uo_bl
        co_vs_r = torch.sigmoid(beta_call * ev_o_vs_r + bias_vs_r_o[..., a])

        uo_bw3, uo_bl3 = uo_bw.unsqueeze(2), uo_bl.unsqueeze(2)
        ui_bw3, ui_bl3 = ui_bw.unsqueeze(2), ui_bl.unsqueeze(2)
        uo_rw3, uo_rl3 = uo_rw.unsqueeze(2), uo_rl.unsqueeze(2)
        ui_rw3, ui_rl3 = ui_rw.unsqueeze(2), ui_rl.unsqueeze(2)

        pay_o_call = uo_bl3 + (uo_bw3 - uo_bl3) * W
        pay_i_call = ui_bl3 + (ui_bw3 - ui_bl3) * W_ip
        pay_o_rc = uo_rl3 + (uo_rw3 - uo_rl3) * W
        pay_i_rc = ui_rl3 + (ui_rw3 - ui_rl3) * W_ip

        co3 = co_vs_r.unsqueeze(2)
        pay_o_vs_r = (1.0 - co3) * uo_bl3 + co3 * pay_o_rc
        pay_i_vs_r = (1.0 - co3) * ui_bw3 + co3 * pay_i_rc

        pay_o_a = p_fold_i.unsqueeze(1) * 1.0 + p_call_i.unsqueeze(1) * pay_o_call + p_raise_i.unsqueeze(1) * pay_o_vs_r
        pay_i_a = p_call_i.unsqueeze(1) * pay_i_call + p_raise_i.unsqueeze(1) * pay_i_vs_r
        reach_a = pi_o_bets[a].unsqueeze(2)
        G_o = G_o + reach_a * pay_o_a
        G_i = G_i + reach_a * pay_i_a

        # --- Branch B: OOP checks, IP stabs b_a -> OOP Fold / Call / XR r_a -> IP Fold / Call ---
        pis = Jn * pi_i_bets[a].unsqueeze(1)
        eq_o_vs_s = (pis * W).sum(dim=2) / (pis.sum(dim=2) + 1e-7)
        ev_call_o = uo_bl + (uo_bw - uo_bl) * eq_o_vs_s
        c_tot_o = torch.sigmoid(beta_call * ev_call_o + bias_call_o[..., a])
        rho_o = torch.sigmoid(raise_log_o[..., a] - 1.5) * mr_vals[a]
        p_xr_o = c_tot_o * rho_o
        p_call_o = c_tot_o - p_xr_o
        p_fold_o = 1.0 - c_tot_o

        oxr_reach = pi_o_chk * p_xr_o
        poxr = Jn * oxr_reach.unsqueeze(2)
        eq_i_vs_xr = (poxr * W_ip).sum(dim=1) / (poxr.sum(dim=1) + 1e-7)
        ev_i_vs_xr = (ui_rl + (ui_rw - ui_rl) * eq_i_vs_xr) - ui_bl
        ci_vs_xr = torch.sigmoid(beta_call * ev_i_vs_xr + bias_vs_r_i[..., a])

        ci3 = ci_vs_xr.unsqueeze(1)
        pay_o_xr = (1.0 - ci3) * uo_bw3 + ci3 * pay_o_rc
        pay_i_xr = (1.0 - ci3) * ui_bl3 + ci3 * pay_i_rc

        pay_o_b = p_call_o.unsqueeze(2) * pay_o_call + p_xr_o.unsqueeze(2) * pay_o_xr
        pay_i_b = p_fold_o.unsqueeze(2) * 1.0 + p_call_o.unsqueeze(2) * pay_i_call + p_xr_o.unsqueeze(2) * pay_i_xr
        reach_b = pi_o_chk.unsqueeze(2) * pi_i_bets[a].unsqueeze(1)
        G_o = G_o + reach_b * pay_o_b
        G_i = G_i + reach_b * pay_i_b

    S_o = g_scale * (G_o - W)
    S_i = g_scale * (G_i - W_ip)
    g_bin_o = safe_conditional_mean((Jn * S_o).sum(dim=-1), Jn_row).unsqueeze(-1)
    g_bin_i = safe_conditional_mean((Jn * S_i).sum(dim=-2), Jn_col).unsqueeze(-1)
    return g_bin_o, g_bin_i


class TourneyIcmV16Net(SmoothSprSobolevNet):
    """`PDRVN016-ICM`: Strictly Independently Affine-Invariant General-Utility Postflop ValueNet."""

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
        M = self.num_spr_basis
        # 1. Zero-initialized, bias-free, strictly independently affine-invariant risk adapters
        #    (NO `w_oop - w_ip`, NO `tau_fc1/tau_fc2`!)
        self.g_risk_proj = nn.Linear(RISK_GLOBAL_DIM_V16, global_h, bias=False)
        self.c1_ada_risk = nn.Linear(RISK_ROLE_DIM_V16, combo_h * 3, bias=False)
        self.dec_ada_risk = nn.ModuleList(
            [nn.Linear(RISK_ROLE_DIM_V16, combo_h * 3, bias=False) for _ in range(num_rounds)]
        )
        self.dom_risk = nn.ModuleList(
            [nn.Linear(RISK_ROLE_DIM_V16, combo_h, bias=False) for _ in range(num_rounds)]
        )
        # 2. Zero-init non-zero-sum bin transfer residual per round (relaxes anti-symmetry when kappa != 0)
        self.nzs_transfer_o = nn.ModuleList(
            [nn.Linear(RISK_ROLE_DIM_V16, M, bias=False) for _ in range(num_rounds)]
        )
        self.nzs_transfer_i = nn.ModuleList(
            [nn.Linear(RISK_ROLE_DIM_V16, M, bias=False) for _ in range(num_rounds)]
        )
        # 3. Coupled PKO step-function head (1 linear unit per combo; literally multiplied by delta_ko_raw == 0 on non-PKO!)
        self.ko_head = nn.Linear(combo_h, 1)
        self.c_ko_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.zero_init_v16_adapter()

    @torch.no_grad()
    def zero_init_v16_adapter(self) -> None:
        nn.init.zeros_(self.g_risk_proj.weight)
        nn.init.zeros_(self.c1_ada_risk.weight)
        for m in self.dec_ada_risk:
            nn.init.zeros_(m.weight)
        for m in self.dom_risk:
            nn.init.zeros_(m.weight)
        for m in self.nzs_transfer_o:
            nn.init.zeros_(m.weight)
        for m in self.nzs_transfer_i:
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.ko_head.weight)
        nn.init.zeros_(self.ko_head.bias)
        self.c_ko_raw.fill_(0.0)

    def forward_v16(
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
        kappa_oop_14: Optional[torch.Tensor] = None,
        kappa_ip_14: Optional[torch.Tensor] = None,
        u_o_knots: Optional[torch.Tensor] = None,
        u_i_knots: Optional[torch.Tensor] = None,
        u_o_bust_plus: Optional[torch.Tensor] = None,
        u_i_bust_plus: Optional[torch.Tensor] = None,
        u_o_ko_minus: Optional[torch.Tensor] = None,
        u_i_ko_minus: Optional[torch.Tensor] = None,
        alpha_ceil_o: Optional[torch.Tensor] = None,
        alpha_ceil_i: Optional[torch.Tensor] = None,
        delta_ko_raw_o: Optional[torch.Tensor] = None,
        delta_ko_raw_i: Optional[torch.Tensor] = None,
        u_tie_o: Optional[torch.Tensor] = None,
        u_tie_i: Optional[torch.Tensor] = None,
        p_tie_o: Optional[torch.Tensor] = None,
        p_tie_i: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning `(po_raw, pi_raw, spr_val)` in FP32.

        Strictly independently affine-invariant AND bit-compatible with `PDRVN014` in ChipEV!
        """
        bsz = g_in.shape[0]
        device = g_in.device
        dtype = g_in.dtype

        w_raw = g_in[:, 47:48].float() * 4.0
        spr_val = torch.expm1(w_raw.clamp(-2.0, 6.0)).clamp_min(0.0)  # [B, 1]

        if kappa_oop_14 is None or kappa_ip_14 is None:
            ko = torch.zeros((bsz, KAPPA_V16_DIM), device=device, dtype=dtype)
            ki = torch.zeros((bsz, KAPPA_V16_DIM), device=device, dtype=dtype)
        else:
            ko = kappa_oop_14.to(device=device, dtype=dtype)
            ki = kappa_ip_14.to(device=device, dtype=dtype)
        r_glob_28 = torch.cat([ko, ki], dim=-1)  # [B, 28]
        r_role_o = r_glob_28                     # [B, 28]
        r_role_i = torch.cat([ki, ko], dim=-1)   # [B, 28]

        h_in = self.g_in_proj(g_in) + self.g_risk_proj(r_glob_28)
        h = F.silu(self.g_in_norm(h_in))
        for blk in self.g_blocks:
            h = blk(h)
        ctx = self.g_out_proj(self.g_out_norm(h))
        g1 = self.c1_g_proj(ctx).unsqueeze(1)

        c0_idx = combo_cards[:, 0]
        c1_idx = combo_cards[:, 1]
        spec_oop = compute_blocker_spectrum_gpu(ip_r, eq_ip, c0_idx, c1_idx)
        spec_ip = compute_blocker_spectrum_gpu(oop_r, eq_oop, c0_idx, c1_idx)

        c_in_o = F.silu(self.c1_in_norm(self.c1_f_proj(f_oop) + self.c1_spec_proj(spec_oop) + g1))
        c_in_i = F.silu(self.c1_in_norm(self.c1_f_proj(f_ip) + self.c1_spec_proj(spec_ip) + g1))
        c_oop = _forward_adaln_with_delta(self.c1_block, c_in_o, ctx, self.c1_ada_risk(r_role_o).unsqueeze(1))
        c_ip = _forward_adaln_with_delta(self.c1_block, c_in_i, ctx, self.c1_ada_risk(r_role_i).unsqueeze(1))

        vol_oop = ((f_oop[..., 3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0)
        vol_ip = ((f_ip[..., 3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0)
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
            dr_o = self.dom_risk[r_idx](r_role_o).unsqueeze(1)
            dr_i = self.dom_risk[r_idx](r_role_i).unsqueeze(1)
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
                # Zero-init non-zero-sum risk tax shift (identically 0 when kappa == 0!)
                nz_o = self.nzs_transfer_o[r_idx](r_role_o.float()).unsqueeze(1)  # [B, 1, M]
                nz_i = self.nzs_transfer_i[r_idx](r_role_i.float()).unsqueeze(1)  # [B, 1, M]
                to_r = dom_layer._interp_2d(t_bin_o + nz_o, eq_oop.float(), vol_oop.float())
                ti_r = dom_layer._interp_2d(t_bin_i + nz_i, eq_ip.float(), vol_ip.float())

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

            assert t_o_acc is not None and t_i_acc is not None
            assert last_curve_o is not None and last_curve_i is not None and last_dom is not None

            eq_o_f = eq_oop.float()
            eq_i_f = eq_ip.float()
            # 2. Exact `SPR = 0` tie baseline (`eq_p` identically in ChipEV!)
            u0_o = eq_o_f
            u0_i = eq_i_f
            if u_tie_o is not None and p_tie_o is not None:
                u0_o = u0_o + p_tie_o.float() * (u_tie_o.float().view(-1, 1) - 0.5)
            if u_tie_i is not None and p_tie_i is not None:
                u0_i = u0_i + p_tie_i.float() * (u_tie_i.float().view(-1, 1) - 0.5)

            base_o = t_o_acc + eq_o_f.unsqueeze(-1) * alpha_o + beta_o
            base_i = t_i_acc + eq_i_f.unsqueeze(-1) * alpha_i + beta_i

            v_eqr_o = u0_o + (base_o * phi.unsqueeze(1)).sum(dim=-1)
            v_eqr_i = u0_i + (base_i * phi.unsqueeze(1)).sum(dim=-1)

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

            # 3. Curve-Native `SmoothLegalRaiseGameHead` (0 new params!)
            g_bo, g_bi = forward_game_head_curve_native(
                self.game_head,
                last_curve_o,
                last_curve_i,
                Jn,
                Jn_row,
                Jn_col,
                spr_val,
                u_o_knots=u_o_knots,
                u_i_knots=u_i_knots,
                u_o_bust_plus=u_o_bust_plus,
                u_i_bust_plus=u_i_bust_plus,
                u_o_ko_minus=u_o_ko_minus,
                u_i_ko_minus=u_i_ko_minus,
                phi=phi,
            )
            g_o = last_dom._interp_2d(g_bo, eq_o_f, vol_oop.float()).squeeze(-1)
            g_i = last_dom._interp_2d(g_bi, eq_i_f, vol_ip.float()).squeeze(-1)

            x_o = v_eqr_o + g_o
            x_i = v_eqr_i + g_i

            # 4. Exact-ChipEV-Identity Smooth Ceiling Warp (eliminates flat-satellite gradient death!)
            if alpha_ceil_o is not None:
                ac_o = alpha_ceil_o.float().view(-1, 1)
                po = x_o + (ac_o - 1.0) * (F.softplus(20.0 * (x_o - 1.0)) / 20.0)
            else:
                po = x_o
            if alpha_ceil_i is not None:
                ac_i = alpha_ceil_i.float().view(-1, 1)
                pi = x_i + (ac_i - 1.0) * (F.softplus(20.0 * (x_i - 1.0)) / 20.0)
            else:
                pi = x_i

            # 5. Coupled PKO Step Head (identically 0.0 on all non-PKO games!)
            c_ko = F.softplus(self.c_ko_raw.float()) + 0.1
            s_ko = spr_val / (spr_val + c_ko)  # [B, 1]
            if delta_ko_raw_o is not None:
                ko_o = torch.sigmoid(self.ko_head(c_norm[:, :NUM_COMBOS]).squeeze(-1))
                po = po + delta_ko_raw_o.float().view(-1, 1) * eq_o_f * ko_o * s_ko
            if delta_ko_raw_i is not None:
                ko_i = torch.sigmoid(self.ko_head(c_norm[:, NUM_COMBOS:]).squeeze(-1))
                pi = pi + delta_ko_raw_i.float().view(-1, 1) * eq_i_f * ko_i * s_ko

        return po, pi, spr_val

    @torch.no_grad()
    def export_pdrvn16(self, path: str | Path) -> None:
        """Export `PDRVN016` = exact `PDRVN014` payload (with `PDRVN016` magic) + TourneyAdapterV16 tail."""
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
            f.write(PDRVN16_MAGIC)
            f.write(raw_v14[8:])
            # TourneyAdapterV16 tail (exact Rust read order!)
            f.write(_f32_bytes(self.g_risk_proj.weight))
            f.write(_f32_bytes(self.c1_ada_risk.weight))
            for r in range(self.num_rounds):
                f.write(_f32_bytes(self.dec_ada_risk[r].weight))
                f.write(_f32_bytes(self.dom_risk[r].weight))
                f.write(_f32_bytes(self.nzs_transfer_o[r].weight))
                f.write(_f32_bytes(self.nzs_transfer_i[r].weight))
            f.write(_f32_bytes(self.ko_head.weight))
            f.write(_f32_bytes(self.ko_head.bias))
            f.write(struct.pack("<f", float(self.c_ko_raw.item())))

    @torch.no_grad()
    def load_pdrvn14_or_16(self, path: str | Path) -> None:
        """Load either `PDRVN014` (warm-starting backbone + zero-init adapter) or `PDRVN016` (full)."""
        path = Path(path)
        raw = path.read_bytes()
        magic = raw[:8]
        if magic == PDRVN14_MAGIC:
            self.load_pdrvn11(path)
            self.zero_init_v16_adapter()
            return
        if magic != PDRVN16_MAGIC:
            raise ValueError(f"Expected PDRVN014 or PDRVN016, got {magic!r}")
        # Compute exact tail byte size to split V14 body and V16 adapter
        M = self.num_spr_basis
        tail_f32 = (
            self.g_risk_proj.weight.numel()
            + self.c1_ada_risk.weight.numel()
            + self.num_rounds * (
                self.dec_ada_risk[0].weight.numel()
                + self.dom_risk[0].weight.numel()
                + 2 * self.nzs_transfer_o[0].weight.numel()
            )
            + self.ko_head.weight.numel()
            + self.ko_head.bias.numel()
            + 1
        )
        tail_bytes = tail_f32 * 4
        v14_bytes = PDRVN14_MAGIC + raw[8 : len(raw) - tail_bytes]
        tmp_v14 = path.with_suffix(".tmp_load_v14")
        tmp_v14.write_bytes(v14_bytes)
        try:
            self.load_pdrvn11(tmp_v14)
        finally:
            tmp_v14.unlink(missing_ok=True)
        arr = np.frombuffer(raw[len(raw) - tail_bytes :], dtype="<f4")
        pos = 0

        def take(t: torch.Tensor) -> None:
            nonlocal pos
            n = t.numel()
            t.copy_(torch.from_numpy(arr[pos : pos + n].copy()).view_as(t))
            pos += n

        take(self.g_risk_proj.weight)
        take(self.c1_ada_risk.weight)
        for r in range(self.num_rounds):
            take(self.dec_ada_risk[r].weight)
            take(self.dom_risk[r].weight)
            take(self.nzs_transfer_o[r].weight)
            take(self.nzs_transfer_i[r].weight)
        take(self.ko_head.weight)
        take(self.ko_head.bias)
        self.c_ko_raw.fill_(float(arr[pos]))
        pos += 1
        assert pos == tail_f32, f"V16 tail size mismatch {pos} vs {tail_f32}"


if __name__ == "__main__":
    # Quick G2 ChipEV warm-start parity, non-ChipEV Satellite/PKO + conv(Gamma) grad test, & export/load roundtrip!
    torch.manual_seed(42)
    net = TourneyIcmV16Net(combo_h=48, num_rounds=2, street_tag=3)
    B = 2
    g_in = torch.randn(B, net.global_in)
    g_in[:, 47] = 0.4
    f_o = torch.randn(B, NUM_COMBOS, net.combo_in)
    f_i = torch.randn(B, NUM_COMBOS, net.combo_in)
    eq_o = torch.rand(B, NUM_COMBOS)
    eq_i = torch.rand(B, NUM_COMBOS)
    r_o = torch.rand(B, NUM_COMBOS)
    r_i = torch.rand(B, NUM_COMBOS)
    w_o = r_o / r_o.sum(1, keepdim=True)
    w_i = r_i / r_i.sum(1, keepdim=True)
    pairs = [[i, j] for i in range(52) for j in range(i + 1, 52)]
    cc = torch.tensor(pairs, dtype=torch.long)

    net.eval()
    with torch.no_grad():
        po14, pi14, _, _, _ = net._forward_core(g_in, f_o, f_i, eq_o, eq_i, r_o, r_i, w_o, w_i, cc)
        po16, pi16, _ = net.forward_v16(g_in, f_o, f_i, eq_o, eq_i, r_o, r_i, w_o, w_i, cc)
        diff_o = (po14 - po16).abs().max().item()
        diff_i = (pi14 - pi16).abs().max().item()
        print(f"G2 ChipEV Identity Parity (PDRVN014 vs PDRVN016): max_diff_o={diff_o:.2e}, max_diff_i={diff_i:.2e}")
        assert diff_o < 1e-5 and diff_i < 1e-5, f"G2 FAILED: {diff_o}, {diff_i}"

        # Non-ChipEV Satellite + PKO curve test (with 2D conv(Gamma) projection!)
        s_val = torch.expm1((g_in[:, 47] * 4.0).clamp(-2.0, 6.0)).clamp_min(0.0)
        xi_grid = torch.linspace(0.0, 1.0, HU_CURVE_KNOTS).unsqueeze(0)
        xi_vals = -s_val.unsqueeze(1) + xi_grid * (1.0 + 2.0 * s_val.unsqueeze(1))
        # Concave satellite + PKO step at right endpoint
        u_o_knots = torch.where(xi_vals >= 1.0, 1.0 + 0.05 * (xi_vals - 1.0), xi_vals - 0.15 * xi_vals.clamp_max(0.0).abs())
        u_i_knots = torch.where(xi_vals >= 1.0, 1.0 + 0.80 * (xi_vals - 1.0), xi_vals - 0.30 * xi_vals.clamp_max(0.0).abs())
        u_o_ko_minus = u_o_knots[:, -1].clone()
        u_i_ko_minus = u_i_knots[:, -1].clone()
        u_o_knots[:, -1] = u_o_ko_minus + 0.65  # PKO step bonus!
        u_o_bust_plus = u_o_knots[:, 0].clone()
        u_i_bust_plus = u_i_knots[:, 0].clone()
        kappa_o = torch.randn(B, KAPPA_V16_DIM) * 0.2
        kappa_i = torch.randn(B, KAPPA_V16_DIM) * 0.2
        alpha_o = torch.full((B,), 0.05)
        alpha_i = torch.full((B,), 0.80)
        dko_o = torch.full((B,), 0.65)
        dko_i = torch.zeros(B)
        # 4-vertex concave hull in CCW order, padded to 8 by repeating last vertex
        hull_xy = torch.tensor(
            [[[-2.0, 2.5], [1.8, -2.0], [1.0, 0.0], [0.0, 1.0],
              [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]] * B,
            dtype=torch.float32,
        )
        pm = torch.ones(B, dtype=torch.float32)

        po_icm, pi_icm, _ = net.forward_v16(
            g_in, f_o, f_i, eq_o, eq_i, r_o, r_i, w_o, w_i, cc,
            kappa_oop_14=kappa_o,
            kappa_ip_14=kappa_i,
            u_o_knots=u_o_knots,
            u_i_knots=u_i_knots,
            u_o_bust_plus=u_o_bust_plus,
            u_i_bust_plus=u_i_bust_plus,
            u_o_ko_minus=u_o_ko_minus,
            u_i_ko_minus=u_i_ko_minus,
            alpha_ceil_o=alpha_o,
            alpha_ceil_i=alpha_i,
            delta_ko_raw_o=dko_o,
            delta_ko_raw_i=dko_i,
        )
        po_proj, pi_proj = project_conv_gamma_torch(
            po_icm, pi_icm, w_o, w_i, pm,
            u_o_knots[:, -1], u_i_knots[:, -1], hull_pts=hull_xy,
        )
        assert torch.isfinite(po_proj).all() and torch.isfinite(pi_proj).all()
        print(
            f"Satellite+PKO + conv(Gamma) OK: E[po]={po_proj.mean().item():.4f}, E[pi]={pi_proj.mean().item():.4f}, "
            f"range_o=[{po_proj.min().item():.3f}, {po_proj.max().item():.3f}]"
        )

        tmp = Path("/tmp/test_pdrvn016.pdrvn")
        net.export_pdrvn16(tmp)
        net2 = TourneyIcmV16Net(combo_h=48, num_rounds=2, street_tag=3)
        net2.load_pdrvn14_or_16(tmp)
        tmp.unlink(missing_ok=True)
        po16_rt, pi16_rt, _ = net2.forward_v16(
            g_in, f_o, f_i, eq_o, eq_i, r_o, r_i, w_o, w_i, cc,
            kappa_oop_14=kappa_o, kappa_ip_14=kappa_i,
            u_o_knots=u_o_knots, u_i_knots=u_i_knots,
            u_o_bust_plus=u_o_bust_plus, u_i_bust_plus=u_i_bust_plus,
            u_o_ko_minus=u_o_ko_minus, u_i_ko_minus=u_i_ko_minus,
            alpha_ceil_o=alpha_o, alpha_ceil_i=alpha_i,
            delta_ko_raw_o=dko_o, delta_ko_raw_i=dko_i,
        )
        rt_err = max((po_icm - po16_rt).abs().max().item(), (pi_icm - pi16_rt).abs().max().item())
        print(f"PDRVN016 Export/Load Roundtrip Parity (ICM+PKO): max_err={rt_err:.2e}")
        assert rt_err == 0.0, f"Roundtrip diff {rt_err}"

    # Verify gradient flows cleanly through all V16 adapter parameters!
    net.train()
    po_g, pi_g, _ = net.forward_v16(
        g_in, f_o, f_i, eq_o, eq_i, r_o, r_i, w_o, w_i, cc,
        kappa_oop_14=kappa_o, kappa_ip_14=kappa_i,
        u_o_knots=u_o_knots, u_i_knots=u_i_knots,
        u_o_bust_plus=u_o_bust_plus, u_i_bust_plus=u_i_bust_plus,
        u_o_ko_minus=u_o_ko_minus, u_i_ko_minus=u_i_ko_minus,
        alpha_ceil_o=alpha_o, alpha_ceil_i=alpha_i,
        delta_ko_raw_o=dko_o, delta_ko_raw_i=dko_i,
    )
    po_gp, pi_gp = project_conv_gamma_torch(
        po_g, pi_g, w_o, w_i, pm,
        u_o_knots[:, -1], u_i_knots[:, -1], hull_pts=hull_xy,
    )
    loss = (po_gp.pow(2).mean() + pi_gp.pow(2).mean())
    loss.backward()
    nz_grads = sum(
        1 for p in [
            net.g_risk_proj.weight, net.c1_ada_risk.weight,
            net.dec_ada_risk[0].weight, net.dom_risk[0].weight,
            net.nzs_transfer_o[0].weight, net.nzs_transfer_i[0].weight,
            net.ko_head.weight, net.c_ko_raw,
        ]
        if p.grad is not None and p.grad.abs().max().item() > 0.0
    )
    print(f"V16 Gradient Check: {nz_grads}/8 adapter param groups have nonzero finite grads!")
    assert nz_grads == 8, f"Expected 8/8 nonzero grads, got {nz_grads}"
    print("ALL PDRVN016 PYTORCH SELF-TESTS PASSED!")
