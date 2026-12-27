"""`PDRVN011` (`SmoothSprSobolevNet`): Smooth Rational SPR Basis + C^inf LegalRaiseGameHead + Exact Sobolev Derivative.

Upgrades `PDRVN010` (`LegalRaiseDiffGameNet`) with < 5 KB parameter overhead (~2.45 MiB FP32 / ~1.24 MiB BF16):
1. **100% SPR-Free Backbone**:
   Zeros all 4 SPR-dependent backbone inputs (`g_in[47]`, `g_in[48]`, `f[..., 13]`, `f[..., 14]`) so
   the 2-round Split-Blocker + 32-Bin Polarity Dominance Transformer produces purely SPR-independent
   latent representations `c_oop`, `c_ip`, `curve_o`, `curve_i`, and `Jn`.
2. **M=5 Smooth Rational SPR Basis** (`phi_m(s) = s / (s + c_m)`, `c_m = softplus(raw_m) + 1e-3`,
   initialized at `{0.35, 1.0, 2.5, 6.0, 15.0}`):
   - Shared per-combo head `Linear(combo_h -> 2 * M)` outputs `alpha[0..M]` and `beta[0..M]`,
   - 32x32 Legal-Pair Anti-Symmetric Transfer uses `transfer_rank = 4 * M = 20` (`M` rank-4 basis
     matrices, each strictly zero-sum!),
   - Guarantees algebraically exact `V(Z, s=0) == Eq` and bounded flat tails as `s -> inf`.
3. **C^inf Smooth `LegalRaiseGameHead` + Head-Only Dual-Number Analytical Derivative `d/d[ln(1+s)]`**:
   - Replaces hard `min(f, s)` / `clamp(s, 0, 8)` / `max(0)` kinks with analytic rational soft caps:
       `b_a(s) = f_a * s / (s + f_a)`,
       `dr_a(s) = 1.5 * f_a * s^2 / ((s + f_a) * (s + 1.5 * f_a))`,
       `r_a(s) = b_a(s) + dr_a(s)` (strictly `0 < b_a < r_a < s` for all `s > 0`, `0` at `s = 0`!).
   - Evaluates exact analytical `(val, d_val / dw)` (`w = ln(1+s)`) in 1 forward pass with zero
     second-order autograd overhead (100% `torch.compile` and BF16 backbone friendly!).
4. **Exact 1-Line Implicit-Diff Box-Constrained Zero-Sum Projection**:
   Differentiates `sum_O w_O clamp(v_O - delta*, 0, 1+s) + sum_I w_I clamp(v_I - delta*, 0, 1+s) = M`
   implicitly w.r.t. `w = ln(1+s)` with zero extra bisection, matching Rust inference bit-for-bit!
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NUM_COMBOS, _write_linear, _write_ln
from model_v2 import EQV2_COMBO_DIM, EQV2_COMBO_DIM_V14, EQV2_GLOBAL_DIM_V14
from model_v5 import _write_tensor_f32
from model_v7 import (
    PolarSpecNet,
    VOL_STD_LO,
    VOL_STD_SPAN,
    _write_adaln_block,
    compute_blocker_spectrum_gpu,
)
from model_v8 import GAME_BET_FRACS, GAME_SKEW_RANK
from model_v9 import compute_legal_bin_pair_mass_gpu, safe_conditional_mean

PDRVN11_MAGIC = b"PDRVN011"
PDRVN12_MAGIC = b"PDRVN012"
PDRVN13_MAGIC = b"PDRVN013"
PDRVN14_MAGIC = b"PDRVN014"
SMOOTH_SPR_BASIS = 5
SMOOTH_SPR_INIT_SCALES = (0.35, 1.0, 2.5, 6.0, 15.0)
SMOOTH_SPR_BASIS_V12 = 8
SMOOTH_SPR_INIT_SCALES_V12 = (0.20, 0.50, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
SMOOTH_TRANSFER_RANK_PER_BASIS = 4
SMOOTH_TRANSFER_RANK_PER_BASIS_V12 = 3
SMOOTH_COMBO_NL_H_V12 = 24
SMOOTH_STRAT_MODES_V12 = 4
GAME_RAISE_EXTRA = 1.5  # 2.5 * b - b = 1.5 * b


def _inv_softplus(y: float) -> float:
    y = max(y, 1e-6)
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


# --- Lightweight forward-mode dual-number ops over FP32 PyTorch tensors (exact d/dw) ---

def _d_add(a: Tuple[torch.Tensor, torch.Tensor], b: Tuple[torch.Tensor, torch.Tensor]):
    return a[0] + b[0], a[1] + b[1]


def _d_sub(a: Tuple[torch.Tensor, torch.Tensor], b: Tuple[torch.Tensor, torch.Tensor]):
    return a[0] - b[0], a[1] - b[1]


def _d_mul(a: Tuple[torch.Tensor, torch.Tensor], b: Tuple[torch.Tensor, torch.Tensor]):
    return a[0] * b[0], a[1] * b[0] + a[0] * b[1]


def _d_div(a: Tuple[torch.Tensor, torch.Tensor], b: Tuple[torch.Tensor, torch.Tensor]):
    inv_b = 1.0 / b[0]
    v = a[0] * inv_b
    d = (a[1] - v * b[1]) * inv_b
    return v, d


def _d_sigmoid(a: Tuple[torch.Tensor, torch.Tensor]):
    sig = torch.sigmoid(a[0])
    return sig, sig * (1.0 - sig) * a[1]


def project_box_zs_with_deriv(
    po: torch.Tensor,         # [B, 1326] raw OOP cond EV
    pi: torch.Tensor,         # [B, 1326] raw IP cond EV
    dpo_dw: torch.Tensor,     # [B, 1326] raw d(po)/dw
    dpi_dw: torch.Tensor,     # [B, 1326] raw d(pi)/dw
    w_oop: torch.Tensor,      # [B, 1326] = oop_r * m_ip
    w_ip: torch.Tensor,       # [B, 1326] = ip_r * m_oop
    pair_mass: torch.Tensor,  # [B]
    spr_val: torch.Tensor,    # [B, 1]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact box-constrained `[0, 1+s]` zero-sum projection + 1-line implicit-diff scalar `dV_O/dw`.

    Returns `(po_proj, pi_proj, dV_oop_dw_proj [B], raw_zs_err [B])`.
    """
    pm = pair_mass.clamp_min(1e-8)
    s = spr_val.float().clamp_min(0.0)  # [B, 1]
    max_cond = 1.0 + s                  # [B, 1]

    ev_o = (w_oop * po).sum(dim=1)
    ev_i = (w_ip * pi).sum(dim=1)
    raw_zs = (ev_o + ev_i - pm) / pm
    delta = (0.5 * raw_zs).unsqueeze(1)  # [B, 1]

    pos_o = w_oop > 0.0
    pos_i = w_ip > 0.0
    v_o_try = po - delta
    v_i_try = pi - delta
    clipped = (
        (pos_o & ((v_o_try < 0.0) | (v_o_try > max_cond))).any(dim=1)
        | (pos_i & ((v_i_try < 0.0) | (v_i_try > max_cond))).any(dim=1)
    )

    if clipped.any():
        # Solve exact box-constrained shift delta* via bisection on clipped batch rows only
        with torch.no_grad():
            idx = clipped.nonzero(as_tuple=False).squeeze(1)
            po_c = po.index_select(0, idx)
            pi_c = pi.index_select(0, idx)
            wo_c = w_oop.index_select(0, idx)
            wi_c = w_ip.index_select(0, idx)
            pm_c = pm.index_select(0, idx)
            mc_c = max_cond.index_select(0, idx)
            d0 = delta.index_select(0, idx)
            lo = d0 - 0.5
            hi = d0 + 0.5

            def eval_sum(d_val: torch.Tensor) -> torch.Tensor:
                so = (wo_c * (po_c - d_val).clamp_min(0.0).minimum(mc_c)).sum(dim=1)
                si = (wi_c * (pi_c - d_val).clamp_min(0.0).minimum(mc_c)).sum(dim=1)
                return so + si

            for _ in range(8):
                need_lo = eval_sum(lo) < pm_c
                if not need_lo.any():
                    break
                span = hi - lo
                lo = torch.where(need_lo.unsqueeze(1), lo - span, lo)
            for _ in range(8):
                need_hi = eval_sum(hi) > pm_c
                if not need_hi.any():
                    break
                span = hi - lo
                hi = torch.where(need_hi.unsqueeze(1), hi + span, hi)
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                gt = eval_sum(mid) > pm_c
                lo = torch.where(gt.unsqueeze(1), mid, lo)
                hi = torch.where(gt.unsqueeze(1), hi, mid)
            d_star = 0.5 * (lo + hi)
        # Re-anchor delta for clipped rows with straight-through gradient via implicit diff below
        delta_full = delta.clone()
        delta_full[idx] = d_star
    else:
        delta_full = delta

    # Masks at converged delta_full (detached indicators for piecewise smooth implicit diff)
    with torch.no_grad():
        vo_s = po - delta_full
        vi_s = pi - delta_full
        free_o = (pos_o & (vo_s > 0.0) & (vo_s < max_cond)).to(po.dtype)
        free_i = (pos_i & (vi_s > 0.0) & (vi_s < max_cond)).to(pi.dtype)
        up_o = (pos_o & (vo_s >= max_cond)).to(po.dtype)
        up_i = (pos_i & (vi_s >= max_cond)).to(pi.dtype)

    # Differentiable exact shift using implicit theorem on active free/upper sets:
    # For unclipped rows this reduces identically to `0.5 * (ev_o + ev_i - pm) / pm`!
    wf_o = w_oop * free_o
    wf_i = w_ip * free_i
    denom_f = (wf_o.sum(dim=1) + wf_i.sum(dim=1)).clamp_min(1e-8)
    upper_mass = (w_oop * up_o).sum(dim=1) + (w_ip * up_i).sum(dim=1)

    # Differentiable delta_diff matches delta_full numerically AND has exact implicit grads w.r.t. weights
    delta_diff = (
        (wf_o * po).sum(dim=1) + (wf_i * pi).sum(dim=1) + max_cond.squeeze(1) * upper_mass - pm
    ) / denom_f
    delta_use = torch.where(clipped.unsqueeze(1), delta_diff.unsqueeze(1), delta)

    po_proj = torch.where(
        free_o > 0.5,
        po - delta_use,
        torch.where(up_o > 0.5, max_cond.expand_as(po), torch.zeros_like(po)),
    )
    pi_proj = torch.where(
        free_i > 0.5,
        pi - delta_use,
        torch.where(up_i > 0.5, max_cond.expand_as(pi), torch.zeros_like(pi)),
    )

    # Exact 1-line implicit-diff shift derivative w.r.t. w = ln(1 + s) (ZERO extra bisection!)
    d_delta_dw = (
        (wf_o * dpo_dw).sum(dim=1)
        + (wf_i * dpi_dw).sum(dim=1)
        + max_cond.squeeze(1) * upper_mass
    ) / denom_f  # [B]

    dpo_proj = torch.where(
        free_o > 0.5,
        dpo_dw - d_delta_dw.unsqueeze(1),
        torch.where(up_o > 0.5, max_cond.expand_as(po), torch.zeros_like(po)),
    )
    dV_oop_dw = (w_oop * dpo_proj).sum(dim=1) / pm
    return po_proj, pi_proj, dV_oop_dw, raw_zs


class SmoothLegalRaiseGameHead(nn.Module):
    """C^inf Smooth Extensive-Form Raise Game Head with 1-Pass Dual-Number `d/d[ln(1+s)]`.

    When `strat_modes > 0` (`PDRVN012`), strategy logits are smoothly modulated by `phi(s)` via
    `R_s` learned SPR modes (`psi = spr_strat_mix(phi)`), allowing short-SPR jam vs deep-SPR
    polar strategies with full 1-pass dual-number derivatives and exact `s=0` invariance!
    """

    def __init__(
        self,
        dim: int,
        num_eq_bins: int = 16,
        num_spr_basis: int = SMOOTH_SPR_BASIS,
        strat_modes: int = 0,
        smooth_min_p4: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_eq_bins = num_eq_bins
        self.num_bins = num_eq_bins * 2
        self.num_spr_basis = num_spr_basis
        self.strat_modes = strat_modes
        self.smooth_min_p4 = smooth_min_p4
        self.skew_u = nn.Linear(dim, GAME_SKEW_RANK)
        self.skew_v = nn.Linear(dim, GAME_SKEW_RANK)
        nn.init.zeros_(self.skew_u.weight)
        nn.init.zeros_(self.skew_u.bias)
        self.oop_strat = nn.Linear(dim, 13)
        self.ip_strat = nn.Linear(dim, 13)
        self.call_temp = nn.Parameter(torch.tensor([1.5], dtype=torch.float32))
        self.game_scale = nn.Parameter(torch.tensor([-0.8], dtype=torch.float32))
        if strat_modes > 0:
            self.spr_strat_mix = nn.Linear(num_spr_basis, strat_modes, bias=False)
            self.oop_strat_delta = nn.Linear(dim, 13 * strat_modes)
            self.ip_strat_delta = nn.Linear(dim, 13 * strat_modes)
            nn.init.zeros_(self.oop_strat_delta.weight)
            nn.init.zeros_(self.oop_strat_delta.bias)
            nn.init.zeros_(self.ip_strat_delta.weight)
            nn.init.zeros_(self.ip_strat_delta.bias)
        else:
            self.spr_strat_mix = None
            self.oop_strat_delta = None
            self.ip_strat_delta = None

        eq_centers = torch.linspace(0.0, 1.0, num_eq_bins, dtype=torch.float32)
        eq_32 = torch.cat([eq_centers, eq_centers], dim=0)
        self.register_buffer("_eq_diff", eq_32.unsqueeze(1) - eq_32.unsqueeze(0), persistent=False)

    @torch.compiler.disable
    def forward_with_deriv(
        self,
        curve_o: torch.Tensor,  # [B, 32, D]
        curve_i: torch.Tensor,  # [B, 32, D]
        Jn: torch.Tensor,       # [B, 32, 32]
        Jn_row: torch.Tensor,   # [B, 32]
        Jn_col: torch.Tensor,   # [B, 32]
        spr_val: torch.Tensor,  # [B, 1] >= 0
        phi: Optional[torch.Tensor] = None,      # [B, M]
        dphi_dw: Optional[torch.Tensor] = None,  # [B, M]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(g_bin_o, g_bin_i, dg_bin_o_dw, dg_bin_i_dw)` of shape `[B, 32, 1]`."""
        co = curve_o.float()
        ci = curve_i.float()
        s = spr_val.float().clamp_min(0.0)   # [B, 1]
        ds_dw = 1.0 + s                      # ds/d[ln(1+s)] = 1 + s

        # 1. SPR-independent showdown win matrix W[k, l] and (optionally SPR-modulated) strategy logits
        uo = self.skew_u(co)
        vi = self.skew_v(ci)
        skew = torch.matmul(uo, vi.transpose(-2, -1)) * (1.0 / math.sqrt(GAME_SKEW_RANK))
        W = torch.sigmoid(6.0 * self._eq_diff.unsqueeze(0) + skew)  # [B, 32, 32]
        W_ip = 1.0 - W

        lo_v = self.oop_strat(co)  # [B, 32, 13]
        li_v = self.ip_strat(ci)   # [B, 32, 13]
        if self.strat_modes > 0 and self.spr_strat_mix is not None and phi is not None and dphi_dw is not None:
            psi_v = self.spr_strat_mix(phi.float())      # [B, R_s]
            psi_d = self.spr_strat_mix(dphi_dw.float())  # [B, R_s]
            assert self.oop_strat_delta is not None and self.ip_strat_delta is not None
            bsz, nb, _ = co.shape
            dlo_m = self.oop_strat_delta(co).view(bsz, nb, self.strat_modes, 13)
            dli_m = self.ip_strat_delta(ci).view(bsz, nb, self.strat_modes, 13)
            lo_v = lo_v + torch.einsum("br,bkrj->bkj", psi_v, dlo_m)
            li_v = li_v + torch.einsum("br,bkrj->bkj", psi_v, dli_m)
            lo_d = torch.einsum("br,bkrj->bkj", psi_d, dlo_m)
            li_d = torch.einsum("br,bkrj->bkj", psi_d, dli_m)
        else:
            lo_d = torch.zeros_like(lo_v)
            li_d = torch.zeros_like(li_v)

        pi_o_v = F.softmax(lo_v[..., :4], dim=-1)
        pi_o_d = pi_o_v * (lo_d[..., :4] - (pi_o_v * lo_d[..., :4]).sum(dim=-1, keepdim=True))
        pi_i_v = F.softmax(li_v[..., :4], dim=-1)
        pi_i_d = pi_i_v * (li_d[..., :4] - (pi_i_v * li_d[..., :4]).sum(dim=-1, keepdim=True))
        bias_call_o_v, bias_call_o_d = lo_v[..., 4:7], lo_d[..., 4:7]
        bias_call_i_v, bias_call_i_d = li_v[..., 4:7], li_d[..., 4:7]
        raise_log_o_v, raise_log_o_d = lo_v[..., 7:10], lo_d[..., 7:10]
        raise_log_i_v, raise_log_i_d = li_v[..., 7:10], li_d[..., 7:10]
        bias_vs_r_o_v, bias_vs_r_o_d = lo_v[..., 10:13], lo_d[..., 10:13]
        bias_vs_r_i_v, bias_vs_r_i_d = li_v[..., 10:13], li_d[..., 10:13]

        beta_call = (F.softplus(self.call_temp.float()) + 0.1) * 4.0
        g_scale = F.softplus(self.game_scale.float())

        # 2. C^inf smooth stack-capped bet & raise geometry with exact dual derivatives (v, d/dw)
        s_dual = (s, ds_dw)
        b_duals = []
        dr_duals = []
        r_duals = []
        for frac in GAME_BET_FRACS:
            if self.smooth_min_p4:
                # p=4 C^inf smooth-min: b(s) = s / (1 + (s/f)^4)^(1/4), exact All-In tangent at low SPR!
                u_b = s / frac
                q_b = 1.0 + u_b * u_b * u_b * u_b
                b_v = s * torch.pow(q_b, -0.25)
                b_dv = ds_dw * torch.pow(q_b, -1.25)
                b_d = (b_v, b_dv)

                f_r = (1.0 + GAME_RAISE_EXTRA) * frac  # 2.5 * frac
                u_r = s / f_r
                q_r = 1.0 + u_r * u_r * u_r * u_r
                r_v = s * torch.pow(q_r, -0.25)
                r_dv = ds_dw * torch.pow(q_r, -1.25)
                r_d = (r_v, r_dv)
                dr_d = ((r_v - b_v).clamp_min(0.0), r_dv - b_dv)
                b_duals.append(b_d)
                dr_duals.append(dr_d)
                r_duals.append(r_d)
            else:
                # b_a = f * s / (s + f)
                bf_num = (frac * s, frac * ds_dw)
                bf_den = (s + frac, ds_dw)
                b_d = _d_div(bf_num, bf_den)
                b_duals.append(b_d)

                # dr_a = 1.5 * f * s^2 / ((s + f) * (s + 1.5 * f))  (analytic everywhere on s >= 0!)
                f_ext = GAME_RAISE_EXTRA * frac
                s2_d = _d_mul(s_dual, s_dual)
                dr_num = (f_ext * s2_d[0], f_ext * s2_d[1])
                dr_den = _d_mul((s + frac, ds_dw), (s + f_ext, ds_dw))
                dr_d = _d_div(dr_num, dr_den)
                dr_duals.append(dr_d)
                r_duals.append(_d_add(b_d, dr_d))

        d_duals = [b_duals[0], _d_sub(b_duals[1], b_duals[0]), _d_sub(b_duals[2], b_duals[1])]
        m_duals = [_d_div(dd, (dd[0] + 0.02, dd[1])) for dd in d_duals]
        mr_duals = [_d_div(drd, (drd[0] + 0.02, drd[1])) for drd in dr_duals]

        pi_o_bets = [_d_mul((pi_o_v[..., a + 1], pi_o_d[..., a + 1]), m_duals[a]) for a in range(3)]
        pi_i_bets = [_d_mul((pi_i_v[..., a + 1], pi_i_d[..., a + 1]), m_duals[a]) for a in range(3)]
        pi_o_chk = (
            1.0 - (pi_o_bets[0][0] + pi_o_bets[1][0] + pi_o_bets[2][0]),
            -(pi_o_bets[0][1] + pi_o_bets[1][1] + pi_o_bets[2][1]),
        )
        pi_i_chk = (
            1.0 - (pi_i_bets[0][0] + pi_i_bets[1][0] + pi_i_bets[2][0]),
            -(pi_i_bets[0][1] + pi_i_bets[1][1] + pi_i_bets[2][1]),
        )

        # 3. Check-Check baseline term
        chk_pair = _d_mul(
            (pi_o_chk[0].unsqueeze(2), pi_o_chk[1].unsqueeze(2)),
            (pi_i_chk[0].unsqueeze(1), pi_i_chk[1].unsqueeze(1)),
        )
        G_v = chk_pair[0] * W
        G_d = chk_pair[1] * W

        for a in range(3):
            ba_v, ba_d = b_duals[a]         # [B, 1]
            ra_v, ra_d = r_duals[a]         # [B, 1]
            dr_v, dr_d = dr_duals[a]        # [B, 1]

            mb_v, mb_d = 1.0 + 2.0 * ba_v, 2.0 * ba_d
            mr_v, mr_d = 1.0 + 2.0 * ra_v, 2.0 * ra_d

            # --- Branch A: OOP bets b_a -> IP Fold / Call / Raise r_a -> OOP Fold / Call ---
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

            # --- Branch B: OOP checks, IP stabs b_a -> OOP Fold / Call / XR r_a -> IP Fold / Call ---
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
                _d_mul(one_m_ci3, (1.0 + ba3[0], ba3[1])),
                _d_mul(ci3, pay_rc),
            )
            pay_b = _d_add(
                _d_mul((p_call_o[0].unsqueeze(2), p_call_o[1].unsqueeze(2)), pay_o_call),
                _d_mul((p_xr_o[0].unsqueeze(2), p_xr_o[1].unsqueeze(2)), pay_xr),
            )
            reach_b = _d_mul(
                (pi_o_chk[0].unsqueeze(2), pi_o_chk[1].unsqueeze(2)),
                (pi_i_bets[a][0].unsqueeze(1), pi_i_bets[a][1].unsqueeze(1)),
            )
            term_b = _d_mul(reach_b, pay_b)
            G_v = G_v + term_b[0]
            G_d = G_d + term_b[1]

        # 4. Exact legal-pair zero-sum surplus S = g_scale * (G - W), dS/dw = g_scale * dG/dw
        S_v = g_scale * (G_v - W)
        S_d = g_scale * G_d
        g_bin_o = safe_conditional_mean((Jn * S_v).sum(dim=-1), Jn_row).unsqueeze(-1)
        g_bin_i = -safe_conditional_mean((Jn * S_v).sum(dim=-2), Jn_col).unsqueeze(-1)
        dg_bin_o = safe_conditional_mean((Jn * S_d).sum(dim=-1), Jn_row).unsqueeze(-1)
        dg_bin_i = -safe_conditional_mean((Jn * S_d).sum(dim=-2), Jn_col).unsqueeze(-1)
        return g_bin_o, g_bin_i, dg_bin_o, dg_bin_i


class SmoothSprSobolevNet(PolarSpecNet):
    """`PDRVN011`/`PDRVN012`: SPR-isolated `PolarSpecNet` + Rational SPR Basis + Dual-Number Head."""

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
        global_in: int = 52,
        num_spr_basis: int = SMOOTH_SPR_BASIS,
        enhanced_head: bool = False,
        full_spr_backbone: bool = False,
        has_draw_geom: bool = False,
    ) -> None:
        if has_draw_geom:
            full_spr_backbone = True
            enhanced_head = True
            global_in = EQV2_GLOBAL_DIM_V14
            combo_in = EQV2_COMBO_DIM_V14
        else:
            combo_in = EQV2_COMBO_DIM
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
            combo_in=combo_in,
        )
        self.enhanced_head = enhanced_head or full_spr_backbone
        self.full_spr_backbone = full_spr_backbone
        self.has_draw_geom = has_draw_geom
        if self.enhanced_head and num_spr_basis == SMOOTH_SPR_BASIS:
            num_spr_basis = SMOOTH_SPR_BASIS_V12
        self.num_spr_basis = num_spr_basis
        self.transfer_rank_per_basis = (
            SMOOTH_TRANSFER_RANK_PER_BASIS_V12 if self.enhanced_head else SMOOTH_TRANSFER_RANK_PER_BASIS
        )
        total_tr = num_spr_basis * self.transfer_rank_per_basis

        # Upgrade each dominance block's transfer projections to M rank-R_m groups
        for dom in self.dom_blocks:
            dom.transfer_rank = total_tr
            dom.transfer_u = nn.Linear(combo_h, total_tr)
            dom.transfer_v = nn.Linear(combo_h, total_tr)
            nn.init.zeros_(dom.transfer_u.weight)
            nn.init.zeros_(dom.transfer_u.bias)

        # Upgrade shared combo readout to `2 * M` (`alpha[0..M], beta[0..M]`)
        self.out_proj = nn.Linear(combo_h, 2 * num_spr_basis)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Learnable smooth rational SPR basis scales
        init_tuple = SMOOTH_SPR_INIT_SCALES_V12 if enhanced_head else SMOOTH_SPR_INIT_SCALES
        init_scales = init_tuple[:num_spr_basis]
        if len(init_scales) < num_spr_basis:
            init_scales = tuple(
                0.20 * ((32.0 / 0.20) ** (m / max(num_spr_basis - 1, 1)))
                for m in range(num_spr_basis)
            )
        self.spr_basis_raw = nn.Parameter(
            torch.tensor([_inv_softplus(c - 1e-3) for c in init_scales], dtype=torch.float32)
        )

        # Optional `PDRVN012` enhanced nonlinear Dual-SiLU per-combo SPR head + 4-mode game head
        self.combo_nl_h = SMOOTH_COMBO_NL_H_V12 if enhanced_head else 0
        self.strat_modes = SMOOTH_STRAT_MODES_V12 if enhanced_head else 0
        if self.combo_nl_h > 0:
            self.combo_nl_c = nn.Linear(combo_h, self.combo_nl_h)
            self.combo_nl_s = nn.Linear(num_spr_basis, self.combo_nl_h, bias=False)
            self.combo_nl_out = nn.Linear(self.combo_nl_h, 1, bias=False)
            nn.init.zeros_(self.combo_nl_out.weight)
        else:
            self.combo_nl_c = None
            self.combo_nl_s = None
            self.combo_nl_out = None

        self.game_head = SmoothLegalRaiseGameHead(
            combo_h,
            num_eq_bins=num_eq_bins,
            num_spr_basis=num_spr_basis,
            strat_modes=self.strat_modes,
            smooth_min_p4=self.full_spr_backbone,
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
        """Run backbone + smooth rational SPR head, returning `(po, pi, dpo_dw, dpi_dw, spr_val)`."""
        if spr_override is not None:
            spr_val = spr_override.float().clamp_min(0.0)
        else:
            spr_val = torch.expm1((g_in[:, 47:48].float() * 4.0).clamp(-2.0, 6.0)).clamp_min(0.0)

        if self.full_spr_backbone:
            # PDRVN013: Full C^inf smooth SPR visibility inside the 2-round backbone!
            if spr_override is not None:
                w_ov = torch.log1p(spr_val) * 0.25  # [B, 1]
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
                g_clean = g_in
                fo_clean = f_oop
                fi_clean = f_ip
        else:
            # PDRVN011/012: 100% SPR-isolated backbone inputs (zero out g_in[47, 48] and f[..., 13, 14])
            g_clean = g_in.clone()
            g_clean[:, 47:49] = 0.0
            fo_clean = f_oop.clone()
            fi_clean = f_ip.clone()
            fo_clean[..., 13:15] = 0.0
            fi_clean[..., 13:15] = 0.0

        h = F.silu(self.g_in_norm(self.g_in_proj(g_clean)))
        for blk in self.g_blocks:
            h = blk(h)
        ctx = self.g_out_proj(self.g_out_norm(h))
        g1 = self.c1_g_proj(ctx).unsqueeze(1)

        c0_idx = combo_cards[:, 0]
        c1_idx = combo_cards[:, 1]
        spec_oop = compute_blocker_spectrum_gpu(ip_r, eq_ip, c0_idx, c1_idx)
        spec_ip = compute_blocker_spectrum_gpu(oop_r, eq_oop, c0_idx, c1_idx)
        spec_all = torch.cat([spec_oop, spec_ip], dim=1)

        f_all = torch.cat([fo_clean, fi_clean], dim=1)
        c_in = self.c1_f_proj(f_all) + self.c1_spec_proj(spec_all) + g1
        c_all = self.c1_block(F.silu(self.c1_in_norm(c_in)), ctx)
        c_oop = c_all[:, :NUM_COMBOS]
        c_ip = c_all[:, NUM_COMBOS:]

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

        t_o_acc = None  # [B, 1326, M]
        t_i_acc = None  # [B, 1326, M]
        last_curve_o = None
        last_curve_i = None
        last_dom = None

        for r_idx, (blk_layer, dom_layer, dec_layer) in enumerate(zip(self.blockers, self.dom_blocks, self.dec_blocks)):
            blk_o = blk_layer(ip_r, c_ip, c0_idx, c1_idx)
            blk_i = blk_layer(oop_r, c_oop, c0_idx, c1_idx)

            bsz, _, dim = c_oop.shape
            be = dom_layer.num_eq_bins
            nb = dom_layer.num_bins
            nh = dom_layer.num_heads
            dh = dom_layer.head_dim
            bo, _ = dom_layer._pool_to_2d_bins(c_oop, eq_oop, vol_oop, wo_norm)
            bi, _ = dom_layer._pool_to_2d_bins(c_ip, eq_ip, vol_ip, wi_norm)
            tokens = torch.cat([bo, bi], dim=1) + dom_layer.bin_pos.unsqueeze(0)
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

            # M-basis exact legal-pair zero-sum anti-symmetric 32x32 transfer matrices!
            with torch.autocast(device_type=curve_o.device.type, enabled=False):
                uo = dom_layer.transfer_u(curve_o).float().view(bsz, nb, M, R_m)
                vi = dom_layer.transfer_v(curve_i).float().view(bsz, nb, M, R_m)
                # [B, M, 32, 32]
                t_mats = torch.einsum("bkmr,blmr->bmkl", uo, vi) * inv_sqrt_rm
                jn_m = Jn.unsqueeze(1)  # [B, 1, 32, 32]
                t_bin_o = safe_conditional_mean((jn_m * t_mats).sum(dim=-1), Jn_row.unsqueeze(1)).transpose(1, 2)  # [B, 32, M]
                t_bin_i = -safe_conditional_mean((jn_m * t_mats).sum(dim=-2), Jn_col.unsqueeze(1)).transpose(1, 2)  # [B, 32, M]
                to_r = dom_layer._interp_2d(t_bin_o, eq_oop.float(), vol_oop.float())  # [B, 1326, M]
                ti_r = dom_layer._interp_2d(t_bin_i, eq_ip.float(), vol_ip.float())    # [B, 1326, M]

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

        # Head-only FP32 dual-number evaluation (backbone < 3% extra cost, exact analytical d/dw!)
        with torch.autocast(device_type=c_all.device.type, enabled=False):
            c_norm = self.out_norm(c_all).float()
            out_2m = self.out_proj(c_norm)  # [B, 2*1326, 2*M]
            alpha_o = out_2m[:, :NUM_COMBOS, :M]
            beta_o = out_2m[:, :NUM_COMBOS, M:]
            alpha_i = out_2m[:, NUM_COMBOS:, :M]
            beta_i = out_2m[:, NUM_COMBOS:, M:]

            c_pos = F.softplus(self.spr_basis_raw.float()) + 1e-3  # [M]
            s_c = spr_val + c_pos.unsqueeze(0)                      # [B, M]
            phi = spr_val / s_c                                     # [B, M]
            dphi_dw = (1.0 + spr_val) * c_pos.unsqueeze(0) / (s_c * s_c)  # [B, M]

            assert t_o_acc is not None and t_i_acc is not None
            assert last_curve_o is not None and last_curve_i is not None and last_dom is not None

            eq_o_f = eq_oop.float()
            eq_i_f = eq_ip.float()
            base_o = t_o_acc + eq_o_f.unsqueeze(-1) * alpha_o + beta_o  # [B, 1326, M]
            base_i = t_i_acc + eq_i_f.unsqueeze(-1) * alpha_i + beta_i  # [B, 1326, M]

            v_eqr_o = eq_o_f + (base_o * phi.unsqueeze(1)).sum(dim=-1)
            v_eqr_i = eq_i_f + (base_i * phi.unsqueeze(1)).sum(dim=-1)
            dv_eqr_o = (base_o * dphi_dw.unsqueeze(1)).sum(dim=-1)
            dv_eqr_i = (base_i * dphi_dw.unsqueeze(1)).sum(dim=-1)

            # Optional `PDRVN012` nonlinear Dual-SiLU per-combo SPR interaction (`phi_0 * w_out . silu(W_c c + W_s phi)`)
            if self.combo_nl_h > 0 and self.combo_nl_c is not None:
                assert self.combo_nl_s is not None and self.combo_nl_out is not None
                u_c = self.combo_nl_c(c_norm)                     # [B, 2*1326, H_nl]
                u_s = self.combo_nl_s(phi).unsqueeze(1)           # [B, 1, H_nl]
                du_s = self.combo_nl_s(dphi_dw).unsqueeze(1)      # [B, 1, H_nl]
                z_nl = u_c + u_s
                sig_nl = torch.sigmoid(z_nl)
                a_nl = z_nl * sig_nl
                da_nl = (sig_nl * (1.0 + z_nl * (1.0 - sig_nl))) * du_s
                raw_nl = self.combo_nl_out(a_nl).squeeze(-1)      # [B, 2*1326]
                draw_nl = self.combo_nl_out(da_nl).squeeze(-1)    # [B, 2*1326]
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
            g_o = last_dom._interp_2d(g_bo, eq_o_f, vol_oop.float()).squeeze(-1)
            g_i = last_dom._interp_2d(g_bi, eq_i_f, vol_ip.float()).squeeze(-1)
            dg_o = last_dom._interp_2d(dg_bo, eq_o_f, vol_oop.float()).squeeze(-1)
            dg_i = last_dom._interp_2d(dg_bi, eq_i_f, vol_ip.float()).squeeze(-1)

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
        """Return `(po, pi, dpo_dw, dpi_dw, spr_val)` in FP32."""
        return self._forward_core(
            g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, w_oop, w_ip, combo_cards, spr_override=spr_override
        )

    @torch.no_grad()
    def export_pdrvn11(self, path: str | Path) -> None:
        """Export `PDRVN011` or `PDRVN012` binary format matching Rust `EquityGridDominanceModel`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        magic = (
            PDRVN14_MAGIC
            if self.has_draw_geom
            else (
                PDRVN13_MAGIC
                if self.full_spr_backbone
                else (PDRVN12_MAGIC if self.enhanced_head else PDRVN11_MAGIC)
            )
        )
        with path.open("wb") as f:
            f.write(magic)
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
                _write_ln(f, dom.attn_norm)
                _write_linear(f, dom.q_proj)
                _write_linear(f, dom.k_proj)
                _write_linear(f, dom.v_proj)
                _write_linear(f, dom.o_proj)
                _write_tensor_f32(f, dom.rel_bias)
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

            gh = self.game_head
            f.write(struct.pack("<I", GAME_SKEW_RANK))
            _write_linear(f, gh.skew_u)
            _write_linear(f, gh.skew_v)
            _write_linear(f, gh.oop_strat)
            _write_linear(f, gh.ip_strat)
            _write_tensor_f32(f, gh.call_temp)
            _write_tensor_f32(f, gh.game_scale)

            if self.enhanced_head:
                assert self.combo_nl_c is not None and self.combo_nl_s is not None and self.combo_nl_out is not None
                assert gh.spr_strat_mix is not None and gh.oop_strat_delta is not None and gh.ip_strat_delta is not None
                f.write(struct.pack("<I", self.combo_nl_h))
                _write_linear(f, self.combo_nl_c)
                _write_tensor_f32(f, self.combo_nl_s.weight)
                _write_tensor_f32(f, self.combo_nl_out.weight)
                f.write(struct.pack("<I", self.strat_modes))
                _write_tensor_f32(f, gh.spr_strat_mix.weight)
                _write_linear(f, gh.oop_strat_delta)
                _write_linear(f, gh.ip_strat_delta)

    @torch.no_grad()
    def load_pdrvn11(self, path: str | Path) -> None:
        """Load `PDRVN011` or `PDRVN012` FP32 weights into this model (exact inverse of `export_pdrvn11`)."""
        import numpy as np

        def _read_tensor(f, t: torch.Tensor) -> None:
            n = t.numel()
            raw = f.read(n * 4)
            if len(raw) != n * 4:
                raise EOFError(f"Expected {n * 4} bytes, got {len(raw)}")
            arr = np.frombuffer(raw, dtype="<f4").reshape(t.shape).copy()
            t.copy_(torch.from_numpy(arr).to(device=t.device, dtype=t.dtype))

        def _read_linear(f, m: nn.Linear) -> None:
            _read_tensor(f, m.weight)
            assert m.bias is not None
            _read_tensor(f, m.bias)

        def _read_ln(f, m: nn.LayerNorm) -> None:
            _read_tensor(f, m.weight)
            _read_tensor(f, m.bias)

        def _read_adaln(f, b) -> None:
            _read_ln(f, b.norm1)
            _read_linear(f, b.fc1)
            _read_ln(f, b.norm2)
            _read_linear(f, b.fc2)
            _read_linear(f, b.ada)

        path = Path(path)
        with path.open("rb") as f:
            magic = f.read(8)
            valid_magics = (
                (PDRVN14_MAGIC,)
                if self.has_draw_geom
                else (
                    (PDRVN13_MAGIC, PDRVN12_MAGIC)
                    if self.full_spr_backbone
                    else ((PDRVN12_MAGIC,) if self.enhanced_head else (PDRVN11_MAGIC,))
                )
            )
            if magic not in valid_magics:
                raise ValueError(f"Bad magic {magic!r} in {path}, expected one of {valid_magics!r}")
            hdr = struct.unpack("<10I", f.read(40))
            assert hdr[:9] == (
                self.global_in,
                self.combo_in,
                self.global_h,
                len(self.g_blocks),
                self.context_dim,
                self.combo_h,
                self.num_eq_bins,
                self.num_heads,
                self.num_rounds,
            ), f"Header mismatch: {hdr}"
            (n_basis,) = struct.unpack("<I", f.read(4))
            assert n_basis == self.num_spr_basis, f"SPR basis mismatch: {n_basis} vs {self.num_spr_basis}"
            _read_tensor(f, self.spr_basis_raw)

            _read_linear(f, self.g_in_proj)
            _read_ln(f, self.g_in_norm)
            for b in self.g_blocks:
                _read_ln(f, b.norm1)
                _read_linear(f, b.fc1)
                _read_ln(f, b.norm2)
                _read_linear(f, b.fc2)
            _read_ln(f, self.g_out_norm)
            _read_linear(f, self.g_out_proj)

            _read_linear(f, self.c1_g_proj)
            _read_linear(f, self.c1_f_proj)
            _read_tensor(f, self.c1_spec_proj.weight)
            _read_ln(f, self.c1_in_norm)
            _read_adaln(f, self.c1_block)

            for blk, dom, dec in zip(self.blockers, self.dom_blocks, self.dec_blocks):
                _read_ln(f, blk.norm)
                _read_linear(f, blk.proj)

                _read_linear(f, dom.bin_in_proj)
                _read_tensor(f, dom.bin_pos)
                _read_ln(f, dom.conv_norm)
                _read_tensor(f, dom.conv.weight)
                assert dom.conv.bias is not None
                _read_tensor(f, dom.conv.bias)
                _read_linear(f, dom.conv_out)
                _read_ln(f, dom.attn_norm)
                _read_linear(f, dom.q_proj)
                _read_linear(f, dom.k_proj)
                _read_linear(f, dom.v_proj)
                _read_linear(f, dom.o_proj)
                _read_tensor(f, dom.rel_bias)
                _read_ln(f, dom.ffn_norm)
                _read_linear(f, dom.ffn_fc1)
                _read_linear(f, dom.ffn_fc2)
                _read_ln(f, dom.read_norm)
                _read_linear(f, dom.read_proj)
                (tr_rank,) = struct.unpack("<I", f.read(4))
                assert tr_rank == dom.transfer_rank
                _read_linear(f, dom.transfer_u)
                _read_linear(f, dom.transfer_v)

                _read_adaln(f, dec)

            _read_ln(f, self.out_norm)
            _read_linear(f, self.out_proj)

            gh = self.game_head
            (sk_rank,) = struct.unpack("<I", f.read(4))
            assert sk_rank == GAME_SKEW_RANK
            _read_linear(f, gh.skew_u)
            _read_linear(f, gh.skew_v)
            _read_linear(f, gh.oop_strat)
            _read_linear(f, gh.ip_strat)
            _read_tensor(f, gh.call_temp)
            _read_tensor(f, gh.game_scale)

            if self.enhanced_head:
                assert self.combo_nl_c is not None and self.combo_nl_s is not None and self.combo_nl_out is not None
                assert gh.spr_strat_mix is not None and gh.oop_strat_delta is not None and gh.ip_strat_delta is not None
                (nl_h,) = struct.unpack("<I", f.read(4))
                assert nl_h == self.combo_nl_h
                _read_linear(f, self.combo_nl_c)
                _read_tensor(f, self.combo_nl_s.weight)
                _read_tensor(f, self.combo_nl_out.weight)
                (sm,) = struct.unpack("<I", f.read(4))
                assert sm == self.strat_modes
                _read_tensor(f, gh.spr_strat_mix.weight)
                _read_linear(f, gh.oop_strat_delta)
                _read_linear(f, gh.ip_strat_delta)
            rest = f.read(1)
            if rest:
                raise ValueError(f"Trailing bytes in {path}")
