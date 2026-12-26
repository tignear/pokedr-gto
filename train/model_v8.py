"""`PDRVN008` (`DiffGamePolarNet`): PolarSpecNet + Differentiable 1-Street Extensive-Form Game Layer.

Extends `PDRVN007` (`PolarSpecNet`: 2D `16 eq x 2 vol` Polarity Grid + Exact `52x8` Blocker Spectrum)
with an explicit **Differentiable 1-Street Poker Betting Game Layer** (`Check / Bet 33% / Bet 75% /
Overbet 150%`, all capped by `eff_stack = SPR * pot`) evaluated over the 32 `(eq, vol)` buckets:

1. **Exact Stack-Capped Bet Geometry**: `b_a = min(alpha_a, SPR)` with legal-bet gate `m_a = b_a / (b_a + 0.02)`.
   At `SPR = 0`, all `m_a == 0`, so every branch collapses to check-check showdown (`surplus == 0` identically!).
2. **Exact Pot-Odds Best-Response Calling**:
   Given OOP's bet-`a` range `r_{o,a}[k] = m_o[k] * pi_{o,a}[k]`, IP's exact calling EV vs OOP's
   actual range is `EV_call_i[l] = (1 + 2*b_a) * E[1 - W[k,l] | bet_a] - b_a`, directly injecting
   exact pot odds `b_a / (1 + 2*b_a)` and MDF physics into IP's calling probability `c_{i,a}[l]`
   (and symmetrically OOP's calling probability `c_{o,a}[k]` vs IP's stabs after check!).
3. **Exact Extensive-Form Payoff Surplus `S[k, l] = G_oop[k, l] - W[k, l]`**:
   Satisfies `S_oop[k, l] + S_ip[k, l] == 0` at every terminal node (fold, call, check-check),
   so bilinear readout back to all 1,326 combos is **EXACT ZERO-SUM** (`sum w_o g_o + sum w_i g_i == 0`)!
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NUM_COMBOS, _write_linear, _write_ln
from model_v5 import _write_tensor_f32
from model_v7 import (
    PolarSpecNet,
    VOL_STD_LO,
    VOL_STD_SPAN,
    _write_adaln_block,
    compute_blocker_spectrum_gpu,
)

PDRVN8_MAGIC = b"PDRVN008"
GAME_BET_FRACS = (0.33, 0.75, 1.50)
GAME_SKEW_RANK = 8


class DiffPokerGameHead(nn.Module):
    """Differentiable 1-Street Extensive-Form Poker Game Layer on 32 `(eq x vol)` strategic buckets."""

    def __init__(self, dim: int, num_eq_bins: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.num_eq_bins = num_eq_bins
        self.num_bins = num_eq_bins * 2
        # Low-rank learned draw/implied-odds showdown skew W[k, l] = sigmoid(6*(e_k - e_l) + u_o[k].v_i[l]/sqrt(8))
        self.skew_u = nn.Linear(dim, GAME_SKEW_RANK)
        self.skew_v = nn.Linear(dim, GAME_SKEW_RANK)
        nn.init.zeros_(self.skew_u.weight)
        nn.init.zeros_(self.skew_u.bias)
        # OOP & IP behavioral strategy heads: 4 bet/check logits + 3 call-bias logits = 7
        self.oop_strat = nn.Linear(dim, 7)
        self.ip_strat = nn.Linear(dim, 7)
        # Learned calling rationality temperature (softplus(1.5) ~= 1.70 -> *4 ~= 6.8) and surplus scale
        self.call_temp = nn.Parameter(torch.tensor([1.5], dtype=torch.float32))
        self.game_scale = nn.Parameter(torch.tensor([-0.8], dtype=torch.float32))

        eq_centers = torch.linspace(0.0, 1.0, num_eq_bins, dtype=torch.float32)
        eq_32 = torch.cat([eq_centers, eq_centers], dim=0)  # [32]
        self.register_buffer("_eq_diff", eq_32.unsqueeze(1) - eq_32.unsqueeze(0), persistent=False)  # [32, 32]

    def forward(
        self,
        curve_o: torch.Tensor,  # [B, 32, D]
        curve_i: torch.Tensor,  # [B, 32, D]
        mass_o: torch.Tensor,   # [B, 32] normalized sum=1
        mass_i: torch.Tensor,   # [B, 32] normalized sum=1
        spr_val: torch.Tensor,  # [B, 1] >= 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns exact zero-sum per-bin betting surplus `(g_bin_o, g_bin_i)` of shape `[B, 32, 1]`."""
        co = curve_o.float()
        ci = curve_i.float()
        mo = mass_o.float()
        mi = mass_i.float()
        s = spr_val.float().clamp(0.0, 8.0)  # [B, 1]

        # 1. Pairwise showdown win matrix W[k, l] in (0, 1)
        uo = self.skew_u(co)  # [B, 32, R]
        vi = self.skew_v(ci)  # [B, 32, R]
        skew = torch.matmul(uo, vi.transpose(-2, -1)) * (1.0 / math.sqrt(GAME_SKEW_RANK))
        W = torch.sigmoid(6.0 * self._eq_diff.unsqueeze(0) + skew)  # [B, 32, 32]
        W_ip = 1.0 - W

        # 2. Behavioral logits & stack-capped legal bet probabilities
        lo = self.oop_strat(co)  # [B, 32, 7]
        li = self.ip_strat(ci)   # [B, 32, 7]
        pi_o_raw = F.softmax(lo[..., :4], dim=-1)  # [B, 32, 4]
        pi_i_raw = F.softmax(li[..., :4], dim=-1)  # [B, 32, 4]
        bias_call_o = lo[..., 4:7]  # [B, 32, 3]
        bias_call_i = li[..., 4:7]  # [B, 32, 3]

        beta_call = (F.softplus(self.call_temp.float()) + 0.1) * 4.0  # scalar > 0.4
        g_scale = F.softplus(self.game_scale.float())                 # scalar > 0

        # Stack-capped bet sizes b_a and deduplicated legal-bet mask m_a:
        # m_0 = b_0 / (b_0 + 0.02), m_a = max(0, b_a - b_{a-1}) / (max(0, b_a - b_{a-1}) + 0.02)
        # Guarantees exact 0 at SPR=0 AND collapses duplicate capped all-in branches at low SPR!
        b_sizes = [torch.minimum(torch.full_like(s, frac), s) for frac in GAME_BET_FRACS]  # each [B, 1]
        d0 = b_sizes[0]
        d1 = (b_sizes[1] - b_sizes[0]).clamp_min(0.0)
        d2 = (b_sizes[2] - b_sizes[1]).clamp_min(0.0)
        m_legal = [d / (d + 0.02) for d in (d0, d1, d2)]  # each [B, 1]

        pi_o_bets = [pi_o_raw[..., a + 1] * m_legal[a] for a in range(3)]  # each [B, 32]
        pi_o_chk = (1.0 - (pi_o_bets[0] + pi_o_bets[1] + pi_o_bets[2])).clamp(0.0, 1.0)
        pi_i_bets = [pi_i_raw[..., a + 1] * m_legal[a] for a in range(3)]  # each [B, 32]
        pi_i_chk = (1.0 - (pi_i_bets[0] + pi_i_bets[1] + pi_i_bets[2])).clamp(0.0, 1.0)

        # 3. Exact extensive-form expected OOP payoff G[k, l] over all branches!
        # Start with Check-Check showdown branch: pi_o_chk[k] * pi_i_chk[l] * W[k, l]
        G = (pi_o_chk.unsqueeze(2) * pi_i_chk.unsqueeze(1)) * W

        for a in range(3):
            ba = b_sizes[a].unsqueeze(2)  # [B, 1, 1]
            # Branch A: OOP bets b_a -> IP computes exact pot-odds best-response call prob c_i[l]
            ro_a = mo * pi_o_bets[a]  # [B, 32]
            ro_tot = ro_a.sum(dim=1, keepdim=True).clamp_min(1e-6)  # [B, 1]
            # IP's conditional equity vs OOP's bet-a range: [B, 32]
            eq_i_vs_bet = torch.bmm(ro_a.unsqueeze(1), W_ip).squeeze(1) / ro_tot
            ev_call_i = (1.0 + 2.0 * b_sizes[a]) * eq_i_vs_bet - b_sizes[a]
            ci_call = torch.sigmoid(beta_call * ev_call_i + bias_call_i[..., a])  # [B, 32]
            # OOP payoff when OOP bets b_a: fold -> 1.0, call -> (1 + 2*b_a)*W - b_a
            pay_oop_bet = (1.0 - ci_call.unsqueeze(1)) + ci_call.unsqueeze(1) * ((1.0 + 2.0 * ba) * W - ba)
            G = G + pi_o_bets[a].unsqueeze(2) * pay_oop_bet

            # Branch B: OOP checks, IP stabs b_a -> OOP computes exact pot-odds best-response call prob c_o[k]
            ri_a = mi * pi_i_bets[a]  # [B, 32]
            ri_tot = ri_a.sum(dim=1, keepdim=True).clamp_min(1e-6)  # [B, 1]
            eq_o_vs_stab = torch.bmm(W, ri_a.unsqueeze(2)).squeeze(2) / ri_tot  # [B, 32]
            ev_call_o = (1.0 + 2.0 * b_sizes[a]) * eq_o_vs_stab - b_sizes[a]
            co_call = torch.sigmoid(beta_call * ev_call_o + bias_call_o[..., a])  # [B, 32]
            # OOP payoff when OOP checks & IP stabs b_a: fold -> 0.0, call -> (1 + 2*b_a)*W - b_a
            pay_oop_vs_stab = co_call.unsqueeze(2) * ((1.0 + 2.0 * ba) * W - ba)
            G = G + (pi_o_chk.unsqueeze(2) * pi_i_bets[a].unsqueeze(1)) * pay_oop_vs_stab

        # 4. Exact zero-sum betting surplus S[k, l] = g_scale * (G[k, l] - W[k, l])
        S = g_scale * (G - W)
        g_bin_o = (S * mi.unsqueeze(1)).sum(dim=-1, keepdim=True)    # [B, 32, 1]
        g_bin_i = -(S * mo.unsqueeze(2)).sum(dim=-2).unsqueeze(-1)  # [B, 32, 1]
        return g_bin_o, g_bin_i


class DiffGamePolarNet(PolarSpecNet):
    """`PDRVN008`: `PolarSpecNet` + Differentiable 1-Street Extensive-Form Game Head."""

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
    ) -> None:
        super().__init__(
            global_h=global_h,
            global_blocks=global_blocks,
            context_dim=context_dim,
            combo_h=combo_h,
            num_eq_bins=num_eq_bins,
            num_heads=num_heads,
            num_rounds=num_rounds,
            street_tag=street_tag,
        )
        self.game_head = DiffPokerGameHead(combo_h, num_eq_bins=num_eq_bins)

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
        spec_oop = compute_blocker_spectrum_gpu(ip_r, eq_ip, c0_idx, c1_idx)
        spec_ip = compute_blocker_spectrum_gpu(oop_r, eq_oop, c0_idx, c1_idx)
        spec_all = torch.cat([spec_oop, spec_ip], dim=1)

        f_all = torch.cat([f_oop, f_ip], dim=1)
        c_in = self.c1_f_proj(f_all) + self.c1_spec_proj(spec_all) + g1
        c_all = self.c1_block(F.silu(self.c1_in_norm(c_in)), ctx)
        c_oop = c_all[:, :NUM_COMBOS]
        c_ip = c_all[:, NUM_COMBOS:]

        vol_oop = ((f_oop[..., 3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0)
        vol_ip = ((f_ip[..., 3] - VOL_STD_LO) / VOL_STD_SPAN).clamp(0.0, 1.0)
        wo_norm = w_oop / w_oop.sum(dim=1, keepdim=True).clamp_min(1e-8)
        wi_norm = w_ip / w_ip.sum(dim=1, keepdim=True).clamp_min(1e-8)

        spr_val = torch.expm1((g_in[:, 47:48].float() * 4.0).clamp(-2.0, 6.0)).clamp_min(0.0)

        t_o_acc = None
        t_i_acc = None
        g_o_game = None
        g_i_game = None
        for r_idx, (blk_layer, dom_layer, dec_layer) in enumerate(zip(self.blockers, self.dom_blocks, self.dec_blocks)):
            blk_o = blk_layer(ip_r, c_ip, c0_idx, c1_idx)
            blk_i = blk_layer(oop_r, c_oop, c0_idx, c1_idx)
            # Capture final-round 2D tokens & masses cleanly for the Differentiable Poker Game Head!
            if r_idx == self.num_rounds - 1:
                bsz, _, dim = c_oop.shape
                be = dom_layer.num_eq_bins
                nb = dom_layer.num_bins
                nh = dom_layer.num_heads
                dh = dom_layer.head_dim
                bo, mass_o = dom_layer._pool_to_2d_bins(c_oop, eq_oop, vol_oop, wo_norm)
                bi, mass_i = dom_layer._pool_to_2d_bins(c_ip, eq_ip, vol_ip, wi_norm)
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
                uo = dom_layer.transfer_u(curve_o).float()
                vi = dom_layer.transfer_v(curve_i).float()
                t_mat = torch.matmul(uo, vi.transpose(-2, -1)) * (1.0 / math.sqrt(dom_layer.transfer_rank))
                t_bin_o = (t_mat * mass_i.float().unsqueeze(1)).sum(dim=-1, keepdim=True)
                t_bin_i = -(t_mat * mass_o.float().unsqueeze(2)).sum(dim=-2).unsqueeze(-1)
                to_r = dom_layer._interp_2d(t_bin_o, eq_oop, vol_oop).squeeze(-1).to(dom_o.dtype)
                ti_r = dom_layer._interp_2d(t_bin_i, eq_ip, vol_ip).squeeze(-1).to(dom_i.dtype)

                g_bin_o, g_bin_i = self.game_head(curve_o, curve_i, mass_o, mass_i, spr_val)
                g_o_game = dom_layer._interp_2d(g_bin_o, eq_oop, vol_oop).squeeze(-1).to(dom_o.dtype)
                g_i_game = dom_layer._interp_2d(g_bin_i, eq_ip, vol_ip).squeeze(-1).to(dom_i.dtype)
            else:
                dom_o, dom_i, to_r, ti_r = dom_layer(
                    c_oop, c_ip, eq_oop, eq_ip, vol_oop, vol_ip, wo_norm, wi_norm
                )
            t_o_acc = to_r if t_o_acc is None else (t_o_acc + to_r)
            t_i_acc = ti_r if t_i_acc is None else (t_i_acc + ti_r)
            fused = torch.cat([c_oop + blk_o + dom_o, c_ip + blk_i + dom_i], dim=1)
            c_all = dec_layer(fused, ctx)
            c_oop = c_all[:, :NUM_COMBOS]
            c_ip = c_all[:, NUM_COMBOS:]

        out2 = self.out_proj(self.out_norm(c_all))
        alpha = out2[..., 0]
        beta = out2[..., 1]

        c_pos = F.softplus(self.spr_scale.float()) + 1e-4
        spr_gate = (spr_val / (spr_val + c_pos)).to(out2.dtype)
        assert t_o_acc is not None and t_i_acc is not None
        assert g_o_game is not None and g_i_game is not None
        pred_oop = eq_oop + g_o_game + spr_gate * (t_o_acc + eq_oop * alpha[:, :NUM_COMBOS] + beta[:, :NUM_COMBOS])
        pred_ip = eq_ip + g_i_game + spr_gate * (t_i_acc + eq_ip * alpha[:, NUM_COMBOS:] + beta[:, NUM_COMBOS:])
        return pred_oop, pred_ip

    @torch.no_grad()
    def export_pdrvn8(self, path: str | Path) -> None:
        """Export `PDRVN008` binary format (identical to `PDRVN007` + appended `DiffPokerGameHead`)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(PDRVN8_MAGIC)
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

            # Appended DiffPokerGameHead weights
            gh = self.game_head
            f.write(struct.pack("<I", GAME_SKEW_RANK))
            _write_linear(f, gh.skew_u)
            _write_linear(f, gh.skew_v)
            _write_linear(f, gh.oop_strat)
            _write_linear(f, gh.ip_strat)
            _write_tensor_f32(f, gh.call_temp)
            _write_tensor_f32(f, gh.game_scale)
