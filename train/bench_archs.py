#!/usr/bin/env python3
"""Unified Blackwell RTX PRO 6000 Trainer & Apples-to-Apples Architecture Bake-Off.

Supports:
  --arch v3      : PDRVN003 TwoRoundDeepSetValueNet (Baseline)
  --arch v4      : PDRVN004 BlockerAttnValueNet (52-Card Blocker + PMA + 16x16 Attn + Per-Combo XAttn)
  --arch v5      : PDRVN005 EquityGridDominanceNet (1-round: 32-Bin Dominance Transformer + Split-Blocker + AdaLN + EQR)
  --arch v5_r2   : PDRVN005 (2-round unrolled equilibrium refinement: 2x [Split-Blocker + Dominance + AdaLN])

Supports weighted multi-dataset distillation (ReBeL + Exact Full-Tree Flop Ground Truth) with
leak-free per-shard tail validation splits and exact ground-truth validation tracking.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from model_v2 import compute_eqv2_features_gpu, compute_eqv2_features_v14_gpu
from model_v3 import TwoRoundDeepSetValueNet
from model_v4 import BlockerAttnValueNet
from model_v5 import EquityGridDominanceNet
from model_v7 import PolarSpecNet
from model_v8 import DiffGamePolarNet
from model_v9 import LegalRaiseDiffGameNet
from model_v11 import SmoothSprSobolevNet, project_box_zs_with_deriv
from model_v17 import TokenWideValueNet
from suit_aug import build_combo_tables
from train_v4 import load_weighted_shards_to_gpu, weighted_eqv2_loss


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/Benchmark PDRVN003..011 architectures on Blackwell")
    parser.add_argument(
        "--arch",
        choices=[
            "v3", "v4", "v5", "v5_r2", "v5_inv", "v5_inv_r2",
            "v7", "v7_r2", "v8", "v8_r2", "v9", "v9_r2", "v10", "v10_r2",
            "v11", "v11_r2", "v12", "v12_r2", "v13", "v13_r2", "v14", "v14_r2",
            "v17", "v17_r2", "v17_r3",
        ],
        required=True,
    )
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--equity", type=Path, nargs="+", required=True)
    parser.add_argument("--sample-weights", type=float, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--global-h", type=int, default=384)
    parser.add_argument("--global-blocks", type=int, default=4)
    parser.add_argument("--context-dim", type=int, default=192)
    parser.add_argument("--combo-h", type=int, default=64)
    parser.add_argument("--token-h", type=int, default=160)
    parser.add_argument("--attn-layers", type=int, default=2)
    parser.add_argument("--num-lanes", type=int, default=0, help="0 = auto by street (Flop=3, Turn=2, River=1)")
    parser.add_argument("--num-eq-bins", type=int, default=0, help="0 = auto by lanes (River=32, else=16)")
    parser.add_argument("--num-tokens", type=int, default=8)
    parser.add_argument("--num-bins", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--exact-val-frac", type=float, default=0.10)
    parser.add_argument("--pot-weight-power", type=float, default=0.0, help="Neyman pot-EV loss weight power (e.g. 0.5 for sqrt(pot))")
    parser.add_argument("--select-by-exact", action="store_true")
    parser.add_argument("--exact-select-weight", type=float, default=0.75)
    parser.add_argument("--exact-ramp-epoch", type=int, default=0, help="Epoch to begin ramping exact-shard (shard>=1) weight")
    parser.add_argument("--exact-ramp-mult", type=float, default=1.0, help="Target multiplier on exact-shard weights by final epoch")
    parser.add_argument("--proj-zs", action="store_true")
    parser.add_argument("--with-can-donk", action="store_true", help="Include 53rd global feature can_donk (from .pdrds pad[0])")
    parser.add_argument("--low-reach-mix", action="store_true", help="Use 3-tier (0.60 range + 0.25 sqrt + 0.15 unif) active-combo regression weights")
    parser.add_argument("--r-own-mask-prob", type=float, default=0.0, help="Train-time dropout probability on f[..., 12] (r_own_log) for active combos")
    parser.add_argument("--huber-delta", type=float, default=0.05)
    parser.add_argument("--sobolev-weight", type=float, default=0.25, help="Sobolev Huber loss weight on scalar dV_O/d[ln(1+s)] for v11/v12")
    parser.add_argument("--sobolev-huber-delta", type=float, default=0.05)
    parser.add_argument("--sobolev-spr-boost", type=float, default=0.0, help="Multiply Sobolev weight by (1 + boost * log1p(spr)) to balance deep-SPR small slopes")
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--init-pdrvn", type=Path, default=None, help="Warm-start v11/v12 weights from an existing .pdrvn file")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=20265001)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    is_v14 = args.arch in ("v14", "v14_r2")
    is_v17 = args.arch in ("v17", "v17_r2", "v17_r3")
    if (is_v14 or is_v17) and not args.with_can_donk:
        args.with_can_donk = True

    street_tag, has_draw_stats, train_t, val_t, shard_val_slices = load_weighted_shards_to_gpu(
        args.dataset, args.equity, args.sample_weights, device, args.val_frac, args.exact_val_frac,
        pot_weight_power=args.pot_weight_power,
        include_can_donk=args.with_can_donk,
        include_draw_geom=(is_v14 or is_v17),
    )
    train_n = train_t[0].shape[0]
    val_n = val_t[0].shape[0]
    # Track exact-shard mask (shard >= 1) in train_t for optional Phase-2 exact-weight ramp!
    exact_train_mask = None
    if len(args.dataset) > 1 and args.exact_ramp_epoch > 0 and args.exact_ramp_mult > 1.0:
        # Infer shard[0] train count from shard_val_slices[0] & val_frac
        import struct as _st
        with args.dataset[0].open("rb") as _f:
            _f.seek(12)
            _s0_total = _st.unpack("<Q", _f.read(8))[0]
        _s0_tr = _s0_total - max(1, int(_s0_total * args.val_frac))
        exact_train_mask = torch.zeros((train_n,), device=device, dtype=torch.bool)
        exact_train_mask[_s0_tr:] = True
    combo_cards = torch.from_numpy(build_combo_tables()[0]).to(device)

    if args.arch == "v3":
        model = TwoRoundDeepSetValueNet(
            global_h=args.global_h,
            global_blocks=args.global_blocks,
            context_dim=args.context_dim,
            combo_h=args.combo_h,
            street_tag=street_tag,
        ).to(device)
    elif args.arch == "v4":
        model = BlockerAttnValueNet(
            global_h=args.global_h,
            global_blocks=args.global_blocks,
            context_dim=args.context_dim,
            combo_h=args.combo_h,
            num_tokens=args.num_tokens,
            num_heads=args.num_heads,
            street_tag=street_tag,
        ).to(device)
    elif is_v17:
        rounds = 3 if args.arch == "v17_r3" else (2 if args.arch == "v17_r2" else 1)
        model = TokenWideValueNet(
            street_tag=street_tag,
            global_h=args.global_h,
            global_blocks=args.global_blocks,
            context_dim=args.context_dim,
            combo_h=args.combo_h,
            token_h=args.token_h,
            num_eq_bins=(args.num_eq_bins if args.num_eq_bins > 0 else None),
            num_lanes=(args.num_lanes if args.num_lanes > 0 else None),
            num_heads=args.num_heads,
            attn_layers=args.attn_layers,
            num_rounds=rounds,
        ).to(device)
    elif args.arch in ("v11", "v11_r2", "v12", "v12_r2", "v13", "v13_r2", "v14", "v14_r2"):
        rounds = 2 if args.arch in ("v11_r2", "v12_r2", "v13_r2", "v14_r2") else 1
        enh = args.arch in ("v12", "v12_r2", "v13", "v13_r2", "v14", "v14_r2")
        full_spr = args.arch in ("v13", "v13_r2", "v14", "v14_r2")
        model = SmoothSprSobolevNet(
            global_h=args.global_h,
            global_blocks=args.global_blocks,
            context_dim=args.context_dim,
            combo_h=args.combo_h,
            num_eq_bins=max(args.num_bins // 2, 8),
            num_heads=args.num_heads,
            num_rounds=rounds,
            street_tag=street_tag,
            global_in=53 if args.with_can_donk else 52,
            enhanced_head=enh,
            full_spr_backbone=full_spr,
            has_draw_geom=is_v14,
        ).to(device)
    elif args.arch in ("v9", "v9_r2", "v10", "v10_r2"):
        rounds = 2 if args.arch in ("v9_r2", "v10_r2") else 1
        model = LegalRaiseDiffGameNet(
            global_h=args.global_h,
            global_blocks=args.global_blocks,
            context_dim=args.context_dim,
            combo_h=args.combo_h,
            num_eq_bins=max(args.num_bins // 2, 8),
            num_heads=args.num_heads,
            num_rounds=rounds,
            street_tag=street_tag,
            exact_xr_posterior=args.arch in ("v10", "v10_r2"),
            global_in=53 if args.with_can_donk else 52,
        ).to(device)
    elif args.arch in ("v8", "v8_r2"):
        rounds = 2 if args.arch == "v8_r2" else 1
        model = DiffGamePolarNet(
            global_h=args.global_h,
            global_blocks=args.global_blocks,
            context_dim=args.context_dim,
            combo_h=args.combo_h,
            num_eq_bins=max(args.num_bins // 2, 8),
            num_heads=args.num_heads,
            num_rounds=rounds,
            street_tag=street_tag,
        ).to(device)
    elif args.arch in ("v7", "v7_r2"):
        rounds = 2 if args.arch == "v7_r2" else 1
        model = PolarSpecNet(
            global_h=args.global_h,
            global_blocks=args.global_blocks,
            context_dim=args.context_dim,
            combo_h=args.combo_h,
            num_eq_bins=max(args.num_bins // 2, 8),
            num_heads=args.num_heads,
            num_rounds=rounds,
            street_tag=street_tag,
        ).to(device)
    else:
        rounds = 2 if args.arch in ("v5_r2", "v5_inv_r2") else 1
        use_inv = args.arch in ("v5_inv", "v5_inv_r2")
        model = EquityGridDominanceNet(
            global_h=args.global_h,
            global_blocks=args.global_blocks,
            context_dim=args.context_dim,
            combo_h=args.combo_h,
            num_bins=args.num_bins,
            num_heads=args.num_heads,
            num_rounds=rounds,
            use_invariants=use_inv,
            street_tag=street_tag,
        ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if args.init_pdrvn is not None:
        if not hasattr(model, "load_pdrvn11"):
            raise ValueError(f"--init-pdrvn is only supported for v11/v12 models (got {args.arch})")
        model.load_pdrvn11(args.init_pdrvn)
        print(f"Warm-started {args.arch} weights from {args.init_pdrvn}", flush=True)
    print(
        f"Arch={args.arch} g={args.global_h}x{args.global_blocks} ctx={args.context_dim} "
        f"c={args.combo_h} params={n_params / 1e6:.3f}M",
        flush=True,
    )

    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model
    ema_model = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep: int) -> float:
        if ep < args.warmup_epochs:
            return float(ep + 1) / float(max(args.warmup_epochs, 1))
        prog = float(ep - args.warmup_epochs) / float(max(args.epochs - args.warmup_epochs, 1))
        return 0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    is_v11 = args.arch in ("v11", "v11_r2", "v12", "v12_r2", "v13", "v13_r2", "v14", "v14_r2") or is_v17
    is_v13 = args.arch in ("v13", "v13_r2", "v14", "v14_r2") or is_v17
    use_v14_feats = is_v14 or (is_v17 and model.has_draw_geom)

    def compute_v13_fd_sobolev(
        net,
        g_in_b, f_oop_b, f_ip_b, eq_oop_b, eq_ip_b, oop_r_b, ip_r_b, wo_b, wi_b, pm_b, spr_b,
        sob_idx: torch.Tensor,
        eps_w: float = 0.02,
    ) -> torch.Tensor:
        """Full-backbone exact C^inf central-FD Sobolev derivative dV_O/d[ln(1+s)] on sparse sob_idx."""
        ns = sob_idx.numel()
        g_s = g_in_b.index_select(0, sob_idx)
        fo_s = f_oop_b.index_select(0, sob_idx)
        fi_s = f_ip_b.index_select(0, sob_idx)
        eqo_s = eq_oop_b.index_select(0, sob_idx)
        eqi_s = eq_ip_b.index_select(0, sob_idx)
        or_s = oop_r_b.index_select(0, sob_idx)
        ir_s = ip_r_b.index_select(0, sob_idx)
        wo_s = wo_b.index_select(0, sob_idx)
        wi_s = wi_b.index_select(0, sob_idx)
        pm_s = pm_b.index_select(0, sob_idx)
        s0 = spr_b.index_select(0, sob_idx).float().clamp_min(0.0)
        w0 = torch.log1p(s0)
        w_hi = w0 + eps_w
        w_lo = (w0 - eps_w).clamp_min(0.0)
        dw = (w_hi - w_lo).squeeze(1).clamp_min(1e-6)
        s_hi = torch.expm1(w_hi)
        s_lo = torch.expm1(w_lo)

        def make_perturbed(w_t, s_t):
            w_f = (w_t * 0.25)
            pf = 1.0 / (1.0 + 2.0 * s_t)
            gn = g_s.clone()
            gn[:, 47:48] = w_f.to(g_s.dtype)
            gn[:, 48:49] = pf.to(g_s.dtype)
            fon = fo_s.clone()
            fin = fi_s.clone()
            fon[..., 13] = (eqo_s.float() * w_f).to(fo_s.dtype)
            fon[..., 14] = (fo_s[..., 3].float() * w_f).to(fo_s.dtype)
            fin[..., 13] = (eqi_s.float() * w_f).to(fi_s.dtype)
            fin[..., 14] = (fi_s[..., 3].float() * w_f).to(fi_s.dtype)
            return gn, fon, fin

        g_hi, fo_hi, fi_hi = make_perturbed(w_hi, s_hi)
        g_lo, fo_lo, fi_lo = make_perturbed(w_lo, s_lo)
        # Run tiny 2*Ns Sobolev FD slice in pure FP32 (NEVER BF16, whose 7-bit mantissa adds
        # O(1e-3 / eps_w) quantization noise to finite differences!).
        with torch.amp.autocast(device_type=g_in_b.device.type, enabled=False):
            po_2, pi_2, dpo_2, dpi_2, spr_2 = net(
                torch.cat([g_hi, g_lo], dim=0).float(),
                torch.cat([fo_hi, fo_lo], dim=0).float(),
                torch.cat([fi_hi, fi_lo], dim=0).float(),
                torch.cat([eqo_s, eqo_s], dim=0).float(),
                torch.cat([eqi_s, eqi_s], dim=0).float(),
                torch.cat([or_s, or_s], dim=0).float(),
                torch.cat([ir_s, ir_s], dim=0).float(),
                torch.cat([wo_s, wo_s], dim=0).float(),
                torch.cat([wi_s, wi_s], dim=0).float(),
                combo_cards,
                return_deriv=True,
            )
            wo_2 = torch.cat([wo_s, wo_s], dim=0).float()
            wi_2 = torch.cat([wi_s, wi_s], dim=0).float()
            pm_2 = torch.cat([pm_s, pm_s], dim=0).float()
            po_p2, _, _, _ = project_box_zs_with_deriv(po_2, pi_2, dpo_2, dpi_2, wo_2, wi_2, pm_2, spr_2)
            vo_2 = (wo_2 * po_p2).sum(dim=1) / pm_2.clamp_min(1e-8)
            return (vo_2[:ns] - vo_2[ns:]) / dw

    def forward_net(net, g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, m_ip, m_oop):
        if args.arch == "v3":
            return net(g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r * m_ip, ip_r * m_oop)
        return net(g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, oop_r * m_ip, ip_r * m_oop, combo_cards)

    def export_net(net, out_path: Path) -> None:
        if args.arch == "v3":
            net.export_pdrvn3(out_path)
        elif args.arch == "v4":
            net.export_pdrvn4(out_path)
        elif is_v17:
            net.export_pdrvn17(out_path)
        elif is_v11:
            net.export_pdrvn11(out_path)
        elif args.arch in ("v9", "v9_r2", "v10", "v10_r2"):
            net.export_pdrvn9(out_path)
        elif args.arch in ("v8", "v8_r2"):
            net.export_pdrvn8(out_path)
        elif args.arch in ("v7", "v7_r2"):
            net.export_pdrvn7(out_path)
        elif args.arch in ("v5_inv", "v5_inv_r2"):
            net.export_pdrvn6(out_path)
        else:
            net.export_pdrvn5(out_path)

    def unpack_batch(split_t, idx):
        meta_b = split_t[0].index_select(0, idx)
        oop_r = split_t[1].index_select(0, idx)
        ip_r = split_t[2].index_select(0, idx)
        oop_y = split_t[3].index_select(0, idx)
        ip_y = split_t[4].index_select(0, idx)
        eq_oop = split_t[5].index_select(0, idx)
        eq_ip = split_t[6].index_select(0, idx)
        if has_draw_stats:
            std_oop = split_t[7].index_select(0, idx)
            std_ip = split_t[8].index_select(0, idx)
            nut_oop = split_t[9].index_select(0, idx)
            nut_ip = split_t[10].index_select(0, idx)
        else:
            std_oop = torch.zeros_like(eq_oop)
            std_ip = torch.zeros_like(eq_ip)
            nut_oop = (eq_oop >= 0.85).to(eq_oop.dtype)
            nut_ip = (eq_ip >= 0.85).to(eq_ip.dtype)
        sw = split_t[11].index_select(0, idx)
        sob_y = split_t[12].index_select(0, idx)
        if is_v14 or is_v17:
            eq6_oop = split_t[13].index_select(0, idx)
            eq6_ip = split_t[14].index_select(0, idx)
            boards_b = split_t[15].index_select(0, idx)
        else:
            eq6_oop = eq6_ip = boards_b = None
        return meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, sw, sob_y, eq6_oop, eq6_ip, boards_b

    best_score = float("inf")
    t_start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        train_model.train()
        perm = torch.randperm(train_n, device=device)
        bsz = min(args.batch_size, train_n)
        end = (train_n // bsz) * bsz if train_n >= bsz else train_n
        tr_loss = tr_mae = 0.0
        tr_batches = 0

        for s in range(0, end, bsz):
            idx = perm[s : s + bsz]
            meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, sw, sob_y, eq6_oop, eq6_ip, boards_b = (
                unpack_batch(train_t, idx)
            )
            if exact_train_mask is not None and epoch >= args.exact_ramp_epoch:
                denom_ep = max(args.epochs - args.exact_ramp_epoch, 1)
                frac_r = min(1.0, float(epoch - args.exact_ramp_epoch) / float(denom_ep))
                mult_now = 1.0 + (float(args.exact_ramp_mult) - 1.0) * frac_r
                is_ex = exact_train_mask.index_select(0, idx)
                sw = torch.where(is_ex, sw * mult_now, sw)
            if args.with_can_donk and meta_b.shape[1] >= 6:
                unobs = meta_b[:, 5] < 0.0
                if unobs.any():
                    meta_b = meta_b.clone()
                    bern = (torch.rand((meta_b.shape[0],), device=device) < 0.44).to(meta_b.dtype)
                    meta_b[:, 5] = torch.where(unobs, bern, meta_b[:, 5])
            if use_v14_feats:
                g_in, f_oop, f_ip, m_ip, m_oop, pm = compute_eqv2_features_v14_gpu(
                    meta_b, boards_b, oop_r, ip_r, eq_oop, eq_ip, eq6_oop, eq6_ip,
                    std_oop, std_ip, nut_oop, nut_ip, combo_cards,
                )
            else:
                g_in, f_oop, f_ip, m_ip, m_oop, pm = compute_eqv2_features_gpu(
                    meta_b, oop_r, ip_r, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, combo_cards
                )
            f_oop_tr, f_ip_tr = f_oop, f_ip
            if args.r_own_mask_prob > 0.0:
                f_oop_tr = f_oop.clone()
                f_ip_tr = f_ip.clone()
                mo = (oop_r > 0) & (torch.rand_like(oop_r) < args.r_own_mask_prob)
                mi = (ip_r > 0) & (torch.rand_like(ip_r) < args.r_own_mask_prob)
                f_oop_tr[..., 12] = torch.where(mo, torch.zeros_like(f_oop_tr[..., 12]), f_oop_tr[..., 12])
                f_ip_tr[..., 12] = torch.where(mi, torch.zeros_like(f_ip_tr[..., 12]), f_ip_tr[..., 12])
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                if is_v11:
                    wo = oop_r * m_ip
                    wi = ip_r * m_oop
                    po_f, pi_f, dpo_dw, dpi_dw, spr_val = train_model(
                        g_in, f_oop_tr, f_ip_tr, eq_oop, eq_ip, oop_r, ip_r, wo, wi, combo_cards, return_deriv=True
                    )
                    if args.proj_zs:
                        po_p, pi_p, dV_pred, raw_zs = project_box_zs_with_deriv(
                            po_f, pi_f, dpo_dw, dpi_dw, wo, wi, pm, spr_val
                        )
                        loss_p, m, _ = weighted_eqv2_loss(
                            po_p, pi_p, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                            zero_sum_weight=0.0, huber_delta=args.huber_delta,
                            low_reach_mix=args.low_reach_mix,
                        )
                        loss = loss_p + 0.05 * (raw_zs ** 2).mean()
                    else:
                        dV_pred = (wo * dpo_dw).sum(dim=1) / pm.clamp_min(1e-8)
                        loss, m, _ = weighted_eqv2_loss(
                            po_f, pi_f, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                            zero_sum_weight=0.5, huber_delta=args.huber_delta,
                            low_reach_mix=args.low_reach_mix,
                        )
                    sob_valid = torch.isfinite(sob_y)
                    if args.sobolev_weight > 0.0 and sob_valid.any():
                        if is_v13:
                            sob_idx = sob_valid.nonzero(as_tuple=False).squeeze(1)
                            dV_sob = compute_v13_fd_sobolev(
                                model, g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r,
                                wo, wi, pm, spr_val, sob_idx, eps_w=0.02,
                            )
                            sob_tgt = sob_y.index_select(0, sob_idx)
                            sob_err = torch.nn.functional.huber_loss(
                                dV_sob, sob_tgt, reduction="none", delta=args.sobolev_huber_delta
                            )
                            sob_w = sw.index_select(0, sob_idx)
                            if args.sobolev_spr_boost > 0.0:
                                sob_w = sob_w * (
                                    1.0 + args.sobolev_spr_boost * torch.log1p(spr_val.index_select(0, sob_idx).squeeze(1).float())
                                )
                            sob_scale = float(min(sob_idx.numel(), 8)) / 8.0
                            sob_loss = (sob_err * sob_w).sum() / sob_w.sum().clamp_min(1e-8)
                            loss = loss + args.sobolev_weight * sob_scale * sob_loss
                        else:
                            sob_tgt = torch.where(sob_valid, sob_y, torch.zeros_like(sob_y))
                            sob_err = torch.nn.functional.huber_loss(
                                dV_pred, sob_tgt, reduction="none", delta=args.sobolev_huber_delta
                            )
                            sob_w = sw * sob_valid.to(sw.dtype)
                            if args.sobolev_spr_boost > 0.0:
                                sob_w = sob_w * (1.0 + args.sobolev_spr_boost * torch.log1p(spr_val.squeeze(1).float()))
                            sob_scale = sob_valid.sum().to(sw.dtype).clamp_max(8.0) / 8.0
                            sob_loss = (sob_err * sob_w).sum() / sob_w.sum().clamp_min(1e-8)
                            loss = loss + args.sobolev_weight * sob_scale * sob_loss
                else:
                    pred_oop, pred_ip = forward_net(
                        train_model, g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, m_ip, m_oop
                    )
                    po_f, pi_f = pred_oop.float(), pred_ip.float()
                    if args.proj_zs:
                        wo = oop_r * m_ip
                        wi = ip_r * m_oop
                        raw_zs = ((wo * po_f).sum(dim=1) + (wi * pi_f).sum(dim=1) - pm) / pm
                        shift = 0.5 * raw_zs.unsqueeze(1)
                        loss_p, m, _ = weighted_eqv2_loss(
                            po_f - shift, pi_f - shift, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                            zero_sum_weight=0.0, huber_delta=args.huber_delta,
                        )
                        loss = loss_p + 0.05 * (raw_zs ** 2).mean()
                    else:
                        loss, m, _ = weighted_eqv2_loss(
                            po_f, pi_f, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                            zero_sum_weight=0.5, huber_delta=args.huber_delta,
                        )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ema_model is not None:
                d = args.ema_decay
                with torch.no_grad():
                    for pe, p in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(d).add_(p, alpha=1.0 - d)
            tr_loss += m["loss"]
            tr_mae += m["mae_pot"]
            tr_batches += 1

        scheduler.step()

        eval_net = ema_model if (ema_model is not None and epoch >= 5) else model
        eval_net.eval()
        val_per_mae = torch.empty((val_n,), device=device, dtype=torch.float32)
        val_sob_pred = torch.full((val_n,), float("nan"), device=device, dtype=torch.float32)
        val_sob_tgt = torch.full((val_n,), float("nan"), device=device, dtype=torch.float32)
        val_zs_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for s in range(0, val_n, args.batch_size):
                e = min(s + args.batch_size, val_n)
                idx = torch.arange(s, e, device=device)
                meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, sw, sob_y, eq6_oop, eq6_ip, boards_b = (
                    unpack_batch(val_t, idx)
                )
                if args.with_can_donk and meta_b.shape[1] >= 6:
                    unobs = meta_b[:, 5] < 0.0
                    if unobs.any():
                        meta_b = meta_b.clone()
                        meta_b[:, 5] = torch.where(unobs, torch.zeros_like(meta_b[:, 5]), meta_b[:, 5])
                if use_v14_feats:
                    g_in, f_oop, f_ip, m_ip, m_oop, pm = compute_eqv2_features_v14_gpu(
                        meta_b, boards_b, oop_r, ip_r, eq_oop, eq_ip, eq6_oop, eq6_ip,
                        std_oop, std_ip, nut_oop, nut_ip, combo_cards,
                    )
                else:
                    g_in, f_oop, f_ip, m_ip, m_oop, pm = compute_eqv2_features_gpu(
                        meta_b, oop_r, ip_r, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, combo_cards
                    )
                if is_v11:
                    wo = oop_r * m_ip
                    wi = ip_r * m_oop
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        po_f, pi_f, dpo_dw, dpi_dw, spr_val = eval_net.forward_with_deriv(
                            g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, wo, wi, combo_cards
                        )
                    po_p, pi_p, dV_pred, raw_zs = project_box_zs_with_deriv(
                        po_f, pi_f, dpo_dw, dpi_dw, wo, wi, pm, spr_val
                    )
                    _, _, pmae = weighted_eqv2_loss(
                        po_p, pi_p, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                        zero_sum_weight=0.0, huber_delta=args.huber_delta,
                    )
                    val_zs_sum += float(raw_zs.abs().mean().item())
                    if is_v13:
                        sv_b = torch.isfinite(sob_y)
                        if sv_b.any():
                            sob_idx = sv_b.nonzero(as_tuple=False).squeeze(1)
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                dv_fd = compute_v13_fd_sobolev(
                                    eval_net, g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r,
                                    wo, wi, pm, spr_val, sob_idx, eps_w=0.01,
                                )
                            dV_pred = dV_pred.clone()
                            dV_pred[sob_idx] = dv_fd.float()
                    val_sob_pred[s:e] = dV_pred
                    val_sob_tgt[s:e] = sob_y
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        pred_oop, pred_ip = forward_net(
                            eval_net, g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r, ip_r, m_ip, m_oop
                        )
                    po_f, pi_f = pred_oop.float(), pred_ip.float()
                    if args.proj_zs:
                        wo = oop_r * m_ip
                        wi = ip_r * m_oop
                        raw_zs = ((wo * po_f).sum(dim=1) + (wi * pi_f).sum(dim=1) - pm) / pm
                        shift = 0.5 * raw_zs.unsqueeze(1)
                        _, _, pmae = weighted_eqv2_loss(
                            po_f - shift, pi_f - shift, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                            zero_sum_weight=0.0, huber_delta=args.huber_delta,
                        )
                        val_zs_sum += float(raw_zs.abs().mean().item())
                    else:
                        _, m, pmae = weighted_eqv2_loss(
                            po_f, pi_f, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, sw,
                            zero_sum_weight=0.5, huber_delta=args.huber_delta,
                        )
                        val_zs_sum += m["zs_abs"]
                val_per_mae[s:e] = pmae
                val_batches += 1

        val_mae = float(val_per_mae.mean().item())
        val_zs = val_zs_sum / max(val_batches, 1)
        tr_mae /= max(tr_batches, 1)
        tr_loss /= max(tr_batches, 1)
        lr_now = scheduler.get_last_lr()[0]
        elapsed = time.monotonic() - t_start

        shard_str = ""
        score = val_mae
        if len(shard_val_slices) > 1:
            p_s, p_e = shard_val_slices[0][1], shard_val_slices[0][2]
            e_s, e_e = shard_val_slices[1][1], shard_val_slices[-1][2]
            p_mae = float(val_per_mae[p_s:p_e].mean().item())
            e_mae = float(val_per_mae[e_s:e_e].mean().item())
            shard_str = f" [rebel={p_mae:.4f} exact={e_mae:.4f}]"
            if args.select_by_exact:
                ew = float(args.exact_select_weight)
                score = (1.0 - ew) * p_mae + ew * e_mae

        saved = ""
        if score < best_score:
            best_score = score
            export_net(eval_net, args.out)
            saved = " [SAVED]"

        sob_str = ""
        if is_v11:
            sv = torch.isfinite(val_sob_tgt)
            if sv.any():
                sp = val_sob_pred[sv]
                st = val_sob_tgt[sv]
                s_mae = float((sp - st).abs().mean().item())
                s_sign = float((((sp >= 0) & (st >= 0)) | ((sp <= 0) & (st <= 0))).float().mean().item()) * 100.0
                dx = sp - sp.mean()
                dy = st - st.mean()
                s_r = float((dx * dy).sum().item() / (dx.norm().item() * dy.norm().item() + 1e-12))
                sob_str = f" sob[mae={s_mae:.4f} r={s_r:.3f} sign={s_sign:.1f}%]"

        if epoch == 1 or epoch % 5 == 0 or epoch >= args.epochs - 5 or saved:
            print(
                f"[{args.arch}] epoch={epoch:03d}/{args.epochs} lr={lr_now:.2e} "
                f"train_mae={tr_mae:.4f}pot val_mae={val_mae:.4f}pot{shard_str}{sob_str} "
                f"val_zs={val_zs:.4f} elapsed={elapsed:.1f}s{saved}",
                flush=True,
            )

    print(f"DONE [{args.arch}] Best score={best_score:.4f} pot -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
