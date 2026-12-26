#!/usr/bin/env python3
"""Train Next-Gen `PDRVN003` (Two-Round Cross-Range DeepSet-EQ-Block-DEVN) on Blackwell 96GB."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from model_v2 import compute_eqv2_features_gpu, eqv2_loss
from model_v3 import TwoRoundDeepSetValueNet
from suit_aug import build_combo_tables
from train_v2 import load_pdrds_and_pdreq_to_gpu


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PDRVN003 TwoRoundDeepSetValueNet on Blackwell")
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--equity", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--global-h", type=int, default=384)
    parser.add_argument("--global-blocks", type=int, default=4)
    parser.add_argument("--context-dim", type=int, default=192)
    parser.add_argument("--combo-h", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--proj-zs", action="store_true", help="Apply exact DeepStack zero-sum projection in loss (matches Rust inference)")
    parser.add_argument("--huber-delta", type=float, default=0.05, help="Huber transition delta in pot units")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA weight averaging decay (e.g. 0.995)")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    street_tag, has_draw_stats, train_t, val_t = load_pdrds_and_pdreq_to_gpu(
        args.dataset, args.equity, device, args.val_frac
    )
    train_n = train_t[0].shape[0]
    val_n = val_t[0].shape[0]
    combo_cards = torch.from_numpy(build_combo_tables()[0]).to(device)

    model = TwoRoundDeepSetValueNet(
        global_h=args.global_h,
        global_blocks=args.global_blocks,
        context_dim=args.context_dim,
        combo_h=args.combo_h,
        street_tag=street_tag,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model: TwoRoundDeepSetValueNet(PDRVN003) g={args.global_h}x{args.global_blocks} "
        f"ctx={args.context_dim} c={args.combo_h}x(1+1) params={n_params / 1e6:.3f}M",
        flush=True,
    )

    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model
    ema_model = None
    if args.ema_decay > 0.0:
        import copy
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
        return meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip

    best_val_mae = float("inf")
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
            meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip = unpack_batch(train_t, idx)
            g_in, f_oop, f_ip, m_ip, m_oop, pm = compute_eqv2_features_gpu(
                meta_b, oop_r, ip_r, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, combo_cards
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred_oop, pred_ip = train_model(
                    g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r * m_ip, ip_r * m_oop
                )
                po_f, pi_f = pred_oop.float(), pred_ip.float()
                if args.proj_zs:
                    wo = oop_r * m_ip
                    wi = ip_r * m_oop
                    raw_zs = ((wo * po_f).sum(dim=1) + (wi * pi_f).sum(dim=1) - pm) / pm
                    shift = 0.5 * raw_zs.unsqueeze(1)
                    loss_p, m = eqv2_loss(
                        po_f - shift, pi_f - shift, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm,
                        zero_sum_weight=0.0, huber_delta=args.huber_delta
                    )
                    loss = loss_p + 0.05 * (raw_zs ** 2).mean()
                    m["zs_abs"] = float(raw_zs.abs().mean().item())
                else:
                    loss, m = eqv2_loss(
                        po_f, pi_f, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm,
                        huber_delta=args.huber_delta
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
        val_loss = val_mae = val_zs = 0.0
        val_batches = 0
        with torch.no_grad():
            for s in range(0, val_n, args.batch_size):
                e = min(s + args.batch_size, val_n)
                idx = torch.arange(s, e, device=device)
                meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip = unpack_batch(val_t, idx)
                g_in, f_oop, f_ip, m_ip, m_oop, pm = compute_eqv2_features_gpu(
                    meta_b, oop_r, ip_r, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, combo_cards
                )
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    pred_oop, pred_ip = eval_net(
                        g_in, f_oop, f_ip, eq_oop, eq_ip, oop_r * m_ip, ip_r * m_oop
                    )
                po_f, pi_f = pred_oop.float(), pred_ip.float()
                if args.proj_zs:
                    wo = oop_r * m_ip
                    wi = ip_r * m_oop
                    raw_zs = ((wo * po_f).sum(dim=1) + (wi * pi_f).sum(dim=1) - pm) / pm
                    shift = 0.5 * raw_zs.unsqueeze(1)
                    _, m = eqv2_loss(
                        po_f - shift, pi_f - shift, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm,
                        zero_sum_weight=0.0, huber_delta=args.huber_delta
                    )
                    m["zs_abs"] = float(raw_zs.abs().mean().item())
                else:
                    _, m = eqv2_loss(
                        po_f, pi_f, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm,
                        huber_delta=args.huber_delta
                    )
                val_loss += m["loss"]
                val_mae += m["mae_pot"]
                val_zs += m["zs_abs"]
                val_batches += 1

        val_mae /= max(val_batches, 1)
        val_loss /= max(val_batches, 1)
        val_zs /= max(val_batches, 1)
        tr_mae /= max(tr_batches, 1)
        tr_loss /= max(tr_batches, 1)
        lr_now = scheduler.get_last_lr()[0]
        elapsed = time.monotonic() - t_start

        saved = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            eval_net.export_pdrvn3(args.out)
            saved = " [SAVED]"

        if epoch == 1 or epoch % 5 == 0 or epoch >= args.epochs - 5 or saved:
            print(
                f"epoch={epoch:03d}/{args.epochs} lr={lr_now:.2e} "
                f"train_loss={tr_loss:.5f} train_mae={tr_mae:.4f}pot "
                f"val_loss={val_loss:.5f} val_mae={val_mae:.4f}pot val_zs={val_zs:.4f} "
                f"elapsed={elapsed:.1f}s{saved}",
                flush=True,
            )

    print(f"Done! Best val_mae={best_val_mae:.4f} pot -> exported {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
