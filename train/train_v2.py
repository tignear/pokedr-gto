#!/usr/bin/env python3
"""Train Next-Gen `PDRVN002` (PokerSet-EQ-Block-DEVN) on `.pdrds` + `.pdreq` datasets on Blackwell 96GB.

Preloads ranges, targets, and exact equity/draw tensors directly into Blackwell 96GB GDDR7 VRAM
for zero-CPU-overhead BF16 training and exports a compact (~2 MB) `.pdrvn` model.
"""

from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import numpy as np
import torch

from model import NUM_COMBOS
from model_v2 import EquitySetValueNet, compute_eqv2_features_gpu, eqv2_loss
from suit_aug import build_combo_tables
from train_value_net import PDRDS_MAGIC, RECORD_DTYPE

PDREQ_MAGIC = b"PDREQ001"


def load_pdrds_and_pdreq_to_gpu(
    pdrds_paths: list[Path],
    pdreq_paths: list[Path],
    device: torch.device,
    val_frac: float,
):
    t0 = time.monotonic()
    if len(pdrds_paths) != len(pdreq_paths):
        raise ValueError("must provide equal number of --dataset and --equity paths")

    metas, oop_rs, ip_rs, oop_ys, ip_ys = [], [], [], [], []
    eq_oops, eq_ips, std_oops, std_ips, nut_oops, nut_ips = [], [], [], [], [], []
    street_tag = None
    has_draw_stats = None

    for pdrds_path, pdreq_path in zip(pdrds_paths, pdreq_paths):
        with pdrds_path.open("rb") as f:
            magic = f.read(8)
            if magic != PDRDS_MAGIC:
                raise ValueError(f"bad .pdrds magic: {magic!r}")
            st, total = struct.unpack("<IQ", f.read(12))

        with pdreq_path.open("rb") as f:
            eq_magic = f.read(8)
            if eq_magic != PDREQ_MAGIC:
                raise ValueError(f"bad .pdreq magic: {eq_magic!r}")
            eq_street, draw_st, eq_total = struct.unpack("<IIQ", f.read(16))
            if eq_total != total or eq_street != st:
                raise ValueError(
                    f"mismatch between {pdrds_path} ({st}, {total}) and {pdreq_path} ({eq_street}, {eq_total})"
                )

        if street_tag is None:
            street_tag = st
            has_draw_stats = draw_st
        elif street_tag != st or has_draw_stats != draw_st:
            raise ValueError(f"mixed street/draw_stats across shards: {(street_tag, has_draw_stats)} vs {(st, draw_st)}")

        mm_ds = np.memmap(pdrds_path, dtype=RECORD_DTYPE, mode="r", offset=20, shape=(total,))
        n_eq_arrs = 8 if draw_st == 2 else (6 if draw_st else 2)
        mm_eq = np.memmap(pdreq_path, dtype="<f4", mode="r", offset=24, shape=(total, n_eq_arrs, NUM_COMBOS))

        blens = mm_ds["board_len"].astype(np.int64)
        pot = np.maximum(mm_ds["pot"].astype(np.float32), 1.0)
        eff = mm_ds["eff_stack"].astype(np.float32)
        spr = eff / pot
        meta = np.stack(
            [
                np.log1p(spr) / 4.0,
                pot / np.maximum(pot + 2.0 * eff, 1.0),
                (blens == 3).astype(np.float32),
                (blens == 4).astype(np.float32),
                (blens == 5).astype(np.float32),
            ],
            axis=1,
        ).astype(np.float32)
        metas.append(meta)
        oop_rs.append(np.ascontiguousarray(mm_ds["oop_range"]))
        ip_rs.append(np.ascontiguousarray(mm_ds["ip_range"]))
        oop_ys.append(np.ascontiguousarray(mm_ds["oop_cfv"]))
        ip_ys.append(np.ascontiguousarray(mm_ds["ip_cfv"]))
        eq_oops.append(np.ascontiguousarray(mm_eq[:, 0, :]))
        eq_ips.append(np.ascontiguousarray(mm_eq[:, 1, :]))
        if draw_st:
            std_oops.append(np.ascontiguousarray(mm_eq[:, 2, :]))
            std_ips.append(np.ascontiguousarray(mm_eq[:, 3, :]))
            nut_oops.append(np.ascontiguousarray(mm_eq[:, 4, :]))
            nut_ips.append(np.ascontiguousarray(mm_eq[:, 5, :]))

    assert street_tag is not None and has_draw_stats is not None
    meta_all = np.concatenate(metas, axis=0) if len(metas) > 1 else metas[0]
    oop_r_all = np.concatenate(oop_rs, axis=0) if len(oop_rs) > 1 else oop_rs[0]
    ip_r_all = np.concatenate(ip_rs, axis=0) if len(ip_rs) > 1 else ip_rs[0]
    oop_y_all = np.concatenate(oop_ys, axis=0) if len(oop_ys) > 1 else oop_ys[0]
    ip_y_all = np.concatenate(ip_ys, axis=0) if len(ip_ys) > 1 else ip_ys[0]
    eq_oop_all = np.concatenate(eq_oops, axis=0) if len(eq_oops) > 1 else eq_oops[0]
    eq_ip_all = np.concatenate(eq_ips, axis=0) if len(eq_ips) > 1 else eq_ips[0]
    if has_draw_stats:
        std_oop_all = np.concatenate(std_oops, axis=0) if len(std_oops) > 1 else std_oops[0]
        std_ip_all = np.concatenate(std_ips, axis=0) if len(std_ips) > 1 else std_ips[0]
        nut_oop_all = np.concatenate(nut_oops, axis=0) if len(nut_oops) > 1 else nut_oops[0]
        nut_ip_all = np.concatenate(nut_ips, axis=0) if len(nut_ips) > 1 else nut_ips[0]
    else:
        std_oop_all = std_ip_all = nut_oop_all = nut_ip_all = None

    total = meta_all.shape[0]
    val_n = max(1, int(total * val_frac))
    train_n = total - val_n

    def to_dev(arr: np.ndarray, dtype=torch.float32) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)

    def build_split(s: int, e: int):
        return (
            to_dev(meta_all[s:e]),
            to_dev(oop_r_all[s:e]),
            to_dev(ip_r_all[s:e]),
            to_dev(oop_y_all[s:e]),
            to_dev(ip_y_all[s:e]),
            to_dev(eq_oop_all[s:e]),
            to_dev(eq_ip_all[s:e]),
            to_dev(std_oop_all[s:e]) if std_oop_all is not None else None,
            to_dev(std_ip_all[s:e]) if std_ip_all is not None else None,
            to_dev(nut_oop_all[s:e]) if nut_oop_all is not None else None,
            to_dev(nut_ip_all[s:e]) if nut_ip_all is not None else None,
        )

    train_t = build_split(0, train_n)
    val_t = build_split(train_n, total)
    gb = sum(t.numel() * t.element_size() for t in (*train_t, *val_t) if t is not None) / (1024 ** 3)
    names = "+".join(p.name for p in pdrds_paths)
    print(
        f"Loaded {names} to {device} ({gb:.2f} GiB VRAM) "
        f"in {time.monotonic() - t0:.1f}s: train={train_n} val={val_n} street={street_tag} draw_stats={has_draw_stats}",
        flush=True,
    )
    return street_tag, has_draw_stats, train_t, val_t


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PDRVN002 EquitySetValueNet on Blackwell")
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--equity", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--global-h", type=int, default=256)
    parser.add_argument("--global-blocks", type=int, default=3)
    parser.add_argument("--context-dim", type=int, default=128)
    parser.add_argument("--combo-h", type=int, default=64)
    parser.add_argument("--combo-blocks", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-frac", type=float, default=0.05)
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

    combo_cards_np, _ = build_combo_tables()
    combo_cards = torch.from_numpy(combo_cards_np).to(device)

    model = EquitySetValueNet(
        global_h=args.global_h,
        global_blocks=args.global_blocks,
        context_dim=args.context_dim,
        combo_h=args.combo_h,
        combo_blocks=args.combo_blocks,
        street_tag=street_tag,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model: EquitySetValueNet(PDRVN002) g={args.global_h}x{args.global_blocks} "
        f"ctx={args.context_dim} c={args.combo_h}x{args.combo_blocks} params={n_params / 1e6:.3f}M",
        flush=True,
    )

    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep: int) -> float:
        # Linear warmup for stability in BF16 residual combo decoder, then cosine decay to 0.02*lr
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

    # Measure Epoch 0 (pure showdown equity baseline before any gradient step!)
    model.eval()
    with torch.no_grad():
        e0_mae = 0.0
        e0_batches = 0
        for s in range(0, val_n, args.batch_size):
            e = min(s + args.batch_size, val_n)
            idx = torch.arange(s, e, device=device)
            meta_b, oop_r, ip_r, oop_y, ip_y, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip = unpack_batch(val_t, idx)
            g_in, f_oop, f_ip, m_ip, m_oop, pm = compute_eqv2_features_gpu(
                meta_b, oop_r, ip_r, eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip, combo_cards
            )
            _, m = eqv2_loss(eq_oop, eq_ip, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm)
            e0_mae += m["mae_pot"]
            e0_batches += 1
        print(f"epoch=000 (exact showdown equity baseline) val_mae={e0_mae / max(e0_batches, 1):.4f}pot", flush=True)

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
                pred_oop, pred_ip = train_model(g_in, f_oop, f_ip, eq_oop, eq_ip)
                loss, m = eqv2_loss(pred_oop.float(), pred_ip.float(), oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += m["loss"]
            tr_mae += m["mae_pot"]
            tr_batches += 1

        scheduler.step()

        model.eval()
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
                    pred_oop, pred_ip = model(g_in, f_oop, f_ip, eq_oop, eq_ip)
                _, m = eqv2_loss(pred_oop.float(), pred_ip.float(), oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm)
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
            model.export_pdrvn2(args.out)
            saved = " [SAVED]"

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
