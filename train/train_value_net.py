#!/usr/bin/env python3
"""Train a Pokedr Value Network on `.pdrds` datasets (optimized for Blackwell PRO 6000).

Features:
- Zero-copy `np.memmap` dataset loading (scales cleanly to multi-million samples / 50+ GB)
- Exact 24-way suit-isomorphism online augmentation on GPU (24x effective dataset size)
- BF16 mixed precision + TF32 matmul + optional `torch.compile`
- Reach/blocker-weighted Huber loss + zero-sum consistency loss
- Direct `.pdrvn` binary export ready for Rust `pokedr-agent` AVX-512 inference
"""

from __future__ import annotations

import argparse
import math
import struct
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from model import (
    NUM_COMBOS,
    VNET_BOARD_DIM,
    VNET_IN_DIM,
    PokedrValueNet,
    value_net_loss,
)
from suit_aug import build_24_suit_permutations, build_combo_tables

PDRDS_MAGIC = b"PDRDS001"
RECORD_DTYPE = np.dtype(
    [
        ("board_len", np.uint8),
        ("board_cards", np.uint8, (5,)),
        ("pad", np.uint8, (2,)),
        ("pot", "<f4"),
        ("eff_stack", "<f4"),
        ("oop_range", "<f4", (NUM_COMBOS,)),
        ("ip_range", "<f4", (NUM_COMBOS,)),
        ("oop_cfv", "<f4", (NUM_COMBOS,)),
        ("ip_cfv", "<f4", (NUM_COMBOS,)),
    ]
)


class PdrdsMemmapDataset(Dataset):
    def __init__(self, path: Path, start: int = 0, end: int | None = None) -> None:
        self.path = path
        with path.open("rb") as f:
            magic = f.read(8)
            if magic != PDRDS_MAGIC:
                raise ValueError(f"invalid .pdrds magic in {path}: {magic!r}")
            self.street_tag, self.total_samples = struct.unpack("<IQ", f.read(12))
        self._mmap: np.memmap | None = None
        self.start = start
        self.end = self.total_samples if end is None else min(end, self.total_samples)
        self.length = max(0, self.end - self.start)

    def _get_mmap(self) -> np.memmap:
        if self._mmap is None:
            self._mmap = np.memmap(
                self.path,
                dtype=RECORD_DTYPE,
                mode="r",
                offset=20,
                shape=(self.total_samples,),
            )
        return self._mmap

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rec = self._get_mmap()[self.start + idx]
        board_oh = np.zeros(VNET_BOARD_DIM, dtype=np.float32)
        blen = int(rec["board_len"])
        for c in rec["board_cards"][:blen]:
            if c < 52:
                board_oh[int(c)] = 1.0
        pot = max(float(rec["pot"]), 1.0)
        eff = float(rec["eff_stack"])
        spr = eff / pot
        meta = np.array(
            [
                math.log1p(spr) / 4.0,
                pot / max(pot + 2.0 * eff, 1.0),
                1.0 if blen == 3 else 0.0,
                1.0 if blen == 4 else 0.0,
                1.0 if blen == 5 else 0.0,
            ],
            dtype=np.float32,
        )
        return (
            board_oh,
            meta,
            np.array(rec["oop_range"], dtype=np.float32, copy=True),
            np.array(rec["ip_range"], dtype=np.float32, copy=True),
            np.array(rec["oop_cfv"], dtype=np.float32, copy=True),
            np.array(rec["ip_cfv"], dtype=np.float32, copy=True),
        )


def apply_suit_aug_gpu(
    board_oh: torch.Tensor,
    oop_r: torch.Tensor,
    ip_r: torch.Tensor,
    oop_y: torch.Tensor,
    ip_y: torch.Tensor,
    card_gather: torch.Tensor,
    combo_gather: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = board_oh.shape[0]
    p_idx = torch.randint(0, 24, (bsz,), device=board_oh.device)
    c_idx = card_gather[p_idx]  # [B, 52]
    k_idx = combo_gather[p_idx]  # [B, 1326]
    return (
        torch.gather(board_oh, 1, c_idx),
        torch.gather(oop_r, 1, k_idx),
        torch.gather(ip_r, 1, k_idx),
        torch.gather(oop_y, 1, k_idx),
        torch.gather(ip_y, 1, k_idx),
    )


def preload_pdrds_to_gpu(
    path: Path,
    device: torch.device,
    val_frac: float,
) -> Tuple[int, Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
    """Load the entire `.pdrds` file once into RAM and move directly into Blackwell 96GB VRAM
    for zero-CPU-bottleneck GPU-resident training (500k samples ~= 10.7 GB FP32)."""
    t0 = time.monotonic()
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != PDRDS_MAGIC:
            raise ValueError(f"invalid .pdrds magic in {path}: {magic!r}")
        street_tag, total = struct.unpack("<IQ", f.read(12))
    mm = np.memmap(path, dtype=RECORD_DTYPE, mode="r", offset=20, shape=(total,))

    board_oh = np.zeros((total, VNET_BOARD_DIM), dtype=np.float32)
    blens = mm["board_len"].astype(np.int64)
    bcards = mm["board_cards"]
    row_idx = np.arange(total)
    for k in range(5):
        valid = (k < blens) & (bcards[:, k] < 52)
        board_oh[row_idx[valid], bcards[valid, k]] = 1.0

    pot = np.maximum(mm["pot"].astype(np.float32), 1.0)
    eff = mm["eff_stack"].astype(np.float32)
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

    val_n = max(1, int(total * val_frac))
    train_n = total - val_n

    def to_dev(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device)

    train_tensors = (
        to_dev(board_oh[:train_n]),
        to_dev(meta[:train_n]),
        to_dev(mm["oop_range"][:train_n]),
        to_dev(mm["ip_range"][:train_n]),
        to_dev(mm["oop_cfv"][:train_n]),
        to_dev(mm["ip_cfv"][:train_n]),
    )
    val_tensors = (
        to_dev(board_oh[train_n:]),
        to_dev(meta[train_n:]),
        to_dev(mm["oop_range"][train_n:]),
        to_dev(mm["ip_range"][train_n:]),
        to_dev(mm["oop_cfv"][train_n:]),
        to_dev(mm["ip_cfv"][train_n:]),
    )
    gb = sum(t.numel() * t.element_size() for t in (*train_tensors, *val_tensors)) / (1024 ** 3)
    print(
        f"Preloaded {path} directly to {device} ({gb:.2f} GiB VRAM) in {time.monotonic() - t0:.1f}s: "
        f"train={train_n}, val={val_n}, street_tag={street_tag}",
        flush=True,
    )
    return street_tag, train_tensors, val_tensors


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Pokedr Value Network on .pdrds dataset")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to .pdrds dataset")
    parser.add_argument("--out", type=Path, required=True, help="Output .pdrvn model path")
    parser.add_argument("--hidden-dim", type=int, default=1024, help="ResMLP hidden width")
    parser.add_argument("--blocks", type=int, default=6, help="Number of ResBlocks")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=2048, help="Batch size (2048-8192 great on Blackwell 96GB)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--val-frac", type=float, default=0.05, help="Validation split fraction")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--no-suit-aug", action="store_true", help="Disable 24x suit augmentation")
    parser.add_argument("--preload-gpu", action="store_true", help="Preload full dataset into GPU VRAM (ideal for 96GB Blackwell)")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (recommended on Blackwell)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    gpu_train = None
    gpu_val = None
    train_loader = None
    val_loader = None

    if args.preload_gpu and device.type == "cuda":
        street_tag, gpu_train, gpu_val = preload_pdrds_to_gpu(args.dataset, device, args.val_frac)
        train_n = gpu_train[0].shape[0]
        val_n = gpu_val[0].shape[0]
    else:
        full_ds = PdrdsMemmapDataset(args.dataset)
        street_tag = full_ds.street_tag
        total = len(full_ds)
        val_n = max(1, int(total * args.val_frac))
        train_n = total - val_n
        if train_n <= 0:
            raise ValueError(f"dataset too small ({total} samples)")

        train_ds = PdrdsMemmapDataset(args.dataset, 0, train_n)
        val_ds = PdrdsMemmapDataset(args.dataset, train_n, total)
        print(
            f"Loaded {args.dataset}: total={total} (train={train_n}, val={val_n}) "
            f"street_tag={street_tag} device={device} bf16={use_bf16}"
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=min(args.batch_size, train_n),
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.workers > 0),
            drop_last=(train_n >= args.batch_size),
        )
        val_workers = max(1, args.workers // 2) if args.workers > 0 else 0
        val_loader = DataLoader(
            val_ds,
            batch_size=min(args.batch_size, val_n),
            shuffle=False,
            num_workers=val_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(val_workers > 0),
        )

    combo_cards_np, _ = build_combo_tables()
    card_g_np, combo_g_np = build_24_suit_permutations()
    combo_cards = torch.from_numpy(combo_cards_np).to(device)
    card_gather = torch.from_numpy(card_g_np).to(device)
    combo_gather = torch.from_numpy(combo_g_np).to(device)

    model = PokedrValueNet(
        hidden_dim=args.hidden_dim,
        num_blocks=args.blocks,
        street_tag=street_tag,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ResMLP hidden={args.hidden_dim} blocks={args.blocks} params={n_params / 1e6:.2f}M")

    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)

    best_val_mae = float("inf")
    t_start = time.monotonic()

    def iter_gpu_batches(tensors: Tuple[torch.Tensor, ...], batch_size: int, shuffle: bool, drop_last: bool):
        n = tensors[0].shape[0]
        if shuffle:
            perm = torch.randperm(n, device=device)
        else:
            perm = None
        end = (n // batch_size) * batch_size if (drop_last and n >= batch_size) else n
        for start in range(0, end, batch_size):
            stop = min(start + batch_size, n)
            if perm is not None:
                idx = perm[start:stop]
                yield tuple(t.index_select(0, idx) for t in tensors)
            else:
                yield tuple(t[start:stop] for t in tensors)

    for epoch in range(1, args.epochs + 1):
        train_model.train()
        tr_loss = 0.0
        tr_mae = 0.0
        tr_batches = 0
        tr_iter = (
            iter_gpu_batches(gpu_train, min(args.batch_size, train_n), shuffle=True, drop_last=True)
            if gpu_train is not None
            else train_loader
        )
        for board_oh, meta, oop_r, ip_r, oop_y, ip_y in tr_iter:
            if gpu_train is None:
                board_oh = board_oh.to(device, non_blocking=True)
                meta = meta.to(device, non_blocking=True)
                oop_r = oop_r.to(device, non_blocking=True)
                ip_r = ip_r.to(device, non_blocking=True)
                oop_y = oop_y.to(device, non_blocking=True)
                ip_y = ip_y.to(device, non_blocking=True)

            if not args.no_suit_aug:
                board_oh, oop_r, ip_r, oop_y, ip_y = apply_suit_aug_gpu(
                    board_oh, oop_r, ip_r, oop_y, ip_y, card_gather, combo_gather
                )

            x = torch.cat([board_oh, oop_r, ip_r, meta], dim=1)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred = train_model(x)
                loss, m = value_net_loss(pred.float(), oop_r, ip_r, oop_y, ip_y, combo_cards)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss += m["loss"]
            tr_mae += m["mae_pot"]
            tr_batches += 1

        scheduler.step()

        model.eval()
        val_loss = 0.0
        val_mae = 0.0
        val_zs = 0.0
        val_batches = 0
        val_iter = (
            iter_gpu_batches(gpu_val, min(args.batch_size, val_n), shuffle=False, drop_last=False)
            if gpu_val is not None
            else val_loader
        )
        with torch.no_grad():
            for board_oh, meta, oop_r, ip_r, oop_y, ip_y in val_iter:
                if gpu_val is None:
                    board_oh = board_oh.to(device, non_blocking=True)
                    meta = meta.to(device, non_blocking=True)
                    oop_r = oop_r.to(device, non_blocking=True)
                    ip_r = ip_r.to(device, non_blocking=True)
                    oop_y = oop_y.to(device, non_blocking=True)
                    ip_y = ip_y.to(device, non_blocking=True)
                x = torch.cat([board_oh, oop_r, ip_r, meta], dim=1)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    pred = model(x)
                _, m = value_net_loss(pred.float(), oop_r, ip_r, oop_y, ip_y, combo_cards)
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
            model.export_pdrvn(args.out)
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
