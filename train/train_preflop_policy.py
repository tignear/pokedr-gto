#!/usr/bin/env python3
"""Phase B Pillar 2: Train Amortized Preflop Equilibrium Model (`PDRPFMD1` -> `PDRPFM01`).

- Strict spot-level train/val split (`(shard_id, spot_id)` grouped -> ZERO cross-node leakage!).
- Combo-weighted & reach-weighted KL divergence + EV-advantage Huber loss.
- Exports exact FP32 `PDRPFM01` binary + optional PyTorch parity dump for `< 1e-5` Rust check.
"""

from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model_preflop_policy import (
    NUM_CLASSES_169,
    PDRPFMD_MAGIC,
    PFM_ACT_DIM,
    PFM_GLOBAL_DIM,
    PFM_SEAT_DIM,
    PreflopPolicyNet,
    export_pdrpfm01,
)

MAX_SEATS = 9
MAX_ACTS = 8


def class169_combo_probs() -> np.ndarray:
    """Exact 169-class combo probabilities summing to 1.0 (matches `preflop_solver.rs`:
    0..13 = pairs (6), 13..91 = suited (4), 91..169 = offsuit (12))."""
    w = np.zeros(NUM_CLASSES_169, dtype=np.float32)
    w[:13] = 6.0 / 1326.0
    w[13:91] = 4.0 / 1326.0
    w[91:] = 12.0 / 1326.0
    return w


def load_pdrpfmd_shards(paths: list[Path]) -> dict[str, np.ndarray]:
    seat_list: list[np.ndarray] = []
    seat_mask_list: list[np.ndarray] = []
    glob_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    act_mask_list: list[np.ndarray] = []
    reach_list: list[np.ndarray] = []
    node_reach_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []
    ev_list: list[np.ndarray] = []
    group_list: list[np.ndarray] = []

    for shard_idx, p in enumerate(paths):
        raw = p.read_bytes()
        if raw[:8] != PDRPFMD_MAGIC:
            raise ValueError(f"bad magic in {p}: {raw[:8]!r}")
        n_rec, s_dim, g_dim, a_dim = struct.unpack_from("<IIII", raw, 8)
        if (s_dim, g_dim, a_dim) != (PFM_SEAT_DIM, PFM_GLOBAL_DIM, PFM_ACT_DIM):
            raise ValueError(f"incompatible dims in {p}: {(s_dim, g_dim, a_dim)}")

        sf_arr = np.zeros((n_rec, MAX_SEATS, PFM_SEAT_DIM), dtype=np.float32)
        sm_arr = np.zeros((n_rec, MAX_SEATS), dtype=np.bool_)
        gf_arr = np.zeros((n_rec, PFM_GLOBAL_DIM), dtype=np.float32)
        af_arr = np.zeros((n_rec, MAX_ACTS, PFM_ACT_DIM), dtype=np.float32)
        am_arr = np.zeros((n_rec, MAX_ACTS), dtype=np.bool_)
        sr_arr = np.zeros((n_rec, NUM_CLASSES_169), dtype=np.float32)
        nr_arr = np.zeros(n_rec, dtype=np.float32)
        pr_arr = np.zeros((n_rec, MAX_ACTS, NUM_CLASSES_169), dtype=np.float32)
        ev_arr = np.zeros((n_rec, MAX_ACTS, NUM_CLASSES_169), dtype=np.float32)
        grp_arr = np.zeros(n_rec, dtype=np.int64)

        off = 24
        mv = memoryview(raw)
        for i in range(n_rec):
            spot_id, n_seats, n_acts = struct.unpack_from("<IBB", raw, off)
            off += 6
            (node_reach,) = struct.unpack_from("<f", raw, off)
            off += 4
            sf = np.frombuffer(mv, dtype="<f4", count=n_seats * s_dim, offset=off).reshape(n_seats, s_dim)
            off += n_seats * s_dim * 4
            gf = np.frombuffer(mv, dtype="<f4", count=g_dim, offset=off)
            off += g_dim * 4
            af = np.frombuffer(mv, dtype="<f4", count=n_acts * a_dim, offset=off).reshape(n_acts, a_dim)
            off += n_acts * a_dim * 4
            sr_u16 = np.frombuffer(mv, dtype="<u2", count=NUM_CLASSES_169, offset=off)
            off += NUM_CLASSES_169 * 2
            pr_u16 = np.frombuffer(mv, dtype="<u2", count=n_acts * NUM_CLASSES_169, offset=off).reshape(
                n_acts, NUM_CLASSES_169
            )
            off += n_acts * NUM_CLASSES_169 * 2
            ev = np.frombuffer(mv, dtype="<f4", count=n_acts * NUM_CLASSES_169, offset=off).reshape(
                n_acts, NUM_CLASSES_169
            )
            off += n_acts * NUM_CLASSES_169 * 4

            m_keep = min(n_acts, MAX_ACTS)
            n_keep = min(n_seats, MAX_SEATS)
            sf_arr[i, :n_keep] = sf[:n_keep]
            sm_arr[i, :n_keep] = True
            gf_arr[i] = gf
            af_arr[i, :m_keep] = af[:m_keep]
            am_arr[i, :m_keep] = True
            sr_arr[i] = sr_u16.astype(np.float32) / 65535.0
            nr_arr[i] = node_reach
            p_f = pr_u16[:m_keep].astype(np.float32) / 65535.0
            p_sum = p_f.sum(axis=0, keepdims=True)
            pr_arr[i, :m_keep] = np.where(p_sum > 1e-6, p_f / np.maximum(p_sum, 1e-6), 1.0 / m_keep)
            ev_arr[i, :m_keep] = ev[:m_keep]
            grp_arr[i] = shard_idx * 1_000_000 + int(spot_id)

        seat_list.append(sf_arr)
        seat_mask_list.append(sm_arr)
        glob_list.append(gf_arr)
        act_list.append(af_arr)
        act_mask_list.append(am_arr)
        reach_list.append(sr_arr)
        node_reach_list.append(nr_arr)
        probs_list.append(pr_arr)
        ev_list.append(ev_arr)
        group_list.append(grp_arr)

    return {
        "seat_feat": np.concatenate(seat_list, axis=0),
        "seat_mask": np.concatenate(seat_mask_list, axis=0),
        "glob_feat": np.concatenate(glob_list, axis=0),
        "act_feat": np.concatenate(act_list, axis=0),
        "act_mask": np.concatenate(act_mask_list, axis=0),
        "seat_reach": np.concatenate(reach_list, axis=0),
        "node_reach": np.concatenate(node_reach_list, axis=0),
        "target_probs": np.concatenate(probs_list, axis=0),
        "target_ev": np.concatenate(ev_list, axis=0),
        "group_id": np.concatenate(group_list, axis=0),
    }


def write_parity_dump(model: PreflopPolicyNet, data: dict[str, np.ndarray], idx: np.ndarray, out_path: Path) -> None:
    model.eval()
    dev = next(model.parameters()).device
    sel = idx[:16]
    sf = torch.from_numpy(data["seat_feat"][sel]).to(dev)
    sm = torch.from_numpy(data["seat_mask"][sel]).to(dev)
    gf = torch.from_numpy(data["glob_feat"][sel]).to(dev)
    af = torch.from_numpy(data["act_feat"][sel]).to(dev)
    am = torch.from_numpy(data["act_mask"][sel]).to(dev)
    with torch.no_grad():
        logits, ev = model(sf, sm, gf, af, am)
        masked_l = logits.masked_fill(~am.unsqueeze(-1), -1e9)
        probs = F.softmax(masked_l, dim=1).cpu().numpy()
        ev_np = ev.cpu().numpy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<I", len(sel)))
        for k, ridx in enumerate(sel):
            n = int(data["seat_mask"][ridx].sum())
            m = int(data["act_mask"][ridx].sum())
            f.write(struct.pack("<II", n, m))
            f.write(np.ascontiguousarray(data["seat_feat"][ridx, :n], dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(data["glob_feat"][ridx], dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(data["act_feat"][ridx, :m], dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(probs[k, :m], dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(ev_np[k, :m], dtype="<f4").tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Amortized Preflop Equilibrium Model (PDRPFM01)")
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parity-dump", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ev-weight", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_pdrpfmd_shards(args.data)
    n_tot = len(data["group_id"])
    uniq_groups = np.unique(data["group_id"])
    rng = np.random.default_rng(args.seed)
    perm_g = rng.permutation(uniq_groups)
    n_val_g = max(1, int(round(0.10 * len(uniq_groups))))
    val_groups = set(perm_g[:n_val_g].tolist())
    is_val = np.array([g in val_groups for g in data["group_id"]], dtype=np.bool_)
    tr_idx = np.nonzero(~is_val)[0]
    va_idx = np.nonzero(is_val)[0]
    print(
        f"Loaded {n_tot:,} decision records from {len(uniq_groups)} spots "
        f"(train={len(tr_idx):,}, val={len(va_idx):,} from {n_val_g} held-out spots) in {time.time() - t0:.1f}s on {dev}"
    )

    class_p = torch.from_numpy(class169_combo_probs()).to(dev)  # [169]

    # Move dataset tensors directly to GPU/RAM for ultra-fast batching (~1.5 GB total for 300k recs!)
    gpu_load = dev.type == "cuda" and (n_tot <= 600_000)
    t_dev = dev if gpu_load else torch.device("cpu")
    T_sf = torch.from_numpy(data["seat_feat"]).to(t_dev)
    T_sm = torch.from_numpy(data["seat_mask"]).to(t_dev)
    T_gf = torch.from_numpy(data["glob_feat"]).to(t_dev)
    T_af = torch.from_numpy(data["act_feat"]).to(t_dev)
    T_am = torch.from_numpy(data["act_mask"]).to(t_dev)
    T_sr = torch.from_numpy(data["seat_reach"]).to(t_dev)
    T_nr = torch.from_numpy(data["node_reach"]).to(t_dev)
    T_pr = torch.from_numpy(data["target_probs"]).to(t_dev)
    T_ev = torch.from_numpy(data["target_ev"]).to(t_dev)

    model = PreflopPolicyNet().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PreflopPolicyNet params: {n_params:,} ({n_params * 4 / 1e6:.2f} MB FP32)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    def eval_batch(bidx_t: torch.Tensor) -> tuple[torch.Tensor, float, float, float]:
        sf = T_sf[bidx_t].to(dev, non_blocking=True)
        sm = T_sm[bidx_t].to(dev, non_blocking=True)
        gf = T_gf[bidx_t].to(dev, non_blocking=True)
        af = T_af[bidx_t].to(dev, non_blocking=True)
        am = T_am[bidx_t].to(dev, non_blocking=True)
        sr = T_sr[bidx_t].to(dev, non_blocking=True)
        nr = T_nr[bidx_t].to(dev, non_blocking=True)
        pr = T_pr[bidx_t].to(dev, non_blocking=True)
        ev_t = T_ev[bidx_t].to(dev, non_blocking=True)

        logits, ev_p = model(sf, sm, gf, af, am)
        am3 = am.unsqueeze(-1)  # [B, M, 1]
        masked_l = logits.masked_fill(~am3, -1e9)
        log_p = F.log_softmax(masked_l, dim=1)
        pred_p = log_p.exp()

        # Reach-weighted + gentle floor combo weights so both on-path AND off-path hands learn cleanly!
        # Node weight compresses extreme reach dynamic range (`node_reach^0.35`, root = 1.0) so deep
        # 3-bet / 4-bet nodes are also learned sharply!
        node_w = nr.clamp_min(1e-4).pow(0.35).unsqueeze(-1)  # [B, 1]
        hand_w = (sr + 0.04) * class_p.unsqueeze(0)          # [B, 169]
        w_bc = node_w * hand_w                               # [B, 169]
        w_sum = w_bc.sum().clamp_min(1e-9)

        # KL(p_target || p_pred) per (b, c)
        kl_elem = torch.where(
            am3 & (pr > 1e-7),
            pr * (torch.log(pr.clamp_min(1e-7)) - log_p),
            torch.zeros_like(pr),
        )
        kl_bc = kl_elem.sum(dim=1)  # [B, 169]
        loss_kl = (kl_bc * w_bc).sum() / w_sum

        # Normalized EV advantage Huber loss on valid actions
        ev_err = F.huber_loss(ev_p, ev_t, reduction="none", delta=1.0)
        ev_bc = (ev_err * am3.float()).sum(dim=1) / am3.float().sum(dim=1).clamp_min(1.0)
        loss_ev = (ev_bc * w_bc).sum() / w_sum

        loss = loss_kl + args.ev_weight * loss_ev

        # Exact reach-weighted TV distance metric
        with torch.no_grad():
            rw = nr.unsqueeze(-1) * sr * class_p.unsqueeze(0)
            tv_bc = 0.5 * ((pr - pred_p).abs() * am3.float()).sum(dim=1)
            tv_num = float((tv_bc * rw).sum().item())
            tv_den = float(rw.sum().item())
        return loss, float(loss_kl.item()), tv_num, tv_den

    best_tv = float("inf")
    best_state = None
    tr_idx_t = torch.from_numpy(tr_idx)
    va_idx_t = torch.from_numpy(va_idx)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = tr_idx_t[torch.randperm(len(tr_idx_t))]
        tr_kl_sum = 0.0
        n_b = 0
        for s in range(0, len(perm), args.batch_size):
            bidx = perm[s : s + args.batch_size]
            opt.zero_grad(set_to_none=True)
            loss, kl_v, _, _ = eval_batch(bidx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tr_kl_sum += kl_v
            n_b += 1
        sched.step()

        model.eval()
        va_kl_sum = 0.0
        va_nb = 0
        va_tv_n = 0.0
        va_tv_d = 0.0
        with torch.no_grad():
            for s in range(0, len(va_idx_t), args.batch_size * 2):
                bidx = va_idx_t[s : s + args.batch_size * 2]
                _, kl_v, tv_n, tv_d = eval_batch(bidx)
                va_kl_sum += kl_v
                va_nb += 1
                va_tv_n += tv_n
                va_tv_d += tv_d
        va_tv = va_tv_n / max(va_tv_d, 1e-12)
        if va_tv < best_tv:
            best_tv = va_tv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"  [PDRPFM01] ep={ep:3d}/{args.epochs} tr_kl={tr_kl_sum / max(n_b,1):.4f} "
                f"va_kl={va_kl_sum / max(va_nb,1):.4f} va_TV={va_tv:.4f} (best={best_tv:.4f}) "
                f"[{time.time() - t0:.1f}s]"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    n_bytes = export_pdrpfm01(model, args.out)
    print(f"Exported PDRPFM01 ({n_bytes:,} bytes, best val TV={best_tv:.4f}) -> {args.out}")
    if args.parity_dump is not None:
        write_parity_dump(model, data, va_idx, args.parity_dump)
        print(f"Wrote PyTorch parity dump -> {args.parity_dump}")


if __name__ == "__main__":
    main()
