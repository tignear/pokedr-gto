#!/usr/bin/env python3
"""Train `PDRVN015-Tourney`: Unified General-Utility Postflop ValueNet (ChipEV + ICM + FGS + Satellite + Rake Cap).

Warm-starts from universal ChipEV `V14u-End` (`PDRVN014`) with zero-initialized bias-free
`TourneyAdapterV15` (~35K params) and runs balanced replay fine-tuning:
- ChipEV replay shards (with exact 1-pass Sobolev `dV/d[ln(1+s)]` loss ON) -> zero 200BB regression
- Exact non-zero-sum Tournament / Satellite / Rake-Cap / 6-max MTT shards (`.pdrds` + `.pdreq2` + `.pdrtc`,
  Sobolev strictly masked `NaN`) -> KKT `project_tourney_cons_torch` + `tau_head` Huber loss.
"""

from __future__ import annotations

import argparse
import copy
import struct
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from model_v11 import project_box_zs_with_deriv
from model_v15 import (
    KAPPA_DIM,
    RISK_GLOBAL_DIM,
    TourneySobolevNet,
    project_tourney_cons_torch,
)
from model_v2 import compute_eqv2_features_v14_gpu
from suit_aug import build_24_suit_permutations, build_combo_tables
from train_v4 import load_weighted_shards_to_gpu, weighted_eqv2_loss

PDRTC_MAGIC = b"PDRTC001"
# 144 bytes/sample matching Rust `TourneyCurveRecord` in `crates/pokedr-agent/src/dataset.rs`
PDRTC_DTYPE = np.dtype(
    [
        ("kappa_oop", "<f4", (KAPPA_DIM,)),
        ("kappa_ip", "<f4", (KAPPA_DIM,)),
        ("w_oop", "<f4"),
        ("w_ip", "<f4"),
        ("u_min_oop", "<f4"),
        ("u_max_oop", "<f4"),
        ("u_min_ip", "<f4"),
        ("u_max_ip", "<f4"),
        ("s_min", "<f4"),
        ("s_max", "<f4"),
        ("c_sd_true", "<f4"),
        ("tau_true", "<f4"),
        ("nash_conv_pot", "<f4"),
        ("regime_tag", "<u4"),
        ("pad", "<u8"),
    ]
)
assert PDRTC_DTYPE.itemsize == 144, f"Unexpected PDRTC record size {PDRTC_DTYPE.itemsize}"


def load_pdrtc_shards(
    pdrtc_paths: list[Path],
    pdrds_paths: list[Path],
    val_frac: float,
    exact_val_frac: float,
    device: torch.device,
):
    """Load `.pdrtc` companion curve shards using the exact same tail split as `load_weighted_shards_to_gpu`."""
    tr_r23, va_r23 = [], []
    tr_aux, va_aux = [], []
    tr_reg, va_reg = [], []
    for shard_idx, (tc_path, ds_path) in enumerate(zip(pdrtc_paths, pdrds_paths)):
        with ds_path.open("rb") as f:
            f.seek(12)
            ds_total = struct.unpack("<Q", f.read(8))[0]
        with tc_path.open("rb") as f:
            magic = f.read(8)
            if magic != PDRTC_MAGIC:
                raise ValueError(f"bad .pdrtc magic in {tc_path}: {magic!r}")
            st, total = struct.unpack("<IQ", f.read(12))
            if total != ds_total:
                raise ValueError(f"count mismatch {tc_path} ({total}) vs {ds_path} ({ds_total})")
        mm = np.memmap(tc_path, dtype=PDRTC_DTYPE, mode="r", offset=20, shape=(total,))
        r23 = np.concatenate(
            [
                np.asarray(mm["kappa_oop"], dtype=np.float32),
                np.asarray(mm["kappa_ip"], dtype=np.float32),
                (np.asarray(mm["w_oop"], dtype=np.float32) - np.asarray(mm["w_ip"], dtype=np.float32))[:, None],
            ],
            axis=1,
        )
        # aux: [w_oop, w_ip, u_min_o, u_max_o, u_min_i, u_max_i, s_min, s_max, tau_true]
        aux = np.stack(
            [
                np.asarray(mm["w_oop"], dtype=np.float32),
                np.asarray(mm["w_ip"], dtype=np.float32),
                np.asarray(mm["u_min_oop"], dtype=np.float32),
                np.asarray(mm["u_max_oop"], dtype=np.float32),
                np.asarray(mm["u_min_ip"], dtype=np.float32),
                np.asarray(mm["u_max_ip"], dtype=np.float32),
                np.asarray(mm["s_min"], dtype=np.float32),
                np.asarray(mm["s_max"], dtype=np.float32),
                np.asarray(mm["tau_true"], dtype=np.float32),
            ],
            axis=1,
        )
        reg = np.asarray(mm["regime_tag"], dtype=np.int64)

        vf = exact_val_frac if (shard_idx > 0 and exact_val_frac > 0.0) else val_frac
        vn = max(1, int(total * vf))
        tn = total - vn
        tr_r23.append(r23[:tn])
        va_r23.append(r23[tn:])
        tr_aux.append(aux[:tn])
        va_aux.append(aux[tn:])
        tr_reg.append(reg[:tn])
        va_reg.append(reg[tn:])

    def cat_t(parts, dtype):
        arr = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)

    return (
        (cat_t(tr_r23, torch.float32), cat_t(tr_aux, torch.float32), cat_t(tr_reg, torch.long)),
        (cat_t(va_r23, torch.float32), cat_t(va_aux, torch.float32), cat_t(va_reg, torch.long)),
    )


def unpack_split_batch(split_t, idx: torch.Tensor):
    meta_b = split_t[0].index_select(0, idx)
    oop_r = split_t[1].index_select(0, idx)
    ip_r = split_t[2].index_select(0, idx)
    oop_y = split_t[3].index_select(0, idx)
    ip_y = split_t[4].index_select(0, idx)
    eq_oop = split_t[5].index_select(0, idx)
    eq_ip = split_t[6].index_select(0, idx)
    std_oop = split_t[7].index_select(0, idx)
    std_ip = split_t[8].index_select(0, idx)
    nut_oop = split_t[9].index_select(0, idx)
    nut_ip = split_t[10].index_select(0, idx)
    sw = split_t[11].index_select(0, idx)
    sob_y = split_t[12].index_select(0, idx)
    eq6_oop = split_t[13].index_select(0, idx)
    eq6_ip = split_t[14].index_select(0, idx)
    boards_b = split_t[15].index_select(0, idx)
    return (
        meta_b, oop_r, ip_r, oop_y, ip_y,
        eq_oop, eq_ip, std_oop, std_ip, nut_oop, nut_ip,
        sw, sob_y, eq6_oop, eq6_ip, boards_b,
    )


def build_suit_aug_gpu_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(card_fwd[24, 52] int64, combo_gather[24, 1326] int64)` on `device`.

    Applying permutation `p`:
      - board card `old_c` -> `card_fwd[p, old_c]`
      - combo vector `x[new_combo]` = `x_old[combo_gather[p, new_combo]]`
    """
    card_gather_np, combo_gather_np = build_24_suit_permutations()
    # Invert card_gather so card_fwd[p, card_gather[p, c]] == c
    card_fwd_np = np.zeros_like(card_gather_np)
    for p in range(24):
        for new_c in range(52):
            card_fwd_np[p, card_gather_np[p, new_c]] = new_c
    return (
        torch.from_numpy(card_fwd_np).to(device=device, dtype=torch.long),
        torch.from_numpy(combo_gather_np).to(device=device, dtype=torch.long),
    )


def apply_suit_aug_batch(
    card_fwd: torch.Tensor,
    combo_gather: torch.Tensor,
    oop_r: torch.Tensor,
    ip_r: torch.Tensor,
    oop_y: torch.Tensor,
    ip_y: torch.Tensor,
    eq_oop: torch.Tensor,
    eq_ip: torch.Tensor,
    std_oop: torch.Tensor,
    std_ip: torch.Tensor,
    nut_oop: torch.Tensor,
    nut_ip: torch.Tensor,
    eq6_oop: torch.Tensor,
    eq6_ip: torch.Tensor,
    boards_b: torch.Tensor,
):
    """Exact random 24-way suit permutation per sample on GPU (zero host sync)."""
    bsz = oop_r.shape[0]
    p_idx = torch.randint(0, 24, (bsz,), device=oop_r.device)
    kg = combo_gather.index_select(0, p_idx)  # [B, 1326]
    cf = card_fwd.index_select(0, p_idx)      # [B, 52]

    # Permute board card slots 1..6 where card < 52; keep col 0 (board_len) intact
    cards = boards_b[:, 1:6].long()
    valid = cards < 52
    mapped = cf.gather(1, cards.clamp(0, 51))
    new_cards = torch.where(valid, mapped, cards).to(boards_b.dtype)
    boards_aug = torch.cat([boards_b[:, :1], new_cards], dim=1)

    return (
        oop_r.gather(1, kg),
        ip_r.gather(1, kg),
        oop_y.gather(1, kg),
        ip_y.gather(1, kg),
        eq_oop.gather(1, kg),
        eq_ip.gather(1, kg),
        std_oop.gather(1, kg),
        std_ip.gather(1, kg),
        nut_oop.gather(1, kg),
        nut_ip.gather(1, kg),
        eq6_oop.gather(1, kg),
        eq6_ip.gather(1, kg),
        boards_aug,
    )


def impute_can_donk(meta_b: torch.Tensor, training: bool) -> torch.Tensor:
    if meta_b.shape[1] >= 6:
        unobs = meta_b[:, 5] < 0.0
        if unobs.any():
            meta_b = meta_b.clone()
            fill = (
                (torch.rand((meta_b.shape[0],), device=meta_b.device) < 0.44).to(meta_b.dtype)
                if training
                else torch.ones((meta_b.shape[0],), device=meta_b.device, dtype=meta_b.dtype)
            )
            meta_b[:, 5] = torch.where(unobs, fill, meta_b[:, 5])
    return meta_b


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PDRVN015-Tourney unified general-utility ValueNet")
    parser.add_argument("--init-pdrvn", type=Path, required=True, help="Warm-start V14u or V15 .pdrvn")
    parser.add_argument("--chipev-dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--chipev-equity", type=Path, nargs="+", required=True)
    parser.add_argument("--chipev-weights", type=float, nargs="*", default=[])
    parser.add_argument("--tourney-dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--tourney-equity", type=Path, nargs="+", required=True)
    parser.add_argument("--tourney-curve", type=Path, nargs="+", required=True)
    parser.add_argument("--tourney-weights", type=float, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--global-h", type=int, default=256)
    parser.add_argument("--global-blocks", type=int, default=3)
    parser.add_argument("--context-dim", type=int, default=160)
    parser.add_argument("--combo-h", type=int, default=48)
    parser.add_argument("--num-bins", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--adapter-warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tourney-batch-frac", type=float, default=0.70)
    parser.add_argument("--adapter-lr", type=float, default=1.2e-3)
    parser.add_argument("--backbone-lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--huber-delta", type=float, default=0.05)
    parser.add_argument("--tau-weight", type=float, default=2.0)
    parser.add_argument("--sobolev-weight", type=float, default=0.25)
    parser.add_argument("--r-own-mask-prob", type=float, default=0.08)
    parser.add_argument("--no-suit-aug", action="store_true")
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--chipev-val-frac", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--seed", type=int, default=20261501)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print("=== Loading ChipEV Replay Shards ===", flush=True)
    street_tag, _, ce_tr, ce_va, ce_slices = load_weighted_shards_to_gpu(
        args.chipev_dataset,
        args.chipev_equity,
        args.chipev_weights,
        device,
        args.chipev_val_frac,
        args.chipev_val_frac,
        include_can_donk=True,
        include_draw_geom=True,
    )
    print("=== Loading Tournament Non-Zero-Sum Shards ===", flush=True)
    t_street, _, tn_tr, tn_va, tn_slices = load_weighted_shards_to_gpu(
        args.tourney_dataset,
        args.tourney_equity,
        args.tourney_weights,
        device,
        args.val_frac,
        args.val_frac,
        include_can_donk=True,
        include_draw_geom=True,
    )
    assert t_street == street_tag, f"street mismatch {t_street} vs {street_tag}"
    tc_tr, tc_va = load_pdrtc_shards(
        args.tourney_curve, args.tourney_dataset, args.val_frac, args.val_frac, device
    )

    ce_tr_n = ce_tr[0].shape[0]
    ce_va_n = ce_va[0].shape[0]
    tn_tr_n = tn_tr[0].shape[0]
    tn_va_n = tn_va[0].shape[0]
    combo_cards = torch.from_numpy(build_combo_tables()[0]).to(device)
    card_fwd, combo_gather = build_suit_aug_gpu_tables(device)
    ce_probs = ce_tr[11].float().clamp_min(1e-6)
    ce_probs = ce_probs / ce_probs.sum()
    tn_probs = tn_tr[11].float().clamp_min(1e-6)
    tn_probs = tn_probs / tn_probs.sum()

    model = TourneySobolevNet(
        global_h=args.global_h,
        global_blocks=args.global_blocks,
        context_dim=args.context_dim,
        combo_h=args.combo_h,
        num_eq_bins=max(args.num_bins // 2, 8),
        num_heads=args.num_heads,
        num_rounds=2,
        street_tag=street_tag,
        global_in=53,
    ).to(device)
    model.load_pdrvn14_or_15(args.init_pdrvn)
    ema_model = copy.deepcopy(model).eval()

    adapter_prefixes = ("g_risk_proj.", "c1_ada_risk.", "dec_ada_risk.", "dom_risk.", "tau_fc1.", "tau_fc2.", "c_tau_raw")
    adapter_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(adapter_prefixes):
            adapter_params.append(p)
        else:
            backbone_params.append(p)
    n_adapt = sum(p.numel() for p in adapter_params)
    n_back = sum(p.numel() for p in backbone_params)
    print(
        f"PDRVN015-Tourney params: backbone={n_back:,} adapter={n_adapt:,} (+{100.0*n_adapt/n_back:.1f}%) "
        f"| ce_tr={ce_tr_n} tn_tr={tn_tr_n} ce_va={ce_va_n} tn_va={tn_va_n} | device={device} bf16={use_bf16}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": args.adapter_lr, "weight_decay": args.weight_decay},
            {"params": backbone_params, "lr": args.backbone_lr * 0.2, "weight_decay": args.weight_decay},
        ]
    )

    def lr_multipliers(ep: int) -> tuple[float, float]:
        if ep <= args.adapter_warmup_epochs:
            a_m = float(ep) / float(max(args.adapter_warmup_epochs, 1))
            b_m = 0.15 * a_m
            return a_m, b_m
        prog = float(ep - args.adapter_warmup_epochs) / float(max(args.epochs - args.adapter_warmup_epochs, 1))
        cos = 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))
        return float(cos), float(cos)

    def eval_chipev(net: TourneySobolevNet) -> float:
        net.eval()
        tot_mae = 0.0
        tot_n = 0
        with torch.no_grad():
            for s in range(0, ce_va_n, 256):
                idx = torch.arange(s, min(s + 256, ce_va_n), device=device)
                meta_b, oop_r, ip_r, oop_y, ip_y, eq_o, eq_i, std_o, std_i, nut_o, nut_i, sw, _, eq6_o, eq6_i, boards_b = unpack_split_batch(ce_va, idx)
                meta_b = impute_can_donk(meta_b, training=False)
                g_in, f_o, f_i, m_ip, m_oop, pm = compute_eqv2_features_v14_gpu(
                    meta_b, boards_b, oop_r, ip_r, eq_o, eq_i, eq6_o, eq6_i, std_o, std_i, nut_o, nut_i, combo_cards
                )
                wo = oop_r * m_ip
                wi = ip_r * m_oop
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    po_raw, pi_raw, _, c_sd, spr_v = net.forward_tourney(
                        g_in, f_o, f_i, eq_o, eq_i, oop_r, ip_r, wo, wi, combo_cards
                    )
                zeros = torch.zeros_like(c_sd)
                half = torch.full_like(c_sd, 0.5)
                umax = 1.0 + spr_v.squeeze(1)
                po_p, pi_p = project_tourney_cons_torch(po_raw, pi_raw, wo, wi, pm, half, half, zeros, umax, zeros, umax, half)
                _, metrics, _ = weighted_eqv2_loss(
                    po_p, pi_p, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, torch.ones_like(sw),
                    zero_sum_weight=0.0, huber_delta=args.huber_delta,
                )
                b = idx.numel()
                tot_mae += metrics["mae_pot"] * b
                tot_n += b
        return tot_mae / max(tot_n, 1)

    def eval_tourney(net: TourneySobolevNet) -> dict[str, float]:
        net.eval()
        tot_mae = 0.0
        tot_tau = 0.0
        tot_n = 0
        reg_sum = {r: 0.0 for r in range(5)}
        reg_cnt = {r: 0 for r in range(5)}
        with torch.no_grad():
            for s in range(0, tn_va_n, 256):
                idx = torch.arange(s, min(s + 256, tn_va_n), device=device)
                meta_b, oop_r, ip_r, oop_y, ip_y, eq_o, eq_i, std_o, std_i, nut_o, nut_i, sw, _, eq6_o, eq6_i, boards_b = unpack_split_batch(tn_va, idx)
                r23 = tc_va[0].index_select(0, idx)
                aux = tc_va[1].index_select(0, idx)
                reg = tc_va[2].index_select(0, idx)
                meta_b = impute_can_donk(meta_b, training=False)
                g_in, f_o, f_i, m_ip, m_oop, pm = compute_eqv2_features_v14_gpu(
                    meta_b, boards_b, oop_r, ip_r, eq_o, eq_i, eq6_o, eq6_i, std_o, std_i, nut_o, nut_i, combo_cards
                )
                wo = oop_r * m_ip
                wi = ip_r * m_oop
                kwo, kwi = aux[:, 0], aux[:, 1]
                lo_o, hi_o, lo_i, hi_i = aux[:, 2], aux[:, 3], aux[:, 4], aux[:, 5]
                smin, smax, tau_true = aux[:, 6], aux[:, 7], aux[:, 8]
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    po_raw, pi_raw, tau_p, c_sd, _ = net.forward_tourney(
                        g_in, f_o, f_i, eq_o, eq_i, oop_r, ip_r, wo, wi, combo_cards,
                        risk_global_23=r23, kkt_wo=kwo, kkt_wi=kwi, s_min=smin, s_max=smax,
                    )
                po_p, pi_p = project_tourney_cons_torch(
                    po_raw, pi_raw, wo, wi, pm, kwo, kwi, lo_o, hi_o, lo_i, hi_i, c_sd - tau_p
                )
                _, metrics, per_mae = weighted_eqv2_loss(
                    po_p, pi_p, oop_r, ip_r, oop_y, ip_y, m_ip, m_oop, pm, torch.ones_like(sw),
                    zero_sum_weight=0.0, huber_delta=args.huber_delta,
                )
                b = idx.numel()
                tot_mae += metrics["mae_pot"] * b
                tot_tau += float((tau_p - tau_true).abs().sum().item())
                tot_n += b
                pm_cpu = per_mae.detach().cpu().numpy()
                rg_cpu = reg.detach().cpu().numpy()
                for m_v, r_v in zip(pm_cpu, rg_cpu):
                    ri = int(r_v)
                    if ri in reg_sum:
                        reg_sum[ri] += float(m_v)
                        reg_cnt[ri] += 1
        out = {
            "mae": tot_mae / max(tot_n, 1),
            "tau_mae": tot_tau / max(tot_n, 1),
        }
        names = {0: "mtt_ce", 1: "icm", 2: "fgs", 3: "sat", 4: "rake"}
        for k, nm in names.items():
            if reg_cnt[k] > 0:
                out[nm] = reg_sum[k] / reg_cnt[k]
        return out

    # Baseline (Epoch 0 — zero-init V14u!)
    b_ce = eval_chipev(ema_model)
    b_tn = eval_tourney(ema_model)
    print(
        f"ep=  0 (V14u zero-init) | ce_val={b_ce:.4f} | tn_val={b_tn['mae']:.4f} tau={b_tn['tau_mae']:.4f} "
        + " ".join(f"{k}={v:.4f}" for k, v in b_tn.items() if k not in ("mae", "tau_mae")),
        flush=True,
    )
    best_score = float("inf")
    t0 = time.monotonic()

    bsz_tn = max(16, int(round(args.batch_size * args.tourney_batch_frac)))
    bsz_ce = max(16, args.batch_size - bsz_tn)

    for epoch in range(1, args.epochs + 1):
        a_m, b_m = lr_multipliers(epoch)
        opt.param_groups[0]["lr"] = args.adapter_lr * a_m
        opt.param_groups[1]["lr"] = args.backbone_lr * b_m
        model.train()

        tr_loss_acc = 0.0
        tr_tau_acc = 0.0
        for step in range(args.steps_per_epoch):
            idx_tn = torch.multinomial(tn_probs, bsz_tn, replacement=True)
            idx_ce = torch.multinomial(ce_probs, bsz_ce, replacement=True)

            # 1. Tournament forward + KKT projection + tau supervision (Sobolev strictly OFF!)
            m_t, or_t, ir_t, oy_t, iy_t, eqo_t, eqi_t, so_t, si_t, no_t, ni_t, sw_t, _, eq6o_t, eq6i_t, bd_t = unpack_split_batch(tn_tr, idx_tn)
            r23_t = tc_tr[0].index_select(0, idx_tn)
            aux_t = tc_tr[1].index_select(0, idx_tn)
            if not args.no_suit_aug:
                or_t, ir_t, oy_t, iy_t, eqo_t, eqi_t, so_t, si_t, no_t, ni_t, eq6o_t, eq6i_t, bd_t = apply_suit_aug_batch(
                    card_fwd, combo_gather, or_t, ir_t, oy_t, iy_t, eqo_t, eqi_t, so_t, si_t, no_t, ni_t, eq6o_t, eq6i_t, bd_t
                )
            m_t = impute_can_donk(m_t, training=True)
            g_t, fo_t, fi_t, mip_t, moop_t, pm_t = compute_eqv2_features_v14_gpu(
                m_t, bd_t, or_t, ir_t, eqo_t, eqi_t, eq6o_t, eq6i_t, so_t, si_t, no_t, ni_t, combo_cards
            )
            fo_t_in, fi_t_in = fo_t, fi_t
            if args.r_own_mask_prob > 0.0:
                fo_t_in, fi_t_in = fo_t.clone(), fi_t.clone()
                mo_t = (or_t > 0) & (torch.rand_like(or_t) < args.r_own_mask_prob)
                mi_t = (ir_t > 0) & (torch.rand_like(ir_t) < args.r_own_mask_prob)
                fo_t_in[..., 12] = torch.where(mo_t, torch.zeros_like(fo_t_in[..., 12]), fo_t_in[..., 12])
                fi_t_in[..., 12] = torch.where(mi_t, torch.zeros_like(fi_t_in[..., 12]), fi_t_in[..., 12])
            wo_t = or_t * mip_t
            wi_t = ir_t * moop_t
            kwo_t, kwi_t = aux_t[:, 0], aux_t[:, 1]
            lo_o, hi_o, lo_i, hi_i = aux_t[:, 2], aux_t[:, 3], aux_t[:, 4], aux_t[:, 5]
            smin_t, smax_t, tau_true = aux_t[:, 6], aux_t[:, 7], aux_t[:, 8]

            # 2. ChipEV replay forward (+ exact Sobolev on finite-sob samples)
            m_c, or_c, ir_c, oy_c, iy_c, eqo_c, eqi_c, so_c, si_c, no_c, ni_c, sw_c, sob_c, eq6o_c, eq6i_c, bd_c = unpack_split_batch(ce_tr, idx_ce)
            if not args.no_suit_aug:
                or_c, ir_c, oy_c, iy_c, eqo_c, eqi_c, so_c, si_c, no_c, ni_c, eq6o_c, eq6i_c, bd_c = apply_suit_aug_batch(
                    card_fwd, combo_gather, or_c, ir_c, oy_c, iy_c, eqo_c, eqi_c, so_c, si_c, no_c, ni_c, eq6o_c, eq6i_c, bd_c
                )
            m_c = impute_can_donk(m_c, training=True)
            g_c, fo_c, fi_c, mip_c, moop_c, pm_c = compute_eqv2_features_v14_gpu(
                m_c, bd_c, or_c, ir_c, eqo_c, eqi_c, eq6o_c, eq6i_c, so_c, si_c, no_c, ni_c, combo_cards
            )
            fo_c_in, fi_c_in = fo_c, fi_c
            if args.r_own_mask_prob > 0.0:
                fo_c_in, fi_c_in = fo_c.clone(), fi_c.clone()
                mo_c = (or_c > 0) & (torch.rand_like(or_c) < args.r_own_mask_prob)
                mi_c = (ir_c > 0) & (torch.rand_like(ir_c) < args.r_own_mask_prob)
                fo_c_in[..., 12] = torch.where(mo_c, torch.zeros_like(fo_c_in[..., 12]), fo_c_in[..., 12])
                fi_c_in[..., 12] = torch.where(mi_c, torch.zeros_like(fi_c_in[..., 12]), fi_c_in[..., 12])
            wo_c = or_c * mip_c
            wi_c = ir_c * moop_c

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                po_t, pi_t, tau_p, c_sd_t, _ = model.forward_tourney(
                    g_t, fo_t_in, fi_t_in, eqo_t, eqi_t, or_t, ir_t, wo_t, wi_t, combo_cards,
                    risk_global_23=r23_t, kkt_wo=kwo_t, kkt_wi=kwi_t, s_min=smin_t, s_max=smax_t,
                )
                po_c, pi_c, _, c_sd_c, spr_c = model.forward_tourney(
                    g_c, fo_c_in, fi_c_in, eqo_c, eqi_c, or_c, ir_c, wo_c, wi_c, combo_cards
                )

            po_tp, pi_tp = project_tourney_cons_torch(
                po_t, pi_t, wo_t, wi_t, pm_t, kwo_t, kwi_t, lo_o, hi_o, lo_i, hi_i, c_sd_t - tau_p
            )
            loss_tn, _, _ = weighted_eqv2_loss(
                po_tp, pi_tp, or_t, ir_t, oy_t, iy_t, mip_t, moop_t, pm_t, torch.ones_like(sw_t),
                zero_sum_weight=0.0, huber_delta=args.huber_delta, low_reach_mix=True,
            )
            loss_tau = F.huber_loss(tau_p.float(), tau_true.float(), delta=0.02)

            zeros_c = torch.zeros_like(c_sd_c)
            half_c = torch.full_like(c_sd_c, 0.5)
            umax_c = 1.0 + spr_c.squeeze(1)
            po_cp, pi_cp = project_tourney_cons_torch(
                po_c, pi_c, wo_c, wi_c, pm_c, half_c, half_c, zeros_c, umax_c, zeros_c, umax_c, half_c
            )
            loss_ce, _, _ = weighted_eqv2_loss(
                po_cp, pi_cp, or_c, ir_c, oy_c, iy_c, mip_c, moop_c, pm_c, torch.ones_like(sw_c),
                zero_sum_weight=0.0, huber_delta=args.huber_delta, low_reach_mix=True,
            )

            # Optional 1-pass ChipEV Sobolev slope anchoring (strictly ChipEV replay ONLY!)
            loss_sob = torch.tensor(0.0, device=device)
            if args.sobolev_weight > 0.0:
                sob_mask = torch.isfinite(sob_c)
                if sob_mask.any():
                    sidx = sob_mask.nonzero(as_tuple=False).squeeze(1)[:32]
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        po_s, pi_s, dpo_s, dpi_s, spr_s = model(
                            g_c.index_select(0, sidx).float(),
                            fo_c.index_select(0, sidx).float(),
                            fi_c.index_select(0, sidx).float(),
                            eqo_c.index_select(0, sidx).float(),
                            eqi_c.index_select(0, sidx).float(),
                            or_c.index_select(0, sidx).float(),
                            ir_c.index_select(0, sidx).float(),
                            wo_c.index_select(0, sidx).float(),
                            wi_c.index_select(0, sidx).float(),
                            combo_cards,
                            return_deriv=True,
                        )
                        _, _, dpo_sp, _ = project_box_zs_with_deriv(
                            po_s, pi_s, dpo_s, dpi_s,
                            wo_c.index_select(0, sidx).float(),
                            wi_c.index_select(0, sidx).float(),
                            pm_c.index_select(0, sidx).float(),
                            spr_s,
                        )
                        dv_o = (wo_c.index_select(0, sidx).float() * dpo_sp).sum(dim=1) / pm_c.index_select(0, sidx).float().clamp_min(1e-8)
                        loss_sob = F.huber_loss(dv_o, sob_c.index_select(0, sidx).float(), delta=0.05)

            loss = (
                args.tourney_batch_frac * loss_tn
                + (1.0 - args.tourney_batch_frac) * loss_ce
                + args.tau_weight * loss_tau
                + args.sobolev_weight * loss_sob
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            with torch.no_grad():
                d = args.ema_decay
                for ep_p, mp_p in zip(ema_model.parameters(), model.parameters()):
                    ep_p.mul_(d).add_(mp_p, alpha=1.0 - d)

            tr_loss_acc += float(loss.item())
            tr_tau_acc += float(loss_tau.item())

        ce_mae = eval_chipev(ema_model)
        tn_m = eval_tourney(ema_model)
        # Combined selection score: prioritize tourney accuracy while penalizing any ChipEV regression!
        ce_reg_pen = max(0.0, ce_mae - b_ce - 0.0005) * 3.0
        score = tn_m["mae"] + 0.5 * tn_m["tau_mae"] + ce_reg_pen
        tag = ""
        if score < best_score:
            best_score = score
            ema_model.export_pdrvn15(args.out)
            tag = " *"
        reg_str = " ".join(f"{k}={v:.4f}" for k, v in tn_m.items() if k not in ("mae", "tau_mae"))
        print(
            f"ep={epoch:3d}/{args.epochs} ({time.monotonic()-t0:5.1f}s) | loss={tr_loss_acc/args.steps_per_epoch:.4f} | "
            f"ce_val={ce_mae:.4f} | tn_val={tn_m['mae']:.4f} tau={tn_m['tau_mae']:.4f} {reg_str} | score={score:.4f}{tag}",
            flush=True,
        )

    print(f"Saved best PDRVN015-Tourney model to {args.out} (best_score={best_score:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
